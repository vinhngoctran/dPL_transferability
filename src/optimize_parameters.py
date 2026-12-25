"""Estimate VIC parameters through a frozen surrogate.

fit_primary_mapper  regional dPL fields of the main comparison (ten spatial folds,
                    training length chosen on an inner validation block)
fit_mapper          dPL_g (all monitored cells) and dPL_ug (buffered withheld cells)
                    with a fixed 800-update budget
local_search        per-cell dPL_local (Adam) or SCE-UA search
local_control       per-cell searches through S_ref-full, or with expt as the only
                    free parameter

Every result must be run in VIC before its skill is interpreted (see run_vic.py).

Example: python src/optimize_parameters.py primary --seed 20260933
"""

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import qmc

from common import BOUNDS, INPUT, OUTPUT, PARAMETERS, nse_from_log_loss
from models import (
    ParameterMapper,
    load_surrogate,
    loss_from_log,
    physical_to_unit,
    unit_to_physical,
)
from sceua import search

CELLS_PER_UPDATE = 8
SELECTION_UPDATES = (200, 400, 600, 800)
LOCAL_SEED = 2026121504
SCE_SEED = 2026121505


def parameter_frame(cell_ids, parameters, log_loss_values):
    """Tabulate parameters with the surrogate loss and NSE."""
    frame = pd.DataFrame(np.asarray(parameters), columns=PARAMETERS)
    frame.insert(0, "cell_id", cell_ids)
    frame["surrogate_logj"] = log_loss_values
    frame["surrogate_nse"] = nse_from_log_loss(log_loss_values)
    if not (frame.Ws > frame.Ds).all():
        raise ValueError("Ws must exceed Ds in every cell")
    return frame


def new_mapper(seed, device="cpu", by_column=False):
    """Create a seeded mapper and its optimizer."""
    torch.manual_seed(seed)
    if str(device) == "mps":
        torch.mps.manual_seed(seed)
    mapper = ParameterMapper(by_column).to(device)
    return mapper, torch.optim.AdamW(mapper.parameters(), lr=1e-3, weight_decay=1e-5)


def mapper_update(mapper, optimizer, surrogate, attributes, cells):
    """Take one gradient step on the mean 1 - NSE of a batch of cells."""
    optimizer.zero_grad(set_to_none=True)
    loss = loss_from_log(surrogate(mapper(attributes[cells]), cells)).mean()
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite mapper loss")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(mapper.parameters(), 1.0)
    optimizer.step()


def shuffled_cells(cells, count, rng):
    """Draw cells in shuffled complete cycles, so that all are used equally often."""
    cycles = [rng.permutation(cells) for _ in range(math.ceil(count / len(cells)))]
    return np.concatenate(cycles)[:count].reshape(-1, CELLS_PER_UPDATE)


# ---------------------------------------------------------------------------
# Regional parameter learning
# ---------------------------------------------------------------------------
def fit_primary_mapper(seed=20260933, folds=range(1, 11), surrogate="SC_A3"):
    """Fit the regional fields of the main comparison and return the withheld cells.

    For each fold, the number of updates is chosen on an inner validation block. A new
    mapper with the same seed is then trained on all eligible cells for that number of
    updates and applied to the withheld block. The withheld cells are never used in
    fitting or selection. The study ran this step on the CPU. Another device or PyTorch
    build can round differently, and where two training lengths score almost the same this
    can change the selected length and the parameters of that fold.
    """
    data = np.load(INPUT / "primary_mapper_inputs.npz")
    model = load_surrogate(surrogate)
    results = []
    for fold in folds:
        k = fold - 1

        def schedule(cells, updates, phase):
            stream = np.random.SeedSequence([seed, 5000 + 10 * k + phase])
            batches = shuffled_cells(
                cells, updates * CELLS_PER_UPDATE, np.random.default_rng(stream)
            )
            return np.sort(batches, axis=1)

        # Choose the training length on the inner validation block.
        attributes = torch.as_tensor(data["attributes_inner"][k])
        validation = np.flatnonzero(data["inner_validation"][k])
        mapper, optimizer = new_mapper(seed, by_column=True)
        scores = {}
        inner_cells = np.flatnonzero(data["inner_train"][k])
        for update, cells in enumerate(schedule(inner_cells, max(SELECTION_UPDATES), 1), start=1):
            mapper_update(mapper, optimizer, model, attributes, cells)
            if update in SELECTION_UPDATES:
                mapper.eval()
                with torch.no_grad():
                    loss = loss_from_log(model(mapper(attributes[validation]), validation))
                scores[update] = float(loss.mean())
                mapper.train()
        updates = min(scores, key=lambda n: (scores[n], n))

        # Refit with the selected length and predict the withheld block.
        attributes = torch.as_tensor(data["attributes"][k])
        mapper, optimizer = new_mapper(seed, by_column=True)
        for cells in schedule(np.flatnonzero(data["train"][k]), updates, 2):
            mapper_update(mapper, optimizer, model, attributes, cells)
        mapper.eval()
        test = np.flatnonzero(data["test"][k])
        with torch.no_grad():
            parameters = mapper(attributes[test])
            values = model(parameters, test)
        frame = parameter_frame(data["cell_id"][test], parameters.numpy(), values.numpy())
        frame.insert(1, "fold", fold)
        frame["updates"] = updates
        results.append(frame)
    return pd.concat(results).sort_values("cell_id").reset_index(drop=True)


def fit_mapper(
    fold=0, seed=2026121501, updates=800, surrogate="SC_A3", device="cpu", destination=None
):
    """Fit one regional mapper with a fixed number of updates.

    fold 0 trains and predicts at all monitored cells (dPL_g). Folds 1-10 train on cells
    more than 40 km from the withheld block and predict that block (dPL_ug). Attribute
    scaling uses the training cells of each fold only.
    """
    data = np.load(INPUT / "attributes.npz")
    model = load_surrogate(surrogate).to(device)
    cell_ids = data["cell_id"]
    if fold == 0:
        train = test = np.arange(len(cell_ids))
    else:
        train = np.flatnonzero(data[f"train_{fold}"])
        test = np.flatnonzero(data[f"test_{fold}"])
    attributes = torch.as_tensor(data[f"attributes_{fold}"], device=device)
    mapper, optimizer = new_mapper(seed, device)
    rng = np.random.default_rng(np.random.SeedSequence([seed, fold, 33]))
    for cells in shuffled_cells(train, updates * CELLS_PER_UPDATE, rng):
        mapper_update(mapper, optimizer, model, attributes, cells)
    mapper.eval()
    with torch.no_grad():
        parameters = mapper(attributes[test])
        values = model(parameters, test)
    frame = parameter_frame(cell_ids[test], parameters.cpu().numpy(), values.cpu().numpy())
    if destination:
        path = Path(destination)
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path.with_suffix(".csv"), index=False)
        checkpoint = {
            "state_dict": {k: v.detach().cpu() for k, v in mapper.state_dict().items()},
            "surrogate": surrogate,
            "seed": seed,
            "fold": fold,
            "updates": updates,
        }
        torch.save(checkpoint, path.with_suffix(".pt"))
    return mapper.cpu(), frame


# ---------------------------------------------------------------------------
# Independent searches at each cell
# ---------------------------------------------------------------------------
def best_sampled_vectors(model, indices, device):
    """Return the training vector with the lowest surrogate loss at each cell."""
    sampled = np.load(INPUT / "ensemble.npz")["parameters"][:2000]
    predicted = []
    with torch.no_grad():
        for first in range(0, len(sampled), 128):
            block = sampled[first : first + 128, None, :]
            block = np.broadcast_to(block, (len(block), len(indices), 5)).astype("float32")
            predicted.append(
                model(torch.as_tensor(block.copy(), device=device), indices).cpu().numpy()
            )
    return sampled[np.concatenate(predicted).argmin(axis=0)]


def adam_search(evaluate, start, fallback, steps, device):
    """Minimize evaluate(unit) from several starts and keep the best visited vector.

    start holds unit values shaped [starts, cells, ...]. evaluate returns physical
    parameters and losses, both with the leading shape [starts, cells].
    """
    logits = torch.nn.Parameter(torch.as_tensor(np.log(start / (1 - start)), device=device))
    optimizer = torch.optim.Adam([logits], lr=0.035)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=0.00175)
    cells = torch.arange(start.shape[1], device=device)
    best_loss = np.full(start.shape[1], np.inf)
    best = fallback.copy()
    for step in range(steps + 1):
        physical, loss = evaluate(torch.sigmoid(logits))
        with torch.no_grad():
            value, choice = loss.min(dim=0)
            value = value.cpu().numpy()
            selected = physical[choice, cells].cpu().numpy()
            better = value < best_loss
            best_loss[better] = value[better]
            best[better] = selected[better]
        if step == steps:
            break
        optimizer.zero_grad(set_to_none=True)
        loss.sum().backward()
        optimizer.step()
        with torch.no_grad():
            logits.clamp_(-12, 12)
        scheduler.step()
    return best, best_loss


def local_search(cell_indices=None, method="Adam", steps=180, max_evaluations=10000, device="cpu"):
    """Search each cell separately through the final S_C.

    Adam (dPL_local) and SCE-UA use the same bounds, constraint and first starting
    point: the best of the 2,000 training vectors according to S_C.
    """
    model = load_surrogate("SC_A3").to(device)
    indices = (
        np.arange(len(model.cell_ids)) if cell_indices is None else np.asarray(cell_indices, int)
    )
    initial = best_sampled_vectors(model, indices, device)
    unit = physical_to_unit(initial)
    if method == "Adam":
        start = np.empty((4, len(indices), 5), dtype="float32")
        start[0] = unit
        sobol = qmc.Sobol(5, scramble=True, seed=LOCAL_SEED).random_base2(2)[:3]
        start[1:] = sobol[:, None, :]

        def evaluate(values):
            physical = unit_to_physical(values)
            return physical, model(physical, indices)

        parameters, loss = adam_search(evaluate, start, initial, steps, device)
    elif method == "SCE-UA":

        def objective(values, rows):
            physical = unit_to_physical(values).astype("float32")
            with torch.no_grad():
                loss = model(torch.as_tensor(physical, device=device), indices[rows])
            return loss.cpu().numpy().astype(float)

        best, loss, _, _ = search(objective, unit, seed=SCE_SEED, max_evaluations=max_evaluations)
        parameters = unit_to_physical(best)
    else:
        raise ValueError("method must be 'Adam' or 'SCE-UA'")
    return parameter_frame(model.cell_ids[indices], parameters, loss)


def local_control(
    surrogate="Sref_full",
    expt_only=False,
    cell_indices=None,
    steps=180,
    group_size=64,
    device="cpu",
):
    """Repeat the Adam search from saved starts for the two local controls.

    surrogate="Sref_full" optimizes all five parameters through S_ref-full.
    surrogate="SC_A3" with expt_only=True changes expt only and keeps the other four
    parameters at the best sampled vector of each cell.
    """
    data = np.load(INPUT / "local_start_vectors.npz")
    cell_ids, unit, baseline = data["cell_id"], data["unit"], data["baseline"]
    indices = np.arange(len(cell_ids)) if cell_indices is None else np.asarray(cell_indices, int)
    model = load_surrogate(surrogate).to(device)
    low, high = BOUNDS[4].tolist()
    frames = []
    for first in range(0, len(indices), group_size):
        group = indices[first : first + group_size]
        fixed = torch.as_tensor(baseline[group], dtype=torch.float32, device=device)

        def evaluate(values):
            if expt_only:
                physical = fixed[None].expand(4, -1, -1).clone()
                physical[..., 4] = low + (high - low) * values
            else:
                physical = unit_to_physical(values)
            if surrogate.startswith("Sref"):
                loss = model(physical.reshape(-1, 5), np.tile(group, 4)).reshape(4, len(group))
            else:
                loss = model(physical, group)
            return physical, loss

        start = unit[:, group, 4] if expt_only else unit[:, group]
        parameters, loss = adam_search(evaluate, start, baseline[group], steps, device)
        if expt_only:
            parameters[:, :4] = baseline[group, :4]
        frames.append(parameter_frame(cell_ids[group], parameters, loss))
    return pd.concat(frames, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "experiment",
        choices=[
            "primary",
            "dPL_g",
            "dPL_ug",
            "dPL_local",
            "SCE_UA",
            "Sref_full_local",
            "SC_expt_only",
        ],
    )
    parser.add_argument("--seed", type=int, help="mapper seed for primary, dPL_g and dPL_ug")
    parser.add_argument("--device", default="cpu", help="cpu, mps or cuda")
    parser.add_argument("--output", type=Path, help="output CSV")
    args = parser.parse_args()
    name = args.experiment
    if name == "primary":
        frame = fit_primary_mapper(args.seed or 20260933)
    elif name == "dPL_g":
        frame = fit_mapper(0, args.seed or 2026121501, device=args.device)[1]
    elif name == "dPL_ug":
        parts = [
            fit_mapper(k, args.seed or 2026121501, device=args.device)[1] for k in range(1, 11)
        ]
        frame = pd.concat(parts).sort_values("cell_id")
    elif name in ("dPL_local", "SCE_UA"):
        frame = local_search(method="Adam" if name == "dPL_local" else "SCE-UA", device=args.device)
    elif name == "Sref_full_local":
        frame = local_control("Sref_full", device=args.device)
    else:
        frame = local_control("SC_A3", expt_only=True, group_size=1131, device=args.device)
    path = args.output or OUTPUT / f"fields/new_{name}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, float_format="%.17g")
    print(f"Saved {path}; median surrogate NSE {frame.surrogate_nse.median():.4f}")


if __name__ == "__main__":
    main()
