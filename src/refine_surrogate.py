"""Targeted refinement of S_C near the parameters found by dPL.

Broad sampling alone leaves S_C inaccurate where the parameter optimizer ends up.
Refinement repeats four steps:

1. fit dPL parameter fields through the current S_C;
2. run VIC with those fields;
3. add the fields and their VIC scores to the training data of S_C;
4. refit S_C, always starting from the same unrefined bank (SC_base.pt).

The study used three rounds (A1-A3). Each round was tested with new dPL fields that
the refit had not seen. This module repeats the last refit (A3), which used 11 earlier
fields: five from the base bank, three from round A1 and three from round A2.

Example: python src/refine_surrogate.py --device mps --compare
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from common import INPUT, OUTPUT, log_loss
from models import TrainableBank, load_checkpoint
from train_surrogates import save_checkpoint

BATCH_SEED = 20260904
CELLS_PER_GROUP = 64
ROWS_PER_UPDATE = 256
LEARNING_RATE = 1e-4
TETHER_WEIGHT = 1e-6
GRADIENT_CLIP = 5.0


def sampled_rows(update, total, key):
    """Return the sampled rows of one update from a reproducible random stream."""
    digest = hashlib.sha256(f"{BATCH_SEED}|{key}|{update}".encode()).hexdigest()
    rng = np.random.default_rng(int(digest[:8], 16))
    return rng.choice(total, size=min(ROWS_PER_UPDATE, total), replace=False)


def refine_group(state, indices, sampled, fields, updates, field_weight, key, device):
    """Refit one group of cells.

    sampled and fields are (inputs, targets) pairs in the scaled units of the base bank.
    The loss is the error on sampled vectors, plus field_weight times the error on the
    dPL fields, plus a weak penalty on the distance from the initial weights.
    """
    bank = TrainableBank.from_state(state, indices).to(device)
    initial = [parameter.detach().clone() for parameter in bank.parameters()]
    optimizer = torch.optim.Adam(bank.parameters(), lr=LEARNING_RATE)
    field_x, field_y = (torch.as_tensor(value, device=device) for value in fields)
    for update in range(updates):
        rows = sampled_rows(update, len(sampled[0]), key)
        x, y = (torch.as_tensor(value[rows], device=device) for value in sampled)
        optimizer.zero_grad(set_to_none=True)
        sampled_error = torch.mean((bank(x) - y) ** 2)
        field_error = torch.mean((bank(field_x) - field_y) ** 2)
        distance = torch.stack(
            [torch.mean((p - p0) ** 2) for p, p0 in zip(bank.parameters(), initial)]
        ).mean()
        loss = sampled_error + field_weight * field_error + TETHER_WEIGHT * distance
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite refinement loss at update {update}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(bank.parameters(), GRADIENT_CLIP)
        optimizer.step()
    return bank.state()


def refine_sc(
    base=INPUT / "models/SC_base.pt",
    rounds=("base", "A1", "A2"),
    field_weight=50.0,
    updates=2000,
    cell_indices=None,
    device="cpu",
    destination=None,
):
    """Refit S_C with the dPL fields of the selected rounds and save the new bank.

    The default settings are those of round A3. They were chosen from six candidates by
    leaving out one earlier round at a time (output/tables/refinement_selection.csv).
    """
    bank = load_checkpoint(base)
    ensemble = np.load(INPUT / "ensemble.npz")
    extra = np.load(INPUT / "refinement_fields.npz")
    cell_ids = np.asarray(bank["cell_ids"])
    if not (
        np.array_equal(cell_ids, ensemble["cell_id"]) and np.array_equal(cell_ids, extra["cell_id"])
    ):
        raise ValueError("Cell order differs between the bank and the training data")
    scalers = {
        name: np.asarray(bank[name], dtype=float)
        for name in ("input_mean", "input_scale", "target_logj_mean", "target_logj_scale")
    }
    keep = np.isin(extra["round"], list(rounds))

    def scale_inputs(parameters):
        return ((parameters - scalers["input_mean"]) / scalers["input_scale"]).astype("float32")

    def scale_targets(nse, group):
        mean, scale = scalers["target_logj_mean"][group], scalers["target_logj_scale"][group]
        return ((log_loss(nse) - mean) / scale).astype("float32")

    sampled_x = scale_inputs(ensemble["parameters"][:2000].astype(float))
    indices = np.arange(len(cell_ids)) if cell_indices is None else np.asarray(cell_indices, int)
    state = {name: torch.as_tensor(value).clone() for name, value in bank["model_state"].items()}
    groups = [
        np.arange(first, min(first + CELLS_PER_GROUP, len(cell_ids)))
        for first in range(0, len(cell_ids), CELLS_PER_GROUP)
    ]
    for number, group in enumerate(groups):
        if not np.isin(group, indices).any():
            continue
        new = refine_group(
            bank["model_state"],
            group,
            (sampled_x, scale_targets(ensemble["calibration_nse"][:2000][:, group], group)),
            (
                scale_inputs(extra["parameters"][keep][:, group]),
                scale_targets(extra["vic_nse"][keep][:, group], group),
            ),
            updates,
            field_weight,
            str(extra["batch_key"][number]),
            device,
        )
        for name, value in new.items():
            state[name][group] = value
        print(f"Refined cells {group[-1] + 1}/{len(cell_ids)}", flush=True)
    return save_checkpoint(
        destination or OUTPUT / "models/new_SC_A3.pt",
        state,
        cell_ids,
        scalers,
        rounds=list(rounds),
        field_weight=field_weight,
        updates=updates,
    )


def compare_banks(first, second):
    """Return the largest absolute weight difference between two saved banks."""
    a, b = load_checkpoint(first)["model_state"], load_checkpoint(second)["model_state"]
    return max(float((a[name] - b[name]).abs().max()) for name in a)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--device", default="cpu", help="cpu, mps or cuda")
    parser.add_argument("--updates", type=int, default=2000)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--compare", action="store_true", help="compare with input/models/SC_A3.pt")
    args = parser.parse_args()
    path = refine_sc(updates=args.updates, device=args.device, destination=args.output)
    print("Saved", path)
    if args.compare:
        print("Largest weight difference:", compare_banks(path, INPUT / "models/SC_A3.pt"))


if __name__ == "__main__":
    main()
