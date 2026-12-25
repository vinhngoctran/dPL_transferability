"""Train the surrogate models on sampled VIC runs.

train_sc        S_C, one small network per grid cell (before targeted refinement)
train_shared    capacity control, one shared network for all cells
train_sequence  universal LSTM surrogate (needs the external VIC training sequences)

Example: python src/train_surrogates.py sc --samples 2000 --device mps
"""

import argparse
import math
from pathlib import Path

import numpy as np
import torch

from common import BOUNDS, INPUT, OUTPUT, log_loss
from models import SC_LAYERS, SequenceEmulator, SharedObjective, TrainableBank

INITIAL_SEED = 20260904 + 300000  # plus the cell ID
BATCH_SEED = 2026121518
SHARED_SEED = 2026121702
ROWS_PER_UPDATE = 128
CELLS_PER_GROUP = 128


def training_arrays(samples):
    """Return scaled parameters, standardized log losses and their scalers.

    The first 2,000 sampled vectors are for training. Rows 2,001-2,200 are
    development vectors and are never used here.
    """
    if not 1 <= samples <= 2000:
        raise ValueError("samples must be between 1 and 2000")
    data = np.load(INPUT / "ensemble.npz")
    scalers = {
        "input_mean": BOUNDS.mean(axis=1),
        "input_scale": np.diff(BOUNDS, axis=1).ravel() / 2,
    }
    target = log_loss(data["calibration_nse"][:samples])
    scalers["target_logj_mean"] = target.mean(axis=0)
    scale = target.std(axis=0)
    scale[scale < 1e-8] = 1
    scalers["target_logj_scale"] = scale
    x = (data["parameters"][:samples] - scalers["input_mean"]) / scalers["input_scale"]
    y = (target - scalers["target_logj_mean"]) / scale
    return data["cell_id"], x.astype("float32"), y.astype("float32"), scalers


def row_schedule(samples, updates):
    """Return the sampled rows of every update, cycling through shuffled rows."""
    count = min(samples, ROWS_PER_UPDATE)
    rng = np.random.default_rng(BATCH_SEED)
    cycles = math.ceil(updates * count / samples)
    order = np.concatenate([rng.permutation(samples) for _ in range(cycles)])
    return order[: updates * count].reshape(updates, count)


def optimize(model, predict, x, y, updates):
    """Minimize the mean squared error of each cell, summed over cells."""
    device = next(model.parameters()).device
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    x, y = torch.as_tensor(x, device=device), torch.as_tensor(y, device=device)
    for step, rows in enumerate(row_schedule(len(x), updates)):
        optimizer.zero_grad(set_to_none=True)
        loss = ((predict(x[rows]) - y[rows]) ** 2).mean(dim=0).sum()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at update {step}")
        loss.backward()
        optimizer.step()


def save_checkpoint(path, state, cell_ids, scalers, **notes):
    """Save weights, cell IDs and scalers in the layout read by models.py."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {"model_state": state, "cell_ids": torch.as_tensor(cell_ids), "notes": notes}
    checkpoint.update({name: torch.as_tensor(value) for name, value in scalers.items()})
    torch.save(checkpoint, path)
    return path


def train_sc(samples=2000, cell_indices=None, updates=6000, device="cpu", destination=None):
    """Fit independent networks for the selected cells (all cells by default)."""
    cell_ids, x, y, scalers = training_arrays(samples)
    indices = np.arange(len(cell_ids)) if cell_indices is None else np.asarray(cell_indices, int)
    parts = []
    for start in range(0, len(indices), CELLS_PER_GROUP):
        group = indices[start : start + CELLS_PER_GROUP]
        bank = TrainableBank.initialize(cell_ids[group], INITIAL_SEED).to(device)
        optimize(bank, bank, x, y[:, group], updates)
        parts.append(bank.state())
    state = {name: torch.cat([part[name] for part in parts]) for name in parts[0]}
    for name in ("target_logj_mean", "target_logj_scale"):
        scalers[name] = scalers[name][indices]
    return save_checkpoint(
        destination or OUTPUT / f"models/new_SC_n{samples}.pt",
        state,
        cell_ids[indices],
        scalers,
        architecture=SC_LAYERS,
        samples=samples,
        updates=updates,
    )


def train_shared(updates=6000, device="cpu", destination=None):
    """Fit the shared-network control with the same data, rows and updates as S_C."""
    cell_ids, x, y, scalers = training_arrays(2000)
    torch.manual_seed(SHARED_SEED)
    if str(device) == "mps":
        torch.mps.manual_seed(SHARED_SEED)
    model = SharedObjective().to(device)
    for name, value in scalers.items():
        getattr(model, name).copy_(torch.as_tensor(value, dtype=torch.float32, device=device))
    optimize(model, model.standardized_all, x, y, updates)
    state = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    return save_checkpoint(
        destination or OUTPUT / "models/new_Shared_control.pt",
        state,
        cell_ids,
        scalers,
        updates=updates,
    )


def train_sequence(
    features,
    targets,
    hidden=128,
    layers=1,
    updates=3000,
    batch=16,
    learning_rate=5e-4,
    weight_decay=1e-5,
    seed=20260903,
    device="cpu",
):
    """Fit an LSTM surrogate to standardized sequences.

    features: [examples, days, 20], targets: [examples, days]. The full training
    sequences come from the 2,200-member VIC ensemble (about 18 GB), which is not
    part of this repository.
    """
    torch.manual_seed(seed)
    model = SequenceEmulator(hidden, layers).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    rng = np.random.default_rng(seed)
    for _ in range(updates):
        rows = rng.integers(0, len(features), batch)
        x = torch.as_tensor(features[rows], device=device)
        y = torch.as_tensor(targets[rows], device=device)
        optimizer.zero_grad(set_to_none=True)
        loss = ((model(x) - y) ** 2).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    return model.cpu()


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("model", choices=["sc", "shared"])
    parser.add_argument("--samples", type=int, default=2000, help="training vectors for S_C")
    parser.add_argument("--updates", type=int, default=6000)
    parser.add_argument("--device", default="cpu", help="cpu, mps or cuda")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.model == "sc":
        path = train_sc(
            args.samples, updates=args.updates, device=args.device, destination=args.output
        )
    else:
        path = train_shared(args.updates, args.device, args.output)
    print("Saved", path)


if __name__ == "__main__":
    main()
