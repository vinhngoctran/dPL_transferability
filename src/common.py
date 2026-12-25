"""Paths, parameter definitions and small helpers shared by all modules."""

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "input"
OUTPUT = ROOT / "output"
TABLES = OUTPUT / "tables"
FIGURES = ROOT / "figure"

# Five static VIC parameters and their sampling ranges (Ws must exceed Ds).
PARAMETERS = ["infilt", "Dsmax", "Ds", "Ws", "expt"]
BOUNDS = np.array([[0.001, 0.999], [0.1, 50.0], [0.001, 0.999], [0.2, 0.999], [3.0, 30.0]])
CONSTRAINT_MARGIN = 1e-6

# Offset in the scalar surrogate target log(1 - NSE + EPSILON).
EPSILON = 1e-4

CALIBRATION_START = np.datetime64("2015-04-01")
VALIDATION_START = np.datetime64("2020-01-01")


def sha256(path):
    """Return the SHA-256 hash of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    """Write a JSON file and create its folder when needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def normalize(parameters):
    """Scale physical parameters to [0, 1] with the sampling ranges."""
    return (np.asarray(parameters, dtype=float) - BOUNDS[:, 0]) / np.diff(BOUNDS, axis=1).ravel()


def bounded_nse(nse):
    """Map NSE from (-inf, 1] to (0, 1] with B(NSE) = 1 / (2 - NSE)."""
    return 1 / (2 - np.asarray(nse, dtype=float))


def log_loss(nse):
    """Scalar surrogate target log(1 - NSE + EPSILON)."""
    return np.log(np.maximum(1 - np.asarray(nse, dtype=float), 0) + EPSILON)


def nse_from_log_loss(value):
    """Invert the scalar surrogate target."""
    loss = np.exp(np.clip(np.asarray(value, dtype=float), -20, 30)) - EPSILON
    return 1 - np.maximum(loss, 0)


def moisture_scores(simulated, observed):
    """NSE and RMSE of each cell for arrays shaped [days, cells]."""
    simulated = np.asarray(simulated, dtype=float)
    observed = np.asarray(observed, dtype=float)
    squared_error = np.sum((simulated - observed) ** 2, axis=0)
    variance = np.sum((observed - observed.mean(axis=0)) ** 2, axis=0)
    return 1 - squared_error / variance, np.sqrt(squared_error / len(observed))


def period_masks(dates):
    """Return the calibration (2015-2019) and validation (2020-2021) day masks."""
    dates = np.asarray(dates).astype("datetime64[D]")
    return {"calibration": dates < VALIDATION_START, "validation": dates >= VALIDATION_START}
