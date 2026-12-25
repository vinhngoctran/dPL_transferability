"""Recompute the summary statistics of the paper from fields and direct VIC scores.

transfer gap      |NSE predicted by the surrogate - NSE of VIC| at the same parameters
residual R2       1 - sum of squared gaps / variance of the VIC NSE values
block contrast    difference in mean gap between surrogates over ten spatial blocks
percentile rank   position of a VIC score among the 2,200 sampled runs of the same cell
Moran's I         spatial autocorrelation of each parameter with queen neighbors
search region     distance to the nearest training vector and closeness to the bounds
independent test  surrogate errors for 100 parameter vectors not used in any fit
refinement effect errors of refined and unrefined surrogates at the same parameter fields

Example: python src/analyze_results.py       (tables go to output/analysis)
"""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from scipy.stats import rankdata

from common import (
    INPUT,
    OUTPUT,
    PARAMETERS,
    ROOT,
    TABLES,
    bounded_nse,
    normalize,
    nse_from_log_loss,
)

BOOTSTRAP_SEED = 2026121506
TEST_MODELS = ["SC_A3", "Sref", "Sref_full", "SC_control", "Sshared_C"]
EFFECT_MODELS = ["SC_A3", "SC_base", "SC_control", "Sshared_C", "Sref_full"]


def read_csv(path, **options):
    """Read a CSV without losing the last digit of the stored numbers."""
    return pd.read_csv(path, float_precision="round_trip", **options)


def load_fields():
    """Join every parameter field with its surrogate and direct VIC scores."""
    scores = read_csv(TABLES / "direct_scores.csv")
    scores = scores.pivot(index=["method", "seed", "cell_id"], columns="period", values="nse")
    scores = scores.rename(columns={"calibration": "vic_nse", "validation": "vic_nse_later"})
    frames = []
    for run in read_csv(TABLES / "trajectory_index.csv").itertuples():
        field = read_csv(ROOT / run.field)[["cell_id", *PARAMETERS, "surrogate_nse"]]
        field.insert(0, "seed", run.seed)
        field.insert(0, "method", run.method)
        field.insert(0, "experiment", run.experiment)
        frames.append(field)
    data = pd.concat(frames, ignore_index=True)
    data = data.merge(scores.reset_index(), on=["method", "seed", "cell_id"], validate="one_to_one")
    data["gap"] = (data.surrogate_nse - data.vic_nse).abs()
    data["bounded_gap"] = np.abs(bounded_nse(data.surrogate_nse) - bounded_nse(data.vic_nse))
    return data


def residual_r2(observed, predicted):
    """1 - residual sum of squares / total sum of squares around the 1:1 line."""
    residual = np.sum((predicted - observed) ** 2)
    return float(1 - residual / np.sum((observed - observed.mean()) ** 2))


def transfer_summary(data):
    """Transfer gap and direct VIC skill of each method."""
    rows = []
    for (experiment, method), group in data.groupby(["experiment", "method"], sort=False):
        paired = group.dropna(subset=["surrogate_nse"])
        row = {
            "experiment": experiment,
            "method": method,
            "seeds": group.seed.nunique(),
            "pairs": len(group),
        }
        if len(paired):
            row["residual_r2"] = residual_r2(
                paired.vic_nse.to_numpy(), paired.surrogate_nse.to_numpy()
            )
            row["median_gap"] = paired.gap.median()
            row["p90_gap"] = paired.gap.quantile(0.9)
            row["maximum_gap"] = paired.gap.max()
            row["median_bounded_gap"] = paired.bounded_gap.median()
        row["median_vic_nse_calibration"] = group.vic_nse.median()
        row["median_vic_nse_validation"] = group.vic_nse_later.median()
        row["positive_fraction_calibration"] = (group.vic_nse > 0).mean()
        rows.append(row)
    return pd.DataFrame(rows)


def block_contrasts(data):
    """Mean gap difference from S_C over spatial blocks, with a paired block bootstrap."""
    cells = pd.read_csv(INPUT / "cells.csv")[["cell_id", "spatial_block"]]
    primary = data[data.experiment == "primary"].merge(cells, on="cell_id")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    rows = []
    for endpoint in ("gap", "bounded_gap"):
        by_cell = primary.groupby(["method", "cell_id", "spatial_block"])[endpoint].mean()
        by_block = by_cell.groupby(["method", "spatial_block"]).mean().unstack(0)
        for method in ("Sref", "Sref-full"):
            difference = (by_block[method] - by_block["SC"]).to_numpy()
            draws = difference[rng.integers(0, 10, (20000, 10))].mean(axis=1)
            low, high = np.quantile(draws, [0.025, 0.975])
            rows.append(
                {
                    "endpoint": endpoint,
                    "comparison": f"{method} - SC",
                    "mean_difference": difference.mean(),
                    "ci_low": low,
                    "ci_high": high,
                    "blocks_with_smaller_SC_gap": int(np.sum(difference > 0)),
                }
            )
    return pd.DataFrame(rows)


def percentile_ranks(data):
    """Rank regional and local VIC scores among the 2,200 sampled runs of each cell."""
    ensemble = np.load(INPUT / "ensemble.npz")
    sampled = np.sort(ensemble["calibration_nse"], axis=0)
    column = {cell: j for j, cell in enumerate(ensemble["cell_id"])}
    regional = data[data.experiment == "regional"].copy()
    regional["percentile"] = [
        100 * np.searchsorted(sampled[:, column[cell]], value, side="right") / len(sampled)
        for cell, value in zip(regional.cell_id, regional.vic_nse)
    ]
    groups = regional.groupby("method").percentile
    return pd.DataFrame(
        {
            "median_percentile": groups.median(),
            "fraction_above_95": groups.apply(lambda x: (x > 95).mean()),
            "fraction_below_50": groups.apply(lambda x: (x < 50).mean()),
        }
    ).reset_index()


def morans_i(data):
    """Moran's I of each regional parameter field on the 0.05-degree grid."""
    cells = pd.read_csv(INPUT / "cells.csv")
    grid = cells[["lattice_row", "lattice_column"]].to_numpy()
    pairs = cKDTree(grid).query_pairs(1.415, output_type="ndarray")
    rows, columns = np.r_[pairs[:, 0], pairs[:, 1]], np.r_[pairs[:, 1], pairs[:, 0]]
    weights = csr_matrix((np.ones(len(rows)), (rows, columns)), shape=(len(cells),) * 2)
    weights = weights.multiply(1 / np.asarray(weights.sum(axis=1))).tocsr()
    results = []
    for (method, seed), field in data[data.experiment == "regional"].groupby(["method", "seed"]):
        field = field.set_index("cell_id").loc[cells.cell_id]
        for name in PARAMETERS:
            z = field[name].to_numpy() - field[name].mean()
            results.append(
                {
                    "method": method,
                    "seed": seed,
                    "parameter": name,
                    "morans_I": z @ (weights @ z) / (z @ z),
                }
            )
    return pd.DataFrame(results)


def search_region(data):
    """Distance to the training vectors and closeness to the parameter bounds."""
    training = normalize(np.load(INPUT / "ensemble.npz")["parameters"][:2000])
    unit = normalize(data[PARAMETERS])
    table = data[["experiment", "method", "seed", "cell_id", "gap"]].copy()
    table["training_distance"] = cKDTree(training).query(unit)[0]
    table["near_any_bound"] = (np.minimum(unit, 1 - unit) <= 0.05).any(axis=1)
    table["expt_near_upper_bound"] = unit[:, 4] >= 0.95
    groups = table.groupby(["experiment", "method"], sort=False)
    columns = ["near_any_bound", "expt_near_upper_bound"]
    summary = groups[columns].mean()
    summary.insert(0, "median_training_distance", groups.training_distance.median())
    return summary.reset_index()


def rank_correlation(x, y):
    """Spearman correlation of each column."""
    a, b = rankdata(x, axis=0), rankdata(y, axis=0)
    a, b = a - a.mean(axis=0), b - b.mean(axis=0)
    scale = np.sqrt((a * a).sum(axis=0) * (b * b).sum(axis=0))
    return np.divide((a * b).sum(axis=0), scale, out=np.full(x.shape[1], np.nan), where=scale > 0)


def independent_test():
    """Surrogate errors for the 100 test vectors and for the ten best VIC runs per cell."""
    data = np.load(TABLES / "independent_test_predictions.npz")
    vic = data["vic_nse_calibration"]
    best = np.argsort(vic, axis=0)[-10:]
    rows = []
    for name in TEST_MODELS:
        predicted = nse_from_log_loss(data[f"logj_{name}"])
        error = predicted - vic
        best_error = np.take_along_axis(error, best, axis=0)
        best_rank = rank_correlation(
            np.take_along_axis(predicted, best, axis=0), np.take_along_axis(vic, best, axis=0)
        )
        rows.append(
            {
                "model": name,
                "residual_r2": residual_r2(vic, predicted),
                "median_cell_error": np.median(np.abs(error).mean(axis=0)),
                "median_cell_rank_correlation": np.nanmedian(rank_correlation(predicted, vic)),
                "best10_median_cell_error": np.median(np.abs(best_error).mean(axis=0)),
                "best10_median_cell_rank_correlation": np.nanmedian(best_rank),
            }
        )
    return pd.DataFrame(rows)


def refinement_rounds(data):
    """Median gap of the fields fitted before each refit and with the final bank."""
    earlier = np.load(INPUT / "refinement_fields.npz")
    gap = np.abs(earlier["surrogate_nse"] - earlier["vic_nse"])
    rows = [
        {
            "round": name,
            "seeds": int(np.sum(earlier["round"] == name)),
            "median_gap": np.median(gap[earlier["round"] == name]),
        }
        for name in ("base", "A1", "A2")
    ]
    final = data[(data.experiment == "primary") & (data.method == "SC")]
    rows.append({"round": "A3", "seeds": final.seed.nunique(), "median_gap": final.gap.median()})
    return pd.DataFrame(rows)


def refinement_by_cell(data):
    """Errors of several surrogates at the same fields, and distances to the training data.

    The fields were estimated through the refined S_C (SC, dPL_g, dPL_ug, dPL_local, SCE_UA) or
    through surrogates without refinement (SC_control, Sshared_C, Sref-full). Distances use the
    scaled parameters.
    """
    saved = np.load(TABLES / "refinement_effect_predictions.npz")
    earlier = np.load(INPUT / "refinement_fields.npz")
    sampled = cKDTree(normalize(np.load(INPUT / "ensemble.npz")["parameters"][:2000]))
    earlier_runs = normalize(earlier["parameters"])
    scored = data.set_index(["method", "seed", "cell_id"]).sort_index()
    frames = []
    for i, (method, seed) in enumerate(zip(saved["method"], saved["seed"])):
        field = scored.loc[(method, seed)].loc[saved["cell_id"]]
        unit = normalize(field[PARAMETERS])
        frame = pd.DataFrame({"method": method, "seed": seed, "cell_id": saved["cell_id"]})
        frame["gap"] = field.gap.to_numpy()
        for name in EFFECT_MODELS:
            predicted = nse_from_log_loss(saved[f"logj_{name}"][i])
            frame[f"error_{name}"] = np.abs(predicted - field.vic_nse.to_numpy())
            frame[f"overestimated_{name}"] = predicted > field.vic_nse.to_numpy()
        frame["refinement_distance"] = np.linalg.norm(earlier_runs - unit, axis=2).min(axis=0)
        frame["sample_distance"] = sampled.query(unit)[0]
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def refinement_effect(data):
    """Median of each quantity of refinement_by_cell for each method."""
    table = refinement_by_cell(data)
    groups = table.groupby("method", sort=False)
    medians = [f"error_{name}" for name in EFFECT_MODELS]
    summary = groups[[*medians, "refinement_distance", "sample_distance"]].median()
    summary.insert(0, "pairs", groups.size())
    summary["overestimated_by_SC_A3"] = groups.overestimated_SC_A3.mean()
    return summary.reset_index()


def all_tables():
    """Return every recomputed table by name."""
    data = load_fields()
    return {
        "transfer_summary": transfer_summary(data),
        "refinement_rounds": refinement_rounds(data),
        "refinement_effect": refinement_effect(data),
        "block_contrasts": block_contrasts(data),
        "percentile_ranks": percentile_ranks(data),
        "morans_I": morans_i(data),
        "search_region": search_region(data),
        "independent_test": independent_test(),
    }


def main():
    folder = OUTPUT / "analysis"
    folder.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200, "display.max_columns", 20, "display.precision", 4)
    for name, table in all_tables().items():
        table.to_csv(folder / f"{name}.csv", index=False)
        if name != "morans_I":
            print(f"\n{name}\n{table.to_string(index=False)}")
    print(f"\nSaved to {folder.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
