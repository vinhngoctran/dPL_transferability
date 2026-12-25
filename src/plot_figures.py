"""Collect the plotted values in output/plot_data.mat and draw the figures in MATLAB.

Example: python src/plot_figures.py                  (prepare the data and run MATLAB)
         python src/plot_figures.py --prepare-only   (prepare the data only)
"""

import argparse
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import savemat

from analyze_results import load_fields, refinement_by_cell
from common import BOUNDS, INPUT, OUTPUT, PARAMETERS, ROOT, TABLES

SURROGATES = ["SC", "Sref", "Sref-full"]
METHODS = ["SCE_UA", "dPL_local", "dPL_g", "dPL_ug", "SCE_UA_nearest_donor"]
PERIODS = ["calibration", "validation"]
MAP_SEED = 2026121501  # mapper seed shown in the maps
POINT_CELLS = [1376, 442]  # cells shown in Figure 9


def table(name):
    """Read one table from output/tables."""
    path = TABLES / name
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def by_cell(frame, cell_ids):
    """Sort a one-row-per-cell table by the common cell order."""
    return frame.set_index("cell_id").reindex(cell_ids)


def fidelity_data():
    """Figures 3 and 4: surrogate accuracy on sampled parameter vectors."""
    universal = pd.read_csv(INPUT / "universal_sampling_summary.csv").sort_values("n")
    compact = table("sc_fidelity_nse.csv").sort_values("n")
    data = {
        "size_n": universal.n.to_numpy(),
        "universal_train": universal.in_sample_median_nse.to_numpy(),
        "universal_test": universal.out_of_sample_median_nse.to_numpy(),
        "compact_train": compact.training_nse.to_numpy(),
        "compact_test": compact.heldout_nse.to_numpy(),
    }
    points = table("surrogate_fidelity_points.parquet")
    summary = table("surrogate_fidelity_summary.csv").set_index(["split", "method"]).raw_residual_r2
    splits = ["training", "development"]
    for j, method in enumerate(SURROGATES, start=1):
        for split in splits:
            rows = points[(points.method == method) & (points.split == split)]
            data[f"fid_{split}_{j}"] = rows[["direct_vic_nse", "surrogate_nse"]].to_numpy()
    data["fidelity_r2"] = np.array([[summary[split, m] for m in SURROGATES] for split in splits])
    return data


def regional_data(cell_ids):
    """Figures 6-9, S3 and S8: local and regional parameter estimates."""
    scores = table("regional_direct_metrics.csv")
    fields = table("regional_parameter_fields.csv")
    ranks = table("regional_percentile_ranks.csv")
    data = {"illustrated_seed": np.array([MAP_SEED])}
    for j, method in enumerate(METHODS, start=1):
        method_scores = scores[scores.method == method]
        method_ranks = ranks[ranks.method == method]
        for period in PERIODS:
            rows = method_scores[method_scores.period == period]
            data[f"skill_{j}_{period}"] = rows.nse.to_numpy()
            data[f"mean_{j}_{period}"] = (
                rows.groupby("cell_id").nse.mean().reindex(cell_ids).to_numpy()
            )
        data[f"rank_{j}"] = method_ranks.percentile.to_numpy()
        median_rank = method_ranks.groupby("cell_id").percentile.median()
        data[f"rank_map_{j}"] = median_rank.reindex(cell_ids).to_numpy()

        # Values of the single field shown in the maps and at the two example cells.
        seed = MAP_SEED if method in ("dPL_g", "dPL_ug") else 0
        shown = method_scores[
            (method_scores.seed == seed) & (method_scores.period == "calibration")
        ]
        field = fields[(fields.method == method) & (fields.seed == seed)]
        data[f"illustrated_nse_{j}"] = by_cell(shown, cell_ids).nse.to_numpy()
        rank = by_cell(method_ranks[method_ranks.seed == seed], cell_ids)
        data[f"illustrated_rank_{j}"] = rank.percentile.to_numpy()
        data[f"illustrated_parameters_{j}"] = by_cell(field, cell_ids)[PARAMETERS].to_numpy()

    mapped = ["SCE_UA", "dPL_g", "dPL_ug"]
    for k, method in enumerate(mapped, start=1):
        j = METHODS.index(method) + 1
        data[f"parameters_{k}"] = data[f"illustrated_parameters_{j}"]
        data[f"point_nse_{k}"] = data[f"illustrated_nse_{j}"]
    moran = (
        table("regional_morans_I.csv").groupby(["parameter", "method"]).morans_I.mean().unstack()
    )
    data["moran"] = moran.loc[PARAMETERS, mapped].to_numpy()
    return data


def primary_data():
    """Figures S1, S4, S5 and S6: main surrogate comparison and diagnostics."""
    near = table("near_optimum_by_cell.csv")
    pairs = table("primary_transfer_pairs.csv")
    scores = table("primary_direct_metrics.csv")
    region = table("parameter_region_pairs.parquet")
    near_columns = ["best_decile_mae_nse", "best_decile_spearman", "best_decile_signed_error"]
    data = {}
    for j, method in enumerate(SURROGATES, start=1):
        data[f"near_{j}"] = near.loc[near.method == method, near_columns].to_numpy()
        rows = pairs[pairs.method == method]
        data[f"primary_gap_{j}"] = rows.absolute_nse_gap.to_numpy()
        data[f"primary_bounded_{j}"] = rows.bounded_gap.to_numpy()
        for period in PERIODS:
            rows = scores[(scores.method == method) & (scores.period == period)]
            data[f"primary_{j}_{period}"] = rows.nse.to_numpy()
    region_columns = ["nearest_training_distance", "expt", "Dsmax", "absolute_nse_gap"]
    for j, method in enumerate(["SC", "dPL_local", "SCE_UA"], start=1):
        data[f"region_{j}"] = region.loc[region.method == method, region_columns].to_numpy()
    data["history_gap"] = table("refinement_history.csv").median_gap.to_numpy()
    return data


def transfer_data():
    """Figure 5: transfer of the optimized parameters and effect of the refinement."""
    pairs = table("primary_transfer_pairs.csv")
    summary = table("primary_transfer_summary.csv").set_index("method").loc[SURROGATES]
    data = {"transfer_r2": summary.residual_r2.to_numpy()}
    data["transfer_gap"] = summary.median_nse_gap.to_numpy()
    for j, method in enumerate(SURROGATES, start=1):
        rows = pairs[pairs.method == method]
        data[f"transfer_{j}"] = rows[["surrogate_nse", "direct_vic_nse"]].to_numpy()
    controls = table("control_summary.csv").set_index("method").median_gap
    unrefined = [controls["SC_control"], controls["Sshared_C"], summary.median_nse_gap["Sref-full"]]
    data["unrefined_gap"] = np.array(unrefined)
    cells = refinement_by_cell(load_fields())
    models = ["SC_A3", "SC_base", "Sshared_C", "Sref_full"]
    main = cells[cells.method == "SC"]
    data["refinement_error"] = main[[f"error_{name}" for name in models]].to_numpy()
    for j, method in enumerate(["SC", "dPL_g", "dPL_ug", "dPL_local", "SCE_UA"], start=1):
        rows = cells[cells.method == method]
        data[f"refinement_distance_{j}"] = rows[["refinement_distance", "gap"]].to_numpy()
    return data


def control_data(cell_ids):
    """Figure S9: independent test, capacity control and local controls."""
    test = table("independent_test_cell_diagnostics.csv")
    test = test[test.subset == "all_100"].pivot(index="cell_id", columns="method", values="mae_nse")
    pairs = table("control_transfer_pairs.csv")

    def method_rows(name):
        return pairs[pairs.method == name].set_index(["seed", "cell_id"]).sort_index()

    single = method_rows("SC_control")
    shared = method_rows("Sshared_C").reindex(single.index)
    local = by_cell(pairs[pairs.method == "dPL_local"], cell_ids)
    reference = by_cell(pairs[pairs.method == "Sref_full_local"], cell_ids)
    expt_only = by_cell(pairs[pairs.method == "SC_expt_only"], cell_ids)
    models = ["SC_A3", "Sref", "Sref_full", "SC_control", "Sshared_C"]
    return {
        "extra_test_mae": test.reindex(cell_ids)[models].to_numpy(),
        "extra_capacity_gap": np.column_stack([single.absolute_nse_gap, shared.absolute_nse_gap]),
        "extra_local_gap": np.column_stack([local.absolute_nse_gap, reference.absolute_nse_gap]),
        "extra_reduced_pair": np.column_stack([local.nse, expt_only.nse]),
    }


def prepare():
    """Write all plotted values to output/plot_data.mat."""
    cells = pd.read_csv(INPUT / "cells.csv").sort_values("cell_id")
    cell_ids = cells.cell_id.to_numpy()
    ensemble = np.load(INPUT / "ensemble.npz")
    attributes = by_cell(table("attributes_2015_2019.csv"), cell_ids)
    data = {
        "cell_id": cell_ids,
        "lon": cells.longitude.to_numpy(),
        "lat": cells.latitude.to_numpy(),
        "bounds": BOUNDS,
        "point_ids": np.array(POINT_CELLS),
        "prior_parameters": ensemble["parameters"].astype("float32"),
        "prior_nse": ensemble["calibration_nse"].astype("float32"),
        "NDVI": attributes.NDVI.to_numpy(),
        "LAI": attributes.LAI.to_numpy(),
    }
    masks = np.load(INPUT / "attributes.npz")
    for fold in (1, 5):  # 0 training, 1 buffer, 2 withheld
        mask = np.ones(len(cell_ids))
        mask[masks[f"train_{fold}"]] = 0
        mask[masks[f"test_{fold}"]] = 2
        data[f"mask_{fold}"] = mask
    folds = np.zeros(len(cell_ids))
    for fold in range(1, 11):
        folds[masks[f"test_{fold}"]] = fold
    data["folds"] = folds
    data.update(fidelity_data())
    data.update(regional_data(cell_ids))
    data.update(primary_data())
    data.update(transfer_data())
    data.update(control_data(cell_ids))
    path = OUTPUT / "plot_data.mat"
    savemat(path, data, do_compression=True, oned_as="column")
    return path


def find_matlab():
    """Look for MATLAB on the path and in the macOS application folder."""
    found = shutil.which("matlab")
    if found:
        return found
    installed = sorted(Path("/Applications").glob("MATLAB*.app/bin/matlab"))
    return str(installed[-1]) if installed else None


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--which", default="all", choices=["all", "main", "regional", "controls"])
    parser.add_argument("--matlab", help="path to the MATLAB program")
    args = parser.parse_args()
    print("Prepared", prepare())
    if args.prepare_only:
        return
    matlab = args.matlab or find_matlab()
    if not matlab:
        raise SystemExit("MATLAB was not found. Use --matlab /path/to/matlab.")
    source = str(ROOT / "src").replace("'", "''")
    command = f"addpath('{source}'); plot_figures('{args.which}')"
    subprocess.run([matlab, "-batch", command], check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
