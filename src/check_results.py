"""Check the repository: scores, mappers, surrogate predictions and summary tables.

Each check reads the stored results, recomputes them and stops on a mismatch. Checks
that need a file that is not included in the repository are skipped with a message
(see "Not included" in the README). VIC itself is not needed.

Example: python src/check_results.py
         python src/check_results.py --lstm --device mps   (also repeats the LSTM surrogates)
"""

import argparse

import numpy as np
import torch

from analyze_results import all_tables, read_csv
from common import (
    CALIBRATION_START,
    INPUT,
    OUTPUT,
    PARAMETERS,
    ROOT,
    TABLES,
    moisture_scores,
    normalize,
    period_masks,
    sha256,
)
from models import ParameterMapper, load_checkpoint, load_surrogate

TEST_MODELS = {  # label in the prediction files: checkpoint in input/models
    "SC_A3": "SC_A3",
    "SC_base": "SC_base",
    "SC_control": "SC_n2000",
    "Sshared_C": "Shared_control",
    "Sref": "Sref",
    "Sref_full": "Sref_full",
}
LSTM_MODELS = ("Sref", "Sref_full")
SCORE_TOLERANCE = 1e-10
LOSS_TOLERANCE = 5e-4  # different devices round 32-bit networks differently


def require(error, tolerance, label):
    """Stop when an error is not below its tolerance."""
    if not error < tolerance:
        raise AssertionError(f"{label}: difference {error:.3g} is above {tolerance:.1g}")
    return error


def available(*paths):
    """Return False and say what is missing when a file is not included."""
    missing = [path for path in paths if not path.exists()]
    if missing:
        print(f"SKIP  {missing[0].relative_to(ROOT)} is not included in the repository")
    return not missing


def check_trajectories():
    """Recompute NSE and RMSE of the stored VIC trajectories."""
    index = read_csv(TABLES / "trajectory_index.csv")
    if not available(*[ROOT / path for path in index.path]):
        return
    observed = np.load(INPUT / "observations.npy").astype(float)
    scores = read_csv(TABLES / "direct_scores.csv").set_index(["method", "seed", "period"])
    scores = scores.sort_index()
    worst = 0
    for path, runs in index.groupby("path"):
        if sha256(ROOT / path) != runs.sha256.iloc[0]:
            raise AssertionError(f"{path} differs from the recorded file")
        with np.load(ROOT / path) as data:
            dates = data["dates" if "dates" in data else "date_days"].astype("datetime64[D]")
            theta = data["theta" if "theta" in data else "theta_0_1m"][dates >= CALIBRATION_START]
            cell_ids = data["cell_id"]
        for period, mask in period_masks(dates[dates >= CALIBRATION_START]).items():
            nse, rmse = moisture_scores(theta[mask], observed[mask])
            for run in runs.itertuples():
                saved = (
                    scores.loc[(run.method, run.seed, period)].set_index("cell_id").loc[cell_ids]
                )
                worst = max(worst, np.abs(nse - saved.nse).max(), np.abs(rmse - saved.rmse).max())
    require(worst, SCORE_TOLERANCE, "trajectory scores")
    print(f"PASS  {index.path.nunique()} VIC trajectories reproduce the stored scores")


def check_independent_runs():
    """Recompute the scores of the 100 independent VIC runs."""
    path = INPUT / "independent_test.npz"
    if not available(path):
        return
    observed = np.load(INPUT / "observations.npy").astype(float)
    data = np.load(path)
    saved = np.load(TABLES / "independent_test_predictions.npz")
    theta, worst = data["theta"], 0
    for period, mask in period_masks(data["dates"]).items():
        days = np.flatnonzero(mask)
        block = slice(days[0], days[-1] + 1)
        for i in range(len(theta)):
            nse, _ = moisture_scores(theta[i, block], observed[block])
            worst = max(worst, np.abs(nse - saved[f"vic_nse_{period}"][i]).max())
    require(worst, SCORE_TOLERANCE, "independent test scores")
    print("PASS  100 independent VIC runs reproduce the stored scores")


def check_mappers():
    """Repeat the parameter fields of all saved mappers."""
    data = np.load(INPUT / "attributes.npz")
    paths = sorted(
        path for path in (OUTPUT / "models").glob("*.pt") if not path.name.startswith("new_")
    )
    worst = 0
    for path in paths:
        checkpoint = load_checkpoint(path)
        fold = checkpoint["fold"]
        mapper = ParameterMapper().eval()
        mapper.load_state_dict(checkpoint["state_dict"])
        rows = np.ones(len(data["cell_id"]), bool) if fold == 0 else data[f"test_{fold}"]
        with torch.no_grad():
            predicted = mapper(torch.from_numpy(data[f"attributes_{fold}"][rows])).numpy()
        field = read_csv(OUTPUT / "fields" / f"{path.stem.split('_fold')[0]}.csv").set_index(
            "cell_id"
        )
        field = field.loc[data["cell_id"][rows], PARAMETERS].to_numpy()
        worst = max(worst, np.abs(normalize(predicted) - normalize(field)).max())
    require(worst, 2e-5, "mapper output")
    print(f"PASS  {len(paths)} mappers reproduce their parameter fields")


def predict(model, parameters, device, block=128):
    """Evaluate a surrogate for one parameter row per cell."""
    values = []
    with torch.no_grad():
        for first in range(0, len(parameters), block):
            rows = np.arange(first, min(first + block, len(parameters)))
            x = torch.as_tensor(parameters[rows].astype("float32"), device=device)
            values.append(model(x, rows).cpu().numpy())
    return np.concatenate(values)


def check_surrogates(device, lstm):
    """Repeat surrogate scores of the parameter fields and of the independent test."""
    index = read_csv(TABLES / "trajectory_index.csv")
    saved = np.load(TABLES / "independent_test_predictions.npz")
    effect = np.load(TABLES / "refinement_effect_predictions.npz")
    names = sorted({*index.surrogate, "SC_base"}, key=lambda name: (name in LSTM_MODELS, name))
    for name in names:
        if name in LSTM_MODELS and not lstm:
            print(f"SKIP  {name}: add --lstm to repeat its predictions (slow on a CPU)")
            continue
        if not available(INPUT / f"models/{name}.pt"):
            continue
        model = load_surrogate(name).to(device)
        worst = 0
        for path in index[index.surrogate == name].field.unique():
            field = read_csv(ROOT / path).set_index("cell_id").loc[model.cell_ids]
            if field.surrogate_nse.isna().any():
                continue  # donor fields were not scored by the surrogate
            loss = np.exp(predict(model, field[PARAMETERS].to_numpy(), device).astype(float))
            expected = 1 - field.surrogate_nse.to_numpy() + 1e-4
            worst = max(worst, np.abs(np.log(loss) - np.log(expected)).max())
        for label in (key for key, value in TEST_MODELS.items() if value == name):
            for i, vector in enumerate(saved["parameters"] if f"logj_{label}" in saved else []):
                row = np.broadcast_to(vector, (len(model.cell_ids), 5))
                error = np.abs(predict(model, row, device, 256) - saved[f"logj_{label}"][i]).max()
                worst = max(worst, error)
            for i in range(len(effect["method"]) if f"logj_{label}" in effect else 0):
                run = index[
                    (index.method == effect["method"][i]) & (index.seed == effect["seed"][i])
                ]
                field = read_csv(ROOT / run.field.iloc[0]).set_index("cell_id").loc[model.cell_ids]
                values = predict(model, field[PARAMETERS].to_numpy(), device)
                worst = max(worst, np.abs(values - effect[f"logj_{label}"][i]).max())
        require(worst, LOSS_TOLERANCE, name)
        print(f"PASS  {name} repeats its stored predictions (largest difference {worst:.1e})")
        del model


def check_tables():
    """Compare recomputed summaries with the tables used in the paper."""
    new = all_tables()
    summary = new["transfer_summary"].set_index(["experiment", "method"])

    def compare(label, values, expected):
        error = np.abs(np.asarray(values, float) - np.asarray(expected, float)).max()
        require(error, 1e-6, label)

    primary = read_csv(TABLES / "primary_transfer_summary.csv").set_index("method")
    table = summary.loc["primary"].loc[primary.index]
    for column, old in {
        "residual_r2": "residual_r2",
        "median_gap": "median_nse_gap",
        "p90_gap": "p90_nse_gap",
        "median_bounded_gap": "median_bounded_gap",
        "median_vic_nse_calibration": "median_vic_calibration_nse",
        "median_vic_nse_validation": "median_vic_validation_nse",
    }.items():
        compare(f"primary {column}", table[column], primary[old])
    regional = read_csv(TABLES / "regional_transfer_summary.csv").set_index("method")
    compare(
        "regional gap",
        summary.loc["regional"].loc[regional.index, "median_gap"],
        regional.median_gap,
    )
    control = read_csv(TABLES / "control_summary.csv").set_index("method")
    control = control.loc[control.index.intersection(summary.loc["control"].index)]
    for column, old in {
        "median_gap": "median_gap",
        "maximum_gap": "maximum_gap",
        "median_vic_nse_calibration": "median_VIC_calibration_NSE",
    }.items():
        compare(
            f"control {column}", summary.loc["control"].loc[control.index, column], control[old]
        )
    sizes = read_csv(TABLES / "sample_size_summary.csv")
    rows = summary.loc["training_size"].loc[[f"SC_n{n}" for n in sizes.n]]
    compare("training-size gap", rows.median_gap, sizes.median_transfer_gap)

    history = read_csv(TABLES / "refinement_history.csv")
    compare("refinement rounds", new["refinement_rounds"].median_gap, history.median_gap)
    blocks = read_csv(TABLES / "primary_block_contrasts.csv")
    blocks = blocks[blocks.endpoint == "absolute_nse_gap"]
    rows = new["block_contrasts"].query("endpoint == 'gap'")
    compare("block difference", rows.mean_difference, blocks.mean_block_reduction)
    compare("block interval", rows[["ci_low", "ci_high"]], blocks[["ci_low", "ci_high"]])
    ranks = read_csv(TABLES / "regional_rank_summary.csv").set_index("method")
    rows = new["percentile_ranks"].set_index("method").loc[ranks.index]
    compare("percentile rank", rows.median_percentile, ranks.median_percentile)
    compare("rank above 95", rows.fraction_above_95, ranks.fraction_above95)
    keys = ["method", "seed", "parameter"]
    moran = read_csv(TABLES / "regional_morans_I.csv").merge(
        new["morans_I"], on=keys, suffixes=("", "_new")
    )
    compare("Moran's I", moran.morans_I, moran.morans_I_new)
    test = read_csv(TABLES / "independent_test_summary.csv").set_index("method")
    rows = new["independent_test"].set_index("model").loc[test.index]
    compare("independent test R2", rows.residual_r2, test.residual_R2)
    compare("independent test error", rows.median_cell_error, test.median_cell_MAE)
    print("PASS  Recomputed summaries match the stored tables")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--device", default="cpu", help="cpu, mps or cuda")
    parser.add_argument("--lstm", action="store_true", help="also repeat S_ref and S_ref-full")
    args = parser.parse_args()
    check_tables()
    check_mappers()
    check_trajectories()
    check_independent_runs()
    check_surrogates(torch.device(args.device), args.lstm)
    print("All requested checks passed")


if __name__ == "__main__":
    main()
