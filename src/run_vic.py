"""Run VIC with estimated parameter fields and score the upper 1 m soil moisture.

The VIC executable, forcings and basin files are not part of this repository. The
folder given with --external-root must contain

    RR/BC_rr/soil.txt, RR/BC_rr/vegetation_library_file.txt, RR/BC_rr/veg.txt
    RR/Focings/data_<lat>_<lon>       daily forcing of each cell
    Test/global_rr.txt                VIC global file used as a template

Runs start on 1980-01-01 and end on 2021-12-31. Scores use 2015-04-01 to 2019-12-31
(calibration) and 2020-2021 (validation).

Examples:
    python src/run_vic.py --field output/fields/dPL_local.csv --method dPL_local \\
        --external-root /path/to/data --executable /path/to/vicNl
    python src/run_vic.py --ensemble input/independent_test_parameters.csv ...
"""

import argparse
import json
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from common import (
    CALIBRATION_START,
    INPUT,
    OUTPUT,
    PARAMETERS,
    moisture_scores,
    normalize,
    period_masks,
    sha256,
    write_json,
)

# Zero-based columns of the VIC soil file.
SOIL_COLUMNS = {"infilt": 4, "Ds": 5, "Dsmax": 6, "Ws": 7}
EXPT_COLUMNS = [9, 10, 11]
DEPTH_COLUMNS = [22, 23, 24]
TIMEOUT_SECONDS = 6 * 3600


def set_option(text, key, value):
    """Replace one option of the VIC global file."""
    pattern = rf"(?m)^[ \t]*{re.escape(key)}[ \t]+.*$"
    if len(re.findall(pattern, text)) != 1:
        raise ValueError(f"Expected one {key} line in the global file")
    return re.sub(pattern, lambda _: f"{key}\t{value}", text, count=1)


def read_field(path, cells):
    """Read a parameter field and check cell IDs, bounds and Ws > Ds."""
    field = pd.read_csv(path).set_index("cell_id").reindex(cells.cell_id)
    values = field[PARAMETERS]
    unit = normalize(values)
    # Mapper outputs are 32-bit and can pass a bound by one rounding step.
    if values.isna().any().any() or unit.min() < -1e-6 or unit.max() > 1 + 1e-6:
        raise ValueError(f"{path} is incomplete or outside the parameter bounds")
    if not (values.Ws > values.Ds).all():
        raise ValueError(f"{path} contains cells with Ws <= Ds")
    return values


def write_soil_file(target, base, cells, field):
    """Write the soil file with the new parameters; return the layer depths."""
    soil = np.loadtxt(base)
    rows = cells.cell_id.to_numpy(int) - 1  # cell_id is the one-based soil-file row
    if not (
        np.allclose(np.round(soil[rows, 2], 2), cells.latitude, atol=1e-8, rtol=0)
        and np.allclose(np.round(soil[rows, 3], 2), cells.longitude, atol=1e-8, rtol=0)
    ):
        raise ValueError("Cell coordinates do not match the soil file")
    soil[:, 0] = 0
    soil[rows, 0] = 1  # run only the study cells
    for name, column in SOIL_COLUMNS.items():
        soil[rows, column] = field[name]
    for column in EXPT_COLUMNS:
        soil[rows, column] = field["expt"]
    np.savetxt(target, soil, delimiter="\t", fmt="%.17g")
    return soil[rows][:, DEPTH_COLUMNS]


def write_global_file(target, template, soil_file, output_folder, root):
    """Write the VIC global file for a daily soil-moisture run."""
    lines = [
        line
        for line in template.read_text().splitlines()
        if not re.match(r"^[ \t]*(N_OUTFILES|OUTFILE|OUTVAR)[ \t]+", line)
    ]
    text = "\n".join(lines) + "\n"
    options = {
        "STARTYEAR": 1980,
        "STARTMONTH": "01",
        "STARTDAY": "01",
        "ENDYEAR": 2021,
        "ENDMONTH": "12",
        "ENDDAY": "31",
        "OUT_STEP": 24,
        "SKIPYEAR": 35,
        "COMPRESS": "FALSE",
        "BINARY_OUTPUT": "FALSE",
        "ALMA_OUTPUT": "FALSE",
        "MOISTFRACT": "FALSE",
        "PRT_HEADER": "TRUE",
        "FORCING1": root / "RR/Focings/data_",
        "SOIL": soil_file,
        "VEGLIB": root / "RR/BC_rr/vegetation_library_file.txt",
        "VEGPARAM": root / "RR/BC_rr/veg.txt",
        "RESULT_DIR": output_folder,
    }
    for key, value in options.items():
        text = set_option(text, key, value)
    text += (
        "\nN_OUTFILES\t1\nOUTFILE\tsoilmoist\t1\nOUTVAR\tOUT_SOIL_MOIST\t%.9f\tOUT_TYPE_FLOAT\t1\n"
    )
    target.write_text(text)


def read_root_zone(folder, cells, depths):
    """Read VIC output and return volumetric moisture of the upper 1 m, [days, cells].

    Layers 1 and 2 are used in full. Layer 3 contributes the part above 1 m.
    """
    days = pd.date_range("2015-01-01", "2021-12-31")
    calendar = np.c_[days.year, days.month, days.day]
    keep = days.to_numpy(dtype="datetime64[D]") >= CALIBRATION_START
    fraction = (1 - depths[:, 0] - depths[:, 1]) / depths[:, 2]
    theta = np.empty((keep.sum(), len(cells)), dtype="float32")
    for j, cell in enumerate(cells.itertuples()):
        path = folder / f"soilmoist_{cell.latitude:.2f}_{cell.longitude:.2f}"
        values = np.loadtxt(path, comments="#")
        if values.shape != (len(days), 6) or not np.array_equal(
            values[:, :3].astype(int), calendar
        ):
            raise ValueError(f"Incomplete VIC output: {path}")
        water = values[:, 3] + values[:, 4] + fraction[j] * values[:, 5]  # mm in the upper 1 m
        theta[:, j] = (water / 1000)[keep]
    if not (np.isfinite(theta).all() and theta.min() >= 0 and theta.max() <= 1):
        raise ValueError("VIC moisture is outside [0, 1]")
    return theta, days.to_numpy(dtype="datetime64[D]")[keep]


def score_table(theta, observed, dates, cell_ids, method, seed):
    """Tabulate NSE, RMSE and bias of each cell in both periods."""
    tables = []
    for period, mask in period_masks(dates).items():
        nse, rmse = moisture_scores(theta[mask], observed[mask])
        bias = np.mean(theta[mask].astype(float) - observed[mask], axis=0)
        tables.append(
            pd.DataFrame(
                {
                    "method": method,
                    "seed": seed,
                    "cell_id": cell_ids,
                    "period": period,
                    "nse": nse,
                    "rmse": rmse,
                    "bias": bias,
                }
            )
        )
    return pd.concat(tables, ignore_index=True)


def run_field(path, method, seed, args):
    """Prepare, run and score one parameter field. A finished run is reused."""
    cells = pd.read_csv(INPUT / "cells.csv").sort_values("cell_id").reset_index(drop=True)
    field = read_field(path, cells)
    root, folder = args.external_root, args.output / method / f"seed_{seed}"
    raw_output = folder / "vic_output"
    raw_output.mkdir(parents=True, exist_ok=True)
    soil_file, global_file = folder / "soil.txt", folder / "global.txt"
    status_file, score_file = folder / "status.json", folder / "scores.csv"

    settings = {
        "field_sha256": sha256(path),
        "executable_sha256": sha256(args.executable),
        "soil_sha256": sha256(root / "RR/BC_rr/soil.txt"),
        "template_sha256": sha256(root / "Test/global_rr.txt"),
    }
    if status_file.exists():
        if json.loads(status_file.read_text())["settings"] != settings:
            raise RuntimeError(f"{folder} holds a run with other inputs; choose another --output")
        if score_file.exists():
            return score_file
    elif any(raw_output.iterdir()):
        raise RuntimeError(
            f"{raw_output} holds an unfinished run; remove it or choose another --output"
        )

    depths = write_soil_file(soil_file, root / "RR/BC_rr/soil.txt", cells, field)
    write_global_file(global_file, root / "Test/global_rr.txt", soil_file, raw_output, root)
    if args.prepare_only:
        return global_file
    if not status_file.exists():
        print("Running VIC:", method, seed, flush=True)
        start = time.monotonic()
        with (folder / "vic.log").open("w") as log:
            subprocess.run(
                [str(args.executable), "-g", str(global_file)],
                cwd=folder,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=TIMEOUT_SECONDS,
                check=True,
            )
        write_json(status_file, {"settings": settings, "seconds": time.monotonic() - start})
    theta, dates = read_root_zone(raw_output, cells, depths)
    observed = np.load(INPUT / "observations.npy")
    scores = score_table(theta, observed, dates, cells.cell_id.to_numpy(int), method, seed)
    np.savez_compressed(
        folder / "rootzone_0_1m.npz", theta=theta, dates=dates, cell_id=cells.cell_id.to_numpy(int)
    )
    scores.to_csv(score_file, index=False, float_format="%.17g")
    return score_file


def ensemble_fields(path, folder):
    """Write one spatially uniform field for each row of a parameter table."""
    parameters = pd.read_csv(path)
    if not parameters.test_id.is_unique:
        raise ValueError("test_id must be unique")
    cells = pd.read_csv(INPUT / "cells.csv").sort_values("cell_id")
    folder.mkdir(parents=True, exist_ok=True)
    jobs = []
    for row in parameters.itertuples():
        field = cells[["cell_id"]].copy()
        for name in PARAMETERS:
            field[name] = getattr(row, name)
        target = folder / f"test_{int(row.test_id):03d}.csv"
        field.to_csv(target, index=False, float_format="%.17g")
        jobs.append((target, "ensemble", int(row.test_id)))
    return jobs


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--field", type=Path, help="CSV with cell_id and the five parameters")
    group.add_argument(
        "--ensemble", type=Path, help="CSV with test_id and one parameter vector per row"
    )
    parser.add_argument("--external-root", required=True, type=Path)
    parser.add_argument("--executable", required=True, type=Path, help="compiled VIC program")
    parser.add_argument("--output", type=Path, default=OUTPUT / "vic_runs")
    parser.add_argument("--method", default="new_field", help="label used for the output folder")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=2, help="VIC runs at the same time")
    parser.add_argument(
        "--prepare-only", action="store_true", help="write input files without running VIC"
    )
    args = parser.parse_args()
    args.external_root = args.external_root.resolve()
    args.executable = args.executable.resolve()
    args.output = args.output.resolve()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.field:
        jobs = [(args.field.resolve(), args.method, args.seed)]
    else:
        jobs = ensemble_fields(args.ensemble, args.output / "ensemble_fields")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for path in pool.map(lambda job: run_field(*job, args), jobs):
            print("Wrote", path, flush=True)


if __name__ == "__main__":
    main()
