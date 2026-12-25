# Transferability of VIC parameters optimized by differentiable learning

Code and data for the paper

> Tran, V. N., Lu, D., Xu, D., Sargsyan, K., Le, P. V. V., Nguyen, G. T., and Ivanov, V. Y.
> On the Transferability of Land Surface Model Parameters Optimized by the Differentiable
> Learning Approach. Submitted to *Journal of Hydrology*.

Differentiable parameter learning (dPL) often optimizes a land surface model through a neural
surrogate. The study asks whether parameters found this way keep their predicted skill when they
are used in the original model. The test case is the VIC model, five static parameters, and SMAP
L4 root-zone soil moisture at 1,131 grid cells (0.05 degree) in the Upper Red River basin.

Three surrogates are compared:

| Name | Model | Median gap between surrogate NSE and VIC NSE |
| --- | --- | ---: |
| S_C | one small network per grid cell, refined near the dPL optimum | 0.0116 |
| S_ref-full | LSTM shared by all cells, 2.17 million coefficients | 0.543 |
| S_ref | LSTM shared by all cells, 0.10 million coefficients | 9.50 |

The gap measures agreement between a surrogate and VIC at the same parameters. It does not
measure how well VIC fits SMAP; the VIC scores are listed separately in all tables.

The small gap of S_C comes mainly from targeted refinement, that is, from 11 added VIC runs at
parameters found by earlier dPL networks. Without refinement the median gap is 0.39 to 0.56, both
for separate networks and for one shared network of the same size. The small gap holds for new
regional dPL networks but not for separate searches at each cell (0.31 to 0.33).

## Quick start

```bash
git clone https://github.com/vinhngoctran/dPL_transferability.git
cd dPL_transferability
pip install -r requirements.txt

python src/analyze_results.py   # summary statistics of the paper, a few seconds
python src/check_results.py     # compare the stored results with recomputed values
```

Both scripts run with the files of this repository. Some trained models and one data file are too
large for GitHub and are not included (see [Not included](#not-included)). `check_results.py`
skips the checks that need them.

## Contents

```text
src/        Python modules and one MATLAB plotting file
notebook/   01 surrogate training and refinement, 02 parameter estimation and transfer
input/      sampled VIC scores, SMAP observations, attributes, spatial folds, LSTM surrogates
output/     parameter fields, trained mappers, VIC trajectories and result tables
figure/     figures of the paper and the supplement
```

| Module | Purpose |
| --- | --- |
| `train_surrogates.py` | train S_C, the shared-network control and the LSTM surrogates |
| `refine_surrogate.py` | refine S_C with VIC runs made at earlier dPL parameter fields |
| `optimize_parameters.py` | regional dPL, local dPL and SCE-UA searches |
| `sceua.py` | SCE-UA for many cells at once |
| `run_vic.py` | run VIC with a parameter field and score the upper 1 m soil moisture |
| `analyze_results.py` | recompute the summary statistics |
| `check_results.py` | check stored results against recomputed values |
| `plot_figures.py`, `plot_figures.m` | prepare the plotted values and draw the figures in MATLAB |
| `models.py`, `common.py` | network definitions, parameter transform, shared settings |

## Repeating the experiments

The last column names the files that an experiment needs but that are not included in this
repository. The other experiments run with the files provided here, except that a VIC run also
needs the VIC program and its input files.

| Experiment | Command | Time* | Needs (not included) |
| --- | --- | --- | --- |
| Refine S_C (round A3) | `python src/refine_surrogate.py --device mps --compare` | 8 min | `SC_base.pt`, `SC_A3.pt` |
| Main regional fields | `python src/optimize_parameters.py primary --seed 20260933` (also 20260934, 20260935) | 15 s | `SC_A3.pt` |
| dPL at monitored cells | `python src/optimize_parameters.py dPL_g --seed 2026121501 --device mps` (also ...02, ...03) | 10 s | `SC_A3.pt` |
| dPL at withheld cells | `python src/optimize_parameters.py dPL_ug --seed 2026121501 --device mps` (also ...02, ...03) | 1 min | `SC_A3.pt` |
| Local dPL | `python src/optimize_parameters.py dPL_local --device mps` | 5 s | `SC_A3.pt` |
| SCE-UA | `python src/optimize_parameters.py SCE_UA --device mps` | 1 min | `SC_A3.pt` |
| S_ref-full local search | `python src/optimize_parameters.py Sref_full_local --device mps` | 40 min | - |
| expt as the only free parameter | `python src/optimize_parameters.py SC_expt_only --device mps` | 5 s | `SC_A3.pt` |
| Unrefined S_C, any training size | `python src/train_surrogates.py sc --samples 2000 --device mps` | 4 min | - |
| Shared-network control | `python src/train_surrogates.py shared --device mps` | 2 min | - |
| VIC run for one field | `python src/run_vic.py --field FILE --external-root DIR --executable vicNl` | 15 min | VIC and its inputs |
| Figures (MATLAB) | `python src/plot_figures.py` | 2 min | - |

\* Apple M3 Ultra, Python 3.13, PyTorch 2.12. Use `--device cuda` or `cpu` on other machines.

On that machine, and with all files in place, these commands repeat the published surrogates and
parameter fields. The one exception is the S_ref-full local search, which repeats them closely but
not exactly: the largest differences are 0.003 in expt, 0.003 mm/day in Dsmax and 0.0007 in
surrogate NSE.

The device matters: the main regional fields were fitted on the CPU, all other fits on the Apple
GPU (`mps`), and dropout draws other random numbers on another device. Fields fitted elsewhere will
therefore differ from the published ones in single cells.

New results are written with the prefix `new_` and do not overwrite the published files.

## Data

Periods: calibration 2015-04-01 to 2019-12-31, validation 2020-2021. Cells are always sorted by
`cell_id`. Files with `logj` hold log(1 - NSE + 0.0001).

| File | Content |
| --- | --- |
| `input/cells.csv` | cell coordinates, grid position and spatial block |
| `input/ensemble.npz` | 2,200 parameter vectors and their VIC scores at every cell; rows 1-2,000 train, rows 2,001-2,200 are for development |
| `input/observations.npy` | SMAP L4 version 7 daily root-zone moisture, days x cells |
| `input/attributes.npz` | nine scaled attributes and the buffered spatial folds (`_0` = all cells) |
| `input/primary_mapper_inputs.npz` | attributes and folds of the main comparison |
| `input/refinement_fields.npz` | 11 earlier dPL fields with their VIC scores, used in the refinement |
| `input/reference_inputs.npz` | LSTM inputs of the calibration period |
| `input/independent_test_parameters.csv` | 100 parameter vectors that were not used in any fit |
| `input/models/` | trained S_ref and S_ref-full |
| `output/fields/` | estimated parameters; names match the methods below |
| `output/models/` | trained regional mappers |
| `output/trajectories/` | VIC soil moisture of 33 parameter fields |
| `output/tables/trajectory_index.csv` | links each method and seed to its surrogate, field and trajectory |
| `output/tables/direct_scores.csv` | VIC scores of all parameter fields |
| `output/tables/refinement_effect_predictions.npz` | predictions of refined and unrefined surrogates at the same parameter fields (Figure 5d-f) |

| Method label | Meaning |
| --- | --- |
| `SC`, `Sref`, `Sref-full` | regional dPL of the main comparison, ten spatial folds |
| `dPL_g`, `dPL_ug` | regional dPL at monitored cells and at withheld cells (40 km buffer) |
| `dPL_local`, `SCE_UA` | separate search at each cell |
| `SCE_UA_nearest_donor` | SCE-UA parameters of the nearest eligible cell |
| `SC_n1` to `SC_n2000` | unrefined S_C with different training sizes |
| `SC_control`, `Sshared_C` | unrefined S_C and one shared network with a similar number of coefficients |
| `Sref_full_local`, `SC_expt_only` | local search through S_ref-full, and with expt as the only free parameter |

## Not included

The following files are too large for GitHub and are not included in this repository.

| File | Content | Size |
| --- | --- | ---: |
| `input/models/SC_A3.pt` | final, refined S_C | 153 MB |
| `input/models/SC_base.pt` | S_C before refinement | 153 MB |
| `input/models/SC_n1.pt`, `SC_n10.pt`, `SC_n100.pt`, `SC_n2000.pt` | unrefined S_C for the four training sizes | 153 MB each |
| `input/models/Shared_control.pt` | shared-network control | 153 MB |
| `input/independent_test.npz` | VIC runs for the 100 independent parameter vectors | 941 MB |
| - | daily soil moisture of the 2,200 sampled VIC runs, needed to retrain S_ref and S_ref-full | about 18 GB |

The results obtained with these files are included: the estimated parameters, the surrogate
predictions, the VIC scores and all summary tables. The unrefined S_C and the shared network can
be trained again with `src/train_surrogates.py`. Without `SC_base.pt` and `SC_A3.pt`, the
examples in notebook 02 and the refinement step of notebook 01 cannot be run.

Also not included are

- the VIC program, forcings and basin files. `python src/run_vic.py --help` lists the files needed.
  VIC is available at <https://vic.readthedocs.io>.
- the training code of the unrefined starting bank (`SC_base.pt`) and of the banks of refinement
  rounds A1 and A2. The parameter fields and VIC scores of these rounds are included.

Data sources: VnGP <https://doi.org/10.20783/DIAS.270>, CHM_PRE
<https://doi.org/10.6084/m9.figshare.21432123.v4>, ERA5 <https://doi.org/10.24381/cds.adbb2d47>,
SMAP L4 version 7 <https://doi.org/10.5067/EVKPQZ4AFC4D>.

## Contact

Vinh Ngoc Tran, Oak Ridge National Laboratory. Please use the issue page of this repository.
