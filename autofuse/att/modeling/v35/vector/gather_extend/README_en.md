# A5 GatherExtend Modeling Archive

See the [experiment report](report_en.md) for the experiment design, the resulting accuracy and the conclusion of each stage, the [scenario table](results/scenarios.csv) for the formulas, and the [design document](design_en.md) for the dispatch rules. [gather_coefficients.h](../../../../../v35/att/api_perf_register/gather_coefficients.h) is the authoritative source of the production coefficients.

## Data files

| File | Content |
|---|---|
| [cases.csv](cases.csv) | Test set, 8077 cases that can be run on the device again |
| [results/results.csv](results/results.csv) | Result set, also 8077 rows, with the measured and the predicted values of every case |
| [results/scenarios.csv](results/scenarios.csv) | Scenario table with the formula, the sample count and the error of every measured scenario |

The two data files correspond row by row through `case_id`, which is unique across the whole data set. The `batch` column names the experiment a case comes from. Every case was collected on A5. The total-cycle coefficients are fitted on the 7286 cases of 7 of the experiments. The active-cycle coefficients of each pipeline are fitted on every case of the Vreg, DataCopy and single-axis full-load ShortVector scenarios, whatever its experiment is.

| batch | Experiment |
|---|---|
| `width` | 8 params types crossed with 2 index types. Fits the base formula of each path |
| `axes_0`, `axes_1` | 1 to 8 vectorized axes. Fits the multi-axis corrections |
| `segments_0` | Fixed byte counts with different numbers of copy segments. Fits the DataCopy formulas |
| `fixed_vreg_0`, `fixed_small_0`, `fixed_small_1` | Fixed-address calibration. Fits the small-tile corrections and the coefficients of the two pipelines |
| `cases` | FP32 baseline. Left out of the total-cycle fit, used for the two-pipeline fit and the error statistics |
| `edges_0` | Small tiles and tail tiles. Left out of the total-cycle fit, used for the two-pipeline fit and the error statistics |
| `small` | Single-axis small tiles. Left out of the total-cycle fit, used for the two-pipeline fit and the error statistics |

The columns of the test set are the case parameters. `dtype`, `axes`, `gap`, `radix` and `mode` were introduced by later experiments, and the earlier experiments are filled with their default values. Every case has the `pattern` of sequential indices, a `radix` of 2 and a `gap` of 0.

Besides the case parameters, the result set has three groups of columns.

- Measured values: `actual_branch`, `status`, `measured_cycles` (incremental cycles), `delta12`, `delta24` and `delta_gap_pct` (stability of the increment), and `vec_cycles` and `mte2_cycles` (active cycles of the two pipelines).
- Model predictions: `predicted_cycles`, `abs_error_pct`, `measured_route`, `predicted_route`, `att_vec` and `att_mte2`.
- Groups used while fitting: `family` and `selector`.

The device, the commands and the file hashes used while collecting are recorded in the `manifest.json` files of the commit history. The raw profiling data stays on the collection device.

## Refitting for another chip version

Run every case of the test set on the new chip, write the measured values into the result set, and run the fitting script to obtain the coefficients of the new chip. Confirm two things first: the GatherExtend implementation is unchanged on the new chip, so the expected branch of every case still holds; and the temporary buffers and output tiles of the cases do not exceed the on-chip storage of the new chip.

The archive holds no dedicated validation set, so the accuracy of the new coefficients has to be checked on cases collected separately on the new chip.

## Offline fitting

Using Python 3 and NumPy, enter the tool directory from the repository root. The script reads the result set `results/results.csv`, tells the experiments apart by `batch`, and performs the width grouping, the multi-axis corrections, the small-tile compression and the two-pipeline fitting in turn. It needs neither intermediate coefficient files nor a device.

```bash
cd autofuse/tools/modeling/v35/vector/gather_extend
python3 unified.py
```

By default the script updates the prediction columns of the result set and `scenarios.csv` under `results/`, and prints the grouped error statistics to the terminal. Use `python3 unified.py --generate` only when the production coefficient header `gather_coefficients.h` should be updated.

`width_report.py`, `axis_report.py` and `static_report.py` are the three stage functions called by `unified.py`. They pass coefficients in memory and do not write files of their own. Point `GATHER_ARCHIVE` at a copy of the archive to keep recomputation output separate.

## On-device collection

Run the following commands from the repository root. `CANN_ENV` selects the environment script. For a standalone deployment, put a `gather.h` of the same version into the [tool directory](../../../../../tools/modeling/v35/vector/gather_extend/) and set `GATHER_ARCHIVE` to the absolute path of the archive. `--cases` selects another test set.

`--batch` selects the experiments to run and can be repeated. Without it every case of the test set is run.

```bash
cd autofuse/tools/modeling/v35/vector/gather_extend
archive=../../../../../att/modeling/v35/vector/gather_extend
bash run.sh build
bash run.sh python3 run_bench.py --delta --batch axes_0 --repeats 5
```

The script validates its input, checks the branch reported by the probe, and collects the cycles. Each run writes `cases.csv`, `samples.csv` and `manifest.json` to the ignored directory `profiling/<run_id>/` under the archive, and delta mode also writes `raw.csv`. These are working files. Once a run is accepted, append the rows of `samples.csv` to the result set `results/results.csv`, add the corresponding cases to the test set, and run `python3 unified.py` again. To add an experiment, add its name to `BATCHES` in `case_io.py`, and to `AXIS_BATCHES` as well if it is a multi-axis experiment.
