# GatherSimt Round4 Validation Report

This report contains validation-only results, with no usable fitted parameters.
Fitted coefficients and the code/commands that generated predictions are absent.
The stored prediction and measurement columns support recalculating errors,
but cannot regenerate predictions or directly supply ATT estimates.

## Measurement Scope

The round4 validation set contains 100 cases in groups V1/V2/V3/V4. `samples.csv`
aligns predictions with the factor CSV by `token`; 80 rows contain valid measured
`aiv_total_cycles` values.

The only statistical input is `samples.csv` in this directory. Include the 80
`has_actual=1` rows; exclude the other 20 rows with missing measurements rather
than treating them as zero. Residuals are `actual - pred`; MAE is the mean
absolute residual, RMSE is the square root of the mean squared residual, and
the mean absolute percentage error is the mean of `abs(actual - pred) / actual`, expressed as a fraction:
`0.483962` is about `48.3962%`. Calculate from prediction/measurement columns
before rounding to six decimals, rather than averaging rounded CSV percentages.

## Results

| Metric | Result |
| --- | ---: |
| Valid samples | 80 |
| MAE | 21352.573738 cycles |
| RMSE | 28322.135894 cycles |
| Mean absolute percentage error | 0.483962 |
| Mean residual (actual - predicted) | 5099.443177 cycles |

CASE4 has an MAE of `31766.648222` cycles and a mean residual of `14968.654045`
cycles. The V1 baseline group has a mean residual of `-7498.558579` cycles, while
V3 has `21241.461491` cycles. The current baseline provides a starting point for
validation and further fitting, but cannot precisely estimate every shape.

## Recalculate Statistics

Run from the repository root to recalculate the overall, CASE4, V1, and V3 statistics:

```bash
python3 - <<'PY'
import csv
import math
from statistics import mean

path = "autofuse/att/modeling/v35/simt/gather/results/round4/samples.csv"
with open(path, newline="") as stream:
    rows = [row for row in csv.DictReader(stream) if row["has_actual"] == "1"]
subsets = {
    "all": rows,
    "CASE4": [row for row in rows if row["derived_case"] == "4"],
    "V1": [row for row in rows if row["group_id"] == "V1"],
    "V3": [row for row in rows if row["group_id"] == "V3"],
}
for name, subset in subsets.items():
    actual = [float(row["actual_aiv_total_cycles"]) for row in subset]
    residual = [value - float(row["pred_aiv_total_cycles"])
                for value, row in zip(actual, subset)]
    mae = mean(abs(value) for value in residual)
    rmse = math.sqrt(mean(value * value for value in residual))
    mean_abs_pct_error = mean(abs(value) / measured for value, measured in zip(residual, actual))
    print(f"{name}: n={len(subset)}, MAE={mae:.6f}, RMSE={rmse:.6f}, "
          f"mean_abs_pct_error={mean_abs_pct_error:.6f}, mean_residual={mean(residual):.6f}")
PY
```

## Limitations and Follow-up

- Refine CASE4 `b_case(y)` and add structural corrections for `x1_gather_dim_stride`
  and `x2_tensor_size`.
- `wrapper` and `real_entry` cover different paths. Default-path admission still
  requires device-side spot checks.
- Raw profiling, logs, and binaries are outside the archive. `manifest.json` indexes
  external historical evidence; device reruns still require tools, fitted parameters,
  and environment versions.
