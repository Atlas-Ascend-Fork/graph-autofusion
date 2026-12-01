# GatherSimt `aiv_total_cycles` Model

## Scope

The model covers the default SIMT path in v35 `gather.h`:

```text
GatherExtend -> GatherExtendDefault -> GatherSimt
```

VReg, DataCopy, ShortVector, and ParamFullLoad specializations are outside its scope.
Samples must satisfy the default-path admission conditions; otherwise, subtraction
between the three stages no longer has the same meaning.

## Archive Status

This directory archives modeling methods and validation-only results; no usable fitted parameters are provided.
The `K_case,0/K_case,1/A0/A1/b_case` coefficients and the code/commands that generated predictions are absent.
The archive cannot regenerate `pred_aiv_total_cycles` or directly supply ATT estimates.
Errors can be recalculated from the stored prediction and measurement columns using the command in the
[round4 report](results/round4/report_en.md).

The archived run ID is `round4`, with results under `results/round4/`.

## Files

- `design_en.md`: source control flow, three-stage subtraction, formulas, and path boundaries.
- `cases.csv`: 100 round4 validation cases covering CASE, vectorized axis size, UB, and conditional factors.
- `results/round4/manifest.json`: hardware, source references, and measurement scope.
- `results/round4/samples.csv`: aligned predictions and measurements; 80 rows have valid `aiv_total_cycles` values.
- `results/round4/report_en.md`: error statistics, limitations, and follow-up work.
- `experiments/experiment_plan_en.md`: objectives, factors, and three-stage subtraction.
- `experiments/model_conclusions_en.md`: overall model design, experiment rounds, validation results, and scope boundaries.

## Formula

```text
K_pre(CASE, V) = K_case,0 + K_case,1 * V
a(V) = A0 + A1 * V
N_simt = ceil(ub_actual_size / 2048)
T_total = K_pre(CASE, V) + N_simt * (a(V) + b_case(y))
```

The baseline remains an experimental model: round4 has an `MAE` of `21352.573738`
cycles and a mean absolute percentage error of `0.483962`. CASE4 and the stride/x2
structural terms still require refinement.
