# GatherSimt Experiment Plan

## Objective

Calibrate the default v35 Gather path described in [`../design_en.md`](../design_en.md):

```text
GatherExtend -> GatherExtendDefault -> GatherSimt
```

The target decomposition is:

```text
T_stage1 = K_pre(CASE, V)
T_stage2 = K_pre(CASE, V) + N_simt * a(V)
T_stage3 = K_pre(CASE, V) + N_simt * (a(V) + b_case(y))
```

With the default `SRC_NUMBER = 1`, `N_simt = ceil(ub_actual_size / 2048)`.

## Factors

Primary factors are CASE, vectorized axis size, `ub`, `x1_gather_dim_stride`, and
`x2_tensor_size`. Retain `indices_pattern`, `x1_gather_dim_size`, and axis-shape
overrides as conditional factors.

Match CASE, vectorized axis size, data types, axis shape, path admission conditions,
and every other input required by subtraction across stages. Exclude samples that
enter a Gather specialization from the default-path model.

## Measurement Stages

1. Remove the GatherSimt loop to measure `K_pre(CASE, V)`.
2. Keep coordinate calculation and remove the CASE-specific copy path to estimate `a(V)`.
3. Restore the complete loop and estimate `b_case(y)` through matched subtraction.

Validation cases are archived in [`../cases.csv`](../cases.csv); measurements and
the validation manifest are in [`../results/round4/`](../results/round4/).
