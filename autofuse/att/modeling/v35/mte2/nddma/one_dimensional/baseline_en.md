# One-Dimensional Contiguous Baseline

The table and staged fitting plan describe the retained `GetNddma1DParams` Base.
Physical 1D whole-API calls use `GetCalibrated1DParams`, rather than the table alone.
See `calibrated_physical_1d` in [parameters.json](parameters.json) and the
[selection summary](../summary_en.md#actual-att-selection).

## Modeling Target

Model the GM -> UB base cost for contiguous, aligned access without extra stores, separating per-core
volume from core-count effects. Shape/dim are diagnostic variables rather than predefined formula terms.

## Planning Rationale

First fix `(dtype,block_dim)` and fit a line against volume; then study how its parameters vary with core count.
Both fixed-total-volume and fixed-per-core-volume experiments use `B=logical_total_bytes/block_dim`
to avoid interpreting data partitioning as a throughput change.

## Case Design

In [baseline_cases.csv](baseline_cases.csv), A fits volume dependence, B checks shape/dim,
C studies T/alpha versus core count, and D provides final holdouts. Model the four dtypes separately,
with contiguous GM/UB, aligned base addresses, and `enable_store=0`.

## Model and Analysis

```text
y = nddma_mte2_cycles / block_dim / repeat
y = alpha(dtype,k) + B/T(dtype,k)
```

Fit the two core-count regions independently; all dependent models inherit the same Base:

```text
N_base(B,k) = H_1+B/T_1, k<=2
N_base(B,k) = H_2+B/T_2, k>2
```

## Current Parameters

| Group | T_1 (k<=2) | H_1 | T_2 (k>2) | H_2 |
| --- | ---: | ---: | ---: | ---: |
| B8 | 11.7626 | 194.421 | 6.05735 | 373.274 |
| B16 | 25.7579 | 204.604 | 13.259 | 399.909 |
| B32 | 57.2624 | 235.137 | 29.4096 | 453.859 |
| B64 | 57.2346 | 243.205 | 29.3906 | 468.971 |

These T/H values match the base fields in
[parameters.json](parameters.json), which matches `GetNddma1DParams` in current ATT.
B8/B16/B32/B64 denote 1/2/4/8-byte elements. Equal element sizes share coefficients, including floating-point types.

## Validation Requirements and Status

Fit T/H using contiguous cases; use shape/dim and held-out core counts to test applicability without changing parameters.
Report errors by volume, stride, element size, and core count rather than relying on one aggregate metric.
Independent measured accuracy for the complete current parameter set is not archived.
Old parameter sets, fitting statistics, and error tables are excluded.

Shared requirements follow the [experiment conventions](../exploration/experiment_conventions_en.md);
case fields follow the [case guide](../cases_en.md).
