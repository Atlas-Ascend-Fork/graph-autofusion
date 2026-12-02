# GatherSimt Model Design and Conclusions

This overall design summarizes the formulas, experiment rounds, validation results,
and scope boundaries. Source control flow and stage definitions are in
[`../design_en.md`](../design_en.md); the separate experiment plan is in
[`experiment_plan_en.md`](experiment_plan_en.md).

## 1. Overall Model

The model covers the default path:

```text
GatherExtend -> GatherExtendDefault -> GatherSimt
```

The default loop depth is:

```text
N_simt = ceil(ub_actual_size / 2048)
```

The current layered additive form is:

```text
K_pre(CASE, V) = K_case,0 + K_case,1 * V
a(V) = A0 + A1 * V
T_total = K_pre(CASE, V) + N_simt * (a(V) + b_case(y))
```

`K_pre` includes path selection, magic/shift preparation, vector-axis setup, launch,
and event synchronization. `a(V)` represents coordinate calculation; `b_case(y)`
represents the CASE-specific copy-in cost. Keep `b_case` separate for each CASE
because the four `CopyInCase` paths have different address and memory behavior.

## 2. Round2: Cross-harness Evaluation

Round2 determines whether first-round observations support a formal baseline.

| Observation | Result | Modeling decision |
| --- | --- | --- |
| Stage1 `ub` variation | Coefficient of variation is about `0.2%` in both harnesses | Keep `ub` out of `K_pre`; retain boundary checks |
| Stage1 CASE and `V` | Both affect preprocessing cost | Preserve the CASE x `V` grid |
| Stage2 `a(V)` | Linear-fit coefficients are close across harnesses | Start with `a(V) = A0 + A1 * V` |
| Stage2 CASE residual | Matched subtraction leaves a `15%`-`19%` relative span | Retain CASE correction checks |
| Stage3 sensitive factors | `x2_tensor_size` is most stable; stride is secondary | Prioritize x2 and stride in the core batch |

The recommended core batch has 252 cases: M1/M2 cover preprocessing, N1/N3 cover
coordinate calculation, and O1/O2/O3 cover the main copy path. The 80-case
conditional extension covers axis shape, `x1_gather_dim_size`, and index locality;
it cannot be fitted independently of the core batch.

## 3. Round3: Baseline Convergence

Round3 uses matched samples to separate stable terms from conditional corrections:

- `P1`: CASE x `V` anchors for `K_pre`.
- `Q1`: matched `a(V)` measurements over the baseline grid.
- `R1`-`R4`: full-path CASE, `ub`, stride, and tensor-size checks.

Iterations proceed through baseline anchors, CASE checks, stride/tensor-size
structure, and independent holdout samples. All iterations use:

```text
T = K_pre(CASE, V) + ceil(ub / 2048) * (a(V) + b_case(y))
```

Fitting rules:

1. Fit `K_pre` and `a` only from matching stage measurements.
2. Keep `b_case` separate for CASE1-CASE4.
3. Treat axis shape, index locality, and `x1_gather_dim_size` as conditional terms
   until evidence from both harnesses supports their effect.
4. Use holdout samples excluded from fitting for final validation.

## 4. Round4: Independent Validation

Round4 does not refit parameters; it validates baseline generalization with 100 cases:

| Group | Purpose | Cases |
| --- | --- | ---: |
| V1 | CASE x `V` x `ub` baseline grid | 36 |
| V2 | Stride holdout | 20 |
| V3 | Tensor-size holdout | 20 |
| V4 | Index-pattern and `x1` conditional checks | 24 |

Coverage includes CASE1-CASE4, `V` in `{1, 4, 8}`, and `ub` in `{2048, 4096, 6144}`.
Predictions and measurements are aligned by `token`; 80 rows currently contain
valid `aiv_total_cycles` measurements.

## 5. Current Conclusions

- CASE and `V` are required variables in `K_pre`.
- `ub` contributes through `N_simt`, rather than directly through `K_pre`.
- `x2_tensor_size` is the most stable structural factor in the complete path.
- `x1_gather_dim_stride` is secondary and should remain explicit in future experiments.
- Axis shape, index locality, and `x1_gather_dim_size` remain conditional corrections.

Round4 reports `MAE=21352.573738` cycles, `RMSE=28322.135894` cycles, and a mean
absolute percentage error of `0.483962`. CASE4 has the largest error and positive
bias; stride/tensor-size corrections require further calibration. See
[`../results/round4/report_en.md`](../results/round4/report_en.md) for detailed evidence.

## 6. Scope Boundaries

These conclusions apply only to the default GatherSimt path and the hardware and
measurement scope in [`../results/round4/manifest.json`](../results/round4/manifest.json).
VReg, DataCopy, ShortVector, and ParamFullLoad specializations need separate models.
