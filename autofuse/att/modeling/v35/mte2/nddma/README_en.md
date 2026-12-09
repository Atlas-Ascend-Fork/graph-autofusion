# NDDMA Modeling Archive

This archive at `modeling/v35/mte2/nddma` collects ATT base models, calibration additions, and validation evidence.
Start with the [overall model summary](summary_en.md) for base formulas, parameter sources, and current selection.
Experiments follow controlled-variable and parameter-inheritance plans, grouped by dimension.
The [case guide](cases_en.md) defines the CSV fields and measurement conventions.

Current ATT also includes a whole-API physical 1D refit and a piecewise high-core NG2 refit.
See [actual ATT selection](summary_en.md#actual-att-selection) for conditions and complete formulas.
Top-level groups in `parameters.json` feed multidimensional and retained NG2 branches;
`calibrated_physical_1d` feeds physical 1D. `calibrated_high_core` in `ng2_model.json` feeds the NG2 refit.
The inheritance sequence below plans experiments for retained branches, rather than every current ATT branch.

Current padded NG2, small INT64, packed/sparse rank 3/4, narrow-source, and direct-store calibrations are
documented in the [addition design](design_en.md) and measurement runs below. Base parameter records and
calibration evidence are maintained separately; accuracy metrics must not be transferred between branches.

| Measurement Run | Content and Evidence |
| --- | --- |
| [pr2921-d68](results/pr2921-d68/report_en.md) | Physical 1D, NG2, and rank 3/4 calibration validation; roles and environment are in the manifest |
| [narrow-source-v1](results/narrow-source-v1/report_en.md) | Independent calibration and validation of narrow FP32 sources and long transpose axes |
| [direct-store-v1](results/direct-store-v1/report_en.md) | Packed 2D NDDMA direct-store contention, training, and independent holdout |

```text
nddma/
├── README_en.md
├── summary_en.md                       # Overall model, parameter relationships, and conclusions
├── cases_en.md                         # Case guide
├── design_en.md                        # Current calibration additions
├── cases.csv                           # Executable descriptors for calibration additions
├── cases-narrow-source.csv              # Narrow-source descriptors
├── results/                            # Calibration evidence grouped by run_id
├── exploration/                        # Sensitivity, mechanism exploration, and common conventions
│   ├── experiment_conventions_en.md
│   ├── sensitivity_en.md               # Sensitive factors and measurement stability
│   ├── sensitivity_cases.csv
│   ├── transaction_en.md               # Transaction granularity and transpose cost
│   └── transaction_cases.csv
├── one_dimensional/                    # One-dimensional models
│   ├── baseline_en.md                  # Contiguous-access base cost
│   ├── baseline_cases.csv
│   ├── parameters.json                 # Current Base and one-dimensional coefficients
│   ├── stride_multicore_en.md          # Noncontiguous corrections and multicore scaling
│   └── stride_multicore_cases.csv
├── two_dimensional/                    # Two-dimensional models
│   ├── design_en.md
│   ├── cases.csv
│   └── results/                        # Current two-dimensional parameters and validation status
└── multi_dimensional/                  # Multidimensional models
    ├── three_dimensional_en.md         # Three-dimensional axis-model validation
    ├── three_dimensional_cases.csv
    ├── axis_composition_en.md          # Inheritance through axis composition
    └── axis_composition_cases.csv
```

| Document | Planning Rationale | Modeling Target |
| --- | --- | --- |
| [Sensitivity exploration](exploration/sensitivity_en.md) | Vary data volume, access pattern, and execution order separately | Identify model variables and distinguish sampling noise |
| [Transaction and transpose mechanisms](exploration/transaction_en.md) | Fix contiguous anchors and vary read/write access and core counts separately | Test the assumptions behind N_G, N_GU, and rho |
| [Contiguous baseline](one_dimensional/baseline_en.md) | Fix contiguous, aligned access; study data volume before core count | Fit throughput T and fixed overhead H |
| [Stride and multicore corrections](one_dimensional/stride_multicore_en.md) | Freeze Base and separately calibrate GM, joint UB, and multicore effects | Fit N_G, N_GU, and rho, then independently validate the one-dimensional formula |
| [N_G2 specialization](two_dimensional/design_en.md) | Freeze one-dimensional corrections and calibrate outer M/is2 effects | Model N_G2 and inherit one-dimensional rho |
| [Three-dimensional validation](multi_dimensional/three_dimensional_en.md) | Freeze parameters and compare contiguous, transpose, and noncontiguous GM layouts | Validate N_D without a specialized fitted cost |
| [Axis composition](multi_dimensional/axis_composition_en.md) | Freeze one-dimensional parameters and derive absolute-difference strides | Validate N_D without an extra scaling coefficient |

Coefficients match the current implementation. Pending experiments retain plans and status only.
Two-dimensional `results/` contains the current parameter file and explanation.
See the [experiment conventions](exploration/experiment_conventions_en.md)
for shared archive constraints and validation requirements.

The mathematical source is [nddma_model.cpp](../../../../../v35/att/api_perf_register/nddma_model.cpp).
Model code is unchanged. Collection and fitting code is in [NDDMA tools](../../../../../tools/modeling/v35/nddma/README_en.md).
Base experiment plans lack a complete independent measurement snapshot. Accuracy conclusions for additions
apply only to the descriptors and environments declared in each run.

The [FP32 3D NDDMA direct-store models](multi_dimensional/fp32_transpose_direct_store_en.md) document batched plane transpose and aligned lane swap with synthetic inputs.
