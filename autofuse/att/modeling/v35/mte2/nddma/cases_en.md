# Case Guide

This page defines base experiment group tables in `exploration/`, `one_dimensional/`, `two_dimensional/`,
and `multi_dimensional/`. Root [cases.csv](cases.csv), [cases-narrow-source.csv](cases-narrow-source.csv),
and cases/samples under `results/<run_id>/` belong to calibration additions and use their own executable
descriptor and result schemas. Fields, commands, and training/holdout roles follow the
[addition design](design_en.md) and each run's manifest/report.

These CSVs plan experiments rather than establish complete current ATT branch coverage.
Predictions must follow [actual selection](summary_en.md#actual-att-selection) between physical
1D refit, per-axis, and both NG2 models. Controls such as `enable_store=0` describe experiments;
current collection tools execute only MTE2 and have no `--enable-store` option. These CSVs
are not direct tool inputs.

Each `*_cases.csv` or `cases.csv` is an **experiment-group and coverage table**.
A row describes a controlled experiment group, not an individual factor sample, measurement, or prediction.
Expand the scan variables and apply safety filters to obtain the full configuration set.

| Field | Meaning |
| --- | --- |
| `case_id` | Experiment-group identifier in this archive |
| `purpose` | Question the experiment tests |
| `descriptor` | Dims/stride relationships in API order, or the required access pattern |
| `scan` | Variables to sweep; semicolons separate variables and vertical bars separate set members |
| `controls` | Fixed conditions and safety boundaries |
| `role` | fit: parameter estimation; validation: independent validation; diagnostic: diagnosis; mixed: roles differ within the group |
| `model_target` | Model term, parameter, or property to identify or validate |

Plans follow the sequence: fix the base term, calibrate independent corrections, then validate combinations
and extrapolation. Each group names its modeling target. Diagnostic groups select variables or test assumptions;
they do not directly introduce additional cost terms.

## Case Index

- [Sensitivity](exploration/sensitivity_cases.csv): vary sensitive factors independently and check anomaly stability.
- [Contiguous baseline](one_dimensional/baseline_cases.csv): linear fitting, shape/dim diagnostics, and core-count validation.
- [Mechanism diagnostics](exploration/transaction_cases.csv): test current stride corrections and multicore scaling assumptions.
- [Stride and multicore](one_dimensional/stride_multicore_cases.csv): single-core corrections, multicore scaling, and dense-grid validation.
- [Two-dimensional](two_dimensional/cases.csv): pairing, transpose, outer-axis strides, multicore cases, and three-dimensional inheritance.
- [Three-dimensional validation](multi_dimensional/three_dimensional_cases.csv): evaluate layouts with current parameters fixed.
- [Axis composition](multi_dimensional/axis_composition_cases.csv): evaluate four/five-dimensional layouts with current parameters fixed.

## Expanding Experiments

Expand `descriptor` and `scan`, then apply the fixed conditions and safety boundaries in `controls`.
Collection factors need dtype, complete dims/strides, block_dim, repeat, offsets, and a unique token.
A simplified list containing only layout names or dimensions is insufficient for collection.

Paired experiments must preserve anchor relationships. Parameter-inheritance experiments must freeze their
dependencies. Separate extrapolation groups before model selection and fitting. Execution belongs to the
modeling tools, whose source code is outside this archive.

## Shared Conventions

Reverse API vectors before evaluating the hardware-loop model. Strides are measured in elements.
The main model uses bytes per core per call `B` and `cycles/block/repeat`; see the [model summary](summary_en.md).
GM/UB safety filtering uses actual address spans plus guards, rather than logical volume alone.

Repeated measurements of one token are not independent fitting samples. Paired anchors must be measured.
Holdout groups must not select models or estimate parameters. Multidimensional experiments evaluate the axis sum
without fitting an extra scale. These CSV files are plans for current models, not historical case or measurement snapshots.
