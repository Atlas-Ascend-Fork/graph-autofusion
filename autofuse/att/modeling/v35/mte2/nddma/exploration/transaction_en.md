# Transaction and Transpose Mechanism Diagnostics

## Modeling Target

Test the sources of noncontiguous costs represented by current N_G, N_GU, and rho.
Diagnostics do not introduce another set of transaction, conflict, or transpose coefficients.

## Planning Rationale

Use contiguous access as the baseline and separately vary GM, UB, joint strides, and core counts.
Different descriptors for the same address set test whether current formula variables explain cost.
Pair one-dimensional slices with transpose cases to examine N_G2 inheritance.

## Case Design

[transaction_cases.csv](transaction_cases.csv) covers contiguous anchors, noncontiguous GM, UB-only,
joint access, equivalent address sets, and transpose pairing.
Fix volume and current parameters while varying physical stride, access pattern, and core count.

## Analysis

Compare full predictions and measurements. Diagnose increments against the contiguous anchor:

```text
delta_actual = measured_pattern - measured_contiguous_anchor
delta_predicted = predicted_pattern - predicted_contiguous_anchor
```

Anchor and target use equal volume, element size, and core count.
Increments diagnose model assumptions; final accuracy is evaluated on full cycles.

## Validation Requirements and Status

Report errors by access pattern, stride, volume, core count, and element size rather than relying on one aggregate.
Independent measurements for the complete current parameters are not archived.
Fits and errors from other mechanism candidates are excluded.
See the [experiment conventions](experiment_conventions_en.md) and [case guide](../cases_en.md).
