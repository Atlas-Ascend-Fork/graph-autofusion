# Two-Dimensional N_G2 Parameter Record

Coefficient reference: `cann/graph-autofusion`, `develop` commit
`122c42d749813721b34fc6527dab3f37660270c0`, platform directory `v35`.
This page and JSON store ATT implementation parameters from that commit, replacing the earlier offline fit
snapshot. Its old error metrics do not apply to this parameter combination. Recheck the reference after
implementation coefficients change; this archive does not automatically synchronize runtime parameters.

## Current N_G2 Parameters

This table belongs to the retained NG2 branch, rather than the high-core NG2 refit.
See [actual selection](../../summary_en.md#actual-att-selection) for branch conditions and formulas.

These values match ATT's `GetNddmaNg2Params` and are grouped by element size.
g11 and g01 multiply M; they are not values to divide by M again.

| Group | w (bytes) | g10 | g11 | g00 | g01 |
| --- | ---: | ---: | ---: | ---: | ---: |
| B8 | 1 | -0.117205844044 | 0.00527570594895 | 2.43399203072 | 0.0358600644964 |
| B16 | 2 | -0.0808448415704 | 0.00809434315612 | 2.09290858265 | 0.0538904957722 |
| B32 | 4 | -0.148267095023 | 0.0350078015331 | 2.65419909697 | 0.0320943041806 |
| B64 | 8 | 0.183728548508 | 0.0297912599903 | 0.138100895716 | 0.364174713053 |

```text
N_G2 = (g10+g11*M)*is2+g00+g01*M
N2 = N_base(M*N*w,k)+N_1'(N*w,is1,1,k)*N_G2
```

[ng2_model.json](ng2_model.json) stores these coefficients and formulas.
Base and corrections reference [parameters.json](../../one_dimensional/parameters.json),
rather than embedding a different frozen one-dimensional parameter set.
The source is [nddma_model.cpp](../../../../../../../v35/att/api_perf_register/nddma_model.cpp).

## Refit NG2 High-Core Parameters

`GetCalibratedNg2Params` uses whole-API coefficients p for `N*w<128` and q for `N*w>=128`.
The [high-core formula](../../summary_en.md#refit-ng2-high-core-formula) uses the full-precision
`calibrated_high_core` groups in [ng2_model.json](ng2_model.json).
It does not inherit the retained N_G2 multiplier or Base. Only B8/B16/B32 have refit groups.

## Validation Evidence

Coefficients have been checked against current ATT. Independent measurements, per-sample predictions,
and accuracy metrics for the complete parameter combination are not archived.
Old fitting snapshots, errors, and figures for other models are excluded. Adoption does not establish measured accuracy.
