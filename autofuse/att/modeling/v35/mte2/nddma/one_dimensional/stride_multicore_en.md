# One-Dimensional Stride and Multicore Corrections

The table and inheritance plan describe retained `GetNddma1DParams` groups for multidimensional
and retained NG2 branches. Physical 1D uses the same arithmetic with independent whole-API refit
groups in `calibrated_physical_1d` in [parameters.json](parameters.json). Do not reuse these refit
groups per axis. See the [selection summary](../summary_en.md#actual-att-selection).

## Modeling Target

Establish one-dimensional GM/UB stride corrections, then freeze single-core terms to extend across cores.
Fit N_G, N_GU, and rho, and independently validate the combined formula on a dense grid.

## Planning Rationale

A varies only GM stride, B only UB stride, and C both sides. Each stage inherits prior terms instead
of refitting Base. All four dtypes use the same candidate-term selection rule with separate coefficients.
Multicore fitting retains the single-core correction and estimates only its multiplier, preventing
core-count effects from changing single-core parameters.

## Case Design

See [stride_multicore_cases.csv](stride_multicore_cases.csv). Single-core fitting only uses
`logical_total_bytes<50000`; larger volumes are retained for extrapolation. G/H calibrate multicore scaling;
F/I/J are independent validation. The transpose pilot tests inheritance of one-dimensional slice costs
and is not part of the one-dimensional formula.

The dense validation grid crosses volume, input/output stride, and core count:

```text
block_dim = [1,2,4,8,15,32,56]
B = 32..40960 bytes/core
is = [1,2,4,16,32,128,256,1024,2048]
os = [1,2,8,16]
```

Filter actual GM 4 MiB and UB 256 KiB spans plus guards. Inspect contiguous, GM-noncontiguous,
UB-noncontiguous, and joint scenarios separately. Uncovered combinations are not fabricated as measured points.

## Model and Analysis

Inherit the two-region contiguous Base and define `s=min(is*dtype_size,128)`:

```text
N_G  = (a1+a2*B)*s
N_GU = ((b1+b2*s)+(b3+b4*s)*B)*min(1,os-1)
rho  = (c1+c2*s)+min(1,os-1)*(c3+c4*s)
N_1  = N_base + N_G+N_GU,          k<=2
N_1  = N_base + (N_G+N_GU)*rho,    k>2
```

Fit single-core terms, fit multicore scaling, then run dense validation. Unified parameters contain
`T_1/H_1/T_2/H_2/a1..c4` for two-dimensional inheritance and high-dimensional axis composition.

## Current Parameters

| Group | a1 | a2 | b1 | b2 | b3 | b4 | c1 | c2 | c3 | c4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B8 | 2.2901165 | 0.014561351 | -69.410121 | -2.0861213 | 6.9111296 | -0.014567499 | 2.2823982 | 0.0054381207 | -0.29869463 | -0.0054311976 |
| B16 | 1.9720487 | 0.0073653238 | -65.754578 | -1.7626747 | 3.4565828 | -0.0073719789 | 1.6501023 | 0.016002982 | 0.33029872 | -0.015981633 |
| B32 | 1.2140303 | 0.0037227686 | 31.174096 | -0.83730451 | 0.21970194 | -0.0032801415 | 1.9774169 | 0.0056400644 | -0.61376163 | 0.021569482 |
| B64 | 1.7169033 | 0.0015857085 | 63.566231 | -1.4367614 | 0.090304855 | -0.0012246069 | 0.76071525 | 0.02630908 | 0.89945693 | -0.015756802 |

These a1..c4 values match the corresponding fields in
[parameters.json](parameters.json), which matches `GetNddma1DParams` in current ATT.
B8/B16/B32/B64 denote 1/2/4/8-byte elements. Equal element sizes share coefficients, including floating-point types.

## Validation Requirements and Status

Freeze Base and single-core terms before calibrating rho. Evaluate dense grids and held-out volumes, strides, and core counts with the same complete coefficients.
Report errors by volume, stride, element size, and core count rather than relying on one aggregate metric.
Independent measured accuracy for the complete current parameter set is not archived.
Old parameter sets, fitting statistics, and error tables are excluded.

Shared requirements follow the [experiment conventions](../exploration/experiment_conventions_en.md);
case fields follow the [case guide](../cases_en.md).
