# Two-Dimensional N_G2 Specialization

The fixed-1D-residual N_G2 plan and formula apply to the retained NG2 branch. Qualifying
high-core calls use a piecewise whole-API `GetCalibratedNg2Params` refit, without inheriting
Base or a 1D residual. See the [selection summary](../summary_en.md#actual-att-selection) and
`calibrated_high_core` in [ng2_model.json](results/ng2_model.json).

## Modeling Target

For contiguous UB output, model outer-axis effects by multiplying a one-dimensional correction by N_G2.
Formulas and coefficients match current ATT. Do not add this specialization to per-axis composition.

## Applicability

`IsNg2Eligible` checks the normalized effective descriptor. Exactly two axes must remain after excluding
statically unit axes; static sizes require `M>1` and `N>1`. UB strides are `[N,1]`, GM strides are
`[is2,is1]`, and `is2<is1` must be provable. Standard contiguous input `[N,1]` fails this input-order
condition and uses the physical 1D model. Unit outer-axis pairs only test degeneration.
Group G's `is2*M<=is1` is an additional experimental control.

Unknown equality between a symbolic outer UB pitch and N retains an NG2 candidate; a statically unequal
pitch selects per-axis composition. This does not establish calibration for noncontiguous UB.
A statically nonpositive N_G2 multiplier selects per-axis composition; symbolic values use a runtime
positivity guard. High-core refits also require the separate [selection conditions](../summary_en.md#actual-att-selection).

## Planning Rationale

First pair one-dimensional `[N]/[is]/[os]` and two-dimensional `[1,N]/[1,is]/[1,os]` descriptors
to test a unit outer axis. Then vary M, N, is1, and is2 to separate volume, inner access, and outer stride.
Freeze current one-dimensional parameters and identify only N_G2.

## Case Design

[cases.csv](cases.csv) records anchors, input-stride calibration, slice extrapolation, and multicore validation.
D/F/G calibrate N_G2; M slices and multicore groups remain independent extrapolation data.
Noncontiguous UB groups examine applicability boundaries, rather than establish accuracy for the contiguous-UB specialization.

## Current Formula

```text
dims = [M,N]
input_stride = [is2,is1]
output_stride = [N,1]
B = M*N*w
B1 = N*w
s = min(is1*w,128)
N_G = (a1+a2*B1)*s
rho = c1+c2*s

C1 = N_G,          k<=2
C1 = N_G*rho,      k>2
N_G2 = (g10+g11*M)*is2+g00+g01*M
N2 = N_base(B,k)+C1*N_G2
```

The one-dimensional correction has output stride 1, making N_GU zero.
Base uses total bytes B; the correction uses B1. is2 remains in elements.
Base, a1/a2, and c1/c2 inherit [current one-dimensional parameters](../one_dimensional/parameters.json).
N_G2 values are in the [parameter record](results/report_en.md#current-n_g2-parameters)
and [ng2_model.json](results/ng2_model.json).

## Validation Requirements

Check paired differences, calibration errors, and independent size, stride, and core-count extrapolation.
Evaluate every sample with the same complete coefficients. Metrics from other models or parameter sets are not substitutes.
Independent measured accuracy for this parameter combination is not archived; old error tables and figures are excluded.

See [experiment conventions](../exploration/experiment_conventions_en.md) and the [case guide](../cases_en.md).

## FP32 transpose with UB row padding

`kHighCoreDensePaddedTranspose` extends `ApplyDensePaddedNddma`. The representative graph transforms contiguous `[4992,64]` to `[128,39,2,32]`, then uses two Permutes and a contiguous Clone to produce `[128,2,32,39]`. The fast transfer transposes the last axes during GM-to-UB copy and pads each 39-element UB row to 40. A 2D plane has dimensions `[64,39]`, GM strides `[1,64]`, and UB strides `[40,1]`.

The existing model covers 32–56 active cores. The independent extension covers 60–64 cores, 48–64 rows, valid width 37–43, no GM row gap and 32-byte-aligned UB rows: `354.5415868065 + 0.2420964395*elements` cycles. At 64 cores, the representative descriptor measured about 948 cycles versus 959 predicted. Holdout errors are 7.48% and 5.22% at 60 and 64 cores. Cores 57–59 and other layouts retain the old model; device template identity and APIs are unchanged.

[Synthetic cases](cases-dense-padded-core-range.csv) cover 48/56 control cores and 60/64 training and holdout cores with rotating GM addresses and normal L2 hint. The [NDDMA runner](../../../../../../tools/modeling/v35/nddma/README_en.md#batch-models) experiment `dense_padded_2d` recollects and fits; [reproduction](../../../../../../tools/modeling/v35/dma/reproduce_transpose_copy.py) uses `twin_893b` to compare default and PGO, accuracy and profiling.
