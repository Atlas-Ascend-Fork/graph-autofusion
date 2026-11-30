# Three-Dimensional Axis-Model Validation

This per-axis formula applies to layouts that cannot form a physical 1D view; contiguous
layouts use the physical 1D refit. Unit axes contribute no stride residual. Validate the
selected branch rather than summing three residuals for contiguous transfers.
See the [selection summary](../summary_en.md#actual-att-selection).
Qualifying packed/sparse rank 3 high-core costs use the [calibration additions](../design_en.md).
Validate those runs separately; they do not establish accuracy for the unmodified per-axis formula.

## Modeling Target

Evaluate current per-axis composition on contiguous, transpose, and noncontiguous GM layouts in three dimensions.
Reuse the common one-dimensional correction without fitting a specialized three-dimensional cost.

## Planning Rationale

Fix one core and the dimensions, then vary layout and GM stride.
Contiguous cases test Base plus axis corrections, transpose cases test inter-axis stride deviations,
and noncontiguous GM cases test physical-stride clamping.
Use one complete parameter set without fitting on validation layouts.

## Case Design

[three_dimensional_cases.csv](three_dimensional_cases.csv) defines descriptors and validation roles.
Scan M, N, K, and noncontiguous input strides; filter actual spans and guards.

```text
M = [2,4,8,16,32]
N = [4,8,16,32,64]
K = [4,8,16,32,64,128]
is0 = [1,8,16,32,64,128,256,512,1024,2048,4096]
block_dim = 1
```

The CSV uses outer-to-inner descriptors, while the formula uses inner-to-outer axes.

## Current Formula

```text
B = M*N*K*w
B_0 = B
B_1 = M*N*w
B_2 = M*w
N3 = N_base(B,k)+sum_{j=0..2} N_1'(B_j,is_hat_j,os_hat_j,k)
```

Effective strides use the absolute-difference definition in [axis composition](axis_composition_en.md#current-formula).
All coefficients come from [parameters.json](../one_dimensional/parameters.json).

## Validation Requirements and Status

Report errors by layout, volume, input stride, and element size, identifying configurations passing safety filtering.
Independent measured accuracy is not archived for this plan. Specialized three-dimensional fits and old
configuration statistics are excluded. See the [experiment conventions](../exploration/experiment_conventions_en.md).
