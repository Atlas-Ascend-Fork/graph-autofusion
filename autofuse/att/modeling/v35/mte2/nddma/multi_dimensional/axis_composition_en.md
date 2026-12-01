# Multidimensional Axis Composition

The per-axis formula applies when neither NG2 nor a physical 1D view is selected. Exclude
static unit axes first. Symbolic axes use `active_j=min(1,ls_j-1)` to mask residuals and prefixes,
with raw strides on the first active axis. Jointly contiguous GM/UB axes use the physical 1D
refit once. See the [selection summary](../summary_en.md#actual-att-selection).
Qualifying packed/sparse rank 3/4 additions replace or scale high-core costs as specified in the
[addition design](../design_en.md). These layouts do not validate the unmodified per-axis formula.

## Modeling Target

Use current one-dimensional parameters for per-axis noncontiguous costs at D=1..5.
Retain one contiguous Base without fitting dimension-specific coefficients.

## Planning Rationale

Compute each axis's stride deviation relative to inner-axis expansion and add its one-dimensional correction.
Freeze every one-dimensional coefficient, then test inheritance on three/four/five-dimensional layouts.

## Current Formula

Order axes from inner to outer:

```text
B = product(ls)*w
B_j = w*product_{t=j..D-1}(ls_t)
is_hat_0 = is0
os_hat_0 = os0
is_hat_j = abs(is_j-sum_{t<j}(ls_t*is_t))+1, j>0
os_hat_j = abs(os_j-sum_{t<j}(ls_t*os_t))+1, j>0
N_D = N_base(B,k)+sum_j N_1'(B_j,is_hat_j,os_hat_j,k)
```

Use original innermost strides and absolute differences plus 1 for outer axes.
Base, corrections, and per-axis rho inherit [current parameters](../one_dimensional/parameters.json).
There is no extra scaling coefficient or repeated Base term.
The formula matches the [overall summary](../summary_en.md#per-axis-multidimensional-model).

## Experiment Design

See the [three-dimensional plan](three_dimensional_en.md) for 3D.
The [4D/5D cases](axis_composition_cases.csv) cover contiguous and two transpose layouts per dimension.
Fix single-core transfers and contiguous UB, scanning:

```text
L4/L3/L2 = [2,4,8,16]
L1 = [4,8,16,32]
L0 = [4,8,16,32,64,128]
block_dim = 1
```

L4 is used only for five dimensions. Interpret actual address relationships and filter spans plus guards.
These experiments cover only their explicit configurations, not all dimensions or multicore generalization.

## Validation Requirements and Status

Compare predictions and measurements by dtype, dimension, layout, and volume, with all parameters frozen.
Measured accuracy for the current parameter combination is not archived.
Old configuration counts, scaling fits, and results under different definitions are excluded.
See the [experiment conventions](../exploration/experiment_conventions_en.md) for shared requirements.
