# GatherSimt Modeling Design

## 1. Scope

This document describes the default SIMT path in this repository's
[autofuse/v35/ascendc/api_regbase/gather.h](../../../../../v35/ascendc/api_regbase/gather.h):

```text
GatherExtend -> GatherExtendDefault -> GatherSimt
```

It explains the outer model term, its dependence on `VECTORIZED_AXIS_SIZE`, the
three-stage subtraction method, and the factors belonging to preprocessing or the
GatherSimt main loop. It does not model these specializations:

- `GatherExtendVReg`
- `GatherExtendDataCopy`
- `GatherExtendShortVector`
- `GatherSimtParamFullLoad`

Samples entering those paths invalidate the default-path model.

Distinguish the source path from harness coverage. The original experiment harness
at `SIMT/Modeling/Data_collection/common/executables/standalone_demo_ge` supports:

- `wrapper`: equivalent `GatherExtendDefault`/`CallGatherSimt` preprocessing and
  the GatherSimt body.
- `real_entry`: calls `GatherExtend` through local `gather_real_entry.h`.

Only `real_entry` directly measures the actual `GatherExtend` branch-selection cost.

## 2. Base Model

Represent stage1 preprocessing as `K_pre(CASE, V)`. The initial first-order form is:

```text
K_pre(CASE, V) = K_case,0 + K_case,1 * V
```

`K_case,0` absorbs branch selection, address preparation, CASE-specific magic/shift
setup, `VF_CALL`, and `SetFlag/WaitFlag` costs independent of `V`.
`K_case,1 * V` represents the axis-count-dependent cost of
`GetMagicShiftForVectiorizedSize<V>`.

The proposed total model is:

```text
K_pre(CASE, V) = K_case,0 + K_case,1 * V
a(V) = A0 + A1 * V
T_total = K_case,0 + K_case,1 * V + N_simt * (A0 + A1 * V + b_case(y))
```

## 3. Notation

- `V`: `VECTORIZED_AXIS_SIZE`.
- `CASE`: CASE1, CASE2, CASE3, or CASE4.
- `K_pre(CASE, V)`: preprocessing in `GatherExtend`, `GatherExtendDefault`, and
  empty GatherSimt launch/event synchronization.
- `a(V)`: cost of `ComputeDestPositionAndSrcPosition` per effective loop iteration.
- `b_case(y)`: CASE-specific `CopyInCase*` cost.
- `N_simt`: effective depth of the GatherSimt main loop.
- `S_axis`: axis-shape correction feature.
- `S_stride`: feature associated with `x1_gather_dim_stride`.
- `S_x2`: feature associated with `x2_tensor_size` or index expansion.

The default first-order model is:

```text
K_pre(CASE, V) = K_case,0 + K_case,1 * V
a(V) = A0 + A1 * V
T_total = K_pre(CASE, V) + N_simt * (a(V) + b_case(y))
```

If the harness repeats the whole path `N_outer` times, use:

```text
T_total = N_outer * (K_pre(CASE, V) + N_simt * (a(V) + b_case(y)))
```

## 4. Source Control Flow

Function names and line ranges below were checked against upstream commit
`d038d32686040da33f76b951fd9503f3d90d5b83`; the `gather.h` Git blob is
`388e76d98a7ac2c1aca9d3dac5050758bf8af3df`. This reference documents control flow;
it does not identify the source revision used by the external historical experiments.

### 4.1 `GatherExtend`

Source reference: `gather.h:896-946`.

This function has no internal loop. It selects `GatherExtendVReg`,
`GatherExtendDataCopy`, or `GatherExtendShortVector`, and otherwise enters
`GatherExtendDefault`. Its default-path cost belongs to preprocessing rather than
an additional loop layer.

### 4.2 `GatherExtendDefault`

Source reference: `gather.h:406-452`.

This function also has no loop, but its cost is not constant. It:

1. Obtains physical addresses for `src1`, `src2`, and `dst`.
2. Computes magic/shift values for `x1_gather_dim_stride` or `x2_tensor_size` in CASE2/3/4.
3. Declares eight groups of vector-axis magic/shift variables.
4. Calls `GetMagicShiftForVectiorizedSize<VECTORIZED_AXIS_SIZE>`.
5. Obtains `event_id_v_to_mte3`.
6. Launches `VF_CALL<GatherSimt<...>>`.
7. Executes `SetFlag/WaitFlag`.

Step 4 expands axis setup through compile-time conditions:

```cpp
if constexpr (VECTORIZED_AXIS_SIZE >= 1) { ... }
if constexpr (VECTORIZED_AXIS_SIZE >= 2) { ... }
...
if constexpr (VECTORIZED_AXIS_SIZE >= 8) { ... }
```

Consequently, preprocessing length depends strongly on `V`.

### 4.3 `GatherSimt`

Source reference: `gather.h:253-289`.

There is one main loop:

```cpp
for (INDEX_SIZE_T i = threadIdx * SRC_NUMBER;
     i < ub_actual_size;
     i += threadNum * SRC_NUMBER) {
```

The body initializes `y_offset` and `dst_p`, calls
`ComputeDestPositionAndSrcPosition`, and calls `CopyInCase1/2/3/4` according to CASE.
Thus its per-iteration cost is `a(V) + b_case(y)`.

### 4.4 Stage Templates and Their Meaning

The original experiments use these templates under
`SIMT/Modeling/Data_collection/common/input_templates/demo_ge_stage_variants/`:

- `gather_simt_wrapper.stage1_k0_only.h`
- `gather_simt_wrapper.stage2_compute_only.h`
- `gather_simt_wrapper.stage3_full_case.h`

`stage1_k0_only.h` is a compatibility filename. Its actual behavior is to clear
the GatherSimt body while retaining `GatherExtendDefault` preprocessing,
`VF_CALL`, and event synchronization. Stage1 therefore measures `K_pre(CASE, V)`.

## 5. Modeling `K_pre(CASE, V)`

### 5.1 Structural Decomposition

```text
K_pre(CASE, V) =
  C_GE
+ C_case_magic(CASE)
+ C_axis_magic(V)
+ C_launch_sync
```

- `C_GE`: default-path selection and parameter forwarding in `GatherExtend`.
- `C_case_magic(CASE)`: additional `GetUintDivMagicAndShift` work in CASE2/3/4.
- `C_axis_magic(V)`: compile-time expansion of `GetMagicShiftForVectiorizedSize<V>`.
- `C_launch_sync`: `VF_CALL`, `FetchEventID`, and `SetFlag/WaitFlag`.

### 5.2 First-order Form

Start with a separate linear form for each CASE:

```text
K_pre(CASE, V) = K_case,0 + K_case,1 * V
```

This form supports subtraction against stage2 and stage3. If later measurements
show similar slopes across all four cases, reduce it to:

```text
K_pre(CASE, V) = K_case,0 + K_v * V
```

### 5.3 Influencing Factors

Primary factors are CASE, `VECTORIZED_AXIS_SIZE`, template types `T1/T2`, and
consistent admission to the default path.

In principle, `ub_actual_size`, `offset`, concrete x1/x2 data, and
`indices_pattern` should not significantly affect preprocessing. If they change
stage1 systematically, first check for a residual GatherSimt loop, specialization
selection, measurement noise, or execution-environment variation.

## 6. Definition of `N_simt`

The default `GatherExtendDefault` path calls `GatherSimt` with `SRC_NUMBER = 1`.
The loop begins at `threadIdx` and advances by `THREAD_NUMBER = 2048`.
For kernel latency, use the maximum iteration depth among threads:

```text
N_simt = ceil(ub_actual_size / (THREAD_NUMBER * SRC_NUMBER))
```

Therefore, for the default path:

```text
N_simt = ceil(ub_actual_size / 2048)
```

This definition is unchanged; the outer term now explicitly depends on `V`.

## 7. Modeling `a(V)`: `ComputeDestPositionAndSrcPosition`

### 7.1 Function Structure

Source references: `gather.h:113-124` for the single-axis version and
`gather.h:127-165` for the multi-axis expansion.

The multi-axis version uses compile-time `VECTORIZED_AXIS_SIZE >= 1..8` conditions.
Each axis adds a fixed group of arithmetic operations.

### 7.2 Per-axis Operations

```text
tmp1  = UintDiv(v_offset, magic, shift)
tmp11 = v_offset - tmp1 * vectorized_axis_size
dest_position += tmp11 * vectorized_axis_stride
src_position  += tmp11 * y_vectorized_axis_size_stride
v_offset = tmp1
```

Represent the per-axis cost as:

```text
a_axis = C_div + 2*C_mul + C_sub + 2*C_add + C_mov
```

`Simt::UintDiv` remains the main sensitive operation.

### 7.3 First-order Model

Start with:

```text
a(V) = A0 + A1 * V
```

An axis-shape extension can use:

```text
a(V, S_axis) = A0 + A1 * V + A2 * S_axis
```

Do not promote `S_axis` to a primary model term in the first experiment round.

### 7.4 Relation to CASE

`ComputeDestPositionAndSrcPosition` itself does not depend on CASE. If stage2
still has significant CASE variation after matched stage1 subtraction, first
check exact `CASE/V/T1/T2/axis_shape` matching, residual CASE-specific stage2
logic, compilation-instance differences, and measurement noise.

## 8. Modeling `b_case(y)`: `CopyInCase*`

CASE selection in GatherSimt uses compile-time `if constexpr`, so model each case
separately. The proposed initial forms are:

```text
b_case1(y) = B10
b_case2(y) = B20 + B21 * S_stride
b_case3(y) = B30 + B31 * S_x2
b_case4(y) = B40 + B41 * S_stride + B42 * S_x2
```

`S_stride` corresponds to `x1_gather_dim_stride`; `S_x2` corresponds to
`x2_tensor_size` or index expansion. For now, absorb `negative_index_support`,
the negative-index fraction, and the out-of-bounds fraction into each case's
constant term.

## 9. Three-stage Calibration

### 9.1 Stage1: `K_pre(CASE, V)`

Retain `GatherExtend`/`GatherExtendDefault` preprocessing, launch, and events while
clearing the GatherSimt loop:

```text
T_stage1(CASE, V) = K_pre(CASE, V)
```

### 9.2 Stage2: `a(V)`

Retain `GatherExtend`, `GatherExtendDefault`, the GatherSimt loop, and
`ComputeDestPositionAndSrcPosition`; disable all `CopyInCase*` calls:

```text
T_stage2(CASE, V, ub_actual_size) = K_pre(CASE, V) + N_simt * a(V)
a(V) = (T_stage2 - T_stage1_matched) / N_simt
```

Match CASE, `V`, `T1/T2`, `negative_index_support`, `axis_shape`, and default-path
admission conditions between stage1 and stage2.

### 9.3 Stage3: `b_case(y)`

Restore the complete GatherSimt path:

```text
T_stage3(CASE, V, ub_actual_size) =
  K_pre(CASE, V) + N_simt * (a(V) + b_case(y))
b_case(y) = (T_stage3 - T_stage2_matched) / N_simt
```

Match CASE, `V`, `ub_actual_size`, `T1/T2`, `axis_shape`, and default-path admission
conditions between stage2 and stage3.

### 9.4 Summary

```text
T_stage1 = K_pre(CASE, V)
T_stage2 = K_pre(CASE, V) + N_simt * a(V)
T_stage3 = K_pre(CASE, V) + N_simt * (a(V) + b_case(y))

K_pre(CASE, V) = T_stage1
a(V) = (T_stage2 - T_stage1_matched) / N_simt
b_case(y) = (T_stage3 - T_stage2_matched) / N_simt
```

These matched differences define the calibration scope.

## 10. Default-path Admission Rules

All samples must avoid the three alternative specializations.

### 10.1 Exclude `GatherExtendVReg`

```text
!(VECTORIZED_AXIS_SIZE == 1 && param_size <= 30000 && param_axis_size == 1 && tmp_buf_size > 8192)
```

### 10.2 Exclude `GatherExtendDataCopy`

```text
!(ub_actual_size > 2048 &&
  VECTORIZED_AXIS_SIZE == 1 &&
  Y_VECTORIZED_AXIS_SIZE_STRIDE(1) == 1 &&
  x1_gather_dim_stride >= 2048)
```

### 10.3 Exclude `GatherExtendShortVector`

```text
!(sizeof(int64_t) / sizeof(T1) > 1 &&
  Y_VECTORIZED_AXIS_SIZE_STRIDE(1) == 1 &&
  x1_gather_dim_stride < 2048 &&
  x1_gather_dim_size > 1 &&
  x1_gather_dim_stride % (sizeof(int64_t) / sizeof(T1)) == 0 &&
  ub_actual_size % (sizeof(int64_t) / sizeof(T1)) == 0 &&
  VECTORIZED_AXIS_SIZE(1) % (sizeof(int64_t) / sizeof(T1)) == 0)
```

### 10.4 Recommended Baseline

Start with:

```text
VECTORIZED_AXIS_SIZE >= 2
param_size > 30000
Y_VECTORIZED_AXIS_SIZE_STRIDE(1) != 1
```

Then relax individual variables gradually.

## 11. Modeling Boundaries and Caveats

### 11.1 Linear Preprocessing Is an Initial Hypothesis

`GetMagicShiftForVectiorizedSize<V>` supports the linear hypothesis structurally.
Compiler instantiation, register allocation, and launch variation may still cause
nonlinearity. Fit the first-order form first and inspect residuals.

### 11.2 Verify Stage1 Invariance to `ub_actual_size`

Removing the GatherSimt body suggests that UB size should no longer affect
stage1 latency. Confirm this experimentally rather than assuming it from source.

### 11.3 Use Matched Stage Differences

Mismatch in `CASE/V/axis_shape/T1/T2` mixes preprocessing into `a(V)` or
`b_case(y)` and invalidates subtraction.

### 11.4 Memory Behavior Still Dominates `b_case(y)`

Making `K_pre` explicit does not change the interpretation of `b_case(y)` as
the combined cost of address generation and GM access patterns.

### 11.5 Specialized Paths Invalidate the Model

If a sample enters `GatherExtendVReg`, `GatherExtendDataCopy`, or
`GatherExtendShortVector`, the definitions of `K_pre`, `a(V)`, and `b_case(y)`
no longer hold.

## 12. Conclusion

Calibrate `K_pre(CASE, V)` first, then estimate `a(V)` with known preprocessing,
and finally estimate `b_case(y)`. Combine them as:

```text
T_total = K_pre(CASE, V) + N_simt * (a(V) + b_case(y))
```

With the initial first-order terms:

```text
K_pre(CASE, V) = K_case,0 + K_case,1 * V
a(V) = A0 + A1 * V
T_total = K_case,0 + K_case,1 * V + N_simt * (A0 + A1 * V + b_case(y))
```

This definition follows the referenced `gather.h` control flow and the behavior
of the stage1/stage2/stage3 experiment templates.
