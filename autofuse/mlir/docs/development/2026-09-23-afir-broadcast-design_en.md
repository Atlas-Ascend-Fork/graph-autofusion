# L-7　Wiring Up the Dead End of `afir.broadcast`—Design

English | [简体中文](./2026-09-23-afir-broadcast-design.md)

**Date**: 2026-09-23　**Corresponding list item**: L-7 (`2026-09-22-afir-elementwise-remaining-issues.md`)

This document records only judgments and evidence. **Of the three preconditions recorded in the L-7 section of the list, two do not hold, and the recorded 'real blocker' was only half right**.
The rewrite is in 'II. Probe Conclusions'. The template's Scope / Non-functional requirements / Security check sections are kept brief.

---

## I. Purpose and Scope

`Broadcast` is the only op in the bridge buffer-form whitelist without a conversion implementation. Graphs containing it fall back to
legacy as a whole, explicitly pinned by the exemption list of `BufferFormSetIsCoveredByAscendCImplementations`.

**This round does**: the **constant-source** tier of `afir.broadcast` (legacy's `Duplicate` branch),
one implementation per side, deleting that exemption list row, and adding bridge UTs and lit.

**This round does not do** (each blocked by independent evidence, see 2.4): legacy's three-axis / four-axis `Broadcast(...)` calls,
and **CPU E2E**—today not a single broadcast graph reaches the execution step of CPU E2E. The three blockers are in 2.4
(**2026-09-29 correction**: that sentence holds only for the segmented tier. The `Duplicate` tier has since gained E2E. See the two corrections in 2.4).

Involved components: Autofuse MLIR (dialect ODS, conversion, tests). No files outside MLIR under `autofuse/` are touched.

---

## II. Probe Conclusions (Run Before Touching Production Code)

Probe method: build the graph in `test/e2e/cpu/cases/load_broadcast_store` → `optimize::Optimizer` +
`codegen::Codegen` → inspect the scheduled AscGraph and AFIR. 8 shapes were run in total.

### 2.1 The Supply Side Is All There; 'Adding Two td defs per Side' Does Not Hold

The progress document's 'Precondition C' listed `Broadcast` as the last row of 'td defs missing on both sides'. In fact this tier needs no defs at all:

| Needed | Already available | Location |
|---|---|---|
| `AscendC::Duplicate(dst, scalar, calCount)` | `AscendC_DuplicateL2Op` | `Basic/OpVecDuplicate.td:37` |
| `src.GetValue(0)` | `AscendC_LocalTensorGetValueOp` | `Core/Tensor.td:252` |
| `SetFlag` / `WaitFlag` + `MTE2_S` / `V_S` | `SetFlagOp` / `WaitFlagOp`, with the enum already containing both tiers | `Basic/OpBlockSync.td:47`, `Core/Attributes.td:202,204` |

By the way: the `AscendC::Broadcast<T, dim, axis>` needed by the three-axis / four-axis tier also exists
(`AscendC_BroadcastL2Op`, `Autofuse/OpVecBroadcast.td`), **and its hand-written emitter
`Autofuse/VecBroadcast.cpp` already prints two local `uint32_t[]` declarations before the call**—the L-7 precondition 'the reg-side
emitter must first print two local array declarations' likewise does not hold.

The `Broadcast` method of `asc_graph_builder.h` already exists (three overloads from `:105` on), as the task brief noted.

### 2.2 The ODS Type Constraint Blocks at the Very Front (The Real Blocker, One Line)

`AFIR_BroadcastOp` uses `TensorOrMemRef<...>`, while **every other bufferizable op uses
`AFIR_BufferizableShapedType<...>`** (`Ops/Elementwise.td:167`, `Ops/Cast.td:42`, `Ops/Data.td:38` ...).
The difference is exactly `AFIR_TargetShapedType`—during lowering, the memref first becomes `!ascendc.local_tensor<...>`,
while the op itself has not been rewritten yet.

Measured by the probe: without that line, even the verifier fails:

```
error: 'afir.broadcast' op operand #0 must be Tensor or MemRef of ... but got '!ascendc.local_tensor<1x1x1xf32>'
error: canonical AFIR operation failed verification after AscendC materialization
```

After changing to `AFIR_BufferizableShapedType`, the whole pipeline runs all the way to conversion before stopping:

```
error: failed to legalize operation 'afir.broadcast'
```

In `05_ascend-select-implementation.mlir`, `afir.broadcast` is the only op without `ascend.implementation`;
descriptors, tmp buffers, loop generation, and memory allocation are all ready.
**This is the scene of 'only one implementation missing'.**

### 2.3 `TransferPlan` Models Only One Vectorized Axis—Holds, but It Only Blocks the Three-Axis / Four-Axis Tier

The scheduled `TensorDescAttr`'s per-axis information is complete (`axis` / `repeats` / `strides` /
`vectorized_axis` / `vectorized_strides`), and legacy's `DimensionCollapse` reads exactly these.
The problem is only that `getVectorizedAxis()` takes `.front()` and `ScheduledTileIndices` gives a single `count`.

**The tile of a two-axis broadcast is indeed two-dimensional** (the `AutoFuseAfterOptimize` of `x8x128`):

```
[1] load0 .y .vectorized = {z0t:0, z1:1}        # The broadcast axis z0t's stride is 0
[2] brc   .y .vectorized = {z0t:128, z1:1}
```

But **with one vectorized axis, the only branch legacy can reach is `Duplicate`**, which is provable:
`BroadcastApiCall::Generate` first checks `IsBroadcastConstantTensor(x)`—it requires **every**
vectorized axis of x to have repeat 1. With only one axis, 'this axis is broadcast' is equivalent to 'all vectorized axes have repeat 1',
so `Duplicate` is necessarily hit first, and the three-axis call with `broadcast_num == 1` is never reached.
The `DataCopy` branch with `broadcast_num == 0`: legacy's own comment says the schedule deletes such nodes
(in the probe, `RemoveRedundantBroadcastNode` indeed deleted them, see 2.4).

**So 'one vectorized axis' and 'the `Duplicate` tier' are the same boundary**, not a cut I picked.

### 2.4 What Actually Blocks CPU E2E Are Four Other Things, None in L-7

**(a) Plan selection: with 2 or more plans, selection fails.** The plan counts of the probe's eight shapes:

| Graph | Plan count |
|---|---|
| `[1] → [128]` (one-dimensional) | **1** |
| `[1,32]→[4,32]`, `[4,1]→[4,32]`, `[1,128]→[8,128]`, `[8,1]→[8,128]`, `[1,128]→[1024,128]`, `[1,2048]→[2,2048]`, `[1,64]→[64,64]` | 2 |
| `[4,1,32]→[4,8,32]` | 3 |
| `load_add_store_128x23x5` / `_128x128x128` (no broadcast, control group) | 1 |

With a unique plan, `HasUniqueCandidatePerSubgraph` passes directly. Otherwise it falls to the ATT cost model of
`SelectWinnersFromModels`, and **the real model contains the ATT solver's own unknowns**,
which cannot be substituted in (the original text printed by `AttCostEvaluator.cpp`'s temporary probe):

```
[PROBE] non-const cost: ((15.89 * block_dim) + 882.09 + load0_Load_AIV_MTE2_contrib)
```

So it always reports `ATT did not provide a complete, constant-cost plan for subgraph 0`.
`AttCostEvaluatorTest` feeds only synthetic constant `ModelInfo`s, so this path **never once ran through on a real graph**.
The control group shows this is not a defect introduced by broadcast, but that broadcast is the first op turning tiling into a real multiple-choice question.

> **Correction (retested 2026-09-29): what blocks is 'templates not unique', not 'plans not unique'.**
>
> On 2026-09-29, `[1,8] → [128,8]` (form A) and `[8,1] → [8,128]` (form B) were retested with CPU E2E cases. For both shapes the
> **plans are unique**; what is not unique is the templates within one stage: `B0Y0` (the broadcast axis inside the tile,
> with brc cache) and `B0Y1` (the broadcast axis scheduled outside the tile, with `RemoveRedundantBroadcastNode` deleting `brc`)
> coexist. `HasUniqueCandidatePerSubgraph` (`PlanSelector.cpp:37`) requires exactly one template per stage,
> so it still falls to the ATT cost model and still reports the same sentence (`AttCostEvaluator.cpp:162`).
>
> That is, (a) and (d) are the same thing—**templates not unique**—and unrelated to the plan count. The table above measures
> the plan count, which is not the criterion for this blocker. Retest details are in
> 'Broadcast CPU E2E Retest (2026-09-29)' of `2026-09-28-afir-vectorized-axis-collapse-design.md`.

**(b) `exec_condition` is not modeled at all.** The remaining plan (Y0) has both Load and Broadcast carrying
`exec_condition = cache_block_split_fused_brc_axis` (brc cache: the whole UB block is computed once,
and Store writes one slice per iteration). A full-tree grep of `autofuse/mlir` for `exec_condition` / `ExecuteCondition`
has **zero hits**, and the bridge neither reads nor rejects it. Copying it over would silently drop this condition.

> **Correction (retested 2026-09-29): dropping it does not compute wrongly, it only misses one optimization.** After forcing `Y0` to be selected,
> two shapes each of form A / form B (including `[1,128] → [1024,128]` and `[1024,1] → [1024,128]`, which must split into multiple passes)
> are element-by-element fully correct on the CPU emulator, while `exec_condition` on those graphs' `load0` / `brc` is indeed
> `kCacheBlockSplitFusedBroadcastAxis`. That condition says 'the whole UB block is computed once and reusable'; not reading it means recomputing per pass—slow, not wrong.
> So (b) should not be listed alongside (a) as a blocker of CPU E2E.

> **Landed (2026-09-30): `exec_condition` now enters `afir.sched`, with the guard wrapped into `scf.if` by the `afir-exec-condition`
> pass.** The landing spot and acceptance are in item 1 of 'Next Steps' in
> `2026-09-28-afir-vectorized-axis-collapse-design.md`.

The other half of the plans (Y1) schedules the broadcast axis outside the tile, and `RemoveRedundantBroadcastNode` deletes `brc` entirely,
degrading the graph to `Load → Store`—**that path lowers today, without a line of Broadcast code**.

**(c) The only shape reaching MLIR codegen cannot emit a legal transfer from Load.** The one-dimensional `[1] → [128]` is
the only shape in the probe with a unique plan and a unique template, and it walks all the way to kernel generation. But the constant-source broadcast's source tile
**is always 1 element** (the criterion is 'repeat 1 on every vectorized axis'), so the Load feeding it must move
4 bytes from GM, while `AscendC::DataCopy` requires element count × sizeof(T) to be 32B aligned. The CPU emulator reports immediately:

```
[ERROR][DataCopyCheck] count * sizeof(T) must be 32B align, current count value is 1.
In NPU mode, no error is reported. The value is rounded down by 32B.
```

'Rounded down to 0'—that is, not one element is moved, and Duplicate spreads uninitialized content.

Legacy does not hit this: its Load always emits `DataCopyPadExtend` (`LoadApiCall::Generate`, shared by v1 / v2).
MLIR also has this path (`DataMovementMapping::Api::DataCopyPadExtend`), but it is gated by
`TargetFeature::DataCopyPadExtend`, and that gate says 'only the reg-base family has this wrapper'
(`AscendTargetProfile.cpp:114`). **That statement contradicts the facts**: `DataCopyPadExtend` is defined in
`autofuse/ascendc/api/datacopy.h`—the mem-side supply directory (`api/`, not `api_regbase/`),
and v1's `LoadApiCall` is using it.

> **Correction (same day, 2026-09-23): this item is fixed, and it is not broadcast-specific.**
>
> When writing 'out of this round's scope', this gate was treated as blocking only broadcast's one 1-element tile. In fact **any**
> graph whose total does not divide evenly hits it: the tile's element count is a runtime TilingData field,
> and the tail block and the full block share the same
> statement, with the tail block being exactly the misaligned pass. It was previously undetected only because the CPU E2E shapes were all `[128]` (f32 512B,
> always aligned). Replacing the 44 `[128]` cases with 2–4 axes turned 26 red immediately, all from this one root cause.
>
> Fix: `DataMovement.cpp` always emits `DataCopyPadExtend`, and `TargetFeature::DataCopyPadExtend`
> is deleted entirely (it has only this one consumer, and its judgment itself is wrong).
>
> **The originally estimated cost was also wrong**: it was not 'the text of 40+ mem-side E2E cases and a batch of lit files all changing'—in fact
> 2 lit files, and none of the E2E `CheckGeneratedKernel`s check it. **For estimates like 'it will affect a lot', grep first and then write**;
> also, both spellings—`DataCopy` (C++ text) and `data_copy_l2` (dialect op name)—must be searched. The first count of 1 missed the latter.
>
> Impact on the broadcast tier: (c) is no longer a blocker, but (a) / (b) / (d) remain, so this tier still has no CPU E2E.

**(d) The reg side equally cannot reach it**: on `Ascend950PR_9599`, the same graph has a unique plan but two templates
(one more being `nddma`). `HasUniqueCandidatePerSubgraph` requires exactly one template per stage, so it
hits the same dead end as (a). The control `load_neg_reg_base_store` has only one template.

**Conclusion**: Not adding CPU E2E this round is not an omission—it is that **today not a single broadcast graph reaches that step**.
Even after completing `TransferPlan` per axis, this remains true. (a) and (b) are each bigger than L-7 and should be separate work items ((c) is fixed, see above).
Doing per-axis `TransferPlan` before them is paving bricks for a road that does not go through.

> **Correction (retested 2026-09-29)**: 'not a single broadcast graph reaches that step' **holds only for the segmented tier**.
> The `Duplicate` tier (source of one element) runs through and computes correctly after (c) was fixed—the paragraph above was written
> after (c) was fixed but without retesting. On 2026-09-29, two CPU E2E cases were added
> (`load_broadcast_duplicate_store_128` / `_8x128`). The segmented tier is still stuck at (a);
> (b) is not a blocker: after forcing `B0Y0`, both forms run through and compute correctly, and ignoring `exec_condition` affects only
> performance. `B0Y0`'s only blocker is (a); the `B0Y1` side has two other independent gaps (`MTE2 → MTE3`
> synchronization not modeled, and GM offsets unconditionally taking 0 when the vectorized axis is emptied out, causing silent miscalculation). They are filed as a list, see
> 'Remaining Issue List (filed 2026-09-29)' of `2026-09-28-afir-vectorized-axis-collapse-design.md`:
> **(a), the silent-miscalculation item, 'actually computing the GM offset' and its strength reduction (B-1 / B-3 / B-5 / B-7) were fixed the same day**,
> together with `MTE2 → MTE3` (B-2). **Both form A and form B now have CPU E2E** (three in total),
> while the generated kernels of the existing 62 cases are verbatim unchanged. All of B-1 ~ B-7 in the list are fixed.

---

## III. Functional Requirements

### Requirement 1: The Conversion Implementation of the `afir.broadcast` Constant-Source Tier

> 2026-11-13 note: This section covers the branch whose **source is one tile** (the third branch of legacy's `BroadcastScalar`).
> The branch with a **bare scalar** source (legacy's first branch `in.is_constant`, the product of the bridge handling ASCIR `Scalar` /
> `IndexExpr` nodes) was not modeled then and could not even be expressed at the ODS level. It was later completed by
> `2026-11-13-afir-broadcast-scalar-source-design.md`: two implementations, `broadcast.scalar.duplicate{,
> _reg_base}`, are registered separately, mutually exclusive with this section's two criteria.

1. **Behavior**: When the source tensor's repeat is 1 on all vectorized axes, emit
   `AscendC::Duplicate(dst[0], src.GetValue(0), count)`, preceded by a pair of scalar read events.
2. **Input**: `afir.broadcast`, with one input, one destination, and on the mem side an extra tmp buffer.
   `TransferPlan` is `ScheduledContiguous` or `Identity`.
3. **Processing**:
   - Criterion: `operand_descs[0]`'s `vectorized_axis` is non-empty, and the `repeats` corresponding to every axis is statically 1;
     `result_descs[0]` shares the same `vectorized_axis`. Otherwise → `unsupported(UnsupportedShape)`, with the whole graph falling back to legacy (today's behavior).
   - `count`: `ScheduledContiguous` uses the `count` of `materializeScheduledTileIndices`;
     `Identity` uses `LocalTensorGetSizeOp`—the same path as unary / binary elementwise.
   - Scalar read synchronization: following legacy's `BroadcastScalar`, with the source on the `VECIN` queue emitting `MTE2_S` and on `VECCALC` emitting `V_S`,
     the `FetchEventID` + `SetFlag` + `WaitFlag` triple. **This pair must be emitted by this pattern itself**:
     `AFIRPipelineSync` pairs by the V pipeline and cannot provide the S pipeline's dependency.
4. **Output**: One `AscendC::Duplicate(dst, v, n)` plus the preceding event pair in the kernel text. No template arguments and no extension headers.

### Requirement 2: Register One Implementation per Side

The calls emitted by both sides are verbatim identical—legacy's `BroadcastRegApiCall::Generate` also calls `BroadcastScalar` when
`IsBroadcastConstantTensor` is true. The only difference: **the mem-side schedule provides a tmp buffer, the reg side does not**
(`BroadcastAscIrCodegenImpl::CalcTmpBufSize → CalcBroadCastTmpSize` vs
`BroadcastAscIrCodegenImplV2` without this override).

`checkTmpBuffer` requires strict equality with the block count the schedule provides, so **one `ApiFamily::Any` cannot cover both sides**.
Two registrations are needed: `MemBased` (`needsTmpBuffer = true`) + `RegBased` (`false`).
This way `EveryElementwiseOpCoversBothApiFamilies` is satisfied by `mem && reg`.

The mem-side tmp buffer **is allocated but not passed to the call**—consistent with legacy: `BroadcastScalar` attaches it to the argument tail
only for int64 / uint64 (`int64_tmp_buf`), and the dtypes this tier accepts contain no 64-bit integers.

### Requirement 3: Delete the Exemption List Row

In `BufferFormSetIsCoveredByAscendCImplementations`, delete the `knownWithoutImplementation = {"Broadcast"}` row.
**Not deleting it keeps its built-in reverse assertion red** ('the name is still in the table but already has an implementation'), which is by design.

### Requirement 4: Element Type Set

`AFIR_BroadcastElementTypes` already has `[I8, UI8, I16, UI16, I32, UI32, UI64, F16, F32]`.
This tier's registration accepts `{f16, f32, i16, i32, ui16}`. **The criterion is 'who legacy's unqualified `Duplicate`
actually binds to', not the supply table's dtype column**: `BroadcastScalar` emits `Duplicate(dst, v, n)`,
and `duplicate.h` places non-template overloads at global scope for int8 / uint8 / int64 / uint64; those four
bind to that wrapper (8-bit first `ReinterpretCast<uint16_t>`, and 64-bit additionally needs a tmp buffer), while the rest bind to `AscendC::Duplicate` through ADL—
exactly the `DuplicateL2Op` this tier emits.

Among the six bits AFIR can model, only `ui8` falls on those four wrappers, so this tier is narrower than legacy by that bit.
`ElementTypeMatrixTest`'s criterion is 'must not be narrower than legacy', handled by its own stated method: add a snapshot table of
`{id, registered, computed from the table}` + the reverse assertion 'the ids in the table must genuinely still be narrower', **without loosening the loop itself at all**.
Accepting `ui8` requires a separate implementation with the `duplicate.h` extension header emitting the wrapper call, out of this round's scope.
Per the rule at the comment in `UnaryElementwise.cpp`, the set is each op's own fact, with no defaults.

### Requirement 5: `materializeScheduledTileIndices` Recognizes 'stride 0 on the vectorized axis'

**This item was forced out by the probe during implementation, not in the original plan, but without it this op breaks as soon as it is wired up.**

> **The implementation location has moved (2026-09-28).** The guard this section describes was written in `materializeScheduledTileIndices`,
> which no longer exists after two-dimensional addressing landed (split into `emitScheduledTransfer`, with the single
> `plan.vectorizedAxis` replaced by multiple `plan.extents`). Following this section cannot be done.
>
> The requirement itself still holds, but **the root cause is gone**: this guard blocks 'computing the length by the axis length', while the new path's length
> already comes from the tensor's own `repeats`—exactly the approach this section says legacy gets right. So it degenerates into
> a smaller problem: a broadcast source's `repeats` are all 1 and both sides' strides are 0,
> which would be entirely removed by rule 1 of the effective-view reduction
> (axes of extent 1 occupy no dimension), emptying `extents` and failing the plan, regressing the op from 'runnable' to 'unsupported'.
>
> Today's landing spot is the tier after `reduceEffectiveView` (`dialect/AFIR/Analysis/TransferPlan.cpp`) empties
> them out: taking the innermost vectorized axis's repeat and its own strides on both sides to build one item, so
> `blockLen` takes that repeat, no outer loop is emitted, and every GM offset term is skipped as zero—verbatim the same solution as this section's requirement of
> 'offsets always 0, length from the tile's own repeat'.

`materializeScheduledTileIndices` computes GM offsets by `tileIndex × tileSize` and the element count by `tileSize`.
That formula's premise is 'this tile advances a whole segment per iteration, with the length being the axis length'. **A broadcast's source does not satisfy it**: on the
vectorized axis its stride is 0 (each iteration reads the same copy) and its repeat is 1. Computed by the original formula, the Load feeding it would move
`tileSize` elements from a GM buffer of only 1 element, plus the iteration offset—**silently out of bounds**, and what goes out of bounds is the Load,
not the Broadcast.

Before Broadcast is wired up, this path is unreachable (graphs containing Broadcast fall back to legacy as a whole), so it is not a live defect today;
after wiring up, it is the first thing hit.

The fix (`TransferPlan.cpp`): read the local-side descriptor's `vectorized_strides[0]`,

- Literal `1`: as-is. All of today's cases take this path;
- Literal `0`: offsets take 0 (also requiring the GM-side descriptor's strides to be all literal 0; otherwise 'offsets are always 0'
  has no basis), with the element count taken from the tile's own repeat on that axis;
- Everything else (including symbolic expressions): **report failure**. This tier was previously also computed as stride 1, and computing that way silently moves
  wrong addresses. No case reaches it today, and reporting failure is far better than guessing right.

The corresponding legacy fact: its offsets and lengths both come from the **tensor's own** descriptor
(`LoadApiCall::Generate`'s `tiler.Offset(current_axis, ub.axis, ub.axis_strides)` and
`CalculateDmaParams(tpipe, ub, ub, ...)`), not from the axis length. What is added here is the only tier of that same fact needed today,
**not** changing `TransferPlan` to per-axis.

---

## IV. Non-Functional Requirements (Brief)

- **Maintainability**: The landing spot is the new `BroadcastElementwise.{h,cpp}` under `conversion/AFIRToAscendC/Implementations/`, reusing `ElementwiseApiFamily.
  h`'s `checkApiFamily` /
  `checkTmpBuffer` / `hasCanonicalDescriptors`, adding no pass, not changing AFIR's three-segment operand division, and not touching the bridge.
- **Testability**: The three-layer division is in section VI.
- **Portability**: No new chip judgments. Both sides are decided by `ApiFamily` querying the TargetProfile, the same path as existing ops.
- **Reliability**: When the criterion fails, return `CapabilitySupport::unsupported`, with the graph falling back to legacy as a whole—equivalent to today,
  never silently producing wrong values.
- **Cross-feature impact**: See section VII.

## V. Performance

Build time: one more implementation registration and one descriptor scan, O(vectorized axis count), negligible.
Runtime: the emitted call is verbatim identical to legacy, with no difference. Memory: the mem-side tmp buffer was already budgeted by ATT,
with no new usage. No new default logs.

## VI. Test Design

Every criterion needs something that turns red:

| Layer | What it pins | Case | What happens if the implementation is removed |
|---|---|---|---|
| bridge UT | `Broadcast` no longer in the exemption list | `BufferFormSetIsCoveredByAscendCImplementations` (exemption table emptied) and `EveryElementwiseOpCoversBothApiFamilies` | With the exemption table emptied and no implementation → the first loop goes red. Registering only one side → the second goes red |
| lit (mem positive) | AFIR → AscendC text: the `MTE2_S` event pair + `GetValue(0)` + `AscendC::Duplicate(`, and `Broadcast` **not appearing** | `afir-broadcast-duplicate.mlir` | Missing the event pair, emitting `Broadcast`, or failing to legalize all go red |
| lit (reg positive) | The same call is also emittable on the reg side, selecting the `..._reg_base` id | `afir-broadcast-duplicate-reg-base.mlir` | The reg side unregistered → no implementation selectable, red |
| lit (both-side negative) | The tmp-carrying one is not selectable on the reg side, and the tmp-free one is not selectable on the mem side | One `not af-opt ... | FileCheck --check-prefix=WRONGSIDE` each in the two preceding files | Merging the two implementations into one `Any` → both go red |
| UT (element types) | The registered set reconciles with `ascir_op_lowering_matrix.csv`, with the `ui8` narrow difference being a pinned snapshot rather than an exemption | `ElementTypeMatrixTest` (the two `kKnownNarrower` rows + the reverse assertion) | The registration set changed / the comparison table changed / the narrow difference got filled without deleting the row—all three go red |
| lit (negative) | Two vectorized axes report unsupported without legalizing | `afir-broadcast-multi-axis-unsupported.mlir` | Loosening the criterion → emits a `Duplicate` that silently computes wrongly, red |

**No CPU E2E this round**; the reason is in 2.4—it is not unwritten, but that today not a single broadcast graph reaches that step. In the three-layer division,
the 'computes correctly' layer is therefore missing; its prerequisites are 2.4's (a) or (c), both outside this round's scope.
(**Added 2026-09-29**: after (c) was fixed, the `Duplicate` tier runs through. See the correction at the end of 2.4's conclusion.)
Requirement 5 (the stride 0 tier) is covered by the mem positive lit: without it, the Load in that case emits
`DataCopy` with the iteration offset and an element count of `zt_size`.

Test command:

```bash
bash ./mlir-test.sh
```

## VII. Cross-Feature Impact (Per `cross_feature_check.md` Item)

| Scenario | Applicability | Description |
|---|---|---|
| SuperKernel Python APIs | Not applicable | `super_kernel/` untouched |
| SuperKernel C++/AOT APIs | Not applicable | Same as above |
| Autofuse graph optimization | Not applicable | No passes added/adjusted and no graph-rewrite changes. The schedule side is untouched verbatim |
| Autofuse Codegen/Backend | **Applicable** | Adds one AFIR→AscendC implementation and tightens `materializeScheduledTileIndices` (requirement 5). **The tightening affects all Loads / Stores**: today all take the stride 1 tier with verbatim identical output. Strides neither 0 nor 1 change from 'computed as 1' to reporting failure, falling back to legacy |
| AscendC API / Runtime interaction | **Applicable** | Newly emits `Duplicate` / `GetValue` / `SetFlag` / `WaitFlag`. Event numbers go through `TPipe::FetchEventID`, the same existing path as `LowerEventRecordOp`. `SetFlag` / `WaitFlag` are paired and emitted within the same basic block |
| Python/C++ mixed bindings | Not applicable | `py_module` untouched |
| Build and packaging | **Applicable (source file list only)** | `conversion/AFIRToAscendC/CMakeLists.txt` adds one `.cpp`. No change to installation paths or artifacts |
| Tests and coverage | **Applicable** | See section VI |
| Performance and logs | Applicable, no impact | See section V |
| Compatibility | Not applicable | No external API, script argument, or artifact layout changes. The ODS constraint is a **relaxation**; previously legal IR stays legal |

## VIII. Security Check (`编码红线.md`)

- Sensitive information / chip type hard-coding: none. Both sides query capability through `ApiFamily`, with no SoC strings.
- External input as indexes / lengths: `count` reuses `materializeScheduledTileIndices`'s output,
  `GetValue`'s index is the literal 0. The criteria first confirm `vectorized_axis` non-empty, `axis` and `repeats` equal length,
  and the axis id findable in `axis`, before indexing. The tier added by requirement 5 accepts only literals and requires `> 0`.
- Integer overflow / division by 0: this tier does no new size arithmetic. Requirement 5's element count is a literal read from the descriptor.
- Resource lifecycles: no resource allocation. The tmp buffer is allocated by the schedule and bound by `MemoryAllocate`.
- ABI/API: no external API changes.
- Graph-rewrite equivalence and determinism: no graph changes. The criterion iterates the `vectorized_axis` array, ordered by the IR, with no hash-order dependency.
- Change scope: no requirement-irrelevant refactoring or formatting.

## IX. Acceptance Criteria

1. The `afir.broadcast` constant-source tier has one implementation per side, emitting calls verbatim identical to legacy's `BroadcastScalar`.
2. `knownWithoutImplementation` is emptied, and `BufferFormSetIsCoveredByAscendCImplementations` and
   `EveryElementwiseOpCoversBothApiFamilies` are all green.
3. The three new lit files (mem positive / reg positive / multi-axis negative) are all green.
4. `bash ./mlir-test.sh` fully green. **The CPU E2E count is still 47**; the reason is in 2.4.
5. List item L-7 and the progress document are rewritten per section II: two of the three originally recorded preconditions are crossed out, replaced by 2.4's four real blockers,
   each with its own landing spot.
