# Vectorized-Axis Segmentation Unification: Retiring Broadcast's Multi-Axis Packing — Design

English | [简体中文](./2026-09-28-afir-vectorized-axis-collapse-design.md)

**Date**: 2026-09-28
**Predecessor**: `2026-09-23-afir-broadcast-design.md` (L-7; the constant-source `Duplicate` tier is wired)
**Probes**: `scratchpad/brcprobe` (a single-file tikicpulib with an instrumented copy of the primitives tracing) and `scratchpad/copyslack` (P6); conclusions in the "probe conclusions" section

---

# Introduction

## Purpose

Unify legacy stage-2 axis merging's **two implementations** (`GenerateVectorizedAxisMergeStatus` and Broadcast's dedicated
`DimensionCollapse`) into one on the MLIR side, and lower `afir.broadcast` per the unified model:
**outer normal segments become `scf.for`; the innermost two segments go to a fixed-form two-axis AscendC API**.

This yields three verifiable results:

1. The backend API's argument count no longer grows with tensor rank — legacy's three-axis / four-axis `Broadcast` forms are no longer needed on the MLIR route;
2. **`Or`-simulated broadcast structurally disappears from the calls MLIR emits** (criterion and evidence in "probe conclusions" P2 and "Functional Requirement 7");
3. elementwise and broadcast share one segmentation analysis, and later ops reuse the same extension point.

Target readers: Autofuse MLIR codegen developers and reviewers.

## Scope

**Doing this time**:

- `dialect/AFIR/Analysis/` gains the vectorized-axis segmentation analysis, replacing `TransferPlan`'s single-axis assumption;
- `conversion/AFIRToAscendC/` gains a shared outer-loop generation helper;
- `afir.broadcast`'s **single-broadcast-segment** tier (both segment directions) registers an implementation on each side;
- `afir.broadcast`'s **multi-broadcast-segment** decomposition (N broadcast segments → N two-segment calls), with coverage strictly exceeding legacy's four axes;
- Unary / binary / ternary elementwise switch to the new analysis, with **single-segment generated text verbatim unchanged**.

**Not doing this time**, each with its own reason:

| Not doing | Reason |
|---|---|
| `RemovePad` modeling | It solves low MTE3 bandwidth utilization under small unaligned tail axes, orthogonal to axis merging; a separate PR |
| camodel performance verification | The parts are all there (`RUN_MODE=sim` + `ccec` + `libruntime_camodel.so`), but it is a second parallel build + run path; a separate PR. See "Performance"'s execution performance |
| Plan selection (a) and `exec_condition` (b) | Predecessor document 2.4; each is larger than this requirement, and neither is solvable by axis merging |
| Segmentation of reduce / transpose / gather / concat / split | **Each op is analyzed and supported separately**. The segmentation analysis is reusable, but the segment semantics differ (reduce is "accumulate", not "re-emit the same API", and the loop-generation helper needs a new tier); doing them together mixes several criteria into one round |
| ~~Load / Store segmentation~~ | **Done this time**, see below: without it, broadcast graphs cannot even reach conversion |

**About Load / Store (an in-scope expansion, reasons below)**: the API design section originally planned to keep only
`materializeScheduledTileIndices`'s 0/1 branch for GM offsets. During implementation this retention turned out to have an unforeseen
consequence — **no multi-segment graph can reach conversion today**:

- Load lands in the `vectorized_strides.front() == 0` tier (a broadcast source's outermost segment is the broadcast segment); that tier requires
  the GM-side strides to be all 0, while a broadcast source's GM input is one contiguous run; and the element count takes the repeat on
  `plan.vectorizedAxis`, which is 1 on broadcast axes rather than the actual length;
- Store goes through the same function; its `front()` is the inner segment's element count (say 8) — neither 0 nor 1, so it fails directly;
- And **the descriptor on one SSA value must be consistent** (`InvalidBinding: conflicting canonical
  descriptors`), so Load / Store cannot each be given a separate single-axis descriptor to bypass it.

The root cause is not the "broadcast axis stride is 0" convention — **that convention is right, and it is exactly the one that lets
neither side need special-casing**. In legacy it dissolves naturally in two places: `Tiler::Offset` (`codegen/codegen_kernel.cpp:639`)
is just a dot product `Σ axis index × stride`, where the `stride == 0` branch simply prints one fewer term;
`CalculateDmaParams` (`codegen/api_call/utils/api_call_utils.cpp:116`) drops whole axes whose gm and ub strides
are both 0 from the movement shape. **The root cause is the MLIR side using stride as a classification label and then taking sizes from axis lengths.**

So this time it is changed together, with the criterion aligned to legacy:

| | Before | After |
|---|---|---|
| GM offset | `tile index × findAxisValue(split axis, AxisSize)` | `tile index × the segment's whole-block element count`; always 0 when the split axis is not in this segment |
| Element count | Branching on `front()` to take the axis length or the repeat on broadcast axes | The product of the segment's extents after dropping stride-0 segments (with tail-block correction) |
| The `front()` 0/1 branch | Present | **Deleted entirely** |

**"Asking the schedule for axis lengths" stays, and should stay**: the tail-block length (`materializeTailAwareTileSize`) asks
"how long is this axis this pass", which the descriptor's `repeats` — the whole tile's length — cannot answer.
What is eliminated is "passing axis lengths off as tensor sizes", not "querying the schedule".

**Two measured boundaries (both since fixed in follow-up commits)**: `afir::materializeSizeAt` builds two kinds of ops in place,
and the conversion layer was prepared for neither.

The first is `afir.symbolic_eval`. Before conversion this op has already been cleared by `AFIRMemoryAllocatePass`
(it runs `populateSymbolicLoweringPatterns` at its end), so it is absent from the input; but conversion's patterns
**build it themselves** — materializing a non-literal stride / extent produces exactly it. The newly built op has nobody to legalize it, so dialect
conversion rolls back the **entire** pattern, reporting `failed to legalize operation 'afir.load'`, which looks like the
criterion broke. During this requirement's implementation the workaround was "the split-axis term gets replaced by `tileSize` / `tailAwareSize` while the rest are
literals"; afterwards the same pattern set was added in `ConvertAFIRToAscendCPass`, pinned by
`afir-symbolic-segment-extent.mlir` (commenting out that line turns only it red).

The second is `afir.tiling_param` (the free symbols in descriptors bind to it), whose failure shape is worse than the first: it was previously built with a **freshly created `OpBuilder` of its own**, outside dialect conversion's bookkeeping,
so `applyFullConversion` did not even know it was illegal — that op was left verbatim in the lowered function, **without a single diagnostic**. Both spots needed fixing: `materializeSizeAt` binds symbols with the caller's `builder` (the
`OpBuilder &` overload of `getOrCreateTilingParam` temporarily moves the insertion point to the entry block's top and restores it before returning), and `LowerTilingParamOp` accepts the one without the
`ascend.implementation` attribute (implementation selection runs before conversion, so the newly built one cannot have that attribute;
admitting it cannot select wrong — `afir.tiling_param` has exactly one implementation repo-wide). Phase A
(`AFIRMaterializeTilingParamsPass`)'s `collectRequiredSymbols` also gained the scan over tensor descriptors'
`repeats` / `strides` / `vectorized_strides` — it self-describes as collecting "every runtime size symbol of the kernel body", and descriptors were not among them, so "newly built in conversion" is a shape that really happens.
Pinned by `afir-tiling-param-created-in-conversion.mlir` (phase A not walking that route) and
`afir-tiling-param-descriptor-symbol.mlir` (phase A's own scan).

Components involved: Autofuse MLIR. **No file outside MLIR under `autofuse/` changes**, especially not
`autofuse/ascendc/api/broadcast.h` or `autofuse/optimize/`.

---

# Overall Description

## Software Overview

### Project Introduction

Legacy's axis merging has **two stages**, partitioned by what they act on:

| | Stage 1 (graph-level) | Stage 2 (instruction-mapping level) |
|---|---|---|
| Landing point | `optimize/optimize.cpp:845` `MergeContinuousAxis` | Inside `ApiCall::Generate` |
| Acts on | The whole-graph shared iteration space (`ApplyMerge` rewrites the axis set) | A single instruction's parameters, without changing the graph |
| Constraint | Must be whole-graph consistent (tiling / block splits / memory planning / the cost model all read it) | Only this op's operands need agree; can be more aggressive |

The two stages are necessary structure, not historical baggage: stage 1's product must be one whole-graph-agreed axis set, and stage 2's product differs per op.
The industry is isomorphic — TorchInductor's scheduler-side `simplify_and_reorder` corresponds to stage 1 and Triton codegen-side tiling
to stage 2; MLIR upstream has the `linalg` collapse + `vector` flatten two layers; and PyTorch TensorIterator's
`coalesce_dimensions` is verbatim isomorphic to `CheckAxisContinuous`'s criterion.

**The defect is not in having two stages but in stage 2 having two implementations with different criteria**:

- `codegen/api_call/utils/api_call_utils.cpp:343` `CheckAxisContinuous` — checks for every operand that
  `stride[i] == stride[i+1] × repeat[i+1]`; the industry-standard criterion;
- `codegen/api_call/broadcast/broadcast_api_call.cpp:40` `DimensionCollapse` — merges adjacent axes whose
  `is_brc` (`repeat_in != repeat_out`) flags match, **without checking stride continuity**.

The latter is not "more aggressive in another dimension" but **a weaker criterion**: when aligned padding appears on the UB tile (`AxisAttr` has an `align` field),
two adjacent normal axes get merged with sizes multiplied directly by `GetFormerMergedSize`, and that product does not equal the actual memory span.
No live triggering case was found (all measured tile axes have `align` 1), so it is not claimed as an existing defect, but it should not be carried into the unified implementation.

**The MLIR side today has neither stage 2 nor a third copy** — it took stage 1's result for free: in the 4D elementwise
`77x5x92x7` `afir.asc_graph`, z0/z1/z2/z3 have already been merged into one `z0z1z2z3` (size 247940),
and by the time MLIR gets it, `vectorized_axis = [6]` has one axis. Elementwise passes and broadcast does not
precisely because stage 1 can merge pure-elementwise graphs to the end but cannot merge broadcast graphs to the end (broadcast and normal segments alternate).

### Product Environment

- **AscendC**: this design only **changes which call form is emitted**, neither adding nor modifying any function signature in
  `autofuse/ascendc/api/broadcast.h`. Both forms used are ready-made (see "Functional Requirement 3"'s form table).
- **CANN Toolkit**: depends on the native `AscendC::Broadcast<T, 2, 1>` (`compiler/ascendc/include/highlevel_api/`),
  whose v220 implementation is in `impl/pad/broadcast/broadcast_v220_impl.h`. No version-floor change — legacy already uses the same API.
- **External API boundary**: none. This design is entirely MLIR-internal C++, exporting no symbols, touching no Python bindings, and changing no run-package layout.

## Probe Conclusions (run before touching product code)

Probe method: **copy** `autofuse/ascendc/api/broadcast.h`, insert a printf at each leaf primitive, and run f32 with a single-file g++ linked directly to tikicpulib (Ascend910B1). Product code untouched by a single word.
`ICPU_RUN_KF` runs in a forked child process, so host-side global counters cannot see it; the marks must print directly inside the kernel.

### P1: The Core Equivalence Holds

The three-segment form `[A normal][B brc][C normal]` (A=3, B=4): legacy's three-axis form and "outer for + two-segment call"
agree on C ∈ {8, 32, 128}, all PASS.

### P2: `Or` Appears Only on the "Outer Normal Segment Kept Inside the API" Route

The measured primitives (not deduced from code):

| Emitted argument form | Lands in | Primitive |
|---|---|---|
| `src_m=1, src_k=Z, src_z=0` | autofuse `BroadcastFirstDim` | `Copy` (`srcRepStride=0`); when Z ≤ one block, a single counter-mask `Copy` |
| `src_m=M, src_k=1, src_z=0` | native `Broadcast<T,2,1>` → v220 `TwoDimBroadCastLastDim` | `Brcb` + `Copy` + `GatherMask`, with B ∈ {8,9,32,33,209} and A=64/B=7 all PASS |
| `src_m=M, src_k=1, src_z=Z` (legacy three-axis) | autofuse `BroadcastMiddleDim` | **`Or`** (Z > 8) / `MiddleDimWithCopy:Copy` (Z ≤ 8) |

That is, **legacy lands on `Or` for every measured shape with Z > 8, while the unified scheme uses only `Copy` throughout**.
Legacy's four-axis `(A,1,A,1)` pattern also hits `Or` (P4's C2 measured `MiddleDim:Or(tail)`), which the decomposition turns into `FirstDim:Copy`.
`Or` appears only at `broadcast.h:79` / `:88`, and the `Or` version in CANN's native implementation also exists only in
`broadcast_common_utils.h`'s `TwoDimBroadCastDimAlign` / `LoopBroadCast`,
which v220's `TwoDimBroadCastLastDim` does not walk.

### P3: The Inner Segment's 32B Alignment Is a Pre-existing Prerequisite, Not New to This Design

When `Z × sizeof(T) % 32 != 0` (Z ∈ {9, 12, 33, 209}):

- **Zero errors, zero SIGABRT, wrong results** (A=1). Mechanism: `dst_rpt_stride = Z × sizeof(T) / 32` truncates on division,
  so each repeat advances `floor(Z×4/32) × 8` elements instead of Z — first wrong idx=8 at Z=9, idx=32 at Z=33,
  idx=208 at Z=209, matching the formula.
- **Legacy emits the same shape with three-axis parameters and errs verbatim identically** (Z=9: 28/36, first wrong idx=8; Z=33: 100/132, first wrong idx=32;
  Z=209: 628/836, first wrong idx=208). `MiddleDim`'s `Or` route carries the same 32B assumption,
  and its `dstBlkStride` truncates the same way.
- With A > 1 and unaligned, both routes SIGABRT (the sub-tensor start address's 32B check).
- CANN's native `TwoDimBroadCastFirstDim` has an explicit `ASCENDC_ASSERT(numBlocks * sizeof(T) % ONE_BLK_SIZE == 0)` for this;
  autofuse's wrapper does not.

**Conclusion**: this is an undocumented prerequisite of `broadcast.h` as a whole, violated the same way by both routes.
**This design needs no new alignment backstop** — inheriting the same scheduling invariant suffices (assumption table row 4).
Segment direction B (the broadcast segment innermost) is not subject to this — P2's table's second row passes with B=9/33/209,
because `TwoDimBroadCastLastDim` has the Align220 / NotAlign220 variants.

### P4: Multi-Broadcast Segments Can Be Decomposed Compiler-Side (the overlap probe)

Decomposition rule: **inner to outer, one two-segment call per broadcast segment**, with outer broadcast segments copying the
already-computed block using "offset by one whole block + repeat minus one" — `Broadcast(dst[blk], dst, 1, blk, 0, K-1, blk, 0, tmp)`.
The source region `[0, blk)` and the write region `[blk, K×blk)` are exactly staggered, so `src == dst` **does not actually overlap**.
Legacy's four-axis form writes it exactly this way internally (from `broadcast.h:528` on).

| Shape | legacy | Unified decomposition | Measured primitives |
|---|---|---|---|
| C1 `(1,B,1,B)→(A,B,A,B)`, A=3 B=8 | PASS | PASS | legacy: `MiddleDimWithCopy:Copy` + `FirstDim:Copy`; unified: `FirstDim:Copy` ×2 |
| C2 `(A,1,A,1)→(A,B,A,B)`, A=8 B=3 | PASS | PASS | legacy: native `<T,2,1>` + **`MiddleDim:Or`**; unified: native `<T,2,1>` + `FirstDim:Copy` |
| C3 five segments `(M,1,N,1,K)→(M,B1,N,B2,K)`, 2×3×4×2×8 | **ASSERT (no five-axis overload)** | PASS | `FirstDim:Copy` ×2 |

Three conclusions:

1. **The overlapping-write form is correct**, and the unified decomposition matches legacy on the two patterns legacy can do.
2. **The C2 cell needs legacy's `inter_buf` relay, which the decomposition does not** — once the outer normal segment is lifted into a loop,
   the two passes can be freely ordered, and the inner block writes directly to dst's final position. The larger tmp the scheduler provides may therefore go unused;
   it is already within ATT's budget and takes nothing extra.
3. **Coverage strictly exceeds legacy**: C3 makes legacy `ASSERT(false)` directly.

**A `PipeBarrier<PIPE_V>` is needed between the passes** (legacy emits one too). **This one cannot be verified by the probe** —
the CPU simulator executes sequentially and cannot detect a missing barrier. So its basis is legacy precedent, not measurement.

**A prerequisite probed along the way**: counter-mode `Copy`'s size check requires the destination tensor to have extra slack from its start.
When the last-segment sub-tensor exactly fills its space it reports "needs at least 1792 bytes, while current tensor size is only 1536 bytes"
(`kernel_operator_data_copy_intf_impl.h:594`, a CPU-debug assert). After adding 256 B (one repeat granularity),
C1 passes on both sides, showing the actual write is within range and those 256 B are the check's conservative slack. **I did not derive the exact formula and will not invent it in the document**. Legacy's four-axis form hits the same thing (both sides fail equally with a tight buffer), so legacy running in production
shows the scheduler's tile sizes satisfy it — but this must be confirmed before implementation; it is listed in the assumptions table.


### P6: Counter-Mode `Copy`'s Destination-Tensor Size Check (assumption table row 7; the pre-implementation check)

Probe: `scratchpad/copyslack`, a single-file g++ linked directly to tikicpulib (Ascend910B1, f32), calling the product's
`BroadcastFirstDim` directly and changing only the destination `LocalTensor`'s `SetSize`.

**The check's formula was measured out**; it reads the destination tensor's `GetSize()` and is independent of the passed-in `repeatTime`:

```
elemsPerRepeat = 256 / sizeof(T)                       // 64 for f32
n              = ceil(Z / elemsPerRepeat)              // Z is counter mode's element count, i.e. dst_k
tail           = Z - (n - 1) * elemsPerRepeat
required_bytes = (n - 1) * floor(Z * sizeof(T) / 32) * 32 + tail * sizeof(T)
```

Measured alignments (`(dst_m, Z, dst_size)` → the reported needs-at-least): `(2,192,384)`→1792, `(1,128,128)`→768,
`(5,384,1920)`→7936, with `(3,192,576)` and `(1,65,65)` passing. **When `Z ≤ 256/sizeof(T)`, `n = 1` and
`required = Z × sizeof(T)`, which always passes** — all of today's single-segment cases sit in that cell.

**Three points differing from the document's original inference**:

1. **It is not a constant 256 B of slack**. The gap grows with `Z`: at `Z=384` it is 7936 vs 7168. The
   "add 256 B and it goes green" seen at the end of P4 was just the `Z=192` cell's number.
2. **It also blocks Functional Requirement 3's form A**, not just Functional Requirement 4's i-th pass: `(dst_m=2, Z=192)` reports directly.
   The criterion is `dst.GetSize() × sizeof(T) ≥ required_bytes(Z)`, and form A's last outer-loop pass has exactly
   `K × Z × sizeof(T)` available.
3. **It is not a correctness prerequisite**. After enlarging the destination tensor past the check, checking element-wise with a sentinel: not one byte outside the write region was touched, and everything inside is element-wise correct — `(1,192)`, `(2,192)`, `(1,128)`, `(5,384)`, `(1,384)`, and the i-th-pass form's
   `(3,192)`, `(3,384)`, `(4,64)`, `(8,8)` all give `wrong=0 touched_beyond=0`. That is, the API writes only
   `dst_m × dst_k` elements, and the check's `n = ceil(count/elemsPerRepeat)` model is conservative relative to the actual write.

**Conclusion and landing point**: no new compile-time backstop, and no tier is reverted to unsupported because of it — the `Z` and `K` in the criterion are
symbols on real graphs (tile sizes), undecidable at compile time, and "undecidable → unsupported" would shut the whole tier off.
Legacy's `BroadcastOneAxis` emits the verbatim same call and carries the same exposure today; this design does not widen it.
The check only SIGABRTs under the CPU simulator (`ASCENDC_CPU_DEBUG`); there is no such check on the NPU.
If a backstop is really wanted, the correct landing point is **the scheduler leaving enough `required_bytes(Z)` for the broadcast destination tile**, which is `optimize/`'s business,
outside this design's scope.


### P5: A Gap Orthogonal to Axis Merging, Probed Out

`RemovePad` is not in `bridge/AfirBuilder/AfirBuilder.cpp:59`'s op registry,
and a whole-tree grep of `autofuse/mlir/` finds zero hits → graphs containing it fall back to legacy whole.
This is both the current safety backstop (unaligned-tail-axis broadcast graphs cannot get in, so they never hit P3)
and an independent gap: it solves low MTE3 bandwidth utilization under small unaligned tail axes, orthogonal to axis merging; a separate PR.

> **Correction (verified 2026-09-30 when `RemovePad` was wired)**: the parenthetical "so it never hits P3" **has the causality backwards**.
> What blocks P3 is not "graphs containing `RemovePad` cannot get in" but `classifySegments`'s
> `provablyEqual(outer.strides[dst], inner.extent)` (`Broadcast.cpp:334`) plus the reg side's density criterion:
> in the unaligned template, `RemovePad` is inserted **after** broadcast, and broadcast itself is still `kAligned`, so its destination's
> outer-segment stride is `Align(Z, 32/sizeof(T))`, which fails that criterion on the spot when `Z` is unaligned.
> So wiring `RemovePad` **does not** expose P3: in such graphs `broadcast` still reports unsupported.
> Relaxing that density criterion (as the `classifyExtendSegments` comment says, "the tail position changes to read by stride") and blocking P3 are
> **two faces of the same change** — when emitting by row pitch, `dst_rpt_stride` is always divisible. Whoever makes that change must also add padded positive cases.
> See `2026-09-30-afir-remove-pad-design.md`'s "Things not done, item 1".


## Software Functions

1. One vectorized-axis segmentation analysis: reads `TensorDescAttr`'s per-axis info and merges, by stride continuity, all operands simultaneously, outputting the segment list.
2. One outer-loop generator: when the segment count > 1, generates nested `scf.for` and offsets each operand to the innermost window.
3. The lowering of `afir.broadcast`'s single-broadcast-segment tier, covering both segment directions.
4. `afir.broadcast`'s multi-broadcast-segment decomposition, one two-segment call per segment, inner to outer.
5. elementwise switches to the same analysis, with single-segment behavior unchanged.
6. One testable invariant: broadcast calls emitted by MLIR never land on `Or`.

## Design Constraints

- **CANN Toolkit**: no new version requirements.
- **ABI/API**: no external API changes; all MLIR-internal C++.
- **Build and packaging**: only `conversion/AFIRToAscendC/CMakeLists.txt` and `dialect/AFIR/Analysis/CMakeLists.txt`
  each gain source files; installation paths and artifacts unchanged.
- **No hardcoded chips**: the two segment directions are chosen by the **segments' stride forms**, not by SoC strings;
  the two sides (mem / reg) query TargetProfile via `ApiFamily`, the same route as existing ops.
- **Logging**: the new compile-time code runs one segmentation per op (O(segment count × operand count)), with no new default logging.
- **SuperKernel decoupling**: `super_kernel/` untouched.

## Assumptions and Dependencies

| Prerequisite | Status | Basis |
|---|---|---|
| The bridge already passes per-axis info fully into `TensorDescAttr` | **Verified** | `AFIRAttrs.td:119`'s `axis`/`repeats`/`strides`/`vectorized_axis`/`vectorized_strides`; `afir-broadcast-multi-axis-unsupported.mlir:31` is the empirical proof that two-axis info arrives completely |
| With multiple axes, `sched.axis` orders the vectorized axes after `loop_axis` | **Verified** | The same file's `afir.sched = <axis = [3, 4, 2, 5], loop_axis = 4>` with `vectorized_axis = [2, 5]` |
| `AFIRPipelineSync` finishes before conversion | **Verified** | Pass dump order `04_afir-pipeline-sync` → `06_convert-afir-to-ascendc`. This decides the new loops must be generated at the conversion layer (see "Functional Requirement 2" processing point 3 and "Security Check" G3) |
| Broadcast and its upstream tiles' tail axis is 32B aligned | **Verified (scheduling invariant)** | `optimize/platform/v1/template/unaligned_template.cpp:86`'s comment: "nodes up to and including broadcast have normally aligned tail axes; nodes after broadcast do not get 32B tail alignment", with `RemovePad` inserted after broadcast |
| Graphs containing `RemovePad` do not enter MLIR today | ~~Verified~~ **Expired (2026-09-30)**, but **this design does not depend on it** | At the time: `AFIR_BRIDGE_OPERATION_REGISTRY` had no `RemovePad`. Now it is in the table (`afir.remove_pad`), and this design's alignment premise does not rest on this — it rests on the "destination must be dense" criterion, see P5's correction |
| The scheduler has prepared the tmp buffer for the two-broadcast-segment case | **Verified** | `ascir/reg_func/broadcast.cpp:60` `NeedExtraTmpBuf`'s criterion is exactly `brc_num == 2`; on hit it walks `GetExtraTmpBuf`, returning **one** (larger, `broadcast.cpp:54`). The MLIR side's `checkTmpBuffer` (`ElementwiseApiFamily.cpp:105`) checks block count, not size, so the boolean `needsTmpBuffer` suffices as-is |
| Counter-mode `Copy`'s destination-tensor slack requirement is satisfied | **Confirmed: it is not a correctness prerequisite but the CPU-debug check's conservative model** | Probe conclusion P6. The check reads the destination's `GetSize()`, with the formula measured (see P6); the actual write falls strictly within `dst_m × dst_k` with correct results, verified with sentinels over 8 shape groups. So **no tier is reverted to unsupported over this**, but it is a hard failure on the CPU side (tikicpulib / E2E); the landing point and criterion are recorded in P6 |

---

# Requirement Analysis and Design

## Overall Introduction

The data flow (one op's lowering):

```
TensorDescAttr (per-axis axis/repeats/strides/vectorized_*)
      │
      ├─► collapseVectorizedAxes()        ← stage-2 axis merging, one implementation
      │        outputs VectorPlan{ segments[] }, each segment { extent, strides[operand] }
      │
      ├─► segments.size() == 1 ──► emit the API directly, count = segments[0].extent   [all elementwise walks this today; text unchanged]
      │
      └─► segments.size()  > 1 ──► materializeVectorizedSegments()
                                       generates the normal segments' scf.for (elementwise keeps the innermost 1 segment, brc keeps 2)
                                       each operand's LocalTensorSubIndexOp to the innermost window
                                       ├─► |Bset| ≤ 1: the innermost window emits one API call
                                       └─► |Bset| ≥ 2: one pass per broadcast segment, inner to outer,
                                             with PipeBarrier<PIPE_V> between passes (Functional Requirement 4)
```

Control-flow boundary: the segmentation analysis lives in `dialect/AFIR/Analysis/` (pure attribute reading, no IR changes); loop generation lives in
`conversion/AFIRToAscendC/` (builds IR). The dividing line is "compute" versus "emit".

## Functional Requirements

### Functional Requirement 1: The Vectorized-Axis Segmentation Analysis

1. **Introduction**

   Given an AFIR op with canonical descriptors, merge its vectorized axes into segments by stride continuity,
   each segment recording its extent and **each operand's own** stride. This is the sole MLIR-side implementation of legacy's stage-2 axis merging.

2. **Input**

   The op's `afir.operand_descs` / `afir.destination_descs` / `afir.result_descs` (`TensorDescAttr`) and
   `afir.sched`. Requirements: `vectorized_axis` non-empty; `axis` and `repeats` equal length; every `vectorized_axis`
   findable in `axis`. Any violation → return `failure()`, reported by the caller as `MissingInformation`.

3. **Processing**

   From innermost outward, for candidate axis `i` (the current segment's innermost axis being `j`): if for **all** participating tensors
   `stride[i] == stride[j] × repeat[j]`, merge `i` into the current segment (extents multiplied); otherwise close the segment and open a new one.
   The criterion is verbatim identical to `CheckAxisContinuous`, and to PyTorch's `can_coalesce`.

   - Broadcast axes (stride 0) merge only with stride-0 axes: `0 == 0 × r` is always true, and `s == 0 × r` is always false when `s ≠ 0`.
     This is not a special case but the natural result of the same criterion — **the predecessor document's "Requirement 5" special case, which branched
     `vectorized_strides.front()` on the literals 0/1, is thereby deleted, not retained**.
   - Symbolic expressions: compare when statically decidable; when not, always **close the segment** (the conservative direction: one more segment is just one more loop level,
     while one fewer segment computes wrong addresses).
   - Segments whose `extent` is the literal 1 are skipped outright, never entering the list.

4. **Output**

   `VectorPlan{ SmallVector<VectorSegment> segments; }`, ordered outer→inner.
   `VectorSegment{ Value extent; SmallVector<Value> operandStrides; SmallVector<Value> destinationStrides; }`.
   An empty `segments` means this op has no work on the vectorized axes; the caller reports unsupported.

### Functional Requirement 2: The Outer-Loop Generation Helper

1. **Introduction**

   `materializeVectorizedSegments(op, builder, plan, transferPlan, tiles, apiWindowSize)`:
   for every segment in `segments` beyond the innermost `apiWindowSize` segments, generates one `scf.for` level, moves the insertion point into
   the innermost loop body, and returns each tensor's values offset to the current iteration's start plus the window segments' element counts.

2. **Input**

   `VectorPlan` (Functional Requirement 1's product), `TransferPlan` (for tail-block lengths), the target-dialect tile values given in
   `plan.tensors` order, `apiWindowSize` (elementwise passes 1, broadcast passes 2), and an `OpBuilder`.

   Taking `OpBuilder &` rather than `ConversionPatternRewriter &`: this function uses only `create` and
   `setInsertionPoint`, and `OpBuilder::create` walks the listener, so passing a rewriter in still enters its
   bookkeeping. Using the base class is only so UTs can construct a caller; `materializeScheduledTileIndices` has this signature too.

   `plan.segments.size() < apiWindowSize`, `tiles` and `plan.tensors` differing in length, or unmaterializable size
   expressions all return `failure()`.

3. **Processing**

   - Outer to inner, build `scf.for %iv = 0 to extent step 1` for each segment (no `iter_args` — in buffer form no
     SSA values flow out of the loops, the same shape as `LoopGenerate`'s tile loops). The upper bound is computed **before** the loop is built,
     otherwise it lands inside the loop body, dominating neither the loop header nor saving the computation.
   - **Segment extents multiply per axis, with the split-axis term replaced by the tail-block-corrected length**. This was forced out during implementation:
     `TileInner`'s actual length on the last tile is the tail-block length, not the axis length, and `VectorSegment::extent`
     has already been multiplied into one number and cannot be undone. So Functional Requirement 1's segments must also store per-axis extents (`axisExtents`).
     **Without this step, segments containing the split axis over-compute on the tail-block pass.**
   - The tail-block length comes from the new `materializeTailAwareTileSize`, not `materializeScheduledTileIndices`.
     The latter, beyond the tail block, also branches on whether the local stride is 0 or 1 to compute GM offsets, and **fails directly when
     the stride is neither 0 nor 1** — multi-segment tiles (a broadcast destination's stride is 8) hit exactly that, which has nothing to do with
     "how long is this axis this pass". So "asking the axis" is split out of "asking about a specific tile", with the original function left as-is for Load / Store's GM offsets.
   - Each tensor's offset `Σ_j (iv_j × stride_j)` accumulates with `arith.muli` / `arith.addi`, then emits one
     `ascendc.local_tensor.subindex`. This computes the same expression as legacy's `CalcInnerOffset`.
     **Stride and extent materialization must be two functions**: a stride may be 0 (a broadcast axis reads the same block every pass),
     an extent may not; sharing one would loosen the "must be positive" criterion, and then descriptors with extent 0
     would slip through too.
   - **No synchronization primitives emitted**: `AFIRPipelineSync` has finished before conversion, and the Enque / DeQue pairs are this op's siblings in the existing tile loops; the new loops wrap only the compute calls themselves. This matches legacy
     `CreateComputeNodeOuterFor`, which wraps only the API calls.

4. **Output**

   `VectorizedWindow{ SmallVector<Value> tiles; SmallVector<Value> extents; }` — `tiles` corresponds one-to-one with
   `plan.tensors`, and `extents` are the innermost `apiWindowSize` segments' element counts (outer→inner).

   **Side effect**: on return the insertion point is inside the innermost **newly built** loop body (before its terminator); with no new loops the insertion point is unchanged.
   The caller then builds the API calls right there.

   When `segments.size() == apiWindowSize`, no loops are built, the offsets become constant 0, and the insertion point is unchanged — **this guarantees
   all of today's single-segment cases' generated text stays verbatim unchanged** (today's single segment emits exactly "constant 0 + subindex").

### Functional Requirement 3: The Lowering of `afir.broadcast`'s Single-Broadcast-Segment Tier

1. **Introduction**

   When `|Bset| == 1` (exactly one segment's src stride is 0), hand the innermost two segments to the two-axis API and the rest to loops.

2. **Input**

   `afir.broadcast`, one input one destination, with one tmp buffer on the mem side. `VectorPlan` satisfies
   `|Bset| == 1` and the broadcast segment falls within the innermost two segments.

3. **Processing**

   Choose by the innermost two segments' direction. Both forms are ready-made C++ signatures in `broadcast.h` (the
   `Broadcast(dst, src, src_m, src_k, src_z, dst_m, dst_k, dst_z, tmp_buf)` at `broadcast.h:512`),
   **but the MLIR side needs a new td def**: the repo has only `AscendC_BroadcastL2Op` (emitting the native
   `AscendC::Broadcast<T, dim, axis>(dst, src, dstShape[], srcShape[])`, no tmp, and its handwritten
   emitter infers `axis` from **static** tensor shapes, while tiles on this route are all
   `!ascendc.local_tensor<?xf32>`) and `Adv/Broadcast.td`'s    `AscendC_BroadcastOp` (the other set with
   `BroadcastTiling`); neither is this wrapper. The predecessor document's "`BroadcastL2Op` already exists" mistook the native API for the wrapper API. What is built is an API extension op (`ApiExtensionOpInterface`,
   extension header `broadcast.h`), shared by both segment directions, differing only in arguments:

   | Innermost two segments | The call emitted | Lands in | Primitive |
   |---|---|---|---|
   | `[brc K][normal Z]` | `Broadcast(dst, src, 1, Z, 0, K, Z, 0, tmp)` | `BroadcastFirstDim` | `Copy` (`srcRepStride=0`); when `Z ≤ one block`, a single counter-mask `Copy` |
   | `[normal M][brc K]` | `Broadcast(dst, src, M, 1, 0, M, K, 0, tmp)` | native `Broadcast<T,2,1>` → v220 `TwoDimBroadCastLastDim` | `Brcb` + `Copy` + `GatherMask` |

   With one segment left and it being the broadcast segment (src always 1 element) → take the **existing** `broadcast.tensor.duplicate` implementation;
   this requirement does not change it.

   `|Bset| ≥ 2` goes to Functional Requirement 4. Other criteria unmet (the broadcast segment not within the innermost two segments, segmentation unavailable,
   or the broadcast segment and inner segment not forming a legal two-segment window) → `CapabilitySupport::unsupported`, whole-graph fallback to legacy —
   equivalent to today, never silently wrong values.

4. **Output**

   In the kernel text, the `b`-level `for` wraps one `Broadcast(...)`; when `b == 0`, a bare call. No `Or`.

### Functional Requirement 4: The Decomposition of `afir.broadcast`'s Multi-Broadcast Segments

1. **Introduction**

   When `|Bset| ≥ 2`, each broadcast segment emits one two-segment call inner to outer, with one `PipeBarrier<PIPE_V>` between passes.
   Coverage strictly exceeds legacy's four axes — legacy supports only the two hard-coded patterns `(1,B,1,B)` and `(A,1,A,1)`,
   with `ASSERT(false)` for the rest (probe conclusion P4's C3).

2. **Input**

   `VectorPlan` with `|Bset| ≥ 2`. Every broadcast segment must form a legal two-segment window with the segment adjacent on its inner side
   (i.e. broadcast segments are not adjacent — adjacent broadcast segments were already merged into one in Functional Requirement 1).

3. **Processing**

   Let the broadcast segments inner to outer be `Sb0, Sb1, ..., Sbk` (`Sb0` innermost).

   - **Pass 0**: `Sb0` and its two-segment window, emitting per Functional Requirement 3's form table.
   - **Pass i** (i ≥ 1): `Sbi`'s job is copying the inner side's already-computed whole block `extent(Sbi)` times. Emit
     `Broadcast(dst[blk], dst, 1, blk, 0, extent(Sbi) - 1, blk, 0, tmp)`, where `blk` is the product of
     the element counts of all segments inside `Sbi`. **Offset by one whole block + repeat minus one** staggers the source region `[0, blk)` from the write region
     `[blk, extent × blk)`, so `src == dst` does not actually overlap; legacy's four-axis form writes it this way internally.
   - **One `PipeBarrier<PIPE_V>` between every two passes**. This pattern must emit it itself — `AFIRPipelineSync`
     finished before conversion and pairs by edges between ops, unable to give the dependency between two passes **inside** one op.
     The precedent is the existing `Duplicate` tier emitting its own `MTE2_S` / `V_S` event trio, for the same reason.
     **This one cannot be tested**: the CPU simulator executes sequentially and a missing barrier never turns red. The basis is legacy precedent,
     not measurement, and the test design does not pretend to cover it.
   - Normal segments between broadcast segments become loops per Functional Requirement 2, nested between the corresponding passes.

   No relay buffer is needed: legacy's `(A,1,A,1)` pattern uses `inter_buf` because it keeps the outer normal segment
   inside the API with no free ordering of the two passes; once lifted into a loop, the inner block writes directly to dst's final position (P4's C2 measurement).
   The larger tmp the scheduler provides per `NeedExtraTmpBuf` (criterion exactly `brc_num == 2`) may therefore go unused —
   it is already within ATT's budget and takes nothing extra, and `checkTmpBuffer` checks the **block count** (`GetExtraTmpBuf` returns one block),
   so both registration sites' `needsTmpBuffer` suffices as-is.

4. **Output**

   In the kernel text, `k+1` `Broadcast(...)` calls, `k` `PipeBarrier<PIPE_V>`s, plus the normal segments' loops.
   Every call satisfies Functional Requirement 7's `Or`-free criterion.

### Functional Requirement 5: elementwise Switches to the Same Analysis

1. **Introduction**

   The unary / binary / ternary elementwise `materializeScheduledTileIndices` call sites switch to Functional Requirements 1 + 2 with
   `apiWindowSize = 1`.

2. **Input**

   Unchanged.

3. **Processing**

   - `collapseVectorizedAxes` + `orderTilesForPlan` + `materializeVectorizedSegments`.
     `orderTilesForPlan` orders the adaptor's values into `plan.tensors` order by `VectorTensor::side` / `::index`;
     an out-of-range index fails rather than skipping — skipping would misalign `tiles` and `tensors`, and later indexing strides
     would land on the wrong tensor.
   - **Scalar operands have no vectorized axes**. The scheduler gives their descriptor as
     `axis = [0, 1], repeats = [1, 1], strides = [0, 0], role = compute`, with **not a single
     `vectorized_axis`** (the real dump of `load_scalar_add_store_201x39`). So Functional Requirement 1
     must skip such tensors, or "all tensors share the same vectorized-axis string" breaks at once and every scalar binary graph falls back to legacy wholesale.
     After skipping, the lowering side's existing checks like "a scalar is not a tile, emits no
     subindex" (`isa<ascendc::LocalTensorType>`) need not be rewritten — they fall out of the analysis naturally.
   - **Binary's `BinaryOperandOrder` reorders emission, not descriptor order**.
     `VectorTensor::index` is the position in `afir.operand_descs`; the two are different things, and passing values in the reordered
     order silently misaligns them. So pass the adaptor's original order, then use `tensor.index == order.tile /
     order.other` to recognize the results back into the reordered positions.

   All elementwise graphs today have one segment here (graph-level merging has merged to the end), so they take the "no loops built,
   offsets constant 0" branch.

4. **Output**

   **The 60 CPU E2Es' generated kernels verbatim unchanged** (measured 2026-09-28: 60 snapshots, `diff`ed one by one after replacing the unary / binary /
   ternary three spots — 60 identical, 0 different). The two expected IR differences — the new path emitting one fewer
   `arith.muli` (the old `materializeScheduledTileIndices` computed GM offsets along the way, which elementwise does not need) and one more
   `arith.constant 0` (offsets built per tensor) — were both folded away by CSE.

### Functional Requirement 6: **This Round Registers the mem Side Only**

The original plan was "register one implementation per side", following predecessor Requirement 2's conclusion (the mem side's scheduler provides a
tmp buffer and the reg side does not, with `checkTmpBuffer` strictly matching the scheduled block count, so one
`ApiFamily::Any` cannot cover both sides). **That tmp-buffer conclusion still holds, but "the same call differing only in tmp block count"
does not**: the reg side's broadcast is another API entirely —

- It emits `BroadcastExtend<T, rank>(dst, src, dst_shape, src_shape)`
  (`v35/ascendc/api_regbase/broadcast.h:17`, `v35/codegen/reg_api_call/reg_broadcast_api_call.cpp:120`),
  consuming the **whole vectorized-axis string's shape arrays**, with no tmp buffer, rank cap 9, and merging/segmentation done by
  `BroadcastExtendImpl` itself inside tiling (`v35/ascendc/api_regbase/broadcast_extend_impl.h:277`);
- That is, the "innermost two-segment window + outer `scf.for`" model is neither needed nor applicable on the reg side.

So this round Functional Requirements 3 / 4 **register the mem side only**; the reg side keeps the existing
`broadcast.tensor.duplicate_reg_base` tier, with non-constant sources still unsupported on the reg side and whole graphs falling back to
legacy — verbatim the same as before wiring. The reg side's `BroadcastExtend` is an independent lowering path,
belonging to a separate PR.

> **2026-09-29 addition**: that independent path is now wired, id `broadcast.tensor.extend_reg_base`
> (`Implementations/Broadcast.cpp`'s `BroadcastTier::Extend`). It builds no loops, with the whole segment string landing directly as
> two shape arrays; its acceptance boundary is "both tiles dense over this segment string", with padded descriptors still reporting
> unsupported and whole graphs falling back to legacy. Positive / negative cases at
> `test/lit/conversion/afir-broadcast-extend-reg-base{,-unsupported}.mlir`.

### Functional Requirement 7: The `Or`-free Invariant and Its Test

1. **Introduction**

   Broadcast calls emitted by MLIR must not land on `BroadcastMiddleDim`'s `Or` route.

2. **Input**

   The call arguments emitted by Functional Requirement 3.

3. **Processing**

   The criterion is one line: **`src_m == 1` or `src_z == 0`**. Checking the three dtype families' dispatch conditions:

   - `BroadcastCommon` (i16/ui16/f16/f32/i32/ui32): `src_m == 1 && src_k == dst_k && src_z == dst_z`
     → `BroadcastFirstDim` (only `Copy`); `src_k == 1 && src_z == 0` → native `Broadcast<T,2,1>`.
   - `BroadcastWithCast` (i8/ui8): `src_m == 1 && src_k == dst_k` → `BroadcastFirstDim`.
   - `BroadcastInt64` (i64/ui64): `src_m == 1 && src_k == dst_k` → `BroadcastFirstDim`.

   `Or` appears only at `broadcast.h:79` / `:88` (`BroadcastMiddleDim`), and `MiddleDim` is called only by the
   `src_k == 1 && src_z != 0` (i.e. "outer normal segment kept inside the API") branch. Functional Requirement 3's two forms
   are one with `src_m = 1` and one with `src_z = 0`, **neither reaching it**.

4. **Output**

   The lit cases assert that in the generated text, `Broadcast(`'s third argument is `1` (form A) or the fifth argument is `0` (form B).
   This is the only compile-time assertable form of "`Or` unreachable" — `Or`'s selection happens inside the device-side header, invisible to lit.

## Non-functional Requirements

### Maintainability

- The segmentation analysis lands in `dialect/AFIR/Analysis/VectorSegmentation.{h,cpp}`, and loop generation in
  `conversion/AFIRToAscendC/VectorizedLoops.{h,cpp}`. Two new files, no new passes.
- `TransferPlan`'s `Identity` / `ScheduledContiguous` tiers and `isQueueBuffer` stay as-is —
  they answer "what is this op's movement plan", a different thing from segmentation. What is deleted is
  `ScheduledTileIndices::count` (absorbed by Functional Requirement 1); `TransferPlan`'s single-axis field is **renamed**
  to `tileInnerAxis` rather than deleted, the reason in acceptance criterion 1.
- Reuses `ElementwiseApiFamily.h`'s `checkApiFamily` / `checkTmpBuffer` / `hasCanonicalDescriptors`.
- The AFIR operand three-way split, the bridge, and the ODS are unchanged.

### Testability

The three layers' division is in "Test Design". The segmentation analysis is a pure function (attributes in, struct out), directly UT-able
without running the whole pipeline — the main benefit of putting it in `Analysis/` rather than stuffing it into patterns.

### Portability

- No new chip judgments. Segment direction is chosen by stride form.
- Both sides query TargetProfile via `ApiFamily`, the same route as existing ops.
- The depended-on native `Broadcast<T,2,1>` has implementations on v200 / v220 / 3510, dispatched by CANN itself;
  this design neither senses nor hardcodes any of them.

### Reliability

- Everything "undecidable" returns `failure()` / `unsupported`, falling back to legacy. The direction is "rather unsupported than wrong".
- No resources requested; tmp buffers are allocated by the scheduler and bound by `MemoryAllocate`.
- The new `scf.for`s have no `iter_args` and no region-parameter escapes; on `rewriter` failure dialect conversion rolls back.

### Cross-Feature Impact

Item by item per `cross_feature_check.md`:

| Scenario | Applicable | Analysis |
|------|--------|----------|
| SuperKernel Python API | No | `super_kernel/` untouched; wheel, option parsing, pytest unaffected |
| SuperKernel C++/AOT API | No | `super_kernel/kernel/` untouched; no exported symbol changes; ABI/API unchanged |
| Autofuse graph optimization | No | No passes added or adjusted, no graph rewrites; `optimize/` and the scheduling side untouched by a single word. Stage-1 merging as before |
| Autofuse Codegen/Backend | **Yes** | Adds the segmentation analysis and loop generation, and one broadcast implementation; changes the unary / binary / ternary elementwise value-fetch points. Single-segment output verbatim unchanged, multi-segment from "rejected" to "supported". tiling unchanged |
| AscendC API / Runtime interaction | **Yes** | Newly emits the two `Broadcast(...)` forms (ready-made signatures) and `local_tensor.subindex`. No new `rt*` / `aclrt*` calls. No async copies, no size-0 calls (extent-1 segments are already dropped, and the `Duplicate` tier does not take this path) |
| Python/C++ mixed binding | No | `autofuse/compiler/py_module/` untouched |
| Build and packaging | **Yes (source lists only)** | The two `CMakeLists.txt` each gain source files. Installation paths, artifact naming, and third-party dependencies unchanged; the `--pkg` / `--no-autofuse` paths unaffected |
| Testing and coverage | **Yes** | See "Test Design" |
| Performance and logging | **Yes, but negligible** | See "Performance". No new default logging |
| Compatibility | No | No external API, script parameter, configuration item, or artifact layout changes |

---

## Performance

### Compilation Time

One segmentation per op, complexity O(vectorized axis count × operand count), with axis count ≤ single digits and operands ≤ 3.
Multi-segment adds a few `scf.for` and `arith` ops. Negligible relative to existing pass traversals.

### Execution Performance

**Measured**:

- On aligned shapes the unified scheme matches legacy's results (CPU simulator, f32, `[A][B_brc][C]`, C ∈ {8, 32, 128}).
- Primitive routes (measured on instrumented copies): legacy lands on `MiddleDim:Or` for all `C > 8`, and on
  `MiddleDimWithCopy:Copy` at `C = 8`; the unified scheme is `FirstDim:Copy` throughout. The other direction `[A normal][B brc]`
  lands on native `Broadcast<T,2,1>`, with B ∈ {8, 9, 32, 33, 209} and A=64/B=7 all correct.
- Multi-broadcast segments: legacy's four-axis `(A,1,A,1)` pattern lands on `MiddleDim:Or`, and the decomposition lands on `FirstDim:Copy`
  (probe conclusion P4's C2). So `Or` appears once on each route, and the decomposition bypasses both.

**Not measured**: the CPU simulator (tikicpulib) produces no timing, so this round has no performance numbers. The following are code-reading inferences pending measurement:

- **Expected faster**: `Or` becomes `Copy`. `Or` reads one extra all-zero operand, goes through ALU instead of MOV,
  must first `Duplicate` a zero block, and `BinaryRepeatParams`' `dstBlkStride` is `uint8`,
  so when the inner segment exceeds `MAX_REPEAT_TIME × blk` (2040 for f32) it even degrades to a scalar `DataCopy` loop
  (`broadcast.h:61`). `Copy`'s `dstRepStride` is `uint16`, without that limit.
- **Unchanged**: the outer segment moves from "a for inside the API" to "a compiler-generated for", with the same vector-unit instruction stream.
  Legacy's three-axis form was already `broadcast.h:321`'s `for (i < src_m)`, not hardware multi-dimensional addressing.
- **Possibly worse**: the compiler loop emits one more `SetMaskCount` / `SetVectorMask` / `SetMaskNorm` /
  `ResetMask` per iteration (inside `BroadcastFirstDim`). The legacy `MiddleDim` control emits one
  `PipeBarrier<PIPE_V>` per iteration. Which is costlier needs measuring. With a tiny inner segment and huge outer extent, both degrade.
- **New compiler visibility**: address arithmetic becomes `arith` IR, on which LICM and strength reduction can act; unobtainable inside C++ headers.

**How to fill in these numbers (a separate PR)**: CANN's camodel parts are complete —

| Part | Location |
|---|---|
| This arch's camodel runtime | `simulator/dav_2201/lib/libruntime_camodel.so` (`dav_2201` i.e. `__NPU_ARCH__=2201` / `__DAV_C220__`); the reg side's `Ascend950PR_9599` has its own full `camodel/` directory |
| The official sim build mode | `tikcpp/ascendc_kernel_cmake/legacy_modules/function.cmake:413`: `$<$<STREQUAL:${RUN_MODE},sim>:runtime_camodel>` |
| The `ccec` compiler | `$CANN/x86_64-linux/bin/ccec`. **Required** — camodel runs real CCE machine code, not g++ output |
| Profiling hooks | `libruntime_camodel.so` has `AdcProfiler`, `AiCpuProfilerStart/Stop`, and per-stream/task task profiling |

But **it is not adding a switch to the existing E2E**; it is a second parallel path: compiler g++ → `ccec` (a new language in CMake,
provided by `asc-config.cmake`), launching `ICPU_RUN_KF` → acl-style launch, `GmAlloc` → `aclrtMalloc`,
and cycle-accurate is much slower than the CPU simulator, so **it cannot enter `mlir-test.sh`'s default loop**.
Suggested as an on-demand `check-perf-sim-<case>` covering a few shapes, with performance acceptance reworded as "these cases' instruction /
cycle counts do not regress". Also, "whether instruction-level cycles or only total kernel time are obtainable" I have not verified —
running `msprof` bare hangs on HAL symbols (`undefined symbol: halProfDataFlush`), indicating the full sim-mode environment is needed.
**All of this belongs to a separate PR, outside this design's scope.**

### Memory and Artifact Size

No new struct caches or resident memory. The mem side's tmp buffer was already counted into the budget by ATT.
The two new `.cpp` files add KBs to the `.so`.

---

## API Design

### New/Modified API Description

All MLIR-internal C++, no exported symbols.

```cpp
namespace mlir::afir {
// A tensor participating in the criteria, plus its provenance in the IR. Provenance is carried because not every entry in
// `afir.operand_descs` participates (Load's GM-side role is `input`), so hard-matching by array index is wrong.
struct VectorTensor {
  enum class Side { Operand, Destination };
  Side side;
  unsigned index;                      // the index in that side's descriptor array
  TensorDescAttr descriptor;
};
struct VectorSegment {
  SmallVector<int64_t> axes;           // the segment's axes, outer→inner
  ExprAttr extent;                     // the product of the segment's per-axis extents, already Simplified
  SmallVector<ExprAttr> axisExtents;   // per-axis extents, corresponding to axes; the split-axis term gets replaced
  SmallVector<ExprAttr> strides;       // one-to-one with tensors: the stride on this segment's **innermost** axis
};
struct VectorPlan {
  SmallVector<VectorTensor> tensors;   // operands first, destination last
  SmallVector<VectorSegment> segments; // outer→inner
};

FailureOr<VectorPlan> collapseVectorizedAxes(Operation *op);
}  // namespace mlir::afir

namespace mlir::ascend::kernel {
struct MaterializedWindow {
  SmallVector<Value> operands;
  Value destination;
  SmallVector<Value> windowExtents;       // length == apiWindowSize
};
FailureOr<MaterializedWindow> materializeVectorizedSegments(
    Operation *op, ConversionPatternRewriter &rewriter,
    const afir::VectorPlan &plan, unsigned apiWindowSize);
}  // namespace mlir::ascend::kernel
```

**Why the products are `ExprAttr` not `Value`**: extents and strides are symbolic expressions, and the merging criterion
(`stride[outer] == stride[inner] × extent[inner]`) is an expression-level comparison needing no IR. Using `Value` would force the analysis to materialize
`afir.tiling_param` / `afir.symbolic_eval`, making it no longer a pure function, and "directly UT-able
without running the whole pipeline" would go unmet. Materialization is deferred to "Functional Requirement 2"'s loop-generation helper.

**The two new supporting functions**:

```cpp
// dialect/AFIR/Analysis/TransferPlan.h
// The split axis's actual length on the current tile (the tail length on the tail-block pass). Asks the axis only, not a specific tile's stride.
FailureOr<Value> materializeTailAwareTileSize(Operation *op, OpBuilder &builder, const TransferPlan &plan);

// dialect/AFIR/IR/SymbolicBuilder.h
// Free symbols bind to the entry block's `afir.tiling_param`, with the expression materialized at the builder's current insertion point (not into the size preamble).
FailureOr<Value> materializeSizeAt(OpBuilder &builder, Block &entry, Location location, ExprAttr expression);
```

**Modifications**: `ScheduledTileIndices` drops the `count` field; `TransferPlan`'s single-axis field is renamed
`tileInnerAxis` — the tail-block correction must know which axis takes the tail length on the last pass, a property of one axis that segmentation cannot answer.
**`materializeScheduledTileIndices`'s `vectorized_strides.front()` 0/1 branch is kept**: it is
Load / Store's GM-offset criterion, unrelated to segments; the segment-related half (the tail-block length) has already been split into
`materializeTailAwareTileSize`.

### API Check Items

| Check item | Sub-item | Involved | Description |
|--------|----------|----------|------|
| API description | Whether API review is required | No | Internal C++, no cross-component boundary |
| API description | Whether supplementary documentation is required | Yes | This design document; the two new headers' doc comments |
| API compatibility | Whether behavior is compatible | Yes | Single segment verbatim unchanged; multi-segment from unsupported to supported (a capability extension) |
| API compatibility | Whether ABI/API is compatible | No | No exported symbol changes |
| API constraints | Whether violations are reported clearly | Yes | Always `failure()` / `unsupported(<specific Reason>)`, no guessing or backstopping |
| API testing | Whether standalone API cases are required | Yes | `collapseVectorizedAxes` is a pure function with standalone UTs (8.2 line 1) |

---

## Software Design

### Key Data Structures

See "New/Modified API Description". `VectorSegment` holds `Value`s (already-materialized extents / strides), not attribute references —
lifetimes follow the containing `func::FuncOp`, decided by the `builder`'s insertion point. `VectorPlan` returns by value, with no ownership issues.

### Key Technologies/Algorithms

Axis merging (Functional Requirement 1's processing). Complexity O(n × m), n = vectorized axis count, m = operand + destination count.
Boundary conditions:

- n == 0 → `failure()`;
- all axes' extents literal 1 → `segments` empty → the caller reports unsupported;
- symbolic strides undecidable → close the segment (conservative);
- segment extents multiply via `arith.muli` in the IR, not at compile time — extents may be TilingData fields.

**Symbolic expressions must be constructed in canonical form only**: `Expression::Parse` rejects non-canonical input
(`"((1) * (32))"` reports "expression is not canonical; canonical form is '32'"), so segment extents' products
**cannot be string-assembled then Parsed**; they must go through `detail::ExpressionAccess::Substitute` — the template
`"(__arg0 * __arg1)"` is itself canonical, with replacement values from ready-made `ExprAttr`s. Likewise, equality cannot rely on
`Parse("ExpectEq(a, b)")` alone: when the two sides happen to be equal, that predicate's canonical form is `True`, and the assembled string fails to Parse,
so `ProveExpressionsEqual` first compares the simplified canonical strings and only then hands off to `Prove`.
**If either spot is written wrong, the symptom is "axes won't merge" rather than an error** — silently adding loop levels with no case turning red,
so the UT cell "provably-equal symbols must merge" is required.

**Why not reorder axes**: PyTorch TensorIterator also runs `reorder_dimensions` (sorting by stride) before merging,
making more axes mergeable. This design **does not**, because reordering changes which segment is "the in-API segment", while the UB's physical layout is decided by the upstream
schedule and DMA, which the MLIR layer cannot change. This is a deliberate trade-off, not an omission.

#### Flow Design

The main flow is in "Overall Introduction". Exception flow: any step's `failure()` → `notifyMatchFailure` / `unsupported` →
the op is not legalized → `AFIRVerifyKernelCompletePass` errors → whole-graph fallback to legacy.
No rollback needs: `ConversionPatternRewriter` automatically undoes built ops on pattern failure, including the new `scf.for`s.

### Changes to Submodules

| File | Changes |
|---|---|
| `dialect/AFIR/Analysis/VectorSegmentation.{h,cpp}` | **New**. Functional Requirement 1 |
| `dialect/AFIR/Analysis/CMakeLists.txt` | One source file added |
| `dialect/AFIR/Analysis/TransferPlan.{h,cpp}` | Adds `materializeTailAwareTileSize`; the single-axis field renamed `tileInnerAxis` and the `count` field deleted; **keeps** the stride 0/1 branch (it is the GM-offset criterion) |
| `conversion/AFIRToAscendC/VectorizedLoops.{h,cpp}` | **New**. Functional Requirement 2 |
| `dialect/AFIR/IR/SymbolicBuilder.{h,cpp}` | Adds `materializeSizeAt`; later adds the `OpBuilder &` overload of `getOrCreateTilingParam` (see "two measured boundaries") |
| `dialect/AFIR/Support/SymbolicExpression.{h,cpp}` | Adds `ProveExpressionsEqual` |
| `api/ascendc/include/ascir/Dialect/Asc/IR/Autofuse/OpVecBroadcast.td` | **New** `AscendC_BroadcastDim3Op`: the td def of `broadcast.h:512`'s wrapper (Functional Requirement 3) |
| `api/ascendc/{include/ascir/Target/Asc/Autofuse/VecBroadcast.h,lib/Target/AscendC/Autofuse/VecBroadcast.cpp}` | Adds its handwritten emitter; `Target/Asc/Autofuse/Ops.h`'s op table gains an entry |
| `conversion/AFIRToAscendC/Implementations/Broadcast.cpp` | Adds the single-broadcast-segment implementation (both segment directions, Functional Requirement 3) and the multi-broadcast-segment decomposition (Functional Requirement 4); the existing `Duplicate` tier's criterion rewritten as "all segments' extents are 1", behavior unchanged |
| `conversion/AFIRToAscendC/Implementations/{Unary,Binary,Ternary}Elementwise.cpp` | Value-fetch points switch to the new helper, `apiWindowSize = 1` |
| `conversion/AFIRToAscendC/CMakeLists.txt` | One source file added |
| `test/ut/` `test/lit/` | See "Test Design" |

### Error Handling

#### System Errors

No memory allocation, no files opened, no runtime calls. `rewriter.create` failures are handled by MLIR itself.

#### API Errors

No external error codes. Internally always `FailureOr` / `CapabilitySupport::unsupported(Reason)`,
with Reason by semantics: `MissingInformation` (descriptor unavailable) / `UnsupportedShape` (segment form not accepted).
No new user-visible messages — falling back to legacy is transparent to users.

---

## Security Check

Item by item per `编码红线.md`:

| Red line | Conclusion |
|---|---|
| 1 Hardcoded sensitive info | None. No keys, addresses, or emails; test data is obviously placeholder values like `index * 0.25 - 3.0` |
| 2 External input as index/length validated before use | **Applies**. Before segmentation, confirm `vectorized_axis` non-empty, `axis` and `repeats` equal length, and every axis id findable in `axis`, then index. `apiWindowSize` is a compile-time constant (1 or 2), asserted as `segments.size() >= apiWindowSize` on entering the helper |
| 3 Integer overflow/flip/division by 0 | Extents multiply via `arith.muli` in the IR, decided by runtime TilingData, the same route as existing `symbolic_eval`s; no compile-time size arithmetic. No division |
| 4 Resource release covering exception branches | Holds no resources. `rewriter` failures roll back automatically |
| 5 Size judged before allocation | Allocates no memory. Extent-1 segments already dropped, so no size-0 calls |
| 6 Unspecified evaluation order/UB | No multi-side-effect arguments; `SmallVector` indexing checks lengths first |
| 7 No unjustified scope expansion | `optimize/`, `codegen/`, `ascendc/api/`, the bridge, and the ODS untouched. `TransferPlan`'s deletions touch only fields absorbed by the new analysis |
| G1 API/ABI compatibility | No exported symbols, Python bindings, script parameters, or artifact layout changes |
| G2 No hardcoded chip/platform/framework types | **Highlight**. Segment direction chosen by stride form; both sides query TargetProfile via `ApiFamily`. No SoC strings in code or comments |
| G3 Graph rewrites preserve data and control edges | **Applies**. The new `scf.for`s wrap only the compute calls; Enque/Deque and `SetFlag`/`WaitFlag` are placed by `AFIRPipelineSync` before conversion as this op's siblings in the tile loops, not swept into the new loops (assumption table row 3) |
| G4 Passes with ordering dependencies state them | No new passes. The ordering dependency is "`AFIRPipelineSync` must run before conversion" — an existing order, with 8.3 explaining why it decides the landing point |
| G5 Graph-rewrite results deterministic | Segmentation traverses the `vectorized_axis` array, ordered by the IR; no `unordered_map`, no pointer-address dependence |
| G6 No default mass logging on hot paths | No new logging |
| G7/G8 Runtime API lifetime and openness | No `rt*` / `aclrt*` calls. The newly emitted AscendC calls are all synchronous vector instructions, with source and destination UB tiles valid within this iteration |
| G9 Python/C++ binding reference counting | Not involved |
| G10 Build scripts do not break incremental/offline builds | Only source files added; dependency downloads and packaging logic untouched |
| G11 Test temporary artifacts not committed | Probes live in scratchpad, not committed; E2E artifacts in `build/` |
| G12 Global/static object destructors | No new global objects |

---

## Compatibility Check

Script parameters, configuration files, installation directories, dynamic libraries, the Python package, old artifacts, and user code are unaffected.
For existing IR: previously legal AFIR stays legal (no ODS constraint changes); previously rejected multi-segment forms become accepted.

---

## Test Design

### Test Boundary

- **Entries**: `collapseVectorizedAxes` (UT calls directly), `af-opt` running the conversion pipeline (lit),
  and `check-e2e-cpu-<name>` (E2E).
- **Exits**: the `VectorPlan` structure (UT), the generated AscendC text (lit), kernel execution results (E2E).
- **Stubbing**: none. The segmentation analysis is a pure function, and lit uses hand-written AFIR as input.
- **Verification data**: lit directly reuses `afir-broadcast-multi-axis-unsupported.mlir`'s descriptor
  (`vectorized_strides` src `[0, 1]` / dst `[8, 1]`) — by this design it is the canonical two-segment form with
  **zero loop levels and one call**, so this file goes from "counterexample" to "positive case", itself the best regression anchor.

### Test Case Design

| Test category | Key test item | Test method | Case type |
|----------|------------|----------|----------|
| Function | The merging criterion: adjacent axes merge only when contiguous for all operands; one operand's veto closes the segment | `VectorSegmentationTest`: hand-written descriptors, asserting `segments`' count and each segment's extent/stride | UT |
| Function | Broadcast-segment stride 0 does not merge with non-0, and **exists as no special case** | Same as above, one cell `src [0,1] / dst [8,1]` asserting 2 segments | UT |
| Function | Single segment builds no loop, offsets constant 0 | `VectorizedLoopsTest.SingleSegmentBuildsNoLoop` (structure) + a unary elementwise lit (text verbatim identical to pre-change) | UT + lit |
| Function | Outer segments become loops, the upper bound is the segment extent, window extents from the inner segments | `VectorizedLoopsTest.OuterSegmentBecomesALoop` / `TwoSegmentWindowLeavesNoLoop` | UT |
| Function | Offsets take **each tensor's own stride** (on the broadcast segment src is 0, dst 8) | `VectorizedLoopsTest.OffsetsUsePerTensorStrides`; sharing the first tensor's stride turns it red | UT |
| Exception | Fewer segments than the window / `tiles` and `tensors` unequal in length → failure | Two `VectorizedLoopsTest` cells | UT |
| Function | **Segments containing the split axis do not over-compute on the tail-block pass** | `afir-elementwise-scheduled-tail.mlir`: the IR side pins the `cmpi eq` → `cmpi ne` → `andi` → `select` chain feeding the op's last argument; the CPP side pins `AbsExtend(..., static_cast<uint32_t>([[COUNT]]))` as that ternary's result. Changing count to take the axis length directly turns it red | lit |
| Function | The new path really is walked (not a silent fallback) | Making `collapseVectorizedAxes` always fail: the lit above turns red, and the real scalar scheduling graph reports `failed to legalize` | Mutation verification |
| Compatibility | **Existing CPU E2E generated kernels verbatim unchanged** | `diff` one by one before and after the replacement; of 65 snapshots 62 identical, the three differing ones being exactly segmented broadcasts (which before the change either computed wrong or failed to generate) | E2E |
| Function | Segment direction A `[brc][normal]`: zero loops, one `Broadcast`, third argument `1` | `afir-broadcast-segmented.mlir`'s `broadcast_outer_dim` | lit |
| Function | Segment direction B `[normal][brc]`: one `Broadcast`, `src_k` = `1`, fifth argument `0` | The same file's `broadcast_inner_dim` | lit |
| Function | Three segments `[normal][brc][normal]`: one `scf.for` level + one call, offsets per tensor's own stride | The same file's `broadcast_outer_loop` | lit |
| Function | The reg side's tier (`BroadcastExtend`) selectable with correct shape arrays | `afir-broadcast-extend-reg-base.mlir` / `-unsupported.mlir`. **lit only**: E2E is stuck on the bridge not accepting `Nddma`, see "the reg side's tier still has no E2E" | lit |
| Function | Two broadcast segments `[brc][normal][brc][normal]`: two `Broadcast` + one `PipeBarrier`, the second's source being the first's destination, destination offset by one whole block, repeat `extent-1` | `afir-broadcast-multi-brc.mlir`'s `broadcast_two_brc` | lit |
| Function | Five segments with two broadcast segments: two `scf.for` levels + two `Broadcast` + one `PipeBarrier`, with the barrier and whole-block copy **after the inner loop and inside the outer loop** | The same file's `broadcast_five_segment` (legacy `ASSERT`s on this shape) | lit |
| Function | A real dump's two-segment form **end to end**: Load offset constant 0 / length 8, Broadcast third argument 1, Store advancing `zt×8` / moving `tail×8` | `afir-broadcast-two-segment.mlir` (IR + kernel text + selection, three layers) | lit |
| Exception | The broadcast segment cannot reach the innermost two-segment window → unsupported, not legalized | `afir-broadcast-unsupported.mlir` | lit |
| Exception | Symbolic strides undecidable → close the segment rather than merge (the wrong direction is one more loop level, not a wrong address) | One `VectorSegmentationTest` cell with a symbolic stride | UT |
| Exception | The mem side's tier unselectable on the reg side (`checkApiFamily` / `checkTmpBuffer` matched) | `not af-opt ... \| FileCheck --check-prefix=WRONGSIDE` | lit |
| Performance | `Or` unreachable: emitted calls' third argument `1` or fifth argument `0` | One more CHECK in each of the two positive cases above; reason in Functional Requirement 7's output | lit |
| Performance | `Or` → `Copy`'s actual benefit | **camodel verification, a separate PR**, with reasons and the parts list in "Performance"'s execution performance | Benchmark (suspended) |
| Compatibility | The bridge whitelist and both sides' coverage assertions stay green | `BufferFormSetIsCoveredByAscendCImplementations`, `EveryElementwiseOpCoversBothApiFamilies` | UT |
| Cross-feature | Multi-segment broadcast graphs compute correctly end to end | `load_broadcast_segmented_store_1x2x1x8` (four-segment decomposition, all 128 elements correct). The inner whole block has a size cap, see "the whole-block-copy pass's cap" | E2E |
| Exception | A missing inter-segment `PipeBarrier<PIPE_V>` | **Unmeasurable**. The CPU simulator executes sequentially, and a missing barrier never turns red; lit can only assert it was emitted, not that it is required. The basis is legacy precedent (from `broadcast.h:528` on there is one between passes) | lit (pinning only "it was emitted") |

**Mutation verification (three rounds, reasons traced one by one)**:

| Mutation | Result | Handling |
|---|---|---|
| Forms A / B swapped | Turns red | — |
| Whole-block copy's repeat not minus one | Turns red | — |
| Whole-block copy's destination not offset by one whole block | Turns red | — |
| No `PipeBarrier` between passes | Turns red (pinning only "it was emitted") | — |
| `blk` taken from the source side's stride instead of the destination's | Turns red | — |
| "The broadcast segment must fall within the innermost two segments" | **Did not turn red** | **A redundant criterion; deleted**: when the broadcast segment is further out, the innermost two segments are both normal segments, and the source-stride-form criterion fails in both directions anyway |
| The two-segment window's source stride form | At first did not turn red → turned red after splitting into shards | Case blind spot: the original counterexample violated two criteria at once, masking each other. Split into three shards, each violating one |
| The destination's outer-segment stride == the inner segment's extent | At first did not turn red → turned red after splitting into shards | Same as above |
| "Broadcast segments are not adjacent" | Did not turn red | **A deliberate conservative boundary**: this shape is constructible when the destination has padding, and hand-deriving the decomposition gives the right result, but no case proves it. Kept, with the code noting which positive case is needed to tighten it |
| "Yielding to the `Duplicate` tier" | Did not turn red | **An independent boundary, kept**: that tier checks repeats while segmentation checks strides; they always co-occur on scheduler-written descriptors but are not the same thing |

**The Load / Store round's mutation verification**:

| Mutation | Result | Handling |
|---|---|---|
| The GM advance reverting to "the axis length" | Turns red | — |
| Not judging "whether the split axis is in this segment", always computing the offset | Turns red | — |
| The element count reverting to "the tail-block length" itself, not multiplying the segment's remaining axes | Turns red | — |
| Local tensors hard-matched by index 0 instead of recognized by descriptor | At first did not turn red → turned red after adding an assertion | Case blind spot: `afir-broadcast-duplicate.mlir` did not then pin `Duplicate`'s element count, and that op has two tensors, so misrecognizing the column only under-writes without erroring. Added the assertion on `duplicate_l2`'s third argument |
| "Dropping stride-0 segments" | Did not turn red | **Deleted**: unreachable today (broadcast axes are dropped by `extent == 1`, not by stride 0), and it is a **loosening**, not redundancy — admitting an unverified shape risks silently mis-moving. Legacy drops them; we fail and fall back to it |
| Not failing when the segment count > 1 | Did not turn red | **A conservative boundary**: multiple segments would need ND-DMA, unexpressible today. No case can isolate it — it needs a full scheduling graph with a non-contiguous local tile |
| Not requiring this segment's local stride to be 1 | Did not turn red | Same as above, kept together |

**`windowIsTailFree` was deleted (2026-09-29)**. It was originally one of this tier's criteria: if the split axis (`TileInner`)
lands on a segment where "the size doubles as the span", reject — `materializeVectorizedSegments`'s segment extents carry tail-block
corrections, while the wrapper's `dst_k` is both a row's length and the inter-row pitch; on tail blocks the row length shrinks but the pitch does not.

The reason for deleting it is not that the danger does not exist but that **this criterion's input set is empty**: `getTileInnerAxis` takes the local
descriptor `vectorized_axis`'s `front()`, and merging preserves that order, so the split axis either falls in **segment 0** or
(when its whole extent is 1 and it is dropped) in no segment; and `classifySegments` guarantees the segment count ≥ 2,
with `windowIsTailFree`'s scan starting at `min(front + 1, count - 1)` ≥ 1, so segment 0 is never in range.
Sandwiched from both ends, it can only ever answer "yes", and deleting it leaves the compilation result byte-for-byte unchanged. The handling matches this round's other two redundant criteria
("the broadcast segment must fall within the innermost two segments" and "dropping stride-0 segments").

The "split axis in segment 0" half was **measured**, not deduced: changing the scan start to
`broadcastSegments.front()` (counting the outermost broadcast segment itself) turns all three graphs using the mem side's segmented tier red
(`afir-broadcast-two-segment` / `afir-symbolic-segment-extent` /
`afir-tiling-param-created-in-conversion`).

**The invariant itself must not be lost**, so three comments were changed in step, all pointing to "what to add back when relaxing `getTileInnerAxis`": `getTileInnerAxis` itself (both segmented-broadcast tiers depend on it for correctness and neither re-checks),
`materializeExtendShapeEntry` (the reg side unconditionally applies the tail-block correction only on segment 0), and `classifySegments`
's boundary list (the mem side's two-segment window's `dst_k` doubles as the row pitch). Restoring this criterion should be done together with relaxing
`getTileInnerAxis` (actually looking `TileInner` up in the axis table) — at that point it becomes a reachable criterion and can be isolated.

### Test Coverage Status

**lit**: Functional Requirement 2's two items ("segment extents multiply per axis with the split axis replaced by the tail-block length" and "the tail-block length split out of
`materializeScheduledTileIndices`") are pinned by `afir-elementwise-scheduled-tail.mlir`
— walking `ScheduledContiguous`, asserting the element count takes the `arith.select`ed tail length rather than the axis length.
Under symbolic sizes the divisibility relation is invisible at compile time, so this one does not pick shapes.

**CPU E2E**: broadcast has 6 cases total, all running the `check-e2e-cpu-<name>` target (no manual generator runs).

| Case | Shape | What it pins |
|---|---|---|
| `load_broadcast_duplicate_store_128` | `[1] → [128]` | The `Duplicate` tier: `GetValue(0)` + `AscendC::Duplicate` |
| `load_broadcast_duplicate_store_8x128` | `[1,1] → [8,128]` | Same, 2D |
| `load_broadcast_segmented_store_1x8` | `[1,8] → [128,8]` | Form A `[brc][normal]` |
| `load_broadcast_segmented_store_8x1` | `[8,1] → [8,128]` | Form B `[normal][brc]`, with `size(z1T) > 1` |
| `load_broadcast_segmented_store_1024x1` | `[1024,1] → [1024,128]` | Form B split into multiple passes |
| `load_broadcast_segmented_store_1x2x1x8` | `[1,2,1,8] → [4,2,4,8]` | **Multi-broadcast-segment** four-segment decomposition: one pass per segment, inner to outer, with `PipeBarrier<PIPE_V>` between passes |

**The two things still unmeasurable**:

- **The necessity of the inter-segment `PipeBarrier<PIPE_V>`**. The CPU simulator executes sequentially, and a missing barrier never turns red;
  lit can only assert it was emitted. The basis is legacy precedent (from `broadcast.h:528` on there is one between passes).
- **Performance**. camodel is a second parallel build + run path, a separate PR (see "Performance"'s execution performance),
  so `Or` → `Copy`'s benefit has no number to this day.

### The Whole-Block-Copy Pass's Cap

The multi-broadcast-segment decomposition's outer pass is "copying the inner side's already-computed whole block `extent - 1` times", emitting
`Broadcast(dst[offset], dst, 1, offset, 0, extent - 1, offset, 0, tmp)` — **verbatim the same shape** as the one
`autofuse/ascendc/api/broadcast.h:537` itself emits for `(1,B,1,B) → (A,B,A,B)`.
This pass lands in `BroadcastFirstDim`'s else branch, and that route **caps the inner block's size**:

| Inner whole block (f32 element count) | Result |
|---|---|
| 64 (`[1,2,1,8] → [4,2,4,8]`) | Runs, all 128 elements correct |
| 128 (`[1,4,1,8] → [4,4,4,8]`) | CPU simulator `SIGABRT`: `tensor size needs to be at least 768 bytes, while current tensor size is only 512 bytes` |
| 256 (`[1,8,1,8] → [4,8,4,8]`) | Same, `at least 3328 bytes / only 1024 bytes` |

The root cause is the else branch mixing two counting schemes: it sets the mask in counter mode
(`SetVectorMask<T, COUNTER>(dst_inner_offset)`), but in counter mode the mask is the **total element count** with the repeat count inferred by the wrapper itself (one f32 repeat covers 8 blocks × 8 = 64 elements), while the
`dstRepeatStride` it provides is computed **per row**. When the inner block exceeds one repeat's worth, the wrapper walks addresses as 2+ repeats,
scattering the elements that should fill one row across blocks one row apart — on the CPU side `Copy`'s size check catches it on the spot,
and the NPU side has no such check. The two rows' byte counts in the table match exactly what "repeat count = ⌈total / 64⌉, span = one row" predicts
(128 elements: `(2-1) × 512 + 256 = 768`).

**This time `broadcast.h` is not changed** (declared in the Scope section), so the E2E case's shape sits at the cap: `[1,2,1,8]`'s
inner block is exactly 64. Opening it means changing the wrapper branch (per-row emission should use normal-mode mask + repeat count,
or simply per-row `DataCopy`), unrelated to the MLIR side.

### The Reg Side's Tier Still Has No E2E: Stuck on the Bridge Not Accepting `Nddma`

Attaching the same broadcast graph to `PLATFORM reg_base` (`Ascend950PR_9599`) makes the generator report in place

```
error: UnsupportedOperation: Schedule buffer-form bridge does not support node 'load0' of type 'Nddma'
```

`[1,8] → [128,8]` (segmented) and `[1,1] → [8,128]` (`Duplicate`) are alike, so **this is independent of which broadcast tier**: the broadcast's load is scheduled into a `Nddma` node on the 950, and the schedule → AFIR bridge does not know that type.
The reg side's tier (`BroadcastExtend`) therefore still has only lit coverage, never seen by a compiler or executor.
This is the next step in the same direction as the reg-side (d) mentioned earlier, outside this requirement's scope.

### "Reporting Unsupported Falls Back to Legacy" Did Not Hold Before (corrected and fixed 2026-10-09)

This document, `2026-09-30-afir-remove-pad-design.md`, several boundary-collecting comments in `Broadcast.cpp`, and
the fallback explanation in `PlanSelector.cpp` all say "report unsupported → whole-graph fallback to legacy". **Checked the code:
that did not hold at the time.** `RunMlirCodegen` (`bridge/CodegenOrchestration/CodegenOrchestration.cpp`) returns `kNotSupported` only in
two cases — MLIR codegen off, or a cube-fused graph; capability's unsupported, the bridge's rejections, and pass failures all become `kFailed`, and `codegen/codegen.cpp` turns `kFailed` directly into
`af::FAILED`, **never walking the legacy lines below**. That is, every conservative boundary's cost was not "a bit slower"
but "this graph fails to compile".

In practice it never bit, only because MLIR codegen is explicitly enabled via `AF_ENABLE_MLIR_CODEGEN` while production runs legacy.
But the whole "rather reject" strategy presumes **rejection is cheap**, so this had to be fixed first.

**Fixed (2026-10-09): the status is split.** The criterion is a marker on the diagnostic, not a diagnostic-text prefix:

- `support/CapabilityShortfall.h`: errors emitted by `emitCapabilityShortfall(...)` carry a constant in
  `Diagnostic::getMetadata()`; `CapabilityShortfallObserver` eavesdrops within `RunMlirCodegen`'s scope (without swallowing diagnostics). **The default is `kFailed`** — an unmarked failure path just
  reports one more failure (noisy but visible), while the reverse, a missed judgment, silently falls back a real bug.
- **Why not classify by the `UnsupportedOperation` prefix**: both kinds use that prefix. "Node type unregistered" is
  capability shortfall; "a `Scalar` node has no value" is broken input — the former should fall back, the latter should fail loudly. Classifying by it means using an unreliable label as the criterion, and amounts to encoding the classification into the human-readable sentence and parsing it back out.
- The marked spots were chosen deliberately, not by replacing all 36 `UnsupportedOperation`s: the capability layer's rejections all converge at
  `ImplementationSelection.cpp`'s `has no supported Ascend implementation`; the bridge side marks four kinds — "node type unmodeled", "no registered AFIR op", "dtype unrecognized", "`exec_condition`
  value unrecognized"; the `exec_condition` pass marks three capability criteria. The rest stay `kFailed`.
- **A capability-versus-pattern semantic drift fixed along the way**: the criterion "a movement's tile takes only one segment" originally grew only in
  `materializeScheduledTileIndices`, unqueried by the capability layer, so multi-segment tiles answered "supported" at the capability layer and reported `failed to legalize` only at conversion — which, under the new classification, counts as broken. Now both sides share
  `localTileIsSingleSegment` (`Analysis/TransferPlan.h`), consulted by Load / Store and broadcast's
  `Duplicate` tier. This simultaneously turns "Load / Store with more than 1 segment after merging" from hard failure into fallback.
- **One deliberate unmarked spot**: the SoC profile not found. There one cannot distinguish "a real chip MLIR has not modeled" from
  "an unparsable `soc_version`", and the switch is opened explicitly by a person who needs to know this route does not cover
  their chip. Stays `kFailed`, with the existing case `InvalidSocVersionFails` also pinning it.

Acceptance: two `CodegenOrchestrationTest` cases (the marking mechanism itself; capability shortfall reaching
`RunMlirCodegen` returning `kNotSupported` with `result` untouched),
and one `test/lit/conversion/afir-transfer-multi-segment-unsupported.mlir` (multi-segment movement rejected **at the capability layer**,
not `failed to legalize`; removing that capability criterion turns it red — verified).

### What Shapes Each "Report Unsupported" Hits (measured 2026-10-09)

The table "next steps" item 3 wanted. The gauge is `test/probe/CapabilityBoundaryProbe.cpp`
(a standalone executable `af-capability-probe`, **hooked to no check-\* target**, producing a table printed to stdout):
each output shape × each non-empty broadcast-axis subset, walking exactly the same two steps as the CPU E2E generator
(`Optimizer::Optimize` → `RunMlirCodegen`), recording the status and the first diagnostic. 48 broadcast graphs + 8 same-shape
elementwise controls.

**Result: broadcast 21 rejected / 27 passed; the elementwise controls 8 all passed.**

| Output shape | Tail-axis bytes | Broadcast graphs | Rejected |
|---|---|---|---|
| `[128]` / `[1024]` | 512 / 4096 (aligned) | 2 | 0 |
| `[8,128]` / `[128,8]` | 512 / 32 (aligned) | 6 | 0 |
| `[33,5]` | **20 (unaligned)** | 3 | 2 |
| `[4,8,4,8]` | 32 (aligned) | 15 | 4 |
| `[2,3,5,7]` | **28 (unaligned)** | 15 | 14 |
| `[128,128,128]` | 512 (aligned) | 7 | 1 |

Four conclusions, ordered by impact on prioritization:

1. **Tail-axis alignment is the primary cause.** The two unaligned groups (`[33,5]` / `[2,3,5,7]`) reject 16 of 18, with only the
   "whole graph broadcast axes" cell (walking `Duplicate`) passing; the four aligned groups reject only 5 of 30. The rejections come from the
   **"destination dense in the window"** criterion — under `kAligned` the inner stride is `Align(Z, 32/sizeof(T))` while the inner segment's
   extent is `Z`, so `provablyEqual(outer.strides[dst], inner.extent)` fails on the spot.
   **This is exactly A2**, and exactly the change written up in `2026-09-30-afir-remove-pad-design.md`'s "Things not done, item 1",
   the other face of the same change as RemovePad's P3 truncation.

2. **A1 (broadcast segments not adjacent) is real but small.** The aligned groups' 5 rejections are
   `[1,8,4,1]` / `[4,1,4,1]` / `[1,1,4,1]` / `[1,8,1,1]` → `[4,8,4,8]` and
   `[1,128,1]` → `[128,128,128]`, whose common point is **the innermost axis being a broadcast axis with a non-broadcast axis between it and the others**
   (the broadcast-axis subset contains the innermost axis but is not adjacent to it). The adjacent ones (`{2,3}` / `{1,2,3}`) all pass.

3. **A3 (the source's inner-segment stride neither 0 nor 1) never hit once across 48 graphs.** The original suspicion holds:
   **do not start work for it**; wait for a graph that actually produces it.

4. **A4 (a movement's tile spanning multiple segments) is not independently reachable.** It was the first to report on 5 graphs (the diagnostic's op being
   `afir.load`), but removing that capability criterion and re-running left **21 / 27 with no number changed**, only the reporter switching to
   `afir.broadcast` — that is, no graph in this sweep has multi-segment movement as its only problem.
   The elementwise controls' 8 further shows it is not an independent movement-layer gap today. The criterion itself should still stay
   (it trades one `failed to legalize` for one fallback, with the mechanism pinned by
   `afir-transfer-multi-segment-unsupported.mlir`), but **it is downgraded from "a 3~5-day big item"**.

**Two more worth recording:**

- **Across the 56 graphs, `kFailed` 0 times and `failed to legalize` 0 times.** That is, the previous section's failure-classification split
  holds on real graphs: every rejection is a fallback, and no graph was hard-failed. The probe's buckets deliberately keep a
  `DRIFT: capability said yes, pattern said no` cell, which should stay 0; non-0 means somewhere else drifted.
- **This is a synthetic-shape sweep, not a real model.** It can answer "which shape family hits which criterion" but not
  "how often it appears in real models" — that requires hooking inductor and running real models. Also, the table's two clusters were **read off by shape**,
  not reported by the criteria themselves; pinning "whether this graph violates A1 or A2" would need `classifySegments`
  to carry which criterion failed. The two clusters' boundary already suffices for ordering, so that step was not done.

### The Generalization Re-measurement: the Previous Table's Assignment Was Wrong (2026-10-11)

**The previous section's table assigned the 21 rejections by shape to A2 (16, unaligned tail axis) + A1 (5, broadcast segments not adjacent); that split
does not hold.** It was annotated at the time that "the two clusters were read off by shape, not reported by the criteria" — measurement has now confirmed that reservation:
**after deleting A1's adjacency criterion, the 5 it named are still all rejected**, with the mem side's 21 / 27 unchanged by a single number. Hand derivation disagrees too:
`[1,8,4,1] → [4,8,4,8]` merges to `[brc][normal][brc]`, whose two broadcast segments were never adjacent, so that criterion cannot touch them.

The probe therefore gained two dimensions, with each row printing a **cluster-able signature** (`test/probe/CapabilityBoundaryProbe.cpp`):

- **dtype** (f32 / f16 / i32 / ui8). Not padding: how many elements one 32B tier holds is decided by it, and the
  "destination dense in the window" check compares exactly `Align(Z, 32/sizeof(T))` against `Z`; the same shape crosses that boundary by switching dtype.
- **Five shapes** straddling the 32B boundary, plus one rank-5: `[7,8]` (tail 32B), `[64,4]` (16B), `[8,32]` (128B),
  `[3,5,32]` (a misaligned middle dim with an aligned tail dim), and `[2,3,5,7,11]`.
- Two columns at row end: `tail=<N>B` and `inner=brc` / `inner=normal`.

The 48 graphs grew to **380** (4 dtypes × 13 shapes × non-empty broadcast-axis subsets). **Result: 125 passed / 255 rejected, `kFailed` 0 times and
the `DRIFT` bucket 0 times**; the same-shape elementwise controls 13 / 13 all passed (including rank 5), so these rejections are all the broadcast family's own.

| Tail axis 32B | Innermost axis | Passed | Rejected | Pass rate | The diagnostic's op |
|---|---|---|---|---|---|
| Aligned | Non-broadcast | **50** | **0** | **100%** | — |
| Aligned | Broadcast axis | 52 | 28 | 65% | All `afir.broadcast` |
| Unaligned | Non-broadcast | 6 | 108 | 5% | 66 `afir.load` + 42 `afir.broadcast` |
| Unaligned | Broadcast axis | 17 | 119 | 12% | All `afir.broadcast` |

**The only fully usable cell: tail axis 32B aligned with the innermost axis not a broadcast axis — 50 / 50.** The other three cells are all partial support.

The rejections split into **four mutually independent** blockers, each with a criterion or measured isolation this time, not guessed by shape:

1. **The unaligned tail axis** (227 / 255 of the rejections land in those two cells). The mem side's window-density criterion. **Collected on the reg side 2026-10-11**
   (the innermost position emits the row pitch rather than the row length, `classifyDenseSide` / `sideIsDense`); **not collectable on the mem side**: in the two-segment window
   `dst_k` is both row length and row pitch (`BroadcastFirstDim`'s `dst_inner_offset`), with nowhere to express padding — an API-form change is required.

2. **The innermost axis is a broadcast axis.** The aligned cell's rejected **28 are all of this kind, no exceptions**. The root cause has been dug out; three graphs
   (`probe_brc_19` / `20` / `45`, i.e. `[1,8,4,1]` / `[4,1,4,1]` → `[4,8,4,8]` and
   `[1,128,1]` → `[128,128,128]`) share the same signature:

   ```
   vectorized_axis        = [..., second-inner, innermost]
   src vectorized_strides = [...,   8,   0]     ← the source's stride on the second-inner axis is 8, not 1
   dst vectorized_strides = [...,   8,   1]
   ```

   `8 = 32 / sizeof(f32)`. **The innermost broadcast axis has only 1 element on the source tile yet occupies a full 32B tier**,
   so the source is non-contiguous on the second-inner axis; while form B of the two-segment window requires the source to be `(1, 0)`
   (`classifySegments`'s `provablyLiteral(outer.strides[src], "1")`). This and item 1 are **two independent things**,
   and neither is any of the original A1 / A2. It predicts the number is 16 on f16 and 32 on ui8 — not yet verified.

3. **`ui8` is unregistered in the constant-source tier** (`kDuplicateElementTypes` lacks it; the reason is recorded in `Broadcast.cpp`'s header:
   it needs the wrapper call, not `AscendC::Duplicate`). Measured, cleanly isolated: `[1] → [128]` passes on f32 / f16 / i32 and is
   **rejected on ui8**, though its `tail=128` is aligned. ui8 overall is 11 passed / 84 rejected, the worst of the four dtypes.
   **This is the cheapest of the four**, and there is now a ready-made measured case.

4. **`afir.load`'s multi-segment movement** (A4) takes 66 / 255, and **appears only in the "unaligned + innermost axis non-broadcast" cell**:
   the unaligned tail axis gives the load's tile padding and splits it into segments, while the innermost axis really moves. After generalization it is far larger than the original 4 / 21,
   and the original "not independently reachable" conclusion must be re-read against this number.

**The reg side rejects 48 / 48, with not one graph reaching broadcast**: that side's scheduling fuses `Load → Broadcast` into `Nddma`,
and `afir.nddma` today is blocked at `resultDescriptorIsSelfConsistent` (the scheduler's `GenNddmaNode` "missing"
`strides`; see `conversion/AFIRToAscendC/Implementations/Nddma.cpp`). **So the reg side's two broadcast tiers still have
no real-graph numerical evidence, only lit.**

The ordering implication: the largest single blocker is item 1, second is item 2 (and it is the only blocker on aligned shapes), and item 3 is cheapest.
The original "A2 + A1 account for 21 / 21" ordering is retired.

### Next Steps (Coarse-Grained)

1. ~~**Broadcast reads `exec_condition`, generating the cache condition and an `if` branch.**~~ On `B0Y0`, `load0` and
   `brc`'s `exec_condition` is `1` (`kCacheBlockSplitFusedBroadcastAxis`,
   `ascendc_ir_def.h:223`), which the bridge never read. It says "the whole UB block is computed once and reusable";
   not reading it means recomputing every pass — slow but not wrong (so it is a performance item, not a correctness item). The task is wiring this condition into an `if` branch on the generation side.

   > **Landed (2026-09-30).** Three pieces: `exec_condition` enters `afir.sched` (`AFIRAttrs.td`'s
   > `ScheduleAttr` gains an enum parameter, with the bridge translating the whole upstream enum at one spot, `ScheduleToAfir`'s `ExecConditionStr`); the predicate is built by `TransferPlan`'s `materializeExecConditionGuard` per the axis relations
   > (the same expression as legacy's `GenerateEnCacheCondition`, with the same ingredient set as
   > `materializeTailAwareTileSize`); and the `scf.if` is wrapped by the new pass `afir-exec-condition`, ordered **after** `afir-pipeline-sync` —
   > only the op itself is skipped, with `AllocTensor` / `EnQue` / `DeQue` / `FreeTensor` and the pipeline barriers emitted every pass as usual, verbatim matching legacy's
   > `Loop::GenerateBody`.
   >
   > The six broadcast CPU E2Es are all element-wise correct, with the generated kernels' only differences from before the change being the guard itself plus SSA renumbering.
   > The `cache_block_split_origin_brc_axis` cell has no producer today (`MarkNodeCacheable` unconditionally
   > writes fused), with only lit coverage.
2. **camodel simulation.** The parts are complete (`RUN_MODE=sim` + `ccec` + `libruntime_camodel.so`);
   it is a second parallel build + run path, a separate PR. Without it, changes like `Or` → `Copy` have only reasoning, no numbers.
3. **Analyze what real scenarios each "report unsupported" corresponds to.** Today they are all conservative boundaries: derivable criteria
   with no cases, so rather fall back to legacy. Deciding which to collect first requires knowing what its graphs look like in real models:
   - Broadcast segments adjacent (the destination padded between two segments, `[brc][brc][normal]`);
   - Load / Store with more than 1 segment after merging (needing ND-DMA), and that segment's local stride not 1.

### The Remaining-Issues List (established 2026-09-29)

Recorded in the order "solve one, free one case". The three are mutually independent, with B-2 / B-3 blocked behind B-1 today, but all reviving once B-1 is solved.

**Status: B-1 ~ B-7 all fixed (2026-09-29).** Order-wise, solving B-1 pushes B-2 / B-3 to the fore;
B-3 first rejects per "rather unsupported", B-5 actually computes the offsets, and B-7 folds them back into the original multiplication,
while B-2 wires up `MTE2 → MTE3`. Forms A and B thereby both have CPU E2E, with existing cases' generated kernels
verbatim identical to before the change (62 of 65 identical, the three differing ones being exactly segmented broadcasts — which before the change either computed wrong or failed to generate).
Each item below is recorded as "landing point / symptom / acceptance / fixed", kept because their root causes and criteria remain in the code.

**B-1　Non-unique templates within one stage cannot be selected (blocker) — fixed**

- Landing point: `bridge/PlanSelector/PlanSelector.cpp:37` (`HasUniqueCandidatePerSubgraph` requires exactly one
  template per stage) → `bridge/PlanSelector/AttCostEvaluator.cpp:162` reporting
  `ATT did not provide a complete, constant-cost plan for subgraph 0`, with the root cause in
  `AttCostEvaluator.cpp:31`'s `IsConstExpr()` judging no: the cost expression carries the ATT solver's own unknowns
  (`load0_Load_AIV_MTE2_contrib`).
- Symptom: segmented broadcast's two forms and four shapes all stuck here, with not one CPU E2E addable.
- The impact is not broadcast-only: the reg side's (d) (one more `nddma` template beyond `load_neg_reg_base_store`) is the same thing.
- Acceptance: forms A / B each have one CPU E2E whose template the cost model itself selects and runs through.

> **Fixed (2026-09-29): when constants cannot be substituted, keep all candidates and hand selection to the generated tiling at runtime.**
>
> Landing in `bridge/PlanSelector/PlanSelector.cpp`'s `SelectStaticWinner`:
> when `SelectWinnersFromModels` returns false, no longer report failure but `selections = candidates`.
>
> **This is not blindly picking one**. `PlanToAfir` already builds multi-template AFIR per `template_counts_per_stage`
> (`ScheduleToAfir.cpp:1054`), with ATT then generating a tiling and score func per template, scored by the generated
> host tiling against the actual shape — **legacy does not select templates at compile time at all**; it selects inside the tiling function
> (the generated `tiling.cpp`'s `autofuse_tiling_data_best` / `PgoSolverGenerateAllTilingDataInner`).
> Picking the first is the blind pick: that passes input order off as a performance conclusion. **"When constants are substitutable, still decide at compile time" is not eaten**,
> pinned in reverse by `MultipleTemplatesRequireModelsEvenWithOnePlan`.
>
> Why the cost expression not substituting constants is not an anomaly: besides shape symbols it contains ATT's own solver quantities —
> the core count `block_dim` and the per-axis split sizes — which have values only after tiling solves, while this runs before tiling.
>
> Coverage: `PlanSelectorPolicyTest` adds `SolverBoundCostsDeferSelectionToRuntime` (one plan,
> two templates, both kept) and `SolverBoundCostsRetainEveryPlan` (both plans kept). Mutation verification:
> reverting the fallback to `return false` turns each of these two red with the other 6 unmoved.
>
> **Measured effect**: forms A / B's four shapes' plan selection all pass, no longer reporting
> `ATT did not provide a complete, constant-cost plan`. Keeping all candidates means the `Y1` template must also
> lower, which surfaced B-2 (form A) and B-3 (form B), both subsequently fixed.
> One extra template's code in the kernel and one runtime scoring are this route's inherent costs, **the same design as legacy**
> — legacy also scores by actual shape inside the generated tiling function, not at compile time.

**B-2　The `MTE2 → MTE3` pipeline synchronization is unmodeled — fixed**

- Landing point: `conversion/AFIRToAscendC/AFIRPipelineSync.cpp:425`.
  `synchronizeTransition` recognizes only the three handovers `MTE2→Vector`, `Vector→MTE3`, `Vector→Vector`,
  with `emitError` for everything else.
- Trigger: form A's `Y1` moves the broadcast axes outside the tile, `RemoveRedundantBroadcastNode` deletes `brc`,
  and the graph degrades to `Load → Store` — no V compute in between, so a direct `MTE2 → MTE3` handover.
  Both form A shapes must hit it, with the error reported on `load0`.
- **Not broadcast-specific**: when it hits, the graph has no broadcast op left; any "move in and straight out" graph takes this route.
- Acceptance: a `Load → Store` lit positive (`MTE2 → MTE3`), plus form A's `Y1` generating.

> **Fixed (2026-09-29).**
>
> Landing in `AFIRPipelineSync.cpp`'s `synchronizeTransition`: `MTE2 → MTE3` walks
> `insertQueueSync` — that function was already sufficient (a `PipeBarrier<PIPE_MTE2>` when the producer is MTE2,
> with the release barrier chosen as `PIPE_MTE3` by the consumer); only the dispatch was missing.
>
> **This tier does no barrier fallback**: `PipeBarrier` orders only within one pipeline, and there is no
> barrier between MTE2 and MTE3, so ordering can only come from the queue's enque / deque. Without a queue, error out — letting it through means Store
> might read UB not yet fully moved.
>
> Fixing it surfaced that **the offset's authority is the GM-side descriptor, not the local one** (B-5's original premise was incomplete):
> form A `Y1`'s Store's local stride on `z0` is 0 (that is the deleted broadcast semantics, re-reading the same UB block every pass),
> while the GM destination advances 8 per pass; looking only locally misses the `z0` term and only the first output row is right. But **one cannot look only at GM either**:
> after graph-level merging the GM's original axes are not on the scheduling chain at all (`z0z1z2` is `Original` and records no `from`),
> and then only the local descriptor can answer. So the rule became "use GM's when GM knows this axis, else the local one"
> (`OffsetContext::strideOf`).
>
> Also fixed a same-kind defect in tail-block detection: `materializeTailAwareTileSize` originally compared the **linear index** against
> "is this the last block on the split axis"; in `Y1` the linear index merges `z0` with `z1T`, so only the whole graph's first row
> hit the tail block and every other row's tail pass moved a whole block's length — writing out of bounds into the next row (covered by the next pass, invisible for a few middle rows),
> with the last row writing straight out of the buffer. Changed to compare the **split axis's own coordinate**.
>
> Coverage:
> - CPU E2E adds `load_broadcast_segmented_store_1x8` (form A). Three shapes × two templates
>   (forced selection), 6 combinations verified numerically one by one.
> - lit `afir-transfer-load-store-mte2-mte3.mlir` (a real dump's form-A `B0Y1` template) pins the queue pair;
> - `demo/afir_pipeline_sync_unsupported.mlir` changes from "the whole tier unsupported" to "error when the buffer is a TBuf",
>   continuing to pin the no-barrier-fallback stance.
>
> **E2E still only reaches the template the runtime tiling selects** (both `Y0`); `Y1` is pinned only by the two lit tests above.

**B-5　When the vectorized axes are emptied out, the GM offset must be computed from the non-vectorized loop axes (B-3's positive solution) — fixed**

- Landing point: same as B-3 (`TransferPlan.cpp`'s `segments.empty()` tier). B-3 only rejected this tier without
  computing the offsets.
- What is needed: GM offset = the loop induction variables, decomposed back to each original axis per the merging relations, summed as per-axis coordinate × GM-side stride.
  In the real shape `[1024,1] → [1024,128]`'s `B0Y1`, the loop walks `z0z1Tb` (`z0` and `z1T` merged then core-split),
  needing `Ceiling(128 / z1t_size)` div/mod to extract `z0`.
- Why a separate item: `materializeScheduledTileIndices` today recognizes only the vectorized axes' segmentation, with no "loop axis →
  GM offset" route; and an erroneous div/mod in the axis decomposition is silent.
- Acceptance: form B's CPU E2E (`[8,1] → [8,128]` and `[1024,1] → [1024,128]`) computes correctly,
  with B-3's counterexample lit changed from "rejected" to a positive asserting the offset contains that div/mod.

> **Fixed (2026-09-29)**, but **the scope is larger than this item originally stated**: the same defect exists in **both branches**,
> and fixing them separately means two copies of one formula that will drift, so the movement offsets were unified into one expression.
>
> **The unified expression** (`TransferPlan.cpp`'s `materializeTensorOffset`):
>
> ```
> GM offset = Σ coordinate(a) × strides[a]      // a over the descriptor's non-vectorized axes
> ```
>
> The criterion's source matches legacy (`LoadApiCall::Generate`'s
> `tiler.Offset(current_axis, ub.axis, ub.axis_strides)`): the offset comes from **the tensor's own descriptor**,
> accumulated per axis. `strides[a]` records the moved tensor's per-axis element strides (Load's `result_descs`,
> Store's `operand_descs`, verified consistent with the GM-side descriptor at all four Load/Store spots across `Y0`/`Y1`).
> Axes with literal-0 strides skip the whole term.
>
> **Where the coordinates come from**: `materializeAxisIndexFromLinear` decomposes the linear index
> (`core index × intra-block length + induction variable`) layer by layer down the graph's axis tree (row-major: a branch's span is the product of its inner branches'
> loop counts). **Merging and splitting are the same thing** — a `Merged` axis's branches take `from`, a split axis takes its
> `(outer, inner)` pair, both one row-major decomposition, so one `axisChildren` function covers both.
> Loop counts take the graph axis's `size` (the split axis written as `Ceiling(...)`, the same quantity as `AxisValues::loopSize`).
>
> **Not recovering coordinates from the IR**: `LoopGenerate` did materialize each root axis's coordinate and stamp `#afir.axis_binding`
> (`generateMergedAxisSourceIndices`), but those values have no consumers today and vanish as dead code after
> `afir-memory-allocate` (measured: `axis = 0, role = axis_index` present in `02_afir-loop-generate`'s dump but
> absent in `03_afir-memory-allocate`). So recompute from the graph, not depending on any value surviving to conversion.
> **The formula duplicates `LoopGenerate`** — known; converging it is B-7.
>
> **Why both branches had to change**: the original "no segments left" tier returned 0 (B-3), and the other returned
> `linear index × segment length`. The latter holds only when "the segment contains only the split axis and the loop axis happens to be its block".
> `[1024,1] → [1024,128]`'s `size(z1T)` is exactly 1, so that multiplication happened to be right too — **testing only this shape
> cannot detect the problem**; `[8,1] → [8,128]`'s `size(z1T) > 1`, where Store should walk
> `z0 × 128 + z1T × z1t_size` per pass but computes `L × z1t_size` by segment length, **silently wrong** (the Load-only first version
> measured exactly so: Load right, Store still wrong, with the CPU simulator mismatching from element 128 on). Both shapes entered the cases.
>
> Coverage:
> - CPU E2E `load_broadcast_segmented_store_8x1` / `_1024x1` (form B's two shapes).
> - lit `afir-transfer-collapsed-tile-gm-offset.mlir` (a real dump's `B0Y1` template,
>   pinning Load's offset as `(linear index / size(z1T)) % 1024 × 1` rather than constant 0).
> - lit `afir-broadcast-two-segment.mlir`'s Store section CHECK changed to per-axis two-term addition.
> - Mutation verification: reverting the per-axis coordinates to the "linear index" itself turns that lit and `_8x1`'s E2E red each.

**B-7　The per-axis offsets lack strength reduction: existing kernels gain a few integer ops per pass (a performance item) — fixed**

- Symptom: after B-5 unified the offsets into per-axis expressions, **all 62 existing CPU E2Es' kernel texts changed**
  (the earlier "verbatim unchanged" property was broken by that change; measured: all 62 different, yet all 62 E2Es numerically passed).
  Taking `load_add_store_128x23x5`, each movement's per-pass cost went from 1 `muli` to
  `divsi` + 2 × `remsi` + 2 × `muli` + `addi`, 6 total (plus 3 loop invariants liftable by the compiler).
- Why: the split pair's two terms `coord(outer) × (b × s) + coord(inner) × s` can fold back to `linear index × s` when
  `stride(outer) == stride(inner) × loop count(inner)` — the old expression. The per-axis expression skipped that reduction.
- Fix: add a **stride-continuity** folding in `materializeTensorOffset` (the same criterion
  `collapseVectorizedAxes` uses to merge vectorized axes): when adjacent branches satisfy
  `s_i == s_{i+1} × loop count(a_{i+1})`, fold into one term using the parent level's linear index. Needs ExprAttr's symbolic equality
  (`provablyEqual` in `Broadcast.cpp` is the reference).
- Benefit: the existing 62 kernels return to verbatim unchanged — simultaneously a stronger equivalence check than "all E2E numerics pass".
- Along the way: converge B-5 and `LoopGenerate::generateMergedAxisSourceIndices`'s same formula into a helper shared by both.

> **Fixed (2026-09-29).**
>
> Landing in `TransferPlan.cpp`'s `axisUnitStride`: compute one axis's **unit stride** — when the whole subtree's offset can be written as
> `index(R) × unit`, return that `unit`; otherwise fail. Two recursion rules:
>
>   - `R` itself in the descriptor → `unit = strides[R]` (bottomed out);
>   - otherwise each branch must fold to `unit_i`, with **adjacent branches' strides contiguous**:
>     `unit_i == unit_{i+1} × loop count(a_{i+1})`; when holding, the whole run folds to the innermost branch's `unit`.
>
> This continuity criterion is the same one merging uses for vectorized axes, so `VectorSegmentation.cpp`'s file-local
> `multiply` was lifted to `SymbolicBuilder.h`'s `multiplyExprs` (the second consumer appearing),
> with equality directly via `ProveExpressionsEqual`, not adding a third `provablyEqual` wrapper.
> **Cannot string-assemble the product** — `Expression::Parse` accepts only canonical form; that would silently fail to hold.
>
> Along the way, fixed one "instruction count unchanged but text changed": the linear index is now built **on demand**. When the offset is constant 0 (the broadcast-source tier)
> not one op is emitted; otherwise that `core index × intra-block length` would hoist from Store to Load.
>
> **Verification**:
> - Diffing generated kernels one by one against **HEAD** (before this round's changes): **62 / 64 verbatim identical**, the two differing being
>   segmented broadcasts — HEAD's two are exactly the wrong-computing version. Stronger than "all E2E numerics pass": it proves the existing
>   60 elementwise cases' output untouched by a single byte.
> - Mutation verification covered in both directions:
>   - Turning the folding off entirely (reverting to pure per-axis expressions) → `afir-broadcast-two-segment.mlir` red;
>   - Removing the continuity criterion (unconditionally folding to the innermost branch) → `afir-transfer-collapsed-tile-gm-offset.mlir` red.
> - **E2E is blind in the second direction**: the `Y1` template is selected by runtime tiling, and E2E reaches `Y0`.
>   So only lit can pin that criterion — when adding segmented-tier cases, do not trust E2E green alone.
>
> **The duplication's handling (2026-09-29)**:
>
> - **The file-local copy is merged**. `materializeAxisOffset` (per-branch summation) and
>   `materializeAxisIndexFromLinear` (tail-block detection needs the split axis's own coordinate) originally each wrote a row-major expansion;
>   now both share `materializeChildCoordinate`.
> - **Not merged with `LoopGenerate::generateMergedAxisSourceIndices`'s copy**, with the criterion written in
>   `materializeChildCoordinate`'s comment: that side's loop counts are its own earlier-materialized
>   `AxisValues::loopSize` values with spans computed before the loop and reused; this side can only re-materialize from the graph's `size` expressions
>   (those values have no consumers, DCE'd after `afir-memory-allocate`), and must emit at
>   `ConversionPatternRewriter`'s current insertion point. Forcing a share would either move that side's multiplications into the loop (all 62 existing
>   kernels' texts changing) or pass spans in as parameters (leaving only `divsi` + `remsi` shared).
>   Neither is worth it.

**B-6　With multiple templates, `tiling_key` takes the graph-level value and hits duplicates (blocked by a diagnostic, not silent) — fixed**

- Landing point: `bridge/ScheduleToAfir/ScheduleToAfir.cpp:711`:
  `info.tiling_key = graph.GetTilingKey() >= 0 ? graph.GetTilingKey() : templateId`.
  The graph-level key returns the same value for **every** template in a stage.
- Symptom: `GenKernelEntry: duplicate tiling_key in stage 0`
  (`conversion/AFIRToAscendC/GenKernelEntry.cpp:227`). **Reportable, not silent**.
- Trigger: the caller called `AscGraph::SetTilingKey` on the input graph with multiple templates in some stage.
  The E2E cases all call `SetTilingKey(0)` (previously one template per stage, no collision); after B-1's fix
  form B hit it immediately, and removing that line passed.
- Acceptance: when erroring, the cause is stated; the rule that `tiling_key` matches ATT is written into the code.

> **Fixed (2026-09-29). After investigation the conclusion: AFIR's rule was right all along; what was missing was the diagnostic.**
>
> ATT's rule (`att/gen_model_info/gen_model_info.cpp`'s `GenerateModelInfoWithContext`) is:
>
> ```
> uint32_t tiling_key = 0;
> for (auto &graph : graph_list) {        // graph_list is one stage's impl_graphs
>   tiling_key = graph.GetTilingKey() >= 0 ? graph.GetTilingKey() : tiling_key;
>   model_info.tiling_case_id = tiling_key;
>   ...
>   tiling_key++;                         // incremented at the loop's end; this line was missed at first
> }
> ```
>
> With no key set on the graph, that counter is the template index within the stage, so `ScheduleToAfir` taking `templateId`
> **is equivalent to ATT**; with a key set, both sides use it. `CheckKeyValid` requires all-set or all-unset within a stage,
> so combinations like "the first set, the second not" that would fork the counter from `templateId` cannot get in.
>
> **So the duplicate is not AFIR's defect but an invalid input**: the graph-level key is inherited by every impl_graph, and when one stage
> produces multiple templates all templates get the same value, **which the host side equally cannot distinguish** (ATT only checks "all set or all unset", not duplicates).
> Ignoring the graph-level key by `templateId` would be worse — the host writes the graph-level key while the device compares template indices, silently mismatching,
> with not one template selectable.
>
> The fix is therefore a diagnostic: `ScheduleToAfir` checks, while building AFIR, that keys within a stage are mutually distinct, erroring on collision
> and stating the cause and fix ("remove the graph-level `SetTilingKey`, letting per-template keys fall back to template indices"),
> no longer waiting for `GenKernelEntry` to surface it as "duplicate key" — that diagnostic gives no hint what to change.
> `GenKernelEntry`'s check stays as a backstop, with the cause added to its message.
>
> Coverage: `ScheduleToAfirTest.RejectsTemplatesSharingAGraphLevelTilingKey` (two impl_graphs sharing
> graph-level key 0 → `PlanToAfir` fails with `templates sharing tiling_key 0` in the diagnostic).
> Mutation verification: removing that duplicate check turns it red. The existing `DefaultsUnsetTilingKeysToTemplateIds` pins from the other direction
> "no key set falls back to the template index".
>
> Along the way: this round's new E2E cases (`load_broadcast_segmented_store`) do not call `graph.SetTilingKey`,
> for exactly this reason — its stage has two templates.

**B-3　The `segments.empty()` tier missed the GM-side stride criterion — silently wrong (fixed, then B-5 turned it from "rejected" to "computed right")**

- Landing point: `dialect/AFIR/Analysis/TransferPlan.cpp:317`:

  ```
  if (segments->segments.empty()) {
    // Not one segment left: …… this tile is one element, and the address does not advance with the tile.
    return ScheduledTileIndices{zero, ... 1};
  }
  ```

  "The local tile has one element" does not imply "the GM address does not advance", yet this tier **directly returns offset 0**.
  The 2026-09-23 document's Requirement 5 originally wrote this criterion — "the offset is 0 (**and requires the GM-side descriptor's strides
  to be all literal 0**, otherwise 'the offset is always 0' has no basis)" — but the implementation kept only the 0 without landing the criterion.
- Symptom (form B's `Y1`, both shapes): generates, compiles, runs to completion, **wrong result**.
  From `[1024,1] → [1024,128]`'s element 128 on, everything equals `input0[0]` when it should be `input0[1]`.
  In the generated kernel, Load always reads `v28[c0_idx]` in-loop (offset constant 0) while Store's offset advances
  (`v29[v84]`) — spreading `input0[0]` across each row per pass.
- **The two `Duplicate` E2Es added today cannot catch it**: their GM sources genuinely have one element,
  for which offset 0 is correct.
- Acceptance: add the criterion (fail and fall back to legacy when unmet), with a counterexample lit pinning non-legalization when the criterion is unmet.

> **Fixed (2026-09-29)**, but **the originally recorded criterion itself was inaccurate, and both sentences need changing**.
>
> First, "the GM-side strides are all literal 0" is both too strict and too loose: the `[1,1] → [8,128]` Duplicate positive's
> GM source is `repeats = [1,1], strides = [0, ...]`, which "all strides 0" would reject together.
> The real criterion is **the address cannot move**: every GM-side axis has either `repeat` the literal 1 (one element) or
> `stride` the literal 0 (walking lands on the same address). A symbolic `repeat` always counts as "possibly greater than 1".
>
> Second, the original comment's "this tile is one element" is also wrong. The real dump (`B0Y1`) has a local tile of
> `1024x1x1` — **1024 elements** — with only one axis (`z1t`) participating in vectorization and its extent 1.
> What is emptied out is the vectorized axes, not the whole tile. The address walks the **non-vectorized** loop axis merged from `z0` and `z1T`.
>
> Landing point: `dialect/AFIR/Analysis/TransferPlan.cpp`'s `segments.empty()` tier, adding
> `getGlobalDescriptor` (strictly complementary to `getLocalDescriptor`: Load takes `operand_descs`,
> Store takes `destination_descs`).
>
> Coverage: `test/lit/conversion/afir-transfer-collapsed-tile-gm-advances-unsupported.mlir`
> — **using the real dump directly** (that template as-is, with only the template index and tiling_key set to 0), pinning
> `failed to legalize operation 'afir.load'`. Mutation verification: deleting the criterion turns it red.
> The two Duplicate E2Es stay green as before.
>
> **Consequence: form B's MLIR path falls back to legacy whole** (the `Y1` template rejected, the whole plan module failing to lower).
> That is, B-3 fixed "silently wrong" at the price of "explicitly unsupported" — correct, but form B's E2E still
> could not be added, waiting for B-5.

### Test Commands

```bash
bash ./mlir-test.sh
```

Expected: all green; CPU E2E count **66** (60 when this requirement started, with broadcast cases growing from 0 to 6, see "Test Coverage Status").

---

## Acceptance Criteria

1. `collapseVectorizedAxes` is stage-2 merging's sole MLIR-side implementation; `vectorized_strides.front()`
   's 0/1 branch is deleted rather than retained; `TransferPlan`'s single-axis field is **renamed** `tileInnerAxis`
   (`getTileInnerAxis` renamed too). The field's retention is not a leftover single-axis assumption: movement length and address both now derive from segmentation, but **the tail-block correction must know which axis takes the tail length on the last pass**, a property of one axis that segmentation cannot answer.
   The "take the outermost vectorized axis" criterion's reach is written in `getTileInnerAxis`'s comment.
2. `afir.broadcast`'s single-broadcast-segment tier has **one implementation on the mem side** (the reg side not this round, Functional Requirement 6), with lit positives for both segment directions.
3. `afir.broadcast`'s multi-broadcast-segment decomposition has two lit positives (four segments `(1,B,1,B)` + five segments), asserting
   "N+1 `Broadcast` + N `PipeBarrier`, with the outer one's destination offset by a whole block and repeat `extent-1`";
   **coverage strictly exceeds legacy's four axes** (legacy `ASSERT`s on the five-segment one).
4. Every emitted `Broadcast` call's third argument is always `1` or its fifth argument always `0` (Functional Requirement 7's invariant), pinned by lit.
5. **Existing CPU E2Es' generated kernel texts verbatim unchanged** (measured after the Load / Store changes: 60 snapshots `diff`ed one by one, 60 identical, 0 different), with `bash ./mlir-test.sh` all green and the E2E count unchanged. The baseline is **60** `check-e2e-cpu-*` (measured 2026-09-28; the predecessor document's 47 was the number then and has expired).
6. `afir-broadcast-multi-axis-unsupported.mlir` goes from counterexample to positive (renamed
   `afir-broadcast-two-segment.mlir`), **with the descriptor unchanged by a single word**, running the whole lowering pipeline:
   zero extra loop levels, one `Broadcast`, plus Load / Store each reading the same batch of strides correctly.
7. The assumptions table's "counter-mode `Copy`'s destination-tensor slack" is checked (probe conclusion P6): it is the CPU-debug
   check's conservative model, not a correctness prerequisite, with the formula measured and recorded. Therefore **no** tier is reverted to unsupported over it,
   and no compile-time backstop is added; the criterion's `Z` / `K` are symbols on real graphs, undecidable at compile time.
8. Every conclusion in this document's "probe conclusions" section is traceable in the text to file:line; `RemovePad`, camodel performance verification,
   plan selection, and `exec_condition` each have a reason and landing point in the "not doing this time" table.
