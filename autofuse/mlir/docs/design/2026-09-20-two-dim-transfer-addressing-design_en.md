# Design of Two-Dimensional Tile Addressing for Transfers

> **Interface migration note (2026-10-22)**: the `AF_MLIR_PINNED_*` / `AF_MLIR_ENABLE_PLAN_PINNING` mentioned in the body are historical interfaces, now removed; the current ATT `AUTOFUSE_DFX_FLAGS` uses `--force_schedule_result` / `--force_tiling_case`. Candidate numbers must be checked against the schedule dump for the current shape.

> Status: In implementation (S1-S5 are complete, with two E2E matrix items of S5 remaining pending 910B real-machine / RCore / AllLoad closure,
> see 8.5; RA lowering was unblocked on 2026-09-23 and is no longer a blocker). A major revision was made on 2026-09-21 based on the
> measured results of the ARAR scheduling probe,
> overturning the premise that "the scheduler normalizes reduce into two dimensions" (measured 4 / 3 / 3 / 2 roots),
> and accordingly promoting "continuity merging" and "wrapping outer loops for > 2 roots" from known debt into this phase.
>
> Coverage goal: the **RCommon / RCore / AllLoad** three scheduling templates of reduce × the **AR / RA** two
> reduction forms, six combinations in total. **Every tiling case of every combination must be lowerable**, not "getting
> one working is enough".
>
> Related: [910B wrongly judged as not supporting DataCopyPadExtend](../development/2026-09-20-datacopy-pad-extend-wrongly-disabled-on-910b_en.md)
> —**fixed**; this scheme has no remaining external blockers.

# 1 Introduction

## 1.1 Purpose

Let the addressing of AFIR's transfer operators (`afir.load` / `afir.store`) cover **reduce's three scheduling
templates × two reduction forms**:

| | RCommon (`kCommon`) | RCore (`kRCore`) | AllLoad (`kAllLoad`) |
|---|---|---|---|
| **AR** | Must support | Must support | Must support |
| **RA** | Must support | Must support | Must support |

The existing `TransferPlan` recognizes only a single vectorized axis, a single loop layer, with `loop_axis` being a block-inner axis;
**none of the six combinations can get in**. There are two failure forms, the first being the dangerous one:

- `getVectorizedAxis()` takes `.front()` **without a size check**, silently taking only one of multiple vectorized axes →
  allocation by N dims but addressing by 1 dim, **silently transferring wrong addresses**
- `buildScheduledPlan`'s `splitPairOtherId` reverse lookup falling through → `failure()` (diagnosable)

This document gives the positioning formula, the effective view's reduction rules, data structures, failure forms, and phasing,
while cleaning up four confirmed debts on the addressing chain.

**Target readers**: developers taking over `dialect/AFIR/Analysis/TransferPlan.*` and
`conversion/AFIRToAscendC/Implementations/`.

**Expected output**: an implementation basis that can be committed directly per S1-S5.

### 1.1.1 AR / RA Is Neutral to Addressing

`TransferPlan` builds its table only by `vectorized_axis` order, **caring not which axis is A and which is R** —
that distinction belongs to `ReducePlan`. So "supporting RA" adds no extra work on the addressing side; the real RA work
is on the lowering side (`reduce_init`'s row-major assumption and accumulation length taking the physical first dim), outside this scheme's scope.

This scheme's only obligation toward RA: **must not introduce any assumption relying on "the last axis is the reduced axis"**.

### 1.1.2 What Each of the Three Templates Requires

Per `optimize/optimize.h:33-37`'s `ReduceTemplateType`, `schedule.h:25-42`'s
`TilingCase`, and `axis_group.h:19-24`'s `AxisGroup`:

| Template | Block-split axes | tile axis source | Measured `vectorized_axis` root count |
|---|---|---|---|
| **RCommon** | 1 root (the A axis) | `y_group` + `r_group` + `n_group`, normalized after the scheduler's axis merging | **4 / 3 / 3 / 2** (four tiling cases, see 4.2.2) |
| **RCore** | **2 roots** (A axis + R axis, `reduce_is_block = true`) | Same as above | **4 / 3 / 3 / 2**; the block axes are A and R's TileOuter **merged first then block-split**, not two independent block axes |
| **AllLoad** | 1 root | `y_group` + `r_group` (**without `n_group`**, see `schedule.cpp:714`) | Fewer axes, falling into the same logic, no extra requirements. **Measured on 2026-10-01**: 2D AR is `[A_inner, R]` 2 roots; 3D ARA is `[R, A_inner, A_outer]` 3 roots (hence judged as **RA**). See [the AllLoad template design](2026-10-01-afir-reduce-allload-template-design_en.md) 2.3 |

`TilingCase` also has `ub_tiling_id_x` / `_y` / `_r` **three** UB split slots, so
"tile axes have at most two roots" never held from the start.

**All four tiling cases must be lowerable** — this scheme's hard constraint (not "getting one working is enough").
It directly decides that `> 2 roots` cannot report unsupported — only one of the four candidates is 2 roots. This item promotes
"wrapping outer loops outside the 2D DMA" from known debt into this phase's scope (S4).

## 1.2 Scope

### Included

- `TransferPlan`'s plan structure changes from four scalar axes to a **`TransferDim` array** (no axis ids,
  isomorphic to the legacy `DataCopyParams`, see 4.1)
- GM offset changes to a **sum over `axis \ vectorized_axis`**, assuming no loop nesting depth,
  and doing no `splitPairOtherId` reverse lookup (see 4.2.1)
- **Effective view**: zero-axis removal, extent-1 removal, **continuity merging**, not crossing TileInner boundaries
  (four rules copied from legacy, see 4.2.2)
- **Wrapping `scf.for` outside the DMA when there are > 2 effective axes** (the equivalent of legacy `CreateOuterFor`, see 4.2.6)
- `ScheduledTileIndices` extended into `DataCopyPadExtend`'s four parameters, **named by space**
- **The symbolic closure gate**: strides' free symbols must be ⊆ `asc_graph.size_var` (see 4.2.5)
- Compute operators (elementwise) explicitly rejected on 2D tiles
- Reduction operators can explicitly choose which descriptor the "local side" takes
- Cleaning four addressing debts

### Excluded

| Item | Reason |
|---|---|
| legacy's runtime `need_swap` either-or | `CreateDmaCall` emits **two** DMAs for > 2 roots, wrapped in `if (ActualSize(second-to-last) < ActualSize(third-to-last))` to choose blockCount. That is a pure performance choice not affecting correctness; this phase emits only the `need_swap = false` version, halving code size. Recorded as L7 |
| 2D elementwise | See 3.2.3; the connection method is decided (linear spans), not this phase |
| `afir.sum`'s RA lowering (`reduce_init` and accumulation length) | AR's multi-axis merging already completed closing S4's numeric acceptance; RA remains an independent requirement, orthogonal to addressing |
| 910B's `DataCopyPadExtend` judgment | Fixed and validated by 910B tikicpulib API UT, see the dependency at the top |
| Bridge changes | **Not a single line needed**, see 2.4 |
| TilingData schema / `size_var` extension | **Not needed**. Symbolic closure is measured to hold, see 4.2.5 |

### Components Involved

Autofuse Codegen/Backend (the MLIR subtree). SuperKernel, Python bindings, and packaging delivery are not involved.

# 2 Overall Description

## 2.1 Software Overview

### 2.1.1 Project Introduction

`TransferPlan` is a pure analysis component under `dialect/AFIR/Analysis/`, answering two questions:

1. **Is this transfer operator's form supported** (`buildTransferPlan`, read-only attributes, building no IR)
2. **Which segment this round transfers** (`materializeScheduledTileIndices`, building `arith` IR. This scheme
   renames it `emitScheduledTransfer` and turns it into an emitter, see 3.5.1)

The two are separated because the first function is called twice per operator: once in `queryLowering` (capability query, before
any IR), once in rewriting. Failure at the capability query stage means "**this form is unsupported this phase**",
not "computed wrongly".

The current implementation implies **six premises**, all satisfied by elementwise and none by reduce after R-axis splitting.
The table's reduce facts come from the 2026-09-21 ARAR scheduling probe (`Construct_Reduce_ARAR`,
RCommon case[0], full data in 4.2.2):

| Premise | Code location | reduce's reality | Failure form |
|---|---|---|---|
| Only one vectorized axis | `getVectorizedAxis()` takes `.front()`, **no size check repo-wide** | `vectorized_axis = [z0t, z2, z1t, z3]` four roots | **Silently** takes the outermost, dropping three |
| Only one loop layer | `findLoop(op, plan.loopAxis)` | Four axes hang on **two** loop subtrees (`z0T` and `z1T`) | The other tree's induction variable cannot enter the offset |
| `loop_axis` being exactly a block-inner axis | `splitPairOtherId == loopAxis && type == BlockOuter` | RCore's block axis is `z0Tz1TTB` (A and R's TileOuter **merged then** split), with `AxisType` being `Merged`-derived, forming no split pair with any tile axis | `failure()` |
| Outer axes obtained by `splitPairOtherId` reverse lookup | `TransferPlan.cpp:123-130` | Same as above; one-to-one reverse lookup fails on merged axes | `failure()` |
| GM offset is a single term, not multiplied by stride | `globalOffset = tileIndex × tileSize` | `z0t`'s GM stride is `s1*s2*s3` (not 1), and the whole `z1T` term is missing | **Silently** missing a factor |
| Local side = result if there is a result / operand otherwise | `TransferPlan.cpp:88` | The reduction's input and destination are **both on UB**; `b0_max`'s result side has `vect_strides = [s2, 1, 0, 0]`, while the Load side does not | Building the plan per the result side drops two zero axes |

**The two failure forms must be seen separately.** `failure()` is diagnosable; `.front()` and "offset not multiplied by stride"
are **silently wrong values**. S1's first task is completing the latter into checks, changing reduce from "silently transferring wrong" to
"explicitly rejected".

Another fact not among the "premises" but equally without a place of expression: **the UB axis order differs from the GM axis order**
(case[0]'s UB order is A A R R, while the GM layout is A R A R), see 4.2.6.

### 2.1.2 Product Environment

- **AscendC**: 2D transfers are emitted through `autofuse/ascendc/api/datacopy.h`'s
  `DataCopyPadExtend(dst, src, block_count, block_len, src_stride, dst_stride)`, landing on `AscendC::DataCopyPad`. That wrapper is same-named and same-signed on both the mem-based and reg-base
  supply tables.
- **Target capability**: controlled by `TargetFeature::DataCopyPadExtend`. Both V2201
  (`Ascend910B1`) and V3510 (`Ascend950DT_950x`) are `Available`; 910B's historical misjudgment
  is fixed, see the dependency at the top.
- **No new** `rt*` / `aclrt*` calls, and the kernel entry ABI is unchanged.

## 2.2 Software Functions

1. Reducing an **effective view** (N items of
   `{extent, globalStride, localStride}`) from the local-side `TensorDescAttr`'s two stride tables
2. Materializing the GM offset per `Σ_{a ∈ axis \ vectorized_axis} axis_index(a) × strides[a]`
3. The innermost ≤2 items materialize `blockCount` /
   `blockLen` / both strides per "gap = outer stride − actual length this time"; each remaining item emits one `scf.for` layer
4. Unsupported forms report `UnsupportedShape` at the capability query stage, not entering rewriting
5. Compute operators reject 2D tiles rather than computing only the first row

## 2.3 Design Constraints

| Constraint | Source | Impact |
|---|---|---|
| `buildTransferPlan` must be pure | The capability query calls it before IR | Must not build any op |
| **The descriptor's `axis` length must equal the memref rank** | `AFIRVerifierUtils.cpp:113`, with the bridge side being `MemRefType::get(v.tensor.shape, ...)` (`AfirBuilder.cpp:154`) | Multi-axis descriptors can only hang on same-rank memrefs. When constructing test fixtures, **both** the memref rank and `indexing_maps`' dim count must be given correctly, otherwise the op verifier blocks it before reaching `TransferPlan` |
| **Vectorized axes have no `actual_size` binding** | `LoopGenerate` emits `ActualSize` only for **the axis it generates a loop for** (`:543`, `:594`, used as the loop bound). A 2026-09-21 measurement of a block+tile split graph shows what survives to phase C is `axis=4 (loop axis) actual_size` and `axis=2 (vectorized axis) tail_size` — **the vectorized axis has only tail, no actual** | Tile lengths must be **computed on the spot** per `{axis_size, tail_size, outer index}`, with no binding to look up. The block's `axis_index` does exist, usable directly for offsets |
| Strides may be symbolic expressions | UB row pitch looks like `8 × Ceiling(z1t_size / 8)` | The conversion must carry symbolic lowering; after `MemoryAllocate` the pipeline has no more symbolic lowering, and `afir.symbolic_eval` must be eliminated within this conversion |
| The plan cannot get the transfer direction | Load / Store share one function | DMA parameters **must be named by space**, with direction mapping on the emission side |
| CPU E2E only has 910B1 | `AF_MLIR_E2E_CPU_SOC_VERSION`, `tikicpulib_ascend910B1` | After the 910B judgment fix, this constraint changes from "blocking" to "**910B being the only target able to validate numerics**". 2D and > 2D correctness ultimately relies on it; the 950 path has only text comparison |
| No hard-coded chip types | `编码红线.md` Graph-autofusion rule 2 | Capability judgment goes only through `TargetProfile`; soc literals must not be written in conversion |

## 2.4 Assumptions and Dependencies

### Verified Premises

- **The bridge needs no changes at all.** `AfirBuilder::makeTensorDescAttr`
  (`AfirBuilder.cpp:214-222`) has no `node.type` branch; the four addressing tables
  (`axis`/`strides`, `vectorized_axis`/`vectorized_strides`) are **copied as-is from the scheduler
  DTO**, treating all nodes equally. reduce's two `vectorized_axis` items have long been in the IR;
  their being unused today is purely because `TransferPlan` reads only `.front()`.
- **The scheduling loop's tile origin needs no `localOffset`.** `8fcd2ebe` removed it from `ScheduledTileIndices`,
  because queues rotate slots themselves and TBuf holds one tile per `b{id}_size`. In 2D the tile's
  origin is still the buffer base, with **UB offset still 0**.
- **lit can pin targets.** `af-opt --target=<soc>` is already used in several existing lit tests; 2D IR and
  emission text can be validated per target separately. **Both targets must be validated, not one of the two**: V2201 (910B) walks the
  mem-based supply table and V3510 (950) walks reg-base; `DataCopyPadExtend` is same-named and same-signed on both tables but not the same implementation (2.1.2). Validating only V3510 would leave 910B's mem-based 2D emission
  entirely untested.
- **The linear span formula already exists.** `CanonicalMaterialization.cpp:330`'s
  `materializeQueueMemberElementCount` is exactly `Σ(repeat−1)×stride + 1`, using
  checked arithmetic. Reuse it when connecting 2D elementwise, **do not rewrite**.
- **Real ARAR's scheduling artifacts are measured** (2026-09-21, `optimize_ut` +
  `Construct_Reduce_ARAR`): RCommon and RCore each have 4 tiling cases,
  with `vectorized_axis` being 4 / 3 / 3 / 2 roots respectively. Data in 4.2.2.
- **Symbolic closure is measured to hold** (the same probe): the free symbols of all eight graphs'
  `strides` and `vectorized_strides` **all fall within `asc_graph.size_var`**,
  with none missing. Mechanism and consequences in 4.2.5.

### To Be Confirmed

- **Whether the pad semantic difference causes actual wrong values**: the behavioral difference between `DataCopyPad` (`isPad = true`) and
  `DataCopy` on non-32B-aligned tails is unmeasured. Recorded in the precondition document §4.2.

### External Dependencies

- 910B's `DataCopyPadExtend` judgment is **fixed and validated** (see the top link); this scheme has no remaining external blockers.

# 3 Requirement Analysis and Design

## 3.1 Overall Description

The data flow is unchanged, still two phases:

```
buildTransferPlan(op, side)                 pure analysis, read-only attributes
   ├─ getMaps            indexing_maps absent, or exactly two with matching dims/symbol counts
   ├─ getLocalDescriptor takes the local-side TensorDescAttr by side
   ├─ checkSymbolClosure  both stride tables' free symbols ⊆ asc_graph.size_var
   └─ reduceEffectiveView four rules reduce into N items {extent, gmStride, ubStride}
          ↓ TransferPlan{kind, dims[1..N]}
emitScheduledTransfer(op, builder, plan, emitBody)      builds IR
   ├─ globalOffset = Σ_{a ∈ axis \ vectorized_axis} index(a) × strides[a]
   ├─ dims.size() > 2 → one scf.for layer per outer item, each side adding Σ i × stride
   └─ innermost ≤2 items → blockCount / blockLen / globalStride / localStride
          ↓ ScheduledTileIndices (at the innermost layer)
DataMovement          maps the two strides by direction, emitting DataCopyPadExtend
Unary/BinaryElementwise   rejected when dims.size() != 1
```

Two key changes:

1. **Offsets no longer rely on paired reverse lookup, but on set-difference sums** — the axes in the `axis`
   table not in `vectorized_axis` are exactly the loop layers remaining outside the tile, each multiplied by its own stride. Merged block axes are automatically covered.
2. **The materialization function changes from "returning values" to "an emitter"** — >2 roots need `scf.for` nesting, and the offsets inside
   loop bodies depend on induction variables, requiring computation inside loops; a flat return value cannot carry it.

## 3.2 Functional Requirements

### 3.2.1 Functional Requirement 1: Effective Views Replace Scalar Axes

**1) Introduction**

Unbind the plan from the premise set of "one vectorized axis + one loop layer + loop_axis being block-inner",
instead reducing an **effective view** from the local-side descriptor's two stride tables.

**Key trade-off: the effective view carries no axis ids.** Because after continuity merging, one entry's extent is
the product of several axes, corresponding to no single scheduling axis, with no id to fill. Legacy admitted this long ago
(`api_call_utils.h:20`'s `DataCopyParams` is three parallel `SizeExpr` arrays,
with no axis id at all). This scheme is isomorphic to it.

**2) Input**

| Source | Fields | Usage |
|---|---|---|
| The local-side `TensorDescAttr` | `vectorized_axis` / `vectorized_strides` | The tile's axis order and UB strides |
| The same descriptor | `axis` / `repeats` / `strides` | The same axes' ranges and GM strides |
| The `func`'s `afir.asc_graph` | `size_var` | The symbolic closure gate (4.2.5) |
| The op's `afir.sched` | `loop_axis` | Serves only as the gate of "this op was scheduled" (`>= 0`), not entering the plan |

**No longer needed**: `asc_graph.axes`'s `splitPairOtherId` / `from` — the paired reverse lookup is deleted entirely.

Invalid inputs:
- `vectorized_axis` and `vectorized_strides` lengths unequal → `failure()`
- An axis not in the `axis` table (no GM stride / repeat found) → `failure()` (contract broken)
- A stride's free symbols not in `size_var` → `failure()` (see 4.2.5)

**3) Processing**

One **inside-out** sweep (the same order as legacy `CalculateDmaParams`; the four reduction rules
are in 4.2.2):

```
for axisId, ubStride in reversed(zip(vectorized_axis, vectorized_strides)):
    pos      = indexOf(descriptor.axis, axisId)        # missing → failure()
    gmStride = descriptor.strides[pos]
    extent   = descriptor.repeats[pos]

    # Rule 1: axes with extent == 1 take no dimension
    if isOne(extent): continue

    # Rule 2: skip when both strides are 0 and ShouldIgnoreDataCopyZeroAxis holds
    if isZero(ubStride) and isZero(gmStride) and shouldIgnoreZeroAxis(...): continue

    # Rule 3: merge when contiguous with the accumulated inner side (three-valued judgment; merge only when decidable)
    if canMerge(dims.back(), gmStride, ubStride): dims.back().extent *= extent; continue

    # Rule 4: do not merge across TileInner boundaries
    dims.push({extent, gmStride, ubStride})

reverse(dims)                    # back to outer -> inner
if dims.empty(): return failure()
```

**No upper-bound criterion.** `dims.size() > 2` is no longer a failure condition — the excess is carried by
4.2.6's outer loops. This is the direct consequence of "all four tiling cases must be lowerable" (1.1.2).

**4) Output**

`TransferPlan{kind = Scheduled, dims[1..N]}`. 1D input degenerates to
`dims.size() == 1`, semantically equivalent to before the change.

---

### 3.2.2 Functional Requirement 2: Runtime Offsets and DMA Parameters

**1) Introduction**

Change the GM offset from monomial to sum form, and complete `DataCopyPadExtend`'s four parameters.

**2) Input**

`TransferPlan`, plus the `#afir.axis_binding` markers left by `LoopGenerate` in the IR and
the function entry's `afir.tiling_param` (the symbolic binding source).

**3) Processing**

**Step one: GM offset = set-difference sum.**

```
globalOffset = Σ_{a ∈ descriptor.axis, a ∉ descriptor.vectorized_axis}
                   axisIndex(a) × materializeRuntimeSize(descriptor.strides[a])
```

`axis \ vectorized_axis` is exactly "how many loop layers remain outside the tile". case[0]'s
`axis` has 7 roots and `vectorized_axis` has 4, with the difference being `[z0TB, z0Tb, z1T]` —
block outer, block inner, and R's TileOuter, neither more nor less.

`axisIndex(a)` comes from `#afir.axis_binding`, with only two kinds:

| Axis form | How to fetch | `LoopGenerate`'s production point |
|---|---|---|
| Having `scf.for` | Follow the parent chain to the `AxisBinding<Loop, a>` loop, taking the induction variable | `:554` |
| `BlockOuter` (producing no `scf.for`) | `findAxisValue(a, AxisIndex)` | `:525-531`'s `RemSIOp(blockIndex, loopSize)` |

**Each of this formula's four properties corresponds to one broken premise above:**

- **No reverse lookup**, so merged block axes (RCore's `z0Tz1TTB`) are naturally included — it is in `axis` and
  not in `vectorized_axis`, automatically contributing a term with its own stride
- **No assumption on nesting depth**; as many layers as there are, that many terms
- **No assumption of tile contiguity**; each axis multiplies its own stride
- Isomorphic to legacy `tiler.Offset(current_axis, axis, axis_strides)` — legacy's
  `current_axis` is exactly this set difference

**In 1D it is numerically equal to the existing formula, but the emitted op sequence differs.** Measured on 2026-09-21 with
`afir-to-ascendc-scheduled-transfer.mlir`, the current artifact is:

```mlir
%60 = arith.muli %54, %5     // blockIdx × zTb_size
%61 = arith.addi %60, %arg4  // + the induction variable
%62 = arith.muli %61, %3     // × zt_size        —— 3 ops
```

The existing implementation does **Horner factorization**: it exploits `stride(zTb) = zt_size` and
`stride(zTB) = zTb_size × zt_size = stride(zTb) × axis_size(zTb)`, merging the two terms into one hoisted multiplication.

The new formula cannot hoist like that — **being hoistable is precisely because stride nesting was assumed, and dropping that assumption is exactly this scheme's
goal** (reduce's GM strides are non-monotonic in vectorized order, see 4.2.6). So it emits:

```mlir
%s  = afir.symbolic_eval %5, %3 {expr = a*b}   // stride(zTB), loop-invariant, hoisted
%a  = arith.muli %54, %s
%b  = arith.muli %arg4, %3
%o  = arith.addi %a, %b                         //  3 ops in the loop body + 1 hoisted
```

One more multiplication in the loop body. **Therefore S2's acceptance cannot be byte-for-byte comparison**; the criteria are in 8.2.

**Step two: each effective axis's runtime range.**

```
extent_rt = materializeActualSize(builder, func, op, extent)
```

A tile axis's runtime range is its `ActualSize` (whole blocks take `axis_size`, tail blocks take
`tail_size`). This logic today has **two copies** — `LoopGenerate.cpp:541-543` / `:591-594`,
and the hand-written one at `TransferPlan.cpp:220-227`. This scheme extracts a common helper:

> **This paragraph was overturned by S2's implementation; the original is kept for comparison; see 8.2.1 deviation three for the conclusion.**
>
> ~~**Must be computed on the spot; no binding to look up.** `LoopGenerate` emits
> `AxisValueRole::ActualSize` only for **the axis it generates a loop for** (used as the loop bound); vectorized axes are inside the tile, producing no loop,
> so they have only `tail_size` and no `actual_size` (2.3's constraint table, measured).~~
>
> ~~Therefore `TransferPlan.cpp:220-227`'s tail-block select **is not redundant**; it is necessary.~~

**Correction**: `LoopGenerate`'s `generatePairedInnerActualSize` **does** emit
`ActualSize` for paired inners, and vectorized axes have this binding. The reason it was "unfindable" earlier is that it was deleted as dead code in
memory-allocate's one-shot whole-function greedy rewrite — there were no consumers then, and
`#afir.axis_binding` does not constitute a use. After plugging that DCE point, the tail-block select can be deleted entirely,
replaced by one binding lookup. The two are equal value-by-value: `loop_size = axis_size + (tail != 0)`, so
"index == loop_size − 1 and has a tail" and "index >= axis_size" are the same condition.
`materializeActualSize`'s duty is collecting this logic into one place supporting multiple items, not replacing it with table lookup:

```
extent_rt = select(is the last round ∧ tail != 0, tail_size, axis_size)
```

"Is the last round" needs that axis's outer index and loop_size, both having bindings.

**Step three: the DMA four parameters (the innermost ≤2 items) and outer loops (the rest).**

```
blockLen     = dims.back().extent_rt
blockCount   = dims[-2].extent_rt   if present, otherwise 1
globalStride = dims[-2].globalStride - blockLen   if present, otherwise 0
localStride  = dims[-2].localStride  - blockLen   if present, otherwise 0
```

When `dims.size() > 2`, each outer item emits one `scf.for` layer, each side accumulating
`Σ outer_i × stride_i`, see 4.2.6.

The gap's unit is element count, with 32B conversion done by `DataCopyPadExtend` itself, the same dimensions as legacy
`SetDmaParams`.

**Stride materialization goes through `materializeRuntimeSize`** (`SymbolicBuilder.cpp:106`),
not through the `SymbolBindingMap` parameter. It extracts free symbols itself and calls
`getOrCreateTilingParam` per symbol, with legality guaranteed by 4.2.5's closure. Side benefit: it inserts values at
`sizePrologueEnd(entry)`, and strides are loop-invariant, naturally hoisted to the function entry.

**4) Output**

```cpp
struct ScheduledTileIndices {
  Value globalOffset;
  Value blockCount;
  Value blockLen;
  Value globalStride;   // The GM-side inter-row gap
  Value localStride;    // The UB-side inter-row gap
};
```

**Naming by space rather than `src`/`dst` is a hard requirement.** See 4.2.3.

This is the 1D/2D interface before S4: the UB tile origin is 0. S4 has restored `localOffset` in the struct, carrying only the offset of extra row loops within the tile, see 8.4.1.

---

### 3.2.3 Functional Requirement 3: The Compute Side Explicitly Rejects 2D

**1) Introduction**

`UnaryElementwise` and `BinaryElementwise` are also consumers of `emitScheduledTransfer`,
using the returned length directly as the vector length. In 2D, one call does not cover the whole block.

**2) Input**

Same as 3.2.1.

**3) Processing**

```cpp
// 2D tile compute operators must be unrolled per row (when the outer stride ≠ the inner length, one count cannot cover),
// only the transfer side supports 2D this phase. Without blocking, only the first row would be computed.
if (plan->dims.size() != 1) {
  return failure();
}
```

**4) Output**

The capability query returns `UnsupportedShape`.

**This item must be in the same commit as 3.2.1** — releasing the plan structure alone would let 2D tiles flow into the compute side,
computing only the first row without diagnostics. This is the only position in this scheme where "the intermediate state is more dangerous than both ends".

**Known consequence**: reduce graphs fused with elementwise are rejected this phase
(`x = elewise_inplace(x)` in `notepad/reduce.md` is this form). This is the correct
failure form: reporting unsupported, not computing wrong values.

---

### 3.2.4 Functional Requirement 4: Explicit Choice of the Local Side

**1) Introduction**

"Which side is the local side" is today inferred as "take result_descs if there is a result, operand_descs otherwise".
That is the **transfer** rule; reductions do not apply.

**2) Input**

The caller-passed `TransferPlanSide`.

**3) Processing**

```cpp
enum class TransferPlanSide { Automatic, Operand };
FailureOr<TransferPlan> buildTransferPlan(Operation *op,
                                          TransferPlanSide side = TransferPlanSide::Automatic);
```

`Automatic` keeps the original rule, with zero behavior change on the transfer side. Reductions pass `Operand` explicitly: its input and
destination are **both on UB**, and the 2D shape the higher-level API sees is the **input** side's `[A, R]`;
the destination has stride 0 on the reduced axis, and building the plan per the result side would drop it by 3.2.1's zero-axis rule.

Probe measurement corroboration (RCommon case[0]): in the same graph the Load side has
`vect_strides = [8⌈s3/8⌉·s2·z1t, 8⌈s3/8⌉·z1t, 8⌈s3/8⌉, 1]` with all four items non-zero,
while the reduction node `b0_max`'s result side is `[s2, 1, 0, 0]` — `z1t` / `z3` **are** zero axes on the result side and
**are not** on the Load side. The two sides are not the same view, so "which side is local" must be stated by the caller.

**4) Output**

Not entering the IR. "Which side is local" depends on who asks, not being the tensor's inherent property; ownership is at the call site.

Incidentally promoting `findAxisValue` to a public interface: the reduction needs the same fetching method to get the reduced axis's
`axis_size`, without writing another copy.

---

### 3.2.5 Functional Requirement 5: Addressing Debt Cleanup

| Item | Location | Handling | Reason |
|---|---|---|---|
| `isQueueBuffer` | `TransferPlan.cpp:231`, `.h:48-58` | **Deleted** | Zero callers. And the header comment says "when the multi-tile local side is connected it is the first fetch point to come back" — **that expectation is wrong**: the multi-tile local side needs the stride table, not container discrimination. Keeping it would make the next person doing 2D branch by container again following it |
| `StorageView::indexingMaps` | `CanonicalBindings.cpp:147` | **Deleted** (S5) | Written but never read |
| `getValueMemorySpace` reading only the descriptor | `AscendCAttributes.cpp:44-50` | **Aligned** (S5): reading the type first and falling back to the descriptor | Two criteria sets versus the same repo's `resolveValueSpace` (`CanonicalBindings.cpp:108-113`) |
| No consistency check between maps and descriptors | `TransferPlan.cpp:31-43` | **Recorded as L4** (the conclusion after S5's investigation, see 8.5) | `isDirectProjection` accepts rank-2 permutations. But S5 clarified that `indexing_maps` is **derived** by the bridge from both sides' descriptors' `axis` tables, not an independent fact source — adding a verifier would replicate that derivation into two copies. The real fix is moving the derivation into the dialect for the bridge to call |

`.front()`'s silent truncation and "GM offset not multiplied by stride" **disappear with 3.2.1**, not listed separately.

> The `.front()` item deserves separate harm explanation: `materializeQueueMemberElementCount` loops per
> `getVectorizedAxis().size()` to compute buffer sizes, while addressing takes only the first. A 2D
> descriptor coming in means **allocation by N dims, addressing by 1 dim**, silently fetching wrong addresses. There is no
> size check anywhere in the repo.

## 3.3 Non-functional Requirements

### 3.3.1 Maintainability

- **One formula, one table swap**: the GM/UB difference is only whether `globalStride` or
  `localStride` is taken, with no two offset logics.
- **Deleting more than adding**: this scheme net-deletes four plan fields, a whole segment of `splitPairOtherId` reverse lookup,
  and one hand-written `ActualSize` recomputation, adding only `TransferDim`'s three fields and one emitter.
- **Naming by space throughout**: `globalOffset` / `globalStride` / `localStride`. The emission side
  is the only place knowing the direction.
- **A single failure form**: unsupported forms always return `failure()` at `buildTransferPlan`, mapped to `UnsupportedShape` by the
  capability query. No "silent degradation" paths are added.
- **No premature implementation**: no hooks reserved for transpose / concat / gather. Abstractions without consumers
  would solidify one guess.

### 3.3.2 Testability

`TransferPlan` is a **pure analysis function, read-only attributes, no target dependencies**, directly unit-testable.

**Today none of the nine UTs under `test/ut/dialect/` covers `TransferPlan`**; it is covered only indirectly by lit
— and it is exactly where this scheme changes the most. Therefore:

- **Adding `test/ut/dialect/TransferPlanTest.cpp`**, following `ReducePlanTest.cpp`'s form
- This is S1/S2's most important output: index sources and removal rules are pure symbolic judgments, fully coverable by UT, and their wrong behavior is silently transferring wrong addresses or silently dropping a dimension

See Chapter 7 for details.

### 3.3.3 Portability

- Capability judgment goes entirely through `TargetProfile`, with no soc literals or
  `NpuArch::` in the conversion layer (`编码红线.md` Graph-autofusion rule 2).
- 2D emission depends on `TargetFeature::DataCopyPadExtend`. That feature is available on
  **both** V2201 and V3510, with V2201's historical misjudgment fixed (see the preconditions).
- **Both targets are first-class; reduce is not a 950-exclusive capability.** 910B has one more special property:
  it is the **only** target that can run CPU E2E (`tikicpulib_ascend910B1`), so 2D transfers'
  **numeric** correctness can only be validated on 910B — the 950 path has only IR and text comparison, which cannot validate values.
- `DataCopyPadExtend` is same-named and same-signed on the mem-based (V2201) and reg-base (V3510) supply tables, but **is not the same implementation**. The API layer's two paths' bidirectional / multi-block / non-zero stride is covered by
  the 910B tikicpulib UT (see the preconditions §6); what this scheme adds is the MLIR lowering side emitting once per
  target.
- No new APIs depending on specific CANN versions: the `DataCopyPadExtend` wrapper is already in the repository,
  used by legacy all along.

### 3.3.4 Reliability

- **Integer safety**: `globalOffset`'s multiply-adds and the gap's subtraction happen in the `index` domain.
  The gap is theoretically non-negative (outer stride ≥ the actual length this time), but that depends on the scheduler's correctness,
  not provable at this layer — **no runtime assertions inserted**, consistent with the existing GM offset handling;
  tightening later should wholesale switch to `arith::*Extended` + `cf.assert`, the same style as
  `CanonicalResources.cpp`, not added at a single point here.
- **Resource lifecycles**: no new resource requests/releases, not touching queue and TBuf lifecycles.
- **Determinism**: the reduction's traversal order follows `vectorized_axis`'s array order (inner → outer sweep,
  then flipped back to outer → inner), and the offset's summation order follows `axis`'s array order. Both are fixed arrays in attributes,
  with the same input producing the same plan.

### 3.3.5 Feature Cross-Impacts

Having read `docs/guidelines/cross_feature_check.md`, per-item conclusions:

| Scenario | Applicability | Analysis |
|---|---|---|
| SuperKernel Python API | Not applicable | Changes are all in `autofuse/mlir/`, not touching `super_kernel/` |
| SuperKernel C++/AOT API | Not applicable | External symbols, structs, and shared libraries unchanged |
| Autofuse graph optimization | Not applicable | ASCIR graph structure and fusion passes unchanged; this scheme only reads attributes the scheduler wrote |
| **Autofuse Codegen/Backend** | **Applicable** | The core change area. `TransferPlan` and three implementations. 1D artifacts require byte-for-byte equality (see 8.1), with 2D being a new form |
| **AscendC API / Runtime interaction** | **Applicable** | Emits `DataCopyPadExtend` (landing on `AscendC::DataCopyPad`). No new `rt*` / `aclrt*`. Parameter dimensions aligned with legacy `SetDmaParams`; direction mapping in 4.2.3 |
| Python/C++ mixed binding | Not applicable | `autofuse/compiler/py_module/` untouched |
| Build and packaging | Not applicable | The 910B judgment fix does not change `AddCpuCase.cmake`; CPU E2E keeps the extension-header inlining mechanism, with no build changes |
| **Testing and coverage** | **Applicable** | Adds `TransferPlanTest.cpp`, 2D Store lit and outer-loop lit tests (**one RUN line per target**), 910B CPU E2E numeric validation, and mutation validation. See Chapter 7 for details |
| Performance and logging | **Partially applicable** | See 3.4. No logs added |
| Compatibility | **Applicable** | `TransferPlan.h` is an internal header with no external ABI; but the struct field renames affect all call sites, see Chapter 6 |

## 3.4 Performance

### 3.4.1 Compilation Duration

`buildTransferPlan` is called twice per transfer/compute operator, with each call after the change doing:

- Looping per `vectorized_axis` length (measured 1-4), each item doing one linear lookup on `descriptor.axis` for stride / repeat
- Two `StaticCheckEq`s (three-valued symbolic judgment) per item for zero axes and continuity
- One symbolic closure judgment: both stride tables' free symbols vs `size_var`, both small sets of a dozen or so elements

**Net reduction, not net increase.** What is replaced is "traversing the whole `asc_graph.axes` table to find the `splitPairOtherId`
partner" — a linear scan over the **whole axis table**, while the new implementation looks up by id only on `descriptor.axis` (shorter). The `asc_graph.axes`
traversal is deleted entirely.

### 3.4.2 Execution Performance

- **1D**: artifacts require byte-for-byte equality, with no execution performance change.
- **2D**: a new form, previously inexpressible. Compared with legacy, it emits the same
  `DataCopyPadExtend` call with the same parameter dimensions, expecting equal performance.
- **> 2 items**: each extra item adds one `scf.for` layer, the same shape as legacy `CreateOuterFor`.
  Compared with legacy, it lacks the runtime `need_swap` either-or (L7), being slower on shapes where "the third-to-last root is far larger than the
  second-to-last"; measured later.
- The new `arith` operations are all in address computation, negligible relative to one DMA; omitting multiplication when stride is 1
  eliminates all new arithmetic on the 1D path.

### 3.4.3 Memory and Artifact Size

`TransferPlan` changes from 4 `int64_t`s to two dynamic sequences: the tile-outer `outerAxes` and the tile-inner
effective view's `dims`. Both use `SmallVector<..., 0>`, not solidifying the current test corpus's axis count into inline capacity; item counts are decided by scheduler artifacts, with no length cap. The plan's lifecycle is one analysis call.

Generated kernel source size: 1D unchanged; 2D adds a few address computations per transfer; > 2 roots adds one
`scf.for` layer per extra root. **Not emitting legacy's `need_swap` dual versions** (1.2) makes
> the 2-root path's source size halved relative to legacy.

## 3.5 API Design

### 3.5.1 Added/Modified API Description

All in `dialect/AFIR/Analysis/TransferPlan.h`, an **internal header with no external ABI**.

| Interface | Change | Description |
|---|---|---|
| `enum class TransferPlanKind` | `ScheduledContiguous` → `Scheduled` | "Contiguous" is a 1D property and a wrong name in 2D |
| `struct TransferDim` | **Added** | `{extent, globalStride, localStride}`, three `ExprAttr`s. **No axis id** — after merging an entry corresponds to no single scheduling axis (see 4.1) |
| `struct TransferPlan` | Four scalar axes → `SmallVector<TransferOuterAxis, 0> outerAxes` + `SmallVector<TransferDim, 0> dims` | **All four fields deleted**: `vectorizedAxis` / `loopAxis` / `blockOuterAxis` / `tileOuterAxis` have no readers under the new offset formula. Both sequences have no inline capacity or length cap |
| `struct ScheduledTileIndices` | `{globalOffset, count}` → `{globalOffset, localOffset, blockCount, blockLen, globalStride, localStride}` | `count` renamed `blockLen`; `localOffset` was added by S4, carrying the UB-side in-row offset of outer loops (see 4.1 and 8.4.1) |
| `materializeScheduledTileIndices` | → `emitScheduledTransfer(op, builder, plan, emitBody)` | From "returning values" to "an emitter": > 2 roots build nested `scf.for` and call `emitBody` at the innermost layer (see 3.1) |
| ~~`materializeActualSize`~~ | **Not implemented** (an S4 deviation, see 8.4.1) | The draft wanted "querying the actual size per axis", but after merging an entry corresponds to no single axis, making that signature unwritable. What is actually used is S3's existing per-symbol substitution (`collectExtentBindings`), which works for merged items too |
| `enum class TransferPlanSide` | **Added** | `{Automatic, Operand}` |
| `buildTransferPlan` | Adds the default parameter `side = Automatic` | Existing call sites unchanged |
| `findAxisValue` | Promoted from the anonymous namespace to public | For the reduction and `materializeActualSize` to reuse |
| `isQueueBuffer` | **Deleted** | Zero callers, see 3.2.5 |

**`emitScheduledTransfer`'s signature change is this scheme's only structural change**; all three consumers must
change call forms. `TransferDim` is actually smaller than the `TransferTileAxis` draft it replaces: the latter's
`tileOuterAxis` / `blockOuterAxis` / `blockInnerAxis` three fields served only per-axis offset computation, which offsets no longer use.

### 3.5.2 API Checklist

| Check item | Sub-item | Involved | Description |
|---|---|---|---|
| API description | Whether API review is needed | No | An internal analysis header, not external |
| API description | Whether supplementary documentation is needed | Yes | This document + header comments |
| API compatibility | Whether behavior is compatible | Yes | 1D behavior requires byte-for-byte equivalence, guarded by 8.1 |
| API compatibility | Whether ABI/API is compatible | No | Non-exported interfaces, compiled with the library |
| API constraints | Whether violations are reported clearly | Yes | Always `failure()` → `UnsupportedShape`, no silent degradation |
| API testing | Whether independent API cases are needed | Yes | Adds `TransferPlanTest.cpp` |

# 4 Software Design

## 4.1 Key Data Structures

```cpp
enum class TransferPlanKind { Identity, Scheduled };

// One item of the effective view. **No axis id**: after continuity merging an entry's extent is the product of several axes,
// corresponding to no single scheduling axis, with no id to fill. Isomorphic to legacy `DataCopyParams`
// (three parallel `SizeExpr` arrays in `api_call_utils.h:20`).
//
// When both strides are equal this item is contiguous with the inner side (already merged by rule 3); when unequal it relies on DMA's
// blockCount / stride, or outer `scf.for`s to cross the gaps.
struct TransferDim {
  ExprAttr extent;
  ExprAttr globalStride;
  ExprAttr localStride;
};

struct TransferPlan {
  TransferPlanKind kind = TransferPlanKind::Identity;
  // outer -> inner, length >= 1 with no cap. The innermost 1-2 items enter DataCopyPadExtend, and each remaining
  // item gets one scf.for layer (4.2.6). The current corpus's axis count is not solidified into inline capacity.
  SmallVector<TransferDim, 0> dims;
};

// `DataCopyPadExtend`'s four parameters plus both offsets. In 1D transfers blockCount is 1 and the two
// strides are 0, walking the same emission path as 2D.
//
// **The two offsets have different origins; do not read them as symmetric.** `globalOffset` is the tile's origin in GM,
// i.e. the sum over `axis \ vectorized_axis`; the local side's corresponding quantity is always 0 (queues rotate slots themselves and
// TBuf holds one tile per `b{id}_size`, with the tile's origin being the buffer base). `localOffset` holds another thing: with > 2 items the outer `scf.for`s walk the tile's
// **internal** rows, and those layers' `Σ induction variable × this item's stride` exists on both sides — the GM side's is added into `globalOffset`, and the UB side's
// is `localOffset`. With ≤ 2 items it is the constant 0.
//
// (An S4 implementation deviation: the draft said "the inner offset is a local quantity in the loop body, not entering this struct".
//   Actually it must enter — the emitter needs the UB-side copy to build `LocalTensorSubIndexOp`, and the callback receives only this
//   one struct. See 8.4.1.)
struct ScheduledTileIndices {
  Value globalOffset;
  Value localOffset;
  Value blockCount;
  Value blockLen;
  Value globalStride;
  Value localStride;
};

enum class TransferPlanSide { Automatic, Operand };
```


**Ownership**: all value types, with lifecycles within a single analysis call. `ExprAttr` is MLIR's
uniqued attribute, held by the context.

## 4.2 Key Technologies/Algorithms

### 4.2.1 The Unified Offset Formula: Set-Difference Sum

```
offset(space) = Σ_{a ∈ the axis table \ vectorized_axis}  axis_variable(a) × stride[space](a)
```

**The summation set is a set difference, not a paired reverse lookup.** `axis` is the complete axis table (the GM view),
`vectorized_axis` is the in-tile axes (the UB view), and the difference is "how many loop layers remain outside the tile".

The current code uses `splitPairOtherId == X` one-to-one reverse lookup of outer axes
(`TransferPlan.cpp:123-130`), which breaks on `Merged` axes — and RCore's block axis is exactly
merged. The set difference has no such problem: merged axes are in `axis` and not in `vectorized_axis`,
automatically contributing a term.

One formula; swapping the stride table swaps the space. The GM side takes `strides`; the UB side takes
`vectorized_strides`, and since the tile origin is always at the buffer base, the UB side's sum is always 0
(see 4.5's alternative one).

Isomorphic to legacy `tiler.Offset(current_axis, axis, axis_strides)` — legacy's
`current_axis` is exactly this set difference.

**Boundaries**:
- Multiplication omitted when `stride == 1` (eliminating all new arithmetic on the 1D path)
- Symbolic `stride` goes through `materializeRuntimeSize` (guaranteed solvable by 4.2.5)

**Complexity**: O(|axis|); a kernel's axis count is single-digit to a dozen.

**1D equivalence** is hand-computed in 3.2.2: term-by-term identical, even the multiplication count.

### 4.2.2 The Effective View: Four Reduction Rules

By the time `vectorized_axis` reaches `TransferPlan`, the scheduler has normalized it once, but **normalization does not reach
two roots**. This section uses measured data to determine what this phase must additionally do on top of it.

#### What the Scheduler Already Does

`optimize.cpp:959-964`, **before** task generation:

```cpp
// Merge axes after the cube split
if (!ScheduleUtils::HasComputeType(optimize_graph, af::ComputeType::kComputeCube)) {
  // Here concat has already broken the constraint of one axis set
  GE_ASSERT_SUCCESS(RemoveAllZeroStrideLoopAxis(optimize_graph), ...);
  GE_ASSERT_SUCCESS(MergeContinuousAxis(optimize_graph), ...);
}
```

There is one more re-merge **after** scheduling, `CanDoReMergeAxis` (`optimize.cpp:365-371`), excluding three graph categories:

```cpp
// Graphs containing Gather or Cube nodes cannot re-merge axes
// RCore graphs containing Reduce depend on fixed 2D scheduling axes and cannot re-merge axes
const bool is_rcore_reduce = (reduce_type == ReduceTemplateType::kRCore) && cache.HasReduce();
return !is_rcore_reduce && !cache.HasGather() && !cache.HasCube();
```

The comment's sentence "**RCore graphs containing Reduce depend on fixed 2D scheduling axes**" was once taken by this document as a signal
that "the scheduler normalizes reduce into 2D". **Measurement proves that reading is wrong** — it says RCore+Reduce graphs
**cannot re-merge axes**, not that they are already 2D.

#### Measurement: Real ARAR's Four Tiling Cases

On 2026-09-21, `optimize_ut` + `Construct_Reduce_ARAR` (`test_reduce.cpp:129`,
four axes z0..z3, reducing z1 and z3). RCommon (the default) produces 4 parallel tiling cases:

| case | `vectorized_axis` | Root count |
|---|---|---|
| [0] | `[z0t(TileInner) z2(Original) z1t(TileInner) z3(Original)]` | **4** |
| [1] | `[z0t, z2, z3t]` (containing `z1z3T(Merged)`) | **3** |
| [2] | `[z2t, z1t, z3]` (containing `z0z2TB(BlockOuter)`) | **3** |
| [3] | `[z2t, z3t]` (both merges happened) | **2** |

RCore (`AutoSchedule(graph, impl_graphs, true)`) is likewise 4 / 3 / 3 / 2, but the block axes are
`z0Tz1TTB(BlockOuter)` + `z1Ttb(BlockInner)` — **A's TileOuter and R's TileOuter
merged into one root first and then block-split**, not two independent block axes.

case[0]'s Load descriptor in full:

```
axis      = [z0TB(BlockOuter) z0Tb(BlockInner) z0t(TileInner) z1T(TileOuter) z1t(TileInner) z2 z3]
strides   = [s1*s2*s3*z0Tb*z0t   s1*s2*s3*z0t   s1*s2*s3   s2*s3*z1t   s2*s3   s3   1]
vectorized_axis    = [z0t  z2  z1t  z3]                                  << 4 roots
vectorized_strides = [8⌈s3/8⌉*s2*z1t  8⌈s3/8⌉*z1t  8⌈s3/8⌉  1]
```

**Continuity merging cannot save case[0].** Scanning inside-out: after `z3` (gm=1, ub=1) comes `z1t`,
with the accumulated GM stride being `s3` but the actual being `s2*s3` (unequal), and the accumulated UB being `s3` but the actual being
`8⌈s3/8⌉` (symbolically undecidable). **It breaks at the first step**, keeping all four roots.

#### Therefore What This Phase Does

The scheduler's two passes operate on **one axis set for the whole graph** (`optimize.cpp:960`'s comment: "here concat has already
broken the constraint of one axis set") — deletion or merging applies only if it holds for **every** tensor in the graph. Accordingly, split apart:

| Rule | Covered by the scheduler? | This phase | Legacy origin |
|---|---|---|---|
| **Zero-axis removal** (both strides 0) | Done, but one axis set for the whole graph, **unable to delete single-tensor zero axes** | **Do** | `ShouldIgnoreDataCopyZeroAxis` |
| **extent == 1 removal** | Unconfirmed | **Do** (cheap) | `CalculateDmaParams` |
| **Continuity merging** | Done, but **normalization does not reach two roots** (table above) | **Do** | `IsDataCopyAxisContinuous` |
| **Not merging across TileInner boundaries** | — | **Do** (with merging) | `CalculateDmaParams` |

**All four are done.** The previous version wrote "remove, do not merge", based on `load_sum_store 16x32`'s
`vectorized_axis` having only two roots — that example **has only two original axes and can never exceed 2**, a degenerate
sample. The ARAR probe overturned it.

**Why the scheduler cannot delete zero axes**: the reduction's destination has stride 0 on the reduced axis while
the input does not (3.2.4's measured data). This is a **single-tensor** fact, invisible to graph-wide
`RemoveAllZeroStrideLoopAxis`. This is also the same reason `TransferPlanSide::Operand` exists.

Zero-axis removal copies legacy's condition (`common_utils.cpp:236-241`) and **must not be written as unconditional skipping**:

```cpp
has_non_zero_axis || axis_pos == 0 ||
StaticCheckEq(ub_strides[axis_pos - 1], One)  == kTrue ||
StaticCheckEq(ub_strides[axis_pos - 1], Zero) == kTrue
```

The comment states the intent: "if the current axis's gm and ub strides are both 0, **keep the current axis if the previous axis's stride
is not 1**".

Continuity merging is likewise copied (`common_utils.cpp:243-248`), noting it is **three-valued** logic:

```cpp
StaticCheckEq(cur_gm_stride, gm_stride) == kTrue &&
StaticCheckEq(cur_ub_stride, ub_stride) == kTrue
```

**Do not merge when undecidable.** That is the safe direction — merging wrongly would combine two non-contiguous axes into one, i.e.
silently transferring wrong addresses; not merging only costs one more outer loop layer.

#### Still > 2 Roots After Reduction

**Do not report unsupported; wrap outer loops**, see 4.2.6. This is the direct consequence of 1.1.2's "all four tiling cases must be
lowerable": only case[3] of the four candidates is 2 roots.

### 4.2.3 Why DMA Parameters Must Be Named by Space

This is not a style question; there are three layers of reasons:

1. **The plan cannot get the direction.** `emitScheduledTransfer` is one function shared by Load and Store.
   Naming fields `src` / `dst` would force this function to guess what it cannot know.
2. **Getting the direction wrong means the dimensions are wrong too.** `DataCopyPadExtend`'s two overloads have **different unit conversions**
   (`autofuse/ascendc/api/datacopy.h`): the `LocalTensor ← GlobalTensor` overload treats
   `src_stride` in bytes and `dst_stride` in 32B blocks; the `GlobalTensor ← LocalTensor`
   overload is exactly the opposite. Choosing the wrong side is not just a position error but a dimension error.
3. **The existing fields already do this.** `globalOffset` never had this problem, precisely because it is named by
   space with direction mapping on the emission side.

Legacy's `SetDmaParams` (`codegen/api_call/utils/api_call_utils.cpp`) does exactly this mapping with
`copy_in`: `src = copy_in ? gm : ub`, `dst = copy_in ? ub : gm`.

### 4.2.4 The Gap's Definition

```
gap = outer stride − the actual length transferred this time
```

The unit is **element count**, with 32B block conversion done by `DataCopyPadExtend` itself. The same quantities as legacy
`SetDmaParams` passes.

### 4.2.5 Symbolic Closure: Why Strides Can Be Materialized Directly

The new offset formula needs to **materialize strides**, while the existing implementation never reads `strides`, so this path has never executed. The risk is concrete: `materializeSymbolicExpr` looks up `bindings` for each free symbol, and **failure on lookup**
(`SymbolicBuilder.cpp:52-55`), while `bindings` come only from
`asc_graph.size_var` (`AscendCKernelABI.cpp:196-201`).

#### Measured Conclusion

The same ARAR probe: all eight graphs' (RCommon ×4, RCore ×4)
`strides` and `vectorized_strides` free symbols **fall within `size_var`**:

```
===== RCommon case[0] =====
  size_var        (7): s0 s1 s2 s3 z0Tb_size z0t_size z1t_size
  gm strides syms (6): s1 s2 s3 z0Tb_size z0t_size z1t_size
  ub strides syms (3): s2 s3 z1t_size
  MISSING from size_var [gm strides]: <none>
  MISSING from size_var [ub strides]: <none>
```

All eight graphs are `<none>`. A stronger fact was also obtained: **`size_var` equals term-by-term the union of all
`axis.size`s' free symbols**, with all eight graphs having 7.

#### Why It Necessarily Holds

`ascendc_ir.cc:411-418`, each split creates only **one** symbol:

```cpp
inner_size = CreateSizeVar(actual_inner_axis_name + "_size");   // only inner creates symbols
outer_size = sym::Ceiling(single_axis.size / inner_size);       // outer is a derived expression
```

Strides are products of axis sizes, so their symbol sets are naturally
⊆ {original dims} ∪ {each split's inner}, and these two groups are exactly `size_var`
(`optimize.cpp:1118-1121` calls `ClearAllSizeVar` first and then adds atomic symbols, with inner supplemented back during splits). Not a coincidence but structural.

And TilingData's field table is generated exactly from `size_var` (`AscendCKernelABI.cpp:146-150`),
closing the loop of three:

```
axis.size's symbols  ==  size_var  ==  the TilingData field table  ⊇  strides' symbols
```

#### Two Consequences

1. **`TilingParams.cpp` needs no change.** It today walks only `size_var` and
   `buffer_desc.size_bytes_expr`, not `TensorDescAttr` — with closure holding there is no need to extend.
   Likewise no new `size_var` and no TilingData schema extension are needed.
2. **Stride materialization goes through `materializeRuntimeSize`, without changing the function signature.** It unconditionally
   calls `getOrCreateTilingParam`; the earlier fear of using it was creating fields absent from the schema; with closure holding it is safe, so `SymbolBindingMap` need not be threaded from the ABI layer through all rewrite patterns.

#### A Gate Must Still Be Added

Closure is a property of **the current scheduler**, not an IR-layer invariant. If strides introduce a symbol outside `size_var` someday, `materializeRuntimeSize` would create a field absent from TilingData, with the failure point
falling into lowering and diagnostics far from the scene.

So `buildTransferPlan` (the pure-attribute stage) checks the set inclusion once, failing directly with
`failure()` → `UnsupportedShape` otherwise. The cost is one set judgment; the benefit is pulling the failure point back to a diagnosable
position.

### 4.2.6 More Than Two Roots: Outer Loops, and Axis Order Inconsistency

#### Axis order inconsistency is the norm

case[0]'s UB axis order is `[z0t, z2, z1t, z3]` = **A A R R**, while their GM layout is
**A R A R**. The GM strides fetched in vectorized order are
`[s1*s2*s3, s3, s2*s3, 1]` — **non-monotonically decreasing**.

Nothing in the existing implementation expresses "order": `isDirectProjection`
(`TransferPlan.cpp:31-43`) checks only that the results are mutually distinct dims; it **allows permutations**,
but no downstream code reads that permutation.

#### legacy's Answer: No Reordering, Walk with Loops

Legacy has no special handling for this. Merging scans in `vectorized_axis` order, with GM strides fetched by
`std::find` on the `axis` table; when orders are inconsistent the continuity criterion naturally fails and merging does not trigger
— then **outer loops carry it**: each outer axis contributes `outer_for_i × its own stride`, correct for any axis order.

```cpp
// api_call_utils.cpp:102-114 CreateOuterFor + CalcInnerOffset
for (int outer_for_0 = 0; outer_for_0 < ActualSize(r0); outer_for_0++) {
  for (int outer_for_1 = 0; outer_for_1 < ActualSize(r1); outer_for_1++) {
    DataCopyPadExtend(ub[Σ outer_for_i × ub_stride_i],
                      gm[gm_offset + Σ outer_for_i × gm_stride_i],
                      blockCount, blockLen, srcStride, dstStride);
  }
}
```

**The DMA handles only the innermost two; everything else is explicit `for`.** This scheme follows it, expressed with `scf.for`.

#### The Correspondence with This Scheme

| ARAR case | Effective axis count | Emission form |
|---|---|---|
| [3] | 2 | One `DataCopyPadExtend` |
| [1] [2] | 3 | One `scf.for` layer + one DMA |
| [0] | 4 | Two `scf.for` layers + one DMA |

**Not implementing legacy's `need_swap` either-or.** `CreateDmaCall` emits **two** DMAs for > 2 roots, wrapped in the runtime `if (ActualSize(second-to-last) < ActualSize(third-to-last))`, choosing between "many short segments"
and "few long segments". That is a pure performance choice not affecting correctness; this phase emits only the `need_swap = false`
version, halving source size. Recorded as L7.

## 4.3 Flow Design

### Main Flow

See 3.1.

### Exception Flow

All converge to `failure()`, mapped into diagnostics by capability queries:

| Situation | Stage | Result |
|---|---|---|
| The two stride tables' lengths unequal | `buildTransferPlan` | `failure()` |
| An axis's GM stride / repeat not found | Same | `failure()` (contract broken) |
| A stride's free symbols not in `size_var` | Same | `failure()` → `MissingInformation` (see 4.2.5) |
| Zero effective axes after reduction | Same | `failure()` → `MissingInformation` |
| A compute operator with > 1 root | `materializeOperandTiles` | `failure()` → `UnsupportedShape` |
| Axis bindings unobtainable at runtime | `emitScheduledTransfer` | `failure()` → match failure |
| Symbolic stride materialization failure | Same | `failure()` |

**> 2 roots after reduction is no longer an exception**, going through 4.2.6's outer loops.

After S4 **there is no shape ceiling left on the addressing side**, so `TransferPlanFailure::UnsupportedShape`
has no production point in `buildTransferPlan`: the first two rows of the table above are recorded per the measured rule as
`MissingInformation` (the draft originally wrote `UnsupportedShape`, inconsistent with the implementation; corrected here to match the implementation). The remaining ceilings are all on the compute side — `isLoweringSupportedForCompute`'s elementwise multi-dim restriction and
`ReducePlan`'s rejection of non-contiguous A/R segments and RA. They report `CapabilityReason::UnsupportedShape` directly,
without going through this enum. The enum value is kept, with reasons in
`TransferPlan.h`'s comments.

**No rollback need**: `buildTransferPlan` builds no IR; `emitScheduledTransfer`
builds IR under `ConversionPatternRewriter`, with failures rolled back by the rewriter itself.

## 4.4 Changes to Submodules

| Directory / file | Change points |
|---|---|
| `dialect/AFIR/Analysis/TransferPlan.h` | See 3.5.1's interface table |
| `dialect/AFIR/Analysis/TransferPlan.cpp` | `getLocalDescriptor` supports `side`; `buildScheduledPlan` changed to effective view reduction (four rules + the symbolic closure gate); **deleting** the whole `splitPairOtherId` reverse lookup segment; adding `collectOuterAxisIndices` / `materializeActualSize` / `emitOuterLoops`; `materializeScheduledTileIndices` → `emitScheduledTransfer`; deleting `isQueueBuffer` |
| `conversion/AFIRToAscendC/Implementations/DataMovement.cpp` | Changed to pass an emission callback to `emitScheduledTransfer`; consuming new fields; **adding direction mapping** (`src = load ? global : local`); `ScheduledContiguous` → `Scheduled` |
| `conversion/AFIRToAscendC/Implementations/UnaryElementwise.cpp` | Rejecting `dims.size() != 1`; `count` → `blockLen`; enum rename |
| `conversion/AFIRToAscendC/Implementations/BinaryElementwise.cpp` | Same as above |
| `dialect/AFIR/Transforms/LoopGenerate.cpp` | `ActualSize` computation (`:541-543`, `:591-594`) extracted into a shared helper, the same implementation as `materializeActualSize` |
| `dialect/AFIR/Analysis/CanonicalBindings.cpp` | Deleting `StorageView::indexingMaps` |
| `conversion/AFIRToAscendC/AscendCAttributes.cpp` | `getValueMemorySpace` changed to reading the type first |
| `test/ut/dialect/TransferPlanTest.cpp` | **Added** |
| `test/ut/dialect/CMakeLists.txt` | Registering the new UT |
| `test/lit/conversion/afir-to-ascendc-two-dim-store.mlir` | **Added** |

## 4.5 Alternatives

### Alternative One: Keeping the Offset Field on the UB Side Too

**Not adopted.** `8fcd2ebe` already argued for and deleted the local-side offset: queues are positioned by DeQue and TBuf is rewritten whole per round. 2D does not change this — a 2D tile is still **one** tile, with its UB origin still the buffer base, and row pitch expressed by `localStride`.

Keeping it has a real cost: in that earlier implementation, the TBuf branch computed a position that was **never allocated** — exactly the out-of-bounds `8fcd2ebe` fixed.

### Alternative Two: Introducing an Independent `AddressView{axes, strides, unit}` Abstraction

**Not adopted.** Two view tables per space were once considered. But DMA parameters (gap = outer stride − actual
length) need to **simultaneously** read both sides anyway, so `TransferDim` interleaving both sides' strides per item better fits
usage. The extra abstraction layer has no second consumer.

### Alternative Three: Making `indexing_maps` the Semantic Source of Addressing

**Not adopted.** Three reasons:
1. `AFIRIndexingMapInterface` is the op's public contract and cannot be deleted
2. The `isIdentity()` gate has no replacement
3. `Data.td` documents the "shapes may differ" semantics

And the real authority is a third party — `asc_graph`'s axis split tree. This scheme's approach is **making the descriptor's two stride tables the addressing fact source**, with `indexing_maps` returning to the role of the "is it a direct projection" gate, and 3.2.5's verifier guaranteeing the two do not conflict.

### Alternative Four: Doing No Continuity Merging in Codegen, Reporting Unsupported for > 2 Roots

**Not adopted — this scheme has gone back and forth on this item twice; the process is worth archiving.**

1. Initially **adopted merging**, based on "RCommon's tile being `[a0t, r0t, a1, r1]` four roots". That basis was wrong: it read `notepad/reduce.md`'s notation of the **original tensor dims**, not the post-scheduling
   axis table.
2. So it was changed to **not merging**, based on `load_sum_store 16x32` measuring `vectorized_axis` as only
   two roots. That basis was also wrong: that example **has only two original axes**, never exceeding 2 — a degenerate
   sample that cannot be generalized.
3. The 2026-09-21 ARAR probe gave real data: the four tiling cases are **4 / 3 / 3 / 2** roots
   (4.2.2). **Merging must be done**, and after merging case[0] still has 4 roots — outer loops must also be done.

**Lesson**: both errors extrapolated from single samples. The third time used "run the real scheduling once and print all four
cases", which is the evidence strength that can support design.

As for the former alternative of "reporting `UnsupportedShape` for > 2 roots": it directly conflicts with 1.1.2's "all four tiling cases
must be lowerable" — only one of the four candidates is 2 roots. It additionally depends on an **unverified** assumption: that the plan selector falls back to other candidates when one candidate's lowering fails, rather than failing entirely. Either reason alone suffices to reject it.

## 4.6 Generality Boundary: Can Other Transfer-Like Ops Reuse It

Review will inevitably ask: does the `TransferDim` expression still hold for transpose / concat / gather?

**Conclusion: it is the generic scheme for "scheduler-driven, single-tensor, DMA-like" transfers, not the generic scheme for all transfer-like ops. But none of the three extension directions is blocked.**

Four layers, with different generality.

### 4.6.1 Layer 1: The Offset Formula — Truly Generic

```
offset = Σ_{a ∈ the axis table ∩ the current loop axes}  axis_variable(a) × stride(a)
```

Legacy's `tiler.Offset(current_axis, axis, axis_strides)`
(`codegen/codegen_kernel.h:263`) is exactly this function, and **gather itself calls it**:

```cpp
// autofuse/codegen/api_call/gather/gather_api_call_base.cpp:86
ss << "(" << tpipe.tiler.Offset(gather_outer_axis_id, gather_outer_axis_id,
                                gather_outer_axis_strides) << ")";
```

This layer is the common foundation of all legacy addressing; moving it into MLIR is effective for all transfer-like ops.

### 4.6.2 Layer 2: Axis Expression — Partially Generic

| op | Sufficient? | Basis |
|---|---|---|
| **transpose** | **Yes** | The permutation manifests as "the item order sorted by `globalStride` ≠ the order sorted by `localStride`". An item carrying both strides encodes the permutation exactly. reduce's A A R R vs A R A R (4.2.6) is one instance of this form |
| **concat** | **No** | `TransferPlan` builds from **one** local descriptor. concat has N sources each with its own stride table and buffer offsets (`concat_api_call.cpp:221-291`'s `src_buffer_offsets` / `src_loop_strides` filled per `input_index`) |
| **gather** | **No** | See 4.6.3 |

### 4.6.3 Layer 3: Where Indices Come From — The Real Watershed

This scheme assumes indices come from **loop structure** (4.2.1's set difference + `AxisBinding`). Gather breaks exactly this:

- One offset term is `indices[...]`'s **runtime data value**
  (`CalGatherParamOffset(param_axis, indices_value, ...)`)
- It **emits its own loops** and must divide the linear offset **back into per-axis values** by mod
  (`gather_api_call_base.cpp:45`: `axis = outer_axis_offset / stride`) — the **inverse operation** of the Σ formula

So gather is not "one more index source"; it is another addressing category.

### 4.6.4 Layer 4: Emission — Not Generic, Nor Should It Be

- Transfers → `DataCopyPadExtend`
- transpose → legacy dispatches by permutation pattern to five-plus different APIs
  (`transpose_api_call.cpp`'s `IsTranposeType10` / `102` / `021` / `210` / `0213`),
  **not DMA at all**
- concat → packed into one tiling struct passed to the API

transpose is the most subtle: **expression suffices, emission does not**. `TransferDim[]` can describe a
transpose, but the emission side must classify "which permutation this is" on top of it, and that belongs to transpose's own analysis, not to `TransferPlan`.

### 4.6.5 Three Extension Directions, None Blocked

| Requirement | Extension method | Does it require changing this scheme's decided structures? |
|---|---|---|
| Multi-source (concat) | `TransferPlanSide` is already the opening for "which descriptor to take"; generalize it to operand index | No. All three call sites have defaults |
| Data-dependent indices (gather) | Add `extraAxisValues: ArrayRef<pair<axisId, Value>>` to `emitScheduledTransfer`, letting callers override an axis's index | No. A purely additive parameter |
| Permutation classification (transpose) | An independent analysis reading the same `TransferPlan` | No |

### 4.6.6 A Former Coupling, Automatically Gone with the Structural Change

This scheme's `TransferTileAxis` draft had `tileOuterAxis` / `blockOuterAxis` /
`blockInnerAxis` three fields. They are **not the axes' inherent properties but the recipe of "how indices are computed"**,
completely meaningless for gather-like ops whose indices come from data. The conclusion then was "do not split this phase, but write down the split point".

After changing to `TransferDim`, this **resolved automatically**:

```
TransferDim{extent, globalStride, localStride}   ← purely "how much to transfer, how far apart on both sides"
Where indices come from                            ← looked up on the spot in emitScheduledTransfer, not entering the plan
```

The two things are naturally separated, needing no extra decoupling action. The next person doing gather walks 4.6.5's
`extraAxisValues`, with no "recipe fields" to be wrongly extended. The original L5 item is thereby closed.

## 4.7 Error Handling

### System Errors

No memory allocation, files, or runtime calls involved. The only "system" resource is MLIR's
`OpBuilder` building ops, with failures handled by MLIR itself.

### API Errors

MLIR internal interfaces returning no error codes. Errors are expressed as:

- `FailureOr<T>`'s `failure()`
- The capability query's `CapabilitySupport::unsupported(CapabilityReason::UnsupportedShape)`
- The rewrite stage's `rewriter.notifyMatchFailure(op, "...")`

**Unified criterion**: any check whose "miss means silently wrong values" returns `FailureOr` rather than a
`bool` with a default — callers either get an answer or get a failure.

# 5 Security Check

Having read `docs/guidelines/编码红线.md`. Item by item:

| Red line | Conclusion |
|---|---|
| 1 Hard-coded sensitive information | Not involved |
| 2 External inputs validated before indexing/length/offset use | **Involved and handled**. `vectorized_axis` / `strides` come from the scheduler and are external inputs: the two tables' lengths must be equal (otherwise `failure()`), axes must be findable in the `axis` table (otherwise `failure()`), at least one item after reduction (otherwise `failure()`), and **strides' free symbols must be ⊆ `size_var`** (otherwise `failure()`, see 4.2.5). **No more unchecked fetches like `.front()`** |
| 3 Integer overflow/reversal/division by 0 | **Involved**. The offset's multiply-adds are in the `index` domain, handled the same as existing GM offsets (raw arithmetic). This scheme **adds no single-point assertions**, reasons in 3.3.4; the gap's subtraction is theoretically non-negative, depending on scheduler correctness, not proven at this layer. No division. **The effective view's four reduction rules (4.2.2) all operate in the compile-time symbolic domain using three-valued `StaticCheckEq`; undecidable means no removal/no merging, producing no runtime arithmetic** |
| 4 Resource release covering exception branches | Not involved; no resource requests |
| 5 Checking size before memory allocation | Not involved. This scheme changes no allocation path |
| 6 Unspecified evaluation order | **Needs attention**. Nesting like `builder.create<A>(loc, builder.create<B>(...))` exists in existing code; parameter evaluation order is unspecified but the `create`s have no side-effect dependencies, so behavior is deterministic. New code is split into single statements |
| 7 No unjustified scope expansion | **Involved**. 3.2.5's four debts are all on the addressing chain and in the same files/call chains as this scheme; `getValueMemorySpace` is the farthest, splittable out if review considers it out of scope |
| G1 API/ABI compatibility | Not involved; internal header |
| G2 No hard-coded chip/platform types | **Involved and handled**. Capability judgment goes entirely through `TargetProfile`, with no soc literals or `NpuArch::` in the conversion layer |
| G3 Graph rewrites keep data/control edge equivalence | **Involved**. This scheme changes only address computation, adding/deleting no data edges; the new `arith` ops are pure computation without side effects |
| G4 Passes with new timing dependencies | Not involved; no passes added |
| G5 Graph rewrite results deterministic | **Involved and handled**, see 3.3.4's determinism paragraph |
| G6 Massive logs on hot paths | Not involved; no logs added |
| G7 `rt*`/`aclrt*`/AscendC lifecycles | **Involved**. Emits `DataCopyPadExtend` → `AscendC::DataCopyPad`. Synchronization is handled by the existing `afir-pipeline-sync`, with this scheme not changing sync semantics; tensor lifecycles are handled by `MemoryAllocate`, unchanged |
| G8 Non-open runtime interfaces | Not involved |
| G9 Python/C++ binding reference counting | Not involved |
| G10 Build script incremental/offline | Not involved |
| G11 Test temporary artifacts entering the repository | Not involved |
| G12 Global/static object destruction crossing SOs | Not involved |

# 6 Compatibility Check

| Item | Impact |
|---|---|
| External API/ABI | **None**. `TransferPlan.h` is an internal header |
| Script arguments / config files | **None** |
| Installation directories / artifact layout | **None** |
| Generated kernel source | **1D requires byte-for-byte equality** (see 8.1); 2D is a new form |
| Existing lit expectations | **1D unchanged**. The enum rename and field renames are C++-side, not affecting IR text |
| Existing call sites | `buildTransferPlan` adds only a **default parameter**, with call forms unchanged. But `materializeScheduledTileIndices` → `emitScheduledTransfer` changes from returning values to an emitter, **requiring all three consumers to change call forms** (S4), this scheme's only breaking interface change; field renames (`count` → `blockLen`) must be synchronized |
| Deleting `isQueueBuffer` | Zero callers, no impact |

# 7 Test Design

## 7.1 Test Boundary

| Layer | Entry | Target dependency | What is validated |
|---|---|---|---|
| **UT** | `ctest` → `TransferPlanTest` | **None** | Plan structure, the four reduction rules, set-difference offsets, the symbolic closure gate, and failure forms |
| **lit** | `af-opt --target=Ascend910B1` | V2201 (mem-based) | 1D non-regression **+ 2D / outer loops' IR and emission text** |
| **lit** | `af-opt --target=Ascend950DT_950x` | V3510 (reg-base) | Same, on the other supply table |
| **CPU E2E** | `check-e2e-cpu` | **910B1 only** | **Numerics** — the only numeric validation entry for 2D and > 2D |
| **Scheduling probe** | `optimize_ut` + `Construct_Reduce_ARAR` | None | **Not a regression test** but the data-collection means for design bases. The four tiling cases' axis tables and symbol sets come from it (4.2.2 / 4.2.5). Re-run when conclusions change |

**Both targets must be emitted once, not either-or.** `DataCopyPadExtend` is same-named and same-signed on both supply tables but walks different implementations; pinning only V3510 would leave 910B's mem-based 2D emission
entirely without cases. During 910B's misjudgment period this was written as "the V3510 path is unaffected", which no longer holds after the judgment fix.

**910B's role is heavier instead**: it is the only target that can run CPU E2E, so 2D's **numeric**
correctness can only be validated on it. The 950 path has only IR and text comparison — passing comparison does not mean transferring correctly.

**UT construction data is taken directly from probe measurements**; do not hand-craft axis tables — hand-crafted axis tables would craft away both
"UB axis order ≠ GM axis order" and "symbolic strides being undecidable for equality", the very properties to validate.

**Stubs**: none. `TransferPlan` is pure analysis, and UTs directly use `parseSourceString` to construct attribute-carrying
IR fragments.

## 7.2 Test Case Design

| Test category | Key test item | Test method | Case type |
|---|---|---|---|
| Function | One effective axis → `dims.size() == 1`, fields equivalent to before the change | Construct elementwise-form IR, asserting the plan | UT |
| Function | Two effective axes → outer/inner order and both strides correct | Construct reduce-form IR | UT |
| Function | **Offset set difference**: `axis \ vectorized_axis` taken correctly, each item multiplied by its own stride | Constructed with ARAR case[0]'s real axis table | UT |
| Function | **Merged block axes**: `Merged`-derived BlockOuter in the difference set, contributing a term | Constructed with RCore's `z0Tz1TTB` form | UT |
| Function | Two index sources: `scf.for` induction variables / `BlockOuter`'s `AxisIndex` | Two cases | UT |
| Function | **Reduction · extent == 1** axes take no dimension | Construct tiles containing extent-1 axes | UT |
| Function | **Reduction · zero axes** skipped per `ShouldIgnoreDataCopyZeroAxis` conditions | One positive case | UT |
| Function | **Reduction · zero axis's kept branch**: **keep** the axis when the previous axis's stride is non-0/1 | One negative case, guarding against unconditional skipping | UT |
| Function | **Reduction · continuity merging**: merge when both strides are equal, extents multiplied | One positive case | UT |
| Function | **Reduction · merging's undecidable branch**: **do not merge** when `StaticCheckEq` cannot decide | One negative case (symbolic strides), guarding against `!= kFalse` | UT |
| Function | **Reduction · not crossing TileInner boundaries** | One negative case | UT |
| Function | **ARAR's four cases' effective axis counts**: 4 / 3 / 3 / 2 reducing into how many items | Four cases constructed with the probe-measured axis tables | UT |
| Function | **The symbolic closure gate**: strides using symbols outside `size_var` → `failure()` | One negative case | UT |
| Function | **AllLoad**: `vectorized_axis` without `n_group`, fewer axes still working | Construct AllLoad forms | UT |
| Function | **AR / RA neutrality**: the same axes with A/R order swapped, plan structures symmetric | Two comparison cases | UT |
| Function | 2D Load's `blockCount`/`blockLen`/both strides | lit + FileCheck, **one RUN line each for V2201 and V3510** | lit |
| Function | **2D Store's direction mapping** (GM/UB row pitches unequal) | Adding `afir-to-ascendc-two-dim-store.mlir`, **both targets** | lit |
| Function | **Three items → one `scf.for` layer; four items → two layers**, with both sides' inner offsets correct respectively | Adding `afir-to-ascendc-outer-loop-transfer.mlir`, **both targets** | lit |
| Function | **910B (mem-based) 2D emission's numeric correctness** | `check-e2e-cpu`, the only value-validating entry | CPU E2E |
| Function | **Axis order inconsistency** (UB A A R R vs GM A R A R) with offsets still correct | Using case[0]'s stride table | UT + E2E |
| Exception | The two stride tables' lengths unequal → `failure()` | Assert `failed()` | UT |
| Exception | An axis not in the `axis` table → `failure()` | Assert `failed()` | UT |
| Exception | 0 items after reduction → `failure()` | Assert `failed()` | UT |
| Exception | A compute operator with > 1 item → `UnsupportedShape` | Construct 2D elementwise, asserting the capability query | UT/lit |
| Compatibility | Generated kernel diffs **manually confirmed per site** as the same kind of change (not byte-for-byte identical). Corpus of 13 kernels / 26 source files (24 / 48 before the 44d7cb85 merge) | Generate once each before/after S1/S2/S3 | Manual verification |
| Compatibility | 1D lit tests fully green, CPU E2E numerics fully green | `llvm-lit`, `check-e2e-cpu` | lit/E2E |
| Compatibility | **Each E2E case asserting its own split form** (`block_dim` / `block_inner` / tail blocks) | `TilingShape` + `Covers*` criteria | CPU E2E |
| Feature cross-impact | **All four ARAR tiling cases lowering successfully** (not "at least one") | Run end-to-end once, asserting all four kernels generated | E2E |
| Feature cross-impact | RCommon / RCore / AllLoad × AR / RA's six combinations' numeric correctness (the AllLoad cells completed on CPU on 2026-10-01, with "AllLoad × 2D RA" changed to be covered by ≥3D ARA) | Depends on `afir.sum` lowering landing | E2E |

**The reduction rules' cases must be written in pairs.** Three of the four rules are "act only when the condition holds", and writing them unconditionally always manifests as **silently transferring less/wrong**, with no runtime symptoms:

| Rule | Wrong writing direction | Consequence |
|---|---|---|
| Zero-axis removal | Written as unconditional skipping | Dropping an axis that should transfer, silently missing a dimension |
| Continuity merging | Writing the three-valued judgment as `!= kFalse` | Combining two non-contiguous axes into one, silently transferring wrong addresses |
| Not crossing TileInner | Missing the boundary check | Same as above |

The second needs special care: `StaticCheckEq` returns three values, and **only `== kTrue` may merge**.
Measured case[0]'s UB strides are symbolic forms like `8⌈s3/8⌉`, falling in the "undecidable" bracket —
if undecidable were treated as mergeable, the four axes would be merged into a wrong shape.

### Baseline Coverage Measurement (landed)

Before changes we must know what the existing E2E actually guards. On 2026-09-21, `add_mlir_e2e_cpu_case` gained three **mandatory** parameters `TILE_ACCESSOR` / `BLOCK_INNER_ACCESSOR` / `COVERS`, with tests printing and asserting their split forms at runtime (`test/e2e/cpu/support/E2eTilingShape.h`). Measured under Ascend910B1,
`aiv_num = 48`, `ub_size = 196608`:

| Registration | Element count | tile | Rounds per core | Cores | blockIdx | Rounds | Tail |
|---|---:|---:|---:|---:|:---:|:---:|:---:|
| `load_add_store_128x128x128` | 2097152 | 7288 | 6 | 48 | ✅ | ✅ | ✅ |
| `load_add_store_128x23x5` | 14720 | 4912 | 1 | 3 | ✅ | ❌ | ✅ |
| 9 `[128]` cases | 128 | 64 | 2 | 1 | ❌ | ✅ | ❌ |
| `load_add3_storex128` | 128 | 128 | 1 | 1 | ❌ | ❌ | ❌ |
| `load_add_diamond_storex128` | 128 | 128 | 1 | 1 | ❌ | ❌ | ❌ |

Three conclusions directly decide S1/S2's risk surface:

1. **`blockIdx` items are dead in 11 of 13 registrations.** The 10 `[128]` cases have `blockDim = 1`,
   never validating multi-core addressing.
2. **`load_add3_storex128` and `load_add_diamond_storex128` are zero on all three** — offsets are always 0, with zero addressing coverage; they validate op lowering. Both have `COVERS` recorded as `none`, being explicit declarations rather than omissions.
3. **The whole E2E set has only `load_add_store_128x128x128` covering the complete offset formula.**
   ATT changing a heuristic to degrade its split would zero the addressing coverage overall, while numeric assertions stay green.

Item 3 is why `COVERS` is mandatory: coverage should not rest on an undeclared ATT decision. Mutation validation is done — changing `load_add_storex128`'s declaration to `multi_block multi_round tail`,
both false claims fail individually with reasons, and the true claim passes silently.

### Mutation Validation (Mandatory)

`c2bed123`'s lesson: in this repository **all Stores before 2D Store appeared were
`blockCount = 1` with both strides = 0**, making reversed direction completely invisible under the full test suite.

Therefore S3 must do one mutation validation: **revert the direction mapping to unconditional assignment, re-run lit, and confirm only
the new 2D Store case fails.** It both proves the cases can catch that defect and proves the old cases indeed cannot cover it.

## 7.3 Test Commands

```bash
# Container entry per docs/guides/; all of the following run inside the container.

# 0) Configure. The MLIR test tree requires RUN_TEST unset; running `cmake .` directly in /workspace/build
#    would remove the whole check-ut / check-e2e-cpu test tree from the build graph, while subdirectory
#    Makefiles and CMakeFiles/check-e2e-cpu.dir/ would remain undeleted — so `make help`
#    still lists those targets, and running them reports "No rule to make target".
cmake -U RUN_TEST -S /workspace -B /workspace/build \
      -D ENABLE_AUTOFUSE_MLIR_TESTS=ON -D ENABLE_AUTOFUSE_MLIR=ON
grep -c check-e2e-cpu /workspace/build/Makefile   # must be non-zero, otherwise the previous step did not take effect

# 1) Unit tests (no target dependency; 2D validated here). ctest must point to the autofuse/mlir subdirectory:
#    the top-level build has no CTestTestfile.cmake, and ctest would print "No tests were found!!!"
#    with exit code 0.
ctest --test-dir /workspace/build/autofuse/mlir -R TransferPlanTest --output-on-failure

# 2) lit (including 2D and outer loops; each 2D case's RUN lines pin both V2201 and V3510).
#    There is no check-lit-mlir target; call llvm-lit directly.
/opt/llvm/bin/llvm-lit -sv /workspace/build/autofuse/mlir/test/lit

# 3) CPU E2E (1D regression + 2D numerics). The only value-validating entry on 910B1.
cmake --build /workspace/build --target check-e2e-cpu -j 8
```

Artifact comparison **does no byte-for-byte diff**: the new formula drops the stride nesting assumption the existing implementation relies on, so the 1D artifact's
op sequence would change anyway (3.2.2 has the measured comparison). Acceptance follows 8.2's three criteria.

# 8 Acceptance Criteria

## 8.1 S1 (Turning Silent Errors into Diagnostics)

- [x] `getVectorizedAxis` added `size() > 1 → failure()` (2026-09-21)
- [x] The symbolic closure gate landed, with negative UTs passing
- [x] `TransferPlanTest.cpp` added (previously zero tests), 7 cases, positive/negative pairs
- [x] **Zero behavior change**: lit 117/117, `check-ut` 0 failures, `check-e2e-cpu` 26/26
- [x] reduce forms changed from "silently taking `.front()`" to `UnsupportedShape` with diagnostics;
      the `TransferPlanFailure` out-parameter was added, with three capability queries uniformly mapped via
      `Implementations/TransferPlanCapability.h`

**A constraint discovered during implementation** (not written in the earlier design): **an empty `vectorized_axis` must keep falling back to
identity, and must not count as explicit rejection.**

Carrying `afir.sched` without `vectorized_axis` on descriptors is an existing legal form —
`AFIRToAscendCPipelineTest`'s plan candidate fixture is exactly that. The first version treated "empty table" and "more than one root"
together as explicit rejection, and the whole plan candidate lowering chain immediately reported
`'afir.load' op has no supported Ascend implementation`.

Therefore the no-fallback branch recognizes only the **two new gates** written into it (axis count exceeded, stride symbols outside `size_var`),
with other failures keeping the original fallback behavior. This boundary is pinned by `MissingVectorizedAxisFallsBackToIdentityPlan`.

**The no-fallback itself must also have cases.** Multi-dim tiles' `indexing_maps` could well be identity,
so "schedule path rejected → keep trying identity" would trade one explicit rejection for an identity plan transferring the whole block. Only when
`TwoVectorizedAxesAreRejectedAsUnsupportedShape` holds, deleting the no-fallback branch would still be green —
`UnsupportedShapeDoesNotFallBackToIdentityPlan` is the added other half.

**This tier can be merged independently.** It changes no correct behavior, only turning one silent error into a diagnostic and laying the
test foundation.

## 8.2 S2 (Offsets Changed to Set-Difference Sums)

- [x] Deleted `loopAxis` / `blockOuterAxis` / `tileOuterAxis` and the whole `splitPairOtherId`
      reverse lookup segment, with the repo compiling (2026-09-21)
- [x] Both index-source UTs passing (`OffsetSumsBlockIndexAndLoopInduction`: block axes take
      `axis_index` bindings and loop axes take induction variables)
- [x] Merged block axes contributing offset terms' UT passing (`MergedBlockAxisContributesAnOffsetTerm`:
      `from = [1, 5]` without `split_pair_other_id`, on which the old reverse lookup falls through)
- [x] 1D artifacts with **numerics unchanged but op sequences changed**, three criteria:
      - `afir-to-ascendc-scheduled-transfer.mlir` updated to the new form, passing on both targets;
        lit 117/117
      - **910B CPU E2E 13/13 all green**, including the only case covering the complete offset formula,
        `load_add_store_128x128x128` (block number, rounds, and tail all covered)
      - Generated kernel diffs confirmed per site, method below

`TransferPlanTest.cpp` grew from 7 to 15 cases.

### Generated Kernel Diffs: Mechanical Exhaustion Rather Than Sampling

Normalizing SSA numbers (`v[0-9]+` → `V`) and `constexpr` declaration lines, a union comparison over all 13 CPU
kernels found **only one difference kind repo-wide**, one per kernel:

```
Del  V ? V : V      V - c1_idx      V + V      V == V      V & V
Add  V = V * V (hoisted out of the loop)   V + V ×2   V * V   V ? V : V   V < V
```

The first five lines are the legacy "tail-block select"; the last six are the new "set-difference sum + `actual_size` binding".
`constexpr` lines are compared separately as sets, with all 13 kernels term-by-term identical (only the declaration position moved from the function head
to first use, a side effect of the next deviation). **No second difference form exists**; the criterion is met.

**Measurement overturned one prediction of 3.2.2**: the loop body does **not** have one more multiplication, being net flat. The offset changed from 3
ops to 4 (one more stride multiplication), but the transfer length changed from 4 ops to 3 (the tail-block select
became an `actual_size` binding lookup), one increase and one decrease canceling. Also the `block number × zTb_size` term was hoisted
out of the loop — it is `LoopGenerate`'s precomputed block offset, which the old formula recomputed per round.

## 8.2.1 Three Design Deviations Found During S2 Implementation

**Deviation one: `materializeRuntimeSize` cannot be called at the lowering stage.**

4.2.5 said "stride materialization goes through `materializeRuntimeSize`". Internally it is
`getOrCreateTilingParam`, inserting a new `afir.tiling_param` into the entry block with a bare `OpBuilder` when a symbol is missing. But the call site is inside `applyFullConversion` (the afir dialect being illegal as a whole),
the conversion driver cannot see ops built by the bare builder, leaving a parameter nobody lowers and nobody fills.

Changed to `collectTilingParamBindings`: recognizing only the `afir.tiling_param`s **already in** the entry block, failing when missing. Legality is still guaranteed by S1's symbolic closure gate (symbols ⊆ `size_var`, and phase A's
`--afir-materialize-tiling-params` materialized all of `size_var`).

**Deviation two: `afir.symbolic_eval` previously had no lowering at the lowering stage.**

The composite stride (`"(zTb_size * zt_size)"`) materializes into an `afir.symbolic_eval`,
which was previously lowered only in memory-allocate, a step running before conversion. So this newly produced one in conversion was unclaimed, and the whole transfer failed with "`afir.load` has no available implementation" — the failure point being far from the cause, and
appearing only when strides were non-literals (literal strides took the `arith.constant` fast path, hiding the problem).

Fix: `AFIRToAscendC.cpp`'s pattern set also calls `populateSymbolicLoweringPatterns`. The patterns are ordinary `OpRewritePattern`s, and their arith / index / math products are legal in that target.

**Deviation three (the most important): axis binding values' survival previously depended on coincidence.**

3.2.2 said "vectorized axes have only `tail_size` without `actual_size`". **That is wrong**:
`LoopGenerate`'s `generatePairedInnerActualSize` does emit
`actual_size` for paired inners (visible in the IR after `--afir-loop-generate`). The real situation is it **was deleted**: memory-allocate's `lowerSymbolicExpressions` sweeps the whole function with `applyPatternsGreedily(func, ...)`,
incidentally eliminating pure ops without users, while `#afir.axis_binding` is the only channel to "find values from axes", and **the marker itself does not constitute a use**.

So "whether an axis binding survives to the lowering stage" depended on whether other consumers happened to exist: block-inner
axes' `actual_size` served as loop bounds so it survived, while the vectorized axes' copy had no users and was deleted.

Fix: the worklist changed to "the whole function **except** ops carrying `#afir.axis_binding`", paired with
`GreedyRewriteStrictness::ExistingAndNewOps`. It **cannot** be changed to "scanning only
`afir.symbolic_eval`" — this round also does whole-function folding, on which offset-0
`local_tensor.subindex` and similar rely for folding, with `afir_pipeline_sync_canonical` and three other cases pinning the folded forms (the first version hung exactly that way).

Side effect: `constexpr` constants' declaration positions scattered from the function head to first-use sites (the constant set unchanged, see above).

**This deviation's weight exceeds S2.** It shows `#afir.axis_binding` is currently a **weak reference**, and any
new consumer may hit "the binding I want happens to have no other users and was already deleted". S2 only plugged the one known DCE point. S5 should make it an invariant — either letting markers count as uses, or carrying axis binding values structurally rather than as dangling SSA values.

> **S5 handled it**, but via a third path: the weak reference is kept but made **verifiable**. `LoopGenerate` registers the promised
> `(axis, role)` pairs in the func's `afir.axis_bindings`, and MemoryAllocate checks them one by one at its end,
> reporting which axis's which role is missing within that pass, rather than dragging to transfer lowering to report
> "missing actual_size binding". The two original schemes' costs are in 8.5.
>
> Another note: the repo then had only two whole-function greedy drivers, and the `afir-lower-symbolic` one is **not in the production
> pipeline** (`addPlanCandidateLoweringPipeline` is only loop-generate → memory-allocate →
> pipeline-sync → select → convert), so this debt was not a live bug at S5, guarding the future.

**`materializeActualSize` not extracted.** 3.5.1 planned to collect the tail-block select into a common helper.
S2 took a more thorough step: directly querying `actual_size` bindings, replacing the whole segment with one line, making `LoopGenerate`'s copy the only implementation. `materializeActualSize` is therefore no longer needed, unless axis forms without bindings but genuinely with tails appear later.

**`collectOuterAxisIndices` does not exist as an independent interface.** The two index sources merged into
`findOuterAxisIndex` (first finding `scf.for`'s induction variable, then checking the `axis_index` binding). The order cannot be reversed: block-inner loop bodies also mark `axis_index` for **source axes**, and checking bindings first would take the loop axis's index as the source axis's, the two differing by one block offset.

**Empty set differences fall back to identity.** When the whole `axis` table is inside the tile, there is not one loop layer outside the tile and the offset is always 0 — that is the identity transfer. Return failure to let callers fall back, rather than building a "scheduled plan with offset 0": the two have different transfer length sources (identity takes the local tensor's whole size, the scheduled path takes axis
sizes), and switching would change the artifact of unsplit single-axis graphs (`CodegenOrchestrationTest`'s fixture is exactly this form, hung the same way in the first version). Pinned by `TileCoveringEveryAxisFallsBackToIdentityPlan`.

## 8.3 S3 (Effective View + 2D DMA)

S3's original full self-check: lit 119/119, six UT binaries' 246 cases all green, `ctest` 24/24, CPU E2E
13 kernels all green. After completing reduce lowering and numeric acceptance on 2026-09-21, incremental regression was: lit 123/123,
`AFIRDialectTest` 85/85, `ScheduleToAfirTest` 70/70; the following four `load_sum_store` CPU E2Es all completed generation, compilation, and numeric validation: `16x32`, `16x37`, `17x32`, `arar_case3`.

- [x] The four reduction rules' UTs passing, **each containing negatives** (7.2's paired table).
      `TransferPlanTest.cpp` grew from 15 to 24 cases, with 8 reduction-rule cases:
      | Rule | Positive | Negative |
      | --- | --- | --- |
      | 1 extent 1 | `UnitExtentAxisIsDropped` | `NonUnitExtentAxisIsKept` |
      | 2 zero axes | `ZeroStrideAxisIsDropped` | `ZeroStrideAxisIsKeptWhenPreviousLocalStrideIsNotUnit` |
      | 3 contiguous merge | `ContiguousAxesAreMerged` | `AxesContiguousOnlyInGlobalSpaceAreNotMerged`, `UnprovableContiguityDoesNotMerge` |
      | 4 not crossing TileInner | — | `MergeDoesNotCrossTileInnerBoundary` |
      Rule 4 having only a negative is correct: it is itself a "must not do" rule, and its positive is rule 3's positive.
- [x] 2D Load / Store lit tests passing, **one RUN line each for the V2201 and V3510 targets**
      (`afir-to-ascendc-two-dim-transfer.mlir`)
- [x] **Mutation validation**: reverting `emitTransfer`'s direction mapping to `src = global / dst = local`,
      repo-wide only the 2D Store's `data_copy_pad_extend` CHECK failed, consistent with 8.3's prediction
- [x] The 1D emission path degrading correctly (`blockCount = 1`, both strides 0), pinned by
      `afir-to-ascendc-scheduled-transfer.mlir` and `OffsetSumsBlockIndexAndLoopInduction`'s `m_One()` / `m_Zero()`
- [x] Compute operators returning `UnsupportedShape` for > 1 item. The criterion pinned on **whether it is reported**:
      `afir-two-dim-compute-rejected.mlir` shares the same axes and descriptors with the 2D transfer cases, adding only an `afir.add` between
      Load and Store, asserting `'afir.add' op has no supported
      Ascend implementation`.
      Changing `isLoweringSupportedForCompute` to always true made **only this one fail repo-wide** — showing
      it genuinely pins this gate, not hitting other existing checks (the existing rank/shape checks go through the typed-tensor
      path, ineffective for memref-form scheduled transfers)
- [x] **Generated kernels compared per site** (the corpus is 13 kernels / 26 source files, not the body's originally written
      48 — cases were merged once in 44d7cb85, with 48 being the pre-merge count). Conclusion below
- [x] ARAR case[3] (2 items) running end-to-end: `load_sum_store_arar_case3` constructs a real 4D
      `[A, R, A, R]` graph, fixing plan 0 / template 3, with generation, compilation, and CPU numeric validation all passing.
- [x] **2D CPU E2E numerics correct (910B)** — `load_sum_store_16x32`, `16x37`,
      `17x32` covering basic AR, reduced-axis tails, and kept-axis tails respectively; real ARAR case[3] additionally covering cross-round accumulation over merged reduced outer axes. The implementation directly uses the current branch's `TransferPlan::dims` and
      `AscGraph` axis lineage, not depending on the old branch's `tiles` structure.

### Generated Kernel Comparison: Exactly Three Difference Kinds

Method same as 8.2 (SSA number normalization + `constexpr` sets compared separately), with baseline `HEAD`, because S2 and S3
interleaved in the working tree with no commit boundary to cut. Taking the union of all 26 files' differences, **only three kinds appear**:

| # | Form | Origin | Judgment |
| --- | --- | --- | --- |
| A | Deleting 5 lines (`V+V`, `V-c1_idx`, `V==V`, `V&V`, `V?V:V`) / adding 6 lines (`V*V` hoisted out of loops, `V+V`×2, `V*V`, `V<V`, `V?V:V`) | S2's set-difference sum | **Verbatim identical** to 8.2's recorded form, showing S3 contributed zero to this part |
| B | `AscendC::ONE_BLK_SIZE` → `ONE_BLK_SIZE` | `ascendc/api/datacopy.h`, changed when enabling `DataCopyPadExtend` on 910B | Earlier than S3, unrelated to addressing |
| C | The DMA four parameters' `c1_i32` / `c0_i32` → `c1_idx` / `c0_idx`, and the two lines `constexpr int32_t c0_i32 / c1_i32` disappearing | **S3's only 1D artifact change** | See below |

A reproduces 8.2's form verbatim, equivalent to "between S2 → S3 the 1D artifact differs only at C".

**C's judgment: intentional, and not a defect surfacing.** The degenerate path previously built i32 constants on the spot in `emitTransfer`;
now these four parameters are all materialized by plans, and symbolic expressions materialize as `index`. The values are identical (1 / 0 /
0), both wrapped in `static_cast<uint32_t>` on both sides, and `c0_idx` / `c1_idx` were already in the same
kernel (used by loops), so the artifact nets two fewer `constexpr` lines.

The reverse direction (converting them back to i32 to keep byte-for-byte equality) would insert index → i32 conversions on the real 2D path,
adding ops to the hot path for a constant name — not worthwhile. **Accepted.**

The numeric side is backed by all 13 CPU E2E cases green (26 assertions), including the only case covering the complete offset formula,
`load_add_store_128x128x128`.

## 8.3.1 One Design Deviation Found During S3 Implementation

**`Expression::Parse`'s canonicality check translated "provably equal" into "unprovable".**

4.2.2 set the continuity criterion as `Prove(ExpectEq(a, b)) == True`, compared against legacy's
`StaticCheckEq(...) == kTrue`. Written directly, it is these three steps:

```cpp
Expression::Parse("ExpectEq(" + a + ", " + b + ")")  // ← here
    .Simplify()
    -> ExpressionAccess::Prove()
```

The first step kills the whole chain. `Parse` parses and also validates **canonicality**: it re-serializes the parse result and compares byte-by-byte with the input, erroring on difference. And `ExpectEq(s1, s1)`'s canonical form is `True` — when both sides are equal this text is **necessarily** non-canonical. Thus:

| a vs b | `Parse` | The criterion gives |
| --- | --- | --- |
| Provably equal | **Fails** (canonical form is `True`) | `Unknown` |
| Provably unequal | Fails (canonical form is `False`) | `Unknown` |
| Unprovable | Succeeds | `Unknown` |

All three cases become `Unknown`. The same pit has a second spot: `multiplyExpressions` assembles
`"(zt_size) * (s1)"`, whose canonical form is `"(s1 * zt_size)"`, with wrong factor order also rejected by `Parse`.

**The manifestation is "all green but doing nothing".** None of the four reduction rules ever triggered: positives (to remove/merge) and negatives
(to keep/separate) all returned "no merging, no removal", and all negatives passed. It surfaced only when writing positives — exactly why 7.2 requires each rule in pairs; a ruleset with only negatives is indistinguishable from "the rules do not exist".

**Fix**: `Expression` gains `ParseRelaxed`, walking the same parser but skipping canonicality validation. Canonicality is a constraint on `#afir.expr`'s **storage form**, meaningless for intermediate text assembled by programs.

The repo previously had two workarounds, both extracting `canonical form is '...'` from `Parse`'s error message and re-parsing (one `parseGeneratedExpression` each in `Data.cpp` and `AfirBuilder.cpp`). Both changed to calling `ParseRelaxed`, with behavior unchanged.

**An associated same-origin defect found incidentally, not fixed this phase**: `AfirBuilder.cpp`'s `proveExpressionsEqual`
did not use that workaround, calling `Parse` directly, thus returning false when both sides are literally identical — the only case it should return true. The consequence is dynamic-shape alloc's `memref.dim` fast path never hitting, always falling to the symbolic preamble branch.
**Numerics are unaffected**, just one more IR segment. Changing it would alter every dynamic-shape alloc's IR form, needing its own
A/B, recorded into S5's debt.

> **S5 fixed it** (only changing that one `Parse` line to `ParseRelaxed`; the first two `Parse`s read storage-form
> `#afir.expr`s which are already canonical, untouched). The A/B conclusion is worth recording: the CPU E2E corpus shapes are all static,
> so this path was never walked, with artifacts 44/44 byte-for-byte unchanged — **that A/B was empty**. The real observation point is
> `ScheduleToAfirTest`'s dynamic-shape case, which asserted `dimCount == 0`, and the two assertions in the walk body were
> never executed when the count was 0: it pinned bad behavior. After the fix the count became 2, with both assertions executed for the first time.
> See 8.5 for details.

## 8.4 S4 (Outer Loops, > 2 Items)

Final self-check: lit 124/124; `ReducePlanTest` + `TransferPlanTest` 37/37; CPU E2E 16/16,
with all four ARAR case[0..3] completing generation, compilation, and numeric validation. S3's completed `ctest` 24/24
gained no test items from S4, with this phase's acceptance entries being the two UT groups, lit tests, and CPU E2E directly covering the changed surface.

- [x] `afir-to-ascendc-outer-loop-transfer.mlir` passing: three items one loop layer, four items two layers,
      **one RUN line each for the V2201 and V3510 targets**. The two segments live in one file, separated by
      `--split-input-file`, each with a `CHECK-LABEL` opening
- [x] **Nesting depth pinned at N − 2, not "having loops suffices"**. Both segments' CHECKs close with
      `CHECK-NEXT: }` (two consecutive in the four-item segment); one layer fewer or more would go red. Transferring wrong blocks is textually invisible, but layer count is visible, so the criterion lands on layer count
- [x] Both sides' inner offsets correct respectively. UT's `FourExtentsEmitTwoOuterLoops` uses a form where
      **both sides' strides differ at every layer and in order** (GM being s0/s1/zTb_size, UB being
      y1t_size/zt_size/s1), exactly 4.2.6's axis order inconsistency; assertions directly compare the two sides' strides being unequal — any cross-space mix would make them equal
- [x] **Mutation validation**: temporarily changing the DMA's inner item count from 2 to 3 gave lit 123/124, with the only failure
      being `afir-to-ascendc-outer-loop-transfer.mlir`; the three-item and four-item cases both failed at outer layer/stride
      assertions. Restoring to 2 returned to 124/124
- [x] Not emitting the `need_swap` dual versions (L7): the emitter builds one `DataCopyPadExtend` per transfer, with no runtime either-or branch
- [x] 1D and 2D paths keeping original criteria: ≤ 2 items emit no new `scf.for`; single-axis Reduce's
      `first_actual` and `last_actual` still follow the original value/alignment rules. Existing lit tests and 13 CPU E2Es all green
- [x] ARAR cases [0] / [1] / [2] running end-to-end
- [x] **All four tiling cases lowering successfully**
- [x] **> 2 items' CPU E2E numerics correct (910B)**: cases [0] / [1] / [2] covering 4 / 3 / 3
    -item transfer effective views respectively, with outputs compared item by item against the host's double-loop summation

## 8.4.1 Four Design Deviations Found During S4 Implementation

**One, in-row offsets must enter `ScheduledTileIndices`.** 4.1's draft said "> 2 roots would add an inner offset to each side via outer loops, a local quantity in the loop body, not entering this struct". Actually it must enter:
the emitter needs the UB-side copy to build `LocalTensorSubIndexOp`, and the emitter receives only this one struct.
The draft excluded it as "a local quantity in the loop body", but the emitter itself is in the loop body — the local quantity is exactly what it needs. The GM side's copy is directly added into `globalOffset`, since that side is already an offset.

**Two, `materializeActualSize` was unwritable, not implemented.** 3.5.1's draft wanted the signature "querying the actual size per axis: first checking `AxisValueRole::ActualSize`, computing on the spot per `{axis_size, tail_size, induction variable}` when absent". But after reduction an entry corresponds to no single axis — exactly why `TransferDim` carries no axis ids
(4.1) — "this item's actual size" cannot be asked of a particular axis.

What is actually used is the path S3 already built: **per-symbol substitution** (`collectExtentBindings`). Extents are products of several axis sizes; substituting each shrinkable symbol with its runtime actual value then multiplying works for merged items too,
needing no new public interface. Consequently, "extracting `LoopGenerate`'s ActualSize computation into a shared helper" also lost its object — the two sides compute different things.

**Three, `TransferPlanFailure::UnsupportedShape` lost its production point on the addressing side.** The item count cap was its
last production point; after deletion `buildTransferPlan` reports only `MissingInformation`. The remaining shape
ceilings are all on the compute side (elementwise's multi-dim restriction, Reduce's non-contiguous A/R and RA restrictions), reporting `CapabilityReason::UnsupportedShape` directly there,
not through this enum. The enum value is kept, with reasons in
`TransferPlan.h`: the criterion itself is unchanged, and the next shape restriction landing on the addressing side would still report it.

Two connected UTs lost their objects:
- `ThreeEffectiveExtentsAreRejectedAsUnsupportedShape` deleted, replaced by
  `ThreeExtentsEmitOneOuterLoop` — the same shape, with the conclusion changing from "reject" to "emit one loop layer".
- `UnsupportedShapeDoesNotFallBackToIdentityPlan` deleted, with its criterion (**explicit rejection must not fall back to
  identity**) re-hung on the symbolic closure gate's negative. That is the scheduling path's only remaining explicit rejection, and that case already used default identity `indexing_maps`, with the criterion holding verbatim.

**Four, Load's replacement value changed to the whole buffer.** Previously `replaceOp` used the offset-carrying sub-view; after outer loops connected it landed inside loop bodies, while `afir.load`'s result serves users outside the loop — directly violating dominance. Changed to using the un-offset buffer itself: Load's result represents the **whole** tile, with the sub-view being only this round's DMA landing spot.

With ≤ 2 items the two take the same value (`LocalTensorSubIndexOp` folds back into the tensor itself when the index is 0), so this change **changed no 1D or 2D artifacts**, backed by the per-site comparison below.

## 8.4.2 Reduce's Closure for > 2-Item Effective Views

The problem was initially judged as "Reduce also emitting N − 2 loop layers per transfer effective view", but validating with case[0]'s real descriptor during implementation showed the boundary was drawn wrongly: transfer's 4 / 3 / 3 / 2 items were reduced per
**GM and UB being simultaneously contiguous**; after data transfer, Reduce consumes only the UB local layout. All four templates' local vectorized axes are already ordered `A...A,R...R`, so contiguous A axes should multiply into `first` and contiguous R axes into
`last`, still emitting one 2D `ReduceSum`, not copying the DMA outer loops.

The implementation therefore lands in `ReducePlan`: the destination's `vectorized_strides` splits the axes into contiguous A/R segments;
forms like `A/R/A` or `R/A/R` that cannot keep local memory order are explicitly rejected. The lowering side materializes each axis's nominal/actual extent per axis bindings, then merges into 2D parameters. The R side aligns only the innermost axis: `[r0,r1]`'s UB footprint
is `r0 * align(r1)`, not `align(r0 * r1)`; `ReduceInit`'s `inner_r` continues passing the innermost axis's raw
actual extent. This rule matches legacy `ReduceMergedSizeCodeGen`, but the implementation does not depend on the legacy `tiles` structure.

Acceptance results: cases [0..3] all generate kernels using the same real ARAR graph and fixed template ids, with 910B CPU
comparing outputs item by item against the host's double-loop summation over axes 1 and 3, all passing. cases [0]/[2] also cover the multi-R-axis
`isTailLast=false` path.

## 8.5 S5 (Debt Cleanup and the Full Matrix)

- [x] **`#afir.axis_binding` changed from a weak reference to an invariant** (the debt left by S2 deviation three): the marker itself
      should exempt values from dead code elimination, or axis bindings should be carried structurally. S2 only plugged
      the one `lowerSymbolicExpressions` DCE point; another whole-function greedy rewrite elsewhere would
      reproduce the same silent failure

      **Approach: func-level list + MemoryAllocate end validation**, without changing values' IR form. `LoopGenerate` writes all `(axis, role)` pairs walked this round into the func's `afir.axis_bindings` in order (see
      `AFIRAttributes.h`), confirming them one by one after `afir-memory-allocate`'s last symbolic rewrite. On 2026-10-23 the original independent pass was folded into the allocator's post-validation, removing independent registration; binding protection and diagnostics kept.
      **Checking existence only, not dominance**: the same axis has one copy per loop layer, with dominance being the use site's own problem.

      Why not the other two: making markers count as SSA uses is impossible in MLIR (attributes do not establish uses), leaving per-driver worklist filtering as convention; changing to a non-Pure carrier op like `afir.axis_value` is a real invariant, but would change every IR form passing loop-generate, requiring sweeping lit CHECK changes, and needing erasure before backend translation — cost and benefit out of proportion.

      Side effect: the list is a func attribute, hitting AFIR's func attribute whitelist
      (`AFIRDialect.cpp::isKnownFunctionAttribute`), with 34 lit tests briefly reporting
      `unknown AFIR function attribute`; restored after adding to the whitelist.
- [x] **`AfirBuilder::proveExpressionsEqual`'s inversion** (the debt left by the S3 deviation, see 8.3.1):
      the `memref.dim` fast path hits only after switching to `Expression::ParseRelaxed`, and dynamic-shape allocs'
      IR forms change, needing their own A/B

      **The A/B conclusion differed from expectation, recorded here**: CPU E2E's 22 cases' shapes are all static, so the dynamic-shape
      alloc path was never walked, with artifacts 44/44 byte-for-byte unchanged — **this A/B is empty and constitutes no validation**.
      The real observation point is `ScheduleToAfirTest.DoesNotMaterializeDynamicDimForBufferForm`: it
      asserts `dimCount == 0`, and the two statements in the walk body (source being kernel args, result having users) never execute when the count is
      0 — its writer expected `DimOp`, and that 0 was later changed per the then-actual behavior, i.e. the case
      **pins bad behavior**. The change flipped it to 2, with both assertions executed and passing for the first time. The case was renamed
      `MaterializesDynamicDimFromTheMatchingInput` with the reason added.
- [x] `buildTransferPlan`'s default parameter not changing the three existing consumers' behavior
      — Verified: `DataMovement.cpp` uses the default `Automatic` in two places (Load taking `result_descs` and
      Store taking `operand_descs`, split by having results), while `UnaryElementwise.cpp` and
      `BinaryElementwise.cpp` pass `Operand` explicitly (wanting the input tile's geometry, the same rule as legacy's
      `x.actual_size`). This rule previously had **zero coverage**, adding
      `TransferPlanTest.PlanSideSelectsWhichDescriptorIsLocal`: tuning the GM side to an unsplit tile,
      with `Automatic` giving Scheduled and `Operand` giving Identity on the same Load — reading the wrong side shows immediately.
- [x] Compiling repo-wide after deleting `StorageView::indexingMaps`. **2026-10-02 re-check**: the field is no longer in
      `dialect/AFIR/Analysis/CanonicalBindings.h`'s `StorageView` (the deletion itself completed in S5,
      see 3.2.5's cleanup table), with repo-wide builds having 0 `error:`, ctest 94/94, and lit 191/191.
      "Repo-wide" means the 422 targets configured by `scripts/test/run_autofuse_test.sh -u -m mlir --enable-mlir` in the container, including non-MLIR `libaihac_codegen.so` and `pyautofuse.so`, not just the MLIR subtree. **`isQueueBuffer` was deleted on 2026-09-22**:
      at S4's close it briefly had a caller (`Implementations/Reduce.cpp` requiring input and
      destination both queue-form), but when elementwise-reduce fusion connected, that gate was relaxed to "both ends on
      UB" — TBuf's fetch point is likewise index 0, and container discrimination is not the question here. After the criterion changed to
      `getValueMemorySpace` it became zero-callers again, deleted per 3.2.5's original judgment. See
      `2026-09-22-elementwise-multidim-calcount-design.md`'s "one change beyond the original scope"
- [x] `getValueMemorySpace` criteria consistent with `resolveValueSpace`
      — the former changed to "reading the type first then falling back to the descriptor". `memref`'s space is carried by the type as first-hand fact;
      AscendC's local/global tensor types carry no space attribute, asking the descriptor only then, with existing behavior unchanged.
      Adding `AscendCAttributesTest.PrefersTheMemorySpaceCarriedByTheType`: answering by type alone when no descriptor exists, with the type prevailing when the descriptor names another space.
- [x] map/descriptor consistency: **recorded as L4**, reasons below
      — Implementation clarified something 3.2.5 did not write: `indexing_maps` is not an independent fact source; the bridge
      **derives it from both sides' descriptors' `axis` tables** (`AfirBuilder.cpp::makeTransferIndexingMapsAttr`:
      the iteration space is the union of both sides' axes, with each dimension's result expression fetched by the axis's index in the union). The two therefore cannot conflict in bridge-produced IR; only hand-written IR could.
      Adding a dialect verifier would require replicating that derivation logic for comparison — turning one implementation into two,
      exactly the drift this scheme repeatedly avoids. The real fix is moving the derivation itself into the dialect for the bridge to call,
      an interface migration outside debt cleanup.
      Throughout, addressing treated maps only as the "is it a direct projection" gate (`buildScheduledPlan` only calls
      `isDirectProjection`, never reading its permutation), with descriptors being layout's sole truth source.
- [x] RCommon / RCore / AllLoad × AR / RA's six combinations' E2E numerics correct (910B)
      — **RA lowering and AllLoad are both no longer blockers**:
      ① RA: `2026-09-21-afir-reduce-sum-ra-lowering-design.md`'s S1-S3 completed (2026-09-23),
      `Implementations/Reduce.cpp` allowing RA for single-R-axis groups, with three CPU E2E numeric cases for RCommon × RA.
      ② AllLoad: measured on 2026-10-01 that it **already compiles**, with five CPU E2E numerics pinning AllLoad candidates all correct
      (`[16,32]`, `[16,37]`, `[17,32]`, `[8,1024]`, `[4,32,8]`), the form pinned by two lit tests;
      see [the AllLoad template design](2026-10-01-afir-reduce-allload-template-design_en.md).
      Note that document's 2.2 also changed **the matrix itself**: the "AllLoad × 2D RA" cell **does not exist**
      (2D RA does not generate AllLoad candidates at all), coverable only by ≥3D ARA.
      **2026-10-02 ran four reachable cells on a real 910B machine, 10/10 numerics passing**
      (`test/e2e/npu/reduce_template_matrix.py`, templates pinned by ATT `AUTOFUSE_DFX_FLAGS`'s `--force_schedule_result`,
      with plan identities re-checked by the dumped scheduling graph names):
      | Cell | Pinned plan | Shapes | Result |
      |---|---|---|---|
      | RCommon × AR | 0 | `(16,32)` / `(16,37)` / `(17,32)` | 3/3 |
      | RCommon × RA | 0 | `(37,16)` / `(32,17)` / `(37,17)` | 3/3 |
      | AllLoad × AR | 2 (`B0Y0_S2G0C0`) | Same three AR shapes | 3/3 |
      | AllLoad × RA | 3 (`B0Y0_S3G0C0`) | `(4,32,8)` ARA | 1/1 |
      **2026-10-02 completed RCore's two cells, with all six combinations passing.** Those blockers
      (the `Workspace` node in `2026-09-21-afir-reduce-sum-ra-lowering-design.md` 3.10 and the tiling_key naming divergence in 3.9) had both been dismantled by earlier commits, see those sections' re-test notes.
      | Cell | Pinned plan | Shapes | Result |
      |---|---|---|---|
      | RCore × AR | 1 | `(8,131072)` / `(16,65536)` / `(20,131072)` | 3/3 |
      | RCore × RA | 1 | `(131072,8)` / `(65536,16)` / `(131072,20)` | 3/3 |
      RCore's shapes must be **large**: its block axis is `MergeAxis({A_outer, R_block})`, and with nA feeding all cores
      `Ceiling(nR/a1Tt) = 1`, phase 2 merges only one partial, **cross-core reduction not triggering at all**. The small shapes used by
      RCommon / AllLoad above have block_dim = 1, with zero discriminating power for RCore; here nA = 8/16/20 <
      corenum(40), with core counts having to come from the R side for cross-core merging to actually happen. CPU E2E likewise cannot test cross-core merging,
      so `load_sum_store_rcore_ar_8x1024` / `_ra_1024x8` pin only lowering and the two-phase pipeline.
      **The criterion also changed from hard-coded `atol=1e-5` to following the reduction length** (`margin × sqrt(n) × eps_fp32`):
      131072-item fp32 summation's typical magnitude is 362, but individual output columns can cancel to near 1, where accumulation rounding noise
      relative to that element is 1e-4 scale. `(131072,20)` first failed exactly this way — 20 elements with only 1 wrong,
      deviation 4.58e-5, back-inferred truth ≈ 0.77 (470× smaller than the typical value) — cancellation, not miscomputation. Real defects error whole rows
      with deviations comparable to true values, and relaxing to this scale will not let them through.
- [x] The six combinations' lit tests also emitted once on V3510 (950 has no E2E, only text comparison)
      — **completed 2026-10-02.** The target string is `Ascend950DT_950x` (`Ascend950DT` is not a built-in target,
      with `af-opt` reporting `unknown builtin target platform`).
      | Cell | lit |
      |---|---|
      | RCommon × AR | `conversion/afir-to-ascendc-reduce-sum.mlir` |
      | RCommon × RA | `conversion/afir-to-ascendc-reduce-sum-ra.mlir` |
      | AllLoad × AR | `conversion/afir-to-ascendc-reduce-allload-ar.mlir` |
      | AllLoad × RA | `conversion/afir-to-ascendc-reduce-allload-ra.mlir` |
      | RCore × AR / RA | `conversion/afir-to-ascendc-reduce-rcore.mlir` (**new**, both stages in one module)|
      The first four previously ran only 910B1, each gaining one 950DT_950x RUN line; RCore's two cells previously had
      **no lit at all**, with the new one taking `load_sum_store_rcore_ar_8x1024`'s real plan 1 dump, one input pinning both cells — RCore's two cells are not two independent graphs: stage 0 is phase 1 (AR on `[A, Rm_t]`, writing GM
      workspace), and stage 1 is phase 2 (RA on workspace's `[Rm, A]`, writing the kernel output),
      additionally pinning the shared `workspace_tensor_ids`, cross-stage `var_relations`, and stage 1
      **not emitting** `ReduceInit`.
      **The five files' outputs on both targets are byte-for-byte identical** (measured `diff` all 0), sharing one CHECK set —
      reduce's lowering has no target-dependent branches, which is itself this acceptance item's conclusion.

### 8.5.1 S5 Verification Record (2026-09-23)

| Suite | Result |
|------|------|
| lit | 125 / 125 (both V2201 and V3510 targets) |
| `make check-ut` | All green; `ScheduleToAfirTest` 70 / 70 |
| `ctest --test-dir build/autofuse/mlir` | 33 / 33 |
| `make check-e2e-cpu` | MAKE=0 |
| Artifact A/B | 22 cases' `kernel.cpp` + `autofuse_tiling_data.h` totaling **44 / 44 byte-for-byte unchanged** |

Zero artifact change is S5's expected result (Section 9's phasing table marks S5 "No"), but note it holds **vacuously for item 2**: not that the change had no effect, but that the E2E corpus contains no dynamic-shape graphs, per item 2's record above.

## 8.6 Documentation

- [x] This document written back per implementation results (interface table, case table, deviation records)
- [x] `docs/README.md` index status updated

# 9 Implementation Phasing

```
S1 ──→ S2 ──→ S3 ──→ S4 ──→ S5
 │      │      │      │
 │      │      │      └─ All four tiling cases lowerable (1.1.2's hard constraint closes here)
 │      │      └─ The first capability release, and the only step possibly changing 1D artifacts
 │      └─ Byte-for-byte provably unchanged
 └─ Zero behavior change, independently mergeable
```

| Phase | Content | Changing artifacts? | Acceptance |
|---|---|---|---|
| **S1** | `.front()` adding a size check; the symbolic closure gate; adding `TransferPlanTest.cpp` | No (zero change) | 8.1 |
| **S2** | Offsets changed to set-difference sums; deleting four axis fields and the whole reverse lookup; `collectOuterAxisIndices` | **Numerics unchanged, op sequences changed** | 8.2 |
| **S3** | The effective view's four rules; `TransferDim`; the DMA four parameters + direction mapping; compute side rejecting > 1 | Yes | 8.3 |
| **S4** | Outer loops (> 2 items); `emitScheduledTransfer` becoming an emitter; `ScheduledTileIndices` gaining `localOffset` (`materializeActualSize` not implemented, see 8.4.1) | **No** (1D and 2D artifacts byte-for-byte unchanged, only > 2 items being new forms) | 8.4 |
| **S5** | The axis binding list + MemoryAllocate end validation; `proveExpressionsEqual` switching to `ParseRelaxed`; `StorageView::indexingMaps` and `getValueMemorySpace` cleanups; `TransferPlanSide` gaining coverage; map/descriptor recorded as L4 | **No** (44/44 byte-for-byte unchanged) | 8.5 |

**Why S1 stands alone**: it is the only "zero behavior change" tier, independently reviewable and mergeable,
while solving the most dangerous item in this scheme — `.front()`'s silent transfer error. Changing the failure form from
"silent" to "diagnostic" first gives later tiers a safe floor.

**Why S2 stands alone**: the offset formula's change surface is large (deleting four fields + a whole reverse-lookup segment), and it changes
**every** transfer and compute operator's address computation. Standing alone lets this batch of diffs be cleanly confirmed per site — they should all be the same form (strides materialized from the `strides` table), which would become indistinguishable if mixed into S3's reduction rules.

**"The compute side rejecting > 1 item" must land in S3** (not earlier): it blocks "effective axis count > 1 flowing into
elementwise", while that path is blocked by `failure()` during S1/S2. S3's capability-release commit must include it simultaneously, otherwise 2D tiles would flow into the compute side **computing only the first row**.

**S3 and S4 cannot be merged**: S3 releases ≤ 2 items and S4 releases any count. Separation makes "2D DMA parameters
computed correctly" and "outer loops built correctly" separately verifiable — their failure manifestations differ (the former being
wrong blockCount/stride, the latter missing whole transferred blocks).

## 9.1 Known Debts (Outside This Phase)

| Number | Content |
|---|---|
| L2 | 2D elementwise (the connection method is decided: reusing `materializeQueueMemberElementCount`'s linear spans, without rewriting) |
| L3 | ~~A consistency verifier between `indexing_maps` and descriptors~~ → After S5's investigation folded into L4's scope, see 8.5: maps are derived from descriptors, and adding a verifier equals replicating the derivation logic; the correct fix is moving the derivation into the dialect |
| L4 | Offset arithmetic comprehensively switched to checked (should advance wholesale in the same style as `CanonicalResources.cpp`, not added at single points in this scheme) |
| L7 | legacy's runtime `need_swap` either-or (`CreateDmaCall` emits two DMAs for > 2 roots choosing blockCount). A pure performance optimization, triggered when the > 2-root path develops performance problems |

**Closed**:
- ~~L1 (wrapping outer loops for > 2 roots)~~ → promoted into this phase's S4, see 1.1.2
- ~~L6 (codegen-side continuity merging)~~ → promoted into this phase's S3, see 4.2.2
- ~~L5 (`TransferTileAxis`'s index recipe decoupling)~~ → automatically resolved after the structure changed to `TransferDim`,
  see 4.6.6

### Design Document Check Results

- [x] Cross-feature impacts: checked item by item per `cross_feature_check.md`, with impacts concentrated in Autofuse
      Codegen/Backend, AscendC API interaction, and testing; SuperKernel, Python bindings, and packaging delivery
      unaffected (see 3.3.5)
- [x] Coding red lines: checked per `编码红线.md` item by item, focusing on red line 2 (external inputs validated before indexing —
      eliminating `.front()`'s unchecked fetches) and G2 (no hard-coded chip types); red line 3's
      handling boundary and reasons in 3.3.4 and Chapter 5
- [x] Test design: adds `TransferPlanTest.cpp` (UT, no target dependency), 2D Store lit
      and outer loop lit tests (**emitted on both V2201 and V3510 targets**), 910B CPU E2E numeric validation,
      1D artifact byte-for-byte comparison, and one mandatory mutation validation (see 7.2)
- [x] Performance evaluation: compilation duration **net-reduced** (deleting the whole `asc_graph.axes` traversal); execution performance
      1D unchanged (multiplication omitted when stride is 1), with 2D and > 2 dims being new forms (see 3.4)
- [x] Key premises measured rather than inferred: ARAR's four tiling cases' `vectorized_axis` root counts
      (4.2.2), strides' symbolic closure (4.2.5), and the reduction result side vs Load side's zero-axis difference
      (3.2.4), all from the 2026-09-21 `optimize_ut` probe
