# `afir.remove_pad` Wiring Design (T5)

English | [简体中文](./2026-09-30-afir-remove-pad-design.md)

> 2026-09-30 · Upstream: the probe conclusion P5 of the [vectorized axis collapse design](2026-09-28-afir-vectorized-axis-collapse-design_en.md) and
> the [elementwise remaining issue list](2026-09-22-afir-elementwise-remaining-issues_en.md).
>
> This document follows the sections of `docs/guidelines/design_document_template.md`.

# Introduction

## Purpose

Wire `RemovePad` into the MLIR lowering path: adding `afir.remove_pad`, the bridge registration, the AscendC-side
`RemovePadExtend` extension op and emitter, an `ApiFamily::Shared` implementation, and lit cases pinning the
criteria boundaries. The readers are those continuing the layout family (`Pad` / `Transpose` / `Ub2ub`).

It solves the problem of **low MTE3 bandwidth utilization with a small misaligned tail axis**: after the tail axis is computed 32B-aligned, what is moved out
are padded rows. MTE3 must emit per row, and short rows mean one emission per row, whereas `RemovePad` first squeezes out the padding within UB, turning the move-out into
one contiguous transfer. It is orthogonal to axis collapse.

## Scope

**Included**:

- The ODS of `afir.remove_pad` (buffer and tensor forms, same shape as the other bufferizable unary ops).
- One bridge operator registry row.
- The AscendC dialect's `ascendc.remove_pad_extend` and its hand-written emitter.
- One implementation (`remove_pad.tensor.extend`, `ApiFamily::Shared`).
- The segmentation criterion and the 32B divisibility criterion, with their positive/negative lit cases.

**Not included**:

- `Pad` / `Transpose` / `Ub2ub`: the family's other three, each independent.
- The broadcast tier 'accepting padded descriptors': see 'Things Not Done ①' below. It is something this document **explicitly does not do**,
  not an omission—broadcast's alignment invariant today is guarded precisely by rejecting it.
- Any schedule-side changes. `optimize/` is untouched verbatim, and the two insertion points (see 'Assumptions and Dependencies') are kept as-is.

# Overall Description

## Software Overview

### Project Introduction

`RemovePad` has two insertion points in legacy, **one on each side**, which determines which graphs can trigger this requirement:

| Insertion point | Condition | Platforms | Location |
|---|---|---|---|
| Main alignment strategy | Load's tail vectorized axis stride ≠ 1 (non-contiguous tail-axis read) | **mem side only** (`is_support_compat_mode == false`) | `optimize/platform/common/base_alignment_strategy.cpp:302` `AddRemovePadForOneNode` |
| Unaligned template | After a non-scalar Broadcast, or after a non-contiguous Load | Both sides (v35 has a same-shape copy) | `optimize/platform/v1/template/unaligned_template.cpp:69`, `v35/optimize/partition/vector_func_partitioner.cpp:438` |

Both go through `ScheduleUtils::AddRemovePadAfter` (`optimize/schedule_utils.cpp:936`): the new node's
`outputs[0].attr` copies the producer's output attributes whole, `compute_type` set to `kComputeElewise` and
`unit` to `kUnitVector`. **So `RemovePad`'s input and output logical shapes are completely identical, differing only in
`vectorized_strides`**—the input is the padded layout and the output is the compact layout.

### Product Environment Introduction

No new CANN version requirement. What is emitted is Autofuse's own extension wrapper
`RemovePadExtend` (`autofuse/ascendc/api/removepad.h:14`), which internally is one
`AscendC::GatherMask`. The preceding header `basic_api/kernel_operator_vec_gather_mask_intf.h` is declared by both legacy sides'
`IncludeApiHeaderFiles`; on the MLIR side the include is resolved by the `AddKernelIncludes` layer by extension header name.

## Software Functions

1. The ODS and verifier of `afir.remove_pad` (shapes, dtype, descriptor canonicality), reusing the unary elementwise set.
2. The bridge can build `RemovePad` nodes into this op.
3. One segmentation criterion: translating `collapseVectorizedAxes`'s segment list into `RemovePadExtend`'s three sizes.
4. One 32B divisibility criterion: reporting unsupported when unprovable.
5. `ascendc.remove_pad_extend` and its emitter, with extension header `removepad.h`.

## Design Constraints

- **CANN Toolkit**: no new version requirement.
- **ABI/API**: no external API changes; all changes are MLIR-internal C++ and TableGen.
- **Build and packaging**: `conversion/AFIRToAscendC/CMakeLists.txt` and
  `api/ascendc/lib/Target/AscendC/CMakeLists.txt` each add one source file. No change to installation paths or artifact names.
- **No chip hard-coding**: this op shares one wrapper on both sides (matrix tier D1,
  `docs/guidelines/ascir_op_lowering_matrix.md:181`), so there is one implementation with
  `ApiFamily::Shared`; whether it is selected is decided by the supply table query, not by an SoC string.
  The 32B figure comes from UB's access granularity, the same constant
  as the bridge's `kTmpBufferAlignmentBytes`—not a chip discriminator.
- **Logs**: no new default logs. The criteria run once per `afir.remove_pad` (O(segments × 2)).
- **SuperKernel decoupling**: `super_kernel/` untouched.

## Assumptions and Dependencies

| Premise | Status | Basis |
|---|---|---|
| `RemovePad` needs no tmp buffer | **Verified** | Neither `v1_ascir_codegen_impl.h:246` nor `v2_ascir_codegen_impl.h:1701` overrides `CalcTmpBufSize`; the base class returns empty by default (`ascir_registry.h:118`). The legacy ST `e2e_load_removepad_store.cpp:52` hand-wrote an 8192 tmp—that is a hand-built graph, not a schedule product. **Do not set `needsTmpBuffer` from it** |
| Input and output logical shapes and dtype identical | **Verified** | `AddRemovePadAfter` copies the producer's `outputs[0].attr` whole (`schedule_utils.cpp:947`); `REG_ASC_IR(RemovePad)` is `Input("x","T").Output("y","T")` (`ascir_builtin_ops_v1.cpp:156`) |
| The output side is always the compact layout | **Verified** | Both insertion points are followed by `UnAlignVectorizedStrides` (`unaligned_template.cpp:72`) or the output is marked `kFixedNotAligned` (`base_alignment_strategy.cpp:189`); both set `vectorized_strides` to the cumulative product of repeats |
| The input side's pitch is an integer multiple of 32B | **Verified (a schedule invariant), but this design does not depend on it** | `SetVectorizedStridesForTensor` (`base_alignment_strategy.cpp:663`): under `kAligned` the inner-next stride takes `Align(repeat_inner, 32/sizeof(T))`, and under `kDiscontinuous` the tail axis stride takes `Align(1, 32/sizeof(T))` (`:695`). **Not depending on it** is intentional, see 'Functional Requirement 2' |
| Segment analysis is meaningful for ops whose two sides' strides differ | **Verified** | `collapseVectorizedAxes`'s criterion is 'merge only when contiguous for **all** participating tensors' (`VectorSegmentation.h` header comment). Different two-side strides only make it merge fewer segments, never merge wrongly |
| `GatherMask`'s `repeatTimes` is `uint16_t` | **Verified** | `$CANN/x86_64-linux/asc/include/basic_api/kernel_struct_gather.h:69`. The wrapper's parameter is `uint64_t`, and assigning in would silently truncate—see 'Things Not Done ③' |

---

# Requirement Analysis and Design

## Overall Introduction

The semantics of `RemovePadExtend(dst, src, R, P, N)`, back-derived from its internal `GatherMask`:

```
Take N rows from src, rows spaced P elements apart; take the first R elements per row; write to dst, contiguous, no gaps.
                                   ^^^^^^^^^^^^^^^^^^^^
                                   P only enters src0RepeatStride as `P * sizeof(T) / 32`
```

`R` enters counter-mode `mask`, `N` enters `repeatTimes`, and `P` enters `src0RepeatStride` only as `P × sizeof(T) / 32` (unit: 32B blocks).
**The dst side has no stride arguments at all**—`GatherMask`'s write is contiguous.

The data flow (one op's lowering):

```
TensorDescAttr (src/dst per-axis axis/repeats/strides/vectorized_*)
      │
      ├─► collapseVectorizedAxes()        ← the same axis collapse as elementwise / broadcast
      │        Outputs VectorPlan{ segments[] }, each segment { extent, strides[src], strides[dst] }
      │
      └─► classifyRemovePadSegments()     ← newly added by this design, purely reading the plan
               Translate the segment list into (R, P, N), with three forms:
                 1 segment + src stride 1     → R = extent, N = 1,      P unused     【pure copy】
                 1 segment + src stride P     → R = 1,      N = extent,  P = stride   【per-element gather】
                 2 segments                    → R = inner extent, N = outer extent, P = outer src stride
               Any other segment count is failure() → unsupported → the graph does not take the MLIR path
```

Control flow boundary: the criteria live in the conversion layer (`Implementations/RemovePad.cpp`) because they read the segment results;
the segment analysis itself is in `dialect/AFIR/Analysis/VectorSegmentation.cpp`, untouched verbatim.

**This design builds no `scf.for`.** The segment count cap of 2 is a hard boundary, so there is no 'outer segment' concept—see the third point of
'Functional Requirement 1'.

## Functional Requirements

### Functional Requirement 1: Segmentation Form Criteria

1. **Introduction**

   Given `collapseVectorizedAxes`'s result, judge whether this `afir.remove_pad` is a shape this tier accepts;
   if accepted, compute the three size expressions `(R, P, N)`. Non-acceptance is always `failure()`, translated by capability into
   `CapabilitySupport::unsupported(UnsupportedShape)`.

2. **Input**

   `VectorPlan`: `tensors` exactly two items (one source, one destination, each with `VectorTensor::side`),
   `segments` outer→inner. Illegal input: tensor count not 'source 1 + destination 1', a segment's `strides` length not equal to
   `tensors`, or segment count 0.

3. **Processing**

   Three criteria, in order:

   1. **The destination is compact over the whole segment string.** The innermost segment's `strides[dst]` provably 1; with two segments, the outer
      `strides[dst]` provably equals the inner `extent`.
      The reason is not 'checking in passing': `GatherMask`'s write is contiguous. Any destination stride or padding
      makes the written positions wrong, and **without an error**.
   2. **Segment count ≤ 2.**
      legacy stuffs **all** vectorized axes into one call (`GetNonLastAxisMergeSize` multiplies the non-tail axes' sizes,
      `remove_pad_api_call.cpp:52`), implicitly assuming 'the row-to-row gap is the same everywhere'. After axis collapse,
  a segment count ≥ 3 exactly shows that assumption fails (a second gap exists between some two axes), where legacy
      **silently computes wrongly**. This tier reports unsupported.
      **With segment count > 2, no outer `scf.for` is generated**, though technically possible: the outer loop would push dst's start address to
      `k × inner element count`, and when that address is not an integer multiple of 32B, `GatherMask`'s destination
      start address check fails (the same form as P3's 'SIGABRT when A > 1 and unaligned').
      Accepting it requires a case of that shape proving the address lands correctly—an independent extension.
   3. **`P × sizeof(T) % 32 == 0` provable.** See Functional Requirement 2.

   How `(R, P, N)` is taken (`P` is the source-side pitch):

   | Segments | Innermost `strides[src]` | R | N | P |
   |---|---|---|---|---|
   | 1 | Provably 1 | Inner extent | 1 | Unused (when `repeatTimes == 1`, `src0RepeatStride` is not read) |
   | 1 | Otherwise | 1 | Inner extent | Innermost `strides[src]` |
   | 2 | Provably 1 | Inner extent | Outer extent | Outer `strides[src]` |
   | 2 | Otherwise | — | — | — (`failure()`) |

   The first two rows are legacy's two branches (`remove_pad_api_call.cpp:78`'s `is_last_axis_align`) expressed in segment
   language, and the third row is their common generalization:
   **legacy's `is_last_axis_align` judges 'whether x's tail vectorized stride is neither 1 nor 0'**,
   the same thing as 'the innermost segment's source stride is 1' here, only asking about the post-collapse segments.
   The fourth row rejects: two segments with the innermost source stride not 1 means there is a stride within a row too, which `GatherMask`'s
   `src0BlockStride` cannot express (the wrapper hard-codes 1).

   For the `N == 1` row, whether `P` takes `Align(R)` or anything else does not affect the result, but **a value must still be emitted** (the parameter exists).
   Taking the innermost `strides[dst]`... no, that is 1. **Take `R` itself**: does it always pass the divisibility criterion? Not necessarily.
   So this row **exempts the divisibility criterion separately**, with the reason written in code: when `repeatTimes == 1`,
   `src0RepeatStride` is not read by the hardware (only repeats 2..N use it). This is a **conditional exemption**,
  with the precondition that `N` is provably 1—and in this row `N` is the literal 1, not a symbol.

4. **Output**

   `FailureOr<RemovePadShape>`, with fields of three `ExprAttr`s (or their segment indexes) plus two tensor indexes.
   The capability and the pattern each compute it once without caching—the same reason as `analyzeSegmentedBroadcast`
   (two places asking the same thing of the same value; caching would add one more path to keep aligned).

### Functional Requirement 2: The 32B Divisibility Criterion

1. **Introduction**

   `removepad.h:22` writes

   ```cpp
   params.src0RepeatStride = last_axis_size * sizeof(T) / 32;
   ```

   with truncating division. When `P × sizeof(T)` is not a multiple of 32, the repeat advances less than a row: **zero errors,
   wrong results**—verbatim the same mechanism as P3's `dst_rpt_stride`. legacy structurally avoids it: it does not read
   the descriptor's strides but recomputes `SizeAlign(x_last_axis_size, 32 / sizeof(T))` itself
   (`remove_pad_api_call.cpp:88`), which is necessarily a multiple.

   This design **reads the descriptor's strides** (that is the real layout; the recomputed value is only 'what it should be'),
   at the cost of blocking the truncation itself.

2. **Input**

   `P`'s `ExprAttr` and the element type's byte width.

3. **Processing**

   Criterion: `P` provably a multiple of `32 / sizeof(T)`. Use the **structural criterion** through `detail::ExpressionAccess::GetTree`,
   not arithmetic proof:

   - The tree is `Integer`: provable when value % factor == 0.
   - The tree is `Mul`: **one** `Integer` factor % factor == 0, **and every other factor is an integer-valued
     node** (`Integer` / `Symbol` / `Add` / `Mul` / `Max` / `Min` / `Abs` / `Ceiling` / `Floor`).
     `Pow` / `Rational` / `Real` / `Log` and all predicate nodes are judged unprovable—`Pow` in this expression set
     also carries division (`x^-1`), and letting it through equals letting through a possibly non-integer factor.
   - Other tree shapes: unprovable.

   **Why not `ProveExpressionsEqual`.** What we want to prove is divisibility, but this API only answers 'are two expressions
   provably equal'. Writing divisibility as equality needs `P == f × Ceiling(P / f)`, and substituting `P = f × Ceiling(Z / f)`
   leaves both sides differing by one layer of `Ceiling(Ceiling(Z / f))`—SymEngine does not fold `ceiling` over
   `ceiling` (its normalization only evaluates when the argument is a `Number`), so **symbolic pitches are uniformly unprovable**,
   and symbolic pitches are exactly the norm under dynamic shapes. The structural criterion passes: `Align(Z, f)` serializes as
   `(f * Ceiling((Z / f)))`, where the `f` in the `Mul` is a literal.
   > **This item was measured, not inferred from code**: the canonical form reported by `af-opt` is
   > `(8 * Ceiling((Rational(1 , 8) * z_size)))` (note the inner layer is `Rational`, not `/`),
   > and `afir-remove-pad-symbolic-pitch.mlir` selected the implementation on this spelling.
   > If that case goes red, it means the structural criterion missed; what to change then is this section, not the case.

4. **Output**

   `true` / `false`. `false` is always unsupported without a diagnostic (the same convention as axis collapse and `buildTransferPlan`:
   an `emitError` here would fail the pass directly, while what is wanted is for this graph not to take the MLIR path).

### Functional Requirement 3: `ascendc.remove_pad_extend` and the Emitter

1. **Introduction**

   The op for `RemovePadExtend` in the target dialect and its hand-written emitter.

2. **Input**

   Two `AscendC_LocalTensor`s `dst` / `src`, and three `AnyType` sizes (SSA values of `index` or `i32`).

3. **Processing**

   Copy the C++ parameter list exactly, omitting nothing: `RemovePadExtend(dst, src, R, P, N)`. All three sizes
   `static_cast<uint64_t>` (the parameters are `const uint64_t`, with values from `index`). The template argument takes the source's element type,
   the same as `printApiExtensionUnary` (same type on both ends; taking the source matches that family's style).

   Extension header `["removepad.h"]`, **no preceding header**: the wrapper's names are `AscendC::GatherMask` /
   `AscendC::GatherMaskParams`, all qualified names, not relying on `utils.h`'s `KernelUtils` /
   `MAX_REPEAT_TIME`. Verbatim identical to both legacy sides' `LoadApiHeaderFiles` (each returning
   `{"removepad.h"}`).

4. **Output**

   One line `RemovePadExtend<float>(v3, v2, static_cast<uint64_t>(c8_idx), ...)` in the kernel text.

## Non-Functional Requirements

### Maintainability

The three-place change pattern for adding an op (one ODS line, one implementation, one bridge registry line) still holds here,
with a fourth place for this op: the target dialect's def + emitter, because it emits an extension wrapper rather than a standard call.
`Ops/Layout.td` is a new file, carrying the design document's 7th family 'layout and transfer transformations'; `Pad` / `Transpose` /
`Ub2ub` will land in the same file later.

`afir.remove_pad` reuses `AFIR_BufferizableUnaryElementwiseOp`. **This does not mean it is elementwise**:
what is reused is the shape contract of 'unary, same dtype on both ends, same logical shape on both ends' and its verifier, which is verbatim identical to elementwise's.
Its differences from elementwise all land in lowering (it does not emit a per-element API and
reads different strides on the two sides), and that layer was always per-implementation.

### Testability

lit is the main entry (see 'Test Case Design'). `ElementTypeMatrixTest` and
`BridgeOperationRegistryTest`'s assertions are registry-driven; the new row enters the tables automatically.

### Portability

No new platform discrimination. `ApiFamily::Shared`'s `checkApiFamily` does not ask for features
(`ElementwiseApiFamily.cpp:82`), so both sides use one implementation.

### Reliability

All 'unprovable' cases fall to unsupported. The only **conditional exemption** is skipping the divisibility criterion when `N == 1`,
with the precondition checked in the same criterion (`N`'s literal being 1), not by comment convention.

### Cross-Feature Impact

Per `docs/guidelines/cross_feature_check.md`, item by item:

| Scenario | Applicability | Analysis |
|---|---|---|
| SuperKernel Python APIs | Not applicable | `super_kernel/` untouched |
| SuperKernel C++/AOT APIs | Not applicable | Same as above, no exported symbol changes |
| Autofuse graph optimization | **Not applicable** | `optimize/` untouched verbatim. Both insertion points, alignment inference, and the unaligned template stay as-is. This requirement only gives the already-produced `RemovePad` nodes an MLIR landing |
| Autofuse Codegen/Backend | **Applicable** | Adds a bridge registration row, an AFIR op, one implementation, and a target dialect op with emitter. legacy codegen's `RemovePadApiCall` untouched; the two paths coexist |
| AscendC API / Runtime interaction | **Applicable** | Emits one new `RemovePadExtend` (internally `GatherMask`) on the V pipeline. It is one call within an op, with no new inter-op dependencies, so `AFIRPipelineSync` needs no change. No new `rt*` / `aclrt*` calls |
| Python/C++ mixed bindings | Not applicable | `compiler/py_module/` untouched |
| Build and packaging | **Applicable (light)** | Two CMakeLists each add a source file, with no change to installation paths, artifact names, or third-party dependencies |
| Tests and coverage | **Applicable** | Four lit cases (two positive, two negative). E2E see 'Test Boundary' |
| Performance and logs | **Applicable (light)** | One O(segment count) criterion per `afir.remove_pad` at build time. Runtime is a net gain (this node's reason to exist is saving MTE3 bandwidth). No new logs |
| Compatibility | Not applicable | No external API, configuration, or artifact layout changes. The MLIR path is still controlled by `AF_ENABLE_MLIR_CODEGEN` |

## Performance

### Build Duration

Per `afir.remove_pad`: one `collapseVectorizedAxes` (same magnitude as elementwise) + O(1)
`ProveExpressionsEqual` + one expression tree traversal. Capability and pattern each compute once, i.e. ×2.
The same magnitude as the broadcast tiers, introducing no new whole-graph traversal.

### Execution Performance

Wiring it up is precisely for execution performance: with a misaligned tail axis, the move-out changes from 'one MTE3 per row' to 'one contiguous transfer'.
This design does not change the source of that benefit nor introduce extra calls—one node, one `RemovePadExtend`, same as legacy.

### Memory and Artifact Size

No new structs, caches, or resident memory. No tmp buffer. The artifact gains one op's TableGen-generated code and one
emitter function, the same magnitude as any existing extension op.

## API Design

### New/Modified API Description

All internal APIs:

- `afir.remove_pad` (an AFIR dialect op, stability tier `internal`).
- `ascendc.remove_pad_extend` (a target dialect op).
- `mlir::ascend::kernel::registerRemovePadImplementations(ImplementationRegistry &, SelectionPolicyRegistry *)`.
- `mlir::ascendc::printOperation(CodeEmitter &, ascendc::RemovePadExtendOp)`.

### API Check Items

| Check item | Sub-item | Involved | Description |
|---|---|---|---|
| API description | Whether API review is needed | No | All internal C++/TableGen |
| API description | Whether supplementary documents are needed | Yes | This document + the operator matrix's MLIR status |
| API compatibility | Whether behavior is compatible | Yes | The legacy path unchanged. The MLIR path previously failed directly on graphs containing it, and now gains one viable route |
| API compatibility | Whether ABI/API is compatible | No | No exported symbol changes |
| API constraints | Whether constraint violations error clearly | Yes | All go through `CapabilitySupport::unsupported`, with reason codes distinguishing `UnsupportedShape` / `UnsupportedType` / `MissingInformation` |
| API tests | Whether standalone API cases are needed | Yes | Four lit cases |

## Software Design

### Key Data Structures

```cpp
// The form of one afir.remove_pad after segmentation. The three sizes each record 'which item of which segment',
// not the materialized values—capability only judges the form and builds no IR; the pattern materializes.
struct RemovePadShape {
  unsigned source = 0;       // VectorPlan::tensors index
  unsigned destination = 0;
  size_t rowSegment = 0;     // The segment R comes from (the innermost segment)
  size_t repeatSegment = 0;  // The segment N comes from; equal to rowSegment means the 'per-element gather' form
  bool rowIsSegmentExtent = true;  // R takes the segment extent (true) or the literal 1 (false)
  afir::ExprAttr pitch;      // P; unused when `repeatCountIsOne`
  bool repeatCountIsOne = false;
};
```

Lifetime: function-local, not entering IR, not crossing passes.

### Key Technologies/Algorithms

Two places already expanded in 'Functional Requirements': the segmentation form classification (O(segment count)) and the 32B divisibility's structural criterion (O(tree size)).

### Flow Design

Main flow: `queryLowering` → `hasCanonicalDescriptors` → `buildTransferPlan` →
`checkApiFamily` → `checkTmpBuffer(false)` → operand partition (1 input, 1 destination) → element types →
`analyzeRemovePad` (axis collapse + form + divisibility) → `supported()`.

Pattern: recompute the same criteria chain → `orderTilesForPlan` → materialize the three sizes → emit one
zero-offset `LocalTensorSubIndexOp` per tile (the local-side offset is always 0, the same criterion as `UnaryElementwise.cpp` /
the broadcast tiers) → one `ascendc.remove_pad_extend` → `replaceOp (the whole destination)`.

Exception flow: any step failing → `notifyMatchFailure`, with dialect conversion rolling back this pattern.
**No rollback cleanup**: this pattern only builds ops and holds no resources.

### Changes to Submodules

| Directory | Change |
|---|---|
| `dialect/AFIR/IR/Ops/Layout.td` | New file, `AFIR_RemovePadOp` |
| `dialect/AFIR/IR/AFIROps.td` | One include line |
| `bridge/AfirBuilder/AfirBuilder.cpp` | One registry row |
| `api/ascendc/include/.../Autofuse/OpVecRemovePad.td` | New file, `AscendC_RemovePadExtendOp` |
| `api/ascendc/include/.../Asc/IR/Ops.td` | One include line |
| `api/ascendc/include/.../Target/Asc/Autofuse/VecRemovePad.h` + `Ops.h` | Emitter declaration + adding to the op list |
| `api/ascendc/lib/Target/AscendC/Autofuse/VecRemovePad.cpp` + `CMakeLists.txt` | Emitter implementation |
| `api/ascendc/lib/Target/AscendC/Translation.cpp` | One op-name line |
| `conversion/AFIRToAscendC/Implementations/RemovePad.{h,cpp}` + `CMakeLists.txt` | New files |
| `conversion/AFIRToAscendC/RegisterAscendCImplementations.cpp` | One registration line |
| `test/lit/conversion/afir-remove-pad*.mlir` | Three files (three positive forms, symbolic pitch, four negative files) |
| `test/ut/bridge/BridgeOperationRegistryTest.cpp` | The production coverage count snapshot 45 → 46, with the list gaining one row |

### Error Handling

#### System Errors

No memory allocation, file, or runtime calls. Expression parse/proof failures are all treated as 'unprovable', neither thrown nor swallowed:
`Result<T>`'s error branch translates directly to `false` / `failure()`.

#### API Errors

The only external surface is `CapabilitySupport`, aggregated by `AFIRSelectImplementation`. When no
implementation supports it, that pass errors and the whole graph does not take the MLIR path.

## Security Check

Per `docs/guidelines/编码红线.md`, item by item:

- **Hard-coded sensitive information**: none. The only added literals are 32 (UB's access granularity) and the extension header names.
- **External input as indexes/lengths/offsets**: segment indexes all come from `collapseVectorizedAxes`'s output; before use
  check `segments.size()` and `strides.size() == tensors.size()`. Tensor indexes are bounds-checked by
  `orderTilesForPlan` before use (it returns `failure()` on out-of-bounds rather than skipping—skipping would misalign tiles with
  tensors).
- **Integer overflow/reversal/division by 0**: the divisibility criterion's `sizeof(T)` comes from the element type's bit width, being 1/2/4;
  the factor `32 / sizeof(T)` is always positive. Literal parsing goes through `getAsInteger` with the return value checked.
  `P × sizeof(T)` is not computed at build time—what is judged is `P % (32 / sizeof(T)) == 0`, equivalent and multiply-free.
- **Resource release/exception branches**: no resources.
- **ABI/API compatibility**: no exported symbol changes.
- **Graph-rewrite equivalence and determinism**: this design does not modify AscGraph. The IR built on the MLIR side depends only on the segment list's order
  (`VectorPlan::segments` outer→inner, deterministic) and tensor indexes, not on any hash container iteration order.
- **runtime/AscendC lifecycles**: the newly emitted `RemovePadExtend` reads src and writes dst, both UB tensors of the same
  kernel, with lifecycles managed by the existing queue/TBuf planning. No new cross-op dependencies,
  so `AFIRPipelineSync` needs no change.

## Compatibility Check

No impact on script arguments, configuration files, installation directories, dynamic library names, Python packages, or historical artifacts. The legacy codegen path
is untouched verbatim.

The existing CPU E2E's generated kernels are **structurally impossible to change**: this requirement modifies no shared code paths, adding only one op,
one implementation, one target dialect def, and a row in a few tables. Graphs without `RemovePad` never reach any of them.
**How this claim is honored is 'run the whole suite all green', not a verbatim diff**—the latter would first require generating a baseline
kernel with the pre-change code (the build directory does not normally keep `kernel.cpp`), and since no shared path changed this round, that effort is disproportionate.
The day a real diff is needed (when shared files like `VectorizedLoops.cpp` / `TransferPlan.cpp` change), a baseline must be produced first.

## Test Design

### Test Boundary

**Entry**: `af-opt --afir-plan-candidate-lowering-pipeline` (lit).
**Exit**: the lowered IR and the kernel text produced by `--afir-aggregate-launch`.
**Stubbing**: none. lit's inputs are hand-written AFIR modules, with descriptors
written following `afir-broadcast-two-segment.mlir`'s shape.

**E2E**: not added this round, and even 'one end-to-end lit' cannot be done. The reason must be stated clearly (list discipline 1),
and this one was verified, not inferred:

`materializeScheduledTileIndices` (`dialect/AFIR/Analysis/TransferPlan.cpp:699`
and `:720`) requires Load / Store's local side to have,
after axis collapse, **exactly one segment whose stride is the literal 1**. Both of `RemovePad`'s real upstreams violate one of these:

- **The padded tile** (the unaligned template path, `Load → Broadcast → RemovePad → Store`): that tile is
  **two segments** (pitch and row length discontinuous), and Load fails immediately.
- **The Load with a non-contiguous tail axis** (the main alignment strategy's insertion point): it has one segment, but that segment's stride is
  `Align(1, 32/sizeof(T))` (8 for f32), **not 1**, also reporting failure.

Neither is solvable by this requirement. The prerequisite is the **per-axis `TransferPlan`** (the 'half right' item in L-7).
So this round's lit is four independent `func`s, not one graph—stated in
the header comment of `test/lit/conversion/afir-remove-pad.mlir`, the same style as the existing
`afir-broadcast-segmented.mlir` / `afir-broadcast-extend-reg-base-unsupported.mlir`. After the per-axis `TransferPlan` lands, add the E2E with the shape
'Load with a non-contiguous tail axis → RemovePad → Store'
(`Data([A,B]) → Load(strides = {1, A}) → RemovePad → Store`, i.e. one transposed read), needing no redesign.

**Another point that must be equally clear**: after wiring up `RemovePad`,
the unaligned-template kind of graph **still** cannot enter MLIR,
because its `broadcast` reports unsupported ('Things Not Done ①'). `RemovePad` is necessary but not sufficient for that path.

### Test Case Design

| Test category | Key test items | Test method | Case type |
|---|---|---|---|
| Function | Two-segment form `[N=4][R=8]`, pitch 16 (64B), compact destination → `RemovePadExtend(8, 16, 4)` | `afir-remove-pad.mlir`'s `remove_pad_two_segment`, with IR + CPP + SELECT | lit |
| Function | Per-element gather: one segment, source stride 8 (32B) → `R == 1`, `N == 4`, `P == 8` | The same file's `remove_pad_gather` | lit |
| Function | Pure copy: one segment, source already contiguous → `N == 1`, with the pitch slot emitting the row length | The same file's `remove_pad_copy` | lit |
| Function | Both sides share one implementation (tier D1): selected on both mem and reg targets | Two SELECT RUN lines in the same file (`Ascend910B1` / `Ascend950DT_950x`) | lit |
| Function | Symbolic pitch `Align(z_size, 8)` passes the divisibility criterion | `afir-remove-pad-symbolic-pitch.mlir` (runs to select only: the symbolic pitch materializes `afir.tiling_param`, and a function carrying it needs workspace / TilingData arguments) | lit |
| Exception | Destination not compact (outer dst stride 16 ≠ inner extent 8) → unsupported | The first file of `afir-remove-pad-unsupported.mlir` | lit |
| Exception | Three segments → unsupported | The second file | lit |
| Exception | Pitch not a 32B multiple (literal 9) → unsupported | The third file | lit |
| Exception | Stride within a row too (inner source stride 8 ≠ 1) → unsupported | The fourth file | lit |
| Compatibility | All existing CPU E2E green (graphs without `RemovePad` never reach the new code) | `check-e2e` | E2E |
| Cross-feature | Every buffer-form op in the bridge whitelist has an implementation; the element type set is not narrower than legacy; the production coverage count | `BridgeOperationRegistryTest` / `ElementTypeMatrixTest`, table-driven | UT |

The four negative files use **counting-style** CHECKs rather than single ones: under `--split-input-file`, if one file is wrongly let through, the total exit code
is still non-zero and a single CHECK still matches, leaving only three of the four files actually testing.

Negatives all use `--split-input-file`, with one cell violating exactly one criterion—otherwise a cell could be rejected by two criteria at once,
and deleting one of them would not turn red (the 'redundant criterion' kind of mutation that does not go red).

### Test Commands

```bash
bash ./mlir-test.sh
```

The four targets `check-ut` / `check-lit` / `check-st` / `check-e2e` all green with exit code 0.

## Acceptance Criteria

1. `bash ./mlir-test.sh` all green.
2. Three new lit files covering the table's nine items, with the four negatives each a separate file using counting-style CHECKs.
3. The existing E2E all green. Graphs without `RemovePad` never reach the new code, so the generated kernels cannot change (see the compatibility check for why no verbatim diff is done).
4. Every conclusion in this document is traceable in the main text to `file:line`.
5. The three 'Things Not Done' state in the document **the cost of letting them through** and **what cases must be added first to accept them**.

---

# Things Not Done (and Why)

### ① Broadcast does not accept padded descriptors — this is P3's blocking mechanism, not an omission

The task description's inference was: 'the reason broadcast's tail-axis 32B alignment invariant has not been violated today is precisely that graphs containing RemovePad
cannot get in', so wiring it up would expose P3. **After checking, this does not hold—what blocks it is something else.**

- The comment and implementation at `unaligned_template.cpp:86` say 'the nodes from broadcast **and before** broadcast
  are normally aligned on the tail axis', and `RemovePad` is inserted **after** broadcast. So in the unaligned template,
  **broadcast itself is still `kAligned`**.
- `kAligned`'s meaning in `SetVectorizedStridesForTensor` (`base_alignment_strategy.cpp:663`): the innermost vectorized axis's stride is still 1, but the
  inner-next stride takes `Align(repeat_inner, 32/sizeof(T))`.
- So when `Z × sizeof(T) % 32 != 0`, the broadcast destination's outer segment stride is `Align(Z, f)` while the inner extent
  is `Z`, and `classifySegments`'s `provablyEqual(outer.strides[dst], inner.extent)`
  (`Broadcast.cpp:334`) **fails immediately**, with this tier reporting unsupported. The reg side's
  `classifyExtendSegments`'s 'both tiles dense' (`Broadcast.cpp:612`) equally fails.
- When `Z × sizeof(T) % 32 == 0`, `Align(Z, f) == Z`, the criteria hold, and that is exactly P3's safe cell.

**Conclusion: P3's block is the 'destination must be dense' criterion, unrelated to whether `RemovePad` is wired up.**
After wiring up `RemovePad`, broadcast graphs with a misaligned tail axis **still** cannot enter MLIR—`RemovePad` has a landing,
but its upstream `broadcast` does not yet. This is not this requirement being unfinished: the correct way to accept that descriptor is what
`classifyExtendSegments`'s comment states—**take `dst_shape`'s last position by stride
(i.e. emit the pitch instead of the row length)**, and emitting that way makes `dst_rpt_stride = pitch × sizeof(T) / 32` always divisible,
so P3's truncation never appears. That is, relaxing the criterion and blocking P3 are **two faces of the same change**; whoever makes that change
must also add that padded positive lit. This document records it here as that change's prerequisite.

### ② No outer loop for segment count > 2

Technically possible (the broadcast tier builds one), but the cost is that dst's start address is no longer guaranteed 32B aligned, and
`GatherMask`'s destination address check fails because of it. Accepting it requires a case of that shape first.

### ③ Three inherited exposures this design does not block

| Exposure | Mechanism | Why not blocked |
|---|---|---|
| `repeatTimes` truncation | The wrapper's parameter is `uint64_t` while `GatherMaskParams::repeatTimes` is `uint16_t` (`kernel_struct_gather.h:69`); `N > 65535` silently wraps | `N` is symbolic (tile size) on real graphs and cannot be judged at build time. 'Unprovable → unsupported' would close the whole tier. Same handling as P6 |
| Counter-mode `mask` exceeding one repeat | When `R` exceeds the elements one repeat covers, the cooperation of `repeatTimes` and `src0RepeatStride` is unverified | Same as above; `R` is also symbolic. **legacy carries the same exposure**, and its CPU E2E all take `s2 = 16` (f32, 64B)—none of `load_removepad_store`'s five shapes exceeded one repeat, the same family as the `[128]` blind-spot class |
| `CheckFuncVecGatherMask`'s destination margin model | The CPU emulator-side check is in `libcpudebug`, reading `dstSize` / `src0Size`, with criteria unreadable from source | Same form as P6: a real hit is a CPU-side hard failure (SIGABRT), not a correctness problem on NPU. If E2E supplementation hits it, measure the formula per P6's method and record it here |
