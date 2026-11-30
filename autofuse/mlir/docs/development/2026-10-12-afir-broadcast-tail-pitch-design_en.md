# Introduction

## Purpose

Make the mem-side segmented broadcast accept **destination tiles whose tail axis carries padding** (the inter-row pitch is padded to 32B while the row is shorter), turning the cells `'afir.broadcast' op has no supported Ascend implementation` in the probe topology slice into ok, while keeping the `FAILED` / `DRIFT` buckets at 0.

Target readers: those modifying `conversion/AFIRToAscendC/Implementations/Broadcast.cpp` and the broadcast capability criteria.

## Scope

**Included**: the window-dense criterion of the mem-side `classifySegments`, the one `Broadcast(...)` call emitted by `SegmentedBroadcastEmitter::emitWindowCall`, and the corresponding lit and CPU E2E.

**Not included**:

- The reg-side `classifyExtendSegments` (it **already** accepts this shape. This round copies its criteria and does not change it).
- Form B (the innermost segment is the broadcast segment) with padding, which the reg side also rejects. This round keeps rejecting it.
- `afir.nddma`, queue binding (T3's `BindingConflict`), and non-queue resource layouts are separate lines.

Involved components: Autofuse Codegen/Backend (the MLIR side) and the test framework. SuperKernel, packaging, and Python APIs are not involved.

# Overall Description

## Software Overview

### Project Introduction

`afir.broadcast` has two tiers in MLIR codegen: when the source is 1 on every vectorized axis, it goes to `Duplicate`; otherwise it goes to segmented broadcast (`broadcast.tensor.segmented`, emitting the `broadcast.h` wrapper `Broadcast(...)`, verbatim the same call as legacy's `BroadcastOneAxis`). Segmented broadcast hands the innermost two segments to one two-segment window call, with outer segments becoming `scf.for`.

This round changes one criterion in whether segmented broadcast **accepts** a shape, plus two arguments of that window call.

### Product Environment Introduction

AscendC source is generated only through `libaihac_codegen.so`, with no new runtime / aclrt calls and no external API changes. The emitted call is still the `broadcast.h` wrapper, which dispatches by dtype itself.

## Software Functions

When the destination tile's tail axis (the innermost vectorized axis) has its inter-row pitch padded to 32B and unequal to the row length, segmented broadcast still accepts it and emits the window call by the **pitch** instead of the row length.

## Design Constraints

- Rejection may only happen at the capability layer. A pattern returning `failure()` becomes `failed to legalize` and a whole-graph hard failure, while the repository treats '`DRIFT` stays 0' as an invariant. The capability and the pattern must ask the same function (`analyzeSegmentedBroadcast` computes each separately without caching, sharing the same criteria).
- AscendC's `Broadcast` wrapper requires the tail axis to be 32B aligned (see item 2 of 'Assumptions and Dependencies').
- No ABI/API changes and no chip type hard-coding.
- On dense layouts, the emitted op must stay **verbatim identical** (this round is a relaxation, not a rewrite of existing behavior).

## Assumptions and Dependencies

1. **The destination's padding bits are don't care.** Basis: when `afir.store` reads this tile, the UB side uses `vectorized_strides` (pitches 8/16) and the GM side uses `strides` (row lengths 5/7/8), skipping padding during row-by-row transfer. The same assumption is already relied on by the existing 'adjacent broadcast segments' tier (`emitBlockCopy` copies padding together, with the comment stating the padding bits are don't care).
2. **The pitch is always an integer multiple of 32B.** Measurements show the second-innermost entry of `vectorized_strides` is always `32 / sizeof(T)` (f32 → 8, f16 → 16). So emitting the call by the pitch **also satisfies** the AscendC wrapper's 32B tail-axis alignment requirement—this is the main reason this scheme is preferable to 'emit by row length and pad alignment another way' (see the record in [[broadcast-32b-tail-invariant]]: violating that invariant is a silent miscalculation, with no codegen-side check).
3. **Under form A, reading the source by the pitch only reads out-of-range elements into the destination's padding bits.** Form A's source has one row (the outer segment's source stride is 0), the row length = the inner segment's extent, and its resource is allocated 32B aligned, so reading a full pitch stays within that resource. The extra elements read are written into the destination's padding bits, which are don't care. **To confirm**: if the source tile shares one non-queue resource with other members and is laid out adjacently, these elements read the neighbor's data—still not affecting correctness (landing only in don't-care bits), but no longer 'reading its own padding'. This round accepts it as 'correctness unaffected' and states this reasoning in the code comment.

# Requirement Analysis and Design

## Overall Introduction

The data flow is unchanged: `collapseVectorizedAxes` produces segments → `classifySegments` judges the shape → `materializeVectorizedSegments` turns segments outside the window into loops → `SegmentedBroadcastEmitter` emits the call.

This round only changes, inside `classifySegments`, the 'destination is dense within the window' item from an **equality requirement** into **taking the pitch**, and carries the pitch to `emitWindowCall`.

## Functional Requirements

### Functional Requirement 1: Change the Window-Dense Criterion to Take the Pitch

1. **Introduction**

   The original criterion requires the inner segment's destination stride to be 1 **and** the outer segment's destination stride to equal the inner segment's extent (dense). The second half fails when the tail axis has padding, so the whole shape was rejected. Change to: the outer segment's destination stride is the **pitch** `P`. When `P` is provably equal to the inner segment's extent, the behavior is completely unchanged; when not equal, record `P`, and **accept only under form A (the innermost segment is not the broadcast segment)**.

2. **Input**

   `afir::VectorPlan` (the result of `collapseVectorizedAxes`), with at least 2 segments. The key inputs are `plan.segments[count-2].strides[destination]` (the pitch) and `plan.segments[count-1].extent` (the row length).

3. **Processing**

   - The inner segment's destination stride must still be provably 1 (not relaxed: it states 'contiguous within one row').
   - Take `P = outer.strides[destination]`. If `provablyEqual(P, inner.extent)` holds → dense, leaving `pitch` empty.
   - If not → there is real padding: if `broadcastIsInner` (form B), return `failure()` (the caller turns it into unsupported and the whole graph falls back); otherwise record `shape.pitch = P`.
   - When equality cannot be proven, take the 'not equal' path (the conservative direction: either reject or emit by the pitch—neither computes wrongly).

4. **Output**

   `BroadcastSegmentation` gains one `pitch` field (an `ExprAttr`; empty means dense). The capability and the pattern get the same result.

### Functional Requirement 2: Emit the Window Call by the Pitch

1. **Introduction**

   Form A's call is `Broadcast(dst, src, 1, Z, 0, K, Z, 0, tmp)`, where `Z` is the inner segment's extent and `K` the outer segment's extent. With padding, replace both `Z`s with the pitch `P`.

2. **Input**

   `shape_.pitch` (empty means keep using `extentOf(count - 1)`).

3. **Processing**

   When `pitch` is non-empty, materialize `P` with `afir::materializeStrideValue` and replace `src_k` and `dst_k`. The two must be replaced together: the wrapper requires `srcShape[i] == dstShape[i]`, and replacing only one side misses the overload. In the wrapper, `dst_k` doubles as both the row length and the pitch (`BroadcastFirstDim`'s `dst_inner_offset`), so after replacing with the pitch, rows land at `0, P, 2P, …`, exactly the real padded layout.

   **Do not add tail-block correction to `P`**: the tail block only shortens the last pass's row length and does not change the pitch, and `P` here serves as the pitch. This is the same rule as the reg side's 'only the outermost segment carries tail-block correction'.

3. **Output**

   One `ascendc.broadcast_dim3`, verbatim identical to before when dense. The outer broadcast segment's whole-block copy (`emitBlockCopy`) is **unchanged**—it already takes the destination stride, which is already the correct pitch.

## Non-Functional Requirements

### Maintainability

The criterion is **shaped identically with the same rationale** as the `shape.pitch` part of the reg-side `classifyExtendSegments`, with the two comments referencing each other. One new field (`BroadcastSegmentation::pitch`), no new abstractions.

### Testability

lit pins the lowering artifact (whether the pitch or the row length is emitted), CPU E2E gives numerical evidence, and the probe measures the usable surface. The padded form B cell keeps being rejected by capability, with a negative lit pinning that rejection.

### Portability

No new platform judgments. The mem side and the reg side each keep their own criterion functions.

### Reliability

The only new branch is 'padding + form B' → `failure()`, going through the existing unsupported fallback path, with no resource allocation and no lifecycle change.

### Cross-Feature Impact

Per `docs/guidelines/cross_feature_check.md`, item by item:

| Scenario | Applicability | Analysis |
|------|--------|----------|
| SuperKernel Python APIs | Not applicable | `super_kernel/` untouched |
| SuperKernel C++/AOT APIs | Not applicable | No change to external symbols or dynamic library behavior |
| Autofuse graph optimization | Not applicable | No change to the ASCIR graph structure or pass timings. Descriptors are read-only |
| Autofuse Codegen/Backend | **Applicable** | Changes the segmented broadcast acceptance criterion and two arguments of one window call. Artifacts on dense layouts stay verbatim identical, and a batch of padded shapes becomes accepted |
| AscendC API / Runtime interaction | **Applicable** | Still emits the `broadcast.h` wrapper, adding no runtime calls. Emitting by the pitch **satisfies** the wrapper's 32B tail-axis alignment requirement |
| Python/C++ mixed bindings | Not applicable | `py_module/` untouched |
| Build and packaging | Not applicable | No change to CMake / build.sh / artifact layouts (the new E2E cells only touch `test/e2e/cpu/cases/*/CMakeLists.txt`) |
| Tests and coverage | **Applicable** | Adds lit (positive + form B rejection negative) and CPU E2E cells |
| Performance and logs | **Applicable** | See below. One more symbolic comparison in the criterion. No new logs |
| Compatibility | Not applicable | No external API, configuration, or artifact naming changes |

## Performance

### Build Duration

`classifySegments` runs one more `provablyEqual` (pitch vs row length) per `afir.broadcast`. Identical text short-circuits first, and most cases are literal-to-literal, avoiding SymEngine round trips. The original criterion already called the same `provablyEqual` once, so the net increase is about 0.

### Execution Performance

With padding, the emitted `Broadcast` processes elements from the row length to the pitch (f32 row length 5 → 8, f16 row length 8 → 16), computing at most `32B - 1` extra elements per row, landing in don't-care bits. The comparison is the previous whole-graph legacy fallback, not 'a faster MLIR implementation'. On the same shape, legacy also emits whole-block aligned calls.

### Memory and Artifact Size

`BroadcastSegmentation` gains one `ExprAttr` (on the stack, freed when the analysis ends). No resident memory and no artifact size change.

## API Design

### New/Modified API Description

No external APIs. Within the file: `BroadcastSegmentation` gains `afir::ExprAttr pitch` (empty = dense).

### API Check Items

| Check item | Sub-item | Involved | Description |
|--------|----------|----------|------|
| API description | Whether API review is needed | No | No external APIs |
| API description | Whether supplementary documents are needed | Yes | This document + code comments |
| API compatibility | Whether behavior is compatible | Yes | Dense-layout artifacts verbatim identical. Padded shapes change from rejection to support |
| API compatibility | Whether ABI/API is compatible | No | Not involved |
| API constraints | Whether constraint violations error clearly | Yes | Padded form B goes through capability unsupported and whole-graph fallback |
| API tests | Whether standalone API cases are needed | Yes | lit positive + negative cases, and CPU E2E numerics |

## Software Design

### Key Data Structures

`BroadcastSegmentation::pitch` (`afir::ExprAttr`): the destination step from one row to the next within the window. Empty means equal to the row length (dense); non-empty means real padding and the window call must be emitted by it. The lifetime follows the return value of `classifySegments`, owned by the caller.

### Key Technologies/Algorithms

`P = segments[count-2].strides[destination]` and `Z = segments[count-1].extent`. If `provablyEqual(P, Z)` is true, it is dense. The criterion complexity is unchanged (one symbolic comparison).

### Flow Design

The main flow is in functional requirements 1 and 2. Exception flow: padded form B → `failure()` → capability unsupported → whole-graph legacy fallback. No rollback or cleanup needed (the analysis stage builds no IR; the criteria pass before `emitWindowCall` builds IR).

### Changes to Submodules

- `conversion/AFIRToAscendC/Implementations/Broadcast.cpp`: `BroadcastSegmentation` gains a field; the window criterion of `classifySegments`; `SegmentedBroadcastEmitter::emitWindowCall`.
- `test/lit/conversion/`: adds the positive case and the form B negative case.
- `test/e2e/cpu/cases/load_broadcast_segmented_store/` (and cascade cases): adds padded shape cells.

### Error Handling

#### System Errors

`materializeStrideValue` failing to materialize the pitch → `failure()`. It runs inside `emitWindowCall`, where the criteria have already passed, so this is 'should be materializable but was not'—reported as a match failure per the existing style, without swallowing.

#### API Errors

No external error codes. Capability shortfalls go through the `CapabilityShortfall` marker to fallback, with the criterion name in the diagnostic.

## Security Check

Per `docs/guidelines/编码红线.md`:

- **Sensitive information / public network addresses / chip type hard-coding**: none added. Comments and stable ids contain no chip names.
- **External input as indexes, lengths, offsets**: the pitch comes from the schedule-provided descriptor, not user input. It serves as a length argument of `Broadcast`, and 'it is always an integer multiple of 32B and no smaller than the row length' is carried by the invariant other than `provablyEqual` in items 2 and 3 of 'Assumptions and Dependencies'—**no runtime validation is added this round, because symbolic expressions cannot prove inequalities at build time**. This matches the existing reg side.
- **Integer overflow / reversal / division by 0**: no new arithmetic. The pitch is an existing expression.
- **Resource release / exception branches**: no resource allocation.
- **ABI/API compatibility**: not involved.
- **Graph-rewrite equivalence and determinism**: the criterion is a pure function of the descriptor, with no randomness and no hash-ordered traversal. The same input always gives the same answer.
- **runtime / AscendC lifecycles**: no new calls. The emitted wrapper is the same one as before.

## Compatibility Check

No impact on script arguments, configuration files, installation directories, dynamic libraries, Python packages, old artifacts, or user code. The kernel text generated on dense layouts stays verbatim identical (guaranteed by the existing lit cases).

## Test Design

### Test Boundary

Entries: `af-opt --afir-plan-candidate-lowering-pipeline` (lit), `check-e2e-cpu-*` (numerics), and `af-capability-probe --topo` (usable surface). Exits: the generated AscendC text and the CPU emulator's output buffers. No stubs.

### Test Case Design

| Test category | Key test items | Test method | Case type |
|----------|------------|----------|----------|
| Function | Padded form A: the window call's `src_k` / `dst_k` emit the pitch | lit pins `broadcast_dim3`'s arguments | lit |
| Function | Padded form A numerically correct (including padding bits not read back) | CPU E2E, with the output initialized to sentinels | E2E |
| Compatibility | Dense-layout artifacts verbatim identical | All existing lit green | lit |
| Exception | Padded form B still rejected with whole-graph fallback | lit negative + the probe cell still unsupported | lit |
| Cross-feature | Cascade graphs (broadcast results into downstream computation) usable on padded shapes | Existing cascade E2E adds cells | E2E |
| Performance | No obvious build duration change | Probe timing comparison over 112 graphs | Manual verification |

Mutation verification (per [[mutation-not-red-triage]]): changing the criterion back to the equality requirement must turn the positive lit red; deleting the form B rejection must turn the negative lit red. The negative cell violates exactly one criterion, using `--split-input-file` with counting-style CHECKs.

### Test Commands

```bash
make -C build af-opt -j 6
bash ./mlir-test.sh
make -C build af-capability-probe -j 6
```

## Acceptance Criteria

1. The probe `--topo`'s `FAILED` and `DRIFT` buckets stay 0.
2. The padded form A cells change from `capability: no implementation` to ok; the padded form B cells remain capability fallback with the reason stated.
3. `bash ./mlir-test.sh` all four targets green.
4. New lit (positive + negative, with the mutation verification conclusions written into the file header) and CPU E2E cells (outputs initialized with sentinels).
5. The kernel text generated on dense layouts unchanged.

# Measured Results (2026-10-12)

## Probe `--topo` (112 graphs)

`FAILED` 0 and `DRIFT` 0, keeping both invariants. By topology:

| Topology | Before ok / no-impl | After ok / no-impl |
|------|-------------------|-------------------|
| T1 `brc → store` | 4 / 6 | **8 / 2** |
| T2 `brc → abs` | 4 / 6 | **8 / 2** |
| T5 `brc` as fork point | 4 / 6 | **8 / 2** |
| T6 `brc → cast` | 4 / 6 | **8 / 2** |
| T7 | 4 / 6 | **8 / 2** |
| T4 two-step broadcast | 1 / 1 | **2 / 0** |
| T3 `brc` as binary operand | 2 / 8 | 2 / 8 (**unchanged**, see below) |

The remaining 2 cells per topology are `[2,3,5,1] → [2,3,5,7]` (`inner=brc`, padded form B), which keep being rejected by
capability with whole-graph fallback per the design.

## One Earlier Judgment Was Wrong: The Tail-Axis Quadrant Is **Not** T3's Upstream

> Current implementation update: queue members of different tensor IDs are packed by their own aligned physical sizes, allowing different layouts.
> The bridge no longer requires independent members' full tensor views to be identical. Resource attribute conflicts, illegal member descriptors,
> and incompatible duplicate views of the same tensor are still rejected. The rejection records below are pre-fix observations. Lifting that restriction does not mean
> in-tile inline broadcast is supported, nor that all candidates of a whole graph can pass.

The brief written when taking the task said 'T3's 6 cells are downstream of the tail-axis quadrant, and accepting it unlocks them'. **Measurement disproved it**:
after accepting, none of T3's 6 cells moved. They are stuck at an earlier gate—

```
UnsupportedOperation: node 'load0' result resource domain queue buffer_id=0 reuse_id=0
carries a broadcast tile and a full-shape tile on one resource
```

i.e. the resource criterion 'one queue carrying both a broadcast tile and a full-shape tile' (a naming rejection introduced on 2026-10-12 by
the `42337250` line). Accepting T3 requires resolving it first, unrelated to this document's criterion.

## Known Imperfection

With padded form A, the window's inner segment extent is still materialized by `materializeVectorizedSegments`, and after the call
changes to the pitch nobody uses it, so the generated kernel gains one `constexpr uint32_t c8_idx = 8;`.
It is `constexpr` with no runtime cost. **Removing it is out of this round's scope**: that would change
`materializeVectorizedSegments`' contract (it materializes every window segment's extent by definition), a larger change surface
than the requirement asks.

## Acceptance

1. Probe `FAILED` / `DRIFT` both 0 ✓
2. Padded form A changed from `capability: no implementation` to ok (5 topologies each +4 cells, T4 +1 cell);
   padded form B still falls back with the reason stated ✓
3. `bash ./mlir-test.sh` all four targets green, lit **195/195** ✓
4. New lit `afir-broadcast-tail-pitch.mlir` (including the measured conclusions of the three mutation verifications),
   the negative case `afir-broadcast-unsupported.mlir` with its second file changed to padded form B,
   and CPU E2E `load_broadcast_segmented_store_1x5` (`[1,5] → [33,5]`, with the output initialized to the `-999` sentinel) ✓
5. Dense-layout artifacts unchanged (all existing lit and E2E green) ✓
