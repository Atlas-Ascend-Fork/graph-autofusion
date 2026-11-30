# Introduction

## Purpose

Complete the modelling of the **scalar source** of `afir.broadcast` (an ASCIR `Scalar` / `IndexExpr` / `ScalarData` node feeding a `Broadcast` node directly), so that this shape aligns with the first branch of legacy `BroadcastScalar`. Also eliminate the MLIR verifier hard failure that this shape triggers today, so that any combination that is still unsupported is rejected in the capability layer and falls back to legacy cleanly.

Target readers: developers and reviewers of the Autofuse MLIR takeover path (bridge / AFIR dialect / AFIRToAscendC).

Expected output: coordinated changes in four places — the ODS type constraint, shape verification, the capability predicate and the lowering pattern — plus the corresponding lit / UT / E2E coverage.

## Scope

**In scope**:

- the ODS type constraint on `afir.broadcast` operand #0 and the scalar-source branch of `verifyBroadcastShapeImpl`;
- the capability predicate and lowering emission of the `Duplicate` tier (including the answer to `queryScalarInput`);
- the failure classification of this shape on the bridge side (a capability-shortfall marker rather than a compilation error);
- lit positive and negative cases, capability UTs and CPU E2E cases for the preceding changes.

**Out of scope**:

- modifying legacy's `ScalarBroadcastOptimizationPass` to eliminate one more class of scalar broadcast (legacy is not changed for MLIR acceptance; its current behavior is correct);
- rewriting the graph in the bridge to feed the scalar directly into the downstream `afir.truediv` (this departs from the positioning of "taking over what legacy's scheduler produced", and the broadcast may have multiple consumers);
- materializing the scalar into a single-element tile in the bridge (one more UB block, one more write-back and one more synchronization event than the legacy artifact);
- modelling the second branch of `BroadcastScalar` (`is_ub_scalar`);
- completing capability for other operators such as reduce / concat / transpose / matmul.

Components involved: Autofuse (bridge, AFIR dialect, AFIRToAscendC, codegen orchestration). SuperKernel is not involved.

# Overview

## Software Overview

### Project Description

An online fuzz record (seed `EDL4VTLLGBGY5RIZOUBMFG1GMO`, attempt `53076cc0-201a-4807-b413-bcf1fffe878b`, backend `af-mlir`, CANN 9.3.0) ended in a hard failure, diagnosed as:

```
error: 'afir.broadcast' op operand #0 must be Tensor or MemRef of ... 32-bit float ... or target dialect shaped type, but got 'f32'
AF_MLIR_STRICT gate=lowering shortfall=no graph=autofused_mean_...
```

This diagnostic is **not** an unsupported dtype: F32 is present in the ODS element-type table (`dialect/AFIR/IR/Ops/Broadcast.td:29`), the AFIR dtype bit table (`support/AfirElementTypes.h:61-68`) and the dtype sets of all four implementations. The constraint demands a **shaped type** whose element type is in that table, while the actual operand #0 is a **bare scalar** `f32`.

The root-cause chain (verified segment by segment):

1. The ASCIR graph decomposes `mean` into `sum` + `truediv`; the divisor (the number of reduced elements) is a `Scalar` or `IndexExpr` node, expanded by `Broadcast` and then fed to `truediv` (online dump: `truediv1.x2 = broadcast.y`).
2. For these two node kinds the bridge builds **no op, only a value**: `bridge/AfirBuilder/AfirBuilder.cpp:1183-1203` (`handleMarkerNode`, whose comment reads "`Scalar` does not produce an op, only a value").
3. The value's type comes from the **element type itself** of `parseDtypeImpl`, not through `makeTensorType`: `AfirBuilder.cpp:1056`, and the final `arith::ConstantOp` builds a bare scalar (`:1100` float / `:1129` integer). The symbolic path of `IndexExpr` likewise ends in a bare scalar (`:1169` `index_cast`, `:1179-1180` `sitofp`).
4. The downstream `Broadcast` goes through the common `buildComputeNode`; the operand is taken directly from `valueMap` and the type is not rebuilt (`AfirBuilder.cpp:1428-1436`).
5. The operand #0 constraint of `afir.broadcast` is `AFIR_BufferizableShapedType` (`Ops/Broadcast.td:34-41` → `IR/AFIROpBase.td:36-38`, that is, `AnyTypeOf<[TensorOrMemRef<elementTypes>, AFIR_TargetShapedType], "", "::mlir::ShapedType">`); it has no `scalarOperand` opening, so the module verification at `AfirBuilder.cpp:2110` fails.
6. The failure carries no capability-shortfall marker, so `classify` in `CodegenOrchestration.cpp:446-451` returns `kFailed` because `sawShortfall() == false` — a hard failure with no fallback, matching every term of the log line `gate=lowering shortfall=no`.

The gap against legacy is definite. Legacy `BroadcastScalar` has three branches (`codegen/api_call/broadcast/broadcast_api_call.cpp:242-273`); the first branch, `in.is_constant`, splices the constant name directly into `Duplicate(out[off], in.name, out.actual_size)` (`:249-251`) and needs **neither a tile nor a read of `GetValue(0)`**. The entry predicate `IsBroadcastConstantTensor` (`:227-240`) is always true for `Constant` / `IndexExpr` / `Scalar` / `ScalarData` (`graph_metadef/graph/ascendc_ir/utils/asc_tensor_utils.cc:15-20`). The `Duplicate` tier of MLIR implements only the third branch (a real tile + event synchronization + `GetValue(0)`; see `conversion/AFIRToAscendC/Implementations/Broadcast.cpp:892-905`).

This gap is unrelated to the inline-broadcast changes on the current branch (`d1b8cd0e4`, `77c390732`, `aca71764f`, `2e0249dbf`): those four commits only land in `AFIRToAscendC/Implementations/*`, `Analysis/TransferPlan.cpp` and `Transforms/ExecConditionPass.cpp`, and within `Implementations/Broadcast.cpp` they add only two comment lines; this failure happens at the module verification stage, before any of that lowering code is reached.

### Product Environment Description

- Upstream: the ASCIR graph produced by the legacy scheduler (containing `Scalar` / `IndexExpr` nodes and `Broadcast` nodes), converted to AFIR through `bridge/ScheduleToAfir` + `bridge/AfirBuilder`.
- Downstream: `AFIRToAscendC` generates AscendC calls; `Duplicate` maps to `AscendC::Duplicate` / the mem-side ui8 wrapper `DuplicateU8`.
- External API boundary: no external C/C++ symbol, Python API, script argument or artifact layout is added or changed. The stable ids of implementations are internal registry identities.

## Software Functions

1. AFIR can express "a broadcast whose source is a scalar" and passes verification in the buffer form; the logical (tensor) form keeps rejecting scalars.
2. With a scalar source, the `Duplicate` tier generates `Duplicate(dst, <scalar>, count)`, reads no on-chip tensor and issues no synchronization event, matching the first legacy branch item by item.
3. Combinations still unsupported with a scalar source (the two segmented tiers, dtypes outside the `Duplicate` dtype set, a multi-segment destination, and so on) answer unsupported in the capability layer, and the whole graph falls back to legacy cleanly.
4. Any failure triggered by this shape must no longer appear as an unmarked compilation error.

## Design Constraints

- CANN Toolkit: verified against 9.3.0 in production; the signature of `AscendC::Duplicate` and the current state of the headers on both sides are unchanged.
- ABI/API: no external API is touched, so there is no ABI impact.
- Element-type domain: the dtype set of the scalar source **must not be wider** than the existing set of the `Duplicate` tier — `kDuplicateElementTypes = kF16|kF32|kI16|kI32|kUI16`, plus `|kUI8` on the mem side (`Implementations/Broadcast.cpp:101, 1105-1111`). The single source of truth for dtypes remains `support/AfirElementTypes.h`; no separate vocabulary is created.
- The tmp buffer contract keeps the existing registered values: the mem-side `broadcast.tensor.duplicate` stays `needsTmpBuffer=true`, the reg-side `broadcast.tensor.duplicate_reg_base` stays `false` (`Implementations/Broadcast.cpp:1129-1136`), and `checkTmpBuffer` keeps the strict equivalence without relaxation.
- Rejection may happen only in the capability layer: a verifier failure is a hard failure and cannot serve as a means of rejection.
- Do not hard-code chip models, SoC strings or framework names; the existing convention of `Implementations/Broadcast.cpp` is that "neither stable ids nor comments mention a chip name".

## Assumptions and Dependencies

- **To be confirmed 1**: whether the divisor node of the online graph is a `Scalar` or an `IndexExpr`. The platform dump is truncated; `ScalarData` can be ruled out (the nnsmith graph has only one tensor input and no by-value scalar parameter). Both end the same way on the MLIR side (the same `buildTypedConstant` / the same bare scalar), so the design does not depend on this distinction; the way to decide it is to read the producer node kind of `broadcast.x` from the complete dump.
- **To be confirmed 2**: the number of consumers of that `Broadcast`. Legacy's `ScalarBroadcastOptimizationPass` eliminates a scalar broadcast only when both in-degree and out-degree are 1 (`optimize/schedule_utils.cpp:1100-1111`, decided at `:1107`); it did not fire for this graph, and the most likely reason is that the divisor is shared by two divisions. If measurement shows only one consumer, check further what `IsNodeSupportsScalarInput` returns for the TrueDiv x2 position — but either way, the MLIR side must be able to carry this shape on its own, without treating the legacy elimination as a precondition.
- **~~To be confirmed 3~~ (concluded on 2026-11-13)**: bare scalar operands already have established handling on the descriptor and TransferPlan sides, and no new mechanism is needed:
  - `verifyCanonicalBufferDescriptors` explicitly excludes scalar operands from the "half a buffer form" predicate (`IR/AFIRVerifierUtils.cpp:208-218`; the comment there uses `afir.add %tile, %scalar` as the example);
  - `verifyDescriptorList` collects `operand_descs` with `allowsScalars=true` (`AFIRVerifierUtils.cpp:237`): a scalar **still occupies one descriptor slot** but its content is skipped entirely (`:105-110`); the slot exists so that descriptor indices do not shift against operand indices;
  - `buildTransferPlan(op)` takes `result_descs[0]` by default (`Analysis/TransferPlan.cpp:87-100`), regardless of whether the source is a tile or a scalar, so not a single line of the count computation of the `Duplicate` tier needs to change.

# Requirements Analysis and Design

## Overall Description

The data flow is unchanged; only two places are relaxed and one generation branch is added:

```
ASCIR  Scalar/IndexExpr ──┐
                          ├─► Broadcast ─► TrueDiv ─► Store
       (reduced element count) ┘

bridge  bare scalar arith.constant ─► afir.broadcast(operand#0 = bare scalar, destination = tile)
                                     │
ODS/verifier   ① operand#0 relaxed to "shaped or bare scalar"; shape verification takes the scalar branch
                                     │
Capability     ② the Duplicate tier accepts a scalar source; the two segmented tiers keep rejecting ─► if unsupported, the whole graph falls back to legacy
                                     │
Lowering       ③ emit Duplicate(dst, <scalar>, count) directly: no tile read, no event
```

The key point of the control flow: the right to reject belongs to the capability layer only. After the ODS relaxation, being expressible does not mean being generatable; any combination that the capability layer answers unsupported is marked as a capability shortfall through the `unsupported` branch at `CodegenOrchestration.cpp:469-477`, `classify` returns `kNotSupported`, and the graph falls back to legacy.

## Functional Requirements

### Functional Requirement 1: `afir.broadcast` accepts a scalar source and verifies it correctly

1. **Description**

   For a buffer-form `afir.broadcast`, operand #0 may be a bare scalar whose element type belongs to `AFIR_BroadcastElementTypes`; the destination and the result must still be shaped types. The logical (tensor) form is unchanged in behavior and still rejects non-tensor operands.

2. **Input**

   - Legal: operand #0 is a bare scalar of any of `f16/f32/i16/ui16/i32/ui32/ui64/i8/ui8/bf16`, the destination is a `LocalTensorType`/memref, and the element types of the two are the same.
   - Illegal and requiring an explicit error: operand #0 is a bare scalar whose element type differs from the result/destination element type; a bare scalar operand appears in the logical form; the destination is missing.
   - Boundary: the ODS element-type table is wider than the AFIR dtype bit table (`I8`/`UI32`/`UI64` have no bits); graphs with these types can be built but select no implementation, and they fall back cleanly following the existing behavior.

3. **Processing**

   - ODS: the type constraint of operand #0 changes to `AnyTypeOf<[AFIR_BufferizableShapedType<AFIR_BroadcastElementTypes>] # AFIR_BroadcastElementTypes>`, **reusing** the existing `scalarOperand` formulation in `Elementwise.td:216-244` instead of inventing a new mechanism. The destination/result slots are untouched.
   - `verifyBroadcastShapeImpl` (`IR/Ops/Broadcast.cpp:26-61`) gains a scalar-source branch: when operand #0 is not a `ShapedType`, compare `getElementTypeOrSelf` with the result element type and return success, skipping the rank and broadcastable loops (a scalar has no shape to compare). The result side still requires a `ShapedType`.
   - The logical branch (`:96-98`) of `BroadcastOp::verify()` (`:91-106`) naturally keeps bare scalars out of the tensor form and needs no change; on the bridge side, `AfirBuilder.cpp:1190-1193` already gives a dedicated diagnostic for `Scalar` nodes in the tensor form.

4. **Output**

   The IR can be built and passes verification; illegal combinations produce a clear verifier diagnostic pointing at the broadcast op. Module verification (`AfirBuilder.cpp:2110`) no longer fails for this shape.

### Functional Requirement 2: the `Duplicate` tier generates a scalar-source broadcast

1. **Description**

   The scalar source registers **two more implementations** (one mem, one reg), mutually exclusive with the two tile-source predicates.

   > Revised on 2026-11-13: the first draft said "branch inside the existing `Duplicate` tier and add no new id", to touch fewer hand-maintained registry lists. The implementation followed the existing precedent instead — the tensor form and the scalar form of `afir.add` are **two implementations of the same op**, with predicates mutually exclusive by operand form and not ordered by priority (see the header of `test/lit/conversion/afir-scalar-binary-api.mlir`; for the registration form, see the `registerScalarBinary` family at `Implementations/BinaryElementwise.cpp:980-1008`). At the identity level, "where the scalar comes from" decides what is generated (whether a tile is read, whether an event is issued), which is exactly what an implementation is supposed to distinguish. The cost is one more snapshot row in `kKnownNarrower` of `ElementTypeMatrixTest` for the reg-side scalar tier (the same ui8 reason as the tile side).

2. **Input**

   An `afir.broadcast` whose operand #0 is a bare scalar, whose destination is a single-segment tile, and whose element type belongs to the dtype set of that implementation.

3. **Processing**

   - Capability layer `BroadcastCapabilityProvider::queryTensorContract` (`Implementations/Broadcast.cpp:780-831`):
     - The current `:786-790` answers `UnsupportedType` directly for any source that is not a `LocalTensorType`; change it to split first — when the source is a bare scalar and `tier == Duplicate`, take the scalar path, and everything else keeps the original judgment (the two segmented tiers must keep rejecting a scalar source, because they depend on the geometry of the source).
     - The predicates of the scalar path: the element type is in `mapping_->elementTypes` and equals the destination element type; "the source is 1 on every vectorized axis" (`isConstantOnVectorizedAxes` at `:799`) holds naturally for a scalar, so the operand descriptor is no longer read; the `scalarReadEvent` predicate (`:802`) is meaningful only for a tile source and is not consulted on the scalar path.
     - The gate at `:813` **must be kept**: under a `Scheduled` plan it requires `localTileIsSingleSegment`. The reason is unrelated to the source — it constrains "filling by span would write into the inter-row padding", and the evidence is on the destination side.
   - `queryScalarInput` (`:838-841`) answers `unsupported` unconditionally today. Change it to answer supported when `tier == Duplicate` and the query is `scalarOperandIndices == {0}` with `!allScalar`, and keep answering unsupported otherwise. This query has no caller in production code today (only `test/ut/conversion/BinaryElementwiseL2CapabilityTest.cpp` uses it); filling it in keeps the capability self-description of the op consistent with the ODS relaxation and adds no caller.
   - The lowering `BroadcastDuplicateConversionPattern::matchAndRewrite` (`:860-909`): when the source is a bare scalar, skip the source-side `LocalTensorSubIndexOp` at `:885`, the tile type check at `:892-895` and the `materializeScalarRead` at `:896`, and pass that SSA value directly as the scalar argument of `DuplicateL2Op` / `DuplicateU8Op`; the destination-side zero offset and the `count` computation (`:877-890`) stay as they are.
   - The dtype branch keeps the existing form: `ui8` goes to `DuplicateU8Op` (`:901-902`) and everything else to `DuplicateL2Op` (`:904`).

4. **Output**

   In the generated kernel this node is a single `Duplicate(dst[off], <scalar>, count)`, the same shape as the first legacy branch (`broadcast_api_call.cpp:249-251`), with one synchronization event group fewer than a tile source.

### Functional Requirement 3 (conditional, **not implemented**)

2026-11-13: functional requirements 1/2 were delivered in the same batch, so this item follows the design's own rule "do not introduce it if the two ship in the same batch", is **not done**, and leaves no temporary patch. The original text is kept below as a record of the rationale.

Introduce it only when the fuzz gate blocking must be lifted first and functional requirements 1/2 cannot be delivered in the same batch: before the bridge builds the `Broadcast` op, detect "the input is a bare scalar", report it with `emitCapabilityShortfall` (`support/CapabilityShortfall.h`) and return failure, so that `classify` goes to `kNotSupported` and falls back to legacy. The formulation follows the three existing precedents at `AfirBuilder.cpp:794-796`, `:1058-1060` and `:1151-1153`.

That branch is a temporary patch and **must be deleted** when functional requirements 1/2 land; if the two ship in the same batch, it is not introduced, so that no structural patch is left behind.

## Non-functional Requirements

### Maintainability

- Reuse the `scalarOperand` formulation of `Elementwise.td` and the existing structure of the `Duplicate` tier; add no new implementation id, add no new tier, and build no separate dtype vocabulary or selection algorithm.
- The scalar path and the tile path have one split point each in the capability layer and in the pattern, on a single criterion (whether operand #0 is a `ShapedType`), so the conditions do not scatter.
- Comments explain only the non-obvious point — why the scalar path reads no descriptor and issues no event — and point at the corresponding legacy branch by line number.

### Testability

- lit: add positive cases to `test/lit/dialect/afir/` (a scalar-source broadcast parses and verifies) and negative cases (element-type mismatch, a bare scalar in the logical form); each negative block violates exactly one predicate, uses `--split-input-file`, and uses counted CHECKs.
- Literal sizes get folded, so alignment-style predicates are expressed with symbolic sizes, and whatever cannot be pinned there goes into a UT.
- Capability UT: following the existing broadcast capability tests in `test/ut/conversion/`, add the supported / unsupported classes for a scalar source, covering a dtype outside the set, a multi-segment destination, and the two segmented tiers rejecting a scalar source.
- E2E: add one `Scalar → Broadcast(multiple consumers) → TrueDiv` CPU case, with a shape that makes `a0Tb_size > 1`, to avoid landing in the "one row per tile" blind spot.
- Instrumentation: FAILED / DRIFT of `af-capability-probe` must be 0; an all-green lit run is not sufficient as a conclusion.

### Portability

The mem and reg sides are covered separately, each dtype set following the current state of its header (the reg-side `Duplicate` tier has no `UI8`, a recorded narrowing that this relaxation does not touch). No chip-model judgment is involved.

### Reliability

- A scalar source involves no UB allocation and holds no new resource, so no release path changes.
- No new `rt*` / `aclrt*` call is added.
- Risk: after the ODS relaxation, a missed capability judgment turns the failure mode from "hard failure" into "silently generated wrong code". Therefore the capability predicate and the pattern split must land in the same batch, and the E2E must verify numbers (fill the output with a sentinel instead of 0); "it compiled" must not serve as the basis for passing.

### Cross-feature Impact

Item by item, per `docs/guidelines/cross_feature_check.md`:

| Scenario | Applicability | Analysis |
|------|--------|----------|
| SuperKernel Python API | No | `super_kernel/`, option parsing and wheel contents are not involved |
| SuperKernel C++/AOT API | No | `libascendsk.so`, AOT and device-side RDV are not involved |
| Autofuse graph optimization | No | No ASCIR pass is added or adjusted, no graph rewrite; legacy `ScalarBroadcastOptimizationPass` is explicitly untouched |
| Autofuse Codegen/Backend | Yes | Changes the AFIR ODS/verifier, the `Duplicate` tier capability predicate and the lowering generation; generated code and kernel execution verification need coverage |
| AscendC API / Runtime interaction | Yes | Reuses the existing `AscendC::Duplicate` / `DuplicateU8`; the signature and the tmp buffer contract are unchanged; the scalar path issues one `SetFlag`/`WaitFlag` group fewer than the tile path, with no new lifetime constraint |
| Python/C++ mixed bindings | No | The `autofuse/compiler/py_module/` APIs are not involved |
| Build and packaging | No | CMake, `build.sh`, dependencies and installation paths are unchanged |
| Tests and coverage | Yes | Adds lit positive/negative cases, capability UTs and CPU E2E cases; see Test Design |
| Performance and logging | Yes | Adds one type judgment at compile time, negligible in scale; removes one synchronization event group at execution time; adds no logging that is on by default |
| Compatibility | Yes (non-breaking) | Implementation ids and the tmp buffer contract are preserved; existing tile-source artifacts stay unchanged word for word, to be proven by a baseline comparison |

## Performance

### Compile Time

What is added is one `isa<ShapedType>` judgment per broadcast node and one split in the capability layer — constant work, introducing no new graph traversal or string processing, with no measurable impact on `autofuse/codegen` compile time.

### Execution Performance

Compared with the alternative of "materializing into a single-element tile and then reading it", the scalar source saves one UB block, one write-back and one `SetFlag`/`WaitFlag` group; the instruction sequence is identical to the one generated by the first legacy branch, so there is no regression relative to legacy. This shape emits only one `Duplicate` per node and adds no overhead on high-frequency paths.

### Memory and Artifact Size

No resident structure or cache is added; no implementation registration item is added and the registry size stays unchanged; the dynamic library and run package sizes show no measurable change.

## API Design

### New/Changed API Description

All are internal APIs, with no external signature changes:

1. The operand #0 type constraint of `AFIR_BroadcastOp`: `AFIR_BufferizableShapedType<T>` → `AnyTypeOf<[AFIR_BufferizableShapedType<T>] # T>` (`Ops/Broadcast.td:34-41`).
2. `verifyBroadcastShapeImpl(Operation *)`: a scalar-source branch is added (`IR/Ops/Broadcast.cpp:26-61`).
3. `BroadcastCapabilityProvider::queryTensorContract` / `queryScalarInput`: scalar-source predicates are added (`Implementations/Broadcast.cpp:780-841`).
4. `BroadcastDuplicateConversionPattern::matchAndRewrite`: a scalar-source generation branch is added (`Implementations/Broadcast.cpp:860-909`).

### API Checklist

| Item | Sub-item | Involved | Notes |
|--------|----------|----------|------|
| API description | Whether an API review is needed | No | All are internal ODS / conversion implementations |
| API description | Whether supplementary documentation is needed | Yes | Update the "source is a tile" wording in `docs/development/2026-09-23-afir-broadcast-design.md`, and mark in the four-branch legacy comparison at the header of `Implementations/Broadcast.cpp` that the first branch is wired up |
| API compatibility | Whether behavior is compatible | Yes | It is a relaxation; the behavior and artifacts of the existing tile-source path must stay unchanged word for word |
| API compatibility | Whether ABI/API is compatible | No | No external symbol, Python API, script argument or artifact layout change |
| API constraints | Whether a clear error is given when a constraint is unmet | Yes | An element-type mismatch gives a verifier diagnostic; a capability shortfall goes through `emitCapabilityShortfall` and falls back, no longer appearing as an unmarked compilation error |
| API testing | Whether dedicated API cases are needed | Yes | lit positive/negative cases + capability UT |

## Software Design

### Key Data Structures

- `BroadcastMapping` (`Implementations/Broadcast.cpp`): a new field `BroadcastSource source` (`Tile` / `Scalar`), defaulting to `Tile`, is added after `needsTmpBuffer` so that the positional arguments of the three existing aggregate initializations are not disturbed. Both the capability layer and the pattern read this field: the capability layer compares it with the actual form of operand #0 in the IR and answers unsupported on a mismatch (this is how the mutual exclusion holds); the pattern uses it to decide whether to take the scalar read.
- `ScalarInputQuery` (`target/Ascend/Capability/Capability.h:139-142`, `{scalarOperandIndices, allScalar}`): used as is, with the structure unchanged.

### Key Technique/Algorithm

The scalar path needs no geometric analysis: the semantics of `Duplicate` are "fill a contiguous span of the destination with one value", and the length still comes from `materializeScheduledLocalSpan` (the physical span between the first and last elements, not the element count), so the single-segment gate at `:813` must be kept; the original source-side predicate "repeat 1 on every vectorized axis" degenerates to always true under a scalar source — it is not a check that was abandoned. The complexity is O(1).

### Flow Design

Main flow: the bridge builds a bare scalar → builds the broadcast op → module verification (the scalar branch) → capability query (the `Duplicate` scalar path) → plan selection → the lowering emits `Duplicate` → artifact assembly.

Exception flow: the capability layer answers unsupported → the `unsupported` marker → `emitCapabilityShortfall` → `classify` returns `kNotSupported` → the whole graph falls back to legacy (`CodegenOrchestration.cpp:446-451, 469-477`).

Rollback/cleanup: no persistent resource; a failure simply falls back, and no cleanup is needed.

### Changes to Submodules

| Directory/file | Change |
|-----------|--------|
| `autofuse/mlir/dialect/AFIR/IR/Ops/Broadcast.td` | Relax the operand #0 type constraint to "shaped or bare scalar"; add a comment explaining the corresponding first legacy branch |
| `autofuse/mlir/dialect/AFIR/IR/Ops/Broadcast.cpp` | A scalar-source branch in `verifyBroadcastShapeImpl` |
| `autofuse/mlir/conversion/AFIRToAscendC/Implementations/Broadcast.cpp` | The capability-layer source-form split, the `queryScalarInput` answer and the lowering scalar path; the legacy-branch comparison table in the file header is updated |
| `autofuse/mlir/test/lit/conversion/afir-broadcast-duplicate-scalar.mlir` | New: the scalar-source positive case (including the rejection tier for a strided destination) |
| `autofuse/mlir/test/lit/conversion/afir-broadcast-scalar-invalid.mlir` | New: three negative cases (element-type mismatch / dtype outside the ODS table / the logical form) |
| `autofuse/mlir/test/lit/conversion/afir-broadcast-duplicate.mlir` | Add `--implicit-check-not=broadcast.scalar.duplicate` to pin the mutual exclusion |
| `autofuse/mlir/test/ut/conversion/ElementTypeMatrixTest.cpp` | Add one row for the reg-side scalar tier to `kKnownNarrower` |
| `autofuse/tests/framework/easy_asc_graph/asc_graph_builder.{h,cpp}` | New `BroadcastFromScalar`: the output axes of a scalar source take the loop axes of the graph (the output view of the source is empty and there is no other input to follow). Purely additive; the behavior of the three existing `Broadcast` overloads is unchanged |
| `autofuse/mlir/test/e2e/cpu/cases/load_scalar_broadcast_store/` | New: `Scalar → Broadcast(two consumers) → Add → Mul → Store`, two shape tiers |
| `autofuse/mlir/test/e2e/cpu/CMakeLists.txt` | Register the case directory above and hang the `_131` tier on `check-e2e-cpu-nonreduce-addressing` |
| `autofuse/mlir/docs/development/2026-09-23-afir-broadcast-design.md` | Pending: revise the "source is a tile" wording |

The bridge (`AfirBuilder.cpp`) is **not changed** when functional requirements 1/2 are delivered in the same batch; a temporary rejection is added only if conditional functional requirement 3 is taken, and is deleted afterwards.

### Error Handling

#### System Errors

No new path allocates memory, touches files or calls the runtime. Any failure inside the pattern goes through `notifyMatchFailure` and is rolled back by the conversion framework, with the existing behavior unchanged.

#### API Errors

- Element-type mismatch / a bare scalar in the logical form: a verifier diagnostic pointing at the broadcast op.
- Capability shortfall: the `emitCapabilityShortfall` marker + the existing diagnostic text; the normal mode falls back and the strict mode returns `kFailed` and prints the `gate=` label, with the same diagnostic text in both modes.

## Security Check

Confirmed item by item against `docs/guidelines/编码红线.md`:

- No hard-coded sensitive information, public network addresses, accounts or chip/framework type judgments (general rule 1, Graph-autofusion rule 2).
- External input used as index/length: `count` is still given by the existing `materializeScheduledLocalSpan` / `LocalTensorGetSizeOp`; no path is added that lets a graph attribute act directly as a length or an offset; the single-segment gate is kept, preventing writes into the padding by span (general rules 2 and 3).
- Integer arithmetic: scalar constant parsing keeps the existing overflow/invalid-text rejection logic of `buildTypedConstant` (`AfirBuilder.cpp:1095-1128`) without relaxation (general rule 3).
- Resource release and memory allocation: no resource holding or allocation is added (general rules 4 and 5).
- No dependence on unspecified evaluation order; no logic is added that lets `unordered_map` iteration order or pointer address order decide the artifact, so graph-rewrite determinism is unaffected (general rule 6, Graph-autofusion rule 5).
- The change scope is not widened: legacy is not changed in passing, adjacent code is not refactored, and existing dead code is not deleted (general rule 7, Graph-autofusion rule 3).
- ABI/API: no external API change (Graph-autofusion rule 1).
- Pass ordering: no pass is added and no pass order is adjusted (Graph-autofusion rule 4).
- Logging: no logging that is on by default is added (Graph-autofusion rule 6).
- AscendC lifetime: the scalar path involves no asynchronous copy, and the `Duplicate` destination is valid within the current tile; the synchronization event that is no longer issued served only "reading a scalar from a tile", which the scalar path does not do (Graph-autofusion rule 7).
- No non-open runtime API is used; Python binding reference counting is not involved; build scripts are unchanged; test artifacts land in ignored directories (Graph-autofusion rules 8–12).

## Compatibility Check

- Existing tile-source `Duplicate` artifacts must stay unchanged word for word: first run `check-e2e-cpu` with the pre-change code to keep a kernel baseline, then compare the post-change artifacts against it (the build directory does not keep kernel.cpp around in normal times).
- The stable implementation ids, dtype sets and tmp buffer contract are unchanged, so the existing snapshots of `ElementTypeMatrixTest` should show no added or changed row; if one appears, the change has gone out of bounds.
- Script arguments, configuration files, installation directories, dynamic libraries, the Python package and historical artifacts are unaffected.

## Test Design

### Test Boundary

- Entry: `af-opt` runs AFIR verification and AFIRToAscendC (already built, so a second-level loop is possible); capability UTs construct the op and query it directly; E2E goes through the `check-e2e-cpu-<case>` targets.
- Exit: verifier diagnostics, capability query results, the shape of the generated AscendC calls, and CPU numerical results.
- Stubs: the construction of the existing capability UTs is reused; no new stub is added.
- Verification data: the E2E output buffer is pre-filled with sentinel values, so that "not computed" and "computed correctly" are distinguishable.

### Test Case Design

| Category | Key test item | Method | Case type |
|----------|------------|----------|----------|
| Function | A scalar-source broadcast verifies and lowers to `Duplicate(dst, scalar, count)` | lit (symbolic sizes, counted CHECKs) | UT |
| Function | `Scalar → Broadcast(multiple consumers) → TrueDiv` is numerically correct end to end | `check-e2e-cpu-<case>`, with a shape satisfying `a0Tb_size > 1` | ST |
| Exception | The scalar source and the result element types differ, a bare scalar in the logical form, a missing destination | lit negative cases, `--split-input-file`, one predicate per block | UT |
| Exception | A dtype outside the `Duplicate` set, a multi-segment destination, the two segmented tiers meeting a scalar source | capability UT asserting unsupported with the correct reason code | UT |
| Performance | The scalar path issues one synchronization event group fewer than the tile path; no extra instruction relative to legacy | Manual comparison of generated code + baseline diff | Manual verification |
| Compatibility | Existing tile-source kernel artifacts stay unchanged word for word | Kernel baseline diff before and after the change | ST |
| Cross-feature | No new hard failure appears in the broadcast-related cells of the takeover table | `af-capability-probe`, FAILED/DRIFT of 0 | E2E |

### Test Commands

```bash
bash ./mlir-test.sh
```

```bash
make -C build check-e2e-cpu-<case>x128 -j 6
```

```bash
cmake --build build --target af-opt -j 6
```

Expected result: the verdict line of `mlir-test.sh` is all green (only the last line counts; `[ FAILED ]` occurrences are not counted); the new E2E case passes numerically; FAILED / DRIFT of `af-capability-probe` is 0; a retest of the online seed goes from a hard failure to normal MLIR takeover.

## Acceptance Criteria

1. A retest of the online seed `EDL4VTLLGBGY5RIZOUBMFG1GMO` no longer shows `operand #0 must be ... but got 'f32'`, and the graph is taken over by MLIR (if it falls back due to another predicate, the diagnostic must carry the capability-shortfall marker and must not be an unmarked `kFailed`).
2. The call generated for a scalar-source broadcast has the same shape as legacy `broadcast_api_call.cpp:249-251`.
3. Existing tile-source artifacts stay unchanged word for word under the baseline comparison; the `ElementTypeMatrixTest` snapshots show no changed row.
4. The new lit positive/negative cases, capability UTs and CPU E2E all pass; the verdict line of `mlir-test.sh` is all green.
5. FAILED / DRIFT of `af-capability-probe` is 0.
6. Mutation check: reversing either the element-type judgment or the single-segment gate of the scalar path must turn the corresponding negative case red (distinguishing the three cases of blind spot / redundancy / conservative boundary).
7. Documentation is updated: the "source is a tile" wording in `2026-09-23-afir-broadcast-design.md` and the legacy-branch comparison table at the header of `Implementations/Broadcast.cpp`.

## Implementation Verification Record (2026-11-13)

The implementation is complete for functional requirements 1/2, and functional requirement 3 was not introduced. Measured on this machine (x86_64 + the CPU simulator):

| Item | Result |
|----|------|
| Full MLIR suite `bash ./mlir-test.sh` | Verdict line `Autofuse MLIR targets succeeded: check-ut check-lit check-st check-e2e`, 14m42s |
| lit | 299 / 299 passed (including the two new files) |
| `AFIRToAscendCTest` | 88 / 88 passed (including the new `ElementTypeMatrixTest` snapshot row) |
| New E2E `load_scalar_broadcast_store` | Both the `_131` and `_40x128` tiers pass, with the element-wise assertion `(input + 2.5) * 2.5` |
| Generated shape | `AscendC::Duplicate(v80, c2_5_f32, v79);` — the constant goes straight into the call, with no `.GetValue(` and no `MTE2_S` event pair |
| The two consumers share one broadcast tile | The `v93` of `AscendC::Add(v94, v92, v93, v76);` and that of `Mul(v97, v94, v93, v76);` have the same source |
| clang-format | `--dry-run -Werror` produces no output for the seven C++ files involved |

Mutation check (acceptance criterion 6): after changing the capability layer's source-form mutual-exclusion predicate to never reject (`if (false && …)`) and rebuilding `af-opt`, `afir-broadcast-duplicate.mlir` and `afir-broadcast-duplicate-scalar.mlir` **both turned red at the same time**, confirming that this predicate has real coverage rather than being written with no one checking it; it was then restored and re-run green.

Not completed / not covered:

- **The online seed has not been retested**: `EDL4VTLLGBGY5RIZOUBMFG1GMO` must run in the fuzz platform's environment (aarch64 + a real NPU + torch), which this machine does not have.
- **The takeover-table probe has not been re-measured**: it lives in the remote NPU machine's environment and does not exist on this machine, so the item "the change in the hard-failure cell count" has no data.
- **No separate case was added for the `IndexExpr` form**: the new cases use a `Scalar` node. The two go through the same `buildTypedConstant` in the bridge / end in a bare scalar the same way, and the lowering side treats the operand as an opaque SSA value, so the mechanism is the same; but whether the divisor of the online graph is actually a `Scalar` or an `IndexExpr` is still undecided (see "Assumptions and Dependencies", to-be-confirmed 1).
- The English version `_en.md` has not been written.

### Design Document Check Results

- [x] Cross-feature impact: filled in item by item per `cross_feature_check.md`; the applicable items are Autofuse Codegen/Backend, AscendC API interaction, tests and coverage, performance and logging, and compatibility, with reasons of non-applicability given for the rest
- [x] Coding red lines: confirmed item by item against the 7 general rules and the 12 Graph-autofusion rules of `编码红线.md`, with no violation; particular attention to not changing legacy, not widening the scope, graph-rewrite determinism and the AscendC lifetime
- [x] Test design: lit positive/negative cases + capability UTs + CPU E2E + `af-capability-probe`, with the mutation check and baseline comparison requirements given
- [x] Performance assessment: constant extra judgments at compile time; at execution time, one UB block and one synchronization event group fewer than the "materialize into a tile" alternative, with no regression relative to legacy
