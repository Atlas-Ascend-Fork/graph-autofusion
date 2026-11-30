# AFIR → AscendC Pass Pipeline Design

> Status: Integrated into production; the current order was updated against `AFIRToAscendCPipeline.cpp` on 2026-10-22.
> The "added in this phase" and resource extension lists in the historical design represent only the scope at that time; the workspace and Reduce scratch chains have been implemented.
> AFIR attributes and the verifier follow the current ODS/implementations; for follow-up topics, see the docs index.

# Document Structure

Chapters 1-2 describe the goals and current code facts; Chapters 3-5 define the final pipeline, function roles, Pass contracts, and ABI; Chapters 6-9 describe the implementation scope, error handling,
testing, and acceptance. In this document, "current code" refers to the implementation that already exists in this checkout; "added in this phase" refers to APIs or changes that must be implemented in this refactoring.

# 1 Introduction

## 1.1 Purpose

This design defines the official Pass pipeline of `ScheduledResult -> AFIR buffer-form -> AscendC`. The Schedule has already determined the buffer, queue, reuse, and
lifecycle facts, so the Bridge directly generates `memref` buffer-form AFIR; the pipeline no longer converts tensor-form AFIR into buffer-form first, and does not introduce
One-Shot Bufferize.

`SelectImplementationPass` only queries Capability and selects an available AscendC implementation key; `ConvertAFIRToAscendCPass` is responsible for actually rewriting the
selected AFIR Ops into the AscendC dialect. The responsibilities of the two must not be merged.

## 1.2 Scope

This phase includes:

- dialect verifier and loop prerequisite validation of buffer-form AFIR;
- materialization of Schedule axis/loop SSA by `AFIRLoopGeneratePass`;
- the merged `AFIRMemoryAllocatePass`: two internal phases of binding application and Schedule resource materialization;
- Capability selection and implementation key writing;
- AFIR → AscendC conversion of the selected implementation;
- kernel ABI validation, source code generation, and pipeline end-to-end testing;
- removal of the official build, registration, and documentation entries of the `AFIRToAscendCQueue` demo.

This phase does not include:

- One-Shot Bufferize or AFIR BufferizableOpInterface;
- a new reuse/lifetime planner;
- behavior changes to SuperKernel, the Python/C++ public APIs, or the runtime ABI;
- direct lowering of CCE Intrinsic/PTO-ISA; unregistered capabilities such as Gather, Split, TransData, MatMul, and Conv only return a deterministic `unsupported`.

# 2 Overall Description

## 2.1 Software Overview

### 2.1.1 Project Introduction

The official entry is `addAFIRToAscendCPipeline(OpPassManager &, session)`. It replaces `addAFIRToAscendCSelectionAndConversionPipeline`, which currently contains only selection/conversion.
The input comes from the `ScheduleToAfir` Bridge, and the output is backend IR that contains no AFIR Ops and can be further processed by
the existing AscendC translator.

### 2.1.2 Product Environment

- Depends on fixed versions of LLVM/MLIR, PyAsc, and the CANN Toolkit;
- `af-opt` is used for single-Pass and LIT validation and is not a public API;
- A normal CPU environment can complete verifier, Bridge, selection, and AscendC IR generation; source code compilation and device RDV require a CANN/Ascend environment;
- The pipeline does not add `rt*`, `aclrt*`, or host runtime calls.

## 2.2 Software Functions

The pipeline completes the following in a fixed order:

1. Validates the canonical buffer-form AFIR in `KernelBody` and the Schedule loop preconditions;
2. Applies the Schedule binding, resolves `BufferDescAttr.size_bytes_expr`, and materializes GM/UB/L1/L0 and AscendC views;
3. Queries Capability and selects an AscendC implementation that has a conversion pattern;
4. Performs the AFIR → AscendC rewrite through conversion patterns and handles the implementation-specific scratch/workspace returned by the provider;
5. Validates that the output no longer contains AFIR Ops, legacy attributes, or unresolved selection attributes.

## 2.3 Design Constraints

- The new path accepts only canonical buffer-form; it fails directly when encountering tensor-form, `outputs`, `AscTensorGroupsAttr`, or `tmp_buffers`;
- The Pass order is fixed and does not depend on unordered containers, pointer addresses, or non-deterministic traversal;
- The `BufferDescAttr` is the only source of resource facts; `TilingData` carries only runtime values after dynamic expression resolution, and the allocator no longer determines queue/buffer sizes directly by the `qN_size`/
  `bN_size` field names;
- The `Role` enum keeps only `Input/Output/Compute/Constant`; the transfer direction of a queue is derived from the `AFIR_TransferIn`/`AFIR_TransferOut` traits, and
  `TensorDescAttr.role` expresses only value semantics;
- `role = transfer_in/transfer_out` in historical IR has no compatibility aliases: the on-chip destination/result of a load becomes `Compute`, the
  GM destination of a store becomes `Output`, and legacy textual IR must be migrated before entering the canonical pipeline;
- `slot_count` and `queue_depth` are validated and passed separately; one field is not used to derive the other;
- AFIR Core does not depend on AscendC types; AscendC types appear only in the materialization phase of `AFIRMemoryAllocatePass`;
- Any computation on shape, offset, stride, size, alignment, queue depth, or buffer ID must be checked;
- `SelectImplementationPass` writes only the selection result and resource requirements, and does not perform Op rewrites;
- `ConvertAFIRToAscendCPass` converts only implementations that are selected and have passed preflight, and does not fall back to the demo.
- `AFIRPipelineSync` is an internal precondition step of conversion, not a standalone phase of the official four-phase pipeline;
- The conversion target treats the AFIR dialect as illegal, and any unconverted AFIR Op (including symbolic evaluation) must cause a failure.

## 2.4 Assumptions and Dependencies

- The Bridge has generated `TensorDescAttr` and `BufferDescAttr` aligned by SSA index for each operand/result/destination;
- `KernelBody` already carries `afir.asc_graph`, `AxisAttr`, and Schedule axis facts that `AFIRLoopGeneratePass` can use;
- `KernelEntry` carries only the ABI and contains no AFIR Ops;
- The legacy `Template` function role is renamed to `KernelBody` in this phase: `FunctionRole::KernelBody=0`, the textual value is `kernel_body`, and the `template` alias is not kept.
  `KernelBody` is the private kernel code body, and `KernelEntry` is the external function entry;
- The function type of `KernelBody` is unified as `() -> ()`, and external outputs are written back to GM by `afir.store` destinations; the GM inputs, GM outputs, workspace
  and TilingData of `KernelEntry` are described only by ABI parameters, without a `func.return` descriptor.
- CANN/device tests are environment dependencies; device tests that are not run must not be marked as passed.

# 3 Target Pipeline and Function Roles

## 3.1 Final Data Flow

```text
ScheduledResult → ScheduleToAfir → buffer-form AFIR / verifier
  A: AFIRKernelBodySignature → AFIRMaterializeTilingParams
  B: LoopGenerate → ScopeReduceScratch → MemoryAllocate
     → PipelineSync → ExecCondition
  C: SelectImplementation → ConvertAFIRToAscendC
  D: GenTilingData → GenKernelEntry
  → Product assembly and AscendC/EmitAsc text emission
```

`addPlanCandidateLoweringPipeline` includes A-D; `addAFIRToAscendCPipeline` includes only B and C.
ScopeReduceScratch must see the materialized loop tree; it computes the common usage scope for shared scratch and checks size dominance,
moving only logical allocs and annotating scopes, without changing buffer IDs, sizes, or physical lifetimes. MemoryAllocate keeps the annotation.
After the last symbolic rewrite completes, MemoryAllocate checks the liveness of `(axis, role)` bindings against `afir.axis_bindings`,
and the pass fails if any are missing; it is skipped when no list exists. This final validation does not replace dominance verification at use sites.
On 2026-10-23, the registration, command-line options, and pipeline step of the standalone validation pass were removed; running MemoryAllocate alone also performs the check.
PipelineSync must precede implementation selection, and ExecCondition wraps the execution guard after resource and synchronization materialization.
The PIPE_V after the Reduce API and round_result merge is guaranteed by the Reduce lowering implementation.

If `KernelEntry` is also generated by the Bridge, it may only keep the ABI/call boundary and does not participate in AFIR Op lowering. An AFIR Op in the entry function is a verifier failure,
and must not be silently skipped by a Pass.

## 3.2 Pass Summary Table

> **Erratum (2026-09-14, AFIR public-surface refactoring acceptance 8)**: The four phase-marker attributes in the "Output" column of the table below
> (`afir.loop_generated` / `afir.memory_allocated` / `afir.ascendc_materialized` /
> `afir.pipeline_synchronized`) **have all been removed**. They were a second encoding of the same fact (design document D5):
> the product of each phase is already present in the IR — loop generation produces `#afir.axis_binding`, resource materialization produces Ops of the `ascendc`
> dialect, and pipeline synchronization produces enque / deque / pipe_barrier. "Has it run" is now asked directly from the IR; the criteria are in
> `conversion/AFIRToAscendC/LoweringStage.h` and `dialect/AFIR/Transforms/LoopGenerate.h`.
> Those two headers also record the **boundary** of these structural criteria: when resources are empty, materialization produces no `ascendc` Ops.


| Phase | Pass/Stage | Current input and output |
|---|---|---|
| A | KernelBodySignature / MaterializeTilingParams | Adds ABI parameters and materializes runtime size symbols into SSA |
| B | LoopGenerate | Schedule axes become actual loops and axis_bindings |
| B | ScopeReduceScratch | Validates reduction accumulation axes, scratch roles, and shared scopes; physical allocation unchanged |
| B | MemoryAllocate | Canonical buffers become AscendC resources and local views; axis binding liveness is validated after symbolic rewrites complete |
| B | PipelineSync / ExecCondition | Establishes synchronization edges, then wraps the execution condition |
| C | SelectImplementation / ConvertAFIRToAscendC | Selects the implementation and lowers AFIR Ops |
| D | GenTilingData / GenKernelEntry | Generates the tiling schema and entry dispatch |

No `VerifyAFIRForAscendCPass`, `PrepareAFIRKernelABIPass`, or `MaterializeAFIRSchedulePass` is added. The first is covered by the dialect verifier; the responsibilities of the latter two are
covered by the ABI helper/Bridge and the existing `AFIRLoopGeneratePass` and `AFIRMemoryAllocatePass` respectively.

## 3.3 Two Internal Phases of `AFIRMemoryAllocatePass`

Merging the binding application from 4.7 with the existing MemoryAllocate into one Pass is reasonable, but the boundary between the two phases must be kept:

### 3.3.1 `applyCanonicalStorageBindings`

- Reads the `TensorDescAttr` and `BufferDescAttr` of each operand/result/destination;
- Constructs a stable resource key with `(func.func, derived resource domain, buffer_id)`;
- Converts `repeats`, `strides`, `vectorized_strides`, and the view layout into `StorageView`;
- Validates and saves `reuse_id`, `slot_count`, `queue_depth`, and `life_time_axis_id` as-is;
- Creates no AscendC Ops and changes no dtype, shape, layout, alias, or resource ID;
- Enters the next phase only after all descriptor validations succeed.

### 3.3.2 `resolveSizeExpressionsAndMaterializeAscendCResources`

- `BufferDescAttr.size_bytes_expr` is the only source of resource sizes;
- Symbols in the expression resolve to `TilingData` members, axis SSA, or static constants; `q<id>_size` and `b<id>_size` are only possible expression symbols,
  and must not become a second size fact outside the descriptor;
- Generates checked index/byte-size SSA and rejects unresolved symbols, 0/negative values, division by zero, and overflow;
- Creates queue/buffer/LocalTensor/GlobalTensor using `space` and the derived Transfer/Compute role;
- Passes `slot_count` to the buffer count and `queue_depth` to the queue type/init;
- After all lifecycle, size, and resource compatibility checks pass, AscendC resources are created transactionally; on failure, temporary Ops created in this phase are deleted.

This phase does not call the Capability provider. The provider's `ResourceRequirements` is queried only after the Schedule migrates to MLIR in the future and selection constructs
`ResourceOwnerContext`. Selection writes temporary buffers with SSA owners into the `BufferDescAttr` of the corresponding Ops, and writes temporary/workspace resources without SSA owners
into `afir.workspace_plan` of `func.func` by stable owner ordinal, then hands them to conversion for materialization; the provider is not responsible for inferring
`life_time_axis_id`. KernelBody/function owners use `-1`, loop owners use explicit axis IDs, and missing values cause a failure.

This Pass processes only `KernelBody`. The ABI of `KernelEntry` is generated/validated by the Bridge and the ABI helper and contains no AFIR Ops.

## 3.4 Responsibility Boundary Between Select and Convert

The input of `SelectImplementationPass` is materialized AFIR Ops and canonical descriptors. It calls `CapabilityQuery::queryLowering()`, selects an `ImplementationKey` from candidates with complete
pattern/mapping/provider, and writes the selection attributes and the `ResourceRequirements` returned by the provider into the IR.
It creates no AscendC API Ops, generates no DataCopy, and rewrites no AFIR operands/results.

`ConvertAFIRToAscendCPass` first performs idempotent pipeline synchronization, then validates that the selection attributes are consistent with the registry/patterns, and then performs DialectConversion:

- Rewrites AFIR load/store/compute Ops into AscendC Ops;
- Writes the selected mapping/execution spec into AscendC attributes;
- Materializes implementation-specific scratch based on the `BufferDescAttr`/`workspace_plan` produced by selection;
- Fails entirely when nothing is selected, the selection is stale, no pattern exists, or the result is unsupported or undetermined.
- `load/store` accepts only registered transfer mappings whose capability can be proven; after conversion succeeds, no AFIR Op may remain in the IR.

# 4 ABI and Pass Wiring

## 4.1 Existing ABI Utilities

The existing [`AscendCKernelABI.h`](../../conversion/AFIRToAscendC/AscendCKernelABI.h) / `.cpp` are the source-of-truth ABI utilities, providing:

- `checkAscendCKernelABI(func, role)`: checks `workspace`, `TilingData`, the input count, and role/`ascendc.global` consistency;
- `setAscendCKernelAttributes(func, role, inputCount)`: sets `ascendc.aicore`, `ascendc.num_inputs`, and global attributes;
- `getAscendCGlobalMemRefType()`, `getAscendCWorkspaceType()`, and `getAscendCTilingDataType()`: provide ABI types.

No `PrepareAFIRKernelABIPass` is added in this phase. The Bridge generates the final buffer-form function boundary, and the ABI helper checks and completes the required attributes; if function signature rewriting is still
needed, refactor the internal logic of `AFIRTemplateFunctionSignaturePass` into an `AFIRKernelFunctionSignature` helper, but that legacy tensor-form
Pass does not enter the new pipeline. The function name `Template` is renamed to `KernelBody` accordingly, to avoid mistaking the kernel body for the function entry.

## 4.2 `addAFIRToAscendCPipeline`

This phase must implement and register:

```cpp
LogicalResult addAFIRToAscendCPipeline(OpPassManager &pm,
                                       const AFIRToAscendCPipelineSession &session);
```

The implementation is only responsible for `pm.addPass(...)` in the fixed order:

```cpp
pm.addPass(createAscendCLoopGeneratePass());
pm.addPass(createAFIRMemoryAllocatePass());
pm.addPass(createSelectImplementationPass(session.implementationRegistry,
                                           session.targetProfile));
pm.addPass(createConvertAFIRToAscendCPass(session.implementationRegistry,
                                           session.targetProfile));
```

Target Profile and ImplementationRegistry must finish loading, registration, and freeze before the pipeline is created. If the pipeline entry finds the session incomplete, it returns
`failure()` directly. Each Pass can be debugged individually through `af-opt`, but the product entry uses only the preceding combination.

## 4.3 Queue Demo Boundary

`mlir/demo/AFIRToAscendCQueue` is only an early faithful demonstration of the queue, not an official pipeline, compatibility entry, or fallback. It does not participate in capability selection,
MemoryAllocate, conversion, or the product build. This phase removes its Pass registration, CMake, tests, and documentation entries; the official implementation keeps only
`mlir/conversion/AFIRToAscendC`.

# 5 Software Design and Error Handling

## 5.1 Key Data Structures

- `AFIRToAscendCPipelineSession`: constructed once per compilation, holding a read-only `TargetProfile` and a frozen `ImplementationRegistry`;
- `StorageView`: a temporary structure inside MemoryAllocate that records the resource key, offset, size, strides, and lifecycle group, without writing global state;
- `BufferDescAttr`: the only resource fact; Op-level descriptors are aligned with SSA indexes, and `workspace_plan` carries resources without SSA owners;
- `ascend.implementation`: the implementation kind/id output by selection, containing no resource size or lifecycle facts.

## 5.2 Error Handling

| Error | Handling |
|---|---|
| `KernelEntry` contains AFIR Ops | dialect verifier failure |
| `KernelBody` lacks descriptors or loop/axis, or mixes in legacy attrs | verifier/LoopGenerate/MemoryAllocate failure |
| `size_bytes_expr` missing, symbols unresolvable, 0/negative values, division by zero, or overflow | MemoryAllocate fails before creating resources |
| space/layout/size/alignment/slot/depth conflict for the same resource key | binding apply failure |
| queue lacks `slot_count` or `queue_depth` | failure; no default values are written |
| provider returns unsupported/undetermined or no registered pattern exists | Select failure; conversion is not entered |
| selection attributes inconsistent with descriptor/registry | Convert preflight failure |
| any conversion pattern fails to fully convert AFIR Ops | `applyFullConversion` failure; no partially successful result is generated |

## 5.3 Changes to Submodules

| Module | Changes in this phase |
|---|---|
| `dialect/AFIR` | canonical Attrs, role Traits/Interfaces, descriptor alignment rules, and the verifier |
| `bridge/ScheduleToAfir`, `bridge/AfirBuilder` | Generates buffer-form directly; generates operand/result/destination BufferDesc; removes the legacy `outputs` generation |
| `dialect/AFIR/Transforms/LoopGenerate.*` | Generic AFIR loop generation; the AscendC TilingData binding is injected by `conversion/AFIRToAscendC/AscendCLoopGenerate.*` |
| `conversion/AFIRToAscendC/AFIRMemoryAllocate.*` | Removes the legacy tensor→buffer path and implements the two canonical internal phases and the size expression resolver |
| `conversion/AFIRToAscendC/AscendCKernelABI.*` | Reuses and extends ABI validation/attributes and buffer-form boundary utilities; KernelEntry receives only ABI parameters, not function return descriptors |
| `target/Ascend/Capability` | The provider reads canonical descriptors; selection writes only the implementation key and resource requirements |
| `conversion/AFIRToAscendC/AFIRToAscendCPipeline.*` | Integrates the four official Passes and provides the build pipeline entry |
| `demo/AFIRToAscendCQueue` | Removes the official build, registration, tests, and documentation entries |

# 6 Non-functional Requirements and Cross-Feature Impacts

## 6.1 Maintainability and Testability

Each Pass has an independent LIT; the combined entry has one real `ScheduledResult -> AFIR -> AscendC` E2E. Pass internal state exists only within one function/session lifecycle,
and no static objects are kept across compilation tasks.

## 6.2 Feature Cross-Impacts

| Scenario | Applicability | Conclusion |
|---|---|---|
| SuperKernel Python/C++/AOT | Not applicable | APIs, ABI, wheels, and device APIs are not modified |
| Autofuse graph optimization | Applicable | Consumes only scheduled graphs; keeps data and control edges, fixed Pass order |
| Autofuse Codegen/Backend | Applicable | Adds buffer-form materialization, Capability selection, and AscendC conversion |
| AscendC API/Runtime | Applicable | Validates queue depth, slot count, sizes, and resource lifecycles; adds no host runtime APIs |
| Python/C++ mixed binding | Not applicable | The DTO is an internal C++ API and does not change pyautofuse |
| Build and packaging | Applicable | Updates CMake and `af-opt` registration and removes the Queue demo entry; verifies incremental builds and `--no-autofuse` |
| Testing and coverage | Applicable | Full coverage of LIT, gtest, Capability, source code generation, and device RDV |
| Performance and logging | Applicable | Resource resolution and descriptor traversal are linear; massive per-Op logs are forbidden by default |
| Compatibility | Applicable | Legacy AFIR attrs are no longer accepted; the public APIs of SuperKernel/Legacy Codegen remain unchanged |

## 6.3 Performance and Security

The Bridge, verifier, binding apply, and size resolver traverse in a stable IR order linearly. All sizes, offsets, strides, axes, and IDs complete range validation and checked arithmetic before
indexing, looping, or resource requests. Failure paths write no completion markers and leave no AscendC resources. The generated kernel should not add unnecessary DataCopy, queues, or loops.

# 7 Test Design

## 7.1 Test Matrix

| Category | Key cases | Method |
|---|---|---|
| verifier | descriptor array lengths, legacy attrs, KernelEntry containing AFIR, role/alias conflicts | LIT/gtest |
| LoopGenerate | KernelBody axes, dynamic axes, missing graph, repeated runs | LIT/gtest |
| MemoryAllocate | two-phase order, size expressions, TilingData symbols, queue depth/slot, lifetime/reuse, rollback | LIT/gtest |
| Bridge | operand/result/destination alignment, multiple results, Gather/Split/TransData/MatMul unsupported | Bridge gtest/LIT |
| selection | supported/unsupported/undetermined, stale selection, resource requirement merging | Capability UT/LIT |
| conversion | selected key vs pattern, unary/binary/load/store, unconverted AFIR | conversion LIT |
| E2E | ScheduledResult → buffer-form → AscendC IR → source code | ST/E2E |
| device | load/compute/store, single/double buffering, queue depth, dynamic sizes | RDV |

## 7.2 Test Commands

```bash
sh build.sh -u --module=autofuse_framework -j 8
sh build.sh -s --module=autofuse_e2e -j 8
AF_CANN_VOLUME=cann-volume bash mlir/scripts/enter_dev_container.sh -- \
  cmake --build /workspace/build --target check-autofuse-mlir -j 8
git diff --check
```

Without a CANN environment, at least the dialect, Bridge, LoopGenerate, MemoryAllocate, selection, conversion, and failure diagnosis tests must be completed; source code compilation or RDV that has not been run must not be marked as passed.

# 8 Acceptance Criteria

- `addAFIRToAscendCPipeline` chains the four official Passes in the order of this document and replaces the legacy selection/conversion-only API;
- ScheduleToAfir generates buffer-form AFIR directly, without going through One-Shot Bufferize;
- The responsibilities and Pass scopes of `KernelBody`/`KernelEntry` are clear, and `KernelEntry` contains no AFIR Ops;
- `FunctionRole::Template` has been replaced by `FunctionRole::KernelBody`, and the legacy `template` textual attribute is deterministically rejected; KernelBody and
  `afir.store` maintain no `return_descs`/`return_buffer_descs` at the `()` return boundary;
- The two internal phases of `AFIRMemoryAllocatePass` are fully implemented, and `size_bytes_expr` is the only source of truth for resource sizes;
- Select writes only the implementation key and resource requirements, and only Convert performs the AFIR → AscendC lowering;
- Legacy `outputs`, `AscTensorGroupsAttr`, `tmp_buffers`, and the Queue demo do not enter the official pipeline;
- All unregistered special Ops return a stable `unsupported`, and no half-finished IR is generated;
- LIT/UT/ST/RDV and `git diff --check` pass, and environment tests that have not been run are explicitly marked.

## 8.1 Design Document Check Results

- [x] Cross-feature impacts: Autofuse graph optimization, AscendC/backend, build delivery, testing, performance, and compatibility have been checked; SuperKernel/Python/C++ public APIs are unaffected.
- [x] Coding red lines: checked arithmetic, resource lifecycles, graph rewrite determinism, ABI/API, and runtime boundaries have been checked.
- [x] Test design: verifier, Bridge, the two MemoryAllocate phases, selection, conversion, E2E, and RDV are covered.
- [x] Performance evaluation: stable linear traversal, size expression resolution overhead, and device-side transfer/queue count constraints are described.
- [x] Contribution conventions: this is a new internal MLIR pipeline; a Requirement Issue should be linked before implementation, and commits use `<type>: <short description>`.
