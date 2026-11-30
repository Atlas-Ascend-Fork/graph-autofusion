# Design for Completing Synchronization Scenarios in the MLIR Pipeline

English | [简体中文](./2026-09-28-afir-pipeline-sync-legacy-completion-design.md)

- Date: 2026-09-28 (all code anchors re-verified on 2026-09-29 along with origin/af-mlir `84a9a00a`)
- Status: Implemented (2026-10-09; implementation record at the end; lit fully passing, UT/E2E see the verification records)
- Component: Autofuse / MLIR (`autofuse/mlir/`)
- Related designs: [AFIR Public DSL Architecture Design](2026-09-09-afir-public-dsl-architecture-design_en.md) (ADR-11/12/19/20, 3.6 sync), [AFIR Layering Refactor](2026-09-14-afir-layering-refactor_en.md), [AFIR→AscendC Pass Pipeline Design](2026-08-05-afir-to-ascendc-pass-pipeline-design_en.md)

# Introduction

## Purpose

The MLIR path currently does not support several synchronization scenarios already supported by the legacy path, typically load directly connected to store: that scenario needs a bidirectional queue `TQueBind<VECIN, VECOUT>`, and the current compilation reports an error directly. This document:

1. Gives the complete list of missing scenarios with code locations;
2. Gives the completion scheme: target artifacts, change points, and verification methods for each scenario.

Target readers: Autofuse developers.

## Scope

**Included**: the implementation of the 7 items in the missing list below (S1-S4, M1-M3) at the AFIR / resource model / lowering layers, plus the accompanying UT / lit / E2E tests.

**Not included**:

- The synchronization branches of scalar, Cube, and multi-core operators (Category B): these operators have not yet migrated to the MLIR path, the frontend produces no AFIR for them, and the sync gap cannot be exposed. The mechanisms landed this time (explicit sync lowering, bidirectional queue materialization) are operator-type-independent; when Category B migrates, extending the branches per the S1-S4 pattern suffices;
- Formalized WAR detection of multi-buffer rotation across loops (an existing RaceCheck topic);
- The existing `InsertQueSync` / `VerifySync` / `EraseSync` transforms of the ascendc dialect layer;
- The SuperKernel component and inter-subgraph runtime dependency scheduling.

# General Overview

## Software Overview

### Terms

| Term | Definition |
|------|------|
| AFIR | The Autofuse MLIR intermediate representation |
| pass | A single transformation step in the compilation pipeline |
| `AFIRPipelineSync` | The pass that automatically inserts inter-engine synchronization after resource materialization |
| MTE2 / MTE3 / Vector | Load-in engine / store-out engine / vector compute engine |
| Queue synchronization | Materializes the `ascendc` TQueBind enqueue/dequeue operations; the queue implicitly completes inter-engine synchronization |
| Explicit synchronization | The `afir.event_record` / `afir.event_wait` operation pair (token), lowered to `SetFlag` / `WaitFlag` |
| Lowering | The process of converting AFIR to the ascendc dialect and printing it as AscendC C++ |
| WAR | Write-After-Read anti-dependency |

### Project Introduction

AFIR decouples on-chip storage from inter-engine synchronization (ADR-12): storage is represented by memrefs, and synchronization is expressed by explicit operations inserted by the compiler. In the production pipeline, after `AFIRMemoryAllocate` completes resource materialization, `AFIRPipelineSync` inserts synchronization transfer by transfer according to the engines of the producer and consumer; currently two methods are supported:

- **Queue synchronization** (MTE2→Vector, Vector→MTE3): materializes the `ascendc` `TQueBind{Alloc,Enque,Deque,Free}TensorOp`;
- **Explicit synchronization / single-pipe barrier** (Vector→Vector): produces `afir.pipe_barrier`, lowered by the sync family to `ascendc.pipe_barrier`.

The transfer dispatch sits in `synchronizeTransition` (`AFIRPipelineSync.cpp:407-427`); currently only the three transfers above are covered, and all other combinations report an error (`:425`):

```
error: unsupported pipeline synchronization from MTE2 to MTE3
```

Several synchronization scenarios supported by the legacy path therefore cannot compile through the MLIR path, or lack race protection.

**Cause of the gap**: the limitations above come from the scope trimming of the [2026-08-05 pass pipeline design](2026-08-05-afir-to-ascendc-pass-pipeline-design_en.md), not from technical infeasibility:

- The premise at the time was that resource facts such as queues were decided by the legacy Schedule, with the pipeline only responsible for materialization; the queue direction was defined as a single value inferred from the `AFIR_TransferIn` / `AFIR_TransferOut` traits of the operator owning the buffer, covering only the load→compute and compute→store paths needed by the migration at that time;
- Out-of-scope scenarios report errors explicitly per that design's "deterministic unsupported" principle, and were solidified as negative lit cases (`afir_pipeline_sync_unsupported.mlir`, `afir_memory_allocate_queue_direction_conflict.mlir`, introduced in the same commit `49e46f35` as the functional code);
- The 2026-09-09 DSL architecture design explicitly recorded that "the producers of automatic synchronization cover only V→V", listing full synchronization capability as follow-up work;
- The TQueBind operation set and printing of the ascendc dialect layer exist in full per the legacy API; only AFIR resource model support is missing for the bidirectional form.

This design is the natural extension of that scope trimming: bringing MTE2→MTE3, MTE3→MTE2, and other transfers into the supported scope, flipping the corresponding errors and negative cases into positive artifacts, consistent with the existing design principles.

### Product Environment Introduction

```
PyTorch operator graph
  → AFIR
  → Production pipeline: AFIRLoopGenerate → AFIRMemoryAllocate → AFIRPipelineSync → ConvertAFIRToAscendC
  → ascendc dialect → CodeEmitter prints AscendC kernel.cpp
  → bisheng/clang compilation → run on board
```

This design modifies `AFIRPipelineSync` and its cooperating points upstream and downstream (the resource model's bidirectional queue support, the AFIR sync operation set, lowering rules); it adds no pass and does not adjust pipeline timing. Legacy codegen (`autofuse/codegen/`) has zero changes and serves only as the artifact cross-check baseline.

## Missing Scenario List

**Missing automatic sync branches (compile errors or no protection)**

| ID | Scenario | Engine direction | Current status |
|------|------|----------|------|
| S1 | load directly connected to store (data stored out without computation) | MTE2→MTE3 | Compile error; `test/lit/demo/afir_pipeline_sync_unsupported.mlir` has solidified that error as expected behavior |
| S2 | The same load result feeds both vector computation and a store | MTE2→MTE3 (bypass) | The vector side can use the existing queue; the store side reports a compile error |
| S3 | store writes the workspace, then load reads it back | MTE3→MTE2 | Compile error; moreover, dependency collection skips GM destinations (`AFIRPipelineSync.cpp:194-196`), so that dependency is not tracked |
| S4 | A UB buffer after its last read is reused for writing (WAR; last read by store or a vector operator) | MTE3→MTE2 / MTE3→Vector / Vector→MTE2 | The queue path already has a release barrier (`materializeQueueFree`, `:292-316`); the non-queue path has no protection |

**Missing mechanisms (inexpressible at the AFIR layer)**

| ID | Mechanism | Legacy form | Current status |
|------|------|-------------|------|
| M1 | TQueBind bidirectional queue | `TQueBind<TPosition::VECIN, TPosition::VECOUT, 1>` (artifact baseline: `test_codegen_kernel.cpp:4420`) | The ascendc dialect operations and printing already exist; the resource model restricts a queue resource to a single transfer direction (`CanonicalResources.cpp:82-84`), the queue type carries a single position (`:386`), and the bidirectional form cannot be generated |
| M2 | All-engine barrier | `AscendC::PipeBarrier<PIPE_ALL>()` | `afir.pipe_barrier` accepts only a single pipe and does not cross pipes (`Synchronization.td:78-95`); `PIPE_ALL` already exists at the ascendc layer (`Core/Attributes.td:441`) |
| M3 | Cross-core fence | `AscendC::SyncAll()` (default `isAIVOnly = true`, non-cube) | AFIR has no corresponding operation; `SyncAllHardOp` / `SyncAllSoftOp` already exist at the ascendc layer (`Basic/OpBlockSync.td:80/90`). Legacy's `SyncAll<false>` is the AIC+AIV mixed-mode protocol (`GenCubeCommonFunc*`, or branched by `mix_mode`); MLIR codegen covers only non-cube (pure AIV) graphs, so the default true here is the only correct value |

The lowering landing points of M1-M3 all already exist in the ascendc dialect; the gap is only at the AFIR layer.

## Software Functions

| Function | Content | Covers |
|------|------|------|
| F1 | S1 compiles, the queue materializes as a bidirectional TQueBind, and the artifact matches legacy | S1, M1 |
| F2 | S2 compiles: the vector side uses the existing queue, and the store side gets an explicit sync pair | S2 |
| F3 | S3 compiles: an MTE3→MTE2 explicit sync pair is inserted before the readback load | S3 |
| F4 | In S4, an explicit release-direction sync pair is inserted before the buffer is reused for writing (any last reader) | S4 |
| F5 | AFIR adds all-engine barrier and cross-core fence operations with lowering rules | M2, M3 |

## Design Constraints

- **Artifacts aligned with legacy**: the S1 artifact matches legacy codegen character for character, and no extra SetFlag/WaitFlag may be generated (the queue already contains the synchronization; stacking is double synchronization); S2-S4 artifacts are equivalent forms of legacy `TQueSync` (SetFlag/WaitFlag). The explicit sync lowering mechanism is already implemented (`Implementations/Synchronization.cpp:144/178`); reuse it, do not rebuild it;
- **ADR-12**: storage and synchronization are decoupled; do not introduce a queue abstraction; S1's queue materialization is an implementation choice at lowering time and does not change that architecture;
- **ADR-19**: a token carries a from/to pipe pair whose two ends differ; direction errors are rejected by the verifier;
- **Single-engine discipline of the Pipe enum** (`AFIREnums.td`): M2 does not add an "all" value to `afir.Pipe`; add an independent operation;
- **Handwritten skip semantics**: when any synchronization operation already exists in the function, `AFIRPipelineSync` skips entirely (`LoweringStage.cpp:26`); new operations must join that judgment set;
- **Graph rewrite determinism** (coding red line 5): sync insertion positions are decided by program order, not by hash table traversal order;
- **No external ABI/API changes**.

## Assumptions and Dependencies

Verified (re-checked on 2026-09-29 along with `84a9a00a`):

- The explicit sync lowering pattern exists and is reused by the broadcast feature (`SetFlag`/`WaitFlag` event numbers go through `TPipe::FetchEventID`);
- `PIPE_ALL`, `SyncAllHard/Soft`, the TQueBind operation set, and CodeEmitter printing all exist at the ascendc layer;
- The S1 artifact cross-check baseline exists (`test_codegen_kernel.cpp:4420`);
- The two negative lit cases (`afir_pipeline_sync_unsupported.mlir`, `afir_memory_allocate_queue_direction_conflict.mlir`) are located and will be flipped to positive when landing.

To be confirmed at the implementation stage:

- The implementation form of the bidirectional queue: extend `QueueType` to carry a position pair, or reuse the `TQueBind{Enque,Deque}TensorPosOp` variants with `srcUserPos`/`dstUserPos`; finalized at the implementation review;
- Consistency of the bidirectional TQueBind's runtime behavior with legacy is verified by the existing legacy cases and E2E numbers.

# Requirements Analysis and Design

## Overall Introduction

The extended transfer dispatch strategy:

```
Dependency transfer (producer engine → consumer engine, same buffer)
├─ MTE2→Vector, Vector→MTE3      : queue sync (current, unchanged)
├─ Vector→Vector                 : single-pipe barrier (current, unchanged)
├─ MTE2→MTE3, buffer consumed only by a store and has a queue: bidirectional queue (S1)
├─ MTE2→MTE3, buffer also has vector consumption          : explicit sync pair transfer_in→transfer_out (S2)
├─ MTE2→MTE3, buffer has no queue (TBuf)        : deterministic error (out of scope, see below)
├─ MTE3→MTE2 (workspace readback)             : explicit sync pair transfer_out→transfer_in (S3)
└─ Last reader → reuse writer (buffer reuse WAR)  : explicit sync pair last reader's pipe → writer's pipe (S4)
```

The reason S1 uses a queue: the dependency shape matches the queue semantics (single producer single consumer, FIFO, engines on both ends), the hardware queue synchronizes implicitly, and the artifact matches legacy. The reasons S2-S4 use explicit synchronization: in S2 the same buffer has consumption in multiple directions, in S3 the carrier is GM (no queue resource), and S4 protects the release ordering; none fits the queue shape.

A queue-less MTE2→MTE3 reports an error rather than falling back to an explicit sync pair: PipeBarrier orders only within the same pipeline, and there is no barrier available between MTE2 and MTE3; moreover, legacy resource allocation always gives queues to transfer buffers, so that shape does not occur in legacy, falling under "out-of-scope scenarios report errors explicitly per the deterministic unsupported principle".

Design principles:

1. Only sync operations and queue materialization are added; data flow is neither moved nor rewritten, ensuring rewrite equivalence;
2. The artifacts of the existing three transfers stay unchanged, locked by regression of the existing tests;
3. S2-S4 reuse the existing explicit sync lowering mechanism, with no new lowering framework.

## Functional Requirements

### Functional Requirement 1: S1 load Directly Connected to store (Including M1 Bidirectional Queue)

**Scenario**: data loaded in by load is stored out by store directly, without vector computation (GM → load → UB → store → GM).

**Current status**: `synchronizeTransition` has no MTE2→MTE3 branch and reports a compile error (`AFIRPipelineSync.cpp:425`); meanwhile the resource model restricts one queue resource to a single transfer direction (`CanonicalResources.cpp:82-84`), so a bidirectional queue cannot be generated.

**Goal**: compilation passes; the queue materializes as a bidirectional TQueBind; the artifact matches legacy and generates no SetFlag/WaitFlag:

```cpp
TQueBind<TPosition::VECIN, TPosition::VECOUT, 1> q0;
q0.EnQue(q0_buf);
q0_buf = q0.DeQue<uint8_t>();
```

**Design**:

1. Resource model (`CanonicalResources.cpp`):
   - The queue direction changes from the single value `queueDirection` to a direction set; a queue containing both TransferIn and TransferOut members is judged a bidirectional queue, which is legal, and the corresponding error is deleted;
   - `getPosition` (`:378-381`) and the queue type construction (`QueueType::get`, `:386`) are extended to support the position pair `(VECIN, VECOUT)`, with single-end behavior unchanged;
   - Validation: a bidirectional queue's members must have both direction kinds; missing either reports `kInvalidBindingDiagnostic`, forbidding the generation of an incomplete queue;
   - Adapt to the recent field evolution (the `size_from_resource` size either-or, the `canonicalResourceFactsAgree` unified field comparison, and the `slot_count` aggregation taking the max), without bypassing the unified validation.
2. Sync pass (`AFIRPipelineSync.cpp`): `synchronizeTransition` adds the MTE2→MTE3 branch, reusing `insertQueueSync` (its enqueue/dequeue logic is direction-independent, `:260-266`); the leading `PIPE_MTE2` barrier when the producer is MTE2 (`:336-338`) and the release barrier (`:347-352`, `releasePipe = PIPE_MTE3` for MTE3) apply directly as existing logic.
3. Lowering and printing: the `TQueBind` operation set and CodeEmitter printing already exist; only chaining is needed. Materialization reuses the existing mechanism where queue members share one `AllocTensor` (`e0f8e849`).

**Verification**: `afir_pipeline_sync_unsupported.mlir` is flipped to positive (asserting the TQueBind artifact); the codegen cross-check matches character for character; E2E numbers are correct.

### Functional Requirement 2: S2 Mixed Consumption (Explicit Sync on the store Side)

**Scenario**: the consumers of the same load result include both vector operators and a store.

**Current status**: the vector side goes through the existing MTE2→Vector queue path; the store side triggers the MTE2→MTE3 error.

**Goal**: the vector side keeps queue synchronization; the pass inserts `afir.event_record` (`from = transfer_in, to = transfer_out`) after the load and the corresponding `afir.event_wait` before the store, lowered to SetFlag/WaitFlag, equivalent to legacy `TQueSync`.

**Design**:

- Within the MTE2→MTE3 branch, dispatch by the buffer's consumer shape: store-only consumption takes the bidirectional queue (S1); with additional vector consumption, take the explicit sync pair; the criterion is judged once, uniformly, at the dispatch entry;
- Operand partitioning follows the `OperandPartition` three-section style (inputs / destinations / tmp buffers, `AFIRPipelineSync.cpp:379-389`): the tmp buffer section is read and written exclusively by the callee and **does not form a producer→consumer dependency edge**, so sync judgment targets only the inputs section. Note that this limits only the sync viewpoint; under the race-check viewpoint, tmp is booked by writes — two Ops sharing the same tmp buffer do form a real reuse race (the `collectAccesses` of `RaceCheck.cpp`). The premises of the two viewpoints differ, so there is no contradiction.

**Verification**: lit asserts that queue synchronization and the explicit sync pair coexist with correct directions; E2E numbers are correct.

### Functional Requirement 3: S3 Workspace Readback

**Scenario**: store writes an intermediate result to the GM workspace, and a later load reads it back from the same workspace; the dependency direction is MTE3→MTE2.

**Current status**: no MTE3→MTE2 branch, so a compile error; dependency collection skips GM destinations (`:194-196`), so that dependency is not tracked.

**Goal**: insert an explicit sync pair (`from = transfer_out, to = transfer_in`) before the readback load.

**Design**: dependency collection adds GM read/write pairing — the store's GM write set and the load's GM read set are paired by the same memref (the same SSA value, or judged aliased through `BufferAlias`); on a hit, insert the sync pair before the load. Reuse the existing alias analysis; do not add new analysis.

**Verification**: lit covers both same-value and alias workspace fixtures; E2E numbers are correct.

### Functional Requirement 4: S4 Buffer Reuse WAR Protection (Any Last Reader)

**Scenario**: after the last reader of a UB buffer, that buffer is reused for writing (the next iteration's load or another operator). If the reuse write completes before the last read, this constitutes a WAR race, with no compile diagnostic, manifesting only as wrong output data. Last read by store is the typical scenario; a buffer reused by a load after a vector operator's last read (Vector→MTE2 direction) is the same kind of scenario and is covered together.

**Current status**: the queue path already inserts a release barrier when the buffer is freed (`materializeQueueFree`, `:292-316`, already covering the V and MTE3 consumer kinds); the non-queue path and the explicit sync form have no systematic protection.

**Goal**: insert a release-direction explicit sync pair before the reuse write (`from = the last reader's pipe, to = the reuse writer's pipe`).

**Design**: last-consumer tracking (currently limited to the queue path) is extended to be path-unrestricted and reader-type-unrestricted (store / vector operators); on hitting "a reuse writer exists later in program order", insert the sync pair in the corresponding direction by the last reader's pipe, covering all release edges such as MTE3→MTE2, MTE3→Vector, and Vector→MTE2. WAR detection for cross-iteration multi-buffer rotation is out of scope this phase.

**Verification**: lit includes in-loop buffer reuse fixtures (one for store last read and one for vector-operator last read); E2E numbers are correct for loop scenarios.

### Functional Requirement 5: M2/M3 All-Engine Barrier and Cross-Core Fence

**Scenario**: the two legacy sync primitives have no corresponding expression in AFIR. All-engine barrier `PipeBarrier<PIPE_ALL>`: `afir.pipe_barrier` accepts only a single pipe and does not cross pipes. Cross-core fence `SyncAll`: AFIR has no corresponding operation. Their lowering landing points in the ascendc dialect both already exist.

**Goal**: AFIR adds two sync operations with lowering rules, supporting handwritten IR expression and use by later passes; they do not enter `AFIRPipelineSync` automatic insertion (the all-engine barrier is a fallback primitive, and automatic insertion conflicts with the minimal-sync principle; cross-core synchronization belongs to the scheduling layer, beyond the jurisdiction of a single-core function body).

**Design**:

1. IR (`Synchronization.td`): add `afir.barrier_all` (provisional name, no operands) and `afir.sync_all` (provisional name); the verifier restricts them to appearing only in `KernelBody` functions; naming is finalized at the implementation review;
2. Lowering (`Implementations/Synchronization.cpp`): `afir.barrier_all` → `ascendc.pipe_barrier` (`PIPE_ALL`); `afir.sync_all` → `ascendc.sync_all_hard`. This phase implements only the hard variant (no parameters); the soft variant carries `gmWorkspace` / `ubWorkspace` / `usedCores`, which is the superkernel feed-sync semantics, registered as a follow-up extension;
3. Consistency: the judgment set of `hasPipelineSynchronization` (`LoweringStage.cpp:26`) gains the new operations;
4. Checker: `RaceCheck` treats the two new operations as total-order points, terminating hazard queries that cross them.

**Verification**: lit asserts the lowering artifacts are `ascendc.pipe_barrier pipe_all` and `ascendc.sync_all_hard {isAIVOnly}`; UT (`SynchronizationTranslationTest`) pins the translated text `AscendC::SyncAll()`; on-board (910B3) verification that the protocol completes normally in a real kernel (`<false>` deadlocks under pure AIV emission; see implementation record items 16/17).

## Coverage Assessment (Inductor Non-CV Scenarios)

After this design lands, all transfers among the {MTE2, Vector, MTE3} three engines within a single-core function body have a sync scheme:

| Transfer | Status | Corresponding Inductor non-CV scenario |
|------|------|------------------------|
| MTE2→Vector | Existing | Routine input transfer |
| Vector→Vector | Existing | Operator chains |
| Vector→MTE3 | Existing | Routine output transfer |
| MTE2→MTE3 | Added by S1/S2 | Pass-through outputs (direct outputs in multi-output subgraphs), `to_copy`/clone-like nodes |
| MTE3→MTE2 | Added by S3 | GM staging when UB is insufficient, intermediate-result readback across multiple stages |
| Release direction (last reader → reuse writer) | Added by S4 | Tiling-loop buffer rotation reuse (Inductor fused kernels are all loop-structured) |

Boundaries not covered by this design but relevant to Inductor non-CV:

1. **MM/BMM epilogue fusion**: non-CV but on the Cube engine; the blocker is that Cube operator migration is incomplete (the Gen* passes explicitly reject it), not on the sync side. The sync infrastructure is ready: the token vocabulary and lowering already support the Cube pipe pairs (`mte2_mte1` / `mte1_m` / `m_fix` / `fix_mte3`, see `afir-synchronization-lowering.mlir`); when Cube migration lands, extending the branches per the S1-S4 pattern suffices;
2. **Cross-core reduction combine**: M3 only adds the vocabulary, with no automatic insertion (cross-core sync belongs to the scheduling layer); standard fusion with independent per-tile processing is not involved;
3. **Cross-subgraph dependency scheduling**: runtime scheduling after multi-subgraph aggregation is not this pass's responsibility.

## Nonfunctional Requirements

### Maintainability

New branches converge into the `synchronizeTransition` dispatch structure; the S1/S2 shape criteria are judged in one place; the resource model comments explain the judgment rules for the single-end/bidirectional queue forms; new operation definitions continue the existing comment style.

### Testability

One lit fixture per scenario (positive asserting artifacts, negative asserting diagnostics); S1 cross-checked against legacy codegen; E2E on-board numeric verification (including the loop buffer reuse case).

### Portability

The AFIR `Pipe` is an abstract engine (ADR-20); explicit sync lowering maps through the backend implementation registry, without affecting the reference backend; bidirectional queue materialization is encapsulated in the conversion layer and does not enter AFIR.

### Reliability

A compile-time diagnostic when a bidirectional queue's member directions do not line up, forbidding the generation of an incomplete queue; unrecognizable shapes keep reporting errors explicitly, with no silent degradation; pass failure goes through the existing materialization rollback mechanism, and exception branches leak no resources.

### Cross-Feature Impact

Item by item per [cross_feature_check.md](../../../../docs/guidelines/cross_feature_check.md):

| Scenario | Applicability | Analysis |
|------|--------|----------|
| SuperKernel Python API | Not applicable | Does not modify any code of `super_kernel/` |
| SuperKernel C++/AOT API | Not applicable | SK uses an independent JIT text generation path; no `libascendsk.so` behavior changes |
| Autofuse graph optimization | Applicable (weak) | Adds no optimize pass and does not change the ASCIR graph; only sync edges are added, with data edges unchanged |
| Autofuse Codegen/Backend | Applicable | MLIR path artifacts change: four scenarios go from compile errors to correct artifacts; legacy codegen has zero changes and serves only as the cross-check baseline |
| AscendC API / Runtime interaction | Applicable | Artifacts use only existing open AscendC APIs; no new `rt*`/`aclrt*` calls; the `TQueBindFreeTensorOp` release path covers exception branches |
| Python/C++ mixed bindings | Not applicable | No binding changes |
| Build and packaging | Applicable (weak) | Only adds source files to CMakeLists, with no build logic or artifact content changes |
| Testing and coverage | Applicable | Adds lit/UT/E2E, writing failing cases first per TDD |
| Performance and logging | Applicable | The compile-time traversal magnitude is unchanged; no runtime logging is added |
| Compatibility | Applicable | Existing artifacts unchanged; "error → pass" is this requirement's target behavior; no ABI/API changes |

## Performance

### Compilation Duration

`AFIRPipelineSync` is an O(ops × operands) single-pass scan; the new branches change only dispatch, not traversal; S3's GM pairing reuses the existing `BufferAlias` analysis results. The compilation duration magnitude is unchanged.

### Execution Performance

The S1 artifact matches legacy TQueBind, with zero extra sync instructions; S2-S4 artifacts are equivalent forms of legacy SetFlag/WaitFlag. No new runtime overhead relative to legacy.

### Memory and Artifact Size

The bidirectional queue reuses the same buffer group members (the existing aggregation mechanism), adding no UB usage; the two new operation definitions and lowering rules have a negligible impact on compiled artifact size.

## API Design

### Description of New/Modified APIs

All are compiler-internal APIs, with no external C++/Python API and no ABI:

| API | Type | Description |
|------|------|------|
| `afir.barrier_all` (provisional name) | New IR operation | No operands; lowered to `ascendc.pipe_barrier` (`PIPE_ALL`) |
| `afir.sync_all` (provisional name) | New IR operation | This phase implements the hard variant; lowered to `ascendc.sync_all_hard` |
| Queue direction model | Internal data structure | The direction single value becomes a direction set; the queue type supports a position pair |
| `synchronizeTransition` dispatch | Internal function | Adds MTE2→MTE3 / MTE3→MTE2 / WAR branches and the S1/S2 shape criteria |

### API Check Items

| Check Item | Sub-item | Involved | Description |
|--------|----------|----------|------|
| API description | Whether API review is required | Yes | New operation naming and semantics are finalized with the design review |
| API description | Whether supplementary documentation is required | Yes | The operation definitions are the documentation (`-gen-dialect-doc`) |
| API compatibility | Whether behavior is compatible | Yes | Existing artifacts unchanged; additions only |
| API compatibility | Whether ABI/API is compatible | Not involved | No external ABI/API |
| API constraints | Whether errors are clearly reported when constraints are violated | Yes | The verifier and compile diagnostics follow the existing prefixes |
| API testing | Whether standalone API test cases are required | Yes | lit asserts the lowering artifacts operation by operation |

## Software Design

### Key Data Structures

- **Queue direction set**: the queue direction of `CanonicalResourceInfo` changes from the `TransferDirection` single value to the `{In, Out}` set; single-end/bidirectional form judgment and position derivation concentrate in `getPosition`;
- **Consumer shape**: the consumer engine set aggregated by buffer, as the dispatch input of S1/S2 (reusing the `lastQueueConsumers` aggregation style, extended to be not limited to the queue path);
- **token**: `!afir.token<from, to>`, an existing type, unmodified.

### Key Technologies/Algorithms

- **Dependency pairing**: the existing `operationOrder` / `destinationProducers` / `lastQueueConsumers` cover the pairing inputs of S1/S2/S4; S3 adds GM read/write pairing (SSA same-value first, aliases through `BufferAlias`);
- **Determinism**: insertion positions are decided by program order (`operationOrder`); `DenseMap` is used only for lookups;
- **Event number assignment**: event number assignment for explicit sync lowering goes through the existing DAG coloring / `FetchEventID` mechanism; the pass layer is unaware of it.

### Process Design

```
AFIRMemoryAllocate: resource planning → queue direction set (new bidirectional judgment) → materialize queues/Buffer
AFIRPipelineSync:  dependency collection (new GM pairing, path-unrestricted last consumers)
                    → per-transfer dispatch (three new branches + S1/S2 shape criteria)
ConvertAFIRToAscendC: queue → TQueBind materialization (existing);
                      explicit sync → SetFlag/WaitFlag (existing);
                      new ops → PIPE_ALL / SyncAll (two new lowering rules)
```

Exception flow: unrecognizable shapes terminate with an error (current semantics); resource materialization failure goes through the existing `createdOps` rollback.

### Changes to Submodules

(The actual change surface after implementation; differences from the original draft are in the implementation record at the end.)

| File / Directory | Changes |
|-------------|--------|
| `conversion/AFIRToAscendC/AFIRPipelineSync.cpp` | `synchronizeTransition` adds the MTE2→MTE3 branch (S1/S2 shape criteria judged once); S3 GM read/write pairing and S4 last-reader tracking (view-value granularity, same-iteration program order); S2 release barriers aggregated by reader pipe; delayed replacement of `ascendc.queue` → `ascendc.que_bind` for the bidirectional queue; follows the `OperandPartition` three-section style |
| `conversion/AFIRToAscendC/MemoryAllocate/` | Zero changes (bidirectional materialization moved into the sync layer; see implementation record item 1) |
| `dialect/AFIR/IR/Ops/Synchronization.td` / `.cpp` | Adds `afir.barrier_all` / `afir.sync_all` and the KernelBody residency verifier |
| `conversion/AFIRToAscendC/Implementations/Synchronization.cpp` | The new operations' lowering patterns (`PIPE_ALL` / `sync_all_hard`) and mapping registration |
| `conversion/AFIRToAscendC/LoweringStage.cpp` | The `hasPipelineSynchronization` judgment set gains the new operations |
| `dialect/AFIR/Transforms/LoopGenerate.cpp` | The `isSynchronizationOperation` list gains the new operations (missed by the original draft) |
| `dialect/AFIR/Analysis/RaceCheck.{h,cpp}` | Treats the new operations as total-order points (program-order position judgment) |
| `api/ascendc/` (ascendc dialect) | The upstream `OpBlockSync.td` `SyncAllHardOp` sets `genEmitter = 0` (registered in the README §4 exception list); handwritten printing and registration in the subtree `Autofuse/BlockSync.{h,cpp}` + `Autofuse/Ops.h` |
| `test/` (lit / ut / e2e) | Adds S1/S2/S3×2/S4/FR5 positive and negative lit cases, RaceCheck positive/negative contrasts, gtest residency cases, and the CPU and NPU E2E `load_store_direct` |

### Error Handling

#### System Errors

Pass failure goes through the existing `signalPassFailure`; resource materialization failure goes through the existing rollback list; no new system-level error paths.

#### API Errors

- IR verifier: the new operations' function role constraints and variant legality; single wait per token (existing);
- Compile diagnostics: scenarios such as misaligned bidirectional queue member directions and undecidable S3 aliases output location information prefixed with `kInvalidBindingDiagnostic` / `kUnsupportedOperationDiagnostic`, in a style consistent with the existing one.

## Security Check

Item-by-item check per [Coding Redlines](../../../../docs/guidelines/codeing_redline_en.md): no sensitive information hardcoding; resource sizes and offsets reuse the existing overflow and non-negative checks (the `cf.assert` series of `CanonicalResources.cpp`), with the new path reusing rather than bypassing them; the `TQueBindFreeTensorOp` release covers exception branches (existing mechanism); no external ABI/API changes; only sync edges are added with data edges unchanged, and insertion positions are decided by program order (graph rewrite equivalence and determinism); no runtime calls involved; no logging added. Conclusion: no red line is touched.

## Compatibility Check

- The artifacts of the existing three transfers stay character-for-character identical, locked by regression of the existing lit cases (`afir-pipeline-sync-produces-afir.mlir` and others);
- The handwritten skip semantics of `hasPipelineSynchronization` stay unchanged (new operations joining the set is a necessary consequence of rule consistency);
- The four scenarios going from compile errors to compilation passing is this requirement's target behavior; `afir_pipeline_sync_unsupported.mlir`
  is flipped to positive (renamed `afir_pipeline_sync_load_store_direct.mlir`, and the fixture is S1's test input);
  `afir_memory_allocate_queue_direction_conflict.mlir` stays negative — its members are two side-by-side pieces of storage,
  and the store reads an offset never written to; that is not a legal bidirectional shape (see implementation record item 3);
- Installation directories, script parameters, Python packages, and historical artifacts are unaffected.

## Test Design

### Test Boundary

Entries: handwritten AFIR fixtures and E2E frontend graphs. Exits: IR assertions after PipelineSync and MemoryAllocate (lit), generated cpp cross-checked against legacy (UT), on-board numbers (E2E). No runtime stubs.

### Test Case Design

| Test Category | Key Test Item | Test Method | Case Type |
|----------|------------|----------|----------|
| Functional | S1 produces a bidirectional TQueBind with no SetFlag/WaitFlag | lit (flipping the `afir_pipeline_sync_unsupported.mlir` fixture) | UT(lit) |
| Functional | S1's generated cpp cross-checked against legacy | codegen UT, expecting the text `TQueBind<TPosition::VECIN, TPosition::VECOUT, 1> q0;` | UT |
| Functional | S2 queue synchronization and the explicit sync pair coexist with correct pipe pairs | lit | UT(lit) |
| Functional | S3 explicit sync pair before the readback load (`transfer_out→transfer_in`) | lit (same-value and alias workspace fixtures) | UT(lit) |
| Functional | S4 release-direction explicit sync pair before the reuse write (store last-read and vector-operator last-read fixtures) | lit (including in-loop reuse fixtures) | UT(lit) |
| Functional | New operations lower to `PIPE_ALL` / `sync_all_hard` | lit | UT(lit) |
| Exception | Bidirectional queue member directions misaligned → diagnostic | lit negative | UT(lit) |
| Exception | New operations appear outside KernelBody → verifier rejects | UT (extending `AFIRSynchronizationTest.cpp`) | UT |
| Exception | Existing negative cases regress (token same pipe, cross-block sync) | Existing cases untouched | UT(lit) |
| Performance | New scenarios do not degrade compilation duration | Manual comparison (optional) | Manual verification |
| Compatibility | The three existing transfer artifacts unchanged; the two negative lit cases flipped | Full regression of existing lit + rewriting the two cases | UT(lit) |
| Cross-feature | S1/S4 E2E numbers (including NPU) | E2E scripts | ST/E2E |

### Test Commands

```bash
# MLIR UT/ST (lit + gtest)
bash scripts/test/run_autofuse_test.sh -u -s -m mlir -j 10

# codegen cross-check UT
sh build.sh -u --module=autofuse_framework -j 8

# E2E
sh build.sh -s --module=autofuse_e2e -j 8
python3 autofuse/mlir/test/e2e/npu/load_add_store.py        # existing regression
python3 autofuse/mlir/test/e2e/npu/load_store_direct.py     # new: S1 pure transfer
```

Expected: all green; `load_store_direct.py` on-board numbers align with eager.

## Implementation Record (2026-10-09)

Implemented per this document. The four implementation decisions that deviate from the design body were all forced by correctness issues discovered during implementation, recorded item by item:

1. **Materialization location of the bidirectional queue (M1)**: the "resource model direction set + `getPosition` position pair" scheme was not adopted; instead,
   after the S1 dispatch hits, `AFIRPipelineSync` delays replacing `ascendc.queue` with `ascendc.que_bind`
   (`QueBindType<VECIN, VECOUT, 1>`, with the depth template aligned to legacy at 1). Reason: S1 and S2 are indistinguishable at the direction
   aggregation level (both bind the load output to a store operand, with the direction set being {In, Out} in both cases); the bidirectional judgment
   must depend on the shape criterion "whether the store is the only consumer", and that criterion belongs to the sync layer's responsibility; finalizing early at the resource layer would
   wrongly materialize S2's queue as bidirectional and break the vector side's VECIN flow. The delayed replacement preserves the keys that each mapping recorded by the old queue value.
   `CanonicalResources.cpp` therefore has zero changes; the S1/S2 shape criteria concentrate in the
   MTE2→MTE3 branch of `synchronizeTransition` and are judged once, consistent with FR2's requirement.
2. **The S2 shape criterion must be finalized before rewriting**: queue synchronization replaces consumer operands, so by the time the scan reaches the directly connected store, the vector
   consumer has already disappeared from the user list. The collection stage (`collectProducersWithNonStoreConsumers`) pre-computes and caches the conclusion on the original IR.
3. **`afir_memory_allocate_queue_direction_conflict.mlir` stays negative** (differing from the expectation in the Compatibility Check section):
   the two members of that fixture are two **side-by-side** pieces of storage on the same queue resource (the In side's `%tmp0` and the Out side's `%tmp1` each occupy one offset), and the store reads an offset that was never written to — this is not legacy's bidirectional direct-connection shape
   (legacy's S1 is the store input directly connected to the load output, the same storage; see `store_op.x = load_op.y` at `test_codegen_kernel.cpp:5788`).
   Flipping it would generate a wrong artifact reading uninitialized storage, so the deterministic error is kept.
   The S1 capability is covered by the SSA direct-connection form (the flipped `afir_pipeline_sync_load_store_direct.mlir`).
4. **The sync-family op list is not only in `LoweringStage.cpp`**: the `isSynchronizationOperation` of
   `LoopGenerate.cpp` (sync primitives without `afir.sched` do not enter the loop tree) also needs
   `barrier_all` / `sync_all` added; the design document's original list missed it, and it has been added.
5. **Non-zero changes at the ascendc layer**: the cpp printing of `SyncAllHardOp` originally relied on tablegen auto-generation, but
   `SyncAll` is a template function (`SyncAll<isAIVOnly>()`), and a UnitAttr's bool template argument exceeds
   the expressive power of `paramTypeLists`. `genEmitter = 0` has been set in `OpBlockSync.td` and handwritten printing added
   (the handwritten printing and registration sit in the `Autofuse/` subtree; see implementation record item 10).
6. **Release barriers aggregated by reader pipe**: S2 makes the same queue potentially have both vector and store-out readers, so the queue release barrier changes from
   a single one (the pipe of the last consumer) to one per reader pipe (`queueConsumerPipes` bitwise aggregation);
   with a single-engine reader, the artifact is character-for-character identical to the existing one.

Implementation record (2026-10-10 review fixes, five findings from the PR #80 review):

7. **Event slots allocated per legacy discipline (high)**: the initial lowering used `FetchEventID` to take numbers one by one without holding them,
   so overlapping same-kind sync pairs would share the same event number (on hardware, either hanging or losing ordering), and the pass-side comment
   "each holds one event slot" contradicted the facts. Changed to the record side holding the slot through `AllocEventID` and the wait side
   returning it through `ReleaseEventID` after `WaitFlag`, consistent with the Alloc/Release discipline of legacy `SyncMte3ToMte2`/`SyncMte2ToMte3`
   (`codegen_kernel.cpp`): overlapping pairs each hold different slots, returned for reuse after ordering completes.
8. **Explicit sync pairs gain a same-block check (medium-high)**: S3/S4 build pairs by merging per buffer, with no SSA data edge
   guaranteeing that def dominates use; cross-loop nesting (store in the axis 0 loop, load in the nested inner loop) would generate illegal IR whose token use is not dominated by its def, and the Alloc/Release execution counts would no longer be balanced. The `insertExplicitPairSync`
   entry uniformly rejects cross-block pairing (same style and wording as the existing `collectDestinationDependency` criterion),
   and the negative fixture `afir_pipeline_sync_workspace_readback_across_nests.mlir` is added.
9. **S4 converges to per-pipe last readers + member-view merging (low)**: the initial version built an edge for every preceding reader
   (a direction-safe superset), which did not match this design's "insert per the last reader's pipe" and enlarged the event-slot conflict surface. Changed to
   record the last reader per (storage, reader pipe), with the writer building edges only with each pipe's last reader; the storage merge key stops at
   the **member byte-view (SubIndex) granularity** — the materialization normalization chain `ReinterpretCast(SubIndex(
   TBufGetTensor(tbuf), offset))` stops once it walks past ReinterpretCast, so members that hit the same member, or are on the same TBuf with different
   offsets and disjoint (including reuse groups with the same buffer_id but different reuseId), are not wrongly merged (they need no WAR
   edge anyway). A multi-reader fixture is added, asserting a single edge.
10. **api/ascendc customization moved back into the `Autofuse/` subtree (medium)**: the initial version put the handwritten
    printing declaration/implementation of `SyncAllHardOp` into the upstream `Basic/BlockSync.{h,cpp}` and registered it into the upstream `PrintableOpTypes`,
    violating README §4 "customizations always go into the subtree". Three moves out: declaration in `Autofuse/BlockSync.h`,
    implementation in `Autofuse/BlockSync.cpp` (no CMake change needed thanks to GLOB_RECURSE), and registration into
    `autofuse::PrintableOpTypes` of `Autofuse/Ops.h`; the upstream keeps only `OpBlockSync.td`'s
    `genEmitter = 0` (TableGen cannot reopen it, same kind as `VecScalarL2Op::isSetMask`),
    registered into the README §4 exception list.
11. **Runtime verification completed (medium)**: initially only S1 had a runtime case. Added the CPU E2E
    `workspace_readback` (store→GM workspace→load readback; under CPU debug, MTE3_MTE2's
    `WaitFlag` is not a no-op (`kernel_event.h` exempts only the 3510 architecture), the readback ordering really executes,
    and the artifact is asserted to contain the MTE3_MTE2 Alloc/Wait/Release trio with value = 4x); added the NPU script
    `mixed_consumption.py` (S2: dual outputs of `x + 1` and `x.clone()`). Limitations recorded faithfully:
    under CPU debug, WaitFlag for events involving V is a no-op, so S2/S4's cross-engine ordering and multi-pair overlap shapes
    can only be verified on board; S3's GM WAR direction (store overwriting after the load reads) is likewise not covered by legacy
    (`WaitInputMte` builds edges only by SSA relations) and stays out of this phase's scope.

Implementation record (2026-10-10 second-round review fixes):

12. **S3/S2 merging converges concurrent event slots (medium)**: the Alloc/Release fix solved slot **reuse**, but building pairs per writer/per store still makes the number of overlapping pairs grow with the member count: N stores on the same workspace root plus one readback (each stage writing a sub-region is the typical shape) produce N concurrent MTE3_MTE2 slots, and S2's one load feeding M directly connected stores is similar — once QUE_MAX_EVENT is exceeded (8 on 2201 and the like, 4 on other architectures,
    `kernel_macros.h`), `AllocEventID`'s sff0 returns an out-of-bounds event number (debug assertion; release
    silently bad id). S3 changes to building a pair only between each load and **the last writer in program order on that root** (GM writers are all on MTE3,
    and same-pipe program order makes the last writer's record cover all preceding stores); S2 changes to building a pair only between each load and **the first**
    directly connected store (the wait blocking the first store covers the later stores by program order). Both concurrent
    slot requirements converge to 1. Together with S4's "per-pipe last reader", they form three directions of the same axiom.
13. **Dangling record rejection (verifier, weakened version)**: the other half, symmetric to the existing "a token can be waited only once" —
    a record nobody consumes holds a slot through `AllocEventID` at the lowering layer with no one calling `ReleaseEventID`; the failure form of the slot leak is later same-kind records getting out-of-bounds event numbers. No strong check of "waited exactly once":
    cross-iteration carrying (a token passed through scf.for's iter_args / yield to the next iteration's wait,
    `AFIRRaceCheckTest.AcceptsLoopCarriedWriteAfterReadGuardedByACarriedEvent`) is a legal idiom, whose last iteration's record is by construction not waited on and leaks one slot — a strong check would reject it. Landed as "the token is consumed at least once": intercepting dangling records in handwritten IR. Pairs generated by the pass are always paired.

Implementation record (2026-10-12 merging af-mlir and test redundancy review):

14. **Merging af-mlir's parallel S1 implementation; queue-less semantics converge to an error**: the af-mlir side (5995fe88 /
    cf238413) implemented MTE2→MTE3 in parallel with this document. Merge trade-offs: dispatch keeps this branch's
    `synchronizeTransferInToTransferOut` (covering S1/S2, a superset of the upstream inline version);
    `getPipeline` adopts the upstream AFIR_TransferIn/Out trait version (the op list would misjudge the newly added
    `afir.nddma` as a Vector operator); **the queue-less (TBuf) direct connection changes from "falling back to an explicit sync pair" to a deterministic error** — this branch's initial `!origin.queue` event-pair fallback was beyond this design's scope, converging per the
    "deterministic unsupported" principle (the Introduction section) and aligning with the upstream
    `afir_pipeline_sync_unsupported.mlir` (the TBuf error version); `Autofuse/Ops.h` and the e2e `CMakeLists.txt` keep both sides' additions.
15. **Test redundancy review fix**: the `multi_writer_readback` fixture gains the first store's `MULTI-NEXT` assertion
    (no record between store1 and reloaded), which together with the last store→record NEXT pins item 12's S3 last-writer merging; regressing to the per-writer form fails; two verifier-polarity UTs in
    `AFIRSynchronizationTest` duplicated with lit are deleted (the negative
    `afir_synchronization_invalid.mlir` already covers and pins the error text, and the positive
    `afir-synchronization-lowering.mlir` already covers them), keeping the two that lit cannot do: MemoryEffect/CSE.

Implementation record (2026-10-15 on-board verification fix):

16. **M3 cross-core fence changed to land on `SyncAll<true>` (high; deadlock measured on 910B3)**: the initial version moved legacy's
    `SyncAll<false>` over as-is as M3's landing point, missing its precondition — `<false>` is the AIC+AIV
    mixed-mode protocol (the AIV side's `wait_flag_dev(SYNC_AIC_AIV_FLAG)` waits for a flag **only AIC will set**),
    and legacy uses it only in mixed-mode contexts (`GenCubeCommonFuncForAIV`) or branches by `mix_mode`. Meanwhile MLIR codegen falls back to legacy for `IsCubeFusedScheduled` and itself
    produces only pure AIV kernels — `<false>` on this route deadlocks **always**. Judgment and fix followed the
    `autofuse/mlir/AGENTS.md` §3.4/§3.5 chain with an artifact-level A/B (same kernel, same position, only the template argument swapped):
    `SyncAll<false>()` hung with zero output for 120s (exit 124), while `SyncAll<true>()` and
    `SyncAll()` (whose default is true) got all numbers right without hanging. Fix: lowering sets `isAIVOnly` explicitly
    (`rewriter.getUnitAttr()`), not relying on the `UnitAttr` default (unwritten = false = the sealed side).
    lit gains the `{isAIVOnly}` assertion, and UT gains the `AscendC::SyncAll()` text pin. This item shares its origin with
    AGENTS §3.3's "default polarity": when mirroring a template argument across languages, which side the `UnitAttr` default lands on must be checked separately.

Implementation record (2026-10-15 second correction: retracting the api/ascendc printing customization):

17. **Retracting the handwritten printing package of `SyncAllHardOp`, returning to the tablegen auto emitter (medium)**: the `genEmitter = 0` + `Autofuse/BlockSync.{h,cpp}` handwritten printing package of items 5/10 was motivated by "printing `isAIVOnly` faithfully as a template argument". Re-examined after the item 16 fix: within the non-cube scope this attribute is always true, and the auto emitter's output `AscendC::SyncAll()` (default `isAIVOnly = true`) and the handwritten version are **the same template instance, behaviorally character-for-character equivalent** (bidirectionally measured on 910B3); moreover, the auto version structurally cannot print `<false>`, which in turn seals off the possibility of the deadlock value appearing. The only gain of the handwritten faithful printing would be "expressing `<false>` under future mixed mode" — while mixed mode currently falls back to legacy, an uninitiated follow-up design. Per the principle "upstream sync files (`Basic/OpBlockSync.td` comes from PyAsc sync) should not be changed unless necessary",
    everything is retracted: `OpBlockSync.td` / `Autofuse/Ops.h` / the README §4 exception registration revert to baseline, and
    `Autofuse/BlockSync.{h,cpp}` is deleted; the `isAIVOnly` attribute at the lowering site is kept as an IR-layer intent
    declaration (consistent with `GenKernelEntry`, and also the knob for choosing the protocol under future mixed mode). When mixed mode is introduced in the future, two things must be done at once: take `isAIVOnly` per the emission mode, and restore printing that can express the template argument
    (verified on board separately at that time, per the lesson of item 16).

Verification record (2026-10-12 full re-test after merging af-mlir, in-container `check-lit-mlir` / `check-ut` /
`check-e2e`): lit 199/199 (+23 are upstream-added cases, including its TBuf-error unsupported version and
the positive case afir-transfer-load-store-mte2-mte3); gtest all passing (`AFIRSynchronizationTest`
with 2 remaining); CPU E2E all green.

Verification record (2026-10-10 re-test after review fixes): lit 176/176 (new across_nests negative fixture); gtest 58/58; CPU E2E all green, with the new `workspace_readback` in two shapes (the readback ordering really executes under CPU debug: the generated artifact is asserted to contain the `AllocEventID/WaitFlag/ReleaseEventID<MTE3_MTE2>` trio, with outputs = 2x / 4x on the two paths).

Verification record (2026-10-09, in-container full `check-ut` / `check-e2e`):

- lit 175/175 passing (including the two flipped/new S1 and S2 fixtures, S3 same-value/alias, S4's two last-read kinds,
  and FR5's lowering/verifier/RaceCheck positive and negative cases).
- gtest 58/58 passing, of which `AFIRSynchronizationTest` has 4: sync primitive side-effect declarations
  (not DCE/CSE-able), same-kind records not interchangeable, and the residency constraints of total-order primitives in both directions.
  (Negative assertions use the parse-failure polarity + `ScopedDiagnosticHandler` swallowing diagnostics; the kernel body functions of positive cases need `private` visibility.)
- CPU E2E all 124 cases green, including the new `load_store_direct` in two shapes (`128x128x128` regular and
  `1x67x209` irregular), asserting a `TQueBind<VECIN, VECOUT>` declaration with no SetFlag/WaitFlag and
  values equal to the inputs.
- The NPU E2E script `load_store_direct.py` is in place awaiting the board.
- Build note: with `ENABLE_AUTOFUSE_MLIR=ON` + `ENABLE_AUTOFUSE_MLIR_TESTS=ON`, `CANN_3RD_LIB_PATH` must point to the complete third-party directory containing the boost sources and lib_cache (this repo's
  `output/third_party`); the default fallback `third_party/` triggers a boost source bootstrap failure.

## Acceptance Criteria

1. All 7 items of the missing list are closed: S1-S4 compile and E2E numbers are correct; the M1 bidirectional queue can be generated; the M2/M3 new operations are expressible, lowerable, and checkable;
2. S1's generated cpp matches legacy character for character (the `TQueBind<VECIN, VECOUT, 1>` declaration with EnQue/DeQue, and no extra sync instructions);
3. The artifacts of the existing three transfers are unchanged, with full regression of the existing lit/UT/E2E passing;
4. The two negative lit cases are flipped to positive, and the new cases cover both functional and exception kinds;
5. No new default logging and no coding red lines touched;
6. The follow-up dependencies of Category B are registered in the dependency list of the layering refactor design; this design updates its status with the implementation.
