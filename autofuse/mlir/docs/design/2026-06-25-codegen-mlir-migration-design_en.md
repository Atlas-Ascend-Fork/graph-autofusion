# Design of Migrating the autofuse Codegen Module to MLIR

English | [简体中文](./2026-06-25-codegen-mlir-migration-design.md)

> **2026-10-22 status update**: The production MLIR Codegen routing, AFIR→AscendC, and the legacy/MLIR comparison entry have landed,
> with the switch `AF_ENABLE_MLIR_CODEGEN`; the complete ATT/Schedule migration and legacy retirement remain long-term goals.
> The following legacy dates' status and code inventory are the historical baseline, and must not be used to judge that the production chain has not been integrated. The current flow is in
> [Pass pipeline](2026-08-05-afir-to-ascendc-pass-pipeline-design_en.md) and the [document index](../README_en.md).

> Status: Draft. Phase 1 infrastructure and the AFIR bridge are implemented, and the complete Codegen migration is not yet finished
> Date: 2026-06-25
> Major updates: re-sorted against the mlir-af code on 2026-06-27; Phase 2 started and `codegen/` reviewed on 2026-07-05
> Status re-check date: 2026-08-06
> Implemented: optional MLIR build, official PyAsc integration, `af-opt`/LIT, the ScheduledResult → AFIR debug bridge, the AFIR dialect,
> symbolic basics, and the ABI/signature/loop basics of AFIR → AscendC.
> Not implemented: the production MLIR Codegen routing, the complete AFIR → AscendC conversion, the legacy/MLIR dual-path A/B, ATT/Schedule
> migration, and legacy Codegen retirement. `AF_MLIR_CODEGEN` in the text is still a planned interface and does not exist in the current code.
> Review note: some line numbers and module ownership in early documents are stale, and this document has been re-located against the code of 2026-07-05. Pay special attention:
> `CheckGraphValidity` is at `codegen_graph_check.cpp:235`; `MaterializeTilerAndTPipe` is a function planned for extraction, and the current logic
> is still inside `ParseGraph:1926-2040`; `tiling_key` numbering comes from `AppendFuncCall:3182-3197`; tiling data field names are defined in
> `codegen_tiling_data.cpp:108-141`; cube goes through `GenCube*` in `codegen_kernel.cpp` and
> `codegen_tiling_cube_wrapper.h`, not the `api_call/` directory. New coupling points are in subtasks 2 and 3 of Section 4.1.
> Scope: the autofuse `codegen/` module
> Reference: Ascend-MLIR-gsr (`gitcode.com:niuyuhu/Ascend-MLIR.git`, branch `dev-gaoshuer`, local `/Users/neo/Code/Ascend-MLIR-gsr`)

---

## 0. Design Document Check Results (required by AGENTS.md)

- [x] **Cross-feature impacts**: checked item by item per `docs/guidelines/cross_feature_check.md` (see Section 9). This design changes only the inside of `codegen/`; SuperKernel, `optimize`/`ascir`/`att` are untouched; the external contract (`FusedScheduledResult` in / `CodegenResult` out) is unchanged.
- [x] **Coding red lines**: read `docs/guidelines/编码红线.md` and checked item by item (see Section 9). This design is pure refactoring/migration: no hard-coded chip branches are added, the external ABI/API is not changed, and graph rewrite determinism is not changed (codegen is a pure emitter without passes); resource lifecycles are handled explicitly at the retirement Stage.
- [x] **Test design**: Stage 0 runs full-scenario regression for every extracted sub-step; Stages 2-5 do dual-path A/B numeric + performance comparison; Stage 6 does MLIR-only end-to-end + longrun (see Section 8).
- [x] **Performance evaluation**: Stage 1 introducing pre-compiled LLVM/MLIR and PyAsc source integration increases compilation duration (one-time, not runtime); runtime codegen remains one-shot emission, and kernel execution performance is guaranteed not to degrade by the behavioral equivalence gate (see Section 7).

---

## 1. Background and Goals

### Reading Guide

This document is long and can be read in the following order:

1. Read 1.3 and 1.5 first to confirm the goals and boundaries of this migration.
2. Then read Section 3 to understand the seven implementation stages and the acceptance gate of each stage.
3. When preparing to implement a stage, read the code anchors and task breakdown in Section 4.
4. `mlir-af` is used only to show which MLIR shapes have been validated. It is not the product implementation, nor the behavioral baseline.

The whole document has one main line: first split the existing Codegen into verifiable steps, then progressively switch the internal representation to MLIR, and finally delete the legacy
Codegen. The external inputs, outputs, and kernel behavior remain compatible before and after the migration.

### 1.1 Background

Autofuse currently still uses C++17 custom IR (`af::AscGraph`/`AscNode`, serialized through protobuf) for tensor compilation and code generation.
The repository has added an MLIR sub-project disabled by default and the AFIR debug bridge, but the production Codegen still goes through the legacy path. The current main flow is:

```
ascir(reg_func) ─┐
graph_metadef ───┼─> optimize ─> [FusedScheduledResult] ─> codegen ─> Ascend C source string
ascendc/api ─────┤        ^                                       │
                 │        └── att(tiling gen) <───────────────────┘
                 └──> compiler/py_module(orchestrate optimize+codegen)
```

`codegen` receives `ascir::FusedScheduledResult` and outputs `CodegenResult`. The input is defined in `common/schedule_result.h`; the output is defined
in `codegen/codegen.h`, containing `kernel`, `tiling_data`, `tiling`, `infer_shape`, and `proto`. The Ascend C source code
is then compiled into kernel binaries by the Ascend compiler.

The existing Codegen keeps state in C++ objects and generates Ascend C through string concatenation:

- `ApiCall` is a virtual base class; each operator family overrides `Generate(...)` and writes API calls into `std::stringstream`.
- `Loop` is the loop tree. Tree nodes represent axes, and leaves hold `ApiCall*`; `ConstructFromNodes` builds the tree, and `Generate` outputs nested `for`.
- `Tiler`, `TPipe`, `Tensor`, `TQue`, `TBuf`, and `MergeScope` manage axes, queues, buffers, and their reuse relationships.
- Chip differences are scattered in `npu_arch` and `soc_version` string branches.

This implementation works, but intermediate states are hard to serialize, and scheduling decisions and emission logic are interwoven. Directly replacing it with MLIR Ops would only
keep the original coupling, so this design sets "internal decoupling" as the first step.

### 1.2 Reference Baseline: the Positioning of mlir-af

This document abbreviates the `dev-gaoshuer` branch of Ascend-MLIR-gsr as `mlir-af`.

`mlir-af` is an experimental implementation. It re-implements parts of the schedule, tiling, and codegen flows with MLIR passes, proving that this technical route can
run through, but it does not cover all Autofuse capabilities and has not completed product acceptance.

This design only borrows the validated MLIR expressions and pass boundaries from it, does not copy code directly, and does not take its functionality or behavior as the product baseline. Any
capability not covered or simplified by `mlir-af` is re-designed against the current legacy Codegen behavior and verified by regression.

Code verification yields three conclusions:

- The actual pass system consists of `auto-fuse-*`, `ascendc-*`, and `linalg-to-ascendc`. The dev-nyh five-phase naming in early documents
  does not exist in the code.
- The `auto-fuse-codegen` pipeline contains 29 passes, covering graph canonicalization, symbolic Shapes, scheduling loop building, bufferize, AscendC
  lowering, tiling data packing, and final translation. The concrete order is in `lib/Conversion/AutoFuse/Pipeline.cpp:59-152`.
- The main path uses `AFIR`, the `ascendc`/`emitasc` provided by PyAsc, and standard MLIR dialects. `AFIR` is an abstraction of AscGraph,
  not a field-by-field mapping of protobuf. `TmTensor` is used only for the attention stub.

When Autofuse officially integrates PyAsc, it uses the official `https://gitcode.com/cann/pyasc.git` submodule and the in-repo patchset, without depending on personal forks.

### 1.3 Goals

Phase 1 is the scope of this design: replicate the existing Codegen behavior on the MLIR infrastructure, and eventually replace the legacy Codegen.

- "Faithful replication": cover all scenarios currently supported by autofuse, with the runtime behavior of the output kernels (numerics and performance within an acceptable range) consistent with the status quo; the Ascend C source code **may differ**.
- "Behavioral equivalence" rather than source-level identity: reduce migration cost, guaranteed by end-to-end numeric + performance regression.
- "Complete replacement" means deleting the legacy implementation, making MLIR the only path, and running through `optimize → codegen → Ascend C → compilation → execution`.
- The dual-path A/B is used only for migration and verification, not the final architecture.
- The design references the validated shapes of `mlir-af`, but implementation and acceptance still follow the current product behavior of Autofuse.

Phase 2 is designed separately: converge `npu_arch`, `soc_version`, and per-op branches into hardware description and registration interfaces.

### 1.4 Capabilities Not Implemented or Simplified by mlir-af

The following table lists Autofuse capabilities that `mlir-af` has not implemented or has only implemented in simplified form. When migrating these capabilities, do not compare directly against `mlir-af`; re-design per
legacy behavior and verify through regression.

| autofuse responsibility | mlir-af status | Evidence |
|---|---|---|
| Cache decision (`enable_cache`/cache condition recomputation) | **Not implemented**, simplified to the fixed GM→VECIN/VECOUT promotion + shared VECOUT heuristic of `insert-tile-buffers` | `lib/Conversion/AutoFuse/TileFuse/InsertTileBuffers.cpp:202-262`; grep `enable_cache` zero hits |
| reduce-mean tail-block Muls completion | **Not implemented**; mlir-af only does `reduce_sum`, with no mean tail-block ×recip | `lib/Conversion/LinalgToAscendC/ComputeReduce.cpp:605`; grep `Muls\|recip` zero hits |
| reduce `kAllLoad` (FullLoad) codegen | Enumerated but ∞-scored and never selected; codegen not completed | `include/Conversion/AutoFuse/TilePlan.h:55-59` |
| reduce `kRCore` frontend axis splitting (two-phase partial→combine) | Only the trailing `ascendc-rcore-combine` pass; frontend axis splitting incomplete | `Pipeline.cpp:151`; plan §3.3 marked as to-do |
| CV fusion Stage1/Stage2 division | **No stage division**, using a `CubeKind::MatmulVecFuse` single kernel (the cube output stays in UB for vector consumption); CubeEmitter is only Phase 4a (level-1 tile) | `TilePlan.h:30-38,106`; `lib/Conversion/AutoFuse/TileFuse/CubeEmitter.cpp:123` |
| `tiling_key` | **Completely removed** (v2.0 simplification), replaced by the `auto_fuse.tiling_infos` schema v2 | `docs/AscGraph_Mapping.md:676`; grep `tiling_key` zero hits |
| Multi-core decomposition (bind_block + multiple axes) | Simplified; `ascendc-parallelize` replaces only the outermost scf.for annotated with `ascendc.parallel` | `lib/Conversion/AscendCParallelize/AscendCParallelizePass.cpp:57` |
| Real tuning of `score_func` | Placeholder `costEstimate`; tuning left for later | plan §3.6/§8 |
| AFIR 1:1 with AscGraph protobuf | **No**, AFIR is a simplified abstraction (removing `SchedInfoDef`/`ApiInfoDef`/`tiling_key`, merging Mem into one, DataType using MLIR types) | `docs/AscGraph_Mapping.md:7,134-178,461-470,676` |

### 1.5 Scope Boundary

| Dimension | Handled in this phase | Not handled in this phase |
|---|---|---|
| Module | Inside `codegen/` | `optimize/`, `ascir/`, `att/`, `graph_metadef/` |
| External contract | Kept unchanged | The `FusedScheduledResult` input and the `CodegenResult` output structure are not changed |
| MLIR depth | The codegen internal working IR becomes MLIR | The upstream does not directly produce MLIR |
| Scenario coverage | Extended horizontally per operator family to all scenarios | None |
| Branch convergence | None | npu_arch/soc_version string branches (left for Phase 2) |

### 1.6 Key Constraints

1. Every Stage must pass numeric and performance regression; on failure it does not enter the next stage. Every Stage should be independently deliverable and rollback-able.
2. Stage 0 first splits the existing flow in pure C++ and freezes intermediate artifacts. Codegen itself is mainly responsible for emission; the currently interwoven scheduling responsibilities must first be
   separated explicitly before they can later map to suitable MLIR passes or emitters.
3. PyAsc is compiled together with Autofuse through `add_subdirectory`, providing the `ascendc` and `emitasc` dialects; LLVM/MLIR uses pre-compiled artifacts with a matching
   ABI.
4. The first vertical chain covers elementwise and broadcast, then adds elementwise and reduce, and finally extends to all scenarios.
5. The completion condition of Stage 6 is that the legacy Codegen has been deleted and the MLIR-only full flow passes. Completing dual-path coverage alone does not mean the migration is finished.

---

## 2. Overall Architecture

### 2.1 Target Architecture (MLIR as the codegen internal working IR)

The codegen internal data flow after migration:

```
                ┌─────────────────────────────────────────────────────────────┐
  ascir::       │  1. Bridge (Builder)                                         │
  FusedScheduled│     FusedScheduledResult ──────────────>  MLIR region        │
  Result        │       (axes/pipes/reuse/scheduling info)  (scf.for loop tree + │
  (unchanged)   │                                          ascendc.* op +      │
 ───────────────▶                                          emitasc types +     │
                 │                                          codegen.* attrs)    │
                 │                                                              │
                 │  2. Unified printer (Ascend C emitter)                       │
                 │     Note: codegen is essentially a pure emitter and does no IR transformation. │
                 │     actual-size/cache conditions/CV stages/pipe allocation are all │
                 │     emission-time local computations or translations of upstream decisions, with no pass layer. │
                 │              ▼                                               │
                 │     MLIR region ───────────────────>  Ascend C source string │
                 │              │                          │                    │
                 │              │     + tiling_data / tiling / infer_shape     │
                 │              │     (derived by att + structured export, behaviorally equivalent) │
                 │              ▼                          ▼                    │
                 └─────────────────────────────────────────────────────────────┘
                                           CodegenResult (unchanged)
```

The changes after migration can be summarized in four points:
- The `Generate()` of `ApiCall` subclasses changes from "assembling strings" to "constructing `ascendc` ops". Operator families are still organized as classes, but produce MLIR ops instead of `std::stringstream`.
- The `Loop` tree maps to nested `scf.for`.
- The runtime state of `Tiler`/`TPipe`/`Tensor` (`axis_map`, queue/buffer allocation, reuse chains) is encoded as **MLIR attributes + `emitasc` types**, attached to ops; these objects degrade into "builders that construct MLIR" rather than first-class runtime state holders.
- The Codegen entry receives `const FusedScheduledResult&` and does not rewrite the upstream graph. The existing actual-size, cache conditions, CV stages, and reuse chains
  are either emission-time local computations or reads of upstream decisions. Therefore there is no ready-made set of "Codegen passes" to migrate here. After migration, information that needs to be shared across Ops
  enters attributes, and purely local computations stay in the MLIR-to-Ascend C emitter.
- The trailing Ascend C emission is completed by the **unified printer/emitter** (comparing with the translation responsibility of mlir-af `CannTranslation.cpp`), replacing the currently scattered `FormatIndentation` string concatenation.

### 2.2 Dialect and MLIR Facility Selection

| Facility | Source | Usage | mlir-af comparison |
|---|---|---|---|
| `ascendc` dialect | PyAsc (source integration, same `externals/pyasc` as mlir-af) | Low-level Ascend C kernel ops (`ascendc.data_copy`, `ascendc.add`, reduce, cube, etc.) | mlir-af `ascendc` = the pyasc Asc dialect (`mlir::ascendc`) |
| `emitasc` dialect | PyAsc (source integration) | Emission-level types/attributes (such as `!emitasc.py_struct<"TilingData">`), queue/buf descriptions, `ReinterpretCastOp` | mlir-af `emitasc` = the pyasc EmitAsc dialect (`emitasc::PyStructType` etc.) |
| `scf`/`arith`/`math`/`memref` | Upstream MLIR | Loop nesting, index arithmetic, buffer references | The mlir-af main path uses scf.for + arith |
| `codegen.*` custom attributes | Added by this project | codegen-internal semantics such as axis identity (`logicalAxisId`), axis size expressions, reuse chains, and CV fusion stages. **Only attributes/types are defined; no op dialect is opened** | mlir-af carries scheduling decisions in the `auto_fuse.tiling_infos` module attribute; since this project does not migrate the schedule, it needs only codegen-internal semantic attributes |
| LLVM/MLIR | Pre-compiled (`find_package(MLIR)`) | tablegen, pass infrastructure, printer | mlir-af uses `find_package(MLIR REQUIRED CONFIG)` + `externals/llvm-project/build` |

**Why custom attributes rather than a complete codegen dialect**: codegen-internal semantics (axes/pipes/reuse) are mainly "metadata attached to ascendc ops", which can be carried by attributes + `emitasc` types, without defining an op for every codegen concept. This keeps a clear boundary with `ascendc`/`emitasc`, reduces the tablegen maintenance burden, and leaves room for future unification with mlir-af/Ascend-MLIR (attributes can migrate smoothly).

---

## 3. Stage Overview

> Naming note: Stage 0 to Stage 6 in this document are the internal implementation stages of Phase 2 (Codegen module delivery) in the migration tracker,
> not the same numbering group as the tracker's Phase 0 to Phase 6 (cross-module milestones). "Stage" below always means Stage.

The migration is divided into seven Stages. Each Stage enters the next stage only after passing the behavioral equivalence gate, and should be independently deliverable and rollback-able.

| Stage | Name | Deliverables | Equivalence gate |
|---|---|---|---|
| 0 | Internal decoupling refactoring (pure C++, no MLIR touched) | Split the interwoven Codegen steps, freeze intermediate artifacts, and clarify the ownership of scheduling responsibilities; do not change external contracts or the upstream | Pass the existing full-scenario regression for every extracted step |
| 1 | Infrastructure ready | PyAsc source integration + LLVM/MLIR build + `codegen/` CMake integration + establishing the status-quo regression baseline | The status-quo full-scenario regression baseline is reproducible |
| 2 | Thin bridge vertical run-through | elewise+brc end-to-end: `FusedScheduledResult→MLIR→AscendC`, behaviorally equivalent | elewise+brc numeric + performance regression passes |
| 3 | Emission sinks into MLIR ops | `ApiCall` family converted one by one from strings→`ascendc` ops; `Loop→scf.for`; unified printer | elewise+brc still equivalent (including per-op regression) |
| 4 | State sinks into MLIR attributes | `Tiler`/`TPipe`/`Tensor` runtime state→`codegen.*` attributes + `emitasc` types | elewise+brc + elewise+reduce equivalent |
| 5 | Horizontal operator family expansion | reduce/concat/transpose/gather/cube … migrated family by family, covering all current scenarios | Full-scenario regression passes (still dual-path coexisting) |
| 6 | Replacement and retirement (end of Phase 1) | Delete the legacy Codegen, making MLIR the only path; run through `optimize→codegen→Ascend C→compilation→execution` | Full-scenario MLIR-only E2E passes, no legacy leftovers, and the dual-path switch removed |
| Later | Phase 2, designed separately | Converge npu_arch/soc_version branches into HW descriptors and a registry | Full-scenario regression passes, with no bare string branches |

### 3.1 Stage Dependencies and Parallelism

```
0 (internal decoupling refactoring, pure C++)  ← key prerequisite: decouple first, then talk about MLIR
 └─ 1 (infrastructure)
     └─ 2 (thin bridge vertical)  ← validates end-to-end feasibility and the regression framework
         └─ 3 (emission sinking)
             └─ 4 (state sinking)
                 └─ 5 (horizontal expansion)  ← per operator family, can be parallelized by multiple people (dual-path coexisting)
                     └─ 6 (replacement and retirement)  ← end of Phase 1 (the scope of this design): legacy removed, MLIR-only full flow running
                         └─ [Phase 2] npu_arch convergence (designed separately)
```

Stage 0 must first handle four existing problems: `Kernel::ParseGraph` does graph parsing, state materialization, and Loop tree building at the same time;
`Loop::ConstructFromNodes` mixes emission decisions into tree building; `Tiler.actual_sizes` can be modified in both build and emission phases; and the dependency
between kernel and tiling has no explicit contract. In addition, tiling derivation, loop structuring, cache decisions, multi-core decomposition, and CV fusion stage division should belong to scheduling,
but remain in Codegen. Stage 0 splits these responsibilities into independent steps and freezes the artifacts, so they can later be mapped one by one into MLIR passes, attributes, or emitter
logic.

The operator families of Stage 5 are mutually independent and can proceed in parallel after Stage 4 completes. Only after all full-scenario dual-path regressions of Stage 5 pass can we enter
Stage 6 and delete the legacy implementation.

### 3.2 The Real Status of codegen Responsibilities and the mlir-af Comparison (the decoupling premise)

The current Autofuse Codegen is not just a translation layer. Besides generating code, it is also responsible for tiling derivation, loop structuring, cache decision recomputation, multi-core decomposition,
CV fusion stage division, and reduce tail-block completion. Some of these responsibilities should belong to upstream scheduling.

The following table lists the current location of each responsibility, the corresponding layer in `mlir-af`, and whether `mlir-af` has implemented it. During implementation, this table helps judge whether a
capability can reference an existing MLIR shape.

| Responsibility category | Current codegen location | Belongs to mlir-af pass/translation | Implemented by mlir-af | Handling this time |
|---|---|---|---|---|
| Pure translation: ApiCall subclass Generate assembling ascendc calls, GlobalTensorInit, TPipe alloc, tiling_data struct, tiling_key branches, top-level assembly | `api_call/*`, `codegen_kernel.cpp` GlobalTensorInit/TensorAlloc, `codegen_tiling_data.cpp`, `codegen_tiling.cpp`, `codegen.cpp` | **`linalg-to-ascendc`** (compute→ascendc op, data_move→ascendc op, building Pipe/Queue/TBuf, `lib/Conversion/LinalgToAscendC/`) + **`CannTranslation`** (trailing translation: GlobalTensorInit→`emitSupportedMixAicGlobalTensorSetup`@1697, TPipe alloc→`<<"TPipe pipe;"`@2006, top-level assembly→`extern "C" __global__`@1999) + **`ascendc-pack-tiling-data`** (tiling_data PyStruct materialization) | ✅ Implemented | Kept as the codegen's own duty |
| Graph canonicalization/validation | `codegen.cpp:101` `EnrichScheduledResultAscirParams` (calling `:465`), `codegen_graph_check.cpp:235` `CheckGraphValidity` (only call site at `codegen_kernel.cpp:1844`) | **`auto-fuse-isolate-kernel-outputs`** (output isolation canonicalization, `IsolateKernelOutputs.cpp:31-87`) + **`auto-fuse-verify-tiling-info-schema`** (schema↔IR validation, `VerifyTilingInfoSchemaPass.cpp:27-160`) | ✅ Implemented (no single equivalent, distributed) | Extracted in Stage 0 as independent step S0 |
| Scheduling context materialization (IO/workspace + axis/pipe static state) | Inlined in `ParseGraph:1926-2040` (**no `MaterializeTilerAndTPipe` function, to be extracted**; IO parsing `:1845-1918`) | **`afir-symbolize-shapes`** (mints axis symbols + extent expressions → `afir.dim_symbols`/`symbolic_shapes`/`iter_extents`, `AFIRSymbolizeShapes.cpp:66-417`) + **`afir-symbolic-dim-cse`** | ✅ Implemented | Made explicit in Stage 0 as independent step S1 |
| Tiling derivation (`is_split_b`/`actual_size`/`tail_size`/`loop_size`/`axis_size`) | `AddAxisSplitBAttr:476`(`is_split_b:479`), `GenAxisSizeNew:692`, `GenInnerLoopSizeAndActualSize:726` (writes actual_sizes `:741`), `codegen_kernel_loop.cpp` `GenerateLoop:602` (writes `:653`)/`ActualSizeDefine:804` (writes `:818`) | Inside **`auto-fuse-tile-fuse`**: `TilePlanGen` (enumerate + select) + `TilePlanBuild` (materialize) + `SliceComputer` (tail slicing), with the decision structure `TilePlan{TileLevel×AxisRole}` (note: mlir-af uses `XBLOCK`/`M_INNER`/`K_INNER`-style naming, not the dev-nyh `is_split_b` style) | ✅ Implemented | Made explicit in Stage 0 as independent step S3 |
| Loop structuring (`ConstructFromNodes`/`LoopAxisDistance`) | `codegen_kernel_loop.cpp:242-368,825-866` | Inside **`auto-fuse-tile-fuse`**: `LoopNestBuilder` (builds scf.for nesting by Outer→BCast-Full→Inner + tail peel + parallel annotation, not reusing `linalg::tileUsingForOp`, `LoopNestBuilder.cpp:13-131`) | ✅ Implemented | Made explicit in Stage 0 as independent step S2 |
| Cache decision recomputation (`IsNodeSplitB`/`IsReduceDoubleTile`/`GenerateEnCacheCondition`) | `codegen_kernel_loop.cpp:179-210,423-439,736-800` | **No independent pass**: simplified to `auto-fuse-insert-tile-buffers` promoting GM-output linalg.generic with fixed GM→VECIN/VECOUT + the shared VECOUT heuristic (`InsertTileBuffers.cpp:134-308`) | ❌ Conditional decision not implemented | Made explicit in Stage 0 as independent step S4; **cannot follow the mlir-af comparison; design independently** |
| Multi-core decomposition (`BlockOutterAxisDefine`/`CalcFromAxis`) | `CalcFromAxis:747`, `BlockOutterAxisDefine:775/795` (called at `:2096`) | **`ascendc-parallelize`** (converts the outer scf.for annotated with `ascendc.parallel` into `get_block_idx`+`arith.muli`+out-of-bounds scf.if guard, `AscendCParallelizePass.cpp:148-170`; block_dim derivation is `blockDimExpr` in `TilePlanGen`) | ⚠️ Simplified (each layer only does one-dimensional block_idx×step; AF's bind_block+multiple axes is more complex) | Made explicit in Stage 0 as independent step S5 |
| CV fusion Stage division (`GetLifecycleEdge`/`InitApiCallContext`) | `codegen_kernel_loop.cpp:212-240` | **`auto-fuse-restore-matmul`** (restores matmul named ops, `RestoreMatmul.cpp:27-62`) + `CubeEmitter` inside **`auto-fuse-tile-fuse`** (CubeKind::MatmulVecFuse single kernel with three-level tile+unit annotation, `CubeEmitter.cpp:104-312`). mlir-af **does no Stage1/Stage2 division** | ❌ Stage division not implemented | Made explicit in Stage 0 as independent step S6; **cannot follow the mlir-af comparison; design independently** |
| reduce Mean tail-block Muls completion | `codegen_kernel_loop.cpp:666-705` | **None** (mlir-af only does `reduce_sum`, `ComputeReduce.cpp:605`, with no mean tail-block ×recip) | ❌ Not implemented | Included in Stage 0 as S7 lowering semantic completion; **cannot follow the mlir-af comparison; design independently** |
| reduce three templates (kCommon/kAllLoad/kRCore) | reduce emission related | Enumeration/selection/stamp in **`auto-fuse-tile-fuse`** (TilePlanGen, `afir.reduce_template` attr); Common emit in **`linalg-to-ascendc`** (ComputeReduce); RCore two-phase combine in **`ascendc-rcore-combine`** | ⚠️ Partial (Common completed; FullLoad ∞-scored not emitted; RCore only the trailing combine) | Marked in Stage 0 as belonging to S3/S7; note FullLoad/RCore are unfinished and need independent completion |
| `tiling_key` numbering + tiling_data field names (implicit contract) | tiling_key numbering `AppendFuncCall:3182-3197` (counter initialization `:2331/:2365`), field naming `codegen_tiling_data.cpp:108-141` (`TILING_DATA_FIELD_DEF_T`/`common_tiling_fileds`) | **`auto-fuse-tile-fuse`** (TilePlanGen generates the `auto_fuse.tiling_infos` schema v2) + **`auto-fuse-verify-tiling-info-schema`** + **`ascendc-pack-tiling-data`**. mlir-af **has removed `tiling_key`** | ❌ mlir-af has deprecated the concept | Stage 0 extracts the `TilingKeyScheme`+`TilingDataFieldNamer` shared layer (this project keeps `tiling_key`, with behavioral equivalence first) |
| Trailing finalize/flatten/signature | Inside codegen top-level assembly | **`ascendc-finalize-kernel`** (func finalized as aicore global void + eliminating affine), **`ascendc-flatten-gm-ptr`** (GM accesses normalized to flat 1D ptr+offset), **`canonicalize-cann-signature`** (regularizing the AscendC kernel signature + computing input count metadata), all in `lib/Conversion/AscendCPrepareForEmit/` | ✅ Implemented | codegen's own duty; map to these passes during migration |
| Already explicit upstream, codegen read-only (`exec_condition`/`reuse_id`/`alloc_type`/`cube_type`/`sched.axis`/`axis.type`) | Read-only in codegen | Upstream (corresponding on the mlir-af side to the pre-schedule pipeline `auto-fuse`) | Not applicable | Not touched this time, marked as belonging upstream |

The conclusions fall into three points:

1. Codegen itself corresponds to `linalg-to-ascendc`, the trailing AscendC passes, and `CannTranslation`, with the responsibility of lowering and emission.
2. Tiling derivation, loop structuring, CV/reduce template enumeration, multi-core, and caching belong to scheduling or memory planning, and in `mlir-af` are mainly handled by
   `auto-fuse-tile-fuse`, `ascendc-parallelize`, and `insert-tile-buffers`.
3. Cache conditions, CV stage division, and reduce-mean tail-block completion have no equivalent implementation in `mlir-af`. These three items must be designed separately
   according to legacy behavior, and the experimental implementation cannot be copied.

The task of Stage 0 is to turn the preceding responsibilities into steps with clear boundaries and frozen artifacts, and to record whether each step should later enter a pass, an attribute, or an emitter.

---

## 4. Detailed Stage Designs

### 4.1 Stage 0: Internal Decoupling Refactoring (pure C++, no MLIR touched)

Goal: use pure C++ to split the existing flow into independently testable steps and freeze the output of each step. During the split, clarify which logic belongs to Codegen, which
belongs to scheduling, and whether `mlir-af` already has a corresponding implementation. This Stage introduces no MLIR and does not change external contracts or upstream behavior.

**Target sub-step sequence (the codegen internal flow after decoupling)**: each step takes explicit input data structures and outputs frozen intermediate artifacts, annotated with the mlir-af MLIR layer it belongs to + the mlir-af comparison status.

```
FusedScheduledResult (frozen, upstream unchanged)
 │
 ├─S0 Graph canonicalization           [mlir-af comparison: auto-fuse-isolate-kernel-outputs + auto-fuse-verify-tiling-info-schema]  ← EnrichScheduledResultAscirParams + CheckGraphValidity extracted
 │   Output: canonicalized FusedScheduledResult (frozen)
 │
 ├─S1 Scheduling context materialization      [mlir-af comparison: afir-symbolize-shapes + afir-symbolic-dim-cse]  ← Split the first half of ParseGraph: IO/workspace parsing + Tiler/TPipe static state materialization
 │   Output: KernelState (frozen: inputs/outputs, AxisContext←axis_map, BufferContext←tensors/queues/bufs)
 │   Note: axis_map/tensors are frozen as immutable here, removing TPipe's back-reference to Tiler
 │
 ├─S2 Loop structuring          [mlir-af comparison: LoopNestBuilder inside auto-fuse-tile-fuse]  ← ConstructFromNodes only builds the tree, stripping all decisions
 │   Output: LoopTree (frozen: pure structure, Loop nodes + ApiCall leaves, no decision annotations)
 │   Note: the LoopAxisDistance folding algorithm is kept, but the enable_cache/stage/reuse chains are all stripped out
 │
 ├─S3 Tiling derivation         [mlir-af comparison: TilePlanGen+TilePlanBuild+SliceComputer inside auto-fuse-tile-fuse]  ← is_split_b/actual_size/tail_size/loop_size derivation extracted as pure computation
 │   Output: TilingDerivation (frozen table: actual_sizes is no longer a Tiler mutable member, but an explicit artifact)
 │   Note: Tiler::GenInnerLoopSizeAndActualSize/GenAxisSizeNew/AddAxisSplitBAttr converge here
 │
 ├─S4 Cache decision derivation        [mlir-af comparison: ❌ no independent pass; mlir-af simplifies to the fixed promotion of insert-tile-buffers. Design independently]  ← IsNodeSplitB/IsReduceDoubleTile/enable_cache recomputation extracted
 │   Output: CacheDecision (frozen: enable_cache/enable_cache_with_condition of each ApiCall)
 │   Note: reads the upstream exec_condition + the S3 derivation, no longer hard-coded in ConstructFromNodes
 │
 ├─S5 Multi-core parallel mapping        [mlir-af comparison: ascendc-parallelize (⚠️ simplified; AF's bind_block+multiple axes is more complex; complete independently)]  ← BlockOutterAxisDefine/CalcFromAxis decomposition extracted
 │   Output: ParallelMap (frozen: index decomposition of block_dim into BlockOuter axes)
 │
 ├─S6 CV fusion stage division  [mlir-af comparison: ❌ mlir-af does no stage division (restore-matmul+CubeEmitter use a CubeKind::MatmulVecFuse single kernel). Design independently]  ← GetLifecycleEdge/InitApiCallContext extracted
 │   Output: CVStageAssignment (frozen: Stage1/Stage2 ownership of each ApiCall)
 │
 ├─S7 Operator emission            [mlir-af comparison: linalg-to-ascendc]  ← ApiCall subclass Generate assembles ascendc calls (pure translation, reading the frozen artifacts of S1-S6)
 │   Output: per-call Ascend C fragments
 │   Note: reduce Mean Muls completion belongs here (not implemented by mlir-af; keep independently)
 │
 ├─S8 Function body assembly          [mlir-af comparison: trailing translation in CannTranslation.cpp (GlobalTensorInit/TPipe alloc/top-level assembly)]  ← GlobalTensorInit/TPipe alloc/Loop::Generate read artifacts and assemble
 │   Output: the kernel function body string
 │
 ├─S9 tiling_data/tiling  [mlir-af comparison: auto-fuse-tile-fuse (schema generation) + auto-fuse-verify-tiling-info-schema + ascendc-pack-tiling-data]  ← tiling_data struct + tiling func (att callback)
 │   Output: tiling_data/tiling/infer_shape strings
 │   Note: extract the TilingKeyScheme+TilingDataFieldNamer shared layer to remove the kernel/tiling implicit contract (mlir-af has removed tiling_key; this project keeps it)
 │
 └─S10 Source assembly           [mlir-af comparison: trailing translation in CannTranslation.cpp]  ← IncludeAndDefines + CombineTilings concatenation
     Output: CodegenResult (unchanged)
```

**Subtasks** (ordered by benefit/risk):

1. **Extract graph canonicalization S0**: move `EnrichScheduledResultAscirParams` (`codegen.cpp:94`) out of `GenerateKernel` (`codegen_kernel.cpp:380`) into an independent first step of `Codegen::Generate` (`codegen.cpp:311`); `CheckGraphValidity` (`codegen_kernel.cpp:1793`) becomes independent along with it. The cost is minimal.

2. **Freeze actual_sizes → S3** (largest benefit, smallest risk, do first): change `Tiler::actual_sizes` (`codegen_kernel.h:242` mutable) into the explicit artifact table `TilingDerivation`. **There are 3 write sites in the emission phase, and freezing must cover all of them**: `Loop::GenerateLoop` (writes `codegen_kernel_loop.cpp:653`), `Tiler::GenInnerLoopSizeAndActualSize` (writes `codegen_kernel.cpp:741`), and `Loop::ActualSizeDefine` (writes `codegen_kernel_loop.cpp:818`, called via `codegen_kernel.cpp:3860` `root_loop.ActualSizeDefine`). **Note the write path goes through the `tpipe.tiler` alias** (TPipe holds a `const Tiler&` back-reference, see subtask 3), not a direct `Tiler`. Change S3 into pure computation producing the frozen table, with S7/S8 read-only at emission; `Tiler::ActualSize` changes to receive `const TilingDerivation&`. This step immediately makes `Loop::Generate` purely read-only, laying the foundation for extracting later steps.

3. **Split ParseGraph into three parts → S1 + S2** (deepest coupling, core): split `Kernel::ParseGraph` (`codegen_kernel.cpp:1841-2043`, about 202 lines with three duties in one) into the following **new functions to be extracted** (all currently inlined, with no existing function names):
   - S1a `ParseKernelIO` (currently inlined `:1845-1918`): fills only inputs/outputs/workspaces.
   - S1b `MaterializeTilerAndTPipe` (**no such function currently; the materialization logic is inlined at `:1926-2040`**, and this subtask extracts it): fills axis_map/tensors/queues/bufs, **returns the immutable KernelState**, and removes the back-reference of `TPipe` holding `const Tiler&` (`codegen_kernel.h:290`; construction `:305`). **Constraint**: `Kernel::tiler` (`codegen_kernel.h:398` value member) must be constructed before `tpipe` with a stable address, and the extraction must keep this construction-order dependency.
   - S2 `BuildLoopTree` (`ConstructFromNodes` called at `:2042`): builds only the pure structural tree, with no decisions.

4. **Strip the decisions of ConstructFromNodes → S4/S6**: strip `enable_cache` (`:283-285`), `InitApiCallContext` (`:288` CV stage), and the reuse/share raw pointer chains (`:314-365`, with `reuse_next/reuse_from/share_next/share_prev` written at `:333-363`; `:290-307` is the input reads chain) from `Loop::ConstructFromNodes` (`codegen_kernel_loop.cpp:242-368`, whose line numbers have not drifted) into independent steps S4 (cache decisions), S6 (CV stages), and buffer lifecycle analysis. The reuse/share chains become an explicit `BufferReuseGraph` (edge table) instead of `ApiTensor` raw pointers (`codegen_kernel_loop.h:52-55`). **S4 note**: `IsReduceDoubleTile` (`codegen_kernel_loop.cpp:423`) is recomputed at 4 sites in the emission phase (`:479/497/666/751`), and these 4 recomputation points must converge into the frozen artifacts when cache decisions are made independent.

5. **Extract the S5 multi-core mapping**: `CalcFromAxis` (`codegen_kernel.cpp:747`)/`BlockOutterAxisDefine` (`:775`, `:795`, called at `:2096`) become independent as S5, producing the frozen `ParallelMap` table.

6. **Extract the S9 shared contract layer**: extract the tiling_key numbering rules (`AppendFuncCall:3182-3197`, counter initialization `:2331/:2365`) and the tiling_data field naming rules (`codegen_tiling_data.cpp:108-141`, `TILING_DATA_FIELD_DEF_T`/`common_tiling_fileds`) into the single source of truth `TilingKeyScheme` + `TilingDataFieldNamer`, shared by the kernel segment (S8) and the tiling segment (the att callback of S9). **This involves the att external library contract and is higher risk, so do it last.** (Note: mlir-af has removed the `tiling_key` concept; this project keeps `tiling_key` in Phase 1 with behavioral equivalence first, and considers aligning with mlir-af's schema-based approach in Phase 2.)

7. **Responsibility annotation + mlir-af comparison annotation**: annotate for each new sub-step in code/documentation which mlir-af MLIR layer it belongs to and whether mlir-af has implemented the counterpart (see the "S0-S10 ownership + mlir-af comparison" column in the table above), paving the way for "sub-step → mlir-af pass/emitter" when Stages 3-5 switch to MLIR.

**Frozen intermediate artifacts** (replacing the current mutable C++ object pointers):

| Current mutable state | Frozen into | Producing step |
|---|---|---|
| `Tiler::axis_map` (mutable map) | `AxisContext` (immutable) | S1 |
| `Tiler::actual_sizes` (mutable, written at emission) | `TilingDerivation` (immutable table) | S3 |
| `TPipe::tensors/queues/bufs` (mutable map) | `BufferContext` (immutable) | S1 |
| `TPipe` holding the `const Tiler&` back-reference | Removed; each step passes parameters explicitly | S1 |
| `ApiCall.enable_cache/exec_condition/api_call_context` (hard-coded at build time) | `CacheDecision`/`CVStageAssignment` (attached to the LoopTree) | S4/S6 |
| `ApiTensor.reuse_from/reuse_next/share_prev/share_next` (raw pointers) | `BufferReuseGraph` (explicit edge table) | S4 |
| tiling_key numbering + tiling_data field names (implicit contract) | `TilingKeyScheme`+`TilingDataFieldNamer` (single source of truth) | S9 |

**Acceptance criteria**:
- The status-quo full-scenario regression passes equivalently sub-step by sub-step (run the regression once for each extracted step, and extract the next only when green).
- The codegen internals present a clear S0-S10 sub-step sequence, with each step having explicit input, frozen output, and independently constructible input tests.
- Every scheduling out-of-bound responsibility changes from "inlined in ParseGraph/ConstructFromNodes/GenerateLoop" to "independent step + frozen artifact", annotated with the mlir-af MLIR layer it belongs to + the mlir-af comparison status.
- The three major lesions — `Kernel::ParseGraph` with three duties in one, `Loop::ConstructFromNodes` mixed with decisions, and `Tiler.actual_sizes` mutable — are eliminated.
- The external contract (FusedScheduledResult in / CodegenResult out) is unchanged, and the upstream is untouched.

Only after decoupling can Stages 3 to 5 migrate item by item. For example, the loop structuring of S2 corresponds to `LoopNestBuilder`, the tiling derivation of S3 corresponds to
`TilePlanGen`, the operator emission of S7 corresponds to `linalg-to-ascendc`, and S8 and S10 correspond to `CannTranslation`. If Stage 0 is skipped,
the existing responsibilities enter MLIR as-is, and the boundaries of passes and emitters remain unclear.

---

### 4.2 Stage 1: Infrastructure Ready

**Goal**: make MLIR/PyAsc compile within the autofuse build, and solidify the "status-quo output" into a reproducible regression baseline. This Stage **changes no codegen behavior**.

**Subtasks**:
1. **Introduce the MLIR build switch (default OFF)**: add the independent CMake switch `ENABLE_AUTOFUSE_MLIR`, defaulting to `OFF`. `--no-autofuse` (`BUILD_AUTOFUSE=OFF`) keeps its meaning, still meaning the whole Autofuse backend does not participate in compilation. `ENABLE_AUTOFUSE_MLIR` is decoupled from `BUILD_AUTOFUSE`:
   ```text
   BUILD_AUTOFUSE=ON,  ENABLE_AUTOFUSE_MLIR=OFF  -> default legacy Autofuse build, no LLVM/MLIR/PyAsc discovery or dependency
   BUILD_AUTOFUSE=ON,  ENABLE_AUTOFUSE_MLIR=ON   -> MLIR development build, discovering and linking LLVM/MLIR/PyAsc
   BUILD_AUTOFUSE=OFF                            -> existing --no-autofuse behavior; the whole Autofuse is not built
   ```
   The default mainline behavior must be `BUILD_AUTOFUSE=ON` + `ENABLE_AUTOFUSE_MLIR=OFF` + `AF_MLIR_CODEGEN=off`, so other developers are not affected by LLVM dependencies and behavior changes.
2. **Pre-compiled LLVM/MLIR input (involved only when `ENABLE_AUTOFUSE_MLIR=ON`)**: resolve `LLVM_BUILD_DIR` or team pre-compiled artifacts through `autofuse/mlir/scripts/prepare_mlir_deps.sh`; the Docker build environment prepares them through `autofuse/mlir/docker/build_llvm_image.sh`. Only in the `ENABLE_AUTOFUSE_MLIR=ON` branch execute `find_package(MLIR REQUIRED CONFIG)` + `include(AddMLIR/HandleLLVMOptions)`; when `OFF`, the top-level CMake must not trigger any MLIR/LLVM discovery. The pre-compiled artifacts must match the `_GLIBCXX_USE_CXX11_ABI=0` of Autofuse (`autofuse/CMakeLists.txt`) and the compiler version ABI, otherwise MLIR C++ API linking fails.
3. **PyAsc source integration**: integrate PyAsc as the official `https://gitcode.com/cann/pyasc.git` submodule into `autofuse/mlir/externals/pyasc`, and maintain the LLVM 21 adaptation and necessary AscendC op additions through the in-repo `autofuse/mlir/patches/pyasc/`. `autofuse/mlir/scripts/sync_pyasc_upstream.sh` applies the patchset from the official fixed commit; the actual compilation happens in the Autofuse CMake build graph with `ENABLE_AUTOFUSE_MLIR=ON`. Integrate with the four-step `add_subdirectory(... EXCLUDE_FROM_ALL)`, and `include_directories` its include and bin include:
   ```text
   add_subdirectory(${PYASC_DIR}/lib/TableGen EXCLUDE_FROM_ALL)
   add_subdirectory(${PYASC_DIR}/include EXCLUDE_FROM_ALL)
   add_subdirectory(${PYASC_DIR}/lib     EXCLUDE_FROM_ALL)
   add_subdirectory(${PYASC_DIR}/bin     EXCLUDE_FROM_ALL)
   ```
   pyasc reuses the main project's MLIR_DIR and does not compile LLVM repeatedly.
4. **MLIR tool entry integration**: Phase 1 does not change legacy codegen behavior, and first adds `af-opt` and `check-autofuse-mlir` as minimal MLIR compile/parse/print smoke entries; when the codegen path is truly integrated later, link `MLIRAsc`, `MLIREmitAsc`, `MLIRTargetAsc`, `MLIRSCF`, `MLIRArith`, `MLIRMath`, and `MLIRMemRef` in the corresponding targets.
5. **Dialect registration smoke test**: construct a minimal MLIR module through `af-opt`/lit to validate MLIR parse/print and toolchain availability (only with `ENABLE_AUTOFUSE_MLIR=ON`).
6. **Regression baseline establishment**: run the full-scenario test cases (`tests/st/codegen`, `tests/v35`) with the status-quo codegen, and **freeze** their `CodegenResult` outputs as golden. The golden commit boundary is in 6.1 (structured semantic lists + small representative fragments committed, with large generated artifacts in ignored directories). The baseline script is committed, reproducible in CI.

**Acceptance criteria**:
- The default mainline `BUILD_AUTOFUSE=ON, ENABLE_AUTOFUSE_MLIR=OFF` build passes and **does not depend on** LLVM/MLIR/PyAsc (compilation works even without an MLIR environment, and the existing codegen code is unaffected).
- With `ENABLE_AUTOFUSE_MLIR=ON`, autofuse compiles fully with MLIR/PyAsc.
- `--no-autofuse` (`BUILD_AUTOFUSE=OFF`) behavior is unchanged.
- `af-opt` and `check-autofuse-mlir` smoke tests pass.
- The status-quo regression baseline script is reproducible in one command, with golden handled per the commit boundary.

### 4.3 Stage 2: Thin Bridge Vertical Run-Through (elewise + brc)

**Goal**: minimal end-to-end verification. Use the **thinnest** bridge to translate `FusedScheduledResult` into MLIR, then use the thinnest printer to emit Ascend C, behaviorally equivalent. **This Stage does not pursue structural elegance, only a working pipeline + a usable regression framework.**

**Subtasks**:
1. **Bridge prototype** `FusedScheduledResult → MLIR`:
   - A `ScheduleGraphBuilder`: traverses `node_idx_to_scheduled_results` and creates a `func.func` for each schedule group.
   - `SchedInfo.axis` → nested `scf.for` (axis order, with upper/lower bounds evaluated from `Expression` into static/dynamic values, with dynamic going through tiling param symbols).
   - elewise/brc nodes → corresponding `ascendc` ops (covering Add/Sub/Mul/Div, Cast, Where, Load/Store, and Broadcast first).
   - Axis/pipe/reuse information is **temporarily** attached to a side-table (a C++ map, not MLIR attributes), just enough for the printer to reproduce the status-quo output.
2. **Unified printer prototype**: MLIR region → Ascend C source string, aligned with the status-quo `CodegenResult.kernel` (include/define/kernel function body, `FormatIndentation`-equivalent indentation). Compare with the translation responsibility of mlir-af `CannTranslation.cpp`.
3. **tiling/tiling_data/infer_shape**: this Stage still **directly reuses** the status-quo `att` calls and infershape generation (`codegen.cpp:322/346`) without migrating; only the kernel segment goes through MLIR, to converge risk.
4. **Dual-path switch**: codegen adds a runtime routing switch `AF_MLIR_CODEGEN=off|on|compare` (default `off`), with the MLIR path and the legacy path coexisting for A/B regression. Build capability and runtime behavior are separated: the build capability switch `ENABLE_AUTOFUSE_MLIR` (see 4.2) controls whether the MLIR path is compiled, and the runtime routing switch `AF_MLIR_CODEGEN` controls which path is actually taken. `AF_MLIR_CODEGEN` is meaningful only when `ENABLE_AUTOFUSE_MLIR=ON`; when `ENABLE_AUTOFUSE_MLIR=OFF`, a value other than `off` should error.
   ```text
   AF_MLIR_CODEGEN=off      # legacy codegen only (default)
   AF_MLIR_CODEGEN=on       # MLIR codegen only
   AF_MLIR_CODEGEN=compare  # legacy + MLIR dual-path A/B validation
   ```
5. **Regression framework landed**: elewise+brc cases run both legacy and mlir paths, comparing kernel behavior (numeric + performance).

**Acceptance criteria**:
- In the elewise+brc scenario, the kernel output by the MLIR path compiles and runs through Ascend, with numerics consistent with legacy and no performance degradation (within the agreed threshold).
- The regression framework can automatically A/B compare and produce reports.

**Why thin first**: first prove "MLIR end-to-end is feasible + the regression framework can judge equivalence", then progressively sink the temporary side-table into proper MLIR attributes. Pursuing the state sinking of Stage 4 right away would greatly increase risk and rework.

### 4.4 Stage 3: Emission Sinks into MLIR Ops

**Goal**: replace the string-assembling parts of the Stage 2 "thin bridge" with real `ascendc` op construction operator by operator; the `Loop` tree formally maps to `scf.for`; the unified printer covers all elewise+brc ops.

**Subtasks**:
1. **`ApiCall` family refactoring**: the `Generate()` of each elewise/brc `ApiCall` subclass changes to construct `ascendc` ops (no more `<<` string assembly). Operator families are still organized as classes, but the product is ops.
2. **`Loop → scf.for`**: `Loop::Generate` changes to build nested `scf.for` in the MLIR builder; the `ApiCall*` leaves of `LoopBody` become op construction inside the loop body. Compare with mlir-af `LoopNestBuilder`.
3. **Unified printer takes shape**: a single printer walks `scf`+`ascendc`+`emitasc` to emit Ascend C, replacing the currently scattered `FormatIndentation` assembly. Compare with mlir-af `CannTranslation.cpp`.
4. **Per-op regression**: after migrating each `ApiCall` subclass, run the elewise+brc regression separately (avoiding one-shot rework).
5. **side-table kept**: axis/pipe/reuse state **remains** in the C++ side-table until Stage 4 sinks it. This Stage changes only the "emission form".

**Acceptance criteria**:
- All elewise+brc ops go through MLIR op construction + the unified printer, with behaviorally equivalent results unchanged.
- No leftover string assembly (except the printer itself).

### 4.5 Stage 4: State Sinks into MLIR Attributes

**Goal**: sink the `Tiler`/`TPipe`/`Tensor` runtime state temporarily stuffed in the C++ side-table in Stages 2/3 into `codegen.*` attributes + `emitasc` types, making the MLIR region self-contained (serializable and reloadable). **Note**: codegen is essentially a pure emitter without IR transformation passes (see 2.1), so this Stage is not "moving codegen transformations into MLIR passes", but "making the basis of emission-time local computations/reads of upstream decisions explicit as op attributes, so the emitter logic has a documented basis".

**Subtasks**:
1. **Attribute schema design**: define `codegen.*` attributes/types (tablegen):
   - `codegen.axis`: `logicalAxisId`, `type` (Block/Tile Outer/Inner/Merged), `size` (Expression string), `align`, `from`, and `split_pair`.
   - `codegen.tiling_case`: the axis ids of the x/y/r/n groups.
   - `codegen.queue`/`codegen.buf`: reuse the TQue/TBuf types of `emitasc`, with a reuse_chain attribute.
   - `codegen.cv_stage`: the CV fusion stage (Stage1/Stage2).
2. **`Tiler`/`TPipe`/`Tensor` degrade into builders**: these classes no longer hold runtime state, but read/write the `codegen.*` attributes on ops.
3. **Clarify the ownership of emission-time logic**: actual-size, cache conditions, CV stages, and reuse chains are either local computations or reads of upstream decisions.
   Information shared across Ops is written into attributes, and purely local computations stay in the MLIR-to-Ascend C emitter. This phase adds no
   Codegen-specific passes for these logics.
4. **Extend elewise+reduce**: integrate the reduce operator family on top of the self-contained MLIR (reduce axis grouping and reduce store). **Note the mlir-af gap**: mlir-af's reduce `kAllLoad` (FullLoad) is not emitted, and `kRCore` has only the trailing combine; this project must independently complete the behavioral equivalence of these three templates (compared against the current legacy).

**Acceptance criteria**:
- elewise+brc + elewise+reduce are behaviorally equivalent.
- The MLIR region is self-contained: all codegen semantics can be restored without an external side-table (verifiable by "serialize MLIR → reload → re-emit Ascend C").

### 4.6 Stage 5: Horizontal Operator Family Expansion

**Goal**: migrate the remaining operator families to MLIR one by one, covering all current scenarios. The operator families are mutually independent and can be parallelized.

**Operator family list**:
- **The ApiCall families in the `codegen/api_call/` directory**: reduce, concat, gather, transpose, datacopy (Load/Store), the remaining broadcast forms, and all elewise ops registered by `ascir/reg_func`.
- **cube/CV (not in the api_call directory)**: goes through the **independent kernel assembly path** of `codegen_kernel.cpp GenCube*` (from `:2466`) + `codegen_tiling.cpp` + `codegen_tiling_cube_wrapper.h` (45KB), not part of the ApiCall family system. Its op construction/assembly needs a separate design during migration, and the ApiCall subclass template cannot be applied.

**Subtasks (isomorphic per family)**:
1. That family's `ApiCall` subclasses → `ascendc` op construction + necessary `codegen.*` attributes.
2. That family emits Ascend C through the unified printer.
3. That family passes the status-quo regression (numeric + performance).

**Special note on cube/CV fusion**: the current codegen's CV fusion has Stage1/Stage2 division, while mlir-af uses a `CubeKind::MatmulVecFuse` single kernel with only Phase 4a (level-1 tile) completed and inner tile unfinished. When this project migrates cube, it **designs independently with the current legacy behavior as the equivalence baseline**, and cannot copy mlir-af's simplified single kernel (the mlir-af form would change execution behavior). This is a key embodiment of this design's principle of "referencing mlir-af's validated shapes without directly reusing them".

**Acceptance criteria**: the full-scenario regression passes, covering all ops/scenarios currently supported by autofuse.

### 4.7 Stage 6: Replacement and Retirement (the End of Phase 1)

**Goal**: after codegen is fully replicated to MLIR, the MLIR path **replaces the original legacy codegen**. Legacy code is removed, MLIR becomes the only path, and the full flow runs end-to-end. This is the exit gate of Phase 1.

**Precondition**: all full-scenario dual-path regressions of Stage 5 are green (the MLIR path and legacy behavior are fully equivalent); otherwise the safety precondition for retirement is not met.

**Subtasks**:
1. **Full-flow MLIR-only validation**: turn off the dual-path switch, let `compiler/py_module` (`pyautofuse.cpp:235` `Codegen::Generate*`) take only the MLIR path, and run the full chain of `optimize → codegen → Ascend C → Ascend compilation → execution`.
2. **Legacy code removal**: delete the legacy emission paths in `codegen/` fully replaced by MLIR (the legacy `ApiCall` string-assembling `Generate`, the legacy `Loop::Generate` string assembly, `FormatIndentation`, etc.); keep the golden frozen in Stage 0 and the regression scripts for continuous regression.
3. **Dual-path switch removal**: delete the `AF_MLIR_CODEGEN` routing switch and the transitional semantics of the `ENABLE_AUTOFUSE_MLIR` build switch (no longer needed once the MLIR path becomes the only path), and let the `Codegen::Generate` entry call the MLIR path directly.
4. **Legacy dependency cleanup**: confirm that tiling/tiling_data/infer_shape, if still reusing legacy segments in this stage, are migrated now or confirmed already covered by MLIR; clean up `npu_arch` string branches (converge them within Stage 6 if convenient, otherwise register them for Phase 2, **but no legacy emission logic may remain**).
5. **Full end-to-end regression**: the full-scenario MLIR-only flow runs through, including longrun performance regression.

**Acceptance criteria**:
- No legacy string-assembling emission leftovers in `codegen/` (grep for `FormatIndentation` and the legacy `Generate` assembly pattern is empty).
- The dual-path switch is removed, and MLIR is the only path.
- Full-scenario MLIR-only end-to-end (numeric + performance + longrun) regression passes.
- Phase 1 delivery is complete.

### 4.8 Phase 2 (Designed Separately, Not Delivered in This Phase)

npu_arch/soc_version string branches + per-op branches converge into HW descriptors + a registry/interfaces. This design only marks it as future work.

---

## 5. Key Data Structure Mapping Table (current C++ ↔ MLIR ↔ mlir-af comparison)

### 5.1 The Relationship Between AFIR and AscGraph (correcting the early misjudgment)

⚠️ **AFIR and the autofuse AscGraph protobuf are not a 1:1 mapping** (explicit in mlir-af `docs/AscGraph_Mapping.md:7`). AFIR is a simplified abstraction: DataType uses built-in MLIR types, MemAttr/MemQueue/MemBuf are merged three-in-one into `AscTensorGroups`, and `SchedInfoDef`/`ApiInfoDef`/`tiling_key` are removed (v2.0). Because this project does not migrate the schedule and keeps the external contract, it **does not directly adopt AFIR**, and expresses codegen semantics only inside codegen with `codegen.*` attributes + `emitasc` types. AFIR's simplification ideas can serve as a reference for future unification with mlir-af/Ascend-MLIR.

### 5.2 Current Object → MLIR → mlir-af Comparison

| Current object (codegen/) | Meaning | MLIR expression | mlir-af comparison (implemented/not implemented) |
|---|---|---|---|
| `Loop` (`codegen_kernel_loop.h:166`) | Loop nesting tree, node=axis | `scf.for` nesting; axis identity attached as `codegen.axis` | ✅ `LoopNestBuilder` (implemented) |
| `LoopBody{ApiCall*}` | Loop body leaf=operator call | `ascendc.*` ops inside the `scf.for` body | ✅ `GroupEmitter` (implemented) |
| `ApiCall` subclasses (`api_call/*`) | Single-operator emission | `ascendc.*` ops | ✅ `linalg-to-ascendc` (implemented) |
| `Tiler::axis_map` (`codegen_kernel.h:240`) | axis id→axis object | `codegen.axis` attribute | ✅ `AxisGrouping`/`TileParam` (implemented) |
| `Axis.Type` (Block/Tile Outer/Inner) | Axis type | `codegen.axis.type` enum attribute | ✅ `TileLevel{Outer/Inner/Full}` (implemented) |
| `Tiler::BlockOutterAxisDefine` | Block axis definition (multicore) | `ascendc.get_block_idx` + `codegen.axis.type=BlockOuter` | ⚠️ `ascendc-parallelize` (simplified) |
| `TQue`/`TBuf` (`codegen_kernel.h`) | Queue/buffer | `emitasc` TQue/TBuf types | ✅ `ascendc-buffer-placement` (implemented) |
| `TPipe` | Pipe/pipe allocation | `emitasc` pipe description + `codegen.queue` attribute | ✅ `insert-tile-buffers`+`buffer-placement` (implemented) |
| `ApiTensor` reuse chain (`codegen_kernel_loop.h:49`) | Buffer reuse | `codegen.reuse_chain` attribute | ⚠️ mlir-af simplified (the shared VECOUT heuristic) |
| `ApiCallContext.stage` (CV Stage1/2) | CV fusion stage | `codegen.cv_stage` attribute | ❌ mlir-af does no stages (`CubeKind::MatmulVecFuse` single kernel) |
| reduce three templates kCommon/kAllLoad/kRCore | reduce scheduling templates | `codegen.reduce_template` attribute | ⚠️ mlir-af `ReduceTemplate` (Common completed, FullLoad not emitted, RCore trailing only) |
| reduce Mean tail-block Muls | mean tail-block multiplication completion | emitter logic | ❌ Not implemented by mlir-af |
| `exec_condition` | Call execution condition (the decision comes from upstream `optimize/node_cache_marker.cpp:149`) | `scf.if` or the `codegen.cond` attribute | Codegen only translates the decision and makes no decisions |
| `Expression`/`SizeVar` (symbolic) | Symbolic shape arithmetic | Upstream `affine`/`arith` + symengine | ✅ mlir-af `afir-symbolize-shapes`/`symbolic-dim-cse` (implemented) |
| `SchedInfo.axis` | The loop axes a node belongs to (outer→inner) | Determines the `scf.for` nesting position | ✅ mlir-af collapsed linalg axes (implemented) |
| tiling_key numbering + tiling_data field names | kernel/tiling implicit contract | `TilingKeyScheme`+`TilingDataFieldNamer` | ❌ mlir-af has removed tiling_key (using the `auto_fuse.tiling_infos` schema v2) |
| `npu_arch`/`soc_version` branches | Chip differences | **Phase 2**: the `codegen.hw_profile` attribute | mlir-af uses TargetProfile, as a reference for Phase 2 |

---

## 6. Pre-Migration Preparation Checklist

> "What to prepare before the migration" has two parts: preparations before Stage 0 (internal decoupling) and before Stage 1 (MLIR infrastructure). The former is the safety net of pure C++ decoupling, and the latter is the hard precondition of introducing MLIR.

### 6.1 Preparations Before Stage 0 (Internal Decoupling): the Safety Net
- [ ] **Regression baseline**: inventory the status-quo full-scenario cases (`tests/st/codegen`, `tests/v35/st`, `tests/ut/codegen`, e2e); run the status-quo codegen and freeze `CodegenResult` (kernel/tiling/tiling_data/infer_shape) as golden; write a one-command reproduction script integrated into CI; define the "behavioral equivalence" criteria (numeric tolerances, the no-performance-degradation threshold, and the must-run case set). This is the regression basis for the subsequent decoupling checks and the full-path A/B of the MLIR codegen runnable milestone.
- [ ] **Golden commit boundary** (coding red line G11): clarify what enters Git. Prefer committing structured semantic lists (tiling schema, IO/workspace/ABI fields, key semantic segment assertions) and small representative kernel fragments. Fully generated kernel source, temporary `kernel_meta`, coverage, and large runtime artifacts go into ignored directories or CI artifacts. When a full golden must be committed, keep only small, reviewed representative cases.
- [ ] **Contract freeze**: confirm that `FusedScheduledResult` (`common/schedule_result.h`) and `CodegenResult` (`codegen/codegen.h`) are **not changed** in this Stage, and write them into the documentation as boundary contracts.
- [ ] **Inventory codegen internal coupling points**: confirm the file:line of each scheduling out-of-bound responsibility per the table in 3.2, as the basis of the decoupling subtask list (already listed in the Stage 0 subtasks).
- [ ] **Inventory codegen call sites to upstream/att**: confirm that decoupling does not cross the boundary (such as the `att::TilingLib` calls at `codegen.cpp:331/351`, `EnrichScheduledResultAscirParams` at `codegen.cpp:94`, and the att callback reading the FusedScheduledResult tiling_key/field-name contract).
- [ ] **Decoupling precondition probe**: first confirm whether freezing `actual_sizes` (Stage 0 subtask 2) can be done without changing behavior. Once this step passes, it proves the "freeze intermediate artifacts" route is feasible.
- [ ] **mlir-af gap inventory**: confirm that the mlir-af unimplemented items in the 3.2 table (cache decisions/CV stage/reduce Muls/FullLoad/RCore frontend) need independent design during migration, and mlir-af cannot be copied.

### 6.2 Preparations Before Stage 1 (MLIR Infrastructure): the Hard Preconditions
- [x] **Build switch and default path**: `ENABLE_AUTOFUSE_MLIR` is implemented and defaults to `OFF`, decoupled from `BUILD_AUTOFUSE`; the default build and `--no-autofuse` introduce no LLVM/MLIR dependencies.
- [x] **Build infrastructure**: explicit LLVM/MLIR resolution, `prepare_mlir_deps.sh`, the official PyAsc submodule + patchset, `sync_pyasc_upstream.sh`, `af-opt`, and `check-autofuse-mlir` have all landed; production codegen integration remains in later Stages.
- [x] **Pre-compiled dependency ABI and source constraints**: explicit `LLVM_BUILD_DIR` resolution, errors on missing dependencies, the `_GLIBCXX_USE_CXX11_ABI=0` check, and environment/image manifests are implemented; normal builds do not silently download or compile LLVM.
- [x] **PyAsc source integration feasibility**: the official PyAsc is integrated by the Autofuse MLIR sub-project as a source submodule, with the in-repo patchset applied; no standalone PyAsc build artifacts are used.
- [ ] **ascendc dialect op coverage**: check whether the PyAsc `ascendc` dialect covers all current Autofuse operator families (elewise/reduce/brc/concat/gather/transpose/cube). Missing generic AscendC API mappings are supplemented through the PyAsc patchset with Op definitions, emitters, and lit tests. Autofuse-private scheduling or fusion semantics do not enter PyAsc, and are expressed with custom attributes or compositions of existing Ops. This conclusion determines the scope of Stage 5.
- [ ] **emitasc type carrying capacity**: check whether the TQue/TBuf/py_struct of `emitasc` suffice to express autofuse's pipes/buffers/tiling_data.
- [ ] **Tiling segment boundary**: confirm whether reusing tiling/tiling_data/infer_shape unchanged is truly feasible (whether the att calls depend on codegen internal state).
- [ ] **Retirement feasibility**: confirm that all legacy codegen entries (`Codegen::Generate*`, `GenerateForInductor`, and the pybind `pyautofuse.cpp:235`) can be replaced by the MLIR path; inventory the legacy code removal scope to ensure Stage 6 retirement misses no entry.

---

## 7. Risks and Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Stage 0 decoupling breaks equivalence (splitting ParseGraph/stripping decisions/freezing actual_sizes introduces behavioral drift) | The decoupling Stage regression goes red, stuck at Stage 0 | Run the full-scenario regression immediately after each decoupling sub-step; first do the actual_sizes freeze with the largest benefit and smallest risk to validate the route; keep the external contract and the upstream unchanged |
| mlir-af gap items (cache decisions/CV stage/reduce Muls/FullLoad/RCore) mistakenly copying mlir-af's simplified forms | Behavioral drift; cube/reduce scenario regressions go red | The 3.2 table explicitly marks the mlir-af unimplemented items; during migration, design independently with the current legacy behavior as the equivalence baseline, without copying mlir-af |
| PyAsc source integration fails to compile (dependency/version/LLVM mismatch) | Stage 1 is stuck, and everything is blocked | As the first risk probe of Stage 1, generate the patched source tree through the official submodule + patchset and validate in the Autofuse integration build; lock the official upstream commit when necessary |
| The `ascendc` dialect ops do not cover some operator family | Stage 5 cannot map that family directly | The Stage 1 probe inventories coverage; generic AscendC API gaps are filled through the PyAsc patchset, and Autofuse-private semantics use custom attributes or compositions of existing ops; the first vertical selects only the covered elewise+brc |
| Behavioral equivalence is hard to judge (performance fluctuation, numeric boundaries) | The gate fails, stuck between Stages | Define the criteria before Stage 0 (tolerances/thresholds/must-run set); use the median of multiple runs for performance |
| `Tiler/TPipe` state sinking breaks equivalence (Stage 4) | The elewise+reduce regression goes red | Before Stage 4, have the side-table steady state of Stages 2/3 as the comparison; sink attribute by attribute with regression each time |
| Dual-path coexistence causes codegen bloat/maintenance burden | Two code bases long-term | The dual-path switch is transitional; at the end of Stage 5, legacy exits gradually; clean up already-useless legacy paths at the end of each Stage |
| A scenario is found defective in the MLIR path only after Stage 6 retirement | No rollback after retirement (legacy deleted) | Before retirement, Stage 5 must pass the full-scenario dual-path regression and longrun; keep golden and the regression scripts; switch the default path to MLIR and observe first, then delete legacy |
| Retiring legacy before tiling/infershape segments are fully migrated | Tiling behavior missing after retirement | The Stage 6 acceptance explicitly checks that tiling/tiling_data/infer_shape are covered by MLIR or that the reused path does not depend on the deleted legacy |
| The tiling segment reuses the status quo but implicitly depends on codegen internal state | Tiling behavior drifts after Stage 2 | Stage 0 extracts the TilingKeyScheme shared layer to remove the implicit contract; tiling_data/tiling go through the status-quo path until they can be validated independently |
| Upstream `FusedScheduledResult` changes in the future | Contract drift during migration | The contract freeze is written into the documentation; agree with the optimize team that this Stage does not change the structure |

---

## 8. Testing and Regression Strategy

### 8.1 Three-Layer Regression
1. **Unit**: the construction correctness of each `ApiCall` subclass→`ascendc` op (gtest, in the `tests/ut/codegen` style, asserting op shapes/attributes).
2. **Source level**: compare the MLIR path `CodegenResult` with golden (structural differences allowed, asserting key semantic segments exist). Golden comes from the status-quo codegen, frozen and committed before the Stage 0 decoupling (see the regression baseline in 6.1).
3. **End-to-end behavior**: the MLIR path kernel compiles and runs through Ascend, compared with legacy on **numerics** (within tolerance) + **performance** (within the no-degradation threshold). This is the final criterion of the behavioral equivalence gate.

### 8.2 Dual-Path A/B (Transitional, Ended at Stage 6)
- The runtime routing switch `AF_MLIR_CODEGEN=off|on|compare` works with the build capability switch `ENABLE_AUTOFUSE_MLIR`: `ENABLE_AUTOFUSE_MLIR=ON` compiles the MLIR path, and with `AF_MLIR_CODEGEN=compare` every case runs both paths with automatic comparison.
- Stages 2-5 are dual-path throughout; **Stage 6 retires legacy and removes the switch**, after which there is only the MLIR single path + continuous golden regression.
- **Future ATT/Schedule migration**: the current codegen-only phase does not introduce the `AF_MLIR_COMPONENTS` or `AF_PIPELINE_BACKENDS` full-pipeline matrix (adding complexity too early). During later ATT/Schedule migration, focused switches `AF_MLIR_ATT=off|on|compare` / `AF_MLIR_SCHEDULE=off|on|compare` may be added, or finally unified into a pipeline routing table such as `AF_PIPELINE_BACKENDS=codegen=mlir,att=mlir,schedule=legacy`.

### 8.3 Stage Gates
- At the end of every Stage: the full must-run case set reaches end-to-end behavioral equivalence + the Stage's new unit tests pass + the source-level golden comparison passes (except registered differences).
- Failing the gate blocks the next Stage; passing the gate makes the Stage an independent delivery/rollback point.
- **Stage 0 gate** (decoupling): after each decoupling sub-step, the full-scenario regression passes equivalently; after decoupling, the codegen internals are a clear S0-S10 sub-step sequence, with each step independently testable.
- **Stage 6 exit gate** (extra): the MLIR-only full flow runs end-to-end + no legacy leftovers + the dual-path switch removed. Passing this gate = Phase 1 delivery complete.

### 8.4 Case Sets
- **First vertical**: the minimal elewise+brc set (Stage 2).
- **Extend reduce**: elewise+reduce (Stage 4).
- **Full scenario**: `tests/st/codegen` + `tests/v35/st` + e2e (Stage 5).
- Longrun cases are included in the regression to prevent performance regressions.

---

## 9. Feature Cross-Impacts and Coding Red Line Checks

> Per AGENTS.md requirements, this section checks `docs/guidelines/cross_feature_check.md` and `docs/guidelines/编码红线.md` item by item.

### 9.1 Feature Cross-Impacts (cross_feature_check.md)

| Scenario | Applicability | Analysis |
|------|--------|----------|
| SuperKernel Python API | Not applicable | This design changes only autofuse `codegen/` and does not touch `super_kernel/*.py` or wheel content. |
| SuperKernel C++/AOT API | Not applicable | `super_kernel/kernel/`, `libascendsk.so`, AOT, and ABI/API are not touched. |
| Autofuse graph optimization | Not applicable | `optimize/`/`ascir/`/`graph_metadef/` are untouched in this Stage; no graph rewrite pass is added and no pass timing changes. |
| Autofuse Codegen/Backend | Applicable | The core scope of this design. codegen internal refactoring + MLIR migration, adding a generation path, with tiling/kernel execution validation covered by dual-path A/B + end-to-end regression. |
| AscendC API / Runtime interaction | Partially applicable | codegen itself is an emission-phase artifact and adds no runtime `rt*`/`aclrt*` calls. Phase 1 does not introduce runtime research, runtime migration, or an artifact runner, and reuses the existing `ascir_tool`/test stubs as the validation entry; later, MLIR codegen will generate AscendC ops / Ascend C calls, and the coverage and limitations of the generated AscendC APIs, the TPipe/TQue/TBuf and tiling data lifecycles, the `ascir_tool` adapter, and the real NPU launch path must be covered. |
| Python/C++ mixed binding | Partially applicable | The `compiler/py_module` (`pyautofuse.cpp:235`) `Codegen::Generate*` entries switch to MLIR-only at Stage 6, and it must be validated that the C++ binding layer and Python calling style are unchanged (behavior compatibility, not an ABI change). |
| Build and packaging | Applicable | Stage 1 introduces pre-compiled LLVM/MLIR + PyAsc source integration, affecting CMake/`build.sh`/third-party dependencies/run package content. It must be ensured that `build.sh --pkg -j 8`, `--no-autofuse`, and incremental/offline builds remain usable (coding red line 10). |
| Testing and coverage | Applicable | The Stage 0 regression baseline, Stages 2-5 dual-path A/B, and the Stage 6 MLIR-only end-to-end all need new UT/ST/E2E coverage. C++ uses gtest/mockcpp. |
| Performance and logging | Partially applicable | Compilation duration: Stage 1 introducing MLIR/PyAsc increases the first compilation duration (one-time, not runtime). Execution performance: codegen remains one-shot emission, and kernel execution performance is guaranteed not to degrade by the behavioral equivalence gate. No massive runtime logs are added. |
| Compatibility | Applicable | The external contract (`FusedScheduledResult` in / `CodegenResult` out) is unchanged; run package installation paths and script arguments are unchanged. Legacy retirement proceeds in two steps after Stage 6 is fully green. |

### 9.2 Coding Red Line Check (编码红线.md)

| Red line | Involved | Description |
|---|---|---|
| 1 No hard-coded sensitive information | Not involved | The migration adds no sensitive information. |
| 2 Validate external inputs before indexing/length use | Not involved | The codegen emission phase does not consume unvalidated external inputs as indexes; axes/shapes come from the validated FusedScheduledResult. |
| 3 Prevent integer overflow/division by zero | Attention | Tiling derivation and actual_size/loop_size computations must keep the current boundary checks (behaviorally equivalent during migration, without weakening existing checks). |
| 4 Resource release covers exception branches | Applicable | The Stage 6 legacy retirement and MLIRContext/Builder lifecycles must be managed explicitly; no cross-SO global destruction dependency (red line 12). |
| 5 Check size before allocation and validate after | Not involved | The emission phase mainly assembles strings/ops, with no large runtime memory allocation. |
| 6 No unspecified evaluation order/UB | Not involved | The migration keeps the current determinism. |
| 7 No unjustified expansion of the modification scope | Applicable | Only codegen internals are changed, without incidentally refactoring optimize/ascir/att; Stage 0 decoupling strictly follows the S0-S10 sub-steps. |
| G1 External API/ABI compatibility | Applicable | `FusedScheduledResult`/`CodegenResult`/the pybind entry do not change ABI/API in this Stage; Stage 6 switches to MLIR-only while keeping behavioral compatibility. |
| G2 No hard-coded chip/platform/framework types | Attention | The existing `npu_arch`/`soc_version` string branches of codegen are **kept as-is** in this stage (behavioral equivalence first), with convergence left for Phase 2. No such hard-coding is added during migration. |
| G3 Graph rewrites keep data/control edge equivalence | Not applicable | codegen has no graph rewrite passes (a pure emitter). |
| G4 Passes with timing dependencies must be explained | Not applicable | No graph rewrite pass is added; the timing of internal MLIR passes (if using the mlir-af pipeline concept) is explained at design time. |
| G5 Graph rewrite results are deterministic | Not applicable | codegen has no graph rewrites. |
| G6 No default massive logs on hot paths | Not applicable | codegen is not a runtime hot path. |
| G7 rt*/aclrt*/AscendC lifecycles | Partially applicable | codegen does not call runtime interfaces directly; Phase 1 only reuses the existing `ascir_tool` launch path and test stubs, adding no runtime/artifact runner. The resource lifecycles of real NPU execution are borne by the existing chain, with additional validation per generated AscendC calls after MLIR codegen integration. |
| G8 No non-open runtime interfaces | Not applicable | Phase 1 adds no runtime interface calls; only the existing `ascir_tool`/test stub paths are reused. |
| G9 Python/C++ binding reference counting/exceptions | Applicable | When Stage 6 switches to MLIR-only, confirm that the pybind layer swallows no errors and reference counting is correct. |
| G10 Build scripts do not break incremental/offline builds | Applicable | Stage 1 MLIR/PyAsc integration must ensure that first/incremental/offline/`--no-autofuse`/specified output path builds all work. |
| G11 Test artifacts do not enter the repository | Applicable | golden/temporary kernel_meta/coverage must be in ignored directories. |
| G12 Global/static destruction does not cross SOs | Applicable | MLIR-related global objects must have explicit Finalize/Cleanup, and must not be released across SOs during destruction. |

---

## Appendix A: Key File Index

### A.1 autofuse (migration target, this repository)
- Main document: `autofuse/mlir/docs/design/2026-06-25-codegen-mlir-migration-design.md`
- Contract in: `common/schedule_result.h`; contract out: `codegen/codegen.h`
- Orchestration: `codegen/codegen.cpp` (`Generate`@377/@395, `GenerateTilingData`@406, `GenerateForInductor`@415, `GenerateTiling`@430/@442, `GenerateInferShape`@451, `GenerateForPgo`@459, `GenerateKernel`@462; att goes through the `tiling_lib_.Generate`@434 wrapper, with bare `att::` calls in `codegen_tiling.cpp:209-243`)
- kernel/loop emission: `codegen/codegen_kernel.h`/`.cpp`, `codegen/codegen_kernel_loop.h`/`.cpp`
- Operator families: `codegen/api_call/{elewise,reduce,broadcast,concat,gather,transpose,datacopy,utils}/`
- Tests: `tests/{ut,st}/codegen/`, `tests/v35/{ut,st}/`
- IR core: `inc/graph_metadef/graph/ascendc_ir/ascendc_ir_core/ascendc_ir_def.h`

### A.2 mlir-af (reference baseline, read-only) `/Users/neo/Code/Ascend-MLIR-gsr`
- Pass registration: `include/Conversion/Passes.td`; pipeline orchestration: `lib/Conversion/AutoFuse/Pipeline.cpp`
- AutoFuse core: `lib/Conversion/AutoFuse/` (GroupAnalysis/GroupOutline/TileFuse including TilePlanGen/TilePlanBuild/SliceComputer/LoopNestBuilder/CubeEmitter/InsertTileBuffers), `include/Conversion/AutoFuse/{GroupInfo,TileInfo,TilePlan}.h`
- Lowering: `lib/Conversion/LinalgToAscendC/`, `lib/Conversion/AscendC*/` (BufferPlacement/Parallelize/PrepareForEmit/FlattenGMPtr/RCoreCombine/DecomposeMultiAxisBroadcast)
- Translation: `lib/Target/CannKernel/CannTranslation.cpp`
- Runtime: `lib/Runtime/`
- AFIR: `include/Dialect/AFIR/`; TmTensor: `include/Dialect/TmTensor/`
- Concept mapping references: `docs/superpowers/plans/2026-05-11-port-af-scheduler-to-vector-plan.zh.md`, `docs/auto-fuse/00-architecture.md`, `docs/AscGraph_Mapping.md`
- ⚠️ Do not reference: `docs/Ascend-MLIR-Detailed-Implementation-V2-*.zh.md` (the unimplemented dev-nyh five-phase blueprint, disconnected from the mlir-af code)
- Submodules: `.gitmodules` (`externals/pyasc` → the official `https://gitcode.com/cann/pyasc.git`; the Autofuse LLVM 21 adaptation and op additions are maintained through the in-repo patchset; `externals/stablehlo`)

## Appendix B: autofuse Concept → mlir-af MLIR Mapping (absorbed from mlir-af documents + code verification)

| autofuse concept | mlir-af MLIR counterpart | Evidence |
|---|---|---|
| fused graph grouping | `auto-fuse-group-analysis` (group_id/topo_index) + `auto-fuse-group-outline` | `Pipeline.cpp:33,41`; `00-architecture.md:41-45` |
| `AxisGroup` (x/y/r/n_group) | `AxisGrouping` (`AxisClass[]` over collapsed axes) | `include/Conversion/AutoFuse/GroupInfo.h` |
| `DoAutoSchedule` | `TilePlanGen` (decisions) + `LoopNestBuilder` (materialization) | `lib/Conversion/AutoFuse/TileFuse/TilePlanGen.cpp`, `LoopNestBuilder.cpp` |
| `TilingCase` (ub/block tiling id, reduce_is_block) | `TilePlan` (Outer/Inner/Full + blockFusedAxes + ubTilingAxis(x/y/r) + reduceTemplate) | `include/Conversion/AutoFuse/TilePlan.h:105-130` |
| reduce three templates kCommon/kAllLoad/kRCore | `TilePlan::ReduceTemplate{None,Common,FullLoad,RCore}` | `TilePlan.h:106` (FullLoad not emitted, RCore trailing only) |
| ATT model info | `TileParam` flag + `TileConstraint` + the `auto_fuse.tiling_infos` module attribute | `TilePlan.h:81-103`; `TilePlanBuild.cpp:56` |
| ATT symbolized tail_size/loop_num/block_dim | tunable func args + `TilePlan::blockDimExprs` | `TilePlan.h:111` |
| `score_func` | `costEstimate(TilePlan)` (placeholder rules) | plan §3.6/§8 |
| buffer allocate | `auto-fuse-insert-tile-buffers` + `ascendc-buffer-placement` | `Pipeline.cpp:123-124` |
| api_call emission | `linalg-to-ascendc` | `Pipeline.cpp:125`; `lib/Conversion/LinalgToAscendC/` |
| tiling data ABI | `ascendc-pack-tiling-data` + the `auto_fuse.tiling_infos` schema v2 | `Pipeline.cpp:140`; `TilePlan.h:176 kSchemaVersion=2` |
| PGO/autotune | `tools/autotuner` (consuming `TunableTile` candidates) | `docs/auto-fuse/06-autotuner-design.md` |
| GlobalTensorInit / TPipe alloc / top-level assembly | `CannTranslation.cpp` (`emitSupportedMixAicGlobalTensorSetup`/`<< "TPipe pipe;"`/`extern "C" __global__`) | `CannTranslation.cpp:1697,2006,1999` |
| multi-core dispatch | `ascendc-parallelize` (`get_block_idx` + `block_idx / grid_n` + `block_idx % grid_n`) | `AscendCParallelizePass.cpp`; `00-architecture.md:282-284` |
| CV fusion | `CubeKind::{None,MatmulOnly,MatmulVecFuse}` + `auto-fuse-restore-matmul` + `CubeEmitter` (⚠️ only Phase 4a, no stage division) | `TilePlan.h:30-38`; `Pipeline.cpp:89`; `CubeEmitter.cpp:123` |

## Appendix C: Notes on Absorbing the Legacy mlir-af Migration Document

The mlir-af repository's `docs/superpowers/specs/2026-06-12-autofuse-mlir-migration-overall-design.md` (status: design - pending review, disconnected from mlir-af's actual independent rewrite) describes "progressively migrating autofuse". Its valuable content has been absorbed into this main document:
- **Module split table** (compiler/ascir/optimize/att/codegen/ascendc top level + schedule/att/codegen subdivisions) → reflected in this main document's 1.1 compilation chain + Stage boundaries with the codegen subdivision (S0-S10); the att/optimize splits belong to later Phases, are not migrated by this design and hence not elaborated, and are registered for later.
- **Runtime carrier clarification** (CANN runtime/ACL as external dependencies, the runtime test stub, the single-kernel launch tool, host/tiling/profile generation artifacts, and the external framework loading path) → the 1.5 scope boundary of this main document has clarified that codegen does not include the generic runtime.
- **Back-to-front migration order** (codegen → ATT → schedule → ASCIR/Python) → the Phase 1 of this main document focuses on codegen, matching the "back-to-front" first stop of that order.
- **Four-layer test gates** (interface golden / artifact diff / E2E CPU simulation / real NPU) → Section 8 of this main document's three-layer regression + end-to-end behavior covers their spirit (CPU simulation/real NPU are carried by the Ascend compile+run end-to-end in this project).
- **Testability tools** (dump-autofuse-pipeline / dump-mlir-pipeline / diff-* / case-minimizer) → registered as optional enhancements of the Stage 2 regression framework, with the diff kernel already covered by the 8.2 dual-path A/B.

Confirmed with the user: this legacy mlir-af document **stays unchanged for now** (neither deleted nor archived), to be decided later as appropriate.
