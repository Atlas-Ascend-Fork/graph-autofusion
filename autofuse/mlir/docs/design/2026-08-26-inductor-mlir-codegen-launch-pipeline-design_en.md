# Design of Integrating the Inductor Production Entry with the MLIR Codegen and bisheng Compilation and Execution Chain

English | [简体中文](./2026-08-26-inductor-mlir-codegen-launch-pipeline-design.md)

- Status: Implemented (full NPU/E2E acceptance is performed according to Section 10)
- Author: niuyuhu
- Related branch: af-mlir

## 1 Introduction

### 1.1 Background

The production compilation entry of Autofuse for Inductor, `Codegen::GenerateForInductor` (`autofuse/codegen/codegen.cpp:394`), currently generates kernel/tiling text entirely through the legacy ASCIR path. The MLIR migration has implemented the following capabilities in phases, but they are not yet chained with each other or with `GenerateForInductor`:

- Scheduling candidate selection: `StaticPlanSelector` (`mlir/bridge/StaticPlanSelector/StaticPlanSelector.h`) supports multi-subgraph candidate selection for static/dynamic shapes.
- ATT integration: `AttSchemaAdapter` (`mlir/bridge/AttSchemaAdapter/AttSchemaAdapter.h`) supports calling ATT in batch for selected candidates to generate tiling source code.
- Single Plan to AFIR: `ScheduleToAfir::PlanToAfir` (`mlir/bridge/ScheduleToAfir/ScheduleToAfir.h`) supports converting one `ScheduledResult` into an AFIR `ModuleOp`.
- AFIR→AscendC four-phase production Passes: `addAFIRToAscendCPipeline` (`mlir/conversion/AFIRToAscendC/AFIRToAscendCPipeline.h`) implements `AFIRLoopGenerate`→`AFIRMemoryAllocate`→`SelectImplementation`→`ConvertAFIRToAscendC`.
- Multi-subgraph aggregation: `GenAggregateTilingData`/`GenAggregateKernelEntry`/`GenAggregateKernelBody` (`mlir/conversion/AFIRToAscendC/`) aggregate the Plan modules selected by N subgraphs into a single independently compilable kernel function entry (`2026-08-24-inductor-production-entry-multi-subgraph-aggregate-design.md`, merged in `30685413`).
- AscendC text emission: `translateToAscendC` (`mlir/api/ascendc/include/ascir/Target/Asc/Translation.h`, with the signature `LogicalResult translateToAscendC(Operation *op, llvm::raw_ostream &os)` — it writes to a stream instead of directly returning a string, and the caller needs to collect the text with `llvm::raw_string_ostream`) supports translating the aggregated Entry Module into complete compilable AscendC device source code. This component was originally an external dependency on the third-party PyAsc repository (old path `mlir/externals/pyasc/...`); it has now been copied entirely into `autofuse/mlir/api/ascendc/` of this repository with commit `8485c128` and evolves independently, no longer an external dependency; the corresponding CMake target is `MLIRTargetAsc` (`autofuse/mlir/api/ascendc/lib/Target/AscendC/CMakeLists.txt:11`). References to the `externals/pyasc` path elsewhere in this document have been corrected accordingly (see Sections 3.5/7.4/6.1).

Section 3.2.2 of `2026-08-18-schedule-space-att-mlir-inductor-architecture.md` explicitly points out that the part of "how the production entry assembles candidates" remains unresolved and explicitly delegates it to "this document (or a new design document)". This document is the implementation design of that delegation: it chains the preceding implemented components into `GenerateForInductor`, fills in the two missing parts of TargetProfile construction and `AutofuseLaunch` host wrapper generation, and finally connects bisheng compilation with Inductor invocation and execution.

### 1.2 Purpose

Without changing the behavior when `ENABLE_AUTOFUSE_MLIR=OFF` or the production behavior of single-subgraph/CV scenarios, add an explicitly enabled MLIR orchestration path so that:

1. `Codegen::GenerateForInductor` (Inductor scenario) and `Codegen::Generate` (TensorFlow scenario entry; this method currently has no actual caller in production code, see the description and known limitation in Section 3.2) can both choose the same unified MLIR orchestration entry `Codegen::CodegenViaMlir` to generate `CodegenResult.kernel`/`tiling`/`tiling_data`;
2. The generated kernel text can be compiled into a `.so` directly by the existing bisheng compilation driver of `autofuse/compiler/python/ascendc_compile.py` (`compile_device_obj`/`build_device_so`/`link_shared`);
3. The generated `AutofuseLaunch` symbol is fully consistent with the production signature/calling convention, so call sites on the Inductor/torchair side can execute the kernel without any modification.

The initial verification scope can be single subgraph + static shapes, but the design itself covers N subgraphs (N≥1) and both static/dynamic shape candidate selection modes, without scenario-specific branches.

### 1.3 Scope

- Coverage: addition of the Codegen orchestration entry, construction and threading of `ascend::TargetProfile`, text generation of the `AutofuseLaunch` host wrapper, assembly of ATT tiling artifacts and the aggregated Tiling Schema, new optional fields of `CodegenOptions`/`AutofuserOptions`, and CMake linking completion. The new orchestration entry serves both call sites of `GenerateForInductor` (Inductor) and `Codegen::Generate` (TensorFlow) uniformly, without adding a third call path (see Section 3.7). **Known limitation**: `Codegen::Generate` currently has no actual caller in production code (`HandleDeviceCodeGenForNonCVFusion`/`HandleHostCodeGenForNonCVFusion` of `pyautofuse.cpp` directly call `GenerateTilingData`/`GenerateKernel`/`GenerateTiling` and do not go through `Generate`, see Section 3.2), so hooking inside `Generate` has no effect on real production TensorFlow traffic for now; per the explicit user instruction, this document hooks only `Codegen::Generate`/`GenerateForInductor`, and whether to connect the call chain from `pyautofuse.cpp` to `Generate` is a separate issue outside the scope of this document.
- Non-coverage: the implementations of `StaticPlanSelector`/`AttSchemaAdapter`/`GenAggregateTilingData`/`GenAggregateKernelEntry`/`GenAggregateKernelBody`/the four-phase production Passes themselves (all completed; this document describes only how to call them); Cube/CV fusion scenarios (the existing Gen* Passes already reject them, and this document does not lift that restriction); the internal implementations of `ascendc_compile.py`/`compile_adapter.py` (reused without modification); code in the torchair/inductor-npu-ext repositories; connecting the call chain from `HandleDeviceCodeGenForNonCVFusion`/`HandleHostCodeGenForNonCVFusion` in `pyautofuse.cpp` to `Codegen::Generate` (see above, a separate issue).

### 1.4 Terminology

Terms defined in `2026-08-18-schedule-space-att-mlir-inductor-architecture.md` and `2026-08-24-inductor-production-entry-multi-subgraph-aggregate-design.md` (Plan/Subgraph/aggregated entry module/KernelEntry/KernelBody/Target Profile) are reused. New terms:

| Term | Meaning |
| --- | --- |
| MLIR orchestration entry | The `Codegen::CodegenViaMlir` added in this document (originally named `GenerateViaMlir`, renamed because it returns a three-state status code, see Sections 3.7/6.1), which serves the two call sites `GenerateForInductor` and `Codegen::Generate` uniformly and distinguishes scenario-specific details (such as the `is_inductor` semantics forwarded to ATT/`PlanToAfir`) by `CallerScene` (`kInductor`/`kTensorFlow`), while the main flow of selection/conversion/Pass/aggregation does not branch by scenario. The return value is the dedicated three-state enum `MlirCodegenStatus{kNotSupported, kFailed, kSucceeded}`: when `kNotSupported` (the switch is off, a Cube fusion scenario is hit, or other "not applicable this time" situations), the caller continues with its own legacy path; when `kFailed`/`kSucceeded`, the caller returns directly with the corresponding `af::Status` and no longer falls back (see Section 3.7). The original diagnostic hook `MaybeDumpAfirFromSchedule` has been deleted, and its dump capability is absorbed into the internal implementation of this entry. |
| AutofuseLaunch host wrapper | The `extern "C" int64_t AutofuseLaunch(...)` function text generated by the new component of this document, which reuses the production ABI starting from `codegen_kernel.cpp:4515` byte by byte. Its parameter layout is derived from the aggregated `main` (annotated with `ascendc.fused_main`) according to `mlir::afir::KernelArgumentIdentity` (`input_index`/`output_index`/`workspace`) and the trailing tiling struct parameter, see Section 3.6. |

## 2 Overall Description

### 2.1 Software Overview

#### 2.1.1 Project Introduction

This requirement is the closing design of the goal "making MLIR Codegen truly produce production-ready Inductor kernels" in the Autofuse MLIR migration. The preceding design documents (07-27/08-05/08-13/08-18/08-24) have completed the independent design and implementation of scheduling candidate selection, Tiling Schema, AFIR→AscendC Passes, and multi-subgraph aggregation, but all stopped at "generating an independently compilable AscendC device source code", without connecting to the production entry `GenerateForInductor`, and without a design for the host-side launch wrapper and compilation driver integration. This document is the final piece of assembly of this chain.

#### 2.1.2 Product Environment

- Depends on the bisheng compiler and the `<<<>>>` kernel launch mechanism provided by the CANN Toolkit; this document does not change that ABI (see the existing conclusion in Section 2.1.2 of the 08-18 doc, which this document reuses directly).
- The compilation drivers reuse `autofuse/compiler/python/ascendc_compile.py` (`get_soc_type`/`compile_device_obj`/`build_device_so`/`link_shared`) and `compiler/python/compile_adapter.py` (`jit_compile`/`kernel_compile`/`host_compile`); both already support production Inductor compilation. This document does not modify their implementations, and only ensures that the content contract of the three string fields of `CodegenResult` (`tiling_data`/`tiling`/`kernel`) is consistent with production.
- When `ENABLE_AUTOFUSE_MLIR=OFF`, no MLIR/LLVM dependencies are introduced and the behavior is fully identical to the current legacy; when `ENABLE_AUTOFUSE_MLIR=ON` but the new switch of this document is not explicitly enabled, the behavior is likewise fully identical to the current legacy (the new path is disabled by default).

### 2.2 Software Functions

1. Adds an optional MLIR orchestration path inside `Codegen::GenerateForInductor`, chaining candidate selection → AFIR conversion → four-phase Passes → multi-subgraph aggregation → AscendC text emission → `AutofuseLaunch` host wrapper generation, and producing a `CodegenResult` with a contract equivalent to the legacy path.
2. Adds construction and passing of `ascend::TargetProfile`: parses the MLIR-side Target Profile from the existing `soc_version` string (added to `CodegenOptions`/`AutofuserOptions`) for use by the four-phase Passes.
3. Adds an `AutofuseLaunch` host wrapper text generation component that outputs a launch function whose text ABI is consistent with the production `codegen_kernel.cpp`.
4. Ensures that the preceding artifacts can be consumed by the existing `ascendc_compile.py`/`compile_adapter.py` compilation drivers without modification, until a `.so` executable by Inductor is generated.

### 2.3 Design Constraints

- C2: The new path is disabled by default (when `ENABLE_AUTOFUSE_MLIR=OFF` or the switch is not explicitly enabled), and must not change any production behavior, artifact content, or performance characteristics.
- C3: The parameter order of `AutofuseLaunch` (`blockDim → stream → input... → output... → workspace → tiling_data`), the return value semantics (`int64_t`, `0` on success, non-`0` on failure), and the `extern "C"` linkage are byte-for-byte identical to production, and call sites (Inductor/torchair side) need no modification.
- C4: The design must cover N (N≥1) subgraphs and both static/dynamic shape candidate selection modes; architectural restrictions such as "supporting only single subgraph" or "supporting only static shapes" are not allowed. The initial verification scope can be narrow (single subgraph + static shapes), decided by how it is invoked (which test cases are chosen), not by code branches.
- C5: The new fields of `CodegenOptions`/`AutofuserOptions` must be optional incremental changes with safe default values, without changing the calling conventions of existing constructors/bindings.

### 2.4 Assumptions and Dependencies

- A1: `StaticPlanSelector::SelectStaticWinner`/`SelectDynamicCandidates`, `AttSchemaAdapter::RunAttForCandidates`, `ScheduleToAfir::PlanToAfir`, `addAFIRToAscendCPipeline`/`createAFIRToAscendCPipelineSession`, `GenAggregateTilingData`/`GenAggregateKernelEntry`/`GenAggregateKernelBody`, and `translateToAscendC` are implemented and behave as described in their design documents; this document calls them directly without re-validating their internal correctness (their UTs already cover it). Among them, `RunAttForCandidates`/`PlanToAfir` currently have only UT callers and no production callers; this document is their first production orchestrator (see Section 3.3) — this means the orchestration code of this document also bears the responsibility of verifying "these two components receive production input for the first time", and the test cases in Section 9.2 need to cover scenarios closer to the real production input distribution than their own UTs; production availability must not be judged only by their existing UTs passing.
- A2: The construction entries of `ascend::TargetProfile`, `TargetSelection::builtinPlatform(soc_version)` + `TargetProfileLoader::load`, already support parsing the existing `soc_version` string format (the `Profiles/manifest.txt` alias table covers the full Ascend910B*/Ascend910_93*/Ascend950* series), with no new mapping table needed.
- A3: `sources["kernel_impl_code"]`/`sources["tiling_struct_code"]`/`host_impl_code` of `ascendc_compile.py`/`compile_adapter.py` only perform text writing and drive compilation, without parsing content semantics; therefore the three string fields of `CodegenResult` satisfy the contract as long as they remain independently compilable as text, without being byte-for-byte identical to the legacy text (except the ABI consistency of `AutofuseLaunch`, see C3).
- A4: The `collectAggregateContract`/`KernelArgumentIdentity` computation logic inside `GenAggregateKernelEntry.cpp` is correct by itself (covered by existing UTs); the interface extensions in Section 3.4 (exporting `validateAggregateContract` as a public function and extending the return type of `runGenAggregateKernelEntry` to `FailureOr<AggregateArgumentLayout>`) change only external visibility and return value assembly, not the internal computation; therefore this extension does not require re-validating the aggregation algorithm correctness, and only needs targeted UTs for the new return value assembly path (see Section 9.2).
- A5: The `Codegen` class currently does not keep the whole `CodegenOptions` as a member (the constructor splits its fields into independent private members); the `soc_version` field added in this document requires a corresponding new private member in the `Codegen` class, initialized in the constructor, so that `GenerateForInductor`/`Generate` can read it. Do not assume "a field becomes automatically available once added to the `CodegenOptions` struct" (see the correction in Section 6.1.2). The explicit switch of the MLIR orchestration path, confirmed with the author, **does not** use the `CodegenOptions` field/`Codegen` private member approach, but instead uses the process environment variable `AF_ENABLE_MLIR_CODEGEN` (see Sections 6.1.2/3.7); therefore the member access issue does not apply to this switch, and `CodegenViaMlir` internally calls `IsMlirCodegenEnabled()` in `codegen.cpp` to read the environment variable. The `soc_version` hook points (`GenerateForInductor`/`Codegen::Generate`) are member methods of `Codegen` itself and can directly read the new private member, with no cross-object access issue; that hooking inside `Codegen::Generate` has no effect on production TensorFlow traffic for now is a known limitation at the call-chain level (see Sections 3.2/3.7), unrelated to this assumption (member variable readability).

## 3 Requirement Analysis and Design

### 3.1 Overall Description

The chain executes serially in the following phases; each phase directly calls one implemented component, and this document adds only the orchestration code between phases and the two missing components (TargetProfile construction, AutofuseLaunch generation):

```
FusedScheduledResult (existing, produced by the legacy schedule)
   │
   ▼
① Candidate selection         StaticPlanSelector::SelectStaticWinner / SelectDynamicCandidates
   │  Output: std::vector<PlanSelection> (out parameter; each element contains subgraph_id/plan_id/template_ids_per_stage;
   │        one element per subgraph for static shapes, one element per (subgraph, plan) for dynamic shapes)
   ▼
①′ (new in this document) Tiling Schema construction   common::BuildTilingFieldSchema(fusedResult) (or the overload by ScheduledResult)
   │  Output: common::TilingFieldSchema (fields list + version), used as the input parameter of ②
   ▼
② ATT tiling generation  AttSchemaAdapter::RunAttForCandidates(op_name, fusedResult, selections, schema, options,
   │                                                       is_inductor_scene, /*out*/bundle, diagnostic)
   │  Output: TilingCodeBundle { tiling_functions: map<string,string>, selections, schema_version, schema_validated }
   │        (does not contain TilingFieldSchema itself; only fills back its version string for consistency validation, see the correction in Section 3.3)
   ▼
③ Single Plan to AFIR    ScheduleToAfir::PlanToAfir(context, fusedResult, scheduledResult, subgraphId, planId, isInductor)
   │  Output: one OwningOpRef<ModuleOp> generated per candidate, annotated with afir.subgraph_id / afir.plan_id
   ▼
④ (new in this document) TargetProfile + Pipeline Session construction (one-time, reused across candidates, see the correction in Section 3.5)
   │  ascend::TargetSelection::builtinPlatform(soc_version) → ascend::TargetProfileLoader::load
   │  → createAFIRToAscendCPipelineSession(context, targetProfile) (internally freezes ImplementationRegistry)
   ▼
⑤ AFIR→AscendC four-phase Passes   create a new PassManager for each candidate module, and after addAFIRToAscendCPipeline(pm, session), run pm.run(module)
   │  Output: AFIRLoopGenerate→AFIRMemoryAllocate→SelectImplementation→ConvertAFIRToAscendC completed inside each candidate module;
   │        the Session (including the frozen ImplementationRegistry) is shared across all candidates and constructed only once
   ▼
⑥ Multi-subgraph aggregation       runGenAggregateTilingData → runGenAggregateKernelEntry → runGenAggregateKernelBody
   │  Output: a single Entry ModuleOp; the arguments of the aggregated main are annotated with afir.kernel_arg
   │  (Erratum 2026-09-14: originally afir.input_index/afir.output_index, now converged into one strongly typed
   │   attribute #afir.kernel_arg<role = ...>, see Section 3.6 of the public-surface refactoring design document)
   │        (workspace is identified by type with no dedicated attribute; tiling is the trailing parameter identified by position, see the correction in Section 3.4);
   │        the return type of runGenAggregateKernelEntry is extended to FailureOr<AggregateArgumentLayout>,
   │        directly carrying (the KernelArgumentIdentity list, tilingArgIndex) for consumption by ⑨, without re-parsing attributes
   ▼
⑦ AscendC text emission  translateToAscendC(entryModule, ostream) (writes to llvm::raw_string_ostream, not directly returning a string)
   │  Output: device-side kernel implementation text (KernelBody, with tiling_key branches)
   ▼
⑧ (new in this document) AutofuseLaunch host wrapper generation   assembles text directly based on the AggregateArgumentLayout returned by ⑥
   │  Output: the function text of extern "C" int64_t AutofuseLaunch(...)
   ▼
CodegenResult { tiling_data = the struct text rendered from the aggregated PyStructType of ⑥ by `mlir::afir::emitTilingDataHeader` (see the description below),
                 tiling      = the text of TilingCodeBundle.tiling_functions from ②,
                 kernel      = the output of ⑦ concatenated with the output of ⑧ }
```

`CodegenResult.tiling_data` reuses the existing header generation entry: `runGenAggregateTilingData` records the aggregated schema named `AutofuseTilingData` in the returned Entry module, the orchestration layer reads it through `mlir::afir::TilingSchema`, and after ⑥ the orchestration layer calls `mlir::afir::emitTilingDataHeader(ArrayRef<mlir::afir::TilingSchema>, llvm::raw_ostream &)` to render it into C++ struct text. This function is declared in `mlir/conversion/AFIRToAscendC/Emit/TilingDataHeaderEmitter.h` with the implementation in the `.cpp` of the same directory; it can consume the schema independently without being attached to an `Operation`. This differs from the path where `translateToAscendC` generates text through `DeclarePyStructOp`; the related output is covered by `IsolatedPlanEntryTest.cpp`. The `TilingCodeBundle` of ATT provides only the tiling computation source code, and the struct field text is generated by the preceding schema entry.

Phases ①-⑦ all reuse existing implemented and tested components (`RunAttForCandidates`/`PlanToAfir` currently actually have only UT calls and no production callers; this document is their first production orchestrator, see Section 3.3). This document adds only: one orchestration function `Codegen::CodegenViaMlir` that chains the preceding phases (added in `autofuse/codegen/codegen.cpp`, at the same level as the existing `GenerateForInductor`/`Codegen::Generate`, serving both uniformly, see Section 3.7), Tiling Schema construction, TargetProfile+Session construction code, and the `AutofuseLaunch` host wrapper generation component; in addition, a small interface extension to `GenAggregateKernelEntry.h`/`.cpp` (exporting the contract validation and extending the return type, see Sections 3.4/7.4; the original C1 constraint has been relaxed, see Section 2.3).

Two known temporary states that this design does not eliminate, only records, and will re-evaluate after ATT completes its own MLIR migration:

- **② running before ③⑤ is a temporary dependency inversion**: the legacy ATT module has not yet migrated to consume the result IR of mlir-codegen, so currently ② must run first so that ATT consumes `FusedScheduledResult`, and then ③⑤ convert the same candidates into AFIR and execute the four-phase Passes; after ATT completes the migration, the expected order should be adjusted to ①→③⑤→②′ (the new ATT consumes the IR produced by ⑤)→⑥⑦, at which point ATT no longer needs to independently recompute loop depth/Load-Store buffer sizes and other information.
- **The `tiling_data` production mechanism has been confirmed by this review as two completely independent, mutually independent paths, rather than "expected to be equivalent but not cross-checked"**: the ATT-side `TilingCodeBundle` only fills back the `version` string of the `TilingFieldSchema` passed in by the caller, and produces no field-level struct text; the aggregated Schema that actually carries field definitions is the `PyStructType` independently derived by `runGenAggregateTilingData` from attributes of the AFIR module such as `afir.stage_id`/`afir.template_id`, completely unrelated to ATT. Therefore the assumption that "the two are expected to be equivalent in content" itself needs re-argumentation — the inputs of the two paths are completely different (one comes from the set of tiling source code strings generated by ATT, the other from MLIR attributes), with no common derivation basis and no natural reason for equivalence. This design determines: `CodegenResult.tiling_data` is produced only by the aggregated `PyStructType` of ⑥, and the ATT-side `TilingCodeBundle.schema_version` is used only for the internal consistency self-check of step ② (see Section 3.3), not participating in `tiling_data` assembly. After ATT completes the migration, ② itself may converge entirely into ⑤⑥, and this issue disappears naturally.

### 3.2 Decision on Where to Place the Orchestration Code

Section 3.2.2 of `2026-08-18-schedule-space-att-mlir-inductor-architecture.md` left an open question of "placing the orchestration code in the C++ Codegen layer or the Python orchestration layer". This document decides: **inside C++**; `Codegen::GenerateForInductor` (`codegen.cpp:394`, the Inductor production path) and `Codegen::Generate` (`codegen.cpp:387`/`437`, the TensorFlow scenario entry) call it first when the switch is on and the scenario is not a Cube fusion one, and fall back to their existing legacy implementations on failure or when conditions are not met (the detailed design of the unified entry and call sites is in Section 3.7).

> **Follow-up revision (added on 2026-08-31)**: This section and Sections 3.3-3.7, 6.1, and 7.4 below originally designed the orchestration entry as the private method `Codegen::CodegenViaMlir` of the `Codegen` class, defined in `autofuse/codegen/codegen.cpp`/`codegen.h`. During implementation, considering that the method body is large (orchestrating candidate selection, per-candidate Passes, and the three aggregation phases), and that apart from the two entry-guard checks its internal logic depends only on `ascir::FusedScheduledResult`, MLIR components, and the `soc_version` string, without depending on other private members of the `Codegen` class, it was changed to the **free function** `mlir::bridge::RunMlirCodegen`, defined in `autofuse/mlir/bridge/CodegenOrchestration/CodegenOrchestration.{h,cpp}` (an `mlir::bridge` component of the same level and style as `ScheduleToAfir`/`StaticPlanSelector`/`AttSchemaAdapter`), landed with `78fa250c` ("extract the Inductor MLIR codegen orchestration logic to the mlir/ directory"). This is the concretization of the "inside C++" decision of this section, not a reversal of the decision itself — `Codegen::GenerateForInductor`/`Codegen::Generate` remain the only two call sites, and the call timing, three-state return code semantics (see Section 3.7), and the core conclusions of this section are completely unchanged. Along with this extraction, the original method name and scenario enum were adjusted accordingly: `CodegenViaMlir` → `RunMlirCodegen`; `CallerScene` → `MlirCallerScene` (to avoid conflicts with other potentially generic `CallerScene` names and to clarify that it serves only the MLIR orchestration entry); the `soc_version` originally read implicitly through `this->soc_version_` is now passed in as an explicit parameter, since the orchestration logic is no longer a member method. The current actual signature is in the updated interface description in Section 6.1; `Codegen::CodegenViaMlir`/`CallerScene` appearing in this section and Sections 3.3-3.7 are historical design snapshots, and readers should follow Section 6.1.

Reasons:

1. `GenerateForInductor` is a real production call boundary between Python (`AutofuserOptions`/`fuser.codegen(...)`) and C++, and `Generate` is the corresponding entry identified at the code level for the TensorFlow scenario; both are public member methods of the `Codegen` class itself. The Python-side calling style (for the `GenerateForInductor` side) does not need to perceive whether the internal path is legacy or MLIR, satisfying the "call sites need no modification" constraint of C3/C5.

   **A known limitation to record**: after verification, `Codegen::Generate` (`codegen.cpp:387`/`437`) is called only by test files across the whole repository; `HandleDeviceCodeGenForNonCVFusion` (from line 551)/`HandleHostCodeGenForNonCVFusion` (from line 638) of `pyautofuse.cpp` — the two functions that are the real production entries of the TensorFlow scenario — directly call the three lower-level methods `Codegen::GenerateTilingData`/`GenerateKernel`/`GenerateTiling` and do not go through `Codegen::Generate`. That is, if the `CodegenViaMlir` call is inserted only inside `Codegen::Generate`, this hook point will not be triggered by real production TensorFlow traffic under the current call chain, and the environment variable switch `AF_ENABLE_MLIR_CODEGEN` is temporarily ineffective for the TensorFlow route, until the two Handle functions of `pyautofuse.cpp` are changed to go through `Codegen::Generate` (or are hooked separately inside themselves). **Confirmed with the author: this document hooks only `Codegen::Generate`/`GenerateForInductor` per the original instruction of Q7**; whether the call chain from `pyautofuse.cpp` to `Codegen::Generate` needs to be connected and how to implement it is a separate issue, explicitly outside the scope of this document (see the non-coverage in Section 1.3); this document only ensures that the mechanism itself (the three-state return code and the internal switch check) is correct and usable inside `Codegen::Generate`, and once the call chain is connected it takes effect directly, with no redesign needed.
2. Candidate selection, ATT calls, AFIR conversion, the four-phase Passes, aggregation, and text emission are all C++ components; if the orchestration logic were placed in the Python layer, these C++ components would have to be exposed one by one to Python bindings, an unnecessary expansion of the API surface that violates general coding red line rule 7 (unjustified expansion of the modification scope is forbidden).
3. Orchestration inside C++ can directly reuse `FusedScheduledResult` (a C++ internal type) without passing intermediate artifacts across the language boundary, reducing serialization overhead (corresponding to the performance evaluation in Chapter 4).
4. The existing legacy implementations of `GenerateForInductor` (Inductor scenario) and `Generate` (TensorFlow scenario entry) already share `ascgen_utils::IsCubeFusedScheduled` to determine Cube/CV fusion scenarios (`codegen.cpp:403`; on the TensorFlow side this check is in the upstream scenario branch of `pyautofuse.cpp:698/748`, part of the "temporarily ineffective" scope described in point 1, see above), indicating that "whether the new Pass path can be taken" is unrelated to the call source (Inductor/TensorFlow) and related only to the fusion scenario; therefore the new orchestration entry does not duplicate a set of checks/orchestration logic per caller scenario, but is made a unified entry `Codegen::CodegenViaMlir`, distinguishing the few scenario-specific details (such as the `is_inductor` semantics of `PlanToAfir` in Section 3.3) through parameters, maximizing reuse and minimizing intrusive changes to the two existing legacy paths.

### 3.3 Functional Requirement 1: Orchestration of Converting Candidate Selection Results into AFIR Modules

1. Introduction

   `Codegen::CodegenViaMlir` receives the `FusedScheduledResult` already produced by the caller (`GenerateForInductor` or `Codegen::Generate`, see Sections 3.2/3.7; the input is fully shared with each legacy path, without re-running the schedule), calls `StaticPlanSelector` for each subgraph in it to select candidates (the unique winner in the static shape scenario, a candidate set in the dynamic shape scenario), then calls `AttSchemaAdapter::RunAttForCandidates` for each candidate in turn (with `TilingFieldSchema` constructed first as its input, see ①′ in Section 3.1) to generate tiling source code in batch, and then calls `ScheduleToAfir::PlanToAfir` for each candidate to convert it into an independent AFIR `ModuleOp`.

2. Input

   - `FusedScheduledResult`: from the legacy schedule phase; the `node_idx_to_scheduled_results` field contains the candidate `ScheduledResult` list of each subgraph, whose non-emptiness is guaranteed by the existing schedule phase and is not validated again by this orchestration code.
   - `ascend::TargetProfile`: produced by the construction flow described in Section 3.5.
   - `CodegenOptions.soc_version` (new optional field, see Section 6.2).

3. Processing

   - For each `(subgraph_id, candidates)` in `node_idx_to_scheduled_results`: call `StaticPlanSelector::SelectStaticWinner` (static shapes) or `SelectDynamicCandidates` (dynamic shapes, determined automatically by the shape information inside `ScheduledResult`, not hard-coded by scenario branches in this orchestration code).
   - For each selected `(subgraph_id, plan_id, ScheduledResult)`: first call `common::BuildTilingFieldSchema` to construct `TilingFieldSchema`, then call `AttSchemaAdapter::RunAttForCandidates` with it as input to obtain `TilingCodeBundle` (containing the `tiling_functions` text; not containing `TilingFieldSchema` itself, only filling back its `schema_version` for the consistency self-check, see the correction in Section 3.1).
   - For each candidate: call `ScheduleToAfir::PlanToAfir(context, fusedResult, scheduledResult, subgraphId, planId, /*isInductor=*/scene == CallerScene::kInductor)` to obtain `OwningOpRef<ModuleOp>` (`scene` is the caller scenario parameter defined in Section 3.7).
   - The `ascend::TargetProfile` + `AFIRToAscendCPipelineSession` shared by all candidates are constructed only once (see Section 3.5); create a new `PassManager` for each candidate module, and after calling `addAFIRToAscendCPipeline(pm, session)`, run `pm.run(module)` to execute the four-phase Passes.
   - On failure of any phase (`LogicalResult` is failure, or an exception is thrown): log a message (level warning, stating the failed phase and subgraph_id/plan_id), and the whole `CodegenViaMlir` returns `MlirCodegenStatus::kFailed` (see Section 3.7); the caller returns directly with the corresponding `af::Status` without falling back to legacy (this is the key difference between the Q7 three-state design and the earlier "fall back on failure" design, see Section 3.7). Exceptions are uniformly caught by `catch (...)` without swallowing logs.

4. Output

   - Success: each subgraph produces a candidate `ModuleOp` list that has completed the four-phase Passes (exactly one per subgraph, because `SelectStaticWinner`/`SelectDynamicCandidates` finally converge to one winner per subgraph for aggregation; in the dynamic shape multi-candidate scenario, the aggregation phase consumes "the selected one per subgraph" plan, and runtime selection among multiple candidates belongs to the existing responsibility of `StaticPlanSelector`, not new content of this design).
   - Failure: `MlirCodegenStatus::kFailed` + failure logs (see Section 3.7; the caller no longer falls back to legacy and returns failure directly).
   - Switch off or a Cube fusion scenario hit: the flow of this section is not entered (the guard is at the entry of `CodegenViaMlir`, see Section 3.7), corresponding to `MlirCodegenStatus::kNotSupported`.

### 3.4 Functional Requirement 2: Orchestration of Multi-Subgraph Aggregation and AscendC Text Emission

1. Introduction

   The per-subgraph candidate modules produced in Section 3.3 are aggregated into a single Entry Module through the three implemented components `GenAggregateTilingData`/`GenAggregateKernelEntry`/`GenAggregateKernelBody`, and then emitted as device-side text through `translateToAscendC`.

   **The interface extension scheme of this section (implementing Q5: removing the original C1 constraint of "not modifying the GenAggregate* components")**: `GenAggregateKernelEntry.cpp` already implements the aggregated contract validation (`collectAggregateContract`, lines 77-90) and argument identity derivation (`KernelArgumentIdentity`), but both are currently file-internal details not exposed externally; `runGenAggregateKernelEntry` currently returns only `LogicalResult`, so callers cannot obtain the already-computed argument identity list. If the orchestration layer wants to know "which input/output/workspace the Nth formal parameter after aggregation corresponds to", the only way is to re-parse the attributes of the aggregated `main` FuncOp — a repeated parsing of an already-computed result, and the two parsing logics risk drifting in the future (one changes the attribute naming rule and the other forgets to sync). Compared with "re-implementing the parsing logic outside the orchestration layer", letting `GenAggregateKernelEntry` directly export the already-computed result as part of the return value is more efficient and less error-prone; therefore this design chooses to modify the external interface of this component (keeping its internal aggregation/validation logic unchanged and extending only the exported surface):

   - Adds the public type `AggregateArgumentLayout` (`GenAggregateKernelEntry.h`):
     ```cpp
     struct AggregateArgumentLayout {
       std::vector<mlir::afir::KernelArgumentIdentity> arguments;  // one-to-one corresponding to the formal parameter order of the aggregated main
       size_t tiling_arg_index;                                    // index of the trailing tiling struct formal parameter
     };
     ```
   - Extracts the contract validation logic already used inside `collectAggregateContract` into the public function `validateAggregateContract(ModuleOp, Diagnostic &)`, which the orchestration layer can call separately before aggregation as a pre-check (contract problems are found before aggregation fails, with earlier and more accurately located logs).
   - Extends the return type of `runGenAggregateKernelEntry` from `LogicalResult` to `FailureOr<AggregateArgumentLayout>`: on success, the aggregated `main` construction and argument identity export complete together; on failure, it is still pure `failure()`, without introducing a third state for callers to distinguish (consistent with the existing `FailureOr` convention; no new design).
   - The preceding changes only add/extend interfaces and do not change the existing computation and validation algorithms inside `collectAggregateContract`/`KernelArgumentIdentity`, satisfying the "minimized changes" principle and eliminating the need for the orchestration layer to re-parse attributes.

2. Input

   - The candidate module list produced in Section 3.3 (one per subgraph, all having completed the four-phase Passes).
   - The metadata required by aggregation for each candidate (`afir.subgraph_id`/`afir.plan_id` and other attributes, already annotated on modules/operations by the phases of Section 3.3; the orchestration layer does not pass them again).

3. Processing

   - Calls `runGenAggregateTilingData`: aggregates the tiling-related attributes already annotated by the four-phase Passes in each candidate module into a single `AutofuseTilingData` (`PyStructType`, whose name reuses the production struct name byte by byte, see `GenAggregateTilingData.cpp:142`).
   - Calls the (extended) `runGenAggregateKernelEntry`: first internally executes the `validateAggregateContract` validation (`ascendc.plan_entries` consistent with the candidate module count, etc., see the error handling in Section 7.5); after passing, generates the aggregated `main` FuncOp — after aggregation each formal parameter is annotated with `mlir::afir::KernelArgumentIdentity` (`kind: Input/Output/Workspace` + `index`), and the tiling struct formal parameter is always at the end of the parameter list, identified by position (no longer relying on the `autofuse.argument_name` string attribute, which was deprecated with `0e9f0486`, see the terminology table in Section 1.4/Section 6.1) — and returns `FailureOr<AggregateArgumentLayout>`.
   - Calls `runGenAggregateKernelBody`: generates the function body for the aggregated `main` (dispatched in `plan_entries` order to the candidate implementation of each subgraph; tiling_key-driven branches were already handled in the `SelectImplementation`/`ConvertAFIRToAscendC` phases of the four-phase Passes, and the aggregation phase does not reintroduce branch logic).
   - Calls `translateToAscendC(entryModule, ostream)` (writing to `llvm::raw_string_ostream`, see the correction in Section 1.1) to obtain the complete KernelBody device-side text.
   - Calls `mlir::afir::emitTilingDataHeader({autofuseTilingData}, ostream)` (`TilingDataHeaderEmitter.h:13`, writing to `llvm::raw_string_ostream`) to render the `AutofuseTilingData` obtained in the previous step into C++ struct text, used as `CodegenResult.tiling_data` (see the description in Section 3.1; this function already exists and is not a new component of this document).

4. Output

   - `KernelBody` text (complete compilable AscendC device source code, not yet containing the host wrapper).
   - `AggregateArgumentLayout` (the return value of the extended interface above), consumed directly by the AutofuseLaunch generation in Section 3.6 without re-parsing attributes.
   - The `tiling_data` struct text (the output of `emitTilingDataHeader`), filled directly into `CodegenResult.tiling_data`.

### 3.5 Functional Requirement 3: TargetProfile and Pipeline Session Construction

1. Introduction

   From the existing `soc_version` string already used on the bisheng compilation driver side (such as `"Ascend910B2"`), construct the `ascend::TargetProfile` required by the four-phase Passes, and construct `AFIRToAscendCPipelineSession` on top of it (the step introduced by the correction in Section 3.3). Both need to be constructed only once within one `CodegenViaMlir` call, reused across all candidate modules involved in that call, and not constructed repeatedly per candidate.

2. Input

   - `soc_version`: a string, from the `CodegenOptions.soc_version`/`AutofuserOptions` kwarg added in this document (see Section 6.2); it is the same caller-provided string as the `ascendc_compile.py --soc_version` parameter, and is not mixed with `aclrtGetSocName()` queried at runtime for Cube tiling (the distinction of the three is in the notes after the terminology table in Section 1.4 and in Section 6.3).

3. Processing

   - `auto selection = ascend::TargetSelection::builtinPlatform(soc_version);`
   - `auto profile = ascend::TargetProfileLoader::load(selection, diagnostic);`
   - If `soc_version` does not hit the `Profiles/manifest.txt` alias table (the internal `HasPlatformAlias` validation of `TargetProfileLoader::loadBuiltin` fails), `load` returns failure and `diagnostic` carries the error message; this orchestration code treats it as `MlirCodegenStatus::kFailed` (see Section 3.7), without adding an independent error code system.
   - `auto session = createAFIRToAscendCPipelineSession(context, profile);`: internally constructs and freezes `shared_ptr<const ImplementationRegistry>`, so that the `PassManager` of all candidate modules in Section 3.3 shares the same `session` (the `session` itself holds the `shared_ptr` by value; it is safe for multiple `PassManager` instances to call `addAFIRToAscendCPipeline(pm, session)` concurrently or sequentially, because the registry is read-only after construction).

4. Output

   - Success: `ascend::TargetProfile` + `AFIRToAscendCPipelineSession`; the former does not directly participate in subsequent calls (already wrapped by the Session), and the latter is passed to `addAFIRToAscendCPipeline` of each candidate in Section 3.3.
   - Failure: failure + diagnostic text; `CodegenViaMlir` returns `MlirCodegenStatus::kFailed`.

### 3.6 Functional Requirement 4: AutofuseLaunch Host Wrapper Generation

1. Introduction

   The only "generates brand-new text" component added in this document (all other components are orchestration calls of existing capabilities). Based on the `AggregateArgumentLayout` returned by the aggregation in Section 3.4, it generates `extern "C" int64_t AutofuseLaunch(...)` function text compatible byte for byte with production `codegen_kernel.cpp:4438-4919`.

   This section also gives the conclusion on the "launch mechanism selection" question raised by the user during the design discussion: CANN externally provides only two kernel launch primitives — the `<<<>>>` triple angle bracket syntax and the `ACLRT_LAUNCH_KERNEL(kernel_name)(...)` macro; both require the target kernel name to be known at compile time, and there is no public API for runtime/handle/string dynamic dispatch (the analysis was completed in Sections 2.1.2/2.2 of `2026-08-18-schedule-space-att-mlir-inductor-architecture.md`). Therefore the answer to "is there a more flexible scheme than the production `<<<>>>`" is negative: the flexibility (multiple struct candidates sharing one launch) has already been solved at a lower level through tiling_key branches (`scf.index_switch`, implemented in `GenKernelEntry.cpp`/`SelectImplementation`), which is unrelated to the choice of launch primitive. Accordingly, the `AutofuseLaunch` generation component of this design chooses to reuse the production ABI byte by byte, rather than designing a new descriptor/LaunchFrame mechanism.

2. Input

   - The `AggregateArgumentLayout { arguments: vector<KernelArgumentIdentity>, tiling_arg_index }` output by Section 3.4: `KernelArgumentIdentity` carries `kind ∈ {Input, Output, Workspace}` + `index` (the ordinal within the same kind), ordered by the formal parameter order of the aggregated `main`; `tiling_arg_index` points to the trailing tiling struct formal parameter (`AscendCKernelABI.h`/`.cpp`, see the terminology table in Section 1.4, introduced with `0e9f0486`, replacing the original `getArgumentKey`/`autofuse.argument_name` string scheme).
   - The aggregated kernel function name (the graph name, with the same semantics as `graph_name` of the legacy path).

3. Processing

   - Traverses `AggregateArgumentLayout.arguments`: obtains the input formal parameter order by ascending `index` of `kind == Input`, the output formal parameter order by ascending `index` of `kind == Output`, and `kind == Workspace` exactly matches the unique workspace formal parameter (the count is always 1, guaranteed by the aggregation phase, see `validateAggregateContract`); `tiling_arg_index` directly gives the position of the tiling struct formal parameter in the overall parameter list, with no extra matching needed.
   - Assembles text following the production template starting from `codegen_kernel.cpp:4515`: the parameter list order is `blockDim → stream → input0..inputN-1 → output0..outputM-1 → workspace → tiling_data`, and the function body is a single `graph_name<<<blockDim, nullptr, stream>>>((uint8_t*)input0, ..., (uint8_t*)output0, ..., (uint8_t*)workspace, *tiling_data); return 0;` (non-CV scenario; the scope of this design does not include CV/Cube fusion scenarios, see the non-coverage in Section 1.3).
   - If `AggregateArgumentLayout` does not match the expected pattern (for example, workspace is not exactly 1, or `tiling_arg_index` is out of range), it is treated as an aggregated contract violation and returns `MlirCodegenStatus::kFailed` (this should theoretically not happen, because `validateAggregateContract` has already been validated upfront in the aggregation phase of Section 3.4; the check here is a defensive finish, not the main validation point of this design).

4. Output

   - The `AutofuseLaunch` function text (string), concatenated with the `KernelBody` text of Section 3.4 as `CodegenResult.kernel`.

### 3.7 Unified Orchestration Entry, Three-State Return Code, and Cube Scenario Guard

1. Background and decision (answering Q7: whether "first try calling CodegenViaMlir, fall back to the old flow on NotSupported, otherwise exit directly with its return code" is feasible)

   **Conclusion: the mechanism itself is feasible; design accordingly.**

   The three-state return code itself (`NotSupported` continues with legacy; `Failed`/`Succeeded` return directly with that status without fallback) is architecturally reasonable and clearer than the design of "silently falling back to legacy on any failure": once the MLIR path has been tried and failed explicitly (rather than "not applicable this time"), running the legacy path again conceals the failure reason and wastes double computation; separating `NotSupported` from `Failed` allows the caller to accurately distinguish "this path is not eligible to run this time" from "it ran but something went wrong". This does not conflict with the existing `SUCCESS`/`FAILED` binary convention of `af::Status`; it adds, on top of it, a three-state enum used only for internal judgment of this orchestration entry, without changing `af::Status` itself and without requiring other `Codegen` methods to adopt the three states.

   Hook locations follow the original instruction of Q7: call `CodegenViaMlir` directly inside the two functions `Codegen::Generate` (`codegen.cpp:387`/`437`, the TensorFlow scenario entry) and `Codegen::GenerateForInductor` (`codegen.cpp:394`, the Inductor scenario entry), without sinking to other files/functions beyond the callers.

   ```cpp
   enum class MlirCodegenStatus { kNotSupported, kFailed, kSucceeded };
   enum class CallerScene { kInductor, kTensorFlow };

   // Caller convention:
   //   status = CodegenViaMlir(...)
   //   If status == kNotSupported: the caller continues with the original legacy flow (not applicable this time, not an error)
   //   Otherwise (kFailed or kSucceeded): the caller returns directly with the af::Status corresponding to status, without falling back
   // No exception propagates to the caller (internally caught by catch (...) and converted to kFailed).
   MlirCodegenStatus CodegenViaMlir(const ascir::FusedScheduledResult &fusedResult,
                                     const CodegenOptions &options, CallerScene scene,
                                     CodegenResult &result);
   ```

   `scene` is used only for forwarding the `is_inductor`/`is_inductor_scene` semantics still required by existing downstream interfaces such as `PlanToAfir`/`AttSchemaAdapter::RunAttForCandidates` in Section 3.3, and does not affect the selection/conversion/Pass/aggregation main flow branches of this entry itself (that main flow is fully identical for the two scenarios).

   **Known limitation (consistent with Section 3.2; only the conclusion is recorded here without repeating the argument)**: `Codegen::Generate` currently has no actual caller in production code — `HandleDeviceCodeGenForNonCVFusion` (from line 551)/`HandleHostCodeGenForNonCVFusion` (from line 638) of `pyautofuse.cpp` are the real production entries of the TensorFlow scenario, but they bypass `Codegen::Generate` and directly call `Codegen::GenerateTilingData`/`GenerateKernel`/`GenerateTiling`. Therefore hooking `CodegenViaMlir` inside `Codegen::Generate` has no effect on real production TensorFlow traffic before the call chain of `pyautofuse.cpp` is connected; the environment variable switch `AF_ENABLE_MLIR_CODEGEN` currently takes real effect only on the Inductor path (`GenerateForInductor`). Whether to connect the call chain from `pyautofuse.cpp` to `Codegen::Generate`, and whether to add unit tests directly covering the `Codegen::Generate`+`CodegenViaMlir` combination, are explicitly listed as separate issues outside the scope of this document per user instruction (see Section 1.3).

2. The switch and Cube scenario guard inside `CodegenViaMlir` (both mapped to `kNotSupported`)

   The entry of `CodegenViaMlir` performs two checks in order, and enters the actual orchestration flow of Sections 3.3-3.6 only when both are satisfied:

   - The environment variable `AF_ENABLE_MLIR_CODEGEN` is not set to `"1"` (that is, `IsMlirCodegenEnabled()` returns `false`): return `kNotSupported` directly (the new path is disabled by default, see C2).
   - `ascgen_utils::IsCubeFusedScheduled(fusedResult)` is true: return `kNotSupported` directly (the existing `GenAggregate*`/four-phase Passes do not support Cube/CV fusion scenarios, see the non-coverage in Section 1.3). The existing Cube-specific legacy branches of the two callers are unaffected and continue with the original logic; this guard affects only the new check of "whether to try the MLIR path" itself.

   If any phase of Sections 3.3-3.6 fails, return `kFailed` (no fallback is triggered); when all succeed, return `kSucceeded` and fill `result`.

3. Call site changes

   - `GenerateForInductor` (`codegen.cpp:394`): before the existing `IsCubeFusedScheduled` check and the `GenerateKernel`/`GenerateTilingForInductor` calls, call `auto status = CodegenViaMlir(fusedResult, options, CallerScene::kInductor, result);`; when `status == kNotSupported`, continue with the existing legacy flow (no change); otherwise directly `return status == kSucceeded ? af::SUCCESS : af::FAILED;`.
   - `Codegen::Generate` (`codegen.cpp:387`/`437`): at the very beginning of its existing implementation, likewise call `CodegenViaMlir(fused_schedule_result, options, CallerScene::kTensorFlow, result)`; when `kNotSupported`, continue with the existing logic (calling `GenerateKernel`/`GenerateTilingData`/`GenerateTiling` etc.), otherwise return the corresponding status directly. As described in the "known limitation" above, this hook point has no effect on real TensorFlow traffic before the `pyautofuse.cpp` call chain is connected, but the mechanism itself is complete, correct, and independently testable inside the function (see the test entry in Section 9.1).
   - `HandleDeviceCodeGenForNonCVFusion`/`HandleHostCodeGenForNonCVFusion`/`HandleDeviceCodeGenForCVFusion`/`HandleHostCodeGenForCVFusion` of `pyautofuse.cpp`: **not modified**. Whether these functions should be changed to go through `Codegen::Generate`, or whether they need separate hooks, is a separate issue outside the scope of this document (see Sections 1.3/3.2).

4. Remove `MaybeDumpAfirFromSchedule`

   `2026-07-27-schedule-att-mlir-migration-design.md` already made clear that `MaybeDumpAfirFromSchedule` is not to be extended into the routing hub of the new path ("the new path is placed in the compiler orchestration layer"). This design goes further: since the unified orchestration entry itself already has the complete selection/conversion/Pass/aggregation capability, `MaybeDumpAfirFromSchedule` (`ScheduleToAfir.h:70`/`ScheduleToAfir.cpp:1060`, with the only call site at `codegen.cpp:432`) no longer needs to exist as a diagnostic dump hook and is deleted; its original dump capability controlled by the unified dump prefix (`ascir::utils::GetDumpFilePrefix()`) environment variable (now uniformly driven by `ascir::utils::GetDumpFilePrefix()`) is equivalently migrated into the internal implementation of `CodegenViaMlir` (output after ③ Single Plan to AFIR using the same environment variable, transparent to users). This change exceeds the "do not modify `ScheduleToAfir`" scope listed by the original C1 constraint, but that constraint has been confirmed as unnecessary to observe (`ScheduleToAfir` itself can be modified; see the synchronized adjustment of C1 in Section 2.3).

## 4 Performance

### 4.1 Compilation Duration

- `ENABLE_AUTOFUSE_MLIR=OFF`: MLIR/LLVM is not linked, with no compilation duration impact (the status quo is unchanged).
- Switch off (default): the first step inside `CodegenViaMlir` checks `IsMlirCodegenEnabled()` (reading the environment variable `AF_ENABLE_MLIR_CODEGEN`) and returns `kNotSupported`; the behavior of `GenerateForInductor`/the Handle functions on the TensorFlow side is line-by-line identical to production, with zero extra compilation overhead.
- Switch on: the new compilation overhead sources are (a) one `PlanToAfir` + four-phase Passes per candidate, growing linearly with the subgraph/candidate count, consistent with the Pass overhead already evaluated in the 07-27/08-13 design documents; this document does not re-evaluate the internal implementation overhead; (b) the three aggregation steps and `translateToAscendC`, already evaluated in the 08-24 doc, linear in the subgraph count; (c) the TargetProfile+Session construction added in this document (once per call, not repeated per candidate) and AutofuseLaunch text generation, both O(argument count) string assembly, far smaller in magnitude than (a)(b) and negligible.

### 4.2 Execution Performance

The kernel generated by the new path is called directly at runtime through `<<<blockDim, nullptr, stream>>>` fully identical to legacy, introducing no extra scheduling layer, adding no host-device synchronization points, and adding no runtime API calls; the runtime overhead is zero increment.

### 4.3 Memory and Artifact Size

- The `AutofuseLaunch` host wrapper text volume is of the same order as the legacy generated text (the same template, with only the parameter count varying with the argument list).
- No runtime package/wheel content is added; the newly linked static libraries `AFIRToAscendC`, `AscendTargetProfile`, and `MLIRTargetAsc` participate in linking only when `ENABLE_AUTOFUSE_MLIR=ON`, and do not affect the artifact size in the `OFF` scenario.

## 5 Non-functional Requirements

### 5.1 Maintainability

`Codegen::CodegenViaMlir` and its sub-steps (Sections 3.3-3.6) are split as independent private methods; each method corresponds to a call of an existing component or a generation action added in this document, and is not interwoven with the implementations of legacy `GenerateForInductor`/`GenerateKernel`/the Handle functions on the TensorFlow side. The two paths are fully parallel at the code level without interfering with each other, facilitating independent evolution or retirement of either path later.

### 5.2 Testability

- Each sub-step (TargetProfile construction, AutofuseLaunch text generation) has an independently testable input/output contract (string input → `TargetProfile`/string output), and UTs can be written separately without depending on the full pipeline.
- UT/ST of the full pipeline reuse the graph construction patterns (such as `abs.py`) and the `compile_adapter.jit_compile` calling style under the existing `autofuse/tests/ut/ascendc/compile/` directory, see Chapter 9.

### 5.3 Portability

No platform-related branches are added; the mapping from `soc_version` to `TargetProfile` relies entirely on the existing `Profiles/manifest.txt` data file. Adding a chip model only requires updating that data file, without changing the code added in this document (echoing coding red line Graph-autofusion rule 2: hard-coding chip types is forbidden).

### 5.4 Reliability

- Failure of any phase (Pass failure, TargetProfile parsing failure, missing aggregation contract, AutofuseLaunch argument pattern mismatch) is normalized to `MlirCodegenStatus::kFailed` + warning logs, and the caller returns directly with `af::FAILED` (no legacy fallback, see the mechanism change in Section 3.7); no intermediate state of "partial output" is returned to the caller.
- All new MLIR context objects (`MLIRContext`, `OwningOpRef<ModuleOp>`) are function-local objects within the call stack of `CodegenViaMlir`, released automatically when the function returns, without introducing resources requiring manual lifecycle management.

### 5.5 Feature Cross-Impacts

Already filled in item by item in the "Design Document Check Results" chapter at the head of the document. Conclusion: Autofuse Codegen/Backend, AscendC API/Runtime interaction, Python/C++ mixed binding, build and packaging, testing and coverage, performance and logging, and compatibility — 7 items applicable in total, with solutions given in the corresponding chapters of this document; SuperKernel Python/C++ APIs and Autofuse graph optimization — 3 items not applicable.

## 6 API Design

### 6.1 Added/Modified API Description

1. `mlir::bridge::RunMlirCodegen` (a free function defined in `autofuse/mlir/bridge/CodegenOrchestration/CodegenOrchestration.h`/`.cpp`), serving `Codegen::GenerateForInductor` and `Codegen::Generate` uniformly (detailed design in Section 3.7, including the known limitation that it has no effect on production TensorFlow traffic for now)

   **This section is the actual API after the 2026-08-31 correction** (the original scheme described here the private method `Codegen::CodegenViaMlir`, see the "follow-up revision" note in Section 3.2; the method body was extracted into the following free function during implementation, with both the signature and placement adjusted, while the semantics — the three-state return code, continuing with legacy on `kNotSupported`, and returning directly on `kFailed`/`kSucceeded` — are unchanged):

   ```cpp
   namespace mlir::bridge {

   enum class MlirCodegenStatus { kNotSupported, kFailed, kSucceeded };
   enum class MlirCallerScene { kInductor, kTensorFlow };

   // kNotSupported: the caller continues with the original legacy flow; kFailed/kSucceeded: the caller returns directly with that status, without falling back.
   // No exception propagates to the caller (internally caught by catch (...) and converted to kFailed).
   MlirCodegenStatus RunMlirCodegen(const ascir::FusedScheduledResult &fused_schedule_result, MlirCallerScene scene,
                                    const std::string &soc_version, codegen::CodegenResult &result);

   }  // namespace mlir::bridge
   ```

   Specific differences from the original scheme:
   - `CodegenViaMlir` → `RunMlirCodegen`, no longer a private member method of `Codegen`, changed to a free function in the `mlir::bridge` namespace — consistent in style with existing components such as `StaticPlanSelector`/`AttSchemaAdapter` in that namespace.
   - `CallerScene` → `MlirCallerScene` (the enum in the same `mlir::bridge` namespace uses a more specific name to avoid confusion with other potentially generic scenario enums).
   - The input is no longer the whole `const CodegenOptions &options` but directly the only used `soc_version` string — because the orchestration logic is no longer a member method and cannot read `this->soc_version_` implicitly, and the function itself needs only this one field, with no reason to pass through the whole `CodegenOptions`.
   - The call timing and three-state return code semantics on the caller `codegen.cpp` side are completely unchanged: `GenerateForInductor`/`Codegen::Generate` call `mlir::bridge::RunMlirCodegen(...)` before their existing legacy calls and pass the corresponding `MlirCallerScene`; when `kNotSupported`, each continues with its existing legacy logic (no change at all), otherwise returns directly with `kSucceeded → af::SUCCESS`/`kFailed → af::FAILED` (the concrete call site code is in `codegen.cpp:401-403`/`446-448`).

2. New field of `CodegenOptions` and the member access correction of the `Codegen` class (`autofuse/codegen/codegen.h`)

   ```cpp
   struct CodegenOptions {
     // ...existing fields unchanged...
     std::string soc_version;  // new; default empty string; an empty value means no target information provided
   };
   ```

   The explicit switch of the MLIR orchestration path is **not** introduced as a `CodegenOptions`/`AutofuserOptions` field (adjusted after confirmation with the author; the reason and implementation are in the description below); this section adds only one field, `soc_version`.

   **This section needs to correct one implicit assumption of the original scheme**: the original scheme assumed that `GenerateForInductor`/`Generate` could directly read `options.soc_version`. After verification, the constructor of the `Codegen` class (around `codegen.cpp:383-385`) does not keep the passed-in `CodegenOptions` as a whole, but splits its fields one by one into independent private members (the existing `tiling_lib_`, `using_att_calc_qbt_size_`); after construction the original `options` object is discarded. Both `GenerateForInductor`/`CodegenViaMlir` are member methods of `Codegen` and can only access the private members of `Codegen` itself, not the `CodegenOptions` instance passed to the constructor by the caller. Therefore `soc_version` must likewise get a corresponding new private member in the `Codegen` class, initialized in the constructor:

   ```cpp
   class Codegen {
     // ...
    private:
     TilingLib tiling_lib_;
     bool using_att_calc_qbt_size_;
     std::string soc_version_;  // new
   };
   ```

   **The MLIR orchestration path switch is changed to an environment variable**: confirmed with the author (do not add an `enable_mlir_codegen` parameter in `pyautofuse.cpp`/`CodegenOptions`, to minimize changes to legacy code), the entry of `CodegenViaMlir` reads no `CodegenOptions` field or `Codegen` private member to decide whether to enable, but calls a helper in the anonymous namespace of `codegen.cpp`:

   ```cpp
   bool IsMlirCodegenEnabled() {
     const char *flag = std::getenv("AF_ENABLE_MLIR_CODEGEN");
     return flag != nullptr && std::string(flag) == "1";
   }
   ```

   That is, only when the process environment variable `AF_ENABLE_MLIR_CODEGEN` is `"1"` is it considered enabled; all other cases (unset or set to other values) are considered disabled. This helper follows the same pattern as the unified dump prefix (`ascir::utils::GetDumpFilePrefix()`) environment variable switch inside the existing `ScheduleToAfir.cpp` (enabled when non-empty), not a newly introduced mechanism. In this way, `CodegenOptions`/`AutofuserOptions`/`Codegen` add no field or member related to "whether to take the MLIR path", satisfying the constraint of "minimizing changes to legacy code"; the reading style of the `soc_version_` member (passed in via `CodegenOptions` at construction → split into the member variable → read from the member in methods) is consistent with the access style of the existing `tiling_lib_`/`using_att_calc_qbt_size_`, not a new pattern.

   Compatibility: the `soc_version` field has a safe default value (empty string), not changing the existing construction style and call sites (the existing construction sites inside `codegen.cpp` need no modification); the environment variable is unset by default, equivalent to the switch being off by default.

3. `AutofuserOptions::Init` adds an optional kwarg (`autofuse/compiler/py_module/pyautofuse.cpp`)

   Adds one optional kwarg, `soc_version` (str, default empty string), parsed following the existing `PyDict_GetItemString`/`PyUnicode_Check` pattern and passed through to the `CodegenOptions` construction parameters (then split into the new private member `soc_version_` of `Codegen`, see the preceding item). **No** `enable_mlir_codegen` kwarg is added (confirmed with the author, see the description in Section 6.1.2) — the MLIR orchestration path is fully controlled by the process environment variable `AF_ENABLE_MLIR_CODEGEN`, and `AutofuserOptions::Init` neither parses nor passes through this switch. When `soc_version` is not passed, the behavior is fully identical to production.

4. AutofuseLaunch host wrapper text (a generated artifact, not a C++ API, but listed as the external ABI contract)

   ```cpp
   extern "C" int64_t AutofuseLaunch(uint32_t blockDim, void* stream,
                                     /* per input: void* inputN */,
                                     /* per output: void* outputN */,
                                     void* workspace, AutofuseTilingData* tiling_data);
   ```

   Reuses the production convention of `codegen_kernel.cpp:4438-4919` byte by byte: the parameter order, the `extern "C"` linkage, and the return value semantics (`0` success, non-`0` failure) are unchanged. Callers (Inductor/torchair side) need no modification. The input/output/workspace/tiling division of formal parameters is based on `AggregateArgumentLayout` (`KernelArgumentIdentity`) of Section 3.6, no longer relying on the deprecated `autofuse.argument_name` string attribute.

### 6.2 API Checklist

| Check item | Sub-item | Involved | Description |
|--------|----------|----------|------|
| API description | Whether API review is needed | Yes | The new fields of `CodegenOptions`/`AutofuserOptions` are new optional capabilities; reviewing them together with this design document is recommended. |
| API description | Whether supplementary documentation is needed | Yes | This document is the supplementary documentation; later, the `soc_version` kwarg and the `AF_ENABLE_MLIR_CODEGEN` environment variable description need to be added to the `AutofuserOptions` usage documentation. |
| API compatibility | Whether behavior is compatible | Yes | All new fields have default values; when not explicitly passed, the behavior is fully identical to production, see C2/C5. |
| API compatibility | Whether ABI/API is compatible | Yes | `AutofuseLaunch` reuses the production ABI byte by byte, see 6.1.4/C3; `CodegenOptions` is an incremental field that does not change the positional semantics of existing fields in the memory layout (new fields are appended at the end of the struct). |
| API constraints | Whether violations are reported clearly | Yes | TargetProfile parsing failure, missing aggregation contract, and AutofuseLaunch argument pattern mismatch all have explicit logs and return `kFailed`, see the handling logic in Sections 3.3-3.6. |
| API testing | Whether independent API cases are needed | Yes | See Chapter 9: TargetProfile parsing failure cases and the AutofuseLaunch ABI snapshot comparison case. |

### 6.3 Distinguishing the Three soc_version Inputs

The `soc_version` string involved in this design must not be mixed with the other two existing soc-version sources of different responsibilities:

1. `ascendc_compile.py --soc_version` / `get_soc_type`: a parameter on the compilation driver side, mapped to the bisheng `--npu-arch=` compilation option. The `CodegenOptions.soc_version` added in this design should be the same string as the value the caller passes to `ascendc_compile.py` (provided uniformly by the Inductor/torchair side), but the two are independent call parameters; this design does not perform automatic synchronization or validation, and the caller ensures consistent passing (no validation code is added, because that consistency guarantee belongs to the existing calling convention and is outside the scope of this document).
2. The `CodegenOptions.soc_version` → `TargetSelection::builtinPlatform` → MLIR `TargetProfile` added in this design: used only by the four-phase Passes, see Section 3.5.
3. `aclrtGetSocName()` queried at runtime by `codegen_tiling_cube.cpp::GetFullSocVersionForCubeTiling`: dedicated to Cube/CV tiling; the scope of this design does not include CV fusion scenarios (see Section 1.3), and this path is not involved or modified.

## 7 Software Design

### 7.1 Key Data Structures

- Adds `AggregateArgumentLayout` (`GenAggregateKernelEntry.h`, see Section 3.4): `{ arguments: vector<KernelArgumentIdentity>, tiling_arg_index: size_t }`, as part of the extended return value of `runGenAggregateKernelEntry`, with a lifetime consistent with the call stack of its constructor (value semantics, returned by value with `FailureOr`).
- Adds the `MlirCodegenStatus{kNotSupported, kFailed, kSucceeded}` enum (actually located in `mlir/bridge/CodegenOrchestration/CodegenOrchestration.h`, in the `mlir::bridge` namespace, not `codegen.h` as stated in the original scheme — see the 2026-08-31 corrections in Sections 3.2/6.1/7.4), used only on the return value of `RunMlirCodegen`, without changing `af::Status` itself.
- `ascend::TargetProfile`, `AFIRToAscendCPipelineSession`, and `mlir::afir::KernelArgumentIdentity` are all existing types (the latter introduced with `0e9f0486`); this document adds only their construction/consumption code.
- The two new `CodegenOptions` fields and the corresponding `Codegen` private members are all value types (`std::string`, `bool`), with lifetimes consistent with their holders and no extra management needed (see Section 6.1.2).

### 7.2 Key Technologies/Algorithms

- No new algorithms. The core technical point is the deterministic mapping from "`AggregateArgumentLayout` to the AutofuseLaunch formal parameter list": group by `KernelArgumentIdentity.kind` (`Input`/`Output`/`Workspace`), sort within each group by ascending `index`, and `tiling_arg_index` directly locates the trailing tiling struct formal parameter, with no string prefix parsing needed (the `getArgumentKey`/`autofuse.argument_name` scheme was deprecated with `0e9f0486`, see the terminology table in Section 1.4). This mapping is one grouping + sorting of O(argument count), with no traversal order non-determinism risk (echoing coding red line Graph-autofusion rule 5).

### 7.3 Flow Design

The main flow is in the data flow diagram of Section 3.1. Exception flow: if any phase of Sections 3.3-3.6 fails → record a warning log (including the failed phase, subgraph_id/plan_id, or diagnostic text) → `CodegenViaMlir` returns `MlirCodegenStatus::kFailed` → the caller returns directly with `af::FAILED` (no legacy fallback, see the mechanism change in Section 3.7), without cleaning up partial results (because no partial state exposed across function boundaries exists before the failure, and local objects are released automatically when the function returns).

### 7.4 Changes to Submodules

- `autofuse/codegen/codegen.h`/`codegen.cpp`: `GenerateForInductor` (`codegen.cpp:394`) and `Codegen::Generate` (`codegen.cpp:387`/`437`) each add a preceding call branch that calls `mlir::bridge::RunMlirCodegen(...)` (when `kNotSupported`, the code path is line-by-line identical to the status quo); `CodegenOptions` adds the `soc_version` field, and the `Codegen` class adds the corresponding private member `soc_version_`, initialized in the constructor (`codegen.cpp:383-385`) (see the correction in Section 6.1.2). **This item has been corrected by the subsequent extraction (see the "follow-up revision" in Section 3.2 and the new entry below)**: the `MlirCodegenStatus`/`MlirCallerScene` enums, the `RunMlirCodegen` implementation itself, and the `IsMlirCodegenEnabled()` environment variable switch read at its entry are not in `codegen.h`/`codegen.cpp`, but were extracted together with `78fa250c` into the new `mlir/bridge/CodegenOrchestration/` directory added below; `codegen.h`/`codegen.cpp` now keep only the thin layer of the `soc_version_` member and the two call sites.
- **(New submodule, added on 2026-08-31)** `autofuse/mlir/bridge/CodegenOrchestration/CodegenOrchestration.h`/`.cpp`: added with `78fa250c`, carrying all the MLIR orchestration logic originally planned for `codegen.cpp` — the `MlirCodegenStatus`/`MlirCallerScene` enums, the `IsMlirCodegenEnabled()` switch check, the orchestration loop of per-subgraph candidate selection → ATT tiling → `PlanToAfir` → four-phase Passes, and the finish of aggregation + `AutofuseLaunch` emission, exposing only one entry, `mlir::bridge::RunMlirCodegen`, externally (see the corrected API description in Section 6.1). The build reuses the existing `autofuse_enable_mlir_bridge` CMake function (from `autofuse/CMakeLists.txt:133`) to compile the `.cpp` directly into `aihac_codegen` as `target_sources`, taking the same path as `ScheduleToAfir.cpp` (because both depend on backend-specific headers such as `ge_common/debug/log.h` and cannot go into the pure MLIR library `AFIRToAscendC`), without creating a new CMake target.
- `autofuse/mlir/bridge/ScheduleToAfir/ScheduleToAfir.h`/`.cpp`: deletes the diagnostic hook `MaybeDumpAfirFromSchedule` and its only call site at `codegen.cpp:432`; the dump capability is migrated into `CodegenViaMlir` (see point 4 of Section 3.7). This change is listed separately in the C1 constraint (`ScheduleToAfir` is not in the "do not modify" scope).
- `autofuse/compiler/py_module/pyautofuse.cpp`: only `AutofuserOptions::Init` adds one optional kwarg parsing (`soc_version`), passed through to `CodegenOptions` for the Inductor side via `GenerateForInductor`; no `enable_mlir_codegen` kwarg is added, and the switch of the MLIR orchestration path is fully controlled by the environment variable `AF_ENABLE_MLIR_CODEGEN`, unrelated to the Python-layer configuration (see Section 6.1.2); **per the original instruction of Q7 and the final conclusion confirmed with the author (see Sections 1.3/3.2/3.7), this document does not modify the four functions `HandleDeviceCodeGenForNonCVFusion` (from line 551)/`HandleHostCodeGenForNonCVFusion` (from line 638)/`HandleDeviceCodeGenForCVFusion`/`HandleHostCodeGenForCVFusion`** — they directly call `Codegen::GenerateTilingData`/`GenerateKernel`/`GenerateTiling` and do not go through `Codegen::Generate`, so the hook added inside `Codegen::Generate` has no effect on real production TensorFlow traffic through this chain for now; this is a known and accepted limitation of this document and is not resolved within its scope.
- `autofuse/mlir/conversion/AFIRToAscendC/GenAggregateKernelEntry.h`/`.cpp`: adds the public type `AggregateArgumentLayout` and the public function `validateAggregateContract`, and extends the return type of `runGenAggregateKernelEntry` from `LogicalResult` to `FailureOr<AggregateArgumentLayout>` (see Section 3.4 for details). **This is a correction relative to the original C1 constraint**: the original C1 listed this file as "do not modify"; this design allows modification to implement Q5 (removing the constraint and adopting the most efficient scheme), and the minimized change scope has been argued (the internal aggregation algorithm is unchanged, only the exported surface is extended), see the synchronized adjustment of C1 in Section 2.3.
- `autofuse/mlir/conversion/AFIRToAscendC/Emit/`: `AutofuseLaunchEmitter.h`/`.cpp` (already implemented), responsible for the text generation described in Section 3.6, with input of `AggregateArgumentLayout` and the graph name, and output of the host wrapper string.
- `autofuse/CMakeLists.txt`: the `autofuse_enable_mlir_bridge` function (lines 133-163) or the `target_link_libraries(aihac_codegen PUBLIC ...)` block of `aihac_codegen` (lines 232-254) appends links to the three targets `AFIRToAscendC` (the `add_mlir_library` defined in `autofuse/mlir/conversion/AFIRToAscendC/CMakeLists.txt:1`), `AscendTargetProfile` (`autofuse/mlir/target/Ascend/CMakeLists.txt:28`), and `MLIRTargetAsc` (`autofuse/mlir/api/ascendc/lib/Target/AscendC/CMakeLists.txt:11`, used by `translateToAscendC`; the original scheme omitted this item); all three participate in linking only when `ENABLE_AUTOFUSE_MLIR=ON` (through the existing `if(ENABLE_AUTOFUSE_MLIR)` branch, see the existing structure at lines 171/200/171 of that file). **The line numbers referenced here by the original scheme (the "existing link list" at lines 133-162) are wrong**: lines 133-162 are the definition of the `autofuse_enable_mlir_bridge` function itself, and the real `aihac_codegen` PUBLIC link list is at lines 232-254; both places can carry the new links, and this document chooses to put them inside the body of the `autofuse_enable_mlir_bridge` function (appended together with the two existing items `AfirBuilder`/`AFIRDialect`, at line 162), because that function itself is the established entry called only when `ENABLE_AUTOFUSE_MLIR=ON`, with no extra condition wrapper needed.
- Not modified: `autofuse/mlir/bridge/StaticPlanSelector/`, `autofuse/mlir/bridge/AttSchemaAdapter/`, `autofuse/mlir/conversion/AFIRToAscendC/AFIRToAscendCPipeline.*`, `GenAggregateTilingData.cpp`, `GenAggregateKernelBody.cpp` (`GenAggregateKernelEntry.h`/`.cpp` has been moved out of the "do not modify" list, see above), `autofuse/mlir/target/Ascend/`, `autofuse/compiler/python/ascendc_compile.py`, `compile_adapter.py`, and the `Codegen::Generate` method itself inside `autofuse/codegen/codegen.cpp` (see above).

### 7.5 Error Handling

#### 7.5.1 System Errors

- TargetProfile parsing failure (`TargetProfileLoader::load` returns failure): normalized to `MlirCodegenStatus::kFailed`, without terminating the process or propagating exceptions.
- Four-phase Pass execution failure (`PassManager::run` returns failure): same as above.
- Missing aggregation contract (`validateAggregateContract` validation fails, such as `ascendc.plan_entries` inconsistent with `planModules.size()`): same as above.

#### 7.5.2 API Errors

- `CodegenViaMlir` expresses the state to the caller with the `MlirCodegenStatus` three-state return value + the filled (`kSucceeded`)/unfilled (`kNotSupported`/`kFailed`) `result`, without adding exception types, staying isomorphic with the error handling style of the other existing `Codegen` methods that use `af::Status` (the three states are a layer added on top of it, semantically "an intermediate state inserted outside `af::Status`, used only for internal judgment of this entry", without changing `af::Status` itself, see point 1 of Section 3.7).
- Logs on failure are output through the existing logging component (level warning), containing the phase name and subgraph_id/plan_id or the diagnostic text, for offline troubleshooting, without propagating extra exceptions to Python callers (keeping the call sites unchanged as agreed in C3).

## 8 Compatibility Check

- Existing script parameters are unaffected: the command-line parameters of `ascendc_compile.py`/`compile_adapter.py` are unchanged.
- Configuration files are unaffected: `Profiles/manifest.txt` is read-only, with no new format.
- The installation directory/shared library artifact layout is unaffected: when the environment variable `AF_ENABLE_MLIR_CODEGEN` is not set to `"1"` (default), the artifacts are fully identical to production; when set to `"1"`, the artifact content changes but the artifact form (the `.so` name and the three-segment tiling/kernel text contract) is unchanged.
- The external APIs of the Python package are unaffected: `AutofuserOptions` adds optional kwargs with default values, not changing the behavior of existing positive calls (such as `AutofuserOptions(tiling_lib_path="", tiling_lib_codegen_symbol="")`).
- Historical models and user code are unaffected: the `AutofuseLaunch` ABI is unchanged byte by byte, and call sites on the Inductor/torchair side need no modification (C3).

## 9 Test Design

### 9.1 Test Boundary

- Test entry: C++ UTs indirectly cover `CodegenViaMlir` through the combination of the public `GenerateForInductor` + the environment variable `AF_ENABLE_MLIR_CODEGEN` (inside UTs, an RAII helper such as `ScopedMlirCodegenEnv` performs `setenv`/`unsetenv` within the test body to avoid polluting other cases, see `test_codegen_tiling.cpp`); the `Codegen::Generate` side is likewise covered by direct calls through the public method + the environment variable combination (both are public member methods of `Codegen`, with no friend/protected access needed). The Python ST sets the environment variable `AF_ENABLE_MLIR_CODEGEN=1` and then constructs `AutofuserOptions(soc_version="Ascend910B2", ...)` + `fuser.codegen(...)` to trigger the `GenerateForInductor` side; the `Codegen::Generate` side, which currently has no production caller (see the known limitations in Sections 1.3/3.2/3.7), is covered only by directly constructing a `Codegen` instance in C++ UTs, not triggered through the Python side or `pyautofuse.cpp`.
- Test exit: content validation of the three string fields of `CodegenResult`; ABI snapshot comparison of `AutofuseLaunch` text fragments; execution result comparison of the `.so` produced by calling `ascendc_compile.py`/`compile_adapter.py` through the existing e2e runner.
- Stub modules: the TargetProfile parsing failure scenario is triggered by passing an invalid `soc_version` string not in the `Profiles/manifest.txt` alias table, with no mock needed.
- Verification data: reuse the existing graph construction patterns such as `autofuse/tests/ut/ascendc/compile/abs.py`, and add a minimal positive case of single subgraph + static shapes.

### 9.2 Test Case Design

| Test category | Key test item | Test method | Case type |
|----------|------------|----------|----------|
| Function | Full-chain generation, compilation, and execution for single subgraph + static shapes | Construct a minimal graph → set the environment variable `AF_ENABLE_MLIR_CODEGEN=1` → `codegen` → `compile_adapter.jit_compile` → execute and compare results | UT/ST |
| Function | Full chain for the N subgraph (N≥2) aggregation scenario | Reuse the multi-subgraph aggregation UT graph construction of the 08-24 doc, connected to the new orchestration entry of this document | UT |
| Function | Dynamic shape candidate selection scenario | Construct a graph with dynamic shape axes, verifying that the `SelectDynamicCandidates` path is reachable and produces a compilable kernel | UT |
| Exception | When `ENABLE_AUTOFUSE_MLIR=OFF` or the environment variable `AF_ENABLE_MLIR_CODEGEN` is not set to `"1"`, the behavior is byte-for-byte equivalent to legacy | Run legacy and "switch off" paths separately for the same graph, and compare that the three field texts of `CodegenResult` are fully identical | UT |
| Exception | TensorFlow scenario entry (`Codegen::Generate`) + Cube fusion scenario + environment variable `AF_ENABLE_MLIR_CODEGEN=1`: still skips the MLIR path and falls back to the original implementation | Directly construct a `Codegen` instance, reuse the Cube fusion graph construction of the 08-24 doc, set the environment variable `AF_ENABLE_MLIR_CODEGEN=1`, and call `Codegen::Generate` directly, asserting that `CodegenViaMlir` returns `kNotSupported` (the `IsCubeFusedScheduled` guard is hit) and the final result is consistent with the legacy path; **Note**: this case verifies only the correctness of the internal mechanism of `Codegen::Generate` itself, and does not mean covering the production TensorFlow call chain of `pyautofuse.cpp` (that chain currently does not go through `Codegen::Generate`, see the known limitations in Sections 1.3/3.2/3.7) | UT |
| Exception | TargetProfile parsing failure (invalid `soc_version`) | Pass a string not in the manifest alias table, asserting that it returns failure and falls back to legacy, and that the result after fallback is consistent with the pure legacy path | UT |
| Exception | Missing aggregation contract (`plan_entries` inconsistent with `planModules`) | Reuse the contract-missing construction of the 08-24 doc | UT |
| Exception | AutofuseLaunch argument pattern mismatch | Construct an aggregated `main` missing `workspace`/`tiling` arguments, asserting that generation fails | UT |
| Compatibility | ABI snapshot comparison of the `AutofuseLaunch` text | For a fixed input graph, compare the generated `AutofuseLaunch` function signature text with the pre-recorded legacy signature template byte by byte | UT |
| Compatibility | Default values of the new `CodegenOptions`/`AutofuserOptions` fields do not change existing calls | Existing test files (such as `abs.py`) are not modified and rerun directly to confirm the results are unchanged | UT |
| Performance | Zero compilation overhead when the switch is off | Time the `GenerateForInductor` calls "before/after enabling the switch" separately for the same graph (with the switch off), confirming no statistically significant difference in duration | Manual verification |
| Feature cross-impact | Executable verification of bisheng compilation artifacts | The generated `.so` is executed through the existing e2e runner of `autofuse/tests/st/codegen/e2e/`, comparing computation results with the reference implementation | ST/E2E |

### 9.3 Test Commands

```bash
sh build.sh -u --module=autofuse_framework -j 8
sh build.sh -s --module=autofuse_e2e -j 8
```

Expected result: all new UTs pass; existing UT/ST (especially those related to legacy `GenerateForInductor`) keep passing, with no regressions.

## 10 Acceptance Criteria

1. Function: in the single subgraph + static shape scenario, after setting the environment variable `AF_ENABLE_MLIR_CODEGEN=1`, a `.so` compilable by `ascendc_compile.py`/`compile_adapter.py` can be generated, and its execution result is consistent with the computation result of the `.so` generated by the legacy path.
2. Function: the design covers N subgraphs (N≥1) and both static/dynamic shape modes, with the corresponding UT cases passing, and no architectural limitation of supporting only a single scenario (corresponding to C4).
3. Compatibility: when `ENABLE_AUTOFUSE_MLIR=OFF` or the environment variable `AF_ENABLE_MLIR_CODEGEN` is not set to `"1"` (default), the output of `GenerateForInductor` is byte-for-byte identical to before this design was implemented; the `AutofuseLaunch` ABI snapshot comparison case passes.
4. Testing: all UT/ST cases listed in Chapter 9 pass, and existing regression tests (`build.sh -u --module=autofuse_framework -j 8`, `build.sh -s --module=autofuse_e2e -j 8`) have no new failures.
5. Performance: the compilation duration with the switch off has no statistically significant difference from before this design was implemented.
6. Documentation: this design document has completed review; the description of the new kwargs of `AutofuserOptions` is supplemented into the corresponding usage documentation (if it exists); the known limitation (the `Codegen::Generate` hook has no effect on production TensorFlow traffic through `pyautofuse.cpp` for now, see Sections 1.3/3.2/3.7) has been explicitly recorded in the documentation, and the acceptance scope itself does not require connecting that chain.
