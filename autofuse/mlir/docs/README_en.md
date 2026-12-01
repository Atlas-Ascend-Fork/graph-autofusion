# Autofuse MLIR Architecture and Document Index

This directory keeps only three types of documents: long-term designs, phase development records, and current usage guides. New developers read this index first and then choose
a category by task, without traversing all historical documents.

## Overall Architecture

```text
mlir/
├── api/ascendc/        Dialects/conversions/serialization that the AFIR-to-AscendC API lowering depends on. Forked from PyAsc and evolved independently
├── artifact/           Deliverable assembly: multi-candidate aggregation and device/host text emission. The only layer in mlir/ that produces no IR
├── bridge/             Bridge from the legacy ScheduledResult/neutral DTO to AFIR
├── cmake/              LLVM/MLIR dependency resolution
├── conversion/         Official cross-dialect lowering from AFIR to the target dialects
├── demo/               Migration demos and temporary implementations to be replaced by the official pipeline
├── dialect/AFIR/       AFIR Support, IR, and in-dialect Transforms
├── docker/             Build and verification scripts for the dev+LLVM images
├── docs/               The three document types (design, development, guides) and the unified index (this document)
├── scripts/            Environment entry, dependency preparation, and lightweight check scripts
├── test/               Autofuse MLIR GTest and LIT
└── tools/              af-opt, AFIR generators, and migration helper tools
```

The data flow is single-directional layering. `bridge/` constructs the upstream ScheduledResult/DTO into `dialect/AFIR` (Support → IR →
Transforms internal layering). `conversion/AFIRToAscendC` converges and lowers AFIR to the
AscendC/EmitAsc dialects provided by `api/ascendc/`. `artifact/` is downstream of it, aggregating the lowered candidate modules into one entry
module and emitting the deliverables on both sides (`KernelSource` produces the kernel source code, TilingData header, and
host wrapper, and `TilingSource` produces the Inductor host tiling ABI). `demo/` is a temporary comparison path to be replaced by the official
pipeline and is not in the official dependency direction. For the complete layering
rationale, module boundaries, and verification results, see [Autofuse MLIR architecture refactoring design](design/2026-08-06-autofuse-mlir-architecture-refactoring_en.md).

## Directory

| Directory | Content | Usage principle |
|---|---|---|
| `design/` | Current/target architecture, component designs, and long-term migration plans | Answers 'why the system is designed this way'. Update it together when a plan changes |
| `development/` | A wave of requirements, bugfixes, refactoring, and implementation summaries | Answers 'what exactly this wave changed'. Use date prefixes uniformly |
| `guides/` | Development, build, and collaboration manuals and reference materials | Answers 'how to operate or query now'. Does not record phase status |

## Recommended Reading Order

1. [Autofuse MLIR architecture and build refactoring design](design/2026-08-06-autofuse-mlir-architecture-refactoring_en.md): Understand the current directory, targets, and dependency boundaries.
2. [LLVM/MLIR dependency policy](guides/llvm_dependency_policy_en.md): Prepare the development environment.
3. Choose a topic design or development record below according to the specific work.

## Current Designs

| Document | Status | Current description |
|---|---|---|
| [Two-dimensional tile addressing design for transfers](design/2026-09-20-two-dim-transfer-addressing-design_en.md) | Completed (S1~S5, all acceptance items checked) | After reduce splits the R axis, tiles are multidimensional, but none of the four scalar axis fields of `TransferPlan` can handle them: `.front()` has no size check (**silently moving data incorrectly**), the `splitPairOtherId` reverse lookup breaks immediately when it encounters a merged block axis, and offsets do not multiply by stride. The design changes to a `TransferDim` array without axis ids plus an offset expression based on the **`axis \ vectorized_axis` set difference**. The four reduction rules of the effective view are copied from legacy, and more than 2 axes are wrapped in `scf.for`. The 2026-09-21 ARAR probe measured 4/3/3/2 axes for the four tiling cases. S3 completed numerical acceptance with a real ARAR CPU E2E pinned to plan 0 / template 3. The S4 outer loop and the merged lowering of multi-axis AR reduce have landed and passed acceptance. The S5 debt cleanup is complete (axis binding list + MemoryAllocate end check, `proveExpressionsEqual` changed to `ParseRelaxed`, two dead code cleanups, added coverage of `TransferPlanSide`, and map/descriptor verification assigned to L4), with artifacts unchanged byte by byte at 44/44. The two S5 acceptance items **were all completed on 2026-10-02**: **the six-combination E2E matrix fully passed on the 910B real device on 2026-10-02** (RCommon/AllLoad four cells 10/10, RCore two cells 3/3 each; note that the 'AllLoad × two-dimensional RA' cell does not exist and is covered by ARA with 3 or more dimensions). The two RCore blockers recorded earlier (the `Workspace` node and the tiling_key naming divergence) have both been removed by previous commits. The RCore probes of this group use small A and large R. Whether cross-core triggering occurs still needs checking of the actual R shards and the phase 2 merge count. A single-core CPU E2E cannot replace cross-core verification. The matrix criterion was also changed to scale with the reduction length (`margin × sqrt(n) × eps`); a hard-coded 1e-5 would falsely report defects on cells where long reductions cancel out. The lit side was also completed: each of the four existing reduce lit cases adds a `Ascend950DT_950x` RUN line, and the RCore two cells add `conversion/afir-to-ascendc-reduce-rcore.mlir` (there was no lit at all before; one real dump pins both stages). **The outputs of the five cases are byte-by-byte identical on the two targets**, indicating that the reduce lowering has no target-specific branches (AllLoad was measured on 2026-10-01 to be compilable and numerically correct; see [AllLoad template design](design/2026-10-01-afir-reduce-allload-template-design_en.md)). |
| [AFIR reduce AllLoad template design](design/2026-10-01-afir-reduce-allload-template-design_en.md) | Implemented (pending review) | **Overturns the recorded conclusion that the AllLoad template cannot compile**: the 2026-10-01 probe measured that the AllLoad candidates not only compile, but also pass all CPU E2E numerical checks for the five shapes pinned to that plan (`[16,32]`, `[16,37]` with an R tail block, `[17,32]` with an A tail block, `[8,1024]` with large R, and `[4,32,8]` ARA). Three applicability-domain conclusions follow: two-dimensional AR has AllLoad. **two-dimensional RA does not produce** AllLoad candidates at all (`IsLegacyFullLoadReduce` requires `in[0]==out[0]`, and `IsTailReduceFullLoad` requires 3 or more axes with the reduction on the last axis). Therefore, the 'AllLoad × RA' cell in the six-combination matrix can only be covered by three-dimensional ARA—and the `vectorized_axis` of ARA is `[R, A, A]`, which for the first time reaches the **A-group chained product** term in the RA `srcShape` formula that previously had no corpus. `is_reduce_mem_reuse` takes effect in the scheduler's `buf_que_allocator`; the MLIR side has no read point and should not have one. Therefore, this design changes no lowering code or scheduler. Its content is pinning cases (5 E2E + 2 lit), supplementing the three-dimensional corpus, and rewriting three outdated conclusions. |
| [Master switch for pinning plan / pinning template](design/2026-10-03-mlir-plan-pinning-switch-design_en.md) | Removed | Historical design. The MLIR-specific pinning and `option_error` have been deleted. Reduce regression reuses the ATT `AUTOFUSE_DFX_FLAGS`, and DFX does not prune MLIR candidates. Normal orchestration still attempts static best-selection, keeps all candidates when static selection is undecidable, and does not remove failed candidates. ATT uses the original schedule/case numbers. For usage, see [NPU test instructions](../test/e2e/npu/README_en.md#reduce-template-selection). |
| [One-dimensional calCount design for elementwise on multidimensional tiles](design/2026-09-22-elementwise-multidim-calcount-design_en.md) | Completed | After S4, `TransferPlan::dims` can contain multiple items, but elementwise uses the plan length directly as the vector length, which covers only the innermost segment. It was therefore blocked by a temporary gate of `extents.size() <= 1`, and the elementwise-reduce fusion already supported by legacy was rejected by the MLIR backend. This design reproduces the legacy `Tiler::TensorActualSize` and folds a multidimensional local view into a one-dimensional `calCount` (`1 + Σ (actual-1) * nominalStride`), still calling a one-dimensional AscendC API once. It adds neither a two-dimensional API nor an inner compute loop. As a side change, the reduce access-form gate is relaxed from 'must be a queue' to 'must be in UB'; otherwise, `afir.sum` of a fused graph cannot be lowered. |
| [AFIR ReduceSum RA lowering design](design/2026-09-21-afir-reduce-sum-ra-lowering-design_en.md) | Implemented and verified | The RA physical outer/inner mapping and the resultSpan strided slot merge have landed. The two AR/RA RCore stages have completed NPU verification. The Workspace and tiling_key naming blockers have been removed. Cross-core coverage is judged by the actual R shards and the phase 2 merge count, not only by the input A size. The unfinished old S4 items are historical records. |
| [AFIR public DSL architecture refactoring design](design/2026-09-09-afir-public-dsl-architecture-design_en.md) | In progress | Design-level refactoring: four-layer namespaces (afir / transform.afir / afplan / adapter), moving value attributes to Type, making resources SSA, and positioning the Schedule and ATT migrations. It replaces the 2026-09-06 AFIR Kernel DSL capability design. All items in the current scope have landed. For the remaining items (exiting `TQue` / op completion / Schedule migration / ATT migration / performance baseline), see section 5.7 of that document |
| [AFIR op completion: elementwise slice development plan](design/2026-09-17-afir-op-completion-elementwise-slice-design_en.md) | Pending review | The family slicing and first-slice plan for item 2 'op completion' of the 5.7 remaining items. It contains verified pipeline facts (coverage on both sides, platform differences in four tiers D0~D3, and the tmp buffer data pipeline), the five-step E0 foundation, and waves E1~E8. E0-1 is complete. For conclusions, see the [op lowering comparison table](guides/ascir_op_lowering_matrix_en.md). It is organized as a development plan and does not follow the design document template |
| [AFIR layering refactoring design](design/2026-09-14-afir-layering-refactor_en.md) | Six phases landed | The responsibility split and file ownership of `conversion/AFIRToAscendC/`, the gate that `dialect/AFIR/` does not depend on backend dialects, and the phase redivision of `addPlanCandidateLoweringPipeline`. It has six phases, with the criterion 'whether the artifact is AFIR' |
| [Autofuse MLIR architecture refactoring design](design/2026-08-06-autofuse-mlir-architecture-refactoring_en.md) | Completed | AFIR layering, conversion target convergence, demo isolation, and document archiving have all landed |
| [Kernel Entry generation design](design/2026-08-08-kernel-entry-generation-design_en.md) | Implemented | Generates the single-SR main, and the graph/plan two-level dispatch of the multi-SR aggregate main |
| [TilingData schema and header generation design](design/2026-08-13-tiling-data-schema-and-header-generation-design_en.md) | Implemented | Generates the single-SR/aggregate schema and recursively outputs the C++ TilingData header |
| [AFIR/AscendC op capability architecture design](design/2026-08-05-afir-op-capability-architecture-design_en.md) | Architecture baseline | The capability infrastructure D0~D2 and the `afir.add` vertical sample are implemented. Canonical AFIR integration belongs to this refactoring |
| [AFIR → AscendC pass pipeline design](design/2026-08-05-afir-to-ascendc-pass-pipeline-design_en.md) | In production | The current four phases are ABI/tiling parameter preparation, loop/resource/synchronization materialization, implementation selection and lowering, and host artifact generation. It includes the Reduce scratch logic scope and the general axis-binding liveness check, and does not change the physical scratch allocation. |
| [Autofuse Codegen MLIR migration design](design/2026-06-25-codegen-mlir-migration-design_en.md) | Long-term plan, partially landed | The production MLIR Codegen routing and AFIR→AscendC are in production. The complete ATT/Schedule migration remains a long-term goal. The early states in the main text must be read together with the later topic documents. |
| [ScheduledResult → MLIR (Codegen/ATT/Schedule) migration design](design/2026-07-27-schedule-att-mlir-migration-design_en.md) | Long-term plan, partially landed | ScheduledResult→AFIR is used in production orchestration. ATT/Schedule are still provided by legacy. Do not misread these two unmigrated items as Codegen not being in production. |
| [Inductor production entry integrating MLIR Codegen and the bisheng compilation and execution pipeline design](design/2026-08-26-inductor-mlir-codegen-launch-pipeline-design_en.md) | Implemented | MLIR orchestration, AscendC emission, bisheng compilation artifacts, and the `AutofuseLaunch` pipeline have landed. For the complete NPU/E2E acceptance, see section 10 of the document |
| [AFIR symbolic expression design reusing SymEngine](design/2026-07-31-mlir-symengine-integration-design_en.md) | Draft | The AFIR symbolic basic capabilities are implemented. The complete ShapeEnv/Host Tiling is not yet implemented |

## Development Records

| Document | Status | Current description |
|---|---|---|
| [Phase 1 MLIR environment preparation implementation summary](development/2026-06-27-phase1-environment-preparation_en.md) | Completed | Both the currently retained capabilities and the retired stage drafts are noted |
| [AFIR code quality improvements](development/2026-08-05-afir-code-quality-improvements_en.md) | Completed | The enum, shape, function role, ABI, bridge registry, and demo ownership improvements have landed |
| [AFIR dialect refactoring development implementation plan](development/2026-08-13-afir-dialect-refactoring-implementation-design_en.md) | Pending implementation | Directly defines the target IR, attributes, Interfaces, bridge mappings, passes, and test implementations |
| [AFIR op completion (elementwise slice) progress and remaining tasks](development/2026-09-17-afir-op-completion-elementwise-progress_en.md) | In progress | The implementation records of waves E0~E6: why each op is written that way, which blocker was overturned, and where the changes are. **The to-do list has been moved out**; see the next row. This document serves only as the source of details |
| [AFIR elementwise slice: remaining issue list](development/2026-09-22-afir-elementwise-remaining-issues_en.md) | In progress | The **only working list** (L-1~L-20, in six phases) reordered by the full review after the comparison family was connected. It replaces the 'remaining issues' table in the progress document. Each item contains evidence, failure modes, and completion criteria. Phase F is maintainability (fork isolation, layered dtype checks, E2E templates, and comment conventions). On 2026-10-20, the BR-1~BR-3 coverage gaps of Broadcast + Reduce and the actual NPU route evidence were added |
| [Inductor MLIR Codegen end-to-end flow chart and phase description](development/2026-08-31-inductor-mlir-codegen-pipeline-overview_en.md) | Status description | Draws the full-pipeline Mermaid diagram of `RunMlirCodegen` based on the actual code after `427b8751` landed, listing inputs/outputs/responsibilities phase by phase for a quick overview |
| [910B wrongly judged as not supporting DataCopyPadExtend](development/2026-09-20-datacopy-pad-extend-wrongly-disabled-on-910b_en.md) | Closed | Both V2201/V3510 enable `DataCopyPadExtend`. The 910B API UT and the `Ascend910_9362` real device cover bidirectional non-zero strides and misaligned tail valid data. The wrapper keeps the upstream original state, and the lowering matrix remains a source-generated snapshot |

## Development Guides

- [MLIR agent collaboration and Git commit guide](guides/agent_collaboration_guide_en.md)
- [LLVM/MLIR dependency policy](guides/llvm_dependency_policy_en.md)
- [CLion Docker Toolchain configuration guide](guides/clion_docker_toolchain_en.md)
- [PyAsc AscendC operator coverage matrix](guides/pyasc_ascendc_op_coverage_en.md)
- [PyAsc AscendC Op Inventory](guides/pyasc_ascendc_op_inventory.csv)
- [AscIR op two-platform lowering comparison table](guides/ascir_op_lowering_matrix_en.md) (with the [.csv](guides/ascir_op_lowering_matrix.csv)):
  op-by-op comparison of API names / extension headers / tmp / scalar constraints between the legacy v1 (mem-based) and v2 (reg-based) codegen impls,
  generated by `tools/af-mlir-tools/scan_ascir_op_lowering_matrix.py`. Rerun it after modifying a legacy impl

## Archiving Rules

- `design/` and `development/` documents use `YYYY-MM-DD-<topic>.md`. Design documents follow the repository design document template.
- Migration documents are classified by content: long-term goals and component boundaries go to `design/`, and specific wave plans and implementation results go to `development/`.
- Detailed task lists of the development phase should be converged into implementation summaries after the phase is closed. Do not keep copies of code and commands for a long time.
- Reference materials such as the op inventory are placed in `guides/` next to their generation instructions, keeping the data consistent with the generation commands.
- Automatically generated HTML, PNG, dependency directories, and temporary reports do not enter the repository.
- When moving a document, update references in the repository at the same time. Do not keep two copies with the same content and different paths.
