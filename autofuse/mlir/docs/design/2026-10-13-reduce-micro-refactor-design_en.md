# Introduction

> **Current status (2026-10-22)**: The accumulation semantic analysis and the complete ReducePlan are decoupled. This document's original implementation plan is kept for traceability.
> Later work has supported Sum i32, Max/Min f16, and f32 Mean cross-round accumulation with kept axes. See the dtype and mean-correction designs in the same directory.
> The scratch is now explicitly distinguished as `api_scratch` / `round_result` by `afir.scratch_roles`, no longer inferring roles from a fixed operand order.
> The post-loop-generation `afir-scope-reduce-scratch` analysis shares usage scopes and dominance. The physical buffer IDs, sizes, and lifecycles are not narrowed by it.
> The axis binding liveness check was folded into MemoryAllocate's end validation on 2026-10-23 and is no longer a standalone pass. It is not a Reduce-specific check. For the concrete order, see the [pipeline design](2026-08-05-afir-to-ascendc-pass-pipeline-design_en.md).

## Purpose

Decouple Reduce's loop accumulation semantics from the two-dimensional API/resource requirements, and establish verifiable local layout conditions for AR outer-dimension merging. Aimed at implementers, code reviewers, and test developers. This document provides an implementation plan executable as separate commits, and contains no code implementation.

The baseline is `088ad987` of `codex/mlir-rebase-upstream` **plus the current workspace changes**: the AR single-A gate, the shared ReduceInit repeat/stride fixes, and the corresponding tests. Record the actual HEAD and diff before implementation. Do not overwrite these changes. This is the baseline when the original plan was proposed. The original plan is not the acceptance record; see the top of this document for the current status.

## Scope

Two independent work items are included:

- A: Extract the reduction accumulation axis analysis so that LoopGenerate does not depend on the two-dimensional layout or the scratch count.
- B: Reuse `provablyContiguous` to establish the AR outer-dimension layout proof at the entry shared by the Reduce capability query and the rewrite. Check the layout invariants the current single-A path depends on, without relaxing multi-A.

Not covered: the seven ReduceTraits families, candidate selection, ATT, the scheduler, TransferDim expressions, the Mean cross-round algorithm, dtype extension, RA multi-R, AR with three or more R axes, emitter naming governance, and runtime segmentation/reordering. Do not split Reduce.cpp by file length, and do not rewrite the whole ReducePlan. The existing helper fixes stay as an independent baseline and are not mixed into the micro-refactoring commits.

# Overall Description

## Software Overview

### Project Introduction

Autofuse MLIR converts the scheduling graph into buffer-form AFIR, then generates loops, resources, synchronization, and AscendC calls. The current `buildReducePlan` simultaneously derives accumulationAxes, the two-dimensional AR/RA axis groups, and scratch roles. LoopGenerate calls the complete plan for cross-loop result redirection, so missing resources may be wrongly attributed to InvalidSchedule.

The current Reduce lowering takes the product of the physical outer dimension's actuals as the API's contiguous row count, but nominal stride contiguity does not prove valid-row contiguity under inner tail blocks. The existing AR single-A gate conservatively rejects for this.

### Product Environment Introduction

Reuse the existing LLVM/MLIR, CANN Toolkit, AscendC, and CPU/NPU test environments. No new dependencies, no new runtime calls, and no changes to the Python package or run package APIs. The verification environment must use tools matching the implemented source, and must not mix in an af-opt rebuilt by other workspaces.

## Software Functions

1. Independently query a reduction's loop accumulation axes and failure reasons.
2. Loop generation decides destination redirection only by semantics and escape paths.
3. The capability query and the rewrite use the same side-effect-free layout criteria.
4. The current AR single-A source pitch and destination compact layout get explicit checks. Multi-A keeps being rejected.
5. The supported single-A, RA multi-A, cross-round accumulation, and candidate failure handling keep their original behavior.

## Design Constraints

- Do not use in-repo skills. Follow the repository design template and red lines.
- Build parallelism uses at most `-j 8`.
- Do not merge Reduce into TransferDim: the transfer's GM/UB two-sided merging differs from reduction's UB layout conditions.
- No new IR attributes, implicit caches, global state, or passes, and no pass order changes.
- The capability query is read-only. Creating SSA, changing attributes, or emitting runtime guards for the proof is not allowed.
- This micro-refactoring does not extend dtypes or the Mean algorithm. The original baseline's f32/Mean no-cross-round restriction was lifted by a later dedicated effort, and layout capability still defers to ReducePlan's proof.
- Unprovable does not count as supported. Do not substitute identical symbolic strings for a physical layout proof.
- Dependency direction: loop generation depends only on reduction semantics, not on backend resources or two-dimensional API expressibility. This is an architectural constraint, not an acceptance criterion—it must not be 'satisfied' by caching the complete plan or moving resource checks into the semantic query.

## Assumptions and Dependencies

| Premise | Handling |
|---|---|
| The AR A group of the scheduler's natural products has only one axis | A compatibility premise to be verified by the pending scheduling matrix regression, not a correctness proof |
| The descriptor's vectorized_strides describes the UB layout | Follow the existing contract. B must read the actual descriptor and must not guess strides from axis sizes |
| `provablyContiguous` proves outerStride=innerStride×innerExtent | Verified against the source. That function itself does not prove actual=nominal |
| The actual extent is materialized by TransferPlan's symbolic substitution | Reuse the existing process. This round introduces no inner multi-A tail block proof. Later relaxation needs to verify the symbolic substitution |
| The legacy scratch comes from CalcReduceTmpSize | The bridge normalizes it into scratch_roles. The complete ReducePlan resolves by role, keeping the physical allocation strategy |
| The current uncommitted fixes will be kept | Confirm the baseline before implementation, landing as independent commits or fully preserving the diff |

# Requirement Analysis and Design

## Overall Introduction

A keeps the existing file layout and adds the minimal semantic query in ReducePlan.h/.cpp. The complete plan and LoopGenerate share it, avoiding duplicating provenance derivation.

B-proof stays in conversion's Reduce.cpp, supplementing the layout predicate's inputs and logic without adding a layout framework. B-relax (multi-A relaxation with its numerical fixtures) is deferred, to be designed separately when real workloads or frontend rule changes create the need. The predicate derives static feasibility from the op, plan, and descriptor. Both the capability and the rewrite call it first, and the materializer consumes only the validated layout.

A and B do not depend on each other and can be committed and rolled back independently. The suggested order is baseline pinning → A → B, with each step verified separately.

## Functional Requirements

### Functional Requirement 1: Standalone Reduction Accumulation Semantic Query

1. Introduction: LoopGenerate can obtain the accumulation axis set without being affected by the two-dimensional high-level API expressibility or the scratch count.
2. Input: A buffer-form Reduce op, the full axis/stride of the input/destination descriptors, the schedule, and the asc_graph used for split/merge provenance.
3. Processing: Reuse collectReducedAxes and isDerivedOnlyFromReducedAxes, collecting up to loop_axis in schedule order. Keep the rule that a mixed A/R merge is not a pure reduction axis. Check that the op belongs to the seven reduction families, the destination count, axis table consistency, and that loop_axis exists. Reject when necessary semantic information is missing. Do not read the scratch count, run AR/RA two-dimensional checks, or require vectorized_axis to have at least two axes.
4. Output: Ordered accumulationAxes. A legal non-accumulating case returns success with an empty set. Errors return failure with a concrete reason, without emitting errors itself.

### Functional Requirement 2: Division of Labor Between Loop Generation and the Complete Plan

1. Introduction: Loop generation validates only the cross-loop liveness semantics. The complete plan continues to own the structures the implementation needs.
2. Input: The semantic query result, the producer/consumer loop nodes, and the destination operand partition.
3. Processing: LoopGenerate keeps the ancestor relation, non-empty accumulation axes, every escape axis being reduced, a unique destination, and the operand redirection checks. It must not be simplified into a bool asking only isAccumulating. buildReducePlan calls the semantic query first, then runs the existing vectorized layout and scratch checks, adopting move into the plan without keeping two axis lists long-term.
4. Output: The original redirection and side-effect relations are unchanged. Insufficient scratch no longer makes LoopGenerate report InvalidSchedule, and the later complete plan/implementation selection still rejects that op. Resource errors are not silently let through.

### Functional Requirement 3: Current AR Layout Invariant Check and the Shared Feasibility Entry

1. Introduction: Make the source pitch and destination contiguous-write assumptions the current AR path depends on explicit checks. This round keeps the single-A support boundary.
2. Input: The op's operand/destination/result descriptors, plan.first/last, and graph axis information. Use build-time facts only.
3. Processing: Even single-A runs the source pitch, R-group physical layout, and destination stride checks, with degenerate axes proven by access range. Multi-A keeps being rejected explicitly. The RA path keeps its existing boundary and resultSpan behavior. This round does not relax RA multi-R or the AR multi-R cap along the way. The query and the rewrite call the same predicate, with no second copy of the conditions in the materializer.
4. Output: Support when provably safe. Reject on missing structure or unprovable conditions. The failure reason describes the input span, the inner tail block risk, or the destination stride mismatch, without changing the candidate elimination mechanism.

## Non-Functional Requirements

### Maintainability

Extract the semantic analysis once. The seven operator families continue using the original traits. The layout check is implemented locally in Reduce.cpp, reusing SymbolicBuilder's expression multiplication/equality/contiguity predicates. Keep the dependency direction of API/resource checks versus the semantic query, and do not push backend conditions back into the semantic query under the banner of 'pure AFIR types'.

### Testability

The semantic query is directly UT-able. Layout behavior is verified by positive/negative conversion lit and numerical tests. Do not use 'a function call appearing in the source' as acceptance.

### Portability

No new chip or framework name branches. Reuse the target capability APIs. Fixed-shape counterexamples are platform-independent. Device execution follows the project-supported platforms.

### Reliability

Unknown proof results reject conservatively. The query writes no IR, and failures produce no partial resources or SSA. When the complete plan passes but the pre-change state would differ, the rewrite's same-source check still holds. Keep the accumulator memory effects and loop dominance relations.

### Cross-Feature Impact

| Scenario | Applicability | Conclusion |
|---|---|---|
| SuperKernel Python APIs | Not applicable | No package, Python option, or wheel changes |
| SuperKernel C++/AOT APIs | Not applicable | No symbol, struct, or AOT changes |
| Autofuse graph optimization | Applicable | LoopGenerate changes its query dependency. Data/control edges and destination redirection are preserved |
| Autofuse Codegen/Backend | Applicable | The Reduce legality criteria change. Verify the generated code and candidate compatibility |
| AscendC API / Runtime interaction | Applicable | The existing call forms are unchanged. The current single-A path needs verification that normal inputs are not wrongly rejected |
| Python/C++ mixed bindings | Not applicable | No external binding changes. E2E verification still goes through the original entry |
| Build and packaging | Not applicable | No new libraries/dependencies/install items, reusing the existing test targets |
| Tests and coverage | Applicable | UT and lit. The existing NPU reduce matrix serves as numerical integration confirmation |
| Performance and logs | Applicable | Adds build-time symbolic proofs, with no new device arithmetic, logs, or caches |
| Compatibility | Applicable | Internal C++ query additions. Existing candidates must not be wrongly rejected by the refactoring |

## Performance

### Build Duration

A reuses the original reduction axis analysis without adding whole-graph traversals, and LoopGenerate no longer runs layout/scratch checks. B traverses the current AR axis groups with symbolic proofs, at O(k) proofs, with expression solving cost accounted separately. The capability query and the rewrite each run once, with no caching. Record durations by comparing codegen over existing representative graphs multiple times. On obvious regressions, check for duplicated graph building or duplicated proofs.

### Execution Performance

No new runtime guards, transposes, copies, or segmented loops. The supported paths' srcShape, padding, accumulation, and barriers stay unchanged, expecting zero runtime overhead, confirmed by generated code comparison rather than expectation alone.

### Memory and Artifact Size

Adds short-lived axis lists, holding no Operation ownership and no cross-pass state. No resident memory, package layout, or TilingData changes. This round does not widen the support surface or allocate extra buffers.

## API Design

### New/Modified API Description

Add internal APIs to the existing ReducePlan.h, with naming following the file's conventions at implementation time:

```cpp
struct ReduceAccumulationInfo {
  llvm::SmallVector<int64_t, 2> accumulationAxes;
  bool isAccumulating() const { return !accumulationAxes.empty(); }
};
FailureOr<ReduceAccumulationInfo>
analyzeReduceAccumulation(Operation *op, std::string *diagnostic = nullptr);
```

No new external C/Python APIs. The `buildReducePlan` signature and ReducePlan's existing fields stay, with internal calls to the new APIs, avoiding migrating all tests and lowering access patterns at once.

Reduce.cpp's local layout entry changes to take `Operation *op` and `const ReducePlan &plan` with optional diagnostic text, using one read-only implementation for both queryLowering and matchAndRewrite. Keep the existing CapabilityReason mapping, and do not introduce a common error code framework for this round.

### API Check Items

| Check item | Sub-item | Involved | Description |
|---|---|---|---|
| API description | Whether API review is needed | Yes | The semantic query's inputs, legal empty set, and failure meaning |
| API description | Whether supplementary documents are needed | Yes | Update the ReducePlan and LoopGenerate comments |
| API compatibility | Whether behavior is compatible | Yes | Legal existing graphs unchanged. Error attribution improves, with inputs violating the physical layout explicitly rejected |
| API compatibility | Whether ABI/API is compatible | No (public APIs) | No change to delivered APIs, the IR schema, or Python bindings |
| API constraints | Whether constraint violations error clearly | Yes | Distinguish missing semantics from implementation inexpressibility |
| API tests | Whether standalone API cases are needed | Yes | The same semantics with different scratch/layout must give the same accumulation analysis |

## Software Design

### Key Data Structures

Only ReduceAccumulationInfo is added, storing ordered axis IDs with no resource ownership. The existing ReducePlan continues as the complete plan, and PhysicalReduceShape keeps holding the materialized SSA. B adds no public layout types and stores no SSA in the analysis object.

### Key Technologies/Algorithms

**A: Semantic extraction.** Extract the reduced-axis judgment over the full axis/stride and the schedule/provenance traversal from buildReducePlan. The new API validates that it is a reduction op. A legal empty accumulationAxes means no cross-round. Vectorized A/R, patterns, tailLast, the scratch count, and indexes remain computed by the complete plan. LoopGenerate's escape checks use the new result per axis.

**B-proof: Check the actually used single-A path.** The capability query and the rewrite share a read-only predicate, changing no materialization formulas.

1. Read the input/destination vectorized strides, axis extents, and graph references. On missing structure, give a clear diagnostic. Keep the existing boundaries such as the AR R group having at most two axes and the RA R group a single axis.
2. For the current AR single A, also check: the source A stride must match the materialization algorithm's R footprint, and the destination A stride must match contiguous result writes. Do not bypass the checks because it is single-A.
3. The R footprint is `alignUp(R_last_nominal, alignNum) × Π R_other_nominal`, where `alignNum = kBlockBytes / elementBytes`, consistent with the current lowering and not hard-coded 8. Also check the R innermost axis's unit stride, and with two R axes that the outer R stride equals the aligned innermost extent. Checking only that the A stride equals the total footprint cannot rule out holes inside the R group. Reuse the existing expression construction/equality, use `provablyContiguous` where the adjacent-stride multiplication relation applies, and express the alignment with the existing helpers.
4. The destination's R stride is 0 and the non-degenerate A stride is 1, following the existing result/destination consistency validation. The source/destination conditions produce separate diagnostics.
5. For axes statically proven to have extent 1, the stride does not affect the address sequence, so eliminating the invalid stride constraint this way is allowed, covering the zero stride of fully-reduced degenerate As. This rule relies on the access range proof, with no special cases by op name. A dynamic extent must not be let through because one run's value was 1. The remaining actually accessed dimensions still need validation.
6. Multi-A keeps being rejected this round, with the diagnostic explicit as 'the current AR multi-A merge is unsupported / has no complete proof'. Do not falsely claim that a provable equality does not hold just to change the rejection reason into a layout failure. The axis count limit is the current implementation boundary, not a proof of non-contiguity.
7. Normal real schedule products should keep passing. If a new check rejects real input, trace the actual contradiction in the descriptor, layout generation, or the current materialization formula, instead of deleting the check or pre-claiming that whatever is caught is a backend misvalue.

**B-relax: deferred.** The trigger is real workloads producing AR multi-A, or frontend/schedule rule changes. Design the inner tail block and multi-A contiguity proofs then, and estimate the cost of building CPU reduce E2E from zero. `axisCanHaveTail`'s AxisType criteria have existing semantic grounds: Original/Merged/split-outer's tailSize is 0. Additionally verify whether symbols in the extent have been replaced by actual-size bindings. The earlier condition allowing only Original constants and rejecting Merged was a conservative restriction, not a necessary condition for having no tail block. This round deletes that relaxation algorithm.

Keep the inner tail block counterexample `[2,3,8] → [2,1,8]`: the nominal stride equality holding still does not prove valid-row contiguity. This round that input keeps being rejected by the multi-A support boundary, without claiming its fine-grained proof is implemented.

### Flow Design

| Phase | Work | Completion criteria |
|---|---|---|
| 0 | Pin the baseline including current fixes, recording HEAD/diff/tool sources | No overwriting others' changes. Baseline UT/lit results traceable |
| A1 | Add semantic independence and diagnostic attribution tests first | The original implementation reproducibly lets resource errors pollute loop analysis |
| A2 | Extract the query, switch LoopGenerate, reuse in the complete plan | Semantics decoupled from resources/two-dimensional layout. The original generation path unchanged |
| B1 | Add single-A positive cases, source pitch/R inner hole/destination stride negatives, and degenerate axis cases | The checks missing from the original implementation are reproducible |
| B2 | Implement the shared proof, wire it into query/rewrite | Both ends agree, and legal degenerate axes pass |
| B3 | Real schedule matrix regression and generated code comparison | No support surface widening, no single-A wrongful rejection, no RA regression |

The pass order is unchanged. A's semantic query needs no runtime axis_binding in LoopGenerate. B reads only the graph/descriptors in the existing implementation selection phase, requiring no loop re-materialization. Failures follow the candidate elimination mechanism. A and B form independent commits, and rolling back either does not require rolling back the baseline helper fixes.

### Changes to Submodules

| File/module | Required changes |
|---|---|
| dialect/AFIR/Analysis/ReducePlan.h/.cpp | Add the semantic return surface, reused by the complete plan. Update the misleading 'completely backend-independent' comment |
| dialect/AFIR/Transforms/LoopGenerate.cpp | Switch to the semantic query, keeping all escape axis checks and destination redirection |
| conversion/AFIRToAscendC/Implementations/Reduce.cpp | Share the read-only layout proof. Reuse SymbolicBuilder without splitting traits/materialization/emission orchestration |
| test/ut/dialect/ReducePlanTest.cpp | Add semantic independence, illegal semantics, and complete-plan rejection contrasts |
| test/lit/demo, test/lit/conversion | Add error phase, contiguous/non-contiguous/inner tail block/destination layout cases. Keep the existing multi-A rejection tests |
| The existing NPU reduce matrix | Verify the current supported paths' numerics and candidate compatibility. This round does not build a new CPU reduce E2E family |
| docs/design this document and related source comments | Record the real supported subset and test results, without copying historical debugging narratives |

No changes are needed to TransferPlan, SymbolicBuilder, the scheduler, or ATT's APIs. If implementation proves these scopes must grow, state the concrete necessity separately first, and do not pile on general frameworks while implementing.

### Error Handling

#### System Errors

Reuse MLIR's analysis failure and pass failure mechanisms. No new file/device resources and no new exception branch cleanup duties. Test artifacts go into an independent build or temporary directory.

#### API Errors

Semantic errors are reported by LoopGenerate with the concrete InvalidSchedule reason. Resource and two-dimensional implementation limits are rejected at the complete plan/capability stage. A does not guarantee every resource error gains a new dedicated enum, only that it is no longer misreported by the loop semantic query. B gives separate diagnostic texts for unprovable proofs and missing input annotations, reusing the existing capability classification and candidate fallback.

## Security Check

The coding red lines have been checked item by item. No new sensitive configurations, chip/framework branches, runtime private APIs, static cross-SO destruction, or Python reference handling, and no public ABI changes. Check axis/stride arrays and ID mappings before indexing. Validate positive values and representable ranges for constant extents, use the existing expression tools for symbolic computation, and keep the runtime multiplication overflow checks. Traverse in schedule/descriptor order and never generate IR depending on hash iteration order. Keep memory effects, synchronization, and dominance relations, adding no lifecycle assumptions. The shared helper's coding scope fix stays independent.

## Compatibility Check

IR text formats, script options, environment variables, installation directories, TilingData, the kernel ABI, and the Python package are unchanged. A improves the failure phase and diagnostic texts, with diagnostic tests updated together. B does not relax multi-A and only checks the implicit contract of the existing single-A path. The existing real schedule matrix's candidate set and generated calls should stay. Any reduction must be located, and 'one candidate still succeeds at the end' must not mask the fallback.

## Test Design

### Test Boundary

UT validates the pure analysis. lit validates the pass and capability conclusions from the legal buffer/materialized IR boundary. Numerical validation uses the existing NPU reduce matrix. No reduce cases were found under the current CPU cases, and building CPU reduce E2E is new test infrastructure that cannot be estimated as appending one cell. Evaluate it along with B-relax. Hand-written AFIR must be self-consistent and pass the verifier, with clear nominal and actual sources. Do not equate the host Duplicate address model with device execution. NPU/RDV serves real schedule integration confirmation and cannot explicitly record gaps at runtime.

### Test Case Design

| Test category | Key test items | Test method | Case type |
|---|---|---|---|
| Function A | Direct R, pure R merge, mixed A/R merge, non-accumulating | New vs old semantic result comparison, with stable axis order | gtest UT |
| Function A | Same descriptor/schedule with scratch of 0/1/2 | The new query results identical. The complete plan rejects insufficient resources by the original rules | gtest UT |
| Function A | Legal semantics but A/R alternating repeatedly | The semantic query succeeds, and the complete two-dimensional plan rejects | gtest UT |
| Exception A | Non-reduce, missing descriptors, unknown loop_axis, escaping across non-R axes | Correct error sources. No widened escapable range | UT/lit ST |
| Exception A | Cross-loop reduce scratch missing | loop-generate does not fail on scratch, and the full pipeline still rejects | lit ST |
| Function B | Single-A normal layout, dynamic extent/alignment expressions | Capability and lowering pass consistently, with generated arguments unchanged | lit ST |
| Exception B | Single-A wrong source pitch, R inner holes, destination striding | Rejected separately, with diagnostics pointing at the actual inconsistent condition | lit ST |
| Boundary B | Full reduction extent=1 and zero strides. Dynamic extents not provable as 1 | Legal degenerates pass, and the unknown does not pose as degenerate | UT/lit ST |
| Compatibility B | Multi-A inner tail block counterexample | Still rejected by the current support boundary, without relaxation | lit ST |
| Compatibility | Single A, fully-reduced degenerate axes, RA multi-A resultSpan | Original results and call arguments preserved | UT/lit/NPU |
| Cross-feature | RCommon/RCore/AllLoad, and elementwise around reduce | Candidates/tiling/synchronization and numerics unchanged | NPU ST or RDV |
| Performance | Representative graph codegen and generated kernels | No new runtime branches/copies, with build durations recorded | Manual verification |

No new pytest is required: this round changes no Python behavior, and integration reuses the existing Python NPU runner. Do not add tests mirroring the implementation line by line. Judge by input semantic invariance, layout counterexamples, and output numerics.

### Test Commands

Standard environment full-chain UT/ST entry (build parallelism limited):

```bash
AF_MLIR_DEV_IMAGE=autofuse-mlir-dev:arm64 \
AF_CANN_VOLUME=af-cann-910 \
AF_CANN_INSTALL_PREFIX=/usr/local/Ascend/cann-9.2.0 \
bash autofuse/mlir/scripts/enter_dev_container.sh -- \
  bash scripts/test/run_autofuse_test.sh -u -s -m mlir -j 8
```

In a configured development container with consistent source/build, targeted iteration:

```bash
cmake --build build --target AFIRDialectTest af-opt ascir-translate -j 8
build/autofuse/mlir/test/ut/dialect/AFIRDialectTest --gtest_filter='ReducePlanTest.*'
/opt/llvm/bin/llvm-lit -j 8 -v --filter='reduce' build/autofuse/mlir/test/lit
```

The preceding container arguments are this machine's configuration, not universal defaults. Do not rerun cmake directly in an existing build/. With missing test configuration it would remove the MLIR test tree, and old subdirectories and make help may still leave targets behind. Check the actual dependencies and test discovery in build/Makefile and CMakeFiles/Makefile2 before executing, and verify the case counts and logs afterwards. Zero cases do not count as passing. When reconfiguring is needed, use an independent build directory with tests explicitly enabled. Even if check-e2e-cpu exists, it does not prove reduce was exercised. This round does not treat that target as reduce numerical coverage. NPU continues with the existing reduce_template_matrix.py/reduce_fuzz_matrix.py and the runner, executed in a matching-version environment, recording the selected templates and shapes.

## Acceptance Criteria

1. The same reduction semantics give a consistent accumulation axis analysis when scratch is 0/1/2 or the two-dimensional layout is inexpressible. Illegal semantics still fail.
2. Every escape axis check, the unique destination, and the side-effect relations still hold.
3. Insufficient resources are rejected at later stages, no longer wrongly attributed to loop scheduling semantics. The full pipeline does not accept scratch-missing ops because of it.
4. For the same input, the capability query and the rewrite give consistent feasibility conclusions. The query modifies no IR and adds no runtime guards.
5. The current single-A's legal source pitch and destination layout pass. Source pitch, R inner stride, or destination stride mismatches are rejected separately. Legal degenerate axes pass.
6. The multi-A support surface is not relaxed, and the inner tail block counterexample keeps being rejected. Neither a function call appearing nor a gate being deleted counts as correctness acceptance.
7. Single A, RA multi-A, full reduction, and the real template matrix do not regress. The existing generation path adds no device arithmetic/copies/barriers.
8. A and B-proof are independent commits, with helper fixes and unrelated content not mixed in. Record tool versions, the actual executed non-zero case counts, and the test gaps. When NPU cannot run, state clearly that numerical verification is incomplete.

### Design Document Check Results

- [x] Cross-feature impact: All ten scenario classes covered item by item, clarifying the LoopGenerate, codegen, and AscendC verification scopes.
- [x] Coding red lines: Checked resources, ABI/API, graph-rewrite determinism, indexes/overflow, and runtime lifecycles, adding no violations.
- [x] Test design: Defined the gtest UT, lit ST, and NPU/RDV integration strategies, and clarified the CPU reduce E2E infrastructure gap. Source call checks are not acceptance.
- [x] Performance evaluation: Only build-time static proofs are added, requiring verification that the existing generation path has no new runtime overhead.
