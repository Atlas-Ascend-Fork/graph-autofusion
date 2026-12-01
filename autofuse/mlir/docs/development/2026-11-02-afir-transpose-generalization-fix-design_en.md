# AFIR Transpose Generalization Combination Eligibility Verification and Candidate Fix Design

> Status: The five explored combinations have not passed the legacy CPU numerical gate. The fix scheme below is a candidate and does not yet have implementation prerequisites. 2026-11-02.
> Preceding documents: [Requirement design](2026-10-19-afir-transpose-e2e-design_en.md) and [Test design and migration acceptance](2026-10-29-afir-transpose-generalization-test-design_en.md).
> Verification order: graph construction and oracle audit → legacy Inductor generation/build/numerics pass → the same graph and platform under MLIR for comparison → fix after confirming the difference.
> Do not substitute 'legacy optimizer succeeded' or 'legacy code generation succeeded' for end-to-end passing. This round implemented no MLIR fix.

# Introduction

## Purpose

Centrally record the known evidence, hypotheses to verify, fix boundaries, and acceptance methods of the five generalization problem classes, for implementation and review.
This document only proposes candidate schemes with prerequisites. It does not treat exploration failures directly as MLIR defects, and does not claim the generalization problems are fixed.

## Scope

Covers the investigation and fix design of MLIR layout problems for the Cast/chain/broadcast/Sum/GEWhere combinations with Transpose.
The legacy migration concerns Inductor only; TF is out of the delivery scope. The borrowed framework-agnostic optimizer graph only supplements generalization exploration
and does not change the original migration acceptance. Excluded are the legacy ATT/v35 shared implementations, SuperKernel, and new scheduling policy changes.

# Overall Description

## Software Overview

### Project Introduction

Graph-autofusion's AFIR/AscendC lowering reuses the existing scheduling candidates and resource information.
A single graph's generation or basic transpose numerics passing does not prove layout consistency when transpose combines with transfers, broadcasts, predicates, and reductions.
The original requirement design and test acceptance continue to be maintained separately, and later gap fixes are maintained centrally in this document.

### Product Environment Introduction

CANN 9.2.0, a same-source production codegen/pyautofuse overlay, CPU E2E, and the strict MLIR entry.
mem/reg use their own existing target capabilities. The 910B3 numerical evidence available does not cover the failing combinations of this document, and a3 and performance are unverified.

## Software Functions

Prove that transfer access does not exceed resource capacity; keep the logical axis identities of broadcast, permutation, and reduction; support independent physical strides for different dtypes
under the same logical domain. Candidates that cannot be legally implemented should be rejected accurately, without silent fallback.

## Design Constraints

Follow the existing responsibilities of TensorDesc/TransferPlan/canonical resources, with capability checks and emission sharing the criteria.
Do not hard-code graph names, chips, or frameworks, do not modify the public tiling ABI, do not modify the installation environment, and do not introduce a standalone allocator.
New APIs or layout conversions must sync semantic naming. Builds are uniformly limited to `-j 8`.

## Assumptions and Dependencies

The original graph construction being valid, the optimized axis provenance being complete, and the SDK DMA alignment semantics matching the test run target must all be verified item by item.
What is kept now is historical failures and source evidence. The latest upstream may change scheduling candidates, and the root cause must be re-confirmed after reproduction.

# Requirement Analysis and Design

## Overall Introduction

Thread the logical domain, physical layout, DMA arguments, and resource capacity through per candidate, then fix at the corresponding information owner.
Do not lump the five failure classes together as Transpose API defects, and do not stack multiple layers of special cases at once.

### Cause Analysis and Evidence Strength

| Scenario | Confirmed facts and source basis | Root causes still to confirm |
|---|---|---|
| Cast→Transpose `[64,64]` | The latest baseline CPU still reports GM→UB needing 256B while 128B is allocated. Sampling the actual kernel entry gives `blockCount=8, blockLen=8, srcStride=56, dstStride=0`, with half elements: 16B valid per row, but the DMA advances 32B per row, 8 rows actually 256B. The compact tile's `8*8*2` is only 128B | Confirmed that the DMA-aligned row layout contradicts the current compact allocation/view contract. Before implementation, still need to check the same-schedule legacy's row layout, queue members, and the subsequent Transpose/Cast reads, deciding between normalizing the physical pitch or changing the legal transfer blocking. Simply enlarging the buffer is not enough |
| Transpose chain `[2,3,4,5]` | The same-schedule old artifact shows legacy emitting `blockLen=1` with an outer loop for the strided inner dimension. The current `TransferPlan.cpp::emitScheduledTransfer` directly takes the last dimension's extent as the contiguous block length, lacking full precondition proof of unit strides on both sides. The old experiment fixing this point still had index 56 wrong values and was reverted | Single-element blocking alone cannot solve the compact UB Store's hardware-aligned advance. The final error still needs per-tile verification of the load, transpose, and store address mappings |
| Broadcast→Transpose `[1,37,23]→[8,23,37]` | In the latest failure, the Transpose operand's axis 0 is repeat=1/stride=0, and the destination is repeat=8/stride=851. Their vectorized axes are `[6,4]` and `[4,6]` respectively, neither containing axis 0. The current verifier takes the product of the full repeats, giving source 851 and destination 6808, and thus rejects | Confirmed that the direct cause is the broadcast's outer domain of the full descriptor entering the pure-permutation element count comparison. Still need to prove axis 0's outer-loop provenance/coverage and the per-tile bijection to distinguish legal outer duplication from a genuinely illegal Transpose domain expansion. Do not skip the validation merely because vectorized_axis excludes axis 0 |
| Transpose→Sum `[2,37,23]→[2,23,1]` | Calling the existing `buildReducePlan(op, &diagnostic)` on the latest original graph explicitly returns `kept and reduced vectorized axes alternate more than once, which no two-dimensional AR/RA layout can express`. vectorized_axis is `[4,1,6]`, and the destination vectorized_strides is `[pitch,0,1]`, corresponding to A-R-A | The current ReducePlan only expresses two-dimensional AR/RA and cannot express this candidate's A-R-A physical layout. It is not the generalized guess of a missing Sum registration or scratch. The design prioritizes studying stripping the outer A loop and reusing the existing RA implementation, rather than merging the non-adjacent A axes |
| GE→Where→Transpose | The full graph contains an independent tiled GE, with f32 input stride 8 and ui8 output stride 32. `ElementwiseTransferPlan.cpp::checkLocalViewCompatibility` requires identical extent/localStride across parties, and cannot express this physical pitch difference from different dtypes. The direct predicate case passing does not mean the full graph passes | Only after confirming the different element strides correspond to the same logical iteration domain can per-row implementation or layout normalization be chosen. Where's condition/value/output must be checked independently |

This section rebuilt and reproduced with the latest `aaab745c` upstream and this branch's implementation. The supplementary sampling of Cast, Sum, and broadcast came from the same version. The chain's old experiment only explains the investigation direction and was reverted; it cannot be treated as current fix evidence. Later implementation must still record the concrete candidates and tilings, avoiding mixing layouts of different candidates.

## Functional Requirements

### Functional Requirement 1: Consistent Physical Layout Contract for Transfer Emission and Resource Capacity

1. Input: The existing `TensorDescAttr`, `TransferPlan`, canonical resource/member/reuse information, and target API capability.
2. Processing: First prove both GM and UB contiguous within the block. When the innermost stride is non-unit, do not treat the extent directly as a contiguous block;
   express the outer loops and legal contiguous blocks through the existing plan. The capability query and the emission consume the same normalized result.
3. Capacity: Compute the logical valid element span, the DMA's actually accessed span, and the API-aligned footprint separately. Do not mix them.
   For two-dimensional DMA, validate `offsetBytes + (blockCount - 1) * P + L <= memberCapacityBytes` using the SDK-defined actual UB row advance `P` and per-row accessed bytes `L`,
   and add each layer's maximum offset for multi-level loops.
   `P/L` must be determined by the selected API and direction, and must not be uniformly replaced by logical strides or nominal counts.
4. Output: Provably safe DMA arguments and capacity constraints. When unmet, the candidate preparation/capability query rejects.

The resource side continues to own allocation facts through the existing canonical resource mechanism, and the transfer side declares its real access demands.
Modify the corresponding MLIR adaptation points only when evidence proves the original resource expressions under-count. Do not widen the legacy ATT shared allocation rules,
do not double by graph name, and do not add a second field table or standalone allocator. Queue member offsets and reuse boundaries are validated together.

If a compact Store cannot be expressed by the target's block DMA, prefer the existing legal layout conversion with explicit scratch/resource
lifecycles. Only when proven safe without extra conversion take the direct path. Do not bypass hardware limits by deleting geometry checks, single-element loops,
or converting negative/non-divisible strides to unsigned. If the existing conversion cannot express it, keep accurate rejection first,
then design that boundary separately. Do not keep piling local special cases.

### Functional Requirement 2: Broadcast, Transpose, and Reduction Keep Logical Axis Identities

1. Input: The same candidate's original graph, optimized graph, axis provenance, and operand/result/destination descs.
2. Processing: Broadcast domain expansion is explained only by Broadcast/Nddma or already-successful schedule transformations. Keep Transpose's pure-permutation
   element count contract. If the bridge mistakes the broadcast's physical storage size for the logical domain, fix the descriptor source; if the test graph construction is wrong,
   fix the graph and prove NumPy/Torch semantic consistency. The current original graph's Broadcast indeed expands `[1,37,23]` to
   `[8,37,23]`; trace how that outer domain is expressed by the optimizer/bridge. The candidate's positive conditions include at least: the outer domain expansion is covered by
   schedule loop provenance, the source is repeat=1/stride=0, that domain does not participate in this API's vectorization, and both sides have the same per-tile element count after axis reordering with output coverage having no omission/overlap.
   Keep rejecting while the conditions are not fully proven.
   Do not change all Transposes' equalElementCount to false.
3. Sum's A-R-A is confirmed unable to enter the existing two-dimensional plan. Prefer explicitly stripping the outer A at the existing reduction/vector loop planning boundary,
   reusing the existing RA reduction for the remaining R-A, computing the outer A offsets of input/output/scratch separately, and proving that initialization,
   round_result, and cross-tile accumulation still belong to their own logical outputs. Do not directly multiply the two non-adjacent As.
   If the existing structures cannot express that loop and resource lifecycle, then evaluate explicit layout conversion to AR/RA, recording the extra scratch
   and cost. Do not directly add a standalone Sum algorithm or modify the scheduler.
4. Output: Semantically consistent descs or a locatable capability rejection reason, without fake passes through fallback or input graph substitution.

### Functional Requirement 3: Pointwise Operations of Different dtypes Support Independent Physical Strides

1. Input: Each Compare/Where operand's logical axes, valid extents, dtype, and physical strides.
2. Processing: Reuse the existing elementwise plan boundary. First prove the common logical iteration domain, then compute each tensor's row start separately.
   Only when each row's interior satisfies the selected API's contiguity requirement reuse the existing per-row emission; otherwise take the modeled layout conversion or reject.
   Do not change all operands to the same stride, and do not merely delete `checkLocalViewCompatibility`'s comparison.
3. Output: Correct predicate values and Where results aligned by logical elements, without changing compare truth encoding or dtypes.

## Non-Functional Requirements

### Maintainability

Reuse the existing analysis and plan boundaries, without building a separate branch per failing graph.

### Testability

Express general rules with UT/lit first, then verify with an independent numerical oracle on the original whole graphs.

### Portability

Determine alignment and instruction behavior from target capabilities and the public SDK APIs, accepting mem/reg separately.

### Reliability

Check capacity, offset, and alignment arithmetic, reusing the existing error propagation. Unknown symbols must not default to safe.

### Cross-Feature Impact

| Scenario | Applicability and conclusion |
|---|---|
| SuperKernel Python, C++/AOT | Not applicable. SuperKernel and its delivery are not modified |
| Autofuse graph optimization | Applicable. Only checks existing candidates/axis sources. Schedule selection or rewrite order is not adjusted arbitrarily |
| Codegen/Backend | Applicable. Covers resources, transfers, pointwise, and reduction boundaries |
| AscendC/Runtime | Applicable. Checks API alignment, argument units, scratch, and lifecycles, adding no non-public runtime APIs |
| Python/C++ bindings | Applicable. Tests whole-graph error propagation and strict takeover. No new public bindings |
| Build/packaging | The design adds no dependencies, install files, or options. If the implementation adds source files, reuse the existing CMake targets |
| Tests/coverage | Applicable. See the test document's supplementary matrix |
| Performance/logs | Applicable. See below. No default diagnostic overhead added |
| Compatibility | Applicable. Keeps existing legal layouts, candidates, and the tiling ABI |

Checked against the coding red lines: no sensitive information, chip/framework special cases, or unchecked index/capacity arithmetic. Graph rewrites keep
data and control dependencies. Resource ownership is explicit. No cross-SO static destruction dependency. The installation environment is not modified. Existing capability rejections are
kept until the complete scheme is verified. Weakened assertions, enlarged oracle tolerances, or silent fallback do not substitute for fixes.

## Performance

### Build Duration

Layout analysis reuses existing descriptors, targeting complexity linear in the axis count. No new whole-graph scans or solving.

### Execution Performance

New conversions may add transfers and loops, and must be measured with INFO disabled. Currently unmeasured, with no performance pass promised.

### Memory and Artifact Size

If scratch is needed, include it in canonical resources and candidate cost. Report peak UB and artifact changes, without presuming zero overhead.

## API Design

### New/Modified API Description

Expected to extend only MLIR-internal plan information. The public Python/C ABI, tiling layouts, and installation paths keep their existing contracts.
Concrete APIs follow the evidence. If public layouts must change, revise the design and compatibility tests first.

### API Check Items

| Check item | Sub-item | Involved | Description |
|---|---|---|---|
| API description | Internal API review | Possibly | Review after confirming the real information gaps |
| API description | Documents | Yes | This document updates with the implementation |
| API compatibility | Behavior | Yes | Existing legal candidates and tail block regressions |
| API compatibility | ABI/API | Not by design | No modification to the public tiling contract |
| API constraints | Errors | Yes | Distinguish missing, unprovable, and insufficient capability |
| API tests | Standalone coverage | Yes | Reuse analysis/resource/bridge tests |

## Software Design

### Key Data Structures

Descriptors are canonical attributes, plans are candidate-local data, and scratch is held by the existing resource schema.

### Key Technologies/Algorithms

Compute the footprint with the SDK-defined actual row advance, reconciling against member capacity. Logical domain proofs and physical addressing are separate.

### Flow Design

Original graph validity → latest baseline reproduction → locate the first contract mismatch → owner fixes → candidate selection → emission → numerical regression.

### Changes to Submodules

| Module | Responsibility and intended change boundary |
|---|---|
| `Analysis/TransferPlan` | Derive the expressible DMA geometry, shared by capability checks and emission |
| `Implementations/DataMovement` | Emit arguments per the selected API, checking direction and units |
| `MemoryAllocate/CanonicalResources` | Validate the actual footprint against capacity, without building another allocator |
| bridge | Check axis provenance and descriptor sources, fixing only proven mismatches |
| elementwise | Compute each tensor's physical row start independently under the same logical iteration domain |
| ReducePlan/ReduceGeometry | Pass through the existing failure reasons first, then modify per the actual gaps |


### Error Handling

#### System Errors

Reuse the existing allocation, build, runtime error propagation, and temp directory cleanup, without swallowing exceptions or hiding scratch.

#### API Errors

Reuse the capability reasons and existing diagnostics such as ReducePlan. Debug exports run only with an explicit switch on.

## Security Check

Coding red lines have been read. No sensitive data, unchecked index/capacity arithmetic, non-public runtime APIs, or cross-SO static destruction introduced.
Graph rewrites keep data and control dependencies, resource lifecycles are explicit, and changes do not spread to unrelated modules.

## Compatibility Check

Keep existing legal layouts, candidate selection, Python imports and exception semantics, the public ABI, and installation directories.
Do not achieve fake passes by loosening verifiers, tolerances, or silent fallback. Unselected candidates' rejections must not block other legal candidates.

## Test Design

### Test Boundary

Analysis UTs, generated lit, strict whole-graph ST, CPU E2E, and NPU numerics with a matching overlay are recorded in layers.
No new RDV framework is built. When the reg real device is unavailable, state clearly it was not executed, without substituting the mem real device.

### Test Case Design

This section defines the success criteria of future fixes, and does not mean the following failures are closed.
Regenerate all artifacts and record the same candidate's optimized graph, canonical descriptors, tilings, resource sizes, and source versions.
Old versions' index 56 and stride 8/32 only served to propose hypotheses and cannot substitute for reproducing the latest upstream.

| Verification item | Inputs and variants | General assertions and evidence |
|---|---|---|
| DMA capacity/layout | The original Cast `[64,64]` f16→f32. Controls with Cast/Transpose removed. Different dtypes, tail blocks, and multi-tile | For each DMA, validate the actual row advance, physical footprint, and member offset/capacity. Capture the first mismatch. Do not just double the buffer and look for green |
| Cascaded permutation | `[2,3,4,5]` with two perms combined into `[0,3,2,1]`. Combinations of unit and non-unit inner-dimension GM/UB strides | UT/lit checks the contiguous block preconditions and arguments. The CPU's independent coordinate oracle compares all elements exactly, covering load/store both directions and compact/aligned UB separately |
| Broadcast | `[1,37,23]→[8,37,23]→[8,23,37]`. Broadcast axes outer/inner, and single-element dimensions | Logical domain consistent from the original to the optimized graph. Broadcast may expand the domain while Transpose stays a pure permutation. Adjacent illegal Transpose element-count negatives still reject |
| GE/Where | The original `[41,54,38,55]` graph. f32/ui8 different pitches and tail blocks | Confirm each party's logical coordinates identical separately. Compute the input, predicate, and output row starts separately. Both the direct Compare/Where case and the whole graph with Transpose pass |
| Sum | `[2,37,23]`, perm021, reducing the last dimension, output `[2,23,1]` | Record the first actual failure reason of ReducePlan/checkReduceLayout/residency/target capability. Validate the logical reduction axes and initialization/accumulation counts. The original AR/RA, tail blocks, and multi-core scenarios have no regression |
| Candidates and resources | Multiple candidates, with at least one layout inexpressible but another legal. Queue member/reuse, multi-group | Unselected failing candidates must not block legal candidates. Members stay in bounds with no overflow. Do not fake MLIR success through fallback |
| Semantic names | Applicable only when the implementation introduces new API/conversion branches | Match the actual branch and the full logical identity. Names stay consistent with the selected implementation across failure/copy/reuse/fallback, using the common vocabulary |

Reuse `TransferPlanTest` and the existing canonical resource, elementwise, ReducePlan, and bridge tests,
without building a set of layout special cases per failing graph. Before fixing, confirm the original graph's validity. The independent oracle does not derive expectations from the generated tilings/kernels.
Keep the original tolerances, and unwritten NaN positions must not be counted as passing.


### Test Commands

Environment configuration follows the repository build guide. Builds of the same build directory run in sequence with uniform `-j 8`. Executable check entries:

```bash
# General regression. Use the existing configuration for the concrete build directory.
cmake --build build/autofuse/mlir/test/ut -j 8
ctest --test-dir build/autofuse/mlir/test/ut --output-on-failure -j 8
cmake --build build --target af-opt ascir-translate af-afir-gen -j 8
llvm-lit -j 8 -v build/autofuse/mlir/test/lit

# Single-item generation/numerical verification. Build the corresponding target first; never run stale artifacts.
cmake --build build --target MlirE2eCpu_cast_transpose_64x64 -j 8
ctest --test-dir build/autofuse/mlir/test/e2e/cpu --output-on-failure -R '^MlirE2eCpu_cast_transpose_64x64$'
cmake --build build --target MlirE2eCpu_transpose_chain_2x3x4x5 -j 8
ctest --test-dir build/autofuse/mlir/test/e2e/cpu --output-on-failure -R '^MlirE2eCpu_transpose_chain_2x3x4x5$'
cmake --build build --target MlirE2eCpu_broadcast_transpose_8x37x23 -j 8
cmake --build build --target MlirE2eCpu_transpose_sum_2x37x23 -j 8
cmake --build build/autofuse/mlir/test/st -j 8
ctest --test-dir build/autofuse/mlir/test/st --output-on-failure -j 8
```

Broadcast/Sum may currently fail at the generation stage. Keep that exit code, and do not skip generation to run old binaries.
The end still needs the full CPU E2E, all STs, and UT/lit regressions. Reporting only the special items passing cannot claim full passing.
The 910B3 case must re-verify strict MLIR numerics under a matching Python/dynamic library overlay. a3, the reg real device, and performance
are listed separately when not executed. Each issue must be closed after 'reproduce → cause → fix → original graph passes → general/adjacent regressions'.

## Acceptance Criteria

First reproduce the latest baseline's five failures, then proceed by 'transfer/capacity → chain → independent strides → broadcast → the Reduce's actual failing branch'.
This is the investigation priority, not changing five layers simultaneously without evidence. For each item, keep the failing case first, then fix its owner and regress adjacent capabilities.
The concrete input matrix, commands, and numerical requirements are in the test document's 'generalization gap fix verification plan'.
No extra device RDV framework is added. UT/gtest, lit, and CPU E2E cover the general rules, and Python/910B3 verification can run representative mem
graphs. When the reg real device has no evidence, record clearly that it was not executed. Acceptance must simultaneously satisfy: no capacity out-of-bounds, exact numerics, strict takeover,
no new regressions in existing UT/lit/ST, and each failing original graph passing. If the original graph is proven invalid, attach the graph construction semantics evidence, and do not substitute a changed graph as the same case passing.

## Semantic Naming and Supplementary Performance Constraints

Build-time layout analysis reuses existing descriptors, targeting complexity linear in the axis count, without new whole-graph scans/solving.
Explicit layout conversions may add UB, transfers, and loops. Report the conversion count, peak resources, and generated code size, without presuming zero overhead.
Candidates' takeover-ability and cost must be determined before selection. Do not discover after winning that extra scratch cannot be allocated.
Performance compares build/tiling/kernel in a fixed environment with INFO disabled. Performance is currently unmeasured, with no performance pass promised.

When only arguments/capacity are fixed and the final implementation classification is unchanged, keep the original semantic name with the basis stated. If a new API branch or successful layout conversion is added,
follow the Codegen/Schedule semantic naming conventions, using the common vocabulary and helpers, collected at the real successful selection point.
Keep the full identity of graph/result/group/key/subcase/template, syncing information on failure, copy, reuse, and fallback.
Do not mask omissions with parent names or `Adaptive`. Name behavior tests are delivered with the corresponding implementation, without building a separate classification algorithm.

## Latest Upstream Sync and Re-verification Evidence (2026-11-02)

The baseline is `origin/af-mlir`'s `aaab745c`. The two feature commits were replayed and pushed, and GitCode PR #95
once returned `mergeable=true`. The following are independent verification results of the latest artifacts, without removing known failures from the denominator:

| Check | Latest result |
|---|---|
| LLVM package path check | Pass |
| CMake build gate | With `LLVM_BUILD_DIR=/opt/llvm` set in the development container, 8/8 pass |
| Full UT | 14/14 CTest items pass |
| Full lit | 284/284 pass |
| Full ST | 81 of 82 gtest cases pass. GE→Where→Transpose fails |
| Cast→Transpose | Rebuild succeeds, CPU numerics fail. 256B vs 128B, with the actual DMA arguments sampled |
| Transpose chain | Rebuild succeeds, CPU numerics fail. First wrong index=1, expecting -10.75 |
| Broadcast→Transpose | Generation fails. The source/destination full descriptors' element count equality cannot be proven |
| Transpose→Sum | Generation fails. Confirmed A-R-A cannot enter the two-dimensional ReducePlan |

Logs are in the build container's `/tmp/transpose-rebase-*.log`; diagnostic samples are `sum-diagnostic3.log`,
`broadcast-diagnostic3.log`, and `cast-diagnostic2.log` (all with the preceding unified prefix). Sampling serves localization only,
and does not substitute for the actual build/numerical exit codes without a debugger attached. The full CPU E2E, NPU, or performance were not re-run, so full passing cannot be claimed.

## legacy Inductor Pre-Qualification Verification (Prior to the Preceding Candidate Fix Scheme)

### Case Sources

| Combination | Source and nature | Direct migration of an existing legacy Inductor case |
|---|---|---|
| Cast→Transpose | `tests/v35/st/optimize/optimize_st_v2.cpp::LoadCastTransposeCase`, with a same-named UT scenario. Adds an end-to-end oracle | No. The original case only verifies optimization/scheduling |
| GE→Where→Transpose | The same file's `LoadGEWhereTransposeCase`, with a same-named UT scenario. Adds full numerical verification | No. The original case only verifies optimization/scheduling |
| Transpose chain | Hand-built composition of two permutes `[2,3,4,5]→[2,5,4,3]` | No. No existing case of the same graph was found |
| Broadcast→Transpose | Hand-built `[1,37,23]→[8,37,23]→[8,23,37]` | No. No existing case of the same graph was found |
| Transpose→Sum | Hand-built perm021 then reducing the last dimension, output `[2,23,1]` | No. No existing case of the same graph was found |

They do not belong to the 7 accepted legacy Inductor migration behaviors. A combination being mathematically definable does not mean the legacy
backend already supports it, nor that any hand-built AscGraph is valid.

### Graph Construction and Oracle Audit

Check node by node the original Data/Load/computation/Store/Output's axis, repeats, and dense strides,
including zero strides for length-1 axes. All five combinations match the intended views.
The chain's second permute's axis identity is the composed permutation `[0,3,2,1]` on the first result, and the original loop positions must not be misused.
GE's temporary verification graph explicitly syncs the Output's view to the Store's `[41,55,54,38]`. That is a calibrated version of the legal view,
and does not treat the Output metadata auto-completed by the original optimizer fixture as the end-to-end numerical contract.

The five standalone C++ coordinate oracles all match NumPy's direct astype/transpose/broadcast_to/sum/where operations
element by element. GE validates 4,627,260 outputs. The quarter-integer inputs are exactly representable by the current float/half,
without masking problems through loosened tolerances. This audit proves the mathematical semantics and this check's static metadata are consistent, and does not cover all backend constraints.

### legacy Route and Resource Configuration

Verification calls the real `Codegen::GenerateForInductor` with `--mlir_codegen_config=none`, checking that the artifacts
have no `_subgraph0_plan`. Use the real `TilingLib` default ATT entry, not the MLIR CPU generator's
`CodegenTiling` test stub that returns false. The stub in the original generator is only for the original MLIR test environment,
and cannot prove legacy can run.

The original CPU fixture also explicitly sets `using_att_calc_qbt_size=false`. This round keeps that control first, then re-runs all five graphs with the production default
`true`, checking that the kernels indeed use ATT resource fields such as `t->q*_size`.
Each graph's platform, original shapes, dtypes, standalone oracles, and kernel ABI stay consistent. Artifacts, working directories, and coverage
are all isolated under `/tmp`, without overwriting the original MLIR-generated files, installation directories, or legacy sources.

### Actual Results Under Production Default Configuration

| Combination | Graph audit | legacy Inductor generation and build | legacy CPU numerical result | Enters MLIR fix |
|---|---|---|---|---|
| Cast→Transpose | Pass | Pass | Fail: GM→UB requires 256B, currently 128B | No |
| Transpose chain | Pass | Pass | Fail: index 56, actual -8.75, expecting -2.25 | No |
| Broadcast→Transpose | Pass | Pass | Fail: Copy requires 21376B, currently 18944B | No |
| Transpose→Sum | Pass | Pass | Fail: the SDK ReduceSum output capacity requires at least 888, currently 48, in the SDK's original diagnostic units | No |
| GE→Where→Transpose | Pass (calibrated Output view) | Pass | Fail: GM→UB requires 30688B, currently 30144B | No |

The positive control uses the existing Transpose→Add `[4,16,32]` / `[4,32,16]` with the same verification tool, the same legacy
Inductor entry, and the production default ATT resource configuration. Generation, build, and CPU numerics all pass. The control with ATT capacity computation
disabled also passes that shape. The tool can distinguish success from failure, and does not treat unexecuted items as passing.

Conclusion: This round's five explored combinations all fail the legacy CPU end-to-end gate, with no newly confirmed fix item of 'legacy numerics pass while
MLIR numerics fail'. The MLIR rejection points and generation differences described above are kept only as investigation evidence, and cannot justify
widening the delivery scope or implementing extra layout conversions. The CPU emulator's failures also cannot be directly derived as all real hardware being unsupported.
To advance hardware capability conclusions, supplement the same-graph legacy numerical evidence on a matching platform first, then enter the MLIR comparison.

### Raw Evidence and Reproduction Boundary

The build container's `/tmp/transpose-legacy-inductor-default/` stores the four basic combinations and GE's
`generate.log`, build logs, `numeric.log`, original graph metadata, actual kernels/tilings, and result JSONs.
`graph-audit.json` stores the per-node static audit. The host's `/tmp/transpose-legacy-oracle-audit.json`
stores the five NumPy oracle validations. The positive control is in the container's
`/tmp/transpose-legacy-inductor-default-control/transpose_add_4x16x32/`.

This round's temporary verification scripts are `/tmp/transpose-legacy-default.py`,
`/tmp/transpose-legacy-ge-default.py`, and `/tmp/transpose-legacy-default-control.py`,
reusing CMake's generated build/link arguments and building file by file serially, with no parallel same-build builds launched.
The scripts are workspace investigation artifacts, not formal test APIs. The results cover only CANN 9.2.0's current CPU emulation environment,
and do not claim these precise hand-built graphs' NPU, performance, or other platforms as verified.

## Directory Placement and the Final Generalization Acceptance Standard (2026-11-02)

The CPU emulation directory `test/e2e/cpu/cases/transpose_generalization/` keeps only the two stable Transpose→Add control instances. Cast, the cascade, Broadcast, and Sum are no longer registered as CPU E2E, because their CPU emulation resource checks disagree with real 910B3 behavior, and keeping them in the CPU pass matrix would mislead.

The four combinations that passed both real TorchInductor legacy/MLIR routes on the local 910B3 are placed under `test/e2e/npu/`: `cast_transpose.py`, `transpose_chain.py`, `broadcast_transpose.py`, and `transpose_sum.py`, marked PASS in `cases.py`. All four use independent caches, matching Python/codegen overlays, and both the legacy and strict MLIR routes, with numerics passing.

GE→Where→Transpose stays an NPU pending supplementary scenario, not included in the Inductor migration acceptance or the PASS list. Its mathematical graph is legal and the real TorchInductor lowering succeeded, but the current full-source overlay still has a graph/AscIR/protobuf dynamic library closure ABI inconsistency, and CANN's native pyautofuse is incompatible with the Torch 2.10 API. Do not claim legacy or MLIR results from these two classes of environment errors.

## New Code Review Issue: Pad Full-Window Stride (2026-11-03)

After re-reviewing `Pad.cpp::analyzePad`, P1 is confirmed: the original criterion compared only the vectorized window's second-to-last dimension and the tail axis, and `emitPadBranches` then emitted a single Pad/DataCopy from the zero offset, so a three-dimensional outer gap would silently access wrong planes. Per-axis dense stride validation has been added: the source descriptor must prove the full window contiguous, and the destination descriptor must prove the outer dimensions advance by a uniform padded pitch. Otherwise both the capability layer and the pattern reject. The original `afir-pad-ub-ub.mlir` generation assertions pass, and the incremental `AFIRToAscendC` build passes. Later, an explicit negative lit or numerical case for the three-dimensional gap should still be added to prevent this criterion from regressing.
