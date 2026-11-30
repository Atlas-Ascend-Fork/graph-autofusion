# Introduction

> 2026-10-23 test scope adjustment: the `test/e2e/npu/direct_ascir/` device-specific cases and their host self-tests described in this document have been deleted. The related commands, paths, and acceptance records are kept for historical reference only and can be recovered from commit `0706a660dee787142366e65c43c7abe409f1aa89`; the current NPU E2E retains only the Torch / Inductor route, which does not represent continued device-side acceptance coverage of direct Mean nodes.

## Purpose

Correct the global denominator semantics of MLIR Mean, support intra-core accumulation across rounds, and integrate with the existing RCore two-stage scheduling. This document targets maintainers of AFIR, the scheduling bridge, and the lowering implementation. **Implemented; f32 Mean with retained axes has passed single-stage and RCore two-stage acceptance on real devices, see the implementation and acceptance records at the end of this document. f32 intermediate-sum overflow is a known limitation, and all-axis Mean is out of scope for this change.**

**The acceptance scope of this change is limited to "Mean with retained axes".** All-axis reduction (scalar output, empty group A) has neither real scheduling corpora nor numerical evidence and is not covered by this acceptance; see "Follow-up item: minimal closed loop for all-axis Mean" at the end of this document. Therefore, the results of this change must not be used to claim that "the Mean scenario is fully supported".

## Scope

This change involves only mem-based, f32 Mean, plus the necessary AFIR semantic analysis, lowering, and tests. The existing AR/RA layout capabilities, scratch conventions, and the scheduling rules of Mean's stage-2 Sum are retained. No dtype, layout, ArgMax, or v35 regbase extensions; the ATT selection algorithm and legacy algorithms are not modified. Existing uncommitted dtype changes are kept as the baseline.

# Overall Description

## Software Overview

### Project Introduction

The mathematical semantics of Mean is S/N, where S is the sum over the full reduction domain and N is the number of logical elements. The current non-accumulating MLIR Mean normalizes by the current R actual extent after ReduceSum, and accumulating Mean is rejected. The R actual extent of the current tile is not necessarily the global N in RCore stage 1.

Two old conclusions need correcting: part of the legacy multi-round paths normalize at `codegen_kernel_loop.cpp:891`, gated by `IsReduceDoubleTile`: any tensor's vectorized_axis contains at least two TileInner axes, and there is a reduce. It is not equivalent to multi-round; the real artifacts must be checked, and it is not acceptable to only check ReduceApiCall or claim on that basis that all legacy multi-round paths are correct. The first draft of this document inferred from the branch conditions that "the scaling is missed when only R is split while A is not"; **that inference has been retracted after evidence gathering** (unreachable in real scheduling artifacts, see "Legacy 'R-only split' gap: evidence-based conclusion" at the end of this document). The actual gap left by the non-equivalent criteria is only all-axis reduction. In addition, `reduce_schedule_case_generator.cpp:165` already sets Mean's stage 2 to Sum; this only describes RCore's stage-2 rule and must not be generalized to arbitrary other staging paths. The related Reduce.cpp comments must be corrected accordingly.

### Product Environment

Reuse the existing AFIR→AscendC→device compilation flow, CANN 9.2.0, and the local Docker verification environment. The Python frontend, runtime APIs, and package format are unchanged. Real-device verification uses a build matching this source tree and the Python overlay.

## Software Functions

1. Obtain the element count of the complete logical reduction domain before scheduling.
2. Each output tile is normalized exactly once after intra-core reduction completes.
3. RCore stage-1 output divides intra-core partial sums by the global N, and stage-2 Sum merges contributions.
4. Candidates whose denominator cannot be recovered or whose completion point cannot be proven are rejected with explicit reasons.

## Design Constraints

LoopGenerate must not depend on the complete ReducePlan or AscendC capabilities; no general reduction framework is introduced. Normalization must not use padding sizes, the element count of the last tile, block counts, or the unweighted average of per-core means. The existing buffering and execution synchronization mechanisms are reused.

## Assumptions and Dependencies

- Whether the existing axis `from` chains and Original sizes can fully preserve the Mean reduction domain, especially in RCore stage 1: the first implementation step confirms this with real scheduling artifacts; handwritten fixtures must not be used to presume it.
- The current RCore graph rewriting keeps stage 1 Mean and stage 2 Sum: confirmed from source code; an actual bridge-artifact regression is still added.
- The supported scope is non-empty reductions that the existing backend can carry. Empty reductions are out of this change's scope and must retain or add an explicit capability rejection; division-by-zero code must not be generated.
- Intra-core accumulation axes must map to actual ancestor `scf.for` loops. BlockOuter binds the block index in LoopGenerate and creates no for loop; it must not be treated as an intra-core round counter.
- Before normalization completes, external consumers must not read the final Mean; the existing lifetime/scope rules need real-case confirmation.

# Requirement Analysis and Design

## Overall Introduction

Reuse the legacy numerical organization but do not copy its loop emission code:

```text
Global reduction domain → N (keep the Original logical sizes)
Each core, each output tile:
  Each round of ReduceSum → accumulate raw partial sums
  Last intra-core round: result *= 1/N
RCore stage 2: Sum(per-core contributions)
```

The preferred approach wraps Muls with the condition "all intra-core accumulation loops have reached their last round" in the Reduce lowering. It is mathematically equivalent to handling after the intra-core loop, avoids moving the destination across regions, and avoids introducing a new finalize op. The non-accumulating path scales directly. After normalization, no raw partial sum may be added to the same accumulator again.

"Scaling the partial sum each round before Add" is not adopted as the default: although equivalent over real-number algebra, it adds Muls invocations and changes rounding and underflow behavior. Nor is Mean globally pre-split into Sum+Div in the graph: that affects scheduling grouping, fusion, and lifetimes, beyond the current gap.

## Functional Requirements

### Functional Requirement 1: Global Denominator

1. Introduction: recover the complete logical reduction element count N, and use the same N across all rounds and cores.
2. Input: the complete Mean input/output description, the axis sources and sizes of the function asc_graph, and the original shape parameter bindings.
3. Processing: trace the logical reduction axes back to Original axes and compute the size product after stable deduplication. A common source split into inner/outer is counted once. The logical count must not be derived solely from vectorized R or physical strides; a broadcast dimension may logically have multiple elements while its physical stride is zero. Confirm this against real bridge expressions, and do not directly reuse the "non-zero input stride" physical-reduction criterion. Use the original parameter bindings without tile-actual substitution. The count keeps sufficient integer width, the multiplication checks for overflow, and truncation to i32 before float conversion is not allowed.
4. Output: an analyzable global reduction domain and N; missing provenance or indistinguishable mixed sources are rejected explicitly. Falling back to tile actual is not allowed. The raw logical input must be distinguished from a partial input that has already been reduced; tracing back only to axes named Original cannot prove the latter is a complete semantic domain. Confirm the meaning along producers and known staging rewrites, and a legitimate ordinary Mean (workspace tensor) must not be misrejected merely because of its workspace storage location. Reject when complete domain coverage cannot be proven. If a real path loses provenance before the bridge, enable the fallback: save a Mean-specific reduction-domain attribute (the symbolic expression of the global N and its ownership) at the boundary where semantics are still complete, have the bridge pass it through and verify the binding; if only the bridge loses it, modify only the bridge. This fallback is in scope, enabled only when the provenance check fails, and N is never guessed from the partial's shape.

### Functional Requirement 2: Cross-Round and Two-Stage Normalization

1. Introduction: complete intra-core summation first, then perform one global denominator scaling.
2. Input: the global N, the existing ReducePlan, intra-core accumulation loops, and the destination.
3. Processing: keep the first-round copy and subsequent Adds; Muls is issued when all intra-core accumulation axes have completed. The current LoopGenerate.cpp emitLoop creates an scf.for with lower=0 and step=1; the upperBound is formed before the loop is built, may depend on outer loops, and is invariant to this level's iterations. Reuse the corresponding for's SSA upperBound/step; do not re-read or recompute loop_size. Reject when a positive step or this-level invariance cannot be proven. Judge the last iteration by the remaining distance `upperBound - iv <= step`, avoiding overflow from directly computing `iv + step`. The condition involves only actual intra-core loops; checking whether the block index is the last core is not allowed. Single-round loops also scale once. Use the existing resultSpan and dtype alignment rules to cover the destination's valid slot span. In RCore stage 1 every core scales; stage 2 only sums.
4. Output: single core yields the final Mean; RCore stage 1 yields `local_sum/N`, and stage 2 yields the final Mean. No workspace or count tensor is added.

## Non-functional Requirements

### Maintainability

The reduction-domain analysis stays pure AFIR and does not depend on scratch, layouts, or the backend. SSA materialization and completion-condition emission belong to the lowering. Reuse only helpers with consistent meanings; do not stuff logical element counts into physical shapes. Correct old comments, boundary descriptions, and rejection tests.

### Testability

Numerical results and the actually selected schedule are the primary evidence. The presence or absence of a call in the source code is not a numerical acceptance criterion. The capability analysis and the lowering use the same source for the same semantics, preventing the denominator gap from being discovered only after a candidate is accepted.

### Portability

Use the existing arith/scf/AscendC APIs; do not add SoC hardcoding. Keep the f32 support scope and the existing environment dependencies.

### Reliability

Reject candidates when the global size cannot be recovered; do not guess the denominator. Reject static zero/invalid sizes; dynamic inputs follow the existing shape validity constraints, and a droppable check must be added when no constraint exists. Empty-working cores must not read uninitialized accumulators. Zero-round scheduling handling is listed as a RCore real-artifact check item.

### Cross-Feature Impact

| Scenario | Applicable | Conclusion |
|---|---|---|
| SuperKernel Python API | No | No API, wheel, or option changes |
| SuperKernel C++/AOT API | No | No ABI or AOT changes |
| Autofuse graph optimization | Yes | Verify the existing RCore staging and provenance preservation; the scheduler is not changed by default; when provenance is lost, preserve Mean semantics only at the necessary boundary |
| Autofuse Codegen/Backend | Yes | Modify the Mean denominator and accumulation epilogue, covering candidates and generated code |
| AscendC API / Runtime interaction | Yes | No additional synchronization mechanism; keep the existing PIPE_V before Mean's Muls; verify the Add/first-round DataCopy→Muls dependencies; no added ACL calls |
| Python/C++ mixed binding | No | No binding changes; E2E uses the existing APIs matching the source tree |
| Build and packaging | No | No dependency, installation path, or package content changes; tests plug in through the existing mechanisms |
| Testing and coverage | Yes | Add UT/lit/CPU/NPU Mean coverage |
| Performance and logging | Yes | A few end-of-round judgments per round, one Muls per intra-core output tile, no new default logging |
| Compatibility | Yes | Previously legal single-round Mean keeps its result; previously rejected legal candidates are opened; wrong denominators corrected |

## Performance

### Compilation Time

Each Mean performs one provenance traversal and deduplication, with complexity linear in the number of related axes/provenance edges. No whole-graph pass is added. Record compilation times on representative graphs; unmeasured overhead must not be written down as zero.

### Execution Performance

Each round adds scalar completion judgments proportional to the number of accumulation axes, and Muls executes only in the last round. The global N and its reciprocal are loop-invariant; reuse existing bindings and optimizations where available, and check whether artifacts recompute them; no general optimization pass is added for hoisting. Compare against the single-round baseline; for legacy, use as a performance comparison only the same-schedule path that is confirmed to emit normalization with correct numerics, separating changes caused by newly accepted candidates.

### Memory and Artifact Size

Reuse the two scratch buffers and the destination; no cross-core count/workspace is added. A few scalar expressions and conditional code are added.

## API Design

### New/Modified API Description

Internally add the conceptual API `analyzeMeanReductionDomain(Operation*, diagnostic)`, returning Original reduction-axis IDs and their logical sizes; pure analysis, no diagnostics emitted, no SSA created. The name and carrying types match the existing style at implementation time.

The lowering side adds a local helper that materializes the global count, reusing `materializeSymbolicExpr` and the existing parameter-binding entry. If internal binding queries must be shared, expose only minimal existing capabilities; do not duplicate a symbolic resolver.

The capability query checks reduction-domain recoverability, and the lowering checks the actual SSA dominance and loop conditions. Failure reasons separately state missing provenance, unmaterializable sizes, an unrepresentable intra-core completion point, or insufficient existing layout/resources. No external ABI changes.

### API Check Items

| Check item | Sub-item | Involved | Description |
|---|---|---|---|
| API description | Whether API review is required | Yes | AFIR internal semantic API |
| API description | Whether supplementary documentation is required | Yes | Denominator and two-stage output meanings |
| API compatibility | Whether behavior is compatible | Yes | Keep legal single-round behavior; correct wrong denominators |
| API compatibility | Whether ABI/API is compatible | No | No external changes |
| API constraints | Whether violations are reported clearly | Yes | Do not fall back to local counts |
| API testing | Whether standalone API cases are required | Yes | Provenance dedup, counting, and failure reasons |

## Software Design

### Key Data Structures

A lightweight MeanReductionDomain holds Original axes in stable order and ExprAttr sizes, alive only at compile time. Reuse ReducePlan's layout/scratch facts and ReduceAccumulationInfo's semantic facts; no runtime state is added. Intra-core loops and inter-core sharding must be clearly distinguished; simply deleting axes whose for loops cannot be found to mask errors is not allowed.

### Key Technologies/Algorithms

The cross-round criterion uses the real reduction scheduling semantics expressed by accumulationAxes and distinguishes intra-core loops from inter-core sharding; the legacy double-TileInner gate is not migrated, and the R-only-split gap must be covered.

N is the product of the logical reduction sizes; core j outputs `S_j/N`, and stage 2 yields `Σ_j S_j/N`. Unequal per-core/per-round lengths do not affect this formula. Tail-block zero padding belongs to Sum's physical padding and is not counted into N.

The final completion condition is the conjunction of the last-round conditions of all actual intra-core accumulation loops. Scaling happens after the Add/Copy of the intra-core last round, keeping the same partial-sum organization as legacy's post-loop scaling. An scf.for's upper bound is an SSA operand outside the loop; an inner upper bound may depend on an outer iv, and global invariance of the whole loop nest is not required. The initialization/completion pairing of each destination under the retained-axis loop must be confirmed, preventing a previous output's normalized result from being reused by a later output.

### Flow Design

1. Save real single-round, cross-round, and RCore stage-1/stage-2 ASCIR/AFIR artifacts, confirming the complete logical domain/partial provenance, block-axis classification, and consumer positions. First probe legacy's R-only-split shape: generate candidates with shapes such as A=8, R=131072, record actual tiles/plans and kernels, check whether dimr_recip or an equivalent scaling exists and where it executes; shapes alone cannot prove the gate fired — confirm there is exactly one TileInner axis and IsNeedMultiReduce holds. Record numerical results with an independent reference. A legacy plan missing scaling serves only as a defect contrast, not as a correctness or performance baseline.
2. Add the global domain analysis and UT, and update the non-accumulating Mean denominator. First resolve the possible misuse of local actual in stage 1.
3. Add last-round normalization reusing the accumulation path; open the Mean accumulation capability only after semantic and resource checks are complete.
4. Run fixed-schedule numerical cases, then real frontend candidate selection and RCore on-device verification, and finally update the capability documentation.

If step 1 proves provenance loss, enable the specialized semantic-attribute fallback described above and add round-trip tests; consumers that read before completion keep being rejected, with the specific lifetime boundary to adjust stated explicitly, without stacking local guesses. By default no pass is added and LoopGenerate's backend dependencies are not modified.

### Changes to Submodules

- `dialect/AFIR/Analysis/ReducePlan.{h,cpp}`: reuse axis-graph facts and add an independent Mean logical-domain analysis; the existing capability scope of other ops must not change.
- `conversion/AFIRToAscendC/Implementations/Reduce.cpp`: global denominator, last-round scaling, capability checks, and wrong-comment corrections.
- AFIR symbolic binding utilities: make only the minimal necessary reuse adjustments when the existing public entries cannot carry original-size materialization.
- `test/ut/dialect/ReducePlanTest.cpp`, reduce lit, CPU/NPU E2E: add logical-domain and numerical coverage.
- The original Mean accumulation rejected test: legal scenarios change to success verification; illegal provenance/resource conditions still test explicit rejection separately.

### Error Handling

#### System Errors

Reuse the existing compilation, runtime, and buffer release paths. No resources are added. On test failures, keep logs in the ignore directory and do not clean up existing remote verification directories.

#### API Errors

Invalid descriptions/missing provenance return an analysis failure; missing resources keep the capability diagnostic; capability insufficiency must not be attributed to broken loop scheduling. Dynamic overflow/zero-denominator checks must verify that the actual emit/device compilation supports them; leaving a non-executable assert alone is not acceptable.

## Security Check

Verified against the coding red lines: no keys, accounts, or platform hardcoding; count multiplication is overflow-safe and not truncated to i32; the denominator is non-zero; no allocation/free additions; normalization writes are limited to the existing resultSpan; synchronization and consumer execution order are preserved; provenance traversal and deduplication results are deterministic; the external ABI is unchanged.

## Compatibility Check

Python/C++ APIs, script parameters, installation directories, and runtime packages are unchanged. Legacy algorithms are not modified. Empty reduction does not claim new support. int32 Mean is an existing capability gap: both the MLIR capability side and the lowering side support only f32 Mean; legacy's Int32 Mean SUCCESS UT does not constitute numerical support evidence, and this gap is not recorded as a regression of this change. Current dtype changes such as Sum i32 and Max/Min f16 need regression and must not be confused with this Mean feature.

## Test Design

### Test Boundary

UT verifies pure analysis; lit verifies the actual lowering and rejection reasons; CPU verifies the intra-core computation of the code generated this time; NPU verifies the complete frontend/scheduling/two-stage/device results of the same version. CPU's blockDim=1 cannot substitute for multi-core acceptance. Legacy is the control group, not the only oracle.

### Test Case Design

| Test category | Key test items | Test method | Case type |
|---|---|---|---|
| Function | Counting dedup for Original, split, merged, and multi-root R | Pure analysis verifies the expected domain and N | gtest UT |
| Function | Broadcast logical dims and extent=1; actually supported shapes | Real descriptor fixtures; non-zero stride must not substitute for the logical count | UT/ST |
| Function | AR/RA, single/multi-round, unequal R tail blocks, A tail blocks and nested loops | Fixed-schedule generated code with an independent high-precision sum/N reference | lit/CPU ST |
| Function | Unequal blocks such as N=10, tile=8; non-zero mean, different per-block means, all-ones | Distinguish missing division, repeated division, summing local means, and wrong denominators | CPU/NPU ST |
| Function | RCore per-core unequal lengths, one/many rounds per core | Save two-stage IR, execute the selected plan, verify the global N | NPU E2E/RDV |
| Function | Expressions whose denominator exceeds i32 | Scalar expression tests; no oversized tensor allocation needed | UT/lit |
| Function | Near f32 upper limit, large R (such as 262144), finite expected mean but overflowing partial sums | High-precision reference; separately check in-tile summation and cross-round accumulation overflow | CPU/NPU ST |
| Exception | Missing provenance, count overflow/zero, missing scratch, unrecognizable completion point | Verify the correct rejection layer and reason | UT/lit |
| Performance | Small R/large R, timing across different round counts | Repeated measurement with same input and same schedule; record judgment/Muls counts | Benchmark |
| Compatibility | Seven reduce types, existing dtype extensions, followed by Store/Add/Mul | Existing regression and fusion E2E | UT/ST |

The numerical reference uses FP64 summation followed by division by the complete N, and evaluates the error against the f32 output. For ordinary finite values, rtol=1e-4 and atol=1e-5 initially; strongly cancelling inputs report absolute errors separately, and a wrong denominator must not be masked by a uniformly enlarged tolerance. Diagnostic inputs such as all-ones independently check obvious multiple-of errors. If a finite input and a finite reference mean still overflow the intermediate sum, that is a numerical defect of this algorithm and the tolerance must not be loosened. In that case the numerical strategy must be re-selected: dividing each round's partial sum by the global N first mitigates cross-round accumulation overflow but cannot fix a ReduceSum that already overflowed within the round; the latter requires scaling the input before summation or using a wider supported accumulator, evaluating scratch, rounding, and performance. This result is a decision gate before opening the capability, and per-round scaling must not be written up as a guaranteed-effective generic fallback. Special values are verified separately under the existing support contract; CPU special-value simulation alone does not adjudicate device results.

### Test Commands

The local incremental entry with the existing build tree:

```bash
AF_MLIR_DEV_IMAGE=autofuse-mlir-dev:arm64 \
AF_CANN_VOLUME=af-cann-910 \
AF_CANN_INSTALL_PREFIX=/usr/local/Ascend/cann-9.2.0 \
bash autofuse/mlir/scripts/enter_dev_container.sh -- bash -lc '
  cmake --build build --target af-opt ascir-translate AFIRDialectTest -j 8 &&
  build/autofuse/mlir/test/ut/dialect/AFIRDialectTest &&
  /opt/llvm/bin/llvm-lit -j 8 -v --filter=reduce build/autofuse/mlir/test/lit &&
  cmake --build build --target check-e2e-cpu -j 8
'
```

Do not re-run cmake configuration with incomplete parameters in this build/; historically that removes the test build graph while keeping a misleading help target. If a new CPU test needs a configuration update, first check the original cache and the full configuration entry, use a configuration that preserves MLIR test options, and create a separate test tree if necessary. The acceptance record states the actually discovered/executed counts and the names of added cases; an empty run does not count as success.

NPU runs in the isolated directory where this build and overlay are ready, using its consistent Python:

```bash
python3 autofuse/mlir/test/e2e/npu/reduce_op_fuzz.py --fuzz-ops mean --fuzz-per-op 12 --fuzz-seed 20261014
```

This command only supplements random coverage and cannot substitute for the fixed RCore/multi-round numerical cases; moreover, like the whole torch path, it **cannot reach
`afir.mean`** (see "Device acceptance: the frontend produces no Mean node").

The device entry that reaches `afir.mean` directly (in the same isolated directory, with `devenv.sh` ready, run shape by shape):

```bash
AF_MEAN_INPUT_PATTERN=shard \
python3 autofuse/mlir/test/e2e/npu/direct_ascir/tools/run_reduce_validation.py \
  --case autofuse/mlir/test/e2e/npu/direct_ascir/cases/reduce_mean_retained_axis \
  --soc-profile ascend910_9362 \
  --profile autofuse/mlir/test/e2e/npu/direct_ascir/profiles/ascend910_9362.json \
  --shape 8 65537 --warmup 0 --repeat 3 --output-dir <out>
# Which plan actually executed is read from the artifacts, not inferred from the shape:
python3 autofuse/mlir/test/e2e/npu/direct_ascir/tools/read_executed_tiling.py <out>/<case>-*/
```

`--warmup 0 --repeat 3` is not a matter of taste: the CLI defaults `--warmup 10 --repeat 1` always trigger
the `samples.size() > warmup_count` assertion in `report.cpp`, reporting `timing_summary`.
At implementation time, add the exact entry and real scheduling evidence of the new fixed cases to the verification record. Use npussh to connect; do not reuse old extension modules claiming to verify this code.

## Acceptance Criteria

The following items apply to **Mean with retained axes**; all-axis reduction is outside this acceptance, and its closed-loop conditions are listed separately as the follow-up item at the end of this document.

1. Single-round, intra-core multi-round, and actually multi-core two-stage Mean all match the independent reference, covering unequal-length tail blocks.
2. All rounds/cores over the same complete reduction domain use the same N; alignment padding does not enter the denominator, and split provenance is not double counted.
3. Each output tile of each core is normalized exactly once after the partial sum completes; stage 2 only merges contributions.
4. Missing provenance/unprovable completion points are rejected explicitly, with no tile-denominator fallback; other ops and dtype regressions pass.
5. NPU evidence includes the current source version, the actual two-stage artifacts, and the selected plan; random shapes or fallback success alone do not justify passing.
6. Large-magnitude cases must not pass with loosened tolerances; if the intermediate sum overflows, re-determine the numerical strategy before acceptance.
7. Old comments and capability documents are corrected, measured error and performance reported; unexecuted items are marked explicitly.

## Implementation Record (2026-10-14)

### Implemented Changes

| Location | Content |
|---|---|
| `dialect/AFIR/Analysis/ReducePlan.{h,cpp}` | Added `MeanReductionDomain` and `analyzeMeanReductionDomain`: walk the `from` chain to Original axes, deduplicate by destination axis order, and reject missing provenance/undeclared axes/missing sizes/non-positive literals |
| `conversion/AFIRToAscendC/Implementations/Reduce.cpp` | The denominator becomes the global N (`index -> i64 -> f32`, not through i32); added `buildAtLastRound`; `Muls` and the barrier enter the last-round `scf.if` together; `ReduceTraits<MeanOp>` opens accumulation; the provenance criterion reads `afir::getProvenReductionDomain` |
| `dialect/AFIR/IR/AFIRAttrs.td`, `AFIRDialect.cpp`, `AFIRAttributes.h`, `AFIR.h` | Added `#afir.reduction_domain<axes, sizes>` (verifier: non-empty, one-to-one, no duplicates) and added it to the known list of `AFIRRejectUnknownAttributes` |
| `dialect/AFIR/Analysis/ReducePlan.{h,cpp}` | Added `annotateReductionDomains` (write) and `getProvenReductionDomain` (read + binding validation) |
| `bridge/AfirBuilder/AfirBuilder.cpp` | `BuildAfirModule` calls `annotateReductionDomains` once after all templates are built |
| Same as above | After all seven ops' `kSupportsAccumulation` are true, nothing else is distinguished and the whole field is deleted |
| `tests/framework/easy_asc_graph/asc_graph_builder.cpp` | Added the explicit instantiation of `Reduce<ascir_op::Mean>` |

### Deviations From This Design

**1. The criterion for "the input is a partial": first survived via the stage number, now implemented per the design's fallback.**

Design requirement 1 requires confirming the meaning along the producer chain and requires that "a legitimate ordinary Mean (workspace tensor) must not be
misrejected merely because of its workspace storage location". **This cannot be done on the lowering side**: the capability query happens after
`AFIRMemoryAllocatePass`, when the buffer is produced by `memref.alloc`, and there is **no SSA edge** between the reduce input and `afir.load` — walking
the producer cone necessarily fails to reach the kernel input parameters. The first version did exactly that, and the measured diagnostic was
`the input provenance never reaches a kernel input`, failing for **all** Means.

The first implementation round switched to `checkMeanDomainIsFullyVisible` (reject everything with `afplan.variant`'s `stage > 0`).
It keeps the existing capability (RCore stage 2 is `Sum`), but it is a **stage restriction**, not a provenance proof — exactly the conservatism the
design named as unwanted — and has been **removed**.

It is now implemented per the design 3.4 fallback («save the Mean-specific reduction-domain attribute at the boundary where semantics are still complete; the bridge passes it through and verifies the
binding»):

| Step | Location |
|---|---|
| Proof | `afir::annotateReductionDomains`, called once by `BuildAfirModule` **after all templates are built**. The criterion walks the SSA producer cone to see whether it reaches a cross-stage GM workspace **holding reduction output** (the cross-func half is propagated by buffer id to a fixed point; if it does not converge, no attribute is issued at all) |
| Carrier | `#afir.reduction_domain<axes = [...], sizes = [...]>`, that is, the symbolic expression of the global `N` (the product of `sizes`) and its ownership (`axes`). **Absence means unproven** |
| Read + binding validation | `afir::getProvenReductionDomain`. A missing attribute fails; when **both** the attribute and the axis graph can answer and disagree, it fails (one side was rewritten and the other did not follow); the axis graph failing to answer does **not** count as an error — the attribute exists precisely for such graphs |

**The criterion is not "whether a reduction op exists among ancestors"** (review P2 item 1, changed). The two are not equivalent:

```
x[A, B, C] -> Sum(dim = C) -> y[A, B] -> Mean(dim = B)
```

Here `Sum` is another reduction **already computed** in the user graph; `Mean`'s domain is B, and taking B as the denominator is entirely correct; before this
change such a graph was **supported** (the old criterion only looked at the stage number). Judging by op category would mark it unproven, which is a capability
regression, not extra safety. After the change:

- **No guard within the same func.** That axis graph's `from` chain is intact, and what `Mean`'s reduction axes reach along it are the real Original axes of the
  frontend graph; intra-core cross-round accumulation happens **inside a single reduce op** (the destination serves as the
  accumulator) rather than between two ops, so one reduce's SSA result is the result computed on its own axes. The axis graph
  does not lie, and the analysis conclusion is correct.
- **Pollution enters only from the single cross-stage boundary.** The graph on that side is newly synthesized by the staging rewrite, and axes like `Rm` have an empty
  `from` and count partial copies — the only place the axis graph lies.
- The cross-stage side **remains conservative**: anything written into the workspace that has gone through a reduction is rejected, without distinguishing "a finished
  result" from "a partial awaiting merging". To separate the two, the criterion must come from the staging rewrite's own semantic identity (it knows which output is
  a partial), not be guessed by analysis from op categories. Today the only staging shape is RCore, whose stage 2 is `Sum`, so this tier loses no existing capability; open by semantic identity when "a stage hands a complete result to the next stage for averaging" is actually needed.

**When the fixed point does not converge, nothing is issued** (review P2 item 2, changed). The marks only grow and the keys are a finite workspace id
set, so the round count is bounded by "number of ids + 1"; a real overrun means the premise is broken, and failure is returned at that point — all Means become
"unproven" — instead of issuing attributes from a half-computed table. **This path has no test**: per the argument above it is unreachable, and
constructing it requires mutating the IR during the walk.

Why the proof must land at the moment the bridge finishes building the module: that is the **last** place where SSA provenance is visible. Earlier
(when building each op), later stages are invisible; later (after any pass), `afir.load` is invisible.

This change widens capability: a Mean with `stage > 0` is still lowered as long as its provenance can be proven
(`afir-to-ascendc-reduce-mean-later-stage-accepted.mlir`), while one lacking proof is rejected even at stage 0
(`...-unproven-domain-rejected.mlir`). Together the two pin down "the outcome is decided by provenance, not the stage number".

**One thing not done as instructed**: the attribute is written only by the bridge. Handwritten AFIR (lit, `af-opt`) must carry it itself — this is
deliberate; the proof must not be fabricated by the consuming side.

**2. (Still the case) No extra check was issued for the loop invariance of the last-round condition.** The design requires "reject when a positive step and this-level invariance cannot be proven".
The step half is done (take `scf.for`'s own `getStep()`, requiring a positive literal). The upper-bound half is **not**
checked separately: it directly reuses `loop.getUpperBound()`, an SSA value that is an operand of the loop and therefore necessarily dominates outside the loop by dominance;
this-level invariance thus holds without an extra criterion.

### Acceptance Status

| Item | Result |
|---|---|
| UT (`AFIRDialectTest`) | 155 all passed, including 8 `MeanDomain*` (pure axis-graph analysis) and 9 `ReductionDomain*` / `ProvenDomain*` (provenance classification, both-side contrast of cross-stage workspaces, binding validation) |
| lit (`build/autofuse/mlir/test/lit`) | 231 all passed; new `afir_reduction_domain_roundtrip` / `_invalid` (attribute text form and four verifier criteria); Mean's four: `reduce-mean-accumulation` (renamed from `-rejected`), `reduce-mean-allload-ar`, `reduce-mean-later-stage-accepted`, `reduce-mean-unproven-domain-rejected` |
| CPU E2E `load_mean_store` | All six tiers passed, see "Coverage matrix of `load_mean_store`" below |
| CPU E2E full target | **Failed, unrelated to this change**: the generator of `MlirE2eCpu_load_sum_store_arar` hangs at `'afir.sum' op has no supported Ascend implementation`; reproduced verbatim after `git stash` of local changes. It blocks at 75% and later cases do not execute — `check-e2e-cpu` must not be used as this change's gate |
| Device / RCore two-stage | **Satisfied (hand-built ASCIR Mean, direct verification)**: all 18 cells (6 shapes × 3 input patterns) PASS; both single-stage and RCore two-stage confirmed by artifacts, see "Device acceptance: direct verification of hand-built ASCIR Mean (2026-10-15)" below. Acceptance criteria 1 and 5 are closed by this |
| Device / torch route | **Cannot reach `afir.mean`**: the frontend splits `mean` into Sum + TrueDiv, see "Device acceptance: the frontend produces no Mean node" below. `load_mean_store_rcore.py` is kept as regression evidence of that behavior and a tripwire |
| Device validation framework extension (`shape_rule`) | Reduction cases previously could not express output shapes; rules on both sides + 6 tests + one negative control, see "Minimal framework extension for this" below |
| Full build (device, `build.sh --pkg --enable-mlir`) | **Fixed a link defect introduced by this change**: `AfirBuilder` did not link `AFIRAnalysis`, causing an undefined reference of `af-afir-gen` at link time. Building af-opt / the e2e generators in the container cannot see it; only the full build compiles that tool |
| Large magnitude / intermediate-sum overflow (acceptance criterion 6) | **Handled**: it overflows to inf, but **not introduced by this change**; decided to record as a known limitation, wording below |

### Large-Magnitude Overflow: Measured Conclusion and Attribution (Rerun 2026-10-14)

The gate of acceptance criterion 6 **fired**, but what it points to is not this change.

**Phenomenon** (CPU simulation; probes and logs in `build/mean-review/`, `build/mean-review2/`):

| Route | Input | Result | FP64 reference |
|---|---|---|---|
| Cross-round (`8 x 65536`) | All `1e35` | `inf` | `1.0e35` (finite) |
| **Single-round** (`8 x 1024`) | All `1e36` | `inf` | `1.0e36` (finite) |
| numpy `float32` `mean` | The same two groups | `inf` | Same as above |

**Attribution**: the overflow happens **inside** `ReduceSum`, unrelated to "how many rounds" or "scaling only at the last round".
The decisive evidence is the second row — the single-round path also gives `inf`, and the single-round form was the **only** supported Mean before this change,
whose summation half is verbatim identical to before the change (the change only replaced the denominator's source; for single-round `8 x 1024` the old and new denominators are both 1024).
Both legacy emission points are also `Muls(1/N)` after `ReduceSum` (`reduce_api_call_base.cpp:490`,
`codegen_kernel_loop.cpp:928`) — same formula, same result. numpy's f32 `mean` is the same.

So this is the **dynamic range of f32's "sum first, then divide" formula**, not a wrong denominator and not a defect newly added by this change.
The gate's original sentence "do not loosen the tolerance" targets **wrong denominators** being masked by tolerance; here the denominator is correct.

**Decision (2026-10-15): take option 1 and record it as a known limitation.** The options and their real costs are as follows; option 1 is chosen because it
matches legacy and numpy f32 behavior, while the other two pay real costs for a change in a formula property:

1. **Record as a known limitation**: Mean inherits `ReduceSum`'s dynamic range, consistent with legacy and numpy f32.
   The cost is that when `|x| x N` exceeds the f32 upper limit, inf is silently returned.
2. **Scale the input before summation** (`Muls(src, src, 1/N)` then `ReduceSum`): this is the only way to fix **intra-round** overflow.
   There are three costs, none light: one extra **full-size** vector op (R elements, while the existing one has only A
   elements, an R/A factor difference); it **rewrites the input tile in place**, while in a fused graph the same UB block may still feed other
   consumers, breaking the `isReuseSource = false` premise; each element is rounded once more, worsening the precision of small-magnitude inputs.
3. A wider accumulator: the high-level f32 reduction API has no such entry today.

**Moving the scaling to before each round's `Add` cannot fix this** — that only affects the magnitude of cross-round accumulation, and the second row of the table above proves
that single-round, intra-round overflow already happens.

#### Wording of This Limitation (Maintained With the Implementation)

> MLIR's f32 `Mean` computes as "ReduceSum first, then multiply `1/N`". When `|x| x N` exceeds the f32 upper limit
> (about 3.4e38), the intermediate sum overflows to `inf`, even when the true mean is within f32 range. This behavior matches legacy codegen
> and numpy's f32 `mean` and does not vary with the split (single-round/cross-round/cross-core).

Acceptance criterion 6 is thereby **judged handled**: the gate requires "re-determine the numerical strategy before acceptance"; the strategy has been determined to keep the
formula and record the limitation, not to loosen the tolerance and mask a wrong denominator (the denominator is correct, see above). Large-magnitude cases therefore do **not** enter the regression gate
— they measure f32's dynamic range, not this implementation's correctness.

### Device Acceptance: The Frontend Produces No Mean Node (2026-10-15)

**Conclusion: the lowering of `afir.mean` is unreachable on today's torch route, so acceptance criteria 1/5 cannot be closed by NPU E2E.**

Method and evidence: in the **isolated directory** `/mnt/workspace/af-mean-accept` of `DevEnvC_1AtLk` (not touching the other in-device branch's
76 dirty files and 5 stashes), build this source tree fully once, set up the independent overlay
`overlay-mean-accept`, and run the new `test/e2e/npu/load_mean_store_rcore.py` — it uses the same "small A large R" shape group as
`load_sum_store_rcore.py` (`8x131072`, `16x65536`, `20x131072`,
`40x32768`), exactly the range where RCore actually enables cross-core reduction.

All four cells PASS (`backend_route=mlir`), but **none of the four cells' `asc_graph.py` contains a Mean node**:

```
ascir.ops.{AscBackend, Broadcast, Data, Load, Output, Scalar, Store, Sum, TrueDiv}
```

`aten.mean.dim` is split by torch Inductor into "sum + divide by a constant" before the backend sees the graph, and `TrueDiv` even lands on
**another op** (`op1_loop_body` contains `ops.truediv(load, 32768.0)`, a 40-element
elementwise). So this run verifies Sum's RCore two stages plus one elementwise division, **unrelated to this change**
— taking its green as Mean's acceptance would conflate "was measured" with "ran through".

Therefore:

- `reduce_op_fuzz.py --fuzz-ops mean` and the mean cell of `reduce_fuzz_matrix.py` **likewise** do not cover
  `afir.mean` (the same frontend route). Both comments have been corrected.
- Today the only things in the repo producing ASCIR Mean nodes are **hand-built graphs**: CPU E2E's
  `AscGraphBuilder.Reduce<ascir_op::Mean>` and Python's `ascir.ops.Mean`. CPU E2E's six tiers therefore remain the **only** numerical coverage of the Mean lowering.
- To verify `afir.mean` itself on the device, torch must be bypassed: use a hand-built ASCIR Mean graph through
  `device_validation_runner` (recipe in the memory "Run the legacy/mlir comparison with device_validation_runner",
  with the four alignment constraints: soc_version, explicit ResLimit, 4-parameter `AutofuseTiling` forwarding, and flat-request
  element-wise consistency). **This route has been done**, see "Device acceptance: direct verification of hand-built ASCIR Mean
  (2026-10-15)" below; it was indeed a separate build, not "running one more script".

`load_mean_store_rcore.py` is kept: it is reproducible evidence of the conclusion above and also a **tripwire** — the day the frontend stops splitting,
it automatically starts going through `afir.mean`.

### Device Acceptance: Direct Verification of Hand-Built ASCIR Mean (2026-10-15)

**Conclusion: Mean with retained axes actually executes and numerically passes on 910B (`Ascend910_9362`) in both single-stage and RCore two-stage forms; single-round per core, multi-round per core, unequal cross-core splits, and unequal intra-round tail blocks are all confirmed by artifacts.**

The previous section's conclusion is "the torch route cannot reach `afir.mean`", so this run does not use torch: the new case
`autofuse/mlir/test/e2e/npu/direct_ascir/cases/reduce_mean_retained_axis/` hand-builds
`Data -> Load -> Mean(last axis) -> Store -> Output` and goes onto the board via `device_validation_runner`. It reuses the previous section's
isolated directory `/mnt/workspace/af-mean-accept` and the same build, not touching the in-progress repo of the other branch on the device.

#### Hard Check: No PASS Without Measurement

After codegen, `input_ascir.py` requires that **`afir.mean` really appears in the AFIR dump**; otherwise it throws
`MeanCoverageError` with exit code 3; `run_device_validation.py:458` judges a non-zero codegen exit directly as RuntimeError, so "not covered" cannot masquerade as "passed". The criterion is taken from the pass dump rather than the graph we built ourselves — the scheduler sits between them, and if it rewrites the Mean away (as the frontend does), looking only at the input graph cannot reveal it.

Negative control (required, otherwise this hard check cannot be distinguished from "always true"): replace the Mean in the graph with Sum, keep everything else, and the detector reports `uncovered: no 'afir.mean' in the AFIR dump`.

Every run writes a `mean_coverage.json`, recording op roles per `(plan, stage)` (split per `func.func`, not per whole file — whole-file judgment would let stage 2 also show `mean: true`, blurring the very conclusion to verify):

```json
"plan0/stage0": {"mean": true,  "sum": false}
"plan1/stage0": {"mean": true,  "sum": false}
"plan1/stage1": {"mean": false, "sum": true}
```

That is, RCore stage 1 is still Mean (with scaling), and stage 2 only sums with no second scaling.

#### The Actually Executed Schedule: Confirmed by Artifacts, Not Inferred From Shapes

One `device_impl.cpp` contains both plan0 (single-stage) and plan1 (RCore two-stage) kernel sets; which one runs is decided by the `graph0_tiling_key` filled at runtime by host tiling (the top-level `switch`). So the executed plan is read out with
`tools/read_executed_tiling.py`: dlopen the `kernel_module.so` of this run, call `AutofuseTiling` once exactly the way the backend does
(`ResLimit* = nullptr`, same as `backend/ascendc_backend.cpp:295`), then decode fields with the same artifact's `tiling.h`.

| Shape | `graph0_tiling_key` | Actual form | block_dim | Cross-core R slices | R tile | Rounds per core | Tail block |
|---|---|---|---|---|---|---|---|
| 40×1024 | 0 | Single-stage | 5 | — | 1024 (= R, not split) | **1 (single-round per core)** | A axis 40 = 5×8, even |
| 40×131072 | 0 | Single-stage | 40 | — | 15672 | **9 (multi-round per core)** | Last round 5696, **unequal length** |
| 40×131073 | 0 | Single-stage | 40 | — | 15672 | 9 | Last round 5697, **unequal length** |
| 8×131072 | 1 | **RCore two-stage** | 40 | 5 (8 rows × 5 slices) | 13112 | 2 | Slice length 131072/5 **uneven** |
| 8×65537 | 1 | **RCore two-stage** | 24 | 3 (8 rows × 3 slices) | 7288 | 3 | Slice length 65537/3 **uneven** + intra-round tail block |
| 20×131073 | 1 | **RCore two-stage** | 40 | 2 (20 rows × 2 slices) | 13112 | 5 | Slice length 65536.5 **uneven** |

Two things worth recording separately:

- **The key is not guessable from the shape.** When `nA = 40` (= corenum), the cost model picks single-stage; only when `nA < corenum`
  (8, 20) does it switch to RCore two-stage and really open the 512B workspace for partials. If acceptance were written as "large R always goes RCore", three cells would measure the wrong thing.
- The memory item "cross-core reduction computes wrong when `nA < corenum`" did **not reproduce** on these three cells (8×131072, 8×65537, 20×131073):
  the maximum absolute error is ≤ 9.6e-7.

#### Global Denominator

On both routes the scaling factor takes the **complete logical reduction domain**; neither per-core slice length nor per-round tile length appears in the denominator.
The `8×65537` artifact (one place each in plan0 stage0 and plan1 stage0; the whole file has only these two `Muls`):

```cpp
int64_t v160 = static_cast<int64_t>(c65537_idx);   // not 21846 (slice length), not 7288 (tile)
float v161 = static_cast<float>(v160);
float v162 = c1_f32 / v161;
if (v159) { PipeBarrier<PIPE_V>(); Muls<float, 1>(v113, v113, v162, v157); }   // last round only
```

RCore stage 1 also divides by 65537: each core sums only its own slice, but by linearity divides by the global N first and then adds, so stage 2
only needs to sum — exactly the origin of `sum: true, mean: false` at stage 2 in `mean_coverage.json` above.

#### Inputs and Reference

`gen_input.py` has three patterns (`AF_MEAN_INPUT_PATTERN`, default `shard`): `ones` (all 1, mean always 1;
a missing scale immediately becomes N), `ramp` (non-zero mean, distinct per element), and `shard` (8 segments alternating 10.0 / 1e-2 plus a per-row
offset, **different means per shard** — if cross-core reduction mixes up shards, the result skews). Magnitudes are limited to `[1e-3, 1e1]`: larger
magnitudes would only re-report the already-recorded f32 intermediate-sum overflow limitation and add no new information.

The reference is an independent FP64 `sum / N` (`reference.py`), deliberately not `np.mean`: `np.mean` itself is also "sum first,
then divide", and with f32 input its accumulation order differs from the device, so right and wrong fall on the same side. `N` is taken directly as `x.shape[-1]`, not derived from
the output shape or tile sizes — that is exactly the quantity the implementation under test might get wrong.

All 18 cells (6 shapes × 3 input patterns) PASS with `atol = rtol = 1e-4`:

| Input | Maximum absolute error |
|---|---|
| ones | 0.0 (0 in all 6 cells) |
| ramp | ≤ 3.8e-6 |
| shard | ≤ 9.6e-7 |

#### Performance: Recorded Only, No Conclusion

`runner_wall_clock` under `--warmup 0 --repeat 3` (`ones`, mean of 3 runs): 40×1024 32µs,
40×131072 33µs, 40×131073 34µs, 8×65537 44µs, 8×131072 56µs, 20×131073 65µs; host tiling
50–74µs. These numbers **must not be taken as a performance conclusion**: these kernels' magnitudes are of the same order as wall-clock overhead (per the memory "wall
clock can reverse conclusions on small kernels"), and this run only exercised the MLIR side with no legacy comparison. A performance comparison requires a separate
controlled verification (profiler or legacy/mlir under equal conditions), outside this acceptance.

#### The Four Alignment Constraints, Item by Item

| Constraint | Conclusion | Basis |
|---|---|---|
| soc_version | Consistent | The `soc_version = Ascend910_9362` of profile `ascend910_9362` matches the device |
| Explicit ResLimit | **Explicit passing not required, and the default equals the device's actual capability** | The backend calls with `RunTiling(..., nullptr)` (`ascendc_backend.cpp:295`); the generated host tiling has `g_no_limit_res = {1, 40, 0, 196608}`, from codegen-time platform settings; `AutofuseTiling` uses it when `res_limit == nullptr` and records UB as `196608 - 256 = 196352`. The probe's read-back `ub_size = 196352` and `block_dim ≤ 40` match |
| 4-parameter `AutofuseTiling` forwarding | Satisfied, no change needed | The generated signature is `AutofuseTiling(AutofuseTilingData*, uint32_t*, uint32_t*, ResLimit* = nullptr)`, and the backend function pointer `AutofuseTilingFunc` is exactly 4-parameter |
| Flat-request element-wise consistency | Satisfied | `tensor_files == inputs`, `input_count == |inputs| == |input_specs|`, `launch_abi == abi`; all 18 cells passed `ValidateFlatRequestForBackend` |

This time `profiles/ascend910_9362.json` only added `float32` to `dtypes`. `core_type: 40` /
`max_block_dimension: 40` / `ub_size: 196608` are **unchanged**: in the platform ini, `Ascend910_9362` has
`vector_core_cnt = 40` and `ub_size = 196608`, and the profile states the device's actual capability. (Earlier I recorded "40 cores blocking the actual 48 cores" against this chip in memory, which was wrong: 48 cores belong to Ascend910B1.)

#### Minimal Framework Extension for This

Reduction cases previously could **not be expressed at all**: `dynamic: true` had only one meaning, "equal to this run's shape", so Mean's
output was treated as `[A, R]`, the device side collected results as `A*R`, and the report was one vague
`precision_failed / output 0 metadata mismatch`. Hardcoding `shape` also fails — one case must run 6 shapes.

Therefore `shape_rule` was added (`same` default / `reduce_last`), **the same rule set on both sides**:
`python/shape.py::resolve_tensor_shape` builds the request, and `device_validation_runner.cpp::`
`ResolveDeclaredShape` validates the contract. Both sides must recognize the same set of spellings — miss one, and the symptom is a
`flat variant or step is not declared by case` that does not point at the real cause (this run tripped over it first). Unrecognized spellings error out directly, without silently
falling back to `same`.

Coverage: 3 cases in `test_device_validation.py` (the rule itself, unknown spelling, the output spec really carrying the computed shape),
and 3 cases in `RunShapeRuleCases` of `flat_step_contract_test.cpp` (accepting `[A,1]`, rejecting an output written as this run's shape,
rejecting unknown spellings). The negative control was done: change the `reduce_last` branch in `ResolveDeclaredShape` to
`if (false)`, rebuild the runner, and the contract test immediately reports
`reduce_last output shape must satisfy the case contract`; restore and it passes again.

#### Evidence Locations

Device side `/mnt/workspace/af-mean-accept/`: one per cell at `dv-s<rows>x<cols>-<pattern>/<case>-*/`, containing
`tiling.h` / `host_impl.cpp` / `device_impl.cpp` / `mean_coverage.json` / `afir_dump/` (per-pass
AFIR) / `input_0.bin` / `output_0.bin` / `report.json`; `neg-control/` is the hard check's negative control;
the script that produced the execution plan table above has entered the repo: `tools/read_executed_tiling.py`.

#### What This Run Does **Not** Cover

- All-axis Mean (no retained axes) remains a follow-up item, see "Follow-up item: minimal closed loop for all-axis Mean".
- f32 intermediate-sum overflow under large magnitudes remains a known limitation; `shard`'s magnitudes deliberately avoid it.
- The two provenance-analysis questions — "a complete upstream reduction result treated as a partial" and fixed-point truncation — are closed respectively by the UT contrast
  (`ReductionDomainIsProvenAfterACompletedUpstreamReduction` versus
  `ReductionDomainIsNotProvenAcrossAWorkspaceHoldingAPartial`) and the fail-closed
  `computeWorkspaceCarriesReduction`; **passing on the real device does not replace them**: both plans in this run have only one reduction layer and never reach the dividing line of those two criteria.

### The Coverage Matrix of `load_mean_store`

The "valid" column is not what the shape appears to cover but the result of the **measured negative control**: short-circuit the last-round condition to
`if (false && *atLastRound)` so `Muls` is issued every round, and see whether that tier fails. Only failing shows it discriminates the last-round logic.

| Shape | Rounds | Last round | Under negative control | What it **uniquely** covers |
|---|---|---|---|---|
| `16x32` | 1 | — | PASSED (no discrimination) | Baseline AR; the non-accumulating form emits no `scf.if` |
| `16x37` | 1 | — | PASSED (no discrimination) | The denominator must be 37, not `align(37) = 40` |
| `8x1024` | 1 | — | PASSED (no discrimination) | Large R computed in one round; contrast with the two tiers below shows the denominator's common source |
| `8x65536` | Many | Even | **FAILED** ✓ | "Divide once, only at the last round" |
| `8x65537` | Many | **1 element** | **FAILED** ✓ | When the last round is a tail block, the last-round condition still fires only once and the denominator is still 65537 |
| `ra_37x16` | 1 | — | Not tested | RA form; the denominator takes R(37), not A(16) |

The negative control of provenance **classification**: revert the consuming-side criterion to "whether a reduction op exists among ancestors",
`ReductionDomainIsProvenAfterACompletedUpstreamReduction` immediately FAILs, while the cross-workspace one
still PASSES — together showing that only the "complete upstream reduction within the same func" tier was loosened, and the cross-stage protection did not loosen with it.

Another negative control targets the **provenance proof** step: comment out `annotateReductionDomains` in `BuildAfirModule`, rebuild `16x32`, and the generator hangs at `error: 'afir.mean' op has no supported Ascend implementation`.
So the green of these six tiers is **attributable** to the bridge really writing the attribute and the attribute really surviving the whole pipeline — a link lit cannot substitute: lit's input is handwritten IR, with the attribute filled in by myself.

**CPU coverage boundary and supplementary evidence**:

- RCore per-core unequal slice lengths and multi-round per core are not proven by the CPU cases above; they were completed by this device acceptance of the direct ASCIR Mean.
- Whether legacy's "R split while A not split" tier misses scaling — **evidence gathered, conclusion in the next section**.
- Mean's denominator and normalization placement are verified by Mean's own numerical cases and cannot be substituted by Sum cases.

### Legacy's "R-Only Split" Gap: Evidence-Based Conclusion (2026-10-15)

Flow design step 1 required probing this tier first. The conclusion: **it exists in the criterion but is unreachable in real scheduling artifacts; what is truly unverified is a narrower form — all-axis reduction.**

The two legacy criteria are not equivalent, unchanged: `IsReduceDoubleTile` counts the number of `TileInner` axes in a tensor's `vectorized_axis` (`codegen_kernel_loop.cpp:557`), while multi-round depends on the loop axes' provenance. But after scanning **all** 20 real scheduling corpora in the repo (RCommon / AllLoad / RCore / ARAR / ARA / RA):

| vectorized_axis form | Samples | TileInner count | The two criteria |
|---|---|---|---|
| Both A and R split (`z0t`,`z1t`) | 14 | 2 | Multi-round true, double tile true → `Muls` outside the loop ✓ |
| A split, R whole (`z0t`,`z1`) | AllLoad 2 | 1 | Multi-round false → `Muls` inside the api call ✓ |
| Handwritten fixtures (`a`,`r` all Original) | 4 | 0 | Not scheduling artifacts |

**Not a single "R split while A unsplit"** exists, and there is a mechanistic explanation: `TilingGroup::NormGroup`
(`optimize/autoschedule/tiling_group.cpp:720`) fills defaults only when the group **is empty**, so as long as the A axis
exists, `AutoSchedule`'s triple enumeration (`autoschedule.cpp:281`) necessarily assigns it a split id; A and R
split together or not at all. AllLoad is the only template that keeps some axis Original, and by definition it keeps **R**.

So the earlier sentence "legacy emits no scaling at either place when only R is split" **has no basis and is retracted**.

**The gap that really remains**: the only case with an empty group A is **all-axis reduction**. Then `vectorized_axis` contains only R's
`TileInner` (1 axis) → `IsReduceDoubleTile` is false, while R is split → multi-round is true, and indeed neither place emits.
But this tier **cannot be confirmed from existing corpora**: no `[1, 1]` in CPU E2E's `OUTPUT_SHAPE`, every lit corpus keeps retained axes, and the whole repo has **not a single all-axis-reduction scheduling sample**.

This gap is equally unverified on the MLIR side: the six new `load_mean_store` tiers this time all carry retained axes.

### Follow-Up Item: Minimal Closed Loop for All-Axis Mean

**Decided (2026-10-15): out of scope for now, kept as a follow-up item.** The acceptance scope therefore narrows to "Mean with retained axes"
(see "Purpose" and "Acceptance Criteria"), and this change's results must not be used to claim the Mean scenario is fully supported.
The minimal actions for the closed loop, in an order that cannot be skipped:

1. **First produce an all-axis Mean that really crosses rounds**: output `[1, 1]`, with R's element count exceeding one UB tile (CPU-side
   49152 f32s is the threshold, per the reason of the `8x65536` tier). `Case.cpp`'s reduction-axis selection must change to all-axis,
   and `KernelTest.cpp`'s reference must change from per-row to a single scalar.
2. **Keep the actual schedule description**: dump the selected candidate's AFIR (`vectorized_axis`, each axis's `axis_type`/`from`),
   proving it really is "empty group A with R split" rather than rewritten by the scheduler into another form — otherwise what is measured is not this tier.
3. **Archive both generated codes**: one kernel text each from the MLIR side and the legacy side, to distinguish the two outcomes below.
4. **Contrast the independent reference with non-zero-mean input**: all-zero or symmetric inputs drive the missing scaling and the correct result toward the same number.

The attributions of the two possible outcomes are **entirely different** and must be judged separately, not merged into one sentence "all-axis Mean does not work":

| Observation | Attribution | Handling |
|---|---|---|
| Generated successfully but the result lacks one division (= the sum, or a value other than `S/N`) | Missing scaling: the criterion does not cover this form | Add an emission point/add a criterion; evaluate legacy and MLIR separately |
| Rejected at the capability or layout stage | This form never reaches the normalization code | First judge whether the rejection is appropriate; if appropriate, only make the rejection reason precise — no numerical defect |

Note that the legacy side cannot take the "run the generator and read the text" route: the e2e tiling stub serves the MLIR flow and,
without `AF_ENABLE_MLIR_CODEGEN`, hangs at `GetTilingHeaders` (`tilings(...) is invalid`), producing no kernel. Either find another legacy tiling entry or fall back to "read only the scheduling artifacts consumed by each of the two criteria".

### A Criterion That Must Be Maintained With the Case

The CPU E2E UB is 196608 bytes = 49152 f32s, so a "seemingly large R" may finish in one round,
leaving `accumulationAxes` empty and the last-round code segment simply not emitted. **Measured**: after short-circuiting the last-round condition to
`if (false && *atLastRound)` so `Muls` is issued every round —

- `8x1024` (8192 elements) and `16x37` still **PASSED**, with zero discrimination for cross-round logic;
- `8x65536` (512K elements) **FAILED** — only this one can be measured.

So in `load_mean_store` only `8x65536` covers "divide once, only at the last round". **This negative control must be redone before changing that shape**, with the criterion written in that case's CMakeLists comment. Generalizing: when using CPU E2E to verify split/multi-round/tail-block behaviors, first confirm the shape really triggers the split; do not infer from magnitudes.

### Design Document Check Results

- [x] The design template has been read and all sections are covered.
- [x] Analyzed item by item against cross_feature_check.md.
- [x] Semantics, counting, synchronization, lifetime, and compatibility boundaries checked against the coding red lines.
- [x] gtest/lit/CPU/NPU and performance verification designed; this document does not claim those tests are complete.

### Review Revision Notes

The legacy single-TileInner gap above was inferred from branch conditions in the first draft and has been evidence-checked per the first implementation step: **the retained-axis tier is unreachable and the inference is retracted**; the remaining all-axis-reduction tier still lacks real scheduling and numerical evidence and is listed separately as the follow-up item per the minimal closed loop above. On synchronization: legacy not explicitly inserting a barrier does not prove MLIR needs no barrier; the PIPE_V before Add alone cannot prove the dependency from after Add to Muls is satisfied, and the first round is a DataCopy. Keep the synchronization already present in emitMeanScale, and do not delete it by precedent in this requirement; any optimization must be verified separately against the corresponding API/synchronization contract and device artifacts.

### Run Isolation of Coverage Checks (2026-10-15)

Each codegen run creates an independent `mean-run-*` dump subdirectory and scans only this run's directory. The caller-specified
`AUTOFUSE_DFX_FLAGS.debug_dir` is kept as the parent directory, and the other DFX options are unchanged; the original environment is restored on generation completion or exception.
Historical dumps are not deleted. `mean_coverage.json` records this run's absolute `dump_dir`, and `mean_files` resolve relative to it.
The regression covers same output-dir Mean-then-Sum, the caller's custom dump directory, and environment restoration on generation exceptions.

This time the device validation framework's Python tests were rerun in the dev container: **174 passed / 9 skipped**, including the 3 new isolation regressions.
The tests use a stub codegen to write this round's dumps, actually calling the production entry and the coverage detection; the NPU was not re-executed.
This fix only involves acceptance tooling and documentation and does not change the accepted Mean kernel or the accepted capability boundary.


### 2026-10-17: Device Test Contract Isolation

The reduction `shape_rule` is consumed only by `mlir/test/e2e/npu/direct_ascir/tools/run_reduce_validation.py`.
The entry requires an explicit `--shape A R`, generates static input/output descriptions for this run's shapes, and then calls the upstream common runner;
the artifact directory keeps the static manifest, and the Python graph builder and reference module link back to the original case sources.
All eight remaining modifications in `autofuse/tests/st/device_validation` were restored to upstream.
The direct ASCIR Mean, the per-run AFIR coverage gate, FP64 references, and the 1e-4 tolerance are all kept.
This verification: Python 182 passed / 9 skipped / 3 deselected; upstream C++ flat contract
and MLIR static Mean contract both pass (including wrong shape/dtype rejections). No re-flashing to the board, and this
host regression is not taken as new NPU numerical acceptance evidence. See direct_ascir/README.md for details.


### 2026-10-17: Post-Isolation 910B Device Regression (9/9)

Using a whitelist snapshot of the current workspace sources (based on `62d8bfca`, 5177 files verified file-by-file with SHA256),
`pyautofuse` and
`af-afir-gen` were built from scratch in the isolated directory
`/mnt/workspace/agent/mean-isolation-62d8bfca-20261017` of `DevEnvC_1AtLk`, and the common `device_validation_runner` was rebuilt from the restored upstream sources.
The matching-version Python overlay and codegen dynamic library both come from that directory; no old acceptance binaries were used.
LLVM/CANN and third-party build dependencies reuse the device's existing installations; no other source directories on the device were changed.

The following 3 shapes × 3 input patterns (ones / ramp / shard) were run through MLIR's `run_reduce_validation.py` entry,
and all 9 cells actually executed and passed, with `atol=rtol=1e-4` unchanged.

| Shape | Actual plan / block_dim | ones max abs error | ramp max abs error | shard max abs error |
|---|---|---|---|---|
| 40×1024 | plan0 single-stage / 5 | 0 | 3.8146973e-6 | 4.7683716e-7 |
| 40×131073 | plan0 single-stage / 40 | 0 | 3.8146973e-6 | 9.5367432e-7 |
| 8×65537 | plan1 RCore two-stage / 24 | 0 | 4.7683716e-7 | 4.7683716e-7 |

The actual plan was read back from each cell's `AutofuseTiling` of this run's `kernel_module.so`, not guessed from shapes.
The summary script also asserts: report is execution/passed, zero mismatches, static input is `[A,R]`,
output is `[A,1]`, and the executed plan's stage0 really has Mean; RCore stage1 is Sum without Mean.
This round therefore covered static contract adaptation, the new entry, the upstream common runner, and the current sources' direct Mean execution chain.
All-axis Mean, ArgMax, and f32 intermediate-sum overflow from extreme magnitudes remain outside this round's acceptance.

The remote `acceptance-summary.json` and `acceptance-evidence.tar.gz` keep the report, actual tiling,
Mean coverage, source manifest, and binary hashes; local evidence was recovered to
`build/mean-isolation-npu-evidence/` (not committed to the repo). The user explicitly chose to keep the remote directory.

Additional checks before commit: platform-independent layering, AFIR dependency direction, and AscendC td reachability passed.
The `ascir_op_lowering_matrix.csv` snapshot check found pre-existing registry drift after rebase; the scanner,
registry inputs, and snapshot were unchanged before and after this change, and that pre-existing issue was not mixed into this isolated change.
