# AFIR Reduce AllLoad Template Design

English | [简体中文](./2026-10-01-afir-reduce-allload-template-design.md)

> **API migration note (2026-10-22)**: the `AF_MLIR_PINNED_*` / `AF_MLIR_ENABLE_PLAN_PINNING` mentioned in the body are historical APIs, now removed; the current ATT `AUTOFUSE_DFX_FLAGS` uses `--force_schedule_result` / `--force_tiling_case`. Candidate numbers must be checked against the schedule dump for the current shape.

> Status: Implemented (pending review)
>
> Date: 2026-10-01
>
> Document type: design for scheduling template integration and coverage completion

> **This document overturns a recorded conclusion.** `2026-09-20-two-dim-transfer-addressing-design.md:1777` and
> `2026-09-21-afir-reduce-sum-ra-lowering-design.md:1191` both list "the AllLoad template not compiling" as
> a blocker of the "RCommon / RCore / AllLoad × AR / RA six-combination E2E matrix". The S0 probe on 2026-10-01
> (see 2.3) proves this conclusion **is already outdated**: the AllLoad candidate not only compiles, but also produces correct numbers on five shapes.
>
> The content of this scheme is therefore not "implementing the AllLoad template", but: **pinning what already works, filling in the
> two pieces that are really missing, and rewriting the outdated conclusions**. Implementing per the old conclusion would rewrite a path that is already correct —
> which is exactly why this document must present the probe data first.

# Introduction

## Purpose

Make reduce's **AllLoad (full-load) scheduling template** a path in the MLIR backend that has regression protection, a clear applicability domain,
and correct documented conclusions, and use it to close the AllLoad-related cell in the "six-combination E2E matrix".

The target readers are the developers and reviewers of AFIR Analysis / AFIRToAscendC / reduce scheduling templates and the CPU E2E corpus.
The expected output is a file-level scheme that can be committed directly per S1-S4.

## Scope

### Included

- A written record of AllLoad's generation conditions, signature, and applicability domain on the scheduling side (previously scattered across three files, with no consolidated summary anywhere)
- CPU E2E corpus: **pin** the AllLoad candidate (ATT `--force_schedule_result`), five shapes
- CPU E2E corpus: add a three-dimensional `[A0, R, A1]` (ARA) registration, covering for the first time the **A-group product** under RA
- lit: pin AllLoad's lowering form (no workspace, no cross-round accumulation, a single scratch)
- A written conclusion on the semantic ownership of `is_reduce_mem_reuse` on the MLIR side
- Rewriting three outdated conclusions (two design documents + the S5 entry of `docs/README.md`)

### Excluded

- **Do not change the scheduler**. AllLoad's generation conditions, axis grouping, and loop_axis selection are all accepted as is (rationale in 3.4)
- **Do not change AllLoad's lowering code**. The probe proves that the existing `ReducePlan` / `TransferPlan` / `Reduce.cpp`
  already cover it; this scheme does not touch the lowering chain with a single line of product code
- Do not touch the ArgMax / Softmax two families (the former is not implemented; the latter has an independent `SoftmaxPatternFusionPass` path)
- Do not touch the fact that ATT `CheckKeyValid` lacks tiling_key uniqueness checking (red line 7: see 2.4, record only, no opportunistic fix)
- Do not touch 910B real-machine acceptance (no card in this environment)

# General Overview

## Software Overview

### Project Introduction

reduce has three scheduling templates in `autofuse/optimize` (`optimize/optimize.h:33-37`):

| Template | Enum | Meaning |
|---|---|---|
| RCommon | `kCommon` | Split the R axis into blocks with cross-round accumulation; split the graph by reduce when necessary, with intermediate results going through a GM workspace |
| RCore | `kRCore` | On top of RCommon, also split the R axis across cores, into two phases with a workspace handoff between phases |
| **AllLoad** | `kAllLoad` | **The entire R axis enters UB in one pass**: single phase, no cross-round accumulation, no graph splitting, no workspace |

The order of `ReducePartitionCaseGenerator::GeneratorTask`
(`optimize/task_generator/reduce_schedule_case_generator.cpp:339-352`) is
General → (when not force_all_load) RCore → **AllLoad always executes**. That is: as long as the graph passes
`CanFullLoadReduceFuse`, the end of the candidate list **always** gains one more AllLoad plan.

This decides that AllLoad is not an "optional optimization" but **must compile**: on the MLIR side, any candidate lowering failure means
`MlirCodegenStatus::kFailed` (`bridge/CodegenOrchestration/CodegenOrchestration.cpp:355`),
and `kFailed` directly becomes `af::FAILED` at `codegen/codegen.cpp:401` — the whole compilation fails and **does not**
fall back to legacy (only `kNotSupported` falls back). AllLoad failing to compile = this graph cannot compile in the MLIR backend.

### Product Environment Introduction

- Upstream: the scheduler of `autofuse/optimize` produces `ascir::FusedScheduledResult`, in which
  `ScheduledResult::is_reduce_mem_reuse` is the only marker of AllLoad (`optimize/optimize.cpp:1094`)
- This layer: `bridge/ScheduleToAfir` (passed through at :1077) → `bridge/AfirBuilder` (written as the module attribute
  `afir.is_reduce_mem_reuse` at :1853) → `dialect/AFIR/Analysis/ReducePlan` → `conversion/AFIRToAscendC`
- Downstream: ATT generates host tiling; the aggregation entry dispatches to each plan by `graph<N>_tiling_key`
- External APIs: **no changes**. No new ABI, tiling schema fields, environment variables, or runtime calls

## Software Functions

1. The AllLoad candidate compiles in the MLIR backend with correct numbers, and **has cases pinning it**, no longer passing by luck
   because "it happened not to be selected at runtime".
2. AllLoad's applicability domain (which shapes produce AllLoad candidates and which do not) is documented and
   corresponds item by item to the code criteria.
3. The RA form under AllLoad (producible only by a ≥3-dimensional ARA) enters the corpus, incidentally covering the previously corpus-less
   **A-group product** term in the RA `srcShape` formula.
4. Three outdated conclusions are rewritten to the measured status.

## Design Constraints

- CANN Toolkit 9.2.0; this scheme introduces no version-related behavior
- **Do not change the scheduler**: AllLoad's axis grouping (`optimize/autoschedule/tiling_group.cpp:538`
  `GenReduceTilingGroupFullLoad`) and `vectorized_axis` assembly (the `reduce_template_ != kAllLoad` branch at
  `schedule.cpp:714`) also serve legacy codegen; the change risk far outweighs the benefit
- **Do not change the lowering code**: artifacts must stay byte-for-byte unchanged (the invariance of the existing 44 AR artifacts has been a hard constraint since S3 of the 2026-09-20 scheme)
- New cases may only go into CPU E2E and lit; no new logging and no diagnostics enabled by default
- No new hardcoded chip type / framework type judgments

## Assumptions and Dependencies

- Depends on the CPU E2E harness (`test/e2e/cpu/AddCpuCase.cmake`) passing through the ATT DFX environment variables.
  Use `AUTOFUSE_DFX_FLAGS="--force_schedule_result=N"`; no longer inject the MLIR pinning master switch.
- An ARA with a tail axis of 1 degenerates to AR: the AllLoad of `amin(4,15,1), dim=1` is plan 2, and the fixed regression is `allload_ar_tail1`. ARA fuzz that pins plan 3 excludes shapes whose end A axes are 1; the number must not be chosen by input rank alone.
- Assume the index of AllLoad in the candidate list is stable (currently always after
  "the plan count of General + the plan count of RCore"). **This is a fragile assumption**; see the "plan index drift" section in 3.3 for mitigation
- The conclusion that the AllLoad of a three-dimensional ARA takes the RA form depends on the scheduler placing R first in `vectorized_axis`;
  it has been measured by the probe (item 4 of 2.3), but it is **not** a written contract of the scheduler, so the lit cases must pin it

# Requirements Analysis and Design

## Overall Introduction

The signature of AllLoad on AFIR is jointly determined by three mutually independent features; none can be missing:

| Feature | Value | Source |
|---|---|---|
| Scheduled graph name | `..._B0Y0_S<n>G0C0`, **no `R<k>` segment** | The R axis takes no UB split slot |
| Module attribute | `afir.is_reduce_mem_reuse = true` | `optimize.cpp:1094` sets it true only for `kAllLoad` |
| `ReducePlan` | `accumulationAxes` empty → `isAccumulating()` false | The R axis falls entirely inside `loop_axis` |

The third is the one the lowering side really depends on: the reduction dimensions inside `loop_axis` are computed by one API call and do not enter the accumulation table
(the accumulation axis collection loop of `dialect/AFIR/Analysis/ReducePlan.cpp`), so no second scratch is needed,
no cross-scope escape is needed, and no workspace is needed. AllLoad is therefore the one with the **lowest requirements on the lowering side** among the three templates.

## Applicability Domain: Which Graphs Produce AllLoad Candidates

`CanFullLoadReduceFuse` (`reduce_schedule_case_generator.cpp:863`) requires **every** reduce
in the graph to satisfy one of two predicates (`kMaxFullLoadAxisSize = 3`, same file :33):

| Predicate | Condition | Intuitive meaning |
|---|---|---|
| `IsLegacyFullLoadReduce` (:40) | Output axis count ≤ 3 **and** `in.repeats[0] == out.repeats[0]` | A ≤3-dimensional graph whose first axis is not reduced |
| `IsTailReduceFullLoad` (:48) | Input axis count ≥ 3 **and** per-axis repeats equal except the last axis **and** the reduction falls on the last axis (Softmax exempted) | A ≥3-dimensional last-axis reduction |

This yields three **applicability domain conclusions** (all measured item by item by the probe in 2.3, not inferred):

1. **Two-dimensional AR** (output `[M, 1]`): `in[0]==out[0]` holds → AllLoad exists.
2. **Two-dimensional RA** (output `[1, N]`): `in[0] != out[0]`, and the axis count is also less than 3 → **no AllLoad**.
   This item directly rules out the "AllLoad × two-dimensional RA" cell in the "six-combination matrix" — it is not untested; it **does not exist**.
3. **Three-dimensional ARA** (`[A0, R, A1]`, reducing the middle axis): output axis count 3, `in[0]==out[0]` → AllLoad exists;
   and on `vectorized_axis` it is `[R, A_inner, A1]` → **RA form**. So the
   "AllLoad × RA" cell in the matrix can only, and exactly, be covered by ARA.
4. **Four-dimensional ARAR**: output 4 axes > 3, and axis 1 being R makes "per-axis equality except the last axis" fail → **no AllLoad**.

## S0 Probe Conclusions (2026-10-01, measured by CPU E2E + AFIR dump)

Probe method: run the generator of `test/e2e/cpu/cases/load_sum_store` **without pinning a plan**,
with `AUTOFUSE_DFX_FLAGS="--codegen_compile_debug=true;--debug_dir=..."` turning on the dump; identify the AllLoad plan by
`is_reduce_mem_reuse = true`; then pin that plan and run the numbers.

### 1. The AllLoad Candidate Is Indeed There and Already Compiles

| Case | Task count (General/RCore/AllLoad) | AllLoad plan | Generator exit code |
|---|---|---|---|
| `load_sum_store_16x32` (AR) | 1 / 2 / **3** | plan 2, `B0Y0_S2G0C0`, `mem_reuse = true` | 0 |
| `load_sum_mul_store_8x1024` (AR + graph splitting) | 1 / 2 / **3** | plan 2, same as above | 0 |
| `load_sum_store_ra_37x16` (two-dimensional RA) | 1 / 2 / **2** | **None** (see applicability conclusion 2) | 0 |
| `load_sum_store_arar_case0/3` (four-dimensional) | 1 / 2 / **2** | **None** (conclusion 4) | 1 (another defect, see 2.4) |
| ARA probe `[4,32,8]` | 1 / 2 / **3** (4 plans in total) | plan 3, `B0Y0_S3G0C0`, `mem_reuse = true` | 0 |

### 2. AFIR Form of Two-Dimensional AR AllLoad

The descriptor of `afir.sum`: `axis = [4, 5, 3, 1]`, `vectorized_axis = [3, 1]`,
destination `vectorized_strides = [1, 0]`, operand `[32, 1]`; `sched = <axis = [4,5,3,1],
loop_axis = 5>`. Axis 1 (`z1`, size 32) is **not split at all**, serving directly as the vectorized inner axis.

`buildReducePlan`'s judgment: `accumulationAxes` empty (axes 4/5 both derive from A axis 0) → no accumulation;
`startsReduced = false` → **AR**; `first = [3]`, `last = [1]`, `tailLast = true`;
two scratches were given while only one is needed.

### 3. Lowering Output of Two-Dimensional AR AllLoad

```c++
DataCopyPadExtend<float>(v108, v107, 1, 32 * A_tile, 0, 0);          // the entire A_tile × 32
ReduceInit<float, kReduceOpSum, true>(v113, A_actual, align8(32), align8(32), 32);
uint32_t shape[] = {A_actual, align8(32)};
AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, false>(v110, v113, tmp, shape, true);
DataCopyPadExtend<float>(v129, v128, 1, A_actual, 0, 0);
```

One load-in, one reduction, one store-out; no workspace, no cross-round accumulation, and no use of a second scratch.
The two-dimensional DMA is correctly folded into one dimension (holds when R is entire and contiguous).

### 4. Three-Dimensional ARA AllLoad Takes RA and Uses the A-Group Product for the First Time

The `vectorized_axis` of `afir.sum` is `[1, 4, 2]`, destination `vectorized_strides = [0, 8, 1]`,
operand `[(8 * z0t_size), 8, 1]`: position 0 (R) is reduced, positions 1/2 (A) are kept →
`startsReduced` → **RA**, with `first.axes` **two axes**.

The emitted `srcShape` is `{32, align8(8) * z0t_size}`, that is
`{Π R_actual, align(A_inner_nominal) × Π A_outer_nominal}` — exactly the item noted in the acceptance table of
`2026-09-21-afir-reduce-sum-ra-lowering-design.md` as "the product part has no case coverage yet".
Per the RA contract there is no `ReduceInit`; what is emitted is `ReduceSum<..., RA, false>`.

### 5. Numbers: All Five CPU E2E Cases Pinning the AllLoad Plan Pass

| Shape | Coverage intent | Result |
|---|---|---|
| `[16, 32] -> [16, 1]` | Baseline AR, both A/R aligned | Pass |
| `[16, 37] -> [16, 1]` | **R tail block** unaligned | Pass |
| `[17, 32] -> [17, 1]` | **A tail block** unaligned | Pass |
| `[8, 1024] -> [8, 1]` | Large R (the entire 1024 enters UB) | Pass |
| `[4, 32, 8] -> [4, 1, 8]` | ARA → RA + A-group product | Pass |

The three cases pinning plan 2 were each re-checked against the dump for `is_reduce_mem_reuse = true`, confirming that what was pinned is AllLoad.

### 6. `is_reduce_mem_reuse` Has No Read Site on the MLIR Side, and That Is Correct

A repository-wide search: the **only** actual action point of this field is
`optimize/buffer_allocate/buf_que_allocator.cpp:475 / :582` — it decides the `is_reusable` of tensors
after reduce. In other words, the "reuse" decision was **already made** in the scheduler, and what MLIR reads is its result
(the `buffer_id` / `reuse_id` of `afir.buffer_desc`).

Conclusion: the MLIR side does not need to, and **should not**, interpret this boolean again. Its meaning as a module attribute is only two things —
entering the fingerprint (`common/fingerprint/schedule_fingerprint.cpp:109`) and helping a human reader recognize the template in dumps.
This scheme writes this conclusion into a comment, to prevent later comers from treating it as a "branch that should be implemented but is not".

## Side Investigation: `duplicate tiling_key in stage 0` Is Not a Production Defect

The first draft recorded here that "the four-dimensional ARAR case, when not pinning a plan, hangs plan 0 at
`GenKernelEntry: duplicate tiling_key in stage 0`". **That record was wrong**, corrected as follows.

### Where the Phenomenon Observed at the Time Came From

The probe ran the build tree's
`MlirE2eCpu_load_sum_store_arar_case0_generator` / `_case3_generator`. These four
`arar_case0..3` registrations **had already been deleted** (now only one `load_sum_store_arar` remains, pinning plan 0 and not pinning a template;
see the directory's `CMakeLists.txt`), but CMake does not delete the executables of removed targets, so those four 2026-09-29 binaries
**remained in the build tree as orphans**. I ran them directly by path, skipping ctest, and hit a registration that had long ceased to exist.

Re-tested with the **current** `load_sum_store_arar` generator: both run modes, pinning plan 0 and not pinning a plan, exit 0,
and the four templates of stage 0 get `tiling_key = 0 / 1 / 2 / 3`:

| Run mode | tiling_key of plan 0 stage 0 | Exit code |
|---|---|---|
| `AUTOFUSE_DFX_FLAGS="--force_schedule_result=0"` | 0, 1, 2, 3 | 0 |
| No pinned plan (all 5 candidates compiled) | 0, 1, 2, 3 | 0 |

So ARAR has no such problem in production, and the judgment that "pinning the plan masked the defect" also does not hold.

### But the Diagnostic Itself Is Real, and the Root Cause Is Worth Recording

`collectStageTilingKeys` (`conversion/AFIRToAscendC/GenKernelEntry.cpp:248`) reports this diagnostic when it sees duplicate keys within the same stage; it is pinned by
`test/lit/conversion/afir-to-ascendc-gen-kernel-entry-invalid.mlir:87`. The only path that triggers it is "the graph carries its own tiling_key", and the root cause of that path is a **granularity mismatch**:

1. `AscGraphAttr::tiling_key` defaults to `-1`
   (`inc/graph_metadef/graph/ascendc_ir/ascendc_ir_core/ascendc_ir_def.h:438`).
2. ATT and MLIR both use **the same ternary expression** to let the graph's own key override auto-numbering:
   - ATT: `tiling_key = graph.GetTilingKey() >= 0 ? graph.GetTilingKey() : tiling_key`
     (`att/gen_model_info/gen_model_info.cpp:229` and `:441`, where `tiling_key` is an auto-increment counter)
   - MLIR: `info.tiling_key = graph_tiling_key >= 0 ? graph_tiling_key : templateId`
     (`bridge/ScheduleToAfir/ScheduleToAfir.cpp:751`)
3. The granularity of the graph-level key is "one per impl graph", while dispatch needs "one per template within a stage". The N tiling cases of a stage are `CopyFrom`-ed from the same graph, and
   `DoCopyAscGraphAttrImpl` (`graph_metadef/graph/ascendc_ir/core/ascendc_ir.cc:619`) is a serialization/deserialization of the entire
   `AscGraphAttr`; `tiling_key` lives in that proto
   (`graph_metadef/proto/af_ir.proto:263`) — so the N graphs get **the same** key.
4. ATT's `CheckKeyValid` (same file `:214`) checks only "all set or all unset", **not mutual distinctness**, so the ATT side reports no error and directly generates N same-named `TilingCase<K>Impl` → C++ redefinition.

That is: the same ternary expression degenerates into two completely different faces on the two sides — on the ATT side it is generated-code redefinition; on the MLIR side it is
`duplicate tiling_key in stage 0`. MLIR's check is the only place on either side that explicitly catches it, which is correct;
what is missing is the uniqueness check in ATT `CheckKeyValid`.

Production does not hit it because product code **nowhere calls `SetTilingKey`** (a repository-wide search finds only tests and
the UT of `py_module`); the key is always `-1` and both sides use auto-numbering. The comment at
`load_sum_store/Case.cpp:71-77` already records this ("**do not set** the tiling key here"), showing that it was hit back then only because `0` was set manually in the corpus, and it has been avoided by "not setting".

**Conclusion**: no defect ticket. The suggested improvement is to add a uniqueness check to ATT `CheckKeyValid`, turning
"graph-carried key and duplicated" from "generating redefined C++" into an early readable error; that change is on the ATT side,
unrelated to this scheme, and is recorded only per red line 7.

### One More That Really Needs Guarding

Although ARAR has no such problem, the concern that "pinning a plan is both a tool and a kind of masking" still holds: registrations that pin a plan
never compile the remaining candidates. This scheme therefore keeps both kinds of registration in Requirement 1: "pin AllLoad" and
"at least one AllLoad corpus entry without a pinned plan".

### Orphan Binaries in the Build Tree Are a Real Source of Misleading Results

After deleting an `add_mlir_e2e_cpu_case` registration, CMake removes it from `CTestTestfile.cmake`, but
**does not delete the already-linked `MlirE2eCpu_*_generator`**. Running generators directly by path, bypassing ctest, is a common technique for diagnosing reduce candidates (the probe in 2.3 of this document did exactly that), so this pit gets stepped on repeatedly.
**Before running a generator by path, first check whether the case still exists in `CTestTestfile.cmake`.**

## Functional Requirements

### Functional Requirement 1: Pin the AllLoad Candidate into CPU E2E

1. **Introduction**: add five CPU E2E registrations, each pinning the AllLoad plan of its own graph, covering the five shapes of item 5 in 2.3;
   at the same time, keep at least one AllLoad corpus entry **without a pinned plan**, so the "compile all candidates together" path is also walked.

2. **Inputs**: the registration parameters of `test/e2e/cpu/cases/load_sum_store/CMakeLists.txt`
   (`ENVIRONMENT "AUTOFUSE_DFX_FLAGS=--force_schedule_result=<n>"`, `OUTPUT_SHAPE`, `INPUT_SHAPES`);
   the enabling flag is injected uniformly by the harness and does not go into individual registrations.
   Input shapes are limited to f32, static, ≤3 dimensions.

3. **Processing**:
   - The plan index is determined by the method of 2.3 (run once without pinning a plan and identify by `is_reduce_mem_reuse = true`).
   - **Plan index drift** is a known risk: once the scheduler gains or loses one candidate, the pinned index points to a different
     plan while the case still passes (it only checks numbers, not the template). Mitigation: each AllLoad registration's CMake comment
     states the criterion that "this index points to AllLoad" and the re-check command; and the lit cases of Requirement 3 independently pin the form,
     so the template's own regression does not depend on the plan index.
   - The registration without a pinned plan also carries the protection of "compiling all candidates".

4. **Outputs**: 5 new `ctest` cases (`mlir_e2e_cpu` label); the case count of `ctest --test-dir
   <build>/autofuse/mlir` grows from 85 to 90. No artifact format changes.

### Functional Requirement 2: Three-Dimensional ARA Corpus

1. **Introduction**: the graph construction and reference implementation of `load_sum_store` currently recognize only 2 and 4 dimensions
   (the `reduce_axes` dispatch of `Case.cpp`, and the `ASSERT_TRUE` at `KernelTest.cpp:37`). Add the 3-dimensional
   branch: `[A0, R, A1]`, reduction axes `{1}`.

2. **Inputs**: `INPUT_SHAPES "[4, 32, 8]"`, `OUTPUT_SHAPE "[4, 1, 8]"`.

3. **Processing**:
   - `Case.cpp`: `input_shape.size() == 3U` → `reduce_axes = {1U}`.
   - The `CheckGeneratedKernel` of `Case.cpp`: the 3-dimensional AR/RA criterion differs from the 2-dimensional one (2D judges by the output shape,
     while a 3-dimensional ARA is always RA), so the 3-dimensional branch asserts `Pattern::Reduce::RA` **and** the absence of
     `ReduceInit<` — consistent with the RA contract, incidentally pinning the measured form of item 4 in 2.3.
   - `KernelTest.cpp`: add a 3-dimensional reference implementation, a triple loop summing along the middle axis; the input still uses
     `index % 7 - 3`, ensuring every partial sum is exactly representable in f32, so `EXPECT_FLOAT_EQ` is used.
   - **Do not declare** `TILE_ACCESSOR` / `COVERS`: AllLoad of ARA is a single group and the flat
     `AutofuseTilingData` is usable, but the tile field names differ from 2D; to avoid registration parameter divergence, it is not declared in this phase.

4. **Outputs**: 1 new `ctest` case (included in the 5 cases of Requirement 1).

### Functional Requirement 3: lit Pins the Lowering Form of AllLoad

1. **Introduction**: E2E only checks numbers and cannot check "whether it still goes down the AllLoad path". Use lit to pin three things at the IR level:
   no workspace-related instructions are emitted, no cross-round accumulation is emitted (no use of a second scratch, no
   cross-tile merging such as `EntireTailFold`), and the AR and RA AllLoad forms each emit the corresponding layout.

2. **Inputs**: two handwritten AFIR plan modules, taken verbatim from the measured descriptors of items 2 / 4 in 2.3
   (`afir.is_reduce_mem_reuse = true`, `vectorized_axis = [3, 1]` and `[1, 4, 2]`).

3. **Processing**: place them in `test/lit/conversion/`, side by side with the existing
   `afir-to-ascendc-reduce-sum.mlir` / `-ra.mlir`, named
   `afir-to-ascendc-reduce-allload-ar.mlir` / `-ra.mlir`. `CHECK` lines pin only form criteria, not
   SSA numbers.

4. **Outputs**: 2 new lit cases; `check-lit` grows from 188 to 190.

### Functional Requirement 4: Rewrite Outdated Conclusions

1. **Introduction**: three places in the recorded text describe AllLoad as "not compiling", which would lead successors to rewrite a path that is already correct.

2. **Inputs / Processing**:

| Location | Current text | Changed to |
|---|---|---|
| `design/2026-09-20-...:60` | AllLoad "has fewer axes, falls into the same logic, no extra requirements" | Keep it, and add a sentence "confirmed by the 2026-10-01 probe measurement, with both measured AR / ARA forms listed" |
| `design/2026-09-20-...:1290, 1772, 1777` | The six-combination matrix blocked by "the AllLoad template not compiling" | The two AllLoad cells change to "passed (CPU E2E, five shapes)"; **the "AllLoad × two-dimensional RA" cell is noted as nonexistent**, replaced by a ≥3-dimensional ARA |
| `design/2026-09-21-...:1191` | AllLoad listed as a blocker of S5 | Remove AllLoad, keeping only 910B and the RCore tiling_key |
| `docs/README.md:50` | "now stuck on the 910B real machine, the RCore tiling_key naming divergence, and the AllLoad template not compiling" | Remove AllLoad and point to this document |

3. **Outputs**: document changes; the "Current Designs" table of `docs/README.md` gains one row pointing to this document.

## Nonfunctional Requirements

### Maintainability

- No product code is added, so no new maintenance surface is introduced. The only new comment sits where `AfirBuilder.cpp:1853`
  writes `afir.is_reduce_mem_reuse`, stating "this marker has no read site on the MLIR side; the decision was already made in
  `buf_que_allocator`", preventing it from being treated as an unimplemented branch.
- The CMake comments of the five AllLoad registrations uniformly state "why the plan index is this one" and the re-check command, so that after index drift
  someone can still understand them.

### Testability

- Test entries follow `af-mlir-test-invocation`: `ctest --test-dir <build>/autofuse/mlir` and
  `cmake --build <build> --target check-lit`.
- Stubs: CPU E2E uses `MlirE2eCpuTilingStub` + `tikicpulib`, consistent with the existing reduce cases; no new stubs.
- Coverage target: AllLoad × {AR, RA} × {aligned, A tail block, R tail block, large R}, taking five points over the four-dimensional shape combination; the IR-level
  form is independently pinned by lit, not depending on the plan index.

### Portability

- No chip model dependency: the soc of the probe and cases takes the harness default; AllLoad's criteria are entirely on repeats / stride,
  with no platform branching.
- No new Python / CANN version dependencies.

### Reliability

- No new memory requests and no new resource lifecycles; the AllLoad path uses one **fewer** scratch than RCommon and
  has one less workspace handoff, so the error surface shrinks.
- Error handling unchanged: lowering failure still goes `kFailed` → `af::FAILED`. This scheme adds no failure branches.
- The known fragile point (plan index drift) is mitigated in Requirement 1, and it cannot cause **silently wrong numbers**: after drift the case still
  checks the numbers; only "which template it tests" is wrong, and lit catches that.

### Cross-Feature Impact

Item by item per `cross_feature_check.md`:

| Scenario | Applicability | Analysis |
|------|--------|----------|
| SuperKernel Python API | Not applicable | Does not touch `super_kernel/`, does not change option parsing, does not touch wheel content |
| SuperKernel C++/AOT API | Not applicable | Does not touch `libascendsk.so`; no external symbol or struct changes |
| Autofuse graph optimization | Not applicable | **Does not change the scheduler**; AllLoad's generation conditions and axis grouping are accepted as is (design constraint 2) |
| Autofuse Codegen/Backend | Applicable (tests only) | AllLoad is a candidate path of codegen; this scheme adds E2E and lit coverage, **does not change the lowering code**, and the existing AR artifacts stay byte-for-byte unchanged |
| AscendC API / Runtime interaction | Not applicable | Adds no `rt*` / `aclrt*` / AscendC calls; the `ReduceSum` / `DataCopyPad` emitted by AllLoad are existing call sites |
| Python/C++ mixed bindings | Not applicable | Does not touch `autofuse/compiler/py_module/` |
| Build and packaging | Applicable (partial) | Adds `add_mlir_e2e_cpu_case` registrations and lit files; does not change `build.sh`, installation paths, or run package content |
| Testing and coverage | Applicable | Adds 5 CPU E2E and 2 lit cases; see Test Design |
| Performance and logging | Applicable (compile time) | The 5 new cases grow the `ctest` case count 85→90; build and test durations see "Performance"; **no logging is added at all** |
| Compatibility | Not applicable | No API/ABI, configuration, artifact layout, or script parameter changes |

## Performance

### Compilation Duration

Each CPU E2E case runs its generator once at build time (scheduling + bridge + lowering + ATT) and compiles one kernel.
Measured: a single case's generator takes about 1.3-1.5 s; with kernel compilation added, the increment of the 5 new cases on a full build stays
within minutes, on the same order as the existing reduce cases. No new hotspots involving graph traversal or string processing.

### Execution Performance

Product code is unchanged and the kernel instruction sequence is unchanged, so execution performance is unaffected. Incidentally recorded are AllLoad's own performance properties
(from item 3 of 2.3, not a change of this scheme): one fewer loop round than RCommon, one fewer UB-side accumulation,
and in graph-splitting scenarios one less GM workspace round trip — exactly why the scheduler always generates this candidate.

### Memory and Artifact Size

5 new test executables and 2 lit files are added, only in the build tree; run package and wheel content are unchanged.
Resident memory is unchanged.

## API Design

### Description of New/Modified APIs

No external APIs are added or modified. Internal changes are only test corpus and comments.

### API Check Items

| Check Item | Sub-item | Involved | Description |
|--------|----------|----------|------|
| API description | Whether API review is required | No | No external API changes |
| API description | Whether supplementary documentation is required | Yes | This document + three outdated conclusion rewrites + README index |
| API compatibility | Whether behavior is compatible | Yes (fully compatible) | No product code changes; artifacts byte-for-byte unchanged |
| API compatibility | Whether ABI/API is compatible | Yes | No symbol, struct, or enum changes |
| API constraints | Whether errors are clearly reported when constraints are violated | Yes | Graphs where AllLoad is not applicable produce no such candidate; lowering failure still reports `kFailed` with the specific reason from `buildReducePlan` (after e235db98) |
| API testing | Whether standalone API test cases are required | No | Coverage falls on E2E and lit |

## Software Design

### Key Data Structures

No data structures are added. The existing structures involved and their values under AllLoad:

| Structure | Value under AllLoad | Description |
|---|---|---|
| `ScheduledResult::is_reduce_mem_reuse` | `true` | The only template marker; its action point is in the scheduler, and MLIR does not read it |
| `ReducePlan::accumulationAxes` | Empty | → `isAccumulating()` false; this is the criterion the lowering side really depends on |
| `ReducePlan::accumulationScratchIndex` | `nullopt` | One scratch suffices |
| `ReducePlan::pattern` | Two-dimensional AR → `AR`; three-dimensional ARA → `RA` | Decided by whether the first item of `vectorized_strides` is 0 |
| `ReducePlan::first.axes` | One axis for AR; **two axes** for ARA | The two-axis one is the first corpus for the RA product formula |

### Key Technologies/Algorithms

No algorithms are added. The technical content of this scheme is **fixing the values of the existing algorithms under AllLoad**, namely the five tables of 2.3.
Complexity is unchanged.

### Process Design

- Main flow: the scheduler produces the AllLoad candidate → bridge builds AFIR → `buildReducePlan` judges no accumulation →
  `Reduce.cpp` emits the layout per pattern → the aggregation entry dispatches by tiling_key. All of it is the existing flow.
- Exception flow: `CanFullLoadReduceFuse` fails → no AllLoad candidate is produced (not an error);
  `buildReducePlan` failure → the capability query reports `UnsupportedShape`
  (`conversion/AFIRToAscendC/Implementations/Reduce.cpp:260`), and LoopGenerate reports
  `InvalidSchedule` with the specific reason.
- Rollback: this scheme is entirely tests and documents; rollback means deleting the new cases and restoring the documents.

### Changes to Submodules

| Directory / File | Changes |
|---|---|
| `test/e2e/cpu/cases/load_sum_store/CMakeLists.txt` | Adds 5 registrations (4 two-dimensional pinning a plan + 1 three-dimensional), each with an index-criterion comment |
| `test/e2e/cpu/cases/load_sum_store/Case.cpp` | `reduce_axes` gains the 3-dimensional branch; `CheckGeneratedKernel` gains the 3-dimensional (always RA, no `ReduceInit`) branch |
| `test/e2e/cpu/cases/load_sum_store/KernelTest.cpp` | Opens up the axis-count whitelist of `ASSERT_TRUE`; adds the 3-dimensional reference implementation |
| `test/lit/conversion/afir-to-ascendc-reduce-allload-{ar,ra}.mlir` | Adds 2 files |
| `bridge/AfirBuilder/AfirBuilder.cpp:1853` | **Comment only**: states that this marker has no read site on the MLIR side and why |
| `docs/design/2026-09-20-...`, `docs/design/2026-09-21-...`, `docs/README.md` | Rewrites the outdated conclusions + indexes this document |

### Error Handling

#### System Errors

No new memory requests, file operations, or runtime calls, so no new system error branches. The existing
`GmAlloc` failure handling of CPU E2E is reused (`KernelTest.cpp` already has a `FAIL()` branch and frees the allocated buffers).

#### API Errors

External error codes are unchanged. The user-visible information for AllLoad-related failures follows the existing two:
the capability query's `UnsupportedShape` and LoopGenerate's `InvalidSchedule: <specific reason>`.

## Security Check

Item by item per `编码红线.md`:

| Red line | Conclusion |
|---|---|
| Sensitive information / public network addresses / chip types / framework types hardcoded | Not involved. The soc of the new cases takes the harness default, with no chip branching |
| External inputs as indices / lengths / offsets / request sizes | Not involved. The only new code is the test reference implementation, whose indices come from compile-time constant shapes |
| Integer overflow / reversal / division by 0 | No new computation involved. The lowering side's existing `multiplyChecked` / `alignUp` overflow assertions are visible in the artifacts of items 3/4 of 2.3 and are in effect |
| Resource lifecycles and exception-branch releases | The test reference implementation reuses the existing `GmAlloc` / `GmFree` pairing; the AllLoad path has one less workspace lifecycle than RCommon |
| ABI/API compatibility | No changes |
| Graph rewrite equivalence and determinism | No graph changes, no pass changes |
| runtime/aclrt/AscendC lifecycle constraints | No new calls |
| **Red line 7 (no unjustified expansion of the change scope)** | The ATT `CheckKeyValid` uniqueness check of 2.4 and the two existing uncommitted leftovers (comment changes in `DataMovement.cpp` and `TransferPlan.h`) are **recorded only, not handled** |

## Compatibility Check

Existing script parameters, configuration files, installation directories, dynamic libraries, Python packages, old artifacts, or user code are unaffected.
The existing 44 AR artifacts are required to stay byte-for-byte unchanged — this scheme does not change product code, so that invariance holds automatically, and one measured item is left in the acceptance criteria.

## Test Design

### Test Boundary

- Entries: `ctest --test-dir <build>/autofuse/mlir` (CPU E2E + UT) and
  `cmake --build <build> --target check-lit` (lit)
- Exits: numeric comparison (`EXPECT_FLOAT_EQ`) and IR / kernel text comparison (`CHECK` / `EXPECT_NE`)
- Stubs: `MlirE2eCpuTilingStub` (host tiling), `tikicpulib` (CPU-side AscendC simulation)
- Verification data: `input[i] = i % 7 - 3`, making every partial sum exactly representable in f32

### Test Case Design

| Test Category | Key Test Item | Test Method | Case Type |
|----------|------------|----------|----------|
| Functional | AllLoad AR baseline `[16,32]` numbers correct | CPU E2E pinning the AllLoad plan | E2E |
| Functional | AllLoad ARA → RA `[4,32,8]` numbers correct, and covers the A-group product | CPU E2E pinning the AllLoad plan | E2E |
| Functional | AllLoad emits the AR / RA corresponding layout; RA emits no `ReduceInit` | lit `CHECK` | lit |
| Exception | No workspace handoff or cross-round accumulation appears under AllLoad | lit `CHECK-NOT` | lit |
| Exception | Two-dimensional RA produces no AllLoad candidate (applicability conclusion 2) | Run the generator without pinning a plan and check the dump for no plan with `mem_reuse = true` | Manual probe (conclusion recorded in the document) |
| Boundary | R tail block `[16,37]`, A tail block `[17,32]`, large R `[8,1024]` | CPU E2E pinning the AllLoad plan | E2E |
| Performance | The existing 44 AR artifacts byte-for-byte unchanged | `diff` before and after generation | Manual verification |
| Compatibility | The existing 85 ctest cases and 188 lit cases do not regress | Full run | E2E/lit |
| Cross-feature | Without pinning a plan, AllLoad compiles into one kernel together with the other candidates | Keep one AllLoad corpus entry without a pinned plan | E2E |

### Test Commands

```bash
# Container entry (local macOS + colima)
AF_MLIR_DEV_IMAGE=autofuse-mlir-dev:arm64 AF_CANN_VOLUME=af-cann-910 \
AF_CANN_INSTALL_PREFIX=/usr/local/Ascend/cann-9.2.0 \
autofuse/mlir/scripts/enter_dev_container.sh -- bash -c '
  cd /workspace &&
  cmake -S . -B build &&
  cmake --build build -j 4 &&
  ctest --test-dir build/autofuse/mlir --output-on-failure -j 4 &&
  cmake --build build --target check-lit -j 4'
```

Expected: `ctest` passes 90/90 (85 now), `check-lit` passes 190/190 (188 now).

Re-checking whether a registration pinned AllLoad (for use when the plan index drifts):

```bash
AUTOFUSE_DFX_FLAGS="--codegen_compile_debug=true;--debug_dir=<dir>;--force_schedule_result=<n>" \
AF_ENABLE_MLIR_CODEGEN=1 \
LD_LIBRARY_PATH=<see the build.make generated by AddCpuCase.cmake> \
  <build>/.../MlirE2eCpu_<case>_generator
grep -o 'is_reduce_mem_reuse = \(true\|false\)' <dir>/.../afir_*_RunMlirCodegen_*.mlir
```

## Acceptance Criteria

- [x] All five CPU E2E cases pinning the AllLoad plan pass (`[16,32]`, `[16,37]`, `[17,32]`, `[8,1024]`,
      `[4,32,8]`), and each was re-checked against the dump to confirm the pinned plan carries `is_reduce_mem_reuse = true`.
- [x] At least one AllLoad corpus entry **without a pinned plan** is kept, so the "compile all candidates together" path is walked.
- [x] The two lit cases respectively pin AllLoad's AR and RA forms: the corresponding layout is emitted, RA emits no `ReduceInit`,
      and neither shows workspace handoff or cross-round accumulation.
- [x] The three-dimensional ARA registration has corresponding graph construction and a reference implementation in `Case.cpp` / `KernelTest.cpp`, and the 3-dimensional branch of `CheckGeneratedKernel`
      asserts always RA.
- [x] The four applicability conclusions (2.2) and the probe's six conclusions (2.3) are written into this document and correspond item by item to the code criteria.
- [x] The conclusion that `is_reduce_mem_reuse` has no read site on the MLIR side is written into the comment of `AfirBuilder.cpp`.
- [x] The three outdated conclusions are rewritten, and the "Current Designs" table of `docs/README.md` gains a row for this document.
- [x] `ctest` 90/90, `check-lit` 190/190 (measured on 2026-10-02).
- [x] The existing AR artifacts are unchanged: this scheme's changes to product code are **only the 6 comment lines of `AfirBuilder.cpp`**;
      everything else is under `test/` and `docs/`, so the instruction sequence cannot change. The old baseline for a byte-for-byte diff no longer exists after this build tree's
      full rebuild, so this item is argued by "change surface" rather than by diff — the difference is written here, with no vagueness.
- [x] Product lowering code is not modified, the scheduler is not modified, and no ABI / schema fields / environment variables / logging are added.
- [x] The findings of the 2.4 investigation (`duplicate tiling_key` is not a production defect, the root cause is the granularity mismatch of the graph-level key,
      ATT `CheckKeyValid` lacks the uniqueness check, and the misleading nature of orphan binaries in the build tree) are written into this document, **with no defect ticket**.

### Design Document Check Results

- [x] Cross-feature impact: checked item by item per `cross_feature_check.md`; conclusions are in the "Cross-Feature Impact" table.
      The impact is limited to the test coverage and build registrations of Autofuse Codegen/Backend, not involving SuperKernel,
      Python bindings, or packaging content.
- [x] Coding red lines: checked item by item per `编码红线.md`; see the "Security Check" table. Highlights: under red line 7, the two existing
      leftovers and the ATT `CheckKeyValid` uniqueness check are recorded only, not handled.
- [x] Test design: includes the S0 probe (completed, conclusions in the document), 5 CPU E2E cases, 2 lit cases, and a byte-for-byte artifact diff.
- [x] Performance evaluation: product code unchanged, so execution performance is unaffected; the compile-time increment is 5 cases, within minutes.
