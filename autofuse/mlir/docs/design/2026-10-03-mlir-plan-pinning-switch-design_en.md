# MLIR's Master Switch for Pinning Plan / Pinning Template

English | [简体中文](./2026-10-03-mlir-plan-pinning-switch-design.md)

> **Historical scheme, removed (checked 2026-10-22)**: The `AF_MLIR_PINNED_PLAN_ID`,
> `AF_MLIR_PINNED_TEMPLATE_ID`, and `AF_MLIR_ENABLE_PLAN_PINNING` below no longer have production code read points and cannot be used for reproduction.
> The current mechanism is `AUTOFUSE_DFX_FLAGS="--force_schedule_result=N;--force_tiling_case=M"`, needing no MLIR master switch.
> N/M must be confirmed against the actual candidates of the current shape. For example, `(4,15,1)` has AllLoad as plan 2 after eliminating the tail dimension, and the non-degenerate ARA as plan 3.
> Failed candidates are not removed one by one. See [the current selection behavior](2026-09-28-mlir-plan-selection-feasibility-fallback-design_en.md).
> The requirements, commands, and acceptance below are historical records, not the current operating guide.

# Introduction

## Purpose

Add a **default-off** master switch `AF_MLIR_ENABLE_PLAN_PINNING` to the two 'force-specify the scheduling candidate' capabilities
`AF_MLIR_PINNED_PLAN_ID` / `AF_MLIR_PINNED_TEMPLATE_ID`, converting them from 'environment variables anyone can casually set' into a capability that 'must explicitly
declare itself as debugging'.

Target readers: MLIR backend developers, writers of reduce/elementwise E2E corpora, and anyone investigating 'why this shape init
failed on the device'.

## Scope

**In scope**: `bridge/CodegenOrchestration`'s `ReadMlirCodegenOptions` option parsing; the CPU E2E registration scaffold
`test/e2e/cpu/AddCpuCase.cmake`; and the directly executable reproduction command lines in the NPU E2E and the design documents.

**Out of scope**: the post-pin candidate pruning logic itself (`PrepareMlirCandidates` untouched), the ATT solver,
functional requirement 2 of `2026-09-28-mlir-plan-selection-feasibility-fallback-design_en.md` (per-candidate lowering tolerance, still
unimplemented), and changing the pin key from positional indexes to template types (see 'Alternative Schemes' C below).

# Overall Description

## Software Overview

### Project Introduction

`AF_MLIR_PINNED_PLAN_ID` was introduced by `43f7582e` for debugging: at that time reduce graphs failed directly without pinning a plan
(see the record in `2026-09-19-ub-tile-addressing-model-design_en.md`), and pinning was the only way to single out one scheduling candidate for
lowering. Afterwards it was heavily used to pin the RCommon / RCore / AllLoad templates for writing E2E corpora
(the acceptance of the `2026-09-27` and `2026-10-01` designs were both built on it).

`f2ff1c66` landed functional requirement 1 of the `2026-09-28` design: static shapes are no longer narrowed by `SelectStaticWinner` to a single winner,
keeping all candidates and letting the runtime ATT pick by perf. **Pinning has since been opposite to the production path's design intent**—it does exactly
the narrowing that change abolished. This scheme adds a gate, writing the 'debug capability' positioning into the code rather than only into comments.

### Product Environment Introduction

No CANN Toolkit, AscendC, runtime, Python package, or run package APIs are involved. The only external surface is **process environment variables**,
with the read points fully isomorphic to the existing `AF_ENABLE_MLIR_CODEGEN` (`std::getenv` + literal `"1"` comparison), adding no parsing framework.

## Software Functions

1. Add the environment variable `AF_MLIR_ENABLE_PLAN_PINNING`, defaulting to off, counting as on only with the value `"1"`.
2. When the gate is off, `AF_MLIR_PINNED_PLAN_ID` / `AF_MLIR_PINNED_TEMPLATE_ID` are **not honored**.
3. Gate off with pins set: report a configuration error (`option_error`), **never silently ignore**.
4. Gate on: both pins' behavior is verbatim identical to before the change.
5. All test paths (the CPU E2E scaffold, the NPU E2E scripts, and the documents' reproduction commands) carry the gate sync.

## Design Constraints

1. **Do not change any logic after a pin takes effect.** This scheme only decides 'do these two variables count'. Candidate pruning, template selection, and artifact assembly
   are untouched, so the conclusion 'behavior changed' can be verified by verbatim artifact comparison.
2. **The criterion accepts only `"1"`.** Keep the same style as `kMlirCodegenEnableEnvName`. Two gates with two truth-value judgments
   (one accepting `"true"`, the other not) is a pit harder to investigate than a wrong default.
3. **No new configuration files, CMake options, or Python kwargs.** Pinning is a debug capability, and its carrying mechanism should be
   as light as its lifetime.
4. The production path (setting no pins) must have zero behavior change and zero extra overhead.

## Assumptions and Dependencies

- Depends on the `2026-09-28` design's functional requirement 1 having merged (`f2ff1c66`): the static path keeps all candidates. If that change were reverted,
  pinning would again become the prerequisite for reduce graphs to run, and this scheme's default would need re-argumentation.
- Assume all legitimate pin callers are in-repo (CPU E2E registration, NPU E2E scripts, and design documents' reproduction commands). Verified with
  `grep -rn "AF_MLIR_PINNED"` across the repo, with nothing missed. Any out-of-repo personal scripts would surface as explicit errors rather than
  silently changed behavior.

# Requirement Analysis and Design

## Overall Introduction

Pinning's harm is not 'pinning wrongly' but that **even pinning rightly loses one escape route**.

ATT's generated host tiling tries the selections handed to it one by one:
`GenGetAllSchedulesResults` expands each candidate into one item of `kScheduleResultFunctions`, calls them in a loop, discards return values,
keeps the best with `best_perf`, and `GetResultSummary` fails only when **all** candidates fail to solve
(`att/generator/tiling_code_gen_impl.cpp`). That escape route's **length equals the candidate count handed to it**. Pinning to one makes the escape route
length 1.

Measured evidence: `(41, 7, 2)` reducing dim=1 with `amax`, pinning plan 2 (an RCore two-phase candidate), always fails. Device-side log:

```
MulticoreTiling: Calculation failed in the first check, core_num=40, ub_size=196352,
  tiling_vars=[1,7,2], pure_mc_vars=[1], ub_threshold=0.1, corenum_threshold=0.4
Failed to get tiling of AscGraph0
```

What the user sees is only `RuntimeError: NPU kernel <path> init failed`—mentioning neither tiling nor which candidate.
The same shape **unpinned** lets ATT switch to another `tiling_key` and pass directly, and p0 / p1 / p3 also pass. That is: this failure was manufactured by pinning,
not a product defect.

So this scheme's entire content is: **make such failures unreachable from the production path**, and expose misuse at build time.

## Functional Requirements

### Functional Requirement 1: The Master Switch Defaults to Off

1. Introduction

   Add `AF_MLIR_ENABLE_PLAN_PINNING`. When unset or not `"1"`, the `pinned_plan_id` / `pinned_template_id` returned by
   `ReadMlirCodegenOptions` are both `std::nullopt`, indistinguishable from 'never pinned'.

2. Input

   Process environment variables, any string or absent. Only a byte-for-byte `"1"` counts as on. `"true"` / `"TRUE"` / `"on"` /
   `"0"` and the empty string all count as off. There is no illegal input—every value has a definite meaning.

3. Processing

   In `ReadMlirCodegenOptions`, do one preceding `std::getenv` + string comparison.
  When the gate is off, `return options` before parsing the two pins.

4. Output

   `MlirCodegenOptions`'s two `optional` fields stay empty. Downstream `PrepareMlirCandidates` takes the unpinned branch,
   with artifacts verbatim identical to 'these two variables never existed in the environment'.

### Functional Requirement 2: Gate Off with Pins Set ⇒ Error, Never Silent Ignore

1. Introduction

   Detecting `AF_MLIR_PINNED_PLAN_ID` or `AF_MLIR_PINNED_TEMPLATE_ID` present while the master switch is off writes
   `options.option_error`, converted to `MlirCodegenStatus::kFailed` by the existing `RunMlirCodegen` pre-check.

   **Why not silent ignoring**: the consequence of silent ignoring is not 'one fewer pin'. An E2E case that thought it pinned AllLoad becomes
   'testing the candidate ATT picked'—the case still passes, but what is tested changed, with **no sign at all**.
   The `2026-10-01` design's five AllLoad acceptance items and the `2026-09-27` RCore acceptance all depend on the premise 'the pin really took effect';
   making that premise's failure silent would turn all three designs' acceptance into fake green.

   This is the same class as the existing 'setting `AF_MLIR_PINNED_TEMPLATE_ID` without `AF_MLIR_PINNED_PLAN_ID`'—
   a **self-contradictory configuration**—and the handling stays consistent (also writing `option_error`).

2. Input

   The presence of the two pin variables (not parsing values—whether values are legal is judged only after the gate is on. Otherwise the same misuse would report two different errors depending on which variable
   is read first in the environment).

3. Processing

   Either one present constructs the error string. The message gives **which variable**, **what to set instead**, and **why it defaults to off**
   (pruning the candidate set prunes ATT's runtime escape route). Report only the first hit variable name, not both.

4. Output

   Non-empty `option_error` ⇒ `GELOGW("MLIR codegen: invalid option: %s", ...)` ⇒ `kFailed` ⇒
   `GenerateForInductor` returns `af::FAILED`.

   **This is a hard failure with no legacy fallback** (`codegen/codegen.cpp:401`: statuses other than `kNotSupported` return directly,
   with only `kSucceeded` mapped to SUCCESS). This is exactly what is wanted: on a self-contradictory configuration, stop rather than quietly
   swapping out what is being tested through another path.

   Boundary: the `option_error` check runs **after** `options.enabled`. So when `AF_ENABLE_MLIR_CODEGEN` is off,
   leftover pin variables do not error (the whole MLIR path is not entered), returning `kNotSupported` and going to legacy as usual.
  This matches before the change and is not new silence.

### Functional Requirement 3: All Test Paths Turn the Gate On

1. Introduction

   Pinning's legitimate users are all tests. Add the gate to each of them, **at the scaffold layer rather than in each registration**.

2. Input

   `test/e2e/cpu/AddCpuCase.cmake`'s `add_mlir_e2e_cpu_case`; `test/e2e/npu/reduce_template_matrix.py`
   and `reduce_fuzz_matrix.py`; and each design document's reproduction command lines.

3. Processing

   - CPU E2E: in the generator's `add_custom_command`, next to `AF_ENABLE_MLIR_CODEGEN=1`, add
     `AF_MLIR_ENABLE_PLAN_PINNING=1`. **One place covers all 21 pinned registrations**. The reason for the scaffold layer: 'this is a test' holds for every entry this file generates.
  Copying 21 times guarantees a day when one copy is missed and silently unpinned (functional requirement 2 would turn that day into a
     build failure rather than fake green, but better to give no chance). Unpinned cases are unaffected—turning the gate on does nothing by itself.
   - The NPU E2E Python harness: set by the scripts themselves, paired with `AF_MLIR_PINNED_PLAN_ID` in setting and clearing.
   - Documents: every command line marked 'directly executable' gets the gate.

4. Output

   The CPU E2E's actual command line becomes
   `... -E env AF_ENABLE_MLIR_CODEGEN=1 AF_MLIR_ENABLE_PLAN_PINNING=1 AF_MLIR_PINNED_PLAN_ID=2 ...`,
   confirmed by the build logs of 25 cases after forced regeneration (`rm -rf cases/*/generated`).

## Non-Functional Requirements

### Maintainability

Adds one constant and one preceding judgment. The two pin-parsing branches of `ReadMlirCodegenOptions` hoist the `std::getenv` results from
`if` initializers to function scope (three read points merged into two), with net complexity roughly flat.

The gate's **rationale** is written at the constant definition in `CodegenOrchestration.h`, including the measured shape and failure phenomena. The rationale is written here and not only in the design
document because the next person wanting to delete this gate reads the header.

### Testability

The entry is `ReadMlirCodegenOptions`, a pure function (reading environment variables only), with the existing `mlir::test::ScopedEnvVar` fixture and no stubbing needed.
Coverage targets: on/off × pin set/not set × values `"1"`/`"true"` combinations.

**Modifying the existing cases is a necessary part of this scheme, not incidental**: without the gate, `PinnedMissingPlanOrInvalidValueFails` would
**still be all green**, but the reason for green becomes 'the gate off rejected the pins', unrelated to what the case name claims ('pinning a nonexistent plan / an illegal value').
All three existing cases therefore explicitly turn the gate on.

### Portability

No chip models, SoC strings, framework types, or platform judgments (coding red line Graph-autofusion rule 2). No new compiler,
Python version, or CANN Toolkit dependencies. `std::getenv` is a standard C++ facility.

### Reliability

- No memory allocation (except the error string, constructed once on the misuse path only), no resource acquisition, and no exception branches needing cleanup.
- Reads `const char *`, doing only `nullptr` checks and `std::string` comparisons. No arithmetic and no indexing.
- Single-threaded: `ReadMlirCodegenOptions` is called once at the start of `RunMlirCodegen`. The thread-safety questions of `getenv` are isomorphic to
  before the change (the existing code already has three `getenv` calls). This scheme neither worsens nor improves them.

### Cross-Feature Impact

`docs/guidelines/cross_feature_check.md` has been read. Item by item:

| Scenario | Applicability | Analysis |
|------|--------|----------|
| SuperKernel Python APIs | Not applicable | No `super_kernel/` files, option parsing, or wheel content involved |
| SuperKernel C++/AOT APIs | Not applicable | `libascendsk.so`'s exported surface and ABI not involved |
| Autofuse graph optimization | Not applicable | No change to the ASCIR graph structure, fusion passes, or pass timings |
| Autofuse Codegen/Backend | **Applicable** | Changes `bridge/CodegenOrchestration`'s option parsing. The candidate pruning logic itself is unchanged. **The production path (no pins) artifacts are verbatim unchanged** |
| AscendC API / Runtime interaction | Not applicable | No new `rt*` / `aclrt*` / AscendC calls |
| Python/C++ mixed bindings | Not applicable | No change to `autofuse/compiler/py_module/`'s exported surface. The NPU E2E Python changes are in test scripts, not the binding layer |
| Build and packaging | **Applicable** | Changes `test/e2e/cpu/AddCpuCase.cmake`. Only within the test directory, touching no install/package/run package/third-party dependencies. Incremental and offline builds unaffected (just one more `-E env` assignment) |
| Tests and coverage | **Applicable** | Adds 1 UT and modifies 3 existing UTs (1 of which was previously fake green). See the test design |
| Performance and logs | **Applicable (negligible)** | One more `getenv` per codegen. New logs only on the misuse path, reusing the existing `GELOGW` site, adding no log points |
| Compatibility | **Applicable** | Existing pin callers' behavior changes (failing without the gate). In-repo callers fully synced. See the compatibility check |

## Performance

### Build Duration

One more `std::getenv` plus one short string comparison per `RunMlirCodegen`, at nanosecond scale, unmeasurable against the whole codegen pipeline
(MLIR lowering + ATT tiling generation + bisheng build, seconds).

No `autofuse/optimize` or `autofuse/codegen` loops or graph traversals involved, adding no full scans.

The CPU E2E generator command line gains one environment variable assignment, with `cmake -E env`'s overhead equally unmeasurable.

### Execution Performance

Zero impact. All changes are in build-time host-side option parsing, with device-side generated code unchanged verbatim (confirmed by the regeneration of 44
lit cases and 25 CPU E2E cases).

### Memory and Artifact Size

Adds one `llvm::StringLiteral` constant (a literal in rodata, about 30 bytes). No new struct fields, caches, or resident
memory. Wheel, run package, and dynamic library sizes unchanged.

## API Design

### New/Modified API Description

```cpp
// bridge/CodegenOrchestration/CodegenOrchestration.h
inline constexpr llvm::StringLiteral kMlirPlanPinningEnableEnvName = "AF_MLIR_ENABLE_PLAN_PINNING";
```

The only external surface is environment variables:

| Variable | Value | Default | Meaning |
|---|---|---|---|
| `AF_MLIR_ENABLE_PLAN_PINNING` | `"1"` on, anything else off | Off | Whether the two pins below are honored |
| `AF_MLIR_PINNED_PLAN_ID` | Non-negative decimal integer | None | The pinned plan index. Set with the gate off ⇒ `kFailed` |
| `AF_MLIR_PINNED_TEMPLATE_ID` | Non-negative decimal integer | None | The pinned template index. Requires the plan set too. Set with the gate off ⇒ `kFailed` |

`MlirCodegenOptions`'s fields, `ReadMlirCodegenOptions`'s prototype, and `RunMlirCodegen`'s prototype are unchanged.

### API Check Items

| Check item | Sub-item | Involved | Description |
|--------|----------|----------|------|
| API description | Whether API review is needed | No | A `mlir::bridge` internal constant + debug environment variables, with no exported symbols |
| API description | Whether supplementary documents are needed | Yes | This document; `reduce_template_matrix.py`'s docstring; each design document's reproduction command lines |
| API compatibility | Whether behavior is compatible | **Yes** | Unpinned paths fully compatible. Pinned callers must add the gate or hard-fail. See the compatibility check |
| API compatibility | Whether ABI/API is compatible | No | No external symbol, struct layout, or enum value changes |
| API constraints | Whether constraint violations error clearly | Yes | Functional requirement 2 is exactly this item. The error string gives the variable name, what to set, and why it defaults to off |
| API tests | Whether standalone API cases are needed | Yes | `PlanPinningIsOffByDefaultAndRejectsPinsWhenOff` |

## Software Design

### Key Data Structures

No new data structures. `MlirCodegenOptions`'s (`CodegenOrchestration.h`) lifetime is unchanged: a stack `const` local of `RunMlirCodegen`,
holding no resources.

Deliberately **not** adding a `plan_pinning_enabled` field: the gate's state has no read points after parsing, and keeping a field would only create
a second criterion.

### Key Technologies/Algorithms

No algorithms involved. The only design decision is **which layer to intercept at**:

- At `ReadMlirCodegenOptions` (chosen): pinning's sole entry. Intercepting here leaves downstream untouched, and 'gate off ⇔ never pinned' can be
  proven by verbatim artifact comparison.
- At `PrepareMlirCandidates`: pinning's consumption point. Intercepting here requires passing the gate state down, adding a field and a criterion.
- At CMake / Python callers: cannot catch out-of-repo scripts, so the default would not hold.

### Flow Design

```
ReadMlirCodegenOptions
  ├─ Read AF_ENABLE_MLIR_CODEGEN → options.enabled
  ├─ Read AF_MLIR_ENABLE_PLAN_PINNING → pinningEnabled (accepts only "1")
  ├─ Read the two pin variables' pointers (values not parsed here)
  ├─ pinningEnabled == false
  │    ├─ Neither pin set ⇒ return as-is (the production path)
  │    └─ Either set     ⇒ write option_error and return
  └─ pinningEnabled == true ⇒ existing parsing (verbatim unchanged)
       ├─ Illegal plan value     ⇒ option_error
       ├─ Illegal template value ⇒ option_error
       └─ Template set without plan ⇒ option_error

RunMlirCodegen
  ├─ !enabled || Cube fusion ⇒ kNotSupported (leftover pins do not error; legacy as usual)
  └─ Non-empty option_error ⇒ GELOGW + kFailed ⇒ af::FAILED (no legacy fallback)
```

No rollback/cleanup flow—no resources acquired.

### Changes to Submodules

| Module | Change |
|------|------|
| `bridge/CodegenOrchestration/CodegenOrchestration.h` | Adds the `kMlirPlanPinningEnableEnvName` constant + rationale comment (measured shape and failure phenomena) |
| `bridge/CodegenOrchestration/CodegenOrchestration.cpp` | `ReadMlirCodegenOptions`'s preceding master switch judgment. The two pins' `getenv` results hoisted to function scope |
| `test/ut/bridge/CodegenOrchestrationTest.cpp` | Adds 1 case; 3 existing cases add the gate (among which `PinnedMissingPlanOrInvalidValueFails` would previously become fake green) |
| `test/e2e/cpu/AddCpuCase.cmake` | The generator's `add_custom_command` adds `AF_MLIR_ENABLE_PLAN_PINNING=1`, covering all pinned registrations |
| `test/e2e/npu/reduce_template_matrix.py` | Docstring explains the gate requirement |
| `test/e2e/npu/reduce_fuzz_matrix.py` | Sets/clears the gate and pins as a pair |
| `docs/design/2026-09-21 / 09-27 / 09-28 / 10-01` | Reproduction command lines add the gate. Three updates in `09-28`: functional requirement 1, compatibility, and T10 |
| `test/lit/{conversion,demo}/*reduce*.mlir` | The artifact-source comments' command lines add the gate (the RUN lines run `af-opt` reading pre-built `.mlir`, unrelated to environment variables, no functional change) |

### Error Handling

#### System Errors

No memory allocation, no file operations, no dynamic library loading, no runtime calls. The error string's `std::string` concatenation failure would throw
`std::bad_alloc`, caught by `RunMlirCodegen`'s existing `try` block—but that concatenation happens before the `try` (inside
`ReadMlirCodegenOptions`). This is isomorphic to the existing three `option_error` concatenations, not an exposure newly introduced by this scheme.

#### API Errors

Misuse (gate off with pins set) ⇒ `option_error` ⇒ one `GELOGW` at level W, not a hot path (at most one per codegen)
⇒ `kFailed` ⇒ `af::FAILED`. The user sees the build failure and that `GELOGW`, whose message carries the fix
('set `AF_MLIR_ENABLE_PLAN_PINNING=1`').

## Security Check

`docs/guidelines/编码红线.md` has been read. Item by item:

- **1 Hard-coded sensitive information**: not involved. The only added literal is an environment variable name.
- **2 External input as indexes/lengths/offsets**: **this scheme is exactly a tightening of this item**. `AF_MLIR_PINNED_PLAN_ID` is external input
  used as a candidate set index. The existing code already has range validation (`PrepareMlirCandidates`' 'pinned plan N does not exist
  in every subgraph'), and this scheme adds one more gate before it: 'are you entitled to set it'. Note value parsing moves to after the gate, so
  with the gate off, external input is not parsed at all.
- **3 Integer overflow/reversal/division by 0**: no new arithmetic. The existing `getAsInteger(10, uint64_t)` + `static_cast<size_t>`
  path is unchanged.
- **4 Resource release covering exception branches**: no resources acquired. The pointer returned by `getenv` is not owned, not freed, not saved (used only within the function,
  never across `setenv` calls).
- **5 Size check before memory allocation**: no memory allocated (except the error string).
- **6 Unspecified evaluation order/undefined behavior**: the three `getenv` calls are three independent statements, with no argument evaluation order dependency.
  `getenv` returning `nullptr` is checked first at every site.
- **7 No groundless widening of change scope**: this round touches only the pin-related read points and their test/document callers. The existing
  `DataMovement.cpp` / `TransferPlan.h` comment changes in the workspace **do not belong to this scheme** and are not committed with it.
- **G1 API/ABI compatibility**: no exported symbol changes. Environment variable compatibility impact in the compatibility check.
- **G2 No hard-coded chip/platform/framework types**: no type judgments involved.
- **G3 Graph-rewrite equivalence** / **G4 pass timing** / **G5 graph-rewrite determinism**: no graph changes, no pass changes, no new traversals.
  The production path's candidate set and numbering are verbatim identical to before the change.
- **G6 Hot paths must not enable massive logging by default**: new logs only on the misuse path, reusing the existing `GELOGW` site.
- **G7/G8 runtime API lifecycles and openness**: not involved.
- **G9 Python/C++ binding reference counts**: the binding layer not involved.
- **G10 Build scripts must not break incremental/offline builds**: `AddCpuCase.cmake` only adds an item to the `-E env` assignment list, not changing
  the dependency graph or downloading dependencies. **But see 'Known Imperfection' below**.
- **G11 Test temporary artifacts stay out of the repository**: no new artifacts.
- **G12 Global/static object destruction across SOs**: the addition is an `inline constexpr llvm::StringLiteral` with no dynamic initialization and
  no destruction.

### Known Imperfection (Unfixed by This Scheme, Recorded Separately)

The CPU E2E's generated sources **do not depend on `AddCpuCase.cmake`**: in `build.make`, that `add_custom_command`'s
`DEPENDS` lists only the generator binary and the tiling stub. So changing the generator's environment variables without touching the generator source
does not regenerate existing generated artifacts, and cases stay green—green on old artifacts.

This scheme's verification therefore uses **forced regeneration** (`rm -rf cases/*/generated`) rather than relying on incremental builds.
The root fix is adding `AddCpuCase.cmake` to that command's `DEPENDS`. This is a pre-existing issue (not introduced by this scheme), recorded per coding red line
item 7 without fixing it in passing.

## Compatibility Check

- **Unpinned callers** (production, and the vast majority of lit/UT): completely unaffected, with artifacts verbatim unchanged.
- **Pinned callers**: must also set `AF_MLIR_ENABLE_PLAN_PINNING=1` or the build hard-fails. **This is deliberate
  incompatibility**—alternative A (silent ignore) is compatible but manufactures fake green. See functional requirement 2's argument.
- **In-repo callers fully synced**: verified with `grep -rn "AF_MLIR_PINNED"`. The CPU E2E's 21 registrations are covered at the scaffold in one place,
  the NPU E2E's two harnesses carry it themselves, and document command lines are supplemented one by one.
- **Out-of-repo personal scripts**: surface as build failures with fix hints, never silently changing the tested object.
- No impact on installation directories, dynamic libraries, Python packages, script arguments, configuration files, or artifact naming.
- No impact on historical artifacts: pinning only affects the build-time candidate set, with no persisted format.

## Test Design

### Test Boundary

**Entries**: `ReadMlirCodegenOptions` (UT, with the environment controlled through `mlir::test::ScopedEnvVar`); `RunMlirCodegen`
(UT, through the `BuildValidFusedScheduleResult` fixture); and the CPU E2E generator command line (build logs).

**Exits**: `MlirCodegenOptions::{pinned_plan_id, pinned_template_id, option_error}`;
`MlirCodegenStatus`; and the generated sources.

**Stubbing**: none. The tested function reads environment variables only, and the existing `ScopedEnvVar` fixture is all that is needed.

### Test Case Design

| Test category | Key test items | Test method | Case type |
|----------|------------|----------|----------|
| Function | T1: Gate off + no pins ⇒ both optionals empty and `option_error` empty (the production path) | `PlanPinningIsOffByDefaultAndRejectsPinsWhenOff` | UT |
| Function | T2: Gate on + plan set ⇒ parsing effective, no error | The same case's last segment; `ReadsPinnedPlanId`, `PinnedExistingPlanSucceeds` | UT |
| Exception | T3: Gate off + plan set ⇒ non-empty `option_error`, empty optional | Same as T1's case | UT |
| Exception | T4: Gate off + template set ⇒ same error | Same as T1's case | UT |
| Exception | T5: Gate value `"true"` ⇒ not on. With pins set, still errors (the criterion accepts only `"1"`) | Same as T1's case | UT |
| Exception | T6: Gate on + pinning a nonexistent plan / illegal value ⇒ still errors per the existing path | `PinnedMissingPlanOrInvalidValueFails` (with the gate added, otherwise fake green) | UT |
| Performance | T7: Build duration | Not measured separately: the change is one `getenv` with no measurable increment | Manual judgment |
| Compatibility | T8: Unpinned production-path artifacts verbatim unchanged | Full lit (44 cases) + `check-ut` | ST |
| Cross-feature | T9: The three templates' pinned E2E still pass with the gate on | After forced regeneration, build and run the 9 pinned reduce E2E cases one by one, covering RCommon/RCore/AllLoad × AR/RA/ARA/ARAR + template pinning | E2E |
| Cross-feature | T10: The CPU E2E's actual command line really carries the gate | Check the build logs after `rm -rf cases/*/generated` | ST |

### Test Commands

```bash
# Inside the container (autofuse/mlir/scripts/enter_dev_container.sh)
clang-format -i autofuse/mlir/bridge/CodegenOrchestration/CodegenOrchestration.{h,cpp} \
                autofuse/mlir/test/ut/bridge/CodegenOrchestrationTest.cpp
cmake --build /workspace/build --target check-ut -j 8
cmake --build /workspace/build --target check-lit -j 8

# T9 / T10: forced regeneration (the CPU E2E's generated artifacts do not depend on AddCpuCase.cmake, see 'Known Imperfection')
rm -rf /workspace/build/autofuse/mlir/test/e2e/cpu/cases/*/generated
cmake --build /workspace/build --target check-e2e-cpu -j 8
```

Expectation: `check-ut` all green (including the new case); `check-lit` all green with verbatim unchanged output; and the regenerated generator command line containing
`AF_ENABLE_MLIR_CODEGEN=1 AF_MLIR_ENABLE_PLAN_PINNING=1 AF_MLIR_PINNED_PLAN_ID=<n>`.

## Acceptance Criteria

1. The new UT `PlanPinningIsOffByDefaultAndRejectsPinsWhenOff` covers T1, T3, T4, T5, and T2 (last segment).
   — **Done** (2026-10-02).
2. The three existing pinned UTs add explicit gates, eliminating `PinnedMissingPlanOrInvalidValueFails`'s fake green.
   — **Done**.
3. `check-ut` fully passes. — **Done**: 84/84.
4. After the CPU E2E forced regeneration, the generator's actual command line contains `AF_MLIR_ENABLE_PLAN_PINNING=1`.
   — **Done**: 25 cases regenerated and passing their generator tests, with the command line confirmed in the build logs.
5. The 9 pinned reduce E2E cases (RCommon/RCore/AllLoad × AR/RA/ARA/ARAR, including one pinned template) pass one by one.
   — **Done**: `load_sum_store_16x32`, `..._ra_37x17`, `..._ra_agap_64x8x5`, `..._arar`,
   `..._allload_17x32`, `..._allload_ara_4x32x8`, `..._rcore_ar_8x1024`, `..._rcore_ra_1024x8`, and
   `load_neg_sum_store_arar_case3` all PASS.
6. All in-repo `AF_MLIR_PINNED` call sites checked one by one with the gate added (including design documents' executable command lines). — **Done**.
7. The changed C++ files pass `clang-format -i`. — **Done**: clang-format 18.1.8 with no changes.
8. This document merges with the code, and three outdated statements in the `2026-09-28` design about '`AF_MLIR_PINNED_PLAN_ID` behavior unchanged' are updated.
   — With this commit.

### Design Document Check Results

- [x] Cross-feature impact: Checked item by item against `cross_feature_check.md`, with conclusions in the 'Cross-Feature Impact' section. The four applicable items are
  Autofuse Codegen/Backend (option parsing), build and packaging (CMake within the test directory), tests and coverage (1 new + 3 modified UTs), and
  compatibility (pinned callers need the gate). The other six are not applicable with reasons given.
- [x] Coding red lines: Checked item by item per `编码红线.md`'s 7 general + 12 Graph-autofusion items, with conclusions in the 'Security Check' section.
  No violations. Per item 7, one **not-fixed-with-this-scheme** pre-existing defect is recorded (the CPU E2E generated artifacts do not depend on
  `AddCpuCase.cmake`, so changing the generator's environment variables does not trigger regeneration).
- [x] Test design: Adds the UT `PlanPinningIsOffByDefaultAndRejectsPinsWhenOff` (covering on/off × pin set/not set ×
  values `"1"`/`"true"`); 3 existing pinned UTs add explicit gates, among which `PinnedMissingPlanOrInvalidValueFails` would previously
  degrade into fake green. ST is covered by full lit + CPU E2E forced regeneration, and E2E by the 9 pinned reduce cases covering the three templates.
- [x] Performance evaluation: One more `getenv` + one short string comparison per codegen, with no measurable increment. Device-side generated code unchanged verbatim.
  New logs only on the misuse path, reusing the existing `GELOGW` site. See the 'Performance' section.

# Alternative Schemes (Not Adopted)

**A: Gate off with pins set ⇒ silent ignore.** Simpler to implement and 'compatible' with out-of-repo scripts. Not adopted, per functional requirement 2: what is ignored
is not one setting but the acceptance premises of three design documents—cases stay green while the tested object quietly becomes the candidate ATT picked.
Prefer hard-failing misuse at build time.

**B: Delete the pinning capability entirely.** It is still the only means of singling out one template for numerical acceptance today (the `2026-09-27` RCore and
`2026-10-01` AllLoad both rely on it), and deleting it leaves no replacement. This scheme keeps the capability and tightens the entry.

**C: Change the pin key from positional indexes to template types.** More worthwhile—the plan index is **shape-dependent** (the same
`AF_MLIR_PINNED_PLAN_ID=3` points to different templates on different shapes, and `reduce_template_matrix.py` once mistakenly treated it as an invariant),
while `ReduceTemplateType` (kCommon/kRCore/kAllLoad) is recognizable on the MLIR side
(AllLoad surfaced by `is_reduce_mem_reuse`, RCore by the two-stage structure). But that is **changing the key**, a different matter from 'should this capability
default to on', with a much larger scope (touching all pinned registrations and harnesses). Not mixed in this round.

**D: Make it a CMake option or a Python kwarg.** The user explicitly chose the environment variable form. The environment variable is isomorphic to the two variables it gates
and to `AF_ENABLE_MLIR_CODEGEN`. A CMake option cannot be distinguished at runtime, and a Python kwarg would touch the binding layer's exported surface.
