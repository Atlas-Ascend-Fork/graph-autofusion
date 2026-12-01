# Autofuse MLIR Architecture and Build Refactoring Design

> Status: Completed
> Date: 2026-08-06
> Status re-check date: 2026-08-06
> Document type: Architecture design and refactoring record

> Code consistency: `AFIRSymbolicSupport → AFIRDialect → AFIRTransforms`, a single `AFIRToAscendC` target,
> `AfirBuilder` not depending on transforms, Queue demo isolation, explicit `af-opt` dependencies, a single complete MLIR UT entry, and
> incremental reuse of the top-level `build` have all landed; this document has been synchronized with the current `design/development/guides` document structure.

# Introduction

## Purpose

This document records the architecture, module boundaries, dependency rules, and verification results after refactoring the `autofuse/mlir` directory and the CMake build scheme, focusing on
why the Support, IR, Transforms, cross-dialect Conversion, and demo of AFIR must be layered, and how these boundaries improve reuse,
incremental builds, linking, testing, and later schedule pass migration.

The target readers include developers and maintainers of the AFIR dialect, the Schedule → AFIR bridge, AFIR → AscendC lowering, the MLIR toolchain, and the build system. This document explains the current directory ownership and dependency directions; the follow-up design of the complete AFIR → AscendC pipeline is in
[AFIR → AscendC Pass Pipeline Design](2026-08-05-afir-to-ascendc-pass-pipeline-design_en.md).

## Scope

This design includes:

- layering `mlir/dialect/AFIR` into `Support`, `IR`, and `Transforms`;
- re-assigning the responsibilities of symbolic expressions, `SymbolicEvalOp`, IR builder helpers, and symbolic passes;
- converging `mlir/conversion/AFIRToAscendC` into a single official conversion target;
- moving `AFIRToAscendCQueue` from the official conversion to `mlir/demo`;
- removing the wrong dependency of `AfirBuilder` on the transforms library;
- changing `af-opt` to explicitly register dialects/passes and link only the libraries actually used;
- using a single complete entry for MLIR UTs and covering the Schedule → AFIR bridge;
- reusing the top-level `build` for the CLion MLIR-UT Profile and command-line tests;
- converging the temporary directories and dependency validation boundaries of static check scripts;
- organizing `mlir/docs` into `design`, `development`, and `guides` with an added index.

This design does not include:

- implementing the not-yet-completed generic AFIR → AscendC conversion patterns;
- migrating schedule passes that have not entered MLIR yet;
- changing AFIR textual IR names, existing symbolic pass CLIs, or the product public API/ABI;
- changing SuperKernel, runtime, packaging artifacts, or device-side execution logic;
- pre-creating empty `Schedule`, `Analysis`, or other directories for future modules.

# Overall Description

## Software Overview

### Project Introduction

The Autofuse MLIR path constructs upstream scheduling results into AFIR and progressively converts them into the AscendC/EmitAsc dialects provided by PyAsc,
finally generating AscendC code. Before the refactoring, dialect definitions, symbolic expressions, symbolic transforms, multiple conversion passes, and the demo
were scattered across directories named by origin or by a single pass, and CMake targets stuck too closely to single files, resulting in unclear responsibilities and dependency directions.

After the refactoring, directories are organized by MLIR semantic responsibilities, not by "one pass per directory and one CMake target". Official code and demo
are separated, and pure algorithms, IR definitions, in-dialect transformations, and cross-dialect lowering form one-way dependencies.

### Product Environment

- AFIR IR and passes are based on the project's fixed-version LLVM/MLIR;
- AFIR → AscendC conversion and the demo depend on the AscendC/EmitAsc dialects of PyAsc;
- The symbolic expression implementation reuses Boost and SymEngine, but its public interfaces do not expose MLIR types;
- `af-opt` is a development and LIT testing tool and does not enter the default product APIs;
- This change adds no CANN runtime/aclrt/AscendC API calls and does not change the run package or wheel content.

## Software Functions

The refactored architecture provides the following capabilities:

1. Expressing AFIR module responsibilities and code ownership with stable directories;
2. Expressing real dependencies with component-level CMake targets, instead of creating a target per pass;
3. Allowing consumers that do not need the pass manager to link only AFIR IR;
4. Isolating the official AFIR → AscendC lowering from the temporary Queue demo;
5. Making `af-opt` register and link only the dialects and passes actually used;
6. Providing a clear, non-over-designed landing place for later schedule passes;
7. Distinguishing long-term designs, phase development records, and current usage guides through the document index.

## Design Constraints

- The AFIR dialect core must not depend on AscendC, EmitAsc, or the official conversion;
- IR builder helpers may depend on AFIR IR, but must not depend on pass libraries in order to create IR;
- AFIR in-dialect optimizations go into `AFIR/Transforms`, and cross-dialect lowering goes into `conversion`;
- The demo must not serve as a fallback or dependency source of the official conversion;
- Multiple cohesive passes share one component-level library target, and targets are not split by pass count;
- CMake dependencies must be explicit and acyclic; a target directly using a library's APIs should declare the direct dependency;
- `af-opt` registers only the dialects/passes actually needed, and does not pull in the full set through the global MLIR library property;
- `check-autofuse-mlir` is the only complete MLIR UT aggregation entry, and no another fast entry is added for first-build duration;
- Debug and Release must not share a CMake cache; identical Release configurations may reuse the same build directory;
- One-shot check directories use the system temporary directory, and `.artifacts` in the repository keeps only reusable artifacts and concurrency locks;
- Build commands must limit parallelism to `-j 8`;
- No directories or abstractions without implementation code are pre-created.

## Assumptions and Dependencies

- AFIR textual IR names and existing pass CLIs were already used by tests before this refactoring;
- `AFIRToAscendCQueue` is still used only for migration demonstration, to be deleted after the official pipeline acceptance;
- Later schedule modules mainly perform in-dialect optimizations on AFIR ops, so they are placed directly in `AFIR/Transforms` initially;
- If a category of transforms files grows significantly in the future, sub-directories may be added within `Transforms` by topic, while continuing to share
  the `AFIRTransforms` target, unless independent reuse or dependency isolation needs arise;
- Command-line MLIR UTs reuse the top-level `/workspace/build` in the container, corresponding to `build` under the repository root on the host;
- CLion keeps an independent Debug Profile, and the Release `MLIR-UT` Profile shares the same top-level build directory with the command line;
- The link parameters and durations recorded here come from a local Debug + coverage build, serving only as a relative baseline, with no cross-machine absolute consistency promised.

# Requirement Analysis and Design

## Overall Description

### Directory Architecture After Refactoring

```text
mlir/
├── bridge/
│   └── AfirBuilder/                 # scheduling DTO → AFIR IR, depending only on AFIRDialect
├── dialect/AFIR/
│   ├── Support/                     # symbolic expression capability without MLIR dependency
│   ├── IR/
│   │   ├── Ops/                     # .td and custom implementations of AFIR ops
│   │   ├── AFIRDialect.*            # dialect definition
│   │   ├── AFIRAttrs.td             # attributes
│   │   ├── AFIREnums.td             # enums
│   │   ├── AFIROps.td               # op aggregation entry
│   │   └── SymbolicBuilder.*         # helper constructing AFIR symbolic IR
│   └── Transforms/
│       ├── Passes.h                 # declarations of AFIR in-dialect passes
│       └── Symbolic/                 # symbolic simplify/safety/lowering passes
├── conversion/
│   └── AFIRToAscendC/               # official cross-dialect lowering, sharing one target
├── demo/
│   └── AFIRToAscendCQueue/          # the Queue lowering demo to be retired
├── tools/
│   └── af-opt/                      # explicitly registers the dialects/passes required by the project
└── docs/
    ├── design/                      # architecture, component, and long-term migration designs
    ├── development/                 # requirements, bugfixes, refactoring, and implementation summaries
    └── guides/                      # operation manuals and reference material
```

```mermaid
flowchart LR
    Schedule["Upstream ScheduledResult"] --> Bridge["bridge/AfirBuilder<br/>constructs AFIR"]

    subgraph AFIR["dialect/AFIR"]
        Support["Support<br/>pure symbolic expressions"]
        IR["IR<br/>Dialect / Attr / Op / Builder"]
        Transforms["Transforms<br/>AFIR in-dialect optimization"]
        Support --> IR
        IR --> Transforms
    end

    Bridge --> IR
    Transforms --> Conversion["conversion/AFIRToAscendC<br/>cross-dialect lowering"]
    Conversion --> PyAsc["AscendC / EmitAsc IR"]
    PyAsc --> Codegen["AscendC source code"]

    Demo["demo/AFIRToAscendCQueue<br/>temporary comparison path"] -. independent, to be retired .-> PyAsc
```

Solid lines in the diagram represent the official responsibility flow. The Queue demo is kept as a temporary comparison entry, but is not part of the official conversion pipeline, and must not be
depended on by the official implementation or used as a silent fallback.

### CMake Dependency Architecture

Arrows in the following diagram mean "the consumer depends on the provider". Dependencies converge top-down to the base layer, and no base layer may point back to passes or the backend.

```mermaid
flowchart TD
    afopt["af-opt"] --> transforms["AFIRTransforms"]
    afopt --> conversion["AFIRToAscendC"]
    afopt --> demo["AFIRToAscendCQueue<br/>(demo target)"]
    afopt --> mlirUsed["explicit MLIR / PyAsc libraries"]

    builder["AfirBuilder"] --> dialect["AFIRDialect"]
    transforms --> dialect
    transforms --> support["AFIRSymbolicSupport"]
    conversion --> dialect
    conversion --> ascend["MLIR AscendC / EmitAsc / SCF etc."]
    demo --> dialect
    demo --> ascend
    dialect --> support
    dialect --> mlirCore["MLIR IR / Support / Interfaces"]

    support --> symengine["SymEngine / Boost"]
```

The core dependency chain is:

```text
AFIRSymbolicSupport → AFIRDialect → AFIRTransforms
                           ↑
                       AfirBuilder
```

Arrows here mean "used by the upper layer". `AfirBuilder` and transforms are parallel consumers; the bridge no longer depends on the whole transforms library
just to call an IR construction helper.

### Build and Verification Entries

```mermaid
flowchart TD
    Script["run_autofuse_test.sh<br/>-u -m mlir -j 8"] --> Build["/workspace/build<br/>Release CMake cache"]
    CLion["CLion MLIR-UT Profile"] --> Build
    Build --> Check["check-autofuse-mlir"]
    Check --> SupportUT["AFIRSymbolicSupportTest"]
    Check --> SymbolicUT["AFIRSymbolicTest"]
    Check --> BridgeUT["ScheduleToAfirTest"]
    Check --> Lit["MLIR LIT"]

    Debug["CLion Debug-Docker"] --> DebugBuild["/workspace/build-clion<br/>Debug CMake cache"]
```

The command line and the CLion `MLIR-UT` Profile share `build` only when the compiler, generator, Build Type, and CMake options are identical.
`Debug-Docker` stays independent, and CLion and the command line must not write the same CMake build directory at the same time.

## Functional Requirements

### Functional Requirement 1: Establish the Internal Layering of AFIR

1. Introduction

   Classify pure algorithms, AFIR IR definitions, and AFIR in-dialect passes into `Support`, `IR`, and `Transforms` respectively.

2. Input

   Source and TableGen files previously scattered in `mlir/symbolic`, `AFIR/Core`, `AFIR/Ops/Basic`, `AFIR/Ops/Adv`, and
   `AFIR/Ops/Symbolic`.

3. Processing

   Determine ownership by "whether MLIR is depended on, whether IR is defined/constructed, and whether IR is traversed and rewritten", update include paths and CMake dependencies,
   and keep IR names and pass behavior unchanged.

4. Output

   Three targets with clear responsibilities: `AFIRSymbolicSupport`, `AFIRDialect`, and `AFIRTransforms`.

### Functional Requirement 2: Converge the Official Conversion and Isolate the Demo

1. Introduction

   Converge the official AFIR → AscendC related passes into one directory and one `AFIRToAscendC` library, and move the Queue demo to
   `mlir/demo`.

2. Input

   The previously independent `AFIRLoopGenerate`, `AFIRTemplateFunctionSignature`, `conversion/Support`, the legacy minimal
   `AFIRToAscendC`, and the `AFIRToAscendCQueue` directories.

3. Processing

   Compile the ABI, function signature, and loop generation as one official lowering component; delete the legacy minimal lowering pass with no product users; keep the Queue demo CLI for migration comparison, but forbid official code from depending on it.

4. Output

   The official directory contains only `conversion/AFIRToAscendC`, currently including `AFIRLoopGenerate`,
   `AFIRTemplateFunctionSignature`, and `AscendCKernelABI`; the demo is located in `demo/AFIRToAscendCQueue`.

### Functional Requirement 3: Streamline af-opt Dependencies

1. Introduction

   `af-opt` explicitly registers the dialects, extensions, and passes actually used by the project, and links the corresponding libraries explicitly.

2. Input

   The previously broad transitive dependencies aggregated through global `MLIR_DIALECT_LIBS`, `MLIR_CONVERSION_LIBS`, `MLIR_EXTENSION_LIBS`, and
   `MLIRMlirOptMain`.

3. Processing

   Use `MLIROptLib`, explicitly insert dialects and register passes in `main.cpp`; CMake lists only actual dependencies.

4. Output

   `af-opt` keeps working, link parameters converge significantly, and dependency changes when adding or removing dialects/passes become reviewable.

### Functional Requirement 4: Establish the Documentation Information Architecture

1. Introduction

   Separate current designs, development rules, reference data, and historical migration records, and provide a unified index.

2. Input

   Documents previously laid flat in the `mlir/docs` root, `development`, and `migration`.

3. Processing

   Architecture and long-term migration schemes go into `design`, concrete wave records go into `development`, and daily rules and reference material go into
   `guides`; in-repo references are updated in sync.

4. Output

   `mlir/docs/README.md` becomes the unified entry, without producing compatibility copies with duplicated content.

### Functional Requirement 5: Converge the Development Build and Dependency Checks

1. Introduction

   Provide one complete MLIR UT entry, and let the IDE and the command line reuse incremental build results when configurations match; meanwhile avoid static checks
   faking a full LLVM/MLIR build system to validate a single dependency.

2. Input

   The original aggregation entry missed `ScheduleToAfirTest`; adding an `mlir-fast` entry was once discussed; the PyAsc check entered the full
   AFIR CMake through a fake LLVM, so every newly used MLIR CMake API required extending the fake; the two check scripts depended on a pre-existing `.artifacts`.

3. Processing

   Include `check-schedule-to-afir` in `check-autofuse-mlir`, keeping `-u -m mlir` as the single entry. Build the complete dependencies the first time,
   and let the top-level `build` reuse incrementally afterwards. The PyAsc script checks only the submodule, the fixed commit, patch application/export, and the CMake
   integration declaration; the real LLVM/PyAsc/AFIR configuration is validated by the full MLIR UT. One-shot directories switch to `${TMPDIR:-/tmp}`, and only the repository-level
   concurrency lock is created under `.artifacts/locks` on demand.

4. Output

   Users only need to remember one complete MLIR UT command; the CLion `MLIR-UT` Profile can reuse the same build tree; without LLVM/MLIR, CMake directly prompts to use the development container or install the dependencies, no longer substituting a fake AFIR configuration for real integration validation.

## Architecture Benefits

### 1. Dependency Directions Align with Semantic Responsibilities

`SymbolicExpression` provides only parsing, simplification, and serialization, and its public headers contain no MLIR types, so it goes into `Support`.
This way it can be reused directly by pure C++ UTs or other non-pass code, without being forced to introduce `MLIRPass`, dialect registration, or
transforms dependencies.

`SymbolicEvalOp` is an AFIR op, and its definition, verifier, and custom implementation belong to `IR/Ops`. It is not a symbolic pass,
and should not be placed in a standalone top-level "symbolic subsystem" directory.

`materializeSymbolicExpr` receives `OpBuilder`, `ExprAttr`, and SSA `Value`s, and finally creates `afir.symbolic_eval`. It only
constructs a piece of AFIR IR at the call site, does not traverse operations, holds no pass state, and registers no CLI, so it is an IR builder helper,
not a transform. After it is placed in `AFIR/IR/SymbolicBuilder.*`, `AfirBuilder` needs to link only `AFIRDialect`; before the refactoring, calling this helper required linking the whole symbolic transforms library, which additionally brought in
`MLIRPass`, the Arith/Index/Math dialects,
and generic transforms, with dependency layers mismatching the actual usage.

### 2. Clear Boundary Between In-Dialect Optimization and Cross-Dialect Lowering

`AFIR/Transforms` holds optimizations, canonicalization, and validations whose main inputs and outputs are still in the AFIR semantic domain. Currently they are archived by the Symbolic sub-topic
first; after later schedule modules migrate, as long as a pass mainly optimizes AFIR ops, it is placed flat into `AFIR/Transforms` first.
When files obviously increase, split directories by topic then, without pre-creating empty `Schedule` or `Analysis`.

`conversion/AFIRToAscendC` holds ABI preparation, loop materialization, and cross-dialect lowering that depend on AscendC/EmitAsc.
This guarantees that `AFIRDialect` does not depend on the backend in reverse, and lets other future backends reuse AFIR IR and transforms.

### 3. CMake Targets Express Components, Not File Counts

A pass is usually just one implementation unit of the same pipeline and does not naturally need an independent library. Splitting targets per pass increases
CMake configuration, include/link declarations, and static library arguments, and easily puts shared helpers into a vague `Support` target.

After the refactoring:

- Multiple AFIR in-dialect passes are compiled uniformly into `AFIRTransforms`;
- Multiple AFIR → AscendC passes are compiled uniformly into `AFIRToAscendC`;
- Each `.cpp` is still compiled incrementally and independently by the build system, so modifying one pass does not recompile all unaffected `.cpp` files in the same target;
- After a library archive is updated, final consumers may still need relinking. Target merging reduces target and link graph complexity, and does not promise
  "no linking is ever needed after modifying a pass".

Only when a group of passes has independent consumers, different dependency sets, different delivery boundaries, or obvious parallel build benefits should targets be split again.

### 4. The Bridge Becomes a Backend-Neutral IR Construction Layer

The task of `AfirBuilder` is to construct a neutral schedule DTO into a valid AFIR module. It needs AFIR ops, attributes, and builder
helpers, but is not responsible for running symbolic transforms, and should not know AscendC lowering. After removing `AfirBuilder →
AFIRTransforms`, the link closure of the bridge is smaller, its responsibilities are easier to unit test, and future dialect dependencies added by transforms will not
accidentally expand the dependencies of the codegen bridge.

### 5. Official Implementation and Demo Lifecycles Are Visible

Both the name and implementation of `AFIRToAscendCQueue` carry specific demo assumptions. Placing it in `conversion` would make maintainers think it is part of the official
lowering, and might keep stacking product features on the demo. After moving to `demo`, the official pipeline can evolve only in
`conversion/AFIRToAscendC`; the demo keeps its comparison value, but its to-be-deleted status is clearly visible in both the directory and CMake.

### 6. af-opt Dependencies Are Reviewable and Trimmable

Globally aggregating MLIR dialect/conversion libraries mistakes "libraries present in the current build graph" for "libraries actually used by af-opt",
so any new subdirectory could quietly expand the link closure. An explicit registry and an explicit library list map tool capabilities to build dependencies
one to one, reducing accidental transitive dependencies; missing registration or linking is exposed directly at development time, instead of relying on symbols brought in by other libraries by chance.

### 7. More Natural Test Boundaries

Pure symbolic expressions are validated by `AFIRSymbolicSupportTest` without creating an MLIRContext; the IR materializer and symbolic
passes are validated by `AFIRSymbolicTest`; the Schedule bridge is validated by `ScheduleToAfirTest`; conversion and the demo can
build LIT/UT separately. All implemented MLIR UTs are aggregated by `check-autofuse-mlir`, avoiding "the entry succeeded but the bridge did not run".
Failures can also be located faster to pure algorithms, IR construction, the bridge, in-dialect transformations, or backend lowering.

### 8. Document Validity Is Easier to Judge

`design` describes the current or target architecture, `development` records concrete waves, and `guides` provides current operations and query entries. Maintainers no longer
need to guess from file dates whether a document is a long-term design or a phase record, and directory categories are not multiplied for a small amount of material.

### 9. Build and Check Costs Match Real Boundaries

The first build of the full UT includes the legacy Autofuse dependencies required by the Schedule bridge, so it takes longer, but later modifications trigger only CMake
incremental compilation. Maintaining `mlir-fast` to save the first wait would add entry choices, CI coverage, and the comprehension cost of "what was actually tested",
with limited benefit, so it is not adopted.

The PyAsc management scripts do not need the AFIR dialect. Entering AFIR previously was only a side effect of the fake wrapper executing `add_subdirectory` on the whole `mlir/CMakeLists.txt`, not a semantic dependency of the PyAsc metadata check. After the refactoring, static checks validate only the management contract, and real compilation
uses real LLVM/MLIR; missing dependencies give explicit installation/path hints. Temporary worktrees are first deregistered through `git worktree remove`,
and then the system temporary directory is deleted, avoiding prunable metadata left behind.

## Non-functional Requirements

### Maintainability

- Directory names express responsibilities, and file names keep the consistent AFIR abbreviation capitalization;
- CMake targets align with component boundaries, avoiding single-pass targets and generic Support targets without clear semantics;
- Pass declarations are exposed uniformly from `AFIR/Transforms/Passes.h` or conversion component headers;
- New code is archived by the responsibility decision table:

| Code nature | Ownership |
|---|---|
| AFIR domain algorithms/data structures without MLIR dependency | `dialect/AFIR/Support` |
| dialects, types, attrs, ops, verifiers, and IR builder helpers | `dialect/AFIR/IR` |
| In-dialect optimizations/validations mainly targeting AFIR ops | `dialect/AFIR/Transforms` |
| Lowering between AFIR and other dialects | `conversion/<Source>To<Target>` |
| Temporary demonstrations and migration comparison paths | `demo` |
| CLI/development tool entries | `tools` |

### Testability

Each layer has independent targets and test entries. Explicit registration in `af-opt` makes single-pass CLI/LIT availability directly checkable; pure Support layer
tests do not depend on MLIR initialization. Developers are exposed only to the complete `check-autofuse-mlir` entry, with CMake internally aggregating Support,
IR/Transforms, the Schedule bridge, and LIT, so callers do not maintain test lists.

### Portability

This change adds no chip, operating system, compiler, or CANN version branches. Only conversion/demo depend on PyAsc AscendC/EmitAsc;
AFIR Support/IR/Transforms keep backend dependency isolation.

### Reliability

This change only adjusts source ownership, build dependencies, and document paths, without changing IR rewrite algorithms, runtime resources, or the concurrency model. Explicit dependencies reduce build instability caused by
link order and accidental transitive dependencies.

### Feature Cross-Impacts

| Scenario | Applicability | Analysis |
|---|---|---|
| SuperKernel Python API | Not applicable | The Python package, option parsing, pytest, and wheels are not modified |
| SuperKernel C++/AOT API | Not applicable | `libascendsk.so`, AOT, device-side RDV, and ABI/API are not modified |
| Autofuse graph optimization | Applicable | The dependency boundary of the Schedule → AFIR bridge converges; ASCIR graphs, fusion passes, data edges, and control edges are not modified |
| Autofuse Codegen/Backend | Applicable | AFIR construction and lowering targets are reorganized; generated IR/code semantics stay unchanged |
| AscendC API / Runtime interaction | Not applicable | No runtime/aclrt/device-side AscendC API calls are added or modified |
| Python/C++ mixed binding | Not applicable | pyautofuse, CPython reference counting, import paths, and exception propagation are not modified |
| Build and packaging | Applicable | CMake targets and `af-opt` linking are adjusted; install/package and the default run package are not modified |
| Testing and coverage | Applicable | The complete entry aggregates Support, IR/Transforms, the Schedule bridge, and LIT; no ST/RDV is added |
| Performance and logging | Applicable | CMake/link closures improve and incremental builds are reused; runtime execution and logs are not modified |
| Compatibility | Applicable | Internal include/target paths change; `-u -m mlir` is kept, and `mlir-fast` is not added |

## Performance

### Compilation Duration

The official conversion converges from multiple independent targets into `AFIRToAscendC`, reducing CMake targets, duplicated link interfaces, and
static library arguments. After removing `MLIRMlirOptMain` and the global MLIR library aggregation from `af-opt`, in the local Debug + coverage build:

| Metric | Before refactoring | After refactoring | Description |
|---|---:|---:|---|
| Number of MLIR static library arguments | about 291 | 71 (61 unique libraries) | Reflects link closure convergence |
| `link.txt` size | about 14 KB | about 3.7 KB | Reflects reduced link command complexity |
| `af-opt` relink observation | 361.61 s | 188.82–221.20 s | Debug + coverage, not a cross-machine benchmark |

The remaining link time mainly comes from the large number of LLVM/MLIR static archives, Debug information, and coverage instrumentation; the project already uses `lld`, so
later optimization should first reduce the actual link closure or adjust the development build configuration, rather than splitting smaller targets per pass.

Incremental build semantics keep standard CMake behavior: modifying a single `.cpp` recompiles only the affected object and then updates its archive; validating the
`AFIRTransforms` target can stop after the library builds successfully. Validating the `af-opt` executable, pass registration, or the final symbol
closure still requires one link.

The first build of the full `check-autofuse-mlir` also compiles the legacy Autofuse libraries that `ScheduleToAfirTest` depends on, so it is
slower than running only symbolic/LIT. This cost occurs only on the first build or when dependencies become invalid; after the command-line script and the CLion `MLIR-UT` Profile
share `/workspace/build`, later verification reuses existing objects/libraries. The Debug Profile uses an independent directory, avoiding large-scale recompilation caused by
Build Type switching.

### Execution Performance

The directory and target refactoring does not change pass algorithms, generated AscendC IR, kernel launches, DataCopy, Queues, or device-side computation,
so there is no runtime performance impact. No default logs are added.

### Memory and Artifact Size

No runtime caches, resident objects, or delivered shared libraries are added. The link inputs of `af-opt` decrease, but its binary size is not an acceptance metric this time.
Document moves do not change package content; locally generated tracker/node_modules, `.artifacts`, and similar artifacts remain excluded by `.gitignore`.
The one-shot directories of static checks are under `${TMPDIR:-/tmp}` and cleaned on exit, adding no repository-resident artifacts.

## API Design

### Added/Modified API Description

This change adds no product public APIs. The internal source and CMake interface changes are as follows:

| Original API/path | New API/path | Compatibility note |
|---|---|---|
| `AFIR/AFIR.h` | `AFIR/IR/AFIR.h` | In-repo includes updated |
| `symbolic/Core/Expression.h` | `AFIR/Support/SymbolicExpression.h` | Type name converged to `Expression`, exposing no MLIR dependency |
| `symbolic/AFIRSymbolic.h` | `AFIR/Transforms/Passes.h` | Pass declarations follow transforms ownership |
| symbolic materializer in the transforms library | `AFIR/IR/SymbolicBuilder.h` | The helper is provided with `AFIRDialect` |
| `AFIRSymbolicCore` | `AFIRSymbolicSupport` | Internal CMake target renamed |
| `AFIRSymbolic` | `AFIRTransforms` | Internal CMake target renamed |
| Multiple conversion pass targets | `AFIRToAscendC` | Component-level target |
| `conversion/AFIRToAscendCQueue` | `demo/AFIRToAscendCQueue` | CLI kept temporarily, explicitly to be retired |

Existing symbolic pass CLIs and AFIR operation textual names are unchanged. The legacy minimal AFIRToAscendC demo pass with no product users
has been deleted and is not a compatibility API; the complete official pipeline will use the new entry defined in a separate design.

### API Checklist

| Check item | Sub-item | Involved | Description |
|---|---|---|---|
| API description | Whether API review is needed | Yes | Internal directory and target boundaries need review |
| API description | Whether supplementary documentation is needed | Yes | This document and `docs/README.md` have been supplemented |
| API compatibility | Whether behavior is compatible | Yes | IR and retained pass behavior are unchanged, and the legacy demo pass without users is deleted |
| API compatibility | Whether ABI/API is compatible | Yes | External SO, Python, script, and configuration ABI/API are not modified |
| API constraints | Whether violations are reported clearly | Not applicable | No runtime/user input APIs are added this time |
| API testing | Whether independent API cases are needed | Yes | Build targets, CLI registration, and existing LIT/UT cover them |

## Software Design

### Key Data Structures

- `Expression`: a pure C++ symbolic expression encapsulated with PImpl, with its lifetime managed by `shared_ptr<const Impl>`;
- `ExprAttr` and `SymbolicEvalOp`: AFIR IR entities managed by the MLIRContext, belonging to `AFIRDialect`;
- `SymbolicBindingMap`: the stable binding table of the IR materializer, using `MapVector` to keep insertion order;
- Pass instances are still managed by the MLIR pass manager, and no global or static mutable state is added this time.

### Key Technologies/Algorithms

No computation algorithm is added this time. The core technical decision is layering by the minimal dependency closure:

1. Domain algorithms whose public APIs contain no MLIR types sink into Support;
2. Code that defines or directly creates AFIR operations goes into IR;
3. Code that needs the pass manager to traverse/rewrite IR goes into Transforms;
4. Code that introduces legalization of target dialects goes into Conversion;
5. CMake targets are split by independent reuse, dependency sets, and delivery boundaries.

### Flow Design

The current main flow is:

```text
ScheduledResult
  → ScheduleToAfir / AfirBuilder
  → AFIR module
  → AFIRTransforms (symbolic and later schedule optimizations as needed)
  → AFIRToAscendC (currently providing ABI/signature/loop basics; the complete pipeline continues to be implemented)
  → AscendC / EmitAsc IR
  → translator / AscendC source
```

Exception handling is still the responsibility of the `FailureOr`, `LogicalResult`, MLIR diagnostics, and `signalPassFailure()` of each builder/pass.
No fallback is added this time; when the official conversion fails, it must not automatically switch to the Queue demo.

### Changes to Submodules

| Submodule | Changes |
|---|---|
| `mlir/dialect/AFIR/Support` | Receives the original pure symbolic expression implementation, forming `AFIRSymbolicSupport` |
| `mlir/dialect/AFIR/IR` | Receives dialect/attrs/enums/ops/verifier and `SymbolicBuilder`, forming `AFIRDialect` |
| `mlir/dialect/AFIR/Transforms` | Receives symbolic passes, forming `AFIRTransforms` |
| `mlir/bridge/AfirBuilder` | Removes the `AFIRTransforms` dependency and consumes only AFIR IR/builder APIs |
| `mlir/conversion/AFIRToAscendC` | Merges ABI, signature, and loop generation, and deletes the legacy minimal pass with no users |
| `mlir/demo/AFIRToAscendCQueue` | Hosts and marks the temporary Queue demo |
| `mlir/tools/af-opt` | Uses `MLIROptLib` and explicitly registers/links the required dialects and passes |
| `mlir/test` | Test paths updated with the new layering, and the complete entry includes `check-schedule-to-afir` |
| `mlir/scripts` | The PyAsc check removes the fake AFIR configuration; one-shot directories use the system temporary directory and worktrees are correctly deregistered |
| `scripts/test/run_autofuse_test.sh` | Keeps `-u -m mlir` as the single entry and reuses the top-level `build` incremental build directory |
| `mlir/docker` | Adds the CLion `MLIR-UT` Profile, aligned with the command-line UT configuration |
| `mlir/docs` | Adds the index and organizes by design/development/guides |

### Error Handling

#### System Errors

Check scripts create one-shot directories with `mktemp` and clean them with `trap`; temporary PyAsc worktrees must first run
`git worktree remove --force`, and then their parent directory is deleted. Repository-level LLVM default path checks are serialized with `.artifacts/locks`,
with lock directories created on demand by scripts and removed on exit. CMake configuration, TableGen, compilation, or linking failures are reported directly, without hiding missing dependencies.

#### API Errors

No user-visible error codes are added. When LLVM/MLIR is missing, CMake prompts to use the Autofuse MLIR development container or install LLVM/MLIR,
and explains how to configure `LLVM_BUILD_DIR`; when PyAsc is missing, it prompts to run the synchronization script. Missing internal includes/targets
fail at compilation or linking; pass input errors are still reported by the original MLIR diagnostics.

## Security Check

- No passwords, tokens, accounts, public network addresses, emails, or real credentials are added;
- No external inputs, array indexes, memory lengths, shape/tiling arithmetic, division, or memory allocation are added;
- No resource lifecycles, asynchronous runtime, aclrt, or AscendC API calls are added;
- Graph nodes, data edges, control edges, and pass rewrite orders are not changed, with no graph rewrite equivalence changes involved;
- No IR generation order depending on unordered containers or pointer addresses is added;
- No high-frequency logs are added;
- Shared library exports, the Python/C++ ABI, and cross-SO static destruction behavior are not modified;
- Both normal and abnormal exit paths of temporary worktrees are explicitly deregistered and cleaned;
- The build still supports incremental mode, and all verification commands are limited to `-j 8`.

Conclusion: this refactoring does not touch any coding red line.

## Compatibility Check

- AFIR dialect names, operation/attribute textual names, and retained pass CLIs are unchanged;
- In-repo C++ includes and CMake target names have been migrated, with no compatibility aliases for legacy internal targets to avoid long-term dual tracks;
- The legacy minimal lowering pass with no product users and its dedicated tests have been deleted;
- The Queue demo CLI is kept temporarily, to be deleted after official pipeline acceptance;
- SuperKernel, pyautofuse, the run package, wheels, installation paths, and the existing `-u -m mlir` script interface are not modified;
- No `mlir-fast` module name is added; the first-build scope of the complete entry expands, which is a test coverage correction;
- The `ENABLE_AUTOFUSE_MLIR=OFF` and `--no-autofuse` paths gain no dependencies from the new MLIR targets;
- In-repo references after document moves are synchronized; long-term migration designs go into `design`, and phase implementation records go into `development`.

## Test Design

### Test Boundary

- Build: validates the complete compile/link closure of the `AFIRTransforms` and `af-opt` targets;
- Support UT: validates pure expression parse/simplify/serialize/error;
- IR/Transforms UT: validates the symbolic materializer and passes;
- Bridge UT: validates the construction from Schedule DTO to AFIR;
- LIT: validates AFIR parse/print, the verifier, symbolic pass CLIs, and conversion basics;
- Dependency scripts: validate LLVM path resolution, the PyAsc submodule/patch workflow, and temporary resource cleanup;
- Static checks: validate that legacy source/CMake paths disappear, document references are valid, and the diff has no whitespace errors.

### Test Case Design

| Test category | Key test item | Test method | Case type |
|---|---|---|---|
| Function | New targets buildable, `af-opt` executable, bridge covered by the complete entry | Targeted build + CLI/LIT | UT/LIT |
| Exception | Invalid symbolic expression inputs, unbound symbols, pass safety checks | gtest + diagnostic check | UT/LIT |
| Performance | `af-opt` link arguments, command size, and relink duration | `link.txt`/time comparison | Manual verification |
| Compatibility | AFIR textual IR and retained CLIs unchanged | Existing LIT | LIT |
| Feature cross-impact | Schedule bridge → AFIR → symbolic transforms | Aggregated bridge/symbolic tests | UT |

### Test Commands

```bash
AF_CANN_VOLUME=cann-volume \
bash autofuse/mlir/scripts/enter_dev_container.sh -- \
bash scripts/test/run_autofuse_test.sh -u -m mlir -j 8

bash autofuse/mlir/scripts/check_llvm_dependency_resolution.sh
bash autofuse/mlir/scripts/check_pyasc_integration.sh
```

After one configuration completes, the same build tree can also be reused in the container or the CLion `MLIR-UT` Profile:

```bash
cmake --build /workspace/build --target AFIRTransforms -j 8
cmake --build /workspace/build --target af-opt -j 8
cmake --build /workspace/build --target check-autofuse-mlir -j 8
```

Verification results completed by this refactoring:

- `AFIRTransforms` builds successfully;
- `af-opt` builds and links successfully;
- `AFIRSymbolicSupportTest`: 16/16 passed;
- `AFIRSymbolicTest`: 5/5 passed;
- `ScheduleToAfirTest`: 2/2 passed, and included in the `check-autofuse-mlir` aggregation dependencies;
- MLIR LIT: 19/19 passed;
- All symbolic pass CLIs are usable;
- `git diff HEAD --check` passes;
- The legacy source/CMake path checks pass;
- Only the Queue demo keeps its existing `DenseMap` initialization warning, with no new warnings from this change.

This round completed CMake re-configuration and incremental builds in the same top-level `build`, and the complete aggregation entry, the three GTest groups, and LIT were all verified.

## Acceptance Criteria

- `AFIR` forms the three layers of `Support`, `IR`, and `Transforms`, with dependencies one-way and acyclic;
- `materializeSymbolicExpr` is provided with `AFIRDialect`, and `AfirBuilder` does not depend on `AFIRTransforms`;
- The official AFIR → AscendC code has only one `AFIRToAscendC` target, without splitting targets per pass;
- The Queue demo is located in `mlir/demo`, and the official conversion does not depend on or fall back to the demo;
- `af-opt` does not link `MLIRMlirOptMain` and does not use global MLIR library aggregation;
- `check-autofuse-mlir` aggregates Support, IR/Transforms, the Schedule bridge, and LIT, without maintaining an `mlir-fast` branch entry;
- The CLion `MLIR-UT` and command-line UTs can safely reuse the top-level `build`, and the Debug Profile stays independent;
- The PyAsc static check does not enter the AFIR dialect, and real integration is validated by the full MLIR build;
- One-shot check directories need no repository pre-creation, and temporary worktrees leave no Git metadata;
- Build, full UTs, LIT, and pass CLI validation pass under the new directories;
- AFIR textual IR, retained CLIs, and the product API/ABI are unchanged;
- Designs, development records, and guides are accessible from the unified entry `mlir/docs/README.md`;
- No valid references pointing to pre-move document paths remain in the repository;
- No unrelated source refactoring, and no temporary build/test artifacts enter the repository.

### Design Document Check Results

- [x] Cross-feature impacts: checked per `cross_feature_check.md` for SuperKernel, Autofuse optimize/codegen,
  AscendC/runtime, Python/C++ APIs, build packaging, testing, and compatibility scenarios.
- [x] Coding red lines: sensitive information, external inputs, resource lifecycles, ABI/API, graph rewrite determinism, runtime/AscendC
  constraints, and incremental build requirements have been checked, with no violations.
- [x] Test design: Support UT, IR/Transforms UT, Schedule bridge UT, MLIR LIT, target builds, CLI registration,
  dependency scripts, and static path checks are covered.
- [x] Performance evaluation: CMake target convergence, the `af-opt` link closure, the first full build cost, top-level `build` incremental reuse,
  and the no-runtime-impact conclusion are recorded.
