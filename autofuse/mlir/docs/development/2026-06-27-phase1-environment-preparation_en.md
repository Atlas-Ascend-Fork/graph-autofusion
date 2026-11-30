# Phase 1 MLIR Environment Preparation Implementation Summary

> Status: Completed (2026-07-04)
> Initial design date: 2026-06-27
> Implementation completion date: 2026-07-04
> Document type: Phase development and implementation summary
> Status review date: 2026-08-06

> Code consistency: The current repository keeps `ENABLE_AUTOFUSE_MLIR`, explicit LLVM/MLIR dependencies, the official PyAsc + patchset,
> `af-opt`, `check-autofuse-mlir`, environment/sync scripts, and the op inventory. The `AF_MLIR_CODEGEN`,
> `af_mlir_diff.py`, `freeze_codegen_baseline.py`, and standalone verification matrix from the original detailed plan are not kept as current capabilities and are explicitly excluded in this document.

# Introduction

## Purpose

This document merges and replaces the original 'Phase 1 Environment Preparation Work Plan' and 'Phase 1 Environment Preparation Detailed Development Plan', recording the finally retained scope, key decisions, landing results, verification conclusions, and remaining issues when Autofuse
integrated the LLVM/MLIR and PyAsc infrastructure.

This document describes only the completed Phase 1 environment and engineering foundation. It no longer keeps per-task execution scripts, the full text of independently maintained guides, or tool drafts that did not enter
the current repository. The later Codegen, ATT, and Schedule migration plans are in the topic designs under `docs/design`.

## Scope

This phase includes:

- The default-off Autofuse MLIR build capability;
- Explicit LLVM/MLIR dependency resolution and the Docker build verification environment;
- Official PyAsc submodule and in-repo patchset management;
- The minimal `af-opt`, MLIR LIT, and dependency static checks;
- The PyAsc AscendC op inventory;
- The compatibility wrapper of the existing `ascir_tool` and environment information collection.

This phase does not include:

- Replacing the default Codegen path with MLIR;
- Implementing the `AF_MLIR_CODEGEN=off|on|compare` runtime routing;
- Implementing a complete legacy/MLIR manifest diff or baseline freezing system;
- Modifying SuperKernel, runtime, or the product-facing APIs/ABI;
- Installing `af-opt`, LLVM, MLIR, or the PyAsc runtime into the default run package.

# Overall Description

## Software Overview

### Project Introduction

The goal of Phase 1 is not to deliver a new MLIR Codegen, but to establish, without affecting the default Autofuse build and run paths, the optional engineering foundation needed for the later
AFIR, Codegen, ATT, and Schedule migrations. The core principle is 'separating build capability from business switching':
`ENABLE_AUTOFUSE_MLIR` only controls whether MLIR-related targets are built, and does not change the default business path.

### Product Environment Introduction

- The default product build does not require LLVM/MLIR/PyAsc;
- The MLIR development build depends on the project-pinned LLVM/MLIR and PyAsc versions;
- The CANN Toolkit is not baked into the LLVM development image, and is provided through host mounting or environment injection;
- Docker/Linux is used for building and testing, and the real NPU environment for device verification;
- `af-opt`, the environment manifest, and the coverage inventory are development assets, not product runtime APIs.

## Software Functions

Phase 1 finally formed the following capabilities:

1. When `ENABLE_AUTOFUSE_MLIR=OFF`, LLVM/MLIR/PyAsc are not resolved;
2. When `ENABLE_AUTOFUSE_MLIR=ON`, LLVM/MLIR is discovered through explicit paths, and the official PyAsc is integrated;
3. Scripts are provided for the development container, dependency preparation, environment collection, and PyAsc syncing;
4. The `af-opt` and `check-autofuse-mlir` development verification entries are provided;
5. PyAsc AscendC op coverage/inventory queries are provided;
6. The semantics of `--no-autofuse`, the default package, and the existing `ascir_tool` stay unchanged.

## Design Constraints

- `ENABLE_AUTOFUSE_MLIR` must default to `OFF`;
- `--no-autofuse` continues to mean skipping the whole Autofuse and is not reused as the MLIR switch;
- Dependency preparation must be explicit. Implicit network downloads or silent LLVM builds are not allowed;
- PyAsc must come from a pinned commit of the official repository, and Autofuse modifications are maintained through the in-repo patchset;
- LLVM/PyAsc/CANN versions and ABI must be traceable;
- The default run package must not install MLIR development tools or the LLVM/MLIR/PyAsc runtime;
- All build commands limit parallelism, preferring `-j 8`;
- Generated code, coverage, profiling, `kernel_meta`, and environment artifacts must not enter the repository.

## Assumptions and Dependencies

- The default Autofuse build still uses the legacy path as the compatibility baseline;
- Prebuilt LLVM/MLIR artifacts must match the project compiler and the `_GLIBCXX_USE_CXX11_ABI` configuration;
- The CANN environment is provided through `ASCEND_HOME_PATH` or development container mounting;
- Later business migrations proceed through independent designs and are not auto-enabled by the Phase 1 environment switch;
- 'Closed' in this document means the environment foundation scope is closed, not that all legacy NPU/CANN compatibility issues are resolved.

# Requirement Analysis and Design

## Overall Introduction

Phase 1 concentrates MLIR capabilities in `autofuse/mlir`, wiring only what is necessary at the top-level build entry:

```text
build.sh / autofuse/CMakeLists.txt
  └─ ENABLE_AUTOFUSE_MLIR=ON
      └─ mlir/cmake/AutofuseMlirDeps.cmake
          ├─ LLVM/MLIR config
          ├─ externals/pyasc + patches/pyasc
          ├─ tools/af-opt
          ├─ tools/af-mlir-tools
          └─ test/check-autofuse-mlir
```

When default-off, the MLIR subproject returns at the entry and does not propagate LLVM/MLIR targets into the legacy build graph.

## Functional Requirements

### Functional Requirement 1: Keep the Optional Build Boundary

1. Introduction

   Control whether the Autofuse MLIR capabilities enter the build graph through an independent switch.

2. Input

   The `BUILD_AUTOFUSE`, `ENABLE_AUTOFUSE_MLIR`, `--no-autofuse`, and `--enable-mlir` build options.

3. Processing

   Skip MLIR dependency resolution when default-off. After explicitly enabling, load LLVM/MLIR/PyAsc and build the project MLIR targets.

4. Output

   The default build has no new LLVM dependencies; the development build gains `af-opt`, AFIR libraries, and the MLIR test entries.

### Functional Requirement 2: Provide Explicit Dependencies and Environment Inputs

1. Introduction

   Uniformly resolve the developer-provided LLVM/MLIR directories and record environment information.

2. Input

   `LLVM_BUILD_DIR`, CMake package paths, the CANN environment, and an optional development image.

3. Processing

   Check `MLIRConfig.cmake` through the dependency resolution script and a CMake probe. Mount CANN through the development container. Record the
   architecture, toolchain, and key dependency versions through environment scripts. On missing dependencies, fail directly without implicit downloads.

4. Output

   A reproducible MLIR development environment and clear dependency error messages.

### Functional Requirement 3: Integrate the Official PyAsc

1. Introduction

   PyAsc is integrated as a pinned-version submodule and reuses the same LLVM/MLIR configuration as the main project.

2. Input

   The official PyAsc gitlink and the `mlir/patches/pyasc` patchset.

3. Processing

   `sync_pyasc_upstream.sh` restores the pinned upstream, applies the in-repo patches, and protects the local gitlink;
   `export_pyasc_patch.sh` exports reviewed patches from a standalone checkout.

4. Output

   Traceable, reproducible PyAsc source input that does not depend on personal forks.

### Functional Requirement 4: Establish the Minimal Verification Entry

1. Introduction

   Provide a minimal toolset that can verify dependencies, dialect registration, IR parse/print, and PyAsc coverage.

2. Input

   Autofuse MLIR sources, PyAsc TableGen files, and representative MLIR test files.

3. Processing

   Build `af-opt`, run `check-autofuse-mlir`, execute the build switch/dependency/PyAsc static checks, and scan PyAsc ops.

4. Output

   Development tools, LIT results, static check results, and the op inventory CSV.

## Non-Functional Requirements

### Maintainability

- MLIR dependency logic is concentrated in `mlir/cmake` and `mlir/scripts`;
- Environment, PyAsc, and verification tools each have a single entry;
- Current usage is in `docs/guides`, and this document records only phase implementation conclusions;
- Unlanded historical tool drafts are no longer presented as current capabilities.

### Testability

The build switch, LLVM dependency resolution, and PyAsc integration each have static check scripts. MLIR dialects/passes are verified through `af-opt` and LIT.

### Portability

Dependency inputs support the development container and explicit local paths. Prebuilt LLVM/MLIR requires separately provided artifacts for the compatible architecture. Do not assume
x86_64 artifacts can be reused on aarch64.

### Reliability

Missing LLVM/MLIR/PyAsc fails explicitly. The default-off path triggers no dependency discovery. Script-generated artifacts go into ignored directories and do not modify the product
runtime state.

### Cross-Feature Impact

| Scenario | Applicability | Conclusion |
|---|---|---|
| SuperKernel Python APIs | Not applicable | No modification to the Python package, options, or wheel |
| SuperKernel C++/AOT APIs | Not applicable | No modification to `libascendsk.so` or the AOT ABI/API |
| Autofuse graph optimization | Not applicable | Phase 1 does not modify graph optimization or pass semantics |
| Autofuse Codegen/Backend | Applicable | Provides the build and test foundation needed by later migrations, without switching the default Codegen |
| AscendC API / Runtime interaction | Partly applicable | Depends on the CANN/PyAsc build environment, adding no runtime/aclrt calls |
| Python/C++ mixed bindings | Partly applicable | No change to external bindings; development tool errors must return clearly |
| Build and packaging | Applicable | Adds the optional MLIR build graph, keeping the default package boundary unchanged |
| Tests and coverage | Applicable | Adds static checks, LIT, and the op inventory |
| Performance and logs | Applicable | Enabling MLIR increases build cost; the default path has no runtime overhead |
| Compatibility | Applicable | `--no-autofuse`, the default build, and the existing `ascir_tool` behavior are preserved |

## Performance

### Build Duration

When `ENABLE_AUTOFUSE_MLIR=OFF`, LLVM/MLIR/PyAsc targets are not built and the default build duration is unchanged. Explicitly enabling adds
TableGen, static library build, and link costs. Uniformly use prebuilt LLVM/MLIR and limit `-j 8` to avoid OOM.

### Execution Performance

Phase 1 does not switch the business Codegen or runtime paths, with no device execution performance impact.

### Memory and Artifact Size

LLVM/MLIR development dependencies and build directories are large, but do not enter the default run package. The environment manifest, coverage, and test artifacts go into
ignored directories or CI artifacts.

## API Design

### New/Modified API Description

| API | Type | Current use |
|---|---|---|
| `ENABLE_AUTOFUSE_MLIR` | CMake/build option | Controls whether the Autofuse MLIR capabilities are built, defaulting to `OFF` |
| `LLVM_BUILD_DIR` | Environment/CMake path | Specifies the existing LLVM/MLIR configuration |
| `af-opt` | Development tool | Registers project dialects/passes, and runs parse/print and LIT |
| `check-autofuse-mlir` | CMake target | Runs the Autofuse MLIR LIT |
| `scan_pyasc_coverage.py` | Development script | Generates the PyAsc op coverage/inventory |
| `af_mlir_case.py` | Development script | Wraps the existing `ascir_tool` and limits its internal parallelism |

`AF_MLIR_CODEGEN=off|on|compare` exists only in later migration designs. It is not implemented in this phase or the current code, and must not be used as an existing API.

### API Check Items

| Check item | Sub-item | Involved | Description |
|---|---|---|---|
| API description | Whether API review is needed | Yes | The build switch and dependency inputs need maintainer review |
| API description | Whether supplementary documents are needed | Yes | Current usage is in `mlir/README.md` and `docs/guides` |
| API compatibility | Whether behavior is compatible | Yes | Default-off, no legacy behavior change |
| API compatibility | Whether ABI/API is compatible | Yes | No modification to the product-exported ABI/API |
| API constraints | Whether failures are clear | Yes | Missing MLIR/PyAsc fails explicitly in CMake |
| API tests | Whether standalone cases are needed | Yes | Covered by static scripts, the CMake probe, and LIT |

## Software Design

### Key Data Structures

Phase 1 adds no product runtime data structures. The environment manifest and op inventory are development-time structured data, with a lifetime limited to development or
CI processes.

### Key Technologies/Algorithms

- The CMake entry early-returns, isolating the default build from the MLIR build;
- `find_package(MLIR CONFIG)` uses explicit paths without implicit downloads;
- The PyAsc patchset is separated from the upstream gitlink, preventing the submodule workspace from becoming a source of modifications;
- The coverage tool extracts op information from TableGen sources instead of manually maintaining a duplicate list.

### Flow Design

```text
Prepare the LLVM/MLIR and CANN environments
  → Sync the pinned PyAsc + apply the patchset
  → Configure with ENABLE_AUTOFUSE_MLIR=ON
  → Build af-opt / AFIR targets
  → Run static checks and check-autofuse-mlir
  → Generate the PyAsc op inventory as needed
```

### Changes to Submodules

| Submodule | Phase 1 landing result |
|---|---|
| `mlir/cmake` | MLIR dependency resolution and build isolation |
| `mlir/docker` | Development image and CANN volume usage instructions |
| `mlir/scripts` | Dependency preparation, environment entry/collection, PyAsc syncing, and static checks |
| `mlir/externals/pyasc` | Official PyAsc pinned-version input |
| `mlir/patches/pyasc` | The minimal patchset maintained by Autofuse |
| `mlir/tools/af-opt` | The MLIR development optimizer entry |
| `mlir/tools/af-mlir-tools` | The ascir wrapper and op coverage tools |
| `mlir/test` | MLIR LIT and UT wiring |

The historical detailed plan described `af_mlir_diff.py`, `freeze_codegen_baseline.py`, and a standalone Phase 1 verification matrix. These are not kept as
current repository capabilities and have been removed from this implementation summary. Reintroducing them requires new requirement design and verification, and must not implement from the old drafts directly.

### Error Handling

#### System Errors

When `MLIRConfig.cmake`, the PyAsc submodule, or compatible dependencies are missing, CMake/scripts fail directly and give configuration guidance. Build failures
do not fall back to implicit downloads or automatic system environment modification.

#### API Errors

Development scripts use non-zero exit codes to report invalid arguments, missing files, and downstream tool failures. `ascir_tool` return values are not swallowed.

## Security Check

- No new passwords, tokens, accounts, or personal fork dependencies;
- No unvalidated array indexing, memory lengths, or runtime calls directly from external input;
- No new runtime/aclrt resource lifecycles;
- Environment and test artifacts do not enter the repository;
- The default build does not access the network, silently download, or build heavy dependencies;
- No modification to graph structures or pass semantics, involving no graph-rewrite determinism;
- Manifest/inventory outputs keep a stable order;
- All builds limit `-j 8` to avoid OOM from unbounded parallelism.

## Compatibility Check

- `ENABLE_AUTOFUSE_MLIR` defaults to off;
- The `--no-autofuse` semantics are unchanged;
- The default product package contains no `af-opt`, LLVM, MLIR, or PyAsc runtime;
- No modification to SuperKernel, Python/C++ bindings, or the product ABI/API;
- The existing `ascir_tool` mode 0/1/2 APIs are not changed by the wrapper;
- The PyAsc source is pinned to the official repository, with no personal fork dependency.

## Test Design

### Test Boundary

- Static checks: build switch, LLVM dependency resolution, and the PyAsc submodule/patch management contract;
- Build: default path, `--no-autofuse`, and the MLIR-enabled path;
- MLIR: real LLVM/PyAsc/AFIR configuration, `af-opt` build, and the complete `check-autofuse-mlir`;
- Tools: environment collection, PyAsc sync, coverage scan, and `af_mlir_case.py --help`;
- NPU: representative cases of the existing `ascir_tool`, with failures recorded by environment/build/launch layers.

### Test Case Design

| Test category | Key test items | Test method | Case type |
|---|---|---|---|
| Function | MLIR OFF/ON, pinned PyAsc input, `af-opt` | Scripts + targeted builds | UT/LIT |
| Exception | Missing MLIRConfig, missing PyAsc, invalid tool arguments | Dependency scripts + real CMake failure paths | UT |
| Build | Default package, `--no-autofuse`, MLIR package | Build matrix | ST |
| Compatibility | Default package boundary, existing ascir tool entries | File checks + E2E | ST |
| Performance | Build cost and memory after enabling MLIR | Build records | Manual verification |

### Test Commands

```bash
bash autofuse/mlir/scripts/check_mlir_build_switch.sh
bash autofuse/mlir/scripts/check_llvm_dependency_resolution.sh
bash autofuse/mlir/scripts/check_pyasc_integration.sh

AF_CANN_VOLUME=<cann-volume> bash autofuse/mlir/scripts/enter_dev_container.sh -- \
  bash build.sh --pkg --no-autofuse -j 8

AF_CANN_VOLUME=<cann-volume> bash autofuse/mlir/scripts/enter_dev_container.sh -- \
  bash build.sh --pkg --enable-mlir -j 8

AF_CANN_VOLUME=<cann-volume> bash autofuse/mlir/scripts/enter_dev_container.sh -- \
  bash scripts/test/run_autofuse_test.sh -u -m mlir -j 8
```

Known limitations recorded at Phase 1 closure:

- After fixing the default package path for CANN/tikicpulib mounting, the existing compatibility issues between `isinf_maskedfill_test_e2e` and the then-current
  CANN cpudebug `vabs(int*)` remained exposed;
- The real NPU pipeline was not fully connected;
- The preceding issues belong to later real-pipeline verification and are not blockers for closing the environment foundation.

## Acceptance Criteria

- The default build does not depend on LLVM/MLIR/PyAsc;
- After enabling MLIR, the pinned dependencies can be resolved and the project MLIR targets built;
- The `--no-autofuse` and default package boundaries stay compatible;
- PyAsc uses the official pinned version and the in-repo patchset;
- The `af-opt`, LIT, environment script, and op inventory entries are usable;
- Environment, coverage, generated code, and test temporary artifacts do not enter the repository;
- Known CANN/NPU limitations are explicitly recorded and not miswritten as resolved;
- The later Codegen/ATT/Schedule migrations continue to be managed by the topic documents under `docs/design`.

### Design Document Check Results

- [x] Cross-feature impact: Checked the SuperKernel, Autofuse Codegen/Backend, AscendC, Python/C++, build/packaging,
  test, and compatibility scenarios.
- [x] Coding red lines: Checked offline/incremental builds, temporary artifacts, dependency sources, ABI/API, resource lifecycles, and parallel build constraints.
- [x] Test design: Covered static checks, default/MLIR build paths, LIT, tools, and later NPU verification.
- [x] Performance evaluation: Stated that the default path has no added cost, the build overhead after enabling MLIR, and the artifact boundary.
