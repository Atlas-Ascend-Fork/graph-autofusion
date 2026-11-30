# AFIR Code Quality Improvement Development Document

> Status: Completed
> Date: 2026-08-05
> Status review date: 2026-08-06
> Document type: Development and refactoring record

> Code consistency: Explicit failure on unknown scheduler enums, shape verifier/inference reuse, strongly typed function roles, the centralized
> AscendC kernel ABI, and the bridge operation registry have all landed. The old minimal `AFIRToAscendC` pass and its dedicated
> support matrix test have been deleted, and the Queue demo has moved to `mlir/demo`.

# Introduction

## Purpose

This document records the background, change rationale,
implementation, impact scope, and verification method of the four classes of code quality problems in the AFIR bridge, dialect verifier, and AscendC lowering, for later maintainers to review, regression-test, and continue evolving.

The target readers include the maintainers of the Autofuse MLIR bridge, AFIR dialect, schedule, codegen, and tests. This document also clarifies the boundary between this round's
bridge operator registry and the future complete Capacity/Capability architecture, avoiding mistaking the coarse-grained 'constructible or not' for
the fine-grained operator capability model needed by schedule, ATT, canfuse, and codegen.

## Scope

This round includes:

- Error handling of ScheduleToAfir for unknown dtypes and axis types;
- Reuse of the verifier and shape inference rules for AFIR binary elementwise broadcast and reduce;
- The layered definition of AFIR function roles and the AscendC kernel ABI;
- The single registration point of bridgeable operations. The old minimal AscendC lowering and its support matrix test were deleted with the directory refactoring;
- The CMake, lit, gtest, and description documents directly related to the preceding changes.

This round does not include:

- The shape, buffer, and tiling arithmetic safety refactoring of the legacy `AFIRToAscendCQueue` demo. That demo will be replaced by a new complete pass;
- Generalizing the demo's image, CANN paths, and platform parameters. A general E2E guard will be built later in an independent subdirectory of `test/`;
- Extracting a shell script common library. No extra script layer is added before a unified user entry exists;
- The complete Capacity/Capability service, including scalar input, inline, inplace, canfuse, schedule, ATT, and codegen
  fine-grained query APIs;
- Modifications to SuperKernel, Python/C++ bindings, runtime, or packaging delivery APIs.

# Overall Description

## Software Overview

### Project Introduction

AFIR is the intermediate representation after migrating ASCIR schedule results to MLIR. The current data flow: schedule results are converted to AFIR by the bridge,
the AFIR verifier checks IR semantics, several passes generate loops and the AscendC kernel boundary, and the formal lowering converts the supported AFIR ops
into AscendC dialect ops.

The original implementation had four classes of problems:

1. The bridge silently mapped unknown enums to legal values, so illegal input could change data types or scheduling semantics;
2. The verifier and inference maintained shape rules separately, and semantic drift had already occurred where an explicitly wrong result shape could pass the verifier;
3. Function roles, the GM memory space, TilingData, and kernel attributes were scattered across multiple passes, and the behavior of template versus entry was unclear;
4. The bridge used hand-written if chains and could not stably obtain the constructible operator set from the implementation registration point. The old minimal lowering had no product users
   and is no longer the source of formal backend capability.

### Product Environment Introduction

The changes are in `autofuse/mlir/`, depending on the project's existing LLVM/MLIR, PyAsc/EmitAsc, and Autofuse ASCIR components.
`AscendCKernelABI` describes the MLIR boundary conventions of the AscendC kernels in this repository. It introduces no so-called 'CANN kernel' component,
and does not assume additional CANN translation/runtime consumers exist in the repository.

This round adds no runtime/aclrt/AscendC API calls, and does not modify the CANN Toolkit installation paths, run package, wheel, or dynamic library external APIs.

## Software Functions

- The bridge accepts only scheduler dtypes and axis types with explicit definitions. Unknown values produce a diagnostic and abort construction;
- Binary elementwise ops use NumPy-style right-aligned broadcast rules, and the verifier and inference agree on shapes;
- The axis range and dimension-reduced shape of reduce ops are computed by one implementation;
- AFIR functions mark their role with the strongly typed `#afir.function_role<kernel_body|kernel_entry>`;
- The signature pass generates and validates the AscendC kernel ABI by role, staying idempotent under repeated runs;
- The bridge exports the constructible operator set from the registration point. The formal lowering support set is re-established by the later complete pipeline.

## Design Constraints

- Keep the existing LLVM/MLIR and PyAsc dependency versions, introducing no new third-party libraries;
- Do not change the component boundary between SuperKernel and Autofuse;
- `kernel_body` is a private computation function, and `kernel_entry` is a non-private function usable as a kernel entry;
- The formal ABI support layer is used only by signature materialization. Lowering passes do not infer function roles themselves;
- The legacy queue demo keeps its self-contained implementation, syncing only the `ascendc.num_inputs` naming without extending its lifetime;
- The AFIR ops in `.td` are the dialect's full expressible set, not the bridge/backend/E2E support set;
- Build commands are limited to `-j 8` to avoid OOM from excessive Autofuse build parallelism.

## Assumptions and Dependencies

- The scheduler's known dtype/axis enum values stay consistent with the current ASCIR definitions. New enums must explicitly add mappings and tests;
- AFIR binary ops keep the existing definition of two shaped operands and one shaped result;
- The AscendC kernel boundary keeps the argument order of 'input GM memrefs, output GM memref arguments, workspace, and TilingData';
- `ascendc.num_inputs` currently marks the boundary between input arguments and the later output arguments, and is used for ABI idempotence validation. The output count can be derived from
  `total arguments - num_inputs - workspace - TilingData`, so this round does not redundantly add `num_outputs`;
- The fields, query protocols, and generation methods of the complete Capacity/Capability architecture are not finalized. This round's registration API is not its stable public API.

# Requirement Analysis and Design

## Overall Introduction

The revised responsibility boundaries:

```text
ASCIR schedule result
        |
        v
ScheduleToAfir --validate enums--> AfirBuilder --bridge registry--> AFIR module
                                                                |
                                       shared verifier/inference rules
                                                                |
                          function_role --> signature materialization
                                                                |
                                   AscendCKernelABI support
                                                                |
                        formal conversion pipeline (built later) --> AscendC dialect
```

The four improvements are orthogonal: enum validation protects the bridge input, shape rules guarantee dialect semantics, function roles/ABI clarify function boundaries,
and the bridge registry resolves the maintenance drift between construction branches and the constructible set. The future complete Capacity/Capability architecture can read or replace this
coarse-grained set, but does not need to roll back the first three improvements.

## Functional Requirements

### Functional Requirement 1: Reject Unknown Scheduler Enums

1. Introduction

   The old implementation defaulted unknown dtypes to `float16` and unknown axis types to `original`. This tolerance disguises illegal input as
   legal AFIR, potentially changing data types or scheduling semantics. The new implementation requires all enum conversions to succeed explicitly.

2. Input

   The inputs are `ge::DataType` and `af::Axis::Type`. Known values follow the existing string mappings. Undefined values, invalid sentinels, or
   later-added values not yet adapted are all treated as illegal input.

3. Processing

   `DTypeStr` and `AxisTypeStr` return `std::optional<std::string>`. The bridge DTO construction chain changes to
   `mlir::FailureOr<T>`. Any conversion failure emits a diagnostic at the current MLIR location and propagates the failure upward.

4. Output

   Legal input produces AFIR equivalent to the original implementation. Illegal input returns an empty module and no longer generates IR with wrong semantics.

### Functional Requirement 2: Unify the Shape Verifier and Inference

1. Introduction

   The binary verifier previously checked only some result dimensions when operands conflicted, and the reduce verifier checked only the rank upper bound.
   The inference, however, maintained more complete broadcast and axis rules, causing the two semantic paths to drift.

2. Input

   The binary inputs are two shaped operands and an explicit/inferred result type. The reduce inputs are a ranked tensor, `axis`, and a
   result type. Dynamic dimensions follow MLIR `ShapedType::kDynamic`.

3. Processing

   The binary verifier and inference share `inferBroadcastShape`: compare dimensions right-aligned, supporting different ranks, dimension `1`,
   and dynamic dimensions, returning failure for incompatible dimensions. The reduce verifier and inference share `inferReduceShape`: first validate
   `0 <= axis < rank`, then delete the specified dimensions. The verifier compares the inferred result with the explicit result using `verifyCompatibleShape`.

4. Output

   Correct broadcast/reduction IR stays usable. Wrong result shapes, illegal reduce axes, and incompatible broadcasts are rejected at the verifier stage.

### Functional Requirement 3: Layered Definition of Function Roles and the AscendC Kernel ABI

1. Introduction

   The old implementation judged template/global roles through scattered UnitAttrs and strings, and repeatedly defined the GM memory space,
   TilingData, and input count attributes in multiple passes. The new design separates AFIR semantic roles from the AscendC kernel ABI into two layers.

2. Input

   The input is a tensor-based `func.func` carrying `#afir.function_role<kernel_body|kernel_entry>`. A kernel body must be
   private, and a kernel entry must not be private. Functions without a role are not processed by the signature pass.

3. Processing

   The AFIR dialect verifier validates the role attribute's type, attachment target, and visibility. The signature pass collects input and output
   tensor boundaries, converts them to memref arguments in GM memory space 22, appends workspace and TilingData, and calls
   `AscendCKernelABI` to set `ascendc.aicore` and `ascendc.num_inputs`. Only a kernel entry adds
   `ascendc.global`. On a repeated run, the existing ABI is validated first: skipped when complete and consistent, failed on partial construction or role conflicts.

4. Output

   A template stays private without `ascendc.global`; a kernel entry carries `ascendc.global`. Both get a consistent
   AscendC kernel argument layout and input count metadata.

### Functional Requirement 4: Export the Op Support Set from the Bridge Registration

1. Introduction

   The `.td` only declares the full set of ops AFIR can express, and cannot represent the real support of the scheduler bridge, the formal backend, or E2E.
   This round removes the duplicated maintenance entry of the bridge construction if chain. The formal backend capability is left to the later complete lowering pipeline.

2. Input

   A bridge registration entry contains the scheduler op name and the AFIR operation name.

3. Processing

   `AFIR_BRIDGE_OPERATION_REGISTRY` drives both bridge op construction and the bridgeable mapping export. The bridge UT checks
   that registration entries have no duplicates. The static support set of the old minimal lowering is not migrated, avoiding misreporting demo capability as formal backend capability.

4. Output

   The bridgeable status is queryable today, and no other hand-written 'fully supported' list is added. The lowerable and E2E verified statuses are provided uniformly by the later
   formal pipeline/capability design.

## Non-Functional Requirements

### Maintainability

- Errors propagate upward through `FailureOr` instead of relying on default values;
- Shape rules have a single-source implementation shared by verifier/inference;
- AFIR roles and the AscendC ABI are layered, preventing backend details from leaking into dialect op definitions;
- The bridge has one support registration point;
- The old minimal lowering's coarse support matrix is not kept.

### Testability

- Scheduler enum conversion has an independent gtest;
- Shape positive cases, dynamic dimensions, different ranks, wrong results, illegal axes, and incompatible broadcasts are covered by lit;
- Function roles, visibility, ABI golden files, and pass idempotence are covered by lit;
- Bridge op registration without duplicates is covered by a gtest.

### Portability

The changes add no chip model, architecture, image, or framework hard-coding. GM memory space 22 is an existing convention of the current AscendC kernel ABI support layer,
already centrally defined; future adaptation only needs changes in that layer. The changes introduce no host x86/aarch64 branches.

### Reliability

The changes allocate no resources and add no concurrency or runtime lifecycles. Illegal scheduler enums, partial ABI states, and inconsistent shapes all
fail explicitly. The registry uses a static, deterministically ordered array and does not generate IR from unordered container iteration.

### Cross-Feature Impact

| Scenario | Applicability | Analysis |
|------|--------|----------|
| SuperKernel Python APIs | Not applicable | No modification to the Python package, options, pytest, or wheel |
| SuperKernel C++/AOT APIs | Not applicable | No modification to `libascendsk.so`, AOT, RDV, or their ABI/API |
| Autofuse graph optimization | Applicable | Bridge input validation blocks illegal schedule results from entering AFIR. No change to ASCIR graph structures, fusion passes, data edges, or control edges |
| Autofuse Codegen/Backend | Applicable | Modifies AFIR signature materialization, AscendC kernel attributes, and the formal conversion pattern registration. Lowering semantics unchanged |
| AscendC API / Runtime interaction | Not applicable | No new or modified runtime/aclrt/device-side AscendC API calls; only MLIR ABI metadata is described |
| Python/C++ mixed bindings | Not applicable | No modification to pyautofuse, CPython reference counts, import paths, or exception propagation |
| Build and packaging | Applicable | ABI, signature, and loop passes merge into a single `AFIRToAscendC` library. No modification to install/package, the run package, or third-party dependencies |
| Tests and coverage | Applicable | Keeps the bridge gtest and shape/function role lit. Deletes the support matrix gtest serving only the old minimal lowering |
| Performance and logs | Applicable | Adds linear rank validation and static registry queries. No runtime paths or new logs, with negligible impact |
| Compatibility | Applicable | Internal textual IR migrates from UnitAttr/`cann.num_inputs` to the strongly typed role/`ascendc.num_inputs`. External APIs/ABI unchanged |

## Performance

### Build Duration

The complexity of the shape verifier/inference is `O(rank)`, the same order as the original logic. The bridge registry expands into a static array at build time.
ABI, signature, and loop passes merge into a single conversion target, reducing the number of independent targets. `af-opt` explicitly links its actual
dependencies, avoiding pulling in the full MLIR static libraries transitively through `MLIRMlirOptMain`.

### Execution Performance

This round does not modify the computation, transfer, tiling, or launch paths of generated kernels, and adds no runtime branches or logs, so there is no device execution
performance impact. ABI materialization runs only in build-time passes.

### Memory and Artifact Size

The added static mappings, attribute definitions, and test code are small in scale. No resident caches, runtime memory, or delivery data files are added.
Install rules are unchanged, and the run package and wheel layouts stay the same.

## API Design

### New/Modified API Description

| API | Arguments/Return | Use and failure behavior |
|------|-----------|--------------|
| `#afir.function_role<kernel_body|kernel_entry>` | AFIR enum attr | Marks the AFIR function role. The verifier fails on visibility mismatch |
| `getFunctionRoleAttr` / `hasFunctionRole` / `setFunctionRole` | `Operation*`, role | Uniformly read/write the strongly typed role for builders and passes |
| ABI helpers such as `getAscendCGlobalMemRefType` | tensor/function/context | Centrally generate the GM memref, workspace, and TilingData |
| `checkAscendCKernelABI` | `func::FuncOp`, role, returning `FailureOr<bool>` | Distinguishes not-generated, fully generated, and illegal partial states |
| `setAscendCKernelAttributes` | Function, role, input count | Sets `ascendc.aicore/num_inputs/global` |
| `getAFIRBridgeableOperations` | Returns a read-only mapping array | Queries the ops currently constructible by the scheduler bridge |

The schedule→AFIR bridge's DTOs and construction APIs are uniformly in `mlir::afir::bridge`, no longer using the transitional
`af_demo` namespace. AFIR dialect types and pass APIs remain in `mlir::afir`.

All preceding APIs live in the internal C++ layer of Autofuse MLIR and are not a Graph-autofusion external stable ABI. A future complete CapacityService
may combine the declared/bridgeable/lowerable/E2E statuses and may also replace the query facade. Do not mechanically copy old ASCIR codegen APIs such as
`GetApiCallName` and `IsNodeValid` into MLIR op definitions.

### API Check Items

| Check item | Sub-item | Involved | Description |
|--------|----------|----------|------|
| API description | Whether API review is needed | Yes | The AFIR role and internal ABI helpers need review by MLIR/codegen maintainers |
| API description | Whether supplementary documents are needed | Yes | This document records the semantics, boundaries, and users |
| API compatibility | Whether behavior is compatible | Yes | Legal input/lowering behavior preserved. Illegal input changes from silent degradation to failure |
| API compatibility | Whether ABI/API is compatible | No (external) | No modification to exported dynamic libraries, Python, scripts, or configuration APIs. Internal textual IR has migrations |
| API constraints | Whether constraint violations error clearly | Yes | Enums, shapes, role visibility, and partial ABI states all have diagnostics |
| API tests | Whether standalone API cases are needed | Yes | gtest and lit cover the internal APIs and attribute semantics |

## Software Design

### Key Data Structures

- `FunctionRole`/`FunctionRoleAttr`: Generated by TableGen, with the lifetime managed by MLIRContext;
- `AFIRBridgeOpMapping`: A static read-only mapping of two `StringRef`s, with underlying strings of static lifetime;
- `TilingData`: Continues to use `emitasc::PyStructType`, with fields from `afir.asc_graph` size vars. Keeps the demo fallback when there is no graph;
- `ascendc.num_inputs`: An i32 attribute denoting the count of input tensor arguments in the AscendC kernel argument list.

### Key Technologies/Algorithms

Broadcast shapes merge dimension by dimension right-aligned: `1` can extend to the other dimension, two known unequal dimensions neither of which is `1` are incompatible, and dynamic dimensions
are compatible with known dimensions while keeping a verifiable result. Reduce accepts only non-negative axes smaller than rank. This round introduces no negative axis normalization.

ABI idempotence checking first checks whether `ascendc.aicore` and `ascendc.num_inputs` exist as a pair, then checks the argument count, absence of return values,
workspace/TilingData types, and whether `ascendc.global` matches the role.

### Flow Design

Normal flow: the bridge validates input and constructs AFIR with the kernel body role. The dialect verifier checks shapes and roles. The signature
pass generates the AscendC kernel ABI. The later formal lowering pipeline completes the conversion.

Exception flow: unknown enums, incompatible shapes, role/visibility conflicts, partial ABIs, and unregistered ops all emit MLIR diagnostics
and fail the current construction/pass, without generating seemingly legal degraded results.

Rollback flow: the four code topics are committed separately and can be rolled back independently by enum validation, shape, role/ABI, and op support registry.

### Changes to Submodules

| Submodule | Changes |
|--------|--------|
| `mlir/bridge/ScheduleToAfir` | Enum conversions return optional, and DTO construction returns FailureOr |
| `mlir/bridge/AfirBuilder` | Uses the strongly typed kernel body role, and constructs/exports bridgeable ops from a single macro table |
| `mlir/dialect/AFIR` | Adds the FunctionRole attr/verifier, and unifies the math/reduce shape rules |
| `mlir/conversion/AFIRToAscendC` | Centrally houses the AscendC kernel ABI, template function signature, and loop generation |
| `mlir/conversion/AFIRToAscendC` | Deletes the old minimal lowering without product users, keeping the ABI/loop foundation of the formal pipeline |
| `mlir/demo/AFIRToAscendCQueue` | The legacy demo only syncs the `ascendc.num_inputs` name and description |
| `mlir/test` | Adds gtest/lit and CMake test entries |

### Error Handling

#### System Errors

This round adds no memory, file, dynamic library, or runtime resource operations. MLIR/CMake build failures are reported by the existing build system, without swallowing errors.

#### API Errors

Internal C++ conversions use `std::optional`/`mlir::FailureOr`/`LogicalResult` to return failures, and give the dtype value, axis type/axis id, shape, or ABI state context through MLIR diagnostics.
No user-visible error codes are added.

## Security Check

- No new passwords, tokens, accounts, public network addresses, emails, or real credentials;
- No new chip, platform, framework, or network name hard-coding;
- No new array indexing, memory lengths, buffer sizes, tiling divisions, or memory allocations. The reduce axis is validated before dimension deletion;
- No new resource lifecycles, async runtime, aclrt, or AscendC API calls;
- No modification to graph nodes, data edges, or control edges, involving no graph-rewrite equivalence;
- The registry uses an explicit static order, depends on neither `unordered_map` nor pointer addresses, and is deterministic;
- No high-frequency logs added;
- The known shape/buffer/tiling arithmetic check gaps of the legacy queue demo are out of this round's scope. The future complete pass must complete checked arithmetic and runtime guards before
  using external values in multiplication, division, queue lengths, or i32 conversions;
- The static objects added this round only hold constant `StringRef`s/arrays, and do not call cross-SO APIs during destruction.

Conclusion: This implementation touches no coding red lines, and the explicitly retained legacy demo risks are not expanded by these changes.

## Compatibility Check

- The AFIR results of legal schedule inputs stay consistent. Illegal/unknown enums change from silent degradation to explicit failure, which is expected error correction;
- Correct binary/reduce IR stays compatible. IR that was wrong but passed the verifier is now rejected;
- Internal textual IR migrates from `afir.template_function` to `afir.function_role`, with in-repo cases and builders synced;
- The internal C++ bridge namespace migrates from `af_demo` to `mlir::afir::bridge`, with in-repo codegen, tool, and test callers synced;
- The internal attribute is unified from `cann.num_inputs` to `ascendc.num_inputs`. The current repository has no independent CANN translation/runtime
  component consuming the old name, and the formal pass and legacy demo cases are synced;
- `ascendc.num_outputs` is not added, because the output argument count can be derived stably from the function argument layout, avoiding duplicate metadata drift;
- No modification to Python/C++ external APIs, dynamic library symbols, script arguments, configuration files, installation paths, the run package, or the wheel;
- The conversion target merge and `af-opt` explicit linking do not affect the SuperKernel path of `--no-autofuse`.

## Test Design

### Test Boundary

Input boundaries include known/unknown scheduler enums, ranked/dynamic/unranked shapes, legal/illegal reduce axes, correct/wrong
function role visibility, not-generated/complete/partial ABIs, and the bridge registration set. Outputs are judged by module construction results,
MLIR diagnostics, FileCheck golden files, and gtest assertions.

Tests do not call real devices, runtime, or the network, and need no runtime mocks. AscendC dialect lowering only checks the generated IR.

### Test Case Design

| Test category | Key test items | Test method | Case type |
|----------|------------|----------|----------|
| Function | Known dtype/axis normal mapping | `ScheduleToAfirTest` | UT/gtest |
| Exception | unknown dtype/invalid axis rejected | `ScheduleToAfirTest` | UT/gtest |
| Function | Broadcast across ranks, dimension 1, and dynamic dims, and legal reduce | `afir_shape_verifier.mlir` | UT/lit |
| Exception | Wrong results, incompatible broadcasts, illegal reduce axes | `afir_shape_verifier_invalid.mlir` | UT/lit |
| Function | template/entry roles, ABI golden, repeated pass | `afir_function_role.mlir` | UT/lit |
| Exception | Illegal role visibility and attachment targets | `afir_function_role_invalid.mlir` | UT/lit |
| Cross-feature | No duplicates in bridge registration | `ScheduleToAfirTest` | UT/gtest |
| Performance | No new runtime paths. Check that tests/incremental builds show no obvious anomalies | Manual observation | Manual verification |

### Test Commands

In the current MLIR development container:

```bash
bash mlir/scripts/enter_dev_container.sh -- \
  gmake -C build ScheduleToAfirTest/fast af-opt/fast -j8

bash mlir/scripts/enter_dev_container.sh -- \
  /opt/llvm/bin/llvm-lit -v build/autofuse/mlir/test/lit

bash mlir/scripts/enter_dev_container.sh -- \
  build/autofuse/mlir/test/ut/bridge/ScheduleToAfirTest

```

If the host `build/CMakeCache.txt` records container paths, do not run `cmake --build` directly on the host. Builds must use `-j8`.

## Acceptance Criteria

- Unknown scheduler dtype/axis produces no AFIR module, with clear diagnostics;
- The binary/reduce verifier and inference use the same shape rules, and all positive/negative lit cases pass;
- template/entry visibility, the global attribute, and the AscendC kernel ABI argument layout match the design, and the signature pass runs idempotently;
- No `cann.num_inputs` or old `afir.template_function` residue in the source;
- The bridge support set is exported from the implementation registration point without duplicates;
- The affected C++ targets, all MLIR lit cases, and the bridge gtest pass;
- `git diff --check` passes, with no build outputs, logs, credentials, or other temporary artifacts in the workspace;
- This document covers all template sections, coding red lines, and cross-feature impact;
- The complete Capacity/Capability architecture is explicitly left as an independent design, and this round's coarse support registry is not treated as the final capability API.

### Design Document Check Results

- [x] Cross-feature impact: Checked the SuperKernel, Autofuse, AscendC/runtime,
  Python/C++, build/delivery, test, performance, and compatibility scenarios against `cross_feature_check.md`. The impact concentrates in the Autofuse MLIR bridge/codegen and tests.
- [x] Coding red lines: Checked sensitive information, input validation, integer operations, resource lifecycles, ABI/API, graph-rewrite determinism, and runtime
  constraints. No violations of this implementation were found.
- [x] Test design: Covered the bridge gtest and the positive/negative shape/role lit cases. The old minimal lowering's dedicated golden/support matrix has been deleted.
- [x] Performance evaluation: The added logic is all build-time linear validation or static registration, with no kernel/runtime execution performance impact.
