# Introduction

## Purpose

Complete the reduce dtypes that the ordinary legacy memory-based path already has and AFIR can already express, for implementation and review.

## Scope

Sum adds i32, Max/Min add f16, and the f32 behavior of the seven op families stays unchanged. Excluded are ArgMax, the v35 regbase, Mean cross-round accumulation, and layout relaxation.

# Overall Description

## Software Overview

### Project Introduction

The AFIR ODS already accepts the preceding types, but the Reduce capability and rewrite accept only f32.

### Product Environment Introduction

Verified on the CANN 9.2.0 memory-based APIs. The Max/Min high-level APIs accept half, and integer Sum uses the Autofuse ReduceSumInt32 extension header.

## Software Functions

Supports AR/RA lowering of the new dtypes, per-type alignment computation, the existing cross-round merging, and code emission.

## Design Constraints

Reuse the scheduler scratch, the existing two-dimensional layout criteria, and the ApiExtension APIs. Do not implement integer sums through float conversion, and do not modify external ABIs.

## Assumptions and Dependencies

Input and output types follow the AFIR verifier's consistency constraints. Resource planning reuses the legacy CalcReduceTmpSize. The target must support the existing SIMD memory-based execution forms.

# Requirement Analysis and Design

## Overall Introduction

Judge the dtype per op → prove the physical layout by element width → select the CANN or Autofuse API → the existing synchronization and cross-round merging → collect extension headers and emit.

## Functional Requirements

### Functional Requirement 1: Support dtypes per Operator

1. Introduction: Sum accepts f32/i32, Max/Min accept f32/f16, and the other four families keep f32.
2. Input: Canonical buffer reduce, descriptors, and the scheduler scratch.
3. Processing: The capability query and the rewrite share the type criteria. An i32 Sum selects the separate ReduceSumInt32Op.
4. Output: i32 emits the unqualified ReduceSumInt32, half emits AscendC::ReduceMax/ReduceMin, and unsupported combinations are rejected.

### Functional Requirement 2: half Padding Correctness

1. Introduction: The original mask expands by 8-element blocks, applying only to 32-bit types. half has 16 elements per block and uses two mask words per repeat.
2. Input: The AR valid length and nominal stride, and the element width.
3. Processing: Expand the padding bits by 32B/sizeof(T); for half, set both the high and low mask words. Keep the remainder and repeat batching strategy. half's infinity values are constructed with CANN NumericLimits, avoiding the saturation conversion from float to half destroying the identity element.
4. Output: Valid elements unchanged, and all padding written with the Max/Min identity element.

## Non-Functional Requirements

### Maintainability

The integer API is modeled independently, declaring the reduce.h and utils.h preambles with the existing ApiExtensionHeader. No dtype special cases are added to the include pass.

### Testability

lit covers dtype lowering, type-related pitch rejection, and emission. A CPU gtest verifies the real memory results of padding.

### Portability

The existing target capability is reused, with no chip string branches. The underlying API support scope is per the version verified this time.

### Reliability

The shape overflow check, layout proof, scratch roles, synchronization, and lifecycles are kept. The new integer op validates that both input and output are i32.

### Cross-Feature Impact

| Scenario | Conclusion |
|---|---|
| SuperKernel Python, C++/AOT | Not applicable. SuperKernel is not modified |
| Autofuse graph optimization | Graph optimization is not modified. More dtype candidates can lower |
| Autofuse Codegen/Backend | Applicable. Adds integer extension API emission |
| AscendC API/Runtime | Applicable. Reuses existing APIs and scratch, and fixes the shared half padding |
| Python/C++ mixed bindings | Binding APIs are not modified |
| Build and packaging | No new external dependencies. Reuses extension header collection and inlining |
| Tests and coverage | Adds conversion, emitter, and CPU padding regressions |
| Performance and logs | No new logs, no new runtime allocations or dtype conversions |
| Compatibility | The original f32 behavior is preserved, and the AFIR lowerable scope is extended |

## Performance

### Build Duration

Adds a constant-cost dtype branch and one op. The first build needs to regenerate the AscendC ODS.

### Execution Performance

Directly uses the legacy algorithm. The padding mask loops 4 or 8 times, determined by the build-time element width, and adds no kernel launches.

### Memory and Artifact Size

No new runtime caches. The i32 kernel inlines the existing reduce.h and utils.h, and the scratch uses the scheduler's existing planning.

## API Design

### New/Modified API Description

Adds the internal ascendc.reduce_sum_int32, with operands identical to the two-dimensional reduce family. Input and output are LocalTensor\<i32>, the scratch is the existing workspace, and the shape must have two items. The header dependency is declared through ApiExtension.

### API Check Items

| Check item | Sub-item | Involved | Description |
|---|---|---|---|
| API description | API review | Internal | Same shape as the two-dimensional family |
| API description | Documents | Yes | This document |
| API compatibility | Behavior | Yes | Originally supported types preserved |
| API compatibility | ABI/API | No | No external API changes |
| API constraints | Errors | Yes | Type and shape verifiers |
| API tests | Standalone cases | Yes | Emitter lit |

## Software Design

### Key Data Structures

Reuse ReducePlan and PhysicalReduceShape, and add the integer API op with no new persistent state.

### Key Technologies/Algorithms

The alignment count is 32/element byte width. The type whitelist is per op. The half padding mask repeats every 16 bits, and 32-bit types repeat every 8 bits.

### Flow Design

All pass timings are kept. The capability rejects illegal dtypes, the rewrite selects the actual API, and ApiExtension provides the header dependencies.

### Changes to Submodules

Reduce.cpp modifies the type criteria and integer API selection. The AscendC ODS/verifier/printer add the integer op. The MLIR-private mlir_reduce_init.h fixes the half mask. lit and the MLIR helper UT add verification.

### Error Handling

#### System Errors

Build failures and the existing pass failure paths are reused, with no new system resources.

#### API Errors

Illegal dtypes, wrong shapes, or unprovable strides are rejected before generating the kernel.

## Security Check

Coding red lines have been read. No credentials, platform hard-coding, new allocations, or ABI changes. Mask shifts are below 64, and supported element widths are 16/32 bits. The original length overflow checks and synchronization are kept.

## Compatibility Check

Script arguments, installation directories, Python APIs, and scheduling formats are unchanged. The shared legacy helper keeps the upstream content, and the fix applies only to the MLIR-private helper. The MLIR f32 regression and the original legacy cases must be verified.

## Test Design

### Test Boundary

AFIR → AscendC conversion and AscendC → C++ emission are checked separately. A CPU gtest checks the real padding content, covering complete repeats and remainder rows. Test artifacts go to build/codex-reduce-dtype.

### Test Case Design

| Test category | Key test items | Test method | Case type |
|---|---|---|---|
| Function | Sum/i32, Max/Min/f16 | conversion + emitter | lit |
| Exception | f16 using an f32 pitch | Must reject | lit |
| Performance | No extra casts/allocations | Generated code inspection | Manual |
| Compatibility | The original reduce family | reduce lit regression | UT |
| Cross-feature | half padding and the original f32 tail blocks | tikicpulib numerical verification | gtest |

### Test Commands

The container entry sets AF_MLIR_DEV_IMAGE=autofuse-mlir-dev:arm64, AF_CANN_VOLUME=af-cann-910, and AF_CANN_INSTALL_PREFIX=/usr/local/Ascend/cann-9.2.0.

```bash
cmake --build build --target af-opt ascir-translate -j 8
/opt/llvm/bin/llvm-lit -j 8 -v --filter=reduce build/autofuse/mlir/test/lit
```

Do not reconfigure build/. The CPU helper gtest can build test_reduce_init.cpp separately with the existing CPU E2E flags/link arguments, running TestApiReduceInitHalf.* and InnerAndOuterTails/*.

## Acceptance Criteria

The new dtypes lower successfully and emit the correct APIs. half uses 16-element alignment and rejects 8-element pitches. CPU padding does not overwrite valid elements and fills the tail. The existing reduce lit and f32 helper regressions pass. Real-device performance is not claimed as covered by these tests.


### Verification Results of This Round

- af-opt and ascir-translate build successfully, and all 22 reduce lit cases pass.
- 54 padding gtest cases pass, including the two half mask words and remainder rows, plus the existing f32 tail block regression.
- The actually emitted C++ passes 6 finite-value cases on the CPU emulator: i32 Sum and half Max/Min each covering AR/RA. With integer inputs above 2^24, the result stays exact.
- The special-value probes did not pass: half Max with all-negative infinities and half Min with all-positive infinities return ±65504 on the CANN 9.2.0 CPU emulation path. Bypassing the MLIR emission function and calling the CANN API used by legacy directly reproduces the same four failures. The padding itself still correctly preserves the true infinity values. Later real-device verification is in the next item. This round adds no special-value runtime compensation.
- Through npussh, the device functions produced by the current AFIR lowering were run on DevEnvC_1AtLk / Ascend910_9362 / CANN 9.2.0, with 10/10 passing: i32 Sum AR/RA (exact integers above 2^24), and f16 Max/Min AR/RA finite and infinity values. A=9 and R=17, with source padding initialized to polluted values. The SHA256 of all generated code and helpers matches local.
- half infinity values return the correct ±inf on that real device, and the CPU emulator's ±65504 did not reproduce. This is device verification of the reduction kernel, and does not cover the PyTorch frontend, ATT selection, cross-core two-phase, or performance evaluation.
- Logs and temporary numerical programs are saved in build/codex-reduce-dtype. Real-device results and raw logs are in npu/result.md and npu/device-logs/.

### 2026-10-16 Implementation Boundary Update

The half/int32 padding fix has moved into the MLIR-private
`mlir/api/ascendc/extensions/mlir_reduce_init.h`, with emission using `autofuse_mlir::ReduceInit`.
The shared `ascendc/api/reduce_init.h` and its legacy UT are restored to upstream content, and the fixes are not applied when MLIR is disabled.
The newly added numerical tests moved into `mlir/test/e2e/cpu/probes/ReduceInitTest.cpp`, run separately from the original legacy UT.
For the resource and regression boundaries, see '2026-10-16: Implementation boundary isolating legacy behavior' in the ArgReduce design document.
