# Introduction

## Purpose

Explain to ATT maintainers how the cost of one call is estimated from the actual GatherExtend branches on A5, and how the coefficients are rebuilt from the archive. The experiments and their results are described in the [report](report_en.md).

## Scope

Covers the single-API `kComputeLoad` path of `GatherV2`. The rank, the axis, the dtype and the number of vectorized axes are fixed. Dimensions, strides, tiles and the shared temporary buffer may be symbolic. Scheduling gains of fused graphs, dynamic rank and runtime axis are not calibrated.

# Overview

## Software overview

### Project

The previous estimate combined Load, Cast, Muls and Gather. The current [V2 entry](../../../../../v35/att/api_perf_register/ascir_api_perf_v2.cpp) selects a formula in the execution order of [GatherExtend](../../../../../v35/ascendc/api_regbase/gather.h) and outputs `AIV_VEC` and `AIV_MTE2` separately.

### Product environment

Ascend950DT_9582, dav-3510, CANN 9.3.0. AscendC and msprof are used only for collection. Offline fitting depends on Python 3 and NumPy.

## Software functions

A separate probe verifies the path that is actually executed. The production kernel measures incremental cycles. Coefficients are selected by data width and template, and the total cost and the active cycles are estimated separately. The archive keeps the cases, the branches, the device and the per-case errors.

## Design constraints

The case parameters match [GenerateComputeTypeLoad](../../../../../v35/codegen/reg_api_call/reg_gather_api_call.cpp). ATT does not read the runtime index values. The `Adaptive` name is kept because the kernel dispatch and the template identity are unchanged. Outer call counts and standalone Stores are computed by ATT.

## Assumptions and dependencies

The performance target is the incremental cycles of repeated accesses to fixed addresses. `params_shape`, `indices_shape`, the axis position, the inner-axis stride, the offset factors, the negative-index attribute and the temporary buffer ID are passed through from codegen. The parser reads the capacity after reuse by ID. Dynamic inputs usually request 32B, and the actual dispatch is computed from the capacity after reuse.

The formula forms were determined on A5: params of the same width share coefficients, multi-axis scenarios are corrected per template, and similar lines share one set of coefficients. When moving to another chip, these forms are kept and only the coefficients are fitted again. If the branches of the new chip differ noticeably in performance, the formula forms need to be evaluated again.

# Requirements and design

## Overall design

Static conditions are evaluated at compile time, and a condition that cannot be resolved becomes a `TernaryOp` through `GatherSelect`. Branch selection and pipeline routing share the symbolic tile. In the table below, `N` is the number of output tile elements, `D` is the product of the dimensions after the gather axis, `P` is the number of params bytes, `Q` is the number of temporary buffer bytes, and `K=8/sizeof(T1)`.

## Functional requirements

### Functional requirement 1: choosing the workload by execution path

| Priority | Trigger | Processing and output |
|---|---|---|
| VReg | Single-axis params, one vectorized axis, at most 30000 params elements, `Q>8192` | Reserves `align32(P)` and another 63B for INT64 indices. If the remaining space cannot hold one vector, the next path is evaluated. The cost is estimated from the VF count and the chunk count |
| DataCopy | One vectorized axis, inner stride 1, `N>2048`, `D>=2048` | Splits a tile inside one interval into single-segment and multi-segment copies. A tile that crosses an interval goes to Default directly. Each segment is checked for 32B alignment at its destination UB offset |
| ShortVector | `K>1`, inner stride 1, `D<2048`, a gather axis longer than 1, and both `D` and the innermost extent are multiples of K | Loads all params when there are at most 20000 params elements, `Q>8192` and at least 750 indices. Otherwise reads GM directly |
| Default | Any other valid layout, or the fallback after crossing an interval | CASE1, CASE2, CASE3 and CASE4 correspond to the only axis, the first axis, the last axis and a middle axis. The SIMT line is selected by layout |

### Functional requirement 2: assigning pipelines

The inputs are the total cycles T, the active Vector cycles V and the active MTE2 cycles M. When one pipeline reaches twice the other, only T is charged to the dominant pipeline. Otherwise `(V,M)` is output. A dynamic condition selects the expressions of the two pipelines separately. An empty tile costs zero, and a static pipeline that is not used can be omitted. T is not added again on a mixed path.

## Non-functional requirements

### Maintainability

Per-case predictions can be checked against the formulas in the [report](report_en.md) and the [scenario table](results/scenarios.csv). The historical data is in `results/results.csv`, whose `batch` column tells the experiments apart. The 512 boundary, the two-times threshold and the 5% merge tolerance are modeling rules.

### Testability

Use `case_id` and `batch` to trace the measured cycles, the active pipeline cycles and the predictions. Every case takes part in fitting the coefficients, so the errors in the report describe the fit to these cases, not the prediction accuracy on new cases.

### Portability

Counters and coefficients need to be verified again for other devices and CANN versions. The archive and the tools are located independently, and offline recomputation needs no device.

### Reliability

Input ranges, UB, alignment and task counts are checked. Capacities and divisors have safe lower bounds. When the actual offset is unknown, the number of unaligned segments takes its upper bound. When crossing an interval cannot be ruled out, the branch with the higher cost is used.

### Cross-feature impact

| Scenario | Conclusion |
|---|---|
| SuperKernel Python interface | Not involved. No package or option changed |
| SuperKernel C++/AOT interface | Not involved. No exported symbol changed |
| Autofuse graph optimization | Not involved. Graph structure and pass order unchanged |
| Autofuse Codegen/Backend | The model depends on parameter passing. Moving the archive only changed source comments |
| AscendC API / Runtime | Collection reuses the original bench and synchronization. No new production call |
| Python/C++ mixed binding | Not involved. Offline scripts run on their own |
| Build and packaging | The archive takes no part in production builds. Existing CMake targets unchanged |
| Tests and coverage | Tests read the archive and check the generated header and the branches |
| Performance and logging | Adds offline grouped statistics. Kernel time and logs unchanged |
| Compatibility | CSV and report paths moved. The external case path argument is kept. V1 unchanged |

## Performance

### Compile time

Moving the archive adds no production build step. Symbolic modeling iterates over axes, with at most 8 axes. The alignment period only enumerates the power-of-two factors within a block.

### Runtime performance

Offline replay groups the records. The actual errors are given in the report. Ranking and throughput changes of real fused graphs were not measured.

### Memory and artifact size

The runtime reads static tables. Archive CSV files are not embedded in production libraries. The memory of the offline scripts grows with the number of samples.

## Interface design

### New or changed interfaces

No new production interface. `GATHER_ARCHIVE` overrides the archive root. `--batch` selects the experiments to run on the device, and `--cases` selects another test set. See the [README](README_en.md) for how to run them.

### Interface checklist

| Item | Conclusion |
|---|---|
| Interface review and documentation | No new public interface. Tool paths updated |
| Behavior and ABI/API | Model values and ABI unchanged. The default script directories moved |
| Errors and tests | Invalid input is rejected from fitting |

## Software design

### Key data structures

`GatherNodeParams` holds the shapes and the layout. `GatherPipes` holds the two pipelines. `kShortMap` and `kSimtMap` map template keys to shared lines. The final coefficients are listed in the [scenario table](results/scenarios.csv).

### Key technologies and algorithms

The increment removes the one-time initialization and write-back. The total cost is fitted by least squares on the workload, and the active cycles by non-negative least squares. The single-axis small-tile correction is zero at 512, and the slope on the left is constrained to be nonnegative. See [Final formulas](report_en.md#final-formulas).

### Process design

Generate descriptors, verify branches, collect, match tasks, fit in three stages, replay, and generate the coefficient header. Newly collected cases are confirmed by the probe before they are written to the result set.

### Changes to submodules

`tools` holds the kernel, the build files and the Python tools. `att/modeling` holds the experiment records. `v35/att` still holds the compile-time coefficients and the dispatch implementation.

### Error handling

#### System errors

A build failure, a collection timeout or a task mismatch ends that run and keeps the existing logs. Recomputation stops when the archive is missing or a hash does not match.

#### Interface errors

Samples that fail validation do not enter fitting. When a required node parameter is missing or an input type is not supported, ATT uses the compatibility entry.

## Security check

The change was checked against the [coding red lines](../../../../../../docs/guidelines/codeing_redline.md). No account, key or new device interface was introduced. Shapes, capacities and address ranges are checked before collection, and the stream completes before validation. Raw profiling data is not committed.

## Compatibility check

Scripts that refer to CSV files under the former tool directory should use the archive path. Dynamic layouts assume a fixed rank and axis.

## Test design

### Test boundary

From the archived cases and the measured samples to the generated header and the per-case predictions. The model is evaluated with single-kernel evidence only.

### Test case design

| Type | Coverage |
|---|---|
| Pre-run checks | Archive input, layout boundaries, template selection and expected branch |
| C++ UT | Symbolic and static expressions of GatherV2, the two pipelines, the fallback on missing parameters, and codegen |
| RDV | Historical A5 device data, seven execution paths |
| ST/E2E | Fused graphs and whole networks were not run this time |

### Test commands

Run the archived cases as described in the [README](README_en.md#on-device-collection). Build with `cmake --build build --target att_ut -j 8` from the repository root, and run the tests with `--gtest_filter='*Gather*'`.

## Acceptance criteria

The historical data is traceable, every one of the seven paths has samples, and the regenerated header matches the production tables. Per-case predictions and routing are unchanged by moving the data, and the tool directory no longer tracks cases or reports.
