# Introduction

These conventions cover base experiment plans. Later calibrations and their measurement evidence remain
separate runs indexed by the [archive entry](../README_en.md).

The staged parameter-inheritance plan describes retained Base/per-axis/NG2 branches. Current
ATT also has independent whole-API physical 1D and high-core NG2 refits. See the
[selection summary](../summary_en.md#actual-att-selection) for conditions, unit axes, symbolic
pitch guards, and parameter fields. Round1–5 tool models are not automatically exact replays
of all ATT branches.

## Purpose

Define shared NDDMA measurement conventions and archive constraints. The [model summary](../summary_en.md)
describes the overall model; experimental records are organized by dimension and modeling question.

## Scope

Archive GM -> UB `DataCopyNddma` performance experiments without changing ATT, codegen, or runtime behavior.

# Overview

## Software Overview

### Project Context

Establish contiguous base costs, identify noncontiguous corrections, then study inheritance across cores and dimensions.

### Product Environment

Device validation uses AscendC, CANN/runtime, and msprof. Complete measurement environments are not archived;
matching formulas and coefficients does not establish accuracy on other platforms.

## Capabilities

Retain base-model hypotheses, experimental plans, formulas, coefficients, and validation status without copying
old experimental data. Existing additions under root `results/<run_id>/` retain their versions and evidence roles.
Tools are outside this archive.

## Design Constraints

Keep volume, axis order, and measurement conventions consistent. Separate fitting from independent validation.
Figures do not replace raw measurements. Exclude logs, profiling data, binaries, and tool source code.

## Assumptions and Dependencies

The main dependency chain is `contiguous Base -> one-dimensional stride/multicore corrections -> two-dimensional inheritance or high-dimensional axis composition`.
Transaction diagnostics examine one-dimensional terms and two-dimensional inheritance.
Three-dimensional and higher-dimensional experiments validate the same axis model.
Coefficients match the implementation; accuracy evaluation requires missing independent measurements.

# Requirements and Design

## Overall Approach

Plan for parameter identifiability: sensitivity experiments select variables, contiguous experiments
identify Base, one-dimensional controls identify stride/core-count corrections, and two/multidimensional
experiments evaluate inheritance and extrapolation.

## Functional Requirements

### Requirement 1: Consistent Measurement Conventions

1. Description: use comparable variables and targets across modeling experiments.
2. Inputs: dtype, dims, input/output strides, block_dim, repeat, and profiling metrics.
3. Processing: normalize as below. Unnormalized sensitivity metrics remain diagnostic and are not mixed into fitting.
4. Output: predicted and measured cycles per core per transfer.

```text
nddma_mte2_cycles = aiv_total_cycles * normalized(aiv_mte2_ratio)
y = nddma_mte2_cycles / block_dim / repeat
B = logical_total_bytes / block_dim
```

API vectors reverse hardware-loop order. `ls0` is innermost, regardless of whether stride equals 1.
Strides are in elements; physical stride is `stride*dtype_size`, with the main one-dimensional model
using `s=min(is*dtype_size,128)`.

### Requirement 2: Distinguish Versions and Validation Scope

1. Description: verify parameter versions and measured coverage before inheritance.
2. Inputs: experiment cases, complete current parameters, and independent measurements.
3. Processing: record fitting/validation roles and retain only current formulas and coefficients, without reusing metrics from other combinations.
4. Output: conclusions with applicability, errors, and evidence limits.

Base and one-dimensional coefficients use `one_dimensional/parameters.json`, separating top-level retained
groups from `calibrated_physical_1d`. Two-dimensional coefficients use `two_dimensional/results/ng2_model.json`:
retained branches inherit the top-level 1D set; `calibrated_high_core` predicts the whole API independently.
Multidimensional composition masks unit axes; mergeable physical 1D views use the 1D refit instead.
Multidimensional effective strides use absolute differences plus 1, with no extra scale on the axis sum.

## Nonfunctional Requirements

### Maintainability

Organize by sensitivity, one-dimensional, two-dimensional, and multidimensional topics. Include text-only
results within the experiment record. Keep `results/` only for independent parameter files or figures.
Maintain only current parameters; old fitting data and figures are excluded.

### Testability

Groups correspond to source experiments. Distinguish measurements, fitting, independent validation, and pending data.

### Portability

Documents and CSV files are readable directly. Device reproduction depends on source tools and the target
environment; shared coefficients do not guarantee accuracy across platforms.

### Reliability

Complete factors must validate spans, guards, tokens, and pairing. Missing measurements must not produce accuracy claims.

### Cross-Feature Impact

| Scenario | Applicable | Analysis |
| --- | --- | --- |
| SuperKernel Python interface | No | Modeling archive only |
| SuperKernel C++/AOT interface | No | No interface, ABI, or device-validation changes |
| Autofuse graph optimization | No | No graph or pass changes |
| Autofuse Codegen/Backend | No | No template, tiling, or generation changes |
| AscendC API / Runtime interaction | No | Existing experimental interfaces are unchanged; no device program is run |
| Python/C++ bindings | No | No binding changes |
| Build and packaging | No | No compilation or installation integration |
| Testing and coverage | Yes | Check structure, links, and CSV; device accuracy is separate |
| Performance and logging | No | No compilation or execution path changes |
| Compatibility | Yes | Archive paths change; source tools remain unchanged |

## Performance

### Compilation Time

The archive is not compiled. Device builds in the source project are limited to `-j 8`.

### Execution Performance

There are no execution-path changes or new device-performance conclusions.

### Memory and Artifact Size

Retain necessary documents, current parameters, and experimental plans, excluding old figures,
full generated configuration products, logs, and program artifacts.

## Interface Design

### New or Modified Interfaces

No program interfaces change. Case CSV files describe groups; the [case guide](../cases_en.md) defines
their fields and experiment expansion.

### Interface Checklist

| Category | Item | Applicable | Explanation |
| --- | --- | --- | --- |
| Documentation | Interface review | No | No program interface |
| Documentation | Additional documentation | Yes | Case fields and evidence explanations |
| Compatibility | Behavior | Yes | Source-project entry points are unchanged |
| Compatibility | ABI/API | No | No implementation changes |
| Constraints | Constraint errors | No | The archive runs no programs |
| Testing | Independent interface cases | No | Only document/data format checks |

## Software Design

### Key Data Structures

CSV rows describe plans for current models. JSON files store current coefficients and validation status,
not per-sample measurements.

### Key Techniques and Algorithms

Contiguous costs use `alpha+B/T`. Group subtraction, pairing, and parameter inheritance identify
noncontiguous terms. Corresponding design documents contain the formulas.

### Process

Read the plan and case groups, generate/collect using source tools, then update results with fitting
and independent validation clearly separated.

### Submodule Changes

Move the base archive into `modeling/v35/mte2/nddma`, combine its index with existing calibration additions,
and fix source/tool links. Existing calibration samples, parameters, and metrics remain unchanged.

### Error Handling

#### System Errors

The archive performs no workspace restoration, collection, or builds. Tool error handling remains in the source project.

#### Interface Errors

No new callable interfaces exist. Documents identify missing current measurements without substituting old data.

## Safety Check

The archive introduces no accounts/secrets, program logic, resource lifecycle, or ABI/API changes.
Organizing the material is not a complete safety audit of the original experimental programs.

## Compatibility Check

Source tools, parameter files, and entry points remain unchanged. Only archive reading paths change.

## Test Design

### Boundaries

Check documents, links, and CSV files. Model accuracy still depends on source measurements.

### Test Cases

| Category | Checks | Method | Type |
| --- | --- | --- | --- |
| Function/compatibility | Semantic organization, stage records, links, CSV, and source correspondence | Static checks | Manual verification |
| Error conditions | Source/parameter mismatches and missing current accuracy evidence | Compare formulas and coefficients with implementation | Manual verification |
| Performance/cross-feature | No build, execution, or packaging integration | Review changed paths | Manual verification |

Python unit tests in the source project check formulas and configuration generation. System and device
tests check execution and collection. This documentation change adds no pytest/gtest cases and reruns
no device validation.

### Commands

Run `git diff --check` and check Markdown relative links and consistent CSV fields.

## Acceptance Criteria

Provide a top-level model summary and topic index. Group processes by dimension and modeling question,
explaining planning rationale and targets. Text-only reports need no separate results directory.
Exclude old experimental data, tool source code, and local absolute paths. Document validation roles and evidence limits, and
pass link/CSV checks.

### Design Document Checks

- [x] Cross-feature impact: checked each scenario; changes are limited to the archive.
- [x] Safety rules: no program, resource-lifecycle, or interface changes.
- [x] Test design: static archive checks; accuracy scope recorded per modeling question.
- [x] Performance: no changes to compilation or execution performance.
