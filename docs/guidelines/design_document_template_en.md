# Introduction

## Purpose

Describe the Graph-autofusion requirement or design objective, target readers, and expected output of this document.

## Scope

Describe what this design includes and excludes, and specify the involved components (SuperKernel, Autofuse, build/packaging, test framework, and so on).

# Overview

## Software Overview

### Project Introduction

Describe the requirement background, the component it belongs to, and its relationship with existing features.

### Product Environment Introduction

Describe the relationship between this feature and the CANN Toolkit, AscendC, runtime, Python package, run package, or other components. If external APIs are involved, list the API boundaries.

## Software Functions

Outline the main capabilities to be implemented for this requirement. Describe only the set of functions here, without implementation details.

## Design Constraints

List the conditions that constrain the implementation, including but not limited to:

- CANN Toolkit version requirements
- ABI/API compatibility requirements
- Build and packaging path constraints
- Decoupling requirements between SuperKernel and Autofuse
- Performance, memory, logging, and thread constraints

## Assumptions and Dependencies

List the prerequisites that the design depends on. If a prerequisite is uncertain, mark it as "To be confirmed".

# Requirement Analysis and Design

## Overall Description

Describe the overall solution, data flow, control flow, and key module boundaries.

## Functional Requirements

### Functional Requirement 1: {Requirement Name}

1. Introduction

   Describe the requirement behavior. The description must be concise, complete, unambiguous, and verifiable.

2. Input

   Describe the input source, format, range, boundary conditions, and invalid inputs.

3. Processing

   Describe the processing flow, key branches, exception handling, and error codes.

4. Output

   Describe the output results, status changes, and changes to artifact files or logs.

### Functional Requirement 2: {Requirement Name}

Provide details following the same structure.

## Non-functional Requirements

### Maintainability

Describe the code structure, naming, comments, reuse, and constraints for future extension.

### Testability

Describe the test entry, stubs/fixtures, verification methods, and coverage targets.

### Portability

Describe the dependencies on the platform, chip, compiler, Python version, and CANN Toolkit.

### Reliability

Describe the error handling, resource release, exception branches, concurrency, and memory safety policies.

### Cross-Feature Impact

You must read and fill in [cross_feature_check_en.md](cross_feature_check_en.md). Provide item-by-item conclusions in the main text.

## Performance

### Compilation Duration

If `autofuse/optimize`, `autofuse/codegen`, CMake, scripts, or full traversal logic is involved, evaluate the additional time consumed.

### Execution Performance

If runtime scheduling, kernel launch, memory copy, logging, or high-frequency paths are involved, evaluate the execution time consumption and concurrency impact.

### Memory and Artifact Size

Evaluate the sizes of newly added structures, caches, run packages, wheels, and shared libraries, and the impact on resident memory.

## API Design

### Description of Added/Modified APIs

List the API prototype, parameters, return values, error codes, call sequence, and compatibility.

### API Check Items

| Check Item | Sub-item | Involved | Description |
|--------|----------|----------|------|
| API description | Whether an API review is required |  |  |
| API description | Whether supplementary documents are required |  |  |
| API compatibility | Whether the behavior is compatible |  |  |
| API compatibility | Whether ABI/API is compatible |  |  |
| API constraints | Whether errors are clearly reported when constraints are not met |  |  |
| API testing | Whether independent API test cases are required |  |  |

## Software Design

### Key Data Structures

Describe the added or modified data structures, their lifecycles, and ownership.

### Key Technologies/Algorithms

Describe the core algorithms, boundary conditions, and complexity.

### Flow Design

Describe the main flow, exception flow, and rollback/cleanup flow.

### Modifications to Submodules

Describe the modification points of each involved directory or module. Avoid generic descriptions.

### Error Handling

#### System Errors

Describe how to handle errors such as memory allocation failure, file failure, compilation failure, and runtime call failure.

#### API Errors

Describe the externally returned error codes, exceptions, logs, and user-visible messages.

## Security Check

You must read and check [codeing_redline_en.md](codeing_redline_en.md). Focus on:

- Hardcoding of sensitive information and public network addresses
- External input used as an array index, length, offset, or memory allocation size
- Integer overflow, reversal, and division by 0
- Resource lifecycle and release in exception branches
- ABI/API compatibility
- Equivalence and determinism of graph rewriting
- Lifecycle constraints of runtime/aclrt/AscendC APIs

## Compatibility Check

Describe whether existing script parameters, configuration files, installation directories, shared libraries, Python packages, old artifacts, or user code are affected.

## Test Design

### Test Boundary

Describe the test entry, test exit, stub modules, and verification data.

### Test Case Design

| Test Category | Key Test Item | Test Method | Case Type |
|----------|------------|----------|----------|
| Function |  |  | UT/ST/RDV |
| Exception |  |  | UT/ST |
| Performance |  |  | Benchmark/Manual verification |
| Compatibility |  |  | UT/ST |
| Cross-feature |  |  | UT/ST/E2E |

### Test Commands

List the commands that can be directly executed and the expected results. For example:

```bash
sh build.sh -u --module=autofuse_framework -j 8
sh build.sh -s --module=autofuse_e2e -j 8
```

## Acceptance Criteria

List the verifiable acceptance criteria, covering function, testing, performance, compatibility, and document update requirements.
