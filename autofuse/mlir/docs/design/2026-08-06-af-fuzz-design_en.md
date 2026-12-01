# af-fuzz: Torch Automatic Case Generation and Differential Verification Tool Design

> Status: Draft
> Date: 2026-08-06
> Applicable directory: `autofuse/mlir/test/fuzz/`

# Introduction

## Purpose

This document designs `af-fuzz`, an automatic case generation and differential verification tool for the Torch frontend. It enters Autofuse through `torch.compile` and
TorchInductor, and compares the behavior of the CPU reference, Legacy Autofuse, and MLIR Autofuse with the same case.

The tool needs to discover and distinguish compilation crashes, timeouts, inconsistent results, wrong fallbacks, not actually entering Autofuse, coverage gaps, and performance regressions.
Each failure saves the seed, environment information, and replay commands for stable reproduction.

The target readers are maintainers of Autofuse optimize/codegen, MLIR migration, TorchInductor NPU integration, and test infrastructure. This document first defines
an implementable MVP, then describes later capabilities such as coverage guidance, the reducer, and the performance corpus.

## Scope

This design includes:

- adding an independent command-line tool in `mlir/test/fuzz/`, not attached to the default `check-autofuse-mlir`;
- constraint-driven, type-valid, seed-replayable Torch/FX graph and input generation;
- a unified backend contract for PyTorch eager CPU, TorchInductor CPU, Legacy Autofuse NPU, and future MLIR Autofuse NPU;
- dtype/op-specific differential precision rules, exception classification, timeout, and fallback/fusion hit checks;
- saving rules for failure evidence, coverage data, minimal reproductions, and the regression corpus;
- the optional NNSmith integration approach and its boundary with the local MVP generator;
- later execution approaches of nightly fuzz and the standalone performance corpus.

This design does not include:

- taking AFIR or `ScheduledResultInfo` as the common fuzz input;
- implementing a complete constraint solver, coverage-guided search, or a general graph reducer in this phase;
- fabricating `mlir-npu` success results before the official MLIR codegen is integrated;
- modifying the core fusion logic of TorchInductor, torch_npu, or inductor-npu-ext;
- committing random corpora, compiled kernels, profiling, logs, or input tensor data to Git;
- adding fuzz/nightly/performance to daily incremental test targets;
- cross performance comparison between CPU and NPU.

# Overall Description

## Software Overview

### Project Introduction

The current Torch path registers Inductor NPU scheduling/codegen through the external `inductor_npu_ext`. It generates AscIR and then calls
`autofuse.pyautofuse.Autofuser` of this repository: `Autofuser.schedule()` enters the legacy `optimize::Optimizer`,
and `Autofuser.codegen()` finally calls `Codegen::GenerateForInductor()`.

`ENABLE_AUTOFUSE_MLIR` currently controls only the build. Even when enabled, actual execution still goes through legacy Codegen; setting
the unified dump prefix (`ascir::utils::GetDumpFilePrefix()`) only additionally generates AFIR debug files. `AF_MLIR_CODEGEN=off|on|compare` and the official MLIR lowering
are not yet integrated into the product path.

Therefore, the MVP can execute Legacy NPU but not MLIR NPU. When the user requests `mlir-npu`, the tool must return `unavailable`
and must not silently switch to Legacy. Enable that backend after the official routing is integrated.

### Product Environment

- eager CPU and Inductor CPU depend on a PyTorch version matching the target NPU environment;
- Legacy NPU depends on torch_npu, inductor-npu-ext, `autofuse.pyautofuse` built and installed from this repository, the CANN Toolkit, and an NPU;
- MLIR NPU additionally depends on the build artifacts of `ENABLE_AUTOFUSE_MLIR=ON` and the runtime routing yet to be implemented;
- NNSmith is only an optional test dependency of a fixed version, pre-installed by the test environment, with no source copy and no network download at build time;
- `af-fuzz` does not enter the run package, wheels, or product shared libraries, and does not affect deliverables by default.

## Software Functions

The main flow of the tool is "generate once, execute in isolation, compare uniformly":

1. Generates valid Torch/FX cases from the seed, op set, dtype, rank, shape caps, and topology constraints.
2. Derives each backend's inputs from the same CPU inputs, and executes eager CPU, Inductor CPU, Legacy NPU, and, when available, MLIR NPU separately.
3. Uses eager CPU as the semantic reference and compares outputs by dtype and Op rules; Inductor CPU is reported separately as an independent compilation path.
4. Classifies generation, compilation, execution, timeout, differential results, Autofuse hits, and fallback separately.
5. Saves failure evidence and replay information. Graph simplification, coverage guidance, and a stable regression corpus are added later.
6. Performance compares only Legacy and MLIR in the same NPU environment, and separates compilation time from kernel execution time.

## Design Constraints

- The common input is fixed to the generated Torch/FX case and the same set of logical inputs;
- The random source must be controlled by an explicit seed, and traversal and output orders must be stable;
- The MVP uses a local generator with a small set of rules by default, and NNSmith is integrated optionally through an adapter;
- Each backend executes in an independent process, and the worker is terminated after timeout to avoid polluting subsequent cases;
- NPU inputs are produced by copying the same CPU tensors, not generated randomly separately;
- eager CPU is the primary oracle; Inductor CPU failures are reported separately and must not automatically replace eager results;
- Floating-point comparison must define dtype/op tolerances and NaN/Inf and signed-zero rules; integers and bool are compared exactly by default;
- When `legacy-npu` or `mlir-npu` executes successfully but generates no fused kernel, it must not be recorded as an Autofuse verification pass;
- Performance compares Legacy NPU and MLIR NPU only on the same device, version, inputs, and configuration;
- Default runs must not produce high-frequency INFO logs; detailed graphs, kernels, and profiling artifacts are kept only on failure or explicit debug;
- All build commands are limited to `-j 8`; fuzz/nightly/performance are not added to `check-autofuse-mlir`;
- Temporary artifacts are written to a user-specified directory or the system temporary directory, not into the source tree;
- No unimplemented directories or empty abstractions are pre-created.

## Assumptions and Dependencies

- It is assumed that the target NPU environment provides compatible versions of PyTorch, torch_npu, and inductor-npu-ext; the concrete version matrix is to be confirmed by the CI/NPU environment;
- It is assumed that the MVP first covers static shapes, forward inference, and operators without random semantics; training, backward, and dynamic shapes are added in later phases;
- It is assumed that `autofused_*` and `fuse_summary.csv` in the debug directory of inductor-npu-ext can serve as the current fusion hit evidence;
- `inductor_npu_ext.lowering.common._summary` can be used for supplementary observation during development, but it is a private API and not a long-term compatibility contract;
- To be confirmed: the nightly NPU queue, device isolation, per-case/per-batch timeout, and performance noise thresholds;
- To be confirmed: the environment variable/API of the official MLIR codegen routing, failure returns, and the compare mode output format;
- To be confirmed: whether inductor-npu-ext accepts a new public, structured, zero-resettable compilation statistics interface.

# Requirement Analysis and Design

## Overall Description

The main data flow is as follows:

```text
seed + generation config
    -> CaseSpec (stable, serializable)
    -> Torch FX GraphModule + CPU inputs
        -> eager-cpu       -> reference outputs
        -> inductor-cpu    -> independent compiled outputs
        -> legacy-npu      -> NPU outputs + fusion/fallback evidence
        -> mlir-npu        -> NPU outputs + fusion/fallback evidence (after routing is available)
    -> correctness oracle + outcome classifier
    -> result.json / failure reproducer / coverage summary
```

`CaseSpec` is separated from the execution layer, and each module carries a single responsibility:

- the generator generates valid graphs, input descriptions, and feature labels;
- the backend executes cases in isolated processes and returns a unified `BackendResult`;
- the observer converts the debug artifacts of external backends into `FusionEvidence`;
- the oracle compares only structured results and does not parse backend logs directly.

The MVP implements only files with actual users: the CLI, the rule generator, the backend runner, the correctness oracle, and the corresponding pytest. Coverage feedback,
the reducer, the performance runner, and corpus management are added when entering the next phase.

## Functional Requirements

### Functional Requirement 1: Deterministic Valid Case Generation

1. Introduction

   Generates static Torch FX graphs with an explicit seed and whitelist rules. The generation phase guarantees dtype, rank, broadcast, and parameter validity of each Op,
   and does not hand obviously invalid cases to backends.

2. Input

   `seed`, node count range, allowed op/dtype/rank, the maximum element count per tensor, and shape bounds. Invalid ranges, an empty op set,
   non-positive node counts, and element count overflow must be rejected before materialize.

3. Processing

   The MVP uses local rules to generate chains containing at least two fusable compute nodes; shapes are generated first and input shapes are derived by broadcast rules;
   a local `random.Random(seed)` is used, and Torch inputs use an independent `torch.Generator().manual_seed(seed)`. The later NNSmith adapter
   calls the fixed-version `model_gen(..., seed=..., rank_choices=..., dtype_choices=...)` and converts the results into the same case contract.

4. Output

   A stable serializable `CaseSpec`, the FX `GraphModule`, CPU inputs, graph features, and one `--seed` replay command.

### Functional Requirement 2: Isolated Multi-Backend Execution

1. Introduction

   Executes the CPU reference and the Autofuse NPU paths for the same case. Each backend uses an independent process to avoid crashes, compilation caches, and environment variables
   polluting other results.

2. Input

   `CaseSpec`, logical inputs, backend names, timeout, device ID, and backend configuration.

3. Processing

   The worker re-materializes the case; sets debug/cache environments before compilation; records the compile and execution phases; the NPU path
   copies the CPU inputs to the same target device and synchronizes before fetching outputs. The parent process terminates the worker on timeout and classifies
   signals/exit codes as crash or timeout. Returns `unavailable` when dependencies, devices, or MLIR routing are absent, without disguising as skip/pass.

4. Output

   `BackendResult`, containing status, failed stage, outputs, durations, exception summary, versions, device, and `FusionEvidence`.

### Functional Requirement 3: Correctness and Exception Differential

1. Introduction

   eager CPU is the semantic reference. Other backends are compared against it separately; the compilation stability of Inductor CPU is still kept as an independent result.

2. Input

   The backend output trees, output dtype/op labels, and the tolerance profile.

3. Processing

   First validates the output tree, shapes, and dtypes; integers/bool are compared exactly; floating points are handled by the following table by default. NaN must appear at the same positions, and Inf must
   be at the same position with the same sign. The MVP ignores `+0/-0` differences and counts them separately; only op profiles that explicitly require signed zero escalate to failure.

   | dtype | MVP `rtol` | MVP `atol` | Description |
   |---|---:|---:|---|
   | `float32` | `1e-4` | `1e-5` | elementwise/broadcast baseline |
   | `float16` | `1e-3` | `1e-3` | elementwise/broadcast baseline |
   | `bfloat16` | `1.6e-2` | `1.6e-2` | enabled after confirmation by the later NPU environment |
   | integer/bool | `0` | `0` | exact comparison |

   reduce, transcendental, and mixed-precision operators must use independent profiles, and combinations without defined profiles must not enter the fuzz whitelist.

4. Output

   For each backend: pass/fail, maximum absolute/relative error, the first differing position, and the `crash/timeout/compile-error/runtime-error/
   mismatch/unavailable` classification.

### Functional Requirement 4: Autofuse Hit and Fallback Observation

1. Introduction

   Successful model execution does not mean Autofuse has been verified. The tool also needs to confirm that this execution actually generated Autofuse fused kernels.

2. Input

   The backend debug directory, fusion summary, lower/fallback statistics, and generated kernel metadata.

3. Processing

   The MVP counts the `autofused_*` kernel directories in the isolated working directory and reads the existing `fuse_summary.csv`; it can also read the LowerSummary snapshot of
   inductor-npu-ext on compatible versions. The evidence source must be recorded. When there are no fused kernels, the status is `not-exercised`;
   when there is a fallback, the op, reason, and count are recorded. Later, a public structured interface should be added to inductor-npu-ext to replace the private object/directory conventions.

4. Output

   `FusionEvidence`: `autofuse_entered`, `fused_kernel_count`, `fused_subgraph_sizes`, `lowered_ops`,
   `fallback_ops`, `fallback_reasons`, and `evidence_source`.

### Functional Requirement 5: Failure Saving and Replay

1. Introduction

   Every failure must be replayable with the seed and environment information, but random inputs, kernels, and large logs must not enter Git.

2. Input

   `CaseSpec`, backend results, versions, CLI arguments, FX graph text, and input metadata.

3. Processing

   Raw failures are written to an explicit `--artifact-dir` or the system temporary directory; atomic directory naming avoids concurrent overwrites; only shape/dtype/
   stride/value-domain metadata and the necessary small reproduction data are saved. Paths, per-file limits, and total size caps are validated before saving. Cleanup acts only on
   the explicitly owned directories of this run. The reducer later works in the order of removing ops and simplifying shape/dtype, re-validating the same failure signature at every step.

4. Output

   `result.json`, `case.json`, `fx_graph.py`/`fx_graph.txt`, version manifests, the minimal replay command, and optionally small input files.
   Only reproductions confirmed manually as stable and minimized may enter `corpus/correctness/` or `corpus/performance/`.

### Functional Requirement 6: Coverage and Performance Extensions

1. Introduction

   Later, cases are kept by coverage value, and Legacy/MLIR performance is compared on a fixed NPU corpus.

2. Input

   Graph structure, FusionEvidence, Autofuse/MLIR pass hits, kernel profiles, and the stable corpus.

3. Processing

   Coverage dimensions include op, pair/triple, chain/diamond/fan-in/fan-out, multi-output, dtype/rank/shape/layout, tile/UB/tail-block/
   multi-core boundaries, Schedule Cases, AFIR passes/patterns, and placement/queue/buffer strategies. Performance warms up and measures repeatedly separately, with compile
   time separated from kernel time; Legacy/MLIR are compared only on the same device/version/inputs/configuration, reporting median, P90, and geometric mean.

4. Output

   The coverage summary, a list of valuable seeds, a stable performance report, and a list of threshold regressions.

## Non-functional Requirements

### Maintainability

- Backends, generators, and observers use small explicit protocols, avoiding inheriting complex frameworks;
- op validity and tolerance are data tables, not scattered in runner branches;
- external private APIs are used only within a single adapter, with version checks;
- the MVP does not create empty reducer/coverage/performance directories;
- the NNSmith adapter composes public Python APIs directly, without copying or patching upstream source code.

### Testability

- UTs without Torch/NPU cover seed stability, rule validity, configuration validation, result classification, and artifact limits;
- CPU pytest with PyTorch covers FX materialize, eager/Inductor differential results, and failure replay;
- NPU ST in an independent environment covers real fusion hits, fallback, and timeout isolation;
- MLIR NPU E2E is enabled after the production routing is integrated, without substituting AFIR dumps for execution validation.

### Portability

- The CLI and pure logic layer support the project's Python baseline; Torch/torch_npu versions are bounded by the environment matrix;
- CPU paths must not import torch_npu; NPU dependencies use lazy imports;
- No chip model is hard-coded, and device capabilities are queried from the torch_npu/CANN environment;
- Process isolation prefers Python `spawn` or explicit subprocesses, avoiding dependence on Linux-only `fork` state.

### Reliability

- Each backend runs in its own process, with the parent process responsible for timeout, exit codes, and artifact collection;
- Sub-processes do not pass NPU tensors across processes, only serializable CaseSpec/result summaries;
- File writes use the work directory of this run, closing handles on exceptions and keeping failure evidence;
- Caps are set for input element counts, rank, dimensions, and artifact sizes and validated before use;
- Replay checks schema/version, and unknown fields are not silently accepted to change semantics.

### Feature Cross-Impacts

| Scenario | Applicability | Analysis |
|---|---|---|
| SuperKernel Python API | Not applicable | The tool lives in the Autofuse MLIR test directory and does not modify the SuperKernel Python package, options, wheels, or pytest |
| SuperKernel C++/AOT API | Not applicable | `libascendsk.so`, AOT, RDV, and their ABI/API are not modified |
| Autofuse graph optimization | Applicable | Legacy NPU covers real ASCIR/optimize; the tool itself does not change graph optimization logic, and failures are classified by backend |
| Autofuse Codegen/Backend | Applicable | Verifies codegen, tiling, kernel compilation, and execution through `GenerateForInductor`; dual-path verification is added after MLIR routing is complete |
| AscendC API / Runtime interaction | Applicable | Tests indirectly execute the existing NPU backend; no direct `rt*`/`aclrt*`/AscendC calls are added, and workers synchronize before exit |
| Python/C++ mixed binding | Applicable | The Legacy path goes through `autofuse.pyautofuse`; the MVP does not change bindings, and a later structured statistics interface at the binding layer needs separate review and testing |
| Build and packaging | Applicable | Adds independent test scripts/optional dependencies, not entering the default CMake, run package, or wheels; network download of NNSmith at build time is forbidden |
| Testing and coverage | Applicable | Adds pure Python UTs, CPU pytest, NPU ST/nightly, and future MLIR NPU E2E |
| Performance and logging | Applicable | Default short runs do not profile; debug/performance are enabled on demand with artifact limits, and performance only compares within NPU |
| Compatibility | Applicable | Existing APIs/ABI/default targets are not changed; external private observation is wrapped only as a temporary adapter with no compatibility promise |

## Performance

### Compilation Duration

`af-fuzz` does not join the default build or `check-autofuse-mlir`, so daily incremental builds have no added duration. CPU/NPU compilation is triggered per seed,
and nightly can be parallelized under control by worker count; the NPU device uses a single worker by default to avoid compilation memory and device contention. Cache hits can mask compilation problems,
so stability fuzz uses an independent cache per worker by default; the performance corpus explicitly distinguishes cold compilation from warm execution.

### Execution Performance

The tool does not modify the product runtime path. Debug statistics and artifact persistence are enabled only in fuzz workers. Performance mode warms up first, then synchronizes and samples repeatedly;
compile time is not mixed into kernel time. CPU time must not be used as the conclusion of NPU performance.

### Memory and Artifact Size

Caps are set for per-tensor element counts, total input bytes per case, per-artifact size, and total artifact size. Random corpora save only seeds and
metadata by default; kernels/debug/profiling are saved to ignored directories and cleaned by retention policies. The tool does not enter the product package and adds no resident shared-library memory.

## API Design

### Added/Modified API Description

The MVP externally adds only a test CLI:

```text
python3 mlir/test/fuzz/af_fuzz.py \
  --seed <uint64> \
  --backends eager-cpu,inductor-cpu[,legacy-npu,mlir-npu] \
  --timeout-seconds <positive-int> \
  --artifact-dir <path>
```

Exit codes: `0` means all requested and available backends meet the acceptance criteria; `1` means failures were found or the NPU did not actually enter Autofuse; `2`
means parameter/environment errors. Requesting `mlir-npu` when routing does not exist returns `unavailable` and exits with an environment error; falling back to Legacy is forbidden.

Internal protocols:

```text
Generator.generate(config, seed) -> CaseSpec
Backend.run(case_spec, inputs, run_config) -> BackendResult
Observer.collect(work_dir, backend) -> FusionEvidence
Oracle.compare(reference, candidate, tolerance_profile) -> ComparisonResult
```

The MVP does not modify existing C/C++/Python product APIs. If a structured statistics interface is added to inductor-npu-ext or pyautofuse in the future, it is designed,
reviewed, and tested separately, not authorized by default in this design.

### API Checklist

| Check item | Sub-item | Involved | Description |
|---|---|---|---|
| API description | Whether API review is needed | No (MVP) | Only a test CLI; future product/external statistics APIs need separate review |
| API description | Whether supplementary documentation is needed | Yes | `mlir/test/fuzz/README.md` describes the environment, commands, results, and replay |
| API compatibility | Whether behavior is compatible | Yes | Existing paths are not changed, and the new CLI arguments have fixed semantics from the first version |
| API compatibility | Whether ABI/API is compatible | Yes | The MVP does not modify the product ABI/API |
| API constraints | Whether violations are reported clearly | Yes | Parameters, dependencies, devices, and MLIR routing report unavailable/error separately |
| API testing | Whether independent API cases are needed | Yes | pytest covers argument validation, exit codes, and the result schema |

## Software Design

### Key Data Structures

- `CaseSpec`: schema version, seed, input specifications, ordered op list, output references, and feature labels; must not contain live tensors;
- `TensorSpec`: dtype, shape, stride/layout, and value domain; all dimensions are bounded positive integers;
- `BackendResult`: backend, status, stage, outputs/metadata, compile/run time, error, version, device, and evidence;
- `FusionEvidence`: Autofuse entry, fused kernel/subgraph counts, lower/fallback statistics, and the evidence source;
- `ComparisonResult`: structure/dtype/shape checks, tolerances, errors, NaN/Inf/signed-zero statistics, and the failure signature.

Objects are held by a single case/worker; file artifacts are held and cleaned by the case work directory of the parent process. NPU tensors exist only in the worker.

### Key Technologies/Algorithms

- Local generator: selects rules in topological order, derives candidate ops from known tensor types, and inserts only when constraints are satisfied; complexity is
  `O(node_count * candidate_count)`, and the MVP node count is small;
- NNSmith adapter: reuses Z3 constraint generation and limits opset/dtype/rank/element counts; errors immediately if the fixed-version interface does not match;
- Differential: flattens the same output tree recursively and compares tensor by tensor, linear in the number of output elements;
- failure signature: backend + stage + exception type/first line or mismatch category, used by the reducer to keep failure semantics;
- coverage key: uses stable op names, topological order, dtype/rank/boundary buckets, not object addresses or unordered container orders.

### Flow Design

Normal flow: parse configuration, generate and validate `CaseSpec`, run eager CPU to establish reference results, execute other backends, collect fusion evidence,
complete the differential results, and write summaries. Successful cases clean artifacts by retention policy, and failed cases keep the minimal evidence needed for replay.

Exception flow: invalid generation configuration is rejected before execution; worker timeout or crash is classified by the parent process; successful NPU execution without fusion evidence is recorded as
`not-exercised`; the case directory is kept on differential failure; `unavailable` is returned when MLIR routing is not implemented.

Rollback flow: the MVP only adds an independent directory and documentation, without changing default entries; deleting the independent directory rolls back, without affecting product build and execution.

### Changes to Submodules

| Directory/Module | Change |
|---|---|
| `mlir/test/fuzz/` | Adds the CLI, minimal generation/execution/comparison implementation, README, and pytest |
| `mlir/docs/design/` | Adds this design document |
| `mlir/docs/README.md` | Adds the design index |
| `mlir/test/CMakeLists.txt` | Not modified by the MVP; later only an independent explicit target is added, and attaching to the default check is forbidden |
| `compiler/py_module/` | Not modified by the MVP; a future public observation interface is handled separately |
| `inductor-npu-ext` | Not modified currently; it is recommended to provide a structured statistics API later |

### Error Handling

#### System Errors

Missing dependencies, invisible NPU, compilation failure, kernel load/launch failure, file failures, and worker timeout are all converted into results with a stage;
the original exception type and the first segment of the traceback must not be swallowed. Temporary directory creation failure stops immediately, and cleanup handles only directories explicitly owned by this run.

#### API Errors

The CLI returns exit code `2` for unknown backends and invalid seed/timeout/shape caps. Backend unavailable and case failure are displayed separately.
The JSON schema is versioned; unknown versions are rejected for reading. Running Legacy silently because MLIR is unavailable is forbidden.

## Security Check

- No hard-coded keys, accounts, public network IPs, domains, chip models, or network names; dependencies are pre-installed by the environment and declared in version manifests;
- seed, node count, rank, shape, element count, total input bytes, and artifact size undergo range and multiplication overflow checks before use;
- `rt*`/`aclrt*`/AscendC APIs are not called directly; the NPU lifecycle is managed by PyTorch, with explicit synchronization before timing/fetching outputs;
- Ownership of workers, files, and temporary directories is explicit, and exception branches close/terminate and keep necessary evidence;
- Product graphs are not modified; generated graphs follow stable rules, and serialization and coverage keys do not depend on unordered traversal or object addresses;
- High-frequency debug logs are off by default, enabled only explicitly in fuzz workers and bounded by artifact limits;
- The product ABI/API is not modified; future Python/C++ statistics bindings must separately check reference counting, the GIL, and exception conversion;
- Random artifacts, kernels, logs, coverage, and profiling do not enter the repository;
- No cross-SO cleanup logic is added at exit, and the external private `_summary` is only read as a snapshot, with no new global destructor registered.

## Compatibility Check

The MVP does not change existing build options, script arguments, installation directories, shared libraries, Python packages, or user models. `ENABLE_AUTOFUSE_MLIR=OFF`
keeps full independence from MLIR; `--no-autofuse` and default test targets are unaffected. The first-version schema/arguments of the new CLI are fixed in the README; later
incompatible changes need to upgrade the schema version. Actual versions of NNSmith, Torch, and inductor-npu-ext are recorded, and private interfaces must not be assumed across versions.

## Test Design

### Test Boundary

Pure logic UTs take `CaseSpec`/fake backend results as input and validate generation, validation, classification, and serialization. CPU integration tests use real FX
`GraphModule` as the boundary. NPU ST uses the output of `torch.compile(..., options={"npu_backend": "ascendc"})` and fusion evidence as
the exit, without mocking pyautofuse. MLIR NPU must go through the official routing and execute kernels, with AFIR dumps only as supplementary evidence.

### Test Case Design

| Test category | Key test item | Test method | Case type |
|---|---|---|---|
| Function | Same seed gives the same CaseSpec, different seeds vary, valid chain/broadcast | Fixed-seed comparison of serialized results and shape derivation | pytest UT |
| Function | eager CPU consistent with Inductor CPU | Real compilation and execution of small float32/float16 graphs | pytest ST |
| Function | Real fusion of Legacy NPU | Check outputs and `fused_kernel_count > 0` | NPU ST |
| Exception | Invalid configuration, missing dependencies, missing MLIR routing | Check status, exit codes, and error text | pytest UT/ST |
| Exception | compile/runtime crash and timeout | Fake worker/controlled failure cases | pytest UT/ST |
| Precision | NaN/Inf/signed-zero, integer/bool, tolerance boundaries | Construct tensor outputs and check item by item | pytest UT |
| Replay | case/result schema and seed replay | Regenerate after saving and compare graph/input metadata | pytest UT |
| Performance | Legacy/MLIR cold compilation and warm kernel | Fixed NPU corpus, warm-up and repeated sampling | Benchmark/nightly |
| Compatibility | Default MLIR check and product build unchanged | Confirm no default target is registered; full regression when necessary | UT/build |
| Feature cross-impact | optimize/codegen/pyautofuse/Inductor full chain | Real NPU E2E and fusion evidence | NPU E2E |

### Test Commands

MVP pure logic and CPU environment:

```bash
python3 -m pytest mlir/test/fuzz -v
python3 mlir/test/fuzz/af_fuzz.py --seed 1 --backends eager-cpu,inductor-cpu
```

Legacy NPU environment:

```bash
python3 mlir/test/fuzz/af_fuzz.py --seed 1 --backends eager-cpu,legacy-npu --timeout-seconds 300
```

After MLIR routing is implemented:

```bash
python3 mlir/test/fuzz/af_fuzz.py --seed 1 --backends eager-cpu,legacy-npu,mlir-npu --timeout-seconds 300
```

If the MLIR/C++ integration is modified, also run:

```bash
bash scripts/test/run_autofuse_test.sh -u -m mlir -j 8
```

## Acceptance Criteria

MVP:

- The same seed generates the same CaseSpec, FX structure, and input metadata under the same version/config;
- The first batch of static chain/broadcast float32/float16 cases can execute on eager CPU and Inductor CPU with correct differential results;
- The Legacy NPU environment can execute the same inputs, outputs pass per profile, and only `fused_kernel_count > 0` records an Autofuse verification pass;
- crash, timeout, compile/runtime error, mismatch, fallback, not-exercised, and unavailable are distinguishable;
- Failures are replayable with a single seed command, and successes keep no large artifacts by default;
- `mlir-npu` fails clearly when the official routing does not exist, without Legacy impersonation;
- All pytest cases pass, with no new default build/test duration, and no random artifacts entering Git.

Later full acceptance:

- Coverage metrics include op, pair/triple, topology, dtype/rank/shape/layout, Autofuse entry rate/fallback, and backend features;
- The fixed correctness corpus can run Legacy/MLIR NPU simultaneously and classify Legacy-only, MLIR-only, and common failures;
- The fixed performance corpus reports compile time, kernel median/P90/geometric mean, and threshold regressions;
- Stable minimal reproductions output by the reducer enter the regression corpus only after manual confirmation.

### Design Document Check Results

- [x] Cross-feature impacts: checked item by item for SuperKernel, Autofuse optimize/codegen, AscendC/runtime, Python/C++ bindings, build delivery, testing, performance logging, and compatibility.
- [x] Coding red lines: sensitive information, input ranges/overflow, resource lifecycles, ABI/API, graph determinism, logs, runtime interfaces, and temporary artifacts have been checked, with no design violations.
- [x] Test design: pytest UT, CPU ST, Legacy/MLIR NPU E2E, exception/timeout, precision, replay, and the performance corpus are covered.
- [x] Performance evaluation: compilation duration, execution performance, and memory/artifacts are evaluated separately, and CPU/NPU cross performance conclusions are forbidden.
