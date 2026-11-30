# NPU Cases

This directory verifies compilation, code generation, and NPU numerical results through Torch / Inductor, containing basic elementwise, broadcast, and
Reduce cases. Device tests do not connect to the host `check-e2e`; the offline self-test of the runner connects to `check-ut`.

| Entry | Purpose |
|---|---|
| `autofuse/mlir/scripts/npu.py` | Syncs code by commit from local, builds, and starts device regression |
| `run.py` | Runs and summarizes tests per the list in a configured NPU environment |
| Case scripts | Run or debug one case individually |

## Starting Device Regression from Local

The device needs CANN, LLVM, torch_npu, and build dependencies installed. Initialize the dedicated workspace on first use, then put third-party
dependencies into `deps/`. Do not use a development directory with existing uncommitted changes.

```bash
python3 autofuse/mlir/scripts/npu.py --host <SSH alias> --root /mnt/workspace/af-npu init

python3 autofuse/mlir/scripts/npu.py --host <SSH alias> --root /mnt/workspace/af-npu run \
  --commit HEAD \
  --cann <device CANN directory> --llvm <device LLVM directory> \
  --deps /mnt/workspace/af-npu/deps/third_party \
  --cann-cmake /mnt/workspace/af-npu/deps/cann-cmake

python3 autofuse/mlir/scripts/npu.py --host <SSH alias> --root /mnt/workspace/af-npu status <run_id>
```

- Syncs the specified commit through a Git bundle, with no push needed. Uncommitted changes are excluded. LFS files keep their pointers.
- The device uses fixed `source/` and `build/` directories, installs run artifacts to `build/dev-install/`, and stores logs in `runs/<commit>-<run-id>/`.
- Tasks run in the background, and SSH disconnection does not affect the run. Only one task is allowed per workspace at a time.
- Incremental build defaults to `pyautofuse -j 8`. The build is cleaned automatically when the build configuration changes, and `--clean-build` can be forced.
- Each round runs `cmake --install` in the manner of `test/run_npu_e2e.sh`, rebuilding `build/dev-install/`;
  it verifies the Python module sources, dynamic library paths, build hash, and device availability, and skips the cases on failure.
- Python defaults to `/usr/bin/python3.12` and the stdlib prefix to `/usr`, changeable through `--python` and
  `--python-home` respectively.

The full MLIR list runs serially by default. Use `--group reduce` or `--id load_store_direct` to narrow the scope.
A successful submission only means the task has started. **Only `phase=complete` with `returncode=0` in `status.json` means passed**.
Detailed logs are in `build.log`, `test.log`, and `cases/` under the run directory.

When the run artifacts are installed by the project scripts, use `run.py --install-dir <build/dev-install> --build-dir <build/autofuse>`
to run the full list. That mode creates no overlay and prefers the Python packages and dynamic libraries of the install directory.

## Running the List on the Device

Execute in a device environment with CANN loaded and a matching build:

```bash
python3 autofuse/mlir/test/e2e/npu/run.py --list
python3 autofuse/mlir/test/e2e/npu/run.py --group smoke
python3 autofuse/mlir/test/e2e/npu/run.py --id load_sum_store
python3 autofuse/mlir/test/e2e/npu/run.py                   # Full list
python3 autofuse/mlir/test/e2e/npu/run.py --group reduce --calibrate
```

`cases.py` defines scripts, arguments, environment variables, and expected results. One script can register multiple entries under different plans, and each entry uses
an independent subprocess to keep ATT DFX configurations from affecting each other. Single scripts and the unified entry share the grading logic.

### Result Grading

- Numerical mismatch, execution errors, non-zero subprocess exits, or missing expected results are all judged as failures.
- With `expect` configured, a measured result worse than expected fails, and a better one prompts a baseline update. Without configuration, supported boundary
  statuses are not judged as failures separately.
- `PASS_FALLBACK` means the numerics pass but a known rejection diagnostic appeared, and does not mean the full MLIR pipeline passed.
- `--calibrate` only outputs suggested expectation configurations without modifying files. Cases exiting abnormally produce no baseline.

### Environment and Concurrency

`support/device_env.py` configures the overlay and dynamic library paths and verifies Python module sources, ensuring matched
sources and build artifacts. Use `--build-dir` and `--overlay` to specify paths. When running `run.py` alone and the source has deleted
Python files, use `--rebuild-overlay` to clear leftovers. Do not skip preflight in normal regression.

The default is `--jobs 1`. `--jobs 2` assigns independent devices to two workers, but device binding has not been verified on real hardware,
so serial is recommended for now.

`run.py` uses the current Python interpreter and its stdlib prefix by default, preserving the priority of the overlay and build dynamic library paths.
If another interpreter is selected through `AF_NPU_PYTHON`, also set `AF_NPU_PYTHONHOME` to that interpreter's
`sys.base_prefix`. Do not use `/usr` as a universal prefix for all interpreters.
Preflight verifies module sources and actually imports the required modules. On missing Python dependencies or incompatible dynamic libraries it stops directly,
keeping environment failures out of case numerical results.
Overlay files are copied within the same directory first and then atomically replaced, avoiding truncating extensions already loaded by other processes.
Concurrent tasks should still use independent overlays and working directories.

Build artifacts must also match the running system's ABI: extensions and dynamic libraries built in a container should run in the same system environment,
and cannot be moved directly to a host with older glibc. When a real device is needed, mount the local devices and drivers into a matching runtime container, verify
NPU eager first, and then run the list. Keep the preflight checks to confirm all modules come from this round's overlay.

## Offline Self-Test

No NPU needed. It covers list consistency, grading, abnormal exits, environment configuration, and the commit sync flow:

```bash
python3 autofuse/mlir/test/e2e/npu/support/test_run_entry.py
python3 autofuse/mlir/test/e2e/npu/support/test_allload_cases.py
python3 autofuse/mlir/test/e2e/npu/support/test_npu_session.py
# In builds with MLIR tests configured, you can also run them together:
cmake --build build --target check-npu-runner-offline -j 8
```

## Test Framework Introduction

The simple test framework: `support/npu_runner.py`.

### Function Introduction
Later cases only need to define the computation graph of a `torch.nn.Module` and the input shapes,
and pass the case name, graph-building function, and input shapes to `NpuRunner.main()` at the entry. The utility class automatically generates fixed random CPU inputs,
runs CPU eager per shape group to produce expected outputs, and then runs NPU eager, Inductor, and profiling.

### Arguments Introduction
`--mode mlir|legacy|both`, three modes:
* `mlir`: The default mode, using the MLIR-Codegen backend (`--mlir_codegen_config=mlir`);
* `legacy`: Uses the old path (`--mlir_codegen_config=none`);
* `both`: Runs `legacy` and `mlir` separately, outputting both routes' intermediate results under the `--work-dir` directory.

`--dynamic`, two scenarios:
* `dynamic=False`: The default scenario with static-shape inputs;
* `dynamic=True`: Dynamic-shape inputs;

`--steps`: Execution count, defaulting to `100`, meaning 100 executions with `profiling` enabled. Set `0` to disable it.
`--device`: Specifies the hardware resource ID, defaulting to `npu:0`.
`--work-dir`: The path for persisting intermediate results, defaulting to the current directory with the same name as the test case.

## Running Cases

### Code Example

```python
import sys

from support.npu_runner import NpuRunner

INPUT_SHAPES = ((128, 50), (128, 50))


def build_module(torch):
    class Model(torch.nn.Module):
        def forward(self, x, y):
            return torch.add(x, y)

    return Model()


if __name__ == "__main__":
    sys.exit(NpuRunner.main("MY_CASE", build_module, INPUT_SHAPES))
```

The entry uses `NpuRunner.main` instead of `NpuRunner.run`: the former captures stderr at the fd level, grades with a unified vocabulary,
prints one machine-readable result line for `run.py` to reconcile, and has a non-zero exit code only for real defects. `run` is reserved for callers that need the returned tensors.
It rethrows exceptions as-is, making all failures look the same—recorded support boundaries and real defects cannot be distinguished.

### Environment Setup

The script sets `--mlir_codegen_config=mlir` in `AUTOFUSE_DFX_FLAGS` and `TORCH_COMPILE_DEBUG=1` by default.

When going through `run.py`, you **do not need to set** the following yourself. It sets them up per §2.4 and verifies them before running (see 'Environment and Concurrency'). Only manual single-script runs need the following:

```bash
# The build/autofuse directory of the current repository, which should contain libaihac_codegen.so
export AUTOFUSE_BUILD_DIR=/path/to/autofuse/build/autofuse

# Remote example: /home/developer/autofuse/build/autofuse
export LD_LIBRARY_PATH="${AUTOFUSE_BUILD_DIR}:${AUTOFUSE_BUILD_DIR}/graph_metadef/graph/ascendc_ir:${AUTOFUSE_BUILD_DIR}/graph_metadef/graph/expression:${LD_LIBRARY_PATH:-}"

# If using the current repository's Python overlay, place it before the CANN site-packages
export PYTHONPATH=/path/to/autofuse/python/site-packages:${PYTHONPATH:-}

# Prevent NPU kernel.so from being generated group/other writable by umask
umask 077
```

If an old NPU kernel cache is still hit after switching build versions, you can first clean the current user's fused kernel cache:

```bash
rm -rf "/tmp/.npu_kernels_${USER}"/autofused_*
```

### Running Cases
```bash
python3 autofuse/mlir/test/e2e/npu/load_add_store.py --work-dir /tmp/mlir-load-add-store
python3 autofuse/mlir/test/e2e/npu/load_add_store.py --dynamic --steps 0  --work-dir /tmp/mlir-load-add-store-dynamic
python3 autofuse/mlir/test/e2e/npu/load_add_store.py --mode both --work-dir /tmp/mlir-load-add-store
python3 autofuse/mlir/test/e2e/npu/load_store_direct.py --work-dir /tmp/mlir-load-store-direct
python3 autofuse/mlir/test/e2e/npu/mixed_consumption.py --work-dir /tmp/mlir-mixed-consumption
```

### Broadcast / Multi-Node Cascade Cases

The following cases all verify the MLIR route with `--mode mlir --steps 0`. In the output,
`new_autofused_artifact_count` confirms that a new `autofused_*` artifact is generated for the current shape.

| Case | Coverage |
|---|---|
| `load_broadcast_add_direct.py` | Direct `add(small, full)`, covering outer-axis, inner-axis, and interleaved-axis broadcasts |
| `load_broadcast_to_abs.py` | The minimal `broadcast -> abs` chain |
| `load_broadcast_to_cascade.py` | The multi-node cascade `broadcast -> abs -> mul -> relu`, covering unary inline broadcast |
| `load_broadcast_inner_brc_cascade.py` | Inner-axis broadcast, with the inner row larger than one vectorized window |
| `load_broadcast_tail_pitch_cascade.py` | 20B / 12B / 4B tail pitches and 32B alignment |
| `load_broadcast_interleaved_axes_cascade.py` | `[brc][normal][brc][normal]` interleaved axes and non-32B-aligned rows |
| `load_broadcast_diamond_cascade.py` | Diamond topology: `add(broadcast) -> {abs, neg} -> add`, covering time multiplexing and mixed axes |

## In-Repo Case Overview

| Script | What it tests |
|---|---|
| `load_add_store.py` | Elementwise baseline |
| `load_sum_store.py` | Reduce baseline |
| `load_sum_store_rcore.py` | RCore-specific shapes. Whether it actually crosses cores needs checking the tiling's R shard count |
| `reduce_template_matrix.py` | The fixed matrix of schedule templates × reduction forms |
| `reduce_all.py` | All-axis reduction (all-reduce), spread over rank × keepdim |
| `reduce_rarr.py` | Multi-axis reduction with the kept axis **not at the end** (`(8,8,128,128)` reducing `(0,2,3)`) |
| `reduce_fusion_matrix.py` | The basic gate of reduction fusion: 10 topologies each running tail, with fork_mul / multi_two_sums additionally running large, 12 cells in total |

## Pass/Fail Vocabulary (Shared by All Cases)

This vocabulary was introduced on 2026-10-16 with the three matrix tables, when only those three tables used it. Now **all scripts share** the same one,
defined in `support/case_status.py`. The level and severity order is the prerequisite for `run.py` to reconcile with list expectations.

The six ordered levels: `PASS` → `PASS_FALLBACK` → `REFUSED` → `NOKERNEL` → `MISMATCH` →
`ERROR`, plus `SKIP` which is outside the severity ladder. `PASS_FALLBACK` means the numerics pass but a known rejection diagnostic appeared,
and cannot serve as evidence that the full MLIR pipeline passed. The current insufficient-capability path falls back to legacy codegen, rather than eliminating only some
MLIR candidates. The actual path needs combined codegen and artifact checking.

`reduce_template_matrix`, `reduce_all`, and `reduce_rarr` use
`support/matrix_report.run_matrix`, uniformly capturing lowering diagnostics from fd 2 and outputting machine-readable results.
A single script's exit code and the list expectations jointly decide the round's result. Numerical failures and abnormal exits must not be masked by known support boundaries.

## Reduce Template Selection

The Reduce matrix uses the ATT DFX selection mechanism shared by legacy/MLIR:

```bash
AUTOFUSE_DFX_FLAGS="--force_schedule_result=0" python3 reduce_template_matrix.py
AUTOFUSE_DFX_FLAGS="--force_schedule_result=0;--force_tiling_case=0" python3 reduce_template_matrix.py
```

The numbers correspond to the plan/case generated by the schedule. MLIR does not filter templates or renumber at orchestration time:
all templates must lower successfully before the ATT tiling is generated. Any candidate's capability shortfall triggers a whole-graph fallback,
and other build errors still report failure. The CPU `load_neg_sum_store_arar_case3` directly specifies case 3.
CPU tests assert the actually executed plan/case before comparing numerics.

ATT caches the DFX configuration within the process.
`run.py` enforces the same constraint across the whole list: one subprocess per case; otherwise the second pin hits the first plan.
Specifying unsolvable or nonexistent candidates fails. Check the generated tiling and the actual results instead of only looking at the environment variables.

## Broadcast Candidate Rejection Diagnostics

`AF_MLIR_BROADCAST_REJECT` records each rejected input edge in stderr, containing
the raw numbers of `subgraph / plan / stage / template`, the graph name, node, producer, input index,
`reason`, `axis_index`, and the inputs' and outputs' axis, repeats, strides, vectorized_axis, and
vectorized_strides. `comparisons` keeps the symbolic comparisons of `true / false / unknown`;
when the outer stride validation fails, `expected_output_stride` is also output.

Each edge records only the first failing branch, with `axis_index=-1` when the structure is illegal. Input edges within the same template are recorded separately,
and the diagnostics are kept even when other templates are available. It does not change template selection or mean the whole case failed. The log count equals the input edge count,
and cannot be treated as the case count. The original stage short-circuits are kept, and unvisited later stages are outside the diagnostic scope.
