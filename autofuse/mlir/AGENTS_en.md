# Ascend MLIR AGENT Debugging Guide

English | [简体中文](./AGENTS.md)

## 1. Local Environment Debugging (CPU Emulation)

### 1.1 MacOS

Build scheme: Docker LLVM image + CANN Toolkit Volume

Docker image name: `autofuse-mlir-dev:arm64`

CANN Volume name: `cann-volume`

Commands for building and running MLIR UT/ST:

```shell
AF_CANN_VOLUME=cann-volume \
bash autofuse/mlir/scripts/enter_dev_container.sh -- \
bash scripts/test/run_autofuse_test.sh -u -s -m mlir -j 10
```

Other build commands can be extended as needed.

### 1.2 Ubuntu

Build scheme: locally built LLVM + locally installed CANN Toolkit.
The LLVM build path is usually: `/opt/llvm`.
The CANN Toolkit installation path is usually: `${HOME}/Ascend`.

Commands for building and running MLIR UT/ST:

```shell
source ${HOME}/Ascend/ascend-toolkit/set_env.sh
bash scripts/test/run_autofuse_test.sh -u -s -m mlir -j 10
```

Other build commands can be extended as needed.

## 2. Remote Ubuntu Environment Debugging (Real NPU)

### 2.1 Connection Method

Use the `npussh` tool to connect remotely to the NPU environments provided by CANNLab. Its usage is the same as the native `ssh`.

Tool installation and usage:
> Step1: On your personal development environment, install the command line tool:
>
> `npm install -g npussh`
>
> Step2: Log in to CANNLab on first use:
>
> `npussh login`
>
> Step3: List the devices available under the current account:
>
> `npussh list`
>
> Example output: `AF_MLIR_0814 Running 8e939b1bbxxxxxxx 8e939b1bbxxxxxxx`
>
> Step4: Log in with the `device name` or `ID` printed by the previous step:
>
> `npussh <device name or ID>`
>
> Example: `npussh AF_MLIR_0814` or `npussh 8e939b1bbxxxxxxx`

If `npussh` is already installed and logged in, connect directly afterwards:

```shell
$ npussh list

npussh AF_MLIR_0814
```

This tool also supports commands such as `npuscp`, `npursync`, and `npusftp`, with usage identical to the corresponding `scp`, `rsync`, and `sftp`. See [the usage documentation](https://gitcode.com/niuyuhu/cannlab-ssh/blob/main/packages/npussh/README.md) for details.

### 2.2 Build Commands

Build scheme: locally built and installed LLVM + locally installed CANN Toolkit.

LLVM installation path: `/opt/llvm`

CANN Toolkit installation path: `$HOME/Ascend`

CANN Driver installation path: `/usr/local/Ascend/driver`

### 2.3 Running Cases and Debugging

#### 2.3.1 Commands for building and running MLIR-related UTs, STs, and E2E CPU cases

```shell
export AF_LLVM_ROOT=/opt/llvm
export LLVM_BUILD_DIR=/opt/llvm
export LLVM_DIR=/opt/llvm/lib/cmake/llvm
export MLIR_DIR=/opt/llvm/lib/cmake/mlir
source ${HOME}/Ascend/ascend-toolkit/set_env.sh

bash scripts/test/run_autofuse_test.sh -u -s -m mlir -j 40
```

#### 2.3.2 Commands for running the MLIR E2E NPU cases

```shell
python3 autofuse/mlir/test/e2e/npu/load_add_store.py
```

#### 2.3.3 Commands for viewing NPU hardware information

```shell
npu-smi info
```

### 2.4 Usage Rules

#### 2.4.1 Temporary files, debug output, profiling results, dumps, logs, and caches produced by runs go only under `/mnt/workspace/agent/<case>-<sha>-<purpose>` or `/tmp`. Do not put temporary artifacts in the source directory

#### 2.4.2 If no code directory is specified, clone the latest `af-mlir` branch from `git clone git@gitcode.com:niuyuhu/graph-autofusion.git` into `/mnt/workspace/agent/<case>-<sha>-<purpose>` for debugging by default

#### 2.4.3 Do not modify `/opt/llvm`, `${HOME}/Ascend`, `/usr/local/Ascend`, or other CANN/driver installation directories. Do not copy `pyautofuse.so` or Python files from the build over the CANN installation package

#### 2.4.4 One shell sources only one CANN set, and uses an explicit Python interpreter. Before running, check the actual import paths of `torch`, `torch_npu`, `autofuse.pyautofuse`, `autofuse.ascendc_compile`, and `autofuse.compile_adapter`

```bash
"$PYTHON_BIN" - <<'PY'
import importlib.util
import sys

print("sys.executable=", sys.executable)
for name in (
    "torch",
    "torch_npu",
    "autofuse.pyautofuse",
    "autofuse.ascendc_compile",
    "autofuse.compile_adapter",
):
    spec = importlib.util.find_spec(name)
    print(name, spec.origin if spec else None)
PY
```

#### 2.4.5 `pyautofuse.so`, `ascendc_compile.py`, `compile_adapter.py`, and `libaihac_codegen.so` must come from the same source/build version. When a Python fix is involved, confirm that the corresponding function exists. A manual `chmod` cannot replace version verification

```bash
"$PYTHON_BIN" - <<'PY'
from autofuse import ascendc_compile

print("ascendc_compile.__file__=", ascendc_compile.__file__)
print("has_remove_group_other_write=",
      hasattr(ascendc_compile, "remove_group_other_write"))
PY
```

#### 2.4.6 When using a local build, overlay both the matching-version Python files and `pyautofuse.so` through a temporary overlay at the same time, and check the actual resolution path of `libaihac_codegen.so` with `ldd`. Do not look at `RUNPATH` only

```bash
export PYTHONPATH="$OVERLAY_DIR:${PYTHONPATH-}"
export LD_LIBRARY_PATH="$BUILD_DIR/autofuse:${LD_LIBRARY_PATH-}"
```

Check the actual dynamic library resolution before running the extension:

```bash
PY_MODULE="$("$PYTHON_BIN" - <<'PY'
import importlib.util
print(importlib.util.find_spec("autofuse.pyautofuse").origin)
PY
)"
ldd "$PY_MODULE" | grep -E 'libaihac_codegen|libaihac_ir|libgraph_af|libgraph_base'
```

#### 2.4.7 After switching branches or changing key dependencies, do not reuse unverified old `build/` directories, TorchInductor caches, or NPU kernel caches. Use an independent output directory per experiment; different routes do not share caches

```bash
export RUN_DIR="/mnt/workspace/agent/<case>-<git-sha>-<purpose>"
mkdir -p "$RUN_DIR"
export TORCH_COMPILE_DEBUG_DIR="$RUN_DIR/torch_compile_debug"
export TORCHINDUCTOR_CACHE_DIR="$RUN_DIR/torchinductor"
export INDUCTOR_CACHE_DIR="$RUN_DIR/inductor_cache"
```

#### 2.4.8 Verify on the real NPU in phases in the order of eager, legacy, and MLIR. Attribute a failure to a code change only after the source code, Python extension, codegen dynamic library, and caches are confirmed consistent

#### 2.4.9 After each problem verification, ask the user whether to clean up the files and data of this round: `/mnt/workspace/agent/<case>-<sha>-<purpose>`. `rm -rf /tmp/*`, bulk deletion by extension, and deleting files of unknown origin are forbidden

#### 2.4.10 Builds in this environment can use `-j 40` concurrent build verification

#### 2.4.11 After each problem localization, output the root cause analysis and lessons learned, and ask the user whether to record them into section 3 of this document

## 3. Lessons Learned

### 3.1 NPU 0x507035 out-of-bounds: ATT's resource allocation semantics and the lowering access point live in two directories; whenever either side changes, check against the other

**Symptom**: The e2e with 3 cascaded adds (`load_add3_store.py`) passes with shapes (128,23,5) and (256,23,5) but fails with (128,128,128)—the vector core reports 0x507035 'VEC instruction reads/writes UB address out of bounds'. Cases with a single add all pass.

**Root cause**: The semantics of `b{id}_size` (aggregated on the ATT side by `max(each tensor with the same id) ⊔ Σ(same reuse group)`) is that a TBuf holds **one tile**; whereas the MLIR lowering (the `ScheduledContiguous` branch of `BinaryElementwise.cpp` / `UnaryElementwise.cpp` / `DataMovement.cpp`—this tier is called `Scheduled` today) adds a `localOffset` (= a0Tb induction variable × a0t_size) to non-queue (TBuf) members—computing a single-tile buffer with an offset for a multi-tile allocation. For (128,128,128), `a0Tb_size=8`, and writing at 7×tile goes out of bounds; for small shapes `a0Tb_size=1`, so the offset is always 0 and undetectable.

**Discrimination method**: When e2e reports 0x507035, first dump the tiling (call `AutofuseTiling` in kernel.so directly through ctypes to get the exact values of `a0t_size` / `a0Tb_size` / `block_dim` / `b0_size`), then look at the local tensor indices in the generated code (`output_code.py`)—whether it is `[0]` (legacy semantics) or `[induction variable × tile]`. For an out-of-bounds triggered only when the in-block loop runs more than one pass, first suspect this kind of two-sided semantic drift of 'allocation side single tile, access side multi tile'.

**Fix direction**: The UB tile start of each scheduling loop round is 0—the queue rotates by slot, and TBuf reuses the current tile's buffer; do not multiply the scheduling iteration number by the tile size and add it to the UB address. The row loops generated by multi-dimensional DMA inside a tile may still have non-zero `localOffset` (`TransferPlan.cpp::emitScheduledTransfer`), which differs from the cross-tile GM start offset. **Do not** retroactively change ATT's `b{id}_size` aggregation semantics (see the stability constraints in `autofuse/att/`).

**General lesson**: Identity planning (ATT / TilingData field semantics) and the access point (`AFIRToAscendC` conversion) live in two directories, and the two sides share no assertions. When changing either side, check against the allocation semantics of the other. Cases must cover shapes with `a0Tb_size > 1` (total element count ≳ hundreds of thousands); small-shape cases are fully blind to in-block offset bugs.

### 3.2 Version Consistency Pitfalls of the Remote Reproduction Environment

The autofuse in the CANN-bundled site-packages may differ from the locally cloned commit by many days (violating rule 2.4.5), with symptoms such as missing symbols in `ascendc_compile.py` and generated kernels mismatching the source. Use the overlay scheme: after cloning to `/mnt/workspace/agent/`, rebuild `pyautofuse`, point PYTHONPATH to the overlay's `python/site-packages` (the directory hierarchy must imitate site-packages), and add symlinks at the overlay root pointing to the real CANN: `tools` / `lib64` / `opp` / `aarch64-linux` / `include` / `pkg_inc` (`ascendc_compile.py` locates the CANN root by `PYF_PATH/../../..`, and also depends on the `asc_op_compile_base` module and `securec.h`). cmake needs `export LLVM_BUILD_DIR=/opt/llvm` (it reads the environment variable, not `-DLLVM_DIR`), with the target `pyautofuse`; running lit additionally requires building `af-opt` / `af-afir-gen` / `ascir-translate` and enabling `-DENABLE_AUTOFUSE_MLIR_TESTS=ON`.

### 3.3 An API with Inverted Default Polarity: `isSetMask` Is Always Emitted as `0`, and No Case Shape Can Detect It

**Symptom**: The `tensor_scalar` form of `Adds` / `Muls` / `Maxs` / `Mins` / `LeakyRelu` emits
`AscendC::Adds<float, 0>(dst, src, scalar, count)`, while legacy emits
`Adds(dst, src, scalar, count)` without the template argument. **All 43 CPU E2E cases are green**, so this item stayed on the list
for a long time, characterized as 'both values compile; the difference is whether the API also sets the mask internally, which must be compared on NPU'.

**Root cause**: The two defaults have opposite polarity. The AscendC declaration is `template <typename T, bool isSetMask = true>`;
the MLIR ODS writes `UnitAttr:$isSetMask`, and the default of `UnitAttr` (attribute absent) is `false`.
**The dangerous side is exactly the side reached when nothing is written.**

`isSetMask` is not the micro-optimization of 'setting the mask one more time'; it is the division of **who sets the mask** (see
the Level 2 branch of
`compiler/tikcpp/tikcfw/impl/dav_c220/kernel_operator_vec_binary_scalar_impl.h`; m200 / c100 are the same shape):

- `true`: The API itself does `SetMaskCount()` + `SetMask(0, count)` + finalization `ResetMask()` / `SetMaskNorm()`;
- `false`: The API skips the whole segment and directly emits one instruction with `repeatTimes = 1`. **`count` is not read at all**,
  relying on the caller to set the mask to count mode and set the count beforehand.

Today no pass establishes that precondition, so any pass computing more than one repeat starts to go wrong.

**Why all 43 cases are green**: Their shapes are **all `[128]`**. The count of one pass does not exceed one
repeat (64 for f32), and when count ≤ one repeat, both values produce the same result. Switching to `[128, 23, 5]`
turns red immediately: of 14720 elements, 14528 are wrong, and the first wrong index is 64.

**Discrimination method**:

1. **Check 'it can only be verified on NPU' first.** The CPU emulator builds the same `dav_c220` header (byte-identical to
   `x86_64-linux/asc/impl/basic_api/dav_c220/*`), and `ASCENDC_CPU_DEBUG` affects only
   the check segments wrapped in `#if`; the operator bodies are same-sourced on both sides. After confirming same-source, 'cannot verify' does not hold, and the problem is in the cases.
2. **The fastest one-off experiment is a hand-written single-file program linked with tikicpulib**, without going through the E2E framework: copy the build/link arguments from
   `build/.../CMakeFiles/MlirE2eCpu_<case>.dir/flags.make` and `link.txt`, replace `-lpem_davinci`
   with `$CANN/x86_64-linux/simulator/dav_2201/lib`, replace `-lcpudebug` with
   `$CANN/tools/cpudebug/lib64/Ascend910B1`, add `$CANN/lib64/libc_sec.so`, and include `$CANN/lib64` in the runtime
   `LD_LIBRARY_PATH`. Put the kernel and the host `main` in the same file,
   with the host side `#include "tikicpulib.h"` using `GmAlloc` / `SetKernelMode(AIV_MODE)` / `ICPU_RUN_KF`.
   **Test the three combinations against each other** (default / explicit `0` / explicit `0` with the caller setting the mask first); otherwise 'a value with preconditions' may be
   misjudged as 'a broken value', leading to the wrong fix.

**Fix direction**: Change the default, not the callers, and do not mask this template argument in the emitter.
In `Base.td`'s `VecScalarL2Op`: `UnitAttr:$isSetMask` → `DefaultValuedAttr<BoolAttr, "true">:$isSetMask`.
One place covers 9 ops, new conversion points cannot miss it, and the knob is preserved (a pass wanting that optimization writes
`isSetMask = false` explicitly).

- **Do not mask the emitter**: `false` has a legitimate use (a chain of same-count L2 calls hoisting those four instructions out of the loop);
  masking it seals it off permanently. The ODS of `DuplicateL2Op` simply does not have this argument, so its emitter not emitting
  it is correct—**do not copy that here**.
- **Do not `setAttr` place by place in conversion**: the default would still stay on the dangerous side, and one miss silently returns to `0`.

**General lessons**:

1. **On seeing 'nobody sets this attribute today', do not rush to set it—first check which side not setting it corresponds to.** When mirroring a C++ template argument across languages,
   `UnitAttr` (absent = false) is right only when 'false is the safe value';
   many `= true` template arguments in AscendC do not satisfy this condition.
2. **The `[128]` shape has a whole class of blind spots.** Any bug that 'only goes wrong when one pass computes more than one repeat'
   is invisible to the case set—this is the same shape of problem as 'the in-block offset is always 0 when `a0Tb_size = 1`' in 3.1:
   **small-shape cases are fully blind to 'more than one pass' bugs**. Before starting work on a criterion, first ask whether it is
   even reachable on `[128]`.

### 3.4 Cross-Core Reduction: All Cores Write the Same Address—The GM Offset Multiplied the Local-Side Stride, but the Local Side Does Not Describe the Landing Point

**Symptom**: RCore (multi-core two-phase reduction) is numerically wrong on shapes with `nA < corenum`—
`(8, 131072)`, `(16, 65536)`, and `(20, 131072)` mismatch 100%, while `(40, 32768)` (`nA == corenum`)
and all single-core shapes are green. What is wrong is not a few elements but the entire result.

The initial best explanation was inter-core synchronization: phase 1 requires each core to write its own partial sum before phase 2 can read.
But `SyncAll` checks showed the positions and counts were all right—**synchronization was not the cause**.

**Root cause**: When `TransferPlan` computes GM offsets, each term multiplies the stride of the **local-side** descriptor, and the local
side does not necessarily describe the landing point. For Load, the two are same-sourced (the local side is the result, and the result's `strides` table is inherently the GM read
pattern, with the UB-side geometry in `vectorized_strides`); **Store is not**: its local side is `operand_descs`,
describing the **producer's** UB tensor. After reduction squeezes out one axis, the producer's stride on that axis is 0 (each round writes
the same accumulator), while the landing point has a real stride on the same axis (each core writes its own segment's partial sum into
a different cell of the workspace). Using the local side's 0 to compute the GM address, that term gets dropped by the 'skip the whole term when stride is 0'
optimization, so **all cores write the same address and overwrite each other**.

In this round's `(40,32768)` probe, the core count in the tiling is fed entirely by the A axis and R is not split across cores, so the stride on that axis degrading to 0 is also correct,
and this tier cannot detect it—**this defect was never covered by any case**.

**Discrimination method**: When multi-core results are wrong but single-core is right, first check whether the GM subview offset expression in the generated code **has the block-number term**
(a shape like `v163 = v110 * c20_idx`). A completely missing term means it was dropped as 0 somewhere, not that a value
was computed wrongly. What to trace upward is 'which descriptor did this 0 come from', not 'is synchronization enough'—missing synchronization can also manifest as stable errors, and cannot be excluded merely by being non-occasional; in this case the actual address expression confirmed the write overlap.

**Fix direction (verified 2026-10-22)**: Store's GM start uses the destination scheduling view. Currently
`getGlobalDescriptor` selects the destination when it carries `vectorized_axis`, and otherwise keeps the local view
(the graph-output destination may have only the original axes). No longer require the two axis tables to be identical verbatim; when computing the GM start, iterate the
destination-side axis table, exclude the local vectorized_axis, and must keep the block-index axis unique to the workspace destination.
The early patch of 'take destination only when the axis tables are equal' covered only the same-axis-table scenario and is not the current contract.

**General lessons**:

1. **The pair of words 'local/global' describes storage spaces, not the roles of descriptors.** One op carries several
   descriptors; `operand_descs` / `result_descs` / `destination_descs` describe different tensors,
   and the **spaces they correspond to differ across ops**. Wherever 'multiply by the landing point's stride' is needed, explicitly answer
   'does this side describe the landing point'; do not generalize the same-source relation that happens to hold on Load to Store.
2. **Optimizations like 'skip the whole term when the stride is 0' make a wrongly chosen table as quiet as a correctly chosen one.** When chosen right, it saves one
   multiply-add; when chosen wrong, it turns the error from 'multiplied by a strange number' into 'the whole term disappeared'—the latter shows nothing missing in the generated code.
   Next to such zero-dropping optimizations, write clearly which table the dropping basis comes from.
3. **Boundary shapes of the applicable domain need dedicated cases.** RCore's solvable condition is `Ceiling(A/a0t) ≤ corenum`, and
   these probes push R-direction core splitting through small A and large R; whether it is cross-core should be judged by the actual tiling's R shard count and a phase 2 merge count greater than 1. Existing cases all fall in the `nA == corenum` tier, so
   the whole cross-core path has zero coverage. When picking shapes, sample by the **tiers of the criterion**, not by size.

### 3.5 The Reduction Accumulation count Is a 'Slot Span', Not an 'Element Count': With Multiple A-Group Axes Under RA, a Few Rows at the Tail of Every Tile Are Missed

**Symptom**: When pinning RCommon for three-dimensional ARA (`[A_outer, R, A_inner]` reducing the middle dimension), `[64, 32, 5]` is wrong on whole rows at
A_outer = 2, 5, 8, …, and `[64, 8, 5]` is wrong on whole rows at A_outer = 4, 9, 14, …. The wrong positions are
**the last few rows of every tile**, with a strict period. Meanwhile `[4, 32, 5]`, `[8, 256, 3]`, and `[16, 16, 12]` are all green.

**Root cause**: The count of `emitAccumulation` / `emitMeanScale` takes `align(Π A_actual)`, which assumes
the A result slots are **contiguous** in the destination. AR guarantees this; whether RA is contiguous depends on the actual layout:

- **AR** layout `[A…, R…]`, with alignment padding falling on the physical inner dimension R and unrelated to A; the high-level API writes `Π A_actual`
  results contiguously at the beginning of the destination. Taking the count as the element count is exactly right.
- **RA** layout `[R…, A…]`, where A is the physical inner dimension and the destination **mirrors the source's inner layout**: slot
  `(a_outer, a_inner)` lands at `a_outer × align(A_inner_nominal) + a_inner`. When the A group has more than one axis
  and the innermost A's nominal is not an integer multiple of 32B, the valid slots are **strided**. `[64, 8, 5]` loads 5 A_outer
  rows per tile, count = `align8(5×5) = 32`, while the real span is `5 + 4×8 = 37`—slots 32..36 are entirely not
  copied into / accumulated into the destination.

Small shapes cannot squeeze it out: the UB budget compresses each tile's A_outer to 1 row, where strided and contiguous happen to be equivalent.
**This is why this defect was never covered by any case.**

**Discrimination method**: When the error is **whole rows** with a periodic position (every N rows, the Nth row wrong), first compute 'how many A_outer rows one tile holds',
then compute both the count formula and the real span of `1 + Σ (actual-1) × stride` and compare. If the period equals the A_outer row count per tile, it is this class.
Distinguish it from 3.4: 3.4 is a stable total mismatch caused by **all cores writing the same address**, while this one is a periodic error
of **a block missing at the tail of every tile**.

**Fix direction**: Change count to the **span** of A slots in the destination, using the same formula set as
`materializeScheduledLocalSpan`. Both degenerations must be kept, otherwise existing artifacts are no longer byte-identical:
under AR, directly reuse the `outerActual` SSA value (do not recompute; recomputing adds a chain of equivalent `arith.muli`);
under RA with a single A-group axis, the summation loop is not entered at all and degenerates to `actual` itself.

**General lessons**:

1. **'Count' and 'span' are not the same thing in layouts with alignment padding.** Wherever a count is fed to a vector instruction,
   explicitly answer 'does this address range contain padding'. When padding is present, it is counted together (accumulated as garbage values,
   multiplied by scale together), which is fine—it is not Stored back to GM; undercounting is the error.
2. **Read recorded 'record-only, do not modify' items as unverified guesses.** This item was recorded in the 2026-09-21 RA design as
   'this is an implicit precondition **AR** already has today', and suspended per red line 7. Later probing on 2026-10-02 concluded the **opposite**:
   AR is completely unaffected, and the defect holds only under RA. The existing `load_sum_store_arar` registration is AR corpus with two A-group axes and
   inner A of 4 (`align(4) = 8`, unaligned), passing before and after the fix—that is empirical proof of AR's contiguity.
   When suspending a defect, the **shape judgment** written down with it was never verified either.
3. **Probe cases should be tiered by 'how many free terms the formula has', not by one point of size.** The count formula has
   the term `Σ (actual-1) × stride`, and a single tier can pin only one A_outer per-tile count. Building only one
   `[4, 32, 5]` yields the wrong conclusion of 'probe passed, defect closed'.

### 3.6 For Wrong Numerics, First Distinguish 'Unsuitable Criterion' from 'Computed Wrong'; Recorded Conclusions Expire

Twice this round we nearly went astray; neither was a product defect, but both looked like one.

**First, a hard-coded `atol` criterion for long fp32 reductions falsely reports defects.**
Running RCore×RA `(131072, 20)` on 910B, `assert_close(rtol=1e-5, atol=1e-5)` failed. But: only 1 of 20 elements
is wrong; the absolute deviation is 4.58e-5; back-deriving from `absolute deviation / relative deviation`, the element's true value ≈ 0.77, while the typical magnitude of summing 131072
`randn` values is `sqrt(131072) ≈ 362`—this cell had about 470× **cancellation**, and the relative criterion
is meaningless here. The rounding noise of fp32 accumulation is about `sqrt(n) × eps × E|x| ≈ 3.4e-5`, matching the measurement within 1.35×.

This group's random FP32 cases use the empirical tolerance: `atol = max(1e-5, margin × sqrt(n) × eps_fp32)`, with `margin` = 8.
This is not a strict error bound for arbitrary inputs. When input magnitudes, cancellation, or special values change, analyze independently; do not automatically loosen business standards.

Telling noise from real defects at a glance:

| | fp32 noise | Real defect (address misalignment / dropped term / missed block) |
| --- | --- | --- |
| Wrong element count | A few (e.g. 1/20) | Whole rows, whole slices, or 100% |
| Deviation magnitude | Same order as `sqrt(n) × eps × E | x | ` | **Same order as the true value itself** |
| Regularity | Random across shapes | Periodic or stable total mismatch (see 3.4, 3.5) |

**Second, conclusions of 'recorded blockers' get quietly removed by later commits, and the document does not update itself.**
The matrix recorded the two RCore cells as 'stuck on the `Workspace` node and the tiling_key naming divergence, unable to enter lowering'.
Retesting found both gates had long been fixed by other commits (naming was unified when TilingData aligned with ATT, and the
node-level handling of `Workspace` was completed by that chain of workspace commits). **Pinning a plan compiled directly**, while the document still holds the old
conclusion, and the next person would keep detouring by it.

**General lessons**:

1. **Taking over a recorded blocker, the first step is to spend five minutes reproducing it, not reading its analysis.** The analysis may be right, but its premise
   may no longer hold; reproducing costs far less than designing against an expired conclusion.
2. **Pick shapes by the tiers of the criterion, not by size.** Whether RCore reduces across cores should be checked by the actual R shard count and the phase 2 merge count; `nA < corenum` is only this probe group's shape-picking experience.
   This round's R-not-split control and the single-core CPU E2E (`block_dim = 1`) do not cover inter-core merging. When registering a case, write
   'what this case does not cover' into its comment; otherwise its green will be mistaken for coverage.
3. **Before loosening a criterion, prove it is noise first.** Check against the three rows of the preceding table first, then change the criterion; the reversed order is covering up a defect.
