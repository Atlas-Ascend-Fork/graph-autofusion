# v35 FP32 Load / Store Device Collection

This project uses input descriptors archived by the existing ATT models and supports ordinary Load, single-layer
hardware LoopMode Load, and small contiguous Store. The original model formulas, sampling roles, and measured data
are in the [Load archive](../../../../att/modeling/v35/mte2/load/results/pr2921-d68/report_en.md) and
[Store archive](../../../../att/modeling/v35/mte3/store/results/pr2921-d68/report_en.md). Training, holdout, known
candidates, and out-of-domain controls follow the archived labels; write re-collection results to a new directory.

## Build

Use a Linux environment that supports v35 and has at least 56 available AIV cores on device 0, with CANN 9.3.0,
bisheng, msprof, CMake 3.20+, Python 3.9+, and flock installed. Device 0 should be idle, and all collection tasks
must use the same device lock. The following example paths are executed from the repository root:

```bash
source /path/to/cann/set_env.sh
tool=autofuse/tools/modeling/v35/dma
archive=autofuse/att/modeling/v35
work=/path/to/dma-calibration
lock=/path/to/device0.lock
mkdir -p "$work"
cmake -S "$tool" -B "$work/build" -DASC_DIR="$ASCEND_HOME_PATH/lib64/cmake" -DNPU_ARCH=dav-3510
cmake --build "$work/build" -j 4
```

The repository RegBase headers are used by default. For reproduction, pass
`-DAUTOFUSE_ROOT=/path/to/frozen-source` to point to the source frozen at measurement time, and record the SHA-256
of `datacopy.h`, the binary, and the input manifest. One binary can execute all descriptors in the selected batch.

## Cases and Collection Protocol

| Model | CSV policy | Target program | Evidence and collection version |
| --- | --- | --- | --- |
| LoadSmallPayload | `N`, `C` | `steady` | S01 original short-sequence results reuse the existing archive. The project uses the same-series long-call validation version |
| LoadSmallPayloadCompact | `N`, `C` | `steady` | Same as S01. The input uses Compact Load and preserves the GM row gap through the original descriptor |
| LoadAlignedSingleRow | `N` | `steady` | S04 OneRec single row. Uses the same-series long-call version; original training/holdout errors reference the archive |
| LoadAlignedWideGap | `fresh` | `steady` | S05 0238 independent holdout. Re-collects the large-pitch shape with `C`; the sampling sequence differs from the historical cold-read batch |
| LoadWidePitch128B | `C` | `steady` | S06 0254 narrow-row large pitch. Keeps the existing cold-read report; the project can re-collect the descriptor |
| LoadAlignedDensePayload | `N-forward`, `C-forward`, `N-reverse` | `stability` | S03 original collection version, 32 warmups + 64 valid samples. Flattened input is converted to an equivalent one-row DMA |
| LoadAlignedLoopPayload | Same as above | `stability` | S02 original holdout collection version, 32 warmups + 64 valid samples |
| LoadNarrowLoopPayload | Same as above | `loop` | S07 original collection version, 16 warmups + 16 valid samples |
| StoreSmallPayload | `normal`, `bypass` | `store` | S01, re-collected with the same-series Store source, 3 warmups + 10 valid samples for each of 4/16 calls |

`N` rotates GM addresses across cores, calls, and launches and uses the NORMAL L2 hint; `C` additionally disables the
L2 hint. LoopMode uses the raw three-axis descriptor. Store uses `DataCopyPadExtend<Normal>` with a single row and
zero gap, rotates the GM address by core, repetition, and sample, and validates the written data and protection
region. The Store list includes 7-core and >8 KiB archived control points; the product applicable domain is in the
Store design document.

The LoopMode short and long windows come from the historical `matrix17-int64-contiguous-slope-v1` and
`matrix17-fp32-stability-v3`; this project shares one source and selects the window through a compile definition.
Ordinary Load comes from `small-fp32-load-steady-domain-v1`, with 16/32/64/128 calls per group. Store comes from the
same-series `transpose0139-wide-store-mte3-v1` collector; re-collection is limited to small contiguous layouts and
allocates a separate aligned region for each written sample. Exact source snapshots of the original S01/S04/S05/S06
ordinary Load and S01 Store were not found in the existing evidence directory. The substitute collections are used
only to re-collect the same descriptors; historical fitting values continue to reference the archived original results.

## Examples

Generate collection inputs from the existing lists. `--role train`, `--role holdout`, and similar filters are
supported and can be repeated. Add `--limit 1` to check only the entry. There is no limit for full collection.
Load profiles are kept separately for different call counts. The following uses narrow-row LoopMode and contiguous
Store as examples:

```bash
python3 "$tool/prepare_cases.py" "$archive/mte2/load/cases.csv" \
  LoadNarrowLoopPayload N-forward "$work/narrow-N.csv"
ATT_HOST_THREADS=4 ATT_FIXED_POOL_GIB=4 bash "$tool/collect.sh" \
  loop "$work/build" "$work/narrow-N.csv" N "$lock" "$work/narrow-N"

python3 "$tool/prepare_cases.py" "$archive/mte3/store/cases.csv" \
  StoreSmallPayload normal "$work/store-normal.csv"
bash "$tool/collect.sh" store "$work/build" "$work/store-normal.csv" normal "$lock" "$work/store-normal"
```

Switch the model, policy, program, and cache mode in the table with the same commands. To reproduce `N-reverse`, keep
the archived order of that policy in the file and set the collection mode to `N`. Large pitch consumes more HBM, so
`steady` can raise `ATT_FIXED_POOL_GIB` according to the measured protocol; for example, S06 uses a 24 GiB input
pool. The collector checks available device memory and descriptors, and uses the corresponding budget only when the
next group has enough space.

Use a new directory for each collection and keep the accuracy receipt, launch JSONL, and msprof op_summary. After
checking the launch ID, core count, sample index, warmups, cache hint, and actual kernel, compute the per-core
pipeline cycles as `aiv_total_cycles * aiv_mte2_ratio / Block Num` or
`aiv_total_cycles * aiv_mte3_ratio / Block Num`. The main S07 Load result uses the K=1 median; old short sequences
and long-call validation use their own reported call windows. Store uses the difference between the 16-call and
4-call cycle medians divided by 12. The [existing fitting revalidation tool](../mte2/README_en.md) can directly
check the archived Load data.

## FP32 Narrow Contiguous Source NDDMA

Raw descriptors, training, and independent validation are in the
[cases](../../../../att/modeling/v35/mte2/nddma/cases-narrow-source.csv) and
[results](../../../../att/modeling/v35/mte2/nddma/results/narrow-source-v1/report_en.md).
Use the same queues, address isolation, L2 hint, synchronization, and protection-region checks, and fit the MTE2
slope by call count. The same program reads the list in batch and selects roles as needed.

Run the following from the repository root, continuing the `tool`, `work`, and `lock` settings above.

~~~bash
archive=autofuse/att/modeling/v35/mte2/nddma
python3 "$tool/prepare_cases.py" "$archive/cases-narrow-source.csv" \
  'NG2 narrow source FP32' N_fresh_normal "$work/nddma.csv" --role train --role holdout
ATT_HOST_THREADS=4 ATT_FIXED_POOL_GIB=49 bash "$tool/collect.sh" \
  nddma "$work/build" "$work/nddma.csv" N "$lock" "$work/nddma-run"
~~~

nddma uses 1/2/4/10 calls, with 3 warmups and 10 valid samples per group.
The frozen long-axis validation uses `--role frozen_fit_validation` to generate another list, selects the
`nddma_long` program with 1/2/3/4 calls, and uses 1 warmup and 4 valid samples per group.
The two measurement windows are counted separately and are not mixed in fitting.
The 49 GiB input pool covers large-span fresh GM re-collection; the tool also checks actual free HBM and the check
output budget. Smaller descriptors can reduce this pool parameter.

## Dense narrow-row ordinary Load controls

`LoadAlignedDenseBulkPayload` maps to `LOAD_NORMAL`. Reuse the `loop` binary with the archived `api-controls.csv`, `extra-train.csv`, and `frozen-holdout.csv`; hardware LoopMode retains its original three-axis descriptor. `summarize_nddma.py --samples-per-k 16` validates mixed-API launch/profile pairing and fits the K=1/2/4/10 slope. Its default remains 10 measured samples for the existing short NDDMA window. See the [report](../../../../att/modeling/v35/mte2/load/results/dense-bulk-v1/report_en.md).

<a id="transpose-copy-reproduction"></a>

## Transpose and double-buffer copy reproduction

List Load experiments with `python3 autofuse/tools/modeling/v35/load/run_models.py --list`; `padded` and `lanes` run through the [NDDMA batch runner](../nddma/README_en.md#batch-models). The six operator-chain cases share [reproduce_transpose_copy.py](reproduce_transpose_copy.py).

| Model or search | Documentation | Cases | Collection and fitting |
| --- | --- | --- | --- |
| Batched plane NDDMA transpose | [NDDMA model](../../../../att/modeling/v35/mte2/nddma/multi_dimensional/fp32_transpose_direct_store_en.md#nddma-transpose-tools) | [padded CSV](../../../../att/modeling/v35/mte2/nddma/multi_dimensional/fp32_transpose_padded_cases.csv), `afe9` | [collect.sh](collect.sh) `N` → [summarize_nddma.py](summarize_nddma.py) → [fit_transpose_copy.py](fit_transpose_copy.py), `padded.json` |
| Aligned lane swap NDDMA | [NDDMA model](../../../../att/modeling/v35/mte2/nddma/multi_dimensional/fp32_transpose_direct_store_en.md#nddma-transpose-tools) | [lane CSV](../../../../att/modeling/v35/mte2/nddma/multi_dimensional/fp32_transpose_lanes_cases.csv), `af67` | `collect.sh` `H` → `summarize_nddma.py` → `fit_transpose_copy.py`, `lanes.json` |
| Full-axis candidate | [Search algorithm](../../../../../docs/en/autofuse/design/features/auto_tiling.md#axis-partition-probe) | `bed7` | [reproduction script](reproduce_transpose_copy.py) compares default and independently replayed PGO tiling |

Run from the repository root in a matching TorchAir/Autofusion and CANN environment on an idle device. The commands use a shared lock and private output directory. Python 3.9+ is required; fitting needs NumPy, and plotting Matplotlib.

```bash
source /path/to/cann/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES=0
tool=autofuse/tools/modeling/v35/dma
nddma_cases=autofuse/att/modeling/v35/mte2/nddma/multi_dimensional
work=$(mktemp -d)
lock=/path/to/device0.lock
cmake -S "$tool" -B "$work/build" -DASC_DIR="$ASCEND_HOME_PATH/lib64/cmake" -DNPU_ARCH=dav-3510
cmake --build "$work/build" --target att_dma_load_nddma -j 4
bash "$tool/collect.sh" nddma_full_store "$work/build" "$nddma_cases/fp32_transpose_padded_cases.csv" N "$lock" "$work/padded"
bash "$tool/collect.sh" nddma_full_store "$work/build" "$nddma_cases/fp32_transpose_lanes_cases.csv" H "$lock" "$work/lanes"
python "$tool/summarize_nddma.py" "$nddma_cases/fp32_transpose_padded_cases.csv" "$work/padded" "$work/padded.json"
python "$tool/summarize_nddma.py" "$nddma_cases/fp32_transpose_lanes_cases.csv" "$work/lanes" "$work/lanes.json"
python "$tool/fit_transpose_copy.py" "$work/padded.json" "$work/lanes.json" "$work/fit.json"
```

Full-store `N` rotates source addresses and `H` reuses hot addresses; both use normal L2 hint. Case lists contain synthetic descriptors and train/holdout/control roles. Profiling and fits stay in `$work`.

End-to-end validation uses random FP32 inputs and checks accuracy, PGO search records and exactly one fused-kernel invocation per iteration; it reports median kernel time, full tiling and selected ELF hash. Use the same Python and libraries for PGO replay:

```bash
for case in afe9 bed7 af67 sas_f83 sas_22a74 twin_893b; do
    flock "$lock" python "$tool/reproduce_transpose_copy.py" "$case" default "$work/$case-default"
    flock "$lock" python "$tool/reproduce_transpose_copy.py" "$case" pgo "$work/$case-pgo"
    flock "$lock" python "$tool/reproduce_transpose_copy.py" "$case" pgo "$work/$case-replay" \
        --replay-from "$work/$case-pgo"
done
```

For before/after comparison, load each Autofusion package separately, run `default` into separate directories, and compare `result.json` `median_kernel_us`. Check accuracy of default and PGO before replay comparison; first-call total time is reported separately.

<a id="rerun-dma-model"></a>

### Recollect and fit by model

The [machine-readable mapping](../../../../att/modeling/v35/common/transpose_copy/model_recipes.json) connects production symbols, design, synthetic descriptors, protocols and fitting inputs. Its `case` field identifies the originating scenario and need not equal a network-script argument. [run_model.py](run_model.py) runs one scenario using the shared collectors and fitters:

```bash
python "$tool/run_model.py" padded --check
python "$tool/run_model.py" lanes --build-dir "$work/build" --device-lock "$lock" --output "$work/lanes-model"
python "$tool/run_model.py" lanes --cases "$work/lanes-new.csv" --degrees 0 1 2 \
    --build-dir "$work/build" --device-lock "$lock" --output "$work/lanes-new"
```

`padded` (`afe9`) defaults to a quadratic fit of MTE2 cycles per call against payload KiB per core; `lanes` (`af67`) defaults to a linear fit. To cover new shapes on the same physical path, copy the CSV and add shape, GM/UB strides and core count, assigning independent `train` and `holdout` roles. The same physical descriptor cannot be in both. `--feature` selects payload, rows or cores; `--degrees` selects polynomial terms.

`report.json` contains the formula, per-point results, holdout mean and maximum absolute percentage errors, and fingerprints of code, design, script, input, samples and collector binary. Collection validates writeback, fitting uses only training points, and recomputation checks sample identity. Outputs remain in the run directory. Compare fixed PGO candidates through the end-to-end entry when validating production defaults. New device APIs, access protocols or multivariate models need matching collection/modeling support. `--check` validates symbol, documentation, case fields and roles; actual sampling, holdout error and production selection validate applicability and performance.

## FP32 Compact LoopMode with sparse short rows

Compare the formula in the [model note](../../../../att/modeling/v35/mte2/load/design_en.md#fp32-compact-loopmode-with-sparse-short-rows) with `cycles_per_api` in the generated `summary.json`. Check the lower bound on in-domain samples and use the controls to check eligibility. Run from the repository root with a built `att_dma_load_nddma` and an available 3510 device 0.

```bash
dma=autofuse/tools/modeling/v35/dma
cases=autofuse/att/modeling/v35/mte2/load/cases-fp32-compact-loop-floor.csv
ATT_FIXED_POOL_GIB=12 ATT_HOST_THREADS=4 bash "$dma/collect.sh" nddma "$build" "$cases" N "$lock" "$run"
python3 "$dma/summarize_nddma.py" "$cases" "$run" "$run/summary.json"
```

`build` is the collector build directory, `lock` is the device lock file used by the runner, and `run` is a new output directory.
