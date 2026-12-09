# v35 Load batch experiments

Run from the repository root. The entry point discovers [experiments](experiments/); specify names or omit them to run all.

```bash
runner=autofuse/tools/modeling/v35/load/run_models.py
python3 "$runner" --list
python3 "$runner" --mode check
python3 "$runner" aligned_dense_bulk fp16_wide_compact --mode measure \
  --build-dir /path/to/dma-build --device-lock /path/to/shared-device.lock \
  --output /path/to/new-load-run
```

Build the [DMA collection project](../dma/README_en.md#build); normal fitting needs NumPy and SciPy. Default targets include all below except `att_dma_load_transpose_pipeline`, which can be built separately with `cmake --build /path/to/dma-build --target att_dma_load_transpose_pipeline -j 4`. `--dry-run` shows case lists, target, L2 policy, fit command and output. `ATT_FIXED_POOL_GIB` overrides each experiment's pool; wide pitch historical protocols require more HBM.

## Cases, models and execution

| Experiment | Descriptor or model | Collector suffix | Result |
| --- | --- | --- | --- |
| `compact_short_row`, `compact_packed_row` | FP32 Compact, 32/128-byte packed rows; [working-set calibration](../../../../att/modeling/v35/mte2/load/design_en.md#fp32-compact-load-working-set-calibration) | `nddma` | MTE2 cycles fitted by row count |
| `small_payload`, `small_payload_compact` | FP32 small contiguous and GM-strided Compact | `steady` | Separate NORMAL / DISABLE fits |
| `aligned_single_row`, `aligned_wide_gap` | FP32 single row or wide gap | `steady` | Frozen formula errors |
| `aligned_few_core` | FP32 low-core (1–3) single-row Normal Load | `loop` | [Factor fitting](../dma/fit_dma_factor_model.py) |
| `wide_pitch_128b` | FP32 128 B rows, wide GM pitch | `nddma_long` | Frozen formula check using short call windows |
| `aligned_dense`, `aligned_loop` | FP32 small dense and aligned hardware LoopMode | `stability` | Frozen formula errors |
| `narrow_loop` | FP32 64 B row hardware LoopMode | `loop` | Fit by cache protocol |
| `normal_loop_aligned` | FP32 aligned long outer-axis `LOAD_NORMAL_LOOP2D` | `loop` | [Factor fitting](../dma/fit_dma_factor_model.py) |
| `aligned_dense_bulk`, `aligned_dense_wide` | FP32 dense narrow and wide rows | `loop` | Load fits with L2 disabled |
| `fp16_wide_compact` | FP16 wide-pitch Compact | `nddma` | [Bandwidth fit](../dma/fit_fp16_wide_compact.py) |
| `fp16_packed_dim2` | FP16 packed 2D short-row Compact (`SelectPackedShortRowLoad`) | `nddma` | [Frozen baseline validation](../dma/fit_dma_factor_model.py) |
| `fp32_many_short`, `fp32_compact_hw_loop` | FP32 many short rows and Compact hardware LoopMode | `nddma_long` | [Short-row stride fit](../dma/fit_fp32_short_compact.py) |
| `strided_payload`, `aligned_large_pitch` | FP32/UINT8 strided Normal and FP32 aligned large pitch | `nddma_long` | [Fit by dtype and protocol](../dma/fit_payload_load.py); aligned pitch quantizes payload to 128 B |
| `fp32_merged_compact_pitch` | FP32 merged Compact with address advancement and transpose store | `transpose_pipeline` | [Frozen formula comparison](../dma/evaluate_merged_compact_pitch.py), with and without pitch term |

The [Load archive](../../../../att/modeling/v35/mte2/load/README_en.md) records production gates, formulas and evidence. `steady` uses a long call window for recollection; historical short-window errors remain in their original reports. Recollected `aligned_wide_gap` disables L2 and `fresh` is the case role index. Outputs preserve valid windows, measurements and roles. Frozen-only experiments compare existing predictions with new measurements. The existing converter deduplicates identical physical descriptor/role rows.

## Offline fitting

`--mode fit` reads `--samples-dir`. Standard experiments read `<experiment>/<policy>.csv` with `case_id,measured_cycles`; for example `aligned_dense_bulk/C_fresh_disable.csv` can use the [archived samples](../../../../att/modeling/v35/mte2/load/results/dense-bulk-v1/samples.csv).

| Experiment | File names within its directory |
| --- | --- |
| `aligned_few_core`, `normal_loop_aligned` | `samples.json` from `summarize_nddma.py --samples-per-k 16` |
| `fp16_wide_compact`, `fp16_packed_dim2`, `fp32_compact_hw_loop` | `normal.csv` |
| `fp32_many_short` | `high_core.csv`, `core_sweep.csv` |
| `strided_payload`, `aligned_large_pitch` | `normal.csv`, `bypass.csv` |
| `fp32_merged_compact_pitch` | `samples.csv`, raw N and C windows |

Standard `report.json` records parameters and role errors. Specialized fitters save JSON in `fit.json` or `run.log`; frozen pitch comparison also retains N/C raw profiling. Root `summary.json` records batch status.
