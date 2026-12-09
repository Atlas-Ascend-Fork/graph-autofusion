# v35 Load 批跑实验

从仓库根执行。入口自动发现 [experiments/](experiments/) 中的子脚本，可指定实验名，省略名称时运行全部实验。

```bash
runner=autofuse/tools/modeling/v35/load/run_models.py
python3 "$runner" --list
python3 "$runner" --mode check
python3 "$runner" aligned_dense_bulk fp16_wide_compact --mode measure \
  --build-dir /path/to/dma-build --device-lock /path/to/shared-device.lock \
  --output /path/to/new-load-run
```

先按 [DMA 采集工程](../dma/README.md#构建)构建，常规公式拟合需要 NumPy 和 SciPy。默认构建覆盖除
`att_dma_load_transpose_pipeline` 外的表内目标。该目标可用
`cmake --build /path/to/dma-build --target att_dma_load_transpose_pipeline -j 4` 单独构建。
`--dry-run` 显示每个实验的清单、设备目标、L2 策略、拟合入口和输出位置。
`ATT_FIXED_POOL_GIB` 可覆盖各子脚本的输入池设置，宽 pitch 的历史协议需要较大的 HBM 预算。

## 用例、模型与执行方式

| 实验名 | 描述符或模型 | 采集目标后缀 | 结果 |
| --- | --- | --- | --- |
| `compact_short_row`、`compact_packed_row` | FP32 Compact Load，32 B／128 B 连续行，[工作集校准](../../../../att/modeling/v35/mte2/load/design.md#fp32-compact-load-工作集校准) | `nddma` | 按行数拟合 MTE2 周期 |
| `small_payload`、`small_payload_compact` | FP32 小块连续、GM 跨距 Compact Load | `steady` | 按 NORMAL / DISABLE 分别拟合 |
| `aligned_single_row`、`aligned_wide_gap` | FP32 单行或跨大间距 | `steady` | 冻结公式误差 |
| `aligned_few_core` | FP32 低核（1–3 核）单行 Normal Load | `loop` | [因子模型拟合](../dma/fit_dma_factor_model.py) |
| `wide_pitch_128b` | FP32 128 B 窄行、大 GM pitch | `nddma_long` | 短调用窗口复采后核对冻结公式 |
| `aligned_dense`、`aligned_loop` | FP32 小块稠密和对齐硬件 LoopMode | `stability` | 冻结公式误差 |
| `narrow_loop` | FP32 64 B 行硬件 LoopMode | `loop` | 按缓存协议分别拟合 |
| `normal_loop_aligned` | FP32 长外轴对齐硬件 LoopMode（`LOAD_NORMAL_LOOP2D`） | `loop` | [因子模型拟合](../dma/fit_dma_factor_model.py) |
| `aligned_dense_bulk`、`aligned_dense_wide` | FP32 稠密窄行和稠密宽行 | `loop` | 禁用 L2 的 Load 拟合 |
| `fp16_wide_compact` | FP16 宽 pitch Compact Load | `nddma` | [带宽拟合](../dma/fit_fp16_wide_compact.py) |
| `fp16_packed_dim2` | FP16 紧密二维短行 Compact Load（`SelectPackedShortRowLoad`） | `nddma` | [冻结基线验证](../dma/fit_dma_factor_model.py) |
| `fp32_many_short`、`fp32_compact_hw_loop` | FP32 多短行、FP32 Compact 硬件 LoopMode | `nddma_long` | [短行 stride 拟合](../dma/fit_fp32_short_compact.py) |
| `strided_payload`、`aligned_large_pitch` | FP32/UINT8 跨距 Normal Load、FP32 对齐大 pitch | `nddma_long` | [按 dtype 和协议拟合](../dma/fit_payload_load.py)，对齐大 pitch 使用 128 B 载荷量化 |
| `fp32_merged_compact_pitch` | FP32 合并 Compact Load，带真实地址推进及转置写回 | `transpose_pipeline` | [冻结公式带／不带 pitch 项的对照](../dma/evaluate_merged_compact_pitch.py) |

[Load 模型归档](../../../../att/modeling/v35/mte2/load/README.md)含生产条件、公式和校准证据。
实验子脚本引用仓内合成描述符。`steady` 的长调用窗口用于复采，历史短调用批次的误差仍以原报告为准。
复采的 `aligned_wide_gap` 使用 DISABLE L2，`fresh` 是用例表的角色索引。
输出会保留有效调用窗口、逐点测量及数据角色。仅冻结模型的实验用已有预测与新实测比较。
同一份清单里物理描述符与角色都相同的重复行由现有清单转换器去重。

## 离线拟合

`--mode fit` 使用 `--samples-dir` 下的数据。常规实验读
`<实验名>/<policy>.csv`，列为 `case_id,measured_cycles`。例如
`aligned_dense_bulk/C_fresh_disable.csv` 可直接使用
[稠密窄行归档样本](../../../../att/modeling/v35/mte2/load/results/dense-bulk-v1/samples.csv)。

| 实验名 | 实验目录内的文件名 |
| --- | --- |
| `aligned_few_core`、`normal_loop_aligned` | `samples.json`（`summarize_nddma.py --samples-per-k 16` 输出） |
| `fp16_wide_compact`、`fp16_packed_dim2`、`fp32_compact_hw_loop` | `normal.csv` |
| `fp32_many_short` | `high_core.csv`、`core_sweep.csv` |
| `strided_payload`、`aligned_large_pitch` | `normal.csv`、`bypass.csv` |
| `fp32_merged_compact_pitch` | `samples.csv`，含 N 和 C 两种策略的原始窗口 |

常规实验的 `report.json` 保存公式参数及各角色误差。专项拟合器的 JSON 输出保存在对应实验的
`fit.json` 或 `run.log`，冻结 pitch 对照同时保留 N/C 原始 profiling。批跑根目录的 `summary.json` 记录执行结果。
