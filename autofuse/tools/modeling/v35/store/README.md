# v35 Store 批跑实验

从仓库根执行。新增描述符或物理调用实验时，参考 [experiments/](experiments/) 的现有子脚本。

```bash
runner=autofuse/tools/modeling/v35/store/run_models.py
python3 "$runner" --list
python3 "$runner" --mode check
python3 "$runner" --mode measure --build-dir /path/to/dma-build \
  --device-lock /path/to/shared-device.lock --output /path/to/new-store-run
```

构建沿用 [DMA 采集工程](../dma/README.md#构建)，设备侧需要 `att_dma_store` 和
`att_dma_store_compact_loop` 两个目标。拟合需 NumPy 和 SciPy。指定实验名可单跑，使用
`--dry-run` 可预览命令。

| 实验名 | 用例与模型 | 策略和计量 |
| --- | --- | --- |
| `small_payload` | [FP32 小块连续 Store](../../../../att/modeling/v35/mte3/store/cases.csv) | NORMAL 与 DISABLE 分开，K=4/16 的 MTE3 斜率。DISABLE 用于对照。 |
| `aligned_medium` | [FP32 对齐中等负载](../../../../att/modeling/v35/mte3/store/results/aligned-medium-v1/cases.csv) | NORMAL，K=4/16 的 MTE3 斜率。 |
| `aligned_concurrent` | [FP32 对齐多核并发](../../../../att/modeling/v35/mte3/store/cases-aligned-concurrent.csv) | NORMAL，K=4/16 的 MTE3 斜率。 |
| `compact_loop` | [FP16 短行 Compact LoopMode](../../../../att/modeling/v35/mte3/store/cases-compact-loop-short-row.csv) | NORMAL，采集 K=1/4/16，主模型使用 K=1 中位数。单行和多行分别拟合。 |

每个窗口都执行 3 次预热和 10 次有效采样。采集器验证输出内容及守卫，解析器按 launch 序号、
核数、用例标识和 L2 提示关联 profiling。连续 Store 复用 `h + bytes / (a + b / cores)` 拟合。
短行使用归档的单行训练子集和首轮多行训练子集。留出、已知点和对照集单独报告误差。
小块复采使用同系列采集器，历史精确采集条件见 [原档报告](../../../../att/modeling/v35/mte3/store/results/pr2921-d68/report.md)。

`--mode fit --samples-dir /path/to/samples --output /path/to/new-fit` 读取
`<实验名>/normal.csv`。小块连续另需 `small_payload/bypass.csv`。输入列为
`case_id,measured_cycles`，可复用 `--mode measure` 的 `samples.csv`。
连续中等负载、高并发及 Compact Loop 的离线 ID 使用清单去掉末尾调用次数（例如 `_4`）的点名。
结果按实验和策略保存 `report.json`，`summary.json` 记录批跑状态。
相邻切片聚合 Store 与早期 V1 Store 仍待补齐对应的独立采集实验。
