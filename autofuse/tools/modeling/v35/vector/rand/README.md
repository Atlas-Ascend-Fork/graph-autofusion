# `Rand`/`Randn` 性能模型校验工具

v35 `Rand` / `Randn` 的 ATT 模型目前没有上板采集工程，本目录只归档离线公式校验入口。
模型设计、源码依据与已知缺口见
[`Rand`/`Randn` V2 性能模型](../../../../../att/modeling/v35/vector/elewise/rand/design.md)。

## 公式

- `vector_groups = Ceil(Ceil(elems / outputs_per_counter) / 64)`，`outputs_per_counter`
  为 `Rand=4`、`Randn=2`。
- fp32/uint32/int32 输出：`Rand = 28 + 85 * vector_groups`，
  `Randn = 35 + 123 * vector_groups`。
- fp16/bf16/uint16/int16 输出：`Rand = 28 + 89 * vector_groups`，
  `Randn = 35 + 127 * vector_groups`。

本目录的 [`cases.csv`](cases.csv) 与模型归档
[`cases.csv`](../../../../../att/modeling/v35/vector/elewise/rand/cases.csv) 保持同一份用例清单，
供工具直接执行和归档引用；其中 `model_cycles` 全部来自公式，`anchor` 列标出由既有 UT/ST
断言的锚点。
129 个 fp32 元素的 `Rand=113`、`Randn=281` 对应
`UTestAscirPerfV2.RandAndRandnModelVectorPhiloxCost` 与
`StRandAndRandnVectorPhiloxCost`。

## 运行

```bash
python3 autofuse/tools/modeling/v35/vector/rand/run_models.py --mode check
# 或直接执行脚本
python3 autofuse/tools/modeling/v35/vector/rand/check_formula.py
```

输出每行 `PASS/FAIL,api,dtype,elems,actual,expected`，存在不一致时返回非零。

## 边界

- `--mode measure` / `--mode fit` 不受支持：当前没有归档上板采集器和样本，入口会明确报错，
  避免生成无实测依据的拟合结果。
- 公式校验不替代真机验证。目标设备采集后应在
  `autofuse/att/modeling/v35/vector/elewise/rand/results/<run_id>/` 归档
  `manifest.json`、`samples.csv` 和 `report.md`，再补充误差分析。
