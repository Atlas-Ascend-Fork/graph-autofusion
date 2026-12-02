# GatherSimt Round4 验证报告

本报告仅归档验证性结果，无可用参数。拟合系数及生成预测的代码/命令未归档；可从保存的预测与实测列复算以下统计量，不能重新生成预测或直接接入 ATT。

## 数据口径

验证集来自 round4，包含 V1/V2/V3/V4 四组共 100 条用例。`samples.csv` 与 factor-csv 按 `token` 对齐，其中 80 条包含有效 `aiv_total_cycles` 实测值。

本报告以本目录 `samples.csv` 为唯一统计输入，仅纳入 `has_actual=1` 的 80 条记录；其余 20 条缺失实测的记录不按零值参与统计。残差为 `actual - pred`，MAE 为残差绝对值的均值，RMSE 为残差平方均值的平方根，平均绝对百分比误差为 `abs(actual - pred) / actual` 的均值。该百分比误差以比例表示，`0.483962` 约为 `48.3962%`；按原始预测/实测列计算后保留六位小数，不对 CSV 中已舍入的百分比列求均值。

## 结果

| 指标 | 结果 |
| --- | ---: |
| 有效样本数 | 80 |
| MAE | 21352.573738 cycles |
| RMSE | 28322.135894 cycles |
| 平均绝对百分比误差 | 0.483962 |
| 平均残差（实测 - 预测） | 5099.443177 cycles |

CASE4 的 MAE 为 `31766.648222` cycles，平均残差为 `14968.654045` cycles；V1 基线组的平均残差为 `-7498.558579` cycles，V3 的平均残差为 `21241.461491` cycles。结果说明当前 baseline 可以作为验证和后续拟合的起点，但还不能作为所有形状的精确估值。

## 统计复算

从仓库根目录运行，复算总体及正文引用的 CASE4、V1、V3 统计：

```bash
python3 - <<'PY'
import csv
import math
from statistics import mean

path = "autofuse/att/modeling/v35/simt/gather/results/round4/samples.csv"
with open(path, newline="") as stream:
    rows = [row for row in csv.DictReader(stream) if row["has_actual"] == "1"]
subsets = {
    "all": rows,
    "CASE4": [row for row in rows if row["derived_case"] == "4"],
    "V1": [row for row in rows if row["group_id"] == "V1"],
    "V3": [row for row in rows if row["group_id"] == "V3"],
}
for name, subset in subsets.items():
    actual = [float(row["actual_aiv_total_cycles"]) for row in subset]
    residual = [value - float(row["pred_aiv_total_cycles"])
                for value, row in zip(actual, subset)]
    mae = mean(abs(value) for value in residual)
    rmse = math.sqrt(mean(value * value for value in residual))
    mean_abs_pct_error = mean(abs(value) / measured for value, measured in zip(residual, actual))
    print(f"{name}: n={len(subset)}, MAE={mae:.6f}, RMSE={rmse:.6f}, "
          f"mean_abs_pct_error={mean_abs_pct_error:.6f}, mean_residual={mean(residual):.6f}")
PY
```

## 限制与后续

- 需要继续细化 CASE4 的 `b_case(y)`，并补充 `x1_gather_dim_stride` 与 `x2_tensor_size` 的结构修正项。
- `wrapper` 与 `real_entry` 的路径覆盖能力不同，默认路径准入仍需在设备侧抽查。
- 原始 profiling、日志和二进制不入库；`manifest.json` 索引外部历史采集资料，设备复测仍需补齐工具、拟合参数和环境版本。
