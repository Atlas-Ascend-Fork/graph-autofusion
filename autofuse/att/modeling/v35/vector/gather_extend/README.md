# A5 GatherExtend 建模归档

从[实验报告](report.md)查看实验设计、最终精度和各阶段结论，从[场景表](results/scenarios.csv)查公式，从[设计文档](design.md)核对分派规则。生产系数以 [gather_coefficients.h](../../../../../v35/att/api_perf_register/gather_coefficients.h) 为准。

## 数据文件

| 文件 | 内容 |
|---|---|
| [cases.csv](cases.csv) | 测试集，8077 个用例，可以再次上板运行 |
| [results/results.csv](results/results.csv) | 结果集，同样 8077 行，包含每个用例的实测值和模型预测值 |
| [results/scenarios.csv](results/scenarios.csv) | 场景表，每种实测场景的公式、样本数和误差 |

两份数据文件按 `case_id` 一一对应，用例编号在全部数据中唯一。`batch` 列标明用例来自哪组实验。所有用例都在 A5 上采集。总周期系数由其中 7 组实验的 7286 个用例拟合得到。两条流水各自的活跃周期系数使用 Vreg、DataCopy 和单轴全量加载 ShortVector 场景的全部用例拟合，不区分实验组。

| batch | 实验 |
|---|---|
| `width` | 8 种 params 类型与 2 种索引类型的对比，拟合各路径的基础公式 |
| `axes_0`、`axes_1` | 1 到 8 根向量化轴，拟合多轴修正 |
| `segments_0` | 固定字节数、不同搬运段数，拟合 DataCopy 公式 |
| `fixed_vreg_0`、`fixed_small_0`、`fixed_small_1` | 固定地址校准，拟合小输出块修正和两条流水的系数 |
| `cases` | FP32 基线，不参与总周期系数拟合，参与双流水系数拟合和误差统计 |
| `edges_0` | 小输出块和尾块，不参与总周期系数拟合，参与双流水系数拟合和误差统计 |
| `small` | 单轴小输出块，不参与总周期系数拟合，参与双流水系数拟合和误差统计 |

测试集的列是用例参数。`dtype`、`axes`、`gap`、`radix`、`mode` 是后面几组实验才引入的参数，早期的实验按默认值填写。全部用例的 `pattern` 为顺序索引，`radix` 为 2，`gap` 为 0。

结果集在用例参数之外还有三类列。

- 实测值：`actual_branch`、`status`、`measured_cycles`（增量周期），`delta12`、`delta24`、`delta_gap_pct`（增量的稳定性），以及 `vec_cycles`、`mte2_cycles`（两条流水的活跃周期）。
- 模型预测：`predicted_cycles`、`abs_error_pct`、`measured_route`、`predicted_route`、`att_vec`、`att_mte2`。
- 拟合时的分组：`family`、`selector`。

采集时的设备、命令和文件哈希记录在提交历史的 `manifest.json` 中，原始 profiling 留在采集设备上。

## 换芯片版本后重新拟合

在新的芯片上运行测试集的全部用例，把实测值写入结果集，再运行拟合脚本，即可得到新芯片的系数。开始前需要确认两点：GatherExtend 的实现在新芯片上没有变化，用例的分支预期仍然成立；用例的临时缓冲区和输出块大小没有超出新芯片的片上存储容量。

归档中没有专门留出的验证集，所以新系数的精度需要在新的芯片上另外采集用例来检验。

## 离线拟合

使用 Python 3 和 NumPy，从仓库根目录进入工具目录。脚本读取结果集 `results/results.csv`，按 `batch` 区分各组实验，依次完成位宽归类、多轴修正、小 tile 压缩和双流水拟合，不依赖中间系数文件，无需上板。

```bash
cd autofuse/tools/modeling/v35/vector/gather_extend
python3 unified.py
```

默认更新结果集中的模型预测列，以及 `results/` 下的 `scenarios.csv`，并在终端打印分组误差统计。仅在确认要更新生产系数头 `gather_coefficients.h` 时使用 `python3 unified.py --generate`。

`width_report.py`、`axis_report.py` 和 `static_report.py` 是 `unified.py` 调用的三个阶段函数，在内存中传递系数，不再单独写入文件。设置 `GATHER_ARCHIVE` 指向归档副本可隔离复算输出。

## 上板采集

从仓库根目录执行以下命令。`CANN_ENV` 可指定环境脚本。独立部署时将同版本 `gather.h` 放入[工具目录](../../../../../tools/modeling/v35/vector/gather_extend/)，设置 `GATHER_ARCHIVE` 为归档的绝对路径。`--cases` 可以指定另一份测试集。

`--batch` 选择要运行的实验，可以重复指定；不指定时运行测试集中的全部用例。

```bash
cd autofuse/tools/modeling/v35/vector/gather_extend
archive=../../../../../att/modeling/v35/vector/gather_extend
bash run.sh build
bash run.sh python3 run_bench.py --delta --batch axes_0 --repeats 5
```

运行脚本会校验输入、核对探针分支并采集周期。每次运行在归档下被忽略的 `profiling/<run_id>/` 输出 `cases.csv`、`samples.csv`、`manifest.json`，增量模式另存 `raw.csv`。这些是采集工作文件。确认采用后，把 `samples.csv` 中的行追加到结果集 `results/results.csv`，同时把对应用例加入测试集，然后重新运行 `python3 unified.py`。新增一组实验时，需把它的名字加入 `case_io.py` 的 `BATCHES`；如果属于多轴实验，还要加入 `AXIS_BATCHES`。
