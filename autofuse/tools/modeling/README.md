# ATT 建模工具

按模型家族组织工具。[V1](v1/README.md) 包含 WhereExtend 尾块调整脚本；[v35](v35/README.md) 包含 DMA、NDDMA、MTE2 复算、GetOpHeadCost、Gather 和 IsInf。设计、用例和精简结果见[模型归档](../../att/modeling/README.md)。

原六组工具整体移入 `v35/`，其中 `op_head_cost` 位于 `v35/common/op_head_cost`。各工程保持完整，NDDMA 预测器使用的模型 JSON 一并保留。CLI 参数、target 和数据格式不变，调用者需更新脚本路径；不保留重复工程或新增平台分派。使用私有构建/输出目录和既有共用设备锁，不复制 CANN、不保存张量转储。

命令中的路径默认相对仓库根，CMake/Python 内部默认路径相对源码位置解析。实际设备架构、API 头文件版本和模型家族分别记录，不能相互替代。模板、tiling 和日志定位仍使用 [ATT Analyze](../att_analyze/README.md)。

## 模型与复现入口

新增或修改模型时，必须同时归档可执行调整脚本，并在设计页指向具体代码分支、合成用例、采集和拟合脚本；后续调整必须更新并复用该归档脚本。记录 dtype、shape、stride、执行路径、计量口径与所需设备环境。工具入口应能反查设计与输入清单。独立关联训练和留出，报告公式、误差、域外控制和生产默认选解。采样、原始 profiling 和拟合产物写入独立输出目录。

[转置与双缓冲 DMA](v35/dma/README.md#rerun-dma-model)提供一套可执行示例。它按场景校验模型映射，允许替换合成 CSV 和拟合项，并保存环境和输入指纹。同一物理调用路径可以扩展用例。新增物理路径需要对应的采集器。公式 UT、离线复算和真机采集应分别记录覆盖范围。

<a id="api-batch"></a>

## 按 API 批跑建模

从仓库根目录执行。每个 API 有一个入口，位置和用例范围见下表。

| API | 脚本入口 | 已注册实验 |
| --- | --- | --- |
| [v1 WhereExtend](v1/vector/where_extend/run_models.py) | [`run_models.py`](v1/vector/where_extend/run_models.py) | 尾块公式检查、UT 测量与无系数复算 |
| [v35 NDDMA](v35/nddma/README.md#batch-models) | [`run_models.py`](v35/nddma/run_models.py) | 23 个实验：Round1–5、dense_padded_2d、padded、lanes、direct_store、same_loop_wide_group、wide_ng2、narrow_source、padded_ng2、稀疏与特化 ND 系列 |
| [v35 Load](v35/load/README.md) | [`run_models.py`](v35/load/run_models.py) | 21 个实验，覆盖小块、低核单行、稠密、跨距、Compact、FP16 紧密二维与 LoopMode |
| [v35 Store](v35/store/README.md) | [`run_models.py`](v35/store/run_models.py) | 4 个实验，覆盖小块连续、对齐中等负载、对齐高并发及短行 Compact LoopMode |
| [v35 IsInf](v35/vector/isinf/README.md#batch-models) | [`run_models.py`](v35/vector/isinf/run_models.py) | FP16/FP32 对齐 repeat sweep |
| [v35 `Rand`/`Randn`](v35/vector/rand/README.md) | [`run_models.py`](v35/vector/rand/run_models.py) | 公式校验（含 129 fp32 的 113/281 断言锚点）；无上板采集 |

各入口支持 `--list`、按名称选跑和默认全跑。`--mode check` 核对归档输入，`--mode measure`
上板采集再拟合，`--mode fit` 使用 `--samples-dir` 内已归档的测量数据。`--dry-run` 只打印计划。
`measure` 和 `fit` 需要一个尚不存在的 `--output` 目录，生成每个实验的 `run.log` 和独立结果、
根目录的 `summary.json`。某实验失败时，依赖它的实验标为 `blocked`，其余继续执行，批跑返回非零。
设备采集串行运行，使用 `--device-lock` 指定设备共用的锁文件。

### 给已有 API 增加实验

在对应 API 的 `experiments/` 下添加一个 Python 脚本，文件名（不带扩展名）即实验名，
模块首行文档字符串用于 `--list`，以 `_` 开头的文件用于共享代码。`commands(args, output)`
返回按顺序执行的 argv 列表，可直接复用现有采集、拟合和画图工具。`args.mode` 是执行模式，
`output` 是分配给该实验的目录，`args.samples_dir` 提供归档测量输入。`commands` 只构建命令，
以便 `--dry-run` 能预览。需要其他实验产物时，在本脚本声明 `REQUIRES = ("upstream",)`，
从 `output.parent / "upstream"` 读取产物，入口会补齐依赖并按顺序执行。
可参考 [lanes 子脚本](v35/nddma/experiments/lanes.py)和 [Round2 子脚本](v35/nddma/experiments/round2.py)。
新采集器要在调设备时使用同一把锁，同时在设计页关联产品分支、用例、实验入口和拟合口径。

<a id="model-reproduction-gaps"></a>

## 复现覆盖与缺口

| 模型或路径 | 已有入口与证据 | 仓内复现还缺什么 |
| --- | --- | --- |
| v35 FP32 批量平面 NDDMA、lane 交换 NDDMA | [模型映射和复现命令](v35/dma/README.md#rerun-dma-model)覆盖代码、设计、CSV、精度、采集、拟合和留出验证。[端到端脚本](v35/dma/reproduce_transpose_copy.py)支持默认和固定 PGO 方案比较。 | 同一采集路径可通过 CSV 扩充 shape、stride 和核数。当前拟合支持载荷、行数或核数的单变量多项式，多变量模型和新物理调用路径需要单独接入。 |
| v1 / A3 Load、Store | [Load 归档](../../att/modeling/v1/mte2/load/README.md)和 [Store 归档](../../att/modeling/v1/mte3/store/README.md)记录历史证据和采集索引。 | 缺与当前 V1 API 对齐、在 A3 验证的合成用例、采集器及拟合入口。Store 归档中的历史 v35 参数快照不能作为 V1 标定依据。 |
| v35 早期 DMA 标定 | [DMA 采集](v35/dma/README.md)、[离线复算](v35/mte2/README.md)和 [NDDMA 采集](v35/nddma/README.md)覆盖多类描述符。部分历史批次仍可用现有预测和样本复算误差。 | 部分原始采集器和精确运行条件未留存。复现这些批次需要补齐对应设备 API、调用循环、缓存策略和环境版本的采集配置。 |
| v35 Cast、Compare、Where、IsNaN、IsFinite、Reduce | [Vector 归档](../../att/modeling/v35/vector/README.md)有设计、公式或分支 UT，部分模型有历史实测 CSV。 | 缺与归档 CSV 和生产 API 路径对应的独立上板采集及拟合入口。Reduce 归档的定向 UT 和业务选解验证各自覆盖公式与结果。 |
| v35 SIMT Gather | [Round4](../../att/modeling/v35/simt/gather/results/round4/report.md)有合成因子、历史预测和实测，可复算误差统计。[Vector Gather 工程](v35/vector/gather/README.md)可采集转置中的 bank/mask 组件。 | 缺 GatherSimt wrapper 和 real-entry 的采集工程，以及重建预测的拟合脚本和系数。组件周期与完整 SIMT Gather 路径的周期口径不同。 |
| v35 Vector Transpose、TrueDiv/Rsqrt VF | [Transpose 的组件采集](v35/vector/gather/README.md)和 [VF 指令采集](v35/vector/vf/README.md)可复测局部成本。 | 完整模板的等价调用需要各自的 shape/stride 用例和采集入口。TrueDiv/Rsqrt 沿用已有指令参数，当前完整公式主要由定向 UT 核对。 |
| v35 IsInf | [独立采集和拟合工程](v35/vector/isinf/README.md)已归档。 | 公共归档中的拟合报告依据占位样本，仍需目标设备采样与独立留出验证更新结论。 |
| v35 `Rand`/`Randn` | [公式校验入口](v35/vector/rand/README.md)与 [模型设计](../../att/modeling/v35/vector/elewise/rand/design.md)，锚点为定向 UT/ST。 | 缺目标设备的采集工程、样本与独立留出；模型尚未按 dense/SIMD/SIMT/张量 seed 分支拆分。 |
| v35 FP32 全载 Softmax | [模型说明](../../att/modeling/v35/vector/softmax/README.md)指向私仓的采集和评估工程，公开仓有定向 UT。 | 公开仓缺对应的独立采集入口和合成输入清单。 |

补齐某一行时，先冻结产品分支和实际设备 API，建立对应的合成用例和采集命令。再用独立留出检验公式，并用固定快慢候选核对生产排序。逐点样本、拟合输出和原始 profiling 随运行留存于私仓。
