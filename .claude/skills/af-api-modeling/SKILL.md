---
name: af-api-modeling
description: Use when graph-autofusion 用户需要对单个 AscendC API 做上板性能建模、编写 perf bench、设计用例、采集 msprof、拟合性能公式、落地 ATT 或归档实测结果。覆盖 IsInf/IsNan/IsFinite/Cast/Compare 的 repeat 建模，以及 A5 TF GatherExtend 等含 GM 搬运、SIMT、Vector、运行时分支的多变量建模。
---

# 单 API 上板性能建模流程

**先确认实际执行路径和计费范围，再选择解释工作量的最简单公式。** 每个变量要能从源码推导并在 ATT 求解时取得。系数必须来自目标设备实测，指令表和模拟数据只能用于对照和自测。

## 第零步 选择建模方法

记录目标架构、框架、节点、compute type、生成调用和验收目标。A5 以 dav-3510 为目标。按实际执行路径选用下表，混合 API 可逐分支选不同方法。

| 执行方式 | 优先验证的工作量 | 参考流程 |
| --- | --- | --- |
| 纯 Vector | `repeat = ceil(count / repeat_elm)` | 阅读 [IsInf 示例](references/isinf-example.md)，含编译、运行、解析、拟合及回填细节 |
| 多层循环 Vector | 内层 repeat 总数、外层次数、尾块 | 分开统计循环内外的操作 |
| 搬运 | 字节数、独立搬运次数、对齐 | 固定总量改变分段数，核对搬运流水 |
| SIMT | 线程轮数、每线程处理量、访问模式 | 从实际 launch 和循环步长推导 |
| 运行时自适应 | 按命中路径组合上述变量 | A5 TF GatherExtend 必读 [GatherExtend 示例](references/gather-extend-example.md) |

工具放在 `autofuse/tools/modeling/<category>/<api>/`，沿用对应架构现有目录，如 `v35/vector/isinf/`，只保留 kernel、构建、采集和拟合脚本。用例、实测结果、设计和报告放在 `autofuse/att/modeling/` 下按 `autofuse/att/modeling/README.md` 确定的模型目录，运行方法写入该目录的 `README.md`。以下规则适用于所有示例。

## 第一步 源码、分支和 bench

1. 按 `af-perf-modeler` 定位 `autofuse/v35/ascir/generator/v2_ascir_codegen_impl.h` 的 API 名、调用类和头文件。沿 `autofuse/v35/codegen/reg_api_call/` 的 `Generate` 追到实际调用。项目内实现查 `autofuse/v35/ascendc/api_regbase/`，官方实现查 `../asc-devkit` 的声明和目标架构实现。用真实生成代码或 codegen UT 交叉检查。区分业务已证实、仅源码可达和未确认的路径。
2. 输出有序分支树。递归追踪模板特化、运行时谓词、容量检查、early return 和回退。每个叶子记录 `branch_id`、源码位置、排除的高优先级路径和实际操作。保留不同入口到同一 helper 的路径差异，合并拟合需有实测依据。
3. 按签名列出每个原始参数的类型、单位、codegen 来源、ATT 可见性和缺失处理。另列派生工作量及其源码循环、取整和对齐依据。区分单次 API 内部分块、codegen 外层调用和 bench 的 `loop_count`。单列 ATT 无法预知的数据分布，作为敏感性实验因素。
4. 编写 `<api>_perf_bench.asc` 和 `CMakeLists.txt`。复现模板实参、GM/UB 位置、TPipe 上下文、实际容量和同步范围。按实际同时驻留的 buffer、对齐和预留空间核算 UB。禁止提前执行 API 内部搬运。独立计算 golden，校验有效输出并回显实参。
5. 单 block，默认 `loop_count=1`，kernel 内调用次数严格等于该值，不插入 warmup 或内部计时。分支探针使用独立诊断构建，按相同输入、编译配置和 tiling 关联正式样本。可用无侵入跟踪替代探针。仅重算预期谓词不能证明设备实际命中。

## 第二步 运行与采集

`run_bench.py` 分开构建 CPU 和 NPU 产物，支持 `--cases`、`--output`、`--skip-build` 和批次隔离。CPU 仿真只验证正确性，明确记录不支持的路径。无目标设备时完成可行的编译和验证，标注待实测，保留已有 NPU 结果。

先用各路径代表点试采 `msprof`，核实 `op_summary` 的 kernel 身份、字段、单位、Block Num、ratio 格式和统计范围。在 README 中逐项记录测量目标、原始字段、换算、对照实验与 ATT 归属。

| 测量目标 | 采集与解释 |
| --- | --- |
| 整体时间 | 保存总周期、duration，用于验证最终聚合结果。用同结构对照 kernel 评估 bench 专有初始化、CopyOut 等，只有验证可分离后才扣减 |
| Vector | 仅在字段语义确认时用 `aiv_total_cycles / Block Num * aiv_vec_ratio` 估计 Vector 活跃周期 |
| 搬运、Scalar、SIMT、同步 | 按设备实际可用计数器或受控对照实验区分。缺少可解释指标时标注未分离，不虚构列名或用 Vector 比例代替 |

流水可重叠，禁止直接相加活跃周期推算总耗时。若只能验证整体成本，先核对 ATT 聚合方式，不能把总周期填到 `AIV_VEC` 后再计搬运。某条流水不活跃允许为零，缺失指标与零值分开记录。

默认每点独立运行 5 次取有效样本中位数。只读当前 `run_id` 下该用例的正式 profiling，排除诊断和对照 kernel。保留原始数据，记录有效次数和失败原因。进程失败、校验失败、分支不符或未确认、目标测量缺失或无效的样本不得参与拟合。失败点仍占行，目标值留空，继续整批并在结束时返回非零状态。

## 第三步 用例与证据

- 单变量沿用 IsInf 的 `combo,count,repeat,loop_count`。多维 `cases.csv` 使用唯一 `case_id`、`expected_branch`、`split`、`loop_count` 和 API 原始实参。数据相关时增加 `index_pattern`、`seed` 等重放信息。校验参数组合、合法地址、容量及派生量，错误标行号。
- 多维 profiling 按 `profiling/<run_id>/<case_id>/` 隔离。结果文件与用例逐行对应，保留实参，增加 `actual_branch`、证据索引、状态、派生量和 `measured_cycles`。多目标分列保存原始指标，写明单位。预测值可以写在同一文件的 `model_predict_cycles` 列，也可以按 `(结果文件名, case_id)` 关联到单独的回放文件；采集阶段预测留空。
- 先划分拟合与独立验证集，重复测量不得跨集。覆盖正常点、阈值两侧及等号、尾块、容量回退、跨区间和真实生成的 tile。固定其他变量逐一改变候选因素，再补组合点。多变量按可辨识性和验证误差补点，不套用固定点数。
- 报告各路径预期数、实际命中数、未确认数和不符样本。若输入内容显著影响性能但 ATT 不可见，实测多种分布，报告代表性或保守估计的依据、误差和局限。

## 第四步 分支拟合与验收

`fit_curve.py` 按已验证的执行路径、模板特化和测量目标分组。以 `measured_cycles / loop_count` 作为单次调用观测值。优先验证 `a * repeat + b`，必要时引入独立工作量、多层循环次数、`ceil(count / capacity)` 阶梯项或源码阈值分段。只用拟合集选型和求系数。

检查含截距的设计矩阵满秩、样本充足、系数符号和外推合理性。共线时补控制变量实验或删冗余项。用已知系数模拟数据自测归一化、秩不足和异常输入处理。缺少有效数据的分支标为未拟合，返回非零状态，仍保留 `report.md`。

报告每组公式、单位、适用范围、样本数、R²、逐点残差。独立验证报告 MAE、MAPE、P95 和最大相对误差，单列边界点，小值或零值另报绝对误差。按任务约定精度验收，未约定时如实报告。误差大先复核命中路径、采集范围和工作量，调整模型后另留独立验证点。

## 第五步 ATT 落地与归档

1. 从 `autofuse/v35/att/api_perf_register/ascir_api_perf_v2.cpp` 跟踪实际注册、eval 解析、V1 复用和 pipe 聚合。逐项列出 API 内部成本、codegen 同步、已有计费、bench 专属成本和最终归属。已拟合的固定开销不再加 `GetVFHeadCost()`、理论指令或其他重复项。
2. 缺参时按 `af-perf-modeler` 走 `EnrichAscirGraphNodeParams` 预注册 → `Generate` 填原始符号参数 → `specific_params` → `FillSpecificParams` → `NodeInfo` → perf。保留轴顺序和 stride，避免保存 tiler 展开的 C++ 字符串或仅保存一次实测的分支。检查求解时可见性与循环依赖。动态条件使用 ATT 支持的表达式，不能表达或参数缺失时明确回退及精度影响。
3. 按源码顺序实现分派，常数注明报告与设备版本。相同调用按 `call_count` 乘单次成本，尾块或不同路径分别求和。未测分支保留明确标记的回退。按最终公式同源回填单次预测，与归一化观测值比较，禁止手调或用其他分支系数冒充。
4. 用 `af-test-developer` 验证参数透传、分支边界、符号条件、外层多次调用、缺参回退及 V1 隔离。改动 C++ 后执行 `clang-format -i` 和相关 UT。回放真实生成用例，比较同一问题不同 tiling 的预测与实测排序，记录选错的候选及原因。
5. 按仓库设计文档规范更新 `design.md` 并检查跨特性影响。归档 `cases.csv` 和 `results/<run_id>/{manifest.json,samples.csv,report.md}`，用例和结果可以按实验拆成多组同名文件。CSV 直接复制，报告依据实测报告整理，不重新拟合。manifest 记录设备、CANN、源码版本、命令、证据索引。保留工作区 profiling、样本和报告，构建产物与原始 profiling 不入库。
