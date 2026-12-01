# 用例说明

本页定义 `exploration/`、`one_dimensional/`、`two_dimensional/`、`multi_dimensional/` 中的
基础实验分组表。根目录 [cases.csv](cases.csv)、[cases-narrow-source.csv](cases-narrow-source.csv)
和 `results/<run_id>/` 下的用例/样本属于标定增补，使用各自的可执行描述符与结果 schema，
字段、执行命令和训练/留出角色以[增补设计](design.md)及对应批次 manifest/report 为准。

CSV 记录实验规划，不是当前 ATT 分支的完整覆盖证据。实际预测应先按
[选择规则](summary.md#att-实际选择范围)区分物理一维重拟合、逐轴模型与两种 NG2。
其中 `enable_store=0` 等字段是实验控制描述；当前采集工具仅运行 MTE2，
不提供 `--enable-store` 参数，CSV 不应直接当作工具输入。

各阶段的 `*_cases.csv` 或 `cases.csv` 是**实验分组与覆盖条件表**，每行代表一组受控实验，
不是逐样本 factor CSV，也不是实测或预测数据。完整组合应按扫描变量展开并完成安全过滤。

| 字段 | 含义 |
| --- | --- |
| `case_id` | 本归档内的用例组标识 |
| `purpose` | 这组实验要验证的问题 |
| `descriptor` | API 顺序的 dims/stride 关系，或所需访问模式 |
| `scan` | 扫描变量；分号分隔，集合用竖线分隔 |
| `controls` | 固定条件及安全边界 |
| `role` | fit：拟合；validation：独立验证；diagnostic：诊断；mixed：组内分角色 |
| `model_target` | 实验用于识别或验证的模型项、参数或性质 |

用例规划遵循“固定基础项 -> 标定独立修正 -> 验证组合与外推”的顺序。
每个实验组都指定建模目标；诊断组用于选择变量或检查假设，不直接作为新增成本项。

## 用例入口

- [敏感性摸底](exploration/sensitivity_cases.csv)：独立扰动敏感因素，并检查异常稳定性。
- [一维连续基线](one_dimensional/baseline_cases.csv)：线性拟合、shape/dim 诊断及核数验证。
- [机制诊断](exploration/transaction_cases.csv)：检查当前 stride 修正与多核倍率的假设。
- [一维 stride 与多核](one_dimensional/stride_multicore_cases.csv)：单核修正、多核倍率及密集网格验证。
- [二维](two_dimensional/cases.csv)：配对、转置、外轴 stride、多核和三维继承。
- [三维验证](multi_dimensional/three_dimensional_cases.csv)：固定当前参数评价三维布局。
- [高维逐轴叠加](multi_dimensional/axis_composition_cases.csv)：固定当前参数评价四维/五维布局。

## 实验展开

先按 descriptor 与 scan 展开配置，再应用 controls 中的固定条件和安全边界。
采集 factor 需要包含 dtype、完整 dims/stride、block_dim、repeat、offset 和唯一 token，
仅有布局名称或尺寸的简化清单不能直接用于采集。

配对实验必须保存锚点关系；参数继承实验必须冻结依赖参数；
外推验证组在选型和拟合前就应划分。实际运行由建模工具完成，工具源码不属于本归档。

## 统一口径

API 向量按源用例顺序填写，进入硬件 loop 模型时反转；stride 单位为元素。
后续主线使用每核每次的字节数 `B` 与 `cycles/block/repeat`，定义见[整体模型总结](summary.md)。
GM/UB 安全过滤以实际 span 加 guard 为准，不能只看逻辑数据量。

同一 token 的重复测量不作为独立拟合样本；配对锚点必须使用真实测量。
留出组不参与模型选择或参数估计。多维实验直接验证逐轴和，不拟合额外缩放。
这里的 CSV 是面向当前模型的实验规划，不是历史用例或实测数据快照。
