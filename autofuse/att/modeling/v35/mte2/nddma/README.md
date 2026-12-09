# NDDMA 建模归档

本归档位于 `modeling/v35/mte2/nddma`，汇总当前 ATT 的基础模型、标定增补和验证证据。
先读 [整体模型总结](summary.md)，了解基础公式、参数来源和当前选择范围；
实验按控制变量与参数继承关系规划，设计与过程按一维、二维、多维分类。
[用例说明](cases.md)统一解释各阶段 CSV 的字段和数据口径。

[FP32 三维 NDDMA 直接写回](multi_dimensional/fp32_transpose_direct_store.md)归档批量平面转置和对齐 lane 交换的独立设计及合成用例。

当前实现还包含物理一维整 API 重拟合和二维 NG2 高核分段重拟合，选择条件与完整公式见
[ATT 实际选择范围](summary.md#att-实际选择范围)。`parameters.json` 的顶层参数仍用于多维与保留 NG2，
`calibrated_physical_1d` 用于物理一维；`ng2_model.json` 的 `calibrated_high_core` 用于 NG2 重拟合。
下表的一维到多维继承路线描述保留分支的实验规划，不能代表所有当前 ATT 分支。

当前新增的 padded NG2、small INT64、packed/sparse rank 3/4、窄连续源及直通写回标定，见
[增补设计](design.md)和下列实测归档。基础参数记录与增补结果分别维护，不能跨分支套用精度指标。

| 实测批次 | 内容与证据 |
| --- | --- |
| [pr2921-d68](results/pr2921-d68/report.md) | 物理一维、NG2 与 rank 3/4 等标定验证，角色和环境见同目录 manifest |
| [narrow-source-v1](results/narrow-source-v1/report.md) | FP32 窄连续源、长转置轴的独立标定与验证 |
| [direct-store-v1](results/direct-store-v1/report.md) | packed 二维 NDDMA 直通写回的并发成本、训练与独立留出 |

```text
nddma/
├── README.md
├── summary.md                       # 整体模型、参数关系与结论
├── cases.md                         # 用例说明
├── design.md                        # 当前标定增补
├── cases.csv                        # 增补模型的可执行描述符
├── cases-narrow-source.csv           # 窄连续源描述符
├── results/                         # 按 run_id 保存增补实测证据
├── exploration/                     # 摸底、机制探索与公共约定
│   ├── experiment_conventions.md
│   ├── sensitivity.md               # 敏感因素与测量稳定性
│   ├── sensitivity_cases.csv
│   ├── transaction.md               # 交易粒度与转置成本
│   └── transaction_cases.csv
├── one_dimensional/                 # 一维模型
│   ├── baseline.md                  # 连续访问基础成本
│   ├── baseline_cases.csv
│   ├── parameters.json              # 当前 Base 与一维修正系数
│   ├── stride_multicore.md          # 非连续修正与多核倍率
│   └── stride_multicore_cases.csv
├── two_dimensional/                 # 二维模型
│   ├── design.md
│   ├── cases.csv
│   └── results/                     # 当前二维参数及验证状态
└── multi_dimensional/               # 多维模型
    ├── three_dimensional.md         # 三维逐轴模型验证
    ├── three_dimensional_cases.csv
    ├── axis_composition.md          # 高维逐轴继承
    └── axis_composition_cases.csv
```

| 文档 | 规划依据 | 实验用于什么建模 |
| --- | --- | --- |
| [敏感性摸底](exploration/sensitivity.md) | 分开扰动数据量、访问模式与测量顺序 | 确定需要进入模型的变量，排除采集噪声 |
| [transaction 与转置机制](exploration/transaction.md) | 固定连续锚点，分别扰动读写访问和核数 | 检查 N_G、N_GU、rho 的机制假设 |
| [连续基线](one_dimensional/baseline.md) | 固定连续、对齐访问，先研究数据量再研究核数 | 拟合基础吞吐率 T 和固定开销 H |
| [stride 与多核修正](one_dimensional/stride_multicore.md) | 冻结 Base，分别标定 GM、UB 联合项及多核倍率 | 拟合 N_G、N_GU 和 rho，并独立验证一维公式 |
| [二维 N_G2 特化](two_dimensional/design.md) | 冻结一维修正，标定外轴 M/is2 的影响 | 建立 N_G2，并继承一维多核 rho |
| [三维验证](multi_dimensional/three_dimensional.md) | 固定当前参数，对比连续、转置与 GM 非连续布局 | 验证三维 N_D，不另拟合专用成本 |
| [高维逐轴叠加](multi_dimensional/axis_composition.md) | 冻结一维参数，逐轴构造绝对差 stride | 验证不带额外缩放的 N_D |

参数与当前实现逐项对应；待验证阶段只记录规划和状态，二维 `results/` 保存当前参数文件及说明。
公共归档约束与验证要求见 [实验约定](exploration/experiment_conventions.md)。

数学依据为 [nddma_model.cpp](../../../../../v35/att/api_perf_register/nddma_model.cpp)。
本次归档不修改模型代码；采集与拟合代码见 [NDDMA 工具](../../../../../tools/modeling/v35/nddma/README.md)。
基础实验规划没有配套的完整独立实测快照；增补结果的精度结论仅适用于各批次声明的描述符与环境。
