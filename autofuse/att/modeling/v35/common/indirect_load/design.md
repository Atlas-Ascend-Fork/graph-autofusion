# 简介

## 目的

说明 IndirectLoad 的多 Pipe 建模、参数归属与 ATT 标准调优接入，供模型维护和回归验证使用。

## 范围

仅涉及 Autofuse ATT 的模型、解析和求解器接入。设备 API 发射策略与模板语义分类沿用现有实现。

# 总体概述

## 软件概述

### 项目介绍

单个 ASCIR API 可同时占用多个硬件 Pipe。`PerfOutputInfo::pipe_res` 原生保存各 Pipe 的符号代价，
无需另建算子专用目标或求解流程。

### 产品环境介绍

默认参数对应 v35/Ascend 950。CANN、Python、Codegen 发射记录和原有 API 性能表保持现有边界。

## 软件功能

API 输出 MTE2、VEC、MTE3 成本，经标准 `GetNodePerf`、`UpdatePerfRes`、`AddNodePerfToPipeCost`
进入 `ModelInfo::objects`、`ternary_op_map`、`head_cost`，直接参与 `AxesReorderSolver::AutoTuning`。

## 设计约束

不建立第二套目标、核心数限制、线程局部模式开关或跨 Result 的专用比较。
不在通用 Pipe 代码中按算子名、模板 role 校正成本。公共 Pipe head 沿用 ATT 的现有计算。

## 假设和依赖关系

使用 Codegen 已确定的调用参数；依赖具体 API 指令表和正数硬件参数。
公式数学和语义前置条件由 API 建模模块判断；新架构可在参数表增加数据记录并复用公式。

# 需求分析与设计

## 整体介绍

Parser 将不发射 API 的节点标为 `skips_api_emit`，将整 block 直写 GM 调用标为
`exec_once_per_block`。前者保留图和内存约束但不计费，后者进入 `node_infos` 并按一次调用计费。
普通 UB 调用仍按原有完整块/尾块和循环次数累加。跨 Result 选择沿用 ATT 原流程。

## 功能需求

### 功能需求 1：标准多 Pipe 与安全回退

1. 介绍：满足公式前置条件的节点直接使用 API 成本，其余节点保留原有占位回退。
2. 输入：静态调用视图、dtype、发射方式、完整块及尾块形状。
3. 处理：`gen_model_info.cpp` 不识别算子建模域，API 独立判断每个节点。
   API 排除 owner 非空、多调用、NegIndex、双偏移、index prepass、SIMT pointwise chain、
   fused members 及非 NoGuard 发射。非整 block 单次发射时，调度 loop repeat 乘积必须等于
   Codegen execution loop extent 乘积。EmbeddingBagReduce 保留上游专用计价。
4. 输出：标准 Pipe 目标；无法建模的调用不启用额外核心搜索。

当前支持范围如下；准确边界以 `IsIndirectLoadPerfSupported` 为准。

| 实现 | 当前模型范围 | 费用归属 |
|---|---|---|
| SIMD RegisterGather / GatherApi | FP16/BF16/FP32 × int32/int64；静态正整数 dense 视图、非退化 gather 轴、UB 输出、TensorActualSize、非 try_embedding；direct 或已实现的 rank-3 power-of-two 地址分解 | VEC 指令及 Gather；边界 Load/Store 仍用标准 API 模型 |
| SIMT StaticInner | 支持的值/索引 dtype、Offset32、dense 静态逐元素 Gather、至多一个线性 GM store；BlockInnerExtent 或有效 GroupedElements | 每 block 一次 VEC 成本 |
| SIMT 整行 MTE | 支持的值/索引 dtype、Offset32、axis=0、2D dense、Store 目标 stride 与逻辑输出 stride 一致且零偏移的整行 MTE body、至多一个 GM store；拆轴后 stride 不一致时不发射 `kSimtOutputIdentity`；正整数行数，行宽大于 warp、行字节对齐且不超过 UB | 单节点输出 MTE2 / VEC / MTE3 |
| SK 单窗口 | FP16/BF16/FP32 × int32/int64；UB 输出、TensorActualSize、window_iter_axes 为空、dense 正整数视图和有效切片轴；FP32/int32 无需升降精度链识别 | MTE2 描述符、VEC Gather 与 scalar 地址循环 |
| 域外 | 无法满足上述公式条件的动态/非 dense 视图、NegIndex、双偏移、多调用及融合代发射等 | 既有回退；ESMM EmbeddingBagReduce 使用上游公式 |

没有源表行数、输出行数、列数或 inner 的测试集区间。EmbeddingRows 按 block_dim 分行；
GroupedElements 还要求 `tile_group_elements > 0`、整行倍数及有效 `full_size`。
StaticInner 和 grouped 成本不在公式内重复筛选训练样本。SIMD 保留实际 MicroAPI 地址分解约束与窗口容量参数。
超出训练样本的数值外推需设备回归验证，支持判定不把样本边界当作算法边界。

`is_simt_identity_gather` 与设备 `kSimtOutputIdentity` 使用同一个判定：单链 GM 输出、
Store 目标 stride 与逻辑输出 stride 完全一致、零偏移及无损 Cast 链。
`simt_embedding_mte_body_eligible` 额外校验 Embedding policy、AICore 索引求值器及输入/输出 dtype。
调度拆轴后的稠密 Store 不放宽身份判定，也不启用整行 MTE。
逐元素路径的线性 GM 写回事实单独记录为 `is_simt_linear_gather`，沿用既有索引、Cast/点算子链及
Store 寻址检查，供 StaticInner 模型与原生 AutoTuning 使用；它不参与设备身份标记发射。

Gather+Reduce 可以分别计费：各 group 内 Gather、Sum、Load、Store 使用各自 API，经 ATT 标准聚合；
图中存在 Reduce 不影响其他节点的支持判定。`has_indirect_load` 沿用既有 semantic_name reuse 隔离用途。

### 功能需求 2：参数与公式分离

1. 介绍：`IndirectLoadPerfParams` 是纯数据结构。
2. 输入：`npu_arch` 或显式自定义参数实例。
3. 处理：`FindIndirectLoadPerfParams` 表驱动查找，未知架构返回空指针；所有 `Model*` 函数
   接收 `const IndirectLoadPerfParams &`。硬件数值、SIMT/SK 拟合项以及 SIMD API 校准比例均集中在表中；
   MicroAPI 的指令时延继续复用公共参数表。删除原通用层的 Load/Store 补丁，不迁移其系数。
4. 输出：同一公式在不同参数下的各 Pipe 符号估值。

## 非功能需求

### 可维护性

通用 Pipe 层仅消费节点属性和 Pipe map；模型覆盖与架构参数属于具体 API。

### 可测试性

复用 ATT API、parser、生成器和模型 Python 测试，验证多 Pipe、一次执行、参数敏感性及安全回退。

### 可移植性

沿用项目 C++17、GCC 最低支持工具链及原构建接口，不增加依赖。

### 可靠性

不修改设备资源生命周期，不新增共享可变状态；远端构建使用 nrun 写租约并主动释放。

### 特性交叉影响

| 检查项 | 适用性与结论 |
|---|---|
| SuperKernel Python、C++/AOT | 不适用：不修改接口、库或设备实现 |
| Autofuse 图优化 | 不适用：不修改 pass 或图结构 |
| Autofuse Codegen/Backend | 适用：验证泛化成本下的 tiling、核数和活动 key |
| AscendC/runtime | 不适用：无新增调用或资源生命周期 |
| Python/C++ 绑定 | 接口不变，使用同源 pyautofuse 回归 |
| 构建打包 | 产物布局不变；内部结构/签名随源码同源重编 |
| 测试覆盖 | ATT/Codegen/Optimize C++ 与 Modeling/Device Validation/Python UT/ST |
| 性能日志 | 候选选择可能变化，无新增日志或 kernel launch |
| 兼容性 | 复用模板身份与 semantic_name 隔离，公开 ABI 不变 |

## 性能

### 编译时长

删除重复模型构造、solver 生成和候选探测，不新增图遍历；使用同源增量构建验证。

### 执行性能

公式可改变满足前置条件的模板调优结果。跨 Result 策略不增加分支；没有新增 kernel launch 或日志。
既有设备时延回归要求不变，历史实测不作为本次重构后的性能结论。

### 内存和产物大小

删除专用目标、重复 solver 和覆盖矩阵，参数表只保留只读小数据。

## 接口设计

### 新增/修改接口描述

内部接口：`FindIndirectLoadPerfParams(npu_arch)` 返回已登记架构的只读参数指针；
`EvaluateIndirectLoad(output_shapes, node_params, perf, params)` 输出标准 Pipe map，返回 `af::Status`。
`IsIndirectLoadPerfSupported(params)` 校验公式条件，`IsIndirectLoadPerfSupported(node)` 额外校验调用次数。
`GetModelInfoMap` 删除算子专用 enable 参数；`NodeInfo` 删除两个算子建模开关。

### 接口检查项

内部结构和测试随源码同源重编；不改变公开 Python、runtime、tiling data ABI 或安装路径。
参数、覆盖与行为测试见 ATT `test_indirect_load_perf.cpp`。

## 软件设计

### 关键数据结构

`NodeInfo::skips_api_emit`、`exec_once_per_block` 描述计费行为；`ModelInfo::supports_model_tuning`
表示目标是否足以支持调优。`IndirectLoadPerfParams` 由静态表持有，显式参数实例由调用方持有。

### 关键技术/算法

每次发射内同一 Pipe 成本求和；完整块/尾块按标准调用次数累加，Pipe 间沿用 ATT 的重叠假设。
直写 GM 的模型已涵盖整 block，不再乘 UB 循环次数。

### 流程设计

图例：浅红「原流程」为已删除门控，浅绿「当前实现」为本次调整。

```mermaid
sequenceDiagram
  participant G as gen_model_info
  participant A as IndirectLoadApi
  participant P as 标准 Pipe 聚合
  rect rgba(255,220,220,0.5)
    Note over G,P: 原流程：整图白名单、SK 4-group 识别、样本 shape 区间
    G->>A: use_modeled_indirect_load 与 promotion 标志
    A->>P: 白名单节点成本
  end
  rect rgba(220,255,220,0.5)
    Note over G,P: 当前实现：逐节点数学/语义条件与调用次数校验
    G->>A: 原生 NodeInfo 与发射参数
    A->>A: 支持判断及 Model* 公式
    A->>P: 标准多 Pipe 或既有占位回退
  end
```

后续标准 ModelInfo → 原 AutoTuning → 原 Result 选择；无新增异常回滚路径。

### 对子模块的修改

Parser 填节点属性，API 模型消费参数表，生成器删除第二套目标和 solver，建模文档删除独立覆盖探针。

### 错误处理

#### 系统错误

沿用原 ATT 状态返回与构建错误处理；测试产物保存在仓库外。

#### 接口错误

域外调用走既有模型；不以特殊目标或默认模板名隐藏缺失。

## 安全检查

已读取 `docs/guidelines/codeing_redline.md`，不新增外部输入索引、资源申请、runtime 接口或公开 ABI。
不新增芯片分支到通用代码，架构差异集中于模型参数表。

## 兼容性检查

原 ESMM `kEmbeddingBagReduce` 专用公式及不满足前置条件的动态 shape、NegIndex 回退保留。
Gather+Reduce `!3411` 不再按整图排除；独立 Gather 和 Sum group 分别计费。
模板/API 发射与语义名称采集点不变；仅 ATT 成本和调优接入变化，沿用既有命名分类。

## 测试设计

### 测试边界

覆盖 API 参数至 Pipe 输出、标准表达式聚合、parser 属性、solver 生成和 Python 工具/绑定。

### 测试用例设计

| 类别 | 检查 | 方法 |
|---|---|---|
| 功能 | 单节点三 Pipe、每 block 一次、跳过边界、完整块/尾块 | ATT C++ UT |
| 参数 | 区间外 shape、全部支持 dtype、FP32/int32 SK 单窗口、自定义参数改变各 Pipe 估值 | API C++ UT |
| 兼容性 | 上游 ESMM、域外、动态 shape、NegIndex、Gather+Reduce 组合计费、gen_model_info 无建模门控 | ATT/Codegen/Optimize UT |
| 工具与绑定 | Modeling、Device Validation、Autofuse Python | pytest |

### 测试命令

通过 nrun 在 950 上同源编译，所有构建 `-j 8`，运行完整 `att_ut`、`test_main`、`optimize_ut`
及对应 Python 测试。执行 `clang-format -i`、`git diff --check`、Ruff 和版权检查。

## 验收标准

移除整图/样本门控及开关符号、逐节点支持判定和调用次数回归通过；环境指纹与测试日志对应同一源码。
设备性能需另行按 [工具说明](../../../../../tools/modeling/v35/common/indirect_load/README.md)采集并独立报告。
