# 简介

## 目的

本文描述在 Autofuse 图优化阶段新增的 `CyclicExternalLiftPass`（循环外提）pass 的设计。该 pass 把「循环内 Load/Gather 之后的连续外轴 Broadcast」外提到 Store 之前，消除每轮迭代的广播开销。目标读者为 Autofuse 图优化与 codegen 的开发者和 reviewer，期望读者据此理解 pass 的触发条件、改写语义、fail-closed 边界与测试覆盖。

## 范围

本次设计仅涉及 Autofuse 的 optimize 图优化层：

- 新增 `cyclic_external_lift_pass.{h,cpp}` 与广播视图公共工具 `broadcast_view_utils.h`；
- 抽取 `broadcast_backward_pass.cpp` 中的广播视图 helper 下沉到 `broadcast_view_utils.h`，并改名 `TensorInfo → BroadcastTensorInfo`；
- V1/V2 PassRunner 注册与 pass 时序。

不涉及：GE 侧的 `CyclicExternalLiftPass`（GE 已独立维护一份）、SuperKernel、codegen/tiling 的算法改动，以及 Inductor ascir lowering 的图形态改造。

# 总体概述

## 软件概述

### 项目介绍

循环外提能力最早实现于 GE 的 autofuse post_process（`adaptation` 相关 pass）。Inductor 路径下发的图不经过 GE 那份 pass，因此循环内的广播开销无法被消除。本 pass 将该能力移植到 Autofuse 的 optimize 阶段，使 Inductor 过来的图同样能被覆盖。

被提的图形态为：`Data → Load/Gather → Broadcast(外轴连续展开) → 计算 → Store → Output`。在多核/UB 场景下，Broadcast 紧跟 Load 意味着每次循环迭代都要重复执行广播；外提到 Store 前可让循环体只处理紧凑形态，广播在输出前一次性完成。

### 产品环境介绍

本 pass 属于 Autofuse optimize 组件，运行在 AscIR 图优化阶段，无新增 CANN Toolkit、AscendC、runtime 或 Python 接口。构建走 `autofuse/optimize/CMakeLists.txt` 的 `GLOB_RECURSE` 自动收录新 `.cpp`，无需显式登记。

## 软件功能

1. 识别「Load/Gather 之后紧跟 Broadcast（允许中间穿插 Cast）」的可提图；
2. 收集广播轴集合，仅对「外轴连续、各 Load 输入 repeat 一致」的广播做外提；
3. 删除循环内 Broadcast 并塌缩相关轴 repeat/stride；
4. 在 Store 前按广播轴链式重插 Broadcast，重排拓扑序；
5. 不满足任一条件时 fail-closed 返回 SUCCESS 不动作。

## 设计约束

- 不改动 codegen/tiling 的算法；重插的 Broadcast 节点依赖既有 Broadcast codegen 展开；
- 保特图改写的数据边等价与确定性（编码红线 Graph-autofusion 3、5）；
- 不新增外部接口、不新增默认开启的高频日志（编码红线 6）；
- 与 GE 版 pass 保持 fail-closed 一致，但实现层按 AF 的 AscGraph/ScheduleUtils 适配。

## 假设和依赖关系

- 依赖 `broadcast_backward_pass` 中已下沉的 view helper（`GetPeerOutNodeSafe`/`GetOutputTensorAttr` 等）语义一致；
- 假设 load 后的 Broadcast 链为「逐轴展开」形态（每个 Broadcast 只扩一轴），这是 GE 版同样依赖的前提；
- 假设 Inductor 下发的图满足 `Load→Broadcast→…→Store` 形态，该假设由 E2E ST 验证（见测试设计）。

# 需求分析与设计

## 整体介绍

pass 单次运行对整图做一次只读扫描 + 若干次局部改写。控制流为：先全图探活判断是否可提（fail-closed），确认后再删节点、改属性、重插节点。数据流上只移动 Broadcast 位置，不改变算子集合与依赖关系。

## 功能需求

### 功能需求 1：外轴连续广播外提

1. 介绍

   将 load 后连续外轴上的 Broadcast 链整体移动到 Store 前。

2. 输入

   AscIR 融合子图，含 `Load`/`Gather` 与若干 `Broadcast`，广播链可穿插单输入 `Cast`。

3. 处理

   - 遍历所有 Broadcast，沿 peer 边回退到 Load/Gather，确认「Broadcast 在计算前」；
   - 收集广播轴 id，映射到图级 axis 下标；要求 `*axis_index.rbegin() + 1 == axis_index.size()`（外轴连续）；
   - 校验各 Load 在广播轴上的输入 repeat 一致；
   - 校验非 Data/Scalar/Output/Broadcast/Load/Cast/Gather 节点的输出 repeat 与图级 repeats 的差异（搬运类特殊轴）不落在广播轴内；
   - 校验 Store 的 dtype 能被 Broadcast 支持；
   - 删 Broadcast 并塌缩非 Store/Data/Scalar/Output 节点在广播轴上的 repeat=1、stride=0；
   - 在 Store 前按广播轴链式重插 Broadcast，重排拓扑序。

4. 输出

   重写后的图：循环内 Broadcast 消失，Store 前新增 Broadcast 链，拓扑序已刷新。

### 功能需求 2：fail-closed 跳过

1. 介绍

   任一不满足条件时 pass 保持图不变并返回 SUCCESS。

2. 输入

   不满足上述前置条件的任意图。

3. 处理

   依次检查 reduce 存在、Broadcast 位置、UB 标量输入、外轴连续、repeat 一致、搬运轴位置、dtype 支持。命中即返回 SUCCESS（不动作），并记录 `GELOGI` 原因。

4. 输出

   原图不变。

## 非功能需求

### 可维护性

view helper 集中到 `broadcast_view_utils.h`，`cyclic_external_lift_pass` 与 `broadcast_backward_pass` 复用，避免重复定义。

### 可测试性

新增 UT 覆盖正向与 5 个 skip 分支；backend E2E ST 覆盖生成 kernel 执行。测试框架沿用 `autofuse/tests/ut/optimize` 与 `autofuse/tests/st/backend_e2e`。

### 可移植性

无芯片/平台/框架特判，纯 ascir 图操作；V1/V2 两条平台管线均注册。

### 可靠性

pass 整体 fail-closed。注意：部分内部不变量用 `GE_ASSERT_*`，若前面判据未兜住真实模型的边缘形态，会中断编译而非跳过（见「错误处理」）。

### 特性交叉影响

按 `cross_feature_check.md` 逐项结论：

| 维度 | 结论 | 说明 |
|------|------|------|
| SuperKernel Py/C++ | 不适用 | 纯 Autofuse 图 pass |
| Autofuse 图优化 | 适用 | 删/插 Broadcast、改 repeat/stride、重排 topo |
| Autofuse Codegen/Backend | 适用 | Store 前重插 Broadcast 链，codegen 需正确展开 |
| AscendC/Runtime | 不适用 | 无 runtime/aclrt/AscendC 调用 |
| Python/C++ 绑定 | 不适用 | 无 pyautofuse/CPython 影响 |
| 构建与打包 | 不适用 | GLOB 自动收录新文件 |
| 测试与覆盖率 | 适用 | 新增 UT/E2E ST，覆盖率门槛 80% |
| 性能与日志 | 适用 | 4 次全图遍历编译期开销；GELOGI 仅 fail-closed 分支 |
| 兼容性 | 适用 | 图改写对未覆盖形态 fail-closed，见下 |

## 性能

### 编译时长

单次运行含若干全图遍历（GetBroadcastAxis / GetViewOpSpecialIndex / IsDtypeNotSupport / CheckBroadcastAxisInputRepeat / DelBroadcastInfo / InsertBroadcastNode），均为 O(节点数)。对 Inductor 热点模型，可提图才会走到重插，fail-closed 分支在早期遍历即返回。

### 执行性能

正向收益：消除循环内广播指令，循环体处理紧凑形态。负向代价：Store 前新增一次 Broadcast，只在输出前执行。

### 内存和产物大小

无新增常驻结构，`BroadcastTensorInfo` 为栈上临时结构。

## 接口设计

### 新增/修改接口描述

- `class CyclicExternalLiftPass : public BaseGraphPass`，实现 `Status RunPass(AscGraph &graph)`；
- `broadcast_view_utils.h` 新增 inline 工具：`GetOutputTensorAttrAt`/`GetTensorInfoAtOutput`/`IsUbScalar`/`GetAllBroadcastAxes`/`DeleteNodeWithRelink`/`InsertBroadcastBeforeNode` 等。

### 接口检查项

| 检查项 | 子检查项 | 是否涉及 | 说明 |
|--------|----------|----------|------|
| 接口说明 | 是否需要接口评审 | 否 | 内部 pass，无对外接口 |
| 接口说明 | 是否需要补充文档 | 是 | 本文档 |
| 接口兼容 | 行为是否兼容 | 是 | 仅新增 pass，不改既有行为 |
| 接口兼容 | ABI/API 是否兼容 | 是 | view helper 抽取不改签名 |
| 接口约束 | 约束不满足时是否清晰报错 | 部分 | fail-closed 分支 GELOGI；不变量用 GE_ASSERT |
| 接口测试 | 是否需要独立接口用例 | 否 | 由 UT 覆盖 |

# 软件设计

## 关键数据结构

`BroadcastTensorInfo`（axis/repeats/strides/dtype/sched_axis/broadcast_info），由 `broadcast_backward_pass.cpp` 的 `TensorInfo` 改名下沉，栈上临时使用，无生命周期管理负担。

## 关键技术/算法

- 广播轴收集：`GetAllBroadcastAxes` 按 axis-id 查找对齐，判断「输出 repeat≠1 且（输入缺轴 或 输入该轴 repeat=1&stride=0）」；
- 重插广播：`InsertBroadcastBeforeNode` 从 Store 向 peer 逐轴链式插入，逐个轴消费 repeat（置 1）/stride（置 0）并 `RecalculateStridesFromRepeats`；
- 拓扑重排：重插后调用 `TopologicalSorting` 重建节点序。

## 流程设计

1. 全图是否存在 reduce → 有则跳过；
2. GetBroadcastAxis：收集广播轴，不满足则跳过；
3. GetBroadcastAxisIndexAndRepeats：轴 id → index；外轴连续校验；
4. CheckBroadcastAxisInputRepeat：输入 repeat 一致性校验；
5. GetViewOpSpecialIndex：搬运类轴位置校验；
6. IsDtypeNotSupport：dtype 校验；
7. DelBroadcastInfo：删 Broadcast + 塌缩 repeat/stride；
8. InsertBroadcastNode：Store 前重插；
9. TopologicalSorting。

异常流程：上述任一判据失败提前返回。后悔流程：pass 无副作用累积（改动集中在 7-8 步，且前置判据已穷尽不安全形态）。

## 对子模块的修改

| 模块/文件 | 修改 |
|-----------|------|
| `optimize/graph_pass/cyclic_external_lift_pass.{h,cpp}` | 新增 pass |
| `optimize/graph_pass/broadcast_view_utils.h` | 新增公共工具 |
| `optimize/graph_pass/broadcast_backward_pass.cpp` | helper 下沉，`TensorInfo→BroadcastTensorInfo` |
| `optimize/platform/v1/pass_runner_v1.h`、`v35/optimize/pass_runner_v2.h` | 注册 pass |
| `tests/ut/optimize/test_cyclic_external_lift_pass.cpp` | 新增 UT |
| `tests/st/backend_e2e/cyclic_external_lift_test/` | 新增 E2E ST |

## 错误处理

### 系统错误

无外部资源申请，无内存/文件/runtime 失败路径。

### 接口错误

不满足可提条件时通过 `GELOGI` 记录原因并返回 SUCCESS（fail-closed）。内部不变量失败走 `GE_ASSERT_*`（会中断编译），需要持续确认前面判据已覆盖所有真实图形态，否则可能把「未支持图」误判为「编译失败」。

# 安全检查

对照 `codeing_redline.md`：

- 图改写等价（Autofuse 3）：删 Broadcast 前先 `DeleteNodeWithRelink` 旁路重连，重插用 `ReplaceNodeDataAnchors + AddEdge` 保持数据边等价；
- 图改写确定性（Autofuse 5）：节点遍历用 `GetAllNodes` 顺序迭代 + vector 收集，未依赖 unordered_map 遍历序或指针地址序；
- pass 时序依赖（Autofuse 4）：注册于 `RedundantBroadcastEliminatePass` 之后、`BroadcastBackwardPass` 之前，设计上依赖「先做循环外提再做广播后移」：
  - 循环外提把广播移到 Store 前，随后 BroadcastBackwardPass 处理计算侧广播；顺序调整会改变广播形态。
- 日志（Autofuse 6）：GELOGI/GELOGD 仅在 fail-closed 分支，非高频默认路径；
- 无敏感信息、无外部输入做索引/长度、无 rt*/aclrt* 调用、无新增对外接口。

# 兼容性检查

- 不新增/修改对外接口、脚本参数、配置项、安装路径、动态库符号；
- 对既有图：原 GE 已提过的图到 AF 时已无「Load 后 Broadcast」，pass no-op；未提过的图按规定 fail-closed；
- `broadcast_backward_pass.cpp` 仅做「抽取 + 改名」纯重构，不改行为。

# 测试设计

## 测试边界

UT 针对 `CyclicExternalLiftPass::RunPass`，打桩最小：用共享图构建器手工构造 5 轴 `Data→Load→Broadcast×N→Add→Store` 图；backend E2E ST 走 `build_backend` 编译并校验生成 kernel。

## 测试用例设计

| 测试类别 | 关键测试项 | 测试方法 | 用例类型 |
|----------|------------|----------|----------|
| 功能 | 外轴连续广播外提到 Store 前 | 断言广播链删除、Store 前 3 个 Broadcast 的 axis/repeats/strides/dtype | UT |
| 功能 | V1 管线生效 | 断言 brc_a/brc_c 被删 | UT |
| 异常 | reduce 存在跳过 | 断言原广播保留 | UT |
| 异常 | Broadcast 不在 Load 后跳过 | 断言 mid_brc 保留 | UT |
| 异常 | UB 标量输入跳过 | 断言原广播保留 | UT |
| 异常 | 广播轴非外轴连续跳过 | 断言 brc_b/brc_d 保留 | UT |
| 异常 | 搬运轴落广播轴跳过 | 断言 brc_a/brc_b 保留 | UT |
| 特性交叉 | kernel 生成正确 | cyclic_external_lift_test_e2e | E2E ST |

未覆盖分支（`CheckBroadcastAxisInputRepeat` repeat 不一致、`IsDtypeNotSupport` dtype 不支持、搬运轴在广播轴外可提）暂未覆盖，若 CI 覆盖率低于 80% 需补。

## 测试命令

```bash
sh build.sh -u --module=autofuse_framework -j 8   # optimize_ut
sh build.sh -s --module=autofuse_e2e -j 8          # backend E2E ST
cmake --build build --target optimize_ut -j 8
```

# 验收标准

- [ ] 编译通过：`optimize_ut` 与 `cyclic_external_lift_test_e2e` 无编译错误；
- [ ] `optimize_ut` 全部通过（含新增 7 用例）；
- [ ] 增量行覆盖率 ≥ 80%（分类规则下的 `autofuse/optimize/graph_pass/**`）；
- [ ] backend E2E ST 通过，生成 kernel 与 golden 一致；
- [ ] 无精度回归：未命中可提条件的图保持原样。
