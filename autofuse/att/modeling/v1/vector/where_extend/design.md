# V1 WhereExtend（Broadcast/Where）模型设计归档

本文件归档 V1 `WhereExtendPerf` 尾块 VEC 修正的范围、公式、实验口径和验证方式。用例描述符见 [cases.csv](cases.csv)，后续建模文档格式见 [建模归档规范](../../../README.md)。

## 适用范围

面向 Ascend910B3/DAV_2201 的 legacy/V1 `WhereExtendPerf`，覆盖 Broadcast/Where 融合中的常量/符号尾轴、64 对齐和非对齐场景。

不包含 SuperKernel、图融合 pass、device Where、Load 的 34B/512B UB-stride 问题、RemovePad 系数、v35/DAV_3510 模型或公开 API/ABI 变更。原始 profiling、构建产物和业务回归数据不入库。

## 采集口径与方法学

1. 同一 Host 源码和默认求解快照上复算固定 `case0/case3`，比较 MTE2/MTE3/VEC 与 objective。
2. 关闭 PGO，使用独立缓存和进程；info 日志用于性能，debug 日志仅用于 Host 诊断。
3. 业务口径为 Baize 原生迭代时间，`AF/no-AF <= 1.1`；至少两轮有效采样。
4. 核对实际加载库、FINAL、launch、kernel_meta 和 profiling，确保目标 case 与实际执行一致。
5. 流程：失败 UT → Host 固定对 → 隔离构建 → 默认设备验证 → 非目标控制与归档。

## 数据来源与实验设计

| 阶段 | 变量 / 固定量 | 入口与证据 | 用途 |
| --- | --- | --- | --- |
| 尾块 UT | `[11,17]`；既有 64 对齐控制 | `TestWhereExtendTailNotZero`；旧模型失败、修复后通过 | 非零尾块必须计费 |
| Host 固定对 | `0009 case0=(38,3,19)`、`case3=(32,3,23)`；`0010 case0=(38,4,14)`、`case3=(38,3,19)` | 默认 `TilingSummary` 的 MTE2/MTE3/VEC/objective | 验证默认排序 |
| 默认设备 | 0009/0010，两轮，PGO 关闭 | FINAL/launch、精度、迭代时间、kernel 中位数 | 验证默认 AF 收益 |
| 非目标控制 | 0037/0038/0025 | FINAL/device 源码、精度、kernel 中位数 | 识别新增稳定回归 |
| 异常与维测 | 空 repeats、输入不足、空输出、非法 dtype、null-node | 新增及既有 `att_ut` | 保持 WARNING 与原失败边界 |

## 原始标定公式与复现等级

```text
element_extent = Ceiling(last_axis / one_rpt_size)
one_rpt_size   = kRptSizeFloat = 64
```

复现等级：**【复算】**可由 UT/Host/设备日志复核；**【表内直取】**为既有常量；**【直给】**为既有实现约束。本次不新增拟合系数。

| 项 | 公式 / 常数 | 复现等级与来源 |
| --- | --- | --- |
| 原尾轴次数 | `Floor(last_axis / 64)`，非零且不足 64 时得到 0 | 【复算】旧模型尾块 UT 失败 |
| 修复后尾轴次数 | `Ceiling(last_axis / 64)` | 【复算】尾块 UT、Host 和默认 FINAL |
| 向量元素单位 | `one_rpt_size = 64` | 【表内直取】`kRptSizeFloat` |
| 首尾块成本组装 | 原 `repeat_throw_for_extent`、tail sign 和 pipe 组装不变 | 【直给】既有实现 |
| 一维路径 | `WhereBasePerf` 不变 | 【直给】不属于 WhereExtend 分支 |

## 线上实现参数与口径对照

本次不新增参数表，仅修正既有公式。

| 条目 | 修复前 | 修复后 |
| --- | --- | --- |
| 非零尾块 | 小于 64 时 VEC 可能为 0 | 至少计一次尾块 |
| 64 对齐 / 一维 | 原公式 | 结果不变 |
| 符号尾轴 | 符号 `Floor` | 符号 `Ceiling`，不预写常量结果 |
| 0009 固定对 | 原模型低估 padded case0 | `case0=57658.16136`、`case3=32399.026056`，默认 `case3@38` |
| 0010 固定对 | 原模型低估 padded case0 | `case0=54350.50626`、`case3=30163.21954`，默认 `case3@32` |

## 分支与实现路径

- 非 64 整数倍的非零尾轴产生一个额外尾块；常量和符号表达式使用同一公式。
- 禁止按用例名、固定 shape、芯片型号或固定核数特判，也不调整其他 pipe 抵消本项漏算。
- Load 的 34B、UB 非连续搬运及 512B 有效量仍需独立微基准，不在本次标记完成。
- 实现：[ascir_api_perf_v1.cpp](../../../../gen_model_info/api_perf_register/v1/ascir_api_perf_v1.cpp)。
- 测试：[test_ascendc_api_perf.cpp](../../../../../tests/ut/att/testcase/gen_model_info/api_perf_register/test_ascendc_api_perf.cpp)。
- 调整脚本：[run_models.py](../../../../../tools/modeling/v1/vector/where_extend/run_models.py)，支持 `check/measure/fit`。
- 索引：[V1 README](../../README.md)、[建模归档规范](../../../README.md)。

## 离线复现与验证

```bash
cmake --build build --target aihac_codegen -j 8
python3 autofuse/tools/modeling/v1/vector/where_extend/run_models.py --mode check
python3 autofuse/tools/modeling/v1/vector/where_extend/run_models.py --mode measure \
  --device-lock /tmp/where_extend.lock --output <new-measure-dir>
python3 autofuse/tools/modeling/v1/vector/where_extend/run_models.py --mode fit \
  --samples-dir <measure-dir> --output <new-fit-dir>
```

`measure` 需在已加载 CANN 运行库的环境中执行；`measure/fit` 的 `--output` 必须是新目录。`fit` 只消费归档 UT 结果，不新增拟合系数。

| 测试类别 | 覆盖内容 | 结果 |
| --- | --- | --- |
| 尾块功能 | 17 元素尾轴非零、64 对齐不变 | 新增 UT 通过，完整 `att_ut` 通过 |
| 默认性能 | PGO 关闭两轮 | 0009 `0.971/0.877x`；0010 `0.873/0.837x`，精度通过 |
| 异常与维测 | WARNING 回退、Where/Select 原契约、null-node | 15 个定向用例通过 |
| 非目标控制 | 0037/0038/0025 | 无新增稳定退化；历史失败不宣称修复 |
| 后续扩展 | Load 34B/512B 独立采样 | 未覆盖，保留后续任务 |

## 设计约束与接口

| 检查项 | 结论 |
| --- | --- |
| 功能与性能 | 只修正尾块估值；不新增 device 指令、Host 高频循环、常驻内存或运行包内容 |
| API/ABI 与兼容性 | 函数签名、数据结构、注册键、配置、安装布局和 Python/C++ 绑定不变 |
| 跨特性影响 | SuperKernel、图优化和 runtime 不适用；Codegen Host 估值与默认 tiling 需验证 |
| 可维护性与可测试性 | 复用既有表达式系统、`att_ut` 和 Baize 入口，不新增平行模型或 runner |

## 错误处理与安全检查

- 不新增错误码或 ErrorManager 首报。
- 新增的 LogicalCommon 空输出判断和 Compare 分支估值失败打印 `GELOGW`，写入 `CreateExpr(0.0)` 并返回成功，避免空 shape 索引和无效表达式继续计算。
- Where 输入不足、空输出和 merge 失败沿用原有错误返回；Select 复用 WhereApi 的既有契约不变。
- Broadcast/LogicalCommon 错误日志不解引用 `node_ptr`，合法 null-node 成功路径保持兼容。
- 不新增敏感信息、数组越界、整数溢出、除零、资源释放、图改写或 runtime 生命周期风险。

## 验收标准

- 尾块 UT 在旧模型失败、修复后通过，完整 `att_ut` 通过。
- Host 固定对排序正确，FINAL/launch/profile 与实际执行身份一致。
- 0009/0010 关闭 PGO 两轮精度通过且 `AF/no-AF <= 1.1`。
- WARNING 回退、Where/Select 原契约和非目标控制均有验证；未覆盖项明确保留。
