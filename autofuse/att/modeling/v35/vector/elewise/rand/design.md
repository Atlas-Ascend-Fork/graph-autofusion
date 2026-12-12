# `Rand`/`Randn` V2 性能模型

## 适用范围

- 面向 v35 形态（V2）`ASCIR` `Rand` / `Randn` 节点，codegen 经
  `RandSeedOffsetApiCall` 生成 `RandSeedOffset`（含 `RandSeedOffsetDense`）与
  `RandnSeedOffset`（含 `RandnSeedOffsetDense`）。
- 模型只按输出元素数与输出 dtype 估算向量指令开销，不区分 seed/offset 来源
  （编译期标量、UB 标量、张量 seed；稠密/非稠密 offset）以及 dense/官方 Philox 分支与
  逐元素 SIMT 回退。这些分支在设备端选择不同实现，但当前 ATT 模型只计向量指令序列，
  尚未按分支拆系数。
- 输出 Pipe 为 `AIV_VEC`；不建模 Reg 与 UB 间搬运，也不含外部 GE `StatelessRandom` kernel。
- 只支持单输出；`RandApi` / `RandnApi` 忽略 `input_shapes` 与 `node`，空输出或空 dims 返回
  `af::FAILED`。

## 源码依据

- 性能实现：`autofuse/v35/att/api_perf_register/ascir_rand_api_perf_v2.cpp`
  `ascir_rand_v2::RandApi` / `RandnApi` / `PhiloxApi` / `AddRandnNormalCost`。
- 注册入口：`autofuse/v35/att/api_perf_register/ascir_api_perf_v2.cpp`
  `rand_api_perf_v2`（`kRand` -> `RandV2`）、`randn_api_perf_v2`（`kRandn` -> `RandnV2`）。
- 指令参数：`autofuse/v35/att/api_perf_register/perf_param_v2.cpp` `kVfInstructPerfTable`；
  VF 公共头开销 `PerfParamTableV2::GetVectorFunctionHeadCost()` 为 20。
- 公共累加实现：`autofuse/att/gen_model_info/api_perf_register/utils/vf_perf_utils.cpp`
  `AddVfInstructPerf`（latency 取 max，throughput 累加）与 `GetVFHeadCost`。
- codegen 调用：`autofuse/v35/codegen/reg_api_call/rand_seed_offset_api_call.cpp`。
- 设备实现：`autofuse/v35/ascendc/api_regbase/random.h`
  （`RandSeedOffsetDense` / `RandnSeedOffsetDense` / `RandDenseNormalCompute`），
  Philox 公共实现见 `random_utils.h`。
- 设计说明：`docs/zh/autofuse/design/features/reduce.md` “`Rand`/`Randn` 算子说明”章节。

## 参数来源与链路

`PhiloxApi` 只使用 `output_shapes[0]`：

| 量 | 来源 | 说明 |
| --- | --- | --- |
| `element_count` | `Π output_shapes[0].dims` | 输出元素总数 |
| `outputs_per_counter` | Rand 4 / `Randn` 2 | 1 个 Philox counter 产出 4 个 uniform 或 2 个正态值 |
| `counter_count` | `Ceil(element_count / outputs_per_counter)` | |
| `kRandVectorLanes` | `vector_len_size / sizeof(uint32_t)` | V2 为 256/4 = 64 |
| `vector_groups` | `Ceil(counter_count / kRandVectorLanes)` | 模型里所有指令的重复次数 |
| `output dtype` | `output_shapes[0].data_type` | 只影响 `kStore` 项 |

链路：`ASCIR` `Rand`/`Randn` 节点经 `FillSpecificParams` 形成 `NodeInfo` ->
`RandApi` / `RandnApi` -> `PhiloxApi` -> 写 `perf_res.pipe_res[PipeType::AIV_VEC]`。

## 指令序列

每个向量组执行（`g = vector_groups`）：

- Philox 主体：`kPlaceholder(uint32)` × 20、`kXor(uint32)` × 40、`kAdds(uint32)` × 20、
  `kAnd(uint32)` × 1、`kOr(uint32)` × 1、`kAdds(float32)` × 1、`kInterleave(uint32)` × 1、
  `kPlaceholder(int32)` × 1、`kStore(output dtype)` × 1。
- `Randn` 额外做 Box-Muller 变换，每组 2 个 uniform/angle 对，每对包含
  `kAnd` / `kOr`（uint32）各 1、`kAdds(float32)` 2、`kMaxs` / `kLn` / `kMuls` / `kSqrt` /
  `kMul` 各 1、`kMul` 1（近似 Sin/Cos）、`kGather2` 1（近似 Scatter）。

## MicroAPI 计数

| 指令 | latency | throughput | 备注 |
| --- | --- | --- | --- |
| kPlaceholder (uint32/int32) | 0 | 0 | Philox 乘法占位项 |
| kXor (uint32) | 3 | 1 | ×40 |
| kAdds (uint32) | 4 | 2 | ×20 |
| kAnd (uint32) | 3 | 1 | |
| kOr (uint32) | — | — | 表中无 `kUInt32` 项，当前不计入，见“已知缺口” |
| kAdds (float32) | 4 | 2 | |
| kInterleave (uint32) | 8 | 1 | |
| kStore (uint32/int32/float32) | 0 | 1 | |
| kStore (fp16/bf16/uint16/int16) | 0 | 5 | |
| `kMaxs` (fp32) | 3 | 1 | 仅 `Randn` |
| kLn (fp32) | 15 | 4 | 仅 `Randn` |
| kMuls (fp32) | 5 | 1 | 仅 `Randn` |
| kSqrt (fp32) | 14 | 4 | 仅 `Randn` |
| kMul (fp32) | 5 | 1 | 仅 `Randn`，Sin/Cos 近似 |
| kGather2 (fp32) | 0 | 1 | 仅 `Randn`，Scatter 近似 |

## 公式

`rt` 为单指令重复次数，latency 取各指令最大值，throughput 按次数累加：

```cpp
element_count   = Π output_dims;
counter_count   = Ceil(element_count / outputs_per_counter);   // 4 for Rand, 2 for Randn
vector_groups   = Ceil(counter_count / 64);                    // V2: 256B / sizeof(uint32_t)
latency         = max(instruct latency);
throughput      = Σ instruct throughput * repeat;
cost            = GetVFHeadCost() + latency + throughput;      // head = 20
```

按上表化简（fp32/uint32/int32 输出）：

- Rand：`cost = 20 + 8 + 85 * vector_groups`
- `Randn`：`cost = 20 + 15 + 123 * vector_groups`

fp16/bf16/uint16/int16 输出只把每组 `kStore` 的吞吐从 1 变为 5：

- Rand：`cost = 20 + 8 + 89 * vector_groups`
- `Randn`：`cost = 20 + 15 + 127 * vector_groups`

样例：

| 用例 | 元素数 | vector_groups | 预测 |
| --- | --- | --- | --- |
| Rand, fp32 | 129 | 1 | 113 |
| `Randn`, fp32 | 129 | 2 | 281 |
| Rand, fp32 | 1024 | 4 | 368 |
| `Randn`, fp32 | 1024 | 8 | 1019 |
| Rand, fp16 | 129 | 1 | 117 |
| `Randn`, fp16 | 129 | 2 | 289 |

## 验证

- UT：`autofuse/tests/v35/ut/att/gen_model_info/api_perf_register/test_ascir_perf_v2.cpp`
  `UTestAscirPerfV2.RandAndRandnModelVectorPhiloxCost` 断言 129 个 fp32 元素
  `Rand=113`、`Randn=281`；`UTestAscirPerfV2.RandAndRandnPerfRejectsEmptyOutputShapes`
  覆盖空输出。
- ST：`autofuse/tests/v35/st/att/gen_model_info/test_ascir_perf_v2.cpp`
  `StRandAndRandnVectorPhiloxCost`、`StRandAndRandnRejectEmptyOutputShapes`。
- 用例与工具：模型归档 [cases.csv](cases.csv) 与工具目录
  `autofuse/tools/modeling/v35/vector/rand/` 保存同一份用例清单，离线校验入口为
  `run_models.py --mode check`。
- 当前没有上板样本，`results/` 未建立；误差结论待目标设备采集后补充。

## 已知缺口

- `kVfInstructPerfTable` 的 `kOr` 只登记 `kUInt8`、`kUInt64`、`kInt16`、`kInt32`、
  `kFloat16`、`kFloat32`，没有 `kUInt32`，因此 `Vector` 组里的 `kOr(uint32)` 实际未计入
  latency/throughput。本模型按现状归档，未擅自补参数。
- Sin/Cos 用 `kMul`、Scatter 用 `kGather2` 近似，没有独立标定项。
- 模型未区分 dense / SIMT / 张量 seed 分支，随机流实现差异只体现在设备端。
- 未包含外部 `StatelessRandom` kernel 与数据搬运开销。

## 测试设计与验收

| 类别 | 验证项 | 入口 |
| --- | --- | --- |
| 功能 | 129 个 fp32 元素 `Rand=113`、`Randn=281` | `att_ut --gtest_filter='UTestAscirPerfV2.RandAndRandn*'`，`att_st --gtest_filter='STestAscirPerfV2.StRandAndRandn*'` |
| 异常 | 空输出、空 dims 返回 `af::FAILED` | 同上两个 `*RejectEmptyOutputShapes` 用例 |
| 公式 | 归档用例逐行重算 | `python3 autofuse/tools/modeling/v35/vector/rand/run_models.py --mode check` |
| 性能 | 目标设备实测与误差分析 | 待补充采集工程与 `results/<run_id>/` |

验收标准：UT/ST 两个锚点通过，公式校验全部 `PASS`；上板误差结论在采集后补充。

## 设计文档检查结果

- [x] 跨特性交叉影响：只新增归档文档与离线校验工具，不改 Autofuse 图优化、codegen、运行时接口；
  SuperKernel、打包交付和 Python/C++ 绑定均不受影响。
- [x] 编码红线：未改生产代码，无敏感信息、外部输入索引、整数溢出或资源生命周期变化。
- [x] 测试设计：以既有 UT/ST 断言为公式锚点，新增离线用例校验工具，不改 C++ 测试。
- [x] 性能评估：不进入编译或运行热路径；工具只在本地手工执行。
