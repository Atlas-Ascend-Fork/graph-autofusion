# v35 FP32 Softmax 全载性能模型

`SoftmaxV2` 在 FP32 输入、输出均为二维且归约宽度是完整向量整数倍时，使用按行数和向量数计算的 VEC 估值。归约宽度需为 1024–4096 的静态值。其余输入沿用已有估值。实现及适用条件见 `autofuse/v35/att/api_perf_register/ascir_api_perf_v2.cpp` 中的 `SoftmaxApi`。

按真实 `SoftmaxARFullLoadExtend` 调用采样，模型使用 15 个训练点，32 个独立留出点的平均相对误差为 2.49%。目标 tile 单独留出，估值与实测的相对误差为 2.70%。

采集工程、拟合工具、样本、留出集和复现说明按项目的私仓归档原则保存在 AutoTilingModelSelfImproving 仓库的对应目录。产品仓中的定向 UT 覆盖估值、回退条件和调度配置表。
