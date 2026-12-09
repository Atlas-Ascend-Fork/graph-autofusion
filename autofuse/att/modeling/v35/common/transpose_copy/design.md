# 转置与搬运实验索引

本目录是跨 API 的用例和复现索引，不定义独立的 NDDMA 模型。建模公式及适用域以各 API 文档为准；采集数据与拟合过程保存在独立实验目录。

<a id="transpose-copy-tools"></a>

| 场景 | 文档和用例 | 复现入口 |
| --- | --- | --- |
| FP32 三维 NDDMA 直接写回 | [模型、适用域与合成输入](../../mte2/nddma/multi_dimensional/fp32_transpose_direct_store.md)；`afe9`、`af67` | [NDDMA 批跑](../../../../../tools/modeling/v35/nddma/README.md#batch-models)，`padded`、`lanes` |
| 单轴 tile 搜索补试 | [默认搜索算法](../../../../../../docs/zh/autofuse/design/features/auto_tiling.md#axis-partition-probe)，`bed7` | [端到端复现](../../../../../tools/modeling/v35/dma/reproduce_transpose_copy.py) |

六个端到端算子链共享 `reproduce_transpose_copy.py`；[完整运行命令和环境要求](../../../../../tools/modeling/v35/dma/README.md#transpose-copy-reproduction)。
[模型映射](model_recipes.json)将各模型对应的代码符号、文档、用例与协议交给 `run_model.py`。
