# IndirectLoad 性能建模

这里归档 v35 IndirectLoad 的 SIMD、SIMT 和 SK 模型。分支设计、当前覆盖和 950 实测见 [建模与 autotune 设计](design.md)。采集、拟合和复测命令见 [IndirectLoad 建模工具](../../../../../tools/modeling/v35/common/indirect_load/README.md)。

当前支持范围见 [设计中的简表](design.md#功能需求-1标准多-pipe-与安全回退)。各清单包含训练、留出或域外对照，执行时使用 [Ascend 950 profile](ascend950.json)。

| 用例清单 | 用途 |
|---|---|
| `cases.csv` | 同输入对照两种 SIMD API、SIMT、SK 和默认解 |
| `cross_template_cases.csv`、`cross_template_core_holdout.csv` | FP16/int32 跨模板候选和默认解，覆盖均匀与热点索引、尾块和独立核数 |
| `phase2_simd_rank2_cases.csv` | rank-2 宽行 SIMD 的值与索引类型组合、负索引对照 |
| `sk_window_cases.csv` | FP32/int64 的 rank-2 和 rank-3 单窗口 SK，1、2 核对照 |
| `phase2_embedding_rank2_cases.csv`、`phase2_embedding_mte_batch_holdout.csv`、`embedding256_hot_holdout.csv` | 整行 MTE 的行宽、分批边界和热点索引回归 |
| `phase2_embedding_bag_cases.csv` | ESMM 的上游 EmbeddingBagReduce 专用路径 |
| `dual_offset_cases.csv` | 动态 shape 切片源的双偏移回退 |

早期探针和一次性清单可从清理前的提交 `33ae127dd` 查阅。历史实测仅用于追溯，不替代当前源码的回归验证。
