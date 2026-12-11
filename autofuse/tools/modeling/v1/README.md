# V1 ATT 建模工具

已归档 [WhereExtend 尾块调整脚本](vector/where_extend/run_models.py)，复用通用 `run_api_models.py` 批跑入口，支持 `check/measure/fit`。该脚本校验公式与 UT 覆盖、执行归档 UT 并生成精简样本，再复算无需新增系数的结论；`known` Host/RDV 用例保持 `not_measured`，不以 UT 冒充实测。

[v35 工具](../v35/README.md) 使用 v35 API 和标定公式，不可据此推断支持其他 V1 模型。
