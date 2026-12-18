# ATT 性能模型归档

按模型家族归档设计、描述符和精简验证证据：[V1](v1/README.md) 包含 A3 Load、Store 和 WhereExtend 尾块归档；[v35](v35/README.md) 包含 A5 Store 归档、已有标定模型及[增补设计](v35/design.md)。`V2` 是 v35 注册键，不是第三个平台家族。

```text
modeling/
├── README.md / README_en.md
├── v1/
│   ├── README.md / README_en.md
│   ├── mte2/load/           # A3 采集证据与原归档参数快照
│   ├── mte3/store/          # A3 采集证据与 v35 历史参数快照
│   └── vector/where_extend/ # A3 WhereExtend 尾块修正
└── v35/
    ├── design.md / design_en.md
    ├── common/{op_head_cost,indirect_load}/
    ├── mte2/{load,nddma}/
    ├── mte3/store/          # A5
    ├── vector/
    └── simt/gather/
```

Load 采集资料按 A3 → [v1/mte2/load](v1/mte2/load/README.md)、A5 → [v35/mte2/load](v35/mte2/load/README.md) 归档。原始采集仓中的 A3/A5 路径保留作为证据索引。

[IndirectLoad](v35/common/indirect_load/README.md) 归档 SIMD、SIMT 和 SK 建模设计、用例与验证状态。

每个模型包含 `design.md`、`cases.csv` 可执行描述符，以及 `results/<run_id>/` 下的版本/命令索引、samples 和报告。既有没有 run ID 的摘要保留在 `results/` 根，不再重复 `results/v35` 平台层。`direct-store-v1` 等 run ID 表示实验修订，不代表平台 V1；占位分类不代表已支持相应模型。

保留计量单位、样本 ID、训练/留出角色、参数及历史有效性标记，明确模型与 API 版本。原始 profiling、二进制和业务 tiling 回归数据通过固定版本证据索引关联，不复制入库。manifest 的 `case_inventory`、`reproduction` 相对自身目录解析；外部 source root 保持原声明语义。采集与拟合代码见[建模工具](../../tools/modeling/README.md)。

## 后续建模设计格式

后续模型归档以 [v35/mte2/load/design-baseline.md](v35/mte2/load/design-baseline.md) 为格式参考，V1 示例见 [v1/vector/where_extend/design.md](v1/vector/where_extend/design.md)。`design.md` 应保持简洁、表格化，按以下顺序组织：

1. **适用范围**：模型/API 版本、平台、覆盖与不覆盖项。
2. **采集口径与方法学**：采样、warmup、固定量、业务门禁和身份核验。
3. **数据来源与实验设计**：按阶段列出变量、入口、证据和用途。
4. **原始标定公式与复现等级**：给出公式骨架，使用【复算】/【表内直取】/【直给】标记来源。
5. **线上实现参数与口径对照**：并列修复前后或原始标定与线上参数，不静默替换口径。
6. **分支与实现路径**：说明适用域、边界、源码和测试入口。
7. **离线复现与验证**：给出可执行命令、覆盖矩阵和未执行项。

行为、接口或错误处理变化还需简要补充设计约束、API/ABI 兼容性、安全检查和验收标准。相同内容只写一次；无新增拟合、资源或接口时直接注明“无”，不得为凑章节重复正文。每个模型同时维护 `cases.csv` 和版本化验证索引；原始 profiling、二进制及业务回归数据不直接入库。

**脚本闭环为硬性要求**：每次新增建模必须同时归档可执行调整脚本；后续公式、参数或分支调整必须先更新并复用该脚本，禁止只改设计文档或直接改线上公式。脚本至少支持 `check`、`measure`、`fit`：`check` 校验归档输入，`measure` 生成精简样本，`fit` 消费归档样本；无新增系数时明确记录 `fit_required=false`，不得伪造拟合。
