# SK 性能分析

本指南用于分析 SK 是否带来性能收益、收益来自哪些 SK，以及收益不达预期或出现性能劣化时如何定位原因并提出可验证的优化建议。

拿到实验数据后按以下顺序分析：

1. 明确比较配置和计时口径；有纯净运行数据时计算端到端收益，只有 profiling 数据时计算 profiling-on 口径下的耗时差；
2. 展开逐 SK 收益，找出负收益、低收益或收益不达预期的 SK；
3. 如果现场有 SK profiling，分析这些 SK 的子算子耗时变化；如果没有，说明现有结论和需要补采的数据；
4. 基于分析结果提出优化建议和单变量验证计划，例如融合断图、劣化子算子、ES、DCCI、多流并行变串行和 scope 调整。

所有结论以当前实验产物为准。文档不对网络中的具体算子、日期或 `sk_N` 编号作假设；锚点算子、关键算子链和融合对象都从当前实验的 `sk_fused_nodes.log`、`sk_graph_*` 和 trace 中读取。

术语约定：本文的“端到端收益”专指**关闭全部 profiling** 的 SK-off/on 耗时差；开启外层 profiling 得到的差值称为“profiling-on 口径下的耗时差”，开启 SK 内部 profiling 得到的差值仅用于子算子分析。

## 1. 计算 SK 收益

### 1.1 SK-off/SK-on 耗时与收益统计

默认先统计每个 step 从头到尾的总耗时：

- step 起点：当前 step 的第一个 device task 或实验约定的 step 开始边界；
- step 终点：当前 step 最后一个 device compute kernel 或实验约定的 step 结束边界；
- 每个 step 单独计算耗时，再统计均值、中位数和标准差；
- SK-off 和 SK-on 必须使用相同的起止边界和步数窗口。

如果首个通信算子波动较大，可以增加“稳定锚点”口径：

1. 用重复实验和逐 step 数据确认首个通信算子确实存在较大波动，排除个别 step、冷启动或 profiling 扰动；
2. 避开首个通信算子，选择后续同类通信算子或另一个稳定的核心算子作为起点，终点仍使用该 step 的结束边界；
3. 所有比较臂必须使用同一个锚点和同一个结束点；
4. 同时报告完整 step 口径和稳定锚点口径；若首个通信算子稳定，则保留完整 step 窗口，不主动跳过。

按照选定的窗口，对 SK-off 和 SK-on 计算差值：

```text
差值 = SK-off 窗口耗时 - SK-on 窗口耗时
```

每个结果都必须同时写出前后两臂耗时和差值，并注明计时窗口：

```text
SK-off 基线耗时：A ms
SK-on 候选耗时：B ms
差值：A - B = xxx ms
统计口径：step 起点 → 该步最后一个 device compute kernel；主流；外层 profiling 开，SK 内部 profiling 关
```

同时说明窗口是完整 step 还是稳定锚点、起点和终点所在流、步数范围及统计方法；若使用稳定锚点，还要注明锚点算子及避开首个高波动算子的原因。若只有外层 profiling 数据，结果标题应写成“profiling-on 口径下的耗时差”，不能写成“端到端收益”；严格评估真实性能时应补采关闭全部 profiling 的 SK-off/SK-on 实验。

### 1.2 逐 SK 收益

从 `sk_fused_nodes.log` 展开 SK-on 中每个 SK 的节点列表。对第 `i` 个 SK，按相同逻辑算子序列在 SK-off trace 中定位对应子算子段，不要按 `sk_N` 编号直接对齐：

```text
T_off_i = 对应 SK-off 子算子段中，首个算子 start 到末个算子 end
T_on_i  = SK-on 中第 i 个 SK 的耗时
Gain_i  = T_off_i - T_on_i
```

对齐时按以下信息匹配：

- 逻辑算子名和层序；
- 前后邻居；
- 输入形状和数据类型；
- stream 和节点顺序。

不要假设不同版本的 `sk_N` 编号天然一一对应。

所有已识别 SK 的逐个收益之和为：

```text
SK 收益之和 = Σ_i (T_off_i - T_on_i)
             = Σ_i T_off_i - Σ_i T_on_i
```

这个和只在 SK-on 中每个被融合的 SK 都找到对应的 SK-off 子算子段时才有意义。如果某个 SK 的节点在 SK-off 中无法一一对应、或被跨窗口裁剪，应单列为无法归属，不能硬算。

在关闭全部 profiling 的端到端数据上，逐 SK 汇总后可按下列关系对账：

```text
端到端收益 = Σ逐 SK 收益 + SK-off 段外时间 - SK-on 段外时间
```

如果逐 SK 耗时来自 profiling-on trace，则得到的是 profiling-on 口径下的逐 SK 耗时差及其对账结果，不能称为端到端收益。

### 1.3 筛选负收益或低收益 SK

完成逐 SK 收益后，先找出需要继续定位的 SK。至少关注以下几类：

- 负收益：`Gain_i < 0`，即 SK-on 比对应的 SK-off 子算子段更慢；
- 收益差：与当前实验中同类 SK 的典型收益、基线预期或重复漂移相比明显偏低；
- 收益接近 0：几乎没有体现 SK 融合收益；
- 汇总影响大：单个或少数 SK 的收益损失足以抵消其他 SK 收益，或明显影响整体端到端结果。

不要写死固定微秒阈值。判断应结合当前网络、同类 SK 的分布、重复实验波动和本轮优化目标。

对每个标记的 SK，从 `sk_fused_nodes.log` 和 `sk_task_queue.json` 按执行顺序展开子算子链，至少记录：

- SK 编号；
- 每个子算子的 Node ID、逻辑算子名和 `kernelType`；
- 该sk包含多少个子算子；
- 子算子 `cap`（如有）和执行顺序；
- SK-off 中对应的子算子段位置。

输出示例：

| SK | 收益 | 子算子个数 | 子算子链（按执行顺序） | 是否有 SK profiling |
|---|---:|---|---|---|

如果现场有与当前配置匹配的 SK profiling，使用这条子算子链作为第 2 节的优先分析对象，比较各子算子的自身跨度、进度增量 `E_i - E_{i-1}`、尾部和核级记录，判断是某个子算子劣化、核内/核间不均衡、等待/同步变长，还是重叠关系变化。

如果现场没有 SK profiling，不要仅凭 SK 总耗时变化断言某个子算子劣化。应引导用户提供或补采与当前模型、算子栈、SK 配置和运行步匹配的 SK profiling；同时保留关闭全部 profiling 的 SK-off/SK-on 实验用于端到端收益验证。补采前可以先交付逐 SK 收益表和标记 SK 的子算子链清单。


## 2. 分析子算子性能变化（有 SK profiling 时）

当 1.3 已筛出负收益或低收益 SK，并且现场提供与当前配置匹配的 SK profiling 时，按下面的步骤重点分析这些 SK；如果现场没有 SK profiling，先按 1.3 的补采指引收集数据。

### 2.1 子算子基本指标

对第 `i` 个子算子，聚合该算子的所有 task 和 AIC/AIV 核：

```text
S_i = min(所有核 start)
E_i = max(所有核 end)

自身跨度 span_i = E_i - S_i
相邻完成差 delta_i = E_i - E_{i-1}
```

其中 `E_i` 必须取所有参与核中最晚结束的核，不能用平均结束时间或首个结束时间。

### 2.2 ES 关闭和 ES 开启的统计

**ES 关闭：** 子算子基本顺序执行，按 2.1 的自身跨度作为主要耗时口径，同时报告前驱间隔 `S_i - E_{i-1}`，并与进度增量做一致性校验。

**ES 开启：** 子算子可能跨核、跨 task 重叠，自身跨度只用于描述该子算子的执行窗口、重叠、核间不均衡和拖尾；衡量对 SK 完成时间的有效推进时，使用 2.1 的进度增量。

对顺序子算子链，可以按带符号的进度增量对账：

```text
Σ_i delta_i + (SK end - E_last) = 核级 SK 跨度
```

如果进度增量之和与核级 SK 跨度对不上，再看尾部开销 `SK end - E_last` 和内外层 SK 跨度差，用来对账。

进度增量为负表示当前子算子完全落在前驱窗口内；对账时保留负值，正向推进量另看 `max(0, delta_i)`。

多流或存在并行分支时，先按依赖关系确认关键路径，不能直接把并行子算子的跨度相加。

## 3. 优化建议

优化建议应基于前两节的收益和子算子证据，并通过单变量实验验证。本章包括以下方向：

1. 融合断图分析：为什么断图、哪些算子没有融入 SK、断图算子是否需要升级或适配；
2. 性能劣化子算子优化：基于 SK profiling 找出劣化或收益差的子算子；
3. 未开启 ES 时，尝试开启 SK 的 ES 功能；
4. 检查 SK 相关的 DCCI 选项对性能和数据一致性的影响；
5. 检查是否存在多流并行变串行，若有则进一步分析串行化原因。

### 3.1 融合断图分析：为什么断图、哪些算子没有融入 SK

在收益分析或子算子分析发现某段耗时异常、SK 收益不达预期，或者需要进一步提升融合范围时，进入断图分析。

从 `sk_meta/<pid>/model_*/` 下查看：

| 文件 | 用途 |
|---|---|
| `sk_fusion_fail_reasons.log` | 未融合节点的主清单，包含 `nodeId`、`funcName`、`kernelType`、`cap`、`reason`、`reasonDetail` |
| `sk_graph_origin.json` | 融合前原始图 |
| `sk_graph_updated.json` | 融合后的图，用于与原始图做节点差异 |
| `sk_fused_nodes.log` | 每个 SK 内包含的节点及执行顺序，用于确认哪些算子真正进入 SK |
| `sk_node_detail.log` | 节点信息、作用域和融合过程细节 |
| `sk_task_queue.json` | SK 内 AIC/AIV 任务队列，用于核对实际任务组成 |
| `sk_scope_split.log` | scope 切分过程，用于排查断图和 scope 边界 |

对每个未融合节点至少记录：

```text
nodeId
funcName
kernelType
cap
streamId
前后相邻节点
reason
reasonDetail
```

仅从融合前后图差异发现的节点先列为候选。核对同一模型、同一流的 `sk_fused_nodes.log` 和更新图，排除已被 SK 吸收的节点。确认仍独立执行但没有失败记录时，标记“图差异发现，缺少直接失败原因”。

#### 3.1.1 区分未融合原因

| 原因类别 | 典型证据 | 处理方向 |
|---|---|---|
| `IN_UNFUSIBLE_SCOPE` | 日志明确写明不在用户标记的融合范围 | 优先检查 SK scope、切流和融合范围配置 |
| 当前版本不支持/缺少适配 | 算子不支持融合、能力缺失或版本不匹配 | 检查是否需要升级算子版本或完成 SK 适配 |
| 断图节点 | CMO、MEM_WAIT_VALUE、MEMCPY、AICPU metadata、EVENT WAIT 等 | 按下述断图类型做边界分类和单变量验证 |
| 未知 | 日志不完整或只有图差异 | 标记证据缺口，补充编译产物和日志 |

`IN_UNFUSIBLE_SCOPE` 不等于算子版本不支持 SK。给客户建议时必须区分“没有纳入 scope”和“需要升级/适配”。

#### 3.1.2 判断未融合算子来源

先看 `sk_fusion_fail_reasons.log` 中的 `funcName`，再到同一模型的 `bin_files/` 核对对应的 `.o`。下表是现场线索；线索不足时，再查算子的编译或生成产物，包括 `.o`、OPP JSON、`static_kernel_compile_outputs`、JIT `build/`、`kernel.asc`、manifest 和编译日志。

| 现场线索 | 如何判断 |
|---|---|
| 入口带 `_cbd_<32位十六进制ID>` | 日志和设备符号中的 ID 一致，可高置信度判断为 CBD。需要确认时核对 AOT `manifest.json` 中的入口映射。 |
| 入口为 `PyPTO_*_mix_aic` 或 `PyPTO_*_mix_aiv` | 与 `.ascend.meta.PyPTO_*` 一致，可高置信度判断为 PyPTO。需要确认时核对 JIT 的 `program.json` 和对应二进制。 |
| 入口以 `static_kernel_` 开头 | 查本次静态编译产物。若同一编译任务的日志明确记录 `start compile pypto Operator`，或生成了对应的 `*_pypto_aclnn.cpp`，可确认是 PyPTO Pro。 |
| 入口没有框架标识 | 查推理环境的 OPP 或自定义算子包。若配套 JSON 的 `sha256` 与设备文件一致，且 `cannbotdsl.entries` 对应实际入口，可确认是 CBD。PyPTO Pro JIT 则核对 `kernel.cpp` 的生成标记和 `call_kernel.cpp` 的入口。 |

**查找设备符号和配套 JSON**

将 `obj` 设为该节点实际加载的最终 `.o`，不要选 `_split*`、`_norm`、`_meta_info` 等中间对象；`root` 设为本次 `static_kernel_compile_outputs/ts*_outputs/` 或算子包目录（如 `$ASCEND_OPP_PATH/built-in/`）。

```bash
readelf -Ws -SW "$obj" | grep -Ei '_cbd_|PyPTO_'
digest=$(sha256sum "$obj" | cut -d ' ' -f 1)
rg -il -F "$digest" "$root" -g '*.json'
```

用最终 `.o` 的 SHA256 可以匹配到对应的静态或 OPP JSON；选 `_split*`、`_norm`、`_meta_info` 等中间对象时通常不会匹配。找到匹配 JSON 后，用 `kernelName` 核对运行时入口，用 `binFileName` 查同次编译的日志和源码。

`readelf` 命中 `_cbd_` 或 `PyPTO_` 只能作为线索：当前工具链中存在带 `cannbotdsl` JSON 但不带 `_cbd_` 的 CBD `.o`，也存在不含 `PyPTO_` 符号的 PyPTO ACLNN `.o`。CBD 以 OPP JSON 的 `cannbotdsl` 字段、生成源码或 manifest 为准；PyPTO ACLNN 以 `start compile pypto Operator` 日志和 `*_pypto_aclnn.cpp` 等生成文件为准。

未安装 CANN 时，也可用推理环境导出的同名 JSON（如与 `DemoCopy_<key>.o` 配套的 `DemoCopy_<key>.json`）离线匹配。没有配套文件就跳过匹配，照常列出未融合算子。仅凭 `static_kernel_`、`pto::` 或缺少 `_cbd_` 无法判断来源。

判断结果按三档输出：

1. **有实锤**：报告确认的算子来源。
2. **只有部分线索**：报告“疑似/高置信度”及判断依据，不能当作确认。
3. **无法判断**：报告实际算子名（缺失时用 `funcName`），标记“来源未知”，不强行归类，并按 `reason` 和 `reasonDetail` 给出建议。

例如：

- `BINDMAP_INIT_EMPTY`：“算子 `xxx` 未融合进 SK，未找到有效的 SK 绑定信息，建议检查并补齐该算子的 SK 适配。”
- `IN_UNFUSIBLE_SCOPE`：“算子 `xxx` 未融合进 SK，建议检查是否已将该算子纳入融合范围。”

#### 3.1.3 断图类型分类

| 类型 | 关注点 |
|---|---|
| CMO | 单独耗时可能很小，但数量多；全量切流可能反而变慢 |
| CMO + MEM_WAIT_VALUE | 除 CMO 外还有实际等待，逐边界统计等待时间 |
| MEMCPY | 检查是否阻断融合，区分主 stream 和 SK 内部 copy |
| AICPU metadata_kernel | 任务本身可能很大，检查输入依赖、复用和提前计算空间 |
| EVENT WAIT | 检查是否为防止潜在死锁的主动切分，确认实际依赖 |
| 不支持/版本能力缺失 | 结合算子来源和版本，判断是否需要升级或适配 |

断点数量不等于收益。每个候选优化都要回答：

- 该边界独立任务耗时多少；
- 去掉该边界后，SK 数和节点数如何变化；
- 单变量端到端耗时差是多少；最终收益需用关闭全部 profiling 的复跑确认；
- 正确性和依赖是否保持。

全量切流可能显著减少 SK 数但端到端反而变慢，说明不能只按断点数优化。应分别测试普通 CMO 和伴随 MEM_WAIT_VALUE 的 CMO。

### 3.2 性能劣化子算子优化

当 `1.2` 或 `1.3` 已定位到负收益、低收益或收益不达预期的 SK 时，结合 `2.x` 的子算子 profiling 分析结果，明确指出性能劣化或收益差的子算子。

### 3.3 未开启 ES 时尝试 SK 的 ES 功能

如果当前实验没有开启 early-start，建议先确认全局和节点级的 ES 状态，再做单变量 ES 开启实验：

1. 检查 SK 配置、`SK_BIND`、节点 `cap` 或等价能力信息，确认实际是否开启 ES；
2. 开启 ES 后检查 WAIT/SET 放置和事件配对；
3. 避免把不必要的 PipeBarrier 混入 ES 实验；
4. 关闭全部 profiling 测量端到端收益，并验证数值正确性；
5. 若 ES 开启后收益下降，回到子算子分析定位是 WAIT、重叠还是资源争用导致，不要默认 ES 一定正向。

### 3.4 SK 相关 DCCI 选项优化

检查 SK 编译或运行选项中与 DCCI（Data Cache Clean/Invalidate，数据缓存一致性）相关的配置，如 `dcci_disable_on_kernel`、`dcci_before_kernel_start`、`dcci_after_kernel_end`，具体名称以当前版本为准。单个算子频繁插入 DCCI，可能影响融入 SK 后的性能。

完整适配说明见：[Ascend C 算子适配说明](https://gitcode.com/cann/asc-devkit/blob/master/docs/zh/guide/programming_guide/advanced_programming/super_kernel/operator_adaptation.md)。

### 3.5 多流并行变串行排查

对比 SK-off 和 SK-on 的多流时间线，检查原本可以并行的 stream、分支或任务是否在 SK-on 中变成了串行：

- 按 stream ID、task 依赖和关键路径对比任务重叠区间；
- 检查 SK scope、stream fusion、batch mode、任务排序或保守依赖是否把独立分支合并成串行；
- 检查跨流 WAIT/SET、主 stream EVENT WAIT、AIC/AIV 资源争用或同一个 SK 内的隐式串行化；
- 如果确认出现并行变串行，指出具体任务链和重叠损失，比较拆分 SK scope、调整融合边界、改变调度或取消不必要依赖的单变量收益；
- 同时验证并行恢复后的依赖正确性和数据一致性。

## 4. 输出报告与结论

### 4.1 结论边界

只有完成当前版本产物、重复实验和针对性单变量验证后，才能把候选原因标记为“已确认根因”。仅凭一次实验、单次 trace、任何 profiling 开启时的耗时或通用错误现象，只能确认现象或形成候选假设。

### 4.2 推荐报告结构

报告用文字和列表说明即可，不需要堆很多表格。建议按以下顺序组织：

1. **实验信息**：写明实验路径、SK 配置、ES、DCCI、融合范围等关键配置、profiling 状态、步数窗口、端到端口径和重复次数。
2. **端到端收益**：给出关闭全部 profiling 的均值、中位数、标准差和相对基线收益。收益按 `SK-off 耗时 - SK-on 耗时` 计算，正值表示耗时减少。若只能使用 profiling-on 数据，必须称为“profiling-on 口径下的耗时差”，不能当作端到端收益。
3. **逐 SK 结论**：重点列出负收益、低收益或需要关注的 SK，说明节点数、SK-off/SK-on 耗时、收益和原因判断；完整明细可以放在附录，正文不必展开所有 SK。
4. **子算子分析（有 SK profiling 时）**：对重点 SK 说明子算子顺序、ES 状态、自身跨度、进度增量 `E_i - E_{i-1}` 和判断结果，区分是子算子自身劣化、重叠变化、等待/同步，还是尾部或算子间隔导致。没有 SK profiling 时，只报告 SK 级现象，不猜测具体子算子劣化。
5. **断图与未融合算子**：列出重点未融合算子的 `nodeId/funcName`、来源判断、证据和未融合原因。来源按“实锤 / 高置信度或疑似 / 来源未知”写明；无法判断时保留实际算子名，不强行归类。
6. **优化建议与验证计划**：针对每个候选优化写清当前证据、要做的单变量实验、预期收益和正确性/风险检查。最终收益仍需关闭全部 profiling 复跑确认。
7. **结论**：简要说明当前已确认的结论、待验证的假设，以及还缺少哪些数据或产物。
