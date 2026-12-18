# IndirectLoad 建模工具

生产模型的当前支持范围见 [ATT 设计](../../../../../att/modeling/v35/common/indirect_load/design.md)。域外保留原有路径，EmbeddingBagReduce 使用上游专用计价。以下命令在仓库根目录执行。

模型域、用例清单及历史结果见 [ATT 模型归档](../../../../../att/modeling/v35/common/indirect_load/README.md)。采集从同一 ASCIR 图生成候选，通过 CPU golden 后按完整 tiling 重放，并记录分派、输入及产物指纹、profiler 引用和设备时延。

## 真机采集、拟合与验证

在仓库根目录配置 [device_validation](../../../../../tests/st/device_validation/README.md) 环境，确认 `autofuse.pyautofuse` 加载本工作树的库。下面使用 DAV_3510 的 950 profile，采集目录按实验指定。

```bash
model=autofuse/att/modeling/v35/common/indirect_load
tool=autofuse/tools/modeling/v35/common/indirect_load
profile="$model/ascend950.json"
run=/tmp/indirect_load_e2e
python3 "$tool/run_bench.py" --cases "$model/cases.csv" --profile "$profile" \
  --output "$run" --phase collect --device 0 --repeat-timing --pipe-utilization
python3 "$tool/run_bench.py" --cases "$model/cases.csv" --profile "$profile" \
  --output "$run" --phase fit
python3 "$tool/run_bench.py" --cases "$model/cases.csv" --profile "$profile" \
  --output "$run" --phase verify
```

采集期关闭 PGO。设备时延和 AIV 计数器分别重放采集，单位为微秒和 cycle。正式比较固定输入、profile、设备、预热和采样次数。候选重放固定完整 tiling，tiling 扫描仅改变预先指定的变量。

- 用 `--resume` 续采失败或缺失点时，沿用同一清单、profile、环境、采样协议和工具路径。旧路径生成的 manifest 含原脚本绝对路径，从新入口续采会触发工具指纹校验失败。迁移后请在新输出目录重新采集。已有完整采集目录可在保留原产物和指纹的条件下供离线 `fit`、`verify`、`compare` 使用。
- 更改 Schedule、Codegen、API 实现或工具链后分目录采集，通过 `--phase compare --baseline-output <基线目录>` 配对输入指纹和核数预算，并报告分派、tiling、产物和时延差。基线含同输入的多个候选时，用稳定用例 ID 消歧。退出码检查配对完整性，慢例见报告的 `verdict` 和 `slower_ids`。发布验收加 `--default-regression`：配对双方必须都是无强选默认，任一配对缺失、含强选或出现超过 A/A 噪声的 `slower` 均返回非零。新旧默认 kernel 的验收口径见设计中的 [验收标准](../../../../../att/modeling/v35/common/indirect_load/design.md#验收标准)。
- 跨模板清单在 collect 和 verify 阶段加 `--production-model`，读取生成 Host 的标准 Pipe 代价，报告稳定配对排序及无强选默认相对同输入最快实测候选的差距。

## test-dev 泛化

```bash
tool=autofuse/tools/modeling/v35/common/indirect_load
python3 "$tool/run_test_dev.py" \
  --test-dev /workspace/zhangshengjie/test-dev/smoke-testing/cann-ge \
  --output /tmp/indirect_load_test_dev --device 0
```

运行环境：子进程写出 `result.json` 后以 `os._exit` 退出（CANN/torch_npu 的退出期析构会把已完成的运行变成退出码 134）；Inductor 前端需要含 `triton.compiler.compiler.triton_key` 的 Triton（本机为 conda 环境的 3.2.0），默认加载的 `/opt/buildtools` Triton 3.6.0 会让 14 个用例在导入阶段失败，需把只链接 conda `triton`/`triton_ascend`/`triton_dist` 的 overlay 目录前置到 `PYTHONPATH`。对 950 前端包可加 `--compat-lowering`，在子进程内复测 backend 注册与 Gather lowering 的兼容差异。每个访问记录精度、实际 launch 和静态 tiling，动态 launch 缺少运行期 tiling 时标记为证据缺失。原始前端和兼容复测使用独立输出目录。
