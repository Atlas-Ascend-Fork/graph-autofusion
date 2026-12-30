# Baize：Gather 边界检查

把 `tc_af_torch_gather_bounds.py` 复制到**个人可写的 Baize 副本**中已有的 `feature/AutoFuse/PyTorch/torinoC10_Inductor_gather/`。使用支持所需前端功能开关的 TorchAir / PyTorch 环境，以及已安装待测 Autofuse 包的 CANN，确认 `config/xman.ini` 的 `service_under_test = AutoFuse`。不要在共享目录运行：`xfusion_fmk.py` 会调用 `clean_env()`。

```bash
# B、C、PY 分别指向个人 Baize 根目录、待测 cann-9.3.0 目录及 Python 3.11 解释器。
cd "$B" && source "$C/bin/setenv.bash" && source config/Milan_910D1_env.ini
export PYTHONPATH="$B:$PYTHONPATH" ASCEND_OPP_PATH="$C/opp" ASCEND_RUN_PATH="$C/"
export ASCEND_PROCESS_LOG_PATH="$(mktemp -d)/slog"  # clean_env 会清理该目录
# 如需前端覆盖层，先将匹配的 asc_shadow 目录前置到 PYTHONPATH。
# 前端功能开关通过 TORCHINDUCTOR_ASCENDC_DEBUG 配置，取值见所用 TorchAir 版本的文档；
# 该用例会为子进程自动设置此变量，无需手工导出。
fuser -v /dev/davinci0   # 只允许空闲的 0 卡；占用或无法确认时停止
"$PY" xfusion_fmk.py PyTorch torinoC10_Inductor_gather tc_af_torch_gather_bounds 0
```

查看 `result/AutoFuse/torinoC10_Inductor_gather_result.csv` 对应行，不要仅判断框架进程返回码。日志中 `Baize Gather evidence:` 指向本次运行的独立临时目录。每个子目录包含 `worker.log`、编译缓存及调试图；请确保临时盘空间充足。

用例沿用 Baize 的 `torch.compile(backend="inductor", options={"npu_backend": "ascendc"})`，不用通用 `run_af` 对非法索引跑 CPU 参考。五个场景各自启动进程：`off`（仅启用 Gather 融合）、`on`（启用本用例所需的完整前端功能，含 `-64`、`-1`）以及开启状态下的 `64`、`-65`、`2**32+1`。每次先用合法索引预热并精确对比，要求同份调试产物中 `asc_graph.py` 有 IndirectLoad、Add 和预期的两个属性，`asc_kernel*.py` 有实例化的设备调用和预期的编译保护。负例还要求实际执行或同步抛出 RuntimeError、进程非零退出，且非法输入发起后捕获 `Gather index out of bounds` 和对应原值、轴长。设备日志未转到子进程输出、缺少融合证据或仅编译失败均不算通过。
