# Baize: Gather bounds check

Copy `tc_af_torch_gather_bounds.py` into the existing `feature/AutoFuse/PyTorch/torinoC10_Inductor_gather/` directory in your **writable personal Baize copy**. Use a TorchAir / PyTorch environment that supports the required frontend feature switches and a CANN installation containing the Autofuse package under test. Confirm that `config/xman.ini` sets `service_under_test = AutoFuse`. Do not run in a shared directory: `xfusion_fmk.py` calls `clean_env()`.

```bash
# B, C and PY point to the personal Baize root, the cann-9.3.0 directory under test,
# and the Python 3.11 interpreter, respectively.
cd "$B" && source "$C/bin/setenv.bash" && source config/Milan_910D1_env.ini
export PYTHONPATH="$B:$PYTHONPATH" ASCEND_OPP_PATH="$C/opp" ASCEND_RUN_PATH="$C/"
export ASCEND_PROCESS_LOG_PATH="$(mktemp -d)/slog"  # clean_env removes this directory
# If using a frontend overlay, prepend the matching asc_shadow directory to PYTHONPATH.
# The frontend feature switches are configured by TORCHINDUCTOR_ASCENDC_DEBUG; see the
# TorchAir version documentation for the supported value. The case sets this variable
# in each child process, so no manual export is needed.
fuser -v /dev/davinci0   # allow only an idle device 0; stop if occupied or unconfirmed
"$PY" xfusion_fmk.py PyTorch torinoC10_Inductor_gather tc_af_torch_gather_bounds 0
```

Inspect the matching row in `result/AutoFuse/torinoC10_Inductor_gather_result.csv`; do not rely only on the framework process exit code. `Baize Gather evidence:` in the log points to the isolated temporary directory for this run. Each subdirectory contains `worker.log`, compilation caches and debug artifacts; ensure enough temporary-disk space is available.

The case uses Baize's `torch.compile(backend="inductor", options={"npu_backend": "ascendc"})` and does not use the generic `run_af` path to compute CPU results for invalid indices. Five scenarios run in separate processes: `off` (Gather fusion only), `on` (all frontend features required by this case, including `-64` and `-1`), and `64`, `-65`, `2**32+1` with the feature enabled. Each scenario first warms up with valid indices and checks exact results. The matching debug artifacts must show IndirectLoad, Add and the expected two attributes in `asc_graph.py`, and an instantiated device call and the expected compile guard in `asc_kernel*.py`. Negative scenarios also require the actual execution or synchronization to raise RuntimeError, a non-zero process exit, and `Gather index out of bounds` with the corresponding original value and axis size after invalid input is launched. A pass is not accepted if device logs are missing from the child output, fusion evidence is absent, or only compilation failed.
