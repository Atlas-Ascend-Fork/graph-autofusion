#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Baize AutoFuse/PyTorch case: Gather -> Add, one fresh process per scenario."""

import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


WIDTH = 64
# Invalid values are injected only after a valid warm-up of the same graph.
SCENARIOS = {
    "off": (False, None),
    "on": (True, None),
    "upper": (True, WIDTH),
    "lower": (True, -WIDTH - 1),
    "int64_high": (True, (1 << 32) + 1),
}
LAUNCH = "BAIZE_GATHER_INVALID_LAUNCH"
FAILED = "BAIZE_GATHER_RUNTIME_FAILURE"


def _check_artifacts(enabled):
    # A graph alone can come from a failed compile. Require the actual API in
    # the matching debug kernel, not the word Gather in a filename or header.
    for graph in Path.cwd().rglob("asc_graph.py"):
        source = graph.read_text(encoding="utf-8")
        node = re.search(r"(?m)^\s*(\w+)\s*=\s*ascir\.ops\.IndirectLoad\(", source)
        if not node or "ascir.ops.Add(" not in source:
            continue
        for attr in ("negative_index_support", "need_check_bound"):
            pattern = rf"\b{node[1]}\.attr\.ir_attr\.{attr}\s*=\s*{enabled}\b"
            if not re.search(pattern, source):
                raise AssertionError(
                    f"Expected {attr}={enabled} on {node[1]} in {graph}"
                )
        for kernel in graph.parent.glob("asc_kernel*.py"):
            device = kernel.read_text(encoding="utf-8")
            # Match an instantiated call, not the generic wrappers embedded in the header.
            api = re.search(
                r"AscendC::IndirectLoad(?:Simt|Simd|Sk)\w*<float,\s*[^;]+?>\s*\(",
                device,
            )
            if api:
                if (
                    "AutoFuse Gather bounds check requires active ascendc_assert"
                    in device
                ) != enabled:
                    raise AssertionError(f"Unexpected bounds-check code in {kernel}")
                print(
                    f"IndirectLoad evidence: {graph}, {kernel}, {api[0].split('<')[0]}, flags={enabled}",
                    flush=True,
                )
                return
    raise AssertionError(
        "Missing fused IndirectLoad + Add graph or matching generated device call"
    )


def _worker(name):
    import torch
    import torch_npu

    enabled, invalid = SCENARIOS[name]
    torch_npu.npu.set_device(0)

    def model(x, indices):
        return torch.gather(x, 1, indices) + 1.0

    compiled = torch.compile(
        model,
        backend="inductor",
        fullgraph=True,
        dynamic=False,
        options={
            "npu_backend": "ascendc",
            "triton.cudagraphs": False,
            "trace.enabled": True,
        },
    )
    cpu_x = torch.arange(256 * WIDTH, dtype=torch.float32).reshape(256, WIDTH)
    cpu_index = torch.tensor([0, WIDTH - 1, 1, 3], dtype=torch.int64).repeat(256, 8)
    x = cpu_x.to("npu:0")
    index = cpu_index.to("npu:0")
    actual = compiled(x, index)
    torch_npu.npu.synchronize()
    torch.testing.assert_close(actual.cpu(), model(cpu_x, cpu_index), rtol=0, atol=0)
    _check_artifacts(enabled)
    if not enabled:
        return

    # CPU torch.gather rejects negative indices: normalize the reference only.
    cpu_index[0, :2] = torch.tensor([-WIDTH, -1])
    index.copy_(cpu_index)
    actual = compiled(x, index)
    torch_npu.npu.synchronize()
    expected = model(cpu_x, torch.where(cpu_index < 0, cpu_index + WIDTH, cpu_index))
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    if invalid is None:
        return

    # The middle row makes +/- one-row errors physically in-bounds.
    cpu_index[128, 0] = invalid
    index.copy_(cpu_index)
    torch_npu.npu.synchronize()
    print(LAUNCH, invalid, flush=True)
    try:
        compiled(x, index)
        torch_npu.npu.synchronize()
    except RuntimeError:
        print(FAILED, flush=True)
        raise
    raise AssertionError("Invalid index was accepted")


def _run_one(root, name):
    enabled, invalid = SCENARIOS[name]
    work = root / name
    work.mkdir()
    env = dict(
        os.environ,
        TORCHINDUCTOR_CACHE_DIR=str(work / "cache"),
        TORCH_COMPILE_DEBUG="1",
        TORCH_COMPILE_DEBUG_DIR=str(work),
        TORCHINDUCTOR_COMPILE_THREADS="1",
        TORCHINDUCTOR_ASCENDC_DEBUG="+gather,+negative_index" if enabled else "+gather",
        ASCEND_SLOG_PRINT_TO_STDOUT="1",
        ASCEND_GLOBAL_LOG_LEVEL="3",
    )
    log = work / "worker.log"
    with log.open("wb") as stream:
        result = subprocess.run(
            [sys.executable, "-u", str(Path(__file__).resolve()), name],
            cwd=work,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            timeout=600,
            check=False,
        )
    output = log.read_text(encoding="utf-8", errors="replace")
    if invalid is None:
        passed = result.returncode == 0 and "IndirectLoad evidence:" in output
    else:
        # A compile error, eager exception, unrelated crash or diagnostic alone cannot pass.
        evidence, marker, runtime = output.partition(LAUNCH)
        diagnostic = f"Gather index out of bounds: index={invalid}, axis_size={WIDTH}"
        passed = (
            result.returncode != 0
            and "IndirectLoad evidence:" in evidence
            and bool(marker)
            and FAILED in runtime
            and diagnostic in runtime
        )
    print(
        f"{name}: {'Pass' if passed else 'Failed'} rc={result.returncode} log={log}",
        flush=True,
    )
    return passed


def tc_af_torch_gather_bounds(
    kernel_path, case_path, case_name, soc_version, device_id
):
    """Entry invoked by xfusion_fmk.py; never import torch in the parent."""
    if str(device_id) != "0":
        return "Failed", 0.0, 0.0, "Only device 0 is supported"
    root = Path(tempfile.mkdtemp(prefix=f"{case_name}_")).resolve()
    print(f"Baize Gather evidence: {root}", flush=True)
    failed = [name for name in SCENARIOS if not _run_one(root, name)]
    if failed:
        return "Failed", 0.0, 0.0, f"Failed {' '.join(failed)}; logs: {root}"
    return "Pass", 100.0, 0.0, f"All five Gather scenarios passed; logs: {root}"


if __name__ == "__main__":
    _worker(sys.argv[1])
