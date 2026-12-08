# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""Compare ATT default and PGO on synthetic transpose and copy graphs."""

import argparse
import csv
import hashlib
import json
import os
import shutil
import statistics
import time
from pathlib import Path

INPUTS = {
    "twin_893b": ((4992, 64), (64, 1)),
    "afe9": ((39936, 64), (64, 1)),
    "bed7": ((128, 150, 32), (4800, 32, 1)),
    "af67": ((512, 150, 8), (1200, 8, 1)),
    "sas_f83": ((19200, 96), (96, 1)),
    "sas_22a74": ((150, 512, 8), (4096, 8, 1)),
}
SAMPLES = 30


def make_cases(torch):
    aten = torch.ops.aten
    contiguous = torch.contiguous_format

    def padded_transpose(x, batches):
        view = aten.reshape.default(x, [batches, 39, 64])
        view = aten.reshape.default(view, [batches, 39, 2, 32])
        view = aten.permute.default(view, [0, 2, 1, 3])
        view = aten.permute.default(view, [0, 1, 3, 2])
        view = aten.expand.default(view, [batches, 2, 32, 39])
        return (aten.clone.default(view, memory_format=contiguous),)

    def transpose(x):
        view = aten.permute.default(x, [1, 0, 2])
        return (aten.clone.default(view, memory_format=contiguous),)

    def f83(x):
        view = aten.reshape.default(x, [150, 128, 3, 32])
        view = aten.unsqueeze.default(view, 0)
        view = aten.permute.default(view, [3, 1, 2, 0, 4])
        view = aten.squeeze.dim(view, -2)
        return (aten.clone.default(view, memory_format=contiguous),)

    def sas_f83(x, bias):
        return f83(aten.add.Tensor(aten.reshape.default(x, [150, 128, 96]), bias))

    def sas_22a74(x):
        return (
            aten.mul.Tensor(aten.permute.default(x, [1, 0, 2]), 0.3535533905932738),
        )

    return {
        "afe9": lambda x: padded_transpose(x, 1024),
        "twin_893b": lambda x: padded_transpose(x, 128),
        "bed7": transpose,
        "af67": transpose,
        "sas_f83": sas_f83,
        "sas_22a74": sas_22a74,
    }


def read_profile(output):
    profiles = list((output / "profile").rglob("kernel_details.csv"))
    if len(profiles) != 1:
        raise ValueError("Expected exactly one kernel_details.csv")
    with profiles[0].open(newline="") as stream:
        rows = [
            row
            for row in csv.DictReader(stream)
            if row.get("Duration(us)") and row.get("Name")
        ]
    if (
        len(rows) != SAMPLES
        or len({(row["Name"], row["Block Num"]) for row in rows}) != 1
    ):
        raise ValueError("Expected one stable kernel launch per profiled iteration")
    kernel = rows[0]["Name"]
    if "autofused" not in kernel:
        raise ValueError(f"AscendC Autofuse kernel missing from profile: {kernel}")
    return {
        "kernel": kernel,
        "blocks": int(rows[0]["Block Num"]),
        "iterations": SAMPLES,
        "median_kernel_us": statistics.median(
            float(row["Duration(us)"]) for row in rows
        ),
        "profile": str(profiles[0].relative_to(output)),
    }


def selected_kernel(cache, kernel):
    tilings = list((cache / "ascendc").glob(f"*/{kernel}/*/optimize_tiling"))
    if len(tilings) != 1:
        raise ValueError(f"Expected exactly one selected tiling for {kernel}")
    tiling = tilings[0]
    payload = tiling.read_bytes()
    key = hashlib.md5(payload, usedforsecurity=False).hexdigest()
    binary = tiling.parent / "static_kernel" / key / "kernel.aicore_binary_elf_v1"
    return payload, hashlib.sha256(binary.read_bytes()).hexdigest()


def pgo_candidate_count(cache, kernel):
    pattern = f"*/{kernel}/*/tiling.so.pgo_v2/*/*_search.txt"
    return sum(
        bool(line.strip())
        for path in (cache / "ascendc").glob(pattern)
        for line in path.read_text().splitlines()
    )


def configure(args):
    cache = args.output / "cache"
    args.output.mkdir(parents=True, exist_ok=False)
    cache.mkdir()
    if args.replay_from:
        shutil.copytree(args.replay_from / "cache" / "ascendc", cache / "ascendc")
    topn = 10 if args.mode == "pgo" else 1
    os.environ.update(
        TORCHINDUCTOR_NPU_BACKEND="ascendc",
        TORCHINDUCTOR_ASCENDC_AUTOTUNE_TOPN=str(topn),
        TORCHINDUCTOR_ASCENDC_DEBUG="+gather",
        AUTOFUSE_FLAGS=f"--autofuse_enable_pgo={str(args.mode == 'pgo').lower()}",
        TORCHINDUCTOR_CACHE_DIR=str(cache),
        TORCHINDUCTOR_NPU_EXT_CACHE_DIR=str(args.output / "npu_cache"),
        TORCHINDUCTOR_FX_GRAPH_CACHE="0",
        TORCHINDUCTOR_AUTOGRAD_CACHE="0",
        TORCHINDUCTOR_COMPILE_THREADS="4",
        MAX_COMPILE_CORE_NUMBER="4",
        PRE_GRAPH_OPTIMIZER="1",
        POST_GRAD_GRAPH_OPTIMIZER="1",
        INDUCTOR_ASCEND_AGGRESSIVE_AUTOTUNE="1",
        TORCHINDUCTOR_MAX_AUTOTUNE="1",
        TORCHINDUCTOR_PROFILE_WITH_DO_BENCH_USING_PROFILING="1",
    )
    return cache, topn


def measure(args, topn):
    import torch
    import torch_npu.profiler as profiler
    from torch._dynamo.testing import rand_strided
    from torch_npu._inductor import ascendc

    if (
        ascendc.config.autotune_topn != topn
        or "gather" not in ascendc.config.debug_options
    ):
        raise ValueError(
            "TorchAir did not load the requested TopN and Gather configuration"
        )
    torch.npu.set_device(args.device)
    torch.manual_seed(2025)
    torch.npu.manual_seed(2025)
    shape, stride = INPUTS[args.case]
    device = f"npu:{args.device}"
    inputs = [rand_strided(shape, stride, device=device, dtype=torch.float32)]
    if args.case == "sas_f83":
        inputs.append(rand_strided((96,), (1,), device=device, dtype=torch.float32))
    fn = make_cases(torch)[args.case]
    compiled = torch.compile(
        fn, backend="inductor", options={"npu_backend": "ascendc"}, dynamic=False
    )
    config = profiler._ExperimentalConfig(
        export_type=[profiler.ExportType.Text],
        profiler_level=profiler.ProfilerLevel.Level1,
        aic_metrics=profiler.AiCMetrics.PipeUtilization,
        data_simplification=True,
    )
    with torch.inference_mode():
        start = time.perf_counter()
        actual = compiled(*inputs)
        torch.npu.synchronize()
        first_call = time.perf_counter() - start
        if args.host_only:
            return first_call
        expected = fn(*inputs)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        for _ in range(20):
            compiled(*inputs)
        torch.npu.synchronize()
        with profiler.profile(
            activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
            experimental_config=config,
            schedule=profiler.schedule(wait=0, warmup=0, active=SAMPLES, repeat=1),
            on_trace_ready=profiler.tensorboard_trace_handler(
                str(args.output / "profile")
            ),
        ) as prof:
            for _ in range(SAMPLES):
                compiled(*inputs)
                torch.npu.synchronize()
                prof.step()
    return first_call


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=INPUTS)
    parser.add_argument("mode", choices=("default", "pgo"))
    parser.add_argument(
        "output", type=Path, help="new directory for profiling and compile cache"
    )
    parser.add_argument(
        "--device", type=int, default=0, help="logical NPU device index"
    )
    parser.add_argument(
        "--replay-from",
        type=Path,
        help="reuse the PGO cache from an independent run of this case",
    )
    parser.add_argument(
        "--host-only",
        action="store_true",
        help="generate Host tiling and stop before precision checks or profiling",
    )
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.replay_from:
        if args.mode != "pgo":
            parser.error("--replay-from requires pgo mode")
        args.replay_from = args.replay_from.resolve()
        previous = json.loads((args.replay_from / "result.json").read_text())
        if previous["case"] != args.case or previous["mode"] != args.mode:
            parser.error("--replay-from must refer to a PGO run of the same case")

    cache, topn = configure(args)
    first_call = measure(args, topn)
    if args.host_only:
        result = {
            "case": args.case,
            "mode": args.mode,
            "topn": topn,
            "host_only": True,
            "cache": str(cache),
            "first_call_seconds": first_call,
        }
        (args.output / "host_generation.json").write_text(
            json.dumps(result, indent=2) + "\n"
        )
        print(json.dumps(result, indent=2))
        return
    result = read_profile(args.output)
    tiling, sha = selected_kernel(cache, result["kernel"])
    candidates = pgo_candidate_count(cache, result["kernel"])
    if (args.mode == "pgo") != (candidates > 0):
        raise ValueError("Measured PGO search records do not match the requested mode")
    if args.replay_from:
        original = selected_kernel(args.replay_from / "cache", previous["kernel"])
        if result["kernel"] != previous["kernel"] or (tiling, sha) != original:
            raise ValueError("PGO replay changed the selected tiling or device binary")
    (args.output / "selected_tiling.txt").write_bytes(tiling)
    result.update(
        case=args.case,
        mode=args.mode,
        topn=topn,
        pgo_search_records=candidates,
        replay=bool(args.replay_from),
        precision="PASS",
        binary_sha256=sha,
        first_call_seconds=first_call,
    )
    (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
