# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Run the selected test-dev Inductor graphs with isolated output and PGO disabled."""

import argparse
import ast
import fcntl
import hashlib
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import time

from run_bench import digest, resolve_dispatch, write_json

CASE_ROOT = "feature/AutoFuse/PyTorch/torinoC12_Inductor_IndirectLoad_backend"
STATIC = (
    "0001",
    "0053",
    "0164",
    "0163",
    "0168",
    "0169",
    "0174",
    "0177",
    "0184",
    "0102",
    "0124",
    "0180",
    "0182",
    "0183",
    "0188",
    "0189",
    "0194",
)
DYNAMIC = {
    "0001": (((30, 6, 23), (30, 5, 23)), ((33, 6, 23), (33, 5, 23))),
    "0053": (((31, 6, 23), (3,)), ((31, 6, 23), (5,))),
    "0164": (((500, 160), (257,)), ((500, 160), (2049,))),
    "0180": (((8, 4, 6, 25), (8, 2, 6, 25)), ((9, 4, 6, 25), (9, 3, 6, 25))),
    "0184": (((7, 11, 15), (7, 5, 15)), ((9, 11, 15), (9, 7, 15))),
}
NEARBY_AXIS = {"0001": 1, "0053": 0, "0164": 0}
INDEX_LIMIT = {
    "0001": 6,
    "0053": 6,
    "0163": 2,
    "0164": 500,
    "0174": 30,
    "0177": 23,
    "0180": 4,
    "0183": 128,
    "0184": 11,
    "0188": 4096,
    "0189": 256,
    "0194": 16384,
}


def read_graph(path, torch):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    model = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "Model"
    )
    inputs = next(
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "inputs_param"
            for target in node.targets
        )
    )
    specs = {}
    for name, spec in zip(inputs.keys, inputs.values):
        specs[ast.literal_eval(name)] = {
            ast.literal_eval(key): ast.literal_eval(value)
            for key, value in zip(spec.keys, spec.values)
            if ast.literal_eval(key) in {"shape", "dtype"}
        }
    globals_ = {"torch": torch, "F": torch.nn.functional}
    exec(
        compile(ast.Module(body=[model], type_ignores=[]), str(path), "exec"), globals_
    )
    return globals_["Model"]().eval(), specs


def validate_child(args):
    import torch
    import torch_npu

    if args.compat_lowering:
        from torch_npu.utils._dynamo import disable_register_inductor_npu

        disable_register_inductor_npu()
    import inductor_npu_ext

    if args.compat_lowering:
        from inductor_npu_ext.lowering import gather_lowering
        from torch._inductor.lowering import gather, embedding

        gather_lowering._orig_gather_lowering = gather
        gather_lowering._orig_embedding_lowering = embedding
    from inductor_npu_ext.compiler._kernel import NpuInductorKernel
    from autofuse import pyautofuse

    torch_npu.npu.set_device(args.device)
    torch.set_num_threads(1)
    model, specs = read_graph(args.source, torch)
    original = tuple(specs[name]["shape"] for name in ("data1", "data2"))
    visits = (
        (original, *DYNAMIC[args.case_id], original) if args.dynamic else (original,)
    )
    compiled = torch.compile(
        model,
        fullgraph=True,
        backend="inductor",
        dynamic=args.dynamic,
        options={"npu_backend": "ascendc", "triton.cudagraphs": False},
    )
    launches = []
    kernel_reports = {}
    kernel_run = NpuInductorKernel.run

    def record_launch(kernel, inputs):
        result = kernel_run(kernel, inputs)
        if result == 0 and kernel.lib_kernel:
            launches.append((kernel.lib_kernel, kernel.block_dim, kernel.workspace))
        return result

    NpuInductorKernel.run = record_launch
    report = {
        "source_sha256": hashlib.sha256(args.source.read_bytes()).hexdigest(),
        "pyautofuse": str(Path(pyautofuse.__file__).resolve()),
        "pyautofuse_sha256": digest(Path(pyautofuse.__file__).resolve()),
        "torch": torch.__version__,
        "inductor_npu_ext": inductor_npu_ext.__file__,
        "compat_lowering": args.compat_lowering,
        "torch_npu": torch_npu.__file__,
        "gather_lowering_enabled": inductor_npu_ext.config.enable_gather_fuse,
        "pgo": False,
        "accesses": [],
    }
    for shape_x, shape_index in visits:
        distributions = ["zero"]
        if args.case_id in INDEX_LIMIT:
            distributions.append("uniform")
        if args.case_id in NEARBY_AXIS:
            distributions.append("nearby")
        for distribution in distributions:
            generator = torch.Generator().manual_seed(0)
            inputs = []
            shapes = {"data1": shape_x, "data2": shape_index}
            for name, spec in specs.items():
                dtype = getattr(torch, spec["dtype"])
                shape = shapes.get(name, spec["shape"])
                if name != "data2":
                    value = torch.randn(shape, dtype=dtype, generator=generator)
                elif distribution == "uniform":
                    value = torch.randint(
                        INDEX_LIMIT[args.case_id],
                        shape,
                        dtype=dtype,
                        generator=generator,
                    )
                elif distribution == "nearby":
                    axis = NEARBY_AXIS[args.case_id]
                    axis_shape = [1] * len(shape)
                    axis_shape[axis] = shape[axis]
                    coords = torch.arange(shape[axis], dtype=dtype).reshape(axis_shape)
                    delta = torch.randint(
                        -1, 2, shape, dtype=dtype, generator=generator
                    )
                    value = (coords + delta) % INDEX_LIMIT[args.case_id]
                else:
                    value = torch.zeros(shape, dtype=dtype)
                inputs.append(value)
            device_inputs = [value.to(f"npu:{args.device}") for value in inputs]
            index = inputs[list(specs).index("data2")]
            access = {
                "shapes": shapes,
                "distribution": distribution,
                "index_seed": 0,
                "index_sha256": hashlib.sha256(index.numpy().tobytes()).hexdigest(),
                "index_range": [int(index.min()), int(index.max())],
                "index_strides": list(index.stride()),
            }
            report["accesses"].append(access)
            launches.clear()
            try:
                with torch.no_grad():
                    start = time.perf_counter()
                    output = compiled(*device_inputs)
                    torch.npu.synchronize()
                    access["compile_and_execute_ms"] = (
                        time.perf_counter() - start
                    ) * 1e3
                    torch.testing.assert_close(
                        output,
                        model(*inputs),
                        check_device=False,
                        atol=0.001,
                        rtol=0.001,
                    )
                    access["generated_graphs"] = torch._dynamo.utils.counters["stats"][
                        "unique_graphs"
                    ]
                access["status"] = "passed"
            except Exception as error:
                access.update(status="failed", reason=str(error))
            access["launches"] = []
            for launch in launches:
                if launch not in kernel_reports:
                    binary, blocks, workspace = launch
                    kernel_reports[launch] = kernel_evidence(
                        Path(binary), blocks, workspace, args.output
                    )
                access["launches"].append(kernel_reports[launch])
            write_json(args.output / "result.json", report)
    return (
        0 if all(access["status"] == "passed" for access in report["accesses"]) else 1
    )


def kernel_evidence(binary, blocks, workspace, output):
    result = {"binary": str(binary), "block_dim": blocks, "workspace_bytes": workspace}
    source = binary.with_name("asc_kernel.py")
    if not source.is_relative_to(output) or not source.is_file():
        return result | {"status": "missing_static_tiling"}
    try:
        tree = ast.parse(source.read_text(encoding="utf-8"))
        values = {}
        for node in tree.body:
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
            ):
                if node.targets[0].id in ("device_impl", "tiling_repr"):
                    values[node.targets[0].id] = ast.literal_eval(node.value)
        tiling = values.get("tiling_repr")
        if not tiling:
            return result | {"status": "missing_static_tiling"}
        recorded_blocks = re.search(r"(?m)^  \.block_dim = (\d+),", tiling)
        if (
            recorded_blocks is None
            or blocks is None
            or int(recorded_blocks[1]) != blocks
        ):
            raise ValueError("tiling and runtime launch block counts disagree")
        graphs = []
        for graph, key in re.findall(
            r"(?m)^  \.graph(\d+)_tiling_key = (\d+),", tiling
        ):
            keys = []
            for group, group_tiling in re.findall(
                rf"(?ms)^  \.graph{graph}_result{key}_g(\d+)_tiling_data = \{{(.*?)(?=^  \}})",
                tiling,
            ):
                group_key = re.search(r"\.tiling_key = (\d+),", group_tiling)
                if group_key is None:
                    raise ValueError(f"no tiling key for group {group}")
                keys.append((int(group), int(group_key[1])))
            if not keys:
                raise ValueError(f"no selected group in graph {graph}")
            groups, _ = resolve_dispatch(values["device_impl"], graph, key, keys)
            graphs.append({"graph": int(graph), "result": int(key), "groups": groups})
        if not graphs:
            flat_key = re.search(r"(?m)^  \.tiling_key = (\d+),", tiling)
            if flat_key is None:
                raise ValueError("no selected result")
            groups, _ = resolve_dispatch(
                values["device_impl"], 0, 0, [(0, int(flat_key[1]))], flat=True
            )
            graphs.append({"graph": 0, "result": None, "groups": groups})
        return result | {
            "status": "resolved",
            "source": str(source.relative_to(output)),
            "source_sha256": digest(source),
            "tiling": tiling,
            "graphs": graphs,
        }
    except (KeyError, OSError, SyntaxError, ValueError) as error:
        return result | {"status": "unresolved", "reason": str(error)}


def generated_evidence(output):
    wrappers = []
    for path in output.rglob("output_code.py"):
        source = path.read_text(encoding="utf-8", errors="replace")
        fallbacks = sorted(
            set(
                re.findall(
                    r"torch\.ops\.aten\.(gather|embedding|index_select)\.default\(",
                    source,
                )
            )
        )
        wrappers.append(
            {"file": str(path.relative_to(output)), "fallback_calls": fallbacks}
        )
    return {"wrappers": sorted(wrappers, key=lambda row: row["file"])}


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    revision = subprocess.run(
        ["git", "-C", str(args.test_dev), "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    results = []
    summary = {
        "test_dev_revision": revision.stdout.strip()
        if revision.returncode == 0
        else None,
        "compat_lowering": args.compat_lowering,
        "pgo": False,
        "cases": results,
    }
    for dynamic, ids in ((False, STATIC), (True, DYNAMIC)):
        for case_id in ids:
            if args.ids and case_id not in args.ids:
                continue
            suffix = "backend1_dy1" if dynamic else "backend"
            name = f"{suffix}_{case_id}"
            source = (
                args.test_dev / CASE_ROOT / f"tc_af_inductor_IndirectLoad_{name}.py"
            )
            output = args.output / name
            output.mkdir()
            env = os.environ | {
                "AUTOFUSE_FLAGS": "--enable_autofuse=true;--autofuse_enable_pgo=false",
                "AUTOFUSE_DFX_FLAGS": "",
                "TORCH_COMPILE_DEBUG": "1",
                "TORCH_COMPILE_DEBUG_DIR": str(output / "debug"),
                "TORCHINDUCTOR_CACHE_DIR": str(output / "cache"),
                "TORCHINDUCTOR_ASCENDC_DEBUG": "gather",
                "TORCHINDUCTOR_FX_GRAPH_CACHE": "0",
            }
            command = [
                sys.executable,
                __file__,
                "--source",
                str(source),
                "--output",
                str(output),
                "--case-id",
                case_id,
                "--device",
                str(args.device),
            ]
            if dynamic:
                command.append("--dynamic")
            if args.compat_lowering:
                command.append("--compat-lowering")
            with (output / "runner.log").open("w", encoding="utf-8") as log:
                try:
                    result = subprocess.run(
                        command,
                        cwd=output,
                        env=env,
                        timeout=600,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                    status = "passed" if result.returncode == 0 else "failed"
                    if result.returncode < 0:
                        status = f"signal_{-result.returncode}"
                except subprocess.TimeoutExpired:
                    status = "timeout"
            result_path = output / "result.json"
            evidence = generated_evidence(output)
            if result_path.exists():
                accesses = json.loads(result_path.read_text())["accesses"]
                evidence["precision_passes"] = sum(
                    access["status"] == "passed" for access in accesses
                )
                evidence["indirect_load_accesses"] = sum(
                    any(
                        group["calls"]
                        for launch in access["launches"]
                        for graph in launch.get("graphs", [])
                        for group in graph["groups"]
                    )
                    for access in accesses
                )
            results.append(
                {
                    "id": name,
                    "status": status,
                    "result": str(result_path.relative_to(args.output))
                    if result_path.exists()
                    else None,
                    "generated_code": evidence,
                }
            )
            write_json(args.output / "summary.json", summary)
            print(name, status, flush=True)
    return 0 if results and all(row["status"] == "passed" for row in results) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-dev", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--case-id")
    parser.add_argument("--dynamic", action="store_true")
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--compat-lowering",
        action="store_true",
        help="isolate the 950 frontend registration and lowering compatibility adjustment",
    )
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.source:
        code = validate_child(args)
        # The CANN/torch_npu libraries loaded by the Inductor front end corrupt a static
        # std::string in their exit handlers (gdb: abort inside __run_exit_handlers after the
        # result was written), turning a finished run into exit code 134. Leave through
        # os._exit so the parent judges the run by result.json instead of the shutdown crash.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
    if args.test_dev is None:
        parser.error("--test-dev is required")
    args.test_dev = args.test_dev.resolve()
    lock_directory = Path(os.getenv("TMPDIR", "/tmp"))
    with (lock_directory / f"autofuse_indirect_load_device_{args.device}.lock").open(
        "a"
    ) as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
