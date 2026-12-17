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
"""Collect fixed IndirectLoad candidates and validate offline model predictions."""

import argparse
import csv
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from itertools import combinations
import hashlib
import fcntl
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import statistics
import subprocess
import sys

REPO = Path(__file__).resolve().parents[6]
DEVICE_ST = REPO / "autofuse/tests/st"
CASE = DEVICE_ST / "device_validation/cases/indirect_load"
MODEL = REPO / "autofuse/att/modeling/v35/common/indirect_load"
TEMPLATES = {"simd", "simt", "sk"}
DISTRIBUTIONS = {"zero", "sequential", "nearby", "hot", "uniform", "negative_mixed"}


def digest(path):
    with path.open("rb") as stream:
        fingerprint = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            fingerprint.update(chunk)
    return fingerprint.hexdigest()


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def load_cases(path, max_elements):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    cases = []
    ids = set()
    families = {}
    for row in rows:
        case_id = row["id"]
        if case_id in ids or not re.fullmatch(r"[a-zA-Z0-9_-]+", case_id):
            raise ValueError(f"invalid or duplicate case id {case_id}")
        ids.add(case_id)
        split = row["split"]
        family = row["family"]
        if (
            not family
            or split not in {"train", "holdout"}
            or families.setdefault(family, split) != split
        ):
            raise ValueError(f"invalid split for {case_id}")
        # Rank-N fixtures list comma-separated dims; the 2D columns stay the default.
        source_shape = (
            [int(value) for value in row["source_dims"].split(",")]
            if row.get("source_dims")
            else [int(row["rows"]), int(row["columns"])]
        )
        index_shape = (
            [int(value) for value in row["index_dims"].split(",")]
            if row.get("index_dims")
            else [int(row["index_rows"]), int(row["index_columns"])]
        )
        axis = int(row["axis"])
        if not 0 <= axis < len(index_shape) or len(source_shape) != len(index_shape):
            raise ValueError(f"invalid gather axis for {case_id}")
        if any(
            min(shape) <= 0 or math.prod(shape) > max_elements
            for shape in (source_shape, index_shape)
        ):
            raise ValueError(f"invalid shape for {case_id}")
        graph_mode = row.get("graph_mode") or "gather"
        if graph_mode == "embedding":
            # Source [V, inner], index [rows, columns], output [rows, columns, inner].
            if len(source_shape) != 2 or len(index_shape) != 2 or axis != 1:
                raise ValueError(f"invalid embedding shape for {case_id}")
        elif graph_mode == "embedding_bag":
            if (
                len(source_shape) != 2
                or axis != 0
                or row["dtype"] != "float32"
                or row["index_dtype"] != "int32"
                or row["distribution"] != "uniform"
            ):
                raise ValueError(f"invalid embedding-bag input for {case_id}")
        elif graph_mode == "embedding_rank2":
            if len(source_shape) != 2 or axis != 0 or index_shape[1] != 1:
                raise ValueError(f"invalid rank-2 embedding shape for {case_id}")
        elif any(
            index != source
            for dim, (index, source) in enumerate(zip(index_shape, source_shape))
            if dim != axis
        ):
            raise ValueError(f"non-gather dimension differs for {case_id}")
        schedule = int(row["result"]) if row["result"] else None
        seed = int(row["seed"])
        aiv_budget = int(row.get("aiv_budget") or 0)
        api_repeats = int(row.get("api_repeats") or 0)
        repeat_mode = row.get("api_repeat_mode") or None
        if (
            row["template"] not in TEMPLATES | {"default"}
            or row["distribution"] not in DISTRIBUTIONS
            or row["dtype"] not in {"float16", "float32", "bfloat16"}
            or row["index_dtype"] not in {"int32", "int64"}
            or (schedule is not None and schedule < 0)
            or (schedule is None) != (row["template"] == "default")
            or seed < 0
            or aiv_budget < 0
        ):
            raise ValueError(f"invalid candidate or input parameters for {case_id}")
        cases.append(
            {
                "id": case_id,
                "family": family,
                "split": split,
                "template": row["template"],
                "result": schedule,
                "tiling_case": row["tiling_case"],
                "source_shape": source_shape,
                "index_shape": index_shape,
                "axis": axis,
                "dtype": row["dtype"],
                "index_dtype": row["index_dtype"],
                "seed": seed,
                "distribution": row["distribution"],
            }
        )
        if graph_mode != "gather":
            cases[-1]["graph_mode"] = graph_mode
        pitch = int(row.get("source_pitch") or 0)
        if row["distribution"] == "negative_mixed" and (
            graph_mode != "gather" or pitch > 1
        ):
            raise ValueError(
                f"negative-index cases require a dense gather fixture: {case_id}"
            )
        if pitch > 1:
            cases[-1]["source_pitch"] = pitch
        if graph_mode == "dynamic_strided":
            # Runtime sizes of the symbolic tiling parameters, derived from the concrete case shapes.
            source_dims = [int(value) for value in row["source_dims"].split(",")]
            cases[-1]["runtime_sizes"] = {
                "s_rows": index_shape[0],
                "s_ic": index_shape[1],
                "s_inner": source_dims[2],
                "s_table": source_dims[1],
            }
        if aiv_budget:
            cases[-1]["aiv_budget"] = aiv_budget
        if api_repeats:
            if (
                not 1 <= api_repeats <= 64
                or aiv_budget != 1
                or row["template"] not in {"simd", "sk"}
            ):
                raise ValueError(
                    f"invalid isolated API repetition settings for {case_id}"
                )
            cases[-1]["api_repeats"] = api_repeats
        if repeat_mode is not None:
            restoration = repeat_mode in {"restore", "restore_control"}
            barrier = repeat_mode in {"barrier", "barrier_control"}
            if (
                api_repeats < 2
                or not (restoration or barrier)
                or (
                    restoration
                    and (
                        row["template"] != "simd"
                        or row["dtype"] != "float16"
                        or row["index_dtype"] != "int32"
                        or axis != 1
                    )
                )
            ):
                raise ValueError(
                    f"invalid Gather API restoration settings for {case_id}"
                )
            cases[-1]["api_repeat_mode"] = repeat_mode
    if not cases:
        raise ValueError("case list is empty")
    return cases


def materialize_case(directory, case, profile):
    directory.mkdir(parents=True, exist_ok=True)
    for filename in ("input_ascir.py", "gen_input.py", "reference.py"):
        (directory / filename).write_bytes((CASE / filename).read_bytes())
    write_json(directory / "input.json", case)
    contract = json.loads((CASE / "case.json").read_text())
    source_buffer = (
        [case["source_shape"][0], case["source_pitch"] * case["source_shape"][1]]
        if case.get("source_pitch") and len(case["source_shape"]) == 2
        else case["source_shape"][:2] + [case["source_pitch"] * case["source_shape"][2]]
        if case.get("source_pitch")
        else case["source_shape"]
    )
    contract["inputs"][0].update(shape=source_buffer, dtype=case["dtype"])
    contract["inputs"][1].update(shape=case["index_shape"], dtype=case["index_dtype"])
    mode = case.get("graph_mode", "gather")
    if mode == "multi_gather":
        contract["inputs"].append(
            {**contract["inputs"][0], "shape": case["source_shape"]}
        )
        contract["input_count"] = 3
    output_shape = (
        [*case["index_shape"], case["source_shape"][1]]
        if mode == "embedding"
        else [case["index_shape"][0], case["source_shape"][1]]
        if mode == "embedding_rank2"
        else [case["index_shape"][0], case["source_shape"][1], 1]
        if mode == "embedding_bag"
        else [1, case["index_shape"][1]]
        if mode == "post_reduce"
        else case["index_shape"]
    )
    contract["outputs"][0].update(shape=output_shape, dtype=case["dtype"])
    contract["support_matrix"][0].update(
        soc=profile["profile"],
        shapes=[source_buffer, case["index_shape"], output_shape],
        dtypes=[case["dtype"], case["index_dtype"]],
        input_dtypes=[case["dtype"], case["index_dtype"]],
        output_dtypes=[case["dtype"]],
    )
    if mode == "multi_gather":
        contract["support_matrix"][0]["shapes"].insert(1, case["source_shape"])
        contract["support_matrix"][0]["input_dtypes"].append(case["dtype"])
    if mode == "fanout":
        # The Exp output differs from numpy by ULP-level amounts; the gather output stays exact.
        contract["verification"].update(atol=2e-6, rtol=1e-6)
        contract["outputs"].append(
            {**contract["outputs"][0], "shape": case["index_shape"]}
        )
        contract["support_matrix"][0]["shapes"].append(case["index_shape"])
        contract["support_matrix"][0]["output_dtypes"].append(case["dtype"])
    write_json(directory / "case.json", contract)


CALL_PATTERN = re.compile(r"\bAscendC::(IndirectLoad(?:Simd|Simt|Sk)\w*)<")
GROUP_FUNCTION = re.compile(r"^[ \t]*inline __aicore__ void (\w+)\([^\n]*\) \{", re.M)
CPP_BRACE_TOKEN = re.compile(
    r"""//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|[{}]""", re.S
)


def group_functions(device):
    functions = {}
    for function in GROUP_FUNCTION.finditer(device):
        depth = 1
        for token in CPP_BRACE_TOKEN.finditer(device, function.end()):
            if token[0] == "{":
                depth += 1
            elif token[0] == "}":
                depth -= 1
                if depth == 0:
                    start = function.end()
                    stop = token.start()
                    functions[function[1]] = device[start:stop]
                    break
    return functions


def resolve_dispatch(device, graph, result, keys, flat=False):
    _, separator, kernel = device.rpartition('extern "C" __global__ __aicore__ void ')
    if not separator:
        raise ValueError("no device kernel entry")
    bodies = group_functions(device)
    groups = []
    for group, key in keys:
        field = "t" if flat else f"t.graph{graph}_result{result}_g{group}_tiling_data"
        target = re.escape(field)
        pattern = (
            rf"if \({target}\.tiling_key == {key}\) \{{\s*(\w+)\([^;]*&{target}\);"
        )
        functions = re.findall(pattern, kernel)
        if len(functions) != 1 or functions[0] not in bodies:
            raise ValueError(
                f"missing or ambiguous dispatch for group {group}, key {key}"
            )
        body = bodies[functions[0]]
        calls = [
            call
            for call in CALL_PATTERN.findall(body)
            if not call.endswith(("CaseTag", "Params"))
        ]
        groups.append(
            {"group": group, "key": key, "function": functions[0], "calls": calls}
        )
    return groups, bodies


def load_dispatch(directory, case, actual):
    lines = (directory / "tiling.keys").read_text().splitlines()
    result, blocks, workspace = map(int, lines[0].split())
    keys = [tuple(map(int, line.split())) for line in lines[1:]]
    if case["result"] is not None and result != case["result"]:
        raise ValueError(
            f"requested result {case['result']}, dispatched result {result}"
        )
    if (
        blocks != actual["block_dimension"]
        or workspace != actual["workspace_size"]
        or not keys
        or len(dict(keys)) != len(keys)
    ):
        raise ValueError("tiling keys and runner launch metadata disagree")
    if not 0 < blocks <= case.get("aiv_budget", blocks):
        raise ValueError(
            f"invalid launch block count {blocks} for the requested AIV budget"
        )
    device = (directory / "device_impl.cpp").read_text()
    tiling = (directory / "tiling.h").read_text()
    top = re.search(
        r"BEGIN_TILING_DATA_DEF_T\(AutofuseTilingData\)(.*?)END_TILING_DATA_DEF_T;",
        tiling,
        re.S,
    )
    fields = (
        set(re.findall(r"TILING_DATA_FIELD_DEF_T\(\w+, (\w+)\);", top[1]))
        if top
        else set()
    )
    flat = "tiling_key" in fields and "graph0_tiling_key" not in fields
    if flat and (result != 0 or [group for group, _ in keys] != [0]):
        raise ValueError("flat tiling requires result 0 with exactly one group")
    groups, bodies = resolve_dispatch(device, 0, result, keys, flat=flat)
    calls = []
    for group in groups:
        calls.extend(group["calls"])
    templates = {call.removeprefix("IndirectLoad") for call in calls}
    families = {
        template
        for template in TEMPLATES
        if any(call.lower().startswith(template) for call in templates)
    }
    if len(families) != 1 or (
        case["template"] != "default" and case["template"] not in families
    ):
        raise ValueError(f"unexpected IndirectLoad calls {sorted(templates)}")
    if case.get("graph_mode") == "embedding_bag" and not any(
        "IndirectLoadSimtEmbeddingBagRows" in group["calls"] for group in groups
    ):
        raise ValueError(
            "embedding-bag fixture did not dispatch the row-copy implementation"
        )
    api_repeats = case.get("api_repeats")
    if api_repeats is not None:
        active_bodies = [bodies[group["function"]] for group in groups]
        marker = f"af_bench_repeat < {api_repeats}U"
        is_gather_api = any(
            "IndirectLoadSimdGatherApi" in group["calls"] for group in groups
        )
        repeat_mode = case.get("api_repeat_mode")
        restoration = repeat_mode in {"restore", "restore_control"}
        if is_gather_api != restoration:
            raise ValueError("Gather API repetition must use index restoration")
        if (
            restoration
            and sum(
                body.count(f"// af_bench_index_{repeat_mode}\n")
                for body in active_bodies
            )
            != 1
        ):
            raise ValueError("active candidate did not restore the original index")
        if (
            repeat_mode in {"barrier", "barrier_control"}
            and sum(
                body.count(f"// af_bench_{repeat_mode}\n") for body in active_bodies
            )
            != 1
        ):
            raise ValueError(
                "active candidate did not dispatch the matched barrier control"
            )
        if sum(body.count(marker) for body in active_bodies) != 1:
            raise ValueError(
                "active candidate did not dispatch the isolated API repetition"
            )
    return {
        "result": result,
        "block_dim": blocks,
        "workspace_bytes": workspace,
        "template": families.pop(),
        "groups": groups,
    }


def load_device_samples(directory, summary_dir, blocks, args, collect_pipe=False):
    if not summary_dir.is_relative_to(directory):
        raise ValueError("profiler export does not belong to this run")
    summaries = list(summary_dir.glob("op_summary*.csv"))
    if len(summaries) != 1:
        raise ValueError("expected one device op summary")
    with summaries[0].open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        rows = [row for row in reader if row["Op Name"] == "autofuse_kernel"]
    # The device runner submits one warmup pass and two measured passes.
    if len(rows) != args.warmup + 2 * args.repeat:
        raise ValueError("unexpected number of profiled kernel launches")
    if any(
        int(row["Device_id"]) != args.device or int(row["Block Num"]) != blocks
        for row in rows
    ):
        raise ValueError("profiler device or block count differs from launch metadata")
    try:
        timestamps = [Decimal(row["Task Start Time(us)"].strip()) for row in rows]
    except (InvalidOperation, KeyError) as error:
        raise ValueError("invalid profiler task timestamp") from error
    if any(not timestamp.is_finite() for timestamp in timestamps) or len(
        set(timestamps)
    ) != len(timestamps):
        raise ValueError("profiler task ordering is ambiguous")
    rows = [row for _, row in sorted(zip(timestamps, rows), key=lambda item: item[0])]
    active_start = -args.repeat
    active = rows[active_start:]
    columns = ["Task Duration(us)"]
    if collect_pipe:
        columns += [
            "aiv_time(us)",
            "aiv_total_cycles",
            "aiv_vec_time(us)",
            "aiv_scalar_time(us)",
            "aiv_mte2_time(us)",
            "aiv_mte3_time(us)",
        ]
    samples = {key: [float(row[key]) for row in active] for key in columns}
    if any(
        not math.isfinite(value) or value < 0
        for values in samples.values()
        for value in values
    ):
        raise ValueError("profiler recorded an invalid timing or counter")
    if any(
        value == 0
        for key in ("Task Duration(us)", "aiv_total_cycles")
        for value in samples.get(key, [])
    ):
        raise ValueError("profiler recorded zero kernel duration or zero active cycles")
    return samples, summaries[0]


def profile_replay(
    directory, verified_outputs, dispatch, args, environment, label, collect_pipe=False
):
    from device_validation.python.profiler import run_msprof

    replay_dir = directory / label
    replay_dir.mkdir()
    request = json.loads((directory / "executor_request.json").read_text())
    # Replay every output the verified run produced (fanout graphs have more than one).
    original_outputs = [Path(name) for name in request["outputs"]]
    outputs = [replay_dir / name.name for name in original_outputs]
    request.update(
        artifact_dir=str(replay_dir), outputs=[str(output) for output in outputs]
    )
    request_path = replay_dir / "request.json"
    write_json(request_path, request)
    replay = directory / "tiling.replayed"
    replay.unlink(missing_ok=True)
    profiled = run_msprof(
        "msprof",
        shlex.split(environment["DEVICE_VALIDATION_RUNNER"]),
        ["--request", str(request_path)],
        str(replay_dir / "profiler_collect"),
        env=environment
        | {"DEVICE_VALIDATION_PROFILE_PIPE_UTILIZATION": str(int(collect_pipe))},
        profile=str(args.profile),
    )
    if not profiled.available or profiled.returncode != 0:
        raise ValueError(f"{label} failed: {profiled.reason or profiled.returncode}")
    for output, verified in zip(outputs, verified_outputs):
        if digest(output) != verified:
            raise ValueError("profiled output differs from the golden-verified output")
    if replay.read_text().split() != [
        str(dispatch["result"]),
        str(dispatch["block_dim"]),
        str(dispatch["workspace_bytes"]),
    ]:
        raise ValueError("profiling run did not replay the golden-verified tiling")
    samples, summary = load_device_samples(
        directory,
        Path(profiled.output_dir).resolve(),
        dispatch["block_dim"],
        args,
        collect_pipe,
    )
    return samples, [request_path, *outputs, summary]


def collect_evidence(report_path, case, actual, args, environment):
    directory = report_path.parent
    dispatch = load_dispatch(directory, case, actual)
    output_paths = sorted(directory.glob("output_raw_*.bin"))
    verified_outputs = [digest(path) for path in output_paths]
    files = [
        directory / name
        for name in (
            "tiling.bin",
            "tiling.keys",
            "tiling.active",
            "tiling.h",
            "host_impl.cpp",
            "device_impl.cpp",
            "kernel_module.so",
            "executor_request.json",
            "tiling.replayed",
            "codegen.stdout",
            "codegen.stderr",
        )
    ]
    experimental_model = directory / "att-expression.jsonl"
    if getattr(args, "export_indirect_load_model", False):
        if not experimental_model.is_file():
            raise ValueError("ATT experimental export missing from this build")
        files.append(experimental_model)
    inputs = sorted(directory.glob("input_*.bin"))
    if not {"input_0.bin", "input_1.bin"}.issubset({path.name for path in inputs}):
        raise ValueError("missing IndirectLoad input artifacts")
    files.extend(inputs)
    files.extend(sorted(directory.glob("output_*.bin")))
    files.extend(sorted(directory.glob("output_raw_*.bin")))
    measured, measured_files = profile_replay(
        directory, verified_outputs, dispatch, args, environment, "timing"
    )
    files.extend(measured_files)
    samples = measured["Task Duration(us)"]
    result = {
        "dispatch": dispatch,
        "samples_us": samples,
        "p50_us": statistics.median(samples),
        "p95_us": percentile(samples, 0.95),
    }
    model = directory / "tiling.model"
    if model.is_file():
        estimate, lower, upper = map(float, model.read_text().split())
        if (
            not all(map(math.isfinite, (estimate, lower, upper)))
            or not 0 <= lower <= estimate <= upper
        ):
            raise ValueError("invalid production model interval")
        result["production_model_cycles"] = {
            "estimate": estimate,
            "lower": lower,
            "upper": upper,
        }
        files.append(model)
    if args.repeat_timing:
        repeat, repeat_files = profile_replay(
            directory, verified_outputs, dispatch, args, environment, "repeat_timing"
        )
        files.extend(repeat_files)
        repeat_samples = repeat["Task Duration(us)"]
        paired_deltas = [abs(a - b) for a, b in zip(samples, repeat_samples)]
        result["paired_timing_delta_us"] = paired_deltas
    if args.pipe_utilization:
        pipe, pipe_files = profile_replay(
            directory, verified_outputs, dispatch, args, environment, "pipe", True
        )
        files.extend(pipe_files)
        result["pipe_utilization"] = pipe
    artifacts = {str(path.relative_to(args.output)): digest(path) for path in files}
    result["artifacts"] = artifacts
    return result


def run_candidate(args, case, profile, directory):
    case_dir = directory / "case"
    materialize_case(case_dir, case, profile)
    observe_model = args.production_model and case["split"] == "holdout"
    export_model = getattr(args, "export_indirect_load_model", False)
    if observe_model or export_model:
        write_json(
            case_dir / "input.json",
            {
                **case,
                "observe_production_model": observe_model,
                "export_indirect_load_model": export_model,
            },
        )
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        filter(
            None,
            [
                environment.get("AUTOFUSE_PROBE_ROOT"),
                str(DEVICE_ST),
                environment.get("PYTHONPATH"),
            ],
        )
    )
    environment["AUTOFUSE_FLAGS"] = "--autofuse_enable_pgo=false"
    flags = []
    if case["result"] is not None and not observe_model:
        flags.append(f"--force_schedule_result={case['result']}")
    if case["tiling_case"]:
        flags.append(f"--force_tiling_case={case['tiling_case']}")
    if args.accuracy_level is not None:
        flags.append(f"--att_accuracy_level={args.accuracy_level}")
    environment["AUTOFUSE_DFX_FLAGS"] = ";".join(flags)
    command = [
        sys.executable,
        "-m",
        "device_validation.tools.run_device_validation",
        "--case",
        str(case_dir),
        "--shape",
        *map(str, case["index_shape"]),
        "--profile",
        str(args.profile),
        "--soc-profile",
        profile["profile"],
        "--device",
        str(args.device),
        "--mode",
        "run",
        "--metric",
        "runner_wall_clock",
        "--warmup",
        str(args.warmup),
        "--repeat",
        str(args.repeat),
        "--output-dir",
        str(directory / "runs"),
        *(
            f"--tiling-size={name}={value}"
            for name, value in sorted(case.get("runtime_sizes", {}).items())
        ),
    ]
    with (directory / "runner.log").open("w", encoding="utf-8") as log:
        completed = subprocess.run(
            command,
            env=environment,
            cwd=directory,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    evidence = {
        "case": case,
        "command": command,
        "flags": flags,
        "exit_code": completed.returncode,
    }
    reports = sorted((directory / "runs").glob("*/report.json"))
    if len(reports) != 1:
        return {**evidence, "status": "missing_report"}
    report_path = reports[0]
    evidence["report"] = str(report_path.relative_to(args.output))
    report = json.loads(report_path.read_text())
    if (
        completed.returncode
        or report["stage_status"] != "passed"
        or not report["precision"]["passed"]
    ):
        return {
            **evidence,
            "status": "failed",
            "stage": report["stage"],
            "reason": report["reason"],
        }
    actual = report["performance"]["actual"]
    try:
        return {
            **evidence,
            "status": "sampled",
            **collect_evidence(report_path, case, actual, args, environment),
        }
    except (IndexError, KeyError, OSError, RuntimeError, ValueError) as error:
        return {**evidence, "status": "invalid_evidence", "reason": str(error)}


def tool_fingerprints():
    runner = shlex.split(os.environ["DEVICE_VALIDATION_RUNNER"])
    jit = shlex.split(os.environ["AUTOFUSE_DEVICE_JIT"])
    sources = [Path(__file__), *sorted(CASE.glob("*.py")), CASE / "case.json"]
    sources.extend(
        sorted((REPO / "autofuse/v35/ascendc/api_regbase").glob("indirect_load*.h"))
    )
    sources.extend(sorted((DEVICE_ST / "device_validation/python").glob("*.py")))
    sources.append(DEVICE_ST / "device_validation/tools/run_device_validation.py")
    binaries = [
        shutil.which(sys.executable),
        shutil.which("msprof"),
        shutil.which("bisheng"),
        *[shutil.which(item) for item in [*runner, *jit] if not item.startswith("-")],
    ]
    fingerprints = {}
    for path in [
        *sources,
        *(Path(binary) for binary in binaries if binary is not None),
    ]:
        resolved = path.resolve()
        fingerprints[str(resolved)] = digest(resolved)
    # Include the libraries that the codegen subprocess actually resolves.
    probe_environment = os.environ.copy()
    probe_roots = [
        str(Path(item))
        for item in probe_environment.get("PYTHONPATH", "").split(os.pathsep)
        if item and (Path(item) / "autofuse" / "pyautofuse.so").is_file()
    ]
    if probe_roots and not probe_environment.get("AUTOFUSE_PROBE_ROOT"):
        probe_environment["AUTOFUSE_PROBE_ROOT"] = probe_roots[0]
    probe_code = (
        "import os, sys; root = os.environ.get('AUTOFUSE_PROBE_ROOT'); "
        "sys.path.insert(0, root) if root else None; "
        "import autofuse.pyautofuse; print(open('/proc/self/maps').read())"
    )
    probe = subprocess.run(
        [sys.executable, "-c", probe_code],
        check=False,
        capture_output=True,
        text=True,
        env=probe_environment,
    )
    if probe.returncode != 0:
        raise RuntimeError(
            f"autofuse probe failed with code {probe.returncode}: {probe.stderr.strip()}"
        )
    autofuse_lib = re.compile(
        r"/(?:pyautofuse|libatt|libascgen_common|libaihac_codegen|libcodegen|liboptimize)[^/]*\.so$"
    )
    paths = {
        line.split()[-1]
        for line in probe.stdout.splitlines()
        if line.split() and autofuse_lib.search(line.split()[-1])
    }
    for path in sorted(paths):
        fingerprints[path] = digest(Path(path))
    return fingerprints


def collect(args, cases, profile):
    manifest = {
        "profile": profile,
        "cases_sha256": digest(args.cases),
        "profile_sha256": digest(args.profile),
        "protocol": {
            "device": args.device,
            "warmup": args.warmup,
            "repeat": args.repeat,
            "repeat_timing": args.repeat_timing,
            "pipe_utilization": args.pipe_utilization,
            "accuracy_level": args.accuracy_level,
            "production_model": args.production_model,
        },
        "pgo": False,
        "tools": tool_fingerprints(),
        "samples": [],
    }
    if getattr(args, "export_indirect_load_model", False):
        manifest["protocol"]["export_indirect_load_model"] = True
    args.output.mkdir(parents=True, exist_ok=True)
    lock_directory = Path(os.getenv("TMPDIR", "/tmp"))
    with (lock_directory / f"autofuse_indirect_load_device_{args.device}.lock").open(
        "a"
    ) as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest_path = args.output / "manifest.json"
        if manifest_path.exists():
            if not args.resume:
                raise ValueError("output already contains a manifest")
            prior = read_evidence(args)
            if {**prior, "samples": []} != manifest:
                raise ValueError("collection inputs or tools changed")
            manifest = prior
        done = {
            row["case"]["id"]
            for row in manifest["samples"]
            if row["status"] == "sampled"
        }
        for case in cases:
            if case["id"] in done:
                continue
            directory = args.output / case["id"]
            # Keep artifacts from a previous interrupted attempt.
            while directory.exists():
                directory = directory.with_name(directory.name + "_retry")
            result = run_candidate(args, case, profile, directory)
            for index, row in enumerate(manifest["samples"]):
                if row["case"]["id"] == case["id"]:
                    result["previous_attempts"] = [
                        *row.get("previous_attempts", []),
                        {
                            key: value
                            for key, value in row.items()
                            if key != "previous_attempts"
                        },
                    ]
                    manifest["samples"][index] = result
                    break
            else:
                manifest["samples"].append(result)
            write_json(manifest_path, manifest)
            print(f"{case['id']} {result['status']}", flush=True)
    return 0 if all(row["status"] == "sampled" for row in manifest["samples"]) else 1


def cycle_pair(lhs, rhs, lhs_blocks, rhs_blocks, lhs_cycles, rhs_cycles):
    """Measured difference and A/A noise in AIV cycles per block, or None when unavailable.

    Ranking uses the model's own unit whenever both replays carry the AIV counter at equal block
    counts; device latency stays as the fallback.
    """
    if (
        not lhs_cycles
        or not rhs_cycles
        or len(lhs_cycles) < 2
        or len(rhs_cycles) < 2
        or lhs_blocks <= 0
        or lhs_blocks != rhs_blocks
        or any(
            not math.isfinite(value) or value <= 0
            for value in (*lhs_cycles, *rhs_cycles)
        )
    ):
        return None

    def noise(values):
        median = statistics.median(values)
        return percentile([abs(value - median) for value in values], 0.95) / lhs_blocks

    return (
        statistics.median(lhs_cycles) - statistics.median(rhs_cycles)
    ) / lhs_blocks, max(noise(lhs_cycles), noise(rhs_cycles))


def percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    lower, upper = math.floor(position), math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def read_manifest(root):
    manifest = json.loads((root / "manifest.json").read_text())
    ids = set()
    for row in manifest["samples"]:
        case_id = row["case"]["id"]
        if case_id in ids:
            raise ValueError(f"duplicate evidence for {case_id}")
        ids.add(case_id)
        if row["status"] != "sampled":
            continue
        for filename, expected in row["artifacts"].items():
            path = (root / filename).resolve()
            if not path.is_relative_to(root) or digest(path) != expected:
                raise ValueError(
                    f"invalid artifact fingerprint for {row['case']['id']}: {filename}"
                )
    return manifest


def read_evidence(args):
    manifest = read_manifest(args.output)
    if (
        manifest["cases_sha256"] != digest(args.cases)
        or manifest["profile_sha256"] != digest(args.profile)
        or manifest["pgo"] is not False
    ):
        raise ValueError("manifest does not match the frozen inputs or PGO setting")
    return manifest


def compare_runs(args, cases):
    """Pair independent runs using frozen input, device and measurement protocol."""
    current = read_evidence(args)
    baseline = read_manifest(args.baseline_output)
    for field in ("profile_sha256", "pgo"):
        if current[field] != baseline[field]:
            raise ValueError(f"comparison runs disagree on {field}")
    for field in ("device", "warmup", "repeat", "repeat_timing", "pipe_utilization"):
        if current["protocol"][field] != baseline["protocol"][field]:
            raise ValueError(f"comparison runs disagree on {field}")
    changed_tools = sorted(
        path
        for path in current["tools"].keys() | baseline["tools"].keys()
        if current["tools"].get(path) != baseline["tools"].get(path)
    )
    previous = defaultdict(list)
    for sample in baseline["samples"]:
        if sample["status"] == "sampled" and "api_repeats" not in sample["case"]:
            previous[pair_identity(sample)].append(sample)
    pairs = []
    for sample in current["samples"]:
        row = {"id": sample["case"]["id"], "status": sample["status"]}
        pairs.append(row)
        if sample["status"] != "sampled" or "api_repeats" in sample["case"]:
            continue
        matches = previous[pair_identity(sample)]
        if len(matches) > 1:
            matches = [
                match
                for match in matches
                if match["case"]["id"] == sample["case"]["id"]
            ]
        if len(matches) != 1:
            row["status"] = "ambiguous_baseline" if matches else "missing_baseline"
            continue
        reference = matches[0]
        old_duration, new_duration = reference["p50_us"], sample["p50_us"]
        pair = cycle_pair(
            reference,
            sample,
            reference["dispatch"]["block_dim"],
            sample["dispatch"]["block_dim"],
            (reference.get("pipe_utilization") or {}).get("aiv_total_cycles"),
            (sample.get("pipe_utilization") or {}).get("aiv_total_cycles"),
        )
        pair_items = (reference, sample)
        paired_deltas = [item.get("paired_timing_delta_us", []) for item in pair_items]
        valid_pairs = all(
            len(values) >= 2
            and all(math.isfinite(value) and value >= 0 for value in values)
            for values in paired_deltas
        )
        deltas = (
            [percentile(values, 0.95) for values in paired_deltas]
            if valid_pairs
            else []
        )
        latency_noise = (
            args.noise_us if args.noise_us is not None else max(deltas, default=None)
        )
        # Default-kernel acceptance uses independently repeated latency, not within-run counter spread.
        # Diagnostic comparisons may still use AIV cycles per block at equal block counts.
        if pair is not None and not args.default_regression:
            difference, noise, unit = pair[0], pair[1], "cycles_per_block"
        else:
            difference, noise, unit = old_duration - new_duration, latency_noise, "us"
        verdict = "unknown" if noise is None else "within_noise"
        if noise is not None and abs(difference) > noise:
            verdict = "faster" if difference > 0 else "slower"
        changes = execution_changes(reference, sample)
        row.update(
            status="paired",
            baseline_id=reference["case"]["id"],
            baseline_template=reference["case"]["template"],
            baseline_forced=reference["case"]["result"] is not None,
            forced=sample["case"]["result"] is not None,
            baseline_dispatch=reference["dispatch"],
            current_dispatch=sample["dispatch"],
            baseline_p50_us=old_duration,
            current_p50_us=new_duration,
            baseline_p95_us=reference["p95_us"],
            current_p95_us=sample["p95_us"],
            speedup=old_duration / new_duration,
            aa_p95_noise_us=latency_noise,
            verdict_unit=unit,
            measured_difference=difference,
            noise=noise,
            verdict=verdict,
            execution_changes=changes,
            baseline_estimate_cycles=reference.get("production_model_cycles"),
            current_estimate_cycles=sample.get("production_model_cycles"),
            requires_measurement=bool(changes or changed_tools),
        )
    complete = has_complete_evidence(current, cases) and all(
        row["status"] == "paired" for row in pairs
    )
    regressions = [
        row["id"]
        for row in pairs
        if row["status"] == "paired" and row["verdict"] == "slower"
    ]
    write_json(
        args.output / "comparison.json",
        {
            "baseline_manifest_sha256": digest(args.baseline_output / "manifest.json"),
            "current_manifest_sha256": digest(args.output / "manifest.json"),
            "changed_tools": changed_tools,
            "default_regression": args.default_regression,
            "slower_ids": regressions,
            "pairs": pairs,
        },
    )
    if not complete:
        return 1
    if args.default_regression:
        # Release gate: only two no-force defaults of the same input are comparable, and any
        # slowdown beyond the paired A/A noise must be re-measured before the default may ship.
        if any(
            row.get("forced")
            or row.get("baseline_forced")
            or row.get("baseline_template") != "default"
            for row in pairs
        ):
            return 1
        return (
            1
            if regressions or any(row.get("verdict") == "unknown" for row in pairs)
            else 0
        )
    return 0


def execution_changes(baseline, current):
    """Compare candidate/tiling identity and the generated device program."""
    changes = []
    if baseline["dispatch"] != current["dispatch"]:
        changes.append("dispatch")
    artifacts = {
        "tiling.active",
        "tiling.bin",
        "device_impl.cpp",
        "host_impl.cpp",
        "kernel_module.so",
    }
    fingerprints = [
        {
            Path(name).name: sha
            for name, sha in sample["artifacts"].items()
            if Path(name).name in artifacts
        }
        for sample in (baseline, current)
    ]
    changes.extend(
        name
        for name in sorted(artifacts)
        if fingerprints[0].get(name) != fingerprints[1].get(name)
    )
    return changes


def pair_identity(row):
    case = row["case"]
    layout = (
        tuple(case.get("source_shape", ())),
        tuple(case.get("index_shape", ())),
        case.get("graph_mode", "gather"),
        case.get("source_pitch"),
        case.get("distribution") == "negative_mixed",
        json.dumps(case.get("runtime_sizes"), sort_keys=True, separators=(",", ":")),
    )
    return (
        input_identity(row),
        layout,
        case["axis"],
        case["dtype"],
        case["index_dtype"],
        case.get("aiv_budget"),
    )


def has_complete_evidence(manifest, cases):
    return {
        row["case"]["id"]: row["case"]
        for row in manifest["samples"]
        if row["status"] == "sampled"
    } == {case["id"]: case for case in cases}


def calibration_domain(row):
    case = row["case"]
    dispatch = row["dispatch"]
    calls = tuple(call for group in dispatch["groups"] for call in group["calls"])
    return (
        calls,
        case["axis"],
        case["dtype"],
        case["index_dtype"],
        case["distribution"],
        dispatch["block_dim"],
        len(dispatch["groups"]),
    )


def workload(row):
    # Whole-kernel diagnostic. The symbolic per-call ATT model requires independently
    # measured instructions, copy work and launches instead of these regression inputs.
    case = row["case"]
    if row["dispatch"]["template"] == "sk":
        return math.prod(case["source_shape"])
    return math.prod(case["index_shape"])


def fit_nonnegative_line(points):
    xs, ys = zip(*points)
    mean_x, mean_y = statistics.mean(xs), statistics.mean(ys)
    variance = sum((x - mean_x) ** 2 for x in xs)
    slope = sum((x - mean_x) * (y - mean_y) for x, y in points) / variance
    intercept = mean_y - slope * mean_x
    # The constrained optimum is either the unconstrained solution or on an axis.
    candidates = [
        (mean_y, 0.0),
        (0.0, sum(x * y for x, y in points) / sum(x * x for x in xs)),
    ]
    if intercept >= 0 and slope >= 0:
        candidates.append((intercept, slope))
    return min(
        candidates,
        key=lambda fit: sum((fit[0] + fit[1] * x - y) ** 2 for x, y in points),
    )


def fit_metric(rows, get_samples):
    points = [(workload(row), statistics.median(get_samples(row))) for row in rows]
    low, high = min(x for x, _ in points), max(x for x, _ in points)
    if low == high or len({row["case"]["family"] for row in rows}) < 2:
        return None
    intercept, slope = fit_nonnegative_line(points)
    error = max(abs(intercept + slope * x - y) for x, y in points)
    return {
        "input_range": [low, high],
        "intercept": intercept,
        "slope": slope,
        "max_train_abs_error": error,
        "train_ids": [row["case"]["id"] for row in rows],
    }


SIMT_STAGE_TAG = re.compile(
    r"IndirectLoadSimtCaseTag<static_cast<AscendC::IndirectLoadSimtCase>\((\d)\), (uint32_t|uint64_t), (\d+), (\d+),"
)


def stage_group_key(
    dtype, index_dtype, offset, case, rank, axis, call="IndirectLoadSimt"
):
    suffix = "" if call == "IndirectLoadSimt" else f"/{call}"
    return f"{dtype}/{index_dtype}/{offset}/case{case}/rank{rank}axis{axis}{suffix}"


def fixed_simt_stage_points(rows, root):
    """Extract cycles for single-call static dense 2D inner-axis SIMT fixtures.

    Coefficients are fitted per (value dtype, index dtype, offset width, static addressing case)
    group because the payload, index and output byte widths and the address arithmetic all
    change with those inputs.
    """
    for row in rows:
        if row["status"] != "sampled":
            continue
        case, dispatch = row["case"], row["dispatch"]
        groups = dispatch["groups"]
        # The fused VF (multi-gather) emits one IndirectLoadSimtFused call; it is fitted separately.
        if (
            len(groups) != 1
            or groups[0]["calls"]
            not in (["IndirectLoadSimt"], ["IndirectLoadSimtFused"])
            or dispatch["workspace_bytes"] != 0
        ):
            continue
        cycles = row.get("pipe_utilization", {}).get("aiv_total_cycles")
        if not cycles:
            continue
        active = next(
            root / path
            for path in row["artifacts"]
            if Path(path).name == "tiling.active"
        )
        device = active.with_name("device_impl.cpp").read_text(encoding="utf-8")
        body = group_functions(device)[groups[0]["function"]]
        tag = SIMT_STAGE_TAG.search(body)
        if tag is None:
            continue
        match = re.search(
            r"(?m)^0\.indirect_load_outerTb_size (\d+)$",
            active.read_text(encoding="utf-8"),
        )
        if match is None:
            continue
        elements = int(match[1])
        blocks = dispatch["block_dim"]
        if (
            elements > 0
            and math.ceil(math.prod(case["index_shape"]) / elements) == blocks
        ):
            median_cycles = statistics.median(cycles)
            yield {
                "id": case["id"],
                "family": case["family"],
                "split": case["split"],
                "distribution": case["distribution"],
                "block_dim": blocks,
                "elements": elements,
                "group": stage_group_key(
                    case["dtype"],
                    case["index_dtype"],
                    tag.group(2),
                    tag.group(1),
                    tag.group(3),
                    tag.group(4),
                    groups[0]["calls"][0],
                ),
                "cycles_per_block": median_cycles / blocks,
                "cycles": list(cycles),
                "p50_us": row["p50_us"],
                "aa_p95_us": percentile(row["paired_timing_delta_us"], 0.95)
                if row.get("paired_timing_delta_us")
                else None,
            }


def fit_simt_identity_stage(rows, root):
    points = list(fixed_simt_stage_points(rows, root))
    groups = {}
    for group in sorted({point["group"] for point in points}):
        members = [point for point in points if point["group"] == group]
        fit = fit_simt_stage_group(members)
        if fit is not None:
            groups[group] = fit
    return {"groups": groups, "points": points} if groups else None


def fit_simt_stage_group(points):
    train = [point for point in points if point["split"] == "train"]
    if len({point["elements"] for point in train}) < 3:
        return None
    blocks = [point["block_dim"] for point in train]
    elements = [point["elements"] for point in train]
    cycles = [point["cycles_per_block"] for point in train]
    mean_blocks, mean_elements, mean_cycles = map(
        statistics.mean, (blocks, elements, cycles)
    )
    centered_blocks = [value - mean_blocks for value in blocks]
    centered_elements = [value - mean_elements for value in elements]
    centered_cycles = [value - mean_cycles for value in cycles]
    block_var = sum(value * value for value in centered_blocks)
    element_var = sum(value * value for value in centered_elements)
    block_element_cov = sum(b * n for b, n in zip(centered_blocks, centered_elements))
    block_cycle_cov = sum(b * y for b, y in zip(centered_blocks, centered_cycles))
    element_cycle_cov = sum(n * y for n, y in zip(centered_elements, centered_cycles))
    intercept, slope = fit_nonnegative_line(list(zip(elements, cycles)))
    fits = [(intercept, slope, 0.0)]
    determinant = block_var * element_var - block_element_cov**2
    if determinant > 0.0:
        slope = (
            block_var * element_cycle_cov - block_element_cov * block_cycle_cov
        ) / determinant
        core_cost = (
            element_var * block_cycle_cov - block_element_cov * element_cycle_cov
        ) / determinant
        intercept = mean_cycles - slope * mean_elements - core_cost * mean_blocks
        if min(intercept, slope, core_cost) >= 0.0:
            fits.append((intercept, slope, core_cost))

    def squared_error(fit):
        intercept, slope, core_cost = fit
        return sum(
            (intercept + slope * n + core_cost * b - y) ** 2
            for n, b, y in zip(elements, blocks, cycles)
        )

    intercept, slope, core_cost = min(fits, key=squared_error)
    for point in points:
        point["estimated_cycles"] = (
            intercept + slope * point["elements"] + core_cost * point["block_dim"]
        )
        point["residual_cycles"] = point["cycles_per_block"] - point["estimated_cycles"]
    return {
        "intercept_cycles": intercept,
        "cycles_per_element": slope,
        "cycles_per_active_block": core_cost,
        "train_max_abs_residual_cycles": max(
            abs(point["residual_cycles"]) for point in train
        ),
    }


def replayed_row_calls(row, root):
    """Recognize the single-core row-loop fixture from its executed tiling and source."""
    case = row["case"]
    if case["axis"] != 1 or case["source_shape"][0] != case["index_shape"][0]:
        return None
    groups = [group for group in row["dispatch"]["groups"] if group["calls"]]
    if len(groups) != 1 or len(groups[0]["calls"]) != 1:
        return None
    group = groups[0]
    active = next(
        root / path for path in row["artifacts"] if Path(path).name == "tiling.active"
    )
    fields = dict(
        line.split(maxsplit=1)
        for line in active.read_text(encoding="utf-8").splitlines()
    )
    prefix = str(group["group"]) + "."
    rows = case["index_shape"][0]
    if fields.get(prefix + "block_dim") != "1" or fields.get(
        prefix + "z0Tb_size"
    ) != str(rows):
        return None
    device = active.with_name("device_impl.cpp").read_text(encoding="utf-8")
    body = group_functions(device)[group["function"]]
    if (
        "for (int z0Tb = 0; z0Tb < z0Tb_loop_size;" not in body
        or "z0T * 1 + z0t" not in body
    ):
        return None
    return rows


def fit_api_repetition(rows, root):
    """Isolate the API contribution while holding the generated graph and tiling fixed."""
    pairs = defaultdict(list)
    for row in rows:
        case = row["case"]
        if (
            row["status"] != "sampled"
            or "api_repeats" not in case
            or "api_repeat_mode" in case
        ):
            continue
        excluded = {"id", "api_repeats"}
        candidate = {key: val for key, val in case.items() if key not in excluded}
        frozen = {
            Path(name).name: value
            for name, value in row["artifacts"].items()
            if Path(name).name in {"input_0.bin", "input_1.bin", "tiling.active"}
        }
        identity = json.dumps((candidate, row["dispatch"], frozen), sort_keys=True)
        pairs[identity].append(row)
    results = []
    for rows in pairs.values():
        if len({row["case"]["api_repeats"] for row in rows}) < 3:
            continue
        counters = sorted(
            set.intersection(*(set(row.get("pipe_utilization", {})) for row in rows))
        )
        metrics = {"device_duration_us": lambda row: row["samples_us"]}
        for counter in counters:
            metrics[counter] = lambda row, key=counter: row["pipe_utilization"][key]
        models = {}
        for metric, samples in metrics.items():
            points = [
                (row["case"]["api_repeats"], statistics.median(samples(row)))
                for row in rows
            ]
            intercept, slope = fit_nonnegative_line(points)
            models[metric] = {
                "intercept": intercept,
                "increment_per_extra_repetition": slope,
                "max_abs_residual": max(
                    abs(intercept + slope * x - y) for x, y in points
                ),
            }
        row_calls = [replayed_row_calls(row, root) for row in rows]
        calls_per_repetition = (
            row_calls[0] if all(count == row_calls[0] for count in row_calls) else None
        )
        if calls_per_repetition:
            for model in models.values():
                model["increment_per_call"] = (
                    model["increment_per_extra_repetition"] / calls_per_repetition
                )
        results.append(
            {
                "calls_per_repetition": calls_per_repetition,
                "sample_ids": [row["case"]["id"] for row in rows],
                "split": rows[0]["case"]["split"],
                "calls": rows[0]["dispatch"]["groups"],
                "scope": "fixed_tiling_repetition_with_barrier",
                "models": models,
            }
        )
    return results


def fit_restored_gather(rows, root):
    pairs = defaultdict(dict)
    for row in rows:
        mode = row["case"].get("api_repeat_mode")
        if row["status"] != "sampled" or mode not in {"restore", "restore_control"}:
            continue
        frozen = tuple(
            sorted(
                (Path(name).name, digest)
                for name, digest in row["artifacts"].items()
                if Path(name).name in {"input_0.bin", "input_1.bin", "tiling.active"}
            )
        )
        key = pair_identity(row), row["case"]["api_repeats"], frozen
        if mode in pairs[key]:
            raise ValueError(f"duplicate restoration sample for {row['case']['id']}")
        pairs[key][mode] = row
    results = []
    for (_, repeats, _), modes in pairs.items():
        if len(modes) != 2:
            continue
        restored, control = modes["restore"], modes["restore_control"]
        if restored["dispatch"] != control["dispatch"]:
            raise ValueError(
                "Gather API restoration pairs dispatched different candidates"
            )
        increment = (restored["p50_us"] - control["p50_us"]) / (repeats - 1)
        counters = {}
        for counter in (
            restored.get("pipe_utilization", {}).keys()
            & control.get("pipe_utilization", {}).keys()
        ):
            measured = statistics.median(restored["pipe_utilization"][counter])
            baseline = statistics.median(control["pipe_utilization"][counter])
            counters[counter] = (measured - baseline) / (repeats - 1)
        row_calls = replayed_row_calls(restored, root)
        normalized = {}
        if row_calls is not None and row_calls == replayed_row_calls(control, root):
            normalized = {
                "calls_per_repetition": row_calls,
                "increment_per_call_us": increment / row_calls,
                "counter_increment_per_call": {
                    key: value / row_calls for key, value in counters.items()
                },
            }
        results.append(
            {
                "sample_id": restored["case"]["id"],
                "control_id": control["case"]["id"],
                "repeats": repeats,
                "split": restored["case"]["split"],
                "scope": "restored_index_with_matched_copy_and_barriers",
                "increment_us": increment,
                "counter_increment": counters,
                **normalized,
            }
        )
    return results


def fit_barrier_control(rows, root):
    """Report matched whole-call increments; counters are diagnostics, not exclusive pipe costs."""
    pairs = defaultdict(dict)
    for row in rows:
        mode = row["case"].get("api_repeat_mode")
        if row["status"] != "sampled" or mode not in {"barrier", "barrier_control"}:
            continue
        frozen = tuple(
            sorted(
                (Path(name).name, value)
                for name, value in row["artifacts"].items()
                if Path(name).name in {"input_0.bin", "input_1.bin", "tiling.active"}
            )
        )
        if len(frozen) != 3:
            raise ValueError(f"missing frozen inputs or tiling for {row['case']['id']}")
        logical_case = {
            key: value
            for key, value in row["case"].items()
            if key not in {"id", "api_repeat_mode"}
        }
        key = (
            json.dumps(logical_case, sort_keys=True),
            row["case"]["api_repeats"],
            frozen,
            json.dumps(row["dispatch"], sort_keys=True),
        )
        if mode in pairs[key]:
            raise ValueError(
                f"duplicate barrier control sample for {row['case']['id']}"
            )
        pairs[key][mode] = row
    results = []
    for (_, repeats, _, _), modes in pairs.items():
        if set(modes) != {"barrier", "barrier_control"}:
            raise ValueError(
                "barrier control sample lacks a matching input, tiling and dispatch"
            )
        measured, control = modes["barrier"], modes["barrier_control"]
        if (
            not measured.get("pipe_utilization")
            or measured["pipe_utilization"].keys()
            != control.get("pipe_utilization", {}).keys()
        ):
            raise ValueError("barrier control samples require matching pipe counters")
        counters = {
            key: (
                statistics.median(measured["pipe_utilization"][key])
                - statistics.median(control["pipe_utilization"][key])
            )
            / (repeats - 1)
            for key in measured.get("pipe_utilization", {}).keys()
            & control.get("pipe_utilization", {}).keys()
        }
        row_calls = replayed_row_calls(measured, root)
        if row_calls != replayed_row_calls(control, root):
            raise ValueError("matched barrier samples have different row-call counts")
        results.append(
            {
                "sample_id": measured["case"]["id"],
                "control_id": control["case"]["id"],
                "split": measured["case"]["split"],
                "repeats": repeats,
                "scope": "whole_call_with_matched_vector_barriers",
                "increment_us": (measured["p50_us"] - control["p50_us"])
                / (repeats - 1),
                "counter_increment": counters,
                "calls_per_repetition": row_calls,
            }
        )
    return results


def fit(args, cases):
    manifest = read_evidence(args)
    domains = defaultdict(list)
    for row in manifest["samples"]:
        if (
            row["status"] == "sampled"
            and row["case"]["split"] == "train"
            and row["case"]["result"] is not None
            and "api_repeats" not in row["case"]
        ):
            domains[calibration_domain(row)].append(row)
    fits = []
    for domain, rows in sorted(domains.items()):
        timing = fit_metric(rows, lambda row: row["samples_us"])
        if timing is None:
            continue
        pipe_rows = [
            row
            for row in rows
            if row.get("pipe_utilization") and row["dispatch"]["block_dim"] == 1
        ]
        pipe_fits = {}
        if pipe_rows:
            common_counters = set.intersection(
                *(set(row["pipe_utilization"]) for row in pipe_rows)
            )
            for counter in sorted(common_counters - {"Task Duration(us)"}):
                metric = fit_metric(
                    pipe_rows, lambda row: row["pipe_utilization"][counter]
                )
                if metric is not None:
                    pipe_fits[counter] = metric
        fits.append(
            {
                "domain": domain,
                "input_range": timing["input_range"],
                "intercept_us": timing["intercept"],
                "slope_us": timing["slope"],
                "max_train_abs_error_us": timing["max_train_abs_error"],
                "train_ids": timing["train_ids"],
                "single_core_counter_diagnostics": pipe_fits,
            }
        )
    api_repetition = fit_api_repetition(manifest["samples"], args.output)
    fit_report = {
        "manifest_sha256": digest(args.output / "manifest.json"),
        "scope": "whole_kernel_diagnostic",
        "models": fits,
        "simt_identity_stage": fit_simt_identity_stage(
            manifest["samples"], args.output
        ),
        "api_repetition": api_repetition,
        "restored_gather": fit_restored_gather(manifest["samples"], args.output),
        "barrier_control": fit_barrier_control(manifest["samples"], args.output),
    }
    write_json(args.output / "fit.json", fit_report)
    has_model = bool(
        fits
        or api_repetition
        or fit_report["restored_gather"]
        or fit_report["barrier_control"]
        or fit_report["simt_identity_stage"]
    )
    return 0 if has_model and has_complete_evidence(manifest, cases) else 1


def input_identity(row):
    identity = sorted(
        (Path(path).name, value)
        for path, value in row["artifacts"].items()
        if re.fullmatch(r"input_[0-9]+\.bin", Path(path).name)
    )
    names = [name for name, _ in identity]
    if (
        not {"input_0.bin", "input_1.bin"}.issubset(names)
        or len(names) != len(set(names))
        or (
            row["case"].get("graph_mode") == "multi_gather"
            and "input_2.bin" not in names
        )
    ):
        raise ValueError("missing or ambiguous input artifacts")
    return row["case"]["family"], tuple(identity)


def verify_simt_stage(args, cases, manifest, stage):
    holdout = [point for point in stage["points"] if point["split"] == "holdout"]
    sampled = {
        sample["case"]["id"]: sample
        for sample in manifest["samples"]
        if sample["status"] == "sampled"
    }
    by_input = defaultdict(list)
    for point in holdout:
        by_input[input_identity(sampled[point["id"]])].append(point)
    ranking = defaultdict(int)
    for group in by_input.values():
        for lhs, rhs in combinations(group, 2):
            pair = (
                cycle_pair(
                    lhs,
                    rhs,
                    lhs["block_dim"],
                    rhs["block_dim"],
                    lhs.get("cycles"),
                    rhs.get("cycles"),
                )
                if lhs.get("cycles") and rhs.get("cycles")
                else None
            )
            if pair is not None:
                measured_diff, noise = pair
                ranking["ranked_in_cycles"] += 1
            else:
                noise = args.noise_us
                if noise is None:
                    bounds = [point["aa_p95_us"] for point in (lhs, rhs)]
                    if any(bound is None for bound in bounds):
                        ranking["missing_noise"] += 1
                        continue
                    noise = max(bounds)
                measured_diff = lhs["p50_us"] - rhs["p50_us"]
            expected_diff = lhs["estimated_cycles"] - rhs["estimated_cycles"]
            if abs(measured_diff) <= noise:
                ranking["within_noise"] += 1
            elif expected_diff == 0.0:
                ranking["tie"] += 1
            else:
                ranking[
                    "correct" if expected_diff * measured_diff > 0.0 else "wrong"
                ] += 1
    comparable = ranking["correct"] + ranking["wrong"] + ranking["tie"]
    accuracy = ranking["correct"] / comparable if comparable else None
    write_json(
        args.output / "verify.json",
        {
            "scope": "simt_identity_stage",
            "holdout": holdout,
            "calibration_changes": stage.get("calibration_changes", []),
            "holdout_abs_error_cycles_p95": percentile(
                [abs(point["residual_cycles"]) for point in holdout], 0.95
            ),
            "holdout_relative_error_p95": percentile(
                [
                    abs(point["residual_cycles"]) / point["cycles_per_block"]
                    for point in holdout
                ],
                0.95,
            ),
            "rank_accuracy": accuracy,
            "ranking": dict(ranking),
        },
    )
    expected = {case["id"] for case in cases if case["split"] == "holdout"}
    verified = {point["id"] for point in holdout}
    return (
        0
        if (
            has_complete_evidence(manifest, cases)
            and expected == verified
            and accuracy is not None
            and accuracy >= 0.9
            and not ranking["missing_noise"]
        )
        else 1
    )


def verify_production(args, cases):
    manifest = read_evidence(args)
    inputs = defaultdict(list)
    for row in manifest["samples"]:
        if row["status"] == "sampled" and row["case"]["split"] == "holdout":
            inputs[pair_identity(row)].append(row)
    accuracy_counts = defaultdict(int)
    results = []
    for rows in inputs.values():
        defaults = [row for row in rows if row["case"]["template"] == "default"]
        candidates = [row for row in rows if row["case"]["template"] != "default"]
        # Graphs such as fanout reject some templates at the Schedule stage; the candidate set must
        # cover the templates the case list declares for that graph, not all of TEMPLATES.
        expected = {case["template"] for case in cases if case["template"] != "default"}
        if (
            len(defaults) != 1
            or {row["dispatch"]["template"] for row in candidates} != expected
        ):
            continue
        (default,) = defaults
        fastest = min(candidates, key=lambda row: row["p50_us"])

        def cycles_per_block(row):
            cycles = (row.get("pipe_utilization") or {}).get("aiv_total_cycles")
            return (
                statistics.median(cycles) / row["dispatch"]["block_dim"]
                if cycles
                else None
            )

        # AIV cycles per block compare the kernels on the model's own unit at equal block counts;
        # device latency stays as the end-to-end reference.
        default_cycles, fastest_cycles = (
            cycles_per_block(default),
            cycles_per_block(fastest),
        )
        same_blocks = (
            default["dispatch"]["block_dim"] == fastest["dispatch"]["block_dim"]
        )
        results.append(
            {
                "default": default["case"]["id"],
                "fastest_measured": fastest["case"]["id"],
                "regret": max(0.0, default["p50_us"] / fastest["p50_us"] - 1),
                "regret_cycles": (
                    max(0.0, default_cycles / fastest_cycles - 1)
                    if same_blocks and default_cycles and fastest_cycles
                    else None
                ),
                "default_cycles_per_block": default_cycles,
                "fastest_cycles_per_block": fastest_cycles,
                "default_block_dim": default["dispatch"]["block_dim"],
                "fastest_block_dim": fastest["dispatch"]["block_dim"],
                "default_p50_us": default["p50_us"],
                "default_p95_us": default["p95_us"],
                "fastest_p50_us": fastest["p50_us"],
                "fastest_p95_us": fastest["p95_us"],
                "default_dispatch": default["dispatch"],
                "default_estimate": default.get("production_model_cycles"),
                "fixed_candidates": [
                    {
                        "id": row["case"]["id"],
                        "dispatch": row["dispatch"],
                        "p50_us": row["p50_us"],
                        "p95_us": row["p95_us"],
                        "estimate_cycles": row.get("production_model_cycles"),
                    }
                    for row in candidates
                ],
            }
        )
        for lhs, rhs in combinations(candidates, 2):
            pair = cycle_pair(
                lhs,
                rhs,
                lhs["dispatch"]["block_dim"],
                rhs["dispatch"]["block_dim"],
                (lhs.get("pipe_utilization") or {}).get("aiv_total_cycles"),
                (rhs.get("pipe_utilization") or {}).get("aiv_total_cycles"),
            )
            if pair is not None:
                measured, noise = pair
                accuracy_counts["ranked_in_cycles"] += 1
            else:
                noise = args.noise_us
                if noise is None:
                    deltas = [row.get("paired_timing_delta_us") for row in (lhs, rhs)]
                    if not all(deltas):
                        accuracy_counts["missing_noise"] += 1
                        continue
                    noise = max(percentile(delta, 0.95) for delta in deltas)
                measured = lhs["p50_us"] - rhs["p50_us"]
            if abs(measured) <= noise:
                accuracy_counts["within_noise"] += 1
                continue
            if any("production_model_cycles" not in row for row in (lhs, rhs)):
                accuracy_counts["missing_prediction"] += 1
                continue
            predicted = (
                lhs["production_model_cycles"]["estimate"]
                - rhs["production_model_cycles"]["estimate"]
            )
            verdict = (
                "tie"
                if predicted == 0
                else ("correct" if measured * predicted > 0 else "wrong")
            )
            accuracy_counts[verdict] += 1

    comparable = sum(
        accuracy_counts[key]
        for key in ("correct", "wrong", "tie", "missing_prediction")
    )
    accuracy = accuracy_counts["correct"] / comparable if comparable else None
    regret = percentile([row["regret"] for row in results], 0.95)
    regret_key = "regret_cycles"
    cycle_regrets = [row[regret_key] for row in results if row[regret_key] is not None]
    write_json(
        args.output / "production_verify.json",
        {
            "ranking": dict(accuracy_counts),
            "rank_accuracy": accuracy,
            "default_regret_p95": regret,
            "default_regret_cycles_p95": percentile(cycle_regrets, 0.95)
            if len(cycle_regrets) == len(results)
            else None,
            "default_comparisons": results,
        },
    )
    complete = (
        has_complete_evidence(manifest, cases)
        and results
        and len(results) == len(inputs)
        and all(
            "production_model_cycles" in row for rows in inputs.values() for row in rows
        )
        and not accuracy_counts["missing_noise"]
    )
    return (
        0
        if complete and accuracy is not None and accuracy >= 0.9 and regret <= 0.1
        else 1
    )


def verify(args, cases):
    manifest = read_evidence(args)
    calibration_root = args.calibration_output or args.output
    fitted = json.loads((calibration_root / "fit.json").read_text())
    if fitted["manifest_sha256"] != digest(calibration_root / "manifest.json"):
        raise ValueError("fit inputs changed")
    if args.calibration_output is not None:
        calibration = read_manifest(calibration_root)
        stage = fitted.get("simt_identity_stage")
        if not stage or any(
            case["split"] != "holdout" or case["template"] != "simt" for case in cases
        ):
            raise ValueError(
                "independent calibration currently supports SIMT holdout cases"
            )
        if calibration_root == args.output or any(
            calibration[key] != manifest[key] for key in ("profile_sha256", "pgo")
        ):
            raise ValueError(
                "independent verification requires a separate collection with the same device profile"
            )
        for key in ("device", "warmup", "repeat", "repeat_timing", "pipe_utilization"):
            if calibration["protocol"].get(key) != manifest["protocol"].get(key):
                raise ValueError(f"independent verification changed {key}")
        changed_tools = sorted(
            path
            for path in calibration["tools"].keys() | manifest["tools"].keys()
            if calibration["tools"].get(path) != manifest["tools"].get(path)
        )
        for path in changed_tools:
            if path.endswith(
                ("/msprof", "/bisheng", ".h", "/device_validation_runner")
            ):
                raise ValueError(f"independent verification changed {path}")
        train = {
            input_identity(sample)[1]
            for sample in calibration["samples"]
            if sample["status"] == "sampled" and sample["case"]["split"] == "train"
        }
        holdout = {
            input_identity(sample)[1]
            for sample in manifest["samples"]
            if sample["status"] == "sampled"
        }
        if train & holdout:
            raise ValueError("independent verification overlaps training")
        points = list(fixed_simt_stage_points(manifest["samples"], args.output))
        for point in points:
            fit = stage["groups"].get(point["group"])
            if fit is None:
                raise ValueError(f"no calibrated SIMT stage for {point['group']}")
            point["estimated_cycles"] = (
                fit["intercept_cycles"]
                + fit["cycles_per_element"] * point["elements"]
                + fit["cycles_per_active_block"] * point["block_dim"]
            )
            point["residual_cycles"] = (
                point["cycles_per_block"] - point["estimated_cycles"]
            )
        return verify_simt_stage(
            args,
            cases,
            manifest,
            {"points": points, "calibration_changes": changed_tools},
        )
    if all(case["template"] == "simt" for case in cases) and fitted.get(
        "simt_identity_stage"
    ):
        return verify_simt_stage(args, cases, manifest, fitted["simt_identity_stage"])
    domains = {
        (tuple(model["domain"][0]), *model["domain"][1:]): model
        for model in fitted["models"]
    }
    points = []
    by_input = defaultdict(list)
    for row in manifest["samples"]:
        case = row["case"]
        if case["split"] != "holdout" or "api_repeats" in case:
            continue
        info = {"id": case["id"], "status": row["status"]}
        points.append(info)
        if row["status"] != "sampled":
            continue
        actual = row["p50_us"]
        artifact_items = row["artifacts"].items()
        tiling_files = {Path(path).name: value for path, value in artifact_items}
        tiling = tiling_files["tiling.bin"]
        active_tiling = tiling_files.get("tiling.active", tiling)
        info.update(
            measured_us=actual,
            template=row["dispatch"]["template"],
            result=row["dispatch"]["result"],
            tiling_sha256=tiling,
            active_tiling_sha256=active_tiling,
        )
        by_input[pair_identity(row)].append((case["result"] is None, info))
        model = domains.get(calibration_domain(row))
        x = workload(row)
        if case["result"] is None:
            info["status"] = "production_default"
        elif (
            model is None or not model["input_range"][0] <= x <= model["input_range"][1]
        ):
            info["status"] = "outside_fit_domain"
        else:
            estimate = model["intercept_us"] + model["slope_us"] * x
            bound = model["max_train_abs_error_us"]
            info.update(
                prediction_us=estimate,
                fit_interval_us=[max(0.0, estimate - bound), estimate + bound],
                abs_error_us=abs(estimate - actual),
                relative_error=abs(estimate - actual) / actual,
            )
            counter_predictions = {}
            for counter, metric in model.get(
                "single_core_counter_diagnostics", {}
            ).items():
                if (
                    counter not in row.get("pipe_utilization", {})
                    or not metric["input_range"][0] <= x <= metric["input_range"][1]
                ):
                    continue
                prediction = metric["intercept"] + metric["slope"] * x
                measurement = statistics.median(row["pipe_utilization"][counter])
                counter_predictions[counter] = {
                    "prediction": prediction,
                    "measured": measurement,
                    "abs_error": abs(prediction - measurement),
                }
            if counter_predictions:
                info["single_core_counter_diagnostics"] = counter_predictions
    noise_us = args.noise_us
    if noise_us is None:
        paired = [
            percentile(row["paired_timing_delta_us"], 0.95)
            for row in manifest["samples"]
            if row["case"]["split"] == "train" and row.get("paired_timing_delta_us")
        ]
        if not paired:
            raise ValueError(
                "verification requires A/A timing replays or an explicit --noise-us"
            )
        noise_us = max(paired)
    ranking = defaultdict(int)
    comparisons = []
    for rows in by_input.values():
        defaults = [row for is_default, row in rows if is_default]
        if len(defaults) > 1:
            raise ValueError(f"duplicate production defaults for {defaults[0]['id']}")
        baseline = defaults[0] if defaults else None
        candidates = [row for is_default, row in rows if not is_default]
        if not candidates:
            continue
        oracle = min(candidates, key=lambda row: row["measured_us"])
        if baseline is not None:
            selection = {
                "default": baseline["id"],
                "fastest_measured": oracle["id"],
                "default_regret": max(
                    0.0, baseline["measured_us"] / oracle["measured_us"] - 1
                ),
            }
            equivalent = next(
                (
                    row
                    for row in candidates
                    if row["result"] == baseline["result"]
                    and row["active_tiling_sha256"] == baseline["active_tiling_sha256"]
                ),
                None,
            )
            if equivalent is not None and all(
                "fit_interval_us" in row for row in candidates
            ):
                lower = equivalent["fit_interval_us"][0]
                improvements = [
                    row
                    for row in candidates
                    if row["fit_interval_us"][1] + noise_us < lower
                ]
                selected = min(
                    improvements,
                    key=lambda row: row["fit_interval_us"][1],
                    default=equivalent,
                )
                selection.update(
                    offline_model_choice=selected["id"],
                    offline_regret=selected["measured_us"] / oracle["measured_us"] - 1,
                )
            else:
                selection["comparison_gap"] = (
                    "default_tiling_not_replayed"
                    if equivalent is None
                    else "missing_candidate_interval"
                )
            comparisons.append(selection)
        for lhs, rhs in combinations(candidates, 2):
            measured_diff = lhs["measured_us"] - rhs["measured_us"]
            if abs(measured_diff) <= noise_us:
                ranking["within_noise"] += 1
            elif "prediction_us" not in lhs or "prediction_us" not in rhs:
                ranking["missing_prediction"] += 1
            else:
                predicted_diff = lhs["prediction_us"] - rhs["prediction_us"]
                if abs(predicted_diff) <= noise_us:
                    ranking["tie"] += 1
                else:
                    ranking[
                        "correct" if predicted_diff * measured_diff > 0 else "wrong"
                    ] += 1
    comparable = (
        ranking["correct"]
        + ranking["wrong"]
        + ranking["tie"]
        + ranking["missing_prediction"]
    )
    offline_regret = percentile(
        [row["offline_regret"] for row in comparisons if "offline_regret" in row], 0.95
    )
    default_regret = percentile([row["default_regret"] for row in comparisons], 0.95)
    write_json(
        args.output / "verify.json",
        {
            "noise_us": noise_us,
            "holdout": points,
            "default_comparisons": comparisons,
            "ranking": dict(ranking),
            "rank_accuracy": ranking["correct"] / comparable if comparable else None,
            "abs_error_us_p95": percentile(
                [row["abs_error_us"] for row in points if "abs_error_us" in row], 0.95
            ),
            "relative_error_p95": percentile(
                [row["relative_error"] for row in points if "relative_error" in row],
                0.95,
            ),
            "default_regret_p95": default_regret,
            "offline_regret_p95": offline_regret,
        },
    )
    complete = (
        has_complete_evidence(manifest, cases)
        and points
        and comparable
        and comparisons
        and offline_regret is not None
        and default_regret is not None
        and all(row["status"] in {"sampled", "production_default"} for row in points)
        and all("offline_regret" in row for row in comparisons)
    )
    return (
        0
        if (
            complete
            and ranking["correct"] / comparable >= 0.9
            and offline_regret <= 0.1
            and default_regret <= 0.1
        )
        else 1
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cases", required=True, type=lambda value: Path(value).resolve()
    )
    parser.add_argument(
        "--profile", required=True, type=lambda value: Path(value).resolve()
    )
    parser.add_argument(
        "--output", required=True, type=lambda value: Path(value).resolve()
    )
    parser.add_argument(
        "--phase", required=True, choices=("collect", "fit", "verify", "compare")
    )
    parser.add_argument(
        "--production-model",
        action="store_true",
        help="verify the generated ATT result cost",
    )
    parser.add_argument(
        "--export-indirect-load-model",
        action="store_true",
        help="archive ATT experimental expressions beside the measured candidate",
    )
    parser.add_argument("--baseline-output", type=lambda value: Path(value).resolve())
    parser.add_argument(
        "--default-regression",
        action="store_true",
        help="compare phase: require no-force default pairs and fail on any slowdown",
    )
    parser.add_argument(
        "--calibration-output",
        type=lambda value: Path(value).resolve(),
        help="frozen SIMT fit for a separate holdout collection",
    )
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument(
        "--accuracy-level",
        type=int,
        choices=(0, 1),
        help="override ATT accuracy for ablation",
    )
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=20)
    parser.add_argument(
        "--resume", action="store_true", help="continue an interrupted collection"
    )
    parser.add_argument("--noise-us", type=float)
    parser.add_argument(
        "--repeat-timing",
        action="store_true",
        help="collect a second timing run for A/A",
    )
    parser.add_argument(
        "--pipe-utilization",
        action="store_true",
        help="replay separately with AIV counters",
    )
    args = parser.parse_args()
    invalid_noise = args.noise_us is not None and (
        not math.isfinite(args.noise_us) or args.noise_us < 0
    )
    if args.device < 0 or args.warmup < 0 or args.repeat < 1 or invalid_noise:
        parser.error("invalid device or sample counts")
    if args.phase == "compare" and args.baseline_output is None:
        parser.error("compare requires --baseline-output")
    if args.production_model and (
        args.phase not in {"collect", "verify"} or args.calibration_output is not None
    ):
        parser.error(
            "--production-model is available for collect and verify without SIMT calibration"
        )
    profile = json.loads(args.profile.read_text())
    cases = load_cases(args.cases, profile["max_shape_elements"])
    if args.phase == "collect":
        if any(case.get("graph_mode") == "embedding_rank2" for case in cases):
            expected = json.loads((MODEL / "ascend950.json").read_text())["ascir"][
                "platform"
            ]
            if profile.get("ascir", {}).get("platform") != expected:
                parser.error(
                    f"rank-2 embedding requires ASCIR platform {expected}; use {MODEL / 'ascend950.json'}"
                )
        sys.path.insert(0, str(DEVICE_ST))
        return collect(args, cases, profile)
    if args.phase == "compare":
        return compare_runs(args, cases)
    if args.phase == "fit":
        return fit(args, cases)
    return (
        verify_production(args, cases) if args.production_model else verify(args, cases)
    )


if __name__ == "__main__":
    raise SystemExit(main())
