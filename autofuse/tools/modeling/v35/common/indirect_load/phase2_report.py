#!/usr/bin/env python3
# ---------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ---------------------------------------------------------------------------------------------------------

"""Check frozen ATT scores against golden-checked IndirectLoad kernel replays."""

import argparse
import ast
import operator
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from run_bench import (
    digest,
    group_functions,
    has_complete_evidence,
    load_cases,
    pair_identity,
    percentile,
    read_evidence,
    write_json,
)


# ATT prints arithmetic and named conditional expressions. Resolve branches
# lazily so unavailable fields in an inactive branch cannot affect the score.
BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: math.fmod,
}
COMPARE = {
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}


def att_ceiling(value):
    integer = math.trunc(value)
    return integer if abs(integer - value) < 1e-8 else integer + 1


FUNCTIONS = {
    "IsEqual": lambda a, b: abs(a - b) < 1e-8,
    "Rational": operator.truediv,
    "Min": min,
    "Max": max,
    "Mod": math.fmod,
    "Ceiling": att_ceiling,
    "Floor": math.trunc,
    "Abs": abs,
}


def evaluate_pipes(record, values):
    values = values.copy()
    resolving = set()

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.Name):
            name = node.id
            if name not in values:
                if name in resolving or name not in record["variables"]:
                    raise ValueError(f"unresolved ATT symbol {name}")
                resolving.add(name)
                values[name] = evaluate(record["variables"][name])
                resolving.remove(name)
            return values[name]
        if isinstance(node, ast.BinOp) and type(node.op) in BINARY:
            return BINARY[type(node.op)](visit(node.left), visit(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -visit(node.operand)
        if (
            isinstance(node, ast.Compare)
            and len(node.ops) == 1
            and type(node.ops[0]) in COMPARE
        ):
            return COMPARE[type(node.ops[0])](
                visit(node.left), visit(node.comparators[0])
            )
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and not node.keywords
        ):
            name = node.func.id
            if name == "TernaryOp" and len(node.args) == 3:
                cond, yes, no = node.args
                return visit(yes if visit(cond) else no)
            if name in FUNCTIONS:
                return FUNCTIONS[name](*(visit(arg) for arg in node.args))
        raise ValueError(f"unsupported ATT expression {ast.dump(node)}")

    def evaluate(text):
        return visit(ast.parse(text, mode="eval").body)

    pipes = {
        pipe: evaluate(record["pipes"].get(pipe, "0"))
        for pipe in ("AIV_MTE2", "AIV_VEC", "AIV_MTE3")
    }
    if set(record["pipes"]) - pipes.keys():
        raise ValueError("unexpected additional pipe on AIV candidate")
    return pipes, evaluate(record["head"])


def emitted_branch(dispatch, group, case, body, record):
    calls = set(group["calls"])
    simd_calls = {
        "IndirectLoadSimdGatherApi": "GatherApi",
        "IndirectLoadSimd": "RegisterGather",
    }
    rank = len(case["index_shape"])
    esmm_calls = {
        "IndirectLoadSimtEmbeddingBagRows",
        "IndirectLoadSimtEmbeddingBagRowsNegative",
    }
    if dispatch["template"] == "simt" and len(calls) == 1 and calls <= esmm_calls:
        call = next(iter(calls))
        if case.get("graph_mode") != "embedding_bag" or f"AscendC::{call}<" not in body:
            raise ValueError("unverified embedding-bag body")
        return f"{call}/{case['index_dtype']}", 3
    if dispatch["template"] == "simt" and calls == {"IndirectLoadSimt"}:
        match = re.search(
            r"using IndirectLoadSimtCase = AscendC::IndirectLoadSimtCaseTag<"
            r"static_cast<AscendC::IndirectLoadSimtCase>\((\d+)\),\s*"
            r"(uint32_t|uint64_t),\s*(\d+),\s*(-?\d+),",
            body,
        )
        policies = {
            "0": "kStaticPowerOfTwo",
            "1": "kStaticInner",
            "2": "kStructuredMagic",
            "3": "kEmbedding",
            "4": "kRecursive",
            "5": "kStrided",
        }
        if match is None or match.group(1) not in policies:
            raise ValueError("unverified SIMT selector identity")
        policy, offset_width, rank, axis = (
            policies[match.group(1)],
            match.group(2),
            int(match.group(3)),
            int(match.group(4)),
        )
        if rank != len(case["index_shape"]) or axis != case["axis"]:
            raise ValueError("generated SIMT rank or axis differs from fixture")
        if policy == "kRecursive":
            raise ValueError("recursive SIMT branch remains fallback")
        invocations = re.findall(
            r"AscendC::IndirectLoadSimt<[^,\n]+,\s*[^,\n]+,\s*IndirectLoadSimtCase"
            r"(?:,\s*(true|false))?\s*>\s*\(",
            body,
        )
        if not invocations or len(set(invocations)) != 1:
            raise ValueError("missing or mixed SIMT negative-index arguments")
        negative = "negative" if invocations[0] == "true" else "nonnegative"
        return f"{policy}/{offset_width}/{case['index_dtype']}/{negative}", rank
    if (
        dispatch["template"] != "simd"
        or case["axis"] != 1
        or len(calls) != 1
        or not calls <= simd_calls.keys()
    ):
        raise ValueError("unverified emitted branch classification")
    if rank == 2:
        addressing = "last_axis"
    elif rank == 3 and case["index_shape"][-1] == case["source_shape"][-1] == 32:
        modes = set()
        for detail in record.get("indirect_load_details", ()):
            if not detail["title"].endswith("IndirectLoad SIMD dense address"):
                continue
            counts = {
                item["name"].removeprefix(
                    detail["title"].removesuffix(" IndirectLoad SIMD dense address")
                    + "_"
                ): item["expr"]
                for item in detail["items"]
            }
            positions = int(counts["position_vectors"])
            vectors = int(counts["indexed_vectors"])
            if positions <= 0 or not (positions == 1 or positions == vectors):
                raise ValueError("invalid SIMD address vector counts")
            modes.add("reuse" if positions < vectors else "dense_pow2")
        if len(modes) != 1:
            raise ValueError("missing or mixed SIMD address modes across emitted calls")
        addressing = next(iter(modes))
    else:
        raise ValueError("unverified emitted branch classification")
    call = next(iter(calls))
    emitted = re.findall(
        rf"AscendC::{call}<[^,]+, [^,]+, (\d+), (\d+)(?:, [^>]*)?>", body
    )
    tag = set(re.findall(r"IndirectLoadSimdFallback>\(([01])\), (true|false)>", body))
    wanted_fallback = "1" if call == "IndirectLoadSimdGatherApi" else "0"
    if (
        not emitted
        or set(emitted) != {(str(rank), str(case["axis"]))}
        or len(tag) != 1
        or next(iter(tag))[0] != wanted_fallback
    ):
        raise ValueError("generated SIMD rank, axis or fallback differs from fixture")
    if rank == 3:
        operands = re.findall(
            r"IndirectLoadSimdCase, 3>[^\n]+, \{(\d+), (\d+), 32\}, \{\d+, 32, 1\}\}",
            body,
        )
        if not operands or set(operands) != {
            (str(case["index_shape"][0]), str(case["index_shape"][1]))
        }:
            raise ValueError("unverified rank-3 SIMD operand layout")
    negative = "negative" if next(iter(tag))[1] == "true" else "nonnegative"
    branch = simd_calls[next(iter(calls))]
    branch = f"{branch}/{addressing}/{case['index_dtype']}/{negative}"
    return branch, rank


def embedding_mte_branch(case, group, body, device_source, record):
    tags = set(
        re.findall(
            r"IndirectLoadSimtCaseTag<static_cast<AscendC::IndirectLoadSimtCase>\(3\), "
            r"uint(?:32|64)_t, 2, 0, (\d+)ULL, \d+ULL, \d+ULL, \d+ULL, 0ULL, 0ULL>",
            body,
        )
    )
    instances = set(
        re.findall(
            r"AscendC::IndirectLoadSimt<[^,]+, (\w+)<true>, IndirectLoadSimtCase>", body
        )
    )
    details = [
        item
        for detail in record.get("indirect_load_details", [])
        if detail["title"].endswith("IndirectLoad aligned embedding rows")
        for item in detail["items"]
        if item["name"].endswith("_row_bytes")
    ]
    width = case["source_shape"][-1]
    dtype_size = {"float32": 4, "float16": 2, "bfloat16": 2}.get(case["dtype"], 0)
    row_bytes = width * dtype_size
    if (
        group["calls"] != ["IndirectLoadSimt"]
        or tags != {str(width)}
        or len(instances) != 1
        or len(details) != 1
        or details[0]["expr"] != str(row_bytes)
        or width <= 32
        or row_bytes <= 0
        or row_bytes % 32
    ):
        raise ValueError("unverified rank-2 embedding MTE emission")
    name = next(iter(instances))
    definitions = re.findall(
        rf"^struct {re.escape(name)} \{{\n(.*?)^}};", device_source, re.M | re.S
    )
    required = (
        "kSimtOutputIdentity = true;",
        "kSupportsAicoreIndex = true;",
        "kGmOutputCount = 1U;",
        "kUbOutputCount = 0U;",
    )
    if len(definitions) != 1 or not all(text in definitions[0] for text in required):
        raise ValueError("embedding MTE body is not a directly indexed identity output")
    return f"EmbeddingMteRows/{case['index_dtype']}/row{row_bytes}B", 2


def check_embedding_mte_activity(row):
    # A shape-eligible call can still reject MTE at runtime, e.g. on InitBuffer.
    # The whole-row identity fixture has no external data movers or fragment VF.
    counters = row.get("pipe_utilization", {})
    for pipe in ("aiv_mte2_time(us)", "aiv_mte3_time(us)", "aiv_vec_time(us)"):
        samples = counters.get(pipe, ())
        mover = pipe != "aiv_vec_time(us)"
        if len(samples) < 2 or any(
            not math.isfinite(x) or (x <= 0 if mover else x != 0) for x in samples
        ):
            raise ValueError(
                "runtime counters do not corroborate whole-row embedding MTE"
            )


def serialized_group_objective(host, result, group_scores):
    """Evaluate the serial objective emitted by ATT for this result."""
    objective = re.findall(
        rf"^inline bool GetScheduleResult{result}\([^\n]+\{{\n(.*?)^}}",
        host,
        re.M | re.S,
    )
    if len(objective) != 1:
        raise ValueError("no unique generated schedule-result objective")
    body = objective[0]
    call = (
        rf"AscGraph0ScheduleResult{result}G(\d+)::GetPerf"
        rf"\(graph0_result{result}_g\d+_tiling_data\)"
    )
    additions = re.findall(rf"^ +cur_perf (\+?=) {call};$", body, re.M)
    groups = [int(group) for _, group in additions]
    if (
        not additions
        or [op for op, _ in additions] != ["="] + ["+="] * (len(groups) - 1)
        or len(groups) != len(set(groups))
        or set(groups) != group_scores.keys()
        or re.search(r"conflict_flags|parallel_perf", body)
    ):
        raise ValueError("unsupported schedule group aggregation")

    def group_call(group):
        return f"AscGraph0ScheduleResult{result}G{group}::GetPerf(graph0_result{result}_g{group}_tiling_data)"

    edges = []
    for line in re.findall(r"^ +serialized_edge_base \+= (.*);$", body, re.M):
        operands = re.findall(call, line)
        if (
            len(operands) != 2
            or line != f"std::max({group_call(operands[0])}, {group_call(operands[1])})"
        ):
            raise ValueError("unsupported serialized edge expression")
        edges.append(tuple(map(int, operands)))
    penalty = re.findall(
        r"double serialized_edge_penalty = std::min\(([\d.]+), ([\d.]+) \* serialized_edge_base\);",
        body,
    )
    assignments = re.findall(r"^ +cur_perf (.*);$", body, re.M)
    expected = [f"{op} {group_call(group)}" for op, group in additions]
    if edges:
        expected.append("+= serialized_edge_penalty")
    if (
        assignments != expected
        or len(penalty) != bool(edges)
        or len(edges) != len(set(edges))
        or any(a == b or a not in groups or b not in groups for a, b in edges)
    ):
        raise ValueError("unsupported serialized edge penalty")
    if not edges:
        return 0.0
    cap, ratio = map(float, penalty[0])
    return min(
        cap, ratio * sum(max(group_scores[a], group_scores[b]) for a, b in edges)
    )


def read_candidate_score(root, row):
    """Bind each active group to the measured source and tiling."""
    dispatch = row["dispatch"]
    groups = dispatch["groups"]
    if not groups or len({group["group"] for group in groups}) != len(groups):
        raise ValueError("missing or duplicate active groups")
    wanted = {"tiling.active", "device_impl.cpp", "att-expression.jsonl"}
    if len(groups) > 1:
        wanted.add("host_impl.cpp")
    files = {
        Path(name).name: (root / name, checksum)
        for name, checksum in row["artifacts"].items()
        if Path(name).name in wanted
    }
    if files.keys() != wanted or any(
        digest(path) != checksum for path, checksum in files.values()
    ):
        raise ValueError("missing or modified ATT/replay artifacts")
    records = [
        json.loads(line)
        for line in files["att-expression.jsonl"][0].read_text().splitlines()
    ]
    header, *fields = files["tiling.active"][0].read_text().splitlines()
    label, *identity = header.split()
    if label != "result/blocks/workspace" or tuple(map(int, identity)) != (
        dispatch["result"],
        dispatch["block_dim"],
        dispatch["workspace_bytes"],
    ):
        raise ValueError("active tiling header differs from dispatch")
    tiling_values = dict((name, int(value)) for name, value in map(str.split, fields))
    if len(tiling_values) != len(fields):
        raise ValueError("duplicate active tiling fields")
    device_source = files["device_impl.cpp"][0].read_text()
    bodies = group_functions(device_source)
    group_terms = {}
    branches = []
    case = row["case"]
    for group in groups:
        number = group["group"]
        active = [
            r
            for r in records
            if (r["graph"], r["result"], r["group"], r["key"])
            == (0, dispatch["result"], number, group["key"])
        ]
        if len(active) != 1 or active[0].get("status") == "fallback":
            raise ValueError("no unique supported expression for the active candidate")
        prefix = f"{number}."
        prefix_length = len(prefix)
        tiling_items = tiling_values.items()
        values = {name: value for name, value in tiling_items if "." not in name}
        values.update(
            {
                name[prefix_length:]: value
                for name, value in tiling_values.items()
                if name.startswith(prefix)
            }
        )
        for name, value in case.get("runtime_sizes", {}).items():
            if name in values and values[name] != value:
                raise ValueError(f"runtime size {name} differs from active tiling")
            values[name] = value
        if values.get("tiling_key") != group["key"]:
            raise ValueError("active tiling key differs from dispatch")
        if group["calls"]:
            body = bodies.get(group["function"], "")
            if dispatch["template"] == "sk":
                if group["calls"] != ["IndirectLoadSk"]:
                    raise ValueError("unverified SK emission")
                rank, axis = len(case["index_shape"]), case["axis"]
                matches = set(
                    re.findall(
                        r"AscendC::IndirectLoadSk<[^,]+, [^,]+, (\d+), (\d+)>", body
                    )
                )
                descriptors = {
                    item["expr"]
                    for detail in active[0]["indirect_load_details"]
                    if detail["title"].endswith("IndirectLoad SK exact window")
                    for item in detail["items"]
                    if item["name"].endswith("_copy_descriptors")
                }
                if matches != {(str(rank), str(axis))} or len(descriptors) != 1:
                    raise ValueError("unverified SK axis or window geometry")
                descriptor = next(iter(descriptors))
                if not descriptor.isdecimal() or int(descriptor) <= 0:
                    raise ValueError("unresolved SK window count")
                branches.append(
                    (f"window{descriptor}/axis{axis}/{case['index_dtype']}", rank)
                )
            elif case.get("graph_mode") == "embedding_rank2":
                if len(groups) != 1:
                    raise ValueError(
                        "embedding MTE runtime counters require a single group"
                    )
                branches.append(
                    embedding_mte_branch(case, group, body, device_source, active[0])
                )
                check_embedding_mte_activity(row)
            else:
                branches.append(emitted_branch(dispatch, group, case, body, active[0]))
        pipes, head = evaluate_pipes(active[0], values)
        group_terms[number] = {"pipe_cycles": pipes, "op_head_cycles": head}
    if len(branches) != 1:
        raise ValueError("ambiguous IndirectLoad emission across groups")
    branch, rank = branches[0]
    prediction = {
        "dispatch": dispatch,
        "branch": branch,
        "rank": rank,
        "tiling_sha256": files["tiling.active"][1],
        "device_source_sha256": files["device_impl.cpp"][1],
    }
    if len(groups) == 1:
        return {**prediction, **next(iter(group_terms.values()))}
    scores = {number: score_pipe_terms(terms) for number, terms in group_terms.items()}
    edge_penalty = serialized_group_objective(
        files["host_impl.cpp"][0].read_text(), dispatch["result"], scores
    )
    return {
        **prediction,
        "serialized_groups": {str(k): v for k, v in group_terms.items()},
        "serialized_edge_cycles": edge_penalty,
        "host_source_sha256": files["host_impl.cpp"][1],
    }


def errors(points):
    if not points:
        return None
    absolute = [abs(actual - estimate) for actual, estimate in points]
    relative = [delta / actual for delta, (actual, _) in zip(absolute, points)]
    mean = statistics.mean(actual for actual, _ in points)
    variance = sum((actual - mean) ** 2 for actual, _ in points)
    return {
        "count": len(points),
        "mape": statistics.mean(relative),
        "p95": percentile(relative, 0.95),
        "max": max(relative),
        "absolute_p95_cycles": percentile(absolute, 0.95),
        "absolute_max_cycles": max(absolute),
        "r2": 1 - sum(delta**2 for delta in absolute) / variance if variance else None,
    }


def passes_error_gate(metrics):
    return metrics is not None and all(
        metrics[key] <= 0.15 for key in ("mape", "p95", "max")
    )


def score_sample(row, prediction):
    """A score must describe the exact generated dispatch and active tiling."""
    files = {Path(name).name: value for name, value in row["artifacts"].items()}
    if (
        prediction["dispatch"] != row["dispatch"]
        or prediction["tiling_sha256"] != files["tiling.active"]
        or prediction["device_source_sha256"] != files["device_impl.cpp"]
    ):
        raise ValueError(f"{row['case']['id']}: model/replay identity mismatch")
    if not isinstance(prediction["rank"], int) or prediction["rank"] <= 0:
        raise ValueError("prediction must record the emitted logical rank")
    if "serialized_groups" in prediction:
        terms = prediction["serialized_groups"]
        if (
            len(terms) < 2
            or set(terms)
            != {str(group["group"]) for group in row["dispatch"]["groups"]}
            or prediction["host_source_sha256"] != files["host_impl.cpp"]
        ):
            raise ValueError("invalid serialized schedule group identity")
        penalty = prediction["serialized_edge_cycles"]
        if not math.isfinite(penalty) or penalty < 0:
            raise ValueError("invalid serialized edge cycles")
        return sum(map(score_pipe_terms, terms.values())) + penalty
    if len(row["dispatch"].get("groups", ())) > 1:
        raise ValueError("each active group requires its own three pipe terms")
    return score_pipe_terms(prediction)


def score_pipe_terms(prediction):
    pipes = prediction["pipe_cycles"]
    if set(pipes) != {"AIV_VEC", "AIV_MTE2", "AIV_MTE3"}:
        raise ValueError("model must provide all three pipe terms, including zeros")
    head = prediction["op_head_cycles"]
    if not all(math.isfinite(x) and x >= 0 for x in (*pipes.values(), head)):
        raise ValueError("invalid pipe or head cycles")
    return max(pipes.values()) + head


def report(manifest, predictions):
    stats = defaultdict(lambda: defaultdict(list))
    small = defaultdict(lambda: defaultdict(list))
    missing = []
    shapes = defaultdict(set)
    families = defaultdict(set)
    block_counts = defaultdict(set)
    estimates = {}
    replay_groups = defaultdict(list)
    for row in manifest["samples"]:
        case = row["case"]
        case_id = case["id"]
        prediction = predictions.get(case_id)
        if row["status"] == "sampled" and case["split"] == "holdout":
            replay_groups[pair_identity(row)[:-1]].append(row)
        counters = row.get("pipe_utilization", {}).get("aiv_total_cycles", ())
        if (
            row["status"] != "sampled"
            or not prediction
            or len(counters) < 2
            or not all(math.isfinite(x) and x > 0 for x in counters)
        ):
            missing.append(case_id)
            continue
        dispatch = row["dispatch"]
        bucket = (
            dispatch["template"],
            prediction["branch"],
            case["dtype"],
            prediction["rank"],
        )
        estimates[case_id] = estimate = score_sample(row, prediction)
        measured = statistics.median(counters) / dispatch["block_dim"]
        point = (measured, estimate)
        split = case["split"]
        stats[bucket][split].append(point)
        mode = case.get("graph_mode", "gather")
        output_elements = math.prod(case["index_shape"])
        if mode == "embedding":
            output_elements *= case["source_shape"][1]
        elif mode in ("embedding_rank2", "embedding_bag"):
            output_elements = case["index_shape"][0] * case["source_shape"][1]
        elif mode == "post_reduce":
            output_elements = case["index_shape"][1]
        if output_elements <= 1024:
            small[bucket][split].append(point)
        shapes[bucket, split].add(
            (tuple(case["source_shape"]), tuple(case["index_shape"]))
        )
        families[bucket, split].add(case["family"])
        block_counts[bucket, split].add(dispatch["block_dim"])

    buckets = []
    for bucket, splits in sorted(stats.items()):
        train, holdout = (errors(splits[split]) for split in ("train", "holdout"))
        small_errors = (errors(small[bucket][split]) for split in ("train", "holdout"))
        small_train, small_holdout = small_errors
        independent = not shapes[bucket, "train"] & shapes[bucket, "holdout"]
        independent_families = (
            not families[bucket, "train"] & families[bucket, "holdout"]
        )
        holdout_only_blocks = (
            block_counts[bucket, "holdout"] - block_counts[bucket, "train"]
        )
        passed = bool(
            independent
            and independent_families
            and holdout_only_blocks
            and passes_error_gate(train)
            and passes_error_gate(holdout)
            and (not small_train or small_train["absolute_max_cycles"] <= 600)
            and (not small_holdout or small_holdout["absolute_p95_cycles"] <= 600)
        )
        buckets.append(
            {
                "bucket": bucket,
                "train": train,
                "holdout": holdout,
                "independent_shapes": independent,
                "independent_families": independent_families,
                "train_blocks": sorted(block_counts[bucket, "train"]),
                "holdout_blocks": sorted(block_counts[bucket, "holdout"]),
                "holdout_only_blocks": sorted(holdout_only_blocks),
                "small_train": small_train,
                "small_holdout": small_holdout,
                "passed": passed,
            }
        )

    pairs = []
    regrets = []
    for rows in replay_groups.values():
        for default in rows:
            if default["case"]["template"] != "default":
                continue
            budget = default["case"].get("aiv_budget")
            legal = [
                row
                for row in rows
                if budget is None or row["dispatch"]["block_dim"] <= budget
            ]
            identities = {
                (
                    row["dispatch"]["result"],
                    tuple(
                        checksum
                        for name, checksum in row["artifacts"].items()
                        if Path(name).name == "tiling.active"
                    ),
                )
                for row in legal
            }
            if len(identities) < 2:
                continue
            fastest = min(legal, key=lambda row: row["p50_us"])
            result = {
                "default": default["case"]["id"],
                "fastest": fastest["case"]["id"],
                "regret": max(0.0, default["p50_us"] / fastest["p50_us"] - 1),
            }
            if all(row["case"]["id"] in estimates for row in legal):
                selected = min(legal, key=lambda row: estimates[row["case"]["id"]])
                result["modeled_selection"] = selected["case"]["id"]
                result["modeled_regret"] = max(
                    0.0, selected["p50_us"] / fastest["p50_us"] - 1
                )
            regrets.append(result)

    for rows in replay_groups.values():
        # Even a single-result graph can have distinct legal tilings at different core budgets.
        for lhs, rhs in combinations(rows, 2):
            l_id, r_id = lhs["case"]["id"], rhs["case"]["id"]
            l_dispatch, r_dispatch = lhs["dispatch"], rhs["dispatch"]
            l_tiling, r_tiling = (
                next(
                    value
                    for name, value in row["artifacts"].items()
                    if Path(name).name == "tiling.active"
                )
                for row in (lhs, rhs)
            )
            if l_dispatch == r_dispatch and l_tiling == r_tiling:
                continue
            scope = (
                "cross_template"
                if l_dispatch["template"] != r_dispatch["template"]
                else "same_template_cross_core"
                if l_dispatch["block_dim"] != r_dispatch["block_dim"]
                else "same_template_same_core"
            )
            deltas = [r.get("paired_timing_delta_us", ()) for r in (lhs, rhs)]
            valid_aa = all(
                len(samples) >= 2 and all(math.isfinite(x) and x >= 0 for x in samples)
                for samples in deltas
            )
            measured = lhs["p50_us"] - rhs["p50_us"]
            predicted = (
                estimates[l_id] - estimates[r_id]
                if l_id in estimates and r_id in estimates
                else None
            )
            noise = (
                max(percentile(samples, 0.95) for samples in deltas)
                if valid_aa
                else None
            )
            verdict = (
                "missing_aa"
                if noise is None
                else "within_noise"
                if abs(measured) <= noise
                else "missing_score"
                if predicted is None
                else "correct"
                if measured * predicted > 0
                else "tie"
                if predicted == 0
                else "wrong"
            )
            pairs.append(
                {
                    "lhs": l_id,
                    "rhs": r_id,
                    "scope": scope,
                    "verdict": verdict,
                    "measured_delta_us": measured,
                    "predicted_delta_cycles": predicted,
                    "aa_p95_us": noise,
                }
            )
    ranking = {}
    for scope in sorted({p["scope"] for p in pairs}):
        counts = Counter(p["verdict"] for p in pairs if p["scope"] == scope)
        comparable = sum(
            counts[key] for key in ("correct", "wrong", "tie", "missing_score")
        )
        ranking[scope] = {
            "counts": dict(counts),
            "accuracy": counts["correct"] / comparable if comparable else None,
        }
    return {
        "buckets": buckets,
        "missing": missing,
        "ranking": ranking,
        "pairs": pairs,
        "regrets": regrets,
        "regret_p95": percentile([row["regret"] for row in regrets], 0.95),
        "modeled_regret_p95": percentile(
            [row["modeled_regret"] for row in regrets if "modeled_regret" in row], 0.95
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("cases", "profile", "output"):
        parser.add_argument(
            f"--{arg}", type=lambda value: Path(value).resolve(), required=True
        )
    parser.add_argument(
        "--predictions",
        type=Path,
        help="use externally generated, identity-bound scores",
    )
    args = parser.parse_args()
    manifest = read_evidence(args)
    profile = json.loads(args.profile.read_text())
    cases = load_cases(args.cases, profile["max_shape_elements"])
    score_failures = {}
    if args.predictions:
        predictions = json.loads(args.predictions.read_text())
    else:
        predictions = {}
        for row in manifest["samples"]:
            if row["status"] != "sampled":
                continue
            case_id = row["case"]["id"]
            try:
                predictions[case_id] = read_candidate_score(args.output, row)
            except (
                ArithmeticError,
                KeyError,
                OSError,
                SyntaxError,
                ValueError,
            ) as error:
                score_failures[case_id] = str(error)
    result = report(manifest, predictions)
    result["score_failures"] = score_failures
    ranking = result["ranking"]
    required_ranking = {
        "cross_template",
        "same_template_cross_core",
        "same_template_same_core",
    }
    regret = result["regret_p95"]
    result["passed"] = bool(
        has_complete_evidence(manifest, cases)
        and not result["missing"]
        and result["buckets"]
        and all(row["passed"] for row in result["buckets"])
        and required_ranking <= ranking.keys()
        and all(
            row["accuracy"] is not None
            and row["accuracy"] >= 0.90
            and not row["counts"].get("missing_aa")
            for row in ranking.values()
        )
        and regret is not None
        and regret <= 0.10
        and all("modeled_regret" in row for row in result["regrets"])
        and result["modeled_regret_p95"] <= 0.10
    )
    write_json(args.output / "phase2_report.json", result)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
