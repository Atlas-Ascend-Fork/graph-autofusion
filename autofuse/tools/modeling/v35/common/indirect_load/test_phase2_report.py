# ---------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ---------------------------------------------------------------------------------------------------------

"""Exercise score identity and independent ranking on a small replay manifest."""

import pytest

from phase2_report import report, score_sample


def make_replay(name, split, template, blocks, cycles, time):
    shape = [8, 64] if split == "train" else [12, 64]
    dispatch = {
        "template": template,
        "block_dim": blocks,
        "result": 0 if template == "simd" else 2,
    }
    return {
        "case": {
            "id": name,
            "family": split,
            "split": split,
            "template": template,
            "source_shape": shape,
            "index_shape": shape,
            "axis": 1,
            "dtype": "float16",
            "index_dtype": "int32",
            "aiv_budget": blocks,
        },
        "status": "sampled",
        "dispatch": dispatch,
        "artifacts": {
            "input_0.bin": split + "-0",
            "input_1.bin": split + "-1",
            "tiling.active": name + "-tiling",
            "device_impl.cpp": template + "-source",
        },
        "pipe_utilization": {"aiv_total_cycles": [cycles * blocks] * 3},
        "p50_us": time,
        "paired_timing_delta_us": [0.01, 0.01, 0.01],
    }


def make_prediction(row, vec, mte2, head):
    return {
        "dispatch": row["dispatch"],
        "tiling_sha256": row["artifacts"]["tiling.active"],
        "device_source_sha256": row["artifacts"]["device_impl.cpp"],
        "branch": "test",
        "rank": 2,
        "pipe_cycles": {"AIV_VEC": vec, "AIV_MTE2": mte2, "AIV_MTE3": 0},
        "op_head_cycles": head,
    }


def test_score_uses_max_and_checks_active_tiling():
    row = make_replay("a", "train", "simd", 1, 100, 1)
    prediction = make_prediction(row, 90, 80, 10)
    assert score_sample(row, prediction) == 100
    prediction["tiling_sha256"] = "mismatch"
    with pytest.raises(ValueError, match="identity mismatch"):
        score_sample(row, prediction)


def test_multi_core_pairs_use_the_same_input_and_exclude_aa_ties():
    rows = [
        make_replay("train", "train", "simd", 1, 100, 1),
        make_replay("b1", "holdout", "simd", 1, 100, 1),
        make_replay("b2", "holdout", "simd", 2, 90, 0.9),
        make_replay("b4", "holdout", "simd", 4, 90, 0.905),
    ]
    predictions = {
        row["case"]["id"]: make_prediction(row, row["p50_us"] * 100, 0, 0)
        for row in rows
    }
    results = report({"samples": rows}, predictions)
    assert results["buckets"][0]["passed"]
    assert results["ranking"]["same_template_cross_core"] == {
        "counts": {"correct": 2, "within_noise": 1},
        "accuracy": 1,
    }


def test_holdout_requires_independent_family_and_extrapolation_to_an_unseen_block_count():
    train = make_replay("train", "train", "simd", 1, 100, 1)
    holdout = make_replay("holdout", "holdout", "simd", 1, 100, 1)
    rows = [train, holdout]
    predictions = {row["case"]["id"]: make_prediction(row, 100, 0, 0) for row in rows}
    (bucket,) = report({"samples": rows}, predictions)["buckets"]
    assert bucket["independent_shapes"] and bucket["independent_families"]
    assert not bucket["holdout_only_blocks"]
    assert not bucket["passed"]

    holdout["dispatch"]["block_dim"] = 2
    holdout["pipe_utilization"]["aiv_total_cycles"] = [200] * 3
    holdout["case"]["family"] = train["case"]["family"]
    (bucket,) = report({"samples": rows}, predictions)["buckets"]
    assert bucket["holdout_only_blocks"] == [2]
    assert not bucket["independent_families"]
    assert not bucket["passed"]


@pytest.mark.parametrize("split", ["train", "holdout"])
@pytest.mark.parametrize(
    "actual,estimate,passed",
    [
        (1000, 1150, True),
        (1000, 1151, False),
        (4000, 4600, True),
        (5000, 5601, False),
    ],
)
def test_error_gate_requires_both_relative_and_small_shape_limits(
    split, actual, estimate, passed
):
    rows = [
        make_replay("train", "train", "simd", 1, actual, 1),
        make_replay("holdout", "holdout", "simd", 2, actual, 1),
    ]
    predictions = {
        row["case"]["id"]: make_prediction(
            row, estimate if row["case"]["split"] == split else actual, 0, 0
        )
        for row in rows
    }
    (bucket,) = report({"samples": rows}, predictions)["buckets"]
    assert bucket["passed"] is passed


@pytest.mark.parametrize(
    "mode,index_shape,source_shape,is_small",
    [
        ("gather", [16, 64], [16, 64], True),
        ("gather", [17, 64], [17, 64], False),
        ("embedding", [2, 8], [2048, 64], True),
        ("embedding", [3, 8], [2048, 64], False),
        ("embedding_rank2", [16, 1], [2048, 64], True),
        ("embedding_rank2", [17, 1], [2048, 64], False),
        ("embedding_bag", [16, 100], [2048, 64], True),
        ("embedding_bag", [17, 1], [2048, 64], False),
        ("post_reduce", [64, 1024], [64, 1024], True),
        ("post_reduce", [1, 1025], [1, 1025], False),
    ],
)
def test_small_shape_floor_uses_output_elements(
    mode, index_shape, source_shape, is_small
):
    row = make_replay("small", "holdout", "simt", 1, 100, 1)
    row["case"].update(
        graph_mode=mode, index_shape=index_shape, source_shape=source_shape
    )
    prediction = make_prediction(row, 100, 0, 0)
    (bucket,) = report({"samples": [row]}, {"small": prediction})["buckets"]
    assert (bucket["small_holdout"] is not None) == is_small


def test_regret_checks_modeled_choice_against_all_replayed_candidates():
    fast = make_replay("fast", "holdout", "simd", 4, 100, 1)
    slow = make_replay("slow", "holdout", "simt", 4, 95, 1.2)
    default = make_replay("default", "holdout", "default", 4, 100, 1)
    rows = [fast, slow, default]
    predictions = {
        "fast": make_prediction(fast, 100, 0, 0),
        "slow": make_prediction(slow, 95, 0, 0),
        "default": make_prediction(default, 100, 0, 0),
    }
    result = report({"samples": rows}, predictions)
    assert result["regret_p95"] == 0
    assert result["modeled_regret_p95"] == pytest.approx(0.2)
    assert result["regrets"][0]["modeled_selection"] == "slow"

    del predictions["fast"]
    result = report({"samples": rows}, predictions)
    assert result["missing"] == ["fast"]
    assert result["regret_p95"] == 0
    assert result["modeled_regret_p95"] is None
    assert result["ranking"]["cross_template"]["counts"]["missing_score"] == 1
    assert result["ranking"]["cross_template"]["accuracy"] == 0


def test_single_result_default_tilings_can_still_be_ranked_across_cores():
    two = make_replay("budget2", "holdout", "simt", 2, 200, 2)
    four = make_replay("budget4", "holdout", "simt", 4, 100, 1)
    for row in (two, four):
        row["case"]["template"] = "default"
    predictions = {
        "budget2": make_prediction(two, 200, 0, 0),
        "budget4": make_prediction(four, 100, 0, 0),
    }
    result = report({"samples": [two, four]}, predictions)
    assert result["ranking"]["same_template_cross_core"]["accuracy"] == 1
    assert [row["default"] for row in result["regrets"]] == ["budget4"]
    assert result["modeled_regret_p95"] == 0


def test_evaluate_pipes_resolves_only_the_selected_branch():
    from phase2_report import evaluate_pipes

    record = {
        "variables": {
            "cost": "TernaryOp(IsEqual(block_dim, 4), 2 * Ceiling(Rational(1, 3) * count), absent)"
        },
        "pipes": {"AIV_VEC": "cost + 1", "AIV_MTE3": "Max(9, count)"},
        "head": "Abs(-2)",
    }
    assert evaluate_pipes(record, {"block_dim": 4, "count": 10}) == (
        {"AIV_MTE2": 0, "AIV_VEC": 9, "AIV_MTE3": 10},
        2,
    )
    with pytest.raises(ValueError, match="unresolved ATT symbol absent"):
        evaluate_pipes(record, {"block_dim": 2, "count": 10})


def test_active_tiling_binds_to_exact_exported_group(tmp_path):
    import json

    from phase2_report import read_candidate_score
    from run_bench import digest

    row = make_replay("a", "train", "simd", 4, 100, 1)
    row["dispatch"].update(
        workspace_bytes=0,
        groups=[
            {"group": 0, "key": 3, "function": "g", "calls": ["IndirectLoadSimd"]},
        ],
    )
    expression = {
        "graph": 0,
        "result": 0,
        "group": 0,
        "key": 3,
        "variables": {},
        "pipes": {"AIV_MTE2": "block_dim * tile"},
        "head": "5",
    }
    source = """inline __aicore__ void g() {
  using Case = AscendC::IndirectLoadSimdCaseTag<static_cast<AscendC::IndirectLoadSimdFallback>(0), false>;
  AscendC::IndirectLoadSimd<half, int32_t, 2, 1>();
}
"""
    artifacts = {
        "tiling.active": "result/blocks/workspace 0 4 0\n0.tiling_key 3\n0.block_dim 4\n0.tile 8\n",
        "device_impl.cpp": source,
        "att-expression.jsonl": json.dumps(expression),
    }
    for name, text in artifacts.items():
        (tmp_path / name).write_text(text)
        row["artifacts"][name] = digest(tmp_path / name)

    assert score_sample(row, read_candidate_score(tmp_path, row)) == 37
    (tmp_path / "tiling.active").write_text(
        artifacts["tiling.active"].replace("0.tile 8", "0.tile 9")
    )
    with pytest.raises(ValueError, match="modified ATT/replay artifacts"):
        read_candidate_score(tmp_path, row)


def test_serialized_groups_reuse_generated_edge_penalty(tmp_path):
    import json

    from phase2_report import read_candidate_score, serialized_group_objective
    from run_bench import digest

    host = """inline bool GetScheduleResult3(uint32_t block) {
      cur_perf = AscGraph0ScheduleResult3G0::GetPerf(graph0_result3_g0_tiling_data);
      cur_perf += AscGraph0ScheduleResult3G2::GetPerf(graph0_result3_g2_tiling_data);
      double serialized_edge_base = 0.0;
      serialized_edge_base += std::max(AscGraph0ScheduleResult3G0::GetPerf(graph0_result3_g0_tiling_data), AscGraph0ScheduleResult3G2::GetPerf(graph0_result3_g2_tiling_data));
      double serialized_edge_penalty = std::min(8.0, 0.1 * serialized_edge_base);
      cur_perf += serialized_edge_penalty;
}
"""
    assert serialized_group_objective(host, 3, {0: 40, 2: 50}) == 5
    assert serialized_group_objective(host, 3, {0: 200, 2: 10}) == 8
    with pytest.raises(ValueError, match="unsupported schedule group aggregation"):
        serialized_group_objective(host, 3, {0: 40, 1: 50})
    with pytest.raises(ValueError, match="unsupported schedule group aggregation"):
        serialized_group_objective(
            host.replace("cur_perf += AscGraph", "cur_perf = AscGraph"),
            3,
            {0: 40, 2: 50},
        )

    row = make_replay("sk", "holdout", "sk", 4, 100, 1)
    row["dispatch"].update(
        result=3,
        workspace_bytes=2048,
        groups=[
            {"group": 0, "key": 1, "function": "materialize", "calls": []},
            {"group": 2, "key": 3, "function": "sk", "calls": ["IndirectLoadSk"]},
        ],
    )
    records = [
        {
            "graph": 0,
            "result": 3,
            "group": 0,
            "key": 1,
            "variables": {},
            "head": "2",
            "pipes": {"AIV_MTE3": "size"},
        },
        {
            "graph": 0,
            "result": 3,
            "group": 2,
            "key": 3,
            "variables": {},
            "head": "4",
            "pipes": {"AIV_MTE2": "size", "AIV_VEC": "2"},
            "indirect_load_details": [
                {
                    "title": "IndirectLoad SK exact window",
                    "items": [{"name": "sk_copy_descriptors", "expr": "1"}],
                }
            ],
        },
    ]
    artifacts = {
        "tiling.active": "result/blocks/workspace 3 4 2048\n0.tiling_key 1\n0.size 38\n2.tiling_key 3\n2.size 46\n",
        "device_impl.cpp": "inline __aicore__ void sk() {\n  AscendC::IndirectLoadSk<half, int32_t, 2, 1>();\n}\n",
        "host_impl.cpp": host,
        "att-expression.jsonl": "\n".join(map(json.dumps, records)),
    }
    for name, text in artifacts.items():
        (tmp_path / name).write_text(text)
        row["artifacts"][name] = digest(tmp_path / name)
    prediction = read_candidate_score(tmp_path, row)
    assert prediction["branch"] == "window1/axis1/int32"
    assert score_sample(row, prediction) == 95
    (tmp_path / "host_impl.cpp").write_text(host.replace("0.1", "0.2"))
    with pytest.raises(ValueError, match="modified ATT/replay artifacts"):
        read_candidate_score(tmp_path, row)


def test_embedding_mte_branch_requires_the_exact_emitted_body():
    from phase2_report import embedding_mte_branch

    case = {"source_shape": [128, 64], "dtype": "float32", "index_dtype": "int32"}
    group = {"calls": ["IndirectLoadSimt"]}
    body = (
        "using Case = AscendC::IndirectLoadSimtCaseTag<static_cast<AscendC::IndirectLoadSimtCase>(3), "
        "uint32_t, 2, 0, 64ULL, 128ULL, 64ULL, 8192ULL, 0ULL, 0ULL>;\n"
        "AscendC::IndirectLoadSimt<float, GatherBody<true>, IndirectLoadSimtCase>();"
    )
    device = """struct GatherBody {
  static constexpr uint32_t kGmOutputCount = 1U;
  static constexpr uint32_t kUbOutputCount = 0U;
  static constexpr bool kSupportsAicoreIndex = true;
  static constexpr bool kSimtOutputIdentity = true;
};
"""
    record = {
        "indirect_load_details": [
            {
                "title": "IndirectLoad aligned embedding rows",
                "items": [{"name": "gather_row_bytes", "expr": "256"}],
            }
        ]
    }
    assert embedding_mte_branch(case, group, body, device, record) == (
        "EmbeddingMteRows/int32/row256B",
        2,
    )
    with pytest.raises(ValueError, match="identity"):
        embedding_mte_branch(
            case,
            group,
            body,
            device.replace("Identity = true", "Identity = false"),
            record,
        )
    with pytest.raises(ValueError, match="emission"):
        embedding_mte_branch(
            case, group, body.replace("0ULL, 0ULL", "1ULL, 0ULL"), device, record
        )


def test_rank3_buckets_use_emitted_address_work_not_index_shape():
    from phase2_report import emitted_branch

    dispatch = {"template": "simd"}
    group = {"calls": ["IndirectLoadSimd"]}
    case = {
        "axis": 1,
        "source_shape": [12, 64, 32],
        "index_shape": [12, 8, 32],
        "index_dtype": "int32",
    }
    body = """
using Case = AscendC::IndirectLoadSimdCaseTag<static_cast<AscendC::IndirectLoadSimdFallback>(0), false>;
AscendC::IndirectLoadSimdParams<IndirectLoadSimdCase, 3> params{n, n, offset, 64, {12, 8, 32}, {2048, 32, 1}};
AscendC::IndirectLoadSimd<half, int32_t, 3, 1>();
"""

    def detail(positions, indexed):
        return {
            "title": "gather IndirectLoad SIMD dense address",
            "items": [
                {"name": "gather_position_vectors", "expr": str(positions)},
                {"name": "gather_indexed_vectors", "expr": str(indexed)},
            ],
        }

    record = {"indirect_load_details": [detail(1, 1)]}
    assert (
        emitted_branch(dispatch, group, case, body, record)[0]
        == "RegisterGather/dense_pow2/int32/nonnegative"
    )
    record["indirect_load_details"] = [detail(1, 4)]
    assert (
        emitted_branch(dispatch, group, case, body, record)[0]
        == "RegisterGather/reuse/int32/nonnegative"
    )
    record["indirect_load_details"].append(detail(1, 1))
    with pytest.raises(ValueError, match="mixed SIMD address modes"):
        emitted_branch(dispatch, group, case, body, record)


def test_embedding_mte_runtime_rejects_vf_or_missing_mover_samples():
    from phase2_report import check_embedding_mte_activity

    counters = {
        "aiv_mte2_time(us)": [0.55, 0.54],
        "aiv_mte3_time(us)": [0.13, 0.12],
        "aiv_vec_time(us)": [0, 0],
    }
    row = {"pipe_utilization": counters}
    check_embedding_mte_activity(row)
    counters["aiv_vec_time(us)"][1] = 0.7
    with pytest.raises(ValueError, match="runtime counters"):
        check_embedding_mte_activity(row)
    counters["aiv_vec_time(us)"][1] = 0
    counters["aiv_mte3_time(us)"].pop()
    with pytest.raises(ValueError, match="runtime counters"):
        check_embedding_mte_activity(row)


@pytest.mark.parametrize("body_flag", ["true", "false"])
@pytest.mark.parametrize(
    "argument, expected",
    [("", "nonnegative"), (", false", "nonnegative"), (", true", "negative")],
)
def test_simt_negative_identity_uses_facade_argument_not_body_flag(
    body_flag, argument, expected
):
    from phase2_report import emitted_branch

    case = {"index_shape": [8, 32], "axis": 1, "index_dtype": "int32"}
    group = {"calls": ["IndirectLoadSimt"]}
    body = (
        "using IndirectLoadSimtCase = AscendC::IndirectLoadSimtCaseTag<"
        "static_cast<AscendC::IndirectLoadSimtCase>(1), uint32_t, 2, 1, 1ULL>;\n"
        f"AscendC::IndirectLoadSimt<half, GatherBody<{body_flag}>, IndirectLoadSimtCase{argument}>();"
    )
    assert emitted_branch({"template": "simt"}, group, case, body, {}) == (
        f"kStaticInner/uint32_t/int32/{expected}",
        2,
    )
    with pytest.raises(ValueError, match="missing or mixed SIMT"):
        emitted_branch(
            {"template": "simt"},
            group,
            case,
            body.replace("IndirectLoadSimt<", "Other<"),
            {},
        )
