# ---------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ---------------------------------------------------------------------------------------------------------

"""Tests for paired IndirectLoad barrier control evidence."""

import importlib.util
import csv
import json
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[5]


def load_module(name, relative):
    spec = importlib.util.spec_from_file_location(name, REPO / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bench = load_module(
    "indirect_load_run_bench",
    "autofuse/tools/modeling/v35/common/indirect_load/run_bench.py",
)
fixture = load_module(
    "indirect_load_fixture",
    "autofuse/tests/st/device_validation/cases/indirect_load/input_ascir.py",
)


def test_post_reduce_contract_matches_cpu_golden(tmp_path):
    case = {
        "id": "gather_sum",
        "graph_mode": "post_reduce",
        "axis": 1,
        "source_shape": [64, 256],
        "index_shape": [64, 96],
        "dtype": "float32",
        "index_dtype": "int32",
        "distribution": "uniform",
        "seed": 1001,
    }
    directory = tmp_path / "case"
    bench.materialize_case(directory, case, {"profile": "ascend950"})
    gen_input = load_module("post_reduce_input", directory / "gen_input.py")
    reference = load_module("post_reduce_reference", directory / "reference.py")
    values, indices = gen_input.generate_inputs(case["index_shape"])
    golden = reference.compute_reference(values, indices)
    contract = json.loads((directory / "case.json").read_text())
    assert contract["outputs"][0]["shape"] == list(golden.shape) == [1, 96]
    assert np.array_equal(
        golden,
        np.take_along_axis(values, indices, axis=1).sum(axis=0, dtype=np.float64)[None],
    )


def test_profiler_order_uses_exact_timestamps_and_rejects_duplicates(tmp_path):
    summary = tmp_path / "profile"
    summary.mkdir()
    file = summary / "op_summary.csv"
    fields = [
        "Op Name",
        "Device_id",
        "Block Num",
        "Task Start Time(us)",
        "Task Duration(us)",
    ]
    rows = [
        {
            "Op Name": "autofuse_kernel",
            "Device_id": "0",
            "Block Num": "1",
            "Task Start Time(us)": f"1000000000000000.{i}",
            "Task Duration(us)": str(i + 1),
        }
        for i in (2, 0, 1)
    ]

    def write_rows():
        with file.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    class Args:
        warmup, repeat, device = 1, 1, 0

    write_rows()
    samples, _ = bench.load_device_samples(tmp_path, summary, 1, Args())
    assert samples["Task Duration(us)"] == [3.0]
    rows[0]["Task Start Time(us)"] = rows[1]["Task Start Time(us)"]
    write_rows()
    with pytest.raises(ValueError, match="ordering is ambiguous"):
        bench.load_device_samples(tmp_path, summary, 1, Args())


def test_repeat_control_keeps_last_call_and_same_barrier():
    source = (
        "inline __aicore__ void group0(int x) {\n"
        "  AscendC::IndirectLoadSimd<half>(x);\n"
        "}\n"
        'extern "C" __global__ __aicore__ void entry() {\n'
        "if (t.graph0_result0_g0_tiling_data.tiling_key == 0) { group0(x); }\n"
        "}"
    )
    repeated = fixture.repeat_indirect_load_calls(source, 8, 0, "barrier")
    control = fixture.repeat_indirect_load_calls(source, 8, 0, "barrier_control")
    assert "// af_bench_barrier\n" in repeated
    assert "if (af_bench_repeat + 1U == 8U)" not in repeated
    assert (
        "if (af_bench_repeat + 1U == 8U) { AscendC::IndirectLoadSimd<half>(x); }"
        in control
    )
    assert (
        repeated.count("PipeBarrier<PIPE_V>()")
        == control.count("PipeBarrier<PIPE_V>()")
        == 1
    )


def test_barrier_pair_requires_same_tiling_and_reports_signed_counters(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(bench, "replayed_row_calls", lambda row, root: 4)
    base = {
        "status": "sampled",
        "dispatch": {"result": 0, "block_dim": 1, "groups": []},
        "artifacts": {
            "a/input_0.bin": "x",
            "a/input_1.bin": "y",
            "a/tiling.active": "t",
        },
        "case": {
            "id": "measured",
            "family": "f",
            "axis": 1,
            "dtype": "float16",
            "index_dtype": "int32",
            "api_repeats": 8,
            "api_repeat_mode": "barrier",
            "split": "train",
        },
        "p50_us": 17.0,
        "pipe_utilization": {"aiv_vec_time(us)": [9.0], "aiv_mte2_time(us)": [1.0]},
    }
    control = {
        **base,
        "case": {**base["case"], "id": "control", "api_repeat_mode": "barrier_control"},
        "p50_us": 3.0,
        "pipe_utilization": {"aiv_vec_time(us)": [2.0], "aiv_mte2_time(us)": [2.0]},
    }
    result = bench.fit_barrier_control([base, control], tmp_path)
    assert len(result) == 1
    assert result[0]["increment_us"] == 2.0
    assert result[0]["counter_increment"]["aiv_mte2_time(us)"] == pytest.approx(-1 / 7)
    without_counters = {**control, "pipe_utilization": {}}
    with pytest.raises(ValueError, match="matching pipe counters"):
        bench.fit_barrier_control([base, without_counters], tmp_path)
    different_shape = {**control, "case": {**control["case"], "source_shape": [2, 8]}}
    with pytest.raises(ValueError, match="lacks a matching"):
        bench.fit_barrier_control([base, different_shape], tmp_path)
    control["artifacts"] = {**control["artifacts"], "a/tiling.active": "other"}
    with pytest.raises(ValueError, match="lacks a matching"):
        bench.fit_barrier_control([base, control], tmp_path)


def test_cycle_pair_rejects_single_and_nonfinite_counter_samples():
    assert bench.cycle_pair({}, {}, 1, 1, [100.0], [101.0]) is None
    assert bench.cycle_pair({}, {}, 1, 1, [100.0, float("nan")], [101.0, 102.0]) is None
    assert bench.cycle_pair({}, {}, 0, 0, [100.0, 101.0], [101.0, 102.0]) is None
    assert bench.cycle_pair({}, {}, 1, 1, [100.0, 102.0], [101.0, 103.0]) is not None


def test_default_regression_rejects_unknown_noise(monkeypatch, tmp_path):
    case = {
        "id": "a",
        "family": "f",
        "axis": 1,
        "dtype": "float32",
        "index_dtype": "int32",
        "template": "default",
        "result": None,
    }
    dispatch = {"block_dim": 1, "result": 0, "groups": [], "template": "simd"}
    row = {
        "status": "sampled",
        "case": case,
        "dispatch": dispatch,
        "artifacts": {"input_0.bin": "x", "input_1.bin": "y"},
        "p50_us": 1.0,
        "p95_us": 1.1,
        "pipe_utilization": {"aiv_total_cycles": [100.0, 101.0]},
    }
    manifest = {
        "profile_sha256": "p",
        "pgo": False,
        "tools": {},
        "samples": [row],
        "protocol": {
            "device": 0,
            "warmup": 1,
            "repeat": 1,
            "repeat_timing": False,
            "pipe_utilization": False,
        },
    }

    class Args:
        output = tmp_path
        baseline_output = tmp_path
        noise_us = None
        default_regression = True

    (tmp_path / "manifest.json").write_text("{}")
    monkeypatch.setattr(bench, "read_evidence", lambda args: manifest)
    monkeypatch.setattr(bench, "read_manifest", lambda root: manifest)
    assert bench.compare_runs(Args(), [case]) == 1
    report = __import__("json").loads((tmp_path / "comparison.json").read_text())
    assert report["pairs"][0]["verdict"] == "unknown"
    assert report["pairs"][0]["verdict_unit"] == "us"
    row["paired_timing_delta_us"] = [0.05]
    assert bench.compare_runs(Args(), [case]) == 1
    row["paired_timing_delta_us"] = [0.05, float("nan")]
    assert bench.compare_runs(Args(), [case]) == 1
    row["paired_timing_delta_us"] = [0.05, 0.1]
    assert bench.compare_runs(Args(), [case]) == 0
    Args.noise_us = 0.1
    assert bench.compare_runs(Args(), [case]) == 0
    slower = {**row, "p50_us": 1.2}
    current = {**manifest, "samples": [slower]}
    monkeypatch.setattr(bench, "read_evidence", lambda args: current)
    assert bench.compare_runs(Args(), [case]) == 1
    report = __import__("json").loads((tmp_path / "comparison.json").read_text())
    assert report["pairs"][0]["verdict"] == "slower"


def test_candidate_pair_identity_checks_layout_and_all_inputs():
    case = {
        "family": "f",
        "axis": 1,
        "dtype": "float32",
        "index_dtype": "int32",
        "source_shape": [4, 8],
        "index_shape": [4, 4],
        "graph_mode": "multi_gather",
        "runtime_sizes": {"n": 4},
    }
    row = {
        "case": case,
        "artifacts": {"a/input_0.bin": "x", "a/input_1.bin": "y", "a/input_2.bin": "z"},
    }
    baseline = bench.pair_identity(row)
    for changed_case in (
        {"source_shape": [2, 16]},
        {"index_shape": [2, 8]},
        {"source_pitch": 2},
        {"runtime_sizes": {"n": 8}},
    ):
        assert (
            bench.pair_identity({**row, "case": {**case, **changed_case}}) != baseline
        )
    assert (
        bench.pair_identity(
            {**row, "artifacts": {**row["artifacts"], "a/input_2.bin": "changed"}}
        )
        != baseline
    )
    with pytest.raises(ValueError, match="input artifacts"):
        bench.pair_identity(
            {**row, "artifacts": {"input_0.bin": "x", "input_1.bin": "y"}}
        )
    with pytest.raises(ValueError, match="input artifacts"):
        bench.pair_identity(
            {**row, "artifacts": {**row["artifacts"], "b/input_1.bin": "duplicate"}}
        )


def test_dispatch_separates_graph_result_group_and_key_and_allows_reuse():
    device = """
inline __aicore__ void first(int x) {
  AscendC::IndirectLoadSimd<float>(x);
}
inline __aicore__ void reused(int x) {
  if (x < 0) {
    return;
}
  // The generated function body may contain braces in comments and literals.
  const char *label = "}";
  AscendC::IndirectLoadSimt<float>(x);
}
extern "C" __global__ __aicore__ void entry() {
  if (t.graph0_result0_g0_tiling_data.tiling_key == 1) { first(x, &t.graph0_result0_g0_tiling_data); }
  if (t.graph1_result2_g0_tiling_data.tiling_key == 1) { reused(x, &t.graph1_result2_g0_tiling_data); }
  if (t.graph1_result2_g1_tiling_data.tiling_key == 4) { reused(x, &t.graph1_result2_g1_tiling_data); }
}"""
    first, _ = bench.resolve_dispatch(device, 0, 0, [(0, 1)])
    reused, _ = bench.resolve_dispatch(device, 1, 2, [(0, 1), (1, 4)])
    assert first[0]["function"] == "first"
    assert [item["function"] for item in reused] == ["reused", "reused"]
    assert [(item["group"], item["key"]) for item in reused] == [(0, 1), (1, 4)]
    assert [item["calls"] for item in reused] == [
        ["IndirectLoadSimt"],
        ["IndirectLoadSimt"],
    ]
    with pytest.raises(ValueError, match="missing or ambiguous dispatch"):
        bench.resolve_dispatch(device, 1, 2, [(1, 1)])
    with pytest.raises(ValueError, match="missing or ambiguous dispatch"):
        bench.resolve_dispatch(device, 0, 2, [(0, 1)])


@pytest.mark.parametrize("distribution, index_limit", [("uniform", 5), ("hot", 4)])
def test_rank2_embedding_fixture_uses_one_index_per_row(
    monkeypatch, tmp_path, distribution, index_limit
):
    import json
    import numpy as np

    relative = "autofuse/tests/st/device_validation/cases/indirect_load/"
    gen = load_module("indirect_load_inputs_rank2", relative + "gen_input.py")
    ref = load_module("indirect_load_reference_rank2", relative + "reference.py")
    config = {
        "source_shape": [5, 4],
        "index_shape": [3, 1],
        "axis": 0,
        "dtype": "float32",
        "index_dtype": "int32",
        "seed": 42,
        "distribution": distribution,
        "graph_mode": "embedding_rank2",
    }
    (tmp_path / "input.json").write_text(json.dumps(config))
    monkeypatch.setattr(gen, "__file__", str(tmp_path / "gen_input.py"))
    monkeypatch.setattr(ref, "__file__", str(tmp_path / "reference.py"))
    values, indices = gen.generate_inputs([3, 1])
    expected = np.random.default_rng(43).integers(
        index_limit, size=(3, 1), dtype="int32"
    )
    np.testing.assert_array_equal(indices, expected)
    result = ref.compute_reference(values, indices)
    assert result.shape == (3, 4)
    np.testing.assert_array_equal(result, values[indices[:, 0]])


def test_dynamic_tiling_observer_keeps_v2_symbol_arguments():
    fixture = load_module(
        "indirect_load_dynamic_observer",
        "autofuse/tests/st/device_validation/cases/indirect_load/input_ascir.py",
    )
    host = """struct ResLimit {};
extern "C" int64_t AutofuseTiling(int64_t rows, AutofuseTilingData *tiling, uint64_t *workspaceSize,
                                  uint32_t *blockDim, ResLimit *res_limit) { return 0; }
extern "C" int64_t AutofuseTilingV2(const std::vector<int64_t> &symbols, void *data) {
    if (symbols.size() != 1) { return -1; }
    return AutofuseTiling(symbols[0], static_cast<AutofuseTilingData *>(data), nullptr, nullptr, nullptr);
}
"""
    observed = fixture.make_tiling_entry_static(host, {"rows": 57})
    assert "AutofuseTilingBenchSizes(int64_t rows," in observed
    assert "AutofuseTilingBenchSizes(57, tiling," in observed
    assert "AutofuseTilingBenchSizes(symbols[0]," in observed


def test_flat_single_group_tiling_observer_and_dispatch(tmp_path):
    fixture = load_module(
        "indirect_load_flat_observer",
        "autofuse/tests/st/device_validation/cases/indirect_load/input_ascir.py",
    )
    tiling = """BEGIN_TILING_DATA_DEF_T(AutofuseTilingData)
TILING_DATA_FIELD_DEF_T(uint16_t, tiling_key);
TILING_DATA_FIELD_DEF_T(uint32_t, q0_size);
END_TILING_DATA_DEF_T;
"""
    host = """extern "C" int64_t AutofuseTiling(AutofuseTilingData *tiling) { return 0; }
extern "C" int64_t AutofuseTilingWithConfig() { return 0; }
"""
    observed = fixture.observe_tiling(tiling, host, tmp_path, aiv_budget=4)
    assert 'keys << "0 " << tiling->get_tiling_key()' in observed
    assert 'active << "0.q0_size " << tiling->get_q0_size()' in observed
    assert "const uint32_t result = 0U" in observed
    assert "bench_limit.aiv_num = 4U" in observed
    assert "get_graph0_tiling_key" not in observed

    (tmp_path / "tiling.h").write_text(tiling)
    (tmp_path / "tiling.keys").write_text("0 4 0\n0 3\n")
    (tmp_path / "device_impl.cpp").write_text("""
inline __aicore__ void embedding(int x) {
  AscendC::IndirectLoadSimt<float>(x);
}
extern "C" __global__ __aicore__ void entry() {
  if (t.tiling_key == 3) { embedding(x, &t); }
}""")
    case = {"result": None, "template": "simt", "aiv_budget": 4}
    actual = {"block_dimension": 4, "workspace_size": 0}
    dispatch = bench.load_dispatch(tmp_path, case, actual)
    assert dispatch["groups"] == [
        {"group": 0, "key": 3, "function": "embedding", "calls": ["IndirectLoadSimt"]},
    ]
    (tmp_path / "tiling.keys").write_text("0 4 0\n1 3\n")
    with pytest.raises(ValueError, match="flat tiling requires result 0"):
        bench.load_dispatch(tmp_path, case, actual)


def test_embedding_bag_fixture_declares_the_reduced_layout(tmp_path, monkeypatch):
    import json
    import numpy as np

    profile = json.loads((bench.MODEL / "ascend950.json").read_text())
    cases = bench.load_cases(
        bench.MODEL / "phase2_embedding_bag_cases.csv", profile["max_shape_elements"]
    )
    case = dict(cases[0], source_shape=[9, 4], index_shape=[3, 5])
    bench.materialize_case(tmp_path, case, profile)
    contract = json.loads((tmp_path / "case.json").read_text())
    assert contract["outputs"][0] == {"shape": [3, 4, 1], "dtype": "float32"}

    relative = "autofuse/tests/st/device_validation/cases/indirect_load/"
    gen = load_module("indirect_load_inputs_bag", relative + "gen_input.py")
    ref = load_module("indirect_load_reference_bag", relative + "reference.py")
    monkeypatch.setattr(gen, "__file__", str(tmp_path / "gen_input.py"))
    monkeypatch.setattr(ref, "__file__", str(tmp_path / "reference.py"))
    values, indices = gen.generate_inputs([3, 5])
    expected = np.asarray(
        [[sum(values[i, dim] for i in bag) for dim in range(4)] for bag in indices]
    )
    assert values.dtype == np.float32 and indices.dtype == np.int32
    np.testing.assert_array_equal(
        ref.compute_reference(values, indices), expected[..., None]
    )
