# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

from types import SimpleNamespace

import pytest

from compile_test_utils import load_asc_codegen_compile_module


@pytest.fixture
def module(monkeypatch):
    with load_asc_codegen_compile_module() as module:
        monkeypatch.setattr(
            module,
            "get_soc_spec",
            lambda key: {"cube_core_cnt": 28, "vector_core_cnt": 56, "NpuArch": "3510"}[
                key
            ],
        )
        yield module


@pytest.mark.parametrize(
    "aic,aiv,ratio,expected",
    [
        (5, 7, 2, (3, 6)),
        (5, 7, 1, (5, 5)),
        (5, 6, 2, (3, 6)),
        (4, 7, 2, (3, 6)),
        (None, 7, 2, (3, 6)),
        (5, None, 2, (5, 10)),
        (0, 0, 2, (28, 56)),
        (100, 200, 2, (28, 56)),
        (1, 2, 2, (1, 2)),
    ],
)
def test_limits_choose_largest_complete_task_group(module, aic, aiv, ratio, expected):
    assert (
        module.normalize_cv_core_limits(aic, aiv, f"KERNEL_TYPE_MIX_AIC_1_{ratio}")
        == expected
    )


@pytest.mark.parametrize("aic,aiv", [(1, 1), (2, 1), (-1, 7), (5, -1)])
def test_incomplete_or_negative_limits_are_not_treated_as_unlimited(module, aic, aiv):
    with pytest.raises(ValueError):
        module.normalize_cv_core_limits(aic, aiv, "KERNEL_TYPE_MIX_AIC_1_2")


def test_incomplete_group_reports_effective_limits(module):
    with pytest.raises(ValueError, match="MIX_1_2.*Cube=28, Vector=1"):
        module.normalize_cv_core_limits(100, 1, "KERNEL_TYPE_MIX_AIC_1_2")


class OpContext:
    def __init__(self, aic, aiv):
        self.values = {"_op_aicore_num": aic, "_op_vectorcore_num": aiv}

    def get_addition(self, key):
        return self.values.get(key)

    def add_addition(self, key, value):
        self.values[key] = value


@pytest.mark.parametrize("fail", [False, True])
def test_native_context_restores_limits_on_success_and_failure(module, fail):
    context = OpContext(5, 7)
    try:
        with module.cv_core_limit_context(context, 3, 6):
            assert context.values == {"_op_aicore_num": "3", "_op_vectorcore_num": "6"}
            if fail:
                raise RuntimeError("native tiler failed")
    except RuntimeError:
        assert fail
    assert context.values == {"_op_aicore_num": 5, "_op_vectorcore_num": 7}


@pytest.mark.parametrize(
    "is_conv,ratio,expected", [(True, 1, (5, 5)), (True, 2, (3, 6)), (False, 2, (5, 7))]
)
def test_tf_compile_native_and_vector_receive_same_limits(
    module, monkeypatch, is_conv, ratio, expected
):
    context = OpContext(5, 7)
    schedule = SimpleNamespace(is_cube_type=lambda: True, is_conv_type=lambda: is_conv)
    codegen = SimpleNamespace(
        get_kernel_task_type=lambda _: f"KERNEL_TYPE_MIX_AIC_1_{ratio}"
    )
    monkeypatch.setattr(module, "CodeGen", lambda: codegen)
    monkeypatch.setattr(module, "get_context", lambda: context)
    params = {"schedule_results": schedule, "vector_core_num": 7}
    received = []

    def compile_impl(*args, temp_dir, params):
        received.append((params["ai_core_num"], params["vector_core_num"]))
        assert received[-1] == expected
        assert context.get_addition("_op_aicore_num") == str(expected[0])
        assert context.get_addition("_op_vectorcore_num") == str(expected[1])
        assert params["cv_task_ratio"] == ratio

    monkeypatch.setattr(module, "_asc_graph_compile_impl", compile_impl)
    module.asc_graph_compile(temp_dir="unused", params=params)
    assert received == [expected]
    assert "ai_core_num" not in params
    assert params["vector_core_num"] == 7
    assert context.get_addition("_op_aicore_num") == 5
    assert context.get_addition("_op_vectorcore_num") == 7


@pytest.mark.parametrize("is_cube", [False, True])
def test_non_mixed_compile_keeps_original_limits(module, monkeypatch, is_cube):
    params = {
        "schedule_results": SimpleNamespace(is_cube_type=lambda: is_cube),
        "vector_core_num": 7,
    }
    monkeypatch.setattr(
        module,
        "CodeGen",
        lambda: SimpleNamespace(get_kernel_task_type=lambda _: "KERNEL_TYPE_AIC_ONLY"),
    )
    received = []
    monkeypatch.setattr(
        module,
        "_asc_graph_compile_impl",
        lambda *args, **kwargs: received.append(kwargs["params"]),
    )
    module.asc_graph_compile(temp_dir="unused", params=params)
    assert len(received) == 1
    assert received[0]["schedule_results"] is params["schedule_results"]
    assert received[0].get("cv_requires_mixed", False) is False
    assert received[0]["vector_core_num"] == 7


@pytest.mark.parametrize("arch", [9201, 9202])
def test_aic_only_on_960_keeps_limits_and_sets_common_fallback_ratio(
    module, monkeypatch, arch
):
    schedule = SimpleNamespace(is_cube_type=lambda: True)
    params = {"schedule_results": schedule, "vector_core_num": 7}
    monkeypatch.setattr(module, "get_soc_spec", lambda _: arch)
    monkeypatch.setattr(
        module,
        "CodeGen",
        lambda: SimpleNamespace(get_kernel_task_type=lambda _: "KERNEL_TYPE_AIC_ONLY"),
    )
    monkeypatch.setattr(
        module, "_asc_graph_compile_impl", lambda *args, **kwargs: kwargs["params"]
    )

    actual = module.asc_graph_compile(temp_dir="unused", params=params)
    assert actual == {**params, "cv_task_ratio": 1}


def test_common_launch_uses_kernel_ratio_instead_of_fixed_two(module, monkeypatch):
    monkeypatch.setattr(
        module, "static_shape_cv_common_compile", lambda **kwargs: (5, 0, False, False)
    )
    context = module.SafetyFusionCtx(
        {},
        None,
        SimpleNamespace(tiling_key=2, file_content=""),
        False,
        3,
        -1,
        [False],
        1,
    )
    assert module._apply_safety_fusion(context) == (
        "#define CUBE_BLOCK_DIM 5\n#define CV_AIV_NUM 5\n#define CV_VEC_WSS 0ULL\n"
    )


def test_session_platform_limits_are_normalized_without_operator_overrides(
    module, monkeypatch
):
    context = OpContext(None, None)
    schedule = SimpleNamespace(is_cube_type=lambda: True, is_conv_type=lambda: False)
    monkeypatch.setattr(
        module,
        "get_soc_spec",
        lambda key: {"cube_core_cnt": 5, "vector_core_cnt": 7}[key],
    )
    monkeypatch.setattr(module, "get_context", lambda: context)
    monkeypatch.setattr(
        module,
        "CodeGen",
        lambda: SimpleNamespace(
            get_kernel_task_type=lambda _: "KERNEL_TYPE_MIX_AIC_1_2"
        ),
    )
    received = []
    monkeypatch.setattr(
        module,
        "_asc_graph_compile_impl",
        lambda *args, **kwargs: received.append(
            (
                kwargs["params"]["ai_core_num"],
                kwargs["params"]["vector_core_num"],
                context.get_addition("_op_aicore_num"),
                context.get_addition("_op_vectorcore_num"),
            )
        ),
    )
    module.asc_graph_compile(
        temp_dir="unused",
        params={"schedule_results": schedule, "vector_core_num": None},
    )
    assert received == [(5, 7, "5", "7")]
    assert context.get_addition("_op_aicore_num") is None
    assert context.get_addition("_op_vectorcore_num") is None


@pytest.mark.parametrize(
    "aic,aiv,expected", [(1, 56, (1, 56)), (28, 1, (28, 1)), (100, 100, (28, 56))]
)
def test_native_selection_keeps_independent_limits(module, aic, aiv, expected):
    assert (
        module.normalize_cv_core_limits(
            aic, aiv, "KERNEL_TYPE_MIX_AIC_1_2", pair_mixed=False
        )
        == expected
    )


@pytest.mark.parametrize("common_only", [False, True])
def test_dynamic_compile_selects_available_kernel_entry(
    module, monkeypatch, tmp_path, common_only
):
    class Schedule:
        get_name = staticmethod(lambda: "dynamic_mm")
        get_input_num = staticmethod(lambda: 2)
        get_output_num = staticmethod(lambda: 1)
        is_cube_type = staticmethod(lambda: True)
        is_conv_type = staticmethod(lambda: False)
        get_cube_attributes = staticmethod(lambda: None)

    device = tmp_path / "device" / "cv_common"
    device.mkdir(parents=True)
    (device / "dynamic_mm_op_kernel.cpp").write_text("common entry")
    monkeypatch.setattr(module, "CodeGen", lambda: object())
    monkeypatch.setattr(module, "is_cross_compile", lambda _: False)
    monkeypatch.setattr(
        module,
        "generate_device_and_host_code",
        lambda **_: ("" if common_only else "ub entry", {}),
    )
    monkeypatch.setattr(module, "is_static_compile", lambda *_: False)
    monkeypatch.setattr(
        module, "ascbc_matmul_kernel_dynamic_tiling_pro", lambda *a, **k: None
    )
    monkeypatch.setattr(module, "dynamic_shape_compile", lambda *a, **k: None)
    monkeypatch.setattr(module, "asc_graph_compile_post", lambda *a, **k: None)
    monkeypatch.setattr(module, "replace_kernel", lambda **k: None)
    monkeypatch.setattr(module, "timestamp_set", lambda *a, **k: None)
    captured = []
    monkeypatch.setattr(
        module,
        "ascbc_kernel_compile",
        lambda *a, **k: (
            captured.append(k["temp_build_dir"]) or ("kernel.o", "kernel.json")
        ),
    )
    module._asc_graph_compile_impl(
        ("kernel0",),
        temp_dir=str(tmp_path),
        params={"schedule_results": Schedule, "vector_core_num": 7},
    )
    assert captured == [str(device if common_only else device.parent)]


@pytest.mark.parametrize(
    "aic,aiv,keys,expected_calls,expected_limits,regenerated,ratio",
    [
        (1, 56, [0x4001], [(1, 56)], (1, 56), False, 2),
        (1, 1, [0x4001], [(1, 1)], (1, 1), False, 2),
        (5, 7, [2, 2], [(5, 7), (3, 6)], (3, 6), True, 2),
        (5, 7, [2, 2], [(5, 7), (5, 5)], (5, 5), True, 1),
        (5, 7, [2, 0x4001], [(5, 7), (3, 6)], (5, 7), False, 2),
        (5, None, [2], [(5, 0)], (5, None), False, 2),
    ],
)
def test_native_key_controls_budget_retiling(
    module,
    monkeypatch,
    aic,
    aiv,
    keys,
    expected_calls,
    expected_limits,
    regenerated,
    ratio,
):
    module.AscendCLogLevel.LOG_INFO = "info"
    context = OpContext(str(aic), str(aiv) if aiv is not None else None)
    context.get_compile_info = lambda: {}
    monkeypatch.setattr(module, "get_context", lambda: context)
    monkeypatch.setattr(
        module,
        "CodeGen",
        lambda: SimpleNamespace(is_cv_safety_aiv_only=lambda key, batch: key == 0x4001),
    )
    calls, writes, generations = [], [], []

    def native_tiling(*args):
        calls.append(
            (
                int(context.get_addition("_op_aicore_num")),
                int(context.get_addition("_op_vectorcore_num") or 0),
            )
        )
        return SimpleNamespace(
            tiling_key=keys[len(calls) - 1], tiling_data=[], file_content=""
        ), 1

    monkeypatch.setattr(module, "_process_tiling_info", native_tiling)
    monkeypatch.setattr(
        module,
        "create_matmul_tiling_data",
        lambda ctx, *a, **k: writes.append(k["native_core_limits"]),
    )
    monkeypatch.setattr(
        module, "generate_device_and_host_code", lambda **k: generations.append(k)
    )
    params = {
        "cv_requires_mixed": aiv is not None,
        "ai_core_num": aic,
        "vector_core_num": aiv,
    }
    vector_limit = module.ascbc_matmul_kernel_tiling_pro(
        (
            dict(shape=(8, 8), dtype="float32"),
            dict(shape=(8, 8), dtype="float32"),
            dict(shape=(8, 8), dtype="float32"),
            "kernel",
        ),
        temp_dir="unused",
        graph_name="graph",
        kernel_name="kernel",
        input_num=2,
        output_num=1,
        use_list_tensor_desc=False,
        cube_attrs={"cube_attributes": dict(input_num=2, is_batch=False)},
        tiling_key_list=[-1],
        vector_core_num=aiv,
        compile_params=params,
        cv_task_ratio=ratio,
    )
    assert calls == expected_calls
    assert (params["ai_core_num"], params["vector_core_num"]) == expected_limits
    assert vector_limit == expected_limits[1]
    assert bool(generations) == regenerated
    assert writes == [(expected_limits[0], expected_limits[1] or 0)]
    assert context.values == {
        "_op_aicore_num": str(aic),
        "_op_vectorcore_num": str(aiv) if aiv is not None else None,
    }


@pytest.mark.parametrize("cube_attrs", [None, {}, {"cube_attributes": {}}])
def test_missing_cube_attributes_preserve_vector_limit(module, cube_attrs):
    assert (
        module.ascbc_matmul_kernel_tiling_pro(
            (),
            temp_dir="unused",
            graph_name="graph",
            kernel_name="kernel",
            input_num=2,
            output_num=1,
            use_list_tensor_desc=False,
            cube_attrs=cube_attrs,
            tiling_key_list=[-1],
            vector_core_num=7,
        )
        == 7
    )


@pytest.mark.parametrize("key", [0x20001, 0x20002, 258])
def test_single_aiv_uses_common_for_unsupported_ub_templates(module, key):
    tiling = SimpleNamespace(tiling_key=key)
    assert module._should_use_safety_fusion(0, key, tiling, None, False, task_ratio=1)
