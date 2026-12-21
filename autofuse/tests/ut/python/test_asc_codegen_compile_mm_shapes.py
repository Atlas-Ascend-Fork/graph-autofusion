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
def compiler():
    with load_asc_codegen_compile_module() as module:
        module.AscendCLogLevel.LOG_INFO = "info"
        yield module


@pytest.mark.parametrize(
    "a,b,transpose_a,transpose_b,expected",
    [
        ((2, 1, 32, 1536), (1, 2, 1536, 64), False, False, (2, 2, 32, 64)),
        ((3, 1, 32, 1536), (1, 3, 1536, 64), False, False, (3, 3, 32, 64)),
        ((2, 1, 3, 32, 64), (1, 4, 1, 64, 16), False, False, (2, 4, 3, 32, 16)),
        ((2, 1, 1536, 32), (1, 2, 64, 1536), True, True, (2, 2, 32, 64)),
        ((32, 64), (2, 64, 16), False, False, (2, 32, 16)),
        ((2, 32, 64), (64, 16), False, False, (2, 32, 16)),
        ((2, 32, 64), (2, 64, 16), False, False, (2, 32, 16)),
        ((32, 64), (64, 16), False, False, (32, 16)),
        ((-1, 32, 64), (-1, 64, 16), False, False, (-1, 32, 16)),
        ((-1, 1, 32, 64), (1, -1, 64, 16), False, False, (-1, -1, 32, 16)),
    ],
)
def test_cube_output_uses_input_batch_broadcast(
    compiler, a, b, transpose_a, transpose_b, expected
):
    # The vector output may broadcast further; its descriptor must stay intact.
    vector_output = dict(shape=(4, *expected), dtype="float32")
    _, outputs, _ = compiler._build_mm_args(
        [
            dict(shape=a, dtype="float32"),
            dict(shape=b, dtype="float32"),
            vector_output,
            "kernel",
        ],
        2,
        dict(value=transpose_a),
        dict(value=transpose_b),
    )
    assert outputs[0]["shape"] == expected
    assert outputs[0]["ori_shape"] == expected
    assert vector_output == dict(shape=(4, *expected), dtype="float32")


def test_cube_output_rejects_incompatible_batch_shapes(compiler):
    with pytest.raises(ValueError, match="batch dimensions cannot broadcast"):
        compiler._build_mm_args(
            [
                dict(shape=(2, 32, 64), dtype="float32"),
                dict(shape=(3, 64, 16), dtype="float32"),
                dict(shape=(3, 32, 16), dtype="float32"),
                "kernel",
            ],
            2,
            dict(value=False),
            dict(value=False),
        )


@pytest.mark.parametrize(
    "a,b,specialized,transpose_a,transpose_b,bias,expected",
    [
        ((12, -1, 64), (12, 64, 100), (12, 50, 64), False, False, False, (12, 50, 100)),
        ((-1, 64), (100, 64), (50, 64), False, True, False, (50, 100)),
        ((64, -1), (64, 100), (64, 50), True, False, False, (50, 100)),
        ((-1, 64), (64, 100), (1, 50, 64), False, False, False, (50, 100)),
        ((12, -1, 64), (12, 64, 100), (12, 50, 64), False, False, True, (12, 50, 100)),
        ((50, 64), (64, 100), None, False, False, False, (50, 100)),
    ],
)
def test_static_native_tiling_uses_specialized_inputs(
    compiler, monkeypatch, a, b, specialized, transpose_a, transpose_b, bias, expected
):
    inputs = [dict(shape=a, dtype="float16"), dict(shape=b, dtype="float16")]
    if bias:
        inputs.append(dict(shape=(100,), dtype="float16"))
    shapes = [specialized, b, (1, 1, 100)] if specialized else None
    if not bias and shapes:
        shapes = shapes[:2]
    captured = {}

    def native_tiling(is_batch, compile_info, actual_inputs, outputs, attrs, keys):
        captured.update(inputs=actual_inputs, output=outputs[0]["shape"])
        return SimpleNamespace(tiling_key=2, tiling_data=[], file_content=""), 1

    monkeypatch.setattr(compiler, "_process_tiling_info", native_tiling)
    monkeypatch.setattr(
        compiler, "create_matmul_tiling_data", lambda *args, **kwargs: None
    )
    compiler.ascbc_matmul_kernel_tiling_pro(
        (*inputs, dict(shape=expected, dtype="float32"), "kernel"),
        temp_dir="unused",
        graph_name="graph",
        kernel_name="kernel",
        input_num=len(inputs),
        output_num=1,
        use_list_tensor_desc=False,
        cube_attrs={
            "cube_attributes": dict(
                input_num=len(inputs),
                is_batch=len(a) == 3,
                transpose_x1=transpose_a,
                transpose_x2=transpose_b,
                input_shapes=shapes,
            )
        },
        tiling_key_list=[-1],
    )
    assert captured["output"] == expected
    assert all(dim >= 0 for tensor in captured["inputs"] for dim in tensor["shape"])
    assert captured["inputs"][0]["shape"] != a or -1 not in a
    assert inputs[0]["shape"] == a
    if bias:
        assert captured["inputs"][2]["shape"] == (100,)


@pytest.mark.parametrize(
    "shapes", [None, [], [[12, 50, 65]], [[12, -1, 64]], [[2, 12, 50, 64]]]
)
def test_static_shape_mismatch_is_rejected_before_native_tiling(compiler, shapes):
    with pytest.raises(ValueError, match="[Ss]tatic|[Ss]pecialized"):
        compiler._resolve_static_mm_args([dict(shape=(12, -1, 64))], 1, shapes)


def test_dynamic_native_shapes_remain_runtime_values(compiler, monkeypatch):
    captured = {}
    monkeypatch.setattr(
        compiler,
        "create_matmul_dynamic_tiling_data",
        lambda directory, cube_info: captured.update(inputs=cube_info[4]),
    )
    compiler.ascbc_matmul_kernel_dynamic_tiling_pro(
        (
            dict(shape=(12, -1, 64), dtype="float16"),
            dict(shape=(12, 64, 100), dtype="float16"),
            dict(shape=(12, -1, 100), dtype="float16"),
            "kernel",
        ),
        temp_dir="unused",
        graph_name="graph",
        kernel_name="kernel",
        input_num=2,
        output_num=1,
        use_list_tensor_desc=False,
        cube_attrs={
            "cube_attributes": dict(
                input_num=2, is_batch=True, input_shapes=[[12, 50, 64], [12, 64, 100]]
            )
        },
    )
    assert captured["inputs"][0]["shape"] == (12, -1, 64)


@pytest.mark.parametrize(
    "native_key,vector_key,is_batch,is_conv,expected",
    [
        (2, 0, False, False, 2),
        (18, 1, False, False, 18),
        (66, 0, True, False, 66),
        (131074, 1, False, False, 131074),
        (258, -1, True, False, 258),
        (1, 1, False, False, 1),
        (66, 0, False, True, 66),
        (66, 1, False, True, 66),
    ],
)
def test_static_runtime_key_matches_device_entry(
    compiler, monkeypatch, native_key, vector_key, is_batch, is_conv, expected
):
    monkeypatch.setattr(
        compiler, "static_shape_cv_compile", lambda **kwargs: vector_key
    )
    monkeypatch.setattr(
        compiler,
        "static_shape_cv_common_compile",
        lambda **kwargs: (4, 0, False, False),
    )
    info = SimpleNamespace(tiling_key=native_key, file_content="")
    context = compiler.StaticCompileContext(
        "kernel", "unused", "graph", 4, False, "", ""
    )
    cube_info = [4, is_batch, 4, [False], False]
    content = compiler.template_decider(context, info, cube_info, is_conv=is_conv)
    assert f"#define CUBE_TILING_KEY {expected}\n" in content
    if is_conv or native_key in (2, 18, 66, 131074, 1):
        assert ("#define CV_UB_NO_DB 1" in info.file_content) == (vector_key == 0)
        assert ("#define CV_UB_DB 1" in info.file_content) == (vector_key != 0)
    else:
        assert "#define CV_SAFETY_FUSION 1" in info.file_content


@pytest.mark.parametrize("rank", [3, 6, 8])
@pytest.mark.parametrize(
    "transpose_a,transpose_b",
    [(False, False), (True, False), (False, True), (True, True)],
)
def test_highrank_native_tiling_folds_dense_prefix_without_mutating_logical_shapes(
    compiler, monkeypatch, rank, transpose_a, transpose_b
):
    from copy import deepcopy

    prefix = [2, 1, 3, 1, 5, 7][: rank - 2]
    shapes = [
        prefix + ([33, 17] if transpose_a else [17, 33]),
        prefix + ([1, 33] if transpose_b else [33, 1]),
        prefix + [17, 1],
    ]
    tensors = [
        dict(shape=tuple(s), ori_shape=tuple(s), total_shape=tuple(s), format="ND")
        for s in shapes
    ]
    original = deepcopy(tensors)
    attrs = [
        dict(name="transpose_x1", value=transpose_a),
        dict(name="transpose_x2", value=transpose_b),
    ]
    captured = {}

    def native_tiling(op_type, compile_info, inputs, outputs, *args):
        captured.update(inputs=inputs, outputs=outputs)
        return dict(tiling_data=b"", tiling_key=2, workspaces=[0], block_dim=1)

    monkeypatch.setattr(compiler, "TilingInfo", SimpleNamespace)
    monkeypatch.setattr(compiler, "do_op_tiling", native_tiling)
    monkeypatch.setattr(compiler, "gen_static_shape_v2", lambda *args: "")
    compiler._process_tiling_info(True, {}, tensors[:2], tensors[2:], attrs, [-1])
    batch = 1
    for dim in prefix:
        batch *= dim
    folded = rank > 6
    assert captured["inputs"][0]["shape"] == (
        (batch, *shapes[0][-2:]) if folded else tuple(shapes[0])
    )
    assert captured["inputs"][1]["shape"] == (
        (batch, *shapes[1][-2:]) if folded else tuple(shapes[1])
    )
    assert captured["outputs"][0]["shape"] == (
        (batch, 17, 1) if folded else tuple(shapes[2])
    )
    assert tensors == original


@pytest.mark.parametrize(
    "mutation",
    [
        "prefix",
        "strides",
        "format",
        "ori_shape",
        "matrix",
        "zero",
        "overflow",
        "total_shape",
        "bias",
        "rank2",
    ],
)
def test_highrank_native_prefix_keeps_unsupported_descriptors_unchanged(
    compiler, mutation
):
    from copy import deepcopy

    prefix = [2, 1, 3, 1, 5]
    shapes = [prefix + [17, 33], prefix + [33, 1], prefix + [17, 1]]
    tensors = [dict(shape=s, ori_shape=list(s), format="ND") for s in shapes]
    inputs, outputs = tensors[:2], tensors[2:]
    if mutation == "prefix":
        inputs[1]["shape"][:2] = [1, 2]
        inputs[1]["ori_shape"] = list(inputs[1]["shape"])
    elif mutation == "strides":
        inputs[1]["strides"] = [1]
    elif mutation == "format":
        outputs[0]["format"] = "FRACTAL_NZ"
    elif mutation == "ori_shape":
        inputs[0]["ori_shape"] = [99]
    elif mutation == "matrix":
        outputs[0]["shape"][-2] = 18
        outputs[0]["ori_shape"] = list(outputs[0]["shape"])
    elif mutation == "zero":
        inputs[0]["shape"][0] = 0
    elif mutation == "overflow":
        for tensor in tensors:
            tensor["shape"][:2] = [1 << 62, 4]
            tensor["ori_shape"] = list(tensor["shape"])
    elif mutation == "total_shape":
        outputs[0]["total_shape"] = [3]
    elif mutation == "bias":
        inputs.append(dict(shape=[17], format="ND"))
    elif mutation == "rank2":
        for tensor in tensors:
            tensor["shape"] = tensor["shape"][-2:]
            tensor["ori_shape"] = list(tensor["shape"])
    original = deepcopy((inputs, outputs))
    normalized_inputs, normalized_outputs = compiler._normalize_dense_bmm_batch_prefix(
        inputs, outputs, []
    )
    assert normalized_inputs is inputs and normalized_outputs is outputs
    assert (inputs, outputs) == original


@pytest.mark.parametrize("key", [2, 258, 514, 770])
def test_dense_batch_query_preserves_native_strategy_and_payload(
    compiler, monkeypatch, key
):
    from copy import deepcopy

    inputs = [
        dict(shape=(65, 17, 33), ori_shape=(65, 17, 33), format="ND"),
        dict(shape=(65, 33, 1), ori_shape=(65, 33, 1), format="ND"),
    ]
    outputs = [dict(shape=(65, 17, 1), total_shape=(65, 17, 65), format="ND")]
    original = deepcopy((inputs, outputs))
    calls = []
    payload = bytes(range(56))
    monkeypatch.setattr(compiler, "TilingInfo", SimpleNamespace)
    monkeypatch.setattr(compiler, "gen_static_shape_v2", lambda *args: "")

    def native(op_type, compile_info, actual_inputs, actual_outputs, *args):
        calls.append(deepcopy((actual_inputs, actual_outputs)))
        return dict(tiling_data=payload, tiling_key=key, workspaces=[123], block_dim=32)

    monkeypatch.setattr(compiler, "do_op_tiling", native)
    keys = [-1]
    info, blocks = compiler._process_tiling_info(True, {}, inputs, outputs, [], keys)
    assert calls == [original]
    assert (inputs, outputs) == original
    assert info.tiling_data == payload and info.tiling_key == key and keys == [key]
    assert info.static_workspace_size == 123 and blocks == 32


@pytest.mark.parametrize("prefix", [(210,), (2, 105), (2, 1, 3, 35)])
@pytest.mark.parametrize("n", [1, 65])
def test_existing_dense_bmm_keeps_native_descriptors_and_tiling(
    compiler, monkeypatch, prefix, n
):
    inputs = [
        dict(shape=(*prefix, 17, 33), ori_shape=(*prefix, 17, 33), format="ND"),
        dict(shape=(*prefix, 33, n), ori_shape=(*prefix, 33, n), format="ND"),
    ]
    outputs = [dict(shape=(*prefix, 17, n), ori_shape=(*prefix, 17, n), format="ND")]
    calls = []
    monkeypatch.setattr(compiler, "TilingInfo", SimpleNamespace)
    monkeypatch.setattr(compiler, "gen_static_shape_v2", lambda *args: "")

    def native(op_type, compile_info, actual_inputs, actual_outputs, *args):
        calls.append((actual_inputs, actual_outputs))
        return dict(
            tiling_data=b"native", tiling_key=258, workspaces=[123], block_dim=32
        )

    monkeypatch.setattr(compiler, "do_op_tiling", native)
    info, blocks = compiler._process_tiling_info(True, {}, inputs, outputs, [], [-1])
    assert len(calls) == 1
    assert calls[0] == (inputs, outputs)
    assert (
        info.tiling_data == b"native"
        and info.static_workspace_size == 123
        and blocks == 32
    )


@pytest.mark.parametrize("key", [2, 258, 274, 322, 514, 770])
@pytest.mark.parametrize(
    "is_batch,output_broadcast", [(False, True), (True, False), (True, True)]
)
def test_native_iterbatch_ub_is_scoped_to_bmm_output_broadcast(
    compiler, key, is_batch, output_broadcast
):
    info = SimpleNamespace(tiling_key=key)
    cube_info = [2, is_batch, 32, [False], False, [], [], output_broadcast]
    supported = key == 2 or (is_batch and output_broadcast and (key & ~0xF0) == 258)
    assert compiler._should_use_safety_fusion(
        0, key & ~0xF0, info, cube_info, False
    ) == (not supported)


@pytest.mark.parametrize(
    "key,output_broadcast,cv_task_ratio",
    [(258, True, 2), (274, True, 2), (258, False, 2), (770, True, 2), (258, True, 1)],
)
def test_native_iterbatch_static_headers_keep_typed_payload_and_full_batch_reserve(
    compiler, monkeypatch, key, output_broadcast, cv_task_ratio
):
    files = {}
    monkeypatch.setattr(
        compiler,
        "generate_file",
        lambda path, name, content: files.update({path.rstrip("/"): content}),
    )
    monkeypatch.setattr(compiler, "_write_matmul_host_tiling_files", lambda *args: None)
    context = SimpleNamespace(temp_dir="tmp", cv_task_ratio=cv_task_ratio)
    info = SimpleNamespace(
        tiling_key=key, file_content="// native payload\n", static_workspace_size=0
    )
    cube_info = [
        2,
        True,
        32,
        [False],
        False,
        [dict(dtype="float16")],
        [dict(dtype="float16")],
        output_broadcast,
    ]
    compiler.create_matmul_tiling_data(
        context, info, cube_info, native_core_limits=(1, 64)
    )
    native = cv_task_ratio == 2 and output_broadcast and (key & ~0xF0) == 258
    host, device = files["tmp/host"], files["tmp/device"]
    assert "#define CV_COMPILED_AIC_LIMIT 1U" in host
    assert "#define CV_COMPILED_AIV_LIMIT 64U" in host
    assert "CV_COMPILED_AIC_LIMIT" not in device
    assert (
        "GET_TILING_DATA_PTR_WITH_STRUCT(BatchMatMulV3IterBatchBasicTilingData" in host
    ) == native
    assert (".iterBatchL0" in host) == native
    assert ("#define CV_NATIVE_ITERBATCH_FUSION 1" in host) == native
    assert ("#define CV_NATIVE_ITERBATCH_FUSION 1" in device) == native


def test_native_iterbatch_rejects_an_inconsistent_db_vector_selection(
    compiler, monkeypatch
):
    monkeypatch.setattr(compiler, "static_shape_cv_compile", lambda **kwargs: 1)
    context = compiler.StaticCompileContext(
        "kernel", "unused", "graph", 32, False, "", ""
    )
    info = SimpleNamespace(tiling_key=258, file_content="")
    cube_info = [2, True, 32, [False], False, [], [], True]
    with pytest.raises(RuntimeError, match="non-DB"):
        compiler.template_decider(context, info, cube_info)
