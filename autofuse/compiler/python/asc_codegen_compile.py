#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# -------------------------------------------------------------------
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

__version__ = "2.0.0"

import os
import subprocess
import shutil
import tempfile
import platform
import json
import time
import fcntl
from collections import namedtuple
from contextlib import contextmanager

from asc_op_compile_base.common.buildcfg import get_current_build_config
from asc_op_compile_base.asc_op_compiler.compile_op import (
    CommonUtility,
    AscendCLogLevel,
)
from asc_op_compile_base.common.platform.platform_info import get_soc_spec
import asc_op_compile_base.common.utils.log as logger
from asc_op_compile_base.asc_op_compiler.get_op_tiling import (
    TilingInfo,
    _change_param_name_to_name,
    gen_static_shape_v2,
)
from asc_op_compile_base.asc_op_compiler.op_tiling import do_op_tiling
from asc_op_compile_base.common.context import get_context

# Python3 lib pyautofuse.so
from .pyautofuse import Schedule, CodeGen, ascir
from .ascbc_kernel_compile import ascbc_kernel_compile, camel_to_snake
from .compile_adapter import TILING_HEADER_FILES, get_pgo_env_flag, get_pgo_topn


def _log_warning(message, *args):
    warning = getattr(logger, "warning", None)
    if warning is None:
        warning = getattr(logger, "warn")
    warning(message, *args)


PYF_PATH = os.path.dirname(os.path.realpath(__file__))
ASCEND_PATH = os.path.join(PYF_PATH, "..", "..", "..")
timestamp_list = []
HOST_TILING_COMPILE_JOBS = 32
# A negative runner return is reported by the POSIX process exit status.
PGO_PREFLIGHT_EXITS = (256 - 13, 256 - 12)
PGO_STOP_FAILED_EXIT = 256 - 6
_HOST_SOURCE_EXTENSIONS = (".cpp", ".h", ".hpp")
TILING_FIXED_CPP_FILES = {
    "BCubeKernelTilingWrapperCpp": "cube_kernel_tiling_wrapper.cpp",
    "CubeKernelTilingWrapperCpp": "cube_kernel_tiling_wrapper.cpp",
}
_SUPPORTED_CROSS_COMPILE_PREFIXES = {
    ("linux", "aarch64"): "aarch64-linux-gnu-",
    ("linux", "x86_64"): "x86_64-linux-gnu-",
}

_CV_TASK_RATIOS = {"KERNEL_TYPE_MIX_AIC_1_1": 1, "KERNEL_TYPE_MIX_AIC_1_2": 2}

StaticCompileContext = namedtuple(
    "StaticCompileContext",
    [
        "kernel_name",
        "temp_dir",
        "graph_name",
        "vector_core_num",
        "is_cross_compile_flag",
        "cross_compiler_prefix",
        "target_machine",
        "cv_task_ratio",
    ],
    defaults=[2],
)

CodegenCompileContext = namedtuple(
    "CodegenCompileContext",
    [
        "extra_params",
        "vector_core_num",
        "ai_core_num_limited",
        "device_id",
        "static_compile_vector_core_num",
    ],
)

CrossCompileInfo = namedtuple(
    "CrossCompileInfo",
    ["is_cross_compile_flag", "cross_compiler_prefix", "target_machine"],
)

HostCompileContext = namedtuple(
    "HostCompileContext",
    [
        "graph_name",
        "kernel_name",
        "host_build_dir",
        "is_last_compile",
        "is_static_shape",
        "is_cube",
    ],
)

ShapeCompileContext = namedtuple(
    "ShapeCompileContext", ["kernel_name", "temp_dir", "graph_name"]
)

ConvArgsConfig = namedtuple(
    "ConvArgsConfig",
    [
        "input_num",
        "data_format",
        "has_bias",
        "has_scale0",
        "is_extend_conv2d",
    ],
    defaults=[False, False, False],
)

ACT_CONV2D_V2_TILING_OP_TYPE = "ActConv2DV2"
ACT_EXTEND_CONV2D_TILING_OP_TYPE = "ActExtendConv2D"


def _get_conv_tiling_op_type(is_extend_conv2d):
    """Return the isolated ActConv operator type used for host tiling."""
    if is_extend_conv2d:
        return ACT_EXTEND_CONV2D_TILING_OP_TYPE
    return ACT_CONV2D_V2_TILING_OP_TYPE


def get_target_machine(params):
    host_env_cpu = params.get("host_env_cpu", "")
    if host_env_cpu:
        return host_env_cpu
    return platform.machine()


def is_cross_compile(params):
    host_env_cpu = params.get("host_env_cpu", "")
    native_machine = platform.machine()
    result = host_env_cpu != "" and host_env_cpu != native_machine
    return result


def get_cross_compiler_prefix(params):
    host_env_os = params.get("host_env_os", "")
    host_env_cpu = params.get("host_env_cpu", "")
    prefix = _SUPPORTED_CROSS_COMPILE_PREFIXES.get((host_env_os, host_env_cpu))
    if prefix is None:
        raise ValueError(
            f"Unsupported cross-compile configuration: host_env_os='{host_env_os}', "
            f"host_env_cpu='{host_env_cpu}'. "
            f"Supported: {list(_SUPPORTED_CROSS_COMPILE_PREFIXES.keys())}"
        )
    return prefix


def get_native_host_so_path(host_build_dir, kernel_name):
    return os.path.join(host_build_dir + "_native", f"lib{kernel_name}.so")


def _copy_host_source_files(src_dir, dst_dir):
    os.makedirs(dst_dir, exist_ok=True)
    for item in os.listdir(src_dir):
        src_path = os.path.join(src_dir, item)
        if os.path.isfile(src_path):
            if item.endswith(_HOST_SOURCE_EXTENSIONS):
                shutil.copy2(src_path, os.path.join(dst_dir, item))
        elif os.path.isdir(src_path):
            _copy_host_source_files(src_path, os.path.join(dst_dir, item))


# GE 运行时对交付 so 实际 dlsym 的对外 ABI 符号（清单单一来源见
# docs/zh/autofuse/design/features/auto_tiling.md S11："正式 ABI 以 GE/TorchAir 实际加载的符号为准"）。
# codegen 新增 GE 消费接口或 CV 场景纳入瘦身时必须同步此清单
# （注意 TilingFuncVec/GetTilingDataSizeVec 当前仅在 CV 分支生成，见 codegen_tiling.cpp GenExternTilingFunc）
VV_SLIM_EXPORT_SYMBOLS = [
    "TilingFunc",
    "TilingParse",
    "InferShape",
    "GetSymbolTilingCacheKey",
    "DfxInputSymbolInfo",
    "GetTilingDataSize",
    "GetKernelBin",
]


def generate_export_map(host_build_dir):
    lines = ["{"]
    lines.append("  global:")
    lines.extend("    %s;" % sym for sym in VV_SLIM_EXPORT_SYMBOLS)
    lines.append("  local: *;")
    lines.append("};")
    with open(os.path.join(host_build_dir, "export.map"), "w") as map_file:
        map_file.write("\n".join(lines) + "\n")


def strip_slim_so(so_path, cross_compiler_prefix=None):
    strip_tool = (cross_compiler_prefix or "") + "strip"
    try:
        size_before = os.path.getsize(so_path)
        ret = subprocess.run([strip_tool, so_path], capture_output=True, text=True)
    except OSError as e:
        # so 缺失或 strip 工具（含交叉前缀）不在 PATH：告警降级为未瘦身交付，不阻断编译
        _log_warning("[SOSIZE] strip %s failed: %s", so_path, str(e))
        return
    if ret.returncode != 0:
        _log_warning("[SOSIZE] strip %s failed: %s", so_path, ret.stderr)
        return
    logger.info(
        "[SOSIZE] strip %s: %d bytes -> %d bytes",
        so_path,
        size_before,
        os.path.getsize(so_path),
    )


def compile_native_host_so(host_ctx):
    (
        graph_name,
        kernel_name,
        host_build_dir,
        is_last_compile,
        is_static_shape,
        is_cube,
    ) = host_ctx
    native_build_dir = host_build_dir + "_native"
    if os.path.exists(native_build_dir):
        shutil.rmtree(native_build_dir)
    _copy_host_source_files(host_build_dir, native_build_dir)
    ascbc_host_compile(host_ctx._replace(host_build_dir=native_build_dir))


CV_COMMON_MIX_WHITE_LIST = [
    4097,
    4113,
    4161,
    4177,
    8193,
    8209,
    8257,
    8273,
    12289,
    12305,
    12353,
    12369,
    16385,
    16401,
    16449,
    16465,
    32769,
    32785,
    32833,
    32849,
    28673,
    28689,
    28737,
    28753,
    1048577,
    1048593,
    1048641,
    1048657,
    1179649,
    1179665,
    1179713,
    1179729,
    2097153,
    2097169,
    2097217,
    2097233,
    2101249,
    2101265,
    2101313,
    2101329,
    2125825,
    2125841,
    2125889,
    2125905,
    2228225,
    2228241,
    2228289,
    2228305,
]

CV_COMMON_BMM_MIX_WHITE_LIST = [
    513,
    4097,
    4113,
    4161,
    4177,
    8193,
    2097409,
    2097425,
    2097473,
    2097489,
    2101249,
    2101265,
    2101313,
    2101329,
]


def generate_cmake_lists(host_ctx, cross_info=None, slim_export=None):
    (
        graph_name,
        kernel_name,
        host_build_dir,
        is_last_compile,
        is_static_shape,
        is_cube,
    ) = host_ctx
    if slim_export is None:
        # 仅交付编译（VV 第二次 host 编译产物拷入 kernel_meta）收敛导出符号；
        # PGO 等临时 so 需 dlsym GetTilingKeyCount/PgoTilingSearch 等，不得收敛
        slim_export = not is_cube and is_last_compile
    is_cross_compile_flag = cross_info.is_cross_compile_flag if cross_info else False
    target_machine = cross_info.target_machine if cross_info else None
    source = f"################ {kernel_name}.so ################\n"

    machine = platform.machine()
    source += "cmake_minimum_required(VERSION 3.16.0)\n"
    source += "project(asc_codegen)\n"
    source += "set(CMAKE_CXX_STANDARD 17)\n"
    if is_cross_compile_flag and target_machine:
        source += f"link_directories({ASCEND_PATH}/devlib/{target_machine}/\n"
        source += f"                  {ASCEND_PATH}/devlib/device/\n"
    else:
        source += f"link_directories({ASCEND_PATH}/{machine}-linux/lib64/\n"
    source += ")\n\n"

    source += "file(GLOB ALL_CPP_SRCS\n"
    source += "    *tiling_func*.cpp\n"
    source += "    *infershape*.cpp\n"
    if not is_static_shape and is_cube:
        source += "    cube_kernel_tiling_wrapper.cpp\n"
    if is_last_compile:
        source += "    *get_kernel*.cpp\n"
    source += ")\n\n"
    source += f"add_library({kernel_name} SHARED ${{ALL_CPP_SRCS}})\n\n"
    if not is_static_shape and is_cube:
        source += f"target_compile_definitions({kernel_name} PRIVATE _GLIBCXX_USE_CXX11_ABI=0)\n\n"

    opt_level = "-O0" if is_static_shape else "-O2"
    source += (
        f"target_compile_options({kernel_name} PRIVATE\n"
        f"    {opt_level} -fno-common -Werror -Wextra -Wfloat-equal -fvisibility=default -DLOG_CPP"
        f" -ffile-prefix-map=${{CMAKE_CURRENT_SOURCE_DIR}}/=\n)\n\n"
    )
    if slim_export:
        generate_export_map(host_build_dir)
        source += (
            f"target_link_options({kernel_name} PRIVATE"
            f" -Wl,--version-script=${{CMAKE_CURRENT_SOURCE_DIR}}/export.map)\n\n"
        )
    source += f'message(STATUS "Using environment variable ASCEND_INSTALL_PATH: {ASCEND_PATH}")\n'
    # 交叉编译场景仅有libgraph.so的桩文件，libgraph桩已包含graph_base的符号，故link graph；
    # 非交叉编译场景保持link graph_base不变
    graph_lib = "graph" if is_cross_compile_flag else "graph_base"
    source += (
        f"target_link_libraries({kernel_name} PRIVATE tiling_api c_sec ascendalog platform "
        f"error_manager {graph_lib} register)\n"
    )
    if not is_static_shape and is_cube:
        source += f"target_link_libraries({kernel_name} PRIVATE opp_registry)\n"
    source += f"target_include_directories({kernel_name} PRIVATE\n"
    source += f"    {ASCEND_PATH}/include\n"
    source += f"    {ASCEND_PATH}/include/base\n"
    source += f"    {ASCEND_PATH}/include/experiment\n"
    if not is_static_shape and is_cube:
        source += f"    {ASCEND_PATH}/pkg_inc\n"
        source += f"    {ASCEND_PATH}/include/external\n"
    source += f"    {ASCEND_PATH}/{machine}-linux/include\n"
    source += f"    {ASCEND_PATH}/{machine}-linux/pkg_inc/base\n"
    source += f"    {ASCEND_PATH}/{machine}-linux/ascendc/include/highlevel_api/tiling/platform\n"
    source += f"    {ASCEND_PATH}/{machine}-linux/ascendc/include/highlevel_api\n"
    if is_cube:
        source += f"    {ASCEND_PATH}/opp/built-in/op_impl/ai_core/tbe/impl/ascendc/mat_mul_v3\n"
        source += f"    {ASCEND_PATH}/opp/built-in/op_impl/ai_core/tbe/impl/ops_nn/ascendc/mat_mul_v3\n"
        # conv2d tiling 编译统一使用 act_conv 自定义算子路径（tilingdata/tilingkey 单一来源）
        source += f"    {ASCEND_PATH}/opp/built-in/op_impl/ai_core/tbe/impl/ops_nn/ascendc/act_conv\n"
        source += f"    {ASCEND_PATH}/opp/built-in/op_impl/ai_core/tbe/impl/ops_nn/ascendc/act_conv/conv2d_v2\n"
        source += f"    {ASCEND_PATH}/opp/built-in/op_impl/ai_core/tbe/impl/ops_nn/ascendc/act_conv/common\n"
        source += f"    {ASCEND_PATH}/opp/built-in/op_impl/ai_core/tbe/impl/ops_nn/ascendc/common\n"
        source += f"    {ASCEND_PATH}/opp/built-in/op_impl/ai_core/tbe/impl/ops_nn/ascendc/common/act\n"
    source += "    )\n\n"

    with open(host_build_dir + "/CMakeLists.txt", "w") as cmake_file:
        cmake_file.write(source)


def generate_file(dst_dir, file_name, text, append=False):
    os.makedirs(dst_dir, exist_ok=True)
    file_path = os.path.join(dst_dir, file_name)
    mode = "a" if append else "w"
    with open(file_path, mode) as file:
        file.write(text)


def ascbc_host_compile(
    host_ctx,
    cross_info=None,
    slim_export=None,
    failure_log_level=AscendCLogLevel.LOG_ERROR,
):
    (
        graph_name,
        kernel_name,
        host_build_dir,
        is_last_compile,
        is_static_shape,
        is_cube,
    ) = host_ctx
    cross_compiler_prefix = cross_info.cross_compiler_prefix if cross_info else None
    generate_cmake_lists(host_ctx, cross_info=cross_info, slim_export=slim_export)

    if cross_compiler_prefix:
        cmake_command = [
            "cmake",
            "-S",
            ".",
            "-B",
            "./",
            f"-DCMAKE_C_COMPILER={cross_compiler_prefix}gcc",
            f"-DCMAKE_CXX_COMPILER={cross_compiler_prefix}g++",
        ]
    else:
        cmake_command = [
            "cmake",
            "-S",
            ".",
            "-B",
            "./",
            "-DCMAKE_C_COMPILER=gcc",
            "-DCMAKE_CXX_COMPILER=g++",
        ]

    # 运行CMake
    cmake_ret = subprocess.run(
        cmake_command, cwd=host_build_dir, capture_output=True, text=True
    )
    if cmake_ret.returncode != 0:
        CommonUtility.print_compile_log(
            "", f"cmake fail: {cmake_ret.stderr}", failure_log_level
        )
        error_msg = f"execute cmake failed with return code {cmake_ret.returncode}\n"
        error_msg += f"Standard Output:\n{cmake_ret.stdout}\n"
        error_msg += f"Standard Error:\n{cmake_ret.stderr}\n"
        raise Exception(error_msg)

    # 定义 CMake 编译命令
    make_command = ["make", "-C", "./", "-j", str(HOST_TILING_COMPILE_JOBS)]
    # 编译生成so
    make_ret = subprocess.run(
        make_command, cwd=host_build_dir, capture_output=True, text=True
    )
    if make_ret.returncode != 0:
        CommonUtility.print_compile_log(
            "", f"make fail: {make_ret.stderr}", failure_log_level
        )
        error_msg = f"execute cmake failed with return code {make_ret.returncode}\n"
        error_msg += f"Standard Output:\n{make_ret.stdout}\n"
        error_msg += f"Standard Error:\n{make_ret.stderr}\n"
        raise Exception(error_msg)


def gen_valid_name(t_name):
    result = []
    last_was_underscore = False

    for c in t_name:
        if c.isalnum():
            result.append(c)
            last_was_underscore = False
        else:
            if not last_was_underscore:
                result.append("_")
                last_was_underscore = True

    ret_name = "".join(result)

    # 删除开头的下划线
    if ret_name and ret_name[0] == "_":
        ret_name = ret_name[1:]

    # 如果以数字开头，添加前缀
    if ret_name and ret_name[0].isdigit():
        ret_name = "t_" + ret_name

    return ret_name


def is_valid_path(path):
    """
    判断路径是否合法。

    :param path: 路径字符串
    :return: 如果路径合法返回 True，否则返回 False
    """
    try:
        # 尝试获取路径的绝对路径
        os.path.abspath(path)
        return True
    except (TypeError, ValueError):
        # 如果路径无效，会抛出异常
        return False


def check_keys_in_dict(d, keys):
    """
    检查字典中是否缺少指定的键。如果所有指定的键都存在，返回True,

    :param d: 字典
    :param keys: 需要检查的键列表
    """
    # 检查每个键是否在字典中
    for key in keys:
        if key not in d:
            return False  # 如果任何一个键不存在，直接返回false

    # 如果所有键都存在
    return True


def modify_json_file(json_file, host_so, is_cross_compile_flag=False):
    """
    修改json文件中的binFileName/binFileSuffix
    """
    with open(json_file, "r") as f:
        data = json.load(f)
    kernenl_file_name = data["binFileName"]
    lib_file_name = "lib" + kernenl_file_name
    lib_file_suffix = ".so"
    data["binFileName"] = lib_file_name
    data["binFileSuffix"] = lib_file_suffix

    ctypes_so = host_so
    if is_cross_compile_flag:
        host_dir = os.path.dirname(host_so)
        so_name = os.path.basename(host_so)
        ctypes_so = os.path.join(host_dir + "_native", so_name)

    import ctypes

    # 加载共享库
    lib = ctypes.CDLL(ctypes_so)

    # 定义函数参数和返回类型
    lib.GetTilingDataSize.argtypes = []
    lib.GetTilingDataSize.restype = ctypes.c_size_t

    # 调用函数
    tiling_data_size = int(lib.GetTilingDataSize())
    # 自动融合 workspace 默认只有一个
    workspace_num = 1
    data["workspace"]["num"] = workspace_num
    data["workspace"]["size"] = list([-1])
    data["workspace"]["type"] = list([0])
    # GE 开启 memcheck（如 op_debug_config=oom）时会在 tiling 数据按 8 字节对齐后
    # 追加每个输入/输出/workspace 对应的 int64 大小信息（DFX info），以及
    # dfx(atomicIndex) 槽位。kernel JSON 的 parameters 已按 input/output/workspace 排布
    # （末尾含 workspace 占位），与 GE ConstructDfxInfo 追加的 args_size_vec 数量一致，
    # 不能再额外加 workspace_num。opParaSize 作为 tiling+DFX 缓冲区容量，需要预留
    # 对齐 padding、atomicIndex 槽位和 DFX 参数大小空间，与 asc_op_compile_base 的
    # opParaSize 公式保持一致；非 oom 场景仅需为 atomicIndex 预留 8 字节。
    aligned_tiling_size = (tiling_data_size + 8 - 1) // 8 * 8
    dfx_arg_count = len(data.get("parameters") or [])
    op_debug_config = get_current_build_config("tir.op_debug_config") or ""
    if "oom" in op_debug_config:
        data["opParaSize"] = aligned_tiling_size + 8 + dfx_arg_count * 8
    else:
        data["opParaSize"] = tiling_data_size + 8
    CommonUtility.print_compile_log(
        "",
        f"{kernenl_file_name} tiling size: {tiling_data_size} bytes, "
        f"opParaSize: {data['opParaSize']} bytes",
        AscendCLogLevel.LOG_INFO,
    )
    with open(json_file, "w") as f:
        json.dump(data, f, indent=4)


def timestamp_set(is_start_stamp, graph_name, stage, need_report=False):
    """
    设置时间戳列表
    """
    timestamp = time.time_ns()
    if is_start_stamp:
        timestamp_list.append(timestamp)
    else:
        start = timestamp_list[-1]
        cost_time = timestamp - start
        timestamp_list[-1] = cost_time
        ascir.utils.duration_record([stage, graph_name], int(start), int(cost_time))
    if need_report:
        ascir.utils.report_durations()


def ascendc_clean(temp_dir):
    src_directory = os.getcwd()
    keep_dirs = {"host", "device"}
    deleted_files = 0
    deleted_dirs = 0
    # 遍历目录中的所有条目
    for entry in os.listdir(temp_dir):
        entry_path = os.path.join(temp_dir, entry)
        # 检查是否是文件或目录
        if os.path.isfile(entry_path):
            # 如果是文件，直接删除
            os.remove(entry_path)
            deleted_files += 1
        else:
            # 如果是目录，检查是否需要保留
            if entry not in keep_dirs:
                shutil.rmtree(entry_path)
                deleted_dirs += 1
    if deleted_files > 0 or deleted_dirs > 0:
        CommonUtility.print_compile_log(
            "",
            f"clean {temp_dir}: deleted {deleted_files} files, {deleted_dirs} dirs",
            AscendCLogLevel.LOG_INFO,
        )
    os.chdir(src_directory)


def static_shape_kernel_proc(kernel_src, temp_dir, kernel_type, use_cv_common=None):
    import re

    base_device_files = os.path.basename(kernel_src)
    if use_cv_common and use_cv_common[0]:
        kernel_file = os.path.join(temp_dir, "device", "cv_common", base_device_files)
    else:
        kernel_file = os.path.join(temp_dir, "device", base_device_files)

    with open(kernel_file, "r", encoding="utf-8") as file:
        code = file.read()

    # 使用正则表达式进行替换
    code = re.sub(
        r"GET_TILING_DATA\(t, gm_tiling_data\);", "const AutofuseTilingData t;", code
    )
    code = re.sub(
        r"GM_ADDR workspace, AutofuseTilingData& t",
        "GM_ADDR workspace, const AutofuseTilingData& t",
        code,
    )
    if kernel_type is not None:
        code = re.sub(
            r"KERNEL_TASK_TYPE_DEFAULT\(.*\)",
            f"KERNEL_TASK_TYPE_DEFAULT({kernel_type})",
            code,
        )

    # 将修改后的内容写回文件
    with open(kernel_file, "w", encoding="utf-8") as file:
        file.write(code)


def get_static_compile_vector_core_num(vector_core_num=None):
    soc_vector_core_cnt = int(get_soc_spec("vector_core_cnt"))
    if vector_core_num is None or str(vector_core_num) in ("", "0"):
        return soc_vector_core_cnt
    return min(int(vector_core_num), soc_vector_core_cnt)


def normalize_cv_core_limits(aic_num, aiv_num, kernel_type, pair_mixed=True):
    """Resolve independent limits, pairing them only for a confirmed mixed task."""
    if kernel_type not in _CV_TASK_RATIOS:
        raise ValueError(f"Unsupported CV kernel task type: {kernel_type}")
    platform_aic = int(get_soc_spec("cube_core_cnt"))
    platform_aiv = int(get_soc_spec("vector_core_cnt"))

    def resolve(value, available):
        if value is None or str(value) in ("", "0"):
            return available
        value = int(value)
        if value <= 0:
            raise ValueError(
                "CV core limits must be positive or 0 for the platform default"
            )
        return min(value, available)

    aic = resolve(aic_num, platform_aic)
    aiv = resolve(aiv_num, platform_aiv)
    if not pair_mixed:
        return aic, aiv
    ratio = _CV_TASK_RATIOS[kernel_type]
    groups = min(aic, aiv // ratio)
    if groups == 0:
        raise ValueError(
            f"AutoFuse MIX_1_{ratio} requires Cube >= 1 and Vector >= {ratio}, "
            f"got Cube={aic}, Vector={aiv}."
        )
    return groups, groups * ratio


@contextmanager
def cv_core_limit_context(context, aic_num, aiv_num):
    """Let the native TBE tiler see the same limits as the vector solver."""
    names = ("_op_aicore_num", "_op_vectorcore_num")
    previous = [context.get_addition(name) for name in names]
    try:
        # The native tiling JSON interface consumes these attributes as strings.
        context.add_addition(names[0], str(aic_num))
        context.add_addition(names[1], str(aiv_num))
        yield
    finally:
        for name, value in zip(names, previous):
            context.add_addition(name, value)


def get_codegen_compile_context():
    context = get_context()
    op_info = context.get_op_info()
    vector_core_num = context.get_addition("_op_vectorcore_num")
    return CodegenCompileContext(
        op_info[0].extra_params,
        vector_core_num,
        context.get_addition("_op_aicore_num"),
        context.get_addition("device_id"),
        get_static_compile_vector_core_num(vector_core_num),
    )


def _set_platform_from_compile_target(codegen_context):
    npu_arch = get_soc_spec("NpuArch")
    if not npu_arch:
        raise RuntimeError("NpuArch is empty in compile target")

    requires_full_soc_version = ascir.utils.requires_full_soc_version(npu_arch)
    soc_version = ""
    if requires_full_soc_version:
        soc_version = get_soc_spec("SOC_VERSION") or ""

    ub_size = int(get_soc_spec("ub_size"))
    target = (
        npu_arch,
        codegen_context.static_compile_vector_core_num,
        ub_size,
        soc_version,
    )
    if requires_full_soc_version:
        try:
            l2_size = int(get_soc_spec("L2_SIZE"))
        except (RuntimeError, TypeError, ValueError):
            l2_size = 0
        if l2_size > 0:
            target += (l2_size,)
    ascir.utils.set_platform(*target)
    return npu_arch


def log_core_limit_info(codegen_context):
    CommonUtility.print_compile_log(
        "",
        f"[AUTOFUSE_DEBUG] vector_core_num={codegen_context.static_compile_vector_core_num}, "
        f"vector_core_num_limited={codegen_context.vector_core_num}",
        AscendCLogLevel.LOG_INFO,
    )
    CommonUtility.print_compile_log(
        "",
        f"[AUTOFUSE_DEBUG] ai_core_num_limited={codegen_context.ai_core_num_limited}",
        AscendCLogLevel.LOG_INFO,
    )


def static_shape_compile(
    kernel_name,
    temp_dir,
    graph_name,
    tiling_key_list=None,
    kernel_type_list=None,
    use_cv_common=None,
    is_cube=False,
    vector_core_num=None,
    is_cross_compile_flag=False,
    cross_compiler_prefix=None,
    target_machine=None,
    pgo_config_path=None,
):
    trial_compile = pgo_config_path is not None
    if use_cv_common and use_cv_common[0]:
        host_build_dir = os.path.join(temp_dir, "host", "cv_common")
    else:
        host_build_dir = os.path.join(temp_dir, "host")
    ascbc_host_compile(
        HostCompileContext(
            graph_name, kernel_name, host_build_dir, False, True, is_cube
        ),
        cross_info=CrossCompileInfo(
            is_cross_compile_flag, cross_compiler_prefix, target_machine
        ),
        failure_log_level=AscendCLogLevel.LOG_WARNING
        if trial_compile
        else AscendCLogLevel.LOG_ERROR,
    )
    if is_cross_compile_flag:
        compile_native_host_so(
            HostCompileContext(
                graph_name, kernel_name, host_build_dir, False, True, is_cube
            )
        )

    kernel_src = graph_name + "_op_kernel.cpp"
    host_so = os.path.join(host_build_dir, f"lib{kernel_name}.so")
    if is_cross_compile_flag:
        host_so = get_native_host_so_path(host_build_dir, kernel_name)
    if not trial_compile:
        pgo_config_path = _get_static_pgo_config_path(temp_dir, graph_name)

    import ctypes

    lib = ctypes.CDLL(host_so)

    CommonUtility.print_compile_log(
        "", "static shape compile", AscendCLogLevel.LOG_INFO
    )
    ascendc_clean(temp_dir)
    result = ""
    if hasattr(lib, "GenConstTilingData"):
        lib.GenConstTilingData.argtypes = []
        lib.GenConstTilingData.restype = ctypes.c_char_p
        result = lib.GenConstTilingData(
            ctypes.c_char_p(pgo_config_path.encode("utf-8")),
            ctypes.c_int(get_static_compile_vector_core_num(vector_core_num)),
            ctypes.c_int(int(get_soc_spec("ub_size"))),
        )

    if not result:
        raise RuntimeError("GenConstTilingData returned empty const tiling data")
    if trial_compile:
        lib.AutofusePgoConfigApplied.argtypes = []
        lib.AutofusePgoConfigApplied.restype = ctypes.c_bool
        if not lib.AutofusePgoConfigApplied():
            raise RuntimeError("Static tiling rejected the PGO trial configuration")
    const_tiling_data = result.decode("utf-8")
    if hasattr(lib, "GetCVUBFusionStageSizeName"):
        stage_size_name = get_cv_ub_fusion_stage_size_name(
            kernel_name=kernel_name,
            temp_dir=temp_dir,
            graph_name=graph_name,
            host_so=host_so,
        )
        const_tiling_data = (
            const_tiling_data + "\n#define STAGE_SIZE_NAME " + stage_size_name + "\n"
        )

    if use_cv_common and use_cv_common[0]:
        tiling_data = os.path.join(
            temp_dir, "device", "cv_common", "autofuse_tiling_data.h"
        )
        tiling_data_bak = os.path.join(
            temp_dir, "device", "cv_common", "autofuse_tiling_data_bak.h"
        )
    else:
        tiling_data = os.path.join(temp_dir, "device", "autofuse_tiling_data.h")
        tiling_data_bak = os.path.join(temp_dir, "device", "autofuse_tiling_data_bak.h")

    # 备份原tilingdata文件
    shutil.copy(tiling_data, tiling_data_bak)
    with open(tiling_data, "w") as file:
        file.write(const_tiling_data)

    # 静态shape可以在编译期间获取tiling_key
    tiling_key = None
    if hasattr(lib, "GetTilingKeyForStatic"):
        lib.GetTilingKeyForStatic.argtypes = []
        lib.GetTilingKeyForStatic.restype = ctypes.c_int64  # int64_t对应c_int64
        tiling_key = lib.GetTilingKeyForStatic()
    if tiling_key_list is not None and tiling_key is not None:
        tiling_key_list[0] = tiling_key
    # 静态shape可以在编译期间获取kernel_type
    kernel_type = None
    if hasattr(lib, "GetTilingKeyKernelTypeForStatic"):
        lib.GetTilingKeyKernelTypeForStatic.argtypes = []
        lib.GetTilingKeyKernelTypeForStatic.restype = ctypes.c_char_p
        kernel_type_result = lib.GetTilingKeyKernelTypeForStatic()
        kernel_type = kernel_type_result.decode("utf-8")
    if kernel_type_list is not None and kernel_type is not None:
        kernel_type_list[0] = kernel_type
    # 修改kernel文件
    static_shape_kernel_proc(
        kernel_src, temp_dir, kernel_type, use_cv_common=use_cv_common
    )


def dynamic_shape_compile(
    compile_ctx, use_cv_common=None, is_cube=False, cross_info=None
):
    kernel_name, temp_dir, graph_name = compile_ctx
    is_cross_compile_flag = cross_info.is_cross_compile_flag if cross_info else False
    if use_cv_common and use_cv_common[0]:
        host_build_dir = os.path.join(temp_dir, "host", "cv_common")
    else:
        host_build_dir = os.path.join(temp_dir, "host")
    ascbc_host_compile(
        HostCompileContext(
            graph_name, kernel_name, host_build_dir, False, False, is_cube
        ),
        cross_info=cross_info,
    )
    if is_cross_compile_flag:
        compile_native_host_so(
            HostCompileContext(
                graph_name, kernel_name, host_build_dir, False, False, is_cube
            )
        )

    host_so = os.path.join(host_build_dir, f"lib{kernel_name}.so")
    if is_cross_compile_flag:
        host_so = get_native_host_so_path(host_build_dir, kernel_name)

    import ctypes

    lib = ctypes.CDLL(host_so)

    CommonUtility.print_compile_log(
        "", "dynamic shape compile", AscendCLogLevel.LOG_INFO
    )
    ascendc_clean(temp_dir)

    const_tiling_data = ""
    if hasattr(lib, "GetCVUBFusionStageSizeName"):
        stage_size_name = get_cv_ub_fusion_stage_size_name(
            kernel_name=kernel_name,
            temp_dir=temp_dir,
            graph_name=graph_name,
            host_so=host_so,
        )
        const_tiling_data = (
            const_tiling_data + "\n#define STAGE_SIZE_NAME " + stage_size_name + "\n"
        )

    if use_cv_common and use_cv_common[0]:
        tiling_data = os.path.join(
            temp_dir, "device", "cv_common", "autofuse_tiling_data.h"
        )
        tiling_data_bak = os.path.join(
            temp_dir, "device", "cv_common", "autofuse_tiling_data_bak.h"
        )
    else:
        tiling_data = os.path.join(temp_dir, "device", "autofuse_tiling_data.h")
        tiling_data_bak = os.path.join(temp_dir, "device", "autofuse_tiling_data_bak.h")

    # 备份原tilingdata文件
    shutil.copy(tiling_data, tiling_data_bak)
    with open(tiling_data_bak) as file:
        original_tiling_data = file.read()
    with open(tiling_data, "w") as file:
        file.write(const_tiling_data)
        file.write(original_tiling_data)


def _compile_and_load_cv_host_so(
    kernel_name, graph_name, host_build_dir, temp_dir, cross_info=None
):
    is_cross_compile_flag = cross_info.is_cross_compile_flag if cross_info else False
    ascbc_host_compile(
        HostCompileContext(graph_name, kernel_name, host_build_dir, False, True, True),
        cross_info=cross_info,
    )
    if is_cross_compile_flag:
        compile_native_host_so(
            HostCompileContext(
                graph_name, kernel_name, host_build_dir, False, True, True
            )
        )
    host_so = os.path.join(host_build_dir, f"lib{kernel_name}.so")
    if is_cross_compile_flag:
        host_so = get_native_host_so_path(host_build_dir, kernel_name)
    pgo_config_path = os.path.abspath(
        os.path.join(temp_dir, "..", "..", "pgo", f"{graph_name}_config.txt")
    )

    import ctypes

    lib = ctypes.CDLL(host_so)
    CommonUtility.print_compile_log(
        "", "static shape cv compile", AscendCLogLevel.LOG_INFO
    )
    ascendc_clean(temp_dir)
    return lib, pgo_config_path


def static_shape_cv_compile(
    kernel_name, temp_dir, graph_name, vector_core_num=None, cross_info=None
):
    host_build_dir = os.path.join(temp_dir, "host")
    lib, pgo_config_path = _compile_and_load_cv_host_so(
        kernel_name, graph_name, host_build_dir, temp_dir, cross_info=cross_info
    )
    result = -1
    if hasattr(lib, "GenCVFusionTilingKey"):
        import ctypes

        result = lib.GenCVFusionTilingKey(
            ctypes.c_char_p(pgo_config_path.encode("utf-8")),
            ctypes.c_int(get_static_compile_vector_core_num(vector_core_num)),
            ctypes.c_int(int(get_soc_spec("ub_size"))),
        )
    return result


def get_cv_ub_fusion_stage_size_name(kernel_name, temp_dir, graph_name, host_so):
    if host_so is None:
        host_build_dir = os.path.join(temp_dir, "host")
        host_so = os.path.join(host_build_dir, f"lib{kernel_name}.so")

    import ctypes

    lib = ctypes.CDLL(host_so)
    CommonUtility.print_compile_log(
        "", "get cv ub fusion stage size", AscendCLogLevel.LOG_INFO
    )
    ascendc_clean(temp_dir)
    lib.GetCVUBFusionStageSizeName.argtypes = []
    lib.GetCVUBFusionStageSizeName.restype = ctypes.c_char_p
    result = lib.GetCVUBFusionStageSizeName()
    stage_size_name = result.decode("utf-8")
    return stage_size_name


def _get_static_pgo_config_path(temp_dir, graph_name):
    config_path = os.path.join(get_pgo_dir(temp_dir), f"{graph_name}_config.txt")
    if os.path.isfile(config_path):
        from .compile_adapter import pgo_read_config

        if pgo_read_config(config_path):
            return config_path
    return ""


def static_shape_cv_common_compile(
    kernel_name,
    temp_dir,
    graph_name,
    vector_core_num=None,
    cross_info=None,
    cube_tiling_key=0,
):
    host_build_dir = os.path.join(temp_dir, "host", "cv_common")
    lib, _ = _compile_and_load_cv_host_so(
        kernel_name, graph_name, host_build_dir, temp_dir, cross_info=cross_info
    )
    pgo_config_path = _get_static_pgo_config_path(temp_dir, graph_name)
    vec_block_dim = -1
    wss = -1
    is_aiv_only = False
    use_launch_aic_num = False
    if hasattr(lib, "GenTilingDataValueBlockDimAndWss"):
        import ctypes

        # 创建变量接收返回值
        workspace_size = ctypes.c_uint64()
        block_dim = ctypes.c_uint32()
        aiv_num = get_static_compile_vector_core_num(vector_core_num)
        ret = lib.GenTilingDataValueBlockDimAndWss(
            ctypes.c_char_p(pgo_config_path.encode("utf-8")),
            ctypes.c_uint32(aiv_num),
            ctypes.c_uint32(int(get_soc_spec("ub_size"))),
            ctypes.byref(workspace_size),
            ctypes.byref(block_dim),
        )

        if ret != 0:
            raise RuntimeError("CV Common tiling query failed")
        if not 0 < block_dim.value <= aiv_num:
            raise RuntimeError("CV Common tiling returned an invalid block count")
        vec_block_dim = block_dim.value
        wss = workspace_size.value
        lib.IsCVSafetyAivOnly.argtypes = [ctypes.c_int64]
        lib.IsCVSafetyAivOnly.restype = ctypes.c_bool
        is_aiv_only = bool(lib.IsCVSafetyAivOnly(ctypes.c_int64(cube_tiling_key)))
        lib.IsCVSafetyBlockIdxScheduled.argtypes = [ctypes.c_int64]
        lib.IsCVSafetyBlockIdxScheduled.restype = ctypes.c_bool
        use_launch_aic_num = bool(
            lib.IsCVSafetyBlockIdxScheduled(ctypes.c_int64(cube_tiling_key))
        )
    return vec_block_dim, wss, is_aiv_only, use_launch_aic_num


def is_static_compile(params, tiling_func_srcs):
    import re

    force_unknown = params.get("force_unknown")
    if force_unknown:
        return False

    static_shape = False
    pattern = r"AutofuseIsStaticShape\s*\(\s*\)\s*\{[^{}]*return\s+(true|false)\s*;"
    for tiling_func_src in tiling_func_srcs.values():
        match = re.search(pattern, tiling_func_src, re.IGNORECASE)
        if match:
            return_value = match.group(1).lower()
            static_shape = return_value == "true"
    return static_shape


def get_pgo_dir(temp_dir):
    # 获取pgo缓存路径
    pgo_dir = os.path.abspath(os.path.join(temp_dir, "..", "..", "pgo"))
    return pgo_dir


# 处理tiling数据字典
def _process_tiling_data_dict(tiling_dict, kernel_build_dir, host_build_dir):
    for key, tiling_data_src in tiling_dict.items():
        if key == "common":
            cv_common_dir = os.path.join(kernel_build_dir, "cv_common")
            generate_file(cv_common_dir, "autofuse_tiling_data.h", tiling_data_src)
            host_cv_common_dir = os.path.join(host_build_dir, "cv_common")
            generate_file(host_cv_common_dir, "autofuse_tiling_data.h", tiling_data_src)
        else:
            generate_file(kernel_build_dir, "autofuse_tiling_data.h", tiling_data_src)
            generate_file(host_build_dir, "autofuse_tiling_data.h", tiling_data_src)


# 处理kernel字典
def _process_kernel_dict(kernel_dict, graph_name, kernel_build_dir):
    ret_op_kernel_src = None
    for key, op_kernel_src in kernel_dict.items():
        if key == "common":
            cv_common_dir = os.path.join(kernel_build_dir, "cv_common")
            generate_file(cv_common_dir, f"{graph_name}_op_kernel.cpp", op_kernel_src)
        else:
            generate_file(
                kernel_build_dir, f"{graph_name}_op_kernel.cpp", op_kernel_src
            )
            ret_op_kernel_src = op_kernel_src
    return ret_op_kernel_src


# 处理tiling函数和infershape文件
def _process_tiling_funcs_and_infershape(
    tiling_func_srcs, graph_name, host_build_dir, infershape_src
):
    ret_tiling_func_srcs = None
    common_template_processed = False

    for template_key, template_dict in tiling_func_srcs.items():
        if template_key == "common":
            template_dir = os.path.join(host_build_dir, "cv_common")
            # 生成cv_common目录下的infershape文件
            generate_file(template_dir, graph_name + "_infershape.cpp", infershape_src)
            common_template_processed = True
            ret_tiling_func_srcs = template_dict
        else:
            template_dir = host_build_dir
            ret_tiling_func_srcs = template_dict

        has_atomic_headers = "TilingStateHeader" in template_dict
        for key, value in template_dict.items():
            if key == "TilingHead" and has_atomic_headers:
                continue
            if key in TILING_HEADER_FILES:
                generate_file(template_dir, TILING_HEADER_FILES[key], value)
            elif key in TILING_FIXED_CPP_FILES:
                generate_file(template_dir, TILING_FIXED_CPP_FILES[key], value)
            elif "TilingData" not in key:
                generate_file(
                    template_dir, graph_name + "_tiling_func_" + key + ".cpp", value
                )

    # 确保始终生成host_build_dir目录下的infershape文件
    if not common_template_processed or ret_tiling_func_srcs is not None:
        generate_file(host_build_dir, graph_name + "_infershape.cpp", infershape_src)

    return ret_tiling_func_srcs


def generate_device_and_host_code(graph_name, temp_dir, params, code_gen):
    # 生成device代码
    timestamp_set(True, graph_name, "GenDevice")
    schedule_results = params["schedule_results"]
    vector_core_num = (
        "0" if params["vector_core_num"] is None else str(params["vector_core_num"])
    )
    tiling_dict, kernel_dict = code_gen.device_code_generator(schedule_results)
    kernel_build_dir = os.path.join(temp_dir, "device")
    pgo_dir = get_pgo_dir(temp_dir)
    host_build_dir = os.path.join(temp_dir, "host")

    # 处理tiling数据字典
    _process_tiling_data_dict(tiling_dict, kernel_build_dir, host_build_dir)

    # 处理kernel字典，获取返回的op_kernel_src
    ret_op_kernel_src = _process_kernel_dict(kernel_dict, graph_name, kernel_build_dir)
    timestamp_set(False, graph_name, "GenDevice")

    # 生成host代码
    if not check_keys_in_dict(params, ["output_symbol_shape"]):
        CommonUtility.print_compile_log(
            "", "output_symbol_shape does not exist", AscendCLogLevel.LOG_ERROR
        )
        raise Exception("An error occurred autofuse compile for check extra_params")
    CommonUtility.print_compile_log(
        "",
        f"params output_symbol_shape : {params['output_symbol_shape']}",
        AscendCLogLevel.LOG_INFO,
    )
    timestamp_set(True, graph_name, "GenHost")
    shape_info = params.get("symbol_source_info")
    output_symbol = json.loads(params.get("output_symbol_shape"))
    host_args = [schedule_results, shape_info, output_symbol, pgo_dir, vector_core_num]
    if params.get("ai_core_num", 0):
        host_args.append(params["ai_core_num"])
    tiling_func_srcs, infershape_src = code_gen.host_code_generator(*host_args)

    # 处理tiling函数和infershape文件
    ret_tiling_func_srcs = _process_tiling_funcs_and_infershape(
        tiling_func_srcs, graph_name, host_build_dir, infershape_src
    )

    timestamp_set(False, graph_name, "GenHost")

    return ret_op_kernel_src, ret_tiling_func_srcs


def pgo_kernel_compile(*args, temp_dir, params, op_kernel_src, code_gen, pgo_dir):
    """PGO依赖的动态so编译"""
    schedule_results = params["schedule_results"]
    kernel_name = args[-1]
    input_num = schedule_results.get_input_num()
    output_num = schedule_results.get_output_num()
    kernel_build_dir = os.path.join(temp_dir, "device")
    host_build_dir = os.path.join(temp_dir, "host")
    use_list_tensor_desc = op_kernel_src.find("kernel_operator_list_tensor_intf.h") > 0
    enable_parallel_compile = op_kernel_src.rfind("void fake_tiling_ids()") > 0
    graph_name = gen_valid_name(schedule_results.get_name())
    graph_name = camel_to_snake(graph_name)

    try:
        kernel_file, json_file = ascbc_kernel_compile(
            args,
            graph_name=graph_name,
            kernel_name=kernel_name,
            input_num=input_num,
            output_num=output_num,
            temp_build_dir=kernel_build_dir,
            impl_mode=params.get("impl_mode"),
            use_list_tensor_desc=use_list_tensor_desc,
            enable_parallel_compile=enable_parallel_compile,
        )
        kernel_file_path = os.path.join(pgo_dir, os.path.basename(kernel_file))
        json_file_path = os.path.join(pgo_dir, os.path.basename(json_file))
        shutil.copy(kernel_file, kernel_file_path)
        shutil.copy(json_file, json_file_path)
    except Exception as e:
        msg = f"pgo kernel compile for {kernel_name} failed: {str(e)}. skip pgo tune."
        CommonUtility.print_compile_log("", msg, AscendCLogLevel.LOG_WARNING)
        return False
    get_kernel_src = code_gen.get_kernel_and_json_generator(kernel_file, json_file)
    generate_file(host_build_dir, graph_name + "_get_kernel.cpp", get_kernel_src)
    ascbc_host_compile(
        HostCompileContext(graph_name, kernel_name, host_build_dir, True, False, False),
        slim_export=False,
        failure_log_level=AscendCLogLevel.LOG_WARNING,
    )
    source_lib_path = os.path.join(host_build_dir, f"lib{kernel_name}.so")
    target_lib_path = os.path.join(pgo_dir, f"lib{graph_name}.so")
    shutil.copy(source_lib_path, target_lib_path)
    return True


def check_dir_permissions(path):
    import stat

    # 检查是否为软链接
    if path.is_symlink():
        raise Exception(
            f"Warning: {path} is a symbolic link. Please configure --replace_kernel to a real directory."
        )

    # 检查目录是否存在
    if not path.exists():
        raise FileNotFoundError(
            f"Directory {path} does not exist. "
            f"Please configure --replace_kernel to an existing directory via AUTOFUSE_DFX_FLAGS."
        )

    # 检查读写执行权限
    mode = path.stat().st_mode
    if not (mode & stat.S_IRUSR):
        raise PermissionError(
            f"No read permission for {path}. "
            f"Please check the directory permissions configured by --replace_kernel in AUTOFUSE_DFX_FLAGS."
        )
    if not (mode & stat.S_IWUSR):
        raise PermissionError(
            f"No write permission for {path}. "
            f"Please check the directory permissions configured by --replace_kernel in AUTOFUSE_DFX_FLAGS."
        )
    if not (mode & stat.S_IXUSR):
        raise PermissionError(
            f"No execute permission for {path}. "
            f"Please check the directory permissions configured by --replace_kernel in AUTOFUSE_DFX_FLAGS."
        )


def get_replace_kernel_root():
    import re
    from pathlib import Path

    autofuse_dfx_flags_env = os.getenv("AUTOFUSE_DFX_FLAGS", "")
    if not autofuse_dfx_flags_env or "replace_kernel=" not in autofuse_dfx_flags_env:
        return None
    pattern = r'replace_kernel=([^";]+)'
    match = re.search(pattern, autofuse_dfx_flags_env)
    if not match:
        _log_warning(
            "match env replace_kernel failed. AUTOFUSE_DFX_FLAGS is %s: ",
            autofuse_dfx_flags_env,
        )
        return None
    replace_kernel_path = match.group(1)
    kernel_path = Path(replace_kernel_path).expanduser().absolute()
    check_dir_permissions(kernel_path)
    return kernel_path


def replace_device_kernel(replace_root, kernel_build_dir, graph_name):
    src_kernel_path = os.path.join(str(replace_root), f"{graph_name}_op_kernel.cpp")
    if not os.path.exists(src_kernel_path):
        return
    dst_kernel_path = os.path.join(kernel_build_dir, f"{graph_name}_op_kernel.cpp")
    shutil.copy(src_kernel_path, dst_kernel_path)
    logger.info("replace kernel: %s to %s", src_kernel_path, dst_kernel_path)


def find_host_replace_source_dir(replace_root, graph_name):
    from pathlib import Path

    matched_dirs = sorted(
        {
            candidate.parent
            for candidate in Path(replace_root).rglob(f"{graph_name}*_tiling_func*.cpp")
            if candidate.is_file()
        }
    )
    if len(matched_dirs) > 1:
        raise RuntimeError(
            f"Multiple host replace source dirs matched for {graph_name}: "
            f"{[str(path) for path in matched_dirs]}"
        )
    return matched_dirs[0] if matched_dirs else None


def cleanup_host_tiling_files(host_build_dir, graph_name):
    from pathlib import Path

    removed_files = []
    for old_file in Path(host_build_dir).glob(f"{graph_name}*_tiling_func*.cpp"):
        old_file.unlink()
        removed_files.append(old_file.name)
    return removed_files


def replace_host_files(replace_root, host_build_dir, graph_name):
    from pathlib import Path

    source_dir = find_host_replace_source_dir(replace_root, graph_name)
    if source_dir is None:
        return
    logger.info("replace host source dir: %s", source_dir)
    logger.info("replace host target dir: %s", host_build_dir)
    host_build_path = Path(host_build_dir)
    if source_dir.resolve() == host_build_path.resolve():
        logger.info("skip host replacement because source dir equals target dir")
        return
    removed_files = cleanup_host_tiling_files(host_build_dir, graph_name)
    logger.info("cleanup stale host tiling files: %s", removed_files)
    copied_files = []
    for src in source_dir.glob(f"{graph_name}*_tiling_func*.cpp"):
        dst = host_build_path / src.name
        if src.resolve() == dst.resolve():
            continue
        shutil.copy(str(src), str(dst))
        copied_files.append(src.name)
    for header_name in [
        "autofuse_tiling_data.h",
        "autofuse_tiling_func_common.h",
        "autofuse_tiling_func_state.h",
        "autofuse_tiling_func_log.h",
        "autofuse_tiling_func_pgo.h",
        "autofuse_tiling_func_base.h",
        "autofuse_tiling_func_solver.h",
        "autofuse_tiling_func_api.h",
        "autofuse_tiling_func_entry.h",
        "autofuse_tiling_func_tail.h",
        "autofuse_cube_tiling_data.h",
        "cube_kernel_tiling_wrapper.h",
    ]:
        header_path = source_dir / header_name
        if header_path.exists():
            dst = host_build_path / header_name
            if header_path.resolve() == dst.resolve():
                continue
            shutil.copy(str(header_path), str(dst))
            copied_files.append(header_name)
    logger.info("copied host files: %s", copied_files)


def replace_kernel(kernel_build_dir, graph_name):
    replace_root = get_replace_kernel_root()
    if replace_root is None:
        return
    replace_device_kernel(replace_root, kernel_build_dir, graph_name)


def _clean_cmake_cache(host_build_dir):
    for cache_file in ["CMakeCache.txt", "cmake_install.cmake"]:
        cache_path = os.path.join(host_build_dir, cache_file)
        if os.path.exists(cache_path):
            os.remove(cache_path)
    cmake_files_dir = os.path.join(host_build_dir, "CMakeFiles")
    if os.path.exists(cmake_files_dir):
        shutil.rmtree(cmake_files_dir)


def _run_pgo_and_clean_cache(
    *args, temp_dir, params, op_kernel_src, cross_compile_flag, host_build_dir
):
    pgo_env = get_pgo_env_flag()
    use_list_tensor_desc = op_kernel_src.find("kernel_operator_list_tensor_intf.h") > 0
    enable_parallel_compile = op_kernel_src.rfind("void fake_tiling_ids()") > 0
    if (
        not pgo_env
        or enable_parallel_compile
        or use_list_tensor_desc
        or os.environ.get("AF_BATCH_PGO_REPLAY_ONLY") == "1"
        # TF/GE can reuse a compiler worker forked before the replay starts.
        or os.path.isfile(os.path.join(get_pgo_dir(temp_dir), ".replay-only"))
    ):
        return
    asc_pgo_exec(
        *args,
        temp_dir=temp_dir,
        params=params,
        op_kernel_src=op_kernel_src,
        code_gen=CodeGen(),
    )
    if cross_compile_flag:
        _clean_cmake_cache(host_build_dir)
        _clean_cmake_cache(os.path.join(host_build_dir, "cv_common"))


def get_host_build_dir(temp_dir, use_cv_common):
    if use_cv_common and use_cv_common[0]:
        return os.path.join(temp_dir, "host", "cv_common")
    return os.path.join(temp_dir, "host")


def get_device_build_dir(temp_dir, use_cv_common):
    if use_cv_common and use_cv_common[0]:
        return os.path.join(temp_dir, "device", "cv_common")
    return os.path.join(temp_dir, "device")


def replace_host_files_if_needed(replace_root, temp_dir, use_cv_common, graph_name):
    if replace_root is None:
        return
    host_build_dir = get_host_build_dir(temp_dir, use_cv_common)
    replace_host_files(replace_root, host_build_dir, graph_name)


def generate_pgo_code(params, code_gen, pgo_dir, host_build_dir):
    """生成PGO代码"""
    schedule_results = params["schedule_results"]
    graph_name = gen_valid_name(schedule_results.get_name())
    graph_name = camel_to_snake(graph_name)

    pgo_src = code_gen.pgo_code_generator(schedule_results, pgo_dir)
    generate_file(host_build_dir, graph_name + "_pgo.cpp", pgo_src)


def build_pgo_compile_command(source_file, output_file):
    """构建PGO编译命令"""
    machine = platform.machine()
    base_cmd = ["g++", "-std=c++17", "-O2", "-fPIC"]
    includes = [
        f"-I{ASCEND_PATH}/include/",
        f"-I{ASCEND_PATH}/include/base",
        f"-I{ASCEND_PATH}/include/experiment/runtime",
        f"-I{ASCEND_PATH}/include/experiment/msprof",
        f"-I{ASCEND_PATH}/{machine}-linux/include/toolchain",
        f"-I{ASCEND_PATH}/{machine}-linux/pkg_inc/base",
    ]
    libs = [
        f"-L{ASCEND_PATH}/lib64",
        f"-L{ASCEND_PATH}/{machine}-linux/lib64",
        "-Wl,-rpath,$ORIGIN",
        f"-Wl,-rpath,{ASCEND_PATH}/lib64",
        f"-Wl,-rpath,{ASCEND_PATH}/{machine}-linux/lib64",
        "-laihac_codegen",
        "-lascendcl",
        "-lruntime",
        "-ltiling_api",
        "-lplatform",
        "-lunified_dlog",
        "-lc_sec",
        "-ldl",
    ]
    cmd = base_cmd + [source_file, "-o", output_file] + includes + libs
    return cmd


def pgo_compile(graph_name, host_build_dir):
    """编译PGO代码"""
    pgo_source_file = os.path.join(host_build_dir, f"{graph_name}_pgo.cpp")
    output_file = os.path.join(host_build_dir, "pgo")

    cmd = build_pgo_compile_command(pgo_source_file, output_file)
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        msg = "cmd = " + " ".join(cmd) + "\n"
        msg += f"stdout: {result.stdout}\n"
        msg += f"stderr: {result.stderr}\n"
        CommonUtility.print_compile_log(
            "", f"pgo compile fail: {msg}", AscendCLogLevel.LOG_WARNING
        )
        return None
    return output_file


def pgo_program_exec(temp_dir, exec_type=0, *, pgo_exec_params, lock_dir):
    """执行PGO, 0表示首次动态调优，1表示二次调优"""
    host_build_dir = os.path.join(temp_dir, "host")
    pgo_file = os.path.join(host_build_dir, "pgo")
    device_id = pgo_exec_params.get("device_id")
    aiv_num = pgo_exec_params.get("aiv_num")
    ub_size = pgo_exec_params.get("ub_size")
    kernel_name = pgo_exec_params.get("kernel_name")
    try:
        graph_so = f"{ASCEND_PATH}/lib64/libgraph_af.so"
        ld_preload_items = [graph_so]
        existing_ld_preload = os.environ.get("LD_PRELOAD")
        if existing_ld_preload:
            ld_preload_items.append(existing_ld_preload)
        ld_preload = ":".join([p for p in ld_preload_items if p])
        result = subprocess.run(
            [
                pgo_file,
                str(exec_type),
                str(device_id),
                str(aiv_num),
                str(ub_size),
                str(kernel_name),
                lock_dir,
            ],
            text=True,
            env={
                **dict(os.environ),
                "LD_PRELOAD": ld_preload,
            },
            timeout=1800,  # 暂定，设置超时时间为1800秒，防止大解集case提前退出
        )
        if result.returncode != 0:
            msg = (
                f"[PGO] {kernel_name} stage={exec_type} runner exit={result.returncode}"
            )
            CommonUtility.print_compile_log("", msg, AscendCLogLevel.LOG_WARNING)
        return result.returncode
    except (OSError, subprocess.TimeoutExpired) as e:
        CommonUtility.print_compile_log(
            "",
            f"[PGO] {kernel_name} stage={exec_type} runner failed: {e}",
            AscendCLogLevel.LOG_WARNING,
        )
        return None


def _pgo_runner_cannot_continue(status):
    return (
        status is None
        or status < 0
        or status in PGO_PREFLIGHT_EXITS
        or status == PGO_STOP_FAILED_EXIT
    )


def get_pgo_exec_params(*args, params):
    """提取PGO执行所需的基础参数。

    Returns:
        dict: {"device_id": str, "aiv_num": str, "ub_size": str, "kernel_name": str}
    """
    device_id = params.get("device_id")
    device_id = (
        "0" if device_id is None or not str(device_id).isdigit() else str(device_id)
    )

    aiv_num = str(get_static_compile_vector_core_num(params.get("vector_core_num")))
    ub_size = str(get_soc_spec("ub_size"))
    kernel_name = args[-1]

    return {
        "device_id": device_id,
        "aiv_num": aiv_num,
        "ub_size": ub_size,
        "kernel_name": kernel_name,
    }


def pgo_compile_candidate(
    args, *, line, config_path, temp_dir, params, graph_name, op_kernel_src
):
    """Compile a candidate from the original source and the private trial config."""
    from .compile_adapter import pgo_write_config

    kernel_name = args[-1]
    schedule_results = params["schedule_results"]
    kernel_build_dir = os.path.join(temp_dir, "device")
    source_name = os.path.join(kernel_build_dir, f"{graph_name}_op_kernel.cpp")
    header_name = os.path.join(kernel_build_dir, "autofuse_tiling_data.h")
    with open(header_name, "rb") as file:
        original_header = file.read()
    with open(source_name, "rb") as file:
        original_source = file.read()

    tiling_key_list, kernel_type_list = [-1], ["KERNEL_TYPE_AIV_ONLY"]
    try:
        pgo_write_config(config_path, line)
        static_shape_compile(
            kernel_name=kernel_name,
            temp_dir=temp_dir,
            graph_name=graph_name,
            tiling_key_list=tiling_key_list,
            kernel_type_list=kernel_type_list,
            vector_core_num=params.get("vector_core_num"),
            pgo_config_path=config_path,
        )
        return ascbc_kernel_compile(
            args,
            graph_name=graph_name,
            kernel_name=kernel_name,
            input_num=schedule_results.get_input_num(),
            output_num=schedule_results.get_output_num(),
            temp_build_dir=kernel_build_dir,
            impl_mode=params.get("impl_mode"),
            use_list_tensor_desc="kernel_operator_list_tensor_intf.h" in op_kernel_src,
            enable_parallel_compile="void fake_tiling_ids()" in op_kernel_src,
            tiling_key=tiling_key_list[0],
            kernel_type=kernel_type_list[0],
            is_cube=False,
        )
    except Exception as e:
        _log_warning("[PGO] %s trial compile failed: %s", graph_name, e)
        return None
    finally:
        with open(header_name, "wb") as file:
            file.write(original_header)
        with open(source_name, "wb") as file:
            file.write(original_source)


def pgo_second_optimization(compile_candidate, run_candidate, first_round, search_path):
    """Associate each new runner result with the candidate that requested it."""
    from .compile_adapter import (
        pgo_get_top_result,
        pgo_read_search,
        pgo_tiling_identity,
    )

    top_lines, origin_line, _ = pgo_get_top_result(
        search_path, get_pgo_topn(), first_round=first_round
    )
    if origin_line is None:
        return [], set()

    retest_path = f"{search_path}.retest"
    measured = []
    compiled = set()
    seen = set()
    for line in [*top_lines, origin_line]:
        identity = pgo_tiling_identity(line)
        if not identity or identity in seen:
            continue
        seen.add(identity)
        if not compile_candidate(line):
            continue
        compiled.add(identity)
        try:
            os.unlink(retest_path)
        except FileNotFoundError:
            pass
        except OSError as e:
            _log_warning(
                "[PGO] %s cannot clear the previous static result: %s", search_path, e
            )
            break
        status = run_candidate()
        if _pgo_runner_cannot_continue(status):
            break
        if status != 0:
            continue
        results = pgo_read_search(retest_path)
        if len(results) != 1 or pgo_tiling_identity(results[0]) != identity:
            _log_warning("[PGO] %s missing or mismatched static result", search_path)
            continue
        measured.extend(results)
    return measured, compiled


def asc_pgo_exec(*args, temp_dir, params, op_kernel_src, code_gen):
    """Tune one static GE fusion and publish only a verified configuration."""
    from .compile_adapter import get_debug_flag, pgo_read_config

    schedule_results = params["schedule_results"]
    graph_name = camel_to_snake(gen_valid_name(schedule_results.get_name()))
    pgo_dir = get_pgo_dir(temp_dir)
    config_path = os.path.join(pgo_dir, f"{graph_name}_config.txt")
    if pgo_read_config(config_path):
        logger.info("[PGO] %s reuse committed config", graph_name)
        return

    try:
        os.makedirs(pgo_dir, exist_ok=True)
        work_dir = tempfile.mkdtemp(prefix=".pgo-tune-", dir=pgo_dir)
        try:
            _asc_pgo_tune(
                args,
                temp_dir,
                params,
                op_kernel_src,
                code_gen,
                graph_name,
                pgo_dir,
                work_dir,
                config_path,
            )
        finally:
            if get_debug_flag():
                logger.info(
                    "[PGO] %s trial artifacts retained in %s", graph_name, work_dir
                )
            else:
                shutil.rmtree(work_dir)
    except Exception as e:
        CommonUtility.print_compile_log(
            "",
            f"[PGO] {graph_name} tuning preparation or I/O failed: {e}",
            AscendCLogLevel.LOG_WARNING,
        )


def _asc_pgo_tune(
    args,
    temp_dir,
    params,
    op_kernel_src,
    code_gen,
    graph_name,
    pgo_dir,
    work_dir,
    config_path,
):
    from .compile_adapter import (
        pgo_generate_config,
        pgo_rank_measured,
        pgo_read_config,
        pgo_read_search,
        pgo_tiling_identity,
    )

    trial_dir = os.path.join(work_dir, "compile")
    for directory in ("host", "device"):
        shutil.copytree(
            os.path.join(temp_dir, directory),
            os.path.join(trial_dir, directory),
            ignore=shutil.ignore_patterns(
                "CMakeCache.txt", "CMakeFiles", "cmake_install.cmake"
            ),
        )
    host_build_dir = os.path.join(trial_dir, "host")
    trial_config = os.path.join(work_dir, f"{graph_name}_config.txt")
    search_path = os.path.join(work_dir, f"{graph_name}_search.txt")

    timestamp_set(True, graph_name, "CompileKernelForPGO")
    try:
        ready = pgo_kernel_compile(
            *args,
            temp_dir=trial_dir,
            params=params,
            op_kernel_src=op_kernel_src,
            code_gen=code_gen,
            pgo_dir=work_dir,
        )
    finally:
        timestamp_set(False, graph_name, "CompileKernelForPGO")
    if not ready:
        return

    timestamp_set(True, graph_name, "GenerateForPGO")
    try:
        generate_pgo_code(params, code_gen, work_dir, host_build_dir)
    finally:
        timestamp_set(False, graph_name, "GenerateForPGO")
    timestamp_set(True, graph_name, "CompilePGO")
    try:
        runner = pgo_compile(graph_name, host_build_dir)
    finally:
        timestamp_set(False, graph_name, "CompilePGO")
    if runner is None:
        return

    exec_params = get_pgo_exec_params(*args, params=params)

    def run_runner(exec_type):
        return pgo_program_exec(
            trial_dir,
            exec_type,
            pgo_exec_params=exec_params,
            lock_dir=pgo_dir,
        )

    def compile_candidate(line):
        artifact = pgo_compile_candidate(
            args,
            line=line,
            config_path=trial_config,
            temp_dir=trial_dir,
            params=params,
            graph_name=graph_name,
            op_kernel_src=op_kernel_src,
        )
        if artifact is None:
            return False
        try:
            for filename in artifact:
                shutil.copy(
                    filename, os.path.join(work_dir, os.path.basename(filename))
                )
        except OSError as e:
            _log_warning("[PGO] %s cannot stage trial kernel: %s", graph_name, e)
            return False
        return True

    timestamp_set(True, graph_name, "RunForPGO")
    try:
        status = run_runner(0)
    finally:
        timestamp_set(False, graph_name, "RunForPGO")
    first_round = pgo_read_search(search_path)
    static_round = []
    compiled = set()
    if first_round and not _pgo_runner_cannot_continue(status):
        timestamp_set(True, graph_name, "SecondOptimizeForPGO")
        try:
            static_round, compiled = pgo_second_optimization(
                compile_candidate, lambda: run_runner(1), first_round, search_path
            )
        finally:
            timestamp_set(False, graph_name, "SecondOptimizeForPGO")

    ranked_static = pgo_rank_measured(static_round)
    ranked_first = pgo_rank_measured(first_round)
    attempted = os.path.isfile(search_path + ".attempted")
    selected = ranked_static[0] if ranked_static else None
    if selected is None:
        for line in ranked_first:
            if pgo_tiling_identity(line) in compiled or compile_candidate(line):
                selected = line
                break
    published = False
    try:
        with open(config_path + ".lock", "a", encoding="utf-8") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            existing_config = pgo_read_config(config_path)
            archive_path = os.path.join(pgo_dir, os.path.basename(search_path))
            if selected is not None:
                published = bool(existing_config) or pgo_generate_config(
                    config_path, selected
                )
            if os.path.isfile(search_path) and not (
                existing_config and os.path.exists(archive_path)
            ):
                with open(search_path, "a", encoding="utf-8") as search:
                    for line in static_round:
                        search.write(f"{line}\n")
                os.replace(search_path, archive_path)
    except OSError as e:
        _log_warning(
            "[PGO] %s configuration or search archive I/O failed: %s", graph_name, e
        )

    if attempted and not ranked_static and not ranked_first:
        message = f"[PGO] {graph_name} profiling exhausted with zero valid candidates"
        level = AscendCLogLevel.LOG_ERROR
    elif published:
        message = f"[PGO] {graph_name} configuration ready"
        level = AscendCLogLevel.LOG_INFO
    elif ranked_static or ranked_first:
        message = f"[PGO] {graph_name} valid profiling data but configuration publication failed"
        level = AscendCLogLevel.LOG_WARNING
    else:
        message = f"[PGO] {graph_name} skipped before profiling started"
        level = AscendCLogLevel.LOG_WARNING
    CommonUtility.print_compile_log(
        "",
        f"{message}; first_valid={len(ranked_first)} static_valid={len(ranked_static)}",
        level,
    )


def _resolve_static_mm_args(args_list, input_num, input_shapes):
    resolved = list(args_list)
    for i, arg in enumerate(args_list[:input_num]):
        desc = arg[0] if isinstance(arg, (list, tuple)) else arg
        if desc is None or all(dim >= 0 for dim in desc["shape"]):
            continue
        if input_shapes is None or len(input_shapes) != input_num:
            raise ValueError("Static MatMul tiling requires specialized input shapes")
        shape = list(input_shapes[i])
        original_shape = desc["shape"]
        # Lowering may pad leading singleton axes for batch/loop alignment.
        padding = len(shape) - len(original_shape)
        if padding > 0 and all(dim == 1 for dim in shape[:padding]):
            shape = shape[padding:]
        if len(shape) != len(original_shape) or any(
            dim < 0 or (original >= 0 and original != dim)
            for original, dim in zip(original_shape, shape)
        ):
            raise ValueError(
                "Specialized MatMul input shape disagrees with its descriptor"
            )
        replacement = dict(desc, shape=tuple(shape), ori_shape=tuple(shape))
        resolved[i] = (
            [replacement, *arg[1:]] if isinstance(arg, (list, tuple)) else replacement
        )
    return resolved


def _matmul_batch_shape(shape_a, shape_b):
    rank = max(len(shape_a), len(shape_b)) - 2
    batch_a = (1,) * (rank - len(shape_a) + 2) + tuple(shape_a[:-2])
    batch_b = (1,) * (rank - len(shape_b) + 2) + tuple(shape_b[:-2])
    batch = []
    for a, b in zip(batch_a, batch_b):
        if a == b or a == 1:
            batch.append(b)
        elif b == 1:
            batch.append(a)
        elif a < 0 or b < 0:
            batch.append(-1)
        else:
            raise ValueError("MatMul input batch dimensions cannot broadcast")
    return batch


def _build_mm_args(args_list, input_num, mm_attr1, mm_attr2):
    _inputs_ = []
    _origin_inputs_ = []
    _origin_outputs_ = []
    _m = 0
    _n = 0
    logger.info("CV fusion op, matmul input(%s)", input_num)
    # 遍历args中的每个元素
    for i, arg in enumerate(args_list[:input_num]):
        if i >= input_num:
            continue
        msg = "Processing input " + str(i) + ":" + str(arg)
        logger.info("CV fusion op, matmul input info: %s", msg)
        CommonUtility.print_compile_log("", msg, AscendCLogLevel.LOG_INFO)
        _origin_inputs_.append(arg)
        if arg is not None:
            if isinstance(arg, (list, tuple)) and len(arg) != 0:
                _inputs_.append(arg[0])
            else:
                _inputs_.append(arg)
        else:
            _inputs_.append(arg)
        _inputs_[-1]["param_name"] = "input" + str(i)
        shape = _inputs_[-1]["shape"]
        _inputs_[-1]["shape"] = shape
        _inputs_[-1]["ori_shape"] = shape
        if i == 0:
            if mm_attr1["value"]:  # a矩阵是否有transpose
                _m = shape[-1]
            else:
                _m = shape[-2]
        if i == 1:
            if mm_attr2["value"]:  # b矩阵是否有transpose
                _n = shape[-2]
            else:
                _n = shape[-1]

    msg = "Processing output " + ":" + str(args_list[-2])
    logger.info("CV fusion op, matmul output info: %s", msg)
    CommonUtility.print_compile_log("", msg, AscendCLogLevel.LOG_INFO)
    # Cube output batches follow both inputs, independently of epilogue broadcasts.
    write_shape = _matmul_batch_shape(_inputs_[0]["shape"], _inputs_[1]["shape"])
    write_shape.extend((_m, _n))
    _origin_outputs_.append(dict(args_list[-2]))
    _origin_outputs_[-1]["param_name"] = "output0"
    _origin_outputs_[-1]["shape"] = tuple(write_shape)
    _origin_outputs_[-1]["dtype"] = _inputs_[-1]["dtype"]
    _origin_outputs_[-1]["ori_shape"] = tuple(write_shape)
    logger.info(
        "CV fusion op, m=%s, n=%s new matmul output info: %s",
        _m,
        _n,
        str(_origin_outputs_[-1]),
    )
    return _origin_inputs_, _origin_outputs_, _inputs_


def fill_conv_origin_input(_origin_inputs_, input_arg, logical_index):
    op_msg = "Processing input " + str(logical_index) + ":" + str(input_arg)
    logger.info("CV fusion op, conv input info: %s", op_msg)
    CommonUtility.print_compile_log("", op_msg, AscendCLogLevel.LOG_INFO)
    _origin_inputs_.append(input_arg)
    # 与 CreateConvSubgraphAttr 对齐：x=NCHW，filter=FRACTAL_Z，其余可选输入按 ND。
    _origin_inputs_[-1]["ori_shape"] = _origin_inputs_[-1]["shape"]
    if logical_index == 0:
        _origin_inputs_[-1]["ori_format"] = "NCHW"
        _origin_inputs_[-1]["format"] = "NCHW"
    elif logical_index == 1:
        _origin_inputs_[-1]["ori_format"] = "NCHW"
        _origin_inputs_[-1]["format"] = "FRACTAL_Z"
    else:
        _origin_inputs_[-1]["ori_format"] = "ND"
        _origin_inputs_[-1]["format"] = "ND"


def build_conv_args(args_list, config):
    """构造 Conv2DV2/ExtendConv2D 二次 tiling 入参。

    ExtendConv2D 逻辑槽位固定 10 个：0 x、1 filter、2 bias(has_bias)、3 offset_w 恒空、
    4 scale0(has_scale0)、5-9 恒空。Conv2DV2 仍按已连接输入紧凑排布。
    """
    _origin_inputs_ = []
    _origin_outputs_ = []
    input_num = config.input_num
    logger.info("CV fusion op, conv input(%s)", input_num)

    input_args = args_list[:input_num]  # input_num是实际输入个数
    input_index = 0

    def take_connected(logical_index):
        nonlocal input_index
        if input_index >= len(input_args):
            logger.error(
                "CV fusion op, conv input %s missing, input_num=%s, has_bias=%s, has_scale0=%s",
                logical_index,
                input_num,
                config.has_bias,
                config.has_scale0,
            )
            _origin_inputs_.append(None)
            return
        fill_conv_origin_input(_origin_inputs_, input_args[input_index], logical_index)
        input_index += 1

    def take_empty(logical_index):
        _origin_inputs_.append(None)
        logger.info("CV fusion op, conv input %s is nullptr", logical_index)

    if config.is_extend_conv2d:
        extend_conv2d_logical_input_num = 10
        for i in range(extend_conv2d_logical_input_num):
            if i in (0, 1):
                take_connected(i)
            elif i == 2:
                take_connected(i) if config.has_bias else take_empty(i)
            elif i == 4:
                take_connected(i) if config.has_scale0 else take_empty(i)
            else:
                take_empty(i)
    else:
        for i in range(input_num):
            take_connected(i)

    op_msg = "Processing output " + ":" + str(args_list[-2])
    logger.info("CV fusion op, conv output info: %s", op_msg)
    CommonUtility.print_compile_log("", op_msg, AscendCLogLevel.LOG_INFO)
    _origin_outputs_.append(args_list[-2])
    _origin_outputs_[-1]["param_name"] = "output0"
    _origin_outputs_[-1]["shape"] = args_list[-2]["shape"]
    _origin_outputs_[-1]["dtype"] = args_list[-2]["dtype"]
    _origin_outputs_[-1]["ori_shape"] = args_list[-2]["shape"]
    _origin_outputs_[-1]["ori_format"] = config.data_format
    _origin_outputs_[-1]["format"] = config.data_format
    if config.is_extend_conv2d:
        # ExtendConv2D proto 含可选第二输出；tiling 侧按双输出占位，避免输出个数校验失败。
        _origin_outputs_.append(_origin_outputs_[-1])
    logger.info("CV fusion op, new conv output info: %s", str(_origin_outputs_[-1]))
    return _origin_inputs_, _origin_outputs_


def _normalize_dense_bmm_batch_prefix(inputs, outputs, attrs):
    """Use a three-dimensional native descriptor for equal dense batch prefixes."""
    if len(inputs) != 2 or len(outputs) != 1:
        return inputs, outputs
    tensors = inputs + outputs
    if any(not isinstance(tensor, dict) for tensor in tensors):
        return inputs, outputs
    shapes = [list(tensor.get("shape", ())) for tensor in tensors]
    rank = len(shapes[0])
    if rank < 3 or any(len(shape) != rank for shape in shapes):
        return inputs, outputs
    for tensor, shape in zip(tensors, shapes):
        if (
            tensor.get("format") != "ND"
            or tensor.get("strides")
            or tensor.get("stride")
            or tensor.get("valid_shape")
            or tensor.get("slice_offset")
            or (tensor.get("ori_shape") and list(tensor["ori_shape"]) != shape)
            or any(not isinstance(dim, int) or dim <= 0 for dim in shape)
        ):
            return inputs, outputs
    prefix = shapes[0][:-2]
    if shapes[1][:-2] != prefix or shapes[2][:-2] != prefix:
        return inputs, outputs
    batch = 1
    for dim in prefix:
        if batch > ((1 << 63) - 1) // dim:
            return inputs, outputs
        batch *= dim
    flags = {attr["name"]: attr.get("value", False) for attr in attrs}
    transpose_a = flags.get("transpose_x1", flags.get("adj_x1", False))
    transpose_b = flags.get("transpose_x2", flags.get("adj_x2", False))
    m, k1 = shapes[0][-1 if transpose_a else -2], shapes[0][-2 if transpose_a else -1]
    k2, n = shapes[1][-1 if transpose_b else -2], shapes[1][-2 if transpose_b else -1]
    if k1 != k2 or shapes[2][-2:] != [m, n]:
        return inputs, outputs
    result = []
    for tensor, shape in zip(tensors, shapes):
        folded = dict(tensor)
        folded["shape"] = (batch, shape[-2], shape[-1])
        folded["ori_shape"] = folded["shape"]
        if tensor.get("total_shape"):
            total = list(tensor["total_shape"])
            if len(total) != rank or total[:-2] != prefix:
                return inputs, outputs
            folded["total_shape"] = (batch, total[-2], total[-1])
        result.append(folded)
    return result[:2], result[2:]


def _process_tiling_info(
    is_batch, compile_info, origin_inputs, origin_outputs, attrs, tiling_key_list
):
    tiling_info = TilingInfo()
    op_type = "BatchMatMulV3" if is_batch else "MatMulV3"
    tiling_data_type = f"{op_type}TilingData"

    if is_batch and origin_inputs and len(origin_inputs[0]["shape"]) > 6:
        origin_inputs, origin_outputs = _normalize_dense_bmm_batch_prefix(
            origin_inputs, origin_outputs, attrs
        )
    run_info = do_op_tiling(
        op_type, compile_info, origin_inputs, origin_outputs, None, None, attrs
    )
    tiling_info.tiling_data = run_info["tiling_data"]
    tiling_info.tiling_key = run_info["tiling_key"]
    tiling_info.static_workspace_size = sum(run_info["workspaces"])
    tiling_key_list[0] = tiling_info.tiling_key
    cube_block_dim = run_info["block_dim"]
    tiling_info.file_content = gen_static_shape_v2(
        op_type, tiling_data_type, run_info["tiling_data"]
    )

    return tiling_info, cube_block_dim


def is_matmul_relu_fixpip(tiling_info, cube_info):
    key = tiling_info.tiling_key
    # ON_THE_FLY Basic model, including BMM IterBatch and MergeBatch.
    # Keep in sync with GenCvFixpipeReluKeyExpr in codegen_tiling_utils.cpp.
    if not cube_info[4]:
        return False
    if cube_info[1] and (key & ~0x50) in (257, 258, 769):
        return True
    if (key & ~0x50) == 1:
        origin_inputs = cube_info[5] if len(cube_info) > 5 else ()
        if not origin_inputs or origin_inputs[-1].get("dtype") in (None, "float32"):
            return False
    return (key & 0x30000) != 0x30000 and (key & ~0x30050) in (1, 2)


MATMUL_HF32_ENABLE_BIT = 0x40


def _matmul_uses_hf32(cube_attributes, is_batch):
    mode = cube_attributes.get("enable_hf32", False)
    if is_batch:
        return bool(mode)
    return bool(mode & MATMUL_HF32_ENABLE_BIT)


def _is_fp32_large_k(a_trans, a_shape, cube_output_type_size, enable_hf32):
    """fp32类型且K轴>=2048且未启用hf32时, CV融合不能选择UB模板(精度问题), 需走common兜底"""
    if cube_output_type_size != 4:  # 非fp32
        return False
    if enable_hf32:  # 启用hf32时不走common兜底
        return False
    if not a_shape or len(a_shape) < 2:
        return False
    k_value = a_shape[-2] if a_trans else a_shape[-1]
    logger.info(
        "CV fusion op, fp32 large K check, a_trans=%s, k_value=%s", a_trans, k_value
    )
    return k_value >= 2048


def is_fp32_large_k_matmul(tiling_info, cube_info, enable_hf32=False):
    """静态场景: 从 tiling_key bit4-5 解码 A_TRANS"""
    if tiling_info is None or len(cube_info) <= 5:
        return False
    origin_inputs = cube_info[5]
    if not origin_inputs or not isinstance(origin_inputs[0], dict):
        return False
    a_trans = (tiling_info.tiling_key >> 4) & 0x3
    return _is_fp32_large_k(
        a_trans, origin_inputs[0].get("shape"), cube_info[0], enable_hf32
    )


def is_fp32_large_k_matmul_dynamic(cube_info, a_trans, enable_hf32=False):
    """动态场景: 直接传入 a_trans, origin_inputs 在 cube_info[4]"""
    if len(cube_info) <= 4:
        return False
    origin_inputs = cube_info[4]
    if not origin_inputs or not isinstance(origin_inputs[0], dict):
        return False
    return _is_fp32_large_k(
        a_trans, origin_inputs[0].get("shape"), cube_info[0], enable_hf32
    )


def _apply_fixpip_fusion(tiling_info, cube_block_dim):
    """fixpip融合模式: relu + fixpip场景, 走UB无db模板"""
    content = f"#define CUBE_BLOCK_DIM {cube_block_dim}\n"
    logger.info("CV fusion op, entering fixpip fusion mode.")
    tiling_info.file_content += (
        "\n#define CV_RELU_FIXPIP_MODE 1\n#define CV_UB_NO_DB 1\n"
    )
    return content


SafetyFusionCtx = namedtuple(
    "SafetyFusionCtx",
    [
        "compile_kwargs",
        "cross_info",
        "tiling_info",
        "is_batch",
        "cube_block_dim",
        "tiling_key",
        "use_cv_common",
        "task_ratio",
    ],
    defaults=[2],
)


def _uses_native_iterbatch_cv(tiling_info, cube_info):
    return (
        tiling_info is not None
        and cube_info is not None
        and len(cube_info) > 7
        and cube_info[1]
        and cube_info[7]
        and (tiling_info.tiling_key & ~0xF0) == 258
    )


def _should_use_safety_fusion(
    tiling_key, cube_tiling_key_ub, tiling_info, cube_info, enable_hf32, task_ratio=2
):
    """判断是否需要走safety兜底模式"""
    if tiling_key == -1:
        return True
    if task_ratio == 1 and cube_tiling_key_ub not in (1, 2):
        return True
    tensor_bfull_ub = (
        cube_tiling_key_ub == 0x20002
        and cube_info is not None
        and len(cube_info) > 1
        and cube_info[0] == 4
        and not cube_info[1]
    )
    if (
        cube_tiling_key_ub not in (1, 2, 0x20001)
        and not tensor_bfull_ub
        and not _uses_native_iterbatch_cv(tiling_info, cube_info)
    ):
        return True
    return is_fp32_large_k_matmul(tiling_info, cube_info, enable_hf32)


def _apply_safety_fusion(ctx):
    """safety兜底融合模式: 走common模板"""
    tiling_info = ctx.tiling_info
    # Tensor API changes the API-level bits; the native strategy keeps its MIX requirements.
    strategy_key = tiling_info.tiling_key
    if strategy_key & 0xF == 2:
        strategy_key -= 1
    is_in_mix_white_list = (
        ctx.is_batch and strategy_key in CV_COMMON_BMM_MIX_WHITE_LIST
    ) or (not ctx.is_batch and strategy_key in CV_COMMON_MIX_WHITE_LIST)
    if is_in_mix_white_list:
        tiling_info.file_content += "\n#define CV_SAFETY_FUSION_MIX_MODE 1\n"
    logger.info(
        "CV fusion op, entering safety fusion mode. vector_tiling_key=%s, is_batch=%s, cube_tiling_key=%s",
        ctx.tiling_key,
        ctx.is_batch,
        tiling_info.tiling_key,
    )
    tiling_info.file_content += "\n#define CV_SAFETY_FUSION 1\n"
    ctx.use_cv_common[0] = True
    vec_block_dim, wss, is_aiv_only, use_launch_aic_num = (
        static_shape_cv_common_compile(
            **ctx.compile_kwargs,
            cross_info=ctx.cross_info,
            cube_tiling_key=tiling_info.tiling_key,
        )
    )
    if is_aiv_only:
        tiling_info.file_content += "\n#define CV_SAFETY_FUSION_AIV_ONLY 1\n"
        new_block_dim = max(ctx.cube_block_dim, vec_block_dim)
    else:
        new_block_dim = max(
            ctx.cube_block_dim, (vec_block_dim + ctx.task_ratio - 1) // ctx.task_ratio
        )
    cv_aic_num = new_block_dim if use_launch_aic_num else ctx.cube_block_dim
    logger.info(
        "CV fusion op, CV_AIC_NUM=[%s] CV_AIV_NUM=[%s] CV_VEC_WSS=[%s] bytes",
        str(cv_aic_num),
        str(vec_block_dim),
        str(wss),
    )
    if cv_aic_num >= 0:
        tiling_info.file_content += f"\n#define CV_AIC_NUM {cv_aic_num}\n"
    vector_macros = ""
    if vec_block_dim >= 0:
        vector_macros += f"#define CV_AIV_NUM {vec_block_dim}\n"
    if wss >= 0:
        vector_macros += f"#define CV_VEC_WSS {wss}ULL\n"
    if vector_macros:
        tiling_info.file_content += "\n" + vector_macros
    return f"#define CUBE_BLOCK_DIM {new_block_dim}\n" + vector_macros


def _apply_ub_fusion(tiling_info, tiling_key, cube_block_dim):
    """UB融合模式: 走UB复用模板"""
    content = f"#define CUBE_BLOCK_DIM {cube_block_dim}\n"
    logger.info(
        "CV fusion op, entering UB fusion mode, cube_tiling_key=%s, vector tilingkey=%s.",
        tiling_info.tiling_key,
        tiling_key,
    )
    tiling_info.file_content += "\n#define CV_UB_FUSION 1\n"
    if tiling_key == 0:
        logger.info("CV fusion op, entering UB fusion mode with no db.")
        tiling_info.file_content += "\n#define CV_UB_NO_DB 1\n"
    else:  # tiling_key 为1表示UB复用循环模板(非全载模板)
        logger.info("CV fusion op, entering UB fusion mode with db.")
        tiling_info.file_content += "\n#define CV_UB_DB 1\n"
    return content


def template_decider(
    compile_context, tiling_info, cube_info, is_conv=False, enable_hf32=False
):
    _, is_batch, cube_block_dim, use_cv_common, has_relu = cube_info[:5]
    compile_kwargs = {
        "kernel_name": compile_context.kernel_name,
        "temp_dir": compile_context.temp_dir,
        "graph_name": compile_context.graph_name,
        "vector_core_num": compile_context.vector_core_num,
    }
    cross_info = CrossCompileInfo(
        is_cross_compile_flag=compile_context.is_cross_compile_flag,
        cross_compiler_prefix=compile_context.cross_compiler_prefix,
        target_machine=compile_context.target_machine,
    )
    tiling_key = static_shape_cv_compile(**compile_kwargs, cross_info=cross_info)
    if (
        compile_context.cv_task_ratio == 2
        and _uses_native_iterbatch_cv(tiling_info, cube_info)
        and tiling_key > 0
    ):
        raise RuntimeError("Native IterBatch CV requires a non-DB Vector candidate")
    # Host dispatch must use the native Cube kernel entry key.
    host_tiling_content = f"#define CUBE_TILING_KEY {tiling_info.tiling_key}\n"
    logger.info("CV fusion op, get vector tilingkey(%s)", tiling_key)
    use_cv_common = use_cv_common or [False]
    cube_tiling_key_ub = tiling_info.tiling_key & ~0xF0

    # 分支1: fixpip融合模式
    if is_matmul_relu_fixpip(tiling_info, cube_info) and not is_conv:
        host_tiling_content += _apply_fixpip_fusion(tiling_info, cube_block_dim)
    # 分支2: safety兜底模式(非UB key/无UB模板/fp32大K)
    elif not is_conv and _should_use_safety_fusion(
        tiling_key,
        cube_tiling_key_ub,
        tiling_info,
        cube_info,
        enable_hf32,
        compile_context.cv_task_ratio,
    ):
        host_tiling_content += _apply_safety_fusion(
            SafetyFusionCtx(
                compile_kwargs=compile_kwargs,
                cross_info=cross_info,
                tiling_info=tiling_info,
                is_batch=is_batch,
                cube_block_dim=cube_block_dim,
                tiling_key=tiling_key,
                use_cv_common=use_cv_common,
                task_ratio=compile_context.cv_task_ratio,
            )
        )
    # 分支3: UB融合模式
    else:
        host_tiling_content += _apply_ub_fusion(tiling_info, tiling_key, cube_block_dim)
    return host_tiling_content


def map_dtype_to_string(dtype):
    dtype_map = {
        "bfloat16": "bfloat16_t",
        "float16": "half",
        "float32": "float",
        "int8": "int8_t",
        "int16": "int16_t",
        "int32": "int32_t",
        "int64": "int64_t",
        "uint8": "uint8_t",
        "uint16": "uint16_t",
        "uint32": "uint32_t",
        "uint64": "uint64_t",
    }

    return dtype_map.get(dtype.lower(), dtype)


def create_matmul_tiling_undef_header():
    return """
#ifndef __UNDEF_MATMULV3_HEADER__
#define __UNDEF_MATMULV3_HEADER__
#undef GET_TILING_DATA_PTR_WITH_STRUCT
#undef COPY_TILING_WITH_STRUCT
#undef COPY_TILING_WITH_ARRAY
#undef GET_TILING_DATA
#undef GET_TILING_DATA_MEMBER
#undef GET_TILING_DATA_WITH_STRUCT
#undef __tiling_data_ptr__
#undef CV_NATIVE_ITERBATCH_FUSION
#endif
"""


def _write_matmul_host_tiling_files(
    compile_context, tiling_info, cube_info, enable_hf32, host_tiling_content_old
):
    """写入matmul静态场景host端tiling文件(含cv_common兜底目录)"""
    host_tiling_content_old += template_decider(
        compile_context, tiling_info, cube_info, enable_hf32=enable_hf32
    )
    for sub in ("", "cv_common"):
        generate_file(
            os.path.join(compile_context.temp_dir, "host", sub),
            "autofuse_cube_tiling_data.h",
            host_tiling_content_old,
        )


def _write_matmul_device_tiling_files(compile_context, tiling_info, cube_info):
    """写入matmul静态场景device端tiling文件(含cv_common兜底目录)"""
    _, _, _, _, has_relu, origin_inputs, origin_outputs = cube_info[:7]
    device_tiling_data = f"""\n#include "arch35/mat_mul_tiling_data.h"
#define IS_ENABLE_RELU {str(has_relu).lower()}
#define OP_TYPE_RELU_VALUE {5 if has_relu else 0}UL // 自动融合新增
#define DTYPE_X1 {map_dtype_to_string(origin_inputs[-1]["dtype"])}
#define DTYPE_X2 {map_dtype_to_string(origin_inputs[-1]["dtype"])}
#define DTYPE_Y {map_dtype_to_string(origin_outputs[-1]["dtype"])}
#define DTYPE_BIAS {map_dtype_to_string(origin_outputs[-1]["dtype"])}
"""
    if compile_context.cv_task_ratio == 2 and _uses_native_iterbatch_cv(
        tiling_info, cube_info
    ):
        tiling_info.file_content += "\n#define CV_NATIVE_ITERBATCH_FUSION 1\n"
    tiling_info_undef = create_matmul_tiling_undef_header()
    tiling_info.file_content += device_tiling_data
    device_tiling_content = tiling_info_undef + tiling_info.file_content
    for sub in ("", "cv_common"):
        generate_file(
            os.path.join(compile_context.temp_dir, "device", sub),
            "autofuse_cube_tiling_data.h",
            device_tiling_content,
        )


def create_matmul_tiling_data(
    compile_context, tiling_info, cube_info, enable_hf32=False, native_core_limits=None
):
    cube_output_type_size = cube_info[0]
    is_batch = cube_info[1]

    # 根据is_batch设置结构体名称和数据访问路径
    struct_name = (
        "BatchMatMulV3BasicTilingData" if is_batch else "MatMulV3BasicTilingData"
    )
    data_prefix = "tmpTilingData->matMulTilingData" if is_batch else "(*tmpTilingData)"

    native_iterbatch = compile_context.cv_task_ratio == 2 and _uses_native_iterbatch_cv(
        tiling_info, cube_info
    )
    if not is_batch and (tiling_info.tiling_key & ~0xF0) == 0x8002:
        struct_name = "MatMulEmuBf16x9TilingData"
    if native_iterbatch:
        struct_name = "BatchMatMulV3IterBatchBasicTilingData"
        data_prefix = "(*tmpTilingData)"

    # 生成host端tiling数据
    host_tiling_data = f"""
#include "arch35/mat_mul_tiling_data.h"
#define CUBE_WORKSPACE_SIZE {tiling_info.static_workspace_size}ULL
const int32_t cube_output_type_size = {cube_output_type_size};
GET_TILING_DATA_PTR_WITH_STRUCT({struct_name}, tmpTilingData, tmpTilingGM);
"""

    if native_iterbatch:
        host_tiling_data += "#define CV_NATIVE_ITERBATCH_FUSION 1\n"

    # 构建class_body，使用data_prefix处理不同的数据访问路径
    # ub_align_value固定32元素: 与kernel侧de445b95的上确界行宽对齐(basen_align
    # 为所有dtype的32B对齐行宽上确界), 保证host侧basen_basem_align与kernel一致
    class_body = "const int32_t ub_align_value = 32;\n"
    class_body += (
        f"const int32_t basen_align = ({data_prefix}.baseN + ub_align_value - 1) "
        f"/ ub_align_value * ub_align_value;\n"
    )
    if native_iterbatch:
        class_body += (
            f"const int32_t basen_basem_align = ({data_prefix}.baseM * "
            f"{data_prefix}.iterBatchL0 + 1) * basen_align;\n"
        )
    else:
        class_body += (
            f"const int32_t basen_basem_align = ({data_prefix}.baseM * basen_align) "
            f"/ {compile_context.cv_task_ratio} + basen_align;\n"
        )
    if is_matmul_relu_fixpip(tiling_info, cube_info):
        class_body += "#define CV_RELU_FIXPIP_MODE 1\n"

    # 写入host端文件(空tiling_key/cube_block_dim占位)
    host_tiling_content = tiling_info.file_content + host_tiling_data + class_body
    if native_core_limits is not None:
        aic_limit, aiv_limit = native_core_limits
        host_tiling_content += (
            f"#define CV_COMPILED_AIC_LIMIT {int(aic_limit)}U\n"
            f"#define CV_COMPILED_AIV_LIMIT {int(aiv_limit)}U\n"
        )
    host_tiling_content_old = host_tiling_content
    host_tiling_content += "#define CUBE_TILING_KEY 0\n"
    host_tiling_content += "#define CUBE_BLOCK_DIM 0\n"
    for sub in ("", "cv_common"):
        generate_file(
            os.path.join(compile_context.temp_dir, "host", sub),
            "autofuse_cube_tiling_data.h",
            host_tiling_content,
        )
    # 写入host端文件(带vector模板选择宏)
    _write_matmul_host_tiling_files(
        compile_context, tiling_info, cube_info, enable_hf32, host_tiling_content_old
    )
    # 写入device端文件
    _write_matmul_device_tiling_files(compile_context, tiling_info, cube_info)


def create_matmul_dynamic_tiling_data(temp_dir, cube_info):
    _, is_batch, use_cv_common, has_relu, origin_inputs, origin_outputs = cube_info[:7]
    use_cv_common_flag = (
        use_cv_common[0] if isinstance(use_cv_common, list) else bool(use_cv_common)
    )
    # 生成host端tiling数据
    # The runtime key may select a different native template on each shape.
    # Preserve the complete tiling payload, including Common fallbacks.
    tiling_types = (
        (
            "BatchMatMulV3BasicTilingData",
            "BatchMatMulV3TilingData",
            "BatchMatMulV3IterBatchBasicTilingData",
            "BatchMatMulV3MergeBatchBasicTilingData",
            "BatchMatMulToMulBasicTilingData",
            "MatMulV3KEqZeroBasicTilingData",
        )
        if is_batch
        else (
            "MatMulV3BasicTilingData",
            "MatMulV3TilingDataCopy",
            "MatMulV3TilingData",
            "MatMulToMulBasicTilingData",
            "MatMulFmaTilingData",
            "MatMulV3KEqZeroBasicTilingData",
        )
    )
    capacity = f"sizeof({tiling_types[0]})"
    for tiling_type in tiling_types[1:]:
        capacity = f"CV_DYNAMIC_TILING_MAX_SIZE({capacity}, sizeof({tiling_type}))"
    tiling_storage = f"uint8_t matmul_tiling_data[{capacity}];"
    storage_macros = (
        "#define CV_DYNAMIC_TILING_MAX_SIZE(lhs, rhs) ((lhs) > (rhs) ? (lhs) : (rhs))\n"
    )
    # Both views share the vector prefix. Device dispatch need not copy the native MM payload.
    vector_tiling_fields = """    AutofuseTilingData tiling_data;
    CVTilingData cv_tiling_data;
    uint32_t stage_size_name;
    uint32_t cube_ub_stage_size;
    uint32_t cube_m_stage_size;"""
    head_tiling_data = f"""
#ifndef DYNAMIC_MM_TILING_DATA
#define DYNAMIC_MM_TILING_DATA
#include "arch35/mat_mul_tiling_data.h"
#include "autofuse_tiling_data.h"
{storage_macros}struct CVTilingData {{
    uint32_t fusion_mode; // 0:ub; 1:safety
    uint32_t ub_mode; // 0:no db; 1:db
    uint32_t cv_aic_num;
    uint32_t cv_aiv_num;
    uint32_t cv_vec_wss;
    uint32_t mix_mode;
}};
struct alignas(8) CVVectorTilingData {{
{vector_tiling_fields}
}};
struct CVAutofuseTilingData {{
{vector_tiling_fields}
    alignas(8) {tiling_storage}
}};
static_assert(sizeof(CVVectorTilingData) == __builtin_offsetof(CVAutofuseTilingData, matmul_tiling_data),
              "CV vector prefix must preserve the native tiling offset");
"""

    # 写入host端文件
    head_tiling_data += (
        "\n#ifdef GE_CV_FIXPIPE_GRAPH\n#define GE_CV_DYNAMIC_FIXPIPE 1\n#endif\n"
    )
    host_tiling_content = head_tiling_data
    host_tiling_content += "#endif"
    generate_file(
        os.path.join(temp_dir, "host"),
        "autofuse_cube_tiling_data.h",
        host_tiling_content,
    )
    generate_file(
        os.path.join(temp_dir, "host", "cv_common"),
        "autofuse_cube_tiling_data.h",
        host_tiling_content,
    )

    # 写入device端文件
    if use_cv_common_flag:
        fusion_mode_define = "#define CV_SAFETY_FUSION 1\n"
    else:
        fusion_mode_define = "#define CV_UB_FUSION 1\n#define CV_UB_NO_DB 1\n"
    device_tiling_data = head_tiling_data
    device_tiling_data += f"""
{fusion_mode_define}
#define IS_ENABLE_RELU {str(has_relu).lower()}
#define OP_TYPE_RELU_VALUE {5 if has_relu else 0}UL // 自动融合新增
#define DTYPE_X1 {map_dtype_to_string(origin_inputs[-1]["dtype"])}
#define DTYPE_X2 {map_dtype_to_string(origin_inputs[-1]["dtype"])}
#define DTYPE_Y {map_dtype_to_string(origin_outputs[-1]["dtype"])}
#define DTYPE_BIAS {map_dtype_to_string(origin_outputs[-1]["dtype"])}
#endif
"""

    device_tiling_content = device_tiling_data
    generate_file(
        os.path.join(temp_dir, "device"),
        "autofuse_cube_tiling_data.h",
        device_tiling_content,
    )
    generate_file(
        os.path.join(temp_dir, "device", "cv_common"),
        "autofuse_cube_tiling_data.h",
        device_tiling_content,
    )


def create_conv_tiling_undef_header():
    return """
#ifndef __UNDEF_CONV2D_HEADER__
#define __UNDEF_CONV2D_HEADER__
#undef GET_TILING_DATA_PTR_WITH_STRUCT
#undef COPY_TILING_WITH_STRUCT
#undef COPY_TILING_WITH_ARRAY
#undef GET_TILING_DATA
#undef GET_TILING_DATA_MEMBER
#undef GET_TILING_DATA_WITH_STRUCT
#undef __tiling_data_ptr__
#undef CV_NATIVE_ITERBATCH_FUSION
#endif
"""


def create_conv_tiling_data(compile_context, tiling_info, cube_info, cube_attributes):
    (
        cube_output_type_size,
        _,
        _,
        _,
        _,
        has_bias,
        has_offset_w,
        has_scale0,
        origin_inputs,
        origin_outputs,
    ) = cube_info[:10]
    struct_name = "Conv2DTilingData"
    data_prefix = "(*tmpTilingData)"

    host_tiling_data = f"""
// conv2d
#include "conv/utils/conv2d_v2_tiling_def.h"
#include <algorithm>
#define CUBE_WORKSPACE_SIZE {tiling_info.static_workspace_size}ULL
const int32_t cube_output_type_size = {cube_output_type_size};
GET_TILING_DATA_PTR_WITH_STRUCT({struct_name}, tmpTilingData, tmpTilingGM);
"""

    class_body = "const int32_t ub_align_value = 32 / cube_output_type_size;\n"
    class_body += (
        f"const int32_t basen_align = ({data_prefix}.hoL0 + ub_align_value - 1) "
        f"/ ub_align_value * ub_align_value;\n"
    )
    npu_arch = cube_attributes.get("npu_arch", "5102")
    vec_num = 1
    if npu_arch != "5102":
        vec_num = 2
    class_body += f"const int32_t basen_basem_align = std::max({data_prefix}.nL0 / {vec_num}, 16u) * basen_align;\n"

    host_tiling_content = tiling_info.file_content + host_tiling_data + class_body
    host_tiling_content_old = host_tiling_content
    host_tiling_content += "#define CUBE_TILING_KEY 0\n"
    host_tiling_content += "#define CUBE_BLOCK_DIM 0\n"
    generate_file(
        os.path.join(compile_context.temp_dir, "host"),
        "autofuse_cube_tiling_data.h",
        host_tiling_content,
    )
    generate_file(
        os.path.join(compile_context.temp_dir, "host", "cv_common"),
        "autofuse_cube_tiling_data.h",
        host_tiling_content,
    )
    # 生成决定走哪一个vector模板的宏
    host_tiling_content_old += template_decider(
        compile_context, tiling_info, cube_info, True
    )
    generate_file(
        os.path.join(compile_context.temp_dir, "host"),
        "autofuse_cube_tiling_data.h",
        host_tiling_content_old,
    )
    generate_file(
        os.path.join(compile_context.temp_dir, "host", "cv_common"),
        "autofuse_cube_tiling_data.h",
        host_tiling_content_old,
    )

    device_tiling_data = f"""\n#include "conv/utils/conv2d_v2_tiling_def.h"
#define IS_ENABLE_BIAS {str(has_bias).lower()}
#define IS_ENABLE_OFFSET_W {str(has_offset_w).lower()}
#define IS_ENABLE_SCALE0 {str(has_scale0).lower()}
#define DTYPE_X1 {map_dtype_to_string(origin_inputs[0]["dtype"])}
#define DTYPE_X2 {map_dtype_to_string(origin_inputs[1]["dtype"])}
#define DTYPE_Y {map_dtype_to_string(origin_outputs[0]["dtype"])}
"""
    device_tiling_data += (
        f"""#define DTYPE_BIAS {map_dtype_to_string(origin_inputs[2]["dtype"])}\n"""
        if has_bias
        else "#define DTYPE_BIAS int32_t\n"
    )
    device_tiling_data += (
        f"""#define DTYPE_OFFSET_W {map_dtype_to_string(origin_inputs[3]["dtype"])}\n"""
        if has_offset_w
        else "#define DTYPE_OFFSET_W uint64_t\n"
    )
    device_tiling_data += (
        f"""#define DTYPE_SCALE0 {map_dtype_to_string(origin_inputs[4]["dtype"])}\n"""
        if has_scale0
        else "#define DTYPE_SCALE0 uint64_t\n"
    )
    tiling_data_undef = create_conv_tiling_undef_header()
    tiling_info.file_content += device_tiling_data
    device_tiling_content = tiling_data_undef
    device_tiling_content += tiling_info.file_content
    generate_file(
        os.path.join(compile_context.temp_dir, "device"),
        "autofuse_cube_tiling_data.h",
        device_tiling_content,
    )
    generate_file(
        os.path.join(compile_context.temp_dir, "device", "cv_common"),
        "autofuse_cube_tiling_data.h",
        device_tiling_content,
    )


def ascbc_conv_kernel_tiling_pro(
    *args,
    temp_dir,
    graph_name,
    kernel_name,
    input_num,
    output_num,
    use_list_tensor_desc,
    cube_attrs,
    tiling_key_list,
    use_cv_common=None,
    vector_core_num=None,
    is_cross_compile_flag=False,
    cross_compiler_prefix=None,
    target_machine=None,
    cv_task_ratio=2,
):
    graph_name = camel_to_snake(graph_name)
    args_list = args[0]
    if use_list_tensor_desc:
        inputs = args_list[:input_num]
        outputs = args_list[input_num : input_num + output_num]
        args_list = [inputs, outputs]
        input_num = 1
        output_num = 1

    if cube_attrs is None:
        logger.error("kernel_name=[%s] can't find cube attrs", kernel_name)
        return
    cube_attributes = cube_attrs.get("cube_attributes", {})
    if not cube_attributes:
        logger.error("kernel_name=[%s] can't find cube attributes", kernel_name)
        return

    has_bias = cube_attributes.get("has_bias", False)
    has_offset_w = cube_attributes.get("has_offset_w", False)
    has_scale0 = cube_attributes.get("has_scale0", False)
    is_extend_conv2d = cube_attributes.get("is_extend_conv2d", False)

    strides = cube_attributes.get("strides", [1, 1])
    pads = cube_attributes.get("pads", [0, 0, 0, 0])
    dilations = cube_attributes.get("dilations", [1, 1])
    groups = cube_attributes.get("groups", 1)
    data_format = cube_attributes.get("data_format", "NCHW")
    offset_x = cube_attributes.get("offset_x", 0)
    round_mode = cube_attributes.get("round_mode", "rint")
    pad_mode = cube_attributes.get("pad_mode", "SPECIFIC")
    enable_hf32 = cube_attributes.get("enable_hf32", False)
    fixed_shift_value = cube_attributes.get("fixed_shift_value", 0)
    enable_relu0 = cube_attributes.get("enable_relu0", False)
    enable_relu1 = cube_attributes.get("enable_relu1", False)
    dual_output = cube_attributes.get("dual_output", False)
    dtype0 = cube_attributes.get("dtype0", -1)
    dtype1 = cube_attributes.get("dtype1", -1)

    op_type = _get_conv_tiling_op_type(is_extend_conv2d)

    # attr 顺序需与对应 op proto 一致：ExtendConv2D 在 pad_mode 前插入 round_mode。
    conv_attr = []
    conv_attr.append({"name": "strides", "dtype": "list_int", "value": strides})
    conv_attr.append({"name": "pads", "dtype": "list_int", "value": pads})
    conv_attr.append({"name": "dilations", "dtype": "list_int", "value": dilations})
    conv_attr.append({"name": "groups", "dtype": "int", "value": groups})
    conv_attr.append({"name": "data_format", "dtype": "str", "value": data_format})
    conv_attr.append({"name": "offset_x", "dtype": "int", "value": offset_x})
    if is_extend_conv2d:
        conv_attr.append({"name": "round_mode", "dtype": "str", "value": round_mode})
    conv_attr.append({"name": "pad_mode", "dtype": "str", "value": pad_mode})
    conv_attr.append({"name": "enable_hf32", "dtype": "bool", "value": enable_hf32})
    if is_extend_conv2d:
        conv_attr.append(
            {"name": "enable_relu0", "dtype": "bool", "value": enable_relu0}
        )
        conv_attr.append(
            {"name": "enable_relu1", "dtype": "bool", "value": enable_relu1}
        )
        conv_attr.append({"name": "dual_output", "dtype": "bool", "value": dual_output})
        conv_attr.append({"name": "dtype0", "dtype": "int", "value": dtype0})
        conv_attr.append({"name": "dtype1", "dtype": "int", "value": dtype1})

    conv_input_num = cube_attributes.get("input_num", 0)
    conv_args_config = ConvArgsConfig(
        input_num=conv_input_num,
        data_format=data_format,
        has_bias=has_bias,
        has_scale0=has_scale0,
        is_extend_conv2d=is_extend_conv2d,
    )
    _origin_inputs_, _origin_outputs_ = build_conv_args(args_list, conv_args_config)

    tiling_info = TilingInfo()
    context = get_context()
    non_none_origin_inputs = [item for item in _origin_inputs_ if item is not None]
    _change_param_name_to_name(non_none_origin_inputs)
    compile_info = context.get_compile_info()
    tiling_config = {
        "name": "ascendc_op_para_size",
        "dtype": "int",
        "value": 2 * 1024 * 1024,
    }
    conv_attr.append(tiling_config)
    # fixed_shift_value 为 private attr，需显式追加，保证与 ascendc_op_para_size 的 IR 序一致。
    conv_attr.append(
        {"name": "fixed_shift_value", "dtype": "int", "value": fixed_shift_value}
    )

    tiling_data_type = "Conv2DTilingData"

    run_info = do_op_tiling(
        op_type, compile_info, _origin_inputs_, _origin_outputs_, None, None, conv_attr
    )
    tiling_info.tiling_data = run_info["tiling_data"]
    tiling_info.tiling_key = run_info["tiling_key"]
    tiling_info.static_workspace_size = sum(run_info["workspaces"])
    tiling_key_list[0] = tiling_info.tiling_key
    cube_block_dim = run_info["block_dim"]
    tiling_info.file_content = gen_static_shape_v2(
        op_type, tiling_data_type, run_info["tiling_data"]
    )

    logger.info(
        "kernel_name=[%s], cube tiling_key[%s], tiling_data=[%s], tiling_file_context=[%s]",
        kernel_name,
        str(tiling_info.tiling_key),
        str(tiling_info.tiling_data),
        str(tiling_info.file_content),
    )
    cube_output_type_size = cube_attributes.get("type_size", 4)
    cube_info = [
        cube_output_type_size,
        False,
        cube_block_dim,
        use_cv_common,
        False,
        has_bias,
        has_offset_w,
        has_scale0,
        _origin_inputs_,
        _origin_outputs_,
    ]
    compile_context = StaticCompileContext(
        kernel_name,
        temp_dir,
        graph_name,
        vector_core_num,
        is_cross_compile_flag,
        cross_compiler_prefix,
        target_machine,
        cv_task_ratio,
    )
    create_conv_tiling_data(compile_context, tiling_info, cube_info, cube_attributes)


def ascbc_matmul_kernel_tiling_pro(
    *args,
    temp_dir,
    graph_name,
    kernel_name,
    input_num,
    output_num,
    use_list_tensor_desc,
    cube_attrs,
    tiling_key_list,
    use_cv_common=None,
    vector_core_num=None,
    is_cross_compile_flag=False,
    cross_compiler_prefix=None,
    target_machine=None,
    cv_task_ratio=2,
    compile_params=None,
):
    graph_name = camel_to_snake(graph_name)
    args_list = args[0]
    if use_list_tensor_desc:
        inputs = args_list[:input_num]
        outputs = args_list[input_num : input_num + output_num]
        args_list = [inputs, outputs]
        input_num = 1
        output_num = 1

    if cube_attrs is None:
        logger.error("kernel_name=[%s] can't find cube attrs", kernel_name)
        return vector_core_num
    cube_attributes = cube_attrs.get("cube_attributes", {})
    if not cube_attributes:
        logger.error("kernel_name=[%s] can't find cube attributes", kernel_name)
        return vector_core_num

    is_batch = cube_attributes.get("is_batch", False)
    has_relu = cube_attributes.get("has_relu", False)

    mm_attr1 = {
        "name": "transpose_x1",
        "dtype": "bool",
        "value": cube_attributes.get("transpose_x1", False),
    }
    mm_attr2 = {
        "name": "transpose_x2",
        "dtype": "bool",
        "value": cube_attributes.get("transpose_x2", False),
    }
    if is_batch:
        mm_attr4 = {
            "name": "enable_hf32",
            "dtype": "bool",
            "value": cube_attributes.get("enable_hf32", False),
        }
    else:
        mm_attr4 = {
            "name": "opImplMode",
            "dtype": "int",
            "value": cube_attributes.get("enable_hf32", 0x1),
        }

    mm_input_num = cube_attributes.get("input_num", 0)
    mm_attr3 = {
        "name": "offset_x",
        "dtype": "int",
        "value": cube_attributes.get("offset_x", 0),
    }
    args_list = _resolve_static_mm_args(
        args_list, mm_input_num, cube_attributes.get("input_shapes")
    )
    _origin_inputs_, _origin_outputs_, _inputs_ = _build_mm_args(
        args_list, input_num=mm_input_num, mm_attr1=mm_attr1, mm_attr2=mm_attr2
    )

    attrs = [mm_attr1, mm_attr2, mm_attr3, mm_attr4]
    tiling_info = TilingInfo()
    context = get_context()
    _change_param_name_to_name(_inputs_)
    _change_param_name_to_name(_origin_inputs_)
    compile_info = context.get_compile_info()
    tiling_config = {
        "name": "ascendc_op_para_size",
        "dtype": "int",
        "value": 2 * 1024 * 1024,
    }
    attrs.append(tiling_config)
    is_batch = cube_attributes.get("is_batch", False)
    native_shape = tuple(_origin_outputs_[0]["shape"])
    vector_shape = tuple(args_list[-2]["shape"])
    output_broadcast = (
        len(native_shape) == len(vector_shape)
        and native_shape[:-2] == vector_shape[:-2]
        and native_shape[-2:] != vector_shape[-2:]
        and all(
            src == dst or (src == 1 and dst > 1)
            for src, dst in zip(native_shape[-2:], vector_shape[-2:])
        )
    )
    tiling_info, cube_block_dim = _process_tiling_info(
        is_batch,
        compile_info,
        _origin_inputs_,
        _origin_outputs_,
        attrs,
        tiling_key_list,
    )

    # The schedule is only a preliminary task classification. Select the native
    # key before applying a mixed C:V budget to an eventual AIV-only kernel.
    if (
        compile_params is not None
        and compile_params.get("cv_requires_mixed", False)
        and not CodeGen().is_cv_safety_aiv_only(tiling_info.tiling_key, is_batch)
    ):
        raw_aic = context.get_addition("_op_aicore_num")
        raw_aiv = vector_core_num
        effective_aic, effective_aiv = normalize_cv_core_limits(
            raw_aic, raw_aiv, f"KERNEL_TYPE_MIX_AIC_1_{cv_task_ratio}"
        )
        if (effective_aic, effective_aiv) != (int(raw_aic), int(raw_aiv)):
            with cv_core_limit_context(context, effective_aic, effective_aiv):
                tiling_info, cube_block_dim = _process_tiling_info(
                    is_batch,
                    compile_info,
                    _origin_inputs_,
                    _origin_outputs_,
                    attrs,
                    tiling_key_list,
                )
            if not CodeGen().is_cv_safety_aiv_only(tiling_info.tiling_key, is_batch):
                vector_core_num = effective_aiv
                compile_params["ai_core_num"] = effective_aic
                compile_params["vector_core_num"] = effective_aiv
                # TilingParse and the trial vector tiler must share this budget.
                generate_device_and_host_code(
                    graph_name=graph_name,
                    temp_dir=temp_dir,
                    params=compile_params,
                    code_gen=CodeGen(),
                )

    logger.info(
        "kernel_name=[%s], cube tiling_key[%s], tiling_data=[%s], tiling_file_context=[%s]",
        kernel_name,
        str(tiling_info.tiling_key),
        str(tiling_info.tiling_data),
        str(tiling_info.file_content),
    )
    cube_output_type_size = cube_attributes.get("type_size", 4)
    cube_info = [
        cube_output_type_size,
        is_batch,
        cube_block_dim,
        use_cv_common,
        has_relu,
        _inputs_,
        _origin_outputs_,
        output_broadcast,
    ]
    compile_context = StaticCompileContext(
        kernel_name,
        temp_dir,
        graph_name,
        vector_core_num,
        is_cross_compile_flag,
        cross_compiler_prefix,
        target_machine,
        cv_task_ratio,
    )
    create_matmul_tiling_data(
        compile_context,
        tiling_info,
        cube_info,
        enable_hf32=_matmul_uses_hf32(cube_attributes, is_batch),
        native_core_limits=(
            compile_params.get("ai_core_num", context.get_addition("_op_aicore_num"))
            or 0,
            vector_core_num or 0,
        )
        if compile_params is not None
        else None,
    )
    return vector_core_num


def ascbc_matmul_kernel_dynamic_tiling_pro(
    *args,
    temp_dir,
    graph_name,
    kernel_name,
    input_num,
    output_num,
    use_list_tensor_desc,
    cube_attrs,
    use_cv_common=None,
):
    graph_name = camel_to_snake(graph_name)
    args_list = args[0]
    if use_list_tensor_desc:
        inputs = args_list[:input_num]
        outputs = args_list[input_num : input_num + output_num]
        args_list = [inputs, outputs]
        input_num = 1
        output_num = 1

    if cube_attrs is None:
        logger.error("kernel_name=[%s] can't find cube attrs", kernel_name)
        return
    cube_attributes = cube_attrs.get("cube_attributes", {})
    if not cube_attributes:
        logger.error("kernel_name=[%s] can't find cube attributes", kernel_name)
        return

    is_batch = cube_attributes.get("is_batch", False)
    has_relu = cube_attributes.get("has_relu", False)

    mm_attr1 = {
        "name": "transpose_x1",
        "dtype": "bool",
        "value": cube_attributes.get("transpose_x1", False),
    }
    mm_attr2 = {
        "name": "transpose_x2",
        "dtype": "bool",
        "value": cube_attributes.get("transpose_x2", False),
    }

    mm_input_num = cube_attributes.get("input_num", 0)
    _, _origin_outputs_, _inputs_ = _build_mm_args(
        args_list, input_num=mm_input_num, mm_attr1=mm_attr1, mm_attr2=mm_attr2
    )

    cube_output_type_size = cube_attributes.get("type_size", 4)
    use_cv_common = use_cv_common or [False]
    cube_info = [
        cube_output_type_size,
        is_batch,
        use_cv_common,
        has_relu,
        _inputs_,
        _origin_outputs_,
    ]
    a_trans = 1 if cube_attributes.get("transpose_x1", False) else 0
    enable_hf32 = _matmul_uses_hf32(cube_attributes, is_batch)
    if is_fp32_large_k_matmul_dynamic(cube_info, a_trans, enable_hf32):
        use_cv_common[0] = True
        logger.info("CV fusion op, fp32 large K dynamic, force use_cv_common")
    create_matmul_dynamic_tiling_data(temp_dir, cube_info)


def asc_graph_compile_post(
    host_build_dir,
    code_gen,
    graph_name,
    kernel_file,
    json_file,
    kernel_name,
    static_compile_flag,
    is_cube=False,
    is_cross_compile_flag=False,
    cross_compiler_prefix=None,
    target_machine=None,
):
    # 生成get_kernel.cpp代码
    timestamp_set(True, graph_name, "GenGetKernel")
    get_kernel_src = code_gen.get_kernel_and_json_generator(kernel_file, json_file)
    generate_file(host_build_dir, graph_name + "_get_kernel.cpp", get_kernel_src)
    timestamp_set(False, graph_name, "GenGetKernel")

    # 重新编译host so
    timestamp_set(True, graph_name, "CompileSecondHost")
    slim_delivery = not is_cube
    ascbc_host_compile(
        HostCompileContext(
            graph_name, kernel_name, host_build_dir, True, static_compile_flag, is_cube
        ),
        cross_info=CrossCompileInfo(
            is_cross_compile_flag, cross_compiler_prefix, target_machine
        ),
        slim_export=slim_delivery,
    )
    if is_cross_compile_flag:
        compile_native_host_so(
            HostCompileContext(
                graph_name,
                kernel_name,
                host_build_dir,
                True,
                static_compile_flag,
                is_cube,
            )
        )
    timestamp_set(False, graph_name, "CompileSecondHost", True)

    host_so = os.path.join(host_build_dir, f"lib{kernel_name}.so")
    kernel_meta_dir = get_current_build_config("kernel_meta_parent_dir")
    dest = os.path.join(kernel_meta_dir, "kernel_meta")
    if slim_delivery:
        strip_slim_so(host_so, cross_compiler_prefix)
    shutil.copy(host_so, dest)
    if is_cross_compile_flag:
        native_host_so = os.path.join(
            host_build_dir + "_native", f"lib{kernel_name}.so"
        )
        native_so_name = f"lib{kernel_name}_native.so"
        native_dest_path = os.path.join(dest, native_so_name)
        shutil.copy(native_host_so, native_dest_path)
    modify_json_file(json_file, host_so, is_cross_compile_flag=is_cross_compile_flag)
    if os.path.exists(kernel_file):
        os.remove(kernel_file)


def get_graph_basic_info(params, args) -> tuple:
    schedule_results = params["schedule_results"]
    graph_name = camel_to_snake(gen_valid_name(schedule_results.get_name()))
    input_num = schedule_results.get_input_num()
    output_num = schedule_results.get_output_num()
    is_cube = schedule_results.is_cube_type()
    cube_attrs = schedule_results.get_cube_attributes()
    is_conv = schedule_results.is_conv_type()
    kernel_name = args[-1]
    vector_core_num = params["vector_core_num"]
    msg = (
        f"graph_name:{graph_name}, input_num:{input_num}, output_num:{output_num},"
        f"kernel_name:{kernel_name}, vector_core_num:{vector_core_num}, is_cube:{is_cube}"
    )
    CommonUtility.print_compile_log("", msg, AscendCLogLevel.LOG_DEBUG)
    return graph_name, input_num, output_num, is_cube, is_conv, cube_attrs


def create_compile_dirs(temp_dir) -> tuple:
    """创建device/host/pgo目录"""
    kernel_build_dir = os.path.join(temp_dir, "device")
    host_build_dir = os.path.join(temp_dir, "host")
    for dir_path in [kernel_build_dir, host_build_dir]:
        os.makedirs(dir_path, exist_ok=True)
    return kernel_build_dir, host_build_dir


def copy_so_and_modify_json(host_build_dir, kernel_name, json_file):
    host_so = os.path.join(host_build_dir, f"lib{kernel_name}.so")
    kernel_meta_dir = get_current_build_config("kernel_meta_parent_dir")
    shutil.copy(host_so, os.path.join(kernel_meta_dir, "kernel_meta"))
    modify_json_file(json_file, host_so)


def asc_graph_compile(*args, temp_dir, params):
    schedule_results = params["schedule_results"]
    if not schedule_results.is_cube_type():
        return _asc_graph_compile_impl(*args, temp_dir=temp_dir, params=params)
    kernel_type = CodeGen().get_kernel_task_type(schedule_results)
    if kernel_type not in _CV_TASK_RATIOS:
        if kernel_type == "KERNEL_TYPE_AIC_ONLY" and str(get_soc_spec("NpuArch")) in (
            "9201",
            "9202",
        ):
            # A Fixpipe schedule can still select the mixed Common fallback.
            params = {**params, "cv_task_ratio": 1}
        return _asc_graph_compile_impl(*args, temp_dir=temp_dir, params=params)
    cv_params = dict(params)
    cv_params["cv_task_ratio"] = _CV_TASK_RATIOS[kernel_type]
    cv_params["cv_requires_mixed"] = True
    context = get_context()
    requested_aic = context.get_addition("_op_aicore_num")
    requested_aiv = params.get("vector_core_num")
    aic_num, aiv_num = normalize_cv_core_limits(
        requested_aic,
        requested_aiv,
        kernel_type,
        pair_mixed=schedule_results.is_conv_type(),
    )
    cv_params["ai_core_num"] = aic_num
    cv_params["vector_core_num"] = aiv_num
    logger.info(
        "CV core limits: kernel_type=%s, requested=%s:%s, effective=%s:%s",
        kernel_type,
        requested_aic,
        requested_aiv,
        aic_num,
        aiv_num,
    )
    with cv_core_limit_context(context, aic_num, aiv_num):
        return _asc_graph_compile_impl(*args, temp_dir=temp_dir, params=cv_params)


def _asc_graph_compile_impl(*args, temp_dir, params):
    """入口为asc graph场景"""
    graph_name, input_num, output_num, is_cube, is_conv, cube_attrs = (
        get_graph_basic_info(params, args)
    )
    tiling_key_list, kernel_type_list = [-1], ["KERNEL_TYPE_AIV_ONLY"]
    _, host_build_dir = create_compile_dirs(temp_dir)
    kernel_name = args[-1]
    code_gen = CodeGen()

    cross_compile_flag = is_cross_compile(params)
    cross_compiler_prefix = (
        get_cross_compiler_prefix(params) if cross_compile_flag else None
    )
    target_machine = get_target_machine(params) if cross_compile_flag else None

    op_kernel_src, tiling_func_srcs = generate_device_and_host_code(
        graph_name=graph_name, temp_dir=temp_dir, params=params, code_gen=code_gen
    )
    static_compile_flag = is_static_compile(params, tiling_func_srcs)
    use_list_tensor_desc = op_kernel_src.find("kernel_operator_list_tensor_intf.h") > 0
    enable_parallel_compile = op_kernel_src.rfind("void fake_tiling_ids()") > 0
    # Some schedules only generate a safety/common kernel. Dynamic K cannot
    # infer that choice from a concrete native key, so follow the available entry.
    common_kernel = os.path.join(
        temp_dir, "device", "cv_common", f"{graph_name}_op_kernel.cpp"
    )
    use_cv_common = [
        is_cube and not op_kernel_src.strip() and os.path.isfile(common_kernel)
    ]
    vector_core_num = params.get("vector_core_num")
    replace_root = get_replace_kernel_root()

    if is_cube:
        if static_compile_flag:
            if is_conv:
                ascbc_conv_kernel_tiling_pro(
                    args,
                    temp_dir=temp_dir,
                    graph_name=graph_name,
                    kernel_name=kernel_name,
                    input_num=input_num,
                    output_num=output_num,
                    use_list_tensor_desc=use_list_tensor_desc,
                    cube_attrs=cube_attrs,
                    tiling_key_list=tiling_key_list,
                    use_cv_common=use_cv_common,
                    vector_core_num=vector_core_num,
                    is_cross_compile_flag=cross_compile_flag,
                    cross_compiler_prefix=cross_compiler_prefix,
                    target_machine=target_machine,
                    cv_task_ratio=params.get("cv_task_ratio", 2),
                )
            else:
                vector_core_num = ascbc_matmul_kernel_tiling_pro(
                    args,
                    temp_dir=temp_dir,
                    graph_name=graph_name,
                    kernel_name=kernel_name,
                    input_num=input_num,
                    output_num=output_num,
                    use_list_tensor_desc=use_list_tensor_desc,
                    cube_attrs=cube_attrs,
                    tiling_key_list=tiling_key_list,
                    use_cv_common=use_cv_common,
                    vector_core_num=vector_core_num,
                    cross_compiler_prefix=cross_compiler_prefix,
                    is_cross_compile_flag=cross_compile_flag,
                    target_machine=target_machine,
                    cv_task_ratio=params.get("cv_task_ratio", 2),
                    compile_params=params,
                )
            replace_host_files_if_needed(
                replace_root, temp_dir, use_cv_common, graph_name
            )
            static_shape_compile(
                kernel_name=kernel_name,
                temp_dir=temp_dir,
                graph_name=graph_name,
                tiling_key_list=tiling_key_list,
                kernel_type_list=kernel_type_list,
                use_cv_common=use_cv_common,
                is_cube=is_cube,
                vector_core_num=vector_core_num,
                is_cross_compile_flag=cross_compile_flag,
                cross_compiler_prefix=cross_compiler_prefix,
                target_machine=target_machine,
            )
        else:
            if not is_conv:
                replace_host_files_if_needed(
                    replace_root, temp_dir, use_cv_common, graph_name
                )
                ascbc_matmul_kernel_dynamic_tiling_pro(
                    args,
                    temp_dir=temp_dir,
                    graph_name=graph_name,
                    kernel_name=kernel_name,
                    input_num=input_num,
                    output_num=output_num,
                    use_list_tensor_desc=use_list_tensor_desc,
                    cube_attrs=cube_attrs,
                    use_cv_common=use_cv_common,
                )
                dynamic_shape_compile(
                    ShapeCompileContext(kernel_name, temp_dir, graph_name),
                    use_cv_common=use_cv_common,
                    is_cube=is_cube,
                    cross_info=CrossCompileInfo(
                        cross_compile_flag, cross_compiler_prefix, target_machine
                    ),
                )

    elif static_compile_flag:
        _run_pgo_and_clean_cache(
            *args,
            temp_dir=temp_dir,
            params=params,
            op_kernel_src=op_kernel_src,
            cross_compile_flag=cross_compile_flag,
            host_build_dir=host_build_dir,
        )
        replace_host_files_if_needed(replace_root, temp_dir, use_cv_common, graph_name)
        timestamp_set(True, graph_name, "CompileHost")
        static_shape_compile(
            kernel_name=kernel_name,
            temp_dir=temp_dir,
            graph_name=graph_name,
            tiling_key_list=tiling_key_list,
            kernel_type_list=kernel_type_list,
            vector_core_num=vector_core_num,
            is_cross_compile_flag=cross_compile_flag,
            cross_compiler_prefix=cross_compiler_prefix,
            target_machine=target_machine,
        )
        timestamp_set(False, graph_name, "CompileHost")

    kernel_build_dir = get_device_build_dir(temp_dir, use_cv_common)
    replace_kernel(kernel_build_dir=kernel_build_dir, graph_name=graph_name)
    timestamp_set(True, graph_name, "CompileDevice")
    kernel_file, json_file = ascbc_kernel_compile(
        args,
        graph_name=graph_name,
        kernel_name=kernel_name,
        input_num=input_num,
        output_num=output_num,
        temp_build_dir=kernel_build_dir,
        impl_mode=params.get("impl_mode"),
        use_list_tensor_desc=use_list_tensor_desc,
        enable_parallel_compile=enable_parallel_compile,
        tiling_key=tiling_key_list[0],
        kernel_type=kernel_type_list[0],
        is_cube=is_cube,
        is_conv=is_conv,
    )
    timestamp_set(False, graph_name, "CompileDevice")
    host_build_dir = get_host_build_dir(temp_dir, use_cv_common)
    asc_graph_compile_post(
        host_build_dir,
        code_gen,
        graph_name,
        kernel_file,
        json_file,
        kernel_name,
        static_compile_flag,
        is_cube,
        is_cross_compile_flag=cross_compile_flag,
        cross_compiler_prefix=cross_compiler_prefix,
        target_machine=target_machine,
    )


def compute_graph_compile(*args, temp_dir, params, vector_core_num, device_id):
    """入口为compute graph场景"""
    timestamp_set(True, "start", "Schedule")
    compute_graph = ascir.utils.deserialize("compute_graph", params["compute_graph"])
    logger.info(
        "[AUTOFUSE_BACKEND]compile start graph[%s], build dir[%s], kernel_name[%s], "
        "symbol_source_info[%s], output_symbol_shape[%s]",
        compute_graph.get_name(),
        temp_dir,
        args[-1],
        params.get("symbol_source_info", "None"),
        params.get("output_symbol_shape", "[]"),
    )
    value = params.get("symbol_source_info")
    CommonUtility.print_compile_log(
        "", f"symbol_source_info is {type(value)}, {value}", AscendCLogLevel.LOG_DEBUG
    )
    if value is None or value == "null":
        CommonUtility.print_compile_log(
            "", "maybe a static shape", AscendCLogLevel.LOG_WARNING
        )
        symbol_source_info = None
    else:
        symbol_source_info = ascir.utils.deserialize("symbol_source_info", value)
    # Do schedule
    sched = Schedule()
    schedule_results = sched.scheduleV2(compute_graph)
    timestamp_set(False, gen_valid_name(compute_graph.get_name()), "Schedule")
    # 构造ascgraph参数
    asc_param = {}
    asc_param["schedule_results"] = schedule_results
    asc_param["symbol_source_info"] = symbol_source_info
    asc_param["output_symbol_shape"] = params.get("output_symbol_shape", "[]")
    asc_param["vector_core_num"] = vector_core_num
    asc_param["device_id"] = device_id
    asc_param["host_env_os"] = params.get("host_env_os", "")
    asc_param["host_env_cpu"] = params.get("host_env_cpu", "")
    asc_graph_compile(*args, temp_dir=temp_dir, params=asc_param)


def asc_codegen_compile(*args, **kwargs):
    """自动融合算子注册到tefusion的统一编译入口，编译完成后，将编译后的`so`和`json`写入`kernel meta`目录
    **args**
    * inputs：包含输入shape、dtype
    * outputs：包含输出shape、dtype
    * attrs：对于自动融合节点，不存在原型属性，因此该字段不存在
    * kernel_name: kernel name用于生成so名称 确保在最后一个参数中

    **op_info.extra_params**
    * fused_graph: compute graph序列化后的字符串 <string>
    * symbol_source_info: shape的符号化信息，存储了如`s0`是第0个输入的第2个维度信息 <dict>
    * output_symbol_shape: infer shape所需符号化表达 <list<str>>
    """

    def asc_codegen_compile_with_tmpdir(*args, temp_dir, **kwargs):
        codegen_context = get_codegen_compile_context()
        extra_params = codegen_context.extra_params
        log_core_limit_info(codegen_context)

        # 设置 platform 到 context
        npu_arch = _set_platform_from_compile_target(codegen_context)
        CommonUtility.print_compile_log(
            "",
            f"Set platform from get_soc_spec: {npu_arch}",
            AscendCLogLevel.LOG_DEBUG,
        )

        CommonUtility.print_compile_log(
            "",
            f"params type: {type(extra_params)}, params: {extra_params}",
            AscendCLogLevel.LOG_DEBUG,
        )
        # 反序列化graph和symbol_source_info
        if not check_keys_in_dict(
            extra_params, ["compute_graph", "symbol_source_info"]
        ):
            CommonUtility.print_compile_log(
                "",
                "compute_graph and symbol_source_info do not exist",
                AscendCLogLevel.LOG_ERROR,
            )
            raise Exception("An error occurred autofuse compile for check extra_params")
        try:
            compute_graph_compile(
                *args,
                temp_dir=temp_dir,
                params=extra_params,
                vector_core_num=codegen_context.vector_core_num,
                device_id=codegen_context.device_id,
            )
        except Exception:
            dfx_flags = os.environ.get("AUTOFUSE_DFX_FLAGS", "")
            if "codegen_compile_debug=true" not in dfx_flags:
                try:
                    CommonUtility.print_compile_log(
                        "",
                        "generate debug info when catch exception",
                        AscendCLogLevel.LOG_INFO,
                    )
                    os.environ["AUTOFUSE_DFX_FLAGS"] = (
                        "codegen_compile_debug=true;" + dfx_flags
                    )
                    compute_graph_compile(
                        *args,
                        temp_dir=temp_dir,
                        params=extra_params,
                        vector_core_num=codegen_context.vector_core_num,
                        device_id=codegen_context.device_id,
                    )
                except Exception:
                    CommonUtility.print_compile_log(
                        "",
                        "catch exception when generate debug info",
                        AscendCLogLevel.LOG_INFO,
                    )
            raise

    kernel_meta_dir = get_current_build_config("kernel_meta_parent_dir")
    if not os.path.isabs(kernel_meta_dir):
        kernel_meta_dir = os.path.abspath(kernel_meta_dir)

    if not is_valid_path(kernel_meta_dir):
        CommonUtility.print_compile_log(
            "",
            f"invalid kernel meta path: `{kernel_meta_dir}'",
            AscendCLogLevel.LOG_ERROR,
        )
        raise Exception("An error occurred autofuse compile for check kernel_meta path")

    if not os.path.exists(kernel_meta_dir):
        CommonUtility.print_compile_log(
            "",
            f"kernel meta parent dir does not exist: `{kernel_meta_dir}'",
            AscendCLogLevel.LOG_ERROR,
        )
        raise Exception("An error occurred autofuse compile for check kernel_meta path")

    kernel_name = args[-1]
    from autofuse.compile_adapter import get_debug_flag

    compile_debug = get_debug_flag()
    if not compile_debug:
        with tempfile.TemporaryDirectory(
            prefix=kernel_name, dir=kernel_meta_dir
        ) as temp_dir:
            msg = f"kernel name:{kernel_name}, kernel_meta_dir:{kernel_meta_dir}, tmp:{temp_dir}"
            CommonUtility.print_compile_log("", msg, AscendCLogLevel.LOG_INFO)
            asc_codegen_compile_with_tmpdir(*args, temp_dir=temp_dir, **kwargs)
    else:
        os.environ["ASCEND_OP_COMPILE_SAVE_KERNEL_META"] = "1"
        temp_dir = tempfile.mkdtemp(prefix=kernel_name, dir=kernel_meta_dir)
        msg = f"kernel name:{kernel_name}, kernel_meta_dir:{kernel_meta_dir}, tmp:{temp_dir}"
        CommonUtility.print_compile_log("", msg, AscendCLogLevel.LOG_INFO)
        asc_codegen_compile_with_tmpdir(*args, temp_dir=temp_dir, **kwargs)
        os.environ.pop("ASCEND_OP_COMPILE_SAVE_KERNEL_META")

    CommonUtility.print_compile_log(
        "", "asc_codegen_compile finish", AscendCLogLevel.LOG_INFO
    )
