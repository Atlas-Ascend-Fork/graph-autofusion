#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
import ctypes
import fcntl
import hashlib
import json
import os
import re
import shutil
import stat
import sys
import argparse
import subprocess
import platform
import tempfile
import uuid
import time
from contextlib import contextmanager, nullcontext
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock
from dataclasses import dataclass
from functools import lru_cache, wraps
from typing import List

import asc_op_compile_base.common.utils.log as logger
from asc_op_compile_base.common.platform.platform_info import (
    get_soc_spec,
    set_current_compile_soc_info,
)


def _log_warning(message, *args):
    warning = getattr(logger, "warning", None)
    if warning is None:
        warning = getattr(logger, "warn")
    warning(message, *args)


PYF_PATH = os.path.dirname(os.path.realpath(__file__))
# An explicit ASCEND_HOME_PATH identifies the active CANN installation. Fall back
# to the install-tree-relative path only when the environment does not select one.
ASCEND_PATH = os.getenv("ASCEND_HOME_PATH", "")
if not ASCEND_PATH:
    ASCEND_PATH = os.path.join(PYF_PATH, "..", "..", "..")
machine = platform.machine()
HOST_LINK_LIBRARIES = ["tiling_api", "platform", "graph_base", "register", "acl_rt"]
CV_HOST_LINK_LIBRARIES = HOST_LINK_LIBRARIES + ["nnopbase"]
INDUCTOR_COMPILE_TRACE_LABEL = "InductorCompile"
HOST_COMPILE_MAX_WORKERS = 32
HOST_CPP_STANDARD = "-std=c++17"
CV_WRAPPER_SOURCE_NAME = "cube_kernel_tiling_wrapper.cpp"
CV_WRAPPER_SPLIT_KEY = "BCubeKernelTilingWrapperCpp"
CV_WRAPPER_CACHE_DIR_NAME = "cv_tiling_wrapper_cache"
CV_WRAPPER_SO_BASENAME = "libautofuse_cv_tiling_wrapper"
CV_WRAPPER_RPATH_OPTION = f"-Wl,-rpath,$ORIGIN/{CV_WRAPPER_CACHE_DIR_NAME}"
PGO_BUNDLE_SCHEMA_VERSION = 2
PGO_RESULT_PROTOCOL_VERSION = 2
PGO_KERNEL_FORMAT = "aicore_binary_elf_v1"
PGO_CACHE_ROOT_NAME = "pgo_v2"
# rtLaunch 外置 bin 文件交付件的固定文件名（与前端 torchair 的 KERNEL_BIN_NAME 对齐）。
KERNEL_BIN_NAME = "kernel.aicore_binary_elf_v1"

PCH_FILENAME = "autofuse_tiling_pch.h"
PCH_OUTPUT_NAME = "autofuse_tiling_pch.h.gch"
PCH_CACHE_ROOT = os.path.join(os.path.expanduser("~"), ".cache", "autofuse_pch_cache")
COMPILE_TRACE_ROOT = os.path.join(
    os.path.expanduser("~"), ".cache", "autofuse_compile_trace"
)
PCH_COMMON_HEADERS = [
    "<algorithm>",
    "<cmath>",
    "<cstdint>",
    "<cstring>",
    "<functional>",
    "<iostream>",
    "<map>",
    "<memory>",
    "<sstream>",
    "<string>",
    "<type_traits>",
    "<unordered_map>",
    "<utility>",
    "<vector>",
]


def get_dfx_flag(name):
    flags = os.getenv("AUTOFUSE_DFX_FLAGS", "")
    for flag in flags.split(";"):
        if "=" not in flag:
            continue
        key, value = flag.split("=", 1)
        if key.lstrip("-") == name:
            return value
    return ""


class CompileError(Exception):
    """Compile failed exception."""


@dataclass(frozen=True)
class PgoBundle:
    tiling_file: str
    runner_file: str
    kernel_file: str
    output_file: str
    generation: str
    ld_preload: str = ""
    cache_root: str = ""


def record_inductor_compile_duration(stage, step, graph_name, start, duration):
    from autofuse.pyautofuse import ascir

    labels = [INDUCTOR_COMPILE_TRACE_LABEL, stage, step, graph_name]
    ascir.utils.duration_record(labels, int(start), int(duration))


class InductorCompileDuration:
    def __init__(self, args, step):
        self.stage = getattr(args, "trace_stage", getattr(args, "stage", "unknown"))
        self.step = step
        self.graph_name = getattr(args, "graph_name", "unknown")
        self.start = None

    def __enter__(self):
        self.start = time.time_ns()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        end = time.time_ns()
        record_inductor_compile_duration(
            self.stage, self.step, self.graph_name, self.start, end - self.start
        )
        return False


def inductor_compile_duration(step, args_index=0):
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            compile_args = (
                args[args_index] if len(args) > args_index else kwargs.get("args")
            )
            with InductorCompileDuration(compile_args, step):
                return func(*args, **kwargs)

        return wrapper

    return decorator


def get_soc_type(args):
    """根据 soc_version 返回对应的类型"""
    if args.soc_version.startswith("Ascend910B"):
        return "dav-2201"
    elif args.soc_version.startswith("Ascend910_93"):
        return "dav-2201"
    elif args.soc_version.startswith("Ascend950") or args.soc_version in (
        "Ascend350_355e",
        "Ascend350_354f",
    ):
        return "dav-3510"
    elif args.soc_version.startswith("Ascend960DT"):
        return "dav-9201"
    elif args.soc_version.startswith("Ascend960PR"):
        return "dav-9202"
    else:
        raise ValueError(f"Unsupported soc_version: {args.soc_version}")


def get_compile_diagnostic_flags(output_file):
    """Return opt-in Bisheng flags for compiler diagnosis.

    ``codegen_compile_debug=true`` enables the per-pass timing report and a
    compiler timeline trace.  Per-pass timing is used instead of per-pass-run
    timing to limit diagnostic overhead and output volume.
    """
    if get_dfx_flag("codegen_compile_debug").lower() != "true":
        return []

    os.makedirs(COMPILE_TRACE_ROOT, exist_ok=True)
    trace_file = os.path.join(
        COMPILE_TRACE_ROOT,
        f"{os.path.basename(output_file)}.{uuid.uuid4().hex}.json",
    )
    logger.info("[CompileTrace] %s", trace_file)
    return [
        "-ftime-report=per-pass",
        f"-ftime-trace={trace_file}",
    ]


def run_compile_command(cmd: List[str], stage_name):
    diagnostics_enabled = get_dfx_flag("codegen_compile_debug").lower() == "true"
    result = subprocess.run(
        cmd,
        capture_output=not diagnostics_enabled,
        text=True,
    )
    if result.returncode != 0:
        error_msg = f"{stage_name} compile failed with code {result.returncode}"
        if result.stderr:
            error_msg += f"\nstderr: {result.stderr}"
        raise CompileError(error_msg)
    if result.stdout:
        logger.info("[%s] %s", stage_name, result.stdout)


def link_shared(target_file, obj_files, link_libraries=None, extra_link_options=None):
    link_command = [f"{ASCEND_PATH}/tools/bisheng_compiler/bin/bisheng"]
    link_command.extend(obj_files)
    link_command.extend(["-fPIC", "--shared", "-o", target_file])
    if extra_link_options:
        link_command.extend(extra_link_options)
    if link_libraries:
        link_command.extend(["-L", f"{ASCEND_PATH}/lib64"])
        link_command.extend(["-L", f"{ASCEND_PATH}/{machine}-linux/lib64"])
        link_command.extend([f"-l{link_library}" for link_library in link_libraries])
    run_compile_command(link_command, "LinkObj")
    return target_file


def is_cv_wrapper_source(source_file):
    base_name = os.path.basename(source_file)
    return base_name == CV_WRAPPER_SOURCE_NAME or base_name.endswith(
        f"_tiling_func_{CV_WRAPPER_SPLIT_KEY}.cpp"
    )


def get_shared_cv_wrapper_cache_dir(args: argparse.Namespace, temp_dir):
    output_file = getattr(args, "output_file", None)
    output_file_dir = (
        os.path.dirname(os.path.realpath(output_file)) if output_file else None
    )
    cache_root = (
        temp_dir
        or output_file_dir
        or os.getenv("RUN_DIR")
        or os.getenv("TORCHINDUCTOR_NPU_EXT_CACHE_DIR")
    )
    return os.path.join(os.path.realpath(cache_root), CV_WRAPPER_CACHE_DIR_NAME)


def read_file_bytes(file_path):
    with open(file_path, "rb") as f:
        return f.read()


def get_shared_cv_wrapper_so_path(args: argparse.Namespace, temp_dir, source_file):
    digest = hashlib.sha256()
    digest.update(read_file_bytes(source_file))
    digest.update(str(ASCEND_PATH).encode("utf-8"))
    digest.update(str(machine).encode("utf-8"))
    digest.update(str(getattr(args, "soc_version", "")).encode("utf-8"))
    digest.update(str(getattr(args, "compile_options", "")).encode("utf-8"))
    digest.update(str(getattr(args, "stage", "")).encode("utf-8"))
    so_name = f"{CV_WRAPPER_SO_BASENAME}_{digest.hexdigest()[:16]}.so"
    return os.path.join(get_shared_cv_wrapper_cache_dir(args, temp_dir), so_name)


def get_shared_cv_wrapper_soname_options(so_path):
    return [f"-Wl,-soname,{os.path.basename(so_path)}"]


def get_shared_cv_wrapper_rpath_options(args: argparse.Namespace):
    return (
        [CV_WRAPPER_RPATH_OPTION]
        if getattr(args, "shared_cv_wrapper_so", None)
        else None
    )


def build_shared_cv_wrapper_so(
    args: argparse.Namespace, temp_dir, source_file, so_path
):
    tmp_so_path = f"{so_path}.{os.getpid()}.{time.time_ns()}.tmp"
    try:
        wrapper_obj = compile_host_obj_file(args, temp_dir, source_file)
        link_shared(
            tmp_so_path,
            [wrapper_obj],
            link_libraries=CV_HOST_LINK_LIBRARIES,
            extra_link_options=get_shared_cv_wrapper_soname_options(so_path),
        )
        os.replace(tmp_so_path, so_path)
    finally:
        if os.path.exists(tmp_so_path):
            os.remove(tmp_so_path)


def ensure_shared_cv_wrapper_so(args: argparse.Namespace, temp_dir, source_file):
    so_path = get_shared_cv_wrapper_so_path(args, temp_dir, source_file)
    if os.path.exists(so_path):
        return so_path
    os.makedirs(os.path.dirname(so_path), exist_ok=True)
    lock_path = f"{so_path}.lock"
    with open(lock_path, "w") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        try:
            if os.path.exists(so_path):
                return so_path
            build_shared_cv_wrapper_so(args, temp_dir, source_file, so_path)
        finally:
            fcntl.flock(lock_file, fcntl.LOCK_UN)
    return so_path


def append_shared_cv_wrapper_so(args: argparse.Namespace, obj_files):
    shared_cv_wrapper_so = getattr(args, "shared_cv_wrapper_so", None)
    if shared_cv_wrapper_so and is_cv_fusion_compile(args):
        return obj_files + [shared_cv_wrapper_so]
    return obj_files


def prepare_shared_cv_wrapper(args: argparse.Namespace, temp_dir, host_files):
    if not is_cv_fusion_compile(args):
        return host_files
    regular_host_files = []
    wrapper_sources = []
    for source_file in host_files:
        if is_cv_wrapper_source(source_file):
            wrapper_sources.append(source_file)
        else:
            regular_host_files.append(source_file)
    if wrapper_sources:
        args.shared_cv_wrapper_so = ensure_shared_cv_wrapper_so(
            args, temp_dir, wrapper_sources[0]
        )
    return regular_host_files


def get_pgo_collector_lib_dir():
    """Locate a libaihac_codegen.so that exports the PGO collector ABI.

    When compiling from a source tree (UT/ST runs), the installed run package
    under ASCEND_PATH usually predates the sources being compiled and lacks the
    AutofusePgoCollector* symbols, so prefer the repo-built library. Deployed
    installations ship a matching library under ASCEND_PATH and fall back to it.
    """
    candidate = os.path.join(PYF_PATH, "..", "..", "..", "build", "autofuse")
    if os.path.isfile(os.path.join(candidate, "libaihac_codegen.so")):
        return os.path.realpath(candidate)
    return None


def link_pgo_executable(target_file, obj_files):
    link_command = [f"{ASCEND_PATH}/tools/bisheng_compiler/bin/bisheng", *obj_files]
    link_command.extend(["-fPIC", "-o", target_file])
    collector_dir = get_pgo_collector_lib_dir()
    if collector_dir is not None:
        link_command.extend(["-L", collector_dir])
        link_command.append(f"-Wl,-rpath,{collector_dir}")
    link_command.extend(["-L", f"{ASCEND_PATH}/lib64"])
    link_command.extend(["-L", f"{ASCEND_PATH}/{machine}-linux/lib64"])
    link_command.extend([f"-l{link_library}" for link_library in HOST_LINK_LIBRARIES])
    # PGO runners use the internal task-track collector exported by Autofuse.
    # This keeps profapi/driver symbols dynamically loaded and avoids any
    # link-time dependency on the legacy profiler shim.
    link_command.append("-laihac_codegen")
    link_command.extend(
        ["-lascendcl", "-lruntime", "-lunified_dlog", "-lascendalog", "-lc_sec", "-lm"]
    )
    link_command.extend(["-lstdc++", "-ldl", "-lpthread"])
    run_compile_command(link_command, "LinkPgoExecutable")
    return target_file


def extract_aicore_binary(kernel_obj_path, output_file):
    objcopy = shutil.which("llvm-objcopy")
    if objcopy is None:
        objcopy = os.path.join(
            ASCEND_PATH, "tools", "bisheng_compiler", "bin", "llvm-objcopy"
        )
    if not os.path.isfile(objcopy):
        raise CompileError("llvm-objcopy is required for Inductor PGO device binary")
    run_compile_command(
        [objcopy, "--dump-section", f".aicore_binary={output_file}", kernel_obj_path],
        "ExtractPgoDeviceBinary",
    )
    if not os.path.isfile(output_file) or os.path.getsize(output_file) == 0:
        raise CompileError("extracted Inductor PGO device binary is empty")
    return output_file


def build_pgo_sidecars(args, temp_dir):
    runner_obj = compile_host_obj_file(args, temp_dir, args.pgo_runner_file)
    runner_file = os.path.join(temp_dir, "pgo_runner")
    link_pgo_executable(runner_file, [runner_obj])
    args.device_files = args.pgo_device_file
    device_obj = compile_device_obj(args, temp_dir)
    kernel_file = os.path.join(temp_dir, f"pgo_kernel.{PGO_KERNEL_FORMAT}")
    extract_aicore_binary(device_obj, kernel_file)
    return runner_file, kernel_file


def get_pgo_cache_root(output_file):
    return f"{os.path.realpath(output_file)}.{PGO_CACHE_ROOT_NAME}"


def get_pgo_sidecar_paths(output_file, generation, cache_root=None):
    cache_root = cache_root or get_pgo_cache_root(output_file)
    generation_dir = os.path.join(os.path.realpath(cache_root), generation)
    output_name = os.path.basename(output_file)
    return {
        "generation_dir": generation_dir,
        "tiling_so": os.path.join(generation_dir, output_name),
        "runner": os.path.join(generation_dir, f"{output_name}.pgo_runner"),
        "kernel": os.path.join(
            generation_dir, f"{output_name}.pgo_kernel.{PGO_KERNEL_FORMAT}"
        ),
        "manifest": os.path.join(generation_dir, "manifest.json"),
    }


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_pgo_manifest(bundle):
    return {
        "bundle_schema_version": PGO_BUNDLE_SCHEMA_VERSION,
        "cache_root": PGO_CACHE_ROOT_NAME,
        "generation": bundle.generation,
        "result_protocol_version": PGO_RESULT_PROTOCOL_VERSION,
        "profiling_backend": "mspti_equivalent",
        "requires_mspti": False,
        "ld_preload": "",
        "artifacts": {
            "tiling_so": {
                "file": os.path.basename(bundle.output_file),
                "sha256": file_sha256(bundle.tiling_file),
            },
            "runner": {
                "file": os.path.basename(bundle.runner_file),
                "sha256": file_sha256(bundle.runner_file),
            },
            "kernel": {
                "file": os.path.basename(bundle.kernel_file),
                "sha256": file_sha256(bundle.kernel_file),
            },
        },
    }


def write_pgo_manifest(path, manifest):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(manifest, file, sort_keys=True)
        file.flush()
        os.fsync(file.fileno())


def cleanup_stale_pgo_generations(output_file, current_generation_dir):
    cache_root = get_pgo_cache_root(output_file)
    previous_generations = []
    try:
        for entry in os.scandir(cache_root):
            if not entry.is_dir(follow_symlinks=False):
                continue
            if os.path.realpath(entry.path) == os.path.realpath(current_generation_dir):
                continue
            previous_generations.append(
                (entry.stat(follow_symlinks=False).st_mtime_ns, entry.name, entry.path)
            )
    except OSError:
        return
    previous_generations.sort(reverse=True)
    for _, _, generation_dir in previous_generations[1:]:
        shutil.rmtree(generation_dir, ignore_errors=True)


def publish_pgo_bundle(bundle):
    output_file = os.path.realpath(bundle.output_file)
    output_dir = os.path.dirname(output_file)
    os.makedirs(output_dir, exist_ok=True)
    cache_root = bundle.cache_root or get_pgo_cache_root(output_file)
    os.makedirs(cache_root, exist_ok=True)
    paths = get_pgo_sidecar_paths(output_file, bundle.generation, cache_root)
    staging_dir = tempfile.mkdtemp(
        prefix=f".{os.path.basename(output_file)}.pgo.", dir=output_dir
    )
    staged_tiling = os.path.join(
        output_dir, f".{os.path.basename(output_file)}.{bundle.generation}.tmp"
    )
    generation_published = False
    try:
        staged_generation_tiling = os.path.join(
            staging_dir, os.path.basename(paths["tiling_so"])
        )
        staged_runner = os.path.join(staging_dir, os.path.basename(paths["runner"]))
        staged_kernel = os.path.join(staging_dir, os.path.basename(paths["kernel"]))
        shutil.copy2(bundle.tiling_file, staged_generation_tiling)
        shutil.copy2(bundle.runner_file, staged_runner)
        shutil.copy2(bundle.kernel_file, staged_kernel)
        shutil.copy2(staged_generation_tiling, staged_tiling)
        manifest = build_pgo_manifest(
            PgoBundle(
                staged_generation_tiling,
                staged_runner,
                staged_kernel,
                output_file,
                bundle.generation,
                bundle.ld_preload,
                cache_root,
            )
        )
        write_pgo_manifest(os.path.join(staging_dir, "manifest.json"), manifest)
        os.replace(staging_dir, paths["generation_dir"])
        generation_published = True
        os.replace(staged_tiling, output_file)
        cleanup_stale_pgo_generations(output_file, paths["generation_dir"])
        return paths
    except OSError as ex:
        if generation_published:
            shutil.rmtree(paths["generation_dir"], ignore_errors=True)
        raise CompileError(f"publish Inductor PGO bundle failed: {ex}") from ex
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)
        if os.path.exists(staged_tiling):
            os.remove(staged_tiling)


def iter_compile_source_files(args: argparse.Namespace):
    for source_files in (
        getattr(args, "host_files", None),
        getattr(args, "device_files", None),
    ):
        for source_file in normalize_to_list(source_files):
            yield source_file


def contains_cv_tiling_data(source_file):
    if not source_file or not os.path.exists(source_file):
        return False
    with open(source_file, "r") as f:
        return "CVAutofuseTilingData" in f.read()


def is_cv_fusion_compile(args: argparse.Namespace):
    # 首选编译调用自带的 tiling 定义内容（execute_compile 挂载，host/device/link
    # 全阶段可用）；link 阶段不重写源文件、args.host_files/device_files 未设置，
    # 依赖它保证单 bin 导出名（GetKernelBinAic vs GetKernelBin）的 CV 判定不退化。
    if "CVAutofuseTilingData" in getattr(args, "tiling_def_content", ""):
        return True
    if any(
        contains_cv_tiling_data(source_file)
        for source_file in iter_compile_source_files(args)
    ):
        return True
    tiling_file = os.path.join(
        getattr(args, "temp_dir", ""), "device", "autofuse_tiling_data.h"
    )
    return contains_cv_tiling_data(tiling_file)


def get_host_abi_compile_options(args: argparse.Namespace):
    if is_cv_fusion_compile(args):
        return [
            option
            for option in args.compile_options.split()
            if "_GLIBCXX_USE_CXX11_ABI" not in option
        ], ["-D", "_GLIBCXX_USE_CXX11_ABI=0"]
    return args.compile_options.split(), (
        []
        if "-D_GLIBCXX_USE_CXX11_ABI=" in args.compile_options
        else ["-D", "_GLIBCXX_USE_CXX11_ABI=0"]
    )


def build_host_include_options(temp_dir):
    options = [
        "-I",
        f"{ASCEND_PATH}/include",
        "-I",
        f"{ASCEND_PATH}/{machine}-linux/pkg_inc",
        "-I",
        f"{ASCEND_PATH}/{machine}-linux/pkg_inc/base",
        "-I",
        f"{ASCEND_PATH}/pkg_inc",
        "-I",
        f"{ASCEND_PATH}/pkg_inc/base",
        "-I",
        f"{ASCEND_PATH}/include/base",
        "-I",
        f"{ASCEND_PATH}/include/experiment",
        "-I",
        f"{ASCEND_PATH}/{machine}-linux/include",
        "-I",
        f"{ASCEND_PATH}/{machine}-linux/include/aclnn",
        "-I",
        f"{ASCEND_PATH}/{machine}-linux/ascendc/include/highlevel_api/tiling/platform",
        "-I",
        f"{ASCEND_PATH}/{machine}-linux/ascendc/include/highlevel_api",
        "-I",
        f"{ASCEND_PATH}/opp/built-in/op_impl/ai_core/tbe/impl/ascendc/mat_mul_v3",
        "-I",
        f"{ASCEND_PATH}/opp/built-in/op_impl/ai_core/tbe/impl/ops_nn/ascendc/mat_mul_v3",
        # conv2d 统一使用 act_conv 自定义算子路径（tilingdata/tilingkey 单一来源）
        "-I",
        f"{ASCEND_PATH}/opp/built-in/op_impl/ai_core/tbe/impl/ops_nn/ascendc/act_conv",
        "-I",
        f"{ASCEND_PATH}/opp/built-in/op_impl/ai_core/tbe/impl/ops_nn/ascendc/act_conv/conv2d_v2",
        "-I",
        f"{ASCEND_PATH}/opp/built-in/op_impl/ai_core/tbe/impl/ops_nn/ascendc/act_conv/common",
        "-I",
        f"{ASCEND_PATH}/opp/built-in/op_impl/ai_core/tbe/impl/ops_nn/ascendc/common",
        "-I",
        f"{ASCEND_PATH}/opp/built-in/op_impl/ai_core/tbe/impl/ops_nn/ascendc/common/act",
    ]
    if temp_dir is not None:
        options[0:0] = ["-I", f"{temp_dir}/host"]
    return options


def build_host_base_options(args: argparse.Namespace, temp_dir):
    soc_version = get_soc_type(args)
    options = [
        f"{ASCEND_PATH}/tools/bisheng_compiler/bin/bisheng",
        "-D",
        "kernel_EXPORTS",
        *build_host_include_options(temp_dir),
        "-fPIC",
        f"--npu-arch={soc_version}",
        HOST_CPP_STANDARD,
        "-O2",
        "-fno-common",
        "-Wextra",
        "-Wfloat-equal",
        "-fvisibility=default",
    ]
    pgo_generation = getattr(args, "pgo_generation", None)
    if pgo_generation:
        options.extend(["-D", f'AUTOFUSE_PGO_GENERATION="{pgo_generation}"'])
    return options


def build_host_output_options(source_file, obj_file):
    return [
        "-o",
        obj_file,
        "-c",
        "-x",
        "c++",
        source_file,
    ]


def generate_pch_source(host_dir):
    pch_src_path = os.path.join(host_dir, PCH_FILENAME)
    lines = ["// Auto-generated PCH source for autofuse tiling host compile"]
    lines.append("// Stable headers shared by generated Host tiling sources")
    for header in PCH_COMMON_HEADERS:
        lines.append(f"#include {header}")
    with open(pch_src_path, "w", encoding="utf-8") as file:
        file.write("\n".join(lines) + "\n")
    return pch_src_path


def build_pch_command(args, pch_src_path, pch_out_path):
    compile_options, host_abi_option = get_host_abi_compile_options(args)
    pch_args = [
        f"{ASCEND_PATH}/tools/bisheng_compiler/bin/bisheng",
        "-D",
        "kernel_EXPORTS",
        *build_host_include_options(None),
        "-fPIC",
        f"--npu-arch={get_soc_type(args)}",
        HOST_CPP_STANDARD,
        "-O2",
        "-fno-common",
        "-Wextra",
        "-Wfloat-equal",
        "-fvisibility=default",
        *compile_options,
        "-D",
        "LOG_CPP",
        *host_abi_option,
        "-x",
        "c++-header",
        pch_src_path,
        "-o",
        pch_out_path,
    ]
    return pch_args + get_compile_diagnostic_flags(pch_out_path)


def get_host_pch_key(args):
    compile_options, host_abi_option = get_host_abi_compile_options(args)
    key_data = "\0".join(
        [
            f"{ASCEND_PATH}/tools/bisheng_compiler/bin/bisheng",
            get_soc_type(args),
            HOST_CPP_STANDARD,
            *build_host_include_options(None),
            *compile_options,
            "-D",
            "kernel_EXPORTS",
            "-D",
            "LOG_CPP",
            *host_abi_option,
            *PCH_COMMON_HEADERS,
        ]
    )
    return hashlib.sha256(key_data.encode("utf-8")).hexdigest()


def get_host_pch_paths(args):
    pch_key = get_host_pch_key(args)
    root = os.path.join(PCH_CACHE_ROOT, pch_key)
    return (
        root,
        os.path.join(root, PCH_FILENAME),
        os.path.join(root, PCH_OUTPUT_NAME),
        os.path.join(root, ".lock"),
    )


def prepare_host_pch(args, paths):
    root, pch_source, pch_output, _ = paths
    os.makedirs(root, exist_ok=True)
    if os.path.isfile(pch_output) and os.path.getsize(pch_output) > 0:
        return paths
    generate_pch_source(root)
    with InductorCompileDuration(args, "CompileHostPCH"):
        run_compile_command(build_pch_command(args, pch_source, pch_output), "PCH")
    if not os.path.isfile(pch_output) or os.path.getsize(pch_output) == 0:
        raise CompileError("PCH compiler did not produce a valid output")
    return paths


def cleanup_host_pch_files(paths):
    _, pch_source, pch_output, _ = paths
    for path in (pch_source, pch_output):
        if os.path.exists(path):
            os.remove(path)


def prepare_host_pch_with_cleanup(args, paths):
    try:
        # 该打点包含缓存检查和 PCH 准备；缓存命中时不会产生 CompileHostPCH。
        with InductorCompileDuration(args, "PrepareHostPCH"):
            return prepare_host_pch(args, paths)
    except (CompileError, OSError, ValueError):
        try:
            cleanup_host_pch_files(paths)
        except OSError:
            pass
        return None


@contextmanager
def global_pch_build(args):
    """获取一份按编译上下文复用的只读 PCH。"""
    try:
        paths = get_host_pch_paths(args)
        root, _, _, lock_path = paths
        os.makedirs(root, exist_ok=True)
        with open(lock_path, "a+", encoding="utf-8") as lock_file:
            # 记录等待其他 AutoFuseCompile 释放 PCH 生成锁的耗时。
            with InductorCompileDuration(args, "WaitHostPCHLock"):
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                pch_entry = prepare_host_pch_with_cleanup(args, paths)
            finally:
                # 只在检查/生成 PCH 期间持有排他锁，不阻塞其他请求的 Host 编译。
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
    except (OSError, ValueError):
        pch_entry = None
    # PCH 已经生成完成且不会在本上下文中删除，多个请求可以并行使用。
    yield pch_entry


def invalidate_host_pch(args, pch_path):
    """删除已被编译器拒绝的当前上下文 PCH 缓存。"""
    root, _, pch_output, lock_path = get_host_pch_paths(args)
    if pch_path != pch_output:
        return
    os.makedirs(root, exist_ok=True)
    with open(lock_path, "a+", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            if os.path.exists(pch_output):
                os.remove(pch_output)
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


@contextmanager
def host_compile_batch(args):
    """在一批 Host 编译期间获取一份可复用的 PCH。"""
    # global_pch_build 在全局锁保护下检查或生成缓存 PCH，随后释放锁。
    host_files = getattr(args, "host_files", None)
    pch_context = (
        global_pch_build(args) if host_files is not None else nullcontext(None)
    )
    with pch_context as pch_entry:
        # pch_entry 保存 PCH 的相关路径，其中第 3 个元素是 .gch 文件路径。
        # 将该路径交给外层的 compile_host_objs()，让所有 Host 文件共享它。
        # 如果 PCH 生成失败，返回 None，Host 编译会自动回退到普通 C++ 编译。
        yield pch_entry[2] if pch_entry else None


def build_host_compile_cmd(
    args: argparse.Namespace,
    temp_dir,
    source_file,
    obj_file,
    pch_path=None,
    extra_flags=None,
):
    compile_options, host_abi_option = get_host_abi_compile_options(args)
    cmd = [
        *build_host_base_options(args, temp_dir),
        *compile_options,
        "-D",
        "LOG_CPP",
        *host_abi_option,
    ]
    if pch_path:
        cmd += ["-include-pch", pch_path]
    if extra_flags:
        cmd += extra_flags
    cmd += build_host_output_options(source_file, obj_file)
    cmd += get_compile_diagnostic_flags(obj_file)
    return cmd


def get_host_obj_path(source_file, temp_dir):
    return os.path.join(temp_dir, "host", os.path.basename(source_file) + ".o")


def compile_host_obj_file(
    args: argparse.Namespace, temp_dir, source_file, pch_state=None, extra_flags=None
):
    obj_file = get_host_obj_path(source_file, temp_dir)
    if pch_state:
        with pch_state["lock"]:
            pch_path = pch_state["path"]
    else:
        pch_path = None
    host_compile_cmd = build_host_compile_cmd(
        args, temp_dir, source_file, obj_file, pch_path, extra_flags
    )
    try:
        run_compile_command(host_compile_cmd, "Host")
    except CompileError as ex:
        if pch_path:
            with pch_state["lock"]:
                pch_state["path"] = None
            try:
                invalidate_host_pch(args, pch_path)
            except OSError:
                pass
            fallback_cmd = build_host_compile_cmd(args, temp_dir, source_file, obj_file)
            try:
                run_compile_command(fallback_cmd, "Host")
            except CompileError as fallback_ex:
                raise CompileError(
                    f"Host compile failed for {source_file}: {fallback_ex}"
                ) from fallback_ex
        else:
            raise CompileError(f"Host compile failed for {source_file}: {ex}") from ex
    return obj_file


def get_host_compile_worker_count(cpp_file_count):
    return min(HOST_COMPILE_MAX_WORKERS, cpp_file_count, os.cpu_count() or 1)


def normalize_to_list(value):
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


@inductor_compile_duration("CompileHostObj")
def compile_host_objs(args: argparse.Namespace, temp_dir, pch_path=None):
    host_files = prepare_shared_cv_wrapper(
        args, temp_dir, normalize_to_list(args.host_files)
    )
    if not host_files:
        return []
    pch_state = {"path": pch_path, "lock": Lock()}
    if len(host_files) == 1:
        return [compile_host_obj_file(args, temp_dir, host_files[0], pch_state)]

    obj_files = [None] * len(host_files)
    worker_count = get_host_compile_worker_count(len(host_files))
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        future_to_index = {
            executor.submit(
                compile_host_obj_file, args, temp_dir, source_file, pch_state
            ): index
            for index, source_file in enumerate(host_files)
        }
        for future in as_completed(future_to_index):
            index = future_to_index[future]
            obj_files[index] = future.result()
    return obj_files


@inductor_compile_duration("CompileHostObj")
def compile_host_obj(args: argparse.Namespace, temp_dir):
    host_files = normalize_to_list(args.host_files)
    if len(host_files) != 1:
        raise CompileError("compile_host_obj expects exactly one host source")
    return compile_host_obj_file(args, temp_dir, host_files[0])


@inductor_compile_duration("CompileDeviceObj")
def compile_device_obj(args: argparse.Namespace, temp_dir):
    base_device_file = os.path.basename(args.device_files)
    device_compile_cmd = build_device_compile_command(args, temp_dir, base_device_file)
    run_compile_command(device_compile_cmd, "Device")
    return f"{temp_dir}/device/{base_device_file}.o"


def device_source_has_rt_launch_markers(temp_dir, base_device_file):
    """device 源是否为 rtLaunch 分派入口形态（含 #ifndef AF_*_UNIT 死分支裁剪标记）。

    标记仅 codegen_bin 入口（不走 <<<）产出的源存在，legacy 源逐字节不含——宏注入由
    源内容推导，与源形态天然绑定，不依赖环境变量或前端传参（漏注入最坏是死分支未裁、
    产物偏大，不影响正确性）。
    """
    source_path = os.path.join(temp_dir, "device", base_device_file)
    try:
        with open(source_path, "r") as f:
            content = f.read()
    except OSError:
        return False
    return "AF_AIV_UNIT" in content or "AF_MIX_UNIT" in content


def build_device_compile_command(args: argparse.Namespace, temp_dir, base_device_file):
    soc_version = get_soc_type(args)
    device_compile_cmd = [
        f"{ASCEND_PATH}/tools/bisheng_compiler/bin/bisheng",
        "-I",
        f"{temp_dir}/device",
        "-I",
        f"{ASCEND_PATH}/{machine}-linux/asc/include",
        "-I",
        f"{ASCEND_PATH}/{machine}-linux/ascendc/include/highlevel_api",
        "-I",
        f"{ASCEND_PATH}/opp/built-in/op_impl/ai_core/tbe/impl/ascendc/common",
        "-I",
        f"{ASCEND_PATH}/opp/built-in/op_impl/ai_core/tbe/impl/ops_nn/ascendc/common",
        "-I",
        f"{ASCEND_PATH}/opp/built-in/op_impl/ai_core/tbe/impl/ascendc/mat_mul_v3",
        "-I",
        f"{ASCEND_PATH}/opp/built-in/op_impl/ai_core/tbe/impl/ascendc/batch_mat_mul_v3",
        "-I",
        f"{ASCEND_PATH}/opp/built-in/op_impl/ai_core/tbe/impl/ops_nn/ascendc/mat_mul_v3",
        "-I",
        f"{ASCEND_PATH}/opp/built-in/op_impl/ai_core/tbe/impl/ops_nn/ascendc/batch_mat_mul_v3",
        "-I",
        f"{ASCEND_PATH}/opp/built-in/op_impl/ai_core/tbe/impl/ascendc/common",
        "-I",
        f"{ASCEND_PATH}/opp/built-in/op_impl/ai_core/tbe/impl/ascendc/common",
        "-I",
        f"{ASCEND_PATH}/opp/built-in/op_impl/ai_core/tbe/impl/ascendc/common/cmct",
        "-I",
        f"{ASCEND_PATH}/opp/built-in/op_impl/ai_core/tbe/impl/ops_nn/ascendc/common",
        "-I",
        f"{ASCEND_PATH}/opp/built-in/op_impl/ai_core/tbe/impl/ops_nn/ascendc/common",
        "-I",
        f"{ASCEND_PATH}/opp/built-in/op_impl/ai_core/tbe/impl/ops_nn/ascendc/common/cmct",
        "-I",
        f"{ASCEND_PATH}/opp/built-in/op_impl/ai_core/tbe/impl/ops_nn/ascendc/common/act",
        "-fPIC",
        "-D",
        "HAVE_TILING",
        "-D",
        "AUTO_FUSE_DEVICE=1",
    ]
    # rtLaunch 编译单元死路径裁剪宏（与 codegen 的 #ifndef 标记配对，legacy 源无标记
    # 不注入）：AIV 单元（*_op_kernel_aiv.cpp 精确后缀匹配）注入 -D AF_AIV_UNIT 裁核内
    # fusion if 的 UB 分支体；主单元注入 -D AF_MIX_UNIT 裁核内 safety 的 mix==2 分支。
    # 不得用子串匹配：graph 名内嵌 _aiv 时主单元会被误注入 AF_AIV_UNIT → 静默算错。
    if device_source_has_rt_launch_markers(temp_dir, base_device_file):
        unit_macro = (
            "AF_AIV_UNIT"
            if base_device_file.endswith("_op_kernel_aiv.cpp")
            else "AF_MIX_UNIT"
        )
        device_compile_cmd += ["-D", unit_macro]
    device_compile_cmd += [
        f"--npu-arch={soc_version}",
        "-o",
        f"{temp_dir}/device/{base_device_file}.o",
        "-c",
        "-x",
        "asc",
        f"{temp_dir}/device/{base_device_file}",
        *get_compile_diagnostic_flags(f"{temp_dir}/device/{base_device_file}.o"),
    ]
    return device_compile_cmd


def find_aiv_device_source(args: argparse.Namespace, temp_dir):
    """定位 AIV 分派入口编译单元源文件（主 device 源同名加 _aiv 后缀）。

    rtLaunch 分派入口（后端 codegen_bin 入口产出）的 device 源由 compile_adapter
    拆分为主/AIV 两个并列编译单元；legacy 形态或非 CV 场景无 AIV 文件，返回 None。
    """
    if getattr(args, "device_files_aiv", None):
        return args.device_files_aiv
    device_files = getattr(args, "device_files", None)
    if not device_files:
        return None
    base_device_file = os.path.basename(device_files)
    if not base_device_file.endswith(".cpp"):
        return None
    aiv_source = os.path.join(
        os.path.dirname(device_files), f"{base_device_file[:-4]}_aiv.cpp"
    )
    if os.path.isfile(aiv_source):
        return aiv_source
    return None


def get_static_mix_mode(temp_dir):
    """静态收敛单 bin 判定：读烧录后的 device tiling 头，解析 kConstTilingData 的 mix_mode。

    bake 命中后 tiling 头含 INDUCTOR_CONST_TILING_DATA + constexpr kConstTilingData 完整
    初始化文本（GenConstTilingData 烧录），mix_mode 是 CVTilingData 六元组
    （fusion, ub, aic, aiv, vec_wss, mix）的最后一个。动态头两者皆无。
    返回 None 表示动态或解析失败——保守视为动态（保持双单元，不改变现状行为）。
    """
    tiling_data = os.path.join(temp_dir, "device", "autofuse_tiling_data.h")
    if not os.path.isfile(tiling_data):
        return None
    try:
        with open(tiling_data, "r") as file:
            content = file.read()
    except OSError:
        return None
    if "#define INDUCTOR_CONST_TILING_DATA" not in content:
        return None
    anchor = content.find("kConstTilingData")
    if anchor < 0:
        return None
    # 初始化文本片段内第一个"纯数字花括号组"即 CVTilingData 六元组（空组 {} 与含
    # 标识符的外层不匹配；bytes 数组在六元组之后）。
    match = re.search(r"\{[\d\s,]+\}", content[anchor : anchor + 1024])
    if match is None:
        return None
    fields = [f.strip() for f in match.group(0)[1:-1].split(",")]
    if len(fields) < 6:
        return None
    try:
        return int(fields[5])
    except ValueError:
        return None


def compile_dual_device_objs(args: argparse.Namespace, temp_dir):
    """编译主/AIV 双 device 编译单元（rtLaunch 分派入口），返回 (主obj, AIV obj|None)。

    双单元并行编译（wall time 增量收敛为两单元差值）。AIV 编译由"源存在"驱动
    （不依赖 bin_mode）；静态收敛跳过与 mtime 复用在 compile_aiv_device_obj 内。
    """
    if find_aiv_device_source(args, temp_dir) is None:
        return compile_device_obj(args, temp_dir), None
    with ThreadPoolExecutor(max_workers=2) as pool:
        main_future = pool.submit(compile_device_obj, args, temp_dir)
        aiv_future = pool.submit(compile_aiv_device_obj, args, temp_dir)
        return main_future.result(), aiv_future.result()


_DEVICE_UNITS = ("aic", "aiv")


def validate_device_unit(unit):
    """校验按单元编译的取值：只支持 aic、aiv，为空表示不指定单元。"""
    if unit and unit not in _DEVICE_UNITS:
        raise CompileError(
            f"Unsupported device unit '{unit}', expected one of: {', '.join(_DEVICE_UNITS)}"
        )


def compile_device_obj_unit(args: argparse.Namespace, temp_dir):
    """device_obj 阶段按 args.device_unit 选择编译单元，返回 (主obj|None, AIV obj|None)。

    指定 aic 或 aiv 时只编译该单元，供外层（torchair）把两个单元拆到不同进程并发；
    未指定时沿用双单元并行编译。
    """
    unit = getattr(args, "device_unit", "")
    validate_device_unit(unit)
    if unit == "aiv":
        return None, compile_aiv_device_obj(args, temp_dir)
    if unit == "aic":
        return compile_device_obj(args, temp_dir), None
    return compile_dual_device_objs(args, temp_dir)


@inductor_compile_duration("CompileDeviceObjAiv")
def compile_aiv_device_obj(args: argparse.Namespace, temp_dir):
    """编译 AIV 分派入口编译单元（bin_aiv 的 .aicore_binary 来源）。

    与主单元串行编译——实机实测双 bisheng 进程并行产生资源争用（内存带宽/页交换/
    CPU 切片），单进程降速超过并行收益，总编译时间反而变长（与 AGENTS.md"Autofuse
    编译需限制并行度防 OOM"的既有约束一致）。

    产物复用：obj 已存在且新于源（device_obj 阶段已编过）时直接返回——torchair 并行
    链路的 device_obj 阶段不传 bin_mode，AIV 编译由"AIV 源存在"驱动提前完成，link
    阶段兜底进来时零成本复用，避免同单元重复编译（此前 link 兜底现编是 BuildKernelSo
    阶段 ~200s 的主体）。静态改写会更新源文件 mtime，产物过期自动重编。

    静态收敛单 bin：bake 烧录后 mix_mode 编译期已知——mix != 2 时 AIV 入口运行时
    不可达（前端仅 mix==2 选 aiv_handle），AIV 编译单元整个跳过（link 走单 bin 分支
    仅导出 GetKernelBinAic，静态 shape 用例省去整个 AIV 单元编译）。mix==2 保持双
    单元（对称收敛涉及主 obj 必填链路与前端契约，暂不做）。动态或解析失败保守保持
    双单元（行为与现状一致）。
    """
    aiv_source = find_aiv_device_source(args, temp_dir)
    if aiv_source is None:
        return None
    static_mix_mode = get_static_mix_mode(temp_dir)
    if static_mix_mode is not None and static_mix_mode != 2:
        logger.info(
            "[DeviceAiv] static mix_mode=%d (not the single-bin mode), skip AIV compile unit",
            static_mix_mode,
        )
        return None
    base_aiv_file = os.path.basename(aiv_source)
    obj_file = f"{temp_dir}/device/{base_aiv_file}.o"
    if os.path.isfile(obj_file) and os.path.getmtime(obj_file) >= os.path.getmtime(
        aiv_source
    ):
        logger.info("[DeviceAiv] reuse existing object: %s", obj_file)
        return obj_file
    os.makedirs(f"{temp_dir}/device", exist_ok=True)
    device_compile_cmd = build_device_compile_command(args, temp_dir, base_aiv_file)
    run_compile_command(device_compile_cmd, "DeviceAiv")
    return obj_file


def generate_get_kernel_obj(
    args: argparse.Namespace, temp_dir, kernel_obj_path, export_name="GetKernelBin"
):
    """从 device .o 抽出 aicore 二进制，生成导出 GetKernelBin 的 host 对象列表。

    bin → 数据 obj 用 llvm-objcopy -I binary 直转（毫秒级），函数 obj 仅几行源码；
    返回 [函数obj, 数据obj] 一起参与链接。

    device .o 内嵌 .aicore_binary section，同时定义 legacy 的 AutofuseLaunch host 下发
    符号。rtLaunch 链路不再链接 device .o，改为抽出二进制、由 GetKernelBin 导出，供
    wrapper 经 rtRegisterAllKernel 注册后用 rtKernelLaunchWithHandleV2 下发。CV 双 bin
    场景 export_name 参数化为 GetKernelBinAic/GetKernelBinAiv。
    """
    bin_file = os.path.join(
        temp_dir, f"kernel_{export_name.lower()}.aicore_binary_elf_v1"
    )
    extract_aicore_binary(kernel_obj_path, bin_file)

    host_dir = os.path.join(temp_dir, "host")
    os.makedirs(host_dir, exist_ok=True)

    # 1) bin → 数据 obj：-I binary 直转。符号名规则 = "_binary_" + 文件名（非字母数字
    # 全部转 _）+ "_start"/"_end"（GNU/llvm objcopy 一致），与函数 obj 的 extern 声明对应。
    objcopy = shutil.which("llvm-objcopy")
    if objcopy is None:
        objcopy = os.path.join(
            ASCEND_PATH, "tools", "bisheng_compiler", "bin", "llvm-objcopy"
        )
    if platform.machine() in ("x86_64", "AMD64"):
        elf_target, bin_arch = "elf64-x86-64", "x86-64"
    else:
        elf_target, bin_arch = "elf64-littleaarch64", "aarch64"
    data_obj = os.path.join(host_dir, f"{export_name.lower()}_bin_data.o")
    run_compile_command(
        [
            objcopy,
            "-I",
            "binary",
            "-O",
            elf_target,
            "--binary-architecture",
            bin_arch,
            bin_file,
            data_obj,
        ],
        "BinToObj",
    )

    # 2) 函数 obj：几行源码（resize + memcpy），亚秒级编译。符号名 = "_binary_" +
    # objcopy 收到的完整输入路径（非字母数字全部转 _，含目录分隔符）+ "_start"/"_end"
    # ——必须与传给 objcopy 的 bin_file 字符串逐字符一致（同一变量，保证匹配）。
    sym_base = "_binary_" + re.sub(r"[^0-9a-zA-Z]", "_", bin_file)
    get_kernel_cpp = os.path.join(
        host_dir, f"autofuse_get_kernel_{export_name.lower()}.cpp"
    )
    get_kernel_src = (
        "#include <cstddef>\n"
        "#include <cstring>\n"
        "#include <vector>\n"
        f'extern "C" const unsigned char {sym_base}_start[];\n'
        f'extern "C" const unsigned char {sym_base}_end[];\n'
        f'extern "C" void {export_name}(std::vector<char> &kernel_bin) {{\n'
        f"  const std::size_t size = static_cast<std::size_t>({sym_base}_end - {sym_base}_start);\n"
        "  kernel_bin.resize(size);\n"
        "  if (size != 0U) {\n"
        f"    std::memcpy(kernel_bin.data(), {sym_base}_start, size);\n"
        "  }\n"
        "}\n"
    )
    with open(get_kernel_cpp, "w", encoding="utf-8") as source_file:
        source_file.write(get_kernel_src)
    func_obj = compile_host_obj_file(
        args, temp_dir, get_kernel_cpp, extra_flags=["-O0", "-w"]
    )
    return [func_obj, data_obj]


def publish_kernel_bin(kernel_obj_path, bin_dest):
    """从 device .o 抽出 .aicore_binary 并发布到指定路径。

    rtLaunch 新交付件（外置 bin 文件）：不再链接 device .o（去掉 AutofuseLaunch），
    也不再生成/编译 GetKernelBin 宿主源码；改为抽出二进制直接落盘，供 wrapper 经
    aclrtBinaryLoadFromFile 加载。
    """
    bin_dir = os.path.dirname(os.path.realpath(bin_dest))
    os.makedirs(bin_dir, exist_ok=True)
    extract_aicore_binary(kernel_obj_path, bin_dest)
    return bin_dest


@inductor_compile_duration("LinkKernelSo")
def link_kernel_so(
    args: argparse.Namespace,
    tiling_obj_paths,
    temp_dir,
    kernel_obj_path,
    aiv_kernel_obj_path=None,
):
    if not kernel_obj_path:
        raise ValueError("kernel_obj_path is required for linking")

    tiling_obj_paths = normalize_to_list(tiling_obj_paths)

    # 三条链路，靠接口名区分（prepare_compile_context 传入 bin_file_mode / bin_mode）：
    # - *_v2（bin_file_mode）：外置 bin 文件新交付件。jit 把 .aicore_binary 发布为
    #   output_file 同目录的固定名兄弟文件，host tiling objs 仍链成 kernel.so；
    #   TopN 静态 kernel 无 host tiling，output_file 即为 bin 路径、不产 .so。
    # - *_bin（bin_mode）：GetKernelBin-so 旧交付件（后续删除）。
    # - *（无）：直接链 device .o，保留 AutofuseLaunch（CV 融合等）。
    if getattr(args, "bin_file_mode", False):
        if tiling_obj_paths:
            bin_dest = os.path.join(
                os.path.dirname(os.path.realpath(args.output_file)), KERNEL_BIN_NAME
            )
        else:
            bin_dest = args.output_file
        publish_kernel_bin(kernel_obj_path, bin_dest)
        if not tiling_obj_paths:
            return None
        obj_files = list(tiling_obj_paths)
    elif getattr(args, "bin_mode", False):
        # rtLaunch 链路：把 device .o 换成导出 GetKernelBin 的 host .o。
        # generate_get_kernel_obj 返回 [函数obj, 数据obj]。
        if aiv_kernel_obj_path:
            # CV rtLaunch 双 bin：主（MIX 入口）与 AIV 编译单元各自抽 bin，以
            # GetKernelBinAic/GetKernelBinAiv 双导出编入同一 kernel.so。
            obj_files = [
                *generate_get_kernel_obj(
                    args, temp_dir, kernel_obj_path, "GetKernelBinAic"
                ),
                *generate_get_kernel_obj(
                    args, temp_dir, aiv_kernel_obj_path, "GetKernelBinAiv"
                ),
            ]
        else:
            # 单 bin：VV 场景导出 GetKernelBin（VV 契约）；CV 静态收敛场景（bake 后
            # mix != 2，AIV 单元跳过）导出 GetKernelBinAic——torchair CV wrapper 按此名
            # dlsym，其 init 对 AIV 符号缺失容错（mix!=2 恒走 aic handle）。
            single_bin_export = (
                "GetKernelBinAic" if is_cv_fusion_compile(args) else "GetKernelBin"
            )
            obj_files = generate_get_kernel_obj(
                args, temp_dir, kernel_obj_path, single_bin_export
            )
        if tiling_obj_paths:
            obj_files = tiling_obj_paths + obj_files
    else:
        obj_files = [kernel_obj_path]
        if tiling_obj_paths:
            obj_files = tiling_obj_paths + obj_files

    target_file = os.path.join(temp_dir, os.path.basename(args.output_file))
    obj_files = append_shared_cv_wrapper_so(args, obj_files)
    link_libraries = (
        CV_HOST_LINK_LIBRARIES
        if tiling_obj_paths and is_cv_fusion_compile(args)
        else (HOST_LINK_LIBRARIES if tiling_obj_paths else None)
    )
    return link_shared(
        target_file,
        obj_files,
        link_libraries=link_libraries,
        extra_link_options=get_shared_cv_wrapper_rpath_options(args),
    )


def clean_before_modify(temp_dir):
    src_directory = os.getcwd()
    keep_dirs = {"host", "device", CV_WRAPPER_CACHE_DIR_NAME}
    deleted_files = 0
    deleted_dirs = 0
    for entry in os.listdir(temp_dir):
        entry_path = os.path.join(temp_dir, entry)
        if os.path.isfile(entry_path):
            os.remove(entry_path)
            deleted_files += 1
        elif entry not in keep_dirs:
            shutil.rmtree(entry_path)
            deleted_dirs += 1
    if deleted_files > 0 or deleted_dirs > 0:
        logger.info(
            "clean %s: deleted %d files, %d dirs", temp_dir, deleted_files, deleted_dirs
        )
    os.chdir(src_directory)


def remove_tiling_data_from_launch(lines, start_index, launch_pattern):
    launch_lines = []
    index = start_index
    while index < len(lines):
        launch_lines.append(lines[index])
        if ");" in lines[index]:
            break
        index += 1

    launch_code = "".join(launch_lines)
    launch_code, replace_count = launch_pattern.subn("", launch_code, count=1)
    return launch_code.splitlines(keepends=True), index + 1, replace_count > 0


def remove_tiling_data_from_kernel_definition(
    lines, start_index, kernel_param_pattern, tiling_repr
):
    definition_lines = []
    index = start_index
    while index < len(lines):
        definition_lines.append(lines[index])
        if "{" in lines[index]:
            break
        index += 1

    definition_code = "".join(definition_lines)
    definition_code, replace_count = kernel_param_pattern.subn(
        "", definition_code, count=1
    )
    if replace_count == 0:
        return definition_lines, index + 1, False

    definition_lines = definition_code.splitlines(keepends=True)
    if tiling_repr is None:
        definition_lines.append("  const AutofuseTilingData t;\n")
    else:
        definition_lines.append(f"  constexpr AutofuseTilingData t = {tiling_repr};\n")
    return definition_lines, index + 1, True


def should_select_inductor_const_tiling_branch(
    args: argparse.Namespace, tiling_repr=None
):
    if tiling_repr is not None:
        return True
    return getattr(args, "stage", None) != "device" and is_cv_fusion_compile(args)


def prepare_static_shape_kernel(
    args: argparse.Namespace, temp_dir, tiling_repr=None, kernel_file=None
):
    """读取单个 device 源并展开 const tiling 分支（kernel_file 缺省为主编译单元）。"""
    if kernel_file is None:
        base_device_files = os.path.basename(args.device_files)
        kernel_file = os.path.join(temp_dir, "device", base_device_files)
    with open(kernel_file, "r") as f:
        lines = f.readlines()
    has_inductor_const_tiling = any(
        "INDUCTOR_CONST_TILING_DATA" in line for line in lines
    )
    if has_inductor_const_tiling:
        lines = expand_inductor_const_tiling_data(args, lines, tiling_repr)
    return kernel_file, lines


def write_kernel_lines(kernel_file, lines):
    with open(kernel_file, "w") as f:
        f.writelines(lines)


def rewrite_one_static_shape_kernel(args, temp_dir, tiling_repr, kernel_file):
    kernel_file, lines = prepare_static_shape_kernel(
        args, temp_dir, tiling_repr, kernel_file
    )
    patterns = build_static_shape_patterns()
    definition_result, rewritten_kernels = rewrite_static_shape_kernel_definitions(
        lines, patterns[0], patterns[1], tiling_repr
    )
    result = rewrite_static_shape_kernel_launches(
        definition_result, rewritten_kernels, patterns[2], patterns[3]
    )
    write_kernel_lines(kernel_file, result)


def build_static_shape_patterns():
    return (
        re.compile(
            r'^\s*(extern\s+"C"\s+)?__global__\s+__aicore__\s+void\s+(\w+)\s*\('
        ),
        re.compile(r",\s*AutofuseTilingData\s+t(?=\s*\)\s*\{)", re.DOTALL),
        re.compile(r"\b(\w+)\s*(?:<[^<>]*>)?\s*<<<"),
        re.compile(r",\s*\*\s*tiling_data(?=\s*\);)", re.DOTALL),
    )


def rewrite_static_shape_kernel_definitions(
    lines, kernel_start_pattern, kernel_param_pattern, tiling_repr=None
):
    result = []
    rewritten_kernels = set()
    line_index = 0
    while line_index < len(lines):
        line = lines[line_index]
        kernel_match = kernel_start_pattern.match(line)
        if kernel_match:
            definition_lines, line_index, is_rewritten = (
                remove_tiling_data_from_kernel_definition(
                    lines, line_index, kernel_param_pattern, tiling_repr
                )
            )
            result.extend(definition_lines)
            if is_rewritten:
                rewritten_kernels.add(kernel_match.group(2))
            continue

        result.append(line)
        line_index += 1
    return result, rewritten_kernels


def rewrite_static_shape_kernel_launches(
    lines, rewritten_kernels, launch_start_pattern, launch_pattern
):
    result = []
    line_index = 0
    while line_index < len(lines):
        line = lines[line_index]
        launch_match = launch_start_pattern.search(line)
        if launch_match and launch_match.group(1) in rewritten_kernels:
            launch_lines, line_index, is_rewritten = remove_tiling_data_from_launch(
                lines, line_index, launch_pattern
            )
            if not is_rewritten:
                raise CompileError(
                    f"Failed to remove tiling data from launch of {launch_match.group(1)}"
                )
            result.extend(launch_lines)
            continue
        result.append(line)
        line_index += 1
    return result


def static_shape_kernel_proc(args: argparse.Namespace, temp_dir, tiling_repr=None):
    with InductorCompileDuration(args, "RewriteDeviceKernelForStaticTiling"):
        clean_before_modify(temp_dir)
        # rtLaunch 双编译单元：主源与 AIV 源执行同一套静态改写（const 分支展开、
        # kernel 定义/launch 的 tiling 形参裁剪），两份源共享同一 tiling 头。
        device_sources = [None]
        aiv_source = find_aiv_device_source(args, temp_dir)
        if aiv_source is not None:
            device_sources.append(aiv_source)
        if tiling_repr is None and getattr(args, "stage", None) == "device":
            for kernel_file in device_sources:
                kernel_file, lines = prepare_static_shape_kernel(
                    args, temp_dir, tiling_repr, kernel_file
                )
                write_kernel_lines(kernel_file, lines)
            return
        for kernel_file in device_sources:
            rewrite_one_static_shape_kernel(args, temp_dir, tiling_repr, kernel_file)


def expand_inductor_const_tiling_data(
    args: argparse.Namespace, lines, tiling_repr=None
):
    result = []
    index = 0
    pending_const_tiling = False
    select_const_branch = should_select_inductor_const_tiling_branch(args, tiling_repr)
    while index < len(lines):
        line = lines[index]
        if is_inductor_dynamic_tiling_param(lines, index):
            if tiling_repr is None and result:
                result[-1] = result[-1].rstrip("\n") + ", AutofuseTilingData t"
            elif tiling_repr is not None:
                pending_const_tiling = True
            index += 3
            continue
        if is_inductor_const_tiling_branch(lines, index):
            result.append(lines[index + 1] if select_const_branch else lines[index + 3])
            index += 5
            continue
        result.append(line)
        if pending_const_tiling and line.strip() == ") {":
            result.append(f"  constexpr AutofuseTilingData t = {tiling_repr};\n")
            pending_const_tiling = False
        index += 1
    return result


def is_inductor_dynamic_tiling_param(lines, index):
    if index + 2 >= len(lines):
        return False
    return (
        lines[index].strip() == "#ifndef INDUCTOR_CONST_TILING_DATA"
        and lines[index + 1].strip() == ", AutofuseTilingData t"
        and lines[index + 2].strip() == "#endif"
    )


def is_inductor_const_tiling_branch(lines, index):
    if index + 4 >= len(lines):
        return False
    return (
        lines[index].strip() == "#ifdef INDUCTOR_CONST_TILING_DATA"
        and lines[index + 2].strip() == "#else"
        and lines[index + 4].strip() == "#endif"
    )


def has_inductor_const_tiling_data(args: argparse.Namespace, temp_dir):
    base_device_files = os.path.basename(args.device_files)
    kernel_file = os.path.join(temp_dir, "device", base_device_files)
    with open(kernel_file, "r") as f:
        return "INDUCTOR_CONST_TILING_DATA" in f.read()


CONST_TILING_PLATFORM_LOCK = Lock()
# Fork only after Host initialization completes; both processes resume unlocked.
os.register_at_fork(
    before=CONST_TILING_PLATFORM_LOCK.acquire,
    after_in_parent=CONST_TILING_PLATFORM_LOCK.release,
    after_in_child=CONST_TILING_PLATFORM_LOCK.release,
)


@lru_cache(maxsize=1)
def load_const_tiling_op_lib():
    from asc_op_compile_base.asc_op_compiler.get_op_tiling import load_lib

    return load_lib()


@lru_cache(maxsize=1)
def get_const_tiling_soc_specs(soc_version):
    # Cache hardware capacities only; per-kernel core limits are applied below.
    set_current_compile_soc_info(soc_version)
    return tuple(
        int(get_soc_spec(key))
        for key in ("cube_core_cnt", "vector_core_cnt", "ub_size")
    )


def init_const_tiling_platform(args):
    # Constant tiling only needs Host platform metadata and the operator registry.
    # Selecting or synchronizing a device creates an unnecessary worker context.
    # The platform SDK and operator registry share process-wide initialization state.
    with CONST_TILING_PLATFORM_LOCK:
        soc_specs = get_const_tiling_soc_specs(args.soc_version)
        if is_cv_fusion_compile(args):
            from autofuse.pyautofuse import ascir

            ascir.utils.init_runtime_platform(args.soc_version)
            load_const_tiling_op_lib()
    return soc_specs


def rewrite_device_kernel_with_const_tiling(args: argparse.Namespace, temp_dir, lib):
    """改写 device 源为 const 分支，生成并写入 const tiling 头文件。"""
    logger.info("static shape detected, compile kernel with const tiling data")
    static_shape_kernel_proc(args, temp_dir)
    with InductorCompileDuration(args, "InitConstTilingPlatform"):
        soc_aic_num, soc_aiv_num, ub_size = init_const_tiling_platform(args)
    with InductorCompileDuration(args, "GenerateConstTilingData"):
        config_file = ctypes.c_char_p(args.config_file.encode("utf-8"))
        aic_num = int(getattr(args, "aic_num", 0))
        aiv_num = int(getattr(args, "aiv_num", 0))
        if aic_num < 0 or aiv_num < 0:
            raise CompileError("CV constant tiling core limits must be nonnegative")
        # SoC metadata is initialized above; explicit resource limits take precedence.
        if aic_num == 0:
            aic_num = soc_aic_num
        if aiv_num == 0:
            aiv_num = soc_aiv_num
        if hasattr(lib, "GenConstTilingDataWithCoreLimits"):
            const_generator = lib.GenConstTilingDataWithCoreLimits
            const_generator.argtypes = [
                ctypes.c_char_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
            ]
            const_generator.restype = ctypes.c_char_p
            result = const_generator(config_file, aic_num, aiv_num, ub_size)
        else:
            if int(getattr(args, "aic_num", 0)) or int(getattr(args, "aiv_num", 0)):
                raise CompileError(
                    "The CV constant tiling library does not support core limits"
                )
            lib.GenConstTilingData.argtypes = [
                ctypes.c_char_p,
                ctypes.c_int,
                ctypes.c_int,
            ]
            lib.GenConstTilingData.restype = ctypes.c_char_p
            result = lib.GenConstTilingData(
                config_file, ctypes.c_int(aiv_num), ctypes.c_int(ub_size)
            )
    if not result:
        raise CompileError("GenConstTilingData returned empty const tiling data")
    const_tiling_data = result.decode("utf-8")
    tiling_data = os.path.join(temp_dir, "device", "autofuse_tiling_data.h")
    tiling_data_bak = os.path.join(temp_dir, "device", "autofuse_tiling_data_bak.h")
    # 备份改写前的（动态）tiling 头，便于定位/恢复；按次覆盖，避免复用 temp_dir 时残留上一张图内容。
    shutil.copy(tiling_data, tiling_data_bak)
    with open(tiling_data, "w") as file:
        file.write(const_tiling_data)


@inductor_compile_duration("PrepareStaticShapeRecompile")
def try_static_shape_compile(args: argparse.Namespace, temp_dir, so_path):
    if args.force_unknown:
        return False
    lib = ctypes.CDLL(so_path)
    lib.AutofuseIsStaticShape.argtypes = []
    lib.AutofuseIsStaticShape.restype = ctypes.c_bool
    if not bool(lib.AutofuseIsStaticShape()):
        return False
    rewrite_device_kernel_with_const_tiling(args, temp_dir, lib)
    return True


@inductor_compile_duration("PrepareStaticShapeRecompile")
def bake_const_tiling_before_device_compile(
    args: argparse.Namespace, tiling_obj_paths, temp_dir
):
    """单遍静态编译：静态 shape 的 CV 融合在首次 device 编译前烧录 const tiling。

    AutofuseIsStaticShape/GenConstTilingData 由 tiling 源生成，将 tiling 目标
    文件链接为 host 库后即可调用，无需先完成动态分支的 device 编译。命中时
    device 只按 const 分支编译一次，跳过链接后的动态→静态二次编译。
    """
    if getattr(args, "stage", None) not in ("all", "device_obj") or getattr(
        args, "force_unknown", False
    ):
        return False
    if not tiling_obj_paths or not is_cv_fusion_compile(args):
        logger.info(
            "[bake] skip: n_tiling_objs=%s is_cv=%s",
            len(tiling_obj_paths or []),
            is_cv_fusion_compile(args),
        )
        return False
    tiling_so_file = link_tiling_so(args, tiling_obj_paths, temp_dir)
    lib = ctypes.CDLL(tiling_so_file)
    lib.AutofuseIsStaticShape.argtypes = []
    lib.AutofuseIsStaticShape.restype = ctypes.c_bool
    if not bool(lib.AutofuseIsStaticShape()):
        logger.info("[bake] AutofuseIsStaticShape=false, keep dynamic device compile")
        return False
    rewrite_device_kernel_with_const_tiling(args, temp_dir, lib)
    logger.info("[bake] single-pass static bake done")
    return True


@inductor_compile_duration("LinkTilingSo")
def link_tiling_so(args, tiling_obj_paths, temp_dir):
    """Link an existing set of tiling objects into the tiling shared library."""
    if not tiling_obj_paths:
        raise ValueError("tiling object files are required for linking")

    tiling_obj_paths = append_shared_cv_wrapper_so(
        args, normalize_to_list(tiling_obj_paths)
    )
    so_file = os.path.join(temp_dir, os.path.basename(args.output_file))
    link_libraries = (
        CV_HOST_LINK_LIBRARIES if is_cv_fusion_compile(args) else HOST_LINK_LIBRARIES
    )
    if getattr(args, "pgo_runner_file", None) is not None:
        link_libraries = link_libraries + ["ascendcl", "runtime"]
    return link_shared(
        so_file,
        tiling_obj_paths,
        link_libraries=link_libraries,
        extra_link_options=get_shared_cv_wrapper_rpath_options(args),
    )


@inductor_compile_duration("BuildKernelTarget")
def build_kernel_target(args, tiling_obj_paths, temp_dir):
    """Compile device objects and build the final kernel shared library."""
    if args.stage == "device" and (
        args.tiling_repr is not None or has_inductor_const_tiling_data(args, temp_dir)
    ):
        if args.tiling_repr is not None:
            logger.info("process static shape kernel with tiling_repr")
        static_shape_kernel_proc(args, temp_dir, args.tiling_repr)

    const_tiling_baked = bake_const_tiling_before_device_compile(
        args, tiling_obj_paths, temp_dir
    )
    # 主/AIV 双单元编译；AIV 由"源存在"驱动，产物复用使静态重编等场景无重复编译。
    kernel_obj_path, aiv_kernel_obj_path = compile_dual_device_objs(args, temp_dir)
    so_file = link_kernel_so(
        args, tiling_obj_paths, temp_dir, kernel_obj_path, aiv_kernel_obj_path
    )
    if (
        const_tiling_baked
        or args.stage == "device"
        or not try_static_shape_compile(args, temp_dir, so_file)
    ):
        return so_file

    # 静态 shape 重编译后，重新生成 device.o 并链接最终产物。
    # 主/AIV 双单元编译；AIV 由"源存在"驱动，产物复用使静态重编等场景无重复编译。
    kernel_obj_path, aiv_kernel_obj_path = compile_dual_device_objs(args, temp_dir)
    return link_kernel_so(
        args, tiling_obj_paths, temp_dir, kernel_obj_path, aiv_kernel_obj_path
    )


def is_device_const_tiling_baked(temp_dir):
    """device tiling 头是否已被烧成 const（含 INDUCTOR_CONST_TILING_DATA 定义）。

    动态头不会定义该宏，只有 bake 覆写后的 const 头才会 —— 用它作为"已单遍编译"
    的自判据，避免 link 阶段强依赖上层透传 --const_tiling_baked。
    """
    tiling_data = os.path.join(temp_dir, "device", "autofuse_tiling_data.h")
    if not os.path.exists(tiling_data):
        return False
    with open(tiling_data, "r") as file:
        return "#define INDUCTOR_CONST_TILING_DATA" in file.read()


@inductor_compile_duration("BuildKernelTargetFromObjects")
def build_kernel_target_from_objects(args, tiling_obj_paths, kernel_obj_path, temp_dir):
    """Build the final kernel from precompiled host and device objects."""
    if not tiling_obj_paths:
        raise ValueError("host object files are required")
    if not kernel_obj_path:
        raise ValueError("device object path is required")

    aiv_kernel_obj_path = getattr(args, "kernel_obj_path_aiv", None) or None
    if not aiv_kernel_obj_path and getattr(args, "bin_mode", False):
        # torchair 并行链路未透传 --kernel_obj_path_aiv 时，按命名规则现场编译
        # AIV 编译单元（前端适配前的兜底，源文件与主 device 源同目录）。
        aiv_kernel_obj_path = compile_aiv_device_obj(args, temp_dir)
    so_file = link_kernel_so(
        args, tiling_obj_paths, temp_dir, kernel_obj_path, aiv_kernel_obj_path
    )
    const_tiling_baked = getattr(args, "const_tiling_baked", False)
    if not const_tiling_baked and is_device_const_tiling_baked(temp_dir):
        # 上层未透传 --const_tiling_baked，但 device tiling 头已是 const：
        # 说明 device 已按 const 分支编过，跳过一次冗余重编，避免静默性能回退。
        _log_warning(
            "[bake] const_tiling_baked not passed but device tiling header is already "
            "const; skip static recompile to avoid a redundant device compile"
        )
        const_tiling_baked = True
    if const_tiling_baked:
        # device 已在 device_obj 阶段按 const 分支编译，链接阶段无需二次编译。
        return so_file
    if not try_static_shape_compile(args, temp_dir, so_file):
        return so_file

    # 静态 shape 重编译会修改 device 源码，需生成新的 device.o。
    # 主/AIV 双单元编译；AIV 由"源存在"驱动，产物复用使静态重编等场景无重复编译。
    kernel_obj_path, aiv_kernel_obj_path = compile_dual_device_objs(args, temp_dir)
    return link_kernel_so(
        args, tiling_obj_paths, temp_dir, kernel_obj_path, aiv_kernel_obj_path
    )


def remove_group_other_write(path):
    # torch_npu rejects generated shared libraries with group/other write permission.
    mode = os.stat(path).st_mode
    os.chmod(path, mode & ~stat.S_IWGRP & ~stat.S_IWOTH)


@inductor_compile_duration("CopyOutput", args_index=1)
def copy_so_to_output(so_file, args, src_directory):
    dst_file = os.path.realpath(args.output_file)
    dst_dir_path = os.path.dirname(dst_file)
    if not os.path.exists(dst_dir_path):
        os.makedirs(dst_dir_path)

    shutil.copy(so_file, dst_file)
    remove_group_other_write(dst_file)
    shared_cv_wrapper_so = getattr(args, "shared_cv_wrapper_so", None)
    if shared_cv_wrapper_so:
        wrapper_dst_dir = os.path.join(dst_dir_path, CV_WRAPPER_CACHE_DIR_NAME)
        os.makedirs(wrapper_dst_dir, exist_ok=True)
        wrapper_dst_file = os.path.join(
            wrapper_dst_dir, os.path.basename(shared_cv_wrapper_so)
        )
        if os.path.realpath(shared_cv_wrapper_so) != os.path.realpath(wrapper_dst_file):
            shutil.copy(shared_cv_wrapper_so, wrapper_dst_file)
            remove_group_other_write(wrapper_dst_file)
    logger.info("copy file %s to %s", so_file, dst_file)
    os.chdir(src_directory)


def should_build_pgo_sidecars(args):
    return (
        getattr(args, "pgo_runner_file", None) is not None
        and getattr(args, "pgo_device_file", None) is not None
    )


def prepare_pgo_generation(args):
    """Resolve the PGO generation before the host sources are compiled.

    build_host_base_options embeds AUTOFUSE_PGO_GENERATION into the tiling host
    compile command, so the generation must exist by the time compile_host_objs
    runs. The value is created once and reused by build_pgo_bundle so that the
    published manifest matches the generation compiled into the tiling .so.
    """
    if (
        should_build_pgo_sidecars(args)
        and getattr(args, "pgo_generation", None) is None
    ):
        args.pgo_generation = uuid.uuid4().hex


def build_host_output(args, pch_path=None):
    prepare_pgo_generation(args)
    if pch_path is not None:
        tiling_obj_paths = compile_host_objs(args, args.temp_dir, pch_path)
    else:
        tiling_obj_paths = compile_host_objs(args, args.temp_dir)
    so_file = link_tiling_so(args, tiling_obj_paths, args.temp_dir)
    return build_pgo_bundle(args, so_file)


def build_pgo_bundle(args, so_file):
    if not should_build_pgo_sidecars(args):
        return so_file
    prepare_pgo_generation(args)
    args.pgo_cache_root = get_pgo_cache_root(args.output_file)
    try:
        runner_file, kernel_file = build_pgo_sidecars(args, args.temp_dir)
        publish_pgo_bundle(
            PgoBundle(
                so_file,
                runner_file,
                kernel_file,
                args.output_file,
                args.pgo_generation,
                getattr(args, "pgo_ld_preload", ""),
                args.pgo_cache_root,
            )
        )
        return None
    except CompileError as ex:
        _log_warning("[PGO] Inductor PGO sidecar build failed, skip PGO: %s", ex)
        return so_file


def parse_object_paths(value):
    if not value:
        return []
    return [path for path in value.split(";") if path]


def validate_artifact_paths(paths, kind):
    if not paths:
        raise CompileError(f"{kind} artifact paths are empty")
    missing = [
        path for path in paths if not isinstance(path, str) or not os.path.isfile(path)
    ]
    if missing:
        raise CompileError(f"{kind} artifact files are missing: {missing}")


def main(args):
    logger.info("compile args: %s", args)
    src_directory = os.getcwd()
    os.chdir(args.temp_dir)
    logger.info("change work dir: %s", os.getcwd())
    # 原子编译 stage 返回结构化 artifact，避免进程间共享 Python 状态。
    try:
        if args.stage == "host":
            with host_compile_batch(args) as pch_path:
                so_file = build_host_output(args, pch_path)
        elif args.stage == "host_obj":
            with host_compile_batch(args) as pch_path:
                tiling_obj_paths = compile_host_objs(args, args.temp_dir, pch_path)
            return {
                "version": 1,
                "stage": "host_obj",
                "tiling_obj_paths": tiling_obj_paths,
                "tiling_source_paths": normalize_to_list(args.host_files),
                "shared_cv_wrapper_so": getattr(args, "shared_cv_wrapper_so", None),
            }
        elif args.stage == "device_obj":
            tiling_obj_paths = parse_object_paths(
                getattr(args, "tiling_obj_paths", "") or ""
            )
            baked = bake_const_tiling_before_device_compile(
                args, tiling_obj_paths, args.temp_dir
            )
            # 主/AIV 双单元编译；AIV 由"源存在"驱动（torchair device_obj 阶段不传
            # bin_mode 也能编好，link 兜底进来时零成本复用）。前端按单元拆分进程时
            # 只编译指定单元。
            kernel_obj_path, kernel_obj_path_aiv = compile_device_obj_unit(
                args, args.temp_dir
            )
            return {
                "version": 1,
                "stage": "device_obj",
                "kernel_obj_path": kernel_obj_path,
                "kernel_obj_path_aiv": kernel_obj_path_aiv,
                "kernel_source_path": args.device_files,
                "baked": baked,
            }
        elif args.stage == "link":
            tiling_obj_paths = parse_object_paths(args.tiling_obj_paths)
            kernel_obj_path = args.kernel_obj_path
            validate_artifact_paths(tiling_obj_paths, "host object")
            validate_artifact_paths(
                [kernel_obj_path, args.kernel_source_path], "device artifact"
            )
            args.host_files = parse_object_paths(args.tiling_source_paths)
            args.device_files = args.kernel_source_path
            args.shared_cv_wrapper_so = args.shared_cv_wrapper_so or None
            so_file = build_kernel_target_from_objects(
                args, tiling_obj_paths, kernel_obj_path, args.temp_dir
            )
        elif args.stage == "device":
            so_file = build_kernel_target(args, None, args.temp_dir)
        else:  # all
            prepare_pgo_generation(args)
            with host_compile_batch(args) as pch_path:
                if pch_path is None:
                    tiling_obj_paths = compile_host_objs(args, args.temp_dir)
                else:
                    tiling_obj_paths = compile_host_objs(args, args.temp_dir, pch_path)
            so_file = build_kernel_target(args, tiling_obj_paths, args.temp_dir)
            so_file = build_pgo_bundle(args, so_file)
        if so_file is not None:
            copy_so_to_output(so_file, args, src_directory)
    finally:
        os.chdir(src_directory)


def main_with_except(argv: List[str]):
    """Main process with except exceptions."""
    try:
        logger.info("Enter main func")
        return main(argv)
    except argparse.ArgumentError as ex:
        logger.error("error: check arguments error, %s", ex)
        return False


if __name__ == "__main__":
    if not main_with_except(sys.argv[1:]):
        sys.exit(1)
