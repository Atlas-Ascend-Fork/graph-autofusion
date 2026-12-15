# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Compile the Common adapter against old/new native interfaces and observe MMAD arguments."""

import re
import shutil
import subprocess
from itertools import product
from pathlib import Path

import pytest


@pytest.fixture(
    scope="module",
    params=list(product((False, True), ("common", "static", "dynamic"))),
)
def adapter(request, tmp_path_factory):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ is required")
    work = tmp_path_factory.mktemp("tensor_common_batch_stride")
    header = (
        Path(__file__).resolve().parents[4] / "autofuse/v35/ascendc/api_cube/matmul"
    )
    resident, entry = request.param
    call = """MatmulV3Advanced::BatchMatMulTensorCommonKernel<
        float, float, float, float, int, int, int, 0, FullLoad, 0>(
        nullptr, nullptr, nullptr, nullptr, nullptr, t, 0);"""
    if entry != "common":
        name = "batch_matmul_dynamic.h" if entry == "dynamic" else "batch_matmul.h"
        calls = re.findall(
            r"MatmulV3Advanced::(?:BatchMatMulTensorCommonKernel|MatMulTensorCommonKernel)<.*?;",
            (header.parent / name).read_text(),
            re.DOTALL,
        )
        call = calls[-1]
    source = work / "adapter.cpp"
    source.write_text(
        r"""
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <tuple>
#include <type_traits>
#define __aicore__
using GM_ADDR = void *;
constexpr int MAT_MUL_BASIC = 0, MAT_MUL_SLICE = 1, MAT_MUL_BASIC_SPLIT_K = 2;
constexpr int MAT_MUL_STREAM_K = 3, MAT_MUL_SK_SPLIT_K = 4;
constexpr int MAT_MUL_NO_FULL_LOAD = 0, MAT_MUL_A_FULL_LOAD = 1, MAT_MUL_B_FULL_LOAD = 2;
constexpr int MAT_MUL_ON_THE_FLY = 0;
struct MatMulV3BasicTilingData {
    uint32_t m = 11, n = 13, k = 17;
    uint32_t mL1 = 11, nL1 = 13, kL1 = 17, baseM = 11, baseN = 13, baseK = 17;
    uint32_t l1BufferNum = 2, l0cDB = 2, rowStride = 17;
    uint32_t mTailCnt = 1, nTailCnt = 1, mBaseTailSplitCnt = 1, nBaseTailSplitCnt = 1;
    uint32_t mTailMain = 1, nTailMain = 1, sliceM = 0, srcNdStride = 1, usedCoreNum = 4, innerBatch = 1;
    uint32_t l2CacheDisable = 0, splitSingleCoreKBase = 0;
    uint8_t mmadParam = 0;
};
struct BatchTiling {
    MatMulV3BasicTilingData matMulTilingData;
    uint64_t batchDimAll = 9;
#if RESIDENT
    uint64_t residentBatchStride = 0;
#endif
};
namespace AscendC {
namespace Std = std;
inline uint32_t blocks = 0;
inline uint32_t GetBlockNum() { return blocks; }
}
namespace asc { namespace te {
template <class... T> using shape = std::tuple<T...>;
}}
uint64_t observed_stride = 0;
int64_t observed_batch = 0;
int observed_path = 0;
namespace Blaze { namespace Gemm {
enum class MatMulL0C2Out { ON_THE_FLY };
template <class T> struct IsWeightNz : std::false_type {};
template <auto...> struct KernelMmadMultiBlockBasic {};
template <auto...> struct KernelMmadMultiBlockAFullLoad {};
template <auto...> struct KernelMmadMultiBlockBFullLoad {};
template <int, uint64_t, template <auto...> class, uint64_t> struct MatmulMultiBlockBasic {};
template <int, bool, template <auto...> class, uint64_t> struct MatmulMultiBlockBasicSplitK {};
template <int, uint64_t, template <auto...> class> struct MatmulMultiBlockAFullLoad {};
template <int, uint64_t, template <auto...> class> struct MatmulMultiBlockBFullLoad {};
namespace Block {
template <class, int, bool, bool> struct TensorCommonBlockScheduler {
    struct Params { uint32_t value[18]; };
};
template <class, class...> struct BlockMmad {
    struct Params {
        GM_ADDR aGmAddr, bGmAddr, cGmAddr, biasGmAddr;
        uint32_t mL1, nL1, kL1, mL0, nL0, kL0, l1Stages, l0cStages, rowStride, k, oriK, splitSingleCoreKBase;
#if RESIDENT
        uint64_t residentBatchStride = 0;
#endif
    };
};
}

namespace Kernel {
template <class Shape, class Mmad, class, class Scheduler> struct GemmUniversal {
    struct Params { Shape problemShape; typename Mmad::Params mmadParams; typename Scheduler::Params schParams; };
    void operator()(const Params &p) {
        observed_path = 1;
        observed_batch = std::get<3>(p.problemShape);
#if RESIDENT
        observed_stride = p.mmadParams.residentBatchStride;
#endif
    }
};
}
}}
namespace Blaze { namespace Epilogue { namespace Block { struct BlockEpilogueEmpty {}; }}}
namespace MatmulV3Advanced {
#if RESIDENT
#define STRIDE_ARG , uint64_t stride = 0
#define RECORD_STRIDE observed_stride = stride
#else
#define STRIDE_ARG
#define RECORD_STRIDE
#endif
template <class, class, class, class, class, class, class, auto...>
void MatMulAL1FullLoadKernel(GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR,
                           const MatMulV3BasicTilingData &, int64_t batch STRIDE_ARG) {
    observed_path = 2; observed_batch = batch; RECORD_STRIDE;
}
template <class, class, class, class, class, class, class, auto...>
void MatMulBL1FullLoadKernel(GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR,
                           const MatMulV3BasicTilingData &, int64_t batch STRIDE_ARG) {
    observed_path = 3; observed_batch = batch; RECORD_STRIDE;
}
template <class, class, class, class, class, class, class, auto...>
void MatMulBasicKernel(GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR,
                      const MatMulV3BasicTilingData &, int64_t batch) {
    observed_path = 4; observed_batch = batch;
}
template <class, class, class, class, class, class, class... Args>
void MatMulBasicSplitKKernel(Args...) {}
template <class, class, class, class, class, class, Blaze::Gemm::MatMulL0C2Out, class... Args>
void MatMulStreamKKernel(Args...) {}
template <class, class, class, class, class, class, Blaze::Gemm::MatMulL0C2Out, class... Args>
void MatMulStreamKSplitKKernel(Args...) {}
template <class, class, class, class, class, class, class, auto... Modes, class... Args>
void MatMulFixpipeOptiTensorKernel(Args...) {}
}
#include "mat_mul_tensor_common.h"
template <int FullLoad> void Run(int kind, uint64_t stride) {
    BatchTiling t;
#if RESIDENT
    t.residentBatchStride = stride;
#endif
    if (kind == 0) {
        using DTYPE_X1 = float; using DTYPE_X2 = float; using DTYPE_Y = float; using DTYPE_BIAS = float;
        using layoutA = int; using layoutB = int; using layoutC = int;
        constexpr int BMODEL = 0, BATCH_FULL_LOAD = FullLoad, BATCH_L0C2OUT_MODEL = 0;
        constexpr uint64_t tensor_relu = 0, OP_TYPE_RELU_VALUE = 0;
        GM_ADDR aGM = nullptr, bGM = nullptr, biasGM = nullptr, cGM = nullptr, workspaceGM = nullptr;
        auto &tilingData = t;
        BMM_ENTRY
    } else {
        MatmulV3Advanced::MatMulTensorCommonKernel<float, float, float, float, int, int, int,
                                                  0, FullLoad, 0>(nullptr, nullptr, nullptr, nullptr, nullptr,
                                                                  t.matMulTilingData);
    }
}
int main(int argc, char **argv) {
    AscendC::blocks = std::atoi(argv[1]);
    const int full = std::atoi(argv[2]), kind = std::atoi(argv[3]);
    const uint64_t stride = std::strtoull(argv[4], nullptr, 10);
    if (full == 1) { Run<1>(kind, stride); }
    else if (full == 2) { Run<2>(kind, stride); }
    else { Run<0>(kind, stride); }
    std::cout << observed_path << ' ' << observed_batch << ' ' << observed_stride << '\n';
}
""".replace("BMM_ENTRY", call)
    )
    binary = work / "adapter"
    compiled = subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-Werror",
            f"-DRESIDENT={int(resident)}",
            "-I",
            str(header),
            str(source),
            "-o",
            str(binary),
        ],
        capture_output=True,
        text=True,
    )
    assert compiled.returncode == 0, compiled.stderr
    return binary, resident


@pytest.mark.parametrize("launch", [4, 8])
@pytest.mark.parametrize("full_load", [0, 1, 2], ids=["basic", "al1", "bl1"])
@pytest.mark.parametrize("kind", [0, 1], ids=["bmm", "mm"])
@pytest.mark.parametrize("stride", [0, 187, 221, 4294967297])
def test_native_and_scheduled_kernel_receive_batch_stride(
    adapter, launch, full_load, kind, stride
):
    binary, resident = adapter
    output = subprocess.check_output(
        [str(binary), *map(str, [launch, full_load, kind, stride])], text=True
    )
    path, batch, actual_stride = map(int, output.split())
    assert path == (1 if launch > 4 else {0: 4, 1: 2, 2: 3}[full_load])
    assert batch == (9 if kind == 0 else 1)
    assert actual_stride == (stride if resident and kind == 0 and full_load else 0)
