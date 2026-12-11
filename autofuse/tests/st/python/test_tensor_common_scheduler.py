# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Compile the actual Common scheduler and check native full-load task coverage on CPU."""

import shutil
import subprocess
from itertools import product
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def scheduler(tmp_path_factory):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ is required")
    work = tmp_path_factory.mktemp("tensor_common_scheduler")
    stub = work / "blaze/gemm/block/block_scheduler_matmul_basic.h"
    stub.parent.mkdir(parents=True)
    stub.write_text(r"""
#pragma once
#include <algorithm>
#include <cstdint>
#include <tuple>
#define __aicore__
namespace AscendC {
namespace Std = std;
inline int64_t block_num = 0, block_idx = 0;
inline int64_t GetBlockNum() { return block_num; }
inline int64_t GetBlockIdx() { return block_idx * 2; }
inline int64_t GetTaskRation() { return 2; }
}
namespace asc { namespace te {
using std::get;
template <class... T> using shape = std::tuple<T...>;
template <class... T> using coord = std::tuple<T...>;
}}
namespace Blaze { namespace Gemm {
constexpr int MNK_M = 0, MNK_N = 1, MNK_K = 2, MNK_B = 3;
constexpr int L2_CACHE_DEFAULT = 0, WINDOW_LEN = 4;
template <class T> T CeilDiv(T x, T y) { return (x + y - 1) / y; }
template <class T> T CeilAlign(T x, T y) { return CeilDiv(x, y) * y; }
}}
""")
    header = (
        Path(__file__).resolve().parents[4] / "autofuse/v35/ascendc/api_cube/matmul"
    )
    source = work / "scheduler.cpp"
    source.write_text(r"""
#include <cstdlib>
#include <iostream>
#include "mat_mul_tensor_common_scheduler.h"
using Shape = std::tuple<int64_t, int64_t, int64_t, int64_t>;
template <int FullLoad> void Run(int mode, int64_t batch, uint32_t cores, uint32_t splits) {
    using Scheduler = Blaze::Gemm::Block::TensorCommonBlockScheduler<Shape, FullLoad, true, true>;
    typename Scheduler::Params params{};
    const int64_t m = splits > 1 && FullLoad == 2 ? 529 : 201;
    const int64_t n = splits > 1 && FullLoad == 1 ? 529 : 149;
    params.mL1 = FullLoad == 1 ? m : 64;
    params.nL1 = FullLoad == 2 ? n : 64;
    params.kL1 = 128;
    params.mTailCnt = FullLoad == 2 ? splits : 1;
    params.nTailCnt = FullLoad == 1 ? splits : 1;
    params.logicalCoreNum = cores;
    Shape shape{m, n, 1024, batch};
    for (int64_t core = 0; core < AscendC::GetBlockNum(); ++core) {
        AscendC::block_idx = core;
        // Both old native kernels and the new AL1/BL1 constructor calls must compile.
        Scheduler scheduler = mode < 0 ? Scheduler(shape, params) : Scheduler(shape, params, mode != 0);
        if (core >= scheduler.GetCoreNums()) { continue; }
        for (int64_t task = core; task < scheduler.GetBlockNums(); task += AscendC::GetBlockNum()) {
            const auto size = scheduler.template GetBlockShape<false, float>(task);
            if (std::get<0>(size) == 0 || std::get<1>(size) == 0) { continue; }
            const auto coord = scheduler.GetBlockCoord(task);
            std::cout << core << ' ' << std::get<3>(coord) << ' ' << std::get<0>(coord) << ' '
                      << std::get<1>(coord) << ' ' << std::get<0>(size) << ' ' << std::get<1>(size) << '\n';
        }
    }
}
int main(int argc, char **argv) {
    AscendC::block_num = std::atoll(argv[1]);
    const auto cores = static_cast<uint32_t>(std::atoi(argv[2]));
    const int mode = std::atoi(argv[3]);
    const int64_t batch = std::atoll(argv[4]);
    const uint32_t splits = argc > 6 ? std::atoi(argv[6]) : 1;
    if (std::atoi(argv[5]) == 1) { Run<1>(mode, batch, cores, splits); }
    else { Run<2>(mode, batch, cores, splits); }
}
""")
    binary = work / "scheduler"
    compiled = subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O2",
            "-I",
            str(work),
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
    return binary


@pytest.mark.parametrize("full_load", [1, 2], ids=["al1", "bl1"])
@pytest.mark.parametrize("launch,cores", [(4, 0), (4, 4), (8, 3), (8, 4)])
@pytest.mark.parametrize("batch", [1, 3, 5, 9])
@pytest.mark.parametrize("resident", [-1, 0, 1], ids=["legacy", "disabled", "resident"])
def test_full_load_covers_every_batch_tile_once(
    scheduler, full_load, launch, cores, batch, resident
):
    output = subprocess.check_output(
        [str(scheduler), *map(str, [launch, cores, resident, batch, full_load])],
        text=True,
    )
    rows = [tuple(map(int, line.split())) for line in output.splitlines()]
    tile_m, tile_n = (201, 64) if full_load == 1 else (64, 149)
    expected = set(product(range(batch), range(0, 201, tile_m), range(0, 149, tile_n)))
    actual = [(b, m, n) for _, b, m, n, _, _ in rows]
    assert len(actual) == len(set(actual))
    assert set(actual) == expected
    for core, b, m, n, height, width in rows:
        assert (height, width) == (min(tile_m, 201 - m), min(tile_n, 149 - n))
        if resident == 1 and batch > 1:
            assert core == b % (cores or launch)


@pytest.mark.parametrize("full_load", [1, 2], ids=["al1", "bl1"])
@pytest.mark.parametrize("resident", [-1, 0, 1], ids=["legacy", "disabled", "resident"])
def test_single_batch_tail_splits_cover_every_element(scheduler, full_load, resident):
    output = subprocess.check_output(
        [str(scheduler), *map(str, [8, 4, resident, 1, full_load, 2])],
        text=True,
    )
    covered = set()
    for line in output.splitlines():
        _, batch, m, n, height, width = map(int, line.split())
        assert batch == 0
        cells = set(product(range(m, m + height), range(n, n + width)))
        assert not covered.intersection(cells)
        covered.update(cells)
    m_size, n_size = (201, 529) if full_load == 1 else (529, 149)
    expected = set(product(range(m_size), range(n_size)))
    assert covered == expected
