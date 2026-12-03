# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Execute the generated Stream-K adapter with host tensor doubles; no device is required."""

import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def adapter(tmp_path_factory):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ is required")
    root = Path(__file__).resolve().parents[4]
    header = (
        root / "autofuse/v35/ascendc/api_cube/matmul/mat_mul_tensor_common.h"
    ).read_text()
    start = header.index("template <class NativeBlockMmad>")
    end = header.index("template <class AType", start)
    eligibility_start = header.index("  const bool disable_a_l2 =", end)
    eligibility_end = header.index(
        "  typename StreamKKernel::Params", eligibility_start
    )
    source = (
        r"""
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <tuple>
#include <utility>
#define __aicore__
namespace AscendC { namespace Std = std; }
struct Layout {
    using One = std::integral_constant<unsigned long, 1>;
    std::tuple<std::tuple<One, int64_t>, std::tuple<One, int64_t>> shape;
};
struct Tensor {
    int64_t address;
    Layout view;
    bool bypass = false;
    int64_t data() const { return address; }
    const Layout &layout() const { return view; }
    template <class T> void set_l2_cache_hint(T) { bypass = true; }
};
namespace asc { namespace te {
using std::get;
using _1 = Layout::One;
enum class cache_mode { disable };
template <class... T> auto make_shape(T... args) { return std::make_tuple(args...); }
template <class T> Layout make_slice_pattern_layout(const Layout &, const T &shape) { return {shape}; }
Tensor make_tensor(int64_t address, const Layout &layout) { return {address, layout}; }
}}
namespace Blaze { namespace Gemm {
int64_t CeilDiv(int64_t x, int64_t y) { return (x + y - 1) / y; }
}}
struct NativeMmad {
    struct Params {};
    using BlockShape = std::tuple<int64_t, int64_t, int64_t, int64_t>;
    void Init(const Params &) {}
    void operator()(Tensor &a, Tensor &b, Tensor &, Tensor &, Tensor, BlockShape shape, int64_t slice, bool) {
        std::cout << slice << ' ' << a.address << ' ' << b.address << ' '
                  << std::get<2>(shape) << ' ' << a.bypass << '\n';
    }
};
"""
        + header[start:end]
        + r"""
enum L2CacheMode { L2_CACHE_DEFAULT = 0, A_L2_CACHE_DISABLE = 1 };
struct Tiling {
    uint32_t m, n, k, baseM, kL1, skSingleCoreK, usedCoreNum;
    uint8_t l2CacheDisable, mmadParam;
};
std::pair<bool, bool> Eligibility(const Tiling &tiling) {
"""
        + header[eligibility_start:eligibility_end]
        + r"""
    return {disable_a_l2, align_k_slices};
}
"""
        + r"""
int main(int argc, char **argv) {
    if (std::string(argv[1]) == "eligibility") {
        Tiling tiling{};
        tiling.m = std::atoll(argv[2]);
        tiling.n = std::atoll(argv[3]);
        tiling.k = std::atoll(argv[4]);
        tiling.baseM = std::atoll(argv[5]);
        tiling.kL1 = std::atoll(argv[6]);
        tiling.skSingleCoreK = std::atoll(argv[7]);
        tiling.usedCoreNum = std::atoll(argv[8]);
        tiling.l2CacheDisable = std::atoi(argv[9]);
        tiling.mmadParam = std::atoi(argv[10]);
        const auto decision = Eligibility(tiling);
        std::cout << decision.first << ' ' << decision.second << '\n';
        return 0;
    }
    const int64_t k = std::atoll(argv[1]);
    const int64_t count = std::atoll(argv[2]);
    const int64_t original = (k + count - 1) / count;
    const int64_t tile = std::atoll(argv[3]);
    StreamKCacheHintBlockMmad<NativeMmad> adapter;
    decltype(adapter)::Params params{};
    params.disable_a_l2 = argc > 6 ? std::atoi(argv[6]) : true;
    params.align_k_slices = std::atoi(argv[4]);
    params.k = k;
    params.single_core_k = original;
    params.k_l1 = tile;
    adapter.Init(params);
    Tensor dummy{};
    for (int64_t i = 0; i < count; ++i) {
        const int64_t length = std::min(original, k - i * original);
        Layout a_layout{std::make_tuple(std::make_tuple(Layout::One{}, int64_t{256}),
                                       std::make_tuple(Layout::One{}, length))};
        Layout b_layout{std::make_tuple(std::make_tuple(Layout::One{}, length),
                                       std::make_tuple(Layout::One{}, int64_t{1}))};
        Tensor a{1000000 + i * original, a_layout};
        Tensor b{2000000 + i * original, b_layout};
        adapter(a, b, dummy, dummy, dummy, {256, 1, length, 0}, i, std::atoi(argv[5]));
    }
}
"""
    )
    work = tmp_path_factory.mktemp("streamk_adapter")
    cpp = work / "adapter.cpp"
    cpp.write_text(source)
    binary = work / "adapter"
    subprocess.run(
        [compiler, "-std=c++17", "-O2", str(cpp), "-o", str(binary)],
        check=True,
        capture_output=True,
    )
    return binary


@pytest.mark.parametrize("cores", [28, 32, 36, 40])
@pytest.mark.parametrize("tile", [64, 128])
@pytest.mark.parametrize("extra_tiles", [0, 1, 4])
def test_catlass_tile_partition_covers_k_exactly(adapter, cores, tile, extra_tiles):
    slices = cores // 4
    k = (6084 + extra_tiles) * 128
    result = subprocess.check_output(
        [str(adapter), str(k), str(slices), str(tile), "1", "1"], text=True
    )
    rows = [list(map(int, row.split())) for row in result.splitlines()]
    quotient, remainder = divmod(k // tile, slices)
    offset = 0
    for i, a, b, length, bypass in rows:
        expected = (quotient + (i < remainder)) * tile
        assert (a - 1000000, b - 2000000, length, bypass) == (
            offset,
            offset,
            expected,
            1,
        )
        assert offset % tile == 0
        offset += length
    assert len(rows) == slices
    assert offset == k


@pytest.mark.parametrize(
    "align,is_stream_k,bypass", [(0, 1, 1), (1, 0, 1), (0, 1, 0), (0, 0, 0)]
)
def test_native_views_are_preserved_on_fallback(adapter, align, is_stream_k, bypass):
    k, count = 778752, 7
    original = (k + count - 1) // count
    result = subprocess.check_output(
        [
            str(adapter),
            str(k),
            str(count),
            "128",
            str(align),
            str(is_stream_k),
            str(bypass),
        ],
        text=True,
    )
    for row in result.splitlines():
        i, a, b, length, actual_bypass = map(int, row.split())
        assert (a, b, length, actual_bypass) == (
            1000000 + i * original,
            2000000 + i * original,
            min(original, k - i * original),
            bypass,
        )


@pytest.mark.parametrize(
    "overrides,expected",
    [
        pytest.param({}, (1, 1), id="eligible"),
        pytest.param({"hf32": 0}, (0, 0), id="hf32-off"),
        pytest.param({"n": 2}, (0, 0), id="multiple-columns"),
        pytest.param({"cache": 0}, (0, 0), id="default-cache"),
        pytest.param({"cache": 2}, (0, 0), id="b-cache-only"),
        pytest.param({"k": 778753}, (1, 0), id="k-tail"),
        pytest.param({"tile": 0}, (1, 0), id="zero-l1-tile"),
        pytest.param({"single": 0}, (1, 0), id="zero-k-slice"),
        pytest.param({"single": 778752}, (1, 0), id="single-slice"),
        pytest.param({"single": 32}, (1, 0), id="fewer-tiles-than-slices"),
        pytest.param({"base_m": 0}, (1, 0), id="zero-base-m"),
        pytest.param({"cores": 27}, (1, 0), id="multiple-waves"),
        pytest.param({"cores": 29}, (1, 0), id="incomplete-wave"),
        pytest.param({"m": 1025}, (1, 0), id="additional-m-block"),
        pytest.param({"m": 1023}, (1, 1), id="m-tail-full-wave"),
        pytest.param({"single": 97344, "cores": 32}, (1, 1), id="32-cores"),
        pytest.param({"single": 86528, "cores": 36}, (1, 1), id="already-aligned"),
        pytest.param({"single": 77888, "cores": 40}, (1, 1), id="40-cores"),
    ],
)
def test_real_tiling_eligibility(adapter, overrides, expected):
    fields = dict(
        m=1024,
        n=1,
        k=778752,
        base_m=256,
        tile=128,
        single=111296,
        cores=28,
        cache=1,
        hf32=1,
    )
    fields.update(overrides)
    result = subprocess.check_output(
        [str(adapter), "eligibility", *map(str, fields.values())], text=True
    )
    assert tuple(map(int, result.split())) == expected
