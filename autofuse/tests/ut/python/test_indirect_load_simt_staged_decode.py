# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Staged address decode of the fused SIMT group: layer-wise functions must agree with GetAddress.

The fused-group kernel does not decode each member as one chain. It shares layer 1 (coordinate
decomposition, depends on the output view only) and layer 2 (index strides) between members and emits
layer 3 (input strides) once per fully shared group. Every address policy provides its own overloads of
these entries, through both pointer qualifiers. This host-only test compiles the decode section of the
production header with g++ (device attributes blanked, ``Simt::UintDiv`` emulated) and checks for all six
policies that the layer-wise result equals the member-side ``GetAddress`` and plain coordinate arithmetic,
mirroring the definition extraction in test_indirect_load_simt_dispatch.py.
"""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
HEADER = ROOT / "autofuse/v35/ascendc/api_regbase/indirect_load_simt.h"

DRIVER_HEAD = r"""
#include <cstdint>
#include <cstdio>
#include <type_traits>
#define __simt_callee__
#define __aicore__
#define __ubuf__
namespace Simt {
// 设备上的 UintDiv（dav_3510 的 UintDivImpl）：取 value × magic 的高半部分，加回 value 后右移 shift，
// 结果即 value / divisor；magic/shift 由 IndirectLoadGetUintDivMagicAndShift 按除数预算。
template <typename T> T UintDiv(T value, T magic, T shift) {
  const T high = static_cast<T>((static_cast<unsigned __int128>(value) * magic) >> (sizeof(T) * 8U));
  return static_cast<T>(value + high) >> shift;
}
}  // namespace Simt
"""

DRIVER_BODY = r"""
namespace AscendC {
namespace Internal {

// 递归族（kStrided / kEmbedding / kRecursive）的有效掩码，与 codegen 的层键同口径：kEmbedding 的 R2/A0
// 纯 embedding 特化等价于 input 掩码 0b10、index 掩码 0b01；kRecursive 没有 index 步长层（index_offset 即
// output_index），input 步长除轴维外全部贡献。
template <typename Policy>
struct RefMasks {
  static constexpr uint64_t input = ~uint64_t{0U};
  static constexpr uint64_t index = 0U;
  static constexpr bool has_index_strides = false;
};
template <typename OffsetT, int32_t Rank, int32_t Axis, uint64_t InputMask, uint64_t IndexMask>
struct RefMasks<AscendC::IndirectLoadSimtStridedPolicy<OffsetT, Rank, Axis, InputMask, IndexMask>> {
  static constexpr uint64_t input = InputMask;
  static constexpr uint64_t index = IndexMask;
  static constexpr bool has_index_strides = true;
};
template <typename OffsetT, int32_t Rank, int32_t Axis, uint64_t InputMask, uint64_t IndexMask>
struct RefMasks<AscendC::IndirectLoadSimtEmbeddingPolicy<OffsetT, Rank, Axis, InputMask, IndexMask>> {
  static constexpr bool embedding = Rank == 2 && Axis == 0 && InputMask == 0U && IndexMask == 0U;
  static constexpr uint64_t input = embedding ? 2ULL : InputMask;
  static constexpr uint64_t index = embedding ? 1ULL : IndexMask;
  static constexpr bool has_index_strides = true;
};

// 分层入口（volatile / 非 volatile 各一份）vs 整链 GetAddressUb vs 成员版 GetAddress vs 坐标算术。
template <typename Policy>
int CheckStaged(const Policy &policy, size_t elements, const char *label) {
  using OffsetT = typename Policy::OffsetType;
  constexpr int32_t rank = Policy::kRank;
  constexpr int32_t axis = Policy::kAxis;
  Policy ub_policy = policy;
  volatile __ubuf__ const Policy *volatile_entry = &ub_policy;
  __ubuf__ const Policy *plain_entry = &ub_policy;
  for (size_t element = 0; element < elements; ++element) {
    const OffsetT index = static_cast<OffsetT>(element);
    const auto want = policy.GetAddress(index);
    const auto chain_v = IndirectLoadSimtGetAddressUb(volatile_entry, index);
    const auto chain_p = IndirectLoadSimtGetAddressUb(plain_entry, index);
    const auto coords_v = IndirectLoadSimtDecomposeCoordsUb(volatile_entry, index);
    const auto coords_p = IndirectLoadSimtDecomposeCoordsUb(plain_entry, index);
    // kRecursive 的 index_offset 即 output_index（整链 GetAddress 的初值），没有层2 入口。
    OffsetT offset_v = index;
    OffsetT offset_p = index;
    if constexpr (RefMasks<Policy>::has_index_strides) {
      offset_v = IndirectLoadSimtIndexOffsetFromCoordsUb(volatile_entry, coords_v);
      offset_p = IndirectLoadSimtIndexOffsetFromCoordsUb(plain_entry, coords_p);
    }
    const OffsetT base_v = IndirectLoadSimtInputBaseFromCoordsUb(volatile_entry, coords_v);
    const OffsetT base_p = IndirectLoadSimtInputBaseFromCoordsUb(plain_entry, coords_p);
    // 坐标算术基准：按除数逐维取余得坐标，index_offset / input_base 按掩码累加。
    OffsetT coords[8] = {};
    OffsetT rest = index;
    OffsetT inner = 1U;
    for (int32_t dim = rank - 1; dim >= 0; --dim) {
      coords[dim] = rest % policy.shape[dim];
      rest /= policy.shape[dim];
    }
    for (int32_t dim = axis + 1; dim < rank; ++dim) {
      inner = static_cast<OffsetT>(inner * policy.shape[dim]);
    }
    OffsetT offset_ref = RefMasks<Policy>::has_index_strides ? 0U : index;
    OffsetT base_ref = 0U;
    for (int32_t dim = 0; dim < rank; ++dim) {
      const uint64_t bit = 1ULL << dim;
      if constexpr (RefMasks<Policy>::has_index_strides) {
        if ((RefMasks<Policy>::index & bit) != 0U) {
          offset_ref = static_cast<OffsetT>(offset_ref + coords[dim] * policy.shape[2 * rank + dim]);
        }
      }
      if (dim != axis && (RefMasks<Policy>::input & bit) != 0U) {
        base_ref = static_cast<OffsetT>(base_ref + coords[dim] * policy.shape[rank + dim]);
      }
    }
    const bool chain_ok = chain_v.input_base == want.input_base && chain_v.index_offset == want.index_offset &&
                          chain_v.coord_axis == want.coord_axis && chain_v.axis_prefix == want.axis_prefix &&
                          chain_p.input_base == want.input_base && chain_p.index_offset == want.index_offset;
    const bool ref_ok = want.index_offset == offset_ref && want.input_base == base_ref &&
                        want.coord_axis == coords[axis] && want.axis_prefix == static_cast<OffsetT>(index / inner);
    const bool staged_ok = coords_v.coord_axis == want.coord_axis && coords_v.axis_prefix == want.axis_prefix &&
                           offset_v == want.index_offset && base_v == want.input_base &&
                           offset_p == want.index_offset && base_p == want.input_base;
    for (int32_t dim = 0; dim < rank && staged_ok; ++dim) {
      if (coords_v.c[dim] != coords[dim] || coords_p.c[dim] != coords[dim]) {
        printf("FAIL %s index=%llu coord dim=%d\n", label, static_cast<unsigned long long>(index), dim);
        return 4;
      }
    }
    if (!chain_ok || !ref_ok || !staged_ok) {
      printf("FAIL %s index=%llu chain=%d ref=%d staged=%d want={%llu,%llu,%llu,%llu} staged_v={%llu,%llu}\n",
             label, static_cast<unsigned long long>(index), chain_ok ? 1 : 0, ref_ok ? 1 : 0, staged_ok ? 1 : 0,
             static_cast<unsigned long long>(want.index_offset), static_cast<unsigned long long>(want.input_base),
             static_cast<unsigned long long>(want.coord_axis), static_cast<unsigned long long>(want.axis_prefix),
             static_cast<unsigned long long>(offset_v), static_cast<unsigned long long>(base_v));
      return !chain_ok ? 1 : (!ref_ok ? 2 : 3);
    }
  }
  return 0;
}

// structured 三档：层1 outer/inner + 层3 input_base vs GetAddress vs 算术基准（outer × 轴跨度 + inner）。
template <typename Policy>
int CheckStagedOuterInner(const Policy &policy, uint64_t axis_span, uint64_t inner_span, uint64_t input_axis_span,
                          size_t elements, const char *label) {
  using OffsetT = typename Policy::OffsetType;
  Policy ub_policy = policy;
  volatile __ubuf__ const Policy *volatile_entry = &ub_policy;
  __ubuf__ const Policy *plain_entry = &ub_policy;
  for (size_t element = 0; element < elements; ++element) {
    const OffsetT index = static_cast<OffsetT>(element);
    const OffsetT want = policy.GetAddress(index).input_base;
    const OffsetT outer = static_cast<OffsetT>(element / axis_span);
    const OffsetT inner = static_cast<OffsetT>(element % inner_span);
    const OffsetT reference = static_cast<OffsetT>(outer * input_axis_span + inner);
    const auto oi_v = IndirectLoadSimtDecomposeOuterInnerUb(volatile_entry, index);
    const auto oi_p = IndirectLoadSimtDecomposeOuterInnerUb(plain_entry, index);
    const bool ok = want == reference && IndirectLoadSimtGetAddressUb(volatile_entry, index).input_base == want &&
                    IndirectLoadSimtGetAddressUb(plain_entry, index).input_base == want &&
                    oi_v.outer == outer && oi_v.inner == inner && oi_p.outer == outer && oi_p.inner == inner &&
                    IndirectLoadSimtInputBaseFromOuterInnerUb(volatile_entry, oi_v) == want &&
                    IndirectLoadSimtInputBaseFromOuterInnerUb(plain_entry, oi_p) == want;
    if (!ok) {
      printf("FAIL %s index=%llu want=%llu reference=%llu staged={%llu,%llu}\n", label,
             static_cast<unsigned long long>(index), static_cast<unsigned long long>(want),
             static_cast<unsigned long long>(reference), static_cast<unsigned long long>(oi_v.outer),
             static_cast<unsigned long long>(oi_v.inner));
      return 1;
    }
  }
  return 0;
}

}  // namespace Internal
}  // namespace AscendC

int main() {
  int result = 0;
"""

CHECK = {
    "strided": """
  {{
    using Policy = AscendC::IndirectLoadSimtStridedPolicy<{offset}, {rank}, {axis}, {input_mask}ULL, {index_mask}ULL>;
    AscendC::IndirectLoadSimtStridedParams<{offset}, {rank}> params{{}};
{fill}
    result |= AscendC::Internal::CheckStaged(Policy(params), {elements}, "{label}");
  }}""",
    "embedding": """
  {{
    using Policy = AscendC::IndirectLoadSimtEmbeddingPolicy<{offset}, {rank}, {axis}, {input_mask}ULL, {index_mask}ULL>;
    AscendC::IndirectLoadSimtEmbeddingParams<{offset}, {rank}> params{{}};
{fill}
    result |= AscendC::Internal::CheckStaged(Policy(params), {elements}, "{label}");
  }}""",
    "recursive": """
  {{
    using Policy = AscendC::IndirectLoadSimtRecursivePolicy<{offset}, {rank}, {axis}>;
    AscendC::IndirectLoadSimtRecursiveParams<{offset}, {rank}> params{{}};
{fill}
    result |= AscendC::Internal::CheckStaged(Policy(params), {elements}, "{label}");
  }}""",
    "power_of_two": """
  {{
    using Policy =
        AscendC::IndirectLoadSimtStaticPowerOfTwoPolicy<{offset}, {inner}ULL, {axis_span}ULL, 1ULL, {input_axis_span}ULL>;
    result |= AscendC::Internal::CheckStagedOuterInner(Policy{{}}, {axis_span}ULL, {inner}ULL, {input_axis_span}ULL,
                                                       {elements}, "{label}");
  }}""",
    "static_inner": """
  {{
    using Policy = AscendC::IndirectLoadSimtStaticInnerPolicy<{offset}, {inner}ULL, 3ULL, {input_axis_span}ULL>;
    result |= AscendC::Internal::CheckStagedOuterInner(Policy{{{axis_span}ULL}}, {axis_span}ULL, {inner}ULL,
                                                       {input_axis_span}ULL, {elements}, "{label}");
  }}""",
    "structured_magic": """
  {{
    using Policy = AscendC::IndirectLoadSimtStructuredMagicPolicy<{offset}>;
    result |= AscendC::Internal::CheckStagedOuterInner(Policy{{{inner}ULL, {axis_span}ULL, 3ULL, {input_axis_span}ULL}},
                                                       {axis_span}ULL, {inner}ULL, {input_axis_span}ULL, {elements},
                                                       "{label}");
  }}""",
}

# (label, kind, rank, axis, (input mask, index mask), dims, input strides, index strides)
RECURSIVE_CASES = (
    (
        "strided_r4a1",
        "strided",
        4,
        1,
        (0b1011, 0b0111),
        (4, 8, 6, 3),
        (144, 18, 3, 1),
        (18, 0, 3, 0),
    ),
    (
        "strided_r3a1",
        "strided",
        3,
        1,
        (0b101, 0b011),
        (5, 7, 9),
        (315, 45, 5),
        (63, 9, 0),
    ),
    ("strided_r2a0", "strided", 2, 0, (0b10, 0b01), (8, 12), (24, 1), (1, 0)),
    (
        "strided_r5a3",
        "strided",
        5,
        3,
        (0b11111, 0b10101),
        (3, 5, 2, 7, 4),
        (840, 168, 168, 24, 1),
        (20, 4, 0, 4, 0),
    ),
    ("embedding_r2a0", "embedding", 2, 0, (0, 0), (8, 16), (16, 1), (1, 0)),
    (
        "embedding_r3a0",
        "embedding",
        3,
        0,
        (0b111, 0b001),
        (8, 8, 16),
        (128, 16, 1),
        (1, 0, 0),
    ),
    (
        "embedding_r4a2",
        "embedding",
        4,
        2,
        (0b1111, 0b0111),
        (4, 6, 5, 9),
        (120, 20, 20, 1),
        (54, 9, 9, 0),
    ),
    ("embedding_r2a1", "embedding", 2, 1, (0b01, 0b11), (6, 9), (9, 1), (1, 9)),
    ("recursive_r2a0", "recursive", 2, 0, (0, 0), (8, 16), (32, 1), (0, 0)),
    ("recursive_r3a1", "recursive", 3, 1, (0, 0), (4, 8, 6), (48, 6, 1), (0, 0, 0)),
    (
        "recursive_r4a3",
        "recursive",
        4,
        3,
        (0, 0),
        (3, 5, 2, 7),
        (210, 42, 42, 6),
        (0, 0, 0, 0),
    ),
)
# (kind, inner span, output axis span, input axis span)
STRUCTURED_CASES = (
    ("power_of_two", 16, 128, 64),
    ("power_of_two", 8, 32, 256),
    ("static_inner", 16, 20, 48),
    ("static_inner", 8, 12, 96),
    ("structured_magic", 12, 96, 288),
    ("structured_magic", 12, 10, 60),
)


def _elements(dims):
    elements = 1
    for dim in dims:
        elements *= dim
    return elements


def _fill(offset, rank, dims, input_strides, index_strides, has_index_strides):
    lines = []
    for dim in range(rank):
        lines.append(
            "    params.shape[%d] = static_cast<%s>(%d);" % (dim, offset, dims[dim])
        )
        lines.append(
            "    params.shape[%d] = static_cast<%s>(%d);"
            % (rank + dim, offset, input_strides[dim])
        )
        if has_index_strides:
            lines.append(
                "    params.shape[%d] = static_cast<%s>(%d);"
                % (2 * rank + dim, offset, index_strides[dim])
            )
    return "\n".join(lines)


def _decode_section(source):
    """The host-compilable decode part of the header: from namespace AscendC up to the policy-store helpers."""
    begin = source.index("namespace AscendC {")
    end = source.index("// [UB 中转] Policy 整体落 UB")
    section = source[begin:end]
    code = re.sub(r"//[^\n]*", "", section)
    depth = code.count("{") - code.count("}")
    assert depth == 2, (
        "unexpected namespace nesting at the end of the decode section: %d" % depth
    )
    return section + "}  // namespace Internal\n}  // namespace AscendC\n"


def test_staged_decode_matches_chain_for_all_policies(tmp_path):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ is required")
    cases = []
    for offset in ("uint32_t", "uint64_t"):
        for (
            label,
            kind,
            rank,
            axis,
            masks,
            dims,
            input_strides,
            index_strides,
        ) in RECURSIVE_CASES:
            cases.append(
                CHECK[kind].format(
                    offset=offset,
                    rank=rank,
                    axis=axis,
                    input_mask=masks[0],
                    index_mask=masks[1],
                    elements=_elements(dims),
                    label=offset + "_" + label,
                    fill=_fill(
                        offset,
                        rank,
                        dims,
                        input_strides,
                        index_strides,
                        kind != "recursive",
                    ),
                )
            )
        for index, (kind, inner, axis_span, input_axis_span) in enumerate(
            STRUCTURED_CASES
        ):
            cases.append(
                CHECK[kind].format(
                    offset=offset,
                    inner=inner,
                    axis_span=axis_span,
                    input_axis_span=input_axis_span,
                    elements=axis_span * 2,
                    label="%s_%s_%d" % (offset, kind, index),
                )
            )
    driver = tmp_path / "staged.cpp"
    driver.write_text(
        DRIVER_HEAD
        + _decode_section(HEADER.read_text(encoding="utf-8"))
        + DRIVER_BODY
        + "\n".join(cases)
        + r"""
  if (result == 0) {
    puts("PASS: staged decode matches GetAddress for all six policies");
  }
  return result;
}
"""
    )
    binary = tmp_path / "staged"
    compiled = subprocess.run(
        [compiler, "-std=c++17", "-Wall", str(driver), "-o", str(binary)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr
    result = subprocess.run([str(binary)], check=False, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (
        "PASS: staged decode matches GetAddress for all six policies" in result.stdout
    )
