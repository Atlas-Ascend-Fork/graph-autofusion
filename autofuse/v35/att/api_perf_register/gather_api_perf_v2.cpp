/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gather_api_perf_v2.h"
#include <cstdlib>
#include <optional>
#include <utility>
#include "api_perf_register/api_perf_factory.h"
#include "base/att_const_values.h"
#include "gather_coefficients.h"
#include "v35/att/api_perf_register/ascendc_regbase_perf.h"

namespace att {
namespace {
// Ascend950DT_9582, CANN 9.3.0. See att/modeling/v35/vector/gather_extend/report.md.
// One incremental call including PIPE_ALL. Init and CopyOut occur once in both T4 and T1.
constexpr int64_t kGatherSimtThreads = 2048;                        // THREAD_NUMBER of the SIMT launch in gather.h
constexpr int64_t kGatherCopyMinElements = kGatherSimtThreads + 1;  // DataCopy needs more than one thread round
constexpr int64_t kGatherAlignBytes = 32;                           // alignment of a DataCopy destination
constexpr int64_t kGatherDivisorRatio = 2;  // block is a power of two, so its candidate divisors grow by this ratio
constexpr int64_t kGatherPackBytes = 8;     // ShortVector moves elements in 64-bit accesses
constexpr int64_t kGatherNarrowElementBytes = 2;  // width of the narrowest params type
// Width code of the params dtype. kGatherNarrowElementBytes << code is the size of one element.
constexpr int kGatherWidth16Bits = 0;
constexpr int kGatherWidth32Bits = 1;
constexpr int kGatherWidth64Bits = 2;
constexpr int64_t kGatherSmallTileElements = 512;  // the small-tile correction fades out at this tile size
constexpr int64_t kGatherShortVectorMinAxis = 2;   // ShortVector needs a gather axis longer than one row
constexpr int64_t kGatherDominanceRatio = 2;       // a pipe dominates at twice the active cycles of the other
constexpr size_t kGatherMaxVectorizedAxes = 8;     // axes covered by kShortMap and kSimtMap
// Coefficient keys are built from the width, the index width and the negative-index switch, in this order.
constexpr int kGatherIndexWidths = 2;
// Position of the gather axis inside the coefficient keys.
constexpr int kGatherAxisOnly = 0;
constexpr int kGatherAxisFirst = 1;
constexpr int kGatherAxisLast = 2;
constexpr int kGatherAxisMiddle = 3;
constexpr int kGatherAxisCases = 4;
constexpr int kGatherAxisGroups = 2;  // the only/first axis and the last/middle axis share ShortVector coefficients
constexpr int kGatherSigns = 2;
constexpr int kGatherLoads = 2;  // ShortVector reads params from GM or from a full table load in UB
Expr GatherSelect(const Expr &lhs, const Expr &rhs, const Expr &yes, const Expr &no, PerfOutputInfo &perf) {
  if (yes == no) {
    return yes;
  }
  const auto ge = af::SymbolicUtils::StaticCheckLe(rhs, lhs);
  if (ge != af::TriBool::kUnknown) {
    return ge == af::TriBool::kTrue ? yes : no;
  }
  Expr var;
  GetPerfVar("gather_select", var, perf.ternary_ops);
  TernaryOp op(CondType::K_GE, lhs, rhs, yes, no);
  op.SetVariable(var);
  perf.ternary_ops[var] = op;
  return var;
}

int GatherWidth(const std::string &dtype) {
  if (dtype == kFloat16 || dtype == kBfloat16 || dtype == kInt16 || dtype == kUInt16) {
    return kGatherWidth16Bits;
  }
  if (dtype == kFloat32 || dtype == kInt32 || dtype == kUInt32) {
    return kGatherWidth32Bits;
  }
  return dtype == kInt64 ? kGatherWidth64Bits : -1;
}

Expr GatherSimtCost(const Expr &n, const Expr &bytes, size_t axes, int key, bool packed) {
  const auto &adjust = packed ? gather_model::kShort[key] : gather_model::kSimt[key];
  const auto *mapping = packed ? gather_model::kShortMap : gather_model::kSimtMap;
  const auto &line = gather_model::kLine[mapping[key * kGatherMaxVectorizedAxes + axes - 1]];
  Expr cost = CreateExpr(line[0]) + CreateExpr(adjust[1]) * bytes + CreateExpr(line[1]) * n;
  if (axes == 1U) {
    cost = cost + CreateExpr(adjust[0] / static_cast<double>(kGatherSmallTileElements)) *
                      af::sym::Max(CreateExpr(0), CreateExpr(kGatherSmallTileElements) - n);
  }
  // A call on a small tile spends its prologue and PIPE_ALL on work the single-block fit never sees.
  cost =
      cost + CreateExpr(gather_model::kSmallTile[0]) *
                 af::sym::Max(CreateExpr(0), CreateExpr(1) - af::sym::Div(n, CreateExpr(gather_model::kSmallTile[1])));
  return cost;
}

struct GatherPipes {
  Expr vec;
  Expr mte2;
};

GatherPipes SelectGatherPipes(const Expr &lhs, const Expr &rhs, const GatherPipes &yes, const GatherPipes &no,
                              PerfOutputInfo &perf) {
  return {GatherSelect(lhs, rhs, yes.vec, no.vec, perf), GatherSelect(lhs, rhs, yes.mte2, no.mte2, perf)};
}

// Charge elapsed cost only for a dominant pipe. Mixed tiles use two independently fitted active costs.
GatherPipes RouteGather(const Expr &total, const Expr &vec, const Expr &mte2, PerfOutputInfo &perf) {
  const Expr zero = CreateExpr(0);
  const Expr dominance = CreateExpr(kGatherDominanceRatio);
  auto mixed_or_copy = SelectGatherPipes(mte2, dominance * vec, {zero, total}, {vec, mte2}, perf);
  return SelectGatherPipes(vec, dominance * mte2, {total, zero}, mixed_or_copy, perf);
}

// All divisors are positive even if an inactive branch is evaluated for an empty tile.
Expr GatherOffsetRemainder(const NodeInfo &node, const Expr &divisor) {
  Expr remainder = CreateExpr(0);
  for (const auto &step : node.gather_node_params.offset_strides) {
    remainder = remainder + af::sym::Mod(step, divisor);
  }
  return remainder;
}

Expr GatherUnalignedStarts(const NodeInfo &node, const Expr &n, const Expr &stride, int64_t size,
                           PerfOutputInfo &perf) {
  const Expr zero = CreateExpr(0);
  if (size <= 0 || size > kGatherAlignBytes) {
    return zero;
  }
  const int64_t block = std::div(kGatherAlignBytes, size).quot;
  // An empty tile has a stride below one and copies no segment at all.
  const Expr step = af::sym::Max(CreateExpr(1), stride);
  const Expr misaligned = af::sym::Mod(step, CreateExpr(block)) + GatherOffsetRemainder(node, CreateExpr(block));
  if (af::SymbolicUtils::StaticCheckEq(misaligned, zero) == af::TriBool::kTrue) {
    return zero;
  }
  const Expr span = af::sym::Max(n, CreateExpr(1)) - CreateExpr(1);
  const Expr starts = af::sym::Floor(af::sym::Div(span, step));
  // block is a power of two. Aligned segment starts recur every block / gcd(block, stride) segments.
  Expr aligned = af::sym::Floor(starts / CreateExpr(block));
  for (int64_t factor = kGatherDivisorRatio; factor <= block; factor *= kGatherDivisorRatio) {
    aligned = GatherSelect(zero, af::sym::Mod(step, CreateExpr(factor)),
                           af::sym::Floor(starts / CreateExpr(block / factor)), aligned, perf);
  }
  const Expr upper = af::sym::Ceiling(af::sym::Div(span, step));
  const Expr u = GatherSelect(zero, GatherOffsetRemainder(node, step), starts - aligned, upper, perf);
  return GatherSelect(zero, misaligned, zero, u, perf);
}

GatherPipes GatherCopyCost(const NodeInfo &node, const Expr &n, const GatherPipes &normal, int width,
                           const Expr &stride, const Expr &count, PerfOutputInfo &perf) {
  const auto &p = node.gather_node_params;
  const int64_t size = kGatherNarrowElementBytes << width;
  const auto &w = gather_model::kCopy[width];
  const Expr u = GatherUnalignedStarts(node, n, stride, size, perf);
  Expr copy = CreateExpr(w[0]) + CreateExpr(w[1] * size) * n;
  GatherPipes pipes{CreateExpr(0), copy};
  if (af::SymbolicUtils::StaticCheckEq(u, CreateExpr(0)) != af::TriBool::kTrue) {
    copy = copy + CreateExpr(w[2]) * u;
    const auto &a = gather_model::kCopyActive[width];
    const Expr vec = CreateExpr(a[0]) * af::sym::Min(CreateExpr(1), u) + CreateExpr(a[1]) * u;
    const Expr mte2 = CreateExpr(a[2]) + CreateExpr(a[3] * size) * n + CreateExpr(a[4]) * u;
    pipes = RouteGather(copy, vec, mte2, perf);
  }
  if (p.axis != 0) {
    // A tile crossing a pre-gather interval executes Default inside DataCopy.
    const Expr interval = af::sym::Max(CreateExpr(1), count * af::sym::Max(CreateExpr(1), stride));
    const Expr remainder = GatherOffsetRemainder(node, interval);
    if (af::SymbolicUtils::StaticCheckEq(remainder, CreateExpr(0)) != af::TriBool::kTrue) {
      const auto conservative = SelectGatherPipes(normal.vec, copy, normal, pipes, perf);
      pipes = SelectGatherPipes(remainder, CreateExpr(1), conservative, pipes, perf);
    }
    pipes = SelectGatherPipes(n, interval + CreateExpr(1), normal, pipes, perf);
  }
  return SelectGatherPipes(n, CreateExpr(kGatherCopyMinElements), pipes, normal, perf);
}

GatherPipes GatherVregCost(const Expr &n, const Expr &elements, const Expr &bytes, const Expr &tmp, int key,
                           const GatherPipes &normal, PerfOutputInfo &perf) {
  // The divisor is bounded below by one even for a key outside the calibrated range.
  const Expr lanes = af::sym::Max(CreateExpr(key < 4 ? 128 : 64), CreateExpr(1));
  const bool wide = (key / kGatherSigns) % kGatherIndexWidths != 0;
  const Expr aligned = af::sym::Ceiling(bytes / CreateExpr(kGatherAlignBytes)) * CreateExpr(kGatherAlignBytes);
  const Expr per_repeat = lanes * CreateExpr(wide ? 12 : 4);
  const Expr required = af::sym::Max(CreateExpr(8193), aligned + CreateExpr(wide ? 63 : 0) + per_repeat);
  const Expr zero = CreateExpr(0);
  const Expr margin = af::sym::Min(tmp - required, CreateExpr(30000) - elements);
  if (af::SymbolicUtils::StaticCheckLe(zero, margin) == af::TriBool::kFalse) {
    return normal;
  }
  // Tiling may evaluate the chunk expression even if there is no room for one register.
  const Expr room = af::sym::Max(tmp - aligned - CreateExpr(wide ? 63 : 0), per_repeat);
  const Expr capacity = af::sym::Floor(room / per_repeat) * lanes;
  const Expr repeats = af::sym::Ceiling(af::sym::Div(n, lanes));
  const Expr chunks = af::sym::Ceiling(n / capacity);
  const auto &w = gather_model::kVreg[key];
  const auto &a = gather_model::kVregActive[key];
  const Expr total =
      CreateExpr(w[0]) + CreateExpr(w[1]) * bytes + CreateExpr(w[2]) * repeats + CreateExpr(w[3]) * chunks;
  const Expr vec = CreateExpr(a[0]) + CreateExpr(a[1]) * repeats + CreateExpr(a[2]) * chunks;
  const Expr mte2 = CreateExpr(a[3]) + CreateExpr(a[4]) * bytes + CreateExpr(a[5]) * n + CreateExpr(a[6]) * chunks;
  return SelectGatherPipes(margin, zero, RouteGather(total, vec, mte2, perf), normal, perf);
}

GatherPipes GatherPackedCost(const Expr &n, const Expr &bytes, size_t axes, int key, const Expr &full_margin,
                             PerfOutputInfo &perf) {
  const Expr zero = CreateExpr(0);
  const GatherPipes gm{GatherSimtCost(n, bytes, axes, key * kGatherLoads, true), zero};
  if (af::SymbolicUtils::StaticCheckLe(zero, full_margin) == af::TriBool::kFalse) {
    return gm;
  }
  GatherPipes full{GatherSimtCost(n, bytes, axes, key * kGatherLoads + 1, true), zero};
  if (axes == 1U) {
    const auto &a = gather_model::kShortActive[key];
    full = RouteGather(full.vec, CreateExpr(a[0]) + CreateExpr(a[1]) * n, CreateExpr(a[2]) + CreateExpr(a[3]) * bytes,
                       perf);
  }
  return SelectGatherPipes(full_margin, zero, full, gm, perf);
}

// Elements of one output tile, of the params, of the stride after the gather axis and of the indices.
struct GatherWorkload {
  Expr n;
  Expr elements;
  Expr stride;
  Expr count;
  Expr bytes;
};

// Params elements and the product of the dimensions after the gather axis.
std::optional<std::pair<Expr, Expr>> GatherParamsExtent(const NodeInfo &node) {
  const auto &p = node.gather_node_params;
  const auto &shape = p.params_shape;
  const Expr zero = CreateExpr(0);
  if (p.tmp_buffer_id < 0 || p.axis < 0 || static_cast<size_t>(p.axis) >= shape.size() ||
      !node.gather_tmp_bytes.IsValid() ||
      af::SymbolicUtils::StaticCheckLe(zero, node.gather_tmp_bytes) == af::TriBool::kFalse) {
    return std::nullopt;
  }
  Expr elements = CreateExpr(1);
  Expr stride = CreateExpr(1);
  for (size_t i = 0; i < shape.size(); ++i) {
    if (!shape[i].IsValid()) {
      return std::nullopt;
    }
    elements = elements * shape[i];
    if (i > static_cast<size_t>(p.axis)) {
      stride = stride * shape[i];
    }
  }
  return std::make_pair(elements, stride);
}

int GatherAxisCase(int64_t axis, size_t rank) {
  if (rank == 1U) {
    return kGatherAxisOnly;
  }
  if (axis == 0) {
    return kGatherAxisFirst;
  }
  return static_cast<size_t>(axis) == rank - 1U ? kGatherAxisLast : kGatherAxisMiddle;
}

GatherPipes GatherShortVectorCost(const NodeInfo &node, const GatherWorkload &work, const std::vector<Expr> &dims,
                                  int width, bool wide, int axis_case, const GatherPipes &normal,
                                  PerfOutputInfo &perf) {
  const auto &p = node.gather_node_params;
  const Expr zero = CreateExpr(0);
  const int64_t size = kGatherNarrowElementBytes << width;
  const Expr pack = af::sym::Div(CreateExpr(kGatherPackBytes), CreateExpr(size));
  // Divisibility of the innermost extent also guarantees divisibility of the tile product.
  const Expr remainder = af::sym::Mod(work.stride, pack) + af::sym::Mod(dims.back(), pack);
  const Expr eligible = af::sym::Min(p.params_shape[p.axis] - CreateExpr(kGatherShortVectorMinAxis), zero - remainder);
  if (af::SymbolicUtils::StaticCheckLe(zero, eligible) == af::TriBool::kFalse) {
    return normal;
  }
  const int key = (width * kGatherIndexWidths + axis_case / kGatherAxisGroups) * kGatherLoads + static_cast<int>(wide);
  const Expr full_margin =
      af::sym::Min(CreateExpr(20000) - work.elements,
                   af::sym::Min(node.gather_tmp_bytes - CreateExpr(8193), work.count - CreateExpr(750)));
  const auto packed = GatherPackedCost(work.n, work.bytes, dims.size(), key, full_margin, perf);
  return SelectGatherPipes(eligible, zero, packed, normal, perf);
}

std::optional<GatherPipes> GatherTileCost(const NodeInfo &node, const Expr &n, const std::vector<Expr> &dims, int width,
                                          bool wide, PerfOutputInfo &perf) {
  const auto &p = node.gather_node_params;
  const auto extent = GatherParamsExtent(node);
  if (!extent.has_value()) {
    return std::nullopt;
  }
  const Expr zero = CreateExpr(0);
  const Expr one = CreateExpr(1);
  const int64_t size = kGatherNarrowElementBytes << width;
  const int type = width * kGatherIndexWidths + static_cast<int>(wide);
  const int axis_case = GatherAxisCase(p.axis, p.params_shape.size());
  GatherWorkload work{n, extent->first, extent->second, one, extent->first * CreateExpr(size)};
  const GatherPipes normal{GatherSimtCost(n, work.bytes, dims.size(), type * kGatherAxisCases + axis_case, false),
                           zero};
  if (axis_case == kGatherAxisOnly && dims.size() == 1U) {
    return GatherVregCost(n, work.elements, work.bytes, node.gather_tmp_bytes,
                          type * kGatherSigns + static_cast<int>(p.negative_index_support), normal, perf);
  }
  // The only axis and the last axis both end every tile at the end of the params.
  const bool last = axis_case == kGatherAxisOnly || axis_case == kGatherAxisLast;
  if (last || af::SymbolicUtils::StaticCheckEq(p.inner_stride, one) == af::TriBool::kFalse) {
    return normal;
  }
  for (const auto &index : p.indices_shape) {
    if (!index.IsValid()) {
      return std::nullopt;
    }
    work.count = work.count * index;
  }
  const Expr threshold = CreateExpr(kGatherSimtThreads);
  const auto long_stride = af::SymbolicUtils::StaticCheckLe(threshold, work.stride);
  GatherPipes small = normal;
  if (long_stride != af::TriBool::kTrue && size < kGatherPackBytes) {
    small = GatherShortVectorCost(node, work, dims, width, wide, axis_case, normal, perf);
  }
  GatherPipes large = normal;
  if (long_stride != af::TriBool::kFalse && dims.size() == 1U) {
    large = GatherCopyCost(node, n, normal, width, work.stride, work.count, perf);
  }
  const auto contiguous = SelectGatherPipes(work.stride, threshold, large, small, perf);
  return SelectGatherPipes(zero, af::sym::Abs(p.inner_stride - one), contiguous, normal, perf);
}
}  // namespace

af::Status GatherApiV2(const std::vector<TensorShapeInfo> &inputs, const std::vector<TensorShapeInfo> &outputs,
                       const NodeInfo &node, PerfOutputInfo &perf) {
  GE_ASSERT_TRUE(inputs.size() >= 2U && !outputs.empty());
  const auto &dims = outputs[0].dims;
  const int width = GatherWidth(inputs[0].data_type);
  if (width >= 0 && inputs.size() == 2U && outputs.size() == 1U && !dims.empty() &&
      dims.size() <= kGatherMaxVectorizedAxes && inputs[0].data_type == outputs[0].data_type &&
      (inputs[1].data_type == kInt32 || inputs[1].data_type == kInt64)) {
    Expr n = CreateExpr(1);
    for (const auto &extent : dims) {
      n = n * extent;
    }
    const auto cost = GatherTileCost(node, n, dims, width, inputs[1].data_type == kInt64, perf);
    if (cost.has_value()) {
      const auto emit = [&](PipeType pipe, const Expr &value) {
        if (value != af::sym::kSymbolZero) {
          perf.pipe_res[pipe] = GatherSelect(n, CreateExpr(1), value, CreateExpr(0), perf);
        }
      };
      emit(PipeType::AIV_VEC, cost->vec);
      emit(PipeType::AIV_MTE2, cost->mte2);
      return af::SUCCESS;
    }
  }
  const auto legacy = GetPerfFunc(kGather);
  GE_ASSERT_NOTNULL(legacy);
  return legacy(inputs, outputs, node, perf);
}
}  // namespace att
