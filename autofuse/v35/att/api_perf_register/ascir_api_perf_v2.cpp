/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <algorithm>
#include <optional>
#include <set>
#include "perf_param_v2.h"
#include "v35/att/api_perf_register/gather_api_perf_v2.h"
#include "nddma_model.h"
#include "base/att_const_values.h"
#include "v35/att/api_perf_register/ascir_reduce_api_perf_v2.h"
#include "v35/att/api_perf_register/ascir_rand_api_perf_v2.h"
#include "v35/att/api_perf_register/indirect_load_perf.h"
#include "att/gen_model_info/api_perf_register/soc_perf_config.h"
#include "v35/att/api_perf_register/ascendc_api_perf/broadcast_api_perf_v2.h"
#include "v35/att/api_perf_register/ascendc_api_perf/data_move_api_perf_v2.h"
#include "v35/att/api_perf_register/ascendc_regbase_perf.h"
#include "api_perf_register/api_perf_factory.h"
#include "api_perf_register/ascendc_api_perf.h"
#include "codegen_api_param/codegen_api_param.h"
#include "ascir_ops.h"
#include "indirect_load/indirect_load_template_attrs.h"
namespace att {
namespace {
constexpr int32_t kMaxDmaLen = 4;
constexpr int32_t kMaxNddmaLen = 5;
PerfParamTableV2 perf_param_table_v2;
TilingScheduleConfigTableV2 tiling_schedule_config_table_v2;
ArgReduceTilingScheduleConfigTableV2 arg_reduce_tiling_schedule_config_table_v2;

std::vector<int64_t> GetNddmaVectorizedAxis(const af::AscNodePtr &node) {
  if (node == nullptr || node->outputs().empty()) {
    return {};
  }
  return node->outputs[0].attr.vectorized_axis;
}

std::optional<TensorShapeInfo> GetMergedCompactLoadShape(const TensorShapeInfo &shape, const NodeInfo &node) {
  if (node.is_cv_ub_fusion || shape.data_type != "float32" || shape.data_type_size != sizeof(float) ||
      shape.dims.size() != 2U || shape.repeats.size() <= shape.dims.size()) {
    return std::nullopt;
  }
  const auto api = codegen::CodegenApiParam::TryGetNodeApiParam(node.node_ptr);
  const auto *dma = api == nullptr ? nullptr : std::get_if<codegen::DmaSpecificParams>(&api->specific_params);
  if (dma == nullptr || !dma->data_copy_params.valid || dma->loop_mode_params.valid || !api->outer_loop_axes.empty() ||
      api->template_params.size() < 2U || api->template_params.back() != "AscendC::PaddingMode::Compact") {
    return std::nullopt;
  }
  const auto &copy = dma->data_copy_params;
  const auto equal = [](const Expr &a, const Expr &b) {
    return af::SymbolicUtils::StaticCheckEq(a, b) == af::TriBool::kTrue;
  };
  const auto &row = shape.dims.back();
  if (!equal(copy.block_count.combined_expr, shape.dims.front()) || !equal(copy.block_len.combined_expr, row) ||
      !copy.src_stride.combined_expr.IsValid() || !equal(copy.dst_stride.combined_expr, af::sym::kSymbolZero)) {
    return std::nullopt;
  }
  Expr pitch = row + copy.src_stride.combined_expr;
  pitch.Simplify();
  int64_t pitch_elements = 0;
  const auto &domain = dma_calibration_v2::kLoadMergedCompactPitch;
  if (!pitch.GetConstValue(pitch_elements) || pitch_elements < domain.lower || pitch_elements > domain.upper) {
    return std::nullopt;
  }
  // The stride model needs the row pitch and count in the same axis order as the merged payload.
  TensorShapeInfo physical = shape;
  physical.repeats = shape.dims;
  physical.origin_repeats = shape.dims;
  physical.gm_strides = {pitch, af::sym::kSymbolOne};
  physical.strides = {row, af::sym::kSymbolOne};
  return physical;
}

bool SameDmaExpr(const Expr &lhs, const Expr &rhs) {
  return af::SymbolicUtils::StaticCheckEq(lhs, rhs) == af::TriBool::kTrue;
}

bool IsCompactSingleCopy(const codegen::CodegenApiParam &api, const codegen::DmaSpecificParams &dma) {
  return dma.data_copy_params.valid && !dma.loop_mode_params.valid && api.outer_loop_axes.empty() &&
         api.template_params.size() >= 2U && api.template_params.back() == "AscendC::PaddingMode::Compact";
}

using namespace dma_calibration_v2;

struct CompactLoadCalibration {
  int32_t width;
  Range pitch;
  Range rows;
  Range cores;
  const char *model;
  const char *symbol;
  bool requires_default_hint;
};

constexpr CompactLoadCalibration kCompactLoadCalibrations[] = {
    {1, kLoadCompactScalarPitch, kLoadCompactScalarRows, kLoadCompactScalarCores, "LoadCompactScalarRowPayload",
     "load_compact_scalar_row_node", false},
    {kLoadCompactWidePitchWidth, kLoadCompactWidePitch, kLoadCompactWidePitchRows, kLoadCompactWidePitchCores,
     "LoadCompactWidePitchPayload", "load_compact_wide_pitch_node", false},
    {kAlignedRowElements, kLoadShortRowCompactPitch, kLoadShortRowCompactRows, kLoadReusedCompactCores,
     "LoadCompactShortRowPayload", "load_compact_short_row_node", true},
    {kLoadCompactWidePitchWidth, kLoadPackedRowCompactPitch, kLoadPackedRowCompactRows, kLoadReusedCompactCores,
     "LoadCompactPackedRowPayload", "load_compact_packed_row_node", true},
};

const CompactLoadCalibration *FindCompactLoadCalibration(const codegen::DataCopyBaseParams &copy, const Expr &width,
                                                         const NodeInfo &node) {
  if (!SameDmaExpr(copy.block_len.combined_expr, width) ||
      !SameDmaExpr(copy.dst_stride.combined_expr, af::sym::kSymbolZero) || !copy.block_count.combined_expr.IsValid() ||
      !copy.src_stride.combined_expr.IsValid()) {
    return nullptr;
  }
  Expr pitch = copy.src_stride.combined_expr + width;
  pitch.Simplify();
  int64_t elements = 0;
  if (!pitch.GetConstValue(elements)) {
    return nullptr;
  }
  for (const auto &calibration : kCompactLoadCalibrations) {
    if (elements >= calibration.pitch.lower && elements <= calibration.pitch.upper &&
        elements % calibration.width == 0 && SameDmaExpr(width, CreateExpr(calibration.width)) &&
        (!calibration.requires_default_hint || node.bypass_input_l2 == false)) {
      return &calibration;
    }
  }
  return nullptr;
}

// The descriptor uses nominal block count even while pricing a tail.
af::Status MatchCompactLoadRows(const TensorShapeInfo &shape, const NodeInfo &node,
                                const codegen::DataCopyBaseParams &copy, const Expr &width, bool &matches) {
  matches = SameDmaExpr(copy.block_count.combined_expr, shape.dims.front());
  if (matches || shape.origin_repeats.size() != shape.repeats.size()) {
    return af::SUCCESS;
  }
  auto nominal = shape;
  nominal.repeats = shape.origin_repeats;
  GE_ASSERT_SUCCESS(MergeTensorContinuousDims(node.node_ptr, GetNodeOutTensorName(node.node_ptr, 0), nominal));
  matches = nominal.dims.size() == shape.dims.size() &&
            SameDmaExpr(nominal.dims.front(), copy.block_count.combined_expr) &&
            (nominal.dims.size() != 2U || SameDmaExpr(nominal.dims.back(), width));
  return af::SUCCESS;
}

// Match ordinary Compact Load at the physical descriptor used by codegen.
af::Status SelectCalibratedCompactLoad(const TensorShapeInfo &shape, const NodeInfo &node, PerfOutputInfo &perf) {
  if (node.is_cv_ub_fusion || shape.data_type != "float32" || shape.data_type_size != sizeof(float) ||
      shape.dims.empty() || shape.dims.size() > 2U) {
    return af::SUCCESS;
  }
  const auto api = codegen::CodegenApiParam::TryGetNodeApiParam(node.node_ptr);
  const auto *dma = api == nullptr ? nullptr : std::get_if<codegen::DmaSpecificParams>(&api->specific_params);
  if (dma == nullptr || !IsCompactSingleCopy(*api, *dma)) {
    return af::SUCCESS;
  }
  const auto &zero = af::sym::kSymbolZero;
  const auto &one = af::sym::kSymbolOne;
  const auto &copy = dma->data_copy_params;
  const auto &rows = shape.dims.front();
  const auto &width = shape.dims.size() == 1U ? one : shape.dims.back();
  const auto *calibration = FindCompactLoadCalibration(copy, width, node);
  if (calibration == nullptr) {
    return af::SUCCESS;
  }
  const auto outside = [&](const Expr &value, const Range &range) {
    return af::sym::Max(zero, af::sym::Max(CreateExpr(range.lower) - value, value - CreateExpr(range.upper)));
  };
  const auto row_violation = outside(rows, calibration->rows);
  if (af::SymbolicUtils::StaticCheckGt(row_violation, zero) == af::TriBool::kTrue) {
    return af::SUCCESS;
  }
  const auto violation = row_violation + outside(CreateExpr("block_dim"), calibration->cores);
  if (af::SymbolicUtils::StaticCheckGt(violation, zero) == af::TriBool::kTrue) {
    return af::SUCCESS;
  }
  bool matches_rows = false;
  GE_ASSERT_SUCCESS(MatchCompactLoadRows(shape, node, copy, width, matches_rows));
  if (!matches_rows) {
    return af::SUCCESS;
  }
  Expr fitted;
  GE_ASSERT_SUCCESS(GetPerf({calibration->model, shape.data_type, shape.data_type, {rows, width}, zero}, fitted));
  auto &cycles = perf.pipe_res.at(PipeType::AIV_MTE2);
  const auto result = CreateExpr(calibration->symbol);
  TernaryOp guard(CondType::K_EQ, violation, zero, fitted, cycles);
  guard.SetVariable(result);
  perf.ternary_ops[result] = std::move(guard);
  cycles = result;
  return af::SUCCESS;
}

struct LoopLoadCalibration {
  dma_calibration_v2::Range outer;
  dma_calibration_v2::Range rows;
  dma_calibration_v2::Range width;
  dma_calibration_v2::Range cores;
  const dma_calibration_v2::Range *pitch;
  const char *model;
  const char *symbol;
  bool narrow_alignment;
  bool require_normal_loop;
};

constexpr LoopLoadCalibration kAlignedLoopLoad{kLoadLoopOuter,
                                               kLoadLoopRows,
                                               kLoadLoopWidth,
                                               kLoadLoopCores,
                                               nullptr,
                                               "LoadAlignedLoopPayload",
                                               "load_aligned_loop_payload_node",
                                               false,
                                               false};
constexpr LoopLoadCalibration kNarrowLoopLoad{kLoadLoopOuter,
                                              kLoadNarrowLoopRows,
                                              kLoadNarrowLoopWidth,
                                              kLoadLoopCores,
                                              nullptr,
                                              "LoadNarrowLoopPayload",
                                              "load_narrow_loop_payload_node",
                                              true,
                                              false};
constexpr LoopLoadCalibration kWideLoopLoad{kLoadWideLoopOuter,
                                            kLoadWideLoopRows,
                                            kLoadWideLoopWidth,
                                            kLoadWideLoopCores,
                                            &kLoadWideLoopPitch,
                                            "LoadWideAlignedLoopPayload",
                                            "load_wide_aligned_loop_payload_node",
                                            false,
                                            false};
constexpr LoopLoadCalibration kLongLoopLoad{kLoadLongLoopOuter,
                                            kLoadLongLoopRows,
                                            kLoadLongLoopWidth,
                                            kLoadLongLoopCores,
                                            &kLoadLongLoopPitch,
                                            "LoadLongAlignedLoopPayload",
                                            "load_long_aligned_loop_payload_node",
                                            false,
                                            true};
constexpr LoopLoadCalibration kSparseLoopLoad{kLoadSparseLoopOuter,
                                              kLoadSparseLoopRows,
                                              kLoadSparseLoopWidth,
                                              kLoadSparseLoopCores,
                                              &kLoadSparseLoopPitch,
                                              "LoadSparsePitchLoopPayload",
                                              "load_sparse_pitch_loop_payload_node",
                                              false,
                                              true};

// Keep the raw GM and UB strides of the outer permutation for the LoopMode cost.
bool IsNormalHardwareLoopLoad(const NodeInfo &node) {
  const auto api = codegen::CodegenApiParam::TryGetNodeApiParam(node.node_ptr);
  const auto *dma = api == nullptr ? nullptr : std::get_if<codegen::DmaSpecificParams>(&api->specific_params);
  return dma != nullptr && dma->data_copy_params.valid && dma->loop_mode_params.valid &&
         !api->template_params.empty() && api->template_params.back() == "AscendC::PaddingMode::Normal";
}

// Short FP32 rows in separate GM data blocks, with packed UB planes.
constexpr dma_calibration_v2::Range kLoadCompactLoopFloorOuter{16, 128};
constexpr dma_calibration_v2::Range kLoadCompactLoopFloorRows{10, 48};
constexpr dma_calibration_v2::Range kLoadCompactLoopFloorWidth{1, dma_calibration_v2::kAlignedRowElements};
constexpr dma_calibration_v2::Range kLoadCompactLoopFloorPitch{32, 128};
constexpr int64_t kLoadCompactLoopFloorMinCores = 32;

const codegen::DmaSpecificParams *GetSingleCompactLoadLoop(const codegen::CodegenApiParamPtr &api) {
  const auto *dma = api == nullptr ? nullptr : std::get_if<codegen::DmaSpecificParams>(&api->specific_params);
  if (dma == nullptr || !dma->data_copy_params.valid || !dma->loop_mode_params.valid || api->template_params.empty() ||
      api->template_params.back() != "AscendC::PaddingMode::Compact") {
    return nullptr;
  }
  const auto &loop = dma->loop_mode_params;
  if (loop.loop_sizes.size() != 2U || !SameDmaExpr(loop.loop_sizes.back().combined_expr, af::sym::kSymbolOne) ||
      loop.loop_src_strides.size() != 2U || loop.loop_dst_strides.size() != 2U) {
    return nullptr;
  }
  return dma;
}

// A strided short row still needs one GM data block. The payload-only
// fallback can underprice this when one instruction traverses many such rows.
af::Status SelectCompactLoopLoadFloor(const TensorShapeInfo &shape, const NodeInfo &node, PerfOutputInfo &perf) {
  using namespace dma_calibration_v2;
  // Codegen retains nominal copy geometry until it emits the actual tail sizes.
  if (node.is_cv_ub_fusion || shape.data_type != "float32" || node.bypass_input_l2 == true ||
      shape.repeats != shape.origin_repeats) {
    return af::SUCCESS;
  }
  const auto api = codegen::CodegenApiParam::TryGetNodeApiParam(node.node_ptr);
  const auto *dma = GetSingleCompactLoadLoop(api);
  if (dma == nullptr) {
    return af::SUCCESS;
  }
  const auto &copy = dma->data_copy_params;
  const auto &loop = dma->loop_mode_params;
  const auto &outer = loop.loop_sizes.front().combined_expr;
  const auto &rows = copy.block_count.combined_expr;
  const auto &width = copy.block_len.combined_expr;
  const auto &inner_pitch = copy.src_stride.combined_expr + width;
  const auto &outer_pitch = loop.loop_src_strides.front().combined_expr;
  const auto &ub_pitch = loop.loop_dst_strides.front().combined_expr;
  const auto &zero = af::sym::kSymbolZero;
  const auto block_elements = CreateExpr(kAlignedRowElements);
  const auto packed_pitch = block_elements * af::sym::Ceiling(af::sym::Div(rows * width, block_elements));
  const auto block_dim = CreateExpr("block_dim");
  const auto outside = [&](const Expr &value, const Range &range) {
    return af::sym::Max(zero, af::sym::Max(CreateExpr(range.lower) - value, value - CreateExpr(range.upper)));
  };
  Expr violation = zero;
  for (const auto &part : {outside(outer, kLoadCompactLoopFloorOuter), outside(rows, kLoadCompactLoopFloorRows),
                           outside(width, kLoadCompactLoopFloorWidth), outside(inner_pitch, kLoadCompactLoopFloorPitch),
                           af::sym::Max(zero, CreateExpr(kLoadCompactLoopFloorMinCores) - block_dim),
                           af::sym::Max(zero, rows * inner_pitch - outer_pitch),
                           af::sym::Abs(copy.dst_stride.combined_expr), af::sym::Abs(ub_pitch - packed_pitch)}) {
    if (af::SymbolicUtils::StaticCheckGt(part, zero) == af::TriBool::kTrue) {
      return af::SUCCESS;
    }
    violation = violation + part;
  }
  Expr floor;
  GE_ASSERT_SUCCESS(GetPerf(
      {kMoveGmToUb + "SmallBlk", shape.data_type, shape.data_type, {outer * rows, block_elements}, zero}, floor));
  auto &mte2 = perf.pipe_res.at(PipeType::AIV_MTE2);
  const auto result = CreateExpr("load_compact_loop_floor_node");
  TernaryOp guard(CondType::K_EQ, violation, zero, af::sym::Max(mte2, floor), mte2);
  guard.SetVariable(result);
  perf.ternary_ops[result] = std::move(guard);
  mte2 = result;
  return af::SUCCESS;
}

af::Status SelectAlignedLoopLoad(const TensorShapeInfo &shape, const NodeInfo &node, PerfOutputInfo &perf,
                                 const LoopLoadCalibration &calibration) {
  if (node.is_cv_ub_fusion || shape.data_type != "float32" || shape.data_type_size != sizeof(float) ||
      shape.repeats.size() != 3U || shape.gm_strides.size() != 3U || shape.strides.size() != 3U) {
    return af::SUCCESS;
  }
  if (calibration.require_normal_loop && !IsNormalHardwareLoopLoad(node)) {
    return af::SUCCESS;
  }
  const auto &zero = af::sym::kSymbolZero;
  const auto &one = af::sym::kSymbolOne;
  const Expr &m = shape.repeats[0];
  const Expr &n = shape.repeats[1];
  const Expr &width = shape.repeats[2];
  const Expr cores = CreateExpr("block_dim");
  const auto outside = [&](const Expr &value, const Range &range) {
    return af::sym::Max(zero, af::sym::Max(CreateExpr(range.lower) - value, value - CreateExpr(range.upper)));
  };
  // GM [W, pitch, 1], UB [(N+p)*W, W, 1]. The wide row
  // measurements use p=0 and allow a gap between GM row groups.
  const Expr outer_gap = shape.strides[0] - n * width;
  const Expr &pitch = shape.gm_strides[1];
  const auto alignment =
      CreateExpr(calibration.narrow_alignment ? kLoadNarrowLoopWidth.lower
                                              : tiling_schedule_config_table_v2.GetCacheLineSize() / sizeof(float));
  const Expr pitch_violation = calibration.pitch != nullptr
                                   ? outside(pitch, *calibration.pitch) + af::sym::Max(zero, m * width - pitch) +
                                         af::sym::Abs(af::sym::Mod(pitch, alignment))
                                   : af::sym::Abs(pitch - m * width);
  Expr violation = zero;
  for (const auto &part :
       {outside(m, calibration.outer), outside(n, calibration.rows), outside(width, calibration.width),
        outside(cores, calibration.cores), af::sym::Abs(af::sym::Mod(width, alignment)),
        af::sym::Abs(shape.gm_strides[0] - width), pitch_violation, af::sym::Abs(shape.gm_strides[2] - one),
        af::sym::Abs(shape.strides[1] - width), af::sym::Abs(shape.strides[2] - one),
        calibration.pitch != nullptr ? af::sym::Abs(outer_gap)
                                     : af::sym::Min(af::sym::Abs(outer_gap), af::sym::Abs(outer_gap - width))}) {
    if (af::SymbolicUtils::StaticCheckGt(part, zero) == af::TriBool::kTrue) {
      return af::SUCCESS;
    }
    violation = violation + part;
  }
  Expr fitted;
  GE_ASSERT_SUCCESS(GetPerf({calibration.model, shape.data_type, shape.data_type, shape.repeats, zero}, fitted));
  const Expr result = CreateExpr(calibration.symbol);
  TernaryOp guard(CondType::K_EQ, violation, zero, fitted, perf.pipe_res.at(PipeType::AIV_MTE2));
  guard.SetVariable(result);
  perf.ternary_ops[result] = std::move(guard);
  perf.pipe_res[PipeType::AIV_MTE2] = result;
  return af::SUCCESS;
}

bool HasDirectStoreConsumer(const af::AscNodePtr &node) {
  constexpr int32_t kDoubleBufferCount = 2;
  if (node == nullptr || node->outputs().size() != 1U) {
    return false;
  }
  const auto &tensor = node->outputs[0];
  if (tensor.attr.mem.alloc_type != af::AllocType::kAllocTypeQueue ||
      tensor.attr.mem.position != af::Position::kPositionVecIn || tensor.attr.que.id == af::kIdNone ||
      tensor.attr.que.buf_num != kDoubleBufferCount) {
    return false;
  }
  const auto peers = node->GetOutDataNodes();
  return peers.size() == 1U && (*peers.begin())->GetType() == kStore;
}

std::vector<bool> GetNddmaTileInner(const NodeInfo &node, const TensorShapeInfo &shape_info) {
  std::vector<bool> tile_inner;
  if (!node.outputs.empty() && node.outputs[0] != nullptr &&
      node.outputs[0]->dim_info.size() == shape_info.repeats.size()) {
    tile_inner.reserve(node.outputs[0]->dim_info.size());
    for (const auto *axis : node.outputs[0]->dim_info) {
      tile_inner.push_back(axis != nullptr && axis->axis_type == AxisPosition::INNER && !axis->is_bind_multi_core);
    }
  }
  return tile_inner;
}

bool HasPackedShortMergedRows(const TensorShapeInfo &shape) {
  constexpr uint64_t kMinGmRowPitch = 120U;
  constexpr uint64_t kMaxGmRowPitch = 168U;
  constexpr int32_t kPackedLaneCount = 3;
  const auto &gm = shape.gm_strides;
  const auto &ub = shape.strides;
  const auto &repeats = shape.repeats;
  const auto &rows = shape.dims.front();
  const auto &width = shape.dims.back();
  const auto &one = af::sym::kSymbolOne;
  uint64_t pitch = 0;
  if (!gm[1].GetConstValue(pitch) || pitch < kMinGmRowPitch || pitch > kMaxGmRowPitch || !repeats[1].IsConstExpr() ||
      !SameDmaExpr(repeats[3], CreateExpr(kPackedLaneCount)) || !SameDmaExpr(gm[3], one) ||
      !SameDmaExpr(gm[2], repeats[3]) || !SameDmaExpr(gm[0], gm[1] * repeats[1]) || !SameDmaExpr(ub[3], one) ||
      !SameDmaExpr(ub[2], repeats[3]) || !SameDmaExpr(ub[1], width) || !SameDmaExpr(ub[0], width * repeats[1]) ||
      !SameDmaExpr(rows, repeats[0] * repeats[1]) || !SameDmaExpr(width, repeats[2] * repeats[3])) {
    return false;
  }
  return true;
}

// Both GM and UB merge the same two pairs. Read the row pitch from the
// preceding physical axis, not the stride inside the merged row.
af::Status SelectManyShortFp32CompactLoad(const TensorShapeInfo &shape, const NodeInfo &node, PerfOutputInfo &perf) {
  if (node.is_cv_ub_fusion || shape.data_type != "float32" || shape.data_type_size != sizeof(float) ||
      shape.dims.size() != 2U || shape.repeats.size() != 4U || shape.gm_strides.size() != 4U ||
      shape.strides.size() != 4U) {
    return af::SUCCESS;
  }
  if (!HasPackedShortMergedRows(shape)) {
    return af::SUCCESS;
  }
  const auto &gm = shape.gm_strides;
  const auto &rows = shape.dims.front();
  const auto &width = shape.dims.back();
  const auto &zero = af::sym::kSymbolZero;
  const auto outside = [&](const Expr &value, int32_t lo, int32_t hi) {
    return af::sym::Max(zero, af::sym::Max(CreateExpr(lo) - value, value - CreateExpr(hi)));
  };
  const auto block_dim = CreateExpr("block_dim");
  const Expr violation = outside(rows, 512, 4992) + outside(width, 2, 4) + outside(block_dim, 1, 56);
  if (af::SymbolicUtils::StaticCheckGt(violation, zero) == af::TriBool::kTrue) {
    return af::SUCCESS;
  }
  Expr payload;
  GE_ASSERT_SUCCESS(GetPerf({kMoveGmToUb + "SmallBlk", shape.data_type, shape.data_type, shape.dims, zero}, payload));
  const auto stride_bytes = af::sym::Min(CreateExpr(4096), (gm[1] - width) * CreateExpr(sizeof(float)));
  const auto stride = rows * stride_bytes *
                      (CreateExpr(dma_calibration_v2::kManyShortCompactStrideBase) +
                       CreateExpr(dma_calibration_v2::kManyShortCompactStridePerCore) * block_dim);
  auto &mte2 = perf.pipe_res.at(PipeType::AIV_MTE2);
  Expr value = CreateExpr("LoadManyShortFp32Compact_dma_node");
  TernaryOp select(CondType::K_EQ, violation, zero, payload + stride, mte2);
  select.SetVariable(value);
  perf.ternary_ops[value] = std::move(select);
  mte2 = value;
  return af::SUCCESS;
}

bool GetCompactHardwareLoopPitch(const TensorShapeInfo &shape, uint64_t &gm_inner) {
  constexpr uint64_t kMinGmInnerPitch = 8192U;
  constexpr uint64_t kMaxGmInnerPitch = 9216U;
  constexpr uint64_t kMinGmPitchRatio = 96U;
  constexpr uint64_t kMaxGmPitchRatio = 104U;
  const auto rank = shape.repeats.size();
  const auto &gm = shape.gm_strides;
  const auto &ub = shape.strides;
  const auto &repeats = shape.repeats;
  const auto &one = af::sym::kSymbolOne;
  const auto &width = shape.dims[2];
  const auto &outer = repeats[0];
  const auto &rows = repeats[1];
  uint64_t gm_outer = 0;
  if (!gm[0].GetConstValue(gm_outer) || !gm[1].GetConstValue(gm_inner) || gm_inner == 0U) {
    return false;
  }
  if (gm_inner < kMinGmInnerPitch || gm_inner > kMaxGmInnerPitch || gm_outer % gm_inner != 0 ||
      gm_outer / gm_inner < kMinGmPitchRatio || gm_outer / gm_inner > kMaxGmPitchRatio ||
      !SameDmaExpr(gm.back(), one) || !SameDmaExpr(ub.back(), one) || !SameDmaExpr(shape.dims[0], outer) ||
      !SameDmaExpr(shape.dims[1], rows)) {
    return false;
  }
  if (rank == 4U && (!SameDmaExpr(gm[2], repeats[3]) || !SameDmaExpr(ub[2], repeats[3]) ||
                     !SameDmaExpr(width, repeats[2] * repeats[3]))) {
    return false;
  }
  return true;
}

af::Status SelectFp32CompactHardwareLoopLoad(const TensorShapeInfo &shape, const NodeInfo &node, PerfOutputInfo &perf) {
  const size_t rank = shape.repeats.size();
  if (node.is_cv_ub_fusion || shape.data_type != "float32" || (rank != 3U && rank != 4U) || shape.dims.size() != 3U ||
      shape.gm_strides.size() != rank || shape.strides.size() != rank) {
    return af::SUCCESS;
  }
  const auto &ub = shape.strides;
  const auto &repeats = shape.repeats;
  const auto &width = shape.dims[2];
  const auto &outer = repeats[0];
  const auto &rows = repeats[1];
  const auto &zero = af::sym::kSymbolZero;
  uint64_t gm_inner = 0;
  if (!GetCompactHardwareLoopPitch(shape, gm_inner)) {
    return af::SUCCESS;
  }
  const auto outside = [&](const Expr &x, int32_t lo, int32_t hi) {
    return af::sym::Max(zero, af::sym::Max(CreateExpr(lo) - x, x - CreateExpr(hi)));
  };
  const auto alignment = CreateExpr(8);
  const auto plane = alignment * af::sym::Ceiling(af::sym::Div(rows * width, alignment));
  const auto violation = outside(outer, 24, 34) + outside(rows, 4, 8) + outside(width, 36, 43) +
                         outside(CreateExpr("block_dim"), 48, 56) + af::sym::Abs(ub[0] - plane) +
                         af::sym::Abs(ub[1] - width);
  if (af::SymbolicUtils::StaticCheckGt(violation, zero) == af::TriBool::kTrue) {
    return af::SUCCESS;
  }
  Expr payload;
  GE_ASSERT_SUCCESS(GetPerf({kMoveGmToUb, shape.data_type, shape.data_type, shape.dims, zero}, payload));
  constexpr double kRowStride = 0.0014523647805489179;
  const auto gap = af::sym::Min(CreateExpr(4096), (CreateExpr(gm_inner) - width) * CreateExpr(sizeof(float)));
  auto &mte2 = perf.pipe_res.at(PipeType::AIV_MTE2);
  Expr result = CreateExpr("load_fp32_compact_hw_loop");
  TernaryOp guard(CondType::K_EQ, violation, zero, payload + outer * rows * gap * CreateExpr(kRowStride), mte2);
  guard.SetVariable(result);
  perf.ternary_ops[result] = std::move(guard);
  mte2 = result;
  return af::SUCCESS;
}

bool IsNarrowCompactStore(const codegen::CodegenApiParamPtr &store, const Expr &rows, const Expr &width) {
  const auto *store_dma = store == nullptr ? nullptr : std::get_if<codegen::DmaSpecificParams>(&store->specific_params);
  if (store_dma == nullptr || !IsCompactSingleCopy(*store, *store_dma) || store->template_params.front() != "uint8_t" ||
      !SameDmaExpr(store_dma->data_copy_params.block_count.combined_expr, width) ||
      !SameDmaExpr(store_dma->data_copy_params.block_len.combined_expr, rows)) {
    return false;
  }
  return true;
}

// Scope the calibrated read to a single-input transpose with a compact,
// narrower writeback. Equal-width read/write streams share a different
// memory traffic budget and keep the legacy estimate.
bool HasSingleNarrowCompactStore(const af::AscNodePtr &load, const Expr &rows, const Expr &width) {
  const auto graph = load->GetOwnerComputeGraph();
  if (graph == nullptr) {
    return false;
  }
  bool has_narrow_store = false;
  for (const auto &other : graph->GetAllNodes()) {
    if (other.get() != load.get() && (other->GetType() == kLoad || other->GetType() == kNddma)) {
      return false;
    }
    if (other->GetType() != kStore) {
      continue;
    }
    const auto store = codegen::CodegenApiParam::TryGetNodeApiParam(std::dynamic_pointer_cast<af::AscNode>(other));
    if (has_narrow_store || !IsNarrowCompactStore(store, rows, width)) {
      return false;
    }
    has_narrow_store = true;
  }
  return has_narrow_store;
}

af::Status SelectPackedShortRowLoad(const TensorShapeInfo &shape, const NodeInfo &node, PerfOutputInfo &perf) {
  if (node.is_cv_ub_fusion || shape.data_type != "float16" || shape.repeats.size() != 2U ||
      shape.strides.size() != 2U || shape.gm_strides.size() != 2U) {
    return af::SUCCESS;
  }
  const auto &zero = af::sym::kSymbolZero;
  const auto &one = af::sym::kSymbolOne;
  const auto &rows = shape.repeats[0];
  const auto &width = shape.repeats[1];
  uint64_t pitch = 0;
  if (!shape.gm_strides[0].GetConstValue(pitch) || pitch < 12000U || pitch > 15616U ||
      !SameDmaExpr(shape.gm_strides[1], one) || !SameDmaExpr(shape.strides[1], one)) {
    return af::SUCCESS;
  }
  const auto api = codegen::CodegenApiParam::TryGetNodeApiParam(node.node_ptr);
  const auto *dma = api == nullptr ? nullptr : std::get_if<codegen::DmaSpecificParams>(&api->specific_params);
  if (dma == nullptr || !IsCompactSingleCopy(*api, *dma) ||
      !SameDmaExpr(dma->data_copy_params.block_count.combined_expr, rows) ||
      !SameDmaExpr(dma->data_copy_params.block_len.combined_expr, width)) {
    return af::SUCCESS;
  }
  if (!HasSingleNarrowCompactStore(node.node_ptr, rows, width)) {
    return af::SUCCESS;
  }
  const auto outside = [&](const Expr &x, int32_t lo, int32_t hi) {
    return af::sym::Max(zero, af::sym::Max(CreateExpr(lo) - x, x - CreateExpr(hi)));
  };
  const auto violation = outside(rows, 96, 136) + outside(width, 32, 48) + outside(CreateExpr("block_dim"), 48, 56) +
                         af::sym::Abs(shape.strides[0] - width);
  if (af::SymbolicUtils::StaticCheckGt(violation, zero) == af::TriBool::kTrue) {
    return af::SUCCESS;
  }
  Expr payload;
  GE_ASSERT_SUCCESS(GetPerf({kMoveGmToUb, shape.data_type, shape.data_type, {rows, width}, zero}, payload));
  auto &mte2 = perf.pipe_res.at(PipeType::AIV_MTE2);
  Expr value = CreateExpr("load_packed_short_row");
  TernaryOp select(CondType::K_EQ, violation, zero, payload, mte2);
  select.SetVariable(value);
  perf.ternary_ops[value] = std::move(select);
  mte2 = value;
  return af::SUCCESS;
}

bool HasFoldableStoreTrailingAxis(const NodeInfo &node, const TensorShapeInfo &shape, size_t rank) {
  const auto *axis = node.outputs[0]->dim_info.back();
  if (axis == nullptr || (axis->axis_type == AxisPosition::INNER && !axis->is_bind_multi_core)) {
    return false;
  }

  const auto &one = af::sym::kSymbolOne;
  const auto &inner = shape.repeats.back();
  const size_t fold = rank - 2U;
  if (!inner.IsConstExpr() || af::SymbolicUtils::StaticCheckGt(inner, one) != af::TriBool::kTrue ||
      !SameDmaExpr(shape.origin_repeats.back(), inner) || !SameDmaExpr(shape.gm_strides[fold], inner) ||
      !SameDmaExpr(shape.strides[fold], inner) || !SameDmaExpr(shape.gm_strides.back(), one) ||
      !SameDmaExpr(shape.strides.back(), one) || !SameDmaExpr(shape.dims.back(), shape.repeats[fold] * inner)) {
    return false;
  }
  for (size_t i = 0; i < fold; ++i) {
    if (!SameDmaExpr(shape.dims[i], shape.repeats[i])) {
      return false;
    }
  }

  return true;
}

// Return a descriptor only for a shared, Codegen-compatible trailing-axis merge.
std::optional<TensorShapeInfo> FoldStoreInnermostAxis(const NodeInfo &node, const TensorShapeInfo &shape) {
  const size_t rank = shape.repeats.size();
  if (node.is_cv_ub_fusion || (rank != 3U && rank != 4U) || shape.dims.size() != rank - 1U ||
      shape.origin_repeats.size() != rank || shape.gm_strides.size() != rank || shape.strides.size() != rank ||
      node.outputs.empty() || node.outputs[0] == nullptr || node.outputs[0]->dim_info.size() != rank) {
    return std::nullopt;
  }
  if (!HasFoldableStoreTrailingAxis(node, shape, rank)) {
    return std::nullopt;
  }
  const size_t fold = rank - 2U;

  auto folded = shape;
  folded.repeats = shape.dims;
  folded.origin_repeats[fold] = shape.origin_repeats[fold] * shape.origin_repeats.back();
  folded.origin_repeats.pop_back();
  folded.gm_strides.erase(folded.gm_strides.begin() + fold);
  folded.strides.erase(folded.strides.begin() + fold);
  return folded;
}

// Re-price only the measured FP16 long hardware-loop geometry. Other Store
// costs retain the existing interpretation until their descriptors are validated.
bool UseFoldedStoreStride(const TensorShapeInfo &shape) {
  using namespace dma_calibration_v2;
  if (shape.data_type != "float16" || shape.repeats.size() != 3U) {
    return false;
  }
  const auto in_range = [](const Expr &value, const Range &range) {
    return af::SymbolicUtils::StaticCheckGe(value, CreateExpr(range.lower)) == af::TriBool::kTrue &&
           af::SymbolicUtils::StaticCheckLe(value, CreateExpr(range.upper)) == af::TriBool::kTrue;
  };
  return in_range(shape.repeats[0], kFoldedStoreLongLoopOuter) &&
         in_range(shape.gm_strides[1], kFoldedStoreLongLoopGmRowPitch);
}

// A short-row Compact Store retains one hardware loop when the GM rows are strided
// and the UB outer pitch keeps the outer axis separate.
af::Status SelectCompactLoopStore(const TensorShapeInfo &shape, const NodeInfo &node, PerfOutputInfo &perf) {
  using namespace dma_calibration_v2;
  if (node.is_cv_ub_fusion || shape.data_type != "float16" || shape.data_type_size != kCompactStoreElementBytes ||
      shape.repeats.size() != 3U || shape.dims.size() != 3U || shape.gm_strides.size() != 3U ||
      shape.strides.size() != 3U) {
    return af::SUCCESS;
  }
  const auto &zero = af::sym::kSymbolZero;
  const auto &one = af::sym::kSymbolOne;
  const auto &outer = shape.repeats[0];
  const auto &rows = shape.repeats[1];
  const auto &width = shape.repeats[2];
  // A compile-time unit row is removed by Codegen before selecting LoopMode.
  if (af::SymbolicUtils::StaticCheckEq(rows, one) == af::TriBool::kTrue) {
    return af::SUCCESS;
  }
  const auto outside = [&](const Expr &value, const Range &range) {
    return af::sym::Max(zero, af::sym::Max(CreateExpr(range.lower) - value, value - CreateExpr(range.upper)));
  };
  const auto ub_pitch = CreateExpr(kCompactStoreUbAlignment);
  Expr violation = zero;
  for (const auto &part : {af::sym::Abs(outer - CreateExpr(kCompactStoreOuter)), outside(rows, kCompactStoreRows),
                           outside(width, kCompactStoreWidth), outside(CreateExpr("block_dim"), kCompactStoreCores),
                           af::sym::Abs(shape.gm_strides[0] - CreateExpr(kCompactStoreGmLoopPitch)),
                           af::sym::Abs(shape.gm_strides[1] - CreateExpr(kCompactStoreGmRowPitch)),
                           af::sym::Max(zero, rows * width + one - ub_pitch),
                           af::sym::Abs(shape.gm_strides.back() - one), af::sym::Abs(shape.strides[1] - width),
                           af::sym::Abs(shape.strides.back() - one), af::sym::Abs(shape.strides[0] - ub_pitch)}) {
    if (af::SymbolicUtils::StaticCheckGt(part, zero) == af::TriBool::kTrue) {
      return af::SUCCESS;
    }
    violation = violation + part;
  }
  Expr fitted;
  GE_ASSERT_SUCCESS(GetPerf({"StoreCompactLoopShortRows", shape.data_type, shape.data_type, {rows}, zero}, fitted));
  Expr single_row;
  GE_ASSERT_SUCCESS(GetPerf({"StoreCompactLoopSingleRow", shape.data_type, shape.data_type, {one}, zero}, single_row));
  const auto compact = CreateExpr("store_compact_loop_per_call");
  TernaryOp row_guard(CondType::K_EQ, rows, one, single_row, fitted);
  row_guard.SetVariable(compact);
  perf.ternary_ops[compact] = std::move(row_guard);
  const auto result = CreateExpr("store_compact_loop_short_rows");
  TernaryOp guard(CondType::K_EQ, violation, zero, compact, perf.pipe_res.at(PipeType::AIV_MTE3));
  guard.SetVariable(result);
  perf.ternary_ops[result] = std::move(guard);
  perf.pipe_res[PipeType::AIV_MTE3] = result;
  return af::SUCCESS;
}

constexpr size_t kAdjacentSliceStoreCount = 4U;

bool MatchesAdjacentSliceStoreCopy(const af::AscNodePtr &store, const codegen::CodegenApiParam &candidate,
                                   const af::AscNodePtr &owner, const codegen::CodegenApiParam &api,
                                   const codegen::DmaSpecificParams &reference, const NodeDetail &dma) {
  const auto *copy = std::get_if<codegen::DmaSpecificParams>(&candidate.specific_params);
  const auto &width = dma.input_dims.back();
  const auto &zero = af::sym::kSymbolZero;
  if (copy == nullptr || !copy->data_copy_params.valid || copy->loop_mode_params.valid ||
      !candidate.outer_loop_axes.empty() || candidate.template_params != api.template_params ||
      candidate.template_params.back() != "AscendC::PaddingMode::Compact" ||
      store->attr.sched.loop_axis != owner->attr.sched.loop_axis ||
      store->attr.sched.exec_condition != af::ExecuteCondition::kNoCache ||
      !SameDmaExpr(copy->data_copy_params.block_count.combined_expr,
                   reference.data_copy_params.block_count.combined_expr) ||
      !SameDmaExpr(copy->data_copy_params.block_len.combined_expr, width) ||
      !SameDmaExpr(copy->data_copy_params.src_stride.combined_expr, zero) ||
      !SameDmaExpr(copy->data_copy_params.dst_stride.combined_expr, dma.gm_stride)) {
    return false;
  }
  return true;
}

bool InsertAdjacentSliceStoreOffset(const af::AscNodePtr &store, std::set<int64_t> &offsets) {
  Expr offset = af::sym::kSymbolZero;
  auto *attr = store->attr.ir_attr == nullptr
                   ? nullptr
                   : store->attr.ir_attr->DownCastTo<af::ascir_op::Store::AscStoreIrAttrDef>();
  if (attr != nullptr) {
    (void)attr->GetOffset(offset);
  }
  int64_t offset_value = 0;
  return offset.GetConstValue(offset_value) && offsets.insert(offset_value).second;
}

bool HasAdjacentSliceStoreOffsets(const af::ComputeGraphPtr &graph, const af::AscNodePtr &owner,
                                  const codegen::CodegenApiParam &api, const codegen::DmaSpecificParams &reference,
                                  const NodeDetail &dma, int64_t width_value) {
  std::set<int64_t> offsets;
  for (const auto &member : graph->GetAllNodes()) {
    if (member->GetType() != kStore) {
      continue;
    }
    const auto store = std::dynamic_pointer_cast<af::AscNode>(member);
    const auto candidate = store == nullptr ? nullptr : codegen::CodegenApiParam::TryGetNodeApiParam(store);
    if (candidate == nullptr || candidate->output_params.size() != 1U) {
      return false;
    }
    if (candidate->output_params[0].name != api.output_params[0].name) {
      continue;
    }
    if (!MatchesAdjacentSliceStoreCopy(store, *candidate, owner, api, reference, dma) ||
        !InsertAdjacentSliceStoreOffset(store, offsets)) {
      return false;
    }
  }
  if (offsets.size() != kAdjacentSliceStoreCount || *offsets.begin() != 0) {
    return false;
  }
  return std::adjacent_find(offsets.begin(), offsets.end(), [width_value](int64_t left, int64_t right) {
           return right - left != width_value;
         }) == offsets.end();
}

af::Status SelectAdjacentSliceStore(const NodeDetail &dma, const NodeInfo &node, PerfOutputInfo &perf) {
  constexpr int32_t kBurstElements = 32;
  const auto &owner = node.node_ptr;
  if (node.is_cv_ub_fusion || owner == nullptr || dma.output_dtype[0] != "float32" || dma.input_dims.size() != 2U ||
      !dma.vectorized_shape.empty()) {
    return af::SUCCESS;
  }
  const auto &rows = dma.input_dims.front();
  const auto &width = dma.input_dims.back();
  const auto &zero = af::sym::kSymbolZero;
  if (!width.IsConstExpr() || !SameDmaExpr(dma.gm_stride, width * CreateExpr(kAdjacentSliceStoreCount - 1U)) ||
      !SameDmaExpr(dma.ub_stride, zero) || !SameDmaExpr(af::sym::Mod(width, CreateExpr(kBurstElements)), zero)) {
    return af::SUCCESS;
  }
  const auto api = codegen::CodegenApiParam::TryGetNodeApiParam(owner);
  const auto graph = owner->GetOwnerComputeGraph();
  if (api == nullptr || api->output_params.size() != 1U || api->template_params.size() < 2U || graph == nullptr) {
    return af::SUCCESS;
  }
  const auto *reference = std::get_if<codegen::DmaSpecificParams>(&api->specific_params);
  if (reference == nullptr || !reference->data_copy_params.valid) {
    return af::SUCCESS;
  }

  int64_t width_value = 0;
  GE_ASSERT_TRUE(width.GetConstValue(width_value) && width_value > 0);
  if (!HasAdjacentSliceStoreOffsets(graph, owner, *api, *reference, dma, width_value)) {
    return af::SUCCESS;
  }

  // Charge each adjacent slice its share of the whole writeback measurement.
  const auto outside = [&](const Expr &value, int32_t lo, int32_t hi) {
    return af::sym::Max(zero, af::sym::Max(CreateExpr(lo) - value, value - CreateExpr(hi)));
  };
  const auto violation = outside(rows, 12, 48) + outside(width, 64, 128) + outside(CreateExpr("block_dim"), 8, 32);
  Expr fitted;
  GE_ASSERT_SUCCESS(GetPerf({"StoreAdjacentSlicesPayload", "float32", "float32", {rows, width}, zero}, fitted));
  const auto result = CreateExpr("store_adjacent_slices_payload");
  auto &cycles = perf.pipe_res.at(PipeType::AIV_MTE3);
  TernaryOp guard(CondType::K_EQ, violation, zero, fitted, cycles);
  guard.SetVariable(result);
  perf.ternary_ops[result] = std::move(guard);
  cycles = result;
  return af::SUCCESS;
}

bool HasStaticNddmaReadSource(const af::AscNodePtr &read) {
  if (read == nullptr || read->outputs().size() != 1U || read->GetInDataNodesSize() != 1U) {
    return false;
  }
  const auto source = std::dynamic_pointer_cast<af::AscNode>(*read->GetInDataNodes().begin());
  if (source == nullptr || source->GetType() != kData || source->outputs().size() != 1U) {
    return false;
  }
  const auto &source_dims = source->outputs[0].attr.repeats;
  if (source_dims.empty() ||
      !std::all_of(source_dims.begin(), source_dims.end(), [](const Expr &dim) { return dim.IsConstExpr(); })) {
    return false;
  }
  return true;
}

bool MatchesNddmaReadGroupLayout(const af::AscNodePtr &read, const af::AscNodePtr &node) {
  const auto &layout = node->outputs[0].attr;
  const auto &sched = node->attr.sched;
  // ASCIR records the planned queue depth and buffer count. The queue
  // template argument emitted by Codegen is a separate property.
  constexpr int64_t kDoubleBufferedDepth = 2;
  const auto &output = read->outputs[0].attr;
  const auto &read_sched = read->attr.sched;
  if (output.axis != layout.axis || output.vectorized_axis != layout.vectorized_axis ||
      output.repeats != layout.repeats || output.strides != layout.strides ||
      output.mem.alloc_type != af::AllocType::kAllocTypeQueue || output.que.depth != kDoubleBufferedDepth ||
      output.que.buf_num != kDoubleBufferedDepth || read_sched.axis != sched.axis ||
      read_sched.loop_axis != sched.loop_axis || read_sched.exec_condition != af::ExecuteCondition::kNoCache) {
    return false;
  }
  return true;
}

bool HasStaticNddmaReadGroup(const af::AscNodePtr &node) {
  const auto graph = node->GetOwnerComputeGraph();
  if (graph == nullptr || node->outputs().size() != 1U) {
    return false;
  }
  size_t fp32_count = 0U;
  size_t byte_count = 0U;
  for (const auto &member : graph->GetAllNodes()) {
    if (member->GetType() == kLoad) {
      return false;
    }
    if (member->GetType() != kNddma) {
      continue;
    }
    const auto read = std::dynamic_pointer_cast<af::AscNode>(member);
    if (!HasStaticNddmaReadSource(read) || !MatchesNddmaReadGroupLayout(read, node)) {
      return false;
    }
    const auto &output = read->outputs[0].attr;
    const auto dtype = static_cast<af::DataType>(output.dtype);
    fp32_count += static_cast<size_t>(dtype == af::DT_FLOAT);
    byte_count += static_cast<size_t>(dtype == af::DT_UINT8);
    if (dtype != af::DT_FLOAT && dtype != af::DT_UINT8) {
      return false;
    }
  }
  return fp32_count == 2U && byte_count == 1U;
}

void ApplyWideNddmaReadGroupBound(const NddmaDescriptorInfo &descriptor, const TensorShapeInfo &shape,
                                  const NodeInfo &node, NddmaModelResult &result) {
  constexpr uint64_t kLanes = 32U;
  constexpr uint64_t kFp32Bytes = sizeof(float);
  constexpr uint64_t kBytesPerLane = 2U * kFp32Bytes + 1U;
  constexpr uint64_t kMinPitchBytes = 6319104U;
  constexpr uint64_t kMaxPitchBytes = 7555072U;
  constexpr uint64_t kPitchSplitBytes = 7110656U;
  constexpr double kLowerPitchCyclesPerRow = 59215.03125 / 256.0;
  constexpr double kUpperPitchCyclesPerRow = 25672.84766612026 / 256.0;
  if (node.node_ptr == nullptr || (shape.data_type != "float32" && shape.data_type != "uint8") ||
      descriptor.output_dims.size() != 2U ||
      af::SymbolicUtils::StaticCheckEq(descriptor.input_strides[0], af::sym::kSymbolOne) != af::TriBool::kTrue ||
      af::SymbolicUtils::StaticCheckEq(descriptor.output_strides[1], af::sym::kSymbolOne) != af::TriBool::kTrue) {
    return;
  }
  uint64_t pitch = 0;
  if (!descriptor.input_strides[1].GetConstValue(pitch) || pitch < kMinPitchBytes / kFp32Bytes ||
      pitch > kMaxPitchBytes / kFp32Bytes) {
    return;
  }
  const auto lanes = CreateExpr(kLanes);
  const auto &width = descriptor.output_dims[1];
  const auto width_match = af::SymbolicUtils::StaticCheckEq(width, lanes);
  const auto stride_match = af::SymbolicUtils::StaticCheckEq(descriptor.output_strides[0], lanes);
  if (width_match == af::TriBool::kFalse || stride_match == af::TriBool::kFalse ||
      !HasStaticNddmaReadGroup(node.node_ptr)) {
    return;
  }
  // Calibrate the aggregate read rate, then apportion the lower bound by payload. Scaling by rows
  // also covers a short tail without charging it as a full tile. Each API retains its legacy minimum.
  const double cycles_per_row =
      pitch * kFp32Bytes > kPitchSplitBytes ? kUpperPitchCyclesPerRow : kLowerPitchCyclesPerRow;
  const auto per_node_row =
      CreateExpr(cycles_per_row * static_cast<double>(shape.data_type_size) / static_cast<double>(kBytesPerLane));
  const auto bounded = af::sym::Max(result.cycles, descriptor.output_dims[0] * per_node_row);
  if (width_match == af::TriBool::kTrue && stride_match == af::TriBool::kTrue) {
    result.cycles = bounded;
  } else {
    const auto violation = af::sym::Abs(width - lanes) + af::sym::Abs(descriptor.output_strides[0] - lanes);
    const auto value = CreateExpr("nddma_wide_read_group_bound");
    TernaryOp guard(CondType::K_EQ, violation, af::sym::kSymbolZero, bounded, result.cycles);
    guard.SetVariable(value);
    result.ternary_ops[value] = std::move(guard);
    result.cycles = value;
  }
  GELOGD("[ATT NDDMA] wide read group bound: node=%s, pitch_bytes=%lu", node.name.c_str(), pitch * kFp32Bytes);
}

bool HasStreamingDmaReadSource(const af::AscNodePtr &read, uint32_t dtype_size) {
  if (read == nullptr || read->GetInDataNodesSize() != 1U || read->outputs().size() != 1U) {
    return false;
  }
  const auto source = std::dynamic_pointer_cast<af::AscNode>(*read->GetInDataNodes().begin());
  if (source == nullptr || source->GetType() != kData || source->outputs().size() != 1U) {
    return false;
  }
  const auto &input = source->outputs[0].attr;
  const auto &output = read->outputs[0].attr;
  const auto bytes_per_element = CreateExpr(dtype_size);
  // Inductor Data placeholders can omit the view. The read retains the full GM view in its logical strides.
  const bool has_data_view = !input.repeats.empty() || !input.strides.empty();
  return (!has_data_view ||
          ascendcapi_v2::HasStreamingDmaWorkingSet(input.repeats, input.strides, bytes_per_element)) &&
         ascendcapi_v2::HasStreamingDmaWorkingSet(output.repeats, output.strides, bytes_per_element);
}

bool IsSupportedNddmaDataType(const TensorShapeInfo &shape_info) {
  uint64_t expected_dtype_size = 0U;
  const auto dtype_iter = kDataTypeSizeMap.find(shape_info.data_type);
  return dtype_iter != kDataTypeSizeMap.end() && dtype_iter->second.GetConstValue(expected_dtype_size) &&
         expected_dtype_size != 0U && expected_dtype_size == shape_info.data_type_size;
}

af::Status TryNewNddmaModel(const TensorShapeInfo &shape_info, const NodeInfo &node, NodeDetail &node_detail,
                            PerfOutputInfo &perf_res, bool &selected) {
  selected = false;
  NddmaDescriptorInfo descriptor;
  NddmaModelResult result;
  GELOGD(
      "[ATT NDDMA] evaluate: node=%s, cv_ub_fusion=%d, raw_rank=%zu, repeats=[%s], gm_strides=[%s], "
      "ub_strides=[%s]",
      node_detail.name.c_str(), node.is_cv_ub_fusion, shape_info.repeats.size(),
      GetVecString(shape_info.repeats).c_str(), GetVecString(shape_info.gm_strides).c_str(),
      GetVecString(shape_info.strides).c_str());
  // kUBFuse Codegen 分支生成 {curAivM, curAlignN} 和固定 2D stride，与下方 raw 描述不等价；
  // 在专用 2D 模型接入前保守回退 legacy ATT 模型。
  if (node.is_cv_ub_fusion) {
    result.raw_rank = shape_info.repeats.size();
    result.fallback_reason = NddmaFallbackReason::kCodegenMismatch;
    LogNddmaFallback(node_detail.name, shape_info.data_type, nullptr, result);
    return af::SUCCESS;
  }
  if (!IsSupportedNddmaDataType(shape_info)) {
    result.raw_rank = shape_info.repeats.size();
    result.fallback_reason = NddmaFallbackReason::kDtypeUnsupported;
    LogNddmaFallback(node_detail.name, shape_info.data_type, nullptr, result);
    return af::SUCCESS;
  }
  const auto tile_inner = GetNddmaTileInner(node, shape_info);
  const auto build_reason =
      BuildNddmaDescriptor(shape_info, GetNddmaVectorizedAxis(node.node_ptr), descriptor, tile_inner);
  if (build_reason != NddmaFallbackReason::kNone) {
    result.raw_rank = shape_info.repeats.size();
    result.fallback_reason = build_reason;
    LogNddmaFallback(node_detail.name, shape_info.data_type, nullptr, result);
    return af::SUCCESS;
  }
  node_detail.nddma_descriptor = descriptor;
  const bool streaming_input = shape_info.data_type == "int64" && !node.bypass_input_l2.value_or(true) &&
                               HasStreamingDmaReadSource(node.node_ptr, shape_info.data_type_size);
  node_detail.bypass_input_l2 = node.bypass_input_l2;
  node_detail.streaming_input = streaming_input;
  GE_ASSERT_SUCCESS(EvaluateNddmaModel(descriptor, shape_info.data_type, CreateExpr("block_dim"), result,
                                       HasDirectStoreConsumer(node.node_ptr), streaming_input));
  result.raw_rank = shape_info.repeats.size();
  if (!result.selected) {
    LogNddmaFallback(node_detail.name, shape_info.data_type, &descriptor, result);
    return af::SUCCESS;
  }
  ApplyWideNddmaReadGroupBound(descriptor, shape_info, node, result);
  perf_res.pipe_res[PipeType::AIV_MTE2] = result.cycles;
  perf_res.ternary_ops.insert(result.ternary_ops.begin(), result.ternary_ops.end());
  selected = true;
  GELOGD("[ATT NDDMA] estimate: node=%s, model_expression=%s, raw_rank=%zu, effective_rank=%zu",
         node_detail.name.c_str(), result.model_name.c_str(), result.raw_rank, result.effective_rank);
  return af::SUCCESS;
}

ApiPerfRegister<ApiPerf> ApiPerfRegisterV2(const std::string &api_name, Perf perf_func, MicroPerfFunc micro_perf_func,
                                           const PerfParamTable *perf_param,
                                           const TilingScheduleConfigTable *tiling_schedule_config_table) {
  return ApiPerfRegister<ApiPerf>(api_name + "V2", perf_func, micro_perf_func, perf_param,
                                  tiling_schedule_config_table);
}

ApiPerfRegister<ApiPerf> ApiPerfRegisterV2(const std::string &api_name, const std::string &perf_func_name,
                                           MicroPerfFunc micro_perf_func, const PerfParamTable *perf_param,
                                           const TilingScheduleConfigTable *tiling_schedule_config_table) {
  return ApiPerfRegister<ApiPerf>(api_name + "V2", perf_func_name, micro_perf_func, perf_param,
                                  tiling_schedule_config_table);
}
namespace ascir_v2 {
/*
LoadApi(DataCopy from GM to UB)的性能公式：（其中a-b-c-d-e为待拟合参数）
  1. 单次MTE2 = S(数据量Byte)/T + h(指令头开销)，针对非连续搬运场景会增加stride建模值(0.043 * (stride % (256) *
block_count))
  2. 总MTE2 = 单次MTE2 * 调用次数 + H(pipe启动头开销)
  当Shape > 256B时：
  3. H = 1174.3
  4. h = 34
  5. T = 11.8292 + 6.6155 / blockdim
     (单核的峰值带宽，核数越多，带宽抢占越严重，直到收敛到稳定值)
  当前Shape <= 256B时：
  3. H = 775.0
  4. h = 15.01
  5. T = 13.1355 + 6.4088 / blockdim
  6. mte2 = S/T + h
  7. overall_mte2 = mte2 * mte2_count + H
  8. 外抛for循环：最外侧4个维度丢到循环次数里面去
*/
af::Status LoadApi([[maybe_unused]] const std::vector<TensorShapeInfo> &input_shapes,
                   [[maybe_unused]] const std::vector<TensorShapeInfo> &output_shapes,
                   [[maybe_unused]] const NodeInfo &node, PerfOutputInfo &perf_res) {
  auto const &node_ptr = node.node_ptr;
  GE_ASSERT_TRUE(!input_shapes.empty());
  GE_ASSERT_TRUE(!output_shapes.empty());
  std::string node_name = node_ptr != nullptr ? node_ptr->GetName() : "LoadNode";
  auto merged_output_shapes = output_shapes[0];
  GE_ASSERT_SUCCESS(MergeTensorContinuousDims(node_ptr, GetNodeOutTensorName(node_ptr, 0), merged_output_shapes));
  NodeDetail dma_info;
  dma_info.name = node_name;
  dma_info.optype = node_ptr->GetType();
  dma_info.input_dtype = {merged_output_shapes.data_type};
  dma_info.output_dtype = {merged_output_shapes.data_type};
  dma_info.bypass_input_l2 = node.bypass_input_l2;
  dma_info.streaming_input = merged_output_shapes.data_type == "int64" && node.bypass_input_l2.has_value() &&
                             HasStreamingDmaReadSource(node_ptr, merged_output_shapes.data_type_size);
  const auto physical_shape = GetMergedCompactLoadShape(merged_output_shapes, node);
  const auto &dma_shape = physical_shape ? *physical_shape : merged_output_shapes;
  GE_ASSERT_SUCCESS(SetDims(dma_shape, dma_info));
  GE_ASSERT_SUCCESS(GetDmaPerf(dma_shape, dma_info, perf_res, kMaxDmaLen));
  GE_ASSERT_SUCCESS(SelectCalibratedCompactLoad(merged_output_shapes, node, perf_res));
  GE_ASSERT_SUCCESS(SelectManyShortFp32CompactLoad(merged_output_shapes, node, perf_res));
  GE_ASSERT_SUCCESS(SelectFp32CompactHardwareLoopLoad(merged_output_shapes, node, perf_res));
  GE_ASSERT_SUCCESS(SelectPackedShortRowLoad(output_shapes[0], node, perf_res));
  GE_ASSERT_SUCCESS(SelectAlignedLoopLoad(output_shapes[0], node, perf_res, kAlignedLoopLoad));
  GE_ASSERT_SUCCESS(SelectAlignedLoopLoad(output_shapes[0], node, perf_res, kNarrowLoopLoad));
  GE_ASSERT_SUCCESS(SelectAlignedLoopLoad(output_shapes[0], node, perf_res, kWideLoopLoad));
  GE_ASSERT_SUCCESS(SelectAlignedLoopLoad(output_shapes[0], node, perf_res, kLongLoopLoad));
  GE_ASSERT_SUCCESS(SelectAlignedLoopLoad(output_shapes[0], node, perf_res, kSparseLoopLoad));
  GE_ASSERT_SUCCESS(SelectCompactLoopLoadFloor(output_shapes[0], node, perf_res));
  return af::SUCCESS;
}

/*
NddmaApi(MultiDataCopy from GM to UB)的性能公式：
  1. 单次Nddma = S(数据量Byte)/T + h(指令头开销)
  2. 总Nddma = 单次Nddma * 调用次数 + H(pipe启动头开销)
  3. 当Shape > 256B时：H = 1174.3，当Shape <= 256B时：H = 775.0
  4. h = 418.9789
  5. T = 7.61 + 6.39 / blockdim
     (单核的峰值带宽，核数越多，带宽抢占越严重，直到收敛到稳定值)
  6. nddma = S/T + h
  7. overall_nddma = nddma * nddma_count + H
  8. 外抛for循环：最外侧4个维度丢到循环次数里面去
*/
af::Status NddmaApi([[maybe_unused]] const std::vector<TensorShapeInfo> &input_shapes,
                    [[maybe_unused]] const std::vector<TensorShapeInfo> &output_shapes,
                    [[maybe_unused]] const NodeInfo &node, PerfOutputInfo &perf_res) {
  auto const &node_ptr = node.node_ptr;
  GE_ASSERT_TRUE(!input_shapes.empty());
  GE_ASSERT_TRUE(!output_shapes.empty());
  std::string node_name = node_ptr != nullptr ? node_ptr->GetName() : "NddmaNode";
  NodeDetail dma_info;
  dma_info.name = node_name;
  dma_info.optype = node_ptr != nullptr ? node_ptr->GetType() : "Nddma";
  dma_info.input_dtype = {output_shapes[0].data_type};
  dma_info.output_dtype = {output_shapes[0].data_type};
  bool selected = false;
  GE_ASSERT_SUCCESS(TryNewNddmaModel(output_shapes[0], node, dma_info, perf_res, selected));
  if (selected) {
    return af::SUCCESS;
  }
  auto merged_output_shapes = output_shapes[0];
  GE_ASSERT_SUCCESS(MergeTensorContinuousDims(node_ptr, GetNodeOutTensorName(node_ptr, 0), merged_output_shapes));
  GE_ASSERT_SUCCESS(SetDims(merged_output_shapes, dma_info));
  GE_ASSERT_SUCCESS(GetDmaPerf(merged_output_shapes, dma_info, perf_res, kMaxNddmaLen, false));
  return af::SUCCESS;
}

/*
StoreApiV2(DataCopy from UB to GM)的性能公式：（其中a-b-c-d为待拟合参数）
  1. 单次MTE3 = S(数据量Byte)/T + h(指令头开销)，针对非连续搬运场景会增加stride建模值(k*(stride%(256)*block_count))
  2. 总MTE3 = 单次MTE3 * 调用次数 + H(pipe启动头开销)
  3. H = 571
  4. h = 160
  5. T = 11.774 + 10.265 / blockdim(单核的峰值带宽，核数越多，带宽抢占越严重，直到收敛到稳定值)
  6. mte3 = S/T + h
  7. overall_mte3 = mte3 * mte3_count + H
  8. 外抛for循环：最外侧4个维度丢到循环次数里面去
*/
af::Status StoreApiV2([[maybe_unused]] const std::vector<TensorShapeInfo> &input_shapes,
                      [[maybe_unused]] const std::vector<TensorShapeInfo> &output_shapes,
                      [[maybe_unused]] const NodeInfo &node, PerfOutputInfo &perf_res) {
  auto const &store_node_ptr = node.node_ptr;
  GE_ASSERT_TRUE(!input_shapes.empty() && !output_shapes.empty());
  std::string store_node_name = store_node_ptr != nullptr ? store_node_ptr->GetName() : "StoreNode";
  auto merged_output_shapes = output_shapes[0];
  GE_ASSERT_SUCCESS(
      MergeTensorContinuousDims(store_node_ptr, GetNodeOutTensorName(store_node_ptr, 0), merged_output_shapes));
  const auto folded = FoldStoreInnermostAxis(node, merged_output_shapes);
  const auto &dma_shape = folded && UseFoldedStoreStride(*folded) ? *folded : merged_output_shapes;
  NodeDetail dma_info;
  dma_info.name = store_node_name;
  dma_info.optype = store_node_ptr->GetType();
  dma_info.input_dtype = {merged_output_shapes.data_type};
  dma_info.output_dtype = {merged_output_shapes.data_type};
  GE_ASSERT_SUCCESS(SetDims(dma_shape, dma_info));
  GE_ASSERT_SUCCESS(GetDmaPerf(dma_shape, dma_info, perf_res, kMaxDmaLen));
  GE_ASSERT_SUCCESS(SelectAdjacentSliceStore(dma_info, node, perf_res));
  return SelectCompactLoopStore(folded ? *folded : merged_output_shapes, node, perf_res);
}

inline af::Status CompareSpecificPerf(const std::string &mode, const NodeDetail &node_info, PerfOutputInfo &perf) {
  if (mode == kGe) {
    ascendcperf_v2::CompareGEPerf(node_info, perf);
  } else if (mode == kEq) {
    ascendcperf_v2::CompareEQPerf(node_info, perf);
  } else if (mode == kNe) {
    ascendcperf_v2::CompareNEPerf(node_info, perf);
  } else if (mode == kGt) {
    ascendcperf_v2::CompareGTPerf(node_info, perf);
  } else if (mode == kLe) {
    ascendcperf_v2::CompareLEPerf(node_info, perf);
  } else if (mode == kLt) {
    ascendcperf_v2::CompareLTPerf(node_info, perf);
  } else {
    GELOGW("compare mode %s is not registered", mode.c_str());
  }
  return af::SUCCESS;
}

af::Status CompareApiV2([[maybe_unused]] const std::vector<TensorShapeInfo> &input_shapes,
                        [[maybe_unused]] const std::vector<TensorShapeInfo> &output_shapes,
                        [[maybe_unused]] const NodeInfo &node, const std::string &mode, PerfOutputInfo &perf_res) {
  GE_ASSERT_TRUE(input_shapes.size() >= 2U && !output_shapes.empty());
  NodeDetail node_info;
  Expr outer_repeat;
  vector<Expr> used_dims;
  GE_ASSERT_SUCCESS(GetOuterParams(output_shapes[0].dims, outer_repeat, used_dims));
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(SetDims(used_dims, node_info));
  node_info.compare_node_params = node.compare_node_params;
  GE_ASSERT_SUCCESS(CompareSpecificPerf(mode, node_info, perf_res));
  return af::SUCCESS;
}

af::Status CompareGeApi([[maybe_unused]] const std::vector<TensorShapeInfo> &input_shapes,
                        [[maybe_unused]] const std::vector<TensorShapeInfo> &output_shapes,
                        [[maybe_unused]] const NodeInfo &node, PerfOutputInfo &perf_res) {
  return CompareApiV2(input_shapes, output_shapes, node, kGe, perf_res);
}

af::Status CompareEqApi([[maybe_unused]] const std::vector<TensorShapeInfo> &input_shapes,
                        [[maybe_unused]] const std::vector<TensorShapeInfo> &output_shapes,
                        [[maybe_unused]] const NodeInfo &node, PerfOutputInfo &perf_res) {
  return CompareApiV2(input_shapes, output_shapes, node, kEq, perf_res);
}

af::Status CompareNeApi([[maybe_unused]] const std::vector<TensorShapeInfo> &input_shapes,
                        [[maybe_unused]] const std::vector<TensorShapeInfo> &output_shapes,
                        [[maybe_unused]] const NodeInfo &node, PerfOutputInfo &perf_res) {
  return CompareApiV2(input_shapes, output_shapes, node, kNe, perf_res);
}

af::Status CompareGtApi([[maybe_unused]] const std::vector<TensorShapeInfo> &input_shapes,
                        [[maybe_unused]] const std::vector<TensorShapeInfo> &output_shapes,
                        [[maybe_unused]] const NodeInfo &node, PerfOutputInfo &perf_res) {
  return CompareApiV2(input_shapes, output_shapes, node, kGt, perf_res);
}

af::Status CompareLeApi([[maybe_unused]] const std::vector<TensorShapeInfo> &input_shapes,
                        [[maybe_unused]] const std::vector<TensorShapeInfo> &output_shapes,
                        [[maybe_unused]] const NodeInfo &node, PerfOutputInfo &perf_res) {
  return CompareApiV2(input_shapes, output_shapes, node, kLe, perf_res);
}

af::Status CompareLtApi([[maybe_unused]] const std::vector<TensorShapeInfo> &input_shapes,
                        [[maybe_unused]] const std::vector<TensorShapeInfo> &output_shapes,
                        [[maybe_unused]] const NodeInfo &node, PerfOutputInfo &perf_res) {
  return CompareApiV2(input_shapes, output_shapes, node, kLt, perf_res);
}

af::Status AbsApi([[maybe_unused]] const std::vector<TensorShapeInfo> &input_shapes,
                  [[maybe_unused]] const std::vector<TensorShapeInfo> &output_shapes,
                  [[maybe_unused]] const NodeInfo &node, PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf_v2::AbsPerf(node_info, perf_res));
  return af::SUCCESS;
}

af::Status ExpApi([[maybe_unused]] const std::vector<TensorShapeInfo> &input_shapes,
                  [[maybe_unused]] const std::vector<TensorShapeInfo> &output_shapes,
                  [[maybe_unused]] const NodeInfo &node, PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf_v2::ExpPerf(node_info, perf_res));
  return af::SUCCESS;
}

af::Status LnApi([[maybe_unused]] const std::vector<TensorShapeInfo> &input_shapes,
                 [[maybe_unused]] const std::vector<TensorShapeInfo> &output_shapes,
                 [[maybe_unused]] const NodeInfo &node, PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf_v2::LnPerf(node_info, perf_res));
  return af::SUCCESS;
}

af::Status SqrtApi([[maybe_unused]] const std::vector<TensorShapeInfo> &input_shapes,
                   [[maybe_unused]] const std::vector<TensorShapeInfo> &output_shapes,
                   [[maybe_unused]] const NodeInfo &node, PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf_v2::SqrtPerf(node_info, perf_res));
  return af::SUCCESS;
}

af::Status RsqrtApi([[maybe_unused]] const std::vector<TensorShapeInfo> &input_shapes,
                    [[maybe_unused]] const std::vector<TensorShapeInfo> &output_shapes,
                    [[maybe_unused]] const NodeInfo &node, PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf_v2::RsqrtPerf(node_info, perf_res));
  return af::SUCCESS;
}

af::Status DivApi([[maybe_unused]] const std::vector<TensorShapeInfo> &input_shapes,
                  [[maybe_unused]] const std::vector<TensorShapeInfo> &output_shapes,
                  [[maybe_unused]] const NodeInfo &node, PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf_v2::DivPerf(node_info, perf_res));
  return af::SUCCESS;
}

af::Status ReciprocalApi([[maybe_unused]] const std::vector<TensorShapeInfo> &input_shapes,
                         [[maybe_unused]] const std::vector<TensorShapeInfo> &output_shapes,
                         [[maybe_unused]] const NodeInfo &node, PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf_v2::ReciprocalPerf(node_info, perf_res));
  return af::SUCCESS;
}

af::Status ReluApi([[maybe_unused]] const std::vector<TensorShapeInfo> &input_shapes,
                   [[maybe_unused]] const std::vector<TensorShapeInfo> &output_shapes,
                   [[maybe_unused]] const NodeInfo &node, PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf_v2::ReluPerf(node_info, perf_res));
  return af::SUCCESS;
}

af::Status NegApi([[maybe_unused]] const std::vector<TensorShapeInfo> &input_shapes,
                  [[maybe_unused]] const std::vector<TensorShapeInfo> &output_shapes,
                  [[maybe_unused]] const NodeInfo &node, PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf_v2::NegPerf(node_info, perf_res));
  return af::SUCCESS;
}

af::Status AddApi([[maybe_unused]] const std::vector<TensorShapeInfo> &input_shapes,
                  [[maybe_unused]] const std::vector<TensorShapeInfo> &output_shapes,
                  [[maybe_unused]] const NodeInfo &node, PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf_v2::AddPerf(node_info, perf_res));
  return af::SUCCESS;
}

af::Status SubApi([[maybe_unused]] const std::vector<TensorShapeInfo> &input_shapes,
                  [[maybe_unused]] const std::vector<TensorShapeInfo> &output_shapes,
                  [[maybe_unused]] const NodeInfo &node, PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf_v2::SubPerf(node_info, perf_res));
  return af::SUCCESS;
}

af::Status MulApi([[maybe_unused]] const std::vector<TensorShapeInfo> &input_shapes,
                  [[maybe_unused]] const std::vector<TensorShapeInfo> &output_shapes,
                  [[maybe_unused]] const NodeInfo &node, PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf_v2::MulPerf(node_info, perf_res));
  return af::SUCCESS;
}

af::Status LeakyReluApi([[maybe_unused]] const std::vector<TensorShapeInfo> &input_shapes,
                        [[maybe_unused]] const std::vector<TensorShapeInfo> &output_shapes,
                        [[maybe_unused]] const NodeInfo &node, PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf_v2::LeakyReluPerf(node_info, perf_res));
  return af::SUCCESS;
}

af::Status CastApi([[maybe_unused]] const std::vector<TensorShapeInfo> &input_shapes,
                   [[maybe_unused]] const std::vector<TensorShapeInfo> &output_shapes,
                   [[maybe_unused]] const NodeInfo &node, PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  node_info.cast_node_params = node.cast_node_params;
  GE_ASSERT_SUCCESS(ascendcperf_v2::CastPerf(node_info, perf_res));
  return af::SUCCESS;
}

af::Status Ceil2IntApi([[maybe_unused]] const std::vector<TensorShapeInfo> &input_shapes,
                       [[maybe_unused]] const std::vector<TensorShapeInfo> &output_shapes,
                       [[maybe_unused]] const NodeInfo &node, PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  node_info.cast_node_params = node.cast_node_params;
  GE_ASSERT_SUCCESS(ascendcperf_v2::CastPerf(node_info, perf_res));
  return af::SUCCESS;
}

af::Status RemovePadApi([[maybe_unused]] const std::vector<TensorShapeInfo> &input_shapes,
                        [[maybe_unused]] const std::vector<TensorShapeInfo> &output_shapes,
                        [[maybe_unused]] const NodeInfo &node, PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf_v2::RemovePadPerf(node_info, perf_res));
  return af::SUCCESS;
}

af::Status WhereApi([[maybe_unused]] const std::vector<TensorShapeInfo> &input_shapes,
                    [[maybe_unused]] const std::vector<TensorShapeInfo> &output_shapes,
                    [[maybe_unused]] const NodeInfo &node, PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  node_info.where_node_params = node.where_node_params;
  GE_ASSERT_SUCCESS(ascendcperf_v2::WherePerf(node_info, perf_res));
  return af::SUCCESS;
}

af::Status PowApi([[maybe_unused]] const std::vector<TensorShapeInfo> &input_shapes,
                  [[maybe_unused]] const std::vector<TensorShapeInfo> &output_shapes,
                  [[maybe_unused]] const NodeInfo &node, PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf_v2::PowPerf(node_info, perf_res));
  return af::SUCCESS;
}

af::Status ErfApi([[maybe_unused]] const std::vector<TensorShapeInfo> &input_shapes,
                  [[maybe_unused]] const std::vector<TensorShapeInfo> &output_shapes,
                  [[maybe_unused]] const NodeInfo &node, PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf_v2::ErfPerf(node_info, perf_res));
  return af::SUCCESS;
}

af::Status TanhApi([[maybe_unused]] const std::vector<TensorShapeInfo> &input_shapes,
                   [[maybe_unused]] const std::vector<TensorShapeInfo> &output_shapes,
                   [[maybe_unused]] const NodeInfo &node, PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf_v2::TanhPerf(node_info, perf_res));
  return af::SUCCESS;
}

af::Status SigmoidApi([[maybe_unused]] const std::vector<TensorShapeInfo> &input_shapes,
                      [[maybe_unused]] const std::vector<TensorShapeInfo> &output_shapes,
                      [[maybe_unused]] const NodeInfo &node, PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf_v2::SigmoidPerf(node_info, perf_res));
  return af::SUCCESS;
}

af::Status GeluApi([[maybe_unused]] const std::vector<TensorShapeInfo> &input_shapes,
                   [[maybe_unused]] const std::vector<TensorShapeInfo> &output_shapes,
                   [[maybe_unused]] const NodeInfo &node, PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf_v2::GeluPerf(node_info, perf_res));
  return af::SUCCESS;
}

af::Status SignApi([[maybe_unused]] const std::vector<TensorShapeInfo> &input_shapes,
                   [[maybe_unused]] const std::vector<TensorShapeInfo> &output_shapes,
                   [[maybe_unused]] const NodeInfo &node, PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf_v2::SignPerf(node_info, perf_res));
  return af::SUCCESS;
}

af::Status LogicalNotApi([[maybe_unused]] const std::vector<TensorShapeInfo> &input_shapes,
                         [[maybe_unused]] const std::vector<TensorShapeInfo> &output_shapes,
                         [[maybe_unused]] const NodeInfo &node, PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf_v2::LogicalNotPerf(node_info, perf_res));
  return af::SUCCESS;
}

af::Status LogicalOrApi([[maybe_unused]] const std::vector<TensorShapeInfo> &input_shapes,
                        [[maybe_unused]] const std::vector<TensorShapeInfo> &output_shapes,
                        [[maybe_unused]] const NodeInfo &node, PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf_v2::LogicalOrPerf(node_info, perf_res));
  return af::SUCCESS;
}

af::Status LogicalAndApi([[maybe_unused]] const std::vector<TensorShapeInfo> &input_shapes,
                         [[maybe_unused]] const std::vector<TensorShapeInfo> &output_shapes,
                         [[maybe_unused]] const NodeInfo &node, PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf_v2::LogicalAndPerf(node_info, perf_res));
  return af::SUCCESS;
}

af::Status ClipByValueApi([[maybe_unused]] const std::vector<TensorShapeInfo> &input_shapes,
                          [[maybe_unused]] const std::vector<TensorShapeInfo> &output_shapes,
                          [[maybe_unused]] const NodeInfo &node, PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf_v2::ClipByValuePerf(node_info, perf_res));
  return af::SUCCESS;
}

af::Status BitwiseAndApi([[maybe_unused]] const std::vector<TensorShapeInfo> &input_shapes,
                         [[maybe_unused]] const std::vector<TensorShapeInfo> &output_shapes,
                         [[maybe_unused]] const NodeInfo &node, PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf_v2::BitwiseAndPerf(node_info, perf_res));
  return af::SUCCESS;
}

af::Status FloorDivApi([[maybe_unused]] const std::vector<TensorShapeInfo> &input_shapes,
                       [[maybe_unused]] const std::vector<TensorShapeInfo> &output_shapes,
                       [[maybe_unused]] const NodeInfo &node, PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf_v2::FloorDivPerf(node_info, perf_res));
  return af::SUCCESS;
}

af::Status IsNanApi([[maybe_unused]] const std::vector<TensorShapeInfo> &input_shapes,
                    [[maybe_unused]] const std::vector<TensorShapeInfo> &output_shapes, const NodeInfo &node,
                    PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  node_info.unary_bitwidth_change_node_params = node.unary_bitwidth_change_node_params;
  GE_ASSERT_SUCCESS(ascendcperf_v2::IsNanPerf(node_info, perf_res));
  return af::SUCCESS;
}

af::Status IsFiniteApi([[maybe_unused]] const std::vector<TensorShapeInfo> &input_shapes,
                       [[maybe_unused]] const std::vector<TensorShapeInfo> &output_shapes, const NodeInfo &node,
                       PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  node_info.unary_bitwidth_change_node_params = node.unary_bitwidth_change_node_params;
  GE_ASSERT_SUCCESS(ascendcperf_v2::IsFinitePerf(node_info, perf_res));
  return af::SUCCESS;
}

af::Status IsInfApi([[maybe_unused]] const std::vector<TensorShapeInfo> &input_shapes,
                    [[maybe_unused]] const std::vector<TensorShapeInfo> &output_shapes, const NodeInfo &node,
                    PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  node_info.unary_bitwidth_change_node_params = node.unary_bitwidth_change_node_params;
  GE_ASSERT_SUCCESS(ascendcperf_v2::IsInfPerf(node_info, perf_res));
  return af::SUCCESS;
}

namespace indirect_load_bag_calibration_v2 {
// [embedding-bag 行搬运] 每次调用的固定开销与每个 4 字节元素的线性项。真机（Ascend 910D）
// 微基准：行宽 128，每次调用 100 / 200 / 400 行耗时 5.7 / 7.1 / 12.2 us，即固定开销约
// 4.3 us、每行约 14 ns；调用方已按每核串行轮数倍乘。
constexpr double kCallCycles = 8600.0;
constexpr double kCyclesPerElement = 0.22;
}  // namespace indirect_load_bag_calibration_v2

af::Status IndirectLoadApi(const std::vector<TensorShapeInfo> &input_shapes,
                           const std::vector<TensorShapeInfo> &output_shapes, const NodeInfo &node,
                           PerfOutputInfo &perf_res) {
  perf_res.supports_model_tuning = false;
  SocPerfTarget target;
  const auto *perf_params =
      ReadSocPerfTarget(target) == af::SUCCESS ? FindIndirectLoadPerfParams(target.npu_arch) : nullptr;
  if (perf_params == nullptr) {
    return GetPerfFunc(kUnitVector)(input_shapes, output_shapes, node, perf_res);
  }
  // 行搬运实现的代价随每次调用搬运的行数增长，且每次调用有固定开销（SIMT 子 kernel 发起与
  // 跨引擎同步）；单位代价会让求解器一味减少块数、增加每核串行轮数。
  namespace indirect_load = ascgen_utils::indirect_load;
  indirect_load::Implementation implementation = indirect_load::Implementation::kDefault;
  indirect_load::TemplateLogicalView logical_view;
  int64_t payload = 0L;
  int64_t tail = 0L;
  if (node.node_ptr == nullptr || indirect_load::GetImplementation(node.node_ptr, implementation) != af::SUCCESS ||
      implementation != indirect_load::Implementation::kEmbeddingBagReduce) {
    if (perf_params != nullptr && IsIndirectLoadPerfSupported(node, *perf_params)) {
      GE_ASSERT_SUCCESS(EvaluateIndirectLoad(output_shapes, node.indirect_load_node_params, perf_res, *perf_params));
      if (!perf_res.pipe_res.empty()) {
        perf_res.supports_model_tuning = true;
        return af::SUCCESS;
      }
    }
    if (node.exec_once_per_block) {
      return af::SUCCESS;  // Preserve the legacy direct-GM fallback outside the modeled domain.
    }
    return GetPerfFunc(kUnitVector)(input_shapes, output_shapes, node, perf_res);
  }
  if (indirect_load::GetTemplateLogicalView(node.node_ptr, logical_view) != af::SUCCESS ||
      !logical_view.output.sizes[1].GetConstValue(payload) || !logical_view.output.sizes[2].GetConstValue(tail) ||
      output_shapes.size() != 1UL || output_shapes.front().dims.size() != 2UL) {
    return GetPerfFunc(kUnitVector)(input_shapes, output_shapes, node, perf_res);
  }
  using namespace indirect_load_bag_calibration_v2;
  // 每次调用驻留的行数：块内输出对数（输出首维）跨的 gather 轴组数 × 尾轴长度，
  // 组数上界 = Floor((pairs - 1) / payload) + 2（首尾各可能是不完整组）。
  const Expr &pairs = output_shapes.front().dims.front();
  const Expr groups = af::sym::Floor(af::sym::Div(pairs - af::Symbol(1L), af::Symbol(payload))) + af::Symbol(2L);
  perf_res.pipe_res[PipeType::AIV_VEC] =
      CreateExpr(kCallCycles) +
      groups * CreateExpr(static_cast<double>(tail) * static_cast<double>(payload) * kCyclesPerElement);
  return af::SUCCESS;
}

af::Status SoftmaxApi(const std::vector<TensorShapeInfo> &input_shapes,
                      const std::vector<TensorShapeInfo> &output_shapes, [[maybe_unused]] const NodeInfo &node,
                      PerfOutputInfo &perf_res) {
  using namespace softmax_calibration_v2;
  auto &cycles = perf_res.pipe_res[PipeType::AIV_VEC];
  cycles = af::sym::kSymbolOne;
  constexpr size_t kRankAr = 2U;
  if (input_shapes.size() != 1U || output_shapes.size() != 1U || input_shapes.front().data_type != kFloat32 ||
      output_shapes.front().data_type != kFloat32 || input_shapes.front().dims.size() != kRankAr) {
    return af::SUCCESS;
  }

  // The last vectorized axis is R in SoftmaxARFullLoadExtend. The A dimension is the
  // number of rows processed in this API call. The caller already counts the number of calls.
  const auto &dims = input_shapes.front().dims;
  constexpr int64_t kElementsPerVector = arch_param::kV2ArchHardwareConfig.vector_len_size / sizeof(float);
  int64_t reduction = 0;
  if (!dims.back().GetConstValue(reduction) || reduction < kMinReductionWidth || reduction > kMaxReductionWidth ||
      reduction % kElementsPerVector != 0) {
    return af::SUCCESS;
  }
  cycles = CreateExpr(kCallCycles) + dims.front() * CreateExpr(kCyclesPerVector * (reduction / kElementsPerVector));
  return af::SUCCESS;
}

af::Status TransposeApi([[maybe_unused]] const std::vector<TensorShapeInfo> &input_shapes,
                        [[maybe_unused]] const std::vector<TensorShapeInfo> &output_shapes, const NodeInfo &node,
                        PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  node_info.transpose_node_params = node.transpose_node_params;
  GE_ASSERT_SUCCESS(ascendcperf_v2::TransposePerf(node_info, perf_res));
  return af::SUCCESS;
}

af::Status ValidateBroadcastBasic(const std::vector<TensorShapeInfo> &input_shapes,
                                  const std::vector<TensorShapeInfo> &output_shapes) {
  GE_ASSERT_TRUE(input_shapes.size() == 1U && output_shapes.size() == 1U,
                 "Broadcast requires exactly one input and one output shape.");
  GE_ASSERT_TRUE(!input_shapes[0].data_type.empty() && !output_shapes[0].data_type.empty(),
                 "Broadcast input/output dtype is missing.");
  return af::SUCCESS;
}

af::Status ValidateBroadcastShapes(const std::vector<TensorShapeInfo> &input_shapes,
                                   const std::vector<TensorShapeInfo> &output_shapes, const NodeInfo &node) {
  if (node.broadcast_node_params.is_scalar) {
    GE_ASSERT_TRUE(node.broadcast_node_params.duplicate_count.IsValid(), "Broadcast scalar actual size is missing.");
    return af::SUCCESS;
  }
  GE_ASSERT_TRUE(!output_shapes[0].dims.empty(), "Broadcast output shape is missing.");
  GE_ASSERT_TRUE(!input_shapes[0].dims.empty());
  GE_ASSERT_TRUE(input_shapes[0].dims.size() == output_shapes[0].dims.size(),
                 "Broadcast input/output shape ranks are different.");
  GE_ASSERT_TRUE(input_shapes[0].repeats.size() == input_shapes[0].dims.size(),
                 "Broadcast input repeats length is invalid.");
  return af::SUCCESS;
}

af::Status LegacyBroadcastPerf(const std::vector<TensorShapeInfo> &input_shapes,
                               const std::vector<TensorShapeInfo> &output_shapes, const NodeInfo &node,
                               PerfOutputInfo &perf_res) {
  const auto legacy_perf = GetPerfFunc(kBroadcast);
  GE_ASSERT_NOTNULL(legacy_perf, "Legacy Broadcast performance function is unavailable.");
  return legacy_perf(input_shapes, output_shapes, node, perf_res);
}

af::Status BroadcastApiV2([[maybe_unused]] const std::vector<TensorShapeInfo> &input_shapes,
                          [[maybe_unused]] const std::vector<TensorShapeInfo> &output_shapes, const NodeInfo &node,
                          PerfOutputInfo &perf_res) {
  GE_ASSERT_SUCCESS(ValidateBroadcastBasic(input_shapes, output_shapes));
  if (!node.broadcast_node_params.valid ||
      (!node.broadcast_node_params.is_scalar &&
       (node.broadcast_node_params.src_shape.empty() || node.broadcast_node_params.dst_shape.empty()))) {
    return LegacyBroadcastPerf(input_shapes, output_shapes, node, perf_res);
  }
  GE_ASSERT_SUCCESS(ValidateBroadcastShapes(input_shapes, output_shapes, node));
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  node_info.broadcast_node_params = node.broadcast_node_params;
  if (!input_shapes.empty()) {
    node_info.repeats = input_shapes[0].repeats;
  }
  const auto new_status = ascendcperf_v2::BroadcastPerf(node_info, perf_res);
  if (new_status == af::SUCCESS) {
    return af::SUCCESS;
  }
  if (!ascendcperf_v2::IsBroadcastFallback(node_info)) {
    return new_status;
  }
  // Only a classified unsupported implementation branch is delegated to the legacy model.
  return LegacyBroadcastPerf(input_shapes, output_shapes, node, perf_res);
}
}  // namespace ascir_v2

REGISTER_EVAL_FUNC_TAG(kStore, V2, ascir_v2::StoreApiV2);
REGISTER_EVAL_FUNC_TAG(kLoad, V2, ascir_v2::LoadApi);
REGISTER_EVAL_FUNC_TAG(kNddma, V2, ascir_v2::NddmaApi);
REGISTER_EVAL_FUNC_TAG(kGe, V2, ascir_v2::CompareGeApi);
REGISTER_EVAL_FUNC_TAG(kEq, V2, ascir_v2::CompareEqApi);
REGISTER_EVAL_FUNC_TAG(kNe, V2, ascir_v2::CompareNeApi);
REGISTER_EVAL_FUNC_TAG(kGt, V2, ascir_v2::CompareGtApi);
REGISTER_EVAL_FUNC_TAG(kLe, V2, ascir_v2::CompareLeApi);
REGISTER_EVAL_FUNC_TAG(kLt, V2, ascir_v2::CompareLtApi);
REGISTER_EVAL_FUNC_TAG(kAbs, V2, ascir_v2::AbsApi);
REGISTER_EVAL_FUNC_TAG(kExp, V2, ascir_v2::ExpApi);
REGISTER_EVAL_FUNC_TAG(kLn, V2, ascir_v2::LnApi);
REGISTER_EVAL_FUNC_TAG(kSqrt, V2, ascir_v2::SqrtApi);
REGISTER_EVAL_FUNC_TAG(kRsqrt, V2, ascir_v2::RsqrtApi);
REGISTER_EVAL_FUNC_TAG(kDiv, V2, ascir_v2::DivApi);
REGISTER_EVAL_FUNC_TAG(kReciprocal, V2, ascir_v2::ReciprocalApi);
REGISTER_EVAL_FUNC_TAG(kRelu, V2, ascir_v2::ReluApi);
REGISTER_EVAL_FUNC_TAG(kMax, V2, ascir_reduce_v2::MaxApi);
REGISTER_EVAL_FUNC_TAG(kMin, V2, ascir_reduce_v2::MinApi);
REGISTER_EVAL_FUNC_TAG(kMaximum, V2, ascir_reduce_v2::ElementwiseMaxApi);
REGISTER_EVAL_FUNC_TAG(kMinimum, V2, ascir_reduce_v2::ElementwiseMinApi);
REGISTER_EVAL_FUNC_TAG(kAny, V2, ascir_reduce_v2::AnyApi);
REGISTER_EVAL_FUNC_TAG(kAll, V2, ascir_reduce_v2::AllApi);
REGISTER_EVAL_FUNC_TAG(kReduceMax, V2, ascir_reduce_v2::ReduceMaxApi);
REGISTER_EVAL_FUNC_TAG(kReduceMin, V2, ascir_reduce_v2::ReduceMinApi);
REGISTER_EVAL_FUNC_TAG(kReduceAny, V2, ascir_reduce_v2::ReduceAnyApi);
REGISTER_EVAL_FUNC_TAG(kReduceAll, V2, ascir_reduce_v2::ReduceAllApi);
REGISTER_EVAL_FUNC_TAG(kReduceSum, V2, ascir_reduce_v2::ReduceSumApi);
REGISTER_EVAL_FUNC_TAG(kReduceMean, V2, ascir_reduce_v2::ReduceMeanApi);
REGISTER_EVAL_FUNC_TAG(kReduceProd, V2, ascir_reduce_v2::ReduceProdApi);
REGISTER_EVAL_FUNC_TAG(kArgmax, V2, ascir_reduce_v2::ArgmaxApi);
REGISTER_EVAL_FUNC_TAG(kArgMaxMultiRPhase1, V2, ascir_reduce_v2::ArgMaxMultiRPhase1Api);
REGISTER_EVAL_FUNC_TAG(kArgMaxMultiRPhase2, V2, ascir_reduce_v2::ArgMaxMultiRPhase2Api);
REGISTER_EVAL_FUNC_TAG(kArgmaxWithValue, V2, ascir_reduce_v2::ArgmaxWithValueApi);
REGISTER_EVAL_FUNC_TAG(kArgMaxMultiRPhase2WithValue, V2, ascir_reduce_v2::ArgMaxMultiRPhase2WithValueApi);
REGISTER_EVAL_FUNC_TAG(kArgmin, V2, ascir_reduce_v2::ArgminApi);
REGISTER_EVAL_FUNC_TAG(kArgMinMultiRPhase1, V2, ascir_reduce_v2::ArgminApi);
REGISTER_EVAL_FUNC_TAG(kArgMinMultiRPhase2, V2, ascir_reduce_v2::ArgminApi);
REGISTER_EVAL_FUNC_TAG(kArgminWithValue, V2, ascir_reduce_v2::ArgminApi);
REGISTER_EVAL_FUNC_TAG(kArgMinMultiRPhase2WithValue, V2, ascir_reduce_v2::ArgminApi);
REGISTER_EVAL_FUNC_TAG(kNeg, V2, ascir_v2::NegApi);
REGISTER_EVAL_FUNC_TAG(kMean, V2, ascir_reduce_v2::MeanApi);
REGISTER_EVAL_FUNC_TAG(kAdd, V2, ascir_v2::AddApi);
REGISTER_EVAL_FUNC_TAG(kSub, V2, ascir_v2::SubApi);
REGISTER_EVAL_FUNC_TAG(kMul, V2, ascir_v2::MulApi);
REGISTER_EVAL_FUNC_TAG(kProd, V2, ascir_reduce_v2::ProdApi);
REGISTER_EVAL_FUNC_TAG(kLeakyRelu, V2, ascir_v2::LeakyReluApi);
REGISTER_EVAL_FUNC_TAG(kCast, V2, ascir_v2::CastApi);
REGISTER_EVAL_FUNC_TAG(kCeil2Int, V2, ascir_v2::Ceil2IntApi);
REGISTER_EVAL_FUNC_TAG(kSum, V2, ascir_reduce_v2::SumApi);
REGISTER_EVAL_FUNC_TAG(kRemovePad, V2, ascir_v2::RemovePadApi);
REGISTER_EVAL_FUNC_TAG(kWhere, V2, ascir_v2::WhereApi);
REGISTER_EVAL_FUNC_TAG(kBroadcast, V2, ascir_v2::BroadcastApiV2);
REGISTER_EVAL_FUNC_TAG(kPow, V2, ascir_v2::PowApi);
REGISTER_EVAL_FUNC_TAG(kErf, V2, ascir_v2::ErfApi);
REGISTER_EVAL_FUNC_TAG(kTanh, V2, ascir_v2::TanhApi);
REGISTER_EVAL_FUNC_TAG(kSigmoid, V2, ascir_v2::SigmoidApi);
REGISTER_EVAL_FUNC_TAG(kGelu, V2, ascir_v2::GeluApi);
REGISTER_EVAL_FUNC_TAG(kSign, V2, ascir_v2::SignApi);
REGISTER_EVAL_FUNC_TAG(kLogicalNot, V2, ascir_v2::LogicalNotApi);
REGISTER_EVAL_FUNC_TAG(kLogicalOr, V2, ascir_v2::LogicalOrApi);
REGISTER_EVAL_FUNC_TAG(kLogicalAnd, V2, ascir_v2::LogicalAndApi);
REGISTER_EVAL_FUNC_TAG(kClipByValue, V2, ascir_v2::ClipByValueApi);
REGISTER_EVAL_FUNC_TAG(kBitwiseAnd, V2, ascir_v2::BitwiseAndApi);
REGISTER_EVAL_FUNC_TAG(kFloorDiv, V2, ascir_v2::FloorDivApi);
REGISTER_EVAL_FUNC_TAG(kIsnan, V2, ascir_v2::IsNanApi);
REGISTER_EVAL_FUNC_TAG(kIsFinite, V2, ascir_v2::IsFiniteApi);
REGISTER_EVAL_FUNC_TAG(kIsInf, V2, ascir_v2::IsInfApi);
REGISTER_EVAL_FUNC_TAG(kTranspose, V2, ascir_v2::TransposeApi);
REGISTER_EVAL_FUNC_TAG(kGather, V2, GatherApiV2);
ApiPerfRegister<ApiPerf> add_api_perf_v2(ApiPerfRegisterV2(kAdd, kAdd + "V2", nullptr, &perf_param_table_v2,
                                                           &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> gather_api_perf_v2(ApiPerfRegisterV2(kGather, kGather + "V2", nullptr, &perf_param_table_v2,
                                                              &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> indirect_load_api_perf_v2(ApiPerfRegisterV2(kIndirectLoad, ascir_v2::IndirectLoadApi, nullptr,
                                                                     &perf_param_table_v2,
                                                                     &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> abs_api_perf_v2(ApiPerfRegisterV2(kAbs, kAbs + "V2", nullptr, &perf_param_table_v2,
                                                           &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> broadcast_api_perf_v2(ApiPerfRegisterV2(kBroadcast, GetPerfFunc(kBroadcast + "V2"), nullptr,
                                                                 &perf_param_table_v2,
                                                                 &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> cast_api_perf_v2(ApiPerfRegisterV2(kCast, kCast + "V2", nullptr, &perf_param_table_v2,
                                                            &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> div_api_perf_v2(ApiPerfRegisterV2(kDiv, kDiv + "V2", nullptr, &perf_param_table_v2,
                                                           &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> erf_api_perf_v2(ApiPerfRegisterV2(kErf, kErf + "V2", nullptr, &perf_param_table_v2,
                                                           &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> exp_api_perf_v2(ApiPerfRegisterV2(kExp, kExp + "V2", nullptr, &perf_param_table_v2,
                                                           &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> exp2_api_perf_v2(ApiPerfRegisterV2(kExp2, kExp2 + "V2", nullptr, &perf_param_table_v2,
                                                            &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> floor_api_perf_v2(ApiPerfRegisterV2(kFloor, kFloor + "V2", nullptr, &perf_param_table_v2,
                                                             &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> fma_api_perf_v2(ApiPerfRegisterV2(kFma, kFma + "V2", nullptr, &perf_param_table_v2,
                                                           &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> bitwise_not_api_perf_v2(ApiPerfRegisterV2(kBitwiseNot, kUnitVector, nullptr,
                                                                   &perf_param_table_v2,
                                                                   &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> bitwise_or_api_perf_v2(ApiPerfRegisterV2(kBitwiseOr, kUnitVector, nullptr,
                                                                  &perf_param_table_v2,
                                                                  &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> bitwise_xor_api_perf_v2(ApiPerfRegisterV2(kBitwiseXor, kUnitVector, nullptr,
                                                                   &perf_param_table_v2,
                                                                   &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> ceil_api_perf_v2(ApiPerfRegisterV2(kCeil, kUnitVector, nullptr, &perf_param_table_v2,
                                                            &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> cos_api_perf_v2(ApiPerfRegisterV2(kCos, kUnitVector, nullptr, &perf_param_table_v2,
                                                           &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> acos_api_perf_v2(ApiPerfRegisterV2(kAcos, kUnitVector, nullptr, &perf_param_table_v2,
                                                            &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> cosh_api_perf_v2(ApiPerfRegisterV2(kCosh, kUnitVector, nullptr, &perf_param_table_v2,
                                                            &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> atan2_api_perf_v2(ApiPerfRegisterV2(kAtan2, kUnitVector, nullptr, &perf_param_table_v2,
                                                             &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> copysign_api_perf_v2(ApiPerfRegisterV2(kCopySign, kUnitVector, nullptr, &perf_param_table_v2,
                                                                &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> ceil2int_api_perf_v2(ApiPerfRegisterV2(kCeil2Int, kCeil2Int + "V2", nullptr,
                                                                &perf_param_table_v2,
                                                                &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> logical_and_api_perf_v2(ApiPerfRegisterV2(kLogicalAnd, kLogicalAnd + "V2", nullptr,
                                                                   &perf_param_table_v2,
                                                                   &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> logical_or_api_perf_v2(ApiPerfRegisterV2(kLogicalOr, kLogicalOr + "V2", nullptr,
                                                                  &perf_param_table_v2,
                                                                  &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> logical_not_api_perf_v2(ApiPerfRegisterV2(kLogicalNot, kLogicalNot + "V2", nullptr,
                                                                   &perf_param_table_v2,
                                                                   &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> maximum_api_perf_v2(ApiPerfRegisterV2(kMaximum, kMaximum + "V2", nullptr, &perf_param_table_v2,
                                                               &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> minimum_api_perf_v2(ApiPerfRegisterV2(kMinimum, kMinimum + "V2", nullptr, &perf_param_table_v2,
                                                               &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> max_api_perf_v2(ApiPerfRegisterV2(kMax, kMax + "V2", nullptr, &perf_param_table_v2,
                                                           &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> reduce_max_api_perf_v2(ApiPerfRegisterV2(kReduceMax, kReduceMax + "V2", nullptr,
                                                                  &perf_param_table_v2,
                                                                  &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> argmax_api_perf_v2(ApiPerfRegisterV2(kArgmax, kArgmax + "V2", nullptr, &perf_param_table_v2,
                                                              &arg_reduce_tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> argmax_multir_phase1_api_perf_v2(
    ApiPerfRegisterV2(kArgMaxMultiRPhase1, kArgMaxMultiRPhase1 + "V2", nullptr, &perf_param_table_v2,
                      &arg_reduce_tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> argmax_multir_phase2_api_perf_v2(
    ApiPerfRegisterV2(kArgMaxMultiRPhase2, kArgMaxMultiRPhase2 + "V2", nullptr, &perf_param_table_v2,
                      &arg_reduce_tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> argmax_with_value_api_perf_v2(ApiPerfRegisterV2(kArgmaxWithValue, kArgmaxWithValue + "V2",
                                                                         nullptr, &perf_param_table_v2,
                                                                         &arg_reduce_tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> argmax_multir_phase2_with_value_api_perf_v2(
    ApiPerfRegisterV2(kArgMaxMultiRPhase2WithValue, kArgMaxMultiRPhase2WithValue + "V2", nullptr, &perf_param_table_v2,
                      &arg_reduce_tiling_schedule_config_table_v2));
// Min uses the same loop/workspace geometry and schedule policy, with direction-specific compute instructions.
ApiPerfRegister<ApiPerf> argmin_api_perf_v2(ApiPerfRegisterV2(kArgmin, kArgmin + "V2", nullptr, &perf_param_table_v2,
                                                              &arg_reduce_tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> argmin_phase1_api_perf_v2(ApiPerfRegisterV2(kArgMinMultiRPhase1, kArgMinMultiRPhase1 + "V2",
                                                                     nullptr, &perf_param_table_v2,
                                                                     &arg_reduce_tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> argmin_phase2_api_perf_v2(ApiPerfRegisterV2(kArgMinMultiRPhase2, kArgMinMultiRPhase2 + "V2",
                                                                     nullptr, &perf_param_table_v2,
                                                                     &arg_reduce_tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> argmin_with_value_api_perf_v2(ApiPerfRegisterV2(kArgminWithValue, kArgminWithValue + "V2",
                                                                         nullptr, &perf_param_table_v2,
                                                                         &arg_reduce_tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> argmin_phase2_with_value_api_perf_v2(
    ApiPerfRegisterV2(kArgMinMultiRPhase2WithValue, kArgMinMultiRPhase2WithValue + "V2", nullptr, &perf_param_table_v2,
                      &arg_reduce_tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> min_api_perf_v2(ApiPerfRegisterV2(kMin, kMin + "V2", nullptr, &perf_param_table_v2,
                                                           &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> reduce_min_api_perf_v2(ApiPerfRegisterV2(kReduceMin, kReduceMin + "V2", nullptr,
                                                                  &perf_param_table_v2,
                                                                  &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> mul_api_perf_v2(ApiPerfRegisterV2(kMul, kMul + "V2", nullptr, &perf_param_table_v2,
                                                           &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> neg_api_perf_v2(ApiPerfRegisterV2(kNeg, kNeg + "V2", nullptr, &perf_param_table_v2,
                                                           &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> reciprocal_api_perf_v2(ApiPerfRegisterV2(kReciprocal, kReciprocal + "V2", nullptr,
                                                                  &perf_param_table_v2,
                                                                  &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> relu_api_perf_v2(ApiPerfRegisterV2(kRelu, kRelu + "V2", nullptr, &perf_param_table_v2,
                                                            &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> remove_pad_api_perf_v2(ApiPerfRegisterV2(kRemovePad, kRemovePad + "V2", nullptr,
                                                                  &perf_param_table_v2,
                                                                  &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> rsqrt_api_perf_v2(ApiPerfRegisterV2(kRsqrt, kRsqrt + "V2", nullptr, &perf_param_table_v2,
                                                             &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> sign_api_perf_v2(ApiPerfRegisterV2(kSign, kSign + "V2", nullptr, &perf_param_table_v2,
                                                            &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> sqrt_api_perf_v2(ApiPerfRegisterV2(kSqrt, kSqrt + "V2", nullptr, &perf_param_table_v2,
                                                            &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> sub_api_perf_v2(ApiPerfRegisterV2(kSub, kSub + "V2", nullptr, &perf_param_table_v2,
                                                           &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> tanh_api_perf_v2(ApiPerfRegisterV2(kTanh, kTanh + "V2", nullptr, &perf_param_table_v2,
                                                            &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> sin_api_perf_v2(ApiPerfRegisterV2(kSin, kSin + "V2", nullptr, &perf_param_table_v2,
                                                           &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> asin_api_perf_v2(ApiPerfRegisterV2(kAsin, kUnitVector, nullptr, &perf_param_table_v2,
                                                            &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> asinh_api_perf_v2(ApiPerfRegisterV2(kAsinh, kUnitVector, nullptr, &perf_param_table_v2,
                                                             &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> atan_api_perf_v2(ApiPerfRegisterV2(kAtan, kUnitVector, nullptr, &perf_param_table_v2,
                                                            &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> atanh_api_perf_v2(ApiPerfRegisterV2(kAtanh, kUnitVector, nullptr, &perf_param_table_v2,
                                                             &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> digamma_api_perf_v2(ApiPerfRegisterV2(kDigamma, kUnitVector, nullptr, &perf_param_table_v2,
                                                               &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> erfc_api_perf_v2(ApiPerfRegisterV2(kErfc, kUnitVector, nullptr, &perf_param_table_v2,
                                                            &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> erfcx_api_perf_v2(ApiPerfRegisterV2(kErfcx, kUnitVector, nullptr, &perf_param_table_v2,
                                                             &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> acosh_api_perf_v2(ApiPerfRegisterV2(kAcosh, kUnitVector, nullptr, &perf_param_table_v2,
                                                             &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> rshift_api_perf_v2(ApiPerfRegisterV2(kRShift, kRShift + "V2", nullptr, &perf_param_table_v2,
                                                              &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> where_api_perf_v2(ApiPerfRegisterV2(kWhere, kWhere + "V2", nullptr, &perf_param_table_v2,
                                                             &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> select_api_perf_v2(ApiPerfRegisterV2(kSelect, kWhere + "V2", nullptr, &perf_param_table_v2,
                                                              &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> ge_api_perf_v2(ApiPerfRegisterV2(kGe, kGe + "V2", nullptr, &perf_param_table_v2,
                                                          &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> eq_api_perf_v2(ApiPerfRegisterV2(kEq, kEq + "V2", nullptr, &perf_param_table_v2,
                                                          &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> ne_api_perf_v2(ApiPerfRegisterV2(kNe, kNe + "V2", nullptr, &perf_param_table_v2,
                                                          &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> gt_api_perf_v2(ApiPerfRegisterV2(kGt, kGt + "V2", nullptr, &perf_param_table_v2,
                                                          &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> le_api_perf_v2(ApiPerfRegisterV2(kLe, kLe + "V2", nullptr, &perf_param_table_v2,
                                                          &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> lt_api_perf_v2(ApiPerfRegisterV2(kLt, kLt + "V2", nullptr, &perf_param_table_v2,
                                                          &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> ub2ub_api_perf_v2(ApiPerfRegisterV2(kUb2ub, kUb2ub, nullptr, &perf_param_table_v2,
                                                             &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> load_api_perf_v2(ApiPerfRegisterV2(kLoad, kLoad + "V2", nullptr, &perf_param_table_v2,
                                                            &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> store_api_perf_v2(ApiPerfRegisterV2(kStore, kStore + "V2", nullptr, &perf_param_table_v2,
                                                             &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> nddma_api_perf_v2(ApiPerfRegisterV2(kNddma, kNddma + "V2", nullptr, &perf_param_table_v2,
                                                             &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> all_api_perf_v2(ApiPerfRegisterV2(kAll, kAll + "V2", nullptr, &perf_param_table_v2,
                                                           &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> reduce_all_api_perf_v2(ApiPerfRegisterV2(kReduceAll, kReduceAll + "V2", nullptr,
                                                                  &perf_param_table_v2,
                                                                  &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> any_api_perf_v2(ApiPerfRegisterV2(kAny, kAny + "V2", nullptr, &perf_param_table_v2,
                                                           &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> reduce_any_api_perf_v2(ApiPerfRegisterV2(kReduceAny, kReduceAny + "V2", nullptr,
                                                                  &perf_param_table_v2,
                                                                  &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> reduce_mean_api_perf_v2(ApiPerfRegisterV2(kReduceMean, kReduceMean + "V2", nullptr,
                                                                   &perf_param_table_v2,
                                                                   &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> reduce_prod_api_perf_v2(ApiPerfRegisterV2(kReduceProd, kReduceProd + "V2", nullptr,
                                                                   &perf_param_table_v2,
                                                                   &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> reduce_sum_api_perf_v2(ApiPerfRegisterV2(kReduceSum, kReduceSum + "V2", nullptr,
                                                                  &perf_param_table_v2,
                                                                  &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> mean_api_perf_v2(ApiPerfRegisterV2(kMean, kMean + "V2", nullptr, &perf_param_table_v2,
                                                            &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> prod_api_perf_v2(ApiPerfRegisterV2(kProd, kProd + "V2", nullptr, &perf_param_table_v2,
                                                            &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> sum_api_perf_v2(ApiPerfRegisterV2(kSum, kSum + "V2", nullptr, &perf_param_table_v2,
                                                           &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> softmax_api_perf_v2(ApiPerfRegisterV2(kSoftmax, ascir_v2::SoftmaxApi, nullptr,
                                                               &perf_param_table_v2, &tiling_schedule_config_table_v2));
// 不需要建模的ASCIR
ApiPerfRegister<ApiPerf> data_api_perf_v2(ApiPerfRegisterV2(kData, DefaultGetPerf, nullptr, &perf_param_table_v2,
                                                            &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> scalar_api_perf_v2(ApiPerfRegisterV2(kScalar, DefaultGetPerf, nullptr, &perf_param_table_v2,
                                                              &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> scalar_data_api_perf_v2(ApiPerfRegisterV2(kScalarData, DefaultGetPerf, nullptr,
                                                                   &perf_param_table_v2,
                                                                   &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> index_expr_api_perf_v2(ApiPerfRegisterV2(kIndexExpr, DefaultGetPerf, nullptr,
                                                                  &perf_param_table_v2,
                                                                  &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> output_api_perf_v2(ApiPerfRegisterV2(kOutput, DefaultGetPerf, nullptr, &perf_param_table_v2,
                                                              &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> workspace_api_perf_v2(ApiPerfRegisterV2(kWorkspace, DefaultGetPerf, nullptr,
                                                                 &perf_param_table_v2,
                                                                 &tiling_schedule_config_table_v2));
// 目前无建模的ASCIR
ApiPerfRegister<ApiPerf> pad_api_perf_v2(ApiPerfRegisterV2(kPad, kUnitVector, nullptr, &perf_param_table_v2,
                                                           &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> round_api_perf_v2(ApiPerfRegisterV2(kRound, kUnitVector, nullptr, &perf_param_table_v2,
                                                             &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> nop_api_perf_v2(ApiPerfRegisterV2(kNop, kUnitVector, nullptr, &perf_param_table_v2,
                                                           &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> ln_api_perf_v2(ApiPerfRegisterV2(kLn, kLn + "V2", nullptr, &perf_param_table_v2,
                                                          &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> floor_to_int_api_perf_v2(ApiPerfRegisterV2(kFloorToInt, kFloorToInt + "V2", nullptr,
                                                                    &perf_param_table_v2,
                                                                    &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> fmod_api_perf_v2(ApiPerfRegisterV2(kFmod, kFmod + "V2", nullptr, &perf_param_table_v2,
                                                            &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> hypot_api_perf_v2(ApiPerfRegisterV2(kHypot, kHypot + "V2", nullptr, &perf_param_table_v2,
                                                             &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> lgamma_api_perf_v2(ApiPerfRegisterV2(kLgamma, kLgamma + "V2", nullptr, &perf_param_table_v2,
                                                              &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> log10_api_perf_v2(ApiPerfRegisterV2(kLog10, kLog10 + "V2", nullptr, &perf_param_table_v2,
                                                             &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> logical_xor_api_perf_v2(ApiPerfRegisterV2(kLogicalXor, kLogicalXor + "V2", nullptr,
                                                                   &perf_param_table_v2,
                                                                   &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> log1p_api_perf_v2(ApiPerfRegisterV2(kLog1p, kLog1p + "V2", nullptr, &perf_param_table_v2,
                                                             &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> expm1_api_perf_v2(ApiPerfRegisterV2(kExpm1, kExpm1 + "V2", nullptr, &perf_param_table_v2,
                                                             &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> elu_api_perf_v2(ApiPerfRegisterV2(kElu, kElu + "V2", nullptr, &perf_param_table_v2,
                                                           &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> log2_api_perf_v2(ApiPerfRegisterV2(kLog2, kLog2 + "V2", nullptr, &perf_param_table_v2,
                                                            &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> lShift_api_perf_v2(ApiPerfRegisterV2(kLShift, kLShift + "V2", nullptr, &perf_param_table_v2,
                                                              &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> mod_api_perf_v2(ApiPerfRegisterV2(kMod, kMod + "V2", nullptr, &perf_param_table_v2,
                                                           &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> isnan_api_perf_v2(ApiPerfRegisterV2(kIsnan, kIsnan + "V2", nullptr, &perf_param_table_v2,
                                                             &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> isfinite_api_perf_v2(ApiPerfRegisterV2(kIsFinite, kIsFinite + "V2", nullptr,
                                                                &perf_param_table_v2,
                                                                &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> isinf_api_perf_v2(ApiPerfRegisterV2(kIsInf, kIsInf + "V2", nullptr, &perf_param_table_v2,
                                                             &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> maskedfill_api_perf_v2(ApiPerfRegisterV2(kMaskedFill, kUnitVector, nullptr,
                                                                  &perf_param_table_v2,
                                                                  &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> sigmoid_api_perf_v2(ApiPerfRegisterV2(kSigmoid, kSigmoid + "V2", nullptr, &perf_param_table_v2,
                                                               &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> true_div_api_perf_v2(ApiPerfRegisterV2(kTrueDiv, kDiv + "V2", nullptr, &perf_param_table_v2,
                                                                &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> pow_api_perf_v2(ApiPerfRegisterV2(kPow, kPow + "V2", nullptr, &perf_param_table_v2,
                                                           &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> clip_by_value_api_perf_v2(ApiPerfRegisterV2(kClipByValue, kClipByValue + "V2", nullptr,
                                                                     &perf_param_table_v2,
                                                                     &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> concat_api_perf_v2(ApiPerfRegisterV2(kConcat, kUnitVector, nullptr, &perf_param_table_v2,
                                                              &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> leaky_relu_api_perf_v2(ApiPerfRegisterV2(kLeakyRelu, kLeakyRelu + "V2", nullptr,
                                                                  &perf_param_table_v2,
                                                                  &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> bitwise_and_api_perf_v2(ApiPerfRegisterV2(kBitwiseAnd, kBitwiseAnd + "V2", nullptr,
                                                                   &perf_param_table_v2,
                                                                   &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> transpose_api_perf_v2(ApiPerfRegisterV2(kTranspose, kTranspose + "V2", nullptr,
                                                                 &perf_param_table_v2,
                                                                 &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> floor_div_api_perf_v2(ApiPerfRegisterV2(kFloorDiv, kFloorDiv + "V2", nullptr,
                                                                 &perf_param_table_v2,
                                                                 &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> gelu_api_perf_v2(ApiPerfRegisterV2(kGelu, kGelu + "V2", nullptr, &perf_param_table_v2,
                                                            &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> trunc_api_perf_v2(ApiPerfRegisterV2(kTrunc, kTrunc + "V2", nullptr, &perf_param_table_v2,
                                                             &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> tan_api_perf_v2(ApiPerfRegisterV2(kTan, kTan + "V2", nullptr, &perf_param_table_v2,
                                                           &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> sinh_api_perf_v2(ApiPerfRegisterV2(kSinh, kSinh + "V2", nullptr, &perf_param_table_v2,
                                                            &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> trunc_div_api_perf_v2(ApiPerfRegisterV2(kTruncDiv, kTruncDiv + "V2", nullptr,
                                                                 &perf_param_table_v2,
                                                                 &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> trunc_to_int_api_perf_v2(ApiPerfRegisterV2(kTruncToInt, kTruncToInt + "V2", nullptr,
                                                                    &perf_param_table_v2,
                                                                    &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> round_to_int_api_perf_v2(ApiPerfRegisterV2(kRoundToInt, kRoundToInt + "V2", nullptr,
                                                                    &perf_param_table_v2,
                                                                    &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> xor_api_perf_v2(ApiPerfRegisterV2(kXor, kXor + "V2", nullptr, &perf_param_table_v2,
                                                           &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> remainder_api_perf_v2(ApiPerfRegisterV2(kRemainder, kRemainder + "V2", nullptr,
                                                                 &perf_param_table_v2,
                                                                 &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> modified_bessel_i0_api_perf_v2(ApiPerfRegisterV2(kModifiedBesselI0, kUnitVector, nullptr,
                                                                          &perf_param_table_v2,
                                                                          &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> modified_bessel_i1_api_perf_v2(ApiPerfRegisterV2(kModifiedBesselI1, kUnitVector, nullptr,
                                                                          &perf_param_table_v2,
                                                                          &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> modified_bessel_k0_api_perf_v2(ApiPerfRegisterV2(kModifiedBesselK0, kUnitVector, nullptr,
                                                                          &perf_param_table_v2,
                                                                          &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> modified_bessel_k1_api_perf_v2(ApiPerfRegisterV2(kModifiedBesselK1, kUnitVector, nullptr,
                                                                          &perf_param_table_v2,
                                                                          &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> i0_api_perf_v2(ApiPerfRegisterV2(kI0, kUnitVector, nullptr, &perf_param_table_v2,
                                                          &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> i0e_api_perf_v2(ApiPerfRegisterV2(kI0e, kUnitVector, nullptr, &perf_param_table_v2,
                                                           &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> i1e_api_perf_v2(ApiPerfRegisterV2(kI1e, kUnitVector, nullptr, &perf_param_table_v2,
                                                           &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> i1_api_perf_v2(ApiPerfRegisterV2(kI1, kUnitVector, nullptr, &perf_param_table_v2,
                                                          &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> identity_api_perf_v2(ApiPerfRegisterV2(kIdentity, kUnitVector, nullptr, &perf_param_table_v2,
                                                                &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> device_assert_async_api_perf_v2(ApiPerfRegisterV2(kDeviceAssertAsync, kUnitVector, nullptr,
                                                                           &perf_param_table_v2,
                                                                           &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> inline_asm_elementwise_api_perf_v2(ApiPerfRegisterV2(kInlineAsmElementwise, kUnitVector,
                                                                              nullptr, &perf_param_table_v2,
                                                                              &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> masked_api_perf_v2(ApiPerfRegisterV2(kMasked, kUnitVector, nullptr, &perf_param_table_v2,
                                                              &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> randint64_api_perf_v2(ApiPerfRegisterV2(kRandint64, kUnitVector, nullptr, &perf_param_table_v2,
                                                                 &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> xor_sum_api_perf_v2(ApiPerfRegisterV2(kXorSum, kUnitVector, nullptr, &perf_param_table_v2,
                                                               &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> welford_api_perf_v2(ApiPerfRegisterV2(kWelford, kUnitVector, nullptr, &perf_param_table_v2,
                                                               &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> scan_api_perf_v2(ApiPerfRegisterV2(kScan, kUnitVector, nullptr, &perf_param_table_v2,
                                                            &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> store_reduction_api_perf_v2(ApiPerfRegisterV2(kStoreReduction, kUnitVector, nullptr,
                                                                       &perf_param_table_v2,
                                                                       &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> bessel_j0_api_perf_v2(ApiPerfRegisterV2(kBesselJ0, kUnitVector, nullptr, &perf_param_table_v2,
                                                                 &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> bessel_j1_api_perf_v2(ApiPerfRegisterV2(kBesselJ1, kUnitVector, nullptr, &perf_param_table_v2,
                                                                 &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> bessel_y0_api_perf_v2(ApiPerfRegisterV2(kBesselY0, kUnitVector, nullptr, &perf_param_table_v2,
                                                                 &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> bessel_y1_api_perf_v2(ApiPerfRegisterV2(kBesselY1, kUnitVector, nullptr, &perf_param_table_v2,
                                                                 &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> scaled_modified_bessel_k0_api_perf_v2(ApiPerfRegisterV2(kScaledModifiedBesselK0, kUnitVector,
                                                                                 nullptr, &perf_param_table_v2,
                                                                                 &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> scaled_modified_bessel_k1_api_perf_v2(ApiPerfRegisterV2(kScaledModifiedBesselK1, kUnitVector,
                                                                                 nullptr, &perf_param_table_v2,
                                                                                 &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> spherical_bessel_j0_api_perf_v2(ApiPerfRegisterV2(kSphericalBesselJ0, kUnitVector, nullptr,
                                                                           &perf_param_table_v2,
                                                                           &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> igamma_api_perf_v2(ApiPerfRegisterV2(kIgamma, kUnitVector, nullptr, &perf_param_table_v2,
                                                              &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> igammac_api_perf_v2(ApiPerfRegisterV2(kIgammac, kUnitVector, nullptr, &perf_param_table_v2,
                                                               &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> zeta_api_perf_v2(ApiPerfRegisterV2(kZeta, kUnitVector, nullptr, &perf_param_table_v2,
                                                            &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> ndtr_api_perf_v2(ApiPerfRegisterV2(kNdtr, kUnitVector, nullptr, &perf_param_table_v2,
                                                            &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> ndtri_api_perf_v2(ApiPerfRegisterV2(kNdtri, kUnitVector, nullptr, &perf_param_table_v2,
                                                             &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> logndtr_api_perf_v2(ApiPerfRegisterV2(kLogNdtr, kUnitVector, nullptr, &perf_param_table_v2,
                                                               &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> nextafter_api_perf_v2(ApiPerfRegisterV2(kNextAfter, kUnitVector, nullptr, &perf_param_table_v2,
                                                                 &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> bucketize_api_perf_v2(ApiPerfRegisterV2(kBucketize, kUnitVector, nullptr, &perf_param_table_v2,
                                                                 &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> polygamma_api_perf_v2(ApiPerfRegisterV2(kPolyGamma, kUnitVector, nullptr, &perf_param_table_v2,
                                                                 &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> signbit_api_perf_v2(ApiPerfRegisterV2(kSignBit, kUnitVector, nullptr, &perf_param_table_v2,
                                                               &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> frexp_api_perf_v2(ApiPerfRegisterV2(kFrexp, kUnitVector, nullptr, &perf_param_table_v2,
                                                             &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> shifted_chebyshev_polynomial_t_api_perf_v2(ApiPerfRegisterV2(
    kShiftedChebyshevPolynomialT, kUnitVector, nullptr, &perf_param_table_v2, &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> shifted_chebyshev_polynomial_u_api_perf_v2(ApiPerfRegisterV2(
    kShiftedChebyshevPolynomialU, kUnitVector, nullptr, &perf_param_table_v2, &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> shifted_chebyshev_polynomial_v_api_perf_v2(ApiPerfRegisterV2(
    kShiftedChebyshevPolynomialV, kUnitVector, nullptr, &perf_param_table_v2, &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> shifted_chebyshev_polynomial_w_api_perf_v2(ApiPerfRegisterV2(
    kShiftedChebyshevPolynomialW, kUnitVector, nullptr, &perf_param_table_v2, &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> chebyshev_polynomial_t_api_perf_v2(ApiPerfRegisterV2(kChebyshevPolynomialT, kUnitVector,
                                                                              nullptr, &perf_param_table_v2,
                                                                              &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> chebyshev_polynomial_u_api_perf_v2(ApiPerfRegisterV2(kChebyshevPolynomialU, kUnitVector,
                                                                              nullptr, &perf_param_table_v2,
                                                                              &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> chebyshev_polynomial_v_api_perf_v2(ApiPerfRegisterV2(kChebyshevPolynomialV, kUnitVector,
                                                                              nullptr, &perf_param_table_v2,
                                                                              &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> chebyshev_polynomial_w_api_perf_v2(ApiPerfRegisterV2(kChebyshevPolynomialW, kUnitVector,
                                                                              nullptr, &perf_param_table_v2,
                                                                              &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> hermite_polynomial_h_api_perf_v2(ApiPerfRegisterV2(kHermitePolynomialH, kUnitVector, nullptr,
                                                                            &perf_param_table_v2,
                                                                            &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> hermite_polynomial_he_api_perf_v2(ApiPerfRegisterV2(kHermitePolynomialHe, kUnitVector, nullptr,
                                                                             &perf_param_table_v2,
                                                                             &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> laguerre_polynomial_l_api_perf_v2(ApiPerfRegisterV2(kLaguerrePolynomialL, kUnitVector, nullptr,
                                                                             &perf_param_table_v2,
                                                                             &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> legendre_polynomial_p_api_perf_v2(ApiPerfRegisterV2(kLegendrePolynomialP, kUnitVector, nullptr,
                                                                             &perf_param_table_v2,
                                                                             &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> airy_ai_api_perf_v2(ApiPerfRegisterV2(kAiryAi, kUnitVector, nullptr, &perf_param_table_v2,
                                                               &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> erfinv_api_perf_v2(ApiPerfRegisterV2(kErfinv, kUnitVector, nullptr, &perf_param_table_v2,
                                                              &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> rand_api_perf_v2(ApiPerfRegisterV2(kRand, ascir_rand_v2::RandApi, nullptr,
                                                            &perf_param_table_v2, &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> randn_api_perf_v2(ApiPerfRegisterV2(kRandn, ascir_rand_v2::RandnApi, nullptr,
                                                             &perf_param_table_v2, &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> rand_int_api_perf_v2(ApiPerfRegisterV2(kRandInt, kUnitVector, nullptr, &perf_param_table_v2,
                                                                &tiling_schedule_config_table_v2));
ApiPerfRegister<ApiPerf> square_api_perf_v2(ApiPerfRegisterV2(kSquare, kSquare + "V2", nullptr, &perf_param_table_v2,
                                                              &tiling_schedule_config_table_v2));

ApiPerfRegister<ApiPerf> vector_func_api_perf(kVectorFunc, DefaultGetPerf, nullptr, &perf_param_table_v2,
                                              &tiling_schedule_config_table_v2);
}  // namespace

af::Status IndirectLoadPerf(const std::vector<TensorShapeInfo> &input_shapes,
                            const std::vector<TensorShapeInfo> &output_shapes, const NodeInfo &node,
                            PerfOutputInfo &perf) {
  return ascir_v2::IndirectLoadApi(input_shapes, output_shapes, node, perf);
}
}  // namespace att
