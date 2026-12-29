/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "v35/att/api_perf_register/indirect_load_perf.h"

#include <limits>
#include <numeric>
#include "api_perf_register/utils/api_perf_utils.h"
#include "api_perf_register/utils/vf_perf_utils.h"
#include "api_perf_register/soc_perf_config.h"
#include "base/att_const_values.h"
#include "common/checker.h"
#include "indirect_load/indirect_load_simd_metadata.h"
#include "indirect_load/indirect_load_simt_resource_model.h"
#include "indirect_load/indirect_load_template_attrs.h"

namespace att {
namespace {
constexpr int64_t kDenseAddressDuplicateCount = 2;

// IndirectLoad costs are emitted on the owning hardware pipes.  The helper deliberately does
// not create a synthetic serial stage: callers provide operation costs and ATT combines
// the existing pipe expressions using its fully overlapped pipe assumption.
void SetIndirectLoadPipeCosts(PerfOutputInfo &perf, const Expr &mte2, const Expr &vec, const Expr &mte3 = {}) {
  const auto add = [&perf](PipeType pipe, const Expr &cost) {
    if (!IsValid(cost) || cost == af::sym::kSymbolZero) {
      return;
    }
    auto it = perf.pipe_res.find(pipe);
    if (it == perf.pipe_res.end() || !IsValid(it->second)) {
      perf.pipe_res[pipe] = cost;
    } else {
      it->second = af::sym::Add(it->second, cost);
    }
  };
  add(PipeType::AIV_MTE2, mte2);
  add(PipeType::AIV_VEC, vec);
  add(PipeType::AIV_MTE3, mte3);
  for (const auto pipe : {PipeType::AIV_MTE2, PipeType::AIV_VEC, PipeType::AIV_MTE3}) {
    auto it = perf.pipe_res.find(pipe);
    if (it != perf.pipe_res.end()) {
      it->second.Simplify();
    }
  }
}

Expr GetPhysicalSpan(const std::vector<Expr> &repeats, const std::vector<Expr> &strides) {
  if (repeats.size() != strides.size()) {
    return {};
  }
  Expr span = af::sym::kSymbolOne;
  for (size_t i = 0; i < repeats.size(); ++i) {
    span = span + (repeats[i] - af::sym::kSymbolOne) * strides[i];
  }
  return span;
}

const std::string *GetIndirectLoadValueType(af::DataType dtype) {
  switch (dtype) {
    case af::DT_FLOAT16:
      return &kFloat16;
    case af::DT_BF16:
      return &kBfloat16;
    case af::DT_FLOAT:
      return &kFloat32;
    default:
      return nullptr;
  }
}

// Reuse the contiguous descriptor terms of LoadPerf and StorePerf.  The
// normal ATT pipe head is accounted outside these per-descriptor expressions.
af::Status GetIndirectLoadDmaDescriptorCost(const std::string &op, const std::string &dtype, const Expr &elements,
                                            Expr &cost) {
  return GetPerf({op, dtype, dtype, {elements}, af::sym::kSymbolZero}, cost);
}

Expr AlignedEmbeddingControlCost(const Expr &rows, const IndirectLoadPerfParams &params) {
  return CreateExpr(params.embedding_control_head) + CreateExpr(params.embedding_control_per_row) * rows;
}

bool HasAlignedEmbeddingLayout(const ascir_param::IndirectLoadCall &call) {
  using SizeKind = ascir_param::IndirectLoadCall::SizeKind;
  const bool grouped = call.size_kind == SizeKind::kGroupedElements;
  return call.simt_embedding_mte_body_eligible && !call.writes_ub && call.axis == 0L &&
         (grouped || call.size_kind == SizeKind::kEmbeddingRows) && call.output.sizes.size() == 2U &&
         call.input.strides.size() == 2U &&
         af::SymbolicUtils::StaticCheckEq(call.input.strides.back(), af::sym::kSymbolOne) == af::TriBool::kTrue &&
         call.simt.input_stride_mask == 0U && call.simt.index_stride_mask == 0U && call.execution.loops.empty() &&
         call.fused_members.empty() && !call.uses_dual_offset && !call.has_index_prepass;
}

bool CanModelAlignedEmbeddingRows(const ascir_param::IndirectLoadCall &call, const IndirectLoadPerfParams &params) {
  int64_t row_elements = 0;
  int64_t row_count = 0;
  const int64_t element_bytes = af::GetSizeByDataType(call.input_dtype);
  if (!HasAlignedEmbeddingLayout(call) || GetIndirectLoadValueType(call.input_dtype) == nullptr) {
    return false;
  }
  if (!call.output.sizes[0].GetConstValue(row_count) || row_count <= 0 ||
      !call.output.sizes[1].GetConstValue(row_elements) || row_elements <= params.warp_size) {
    return false;
  }
  if (element_bytes <= 0) {
    return false;
  }
  if (element_bytes > 0) {
    if (row_elements > params.simt_embedding_mte_buffer_bytes / element_bytes) {
      return false;
    }
  }
  if (call.simt.input_axis_stride != static_cast<uint64_t>(row_elements)) {
    return false;
  }
  const int64_t row_bytes = row_elements * element_bytes;
  if (params.alignment_bytes <= 0) {
    return false;
  }
  if (row_bytes % params.alignment_bytes != 0) {
    return false;
  }
  const bool grouped = call.size_kind == ascir_param::IndirectLoadCall::SizeKind::kGroupedElements;
  return !grouped ||
         (call.tile_group_elements > 0 && call.tile_group_elements % row_elements == 0 && IsValid(call.full_size));
}

af::Status ModelAlignedEmbeddingRows(const ascir_param::IndirectLoadCall &call, PerfOutputInfo &perf,
                                     const IndirectLoadPerfParams &params) {
  if (!CanModelAlignedEmbeddingRows(call, params)) {
    return af::SUCCESS;
  }
  int64_t row_elements = 0;
  int64_t row_count = 0;
  call.output.sizes[0].GetConstValue(row_count);
  call.output.sizes[1].GetConstValue(row_elements);
  const int64_t element_bytes = af::GetSizeByDataType(call.input_dtype);
  if (row_elements <= 0) {
    return af::SUCCESS;
  }
  if (element_bytes <= 0) {
    return af::SUCCESS;
  }
  const int64_t row_bytes = row_elements * element_bytes;
  if (row_bytes <= 0) {
    return af::SUCCESS;
  }
  const int64_t capacity_value = params.simt_embedding_mte_buffer_bytes / row_bytes;
  if (capacity_value <= 0) {
    return af::SUCCESS;
  }
  const auto capacity = CreateExpr(capacity_value);
  const auto one = af::sym::kSymbolOne;
  const auto inner = CreateExpr(row_elements);
  if (inner != af::sym::kSymbolZero && capacity != af::sym::kSymbolZero) {
    const bool grouped = call.size_kind == ascir_param::IndirectLoadCall::SizeKind::kGroupedElements;
    // Grouped scheduling clips a constant number of complete rows per block, even when the
    // number of groups per block comes from tiling. The ungrouped path divides rows by block_dim.
    const auto rows = grouped ? af::sym::Min(CreateExpr(row_count), af::sym::Div(call.full_size, inner))
                              : af::sym::Ceiling(CreateExpr(row_count) / CreateExpr("block_dim"));
    const auto batches = af::sym::Ceiling(af::sym::Div(rows, capacity));
    const auto last_batch = rows - (batches - one) * capacity;
    // The whole-row path emits a descriptor stream.  The regular LoadApi/StoreApi
    // descriptor formula counts each row as an independent queue transaction and
    // overestimates the batched fast path.  These coefficients are train-only 950
    // service curves for the actual row stream; the pipe constant head added by
    // the surrounding Load/Store contributions is part of the fitted budget, so
    // the incremental terms stay small.  The scalar launch, index lookup and event
    // waits stay on VEC as the control owner in this experimental model, so the
    // three pipe terms remain composable with max().
    const Expr mte2 = CreateExpr(params.embedding_mte2_head) + CreateExpr(params.embedding_mte2_per_row) * rows;
    const Expr mte3 = CreateExpr(params.embedding_mte3_head) + CreateExpr(params.embedding_mte3_per_row) * rows;
    SetIndirectLoadPipeCosts(perf, mte2, AlignedEmbeddingControlCost(rows, params), mte3);
    // This Codegen size kind always starts and ends on a row.  The numbers
    // describe the largest active block and retain the batch boundary facts.
    perf.perf_breakdowns.push_back({"IndirectLoad aligned embedding rows",
                                    {{"read_descriptors", rows, "MTE2 rows on largest active block"},
                                     {"row_bytes", CreateExpr(row_bytes), "bytes per MTE2 descriptor"},
                                     {"write_descriptors", batches, "MTE3 batches on largest active block"},
                                     {"last_batch_rows", last_batch, "rows in last MTE3 descriptor"},
                                     {"forward_events", batches, "MTE2 to MTE3 waits"},
                                     {"reverse_events", batches - one, "MTE3 to MTE2 waits"}}});
  }
  return af::SUCCESS;
}

bool GetSkWindowSlices(const ascir_param::IndirectLoadCall &call, Expr &output_slice, Expr &input_slice) {
  const size_t axis = static_cast<size_t>(call.axis);
  const size_t rank = call.input.sizes.size();
  if (axis >= rank || call.index.sizes.size() != rank || call.input.strides.size() != rank) {
    return false;
  }
  const auto &one = af::sym::kSymbolOne;
  output_slice = call.index.sizes[axis];
  input_slice = one + (call.input.sizes[axis] - one) * call.input.strides[axis];
  for (size_t dim = axis + 1; dim < rank; ++dim) {
    input_slice = input_slice + (call.index.sizes[dim] - one) * call.input.strides[dim];
    output_slice = output_slice * call.index.sizes[dim];
  }
  return IsValid(output_slice) && output_slice != af::sym::kSymbolZero && IsValid(input_slice);
}

Expr GetSkWindowDescriptors(const ascir_param::IndirectLoadCall &call, const Expr &elements, const Expr &output_slice,
                            bool &known_position) {
  if (IsValid(output_slice) && output_slice != af::sym::kSymbolZero) {
    const Expr first = af::sym::Floor(af::sym::Div(call.output_offset, output_slice));
    const Expr end = af::sym::Ceiling(af::sym::Div(call.output_offset + elements, output_slice));
    const auto remainder = af::sym::Mod(call.output_offset, output_slice);
    int64_t offset_in_slice = 0;
    // The absolute offset generally contains a kernel loop index. Only its
    // remainder matters for the descriptor count, including the final tile.
    known_position = remainder.GetConstValue(offset_in_slice) && offset_in_slice >= 0;
    int64_t slice_elements = 0;
    if (!known_position && output_slice.GetConstValue(slice_elements) && slice_elements > 0) {
      // Codegen's offset is an integer sum of loop/tiling coordinates times
      // strides. Expand the quotient to expose cancellations such as
      // (96 * block * tile + 96 * row) / 96.
      Expr numerator;
      Expr denominator;
      af::sym::Div(call.output_offset, output_slice).Simplify().AsNumerDenom(numerator, denominator);
      known_position = denominator == af::sym::kSymbolOne;
      offset_in_slice = 0;
    }
    return known_position ? af::sym::Ceiling(af::sym::Div(CreateExpr(offset_in_slice) + elements, output_slice))
                          : end - first;
  }
  return {};
}

af::Status ModelSkWindowCost(const ascir_param::IndirectLoadCall &call, const Expr &elements, const Expr &descriptors,
                             const Expr &input_slice, const Expr &slice_bytes, bool known_position,
                             PerfOutputInfo &perf, const IndirectLoadPerfParams &params) {
  int64_t transfer_bytes = 0;
  const auto *dtype = GetIndirectLoadValueType(call.input_dtype);
  if (!call.writes_ub || call.negative_index_support || dtype == nullptr || !known_position ||
      !slice_bytes.GetConstValue(transfer_bytes) || transfer_bytes <= 0) {
    return af::SUCCESS;
  }
  Expr descriptor_cost;
  GE_ASSERT_SUCCESS(GetIndirectLoadDmaDescriptorCost(
      transfer_bytes <= params.small_dma_bytes ? kMoveGmToUb + "SmallBlk" : kMoveGmToUb, *dtype, input_slice,
      descriptor_cost));
  const auto &gather_dtype = call.input_dtype == af::DT_BF16 ? kFloat16 : *dtype;
  Expr gather_cost;
  GE_ASSERT_SUCCESS(GetPerf({kGather, gather_dtype, gather_dtype, {elements}, af::sym::kSymbolZero}, gather_cost));
  SetIndirectLoadPipeCosts(perf, descriptors * descriptor_cost * CreateExpr(params.sk_dma_scale),
                           gather_cost * CreateExpr(params.sk_gather_scale));
  // SK's dominant cost is the scalar address loop in BuildIndirectLoadSkOffsets
  // plus the per-window coordinate walk in CopyIndirectLoadSkInput. It is emitted
  // once per call and the ATT call layer applies execution.loops once. Keep it on
  // the VEC/control owner without pretending it is DMA traffic.
  double scalar_slope = 0.0;
  double scalar_head = 0.0;
  if (call.index_dtype == af::DT_INT32) {
    scalar_slope = params.sk_scalar_slope_int32;
    scalar_head = params.sk_scalar_head_int32;
  } else if (call.index_dtype == af::DT_INT64) {
    scalar_slope = params.sk_scalar_slope_int64;
    scalar_head = params.sk_scalar_head_int64;
  }
  if (scalar_slope > 0.0) {
    const Expr scalar_cycles =
        af::sym::Max(af::sym::kSymbolZero, CreateExpr(scalar_slope) * elements + CreateExpr(scalar_head));
    SetIndirectLoadPipeCosts(perf, {}, scalar_cycles);
    perf.perf_breakdowns.push_back(
        {"IndirectLoad SK scalar cost",
         {{"scalar_cycles", scalar_cycles, "GetValue/SetValue and per-window coordinate work"},
          {"scalar_slope", CreateExpr(scalar_slope), "train-only per-element offset loop"},
          {"scalar_head", CreateExpr(scalar_head), "per-call scalar setup"}}});
  }
  return af::SUCCESS;
}

void DescribeExactSkWindow(const ascir_param::IndirectLoadCall &call, const Expr &elements, size_t axis, size_t rank,
                           const Expr &descriptors, const Expr &slice_bytes, PerfOutputInfo &perf) {
  (void)call;
  (void)perf;
  GELOGD("IndirectLoad SK exact window: elements=%s axis=%zu rank=%zu descriptors=%s slice_bytes=%s",
         elements.Str().get(), axis, rank, descriptors.Str().get(), slice_bytes.Str().get());
}

af::Status ModelSkWindow(const ascir_param::IndirectLoadCall &call, const Expr &elements, PerfOutputInfo &perf,
                         const IndirectLoadPerfParams &params) {
  const size_t axis = static_cast<size_t>(call.axis);
  const size_t rank = call.input.sizes.size();
  const auto bytes = af::GetSizeByDataType(call.input_dtype);
  Expr output_slice;
  Expr input_slice;
  if (bytes <= 0 || !GetSkWindowSlices(call, output_slice, input_slice)) {
    return af::SUCCESS;
  }
  const auto &one = af::sym::kSymbolOne;
  const Expr descriptors_low = af::sym::Ceiling(elements / output_slice);
  // The call can start anywhere within the first slice. Report the range without
  // requiring a loop coordinate in the host expression.
  const Expr descriptors_high = af::sym::Ceiling((elements + output_slice - one) / output_slice);
  const Expr slice_bytes = input_slice * CreateExpr(bytes);
  if (IsValid(call.output_offset)) {
    bool known_position = false;
    const Expr descriptors = GetSkWindowDescriptors(call, elements, output_slice, known_position);
    GE_ASSERT_SUCCESS(
        ModelSkWindowCost(call, elements, descriptors, input_slice, slice_bytes, known_position, perf, params));
    DescribeExactSkWindow(call, elements, axis, rank, descriptors, slice_bytes, perf);
  }
  perf.perf_breakdowns.push_back({"IndirectLoad SK window",
                                  {{"offset_elements", elements, "scalar offsets written per call"},
                                   {"descriptors_low", descriptors_low, "minimum MTE2 descriptors"},
                                   {"descriptors_high", descriptors_high, "maximum MTE2 descriptors"},
                                   {"bytes_low", descriptors_low * slice_bytes, "minimum MTE2 bytes"},
                                   {"bytes_high", descriptors_high * slice_bytes, "maximum MTE2 bytes"}}});
  return af::SUCCESS;
}

void DescribeGroupedSimtWork(const ascir_param::IndirectLoadCall &call, PerfOutputInfo &perf) {
  (void)perf;
  if (call.template_id != ascir::TemplateId::kIndirectLoadSimt ||
      call.size_kind != ascir_param::IndirectLoadCall::SizeKind::kGroupedElements || call.tile_group_elements <= 0 ||
      !IsValid(call.full_size) || call.output.sizes.empty() || !call.execution.loops.empty() ||
      !call.fused_members.empty() || call.writes_ub) {
    return;
  }
  const Expr total = std::accumulate(call.output.sizes.begin(), call.output.sizes.end(), Expr{af::sym::kSymbolOne},
                                     [](const Expr &lhs, const Expr &rhs) { return lhs * rhs; });
  const Expr full_blocks = af::sym::Floor(total / call.full_size);
  const Expr tail = total - full_blocks * call.full_size;
  GELOGD("IndirectLoad grouped SIMT: elements_per_group=%d full_size=%s full_blocks=%s tail=%s",
         call.tile_group_elements, call.full_size.Str().get(), full_blocks.Str().get(), tail.Str().get());
}

void DescribeSimtLogicalTraffic(const ascir_param::IndirectLoadCall &call, const Expr &items, const Expr &warp_items,
                                PerfOutputInfo &perf) {
  (void)perf;
  using ascgen_utils::indirect_load::SimtAddressPolicy;
  const auto value_bytes = af::GetSizeByDataType(call.input_dtype);
  const auto index_bytes = af::GetSizeByDataType(call.index_dtype);
  if (value_bytes <= 0 || index_bytes <= 0) {
    return;
  }
  const auto source_span = GetPhysicalSpan(call.input.sizes, call.input.strides);
  const auto index_span = GetPhysicalSpan(call.index.sizes, call.index.strides);
  if (IsValid(source_span) && IsValid(index_span)) {
    GELOGD("IndirectLoad SIMT address spans: source=%s index=%s", (source_span * CreateExpr(value_bytes)).Str().get(),
           (index_span * CreateExpr(index_bytes)).Str().get());
  }
  if (call.simt.policy == SimtAddressPolicy::kStaticPowerOfTwo || call.simt.policy == SimtAddressPolicy::kStaticInner ||
      call.simt.policy == SimtAddressPolicy::kStructuredMagic) {
    const auto divisions_per_warp = call.simt.policy == SimtAddressPolicy::kStaticPowerOfTwo ? 0U
                                    : call.simt.policy == SimtAddressPolicy::kStaticInner    ? 1U
                                                                                             : 2U;
    GELOGD("IndirectLoad SIMT structured address: warp_items=%s divisions_per_warp=%u", warp_items.Str().get(),
           divisions_per_warp);
  }
  GELOGD("IndirectLoad SIMT logical traffic: items=%s source_bytes=%s index_bytes=%s", items.Str().get(),
         (items * CreateExpr(value_bytes)).Str().get(), (items * CreateExpr(index_bytes)).Str().get());
}

void DescribeSimtWork(const ascir_param::IndirectLoadCall &call, PerfOutputInfo &perf,
                      const IndirectLoadPerfParams &params) {
  using ascgen_utils::indirect_load::SimtAddressPolicy;
  using ascgen_utils::indirect_load::SimtOffsetWidth;
  using SizeKind = ascir_param::IndirectLoadCall::SizeKind;
  if ((call.size_kind != SizeKind::kBlockInnerExtent && call.size_kind != SizeKind::kGroupedElements) ||
      !call.execution.loops.empty() || call.uses_dual_offset || call.simt.policy == SimtAddressPolicy::kEmbedding ||
      call.simt.policy == SimtAddressPolicy::kRecursive || !IsValid(call.full_size)) {
    return;
  }
  const bool fused = !call.fused_members.empty();
  if (fused && call.max_thread_tier == 0U) {
    return;
  }
  const auto thread_cap = fused ? call.max_thread_tier
                                : (call.simt.offset_width == SimtOffsetWidth::kUint32 ? params.simt_threads_uint32
                                                                                      : params.simt_threads_uint64);
  auto items = call.full_size;
  if (call.size_kind == SizeKind::kGroupedElements) {
    Expr total = af::sym::kSymbolOne;
    for (const auto &size : call.output.sizes) {
      total = total * size;
    }
    items = af::sym::Min(total, items);
  }
  // All non-cap dispatch tiers fit the operand in one iteration. The capped
  // tier then strides by blockDim.x, so dividing by the cap counts iterations.
  const auto batches = af::sym::Ceiling(items / CreateExpr(thread_cap));
  const auto warp_items = af::sym::Ceiling(items / CreateExpr(params.warp_size));
  GELOGD("IndirectLoad SIMT: items=%s batches=%s warp_items=%s", items.Str().get(), batches.Str().get(),
         warp_items.Str().get());
  if (!fused && call.is_simt_linear_gather && !call.has_index_prepass && !call.writes_ub) {
    DescribeSimtLogicalTraffic(call, items, warp_items, perf);
  }
}

// Contiguous row-major view of any rank: every dimension must be a static size.
bool IsDenseView(const ascir_param::IndirectLoadCall::View &view) {
  if (view.sizes.empty() || view.strides.size() != view.sizes.size()) {
    return false;
  }
  int64_t stride = 1;
  for (size_t dim = view.sizes.size(); dim-- > 0U;) {
    int64_t size = 0;
    if (!view.sizes[dim].GetConstValue(size) || size <= 0 || stride > std::numeric_limits<int64_t>::max() / size ||
        af::SymbolicUtils::StaticCheckEq(view.strides[dim], CreateExpr(stride)) != af::TriBool::kTrue) {
      return false;
    }
    stride *= size;
  }
  return true;
}

bool IsDense2dView(const ascir_param::IndirectLoadCall::View &view) {
  return view.sizes.size() == 2U && IsDenseView(view);
}

// Rank-N inner facts of a dense gather: rows is the lookup count per gathered axis position,
// columns the gathered axis extent of the source and index_columns the gathered axis extent of
// the output. Every non-gather dimension must agree between source and output.
bool GetDenseGatherElements(const ascir_param::IndirectLoadCall &call, size_t &rank, int64_t &rows, int64_t &columns,
                            int64_t &index_columns) {
  const auto &sizes = call.output.sizes;
  rank = sizes.size();
  if (call.axis < 0 || static_cast<size_t>(call.axis) >= rank || call.input.sizes.size() != rank ||
      call.index.sizes.size() != rank || !call.input.sizes[call.axis].GetConstValue(columns) ||
      !sizes[call.axis].GetConstValue(index_columns)) {
    return false;
  }
  // The caller checked that all three views are dense, static and positive.
  int64_t total = 1;
  for (size_t dim = 0; dim < rank; ++dim) {
    int64_t size = 0;
    if (!sizes[dim].GetConstValue(size) || size <= 0 || total > std::numeric_limits<int64_t>::max() / size ||
        af::SymbolicUtils::StaticCheckEq(call.index.sizes[dim], sizes[dim]) != af::TriBool::kTrue ||
        (static_cast<int64_t>(dim) != call.axis &&
         af::SymbolicUtils::StaticCheckEq(call.input.sizes[dim], sizes[dim]) != af::TriBool::kTrue)) {
      return false;
    }
    total *= size;
  }
  if (columns <= 0) {
    return false;
  }
  if (index_columns > 0) {
    rows = total / index_columns;
    return rows > 0 && rows * index_columns == total;
  }
  return false;
}

bool IsDenseGatherShape(const ascir_param::IndirectLoadCall &call) {
  size_t rank = 0;
  int64_t rows = 0;
  int64_t columns = 0;
  int64_t index_columns = 0;
  return GetDenseGatherElements(call, rank, rows, columns, index_columns);
}

bool GetDenseGatherColumns(const ascir_param::IndirectLoadCall &call, int64_t &columns) {
  size_t rank = 0;
  int64_t rows = 0;
  int64_t index_columns = 0;
  return GetDenseGatherElements(call, rank, rows, columns, index_columns);
}

// One direct GM VF per block with a static dense address decomposition.
bool IsStaticInnerGather(const ascir_param::IndirectLoadCall &call) {
  return call.simt.policy == ascgen_utils::indirect_load::SimtAddressPolicy::kStaticInner &&
         call.simt.offset_width == ascgen_utils::indirect_load::SimtOffsetWidth::kUint32 &&
         GetIndirectLoadValueType(call.input_dtype) != nullptr &&
         (call.index_dtype == af::DT_INT32 || call.index_dtype == af::DT_INT64) && !call.negative_index_support &&
         call.fused_members.empty();
}

void ModelStaticInnerGather(const ascir_param::IndirectLoadCall &call, PerfOutputInfo &perf,
                            const IndirectLoadPerfParams &params) {
  if (!IsStaticInnerGather(call) || !call.is_simt_linear_gather || call.uses_dual_offset ||
      call.size_kind != ascir_param::IndirectLoadCall::SizeKind::kBlockInnerExtent || !call.execution.loops.empty() ||
      !IsValid(call.full_size) || !IsDenseView(call.input) || !IsDenseView(call.index) || !IsDenseView(call.output)) {
    return;
  }
  size_t rank = 0;
  int64_t rows = 0, columns = 0, index_columns = 0;
  if (!GetDenseGatherElements(call, rank, rows, columns, index_columns)) {
    return;
  }
  const Expr active_blocks = af::sym::Ceiling(CreateExpr(rows * index_columns) / call.full_size);
  const Expr cycles = CreateExpr(params.static_inner_head) +
                      CreateExpr(params.static_inner_per_element) * call.full_size +
                      CreateExpr(params.static_inner_per_block) * active_blocks;
  SetIndirectLoadPipeCosts(perf, {}, cycles);
  perf.perf_breakdowns.push_back({"IndirectLoad SIMT identity gather",
                                  {{"active_blocks", active_blocks, "blocks launching one direct GM VF"},
                                   {"stage_cycles", cycles, "whole-kernel cycles including VF and scalar launch"}}});
}

void ModelGroupedSimt(const ascir_param::IndirectLoadCall &call, PerfOutputInfo &perf,
                      const IndirectLoadPerfParams &params) {
  using SizeKind = ascir_param::IndirectLoadCall::SizeKind;
  if (call.size_kind != SizeKind::kGroupedElements || !call.is_simt_linear_gather || call.writes_ub ||
      call.has_index_prepass || call.uses_dual_offset || !IsValid(call.full_size) || call.output.sizes.empty()) {
    return;
  }
  const auto value_bytes = af::GetSizeByDataType(call.input_dtype);
  const auto index_bytes = af::GetSizeByDataType(call.index_dtype);
  if (value_bytes <= 0 || index_bytes <= 0) {
    return;
  }
  Expr total = af::sym::kSymbolOne;
  for (const auto &size : call.output.sizes) {
    total = total * size;
  }
  const Expr items = af::sym::Min(total, call.full_size);
  const Expr active_blocks = af::sym::Ceiling(total / call.full_size);
  Expr cycles;
  if (IsStaticInnerGather(call)) {
    cycles = CreateExpr(params.grouped_static_head) + CreateExpr(params.grouped_static_per_element) * items +
             CreateExpr(params.grouped_static_per_block) * active_blocks;
  } else {
    // Includes grouped embedding calls that did not emit the aligned row body.
    const double policy_div = call.simt.policy == ascgen_utils::indirect_load::SimtAddressPolicy::kStaticPowerOfTwo
                                  ? 0.0
                              : call.simt.policy == ascgen_utils::indirect_load::SimtAddressPolicy::kStaticInner
                                  ? params.grouped_static_div
                                  : params.grouped_structured_div;
    const double width_penalty = call.simt.offset_width == ascgen_utils::indirect_load::SimtOffsetWidth::kUint64
                                     ? params.grouped_wide_offset
                                     : 0.0;
    cycles = CreateExpr(params.grouped_head) +
             CreateExpr(params.grouped_per_element + policy_div + width_penalty) * items +
             CreateExpr(params.grouped_per_block) * active_blocks;
  }
  if (call.negative_index_support) {
    cycles = cycles + CreateExpr(params.grouped_negative_index) * items;
  }
  SetIndirectLoadPipeCosts(perf, {}, cycles);
  perf.perf_breakdowns.push_back({"IndirectLoad grouped SIMT score",
                                  {{"grouped_items", items, "active grouped elements on the busiest block"},
                                   {"active_blocks", active_blocks, "blocks after tile_group_elements clipping"},
                                   {"stage_cycles", cycles, "VEC direct-GM grouped work estimate"}}});
}

enum class SimdGatherAddressMode { kUnsupported, kDirect, kDensePow2, kDensePow2Reuse };

bool IsSimdGatherCandidate(const ascir_param::IndirectLoadCall &call, const IndirectLoadPerfParams &params) {
  using ascgen_utils::indirect_load::SimdFallback;
  if (call.template_id != ascir::TemplateId::kIndirectLoadSimd || !call.writes_ub ||
      call.execution.mode != ascir_param::CacheExecutionMode::kNoGuard || call.axis < 0 || call.simd.try_embedding ||
      GetIndirectLoadValueType(call.input_dtype) == nullptr ||
      (call.index_dtype != af::DT_INT32 && call.index_dtype != af::DT_INT64)) {
    return false;
  }
  const bool gather_api = call.simd.fallback == SimdFallback::kGatherApi;
  int64_t input_elements = 0;
  const bool single_window = call.input_full_size.GetConstValue(input_elements) && input_elements > 0 &&
                             input_elements <= params.simd_window_elements;
  return (gather_api || call.simd.fallback == SimdFallback::kRegisterGather) &&
         (gather_api || call.input_dtype == af::DT_FLOAT || single_window);
}

SimdGatherAddressMode GetSimdGatherAddressMode(const ascir_param::IndirectLoadCall &call, const Expr &elements,
                                               const IndirectLoadPerfParams &params) {
  using ascgen_utils::indirect_load::SimdFallback;
  if (!IsSimdGatherCandidate(call, params)) {
    return SimdGatherAddressMode::kUnsupported;
  }
  const auto rank = call.input.sizes.size();
  const bool gather_api = call.simd.fallback == SimdFallback::kGatherApi;
  if (static_cast<size_t>(call.axis) + 1U == rank && (!gather_api || call.input_dtype != af::DT_BF16 || rank == 2U)) {
    return SimdGatherAddressMode::kDirect;
  }
  // Match the rank-3 middle-axis dispatch. Keep generic integer division and
  // strided payloads outside the experimental instruction estimate.
  int64_t inner = 0;
  int64_t actual = 0;
  if (rank != 3U || call.axis != 1 || call.index.sizes.size() != rank || call.input.strides.size() != rank ||
      (gather_api && call.input_dtype == af::DT_BF16) || !call.index.sizes.back().GetConstValue(inner) || inner <= 0 ||
      (inner & (inner - 1)) != 0 ||
      af::SymbolicUtils::StaticCheckEq(call.input.strides.back(), af::sym::kSymbolOne) != af::TriBool::kTrue ||
      !elements.GetConstValue(actual) || actual <= 0) {
    return SimdGatherAddressMode::kUnsupported;
  }
  const auto lanes = static_cast<int64_t>(params.vector_len_size / sizeof(uint32_t));
  return actual > lanes && lanes % inner == 0 ? SimdGatherAddressMode::kDensePow2Reuse
                                              : SimdGatherAddressMode::kDensePow2;
}

af::Status AddSimdGatherAddressCosts(const ascir_param::IndirectLoadCall &call, SimdGatherAddressMode mode,
                                     const Expr &repeats, const Expr &tail, const Expr &index_loads,
                                     const Expr &index_registers, const Expr &padded_halves, const Expr &padded_loads,
                                     PerfOutputInfo &perf, Expr &latency, Expr &throughput) {
  const bool direct = mode == SimdGatherAddressMode::kDirect;
  const bool packed = direct && call.input_dtype != af::DT_FLOAT;
  const auto add = [&](const std::string &op, const std::string &type, const Expr &count) {
    return VfPerfUtils::AddVfInstructPerf(op, type, latency, throughput, count);
  };
  // DataCopyUnAlignPre and MaskDeInterleave have no dedicated table entries.
  GE_ASSERT_SUCCESS(add(kPlaceholder, kInt32, af::sym::kSymbolOne));
  GE_ASSERT_SUCCESS(add(kLoad, kInt32, index_loads));
  if (call.index_dtype == af::DT_INT64) {
    // LoadHalf deinterleaves two 32-bit registers even for an empty second half of a packed tail.
    GE_ASSERT_SUCCESS(add(kDeInterleave, kInt32, index_registers));
    GE_ASSERT_SUCCESS(add(kUpdateMask, kInt32, padded_halves));
    GE_ASSERT_SUCCESS(add(kDuplicate, kInt32, padded_loads));
  }
  if (packed) {
    GE_ASSERT_SUCCESS(add(kUpdateMask, kInt32, index_registers));
  } else {
    GE_ASSERT_SUCCESS(add(kUpdateMask, kInt32, tail));
  }
  if (!direct) {
    const bool reuse = mode == SimdGatherAddressMode::kDensePow2Reuse;
    const Expr positions = reuse ? af::sym::kSymbolOne : repeats;
    GE_ASSERT_SUCCESS(add(kDuplicate, kUInt32, CreateExpr(kDenseAddressDuplicateCount)));
    GE_ASSERT_SUCCESS(add(kArange, kInt32, positions));
    GE_ASSERT_SUCCESS(add(kAdds, kUInt32, positions));
    GE_ASSERT_SUCCESS(add(kAnd, kUInt32, positions));
    GE_ASSERT_SUCCESS(add(kMul, kUInt32, repeats));
    GE_ASSERT_SUCCESS(add(kAdd, kUInt32, repeats));
    perf.perf_breakdowns.push_back({"IndirectLoad SIMD dense address",
                                    {{"position_vectors", positions, "offset vectors formed per emitted call"},
                                     {"indexed_vectors", repeats, "index vectors addressed per emitted call"}}});
  }
  return af::SUCCESS;
}

af::Status AddSimdGatherValueCosts(const ascir_param::IndirectLoadCall &call, SimdGatherAddressMode mode,
                                   const Expr &elements, const std::string &dtype, const Expr &repeats,
                                   const Expr &offset_writes, PerfOutputInfo &perf, Expr &gather_cost, Expr &latency,
                                   Expr &throughput) {
  const bool gather_api = call.simd.fallback == ascgen_utils::indirect_load::SimdFallback::kGatherApi;
  const bool direct = mode == SimdGatherAddressMode::kDirect;
  const bool narrow = call.input_dtype != af::DT_FLOAT;
  const bool packed = direct && narrow;
  const auto add = [&](const std::string &op, const std::string &type, const Expr &count) {
    return VfPerfUtils::AddVfInstructPerf(op, type, latency, throughput, count);
  };
  gather_cost = af::sym::kSymbolZero;
  if (gather_api) {
    // The offset VF overwrites the index UB with byte offsets before the public Gather.
    GE_ASSERT_SUCCESS(add(kMuls, kUInt32, offset_writes));
    GE_ASSERT_SUCCESS(add(kStore, kUInt32, offset_writes));
    // The rank-2 BF16 and FP16 facades use the same 16-bit gather instructions.
    // Use the measured FP16 API curve as the experimental BF16 starting point.
    const auto &gather_dtype = call.input_dtype == af::DT_BF16 ? kFloat16 : dtype;
    GE_ASSERT_SUCCESS(GetPerf({kGather, gather_dtype, gather_dtype, {elements}, af::sym::kSymbolZero}, gather_cost));
    // The V-to-V barrier has a separate calibration boundary.
    perf.perf_breakdowns.push_back({"IndirectLoad GatherApi offset VF",
                                    {{"offset_writes", offset_writes, "byte-offset registers"},
                                     {"vec_barriers", af::sym::kSymbolOne, "offset VF to Gather"}}});
    return af::SUCCESS;
  }
  if (packed) {
    GE_ASSERT_SUCCESS(add(kUpdateMask, dtype, repeats));
    GE_ASSERT_SUCCESS(add(kDeInterleave, dtype, repeats));
    GE_ASSERT_SUCCESS(add(kPlaceholder, dtype, repeats));
  }
  if (narrow && !direct) {
    GE_ASSERT_SUCCESS(add(kUpdateMask, dtype, repeats));
    GE_ASSERT_SUCCESS(add(kDuplicate, kUInt32, repeats));
    GE_ASSERT_SUCCESS(add(kCompareScalarLT, kUInt32, repeats));
    GE_ASSERT_SUCCESS(add(kDeInterleave, dtype, repeats));
    GE_ASSERT_SUCCESS(add(kPlaceholder, dtype, repeats));  // MaskDeInterleave.
  }
  GE_ASSERT_SUCCESS(add(kGather2, dtype, repeats));
  GE_ASSERT_SUCCESS(add(kStore, dtype, repeats));
  return af::SUCCESS;
}

af::Status ModelSimdGather(const ascir_param::IndirectLoadCall &call, const Expr &elements, SimdGatherAddressMode mode,
                           PerfOutputInfo &perf, const IndirectLoadPerfParams &params) {
  const auto &dtype = *GetIndirectLoadValueType(call.input_dtype);
  const bool gather_api = call.simd.fallback == ascgen_utils::indirect_load::SimdFallback::kGatherApi;
  const bool direct = mode == SimdGatherAddressMode::kDirect;
  const bool packed = direct && call.input_dtype != af::DT_FLOAT;
  const auto vector_bytes = params.vector_len_size;
  const auto index_lane_count = vector_bytes / sizeof(uint32_t);
  const auto load_lane_count = vector_bytes / (call.index_dtype == af::DT_INT64 ? sizeof(uint64_t) : sizeof(uint32_t));
  const auto index_lanes = CreateExpr(index_lane_count);
  const auto load_lanes = CreateExpr(load_lane_count);
  if (index_lanes != af::sym::kSymbolZero && load_lanes != af::sym::kSymbolZero) {
    const auto lanes = packed ? index_lanes * CreateExpr(2U) : index_lanes;
    const Expr repeats = af::sym::Ceiling(elements / lanes);
    const Expr tail = repeats - af::sym::Floor(elements / lanes);
    const Expr index_loads = af::sym::Ceiling(af::sym::Div(elements, load_lanes));
    const Expr index_registers = packed ? repeats * CreateExpr(2U) : repeats;
    const auto padded_halves = index_registers - af::sym::Floor(af::sym::Div(elements, index_lanes));
    const auto padded_loads = index_registers * CreateExpr(2U) - af::sym::Floor(af::sym::Div(elements, load_lanes));
    const Expr offset_writes = af::sym::Ceiling(af::sym::Div(elements, index_lanes));
    Expr latency = af::sym::kSymbolZero;
    Expr throughput = af::sym::kSymbolZero;
    GE_ASSERT_SUCCESS(AddSimdGatherAddressCosts(call, mode, repeats, tail, index_loads, index_registers, padded_halves,
                                                padded_loads, perf, latency, throughput));
    Expr gather_cost;
    GE_ASSERT_SUCCESS(AddSimdGatherValueCosts(call, mode, elements, dtype, repeats, offset_writes, perf, gather_cost,
                                              latency, throughput));
    if (call.negative_index_support) {
      const auto add = [&](const std::string &op, const Expr &count) {
        return VfPerfUtils::AddVfInstructPerf(op, kInt32, latency, throughput, count);
      };
      GE_ASSERT_SUCCESS(add(kCompareScalarLT, index_registers));
      GE_ASSERT_SUCCESS(add(kAdds, index_registers));
      // The calibrated table does not contain masked merging Copy.
      GE_ASSERT_SUCCESS(add(kPlaceholder, index_registers));
    }
    const Expr estimate = (VfPerfUtils::GetVFHeadCost() + latency + throughput + gather_cost) *
                          CreateExpr(gather_api ? params.gather_api_scale : params.register_gather_scale);
    SetIndirectLoadPipeCosts(perf, {}, estimate);
    const auto title = gather_api ? "IndirectLoad GatherApi" : "IndirectLoad RegisterGather";
    perf.perf_breakdowns.push_back({title,
                                    {{"elements", elements, "output span"},
                                     {"repeats", repeats, "result registers"},
                                     {"tail", tail, "partially populated result register"},
                                     {"index_loads", index_loads, "nonempty physical index register loads"},
                                     {"micro_api_cycles", estimate, "Vector Function instruction estimate"}}});
    return af::SUCCESS;
  }
  return af::FAILED;
}
}  // namespace

const IndirectLoadPerfParams *FindIndirectLoadPerfParams(const std::string &npu_arch) {
  static const IndirectLoadPerfParams kAscend3510Params{};
  static const std::map<std::string, const IndirectLoadPerfParams *> kParamsByArch{{"3510", &kAscend3510Params}};
  const auto entry = kParamsByArch.find(npu_arch);
  return entry == kParamsByArch.end() ? nullptr : entry->second;
}

af::Status EvaluateIndirectLoad(const std::vector<TensorShapeInfo> &output_shapes,
                                const ascir_param::IndirectLoadNodeParams &node_params, PerfOutputInfo &perf) {
  SocPerfTarget target;
  GE_ASSERT_SUCCESS(ReadSocPerfTarget(target));
  const auto *params = FindIndirectLoadPerfParams(target.npu_arch);
  if (params == nullptr) {
    return af::SUCCESS;
  }
  return EvaluateIndirectLoad(output_shapes, node_params, perf, *params);
}

af::Status EvaluateIndirectLoad(const std::vector<TensorShapeInfo> &output_shapes,
                                const ascir_param::IndirectLoadNodeParams &node_params, PerfOutputInfo &perf,
                                const IndirectLoadPerfParams &params) {
  using Template = ascir::TemplateId;
  using SizeKind = ascir_param::IndirectLoadCall::SizeKind;
  if (!node_params.owner.empty() || node_params.calls.size() != 1U) {
    return af::SUCCESS;
  }
  const auto &call = node_params.calls.front();
  if (call.execution.mode != ascir_param::CacheExecutionMode::kNoGuard) {
    return af::SUCCESS;
  }
  if (call.template_id == Template::kIndirectLoadSimt) {
    DescribeGroupedSimtWork(call, perf);
    DescribeSimtWork(call, perf, params);
    if (call.simt.policy == ascgen_utils::indirect_load::SimtAddressPolicy::kEmbedding &&
        !call.negative_index_support) {
      GE_ASSERT_SUCCESS(ModelAlignedEmbeddingRows(call, perf, params));
    }
    if (perf.pipe_res.empty()) {
      ModelGroupedSimt(call, perf, params);
    }
    if (call.implementation != ascgen_utils::indirect_load::Implementation::kEmbeddingBagReduce) {
      ModelStaticInnerGather(call, perf, params);
    }
    return af::SUCCESS;
  }

  if (call.implementation == ascgen_utils::indirect_load::Implementation::kEmbeddingBagReduce ||
      call.size_kind == SizeKind::kUnknown || call.size_kind == SizeKind::kGroupedElements ||
      output_shapes.size() != 1U) {
    return af::SUCCESS;
  }
  const auto &shape = output_shapes.front();
  const auto full_span = GetPhysicalSpan(shape.origin_repeats, shape.strides);
  const auto elements = GetPhysicalSpan(shape.repeats, shape.strides);
  if (!IsValid(elements) || !IsValid(full_span) ||
      af::SymbolicUtils::StaticCheckEq(full_span, call.full_size) != af::TriBool::kTrue) {
    return af::SUCCESS;
  }
  const auto mode = GetSimdGatherAddressMode(call, elements, params);
  if (mode != SimdGatherAddressMode::kUnsupported) {
    GE_ASSERT_SUCCESS(ModelSimdGather(call, elements, mode, perf, params));
  } else if (call.template_id == Template::kIndirectLoadSK) {
    GE_ASSERT_SUCCESS(ModelSkWindow(call, elements, perf, params));
  }
  return af::SUCCESS;
}

bool IsAlignedEmbeddingPerfSupported(const ascir_param::IndirectLoadCall &call, const IndirectLoadPerfParams &params) {
  using ascgen_utils::indirect_load::SimtOffsetWidth;
  return call.simt.offset_width == SimtOffsetWidth::kUint32 && call.simt_gm_store_count <= 1U &&
         IsDense2dView(call.input) && IsDense2dView(call.output) &&
         af::SymbolicUtils::StaticCheckEq(call.input.sizes[1], call.output.sizes[1]) == af::TriBool::kTrue &&
         CanModelAlignedEmbeddingRows(call, params);
}

bool IsSkWindowPerfSupported(const ascir_param::IndirectLoadCall &call) {
  using SizeKind = ascir_param::IndirectLoadCall::SizeKind;
  if (!call.writes_ub || call.size_kind != SizeKind::kTensorActualSize || !call.window_iter_axes.empty() ||
      !IsValid(call.full_size) || call.axis < 0 || static_cast<size_t>(call.axis) >= call.input.sizes.size() ||
      call.index.sizes.size() != call.input.sizes.size()) {
    return false;
  }
  // Dense static positive views guarantee positive input/output slices in ModelSkWindow.
  return true;
}

bool IsSimtGatherPerfSupported(const ascir_param::IndirectLoadCall &call) {
  using SizeKind = ascir_param::IndirectLoadCall::SizeKind;
  if (!IsDenseGatherShape(call)) {
    return false;
  }
  return !call.writes_ub && call.is_simt_linear_gather && IsStaticInnerGather(call) && call.simt_gm_store_count <= 1U &&
         call.execution.loops.empty() && IsValid(call.full_size) &&
         (call.size_kind == SizeKind::kBlockInnerExtent ||
          (call.size_kind == SizeKind::kGroupedElements && call.tile_group_elements > 0));
}

bool IsSimdGatherPerfSupported(const ascir_param::IndirectLoadCall &call, const IndirectLoadPerfParams &params) {
  using SizeKind = ascir_param::IndirectLoadCall::SizeKind;
  int64_t columns = 0;
  if (!GetDenseGatherColumns(call, columns)) {
    return false;
  }
  if (!call.writes_ub || call.size_kind != SizeKind::kTensorActualSize || !IsValid(call.full_size) ||
      call.template_id != ascir::TemplateId::kIndirectLoadSimd) {
    return false;
  }
  // Unit extents collapse the emitted view; the modeled address path assumes a real gather axis.
  return columns > 1 && GetSimdGatherAddressMode(call, call.full_size, params) != SimdGatherAddressMode::kUnsupported;
}

bool IsIndirectLoadPerfSupported(const ascir_param::IndirectLoadNodeParams &params,
                                 const IndirectLoadPerfParams &perf_params) {
  using ascgen_utils::indirect_load::Implementation;
  using ascgen_utils::indirect_load::SimtAddressPolicy;
  using Template = ascir::TemplateId;
  if (!params.owner.empty() || params.calls.size() != 1U) {
    return false;
  }
  const auto &call = params.calls.front();
  if (call.implementation == Implementation::kEmbeddingBagReduce || call.negative_index_support ||
      call.execution.mode != ascir_param::CacheExecutionMode::kNoGuard || !call.fused_members.empty() ||
      call.uses_dual_offset || call.has_index_prepass || call.simt_pointwise_chain_count != 0U ||
      GetIndirectLoadValueType(call.input_dtype) == nullptr ||
      (call.index_dtype != af::DT_INT32 && call.index_dtype != af::DT_INT64)) {
    return false;
  }
  if (call.template_id == Template::kIndirectLoadSimt && call.simt.policy == SimtAddressPolicy::kEmbedding) {
    return IsAlignedEmbeddingPerfSupported(call, perf_params);
  }
  if (!IsDenseView(call.input) || !IsDenseView(call.index) || !IsDenseView(call.output)) {
    return false;
  }
  if (call.template_id == Template::kIndirectLoadSK) {
    return IsSkWindowPerfSupported(call);
  }
  if (call.template_id == Template::kIndirectLoadSimt) {
    return IsSimtGatherPerfSupported(call);
  }
  return IsSimdGatherPerfSupported(call, perf_params);
}

bool IsIndirectLoadPerfSupported(const ascir_param::IndirectLoadNodeParams &params) {
  const auto *perf_params = FindIndirectLoadPerfParams("3510");
  return perf_params != nullptr && IsIndirectLoadPerfSupported(params, *perf_params);
}

bool IsIndirectLoadPerfSupported(const NodeInfo &node, const IndirectLoadPerfParams &perf_params) {
  if (!IsIndirectLoadPerfSupported(node.indirect_load_node_params, perf_params)) {
    return false;
  }
  if (node.exec_once_per_block) {
    return true;
  }
  Expr scheduled_calls = af::sym::kSymbolOne;
  for (const auto *axis : node.loop_axes) {
    scheduled_calls = scheduled_calls * axis->repeat;
  }
  Expr emitted_calls = af::sym::kSymbolOne;
  for (const auto &loop : node.indirect_load_node_params.calls.front().execution.loops) {
    emitted_calls = emitted_calls * loop.extent;
  }
  return af::SymbolicUtils::StaticCheckEq(scheduled_calls, emitted_calls) == af::TriBool::kTrue;
}

bool IsIndirectLoadPerfSupported(const NodeInfo &node) {
  const auto *perf_params = FindIndirectLoadPerfParams("3510");
  return perf_params != nullptr && IsIndirectLoadPerfSupported(node, *perf_params);
}

}  // namespace att
