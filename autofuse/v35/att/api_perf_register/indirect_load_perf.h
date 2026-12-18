/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef V35_ATT_API_PERF_REGISTER_INDIRECT_LOAD_PERF_H_
#define V35_ATT_API_PERF_REGISTER_INDIRECT_LOAD_PERF_H_

#include "api_perf_register/api_perf.h"
#include "base/arch_param.h"

namespace att {
// Pure architecture/calibration data. Instruction latencies continue to use the shared API table.
struct IndirectLoadPerfParams {
  uint32_t vector_len_size{arch_param::kV2ArchHardwareConfig.vector_len_size};
  // Device-side fixed MTE internal buffer ceiling (indirect_load_simt.h: 192 KiB - 256 B), not runtime ub_size.
  int64_t simt_embedding_mte_buffer_bytes{196352L};
  int64_t alignment_bytes{32L};
  int64_t warp_size{32L};
  int64_t small_dma_bytes{256L};
  int64_t simd_window_elements{65536L};
  uint32_t simt_threads_uint32{2048U};
  uint32_t simt_threads_uint64{1024U};
  double embedding_control_head{260.0};
  double embedding_control_per_row{22.6};
  double embedding_mte2_head{0.0};
  double embedding_mte2_per_row{21.5};
  double embedding_mte3_head{108.78533471522803};
  double embedding_mte3_per_row{2.1685988121959316};
  double sk_scalar_slope_int32{40.66};
  double sk_scalar_head_int32{20.0};
  double sk_scalar_slope_int64{38.02};
  double sk_scalar_head_int64{730.0};
  double sk_dma_scale{1.0};
  double sk_gather_scale{1.0};
  double static_inner_head{1326.218750};
  double static_inner_per_element{0.382099};
  double static_inner_per_block{35.964819};
  double grouped_static_head{640.0};
  double grouped_static_per_element{0.34};
  double grouped_static_per_block{14.0};
  double grouped_head{900.0};
  double grouped_per_element{0.45};
  double grouped_per_block{80.0};
  double grouped_static_div{0.08};
  double grouped_structured_div{0.16};
  double grouped_wide_offset{0.12};
  double grouped_negative_index{0.06};
  double register_gather_scale{1.0};
  double gather_api_scale{1.0};
};

const IndirectLoadPerfParams *FindIndirectLoadPerfParams(const std::string &npu_arch);
af::Status EvaluateIndirectLoad(const std::vector<TensorShapeInfo> &output_shapes,
                                const ascir_param::IndirectLoadNodeParams &node_params, PerfOutputInfo &perf,
                                const IndirectLoadPerfParams &params);
af::Status EvaluateIndirectLoad(const std::vector<TensorShapeInfo> &output_shapes,
                                const ascir_param::IndirectLoadNodeParams &node_params, PerfOutputInfo &perf);
// Formula preconditions; solver policy stays in the standard ATT path.
bool IsIndirectLoadPerfSupported(const ascir_param::IndirectLoadNodeParams &params);
bool IsIndirectLoadPerfSupported(const ascir_param::IndirectLoadNodeParams &params,
                                 const IndirectLoadPerfParams &perf_params);
bool IsIndirectLoadPerfSupported(const NodeInfo &node);
bool IsIndirectLoadPerfSupported(const NodeInfo &node, const IndirectLoadPerfParams &perf_params);
// Explicit entry point for offline checks. The production registry uses IndirectLoadApi.
af::Status IndirectLoadPerf(const std::vector<TensorShapeInfo> &input_shapes,
                            const std::vector<TensorShapeInfo> &output_shapes, const NodeInfo &node,
                            PerfOutputInfo &perf);
}  // namespace att

#endif  // V35_ATT_API_PERF_REGISTER_INDIRECT_LOAD_PERF_H_
