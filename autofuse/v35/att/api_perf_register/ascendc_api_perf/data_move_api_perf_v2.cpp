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
#include <limits>
#include <string>
#include "common/checker.h"
#include "common/platform_context.h"
#include "v35/att/api_perf_register/perf_param_v2.h"
#include "api_perf_register/ascendc_api_perf.h"
#include "api_perf_register/api_perf_factory.h"
#include "v35/att/api_perf_register/ascendc_api_perf/data_move_api_perf_v2.h"
#include "v35/att/api_perf_register/ascendc_regbase_perf.h"
namespace att {
namespace ascendcapi_v2 {
namespace {
constexpr size_t kCodegenDmaMaxLen = 2U;
constexpr size_t kCodegenLoopModeMaxLen = 2U;
// Load单核独立参数生效的block_dim（AIV核数）边界值
constexpr int32_t kSingleCoreBlockDim = 1;
// Fresh-address calibration requires a working set larger than the cache.
constexpr int64_t kStreamingL2WorkingSetFactor = 2;
constexpr size_t kStreamingDmaMinRank = 2U;
constexpr size_t kStreamingDmaMaxRank = 5U;
}  // namespace
// 获取 CacheLine 大小，与 TilingScheduleConfigTable 保持一致
uint32_t GetCacheLineSize() {
  return TilingScheduleConfigTableV2().GetCacheLineSize();
}

Expr GetCodegenTailAxis(const NodeDetail &node_info, const std::vector<Expr> &dims) {
  if (!node_info.vectorized_shape.empty()) {
    return node_info.vectorized_shape.back();
  }
  return dims.back();
}

bool IsFlattenedCodegenShape(const NodeDetail &node_info, const std::vector<Expr> &dims) {
  return dims.size() == 1U && node_info.vectorized_shape.size() > 1U;
}

// 初始化block_len扩展所需的参数
af::Status InitBlockLenExpandParams(const NodeDetail &node_info, const std::vector<Expr> &dims, Expr &block_len,
                                    Expr &cache_line_ele_num) {
  block_len = GetCodegenTailAxis(node_info, dims);
  const int32_t kCacheLineSize = static_cast<int32_t>(GetCacheLineSize());
  const auto &data_type_size = kDataTypeSizeMap.find(node_info.input_dtype[0]);
  GE_ASSERT_TRUE(data_type_size != kDataTypeSizeMap.cend(), "Check data type size failed, node[%s]",
                 node_info.ToString().c_str());
  cache_line_ele_num = CreateExpr(kCacheLineSize) / data_type_size->second;
  return af::SUCCESS;
}

// 在编译期计算一组维度的乘积字节数。IsConstExpr 只对常量原子为真，常量之间的乘法
// 仍是 kExprOperation，不能直接 GetConstValue；这里逐个求整数常量并在溢出时退回符号表达式。
// 返回空表达式表示维度不可用。
Expr GetStaticBytes(const std::vector<Expr> &dims, const Expr &dtype_size) {
  if (dims.empty()) {
    return Expr();
  }
  int64_t total_bytes = 1;
  bool is_static = true;
  int64_t size_value = 0;
  if (!dtype_size.GetConstValue(size_value) || size_value <= 0) {
    is_static = false;
  } else {
    total_bytes = size_value;
  }
  for (const auto &dim : dims) {
    int64_t dim_value = 0;
    if (!is_static || !dim.GetConstValue(dim_value) || dim_value < 0 ||
        (dim_value != 0 && total_bytes > std::numeric_limits<int64_t>::max() / dim_value)) {
      is_static = false;
      break;
    }
    total_bytes *= dim_value;
  }
  if (is_static) {
    return CreateExpr(total_bytes);
  }
  Expr symbolic_bytes = CreateExpr(1);
  for (const auto &dim : dims) {
    symbolic_bytes = af::sym::Mul(symbolic_bytes, dim);
  }
  return af::sym::Mul(symbolic_bytes, dtype_size);
}

bool HasStreamingDmaWorkingSet(const std::vector<Expr> &repeats, const std::vector<Expr> &strides,
                               const Expr &dtype_size) {
  // Scheduling may split the original two dimensions into several axes.
  // Require a provably packed layout so broadcasts and aliasing cannot make
  // the product of the scheduled repeats overstate the source working set.
  if (repeats.size() < kStreamingDmaMinRank || repeats.size() > kStreamingDmaMaxRank ||
      repeats.size() != strides.size() ||
      af::SymbolicUtils::StaticCheckEq(strides.back(), af::sym::kSymbolOne) != af::TriBool::kTrue) {
    return false;
  }
  for (size_t i = repeats.size() - 1U; i > 0U; --i) {
    Expr expected = strides[i] * repeats[i];
    expected.Simplify();
    if (af::SymbolicUtils::StaticCheckEq(strides[i - 1U], expected) != af::TriBool::kTrue) {
      return false;
    }
  }
  int64_t l2_size = 0;
  if (ge::PlatformContext::GetInstance().GetL2Size(l2_size) != af::SUCCESS || l2_size <= 0 ||
      l2_size > std::numeric_limits<int64_t>::max() / kStreamingL2WorkingSetFactor) {
    return false;
  }
  auto bytes = GetStaticBytes(repeats, dtype_size);
  bytes.Simplify();
  int64_t static_bytes = 0;
  return bytes.IsConstExpr() && bytes.GetConstValue(static_bytes) &&
         static_bytes >= l2_size * kStreamingL2WorkingSetFactor;
}

// 一个 tile 内的总字节数（合轴后各维乘积 * dtype 字节数）。它表达"单个 tile 至少覆盖一条 cache line"，
// 是 develop 版本一直使用的判据；tile 变大时该式自然变大，因此对大张量几乎不构成约束。
Expr GetWholeTileBytes(const NodeDetail &node_info, const Expr &dtype_size) {
  return GetStaticBytes(node_info.input_dims, dtype_size);
}

// 整张张量字节数：取未经过 tail 切分的原始 shape，保证门控结果不随候选 tiling 变化。
// 返回空表达式表示原始 shape 不可用，此时求解器退回 develop 判据。
Expr GetWholeTensorBytes(const NodeDetail &node_info, const Expr &dtype_size) {
  return GetStaticBytes(node_info.origin_repeats, dtype_size);
}

// 单次 burst 字节：只有 tile 内层轴放大后，单次 burst 才可能覆盖一个 cache line。
// 这是运行期 DataCopyPad blockLen 的同义量，也是"多核在同一 cache line 上争抢"最直接的判据。
// 当 codegen 尾轴是编译期常量时，burst 不随分块变化（例如 Reduce 输出合轴为 {blockCount, 1}，
// 每条 burst 恒为 1 个元素）：此时该判据对分块没有任何约束力，恒真则无需约束，
// 恒假则求解器无可行解，而直接省略又等价于关闭 cache line 约束，会让分块退化为"核数用满"的极值解。
// 这类场景回退为块内总字节数，继续表达"单个 tile 至少搬运一个 cache line"。
void FillSolverCacheLineExprs(const NodeDetail &node_info, const Expr &burst_bytes, const Expr &dtype_size,
                              CacheLineConfig &cfg) {
  Expr whole_tile_bytes = GetWholeTileBytes(node_info, dtype_size);
  if (!whole_tile_bytes.IsConstExpr()) {
    cfg.fallback_cache_line_expr = whole_tile_bytes;
  }
  cfg.whole_tensor_bytes = GetWholeTensorBytes(node_info, dtype_size);
  if (!burst_bytes.IsConstExpr()) {
    cfg.solver_cache_line_expr = burst_bytes;
    cfg.solver_uses_burst = true;
    return;
  }
  int64_t burst_value = 0;
  if (!burst_bytes.GetConstValue(burst_value) || burst_value >= static_cast<int64_t>(GetCacheLineSize())) {
    // burst 是常量且已覆盖整条 cache line，判据恒真，无需约束。
    return;
  }
  // burst 恒定小于 cache line，对分块没有约束力，两种判据等价为块内总字节数。
  cfg.solver_cache_line_expr = cfg.fallback_cache_line_expr;
  cfg.fallback_cache_line_expr = Expr();
}

af::Status AppendCacheLineConfig(const NodeDetail &node_info, CacheLineDirection direction,
                                 vector<CacheLineConfig> *cache_line_config) {
  if (cache_line_config != nullptr) {
    GE_ASSERT_TRUE(!node_info.input_dims.empty(), "Check cache line dims failed, node[%s]",
                   node_info.ToString().c_str());
    auto data_type_size = kDataTypeSizeMap.find(node_info.input_dtype[0]);
    GE_ASSERT_TRUE(data_type_size != kDataTypeSizeMap.end(), "Check data type size failed, node[%s]",
                   node_info.ToString().c_str());
    // codegen 的 DataCopyPad 一次调用 = blockCount 个 blockLen 的 burst；blockLen 取 codegen 实际尾轴
    // （与 GetLoadCase/InitBlockLenExpandParams 等一致），而不是合轴前的 repeats 尾轴
    // （后者可能已把 blockCount 合进尾轴，得到整块字节数）。
    // 求解器判据必须与运行期冲突检测同义：都按单次连续 burst 的字节数比较 cache line，
    // 否则判据对整块恒真，等价于关闭 cache line 约束，求解器会退化成"核数用满、tile 贴地"的极值解。
    const Expr &transfer_len = GetCodegenTailAxis(node_info, node_info.input_dims);
    Expr cache_line_expr = af::sym::Mul(transfer_len, data_type_size->second);
    CacheLineConfig cfg{node_info.name, cache_line_expr, GetCacheLineSize(), direction};
    FillSolverCacheLineExprs(node_info, cache_line_expr, data_type_size->second, cfg);
    cache_line_config->push_back(std::move(cfg));
  }
  return af::SUCCESS;
}

af::Status GetLoadCase(const NodeDetail &node_info, Expr &blk, int32_t &use_case) {
  size_t dim_size = node_info.input_dims.size();
  GE_ASSERT_TRUE(!node_info.input_dims.empty(), "Check node input dims failed, node[%s]", node_info.ToString().c_str());
  const auto blk_len = GetCodegenTailAxis(node_info, node_info.input_dims);
  if (blk_len.IsConstExpr()) {
    int32_t blk_len_val;
    constexpr int32_t blk_threshold = 256U;
    blk_len.GetConstValue(blk_len_val);
    if (blk_len_val > blk_threshold) {
      use_case = kCaseOne;
    } else {
      use_case = kCaseTwo;
    }
  } else {
    const auto blk_thr = CreateExpr(256);
    blk = blk_len - blk_thr;
    use_case = kCaseDefault;
  }
  GELOGD("input dtype is %s, dim_size[%zu], block_len[%s], use_case[%d], node[%s]", node_info.input_dtype[0].c_str(),
         dim_size, blk_len.Str().get(), use_case, node_info.ToString().c_str());
  return af::SUCCESS;
}

af::Status InitBlockLenExpand(const NodeDetail &node_info, std::vector<Expr> &dims, Expr &block_len,
                              Expr &cache_line_ele_num, Expr &block_len_ref, int32_t &kCacheLineSize,
                              int32_t &blk_len_val, int32_t &stride_val) {
  GE_ASSERT_SUCCESS(InitBlockLenExpandParams(node_info, dims, block_len, cache_line_ele_num));
  block_len_ref = GetCodegenTailAxis(node_info, dims);
  kCacheLineSize = static_cast<int32_t>(GetCacheLineSize());
  if (block_len_ref.IsConstExpr() && node_info.gm_stride.IsConstExpr()) {
    block_len_ref.GetConstValue(blk_len_val);
    node_info.gm_stride.GetConstValue(stride_val);
    return af::SUCCESS;
  }
  return af::FAILED;
}

// 静态分支初始化结果
struct StaticExpandResult {
  int32_t blk_len_val{1};
  int32_t stride_val{0};
  int32_t cache_line_size{0};
  int32_t data_type_size_val{0};
  Expr cache_line_ele_num;
};

// 尝试静态初始化block_len扩展参数，成功返回af::SUCCESS
af::Status TryInitStaticExpand(const NodeDetail &node_info, std::vector<Expr> &dims, StaticExpandResult &result) {
  Expr block_len;
  Expr block_len_ref;
  result.cache_line_size = static_cast<int32_t>(GetCacheLineSize());
  if (InitBlockLenExpand(node_info, dims, block_len, result.cache_line_ele_num, block_len_ref, result.cache_line_size,
                         result.blk_len_val, result.stride_val) != af::SUCCESS) {
    return af::FAILED;
  }
  const auto &data_type_size = kDataTypeSizeMap.find(node_info.input_dtype[0]);
  data_type_size->second.GetConstValue(result.data_type_size_val);
  return af::SUCCESS;
}

// Load场景的block_len扩展：非连续且block_len字节<cache_line时pad到cache_line_ele_num
af::Status ExpandLoadBlockLen(const NodeDetail &node_info, PerfOutputInfo &perf, std::vector<Expr> &dims) {
  StaticExpandResult static_res;
  const int32_t kCacheLineSize = static_cast<int32_t>(GetCacheLineSize());

  if (TryInitStaticExpand(node_info, dims, static_res) == af::SUCCESS) {
    int32_t block_len_bytes = static_res.blk_len_val * static_res.data_type_size_val;
    if ((block_len_bytes < static_res.cache_line_size) && (static_res.stride_val > 0)) {
      if (IsFlattenedCodegenShape(node_info, dims)) {
        dims.emplace_back(static_res.cache_line_ele_num);
      } else {
        dims[dims.size() - 1UL] = static_res.cache_line_ele_num;
      }
    }
  } else {
    auto block_len_ref_actual = GetCodegenTailAxis(node_info, dims);
    const auto &data_type_size = kDataTypeSizeMap.find(node_info.input_dtype[0]);
    Expr cache_line_ele_num_threshold = CreateExpr(kCacheLineSize) / data_type_size->second;
    auto need_expand_checker = af::sym::LogicalAnd({af::sym::Gt(node_info.gm_stride, CreateExpr(0)),
                                                    af::sym::Lt(block_len_ref_actual, cache_line_ele_num_threshold)});
    bool need_expand{false};
    if (need_expand_checker.IsConstExpr()) {
      need_expand_checker.GetConstValue(need_expand);
      block_len_ref_actual = need_expand ? std::move(static_res.cache_line_ele_num) : std::move(block_len_ref_actual);
    } else {
      Expr res = CreateExpr("load_block_len");
      auto normal_case = std::make_shared<IfCase>(block_len_ref_actual);
      GE_ASSERT_NOTNULL(normal_case);
      auto expand_case = std::make_shared<IfCase>(static_res.cache_line_ele_num);
      GE_ASSERT_NOTNULL(expand_case);
      TernaryOp ternary_op = TernaryOp(CondType::K_EQ, need_expand_checker, CreateExpr(false), std::move(normal_case),
                                       std::move(expand_case));
      ternary_op.SetVariable(res);
      perf.ternary_ops[res] = ternary_op;
      block_len_ref_actual = res;
    }
    if (IsFlattenedCodegenShape(node_info, dims)) {
      dims.emplace_back(block_len_ref_actual);
    } else {
      dims[dims.size() - 1UL] = block_len_ref_actual;
    }
    GELOGD("Load block len checker[%s], need_expand[%d], block_len[%s]", need_expand_checker.Str().get(), need_expand,
           block_len_ref_actual.Str().get());
  }
  return af::SUCCESS;
}

// 按一套Load参数组装单次MTE2表达式：blocklen>256B走normal，否则走small_blk；动态shape生成内层三元表达式
Expr AssembleLoadBranch(const Expr &res_normal, const Expr &res_small_blk, const Expr &res_stride, const Expr &blk,
                        int32_t use_case, const std::string &ternary_var_name, PerfOutputInfo &perf) {
  if (use_case == kCaseOne) {
    return res_normal + res_stride;
  }
  if (use_case == kCaseTwo) {
    return res_small_blk + res_stride;
  }
  Expr res = CreateExpr(ternary_var_name.c_str());
  std::shared_ptr<IfCase> branch_a = std::make_shared<IfCase>(res_normal + res_stride);
  std::shared_ptr<IfCase> branch_b = std::make_shared<IfCase>(res_small_blk + res_stride);
  // blocklen < 256B时走branch_b；否则走branch_a
  TernaryOp ternary_op = TernaryOp(CondType::K_LT, blk, CreateExpr(0), std::move(branch_b), std::move(branch_a));
  ternary_op.SetVariable(res);
  perf.ternary_ops[res] = ternary_op;
  return res;
}

namespace {
using namespace dma_calibration_v2;

Expr OutsideDmaCalibrationRange(const Expr &value, const Range &range) {
  const auto &zero = af::sym::kSymbolZero;
  return af::sym::Max(zero, af::sym::Max(CreateExpr(range.lower) - value, value - CreateExpr(range.upper)));
}

af::Status SelectDmaCalibration(const NodeDetail &node, const std::string &name, const std::vector<Expr> &violations,
                                Expr &cycles, PerfOutputInfo &perf, const std::vector<Expr> &payload_dims = {}) {
  const auto &zero = af::sym::kSymbolZero;
  Expr violation = zero;
  for (const auto &part : violations) {
    if (af::SymbolicUtils::StaticCheckGt(part, zero) == af::TriBool::kTrue) {
      return af::SUCCESS;
    }
    violation = violation + part;
  }
  Expr fitted;
  GE_ASSERT_SUCCESS(GetPerf(
      {name, node.input_dtype[0], node.output_dtype[0], payload_dims.empty() ? node.input_dims : payload_dims, zero},
      fitted));
  Expr result = CreateExpr((name + "_small_dma_node").c_str());
  TernaryOp guard(CondType::K_EQ, violation, zero, fitted, cycles);
  guard.SetVariable(result);
  perf.ternary_ops[result] = std::move(guard);
  cycles = result;
  return af::SUCCESS;
}

template <typename Select>
af::Status SelectAlignedStoreCalibrations(const NodeDetail &node, const Expr &rows, const Expr &width,
                                          const Expr &cores, const Expr &bytes, const Select &select) {
  using namespace dma_calibration_v2;
  const auto &zero = af::sym::kSymbolZero;
  const auto abs_value = [&](const Expr &value) { return af::sym::Max(value, zero - value); };
  const Expr cacheline_elements = CreateExpr(GetCacheLineSize() / kFloat32Bytes);
  const auto select_aligned_store = [&](const char *name, const PayloadDomain &aligned) {
    return select(
        name, {abs_value(rows - af::sym::kSymbolOne), abs_value(af::sym::Mod(width, cacheline_elements)),
               abs_value(node.ub_stride), abs_value(node.gm_stride), OutsideDmaCalibrationRange(cores, aligned.cores),
               OutsideDmaCalibrationRange(bytes, aligned.bytes)});
  };
  GE_ASSERT_SUCCESS(select_aligned_store("StoreAlignedMediumPayload", kStoreAlignedMediumPayload));
  return select_aligned_store("StoreAlignedConcurrentPayload", kStoreAlignedConcurrentPayload);
}

template <typename Select>
af::Status SelectWidePitchLoadCalibrations(const NodeDetail &node, const Expr &rows, const Expr &width,
                                           const Expr &cores, const Expr &pitch, const Select &select) {
  using namespace dma_calibration_v2;
  const auto &zero = af::sym::kSymbolZero;
  const auto abs_value = [&](const Expr &value) { return af::sym::Max(value, zero - value); };
  // Independent whole-API samples retain the payload/bandwidth formula. The
  // fitted aggregate bandwidth uses the measured 128-byte GM burst payload.
  // Dense UB rows remain unchanged; single rows and smaller pitches retain their models.
  GE_ASSERT_SUCCESS(select("LoadAlignedLargePitch",
                           {OutsideDmaCalibrationRange(rows, kLoadAlignedLargeRows),
                            OutsideDmaCalibrationRange(width, kLoadAlignedLargeWidth),
                            OutsideDmaCalibrationRange(pitch, kLoadAlignedLargePitch),
                            OutsideDmaCalibrationRange(cores, kLoadAlignedLargeCores), abs_value(node.ub_stride),
                            abs_value(af::sym::Mod(width, CreateExpr(kAlignedRowElements))),
                            abs_value(af::sym::Mod(pitch, CreateExpr(kLoadAlignedLargeBurstElements)))},
                           {rows, af::sym::Ceiling(width / CreateExpr(kLoadAlignedLargeBurstElements)) *
                                      CreateExpr(kLoadAlignedLargeBurstElements)}));
  // For aligned rows without UB padding, use the measured cold bandwidth for wide GM pitches.
  const auto outside_centered = [&](const Expr &value, int32_t center, int32_t radius) {
    return af::sym::Max(zero, af::sym::Abs(value - CreateExpr(center)) - CreateExpr(radius));
  };
  // Only the two sampled row counts, 16 and 32, satisfy this guard.
  const Expr rows_outside =
      af::sym::Abs(af::sym::Abs(rows - CreateExpr(kLoadWideGapRowsCenter)) - CreateExpr(kLoadWideGapRowsDistance));
  GE_ASSERT_SUCCESS(select("LoadAlignedWideGap",
                           {af::sym::Abs(pitch - CreateExpr(kLoadWideGapPitch)), af::sym::Abs(node.ub_stride),
                            rows_outside, outside_centered(width, kLoadWideGapWidthCenter, kLoadWideGapWidthRadius),
                            outside_centered(cores, kLoadWideGapCoresCenter, kLoadWideGapCoresRadius),
                            af::sym::Abs(af::sym::Mod(width, CreateExpr(kAlignedRowElements)))}));
  return af::SUCCESS;
}

template <typename Select>
af::Status SelectCompactLoadCalibrations(const NodeDetail &node, const Expr &rows, const Expr &width, const Expr &cores,
                                         const Expr &bytes, const Select &select) {
  using namespace dma_calibration_v2;
  const auto &zero = af::sym::kSymbolZero;
  const auto abs_value = [&](const Expr &value) { return af::sym::Max(value, zero - value); };
  // Compact source rows: 128..1024 bytes, 2..18 rows and 256 B..16 KiB GM gaps.
  // The fitted stride coefficient is zero in this domain; the legacy stride branch remains outside it.
  GE_ASSERT_SUCCESS(select(
      "LoadSmallPayloadCompact",
      {abs_value(af::sym::Mod(width, CreateExpr(kAlignedRowElements))), abs_value(node.ub_stride),
       OutsideDmaCalibrationRange(cores, kLoadSmallPayload.cores), OutsideDmaCalibrationRange(rows, kLoadCompactRows),
       OutsideDmaCalibrationRange(width, kLoadCompactWidth), OutsideDmaCalibrationRange(bytes, kLoadSmallPayload.bytes),
       OutsideDmaCalibrationRange(node.gm_stride, kLoadCompactGap)}));
  const Expr pitch = width + node.gm_stride;
  const Expr burst_elements = CreateExpr(kLoadAlignedLargeBurstElements);
  GE_ASSERT_SUCCESS(select(
      "LoadCompactMediumPayload",
      {abs_value(af::sym::Mod(width, burst_elements)), abs_value(node.ub_stride),
       abs_value(af::sym::Mod(pitch, burst_elements)), OutsideDmaCalibrationRange(cores, kLoadCompactMediumCores),
       OutsideDmaCalibrationRange(rows, kLoadCompactMediumRows),
       OutsideDmaCalibrationRange(width, kLoadCompactMediumWidth),
       OutsideDmaCalibrationRange(pitch, kLoadCompactMediumPitch),
       OutsideDmaCalibrationRange(bytes, kLoadCompactMediumBytes)}));
  // FP32 rows of 128 bytes with a dense UB destination. The sampled GM pitches
  // are multiples of 16 KiB from 16 to 64 KiB.
  GE_ASSERT_SUCCESS(
      select("LoadWidePitch128B",
             {abs_value(width - CreateExpr(kLoadWidePitchWidth)), abs_value(node.ub_stride),
              OutsideDmaCalibrationRange(rows, kLoadWidePitchRows), OutsideDmaCalibrationRange(pitch, kLoadWidePitch),
              abs_value(af::sym::Mod(pitch, CreateExpr(kLoadWidePitchAlignment)))}));
  return SelectWidePitchLoadCalibrations(node, rows, width, cores, pitch, select);
}

// Use calibrated bandwidth formulas only within their measured DMA domains.
// Loop-mode descriptors, UB gaps and other dtypes retain their existing estimates.
af::Status SelectCalibratedDmaEstimate(const NodeDetail &node, bool is_load, Expr &cycles, PerfOutputInfo &perf) {
  if (node.input_dtype[0] != "float32" || node.output_dtype[0] != "float32" || !node.vectorized_shape.empty() ||
      node.input_dims.empty() || node.input_dims.size() > kCodegenDmaMaxLen) {
    return af::SUCCESS;
  }
  const auto &zero = af::sym::kSymbolZero;
  const Expr cores = CreateExpr("block_dim");
  const Expr rows = node.input_dims.size() == kCodegenDmaMaxLen ? node.input_dims.front() : af::sym::kSymbolOne;
  const Expr width = node.input_dims.back();
  const Expr bytes = rows * width * CreateExpr(kFloat32Bytes);
  const auto abs_value = [&](const Expr &value) { return af::sym::Max(value, zero - value); };
  const auto select = [&](const std::string &name, const std::vector<Expr> &violations,
                          const std::vector<Expr> &payload_dims = {}) {
    return SelectDmaCalibration(node, name, violations, cycles, perf, payload_dims);
  };
  const auto &domain = is_load ? kLoadSmallPayload : kStoreSmallPayload;
  GE_ASSERT_SUCCESS(select(is_load ? "LoadSmallPayload" : "StoreSmallPayload",
                           {abs_value(af::sym::Mod(width, CreateExpr(kAlignedRowElements))), abs_value(node.ub_stride),
                            abs_value(node.gm_stride), OutsideDmaCalibrationRange(cores, domain.cores),
                            OutsideDmaCalibrationRange(bytes, domain.bytes)}));
  if (!is_load) {
    return SelectAlignedStoreCalibrations(node, rows, width, cores, bytes, select);
  }
  if (node.input_dims.size() == kCodegenDmaMaxLen) {
    return SelectCompactLoadCalibrations(node, rows, width, cores, bytes, select);
  }
  return af::SUCCESS;
}

af::Status SelectStridedPayloadLoad(const NodeDetail &node, const Expr &cores, Expr &cycles, PerfOutputInfo &perf) {
  if ((node.input_dtype[0] != "float32" && node.input_dtype[0] != "uint8") ||
      node.output_dtype[0] != node.input_dtype[0] || node.input_dims.size() != kCodegenDmaMaxLen ||
      !node.vectorized_shape.empty()) {
    return af::SUCCESS;
  }
  const auto &rows = node.input_dims.front();
  const auto &width = node.input_dims.back();
  const auto &zero = af::sym::kSymbolZero;
  const auto pitch = width + node.gm_stride;
  const auto aligned = CreateExpr(32) / kDataTypeSizeMap.at(node.input_dtype[0]);
  // The measured physical descriptor family retains the original payload/bandwidth
  // formula. Coefficients are fitted independently for each dtype; outer repeats
  // remain charged by the caller, not folded into this per-call estimate.
  const auto medium = OutsideDmaCalibrationRange(rows, {72, 108}) + OutsideDmaCalibrationRange(width, {64, 104}) +
                      OutsideDmaCalibrationRange(pitch, {20352, 24576});
  const auto violation = medium + OutsideDmaCalibrationRange(cores, {32, 56}) +
                         af::sym::Abs(node.ub_stride - (af::sym::Ceiling(width / aligned) * aligned - width)) +
                         af::sym::Abs(af::sym::Mod(pitch, aligned));
  if (af::SymbolicUtils::StaticCheckGt(violation, zero) == af::TriBool::kTrue) {
    return af::SUCCESS;
  }
  Expr fitted;
  GE_ASSERT_SUCCESS(
      GetPerf({"LoadStridedPayload", node.input_dtype[0], node.output_dtype[0], node.input_dims, zero}, fitted));
  Expr selected;
  GetPerfVar("load_strided_payload", selected, perf.ternary_ops);
  TernaryOp guard(CondType::K_EQ, violation, zero, fitted, cycles);
  guard.SetVariable(selected);
  perf.ternary_ops[selected] = std::move(guard);
  cycles = selected;
  return af::SUCCESS;
}

af::Status SelectWideFp16CompactLoad(const NodeDetail &node, const Expr &block_dim, Expr &cycles,
                                     PerfOutputInfo &perf) {
  if (node.input_dtype[0] != "float16" || node.output_dtype[0] != "float16" ||
      node.input_dims.size() != kCodegenDmaMaxLen || node.repeats.size() != kCodegenDmaMaxLen + 1U ||
      node.block_count_idx == 0 || !node.vectorized_shape.empty()) {
    return af::SUCCESS;
  }
  const auto &rows = node.input_dims.front();
  const auto &width = node.input_dims.back();
  const auto &zero = af::sym::kSymbolZero;
  const auto outside = [](const Expr &value, int32_t lo, int32_t hi) {
    return af::sym::Max(af::sym::kSymbolZero, af::sym::Max(CreateExpr(lo) - value, value - CreateExpr(hi)));
  };
  // The two DMA dimensions already describe one physical call. Outer repeats
  // are charged by the caller and the contiguous row width is part of payload.
  const Expr violation = outside(rows, 48, 136) + outside(width, 128, 172) +
                         outside(width + node.gm_stride, 8064, 9216) + outside(block_dim, 48, 56) +
                         af::sym::Abs(node.ub_stride);
  if (af::SymbolicUtils::StaticCheckGt(violation, zero) == af::TriBool::kTrue) {
    return af::SUCCESS;
  }
  Expr fitted;
  GE_ASSERT_SUCCESS(
      GetPerf({"LoadWideFp16Compact", node.input_dtype[0], node.output_dtype[0], node.input_dims, zero}, fitted));
  Expr value = CreateExpr("LoadWideFp16Compact_dma_node");
  TernaryOp select(CondType::K_EQ, violation, zero, fitted, cycles);
  select.SetVariable(value);
  perf.ternary_ops[value] = std::move(select);
  cycles = value;
  return af::SUCCESS;
}

struct SingleRowLoadCalibration {
  Range width;
  Range cores;
  const char *model_suffix;
  const char *variable_name;
  bool allow_flattened;
  bool saturated_bandwidth = false;
};

constexpr SingleRowLoadCalibration kSingleRowLoad{
    kLoadSingleRowWidth, kLoadSingleRowCores, "AlignedSingleRow", "load_aligned_single_row_node", false, true};
constexpr SingleRowLoadCalibration kFlattenedSingleRowLoad{kLoadFlattenedSingleRowWidth,
                                                           kLoadFlattenedSingleRowCores,
                                                           "AlignedSingleRow",
                                                           "load_aligned_single_row_node",
                                                           true,
                                                           true};
constexpr SingleRowLoadCalibration kSingleRowLowCoreLoad{kLoadSingleRowLowCoreWidth, kLoadSingleRowLowCores,
                                                         "AlignedSingleRowLowCore",
                                                         "load_aligned_single_row_low_core_node", true};
constexpr Range kLoadSingleRowFewCores{1, 3};
constexpr SingleRowLoadCalibration kSingleRowFewCoreLoad{kLoadSingleRowLowCoreWidth, kLoadSingleRowFewCores,
                                                         "AlignedSingleRowFewCore",
                                                         "load_aligned_single_row_few_core_node", true};

af::Status SelectAlignedSingleRowLoad(const NodeDetail &node, const Expr &block_dim, Expr &cycles, PerfOutputInfo &perf,
                                      const SingleRowLoadCalibration &calibration) {
  const bool two_dimensional = node.input_dims.size() == kCodegenDmaMaxLen;
  if (node.input_dtype[0] != "float32" || node.output_dtype[0] != "float32" || !node.vectorized_shape.empty() ||
      (!two_dimensional && !(calibration.allow_flattened && node.input_dims.size() == 1U)) ||
      (two_dimensional &&
       af::SymbolicUtils::StaticCheckEq(node.input_dims.front(), af::sym::kSymbolOne) == af::TriBool::kFalse)) {
    return af::SUCCESS;
  }

  // A single DMA row has no stride advance. With a 32-byte aligned length,
  // Normal and Compact both transfer the same contiguous payload.
  // In the measured core range, the single-row load shares aggregate bandwidth.
  const auto &row = node.input_dims.back();
  const auto &zero = af::sym::kSymbolZero;
  // Ternary conditions are solved as scalar expressions. All violations
  // are nonnegative, and their sum is zero exactly in the model domain.
  const Expr misalignment = af::sym::Mod(row, CreateExpr(kAlignedRowElements));
  const auto &rows = two_dimensional ? node.input_dims.front() : af::sym::kSymbolOne;
  // The saturated fit already charges each core for its share of a fixed aggregate bandwidth.
  // Continue that trend above the sampling range to avoid a cost jump when the solver adds a core.
  const Expr core_violation = calibration.saturated_bandwidth
                                  ? af::sym::Max(zero, CreateExpr(calibration.cores.lower) - block_dim)
                                  : OutsideDmaCalibrationRange(block_dim, calibration.cores);
  Expr violation = OutsideDmaCalibrationRange(rows, {1, 1}) + OutsideDmaCalibrationRange(row, calibration.width) +
                   core_violation + af::sym::Abs(misalignment);
  if (!two_dimensional) {
    violation = violation + af::sym::Abs(node.gm_stride) + af::sym::Abs(node.ub_stride);
  }
  if (af::SymbolicUtils::StaticCheckGt(violation, zero) == af::TriBool::kTrue) {
    return af::SUCCESS;
  }

  Expr fitted;
  const std::string model = kMoveGmToUb + calibration.model_suffix;
  GE_ASSERT_SUCCESS(GetPerf({model, node.input_dtype[0], node.output_dtype[0], {row}, zero}, fitted));
  Expr result = CreateExpr(calibration.variable_name);
  TernaryOp guard(CondType::K_EQ, violation, zero, fitted, cycles);
  guard.SetVariable(result);
  perf.ternary_ops[result] = std::move(guard);
  cycles = result;
  return af::SUCCESS;
}
struct DenseLoadCalibration {
  const char *model;
  PayloadDomain payload;
  Range rows{};
  Range width{};
  const char *dtype{"float32"};
  int32_t element_bytes{kFloat32Bytes};
  bool require_streaming{false};
  bool exclude_streaming{false};
};

constexpr DenseLoadCalibration kDenseLoad{"LoadAlignedDensePayload", kLoadAlignedDensePayload};
constexpr DenseLoadCalibration kDenseBulkLoad{"LoadAlignedDenseBulkPayload", kLoadAlignedDenseBulkPayload,
                                              kLoadDenseBulkRows, kLoadDenseBulkWidth};
constexpr DenseLoadCalibration kDenseWideLoad{"LoadAlignedDenseWidePayload", kLoadAlignedDenseWidePayload,
                                              kLoadDenseWideRows, kLoadDenseWideWidth};
constexpr DenseLoadCalibration kDenseWideLowCoreLoad{
    "LoadAlignedDenseWideLowCorePayload", kLoadAlignedDenseWideLowCorePayload, kLoadDenseWideRows, kLoadDenseWideWidth};
constexpr DenseLoadCalibration kDenseWideInt64Load{"LoadAlignedDenseWideInt64Payload",
                                                   kLoadAlignedDenseWideInt64Payload,
                                                   kLoadDenseWideInt64Rows,
                                                   kLoadDenseWideInt64Width,
                                                   "int64",
                                                   kDenseInt64Bytes,
                                                   false,
                                                   true};
constexpr DenseLoadCalibration kDenseInt64Load{"LoadAlignedDenseInt64Payload",
                                               kDenseInt64PayloadDomain,
                                               kDenseInt64Rows,
                                               kDenseInt64Width,
                                               "int64",
                                               kDenseInt64Bytes,
                                               true};

std::vector<Expr> GetDenseLoadDims(const NodeDetail &node) {
  // Static unit axes do not advance either address and codegen removes them.
  std::vector<Expr> dims;
  for (const auto &dim : node.input_dims) {
    if (af::SymbolicUtils::StaticCheckEq(dim, af::sym::kSymbolOne) != af::TriBool::kTrue) {
      dims.emplace_back(dim);
    }
  }
  return dims;
}

bool ShouldSkipAlignedDenseLoad(const NodeDetail &node, const DenseLoadCalibration &calibration) {
  return (calibration.require_streaming && (!node.streaming_input || !node.bypass_input_l2.has_value())) ||
         (calibration.exclude_streaming && node.streaming_input);
}

af::Status SelectAlignedDenseLoad(const NodeDetail &node, Expr &cycles, PerfOutputInfo &perf,
                                  const DenseLoadCalibration &calibration) {
  if (node.input_dtype[0] != calibration.dtype || node.output_dtype[0] != calibration.dtype ||
      !node.vectorized_shape.empty()) {
    return af::SUCCESS;
  }
  if (ShouldSkipAlignedDenseLoad(node, calibration)) {
    return af::SUCCESS;
  }
  const std::vector<Expr> dims = GetDenseLoadDims(node);
  if (dims.empty() || dims.size() > kCodegenDmaMaxLen) {
    return af::SUCCESS;
  }
  const bool requires_rows = calibration.rows.lower > 0;
  if (requires_rows && dims.size() != kCodegenDmaMaxLen) {
    return af::SUCCESS;
  }
  const auto &domain = calibration.payload;
  const std::string model = calibration.require_streaming && node.bypass_input_l2.value_or(false)
                                ? "LoadAlignedDenseInt64BypassL2Payload"
                                : calibration.model;
  const auto &zero = af::sym::kSymbolZero;
  const Expr cores = CreateExpr("block_dim");
  const Expr bytes = (dims.size() == kCodegenDmaMaxLen ? dims.front() * dims.back() : dims.back()) *
                     CreateExpr(calibration.element_bytes);
  // Zero-gap rows must have no implicit DMA-block padding. Use the same payload
  // range for a packed descriptor and its flattened representation.
  const Expr dma_block_elements = CreateExpr(kAlignedRowElements * kFloat32Bytes / calibration.element_bytes);
  Expr violation = zero;
  for (const auto &part : {af::sym::Abs(af::sym::Mod(dims.back(), dma_block_elements)), af::sym::Abs(node.ub_stride),
                           af::sym::Abs(node.gm_stride), OutsideDmaCalibrationRange(cores, domain.cores),
                           OutsideDmaCalibrationRange(bytes, domain.bytes)}) {
    if (af::SymbolicUtils::StaticCheckGt(part, zero) == af::TriBool::kTrue) {
      return af::SUCCESS;
    }
    violation = violation + part;
  }
  if (requires_rows) {
    // A calibrated 2D call must have the measured row geometry.
    const auto outside_geometry = OutsideDmaCalibrationRange(dims.front(), calibration.rows) +
                                  OutsideDmaCalibrationRange(dims.back(), calibration.width);
    if (af::SymbolicUtils::StaticCheckGt(outside_geometry, zero) == af::TriBool::kTrue) {
      return af::SUCCESS;
    }
    violation = violation + outside_geometry;
  }
  // Use the measured bandwidth of each zero-gap domain. The small-payload model also accepts flattened inputs.
  Expr fitted;
  GE_ASSERT_SUCCESS(GetPerf({model, node.input_dtype[0], node.output_dtype[0], dims, zero}, fitted));
  Expr result = CreateExpr((model + "_small_dma_node").c_str());
  TernaryOp guard(CondType::K_EQ, violation, zero, fitted, cycles);
  guard.SetVariable(result);
  perf.ternary_ops[result] = std::move(guard);
  cycles = result;
  return af::SUCCESS;
}
}  // namespace

static af::Status SelectCalibratedLoad(const NodeDetail &node, const Expr &block_dim, Expr &multi_core_branch,
                                       PerfOutputInfo &perf) {
  GE_ASSERT_SUCCESS(SelectCalibratedDmaEstimate(node, true, multi_core_branch, perf));
  GE_ASSERT_SUCCESS(SelectWideFp16CompactLoad(node, block_dim, multi_core_branch, perf));
  GE_ASSERT_SUCCESS(SelectStridedPayloadLoad(node, block_dim, multi_core_branch, perf));
  const auto &single_row = node.input_dims.size() == 1U ? kFlattenedSingleRowLoad : kSingleRowLoad;
  GE_ASSERT_SUCCESS(SelectAlignedSingleRowLoad(node, block_dim, multi_core_branch, perf, single_row));
  GE_ASSERT_SUCCESS(SelectAlignedSingleRowLoad(node, block_dim, multi_core_branch, perf, kSingleRowLowCoreLoad));
  GE_ASSERT_SUCCESS(SelectAlignedDenseLoad(node, multi_core_branch, perf, kDenseWideLowCoreLoad));
  GE_ASSERT_SUCCESS(SelectAlignedDenseLoad(node, multi_core_branch, perf, kDenseWideLoad));
  GE_ASSERT_SUCCESS(SelectAlignedDenseLoad(node, multi_core_branch, perf, kDenseBulkLoad));
  GE_ASSERT_SUCCESS(SelectAlignedDenseLoad(node, multi_core_branch, perf, kDenseLoad));
  GE_ASSERT_SUCCESS(SelectAlignedDenseLoad(node, multi_core_branch, perf, kDenseInt64Load));
  GE_ASSERT_SUCCESS(SelectAlignedDenseLoad(node, multi_core_branch, perf, kDenseWideInt64Load));
  return af::SUCCESS;
}

af::Status LoadPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  Expr res_normal;
  Expr res_small_blk;
  Expr res_normal_single_core;
  Expr res_small_blk_single_core;
  Expr blk;
  Expr res_stride;
  Expr res_stride_single_core;
  int32_t use_case;
  GELOGD("Dma with Load: %s", node_info.ToString().c_str());
  // 非连续且block_len小于cache line时，扩展block_len到cache line大小
  std::vector<Expr> expanded_dims{node_info.input_dims};
  GE_ASSERT_SUCCESS(ExpandLoadBlockLen(node_info, perf, expanded_dims), "Expand load block len failed, node[%s]",
                    node_info.ToString().c_str());
  GE_ASSERT_SUCCESS(GetPerf(
      {kMoveGmToUb, node_info.input_dtype[0], node_info.output_dtype[0], expanded_dims, CreateExpr(0)}, res_normal));
  GE_ASSERT_SUCCESS(GetPerf(
      {kMoveGmToUb + "SmallBlk", node_info.input_dtype[0], node_info.output_dtype[0], expanded_dims, CreateExpr(0)},
      res_small_blk));
  GE_ASSERT_SUCCESS(GetPerf({kMoveGmToUb + "Stride", node_info.input_dtype[0], node_info.output_dtype[0], expanded_dims,
                             node_info.gm_stride, node_info.block_count_idx},
                            res_stride));
  // 单核(block_dim==1)无带宽抢占，多核拟合参数外推单核失真，切换独立参数条目；
  // 参数待按上板实测拟合替换(归档autofuse/att/modeling/v35/mte2/load/)，当前占位值与多核一致保证行为等价
  GE_ASSERT_SUCCESS(GetPerf(
      {kMoveGmToUb + "SingleCore", node_info.input_dtype[0], node_info.output_dtype[0], expanded_dims, CreateExpr(0)},
      res_normal_single_core));
  GE_ASSERT_SUCCESS(GetPerf({kMoveGmToUb + "SmallBlkSingleCore", node_info.input_dtype[0], node_info.output_dtype[0],
                             expanded_dims, CreateExpr(0)},
                            res_small_blk_single_core));
  GE_ASSERT_SUCCESS(GetPerf({kMoveGmToUb + "StrideSingleCore", node_info.input_dtype[0], node_info.output_dtype[0],
                             expanded_dims, node_info.gm_stride, node_info.block_count_idx},
                            res_stride_single_core));
  GE_ASSERT_SUCCESS(GetLoadCase(node_info, blk, use_case));
  GE_ASSERT_SUCCESS(AppendCacheLineConfig(node_info, CacheLineDirection::kGmToUb, perf.cache_line_config));
  Expr multi_core_branch = AssembleLoadBranch(res_normal, res_small_blk, res_stride, blk, use_case, "load_node", perf);
  const Expr single_core_branch =
      AssembleLoadBranch(res_normal_single_core, res_small_blk_single_core, res_stride_single_core, blk, use_case,
                         "load_single_core_node", perf);
  // block_dim==1时切换单核参数公式；block_dim为tiling求解变量，条件以三元表达式进入求解
  const Expr block_dim = CreateExpr("block_dim");
  GE_ASSERT_SUCCESS(SelectCalibratedLoad(node_info, block_dim, multi_core_branch, perf));
  Expr res = CreateExpr("load_core_case_node");
  std::shared_ptr<IfCase> single_core_case = std::make_shared<IfCase>(single_core_branch);
  GE_ASSERT_NOTNULL(single_core_case);
  std::shared_ptr<IfCase> multi_core_case = std::make_shared<IfCase>(multi_core_branch);
  GE_ASSERT_NOTNULL(multi_core_case);
  TernaryOp ternary_op = TernaryOp(CondType::K_EQ, block_dim, CreateExpr(kSingleCoreBlockDim),
                                   std::move(single_core_case), std::move(multi_core_case));
  ternary_op.SetVariable(res);
  perf.ternary_ops[res] = ternary_op;
  GE_ASSERT_SUCCESS(SelectAlignedSingleRowLoad(node_info, block_dim, res, perf, kSingleRowFewCoreLoad));
  perf.pipe_res[PipeType::AIV_MTE2] = res;
  return af::SUCCESS;
}

af::Status ExpandMTE3BlockLen(const NodeDetail &node_info, PerfOutputInfo &perf, std::vector<Expr> &dims);

af::Status StorePerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  Expr res_normal;
  Expr res_stride;
  GELOGD("Dma with Store: %s", node_info.ToString().c_str());
  std::vector<Expr> padded_dims{node_info.input_dims};
  // 应用MTE3场景的block_len padding（cache line大小128字节）
  GE_ASSERT_SUCCESS(ExpandMTE3BlockLen(node_info, perf, padded_dims), "Expand MTE3 block len failed, node[%s]",
                    node_info.ToString().c_str());
  GE_ASSERT_SUCCESS(GetPerf(
      {kMoveUbToGm, node_info.input_dtype[0], node_info.output_dtype[0], padded_dims, CreateExpr(0)}, res_normal));
  GE_ASSERT_SUCCESS(
      GetPerf({kMoveUbToGm + "Stride", node_info.input_dtype[0], node_info.output_dtype[0], node_info.repeats,
               node_info.gm_stride, node_info.block_count_idx,
               static_cast<int32_t>(node_info.repeats.size() > kCodegenDmaMaxLen
                                        ? std::min(node_info.repeats.size() - kCodegenDmaMaxLen, kCodegenLoopModeMaxLen)
                                        : 0U)},
              res_stride));
  GE_ASSERT_SUCCESS(AppendCacheLineConfig(node_info, CacheLineDirection::kUbToGm, perf.cache_line_config));
  GE_ASSERT_SUCCESS(SelectCalibratedDmaEstimate(node_info, false, res_normal, perf));
  perf.pipe_res[PipeType::AIV_MTE3] = res_normal + res_stride;
  return af::SUCCESS;
}

static void SetCachelineMarker(PerfOutputInfo &perf, const Expr &cacheline_padded, const Expr &value) {
  auto marker = TernaryOp(value);
  marker.SetVariable(cacheline_padded);
  perf.ternary_ops[cacheline_padded] = std::move(marker);
}

af::Status ExpandBlockLen(const NodeDetail &node_info, PerfOutputInfo &perf, std::vector<Expr> &dims) {
  // NDDMA models sub-cache-line strided transfers through the padded payload.
  // Ordinary Load retains its own stride term after payload expansion.
  StaticExpandResult static_res;
  const auto cacheline_padded = CreateExpr("load_cacheline_padded");

  if (TryInitStaticExpand(node_info, dims, static_res) == af::SUCCESS) {
    // 存在非连续并且block_len较小，无法并包，考虑将block_len对齐到cache line大小
    // 原有行为：block_len_ref是局部拷贝，赋值不反映到dims
    const int32_t block_len_bytes = static_res.blk_len_val * static_res.data_type_size_val;
    if ((block_len_bytes < static_res.cache_line_size) && (static_res.stride_val > 0)) {
      SetCachelineMarker(perf, cacheline_padded, CreateExpr(1));
      if (IsFlattenedCodegenShape(node_info, dims)) {
        dims.emplace_back(static_res.cache_line_ele_num);
      } else {
        dims[dims.size() - 1UL] = static_res.cache_line_ele_num;
      }
      GELOGD("Nddma: block_len padded to codegen tail cache line (static)");
    }
  } else {
    auto block_len_ref_actual = GetCodegenTailAxis(node_info, dims);
    auto &cache_line_ele_num = static_res.cache_line_ele_num;
    auto is_small_block_len_checker = af::sym::LogicalAnd(
        {af::sym::Gt(node_info.gm_stride, CreateExpr(0)), af::sym::Lt(block_len_ref_actual, cache_line_ele_num)});
    bool is_small_block_len{false};
    if (is_small_block_len_checker.IsConstExpr()) {
      is_small_block_len_checker.GetConstValue(is_small_block_len);
      block_len_ref_actual = is_small_block_len ? std::move(cache_line_ele_num) : std::move(block_len_ref_actual);
      SetCachelineMarker(perf, cacheline_padded, is_small_block_len ? CreateExpr(1) : CreateExpr(0));
    } else {
      Expr res = CreateExpr("block_len");
      auto normal_case = std::make_shared<IfCase>(block_len_ref_actual);
      GE_ASSERT_NOTNULL(normal_case);
      auto small_block_len_case = std::make_shared<IfCase>(cache_line_ele_num);
      GE_ASSERT_NOTNULL(small_block_len_case);
      TernaryOp ternary_op = TernaryOp(CondType::K_EQ, is_small_block_len_checker, CreateExpr(false),
                                       std::move(normal_case), std::move(small_block_len_case));
      ternary_op.SetVariable(res);
      perf.ternary_ops[res] = ternary_op;
      block_len_ref_actual = res;
      // Keep the marker semantics identical to the static path: 1 means the
      // block length was padded to a cache line, so the stride residual is
      // removed by LoadStoreStrideV2Func.
      auto marker =
          TernaryOp(CondType::K_EQ, is_small_block_len_checker, CreateExpr(false), CreateExpr(0), CreateExpr(1));
      marker.SetVariable(cacheline_padded);
      perf.ternary_ops[cacheline_padded] = std::move(marker);
    }
    if (IsFlattenedCodegenShape(node_info, dims)) {
      dims.emplace_back(block_len_ref_actual);
    } else {
      dims[dims.size() - 1UL] = block_len_ref_actual;
    }
    GELOGD("Block len checker[%s], is_small_block_len[%d], block_len[%s]", is_small_block_len_checker.Str().get(),
           is_small_block_len, block_len_ref_actual.Str().get());
  }
  return af::SUCCESS;
}

af::Status ExpandMTE3BlockLen(const NodeDetail &node_info, PerfOutputInfo &perf, std::vector<Expr> &dims) {
  // 满足GM非连续且搬运小于cache line，扩展每次搬运数据量到cache line大小
  StaticExpandResult static_res;

  if (TryInitStaticExpand(node_info, dims, static_res) == af::SUCCESS) {
    // MTE3静态分支：原有行为中block_len_ref是局部拷贝，pad未反映到dims
    int32_t block_len_bytes = static_res.blk_len_val * static_res.data_type_size_val;
    if ((block_len_bytes < static_res.cache_line_size) && (static_res.stride_val > 0)) {
      GELOGD("MTE3 Store: block_len needs padding (static)");
    }
  } else {
    // 动态shape处理 - 创建三元表达式
    auto &block_len_ref_actual = dims[dims.size() - 1UL];
    auto &cache_line_ele_num = static_res.cache_line_ele_num;
    const auto &data_type_size = kDataTypeSizeMap.find(node_info.input_dtype[0]);
    Expr block_len_bytes = af::sym::Mul(block_len_ref_actual, data_type_size->second);
    auto need_padding_checker =
        af::sym::LogicalAnd({af::sym::Gt(node_info.gm_stride, CreateExpr(0)),
                             af::sym::Lt(block_len_bytes, CreateExpr(static_res.cache_line_size))});
    bool need_padding{false};
    if (need_padding_checker.IsConstExpr()) {
      need_padding_checker.GetConstValue(need_padding);
      block_len_ref_actual = need_padding ? std::move(cache_line_ele_num) : std::move(block_len_ref_actual);
    } else {
      Expr res = CreateExpr("mte3_block_len");
      auto normal_case = std::make_shared<IfCase>(block_len_ref_actual);
      GE_ASSERT_NOTNULL(normal_case);
      auto padding_case = std::make_shared<IfCase>(cache_line_ele_num);
      GE_ASSERT_NOTNULL(padding_case);
      TernaryOp ternary_op = TernaryOp(CondType::K_EQ, need_padding_checker, CreateExpr(false), std::move(normal_case),
                                       std::move(padding_case));
      ternary_op.SetVariable(res);
      perf.ternary_ops[res] = ternary_op;
      block_len_ref_actual = res;
    }
    GELOGD("MTE3 Block len padding checker[%s], need_padding[%d], block_len[%s]", need_padding_checker.Str().get(),
           need_padding, block_len_ref_actual.Str().get());
  }
  return af::SUCCESS;
}

af::Status NddmaPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  Expr res_normal;
  Expr res_stride;
  GELOGD("Dma with nddma: %s", node_info.ToString().c_str());
  const auto cacheline_padded = CreateExpr("load_cacheline_padded");
  auto marker = TernaryOp(CreateExpr(0));
  marker.SetVariable(cacheline_padded);
  perf.ternary_ops[cacheline_padded] = std::move(marker);
  std::vector<Expr> dims{node_info.input_dims};
  // 将block_len先扩展到cache line再计算性能
  GE_ASSERT_TRUE(!dims.empty(), "Check node input dims failed, node[%s]", node_info.ToString().c_str());
  GE_ASSERT_SUCCESS(ExpandBlockLen(node_info, perf, dims), "Expand block len failed, node[%s]",
                    node_info.ToString().c_str());
  GE_ASSERT_SUCCESS(
      GetPerf({kNddma, node_info.input_dtype[0], node_info.output_dtype[0], dims, node_info.gm_stride}, res_normal));
  GE_ASSERT_SUCCESS(GetPerf({kNddma + "Stride", node_info.input_dtype[0], node_info.output_dtype[0], node_info.repeats,
                             node_info.gm_stride, node_info.block_count_idx},
                            res_stride));
  GE_ASSERT_SUCCESS(AppendCacheLineConfig(node_info, CacheLineDirection::kGmToUb, perf.cache_line_config));
  perf.pipe_res[PipeType::AIV_MTE2] = res_normal + res_stride;
  return af::SUCCESS;
}

}  // namespace ascendcapi_v2

namespace {
// Data movement APIs only need NodeDetail, so keep them registered for generic ApiPerfFactory lookup.
REGISTER_ASCENDC_EVAL_FUNC_TAG(kLoad, V2, ascendcapi_v2::LoadPerf);
REGISTER_ASCENDC_EVAL_FUNC_TAG(kStore, V2, ascendcapi_v2::StorePerf);
REGISTER_ASCENDC_EVAL_FUNC_TAG(kNddma, V2, ascendcapi_v2::NddmaPerf);
}  // namespace
}  // namespace att
