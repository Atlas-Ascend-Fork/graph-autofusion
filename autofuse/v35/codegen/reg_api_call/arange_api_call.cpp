/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "arange_api_call.h"

#include <algorithm>
#include <sstream>

#include "api_call/utils/api_call_factory.h"
#include "common/checker.h"
#include "rand_seed_offset_api_call.h"

namespace codegen {
namespace {
bool IsSymEqual(const af::Expression &lhs, const af::Expression &rhs) {
  return af::SymbolicUtils::StaticCheckEq(lhs, rhs) == af::TriBool::kTrue;
}

// 退化轴(size 1 且逻辑 stride 0): 对物理偏移(size 1)和逻辑取值(stride 0)均无贡献,
// 物化结果即扁平一维序列; 跳过该轴, 扩维由 Broadcast 通用路径处理。
bool IsDegenerateAxis(const Tensor &output, const size_t pos) {
  return IsSymEqual(output.axis_size[pos], af::sym::kSymbolOne) &&
         IsSymEqual(output.axis_strides[pos], af::sym::kSymbolZero);
}

// 广播轴: 取值沿该轴重复, 逻辑偏移不前进。作为连续片段边界处理; 调用点外层循环不迭代该轴时,
// 在调用内部展开逐帧写入, 物理偏移按连续布局前进, 取值按逻辑 stride(0)保持重复。
void AppendBroadcastFrame(const TPipe &tpipe, const Tensor &output, const Axis &axis, const size_t pos,
                          const size_t index, std::vector<std::pair<std::string, std::string>> &broadcast_frames) {
  const bool size_equal = IsSymEqual(output.axis_size[pos], axis.size_expr);
  const std::string frame_size = (axis.type == Axis::Type::kAxisTypeTileInner || size_equal)
                                     ? axis.actual_size.Str()
                                     : tpipe.tiler.Size(output.axis_size[pos]);
  broadcast_frames.emplace_back(frame_size, tpipe.tiler.Size(output.vectorized_strides[index]));
}

// 后缀轴的逻辑/展平约束。dense Rand/Randn 只读取 offset 首元素, 写地址恒为 write_offset + 0,
// 取值即 base + logical_offset * step, 两者都不依赖后缀轴的逻辑/物理连续性, 故 dense 下把约束
// 整体放宽并记录事实, 由调用点统一 fail closed 兜底; 非 dense 保持原有硬失败。
Status CheckLogicalSuffix(const TPipe &tpipe, const Tensor &output, const bool dense_first_element, const Tensor &slice,
                          const af::Expression &stride, const bool has_fixed_axis, const size_t pos,
                          bool &relaxed_suffix) {
  const bool contiguous_logical_suffix = !has_fixed_axis && IsSymEqual(output.axis_strides[pos], stride);
  if (!contiguous_logical_suffix) {
    if (!dense_first_element) {
      GELOGE(af::FAILED,
             "Arange ApiCall requires a contiguous logical suffix, pos=%u, axis_stride=%s, expect stride=%s, "
             "has_fixed_axis=%d",
             pos, output.axis_strides[pos].Str().get(), stride.Str().get(), static_cast<int32_t>(has_fixed_axis));
      return af::FAILED;
    }
    relaxed_suffix = true;
  }
  const bool unflattenable_inner_tail =
      !slice.vectorized_axis.empty() && tpipe.tiler.GetAxis(slice.vectorized_axis.front()).IsInner();
  if (unflattenable_inner_tail) {
    if (!dense_first_element) {
      GELOGE(af::FAILED, "Arange ApiCall cannot flatten a multi-axis inner tail");
      return af::FAILED;
    }
    relaxed_suffix = true;
  }
  return af::SUCCESS;
}

// 物理步长约束: 从尾向前遍历（vectorized_axis 末位是最内层），首次进入本分支的是最内层轴,
// 其 vectorized_strides 即物化时的物理步长。最内层允许连续（1）或对齐策略产生的 kDiscontinuous
// 布局（32B 对齐因子 = 32/dtype_size，如 int64 下为 4）; 更外层后缀轴必须物理紧凑, 否则带空洞的
// 视图（外层 pad/空洞）会静默错位。
Status CheckPhysicalLayout(const Tensor &output, const bool dense_first_element, const bool is_inner_most,
                           const size_t index, const af::Expression &stride, af::Expression &phys_stride,
                           bool &relaxed_suffix) {
  if (!is_inner_most) {
    const bool compact_physical_suffix = IsSymEqual(output.vectorized_strides[index], stride);
    if (!compact_physical_suffix) {
      if (!dense_first_element) {
        GELOGE(af::FAILED, "Arange ApiCall requires a compact physical suffix, vectorized_stride:%s",
               output.vectorized_strides[index].Str().get());
        return af::FAILED;
      }
      relaxed_suffix = true;
    }
    return af::SUCCESS;
  }
  phys_stride = output.vectorized_strides[index];
  const int64_t dtype_size = af::GetSizeByDataType(output.dtype);
  GE_ASSERT_TRUE(dtype_size > 0, "Arange output dtype size is invalid, dtype:%d", static_cast<int32_t>(output.dtype));
  const int64_t align_factor = 32 / dtype_size;
  const bool supported_phys_stride =
      IsSymEqual(phys_stride, af::sym::kSymbolOne) || IsSymEqual(phys_stride, af::Symbol(align_factor));
  if (!supported_phys_stride) {
    if (!dense_first_element) {
      GELOGE(af::FAILED, "Arange ApiCall supports only contiguous or 32B-aligned discontinuous layout, phys_stride:%s",
             phys_stride.Str().get());
      return af::FAILED;
    }
    relaxed_suffix = true;
  }
  return af::SUCCESS;
}
// 非广播、非固定的后缀轴: 记录连续后缀并校验逻辑/物理布局约束。
Status AppendSuffixAxis(const TPipe &tpipe, const Tensor &output, const bool dense_first_element, const size_t index,
                        const size_t pos, const ascir::AxisId axis_id, const af::Expression &stride, Tensor &slice,
                        const bool has_fixed_axis, af::Expression &phys_stride, bool &relaxed_suffix) {
  GE_CHK_STATUS_RET(
      CheckLogicalSuffix(tpipe, output, dense_first_element, slice, stride, has_fixed_axis, pos, relaxed_suffix));
  const bool is_inner_most = slice.vectorized_axis.empty();
  slice.vectorized_axis.insert(slice.vectorized_axis.begin(), axis_id);
  slice.vectorized_axis_pos.insert(slice.vectorized_axis_pos.begin(), pos);
  slice.vectorized_strides.insert(slice.vectorized_strides.begin(), output.vectorized_strides[index]);
  GE_CHK_STATUS_RET(
      CheckPhysicalLayout(output, dense_first_element, is_inner_most, index, stride, phys_stride, relaxed_suffix));
  return af::SUCCESS;
}

}  // namespace

Status ArangeApiCall::ParseAttr(const ascir::NodeView &node) {
  GE_CHK_GRAPH_STATUS_RET(node->attr.ir_attr->GetAttrValue("base", base_), "Failed to get Arange base attr");
  GE_CHK_GRAPH_STATUS_RET(node->attr.ir_attr->GetAttrValue("step", step_), "Failed to get Arange step attr");
  return af::SUCCESS;
}

Status ArangeApiCall::ParseVectorizedLayout(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                                            const Tensor &output, const bool dense_first_element, Tensor &slice,
                                            af::Expression &stride, bool &has_fixed_axis, af::Expression &phys_stride,
                                            std::vector<std::pair<std::string, std::string>> &broadcast_frames,
                                            bool &relaxed_suffix) const {
  GE_ASSERT_TRUE(output.vectorized_axis.size() == output.vectorized_axis_pos.size() &&
                     output.vectorized_axis.size() == output.vectorized_strides.size(),
                 "Arange vectorized layout metadata size mismatch: axis=%zu, axis_pos=%zu, strides=%zu, "
                 "expect equal",
                 output.vectorized_axis.size(), output.vectorized_axis_pos.size(), output.vectorized_strides.size());
  // 物化物理步长：连续布局（vectorized_strides==1）时为 1；对齐策略标记为
  // kDiscontinuous 时尾轴 vectorized_strides 不为 1（如 int64 下 32B 对齐=4），
  // 物化需按该步长跳格写入，与消费方（Store/DataCopy）的非连续布局保持一致。
  for (size_t i = output.vectorized_axis.size(); i > 0U; --i) {
    const auto index = i - 1U;
    const auto id = output.vectorized_axis[index];
    const auto pos = output.vectorized_axis_pos[index];
    GE_ASSERT_TRUE(pos < output.axis_size.size() && pos < output.axis_strides.size(),
                   "Arange vectorized axis position out of range, pos=%u, axis_size size=%zu, axis_strides "
                   "size=%zu",
                   pos, output.axis_size.size(), output.axis_strides.size());
    if (IsDegenerateAxis(output, pos)) {
      continue;
    }
    const auto &axis = tpipe.tiler.GetAxis(id);
    GE_CHK_BOOL_RET_STATUS(IsSymEqual(output.axis_size[pos], axis.size), af::FAILED,
                           "Arange ApiCall requires a bounded vectorized layout, pos=%u, axis_size=%s, "
                           "axis size=%s",
                           pos, output.axis_size[pos].Str().get(), axis.size.Str().get());
    const bool fixed = std::find(current_axis.begin(), current_axis.end(), id) != current_axis.end();
    for (const auto current : current_axis) {
      GE_CHK_BOOL_RET_STATUS(current == id || !tpipe.tiler.IsFrom(current, id), af::FAILED,
                             "Arange ApiCall cannot prove a derived current-axis local range");
    }
    if (fixed) {
      GE_CHK_BOOL_RET_STATUS(axis.type == Axis::Type::kAxisTypeOriginal || axis.IsInner(), af::FAILED,
                             "Arange ApiCall cannot prove the current-axis loop bound");
      has_fixed_axis = true;
    } else if (IsSymEqual(output.axis_strides[pos], af::sym::kSymbolZero)) {
      has_fixed_axis = true;
      AppendBroadcastFrame(tpipe, output, axis, pos, index, broadcast_frames);
    } else {
      GE_CHK_STATUS_RET(AppendSuffixAxis(tpipe, output, dense_first_element, index, pos, id, stride, slice,
                                         has_fixed_axis, phys_stride, relaxed_suffix));
    }
    stride = af::sym::Mul(stride, output.axis_size[pos]);
  }
  return af::SUCCESS;
}

Status ArangeApiCall::Generate(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                               const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                               const std::vector<std::reference_wrapper<const Tensor>> &outputs,
                               std::string &result) const {
  GE_ASSERT_TRUE(inputs.empty(), "Arange ApiCall must have no inputs, but got %zu inputs", inputs.size());
  GE_ASSERT_TRUE(outputs.size() == 1U, "Arange ApiCall must have exactly one output, but got %zu outputs",
                 outputs.size());
  const auto &output = outputs[0].get();
  GE_ASSERT_TRUE(output.dtype == ge::DT_INT32 || output.dtype == ge::DT_INT64,
                 "Arange supports only int32 and int64, dtype:%d", static_cast<int32_t>(output.dtype));

  std::string dtype_name;
  GE_CHK_STATUS_RET(Tensor::DtypeName(output.dtype, dtype_name), "Get Arange dtype failed, dtype:%d",
                    static_cast<int32_t>(output.dtype));
  const auto base = tpipe.tiler.ActualSize(base_);
  const auto step = tpipe.tiler.ActualSize(step_);
  GE_ASSERT_TRUE(!base.empty() && !step.empty(), "Failed to generate Arange base or step expression");
  const auto logical_offset = tpipe.tiler.Offset(current_axis, output.axis, output.axis_strides);
  const auto write_offset = tpipe.tiler.TensorVectorizedOffset(current_axis, output);
  // A Loop fixes a prefix of the local view. TensorActualSize(output) still
  // includes that prefix, so only the remaining contiguous suffix is written.
  auto slice = output;
  slice.vectorized_axis.clear();
  slice.vectorized_axis_pos.clear();
  slice.vectorized_strides.clear();
  af::Expression stride = af::Symbol(1);
  bool has_fixed_axis = false;
  af::Expression phys_stride = af::sym::kSymbolOne;
  std::vector<std::pair<std::string, std::string>> broadcast_frames;
  // dense 判定必须先于布局解析: 命中时只物化首元素, 布局解析只需放行不影响首元素
  // 地址与取值的后缀约束。
  const bool dense_first_element = IsDenseRandOffsetProducer(node, tpipe, output);
  bool relaxed_suffix = false;
  GE_CHK_STATUS_RET(ParseVectorizedLayout(tpipe, current_axis, output, dense_first_element, slice, stride,
                                          has_fixed_axis, phys_stride, broadcast_frames, relaxed_suffix),
                    "Failed to parse Arange vectorized layout");
  // 物化上界：连续布局下物理跨度即有效元素数，保持原有取值（TensorActualSize /
  // actual_size）；kDiscontinuous 布局下物理跨度是有效元素数的数倍，必须用后缀
  // 有效元素数（各后缀轴 size 乘积）作为循环上界，否则按 phys_stride 跳格写入会越界。
  std::string count;
  if (af::SymbolicUtils::StaticCheckEq(phys_stride, af::sym::kSymbolOne) != af::TriBool::kTrue) {
    af::Expression effective_count = af::sym::kSymbolOne;
    for (size_t k = 0; k < slice.vectorized_axis.size(); ++k) {
      const auto pos = slice.vectorized_axis_pos[k];
      GE_ASSERT_TRUE(pos < slice.axis_size.size(), "Arange slice axis position out of range");
      effective_count = af::sym::Mul(effective_count, slice.axis_size[pos]);
    }
    count = tpipe.tiler.Size(effective_count);
  } else {
    count = has_fixed_axis ? tpipe.tiler.TensorActualSize(slice) : output.actual_size.Str();
  }
  // dense Rand/Randn 设备端只读取 offset 的 tile 起始元素 (GetValue(0)), 其余 offset[i]
  // 由 base+i 推导。此时只物化首元素, 避免为整段 offset 生成 O(tile) 的标量 SetValue。
  // 是否截断与 RandSeedOffsetApiCall 的 dense 选择严格同源: 任一下游会回退 SIMT 时
  // IsDenseRandOffsetProducer 返回 false, 仍物化完整序列。
  // 仅在没有广播帧需要展开、且物化布局连续时才可截断: 此时写的首个元素
  // (write_offset + 0, 取值 base + logical_offset * step) 正是 dense 消费者
  // (同循环体内的 Rand/Randn) 读取的 offset 切片首元素。
  const bool dense_offset_only =
      dense_first_element && broadcast_frames.empty() &&
      af::SymbolicUtils::StaticCheckEq(phys_stride, af::sym::kSymbolOne) == af::TriBool::kTrue;
  // ParseVectorizedLayout 只在 dense 场景放宽了后缀约束; 若最终没有走首元素截断
  // (如出现广播帧或非连续步长), 该后缀仍需完整展平, 必须显式失败, 不能退化成
  // 静默错位的物化。未放宽的路径保持改动前的既有行为。
  if (relaxed_suffix && !dense_offset_only) {
    GELOGE(af::FAILED,
           "Arange ApiCall cannot materialize a relaxed vectorized suffix without dense first-element truncation, "
           "broadcast_frames=%zu, phys_stride=%s",
           broadcast_frames.size(), phys_stride.Str().get());
    return af::FAILED;
  }

  std::stringstream ss;
  std::string write_addr = write_offset;
  for (size_t frame = 0UL; frame < broadcast_frames.size(); ++frame) {
    const auto &var = "arange_b" + std::to_string(frame);
    ss << "for (int64_t " << var << " = 0; " << var << " < " << broadcast_frames[frame].first << "; ++" << var << ") {"
       << std::endl;
    write_addr += " + " + var + " * " + broadcast_frames[frame].second;
  }
  // lane 恒定 Arange（沿全部向量化轴 stride 为 0，取值轴在外层循环）：每轮外层
  // 循环只物化 1 个元素，消费侧 VfNode 以 LoadAlign 向量加载该 buffer 时 lane 1+
  // 读到未初始化垃圾（折叠、单节点 VF、根图三种形态均存在此问题）。
  // 补写 BlkAlign<dtype>(1) 个相同值（32B 对齐块按 dtype 折算的元素数，int64 为 4、
  // int32 为 8），覆盖 LoadAlign 的对齐读取宽度，与 dtype 解耦。
  bool all_vec_strides_zero = !output.vectorized_strides.empty();
  for (const auto &vec_stride : output.vectorized_strides) {
    if (af::SymbolicUtils::StaticCheckNe(vec_stride, af::sym::kSymbolZero) == af::TriBool::kTrue) {
      all_vec_strides_zero = false;
      break;
    }
  }
  if (dense_offset_only) {
    ss << output << ".SetValue(static_cast<uint32_t>(" << write_addr << "), static_cast<" << dtype_name << ">((" << base
       << ") + (" << logical_offset << ") * (" << step << ")));" << std::endl;
  } else if (all_vec_strides_zero) {
    ss << "  for (int64_t arange_bcast = 0; arange_bcast < KernelUtils::BlkAlign<" << dtype_name
       << ">(1); ++arange_bcast) {" << std::endl;
    ss << "    " << output << ".SetValue(static_cast<uint32_t>(" << write_addr << " + arange_bcast), static_cast<"
       << dtype_name << ">((" << base << ") + (" << logical_offset << ") * (" << step << ")));" << std::endl;
    ss << "  }" << std::endl;
  } else {
    // 连续布局（phys_stride=1）保持原物化格式；kDiscontinuous 布局按
    // vectorized_strides 跳格写入。
    std::string arange_index = "arange_i";
    if (af::SymbolicUtils::StaticCheckEq(phys_stride, af::sym::kSymbolOne) != af::TriBool::kTrue) {
      arange_index = "arange_i * (" + tpipe.tiler.Size(phys_stride) + ")";
    }
    ss << "for (int64_t arange_i = 0; arange_i < " << count << "; ++arange_i) {" << std::endl;
    ss << "  " << output << ".SetValue(static_cast<uint32_t>(" << write_addr << " + " << arange_index
       << "), static_cast<" << dtype_name << ">((" << base << ") + (" << logical_offset << " + arange_i) * (" << step
       << ")));" << std::endl;
    ss << "}" << std::endl;
  }
  for (size_t frame = 0UL; frame < broadcast_frames.size(); ++frame) {
    ss << "}" << std::endl;
  }
  result = ss.str();
  return af::SUCCESS;
}

static ApiCallRegister<ArangeApiCall> register_arange_api_call("ArangeApiCall");
}  // namespace codegen
