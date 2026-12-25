/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "reg_reduce_api_call.h"

#include "codegen/api_call/reduce/reduce_api_call_base.h"
#include <sstream>
#include "attr_utils.h"
#include "ascir_ops.h"
#include "common_utils.h"
#include "common/ge_common/debug/log.h"
#include "common/checker.h"
#include "graph/ascendc_ir/utils/asc_tensor_utils.h"
#include "api_call/utils/api_call_factory.h"
#include "codegen/expression_convert_struct.h"
#include "reg_api_call_utils.h"
#include "codegen_api_param/codegen_api_param.h"
#include "ascir/reg_func/reduce_reuse_utils.h"
#include "indirect_load_utils.h"

namespace codegen {
namespace semantic = ascgen_utils::template_semantic;
using namespace af::ops;
using namespace af::ascir_op;
using namespace ascgen_utils;
using namespace reduce_base;

namespace {
bool IsLogicalReduceApi(const std::string &api_name) {
  return api_name == "ReduceAny" || api_name == "ReduceAll";
}

Status GetReduceExecDtypeName(const std::string &api_name, ge::DataType dtype, std::string &dtype_name) {
  if (dtype == ge::DT_BOOL) {
    GE_CHK_BOOL_RET_STATUS(IsLogicalReduceApi(api_name), af::FAILED,
                           "Codegen(reg reduce) unsupported bool dtype for api:%s", api_name.c_str());
    dtype_name = "uint8_t";
    return af::SUCCESS;
  }
  return Tensor::DtypeName(dtype, dtype_name);
}

void AppendBoolLogicalReducePreprocess(const Tensor &x, const Tensor &y, const std::string &x_name_after_reinterpret,
                                       const std::string &output_name, std::vector<std::string> &pre_process) {
  pre_process.emplace_back("LocalTensor<uint8_t> " + x_name_after_reinterpret + " = " + x.Str() +
                           ".template ReinterpretCast<uint8_t>();\n");
  pre_process.emplace_back("LocalTensor<uint8_t> " + output_name + " = " + y.Str() +
                           ".template ReinterpretCast<uint8_t>();\n");
}

void AppendMultiReduceTmp(const TPipe &tpipe, const std::string &dtype_name, int64_t tmp_reduce_id,
                          std::vector<std::string> &pre_process) {
  pre_process.emplace_back("LocalTensor<" + dtype_name + "> tmp_reduce;\n");
  pre_process.emplace_back("tmp_reduce = " + tpipe.tmp_buf.name + "_" + std::to_string(tmp_reduce_id) +
                           ".template ReinterpretCast<" + dtype_name + ">();\n");
}

void AppendReduceInputOutputParams(const TPipe &tpipe, const Tensor &x, const Tensor &y,
                                   const std::vector<ascir::AxisId> &current_axis, const std::string &input_name,
                                   const std::string &output_name, bool need_multi_reduce,
                                   const std::string &tmp_reduce_offset, CodegenApiParam &api_param) {
  if (need_multi_reduce) {
    api_param.output_params.emplace_back("tmp_reduce", true,
                                         tmp_reduce_offset.empty() ? CombinedExprFactory::Constant(0)
                                                                   : CombinedExprFactory::SymbolVar(tmp_reduce_offset));
    api_param.input_params.emplace_back(
        input_name, true, CombinedExprFactory::SymbolVar(tpipe.tiler.TensorVectorizedOffset(current_axis, x)));
    return;
  }
  api_param.output_params.emplace_back(
      output_name, true, CombinedExprFactory::SymbolVar(tpipe.tiler.TensorVectorizedOffset(current_axis, y)));
  api_param.input_params.emplace_back(
      input_name, true, CombinedExprFactory::SymbolVar(tpipe.tiler.TensorVectorizedOffset(current_axis, x)));
}

void AppendReduceMeanPostProcess(const TPipe &tpipe, const Tensor &x, const Tensor &y, const std::string &dtype_name,
                                 std::vector<std::string> &post_process) {
  std::string mutable_dtype_name = dtype_name;
  ReduceMeanCodeGen(mutable_dtype_name, tpipe, x, y, post_process);
}

void AppendSerialMergePostProcess(const std::string &loop_var, const std::string &output_name,
                                  const std::string &instr_type, std::vector<std::string> &post_process) {
  post_process.emplace_back("if (" + loop_var + " == 0) {\n");
  post_process.emplace_back("DataCopyExtend(" + output_name + "[0], tmp_reduce[0], temp_size);\n");
  post_process.emplace_back("} else {\n");
  post_process.emplace_back("AscendC::" + instr_type + "(" + output_name + "[0], tmp_reduce[0], " + output_name +
                            "[0], temp_size);\n");
  post_process.emplace_back("}\n");
}

void AppendBinaryAccumulatePreProcess(const std::string &loop_var, const Tensor &y, const std::string &dtype_name,
                                      std::vector<std::string> &pre_process) {
  pre_process.emplace_back("uint32_t temp_size = " + KernelUtils::SizeAlign() + "(" + y.actual_size.Str() +
                           ", 32/sizeof(" + dtype_name + "));\n");
  pre_process.emplace_back("uint32_t bin_acc_id = 0;\n");
  pre_process.emplace_back("for (uint32_t bin_shift = static_cast<uint32_t>(" + loop_var +
                           "); (bin_shift & 1U) != 0U; bin_shift >>= 1U) {\n");
  pre_process.emplace_back("++bin_acc_id;\n");
  pre_process.emplace_back("}\n");
}

void AppendBinaryAccumulatePostProcess(const std::string &loop_var, const std::string &loop_size,
                                       const std::string &slot_count, const std::string &output_name,
                                       const std::string &instr_type, std::vector<std::string> &post_process) {
  const std::string cache_read = "tmp_reduce[temp_size * bin_slot]";
  const std::string cache_write = "tmp_reduce[temp_size * bin_acc_id]";
  post_process.emplace_back("for (uint32_t bin_slot = 0; bin_slot < bin_acc_id; ++bin_slot) {\n");
  post_process.emplace_back("AscendC::" + instr_type + "(" + cache_write + ", " + cache_write + ", " + cache_read +
                            ", temp_size);\n");
  post_process.emplace_back("}\n");
  post_process.emplace_back("if (" + loop_var + " == " + loop_size + " - 1) {\n");
  post_process.emplace_back("const uint32_t bin_slot_count = " + slot_count + ";\n");
  post_process.emplace_back("DataCopyExtend(" + output_name + "[0], " + cache_write + ", temp_size);\n");
  post_process.emplace_back("for (uint32_t bin_slot = bin_acc_id + 1; bin_slot < bin_slot_count; ++bin_slot) {\n");
  post_process.emplace_back("if (((" + loop_size + " >> bin_slot) & 1U) != 0U) {\n");
  post_process.emplace_back("AscendC::" + instr_type + "(" + output_name + "[0], " + cache_read + ", " + output_name +
                            "[0], temp_size);\n");
  post_process.emplace_back("}\n");
  post_process.emplace_back("}\n");
  post_process.emplace_back("}\n");
}

void AppendMultiReducePostProcess(const TPipe &tpipe, const Tensor &y, const std::vector<ascir::AxisId> &current_axis,
                                  const std::string &output_name, const std::string &dtype_name,
                                  const std::string &instr_type, const std::string &loop_size,
                                  const std::string &slot_count, std::vector<std::string> &post_process) {
  const std::string loop_var = tpipe.tiler.GetAxis(current_axis.back()).Str();
  post_process.emplace_back("AscendC::PipeBarrier<PIPE_V>();\n");
  if (slot_count.empty()) {
    post_process.emplace_back("uint32_t temp_size = " + KernelUtils::SizeAlign() + "(" + y.actual_size.Str() +
                              ", 32/sizeof(" + dtype_name + "));\n");
    AppendSerialMergePostProcess(loop_var, output_name, instr_type, post_process);
    return;
  }
  AppendBinaryAccumulatePostProcess(loop_var, loop_size, slot_count, output_name, instr_type, post_process);
}

std::string BuildReduceSemanticFeature(bool is_ar, bool is_reuse_source, bool need_multi_reduce) {
  std::string semantic_feature = is_ar ? semantic::kAr : semantic::kRa;
  semantic_feature +=
      is_reuse_source ? "/" + std::string(semantic::kReuseSrc) : "/" + std::string(semantic::kNoReuseSrc);
  if (need_multi_reduce) {
    semantic_feature += "/" + std::string(semantic::kMultiRound);
  }
  return semantic_feature;
}

Status GetReduceTmpBufferId(const std::unordered_map<int64_t, int64_t> &tmp_buf_id, int64_t life_time_axis_id,
                            const std::string &buffer_name, int64_t &buffer_id) {
  const auto iterator = tmp_buf_id.find(life_time_axis_id);
  GE_CHK_BOOL_RET_STATUS(iterator != tmp_buf_id.end(), af::FAILED,
                         "RegReduceApiCall(%s) cannot find tmp buffer id to use.", buffer_name.c_str());
  buffer_id = iterator->second;
  return af::SUCCESS;
}

// 与 ReduceMergedSizeCodeGen 的非尾轴分组规则一致，只识别实际累积进 first/first_actual 的轴。
bool IsAxisInFirstGroup(const Tensor &x, const Tensor &y, ascir::AxisId axis_id) {
  bool is_first = true;
  size_t last_not_1_axis_size_index = 0xFFFFFFFF;
  const size_t num_axes = x.vectorized_axis.size();
  for (size_t i = 0; i + 1 < num_axes; ++i) {
    if (x.vectorized_strides[i] == 0 && y.vectorized_strides[i] == 0) {
      continue;
    }
    if (is_first && last_not_1_axis_size_index != 0xFFFFFFFF) {
      is_first = !((y.vectorized_strides[i] == 0 && y.vectorized_strides[last_not_1_axis_size_index] != 0) ||
                   (y.vectorized_strides[i] != 0 && y.vectorized_strides[last_not_1_axis_size_index] == 0));
    }
    if (!is_first) {
      break;
    }
    if (x.vectorized_axis[i] == axis_id) {
      return true;
    }
    last_not_1_axis_size_index = i;
  }
  return false;
}

Status PrepareReduceApiParam(const TPipe &tpipe, const Tensor &x, const Tensor &y, const std::string &api_name,
                             const std::string &dtype_name, const std::string &x_name_after_reinterpret,
                             int32_t type_value, const std::string &reduce_pattern, const std::string &is_reuse_source,
                             ascir::AxisId loop_axis, std::shared_ptr<CodegenApiParam> &api_param) {
  api_param = af::ComGraphMakeShared<CodegenApiParam>();
  GE_ASSERT_NOTNULL(api_param);

  const bool exclude_loop_axis = loop_axis != af::kIdNone;
  ReduceMergedSizeCodeGen(tpipe, api_param->api_pre_process, x, y);
  if (exclude_loop_axis) {
    api_param->api_pre_process.emplace_back("uint32_t reduce_a_actual = static_cast<uint32_t>(first_actual / " +
                                            tpipe.tiler.GetAxis(loop_axis).actual_size.Str() + ");\n");
  }
  if (y.dtype == ge::DT_BOOL && IsLogicalReduceApi(api_name)) {
    const std::string output_name = y.Str() + "_exec";
    AppendBoolLogicalReducePreprocess(x, y, x_name_after_reinterpret, output_name, api_param->api_pre_process);
  }
  const std::string reduce_a_actual = exclude_loop_axis ? "reduce_a_actual" : "first_actual";
  ReduceDimACodeGen(x, api_name, api_param->api_pre_process, reduce_a_actual);
  // ReduceInit 需要给外层循环将访问的所有行补 padding，因此仍使用完整的 first_actual。
  ReduceInitCodeGen(x, y, type_value, api_param->api_pre_process, tpipe, dtype_name, x_name_after_reinterpret);
  api_param->api_pre_process.emplace_back("uint32_t tmp_reduce_shape[] = {" + reduce_a_actual + ", last};\n");
  api_param->api_name = api_name == "ReduceMean" ? "ReduceSumExtend" : api_name + "Extend";
  api_param->template_params.emplace_back(dtype_name);
  api_param->template_params.emplace_back(reduce_pattern);
  api_param->template_params.emplace_back(is_reuse_source);
  return af::SUCCESS;
}

struct MultiReduceMergeInfo {
  std::string loop_size;
  std::string slot_count;
  std::string tmp_reduce_offset;
};

bool IsBinaryAccumulateReduce(const af::AscNodePtr &node, const std::string &instr_type, ascir::AxisId loop_axis) {
  if (instr_type != "Add" && instr_type != "Mul") {
    return false;
  }
  return node != nullptr && node->attr.sched.loop_axis == loop_axis && af::ascir::IsBinaryAccumEnabled(*node);
}

void AppendReducePostProcess(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis, const Tensor &x,
                             const Tensor &y, const std::string &api_name, const std::string &output_name,
                             const std::string &dtype_name, const std::string &instr_type, bool need_multi_reduce,
                             const MultiReduceMergeInfo &merge, CodegenApiParam &api_param) {
  if (!need_multi_reduce && api_name == "ReduceMean") {
    // Mean算子在非multi_reduce时需要额外的后处理（除法）
    AppendReduceMeanPostProcess(tpipe, x, y, dtype_name, api_param.api_post_process);
  }
  if (need_multi_reduce) {
    AppendMultiReducePostProcess(tpipe, y, current_axis, output_name, dtype_name, instr_type, merge.loop_size,
                                 merge.slot_count, api_param.api_post_process);
  }
}

Status RegisterReduceApiParam(const af::AscNodePtr &node, const std::string &node_name,
                              std::shared_ptr<CodegenApiParam> &api_param) {
  GE_CHK_STATUS_RET(CodegenApiParam::Register(node, api_param), "CodegenApiParam Register failed for node %s",
                    node_name.c_str());
  return af::SUCCESS;
}
}  // namespace

Status RegReduceApiCall::ParseAttr(const ascir::NodeView &node) {
  const auto &in_node = af::ascir::GetReduceInputNode(node);
  GE_CHECK_NOTNULL(in_node);
  if (af::ascir::HasSingleOutNode(in_node) && !af::ascir::HasUpstreamBroadcastOnReduceAxis(*node)) {
    is_reuse_source_ = "true";
  }
  const auto &in_attr = in_node->outputs[0].attr;
  const auto &out_attr = node->outputs[0].attr;
  const bool is_ar = !in_attr.vectorized_strides.empty() && !out_attr.vectorized_strides.empty() &&
                     in_attr.vectorized_strides.back() != 0 && out_attr.vectorized_strides.back() == 0;
  // ReduceInit 会原地改写 AR 归约的输入 source；is_reuse_source 也允许 API 复用输入 buffer。
  mutates_input_in_place_ = is_ar || is_reuse_source_ == "true";
  return af::SUCCESS;
}

// [embedding-bag 规约直出] post-Reduce 的搬运参数：IL 段已把各组规约结果按块内输出对序紧凑写入
// 局部目标（前 count 个 float 即本轮全部结果），这里整段搬入本节点输出缓冲（q2 生命周期语义
// 不变，下游照常消费）。API 名无害化为纯类型转换（发射 static_cast<void>(cal_count); 合法
// 空语句），语义在 pre_process。
// [embedding-bag 规约直出] 本 Reduce 的输入生产者是行搬运形态的 IndirectLoad：IL 段已把规约结果
// 紧凑写入局部目标，本节点退化为整段搬运。
bool RegReduceApiCall::IsEmbeddingBagReduceCopy() const {
  const auto asc_node = std::dynamic_pointer_cast<af::AscNode>(node);
  if (asc_node == nullptr) {
    return false;
  }
  const auto producer = ascgen_utils::indirect_load::GetInputProducer(asc_node, 0UL);
  if (producer == nullptr || !af::ops::IsOps<af::ascir_op::IndirectLoad>(producer) ||
      ::ascir::GetTemplateIdOrDefault(*producer) != ::ascir::TemplateId::kIndirectLoadSimt) {
    return false;
  }
  ascgen_utils::indirect_load::Implementation implementation = ascgen_utils::indirect_load::Implementation::kDefault;
  return ascgen_utils::indirect_load::GetImplementation(producer, implementation) == af::SUCCESS &&
         implementation == ascgen_utils::indirect_load::Implementation::kEmbeddingBagReduce;
}

Status RegReduceApiCall::BuildEmbeddingBagCopyApiParam(const TPipe &tpipe, const Tensor &x, const Tensor &y,
                                                       std::shared_ptr<CodegenApiParam> &api_param) const {
  auto bag_param = af::ComGraphMakeShared<CodegenApiParam>();
  GE_ASSERT_NOTNULL(bag_param);
  bag_param->api_name = "(void)";
  // 搬运元素数 = 局部目标的块内输出对数。局部目标的向量化轴为 [块内输出对, 尾轴]（生产
  // 流程恒为两个），取除最后一个向量化轴以外的向量化轴尺寸之积；IL 侧行搬运发射使用的
  // 块内元素数是全部向量化轴尺寸之积，两者出自同一个张量的同一组轴，不依赖
  // IndirectLoad 节点名。32B 对齐部分走向量 DataCopy，尾部不足 32B 的部分逐元素
  // 搬运；末尾全流水同步保证下游搬运可见。
  GE_ASSERT_TRUE(!x.vectorized_axis_pos.empty(),
                 "IndirectLoad embedding-bag reduce copy requires a vectorized value tensor.");
  af::Expression bag_pair_count = af::ops::One;
  for (size_t pos = 0UL; pos + 1UL < x.vectorized_axis_pos.size(); ++pos) {
    GE_ASSERT_TRUE(x.vectorized_axis_pos[pos] < x.axis_size.size(), "Codegen vectorized axis position is invalid.");
    bag_pair_count = af::sym::Mul(bag_pair_count, x.axis_size[x.vectorized_axis_pos[pos]]);
  }
  const std::string bag_count_expr = tpipe.tiler.ActualSize(bag_pair_count);
  bag_param->api_pre_process.emplace_back("  const uint32_t bag_cp_aligned = " + bag_count_expr + " & ~7U;\n");
  std::stringstream bag_cp_ss;
  bag_cp_ss << "  if (bag_cp_aligned != 0U) {\n";
  bag_cp_ss << "    AscendC::DataCopy(" << y.Str() << ", " << x.Str() << ", bag_cp_aligned);\n";
  bag_cp_ss << "  }\n";
  bag_cp_ss << "  for (uint32_t bag_cp_i = bag_cp_aligned; bag_cp_i < " << bag_count_expr << "; ++bag_cp_i) {\n";
  bag_cp_ss << "    " << y.Str() << ".SetValue(bag_cp_i, " << x.Str() << ".GetValue(bag_cp_i));\n";
  bag_cp_ss << "  }\n";
  bag_cp_ss << "  AscendC::PipeBarrier<PIPE_ALL>();\n";
  bag_param->api_pre_process.emplace_back(bag_cp_ss.str());
  bag_param->cal_count = CombinedExprFactory::SymbolVar(bag_count_expr);
  bag_param->semantic_feature = "reduce";
  api_param = bag_param;
  return af::SUCCESS;
}

Status RegReduceApiCall::BuildApiParam(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                                       const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                                       const std::vector<std::reference_wrapper<const Tensor>> &outputs) const {
  // [embedding-bag 规约直出] 同 GenerateApiCallString 特化：ApiParam 走基类注册，
  // 发射内容由该特化覆盖（cal_count 与输出绑定保持一致）。
  if (this->api_name_ == "ReduceSum" && IsEmbeddingBagReduceCopy()) {
    std::shared_ptr<CodegenApiParam> bag_api_param;
    GE_ASSERT_SUCCESS(BuildEmbeddingBagCopyApiParam(tpipe, inputs[0].get(), outputs[0].get(), bag_api_param));
    return RegisterReduceApiParam(this->node, this->node_name, bag_api_param);
  }
  auto iter = reduce_type_map.find(this->api_name_);
  GE_CHK_BOOL_RET_STATUS(iter != reduce_type_map.end(), af::FAILED, "Codegen unsupported reg reduce api::%s",
                         this->api_name_.c_str());
  auto &[type_value, instr_type] = iter->second;

  auto x = inputs[0].get();
  auto y = outputs[0].get();

  std::string reduce_pattern;
  GetIsArAndPattern(x, y, x.isAr, reduce_pattern);
  CheckReduceSpecificParamsForCodegen(
      {this->node, this->api_name_, &tpipe, &x, &y, current_axis.back(), true, is_reuse_source_ == "true"});

  std::string dtype_name;
  GE_CHK_STATUS_RET(GetReduceExecDtypeName(this->api_name_, y.dtype, dtype_name),
                    "Codegen(reg reduce) get data type:%d failed", static_cast<int32_t>(y.dtype));
  GELOGI("Tensor::DtypeName(y.dtype) == %s", dtype_name.c_str());

  const bool is_bool_logical_reduce = y.dtype == ge::DT_BOOL && IsLogicalReduceApi(this->api_name_);
  const std::string input_name = is_bool_logical_reduce ? x.Str() + "_exec" : x.Str();
  const std::string output_name = is_bool_logical_reduce ? y.Str() + "_exec" : y.Str();

  const bool need_multi_reduce = IsNeedMultiReduceInCodegen(tpipe.tiler, x, y, current_axis.back());
  MultiReduceMergeInfo merge;
  ascir::AxisId loop_axis = af::kIdNone;
  if (!need_multi_reduce && x.isAr && node != nullptr && IsAxisInFirstGroup(x, y, node->attr.sched.loop_axis)) {
    loop_axis = node->attr.sched.loop_axis;
  }

  std::shared_ptr<CodegenApiParam> api_param;
  GE_CHK_STATUS_RET(PrepareReduceApiParam(tpipe, x, y, this->api_name_, dtype_name, input_name, type_value,
                                          reduce_pattern, is_reuse_source_, loop_axis, api_param),
                    "Codegen(reg reduce) prepare api param failed for node %s", this->node_name.c_str());

  if (need_multi_reduce) {
    int64_t life_time_axis_id = 0L;
    int64_t tmp_reduce_id = -1L;
    GE_CHK_STATUS_RET(GetReduceTmpBufferId(this->tmp_buf_id, life_time_axis_id, "tmp_reduce_id", tmp_reduce_id));
    AppendMultiReduceTmp(tpipe, dtype_name, tmp_reduce_id, api_param->api_pre_process);
    const auto &round_loop_axis = tpipe.tiler.GetAxis(current_axis.back());
    merge.loop_size = round_loop_axis.loop_size.Str();
    if (IsBinaryAccumulateReduce(node, instr_type, current_axis.back())) {
      AppendBinaryAccumulatePreProcess(round_loop_axis.Str(), y, dtype_name, api_param->api_pre_process);
      merge.slot_count = std::to_string(af::ascir::kBinaryAccMaxSlots) + "U";
      merge.tmp_reduce_offset = "temp_size * bin_acc_id";
    }
  }

  // need_multi_reduce 时输出到 tmp_reduce[0]
  AppendReduceInputOutputParams(tpipe, x, y, current_axis, input_name, output_name, need_multi_reduce,
                                merge.tmp_reduce_offset, *api_param);

  const bool needs_widened_tmp = x.dtype == ge::DT_INT8 && api_name_ == "ReduceSum";
  if (is_reuse_source_ != "true" || needs_widened_tmp) {
    int64_t id = -1L;
    GE_CHK_STATUS_RET(GetReduceTmpBufferId(tmp_buf_id, -1L, "sharedTmpBuffer", id));
    api_param->tmp_buf_name = tpipe.tmp_buf.name + "_" + std::to_string(id);
  }
  api_param->cal_count = CombinedExprFactory::SymbolVar("tmp_reduce_shape");

  AppendReducePostProcess(tpipe, current_axis, x, y, this->api_name_, output_name, dtype_name, instr_type,
                          need_multi_reduce, merge, *api_param);

  api_param->semantic_feature = BuildReduceSemanticFeature(x.isAr, is_reuse_source_ == "true", need_multi_reduce);
  if (!merge.slot_count.empty()) {
    api_param->semantic_feature += "/" + std::string(semantic::kBinaryAccum);
  }

  // 结束代码块（与ReduceMergedSizeCodeGen生成的 { 对应）
  api_param->api_post_process.emplace_back("}\n");

  return RegisterReduceApiParam(this->node, this->node_name, api_param);
}

Status RegReduceApiCall::GenDimensionParam(const CodegenApiParam &api_param, const Tiler &tiler,
                                           std::stringstream &ss) const {
  ss << api_param.cal_count.ToStr(tiler) << ", true);" << std::endl;
  return af::SUCCESS;
}

static ApiCallRegister<RegReduceApiCall> register_reduce_api_call("RegReduceApiCall");

}  // namespace codegen
