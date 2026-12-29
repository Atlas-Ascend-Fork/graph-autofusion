/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "codegen_kernel_loop.h"
#include <algorithm>
#include <functional>
#include "codegen_kernel.h"
#include "codegen_kernel_utils.h"
#include "codegen_api_param/codegen_api_param.h"
#include "codegen/expression_convert_struct.h"
#include "ascir_ops.h"
#include "common_utils.h"
#include "ascir_utils.h"
#include "optimize/platform/platform_factory.h"
#include "api_call/utils/api_call_factory.h"
#include "graph/ascendc_ir/utils/asc_tensor_utils.h"
#include "indirect_load/indirect_load_graph_query.h"
#include "indirect_load/indirect_load_simt_group.h"
#include "indirect_load/indirect_load_template_attrs.h"
#include "common/platform_context.h"
#include "ascir_node_param/ascir_param_builder.h"

using namespace std;
using namespace af::ops;
using namespace codegen;
using namespace af::ascir_op;
using namespace ascgen_utils;
using ReduceCondition = ascir_param::ReduceCacheCondition;

namespace {
constexpr size_t kDoubleAxisSize = 2U;
constexpr size_t kDoubleTileAxisSize = 2;
const std::string kEnCacheOriginBroadcastAxis = "enable_cache_origin_brc_axis";
const std::string kEnCacheFusedBroadcastAxis = "enable_cache_fused_brc_axis";
const std::string kEnCacheA = "dis_enable_cache_a";
const std::string kEnCacheR = "dis_enable_cache_r";

struct ConstructState {
  std::map<ascir::TensorId, ApiCall *> tensor_calls;
  std::map<ascir::BufId, ApiTensor *> buf_last_use;
  std::map<ascir::QueId, ApiTensor *> que_last_use;
  std::map<ascir::QueId, std::map<ascir::ReuseId, ApiTensor *>> que_last_share;
};

ApiCall *FindIndirectLoadOpCall(Loop *loop, bool require_direct_gm) {
  if (loop == nullptr) {
    return nullptr;
  }
  for (const auto &body : loop->bodys) {
    if (body.type == LoopType::CALL) {
      if (body.call == nullptr || !af::ops::IsOps<af::ascir_op::IndirectLoad>(body.call->node)) {
        continue;
      }
      const auto behavior =
          ascgen_utils::indirect_load::GetTemplateBehavior(std::dynamic_pointer_cast<af::AscNode>(body.call->node));
      if (!require_direct_gm || (behavior.uses_direct_gm_pipeline && behavior.skips_ub_lifecycle)) {
        return body.call;
      }
    } else if (ApiCall *call = FindIndirectLoadOpCall(body.loop, require_direct_gm); call != nullptr) {
      return call;
    }
  }
  return nullptr;
}

// IsInner 轴的 actual_size/loop_size 发射点有两处：循环体顶部按张量向量化视图统一发射
// （下方 EmitInnerLoopSizeAndActualSize），以及含 IndirectLoad 的 TileInner 子循环在循环头之前
// 发射。后者落在父循环体作用域内，父循环已为同一轴发射过时不再重复定义（否则设备侧
// redefinition）。
void EmitInnerLoopSizeAndActualSize(Loop &loop, const Tiler &tiler, ascir::AxisId axis_id, std::stringstream &ss) {
  const std::string loop_size_code = tiler.GenInnerLoopSizeAndActualSize(axis_id, loop.axis_id);
  if (!loop_size_code.empty()) {
    loop.emitted_inner_axes.insert(axis_id);
  }
  ss << loop_size_code;
}

bool IsLoopSizeEmittedByParent(const Loop &loop, ascir::AxisId axis_id) {
  return loop.parent != nullptr && loop.parent->emitted_inner_axes.count(axis_id) != 0UL;
}

// [SIMT 融合组·hoist 点 primary 优先] FindIndirectLoadOpCall 返回循环树 DFS 序中第一个
// 行为合格的 IndirectLoad 调用，不校验其是否融合组 primary。设计假设“成员按拓扑序位于
// primary 之后”在多 gather 水平融合场景下不成立（成员可在 DFS 序中先于 primary）：
// 成员 Generate 仅输出注释，且 evaluator_owns_output 判其为 true 触发提前 return，
// primary 的 fused 调用与输出链全部丢失（空内核）。此处在 hoist 点按已找到调用所属
// 融合组定位其 primary 并优先提升，替换需同时满足：
// 1) 可提升谓词 uses_direct_gm_pipeline && skips_ub_lifecycle——post-Reduce/边界化使
//    primary 的 kSimtOp 行为整体复位（GetTemplateBehavior 清零，见 indirect_load/indirect_load_template_attrs.h），
//    该形态按契约留在循环体逐 tile 发射，不得提升；
// 2) 组归属一致——候选 primary 的成员名表（SetSimtFusedPrimary 写入、primary 为首
//    成员）须包含已找到调用的节点名；多组/混合图（裸 SIMT gather）中不属于该组的
//    primary 不替换，保持通用查找结果。
static ApiCall *FindSimtHoistableFusedPrimaryOf(Loop *loop, const std::string &member_node_name) {
  if (loop == nullptr) {
    return nullptr;
  }
  for (const auto &body : loop->bodys) {
    if (body.type == LoopType::CALL) {
      if (body.call != nullptr) {
        const auto node_ptr = std::dynamic_pointer_cast<af::AscNode>(body.call->node);
        if (node_ptr != nullptr && af::ops::IsOps<af::ascir_op::IndirectLoad>(node_ptr) &&
            ascgen_utils::indirect_load::IsSimtFusedPrimary(node_ptr)) {
          const auto behavior = ascgen_utils::indirect_load::GetTemplateBehavior(node_ptr);
          const auto member_names = ascgen_utils::indirect_load::GetSimtFusedMemberNames(node_ptr);
          if (behavior.uses_direct_gm_pipeline && behavior.skips_ub_lifecycle &&
              std::find(member_names.begin(), member_names.end(), member_node_name) != member_names.end()) {
            return body.call;
          }
        }
      }
    } else if (ApiCall *call = FindSimtHoistableFusedPrimaryOf(body.loop, member_node_name); call != nullptr) {
      return call;
    }
  }
  return nullptr;
}

// [SIMT 融合组·成员 ApiCall 查找] 按节点名在循环树中递归查找（成员与 primary 同属
// 一个 schedule group，但在循环树中的位置可能嵌套于子循环）。
ApiCall *FindApiCallByNodeName(Loop *loop, const std::string &name) {
  if (loop == nullptr) {
    return nullptr;
  }
  for (const auto &body : loop->bodys) {
    if (body.type == LoopType::CALL) {
      if (body.call != nullptr && body.call->node_name == name) {
        return body.call;
      }
    } else if (ApiCall *call = FindApiCallByNodeName(body.loop, name); call != nullptr) {
      return call;
    }
  }
  return nullptr;
}

bool HasRedirectedIndirectLoadOutput(const ApiCall *call) {
  if (call == nullptr || !IsOps<IndirectLoad>(call->node) || call->outputs.size() != 1UL ||
      call->node->outputs().size() != 1UL) {
    return false;
  }
  return call->outputs[0].id != call->node->outputs()[0]->attr.mem.tensor_id;
}

Status ResolveSkippedOutputCall(const ascir::NodeView &node, const std::map<ascir::TensorId, ApiCall *> &tensor_calls,
                                ApiCall *call, ApiCall *&output_call) {
  output_call = call;
  if (IsOps<Store>(node) || node->outputs().size() != 1UL) {
    return af::SUCCESS;
  }
  ApiCall *common_input_call = nullptr;
  for (const auto input : node->inputs()) {
    if (input == nullptr) {
      return af::SUCCESS;
    }
    const auto input_call = tensor_calls.find(input->attr.mem.tensor_id);
    GE_CHK_BOOL_RET_STATUS(input_call != tensor_calls.end(), af::FAILED,
                           "Codegen node[%s] no API call found for skipped input tensor id[%ld]", node->GetNamePtr(),
                           input->attr.mem.tensor_id);
    if (common_input_call == nullptr) {
      common_input_call = input_call->second;
    } else if (common_input_call != input_call->second) {
      return af::SUCCESS;
    }
  }
  if (common_input_call == nullptr) {
    return af::SUCCESS;
  }
  if (common_input_call->node != nullptr && IsOps<IndirectLoad>(common_input_call->node)) {
    const auto result_tensor =
        ascgen_utils::indirect_load::FindSkippedChainResultTensor(std::dynamic_pointer_cast<af::AscNode>(node));
    if (result_tensor != af::kIdNone && !call->outputs.empty()) {
      call->outputs[0].id = result_tensor;
    }
  } else if (common_input_call->outputs.size() == 1UL) {
    output_call = common_input_call;
  }
  return af::SUCCESS;
}

Status AddSkippedApiEmitProcessCall(const ascir::NodeView &node, Loop *current_loop,
                                    const std::vector<ascir::AxisId> &current_axis,
                                    std::map<ascir::TensorId, ApiCall *> &tensor_calls) {
  auto call = CreateApiCallObject(node);
  GE_ASSERT_NOTNULL(call, "Create api call object failed, ascir type:%s", node->GetTypePtr());
  current_loop->AddCall(call);
  GE_CHK_STATUS_RET(call->Init(node), "ApiCall Init failed, ascir type:%s", node->GetTypePtr());
  call->skip_api_emit = true;
  call->exec_condition = node->attr.sched.exec_condition;
  call->axis = current_loop->axis_id;
  call->depth = current_axis.size();
  ApiCall *output_call = nullptr;
  GE_ASSERT_SUCCESS(ResolveSkippedOutputCall(node, tensor_calls, call, output_call));
  for (auto out : node->outputs()) {
    tensor_calls.insert({out->attr.mem.tensor_id, output_call});
  }
  return af::SUCCESS;
}
std::string GetQueueSliceByteSize(const TPipe &tpipe, const Tensor &tensor) {
  auto size = af::GetSizeByDataType(tensor.dtype);
  std::string byte_size = tensor.size.name + " * " + std::to_string(size);
  if (tpipe.cv_fusion_type == ascir::CubeTemplateType::kUBFuse) {
    byte_size = "KernelUtils::BlkAlign<uint8_t>(" + byte_size + ")";
  }
  return byte_size;
}

Status MoveToNodeLoop(const ascir::NodeView &node, std::vector<ascir::AxisId> &current_axis, Loop *&current_loop) {
  if (node->attr.api.unit == af::ComputeUnit::kUnitNone) {
    return af::SUCCESS;
  }
  const auto &node_axis = node->attr.sched.axis;
  const auto &node_loop_axis = node->attr.sched.loop_axis;
  int32_t loop_distance = 0;
  GE_CHK_STATUS_RET(LoopAxisDistance(current_axis, node_axis, node_loop_axis, loop_distance),
                    "Codegen get loop axis distance failed");
  while (loop_distance != 0) {
    if (loop_distance > 0) {
      const auto axis = node_axis[current_axis.size()];
      current_axis.push_back(axis);
      current_loop->AddLoop(new Loop(axis));
      current_loop = current_loop->bodys.back().loop;
    } else {
      current_axis.pop_back();
      current_loop = current_loop->parent;
    }
    GE_CHK_STATUS_RET(LoopAxisDistance(current_axis, node_axis, node_loop_axis, loop_distance),
                      "Codegen get loop axis distance failed");
  }
  return af::SUCCESS;
}

bool IsShareInputs(const af::AscNodePtr &node) {
  std::set<int64_t> queue_ids;
  for (uint32_t i = 0; i < node->inputs.Size(); ++i) {
    queue_ids.emplace(node->inputs[i].attr.que.id);
  }
  return queue_ids.size() == 1UL;
}

Status RequireContiguousInputBufs(const af::AscNodePtr &node, ApiCall &api_call, TPipe &tpipe) {
  GE_CHK_BOOL_RET_SPECIAL_STATUS((!ascir::utils::AreAllInputDistinct(node)), af::SUCCESS,
                                 "%s cannot require contiguous inputs, contain multi-ref input", node->GetNamePtr());
  if (ascir::utils::AreAllInputsFromPosition(node, af::Position::kPositionVecIn)) {
    GE_CHK_BOOL_RET_SPECIAL_STATUS((!IsShareInputs(node)), af::SUCCESS,
                                   "%s(%s) cannot require contiguous inputs, not sharing single input TQue",
                                   node->GetNamePtr(), api_call.api_name_.c_str());
    for (size_t i = 0; i < api_call.inputs.size(); ++i) {
      auto &in_tensor = api_call.inputs[i];
      in_tensor->share_order = static_cast<int32_t>(i);
    }
    api_call.is_input_tbuf_contiguous = true;
    return af::SUCCESS;
  }

  GE_CHK_BOOL_RET_SPECIAL_STATUS((!ascir::utils::AreAllInputsFromPosition(node, af::Position::kPositionVecCalc)),
                                 af::SUCCESS,
                                 "%s(%s) cannot require contiguous inputs, inputs come from multiple positions",
                                 node->GetNamePtr(), api_call.api_name_.c_str());
  std::vector<ascir::BufId> input_buf_ids;
  for (const auto &input : api_call.inputs) {
    const auto input_tensor = tpipe.GetTensor(input->id);
    GE_ASSERT_NOTNULL(input_tensor);
    GE_CHK_BOOL_RET_SPECIAL_STATUS(input_tensor->alloc_type != af::AllocType::kAllocTypeBuffer, af::SUCCESS,
                                   "%s(%s) cannot require contiguous TBufs, input contains non-TBuf",
                                   node->GetNamePtr(), api_call.api_name_.c_str());
    const auto &buf = tpipe.GetBuf(input_tensor->buf_id);
    const auto ref_count = buf.merge_scopes.size() + buf.not_merge_tensors.size() + buf.tmp_buf_size_list.size();
    GE_CHK_BOOL_RET_SPECIAL_STATUS(
        (ref_count > 1UL), af::SUCCESS,
        "%s(%s) cannot require contiguous TBufs, input buf is reused with other tensors, buf_id = %ld",
        node->GetNamePtr(), api_call.api_name_.c_str(), input_tensor->buf_id);
    input_buf_ids.emplace_back(input_tensor->buf_id);
  }
  GE_CHK_BOOL_RET_SPECIAL_STATUS((!tpipe.contiguous_buf_ids.empty()), af::SUCCESS,
                                 "%s(%s) cannot require contiguous tbufs, already required by other ApiCall",
                                 node->GetNamePtr(), api_call.api_name_.c_str());
  tpipe.contiguous_buf_ids = std::move(input_buf_ids);
  api_call.is_input_tbuf_contiguous = true;
  GELOGD("%s(%s) can require contiguous input TBuf, buf list = %s", node->GetNamePtr(), api_call.api_name_.c_str(),
         af::ToString(tpipe.contiguous_buf_ids).c_str());
  return af::SUCCESS;
}

Status ConnectApiCallInputs(const ascir::NodeView &node, const std::map<ascir::TensorId, ApiCall *> &tensor_calls,
                            ApiCall &call, TPipe &tpipe) {
  const bool contiguous_bufs_preferred = call.AreContiguousBufsPreferred();
  for (const auto input : node->inputs()) {
    if (input == nullptr) {
      call.inputs.emplace_back(nullptr);
      continue;
    }
    const auto input_call = tensor_calls.find(input->attr.mem.tensor_id);
    GE_CHK_BOOL_RET_STATUS(input_call != tensor_calls.end(), af::FAILED,
                           "Codegen node[%s] no API call found for input tensor id[%ld]", node->GetNamePtr(),
                           input->attr.mem.tensor_id);
    const auto input_index = af::ascir::AscTensorUtils::Index(*input);
    ApiTensor *input_tensor = &input_call->second->outputs[input_index];
    input_tensor->reads.push_back(&call);
    call.inputs.emplace_back(input_tensor);
    GELOGD("node[%s] input tensor id[%ld] from call type[%s] outputs[%d], read by call type[%s]", node->GetNamePtr(),
           input->attr.mem.tensor_id, input_call->second->type.c_str(), input_index, call.type.c_str());
  }
  if (contiguous_bufs_preferred) {
    GE_ASSERT_SUCCESS(RequireContiguousInputBufs(node, call, tpipe));
  }
  return af::SUCCESS;
}

// Sibling loop instances may use the same axis id, but their queue allocations
// execute independently. Only a common loop nest can keep an allocation alive.
bool IsSameLoopNest(const Loop *left, const Loop *right) {
  for (auto loop = left; loop != nullptr; loop = loop->parent) {
    if (loop == right) {
      return true;
    }
  }
  for (auto loop = right; loop != nullptr; loop = loop->parent) {
    if (loop == left) {
      return true;
    }
  }
  return left == right;
}

Status UpdateQueueOutputReuse(const af::AscTensor *output, size_t output_index, ApiCall &call, TPipe &tpipe,
                              ConstructState &state) {
  const auto &attr = output->attr;
  GELOGI("Que[%ld] update last use call type[%s] output[%zu]", attr.que.id, call.type.c_str(), output_index);
  GE_CHK_BOOL_RET_STATUS(attr.que.id != af::kIdNone && attr.mem.reuse_id != af::kIdNone, af::FAILED,
                         "ConstructFromNodes tensor[%ld] que id[%ld] or reuse id[%ld] invalid",
                         call.outputs[output_index].id, attr.que.id, attr.mem.reuse_id);
  auto &last_share = state.que_last_share[attr.que.id];
  const auto share_tensor = last_share.find(attr.mem.reuse_id);
  if (share_tensor != last_share.end()) {
    Tensor *tensor = tpipe.GetTensor(attr.mem.tensor_id);
    Tensor *previous_tensor = tpipe.GetTensor(share_tensor->second->id);
    GE_ASSERT_NOTNULL(tensor, "Queue output tensor[%ld] is missing.", attr.mem.tensor_id);
    GE_ASSERT_NOTNULL(previous_tensor, "Queue shared tensor[%ld] is missing.", share_tensor->second->id);
    tensor->share_pre_size = previous_tensor->size.name;
    share_tensor->second->share_next = &call.outputs[output_index];
    call.outputs[output_index].share_prev = share_tensor->second;
    GELOGI("Que[%ld] reuse id[%ld] tensor id[%ld] share with id[%ld]", attr.que.id, attr.mem.reuse_id,
           call.outputs[output_index].id, share_tensor->second->id);
  }
  last_share[attr.mem.reuse_id] = &call.outputs[output_index];
  const auto reused_tensor = state.que_last_use.find(attr.que.id);
  if (reused_tensor != state.que_last_use.end() &&
      reused_tensor->second->reuse_id != call.outputs[output_index].reuse_id &&
      IsSameLoopNest(reused_tensor->second->write->owner_loop, call.owner_loop)) {
    reused_tensor->second->reuse_next = &call.outputs[output_index];
    call.outputs[output_index].reuse_from = reused_tensor->second;
    GELOGI("Que[%ld] reuse id[%ld] tensor id[%ld] reuse from tensor id[%ld] reuse id[%ld]", attr.que.id,
           attr.mem.reuse_id, call.outputs[output_index].id, reused_tensor->second->id,
           reused_tensor->second->reuse_id);
  } else if (reused_tensor != state.que_last_use.end() &&
             reused_tensor->second->reuse_id == call.outputs[output_index].reuse_id) {
    GELOGI("Que[%ld] reuse id[%ld] tensor id[%ld] share with last same que tensor", attr.que.id, attr.mem.reuse_id,
           call.outputs[output_index].id, reused_tensor->second->id);
  }
  state.que_last_use[attr.que.id] = &call.outputs[output_index];
  return af::SUCCESS;
}

void UpdateBufferOutputReuse(const af::AscTensor *output, size_t output_index, ApiCall &call, ConstructState &state) {
  const auto buffer_id = output->attr.buf.id;
  GELOGI("Buf[%ld] update last use call type[%s] output[%zu]", buffer_id, call.type.c_str(), output_index);
  const auto reused_tensor = state.buf_last_use.find(buffer_id);
  if (reused_tensor != state.buf_last_use.end()) {
    reused_tensor->second->reuse_next = &call.outputs[output_index];
    call.outputs[output_index].reuse_from = reused_tensor->second;
    GELOGI("Buf[%ld] tensor id[%ld] reuse from tensor id[%ld]", buffer_id, call.outputs[output_index].id,
           reused_tensor->second->id);
  }
  state.buf_last_use[buffer_id] = &call.outputs[output_index];
}

Status RegisterApiCallOutputs(const ascir::NodeView &node, ApiCall &call, TPipe &tpipe, ConstructState &state) {
  for (const auto output : node->outputs()) {
    state.tensor_calls.insert({output->attr.mem.tensor_id, &call});
    const size_t output_index = af::ascir::AscTensorUtils::Index(*output);
    if (IsOps<IndirectLoad>(node) && HasRedirectedIndirectLoadOutput(&call)) {
      Tensor *output_tensor = tpipe.GetTensor(call.outputs[output_index].id);
      GE_ASSERT_NOTNULL(output_tensor, "Codegen output tensor[%ld] is missing.", call.outputs[output_index].id);
      call.outputs[output_index].reuse_id = output_tensor->reuse_id;
      state.tensor_calls.insert({output_tensor->id, &call});
      continue;
    }
    if (output->attr.mem.alloc_type == af::AllocType::kAllocTypeQueue) {
      GE_ASSERT_SUCCESS(UpdateQueueOutputReuse(output, output_index, call, tpipe, state));
    } else if (output->attr.mem.alloc_type == af::AllocType::kAllocTypeBuffer) {
      UpdateBufferOutputReuse(output, output_index, call, state);
    }
  }
  return af::SUCCESS;
}
}  // namespace

Loop::Loop(const ascir::AxisId axis) : axis_id(axis), parent(nullptr) {}

void Loop::AddLoop(Loop *loop) {
  LoopBody tmp;
  tmp.type = LoopType::LOOP;
  tmp.loop = loop;
  tmp.loop->is_graph_has_reduce_node = this->is_graph_has_reduce_node;
  tmp.loop->is_ar = this->is_ar;
  this->bodys.emplace_back(tmp);
  loop->parent = this;
}

void Loop::AddCall(ApiCall *call) {
  call->owner_loop = this;
  LoopBody tmp;
  tmp.type = LoopType::CALL;
  tmp.call = call;
  this->bodys.emplace_back(tmp);
}

static bool IsReduceOp(const ascir::NodeView &node) {
  return IsOps<Max>(node) || IsOps<Min>(node) || IsOps<Sum>(node) || IsOps<Mean>(node) || IsOps<Prod>(node) ||
         IsOps<All>(node) || IsOps<Any>(node);
}

static void TraverseGraphForReduceNodes(ascir::NodeViewVisitorConst nodes, bool &is_graph_has_reduce_node,
                                        bool &is_ar) {
  for (auto node : nodes) {
    if (IsReduceOp(node)) {
      is_graph_has_reduce_node = true;
      af::AscNodeOutputs node_outputs = node->outputs;
      if (!node_outputs().empty() && !node_outputs[0].attr.vectorized_strides.empty()) {
        is_ar = node_outputs[0].attr.vectorized_strides.back() == 0;
        return;
      }
    }
  }
  is_graph_has_reduce_node = false;
  return;
}

static bool IsRemovePadLinkBroadcast(const ascir::NodeView &node) {
  return IsOps<RemovePad>(node) && node->GetInDataNodesSize() == 1UL && IsOps<Broadcast>(node->GetInDataNodes().at(0));
}

static bool IsLoadNodeSplitB(const ascir::NodeView &node, const Tiler &tiler,
                             std::vector<ReduceCondition> &enable_cache_with_condition, bool is_ar,
                             bool is_link_to_brc) {
  auto out = node->outputs[0];
  bool split_b = false;
  enable_cache_with_condition.clear();
  int32_t matching_counts = 0;
  int32_t matching_success_counts = 0;
  int32_t matching_success_current = 0;
  for (auto axis : out.attr.vectorized_axis) {
    if (axis == af::kIdNone || tiler.GetAxis(axis).type != ascir::Axis::Type::kAxisTypeTileInner) {
      continue;
    }
    auto axis_iter = std::find(out.attr.axis.begin(), out.attr.axis.end(), axis);
    if (axis_iter != out.attr.axis.end()) {
      matching_counts++;
      bool res = (out.attr.strides.at(axis_iter - out.attr.axis.begin()) == 0);
      if (res) {
        matching_success_current = matching_counts;
        matching_success_counts++;
      }
      split_b = split_b || res;
    }
  }

  if (matching_success_counts > 1) {
    enable_cache_with_condition.push_back(ReduceCondition::kR);
  } else if (matching_success_counts == 1) {
    const bool enableCacheA = (matching_success_current == 1 && is_ar) || (matching_success_current != 1 && !is_ar);

    enable_cache_with_condition.push_back(enableCacheA ? ReduceCondition::kA : ReduceCondition::kR);
    if (enableCacheA) {
      enable_cache_with_condition.push_back(ReduceCondition::kControl);
    }
  }

  if (is_link_to_brc) {
    return split_b;
  } else {
    const auto platform = optimize::PlatformFactory::GetInstance().GetPlatform();
    GE_ASSERT_NOTNULL(platform);
    return split_b && IsLinkToBrdcst(node, platform->BroadcastTypes());
  }
}

// 多输入节点的缓存刷新条件按 “||” 语义取并集：任一输入到达自身刷新点就必须重新执行，复用仅在
// 所有输入都保持不变的窗口内有效。按条件类型去重并保留首次出现的顺序，供设备代码和 ATT 共用。
// 示例：Add 的两个输入链分别缓存于 A 轴和 R 轴，输入0的条件为
// "dis_enable_cache_a || control_dis_enable_cache_a"、输入1的条件为 "dis_enable_cache_r"，
// 合并结果为 "dis_enable_cache_a || control_dis_enable_cache_a || dis_enable_cache_r"；
// 若两个输入的条件相同（如均为 "dis_enable_cache_r"），去重后合并结果仍为 "dis_enable_cache_r"。
static void MergeCacheACacheRCondition(const std::vector<ReduceCondition> &input,
                                       std::vector<ReduceCondition> &merged) {
  for (const auto term : input) {
    if (std::find(merged.begin(), merged.end(), term) == merged.end()) {
      merged.push_back(term);
    }
  }
}

static std::string ReduceCacheConditionString(const std::vector<ReduceCondition> &conditions) {
  std::string result;
  for (const auto term : conditions) {
    if (!result.empty()) {
      result += " || ";
    }
    result += term == ReduceCondition::kA   ? kEnCacheA
              : term == ReduceCondition::kR ? kEnCacheR
                                            : "control_dis_enable_cache_a";
  }
  return result;
}

static bool IsNodeSplitB(const ascir::NodeView &node, const Tiler &tiler,
                         std::vector<ReduceCondition> &enable_cache_with_condition, bool is_ar,
                         bool is_link_to_brc = false) {
  if (IsOps<Data>(node) || node->GetInDataNodesSize() == 0U) {
    return false;
  }

  if (node->attr.api.compute_type == af::ComputeType::kComputeLoad) {
    return IsLoadNodeSplitB(node, tiler, enable_cache_with_condition, is_ar, is_link_to_brc);
  }

  const auto platform = optimize::PlatformFactory::GetInstance().GetPlatform();
  GE_ASSERT_NOTNULL(platform);
  bool node_link_to_brc = IsLinkToBrdcst(std::dynamic_pointer_cast<af::AscNode>(node), platform->BroadcastTypes());
  bool remove_pad_link_brc = IsRemovePadLinkBroadcast(std::dynamic_pointer_cast<af::AscNode>(node));
  if (!node_link_to_brc && !remove_pad_link_brc) {
    return false;
  }
  // 各输入链的缓存刷新条件相互独立，必须取并集：任一输入数据变化都会使本节点的缓存失效。
  std::vector<ReduceCondition> all_inputs_merged_cache_condition;
  for (const auto &in_node : node->GetInDataNodes()) {
    GE_ASSERT_NOTNULL(in_node, "Input of node %s[%s] is null", node->GetTypePtr(), node->GetNamePtr());
    GE_ASSERT_NOTNULL(std::dynamic_pointer_cast<af::AscNode>(in_node));
    const auto &prev_node = std::dynamic_pointer_cast<af::AscNode>(in_node);
    std::vector<ReduceCondition> cur_input_cache_condition;
    if (!IsOps<Scalar>(prev_node) && !IsNodeSplitB(prev_node, tiler, cur_input_cache_condition, is_ar, true)) {
      return false;
    }
    MergeCacheACacheRCondition(cur_input_cache_condition, all_inputs_merged_cache_condition);
  }
  enable_cache_with_condition = all_inputs_merged_cache_condition;
  return !all_inputs_merged_cache_condition.empty();
}

static bool IsValidCacheCondition(const af::ExecuteCondition &exec_condition) {
  return exec_condition == af::ExecuteCondition::kCacheBlockSplitFusedBroadcastAxis ||
         exec_condition == af::ExecuteCondition::kCacheBlockSplitOriginBroadcastAxis;
}

static int64_t GetLifecycleEdge(ascir::NodeViewVisitorConst nodes, const TPipe &tpipe) {
  int64_t lifecycle_edge = 0;
  if (tpipe.cv_fusion_type == ascir::CubeTemplateType::kUBFuse) {
    for (const auto &node : nodes) {
      if (IsOps<Load>(node) && (node->outputs[0].attr.mem.tensor_id == tpipe.cube_output_tensor_id)) {
        for (const auto &out_node : node->GetOutDataNodesPtr()) {
          lifecycle_edge = std::max(lifecycle_edge, out_node->GetOpDescBarePtr()->GetId());
        }
      }
    }
  }
  return lifecycle_edge;
}

static void InitApiCallContext(const ascir::NodeView &node, const TPipe &tpipe, ApiCall *call, int64_t lifecycle_edge) {
  if (tpipe.cv_fusion_type != ascir::CubeTemplateType::kUBFuse) {
    return;
  }
  int64_t node_topo_id = node->GetOpDescBarePtr()->GetId();
  if (IsOps<Load>(node) && (node->outputs[0].attr.mem.tensor_id == tpipe.cube_output_tensor_id)) {
    call->api_call_context.scene = ApiScene::kCVFuseUBLoad;
  }
  if (node_topo_id <= lifecycle_edge) {
    call->api_call_context.stage = ComputeStage::kCVFuseStage1;
  } else {
    call->api_call_context.stage = ComputeStage::kCVFuseStage2;
  }
  return;
}

Status Loop::ConstructFromNodes(ascir::NodeViewVisitorConst nodes, const Tiler &tiler, TPipe &tpipe) {
  auto current_loop = this;
  std::vector<ascir::AxisId> current_axis;
  ConstructState state;
  TraverseGraphForReduceNodes(nodes, current_loop->is_graph_has_reduce_node, current_loop->is_ar);
  const int64_t lifecycle_edge = GetLifecycleEdge(nodes, tpipe);
  for (const auto &node : nodes) {
    if (ascgen_utils::indirect_load::GetTemplateBehavior(std::dynamic_pointer_cast<af::AscNode>(node)).skips_api_emit) {
      GE_CHK_STATUS_RET(AddSkippedApiEmitProcessCall(node, current_loop, current_axis, state.tensor_calls));
      continue;
    }

    GELOGD("node:%s, ComputeUnit:%u", node->GetNamePtr(), static_cast<uint32_t>(node->attr.api.unit));
    GE_ASSERT_SUCCESS(MoveToNodeLoop(node, current_axis, current_loop));

    auto call = CreateApiCallObject(node);
    GE_ASSERT_NOTNULL(call, "Create api call object failed, ascir type:%s", node->GetTypePtr());
    current_loop->AddCall(call);
    GE_CHK_STATUS_RET(call->Init(node), "ApiCall Init failed, ascir type:%s", node->GetTypePtr());
    call->exec_condition = node->attr.sched.exec_condition;
    // Reduce 图必须通过整条 Broadcast 输入链的 split-B 检查，非 Reduce 图使用 AutoSchedule 缓存标记。
    bool is_fixed_indirect_load_parameter = false;
    if (this->is_graph_has_reduce_node && node->attr.api.compute_type == af::ComputeType::kComputeLoad &&
        node->attr.sched.exec_condition == af::ExecuteCondition::kCacheBlockSplitFusedBroadcastAxis &&
        !node->outputs().empty()) {
      const auto &load_output = node->outputs()[0]->attr;
      is_fixed_indirect_load_parameter =
          std::any_of(load_output.strides.begin(), load_output.strides.end(), [](const auto &stride) {
            return af::SymbolicUtils::StaticCheckEq(stride, af::sym::kSymbolZero) == af::TriBool::kTrue;
          });
    }
    call->enable_cache = this->is_graph_has_reduce_node
                             ? (is_fixed_indirect_load_parameter ||
                                IsNodeSplitB(node, tiler, call->enable_cache_with_condition, current_loop->is_ar))
                             : IsValidCacheCondition(call->exec_condition);
    GELOGD(
        "Node[%s][%s] cache eligibility: has_reduce[%d], enable_cache[%d], fixed_indirect_load_param[%d], "
        "exec_condition[%u], reduce_cache_condition[%s]",
        node->GetNamePtr(), node->GetTypePtr(), static_cast<int32_t>(this->is_graph_has_reduce_node),
        static_cast<int32_t>(call->enable_cache), static_cast<int32_t>(is_fixed_indirect_load_parameter),
        static_cast<uint32_t>(call->exec_condition),
        ReduceCacheConditionString(call->enable_cache_with_condition).c_str());
    call->axis = current_loop->axis_id;
    call->depth = current_axis.size();
    InitApiCallContext(node, tpipe, call, lifecycle_edge);
    GE_ASSERT_SUCCESS(ConnectApiCallInputs(node, state.tensor_calls, *call, tpipe));
    if (IsOps<Output>(node)) {
      continue;
    }
    GE_ASSERT_SUCCESS(RegisterApiCallOutputs(node, *call, tpipe, state));
  }
  return af::SUCCESS;
}

void Loop::Destruct() {
  for (auto body : this->bodys) {
    if (body.type == LoopType::LOOP) {
      body.loop->Destruct();
      delete body.loop;
    } else if (body.type == LoopType::CALL) {
      delete body.call;
    }
  }
}

void Loop::CollectTensorCrossLoop(std::map<ascir::AxisId, std::map<Loop *, std::vector<ApiCall *>>> &api_calls) {
  if (this->bodys.size() <= 1) {
    return;
  }
  for (auto body : this->bodys) {
    if (body.type == LoopType::LOOP) {
      for (auto inner_body : body.loop->bodys) {
        if (inner_body.type != LoopType::CALL) {
          inner_body.loop->CollectTensorCrossLoop(api_calls);
          continue;
        }
        ascir::AxisId target_axis;
        bool flag = inner_body.call->IsReadOutersideWrite(target_axis);
        if (flag) {
          api_calls[target_axis][body.loop].emplace_back(inner_body.call);
        }
      }
    }
  }
  return;
}

bool Loop::IsFindInUsedCalls(const ApiCall *call) const {
  if (parent == nullptr) {
    return false;
  }
  if (parent->used_calls.count(call) > 0) {
    return true;
  }
  return parent->IsFindInUsedCalls(call);
}

bool Loop::IsBodyContainLoop() const {
  size_t loop_count = 0;
  for (auto &body : bodys) {
    if (body.type == LoopType::LOOP) {
      loop_count++;
    }
  }
  return loop_count != 0;
}

static bool IsReduceDoubleTile(const Tiler &tiler, const TPipe &tpipe, bool has_reduce_node) {
  (void)tiler;
  for (const auto &tensor : tpipe.tensors) {
    size_t tile_inner_size = 0;
    for (auto axis_id : tensor.second.vectorized_axis) {
      auto &axis = tpipe.tiler.GetAxis(axis_id);
      if (axis.type == ascir::Axis::Type::kAxisTypeTileInner) {
        tile_inner_size += 1;
      }
    }
    if (tile_inner_size < kDoubleAxisSize) {
      continue;
    }
    return has_reduce_node;
  }
  return false;
}

static bool IsLoadSourceInvariantOnLoopAxis(const af::AscNodePtr &node, const Tiler &tiler,
                                            ascir::AxisId loop_axis_id) {
  if (node == nullptr) {
    return false;
  }
  // Load 的 GM 地址由 Tensor 轴和 stride 共同决定。当前循环轴如果能传递到某个
  // Tensor 轴，且该轴 stride 非零，则循环迭代会改变 GM offset，不能复用上一轮缓存。
  for (const auto &output : node->outputs()) {
    const auto &attr = output->attr;
    if (attr.axis.size() != attr.strides.size()) {
      return false;
    }
    for (size_t i = 0U; i < attr.axis.size(); ++i) {
      if (attr.axis[i] == af::kIdNone || !tiler.IsFrom(loop_axis_id, attr.axis[i])) {
        continue;
      }
      if (!ascgen_utils::ExpressEq(attr.strides[i], af::ops::Zero)) {
        return false;
      }
    }
  }
  return true;
}

static bool IsCacheInputInvariantOnLoopAxis(const af::AscNodePtr &node, const Tiler &tiler,
                                            ascir::AxisId loop_axis_id) {
  if (node == nullptr) {
    return false;
  }
  if (node->attr.api.compute_type == af::ComputeType::kComputeLoad) {
    return IsLoadSourceInvariantOnLoopAxis(node, tiler, loop_axis_id);
  }
  // Broadcast 前可能存在多个计算节点；只要任一路输入地址会变化，整个缓存链就不能复用。
  for (const auto &input_node : node->GetInDataNodes()) {
    const auto input_asc_node = std::dynamic_pointer_cast<af::AscNode>(input_node);
    if (!IsCacheInputInvariantOnLoopAxis(input_asc_node, tiler, loop_axis_id)) {
      return false;
    }
  }
  return true;
}

static bool IsReusedInLoop(const ApiTensor *tensor, const Loop *loop) {
  return tensor != nullptr && tensor->write != nullptr && tensor->write->owner_loop == loop;
}

static bool HasReusedLoadQueue(const ApiCall &call, const TPipe &tpipe) {
  if (call.type != Load::Type || !call.enable_cache || !IsValidCacheCondition(call.exec_condition)) {
    return false;
  }
  for (const auto &output : call.outputs) {
    const auto *tensor = tpipe.GetTensor(output.id);
    if (tensor == nullptr || tensor->alloc_type != af::AllocType::kAllocTypeQueue ||
        tensor->position != af::Position::kPositionVecIn) {
      continue;
    }
    const auto *shared = &output;
    while (shared->share_prev != nullptr) {
      shared = shared->share_prev;
    }
    // Reuse of any tensor in this share group can overwrite the cached Load.
    for (; shared != nullptr; shared = shared->share_next) {
      if (IsReusedInLoop(shared->reuse_from, call.owner_loop) || IsReusedInLoop(shared->reuse_next, call.owner_loop)) {
        return true;
      }
    }
  }
  return false;
}

static bool HasReusedQueueLoadInCacheChain(const ApiCall &call, const TPipe &tpipe) {
  std::vector<const ApiCall *> pending{&call};
  std::set<const ApiCall *> visited;
  while (!pending.empty()) {
    const auto *current = pending.back();
    pending.pop_back();
    if (!visited.insert(current).second || call.owner_loop != current->owner_loop) {
      continue;
    }
    if (HasReusedLoadQueue(*current, tpipe)) {
      return true;
    }
    for (const auto *input : current->inputs) {
      if (input != nullptr && input->write != nullptr) {
        pending.push_back(input->write);
      }
    }
  }
  return false;
}

static std::string GetCacheGuardCondition(const ApiCall &call, bool is_enable_cache, bool is_double_tile,
                                          bool has_reduce_node, bool is_cache_input_invariant) {
  // 输出会被下游原地改写时，跨迭代缓存的旧值已失效，不生成缓存守卫。
  if (!is_enable_cache || call.HasOutputMutatedInPlace()) {
    return "";
  }
  // 双 Tile Reduce 使用专用的 A/R 缓存条件。
  if (is_double_tile) {
    return ReduceCacheConditionString(call.enable_cache_with_condition);
  }
  // 普通 Reduce 的缓存刷新周期不能覆盖会改变 GM 地址的循环轴；无法证明地址不变时，
  // 返回空条件，调用方会在每个 Tile 正常执行 Load/Broadcast。
  if (has_reduce_node && !is_cache_input_invariant) {
    return "";
  }
  // 外层有效轴均为广播轴，缓存值在当前分块循环内保持不变，只需在第一次迭代生成。
  if (call.exec_condition == af::ExecuteCondition::kCacheBlockSplitOriginBroadcastAxis) {
    return kEnCacheOriginBroadcastAxis;
  }
  // 广播轴与非广播轴融合，缓存值只在一个广播复用周期内不变，需要在每个周期起点重新生成。
  if (call.exec_condition == af::ExecuteCondition::kCacheBlockSplitFusedBroadcastAxis) {
    return kEnCacheFusedBroadcastAxis;
  }
  return "";
}

static std::string GetLoopCacheGuard(const ApiCall &call, const TPipe &tpipe, ascir::AxisId axis_id, size_t axis_count,
                                     bool has_reduce_node) {
  const auto &tiler = tpipe.tiler;
  const bool is_enable_cache = tiler.GetAxis(axis_id).is_split_b && call.enable_cache;
  const bool is_double_tile_graph = IsReduceDoubleTile(tiler, tpipe, has_reduce_node);
  const bool is_double_tile = is_double_tile_graph && axis_count > kDoubleTileAxisSize;
  const bool is_input_invariant = !has_reduce_node || IsCacheInputInvariantOnLoopAxis(call.node, tiler, axis_id);
  auto guard = GetCacheGuardCondition(call, is_enable_cache, is_double_tile, has_reduce_node, is_input_invariant);
  if (!guard.empty() && has_reduce_node && !is_double_tile_graph &&
      tpipe.cv_fusion_type == ascir::CubeTemplateType::kDefault && HasReusedQueueLoadInCacheChain(call, tpipe)) {
    guard.clear();
  }
  if (is_enable_cache && has_reduce_node && !is_double_tile && !is_input_invariant) {
    GELOGD("Node[%s][%s] cache guard skipped because GM offset depends on loop axis[%ld]", call.node_name.c_str(),
           call.type.c_str(), axis_id);
  }
  // 实际清空在 GetCacheGuardCondition，这里仅记录跳过原因。
  if (is_enable_cache && call.HasOutputMutatedInPlace()) {
    GELOGD("Node[%s][%s] cache guard skipped because output is modified in place by a reader.", call.node_name.c_str(),
           call.type.c_str());
  }
  return guard;
}

// CommonQueueSplit锚点判定: 圈复杂度超标项, 原样保留不拆分; 唯一调用方
// GetCommonQueueSplitCandidates 在 codegen_kernel_utils.cpp, 故为外部链接(声明见codegen_kernel_utils.h)
const ApiCall *GetCommonQueueSplitAnchor(const ApiCall &load, const TPipe &tpipe) {
  if (load.type != Load::Type || load.unit != af::ComputeUnit::kUnitMTE2 || load.inputs.size() != 1U ||
      load.outputs.size() != 1U || load.inputs[0]->id != tpipe.cube_output_tensor_id || !IsUnconditionalCall(load)) {
    return nullptr;
  }
  const auto &output = load.outputs[0];
  const auto *tensor = tpipe.GetTensor(output.id);
  const auto *previous = output.reuse_from;
  if (tensor == nullptr || tensor->dtype != ge::DT_FLOAT || tensor->alloc_type != af::AllocType::kAllocTypeQueue ||
      tensor->position != af::Position::kPositionVecIn || tensor->is_ub_scalar || tensor->que_buf_num_value != 2U ||
      previous == nullptr || previous->write == nullptr || previous->write->type != Load::Type ||
      previous->write->unit != af::ComputeUnit::kUnitMTE2 || previous->write->axis != load.axis ||
      previous->reads.size() != 1U || !IsUnconditionalCall(*previous->write) || output.share_prev != nullptr ||
      output.share_next != nullptr || previous->share_prev != nullptr || previous->share_next != nullptr) {
    return nullptr;
  }
  const auto *small = tpipe.GetTensor(previous->id);
  const auto *queue = tpipe.GetQue(tensor->que_id);
  const auto *anchor = previous->reads.front();
  if (small == nullptr || queue == nullptr || queue->share_group.size() != 2U || queue->is_bind ||
      queue->skip_init_for_simt_direct_gm || small->dtype != ge::DT_FLOAT ||
      small->alloc_type != af::AllocType::kAllocTypeQueue || small->position != af::Position::kPositionVecIn ||
      small->que_id != tensor->que_id || small->que_buf_num_value != 2U || small->is_ub_scalar ||
      !IsSingleQueueTensor(*queue, *small) || !IsSingleQueueTensor(*queue, *tensor) ||
      anchor->type != Broadcast::Type || anchor->unit != af::ComputeUnit::kUnitVector ||
      !IsUnconditionalCall(*anchor) || anchor->axis != load.axis ||
      std::any_of(output.reads.begin(), output.reads.end(),
                  [&load](const ApiCall *reader) { return reader->depth != load.depth; })) {
    return nullptr;
  }
  return anchor;
}

void TPipe::PrepareCommonQueueSplitPlan(const Loop &loop, const af::AscGraph &graph) {
  common_queue_split_plan.reset();
  if (cv_fusion_type != ascir::CubeTemplateType::kCommon || is_conv2d || !using_att_calc_qbt_size_ ||
      using_global_tpipe_ || cube_output_tensor_id == af::kIdNone) {
    return;
  }
  std::vector<const ApiCall *> candidates;
  CollectCommonQueueSplitCandidates(loop, *this, candidates);
  if (candidates.size() != 1U) {
    return;
  }
  const auto *platform = optimize::PlatformFactory::GetInstance().GetPlatform();
  ge::PlatformInfo info;
  if (platform == nullptr || !ge::PlatformContext::GetInstance().TryGetInitializedPlatformInfo(info) ||
      info.ub_size <= 0) {
    return;
  }
  const auto vecin_count = std::count_if(ques.begin(), ques.end(), [](const auto &entry) {
    return entry.second.position == af::Position::kPositionVecIn;
  });
  if (static_cast<size_t>(vecin_count) >= platform->GetPlatformConfig().max_que_num) {
    return;
  }
  const auto &load = *candidates.front();
  const auto *tensor = GetTensor(load.outputs[0].id);
  auto plan = std::make_shared<CommonQueueSplitPlan>();
  plan->queue_id = tensor->que_id;
  plan->mm_tensor_id = tensor->id;
  plan->small_tensor_id = load.outputs[0].reuse_from->id;
  int64_t override_size = 0;
  if (ge::PlatformContext::GetInstance().TryGetUbSizeOverride(override_size) && override_size > 0) {
    info.ub_size = std::min(info.ub_size, override_size);
  }
  plan->ub_limit = static_cast<uint64_t>(info.ub_size);
  if (BuildCommonQueueUbGuard(*this, graph, *plan)) {
    common_queue_split_plan = std::move(plan);
  }
}

static ApiCall *FindLoopBodyCall(const Loop &loop, const std::string &name, size_t &body_index) {
  for (size_t i = 0UL; i < loop.bodys.size(); ++i) {
    const auto &body = loop.bodys[i];
    auto *call = body.type == LoopType::CALL ? body.call : FindApiCallByNodeName(body.loop, name);
    if (call != nullptr && call->node_name == name) {
      body_index = i;
      return call;
    }
  }
  return nullptr;
}

// [SIMT 融合组·早位成员判定] call（bodys[body_index]）为 SIMT fused 组成员（代发标记）时，
// 本循环体内其后是否存在同组 primary。命中即该成员为"早位成员"：其输出被二者之间的消费算子
// 引用，而成员自身 Generate 只输出注释、skips_ub_lifecycle 又跳过通用 AllocOutputs，声明此前
// 完全依赖 primary 发射点的补发（晚于消费者，use-before-declaration）。
// 只扫本层 bodys，不向上/向下跨层。前提"全组同循环体"的依据：fused 调用用 primary 的
// tile 变量写全组 UB 目标，成员若在不同循环体则目标作用域里没有该 tile 变量；且
// NormalizeMemberAxes 经 TryApplyAxisReplace 把成员与 primary 的 sched.axis 一并归一到
// 组共享轴（直测见 test_indirect_load_schedule_case_generator.cpp
// NormalizeMemberAxesReplacesAliasAxis），SelectLoopAxis 对相同 sched.axis 给出相同
// loop_axis。"成员在子 loop、primary 在外层"的布局不可达；FindLoopBodyCall 的递归下降
// 是防御性的，与本判定口径一致。
bool Loop::HasLaterSimtFusedPrimary(size_t body_index) const {
  if (body_index >= bodys.size() || bodys[body_index].type != LoopType::CALL || bodys[body_index].call == nullptr) {
    return false;
  }
  const auto &call = *bodys[body_index].call;
  const auto node = std::dynamic_pointer_cast<af::AscNode>(call.node);
  if (node == nullptr || !af::ops::IsOps<af::ascir_op::IndirectLoad>(node) ||
      !ascgen_utils::indirect_load::IsSimtFusedMemberEmitted(node)) {
    return false;
  }
  for (size_t index = body_index + 1UL; index < bodys.size(); ++index) {
    const auto &body = bodys[index];
    if (body.type != LoopType::CALL || body.call == nullptr || body.call->skip_api_emit) {
      continue;
    }
    const auto pnode = std::dynamic_pointer_cast<af::AscNode>(body.call->node);
    if (pnode == nullptr || !af::ops::IsOps<af::ascir_op::IndirectLoad>(pnode) ||
        !ascgen_utils::indirect_load::IsSimtFusedPrimary(pnode)) {
      continue;
    }
    // 仅 L3 UB 归并：L2 寄存器归并的成员 value 不落 UB，其消费者也不独立发射（链折叠进
    // evaluator），不需要早位声明；PrepareSimtFusedOutputs 在 L2 也直接早退。与控制边、
    // load-priority 跳过两处同口径，把本 PR 的影响面收窄到 L3。
    if (ascgen_utils::indirect_load::GetSimtFusedMergeInfo(pnode).register_merge) {
      continue;
    }
    const auto member_names = ascgen_utils::indirect_load::GetSimtFusedMemberNames(pnode);
    if (std::find(member_names.begin(), member_names.end(), call.node_name) != member_names.end()) {
      return true;
    }
  }
  return false;
}

Status Loop::AllocSimtFusedMember(ApiCall &member, const ApiCall &primary, bool emitted_before, const TPipe &tpipe,
                                  std::stringstream &ss) const {
  if (IsFindInUsedCalls(&member)) {
    // An ancestor already declared the output; suppress its body lifecycle emission.
    member.skip_api_emit = true;
    return af::SUCCESS;
  }
  if (emitted_before) {
    if (member.simt_outputs_declared_at_member) {
      // 成员已在其自身循环体位置声明（早于中间消费者），此处不再补发，防 redefinition
      GELOGI("SIMT fused group: member[%s] outputs already declared at its own position before primary[%s].",
             member.node_name.c_str(), primary.node_name.c_str());
      return af::SUCCESS;
    }
    GELOGW(
        "SIMT fused group: member[%s] is emitted before primary[%s] (unexpected topological order); its "
        "execution is suppressed by the fused primary, only a duplicate declaration is at risk.",
        member.node_name.c_str(), primary.node_name.c_str());
    const auto behavior =
        ascgen_utils::indirect_load::GetTemplateBehavior(std::dynamic_pointer_cast<af::AscNode>(member.node));
    if (behavior.skips_ub_lifecycle) {
      GE_CHK_STATUS_RET(member.AllocOutputs(tpipe, ss), "Codegen alloc SIMT fused member[%s] outputs failed.",
                        member.node_name.c_str());
      GELOGI("SIMT fused group: member[%s] outputs declared before primary[%s] in loop body.", member.node_name.c_str(),
             primary.node_name.c_str());
    }
    return af::SUCCESS;
  }
  // Declare later members at the primary to avoid use-before-declaration and duplicate allocation.
  GE_CHK_STATUS_RET(member.AllocOutputs(tpipe, ss), "Codegen alloc SIMT fused member[%s] outputs failed.",
                    member.node_name.c_str());
  member.skip_api_emit = true;
  GELOGI("SIMT fused group: member[%s] declared at primary[%s] emission point (order after).", member.node_name.c_str(),
         primary.node_name.c_str());
  return af::SUCCESS;
}

Status Loop::PrepareSimtFusedOutputs(const TPipe &tpipe, const TPipe *mm_queue_pipe, size_t body_index,
                                     std::stringstream &ss) {
  auto &primary = *bodys[body_index].call;
  const auto node = std::dynamic_pointer_cast<af::AscNode>(primary.node);
  if (node == nullptr || !af::ops::IsOps<af::ascir_op::IndirectLoad>(node) ||
      !ascgen_utils::indirect_load::IsSimtFusedPrimary(node) ||
      ascgen_utils::indirect_load::GetSimtFusedMergeInfo(node).register_merge) {
    return af::SUCCESS;
  }
  const auto &primary_tpipe =
      mm_queue_pipe != nullptr && tpipe.common_queue_split_plan->UsesMmQueue(primary) ? *mm_queue_pipe : tpipe;
  if (ascgen_utils::indirect_load::GetTemplateBehavior(node).skips_ub_lifecycle && !IsFindInUsedCalls(&primary)) {
    GE_CHK_STATUS_RET(primary.AllocOutputs(primary_tpipe, ss), "Codegen alloc SIMT fused primary[%s] outputs failed.",
                      primary.node_name.c_str());
  }
  std::set<const ApiCall *> unique_members;
  for (const auto &name : ascgen_utils::indirect_load::GetSimtFusedMemberNames(node)) {
    if (name == primary.node_name) {
      continue;
    }
    size_t member_index = 0UL;
    auto *member = FindLoopBodyCall(*this, name, member_index);
    if (member == nullptr) {
      // Members outside this subtree retain the ancestor cross-loop declaration mechanism.
      GELOGW(
          "SIMT fused group: member[%s] of primary[%s] is not found in the current loop subtree; its "
          "outputs are left to the ancestor cross-loop mechanism.",
          name.c_str(), primary.node_name.c_str());
      continue;
    }
    GE_ASSERT_TRUE(unique_members.emplace(member).second,
                   "SIMT fused group of primary[%s]: member[%s] resolves to a duplicate call.",
                   primary.node_name.c_str(), name.c_str());
    // Each member selects its own queue rather than inheriting the primary's queue.
    const auto &member_tpipe =
        mm_queue_pipe != nullptr && tpipe.common_queue_split_plan->UsesMmQueue(*member) ? *mm_queue_pipe : tpipe;
    GE_CHK_STATUS_RET(AllocSimtFusedMember(*member, primary, member_index < body_index, member_tpipe, ss),
                      "Codegen alloc SIMT fused member failed");
  }
  return af::SUCCESS;
}

Status Loop::GenerateCachedCall(ApiCall &call, const TPipe &tpipe, const TPipe &call_tpipe,
                                std::vector<ascir::AxisId> &current_axis, std::stringstream &ss,
                                CacheContext &cache_context) const {
  std::string generated_call;
  std::string cache_guard;
  using Mode = ascir_param::CacheExecutionMode;
  Mode cache_mode = Mode::kNoGuard;
  if (axis_id != af::kIdNone && compute_stage == ComputeStage::kDefault) {
    const bool is_double_tile =
        IsReduceDoubleTile(tpipe.tiler, tpipe, is_graph_has_reduce_node) && current_axis.size() > kDoubleTileAxisSize;
    cache_guard = GetLoopCacheGuard(call, call_tpipe, axis_id, current_axis.size(), is_graph_has_reduce_node);
    if (!cache_guard.empty()) {
      cache_mode = is_double_tile ? Mode::kReduceDoubleTile
                                  : (call.exec_condition == af::ExecuteCondition::kCacheBlockSplitOriginBroadcastAxis
                                         ? Mode::kOriginBroadcast
                                         : Mode::kFusedBroadcast);
      ss << "if (" << cache_guard << ") {" << std::endl;
    }
  }
  GE_CHK_STATUS_RET(call.Generate(call_tpipe, current_axis, generated_call), "Codegen generate call failed");
  // Publish the actual guard only after successful generation, including kNoGuard.
  GE_CHK_STATUS_RET(ascir_param::CollectCacheExecution(cache_context, call.node, current_axis, axis_id, cache_mode,
                                                       call.enable_cache_with_condition),
                    "Record cache execution failed");
  ss << generated_call;
  if (!cache_guard.empty()) {
    ss << "}" << std::endl;
  }
  return af::SUCCESS;
}

Status Loop::GenerateHoistedPreambles(const TPipe &tpipe, std::vector<ascir::AxisId> &current_axis,
                                      const ComputeStage stage, std::stringstream &ss) const {
  if (this->axis_id != af::kIdNone) {
    current_axis.push_back(this->axis_id);
  }
  for (const auto &body : this->bodys) {
    if (body.type == LoopType::LOOP) {
      GE_CHK_STATUS_RET(body.loop->GenerateHoistedPreambles(tpipe, current_axis, stage, ss),
                        "Generate hoisted call preambles of nested loop failed");
      continue;
    }
    // 与 GenerateBody / GenerateCallBody 的发射条件同口径：本 stage 不发射的调用不出前导段。
    const ApiCall *call = body.call;
    if (call == nullptr || call->unit == af::ComputeUnit::kUnitNone || call->skip_api_emit ||
        call->api_call_context.scene == ApiScene::kCVFuseUBLoad || call->api_call_context.stage != stage) {
      continue;
    }
    std::string preamble;
    GE_CHK_STATUS_RET(call->GenerateHoistedPreamble(tpipe, current_axis, preamble),
                      "Generate hoisted call preamble failed, node: %s", call->node_name.c_str());
    ss << preamble;
  }
  if (this->axis_id != af::kIdNone) {
    current_axis.pop_back();
  }
  return af::SUCCESS;
}

Status Loop::GenerateCallBody(const TPipe &tpipe, const TPipe *mm_queue_pipe, size_t body_index,
                              std::vector<ascir::AxisId> &current_axis, std::stringstream &ss,
                              CacheContext &cache_context) {
  auto &call = *bodys[body_index].call;
  if (call.unit == af::ComputeUnit::kUnitNone || call.skip_api_emit) {
    return af::SUCCESS;
  }
  const auto &call_tpipe =
      mm_queue_pipe != nullptr && tpipe.common_queue_split_plan->UsesMmQueue(call) ? *mm_queue_pipe : tpipe;
  const auto behavior =
      ascgen_utils::indirect_load::GetTemplateBehavior(std::dynamic_pointer_cast<af::AscNode>(call.node));
  // SIMT input and output lifecycles remain independent, including post-reduce outputs.
  if (!behavior.skips_input_lifecycle) {
    GE_CHK_BOOL_RET_STATUS(call.WaitInputs(call_tpipe, ss), af::FAILED, "Func WaitInputs return false");
  }
  if (!IsFindInUsedCalls(&call) && !behavior.skips_ub_lifecycle) {
    GE_CHK_STATUS_RET(call.AllocOutputs(call_tpipe, ss), "Codegen alloc outputs failed");
  }
  // [SIMT 融合组·早位成员自身位置声明] 位置在 primary 之前的成员：成员自身 Generate 只输出注释、
  // skips_ub_lifecycle 跳过上方通用 AllocOutputs，其输出（含 *_actual_size）此前只在 primary 发射点
  // 补发，晚于二者之间的消费算子。此处（成员拓扑序位置，早于一切消费者）先行声明，fused 调用仍
  // 在 primary 位置发射不变；primary 发射点的 AllocSimtFusedMember 据标志跳过，防 redefinition。
  if (!IsFindInUsedCalls(&call) && behavior.skips_ub_lifecycle && HasLaterSimtFusedPrimary(body_index)) {
    GE_CHK_STATUS_RET(call.AllocOutputs(call_tpipe, ss), "Codegen alloc SIMT fused earlier member[%s] outputs failed.",
                      call.node_name.c_str());
    call.simt_outputs_declared_at_member = true;
    GELOGI("SIMT fused group: earlier member[%s] outputs declared at its own position.", call.node_name.c_str());
  }
  GE_CHK_STATUS_RET(PrepareSimtFusedOutputs(tpipe, mm_queue_pipe, body_index, ss), "Prepare SIMT fused outputs failed");
  GE_CHK_STATUS_RET(GenerateCachedCall(call, tpipe, call_tpipe, current_axis, ss, cache_context),
                    "Generate cached call failed");
  if (!behavior.skips_ub_lifecycle) {
    if (!IsFindInUsedCalls(&call)) {
      GE_CHK_BOOL_RET_STATUS(call.SyncOutputs(call_tpipe, ss), af::FAILED, "Func SyncOutputs return false");
    }
    if (!behavior.skips_input_lifecycle) {
      GE_CHK_BOOL_RET_STATUS(call.FreeInputs(call_tpipe, ss), af::FAILED, "Func FreeInputs return false");
    }
    GE_CHK_BOOL_RET_STATUS(call.FreeUnusedOutputs(call_tpipe, ss), af::FAILED, "Func FreeUnusedOutputs fails");
  }
  ss << std::endl;
  return af::SUCCESS;
}

Status Loop::GenerateNestedLoop(const Tiler &tiler, const TPipe &tpipe, Loop &loop,
                                const std::vector<ApiCall *> &cross_loop_calls,
                                std::vector<ascir::AxisId> &current_axis, std::stringstream &ss,
                                CacheContext &cache_context) {
  for (auto *call : cross_loop_calls) {
    GE_CHK_STATUS_RET(call->AllocOutputs(tpipe, ss), "Codegen alloc outputs failed");
    used_calls.insert(call);
  }
  loop.compute_stage = compute_stage;
  auto nested_cache_context = cache_context;
  GE_CHK_STATUS_RET(loop.GenerateLoop(tiler, tpipe, current_axis, ss, nested_cache_context),
                    "Generate loop for body failed");
  // A/R bindings leave scope; control retains the inner update to the outer mutable flag.
  cache_context.bindings[ReduceCondition::kControl] = nested_cache_context.bindings[ReduceCondition::kControl];
  for (auto *call : cross_loop_calls) {
    GE_CHK_BOOL_RET_STATUS(call->SyncOutputs(tpipe, ss), af::FAILED, "Func SyncOutputs return false");
  }
  used_calls.clear();
  return af::SUCCESS;
}

Status Loop::GenerateBody(const Tiler &tiler, const TPipe &tpipe, std::vector<ascir::AxisId> &current_axis,
                          std::stringstream &ss, CacheContext &cache_context) {
  std::map<ascir::AxisId, std::map<Loop *, std::vector<ApiCall *>>> api_calls_cross_loop;
  if (bodys.size() > 1) {
    CollectTensorCrossLoop(api_calls_cross_loop);
  }
  auto &cross_loop_map = api_calls_cross_loop[axis_id];
  static const std::vector<ApiCall *> kEmptyCrossLoopCalls;
  const auto mm_queue_pipe = MakeCommonMmQueuePipe(tpipe);
  for (size_t body_index = 0UL; body_index < bodys.size(); ++body_index) {
    const auto &body = bodys[body_index];
    if (body.type == LoopType::CALL && (body.call->api_call_context.scene == ApiScene::kCVFuseUBLoad ||
                                        body.call->api_call_context.stage != compute_stage)) {
      continue;
    }
    if (body.type == LoopType::LOOP) {
      auto it = cross_loop_map.find(body.loop);
      const auto &cross_loop_calls = it == cross_loop_map.end() ? kEmptyCrossLoopCalls : it->second;
      GE_CHK_STATUS_RET(GenerateNestedLoop(tiler, tpipe, *body.loop, cross_loop_calls, current_axis, ss, cache_context),
                        "Generate nested loop failed");
    } else {
      GE_CHK_STATUS_RET(GenerateCallBody(tpipe, mm_queue_pipe.get(), body_index, current_axis, ss, cache_context),
                        "Generate call body failed");
    }
  }
  return af::SUCCESS;
}

std::string Loop::GetReduceType() const {
  std::vector<std::string> reduce_map = {Max::Type, Sum::Type, Min::Type, Mean::Type, Prod::Type};
  for (auto body : this->bodys) {
    if (body.type == LoopType::CALL) {
      for (size_t i = 0; i < reduce_map.size(); ++i) {
        if (reduce_map[i] == body.call->type) {
          return reduce_map[i];
        }
      }
    }
  }
  GELOGI("No Reduce type found");
  return "";
}

bool Loop::IsHaveReduceType(const std::string &type) const {
  for (auto body : this->bodys) {
    if (body.type == LoopType::CALL && body.call->type == type) {
      return true;
    }
  }
  return false;
}

/* 获取reduce api的输出tensor */
const Tensor *Loop::GetReduceOutputTensor(const TPipe &tpipe, const std::string &reduce_type) const {
  for (auto it = this->bodys.rbegin(); it != this->bodys.rend(); ++it) {
    if (it->type == LoopType::CALL && it->call->type == reduce_type) {
      auto out_tensor_ptr = tpipe.GetTensor(it->call->outputs[0].id);
      return out_tensor_ptr;
    }
  }
  GELOGE(af::FAILED, "No valid reduce output tensor found.");
  return nullptr;
}

/* 获取reduce api的输入tensor */
const Tensor *Loop::GetReduceInputTensor(const TPipe &tpipe, const std::string &reduce_type) const {
  for (auto it = this->bodys.rbegin(); it != this->bodys.rend(); ++it) {
    if (it->type == LoopType::CALL && it->call->type == reduce_type) {
      auto in_tensor_ptr = tpipe.GetTensor(it->call->inputs[0]->id);
      return in_tensor_ptr;
    }
  }
  GELOGE(af::FAILED, "No valid reduce input tensor found.");
  return nullptr;
}

/* 获取指定类型reduce api对应的call */
static const ApiCall *GetReduceApiCall(const Loop &loop, const std::string &reduce_type) {
  for (auto it = loop.bodys.rbegin(); it != loop.bodys.rend(); ++it) {
    if (it->type == LoopType::CALL && it->call != nullptr && it->call->type == reduce_type) {
      return it->call;
    }
  }
  return nullptr;
}

/* 判断调用是否被登记到某个祖先循环的 used_calls 中（即跨循环提升）。
 * 与 Loop::IsFindInUsedCalls 等价，但后者是 Loop 私有方法；这里用公开的 parent/used_calls 实现，
 * 供自由函数复用。 */
static bool IsInAncestorUsedCalls(const Loop &loop, const ApiCall *call) {
  for (const Loop *ancestor = loop.parent; ancestor != nullptr; ancestor = ancestor->parent) {
    if (ancestor->used_calls.count(call) > 0) {
      return true;
    }
  }
  return false;
}

/* 解析double-tile Mean收尾归一化应作用的tensor：必须是循环结束后仍存活、且最终被Store读取的
 * 跨循环张量。
 * - reduce调用本身跨循环（已登记到祖先used_calls）时，其输出在循环外可见，直接缩放它；
 * - 否则reduce输出只在本循环内被消费，顺着它的读边找把结果搬到循环外的透明拷贝
 *   （ShortenVecoutLifetime插入的Ub2ub），缩放该拷贝的输出张量。
 * 用Ub2ub类型+单输出+跨循环判定，避免把Cast/Broadcast等计算类消费者误当载体，也避免多输出
 * 时误用outputs[0]。
 * 返回为空表示无法确定归一化对象，由调用方拒绝发射，避免引用循环内局部变量或缩放错对象。
 * copied_out 标记是否走“循环内拷贝带出”路径：此时最后一次拷贝与循环后Muls之间需要barrier。 */
static std::vector<const Tensor *> ResolveMeanScaleTensors(const TPipe &tpipe, const Loop &loop,
                                                           const ApiCall &reduce_call, bool &copied_out) {
  copied_out = false;
  std::vector<const Tensor *> targets;
  if (reduce_call.outputs.empty()) {
    return targets;
  }
  const ApiTensor &reduce_out = reduce_call.outputs[0];
  if (IsInAncestorUsedCalls(loop, &reduce_call)) {
    const Tensor *reduce_tensor = tpipe.GetTensor(reduce_out.id);
    if (reduce_tensor != nullptr) {
      targets.emplace_back(reduce_tensor);
    }
    return targets;
  }
  std::set<ascir::TensorId> seen;
  for (const ApiCall *reader : reduce_out.reads) {
    // 只认本循环内、把 reduce 结果原样转存出循环的 Ub2ub（单入单出）。
    if (reader == nullptr || reader->node == nullptr || reader->owner_loop != &loop ||
        !af::ops::IsOps<af::ascir_op::Ub2ub>(reader->node)) {
      continue;
    }
    if (reader->outputs.size() != 1UL || reader->outputs[0].id == reduce_out.id) {
      continue;
    }
    ascir::AxisId reader_axis = af::kIdNone;
    if (!reader->IsReadOutersideWrite(reader_axis)) {
      continue;
    }
    if (!seen.insert(reader->outputs[0].id).second) {
      continue;
    }
    const Tensor *carried = tpipe.GetTensor(reader->outputs[0].id);
    if (carried != nullptr) {
      targets.emplace_back(carried);
    }
  }
  copied_out = !targets.empty();
  return targets;
}

static void CreateInnerLoopSizeAndActualSize(const TPipe &tpipe, const Tiler &tiler, const Axis &axis,
                                             std::stringstream &ss) {
  if (axis.from.size() == 1) {
    ss << tiler.GenInnerLoopSizeAndActualSize(axis.split_pair_other_id, axis.id);
    return;
  }

  ascir::AxisId inner_id = -1;
  ascir::AxisId outer_id = -1;
  for (size_t i = 0; i < axis.from.size(); i++) {
    auto current_axis = tiler.GetAxis(axis.from[i]);
    if (current_axis.IsOuter() &&
        tiler.GetAxis(current_axis.split_pair_other_id).type == Axis::Type::kAxisTypeBlockInner) {
      outer_id = current_axis.id;
      inner_id = current_axis.split_pair_other_id;
      break;
    }
  }
  ss << tiler.GenInnerLoopSizeAndActualSize(inner_id, outer_id);
  std::set<ascir::AxisId> vectorized_axis;
  for (const auto &tensor : tpipe.tensors) {
    for (auto axis_id : tensor.second.vectorized_axis) {
      int32_t count = 0;
      for (auto &from : axis.from) {
        if (tiler.HasSameOriginAxis(axis_id, from)) {
          count++;
        }
      }
      if (vectorized_axis.find(axis_id) == vectorized_axis.end() &&
          (count != 0 && !tiler.HasSameOriginAxis(axis_id, inner_id))) {
        ss << tpipe.tiler.GenInnerLoopSizeAndActualSize(axis_id, axis.id);
        vectorized_axis.insert(axis_id);
      }
    }
  }
}

Status Loop::GenerateLoop(const Tiler &tiler, const TPipe &tpipe, std::vector<ascir::AxisId> &current_axis,
                          std::stringstream &ss, CacheContext &cache_context) {
  if (this->axis_id == af::kIdNone) {
    GE_CHK_STATUS_RET(this->GenerateBody(tiler, tpipe, current_axis, ss, cache_context),
                      "Codegen generate body failed when axis id is none");
    return af::SUCCESS;
  }

  const auto &axis = tiler.GetAxis(this->axis_id);
  current_axis.push_back(this->axis_id);
  emitted_inner_axes.clear();
  if (axis.type == Axis::Type::kAxisTypeBlockOuter) {
    CreateInnerLoopSizeAndActualSize(tpipe, tiler, axis, ss);
    GE_CHK_STATUS_RET(this->GenerateBody(tiler, tpipe, current_axis, ss, cache_context),
                      "Codegen generate body failed when axis type is block outer");
  } else {
    if (axis.type == Axis::Type::kAxisTypeTileInner && FindIndirectLoadOpCall(this, false) != nullptr &&
        !IsLoopSizeEmittedByParent(*this, axis.id)) {
      ss << tiler.GenInnerLoopSizeAndActualSize(axis.id, axis.split_pair_other_id);
    }
    if (axis.type != Axis::Type::kAxisTypeBlockInner && this->is_graph_has_reduce_node) {
      cache_context.bindings[ReduceCondition::kControl].loop_extent = axis.size;
      ss << "control_dis_enable_cache_a = true;" << std::endl;
      ss << "if ( " << axis.loop_size.Str() << " == 1) {" << std::endl;
      ss << "control_dis_enable_cache_a = false;" << std::endl;
      ss << "}" << std::endl;
    }
    if (axis.type == Axis::Type::kAxisTypeBlockInner) {
      auto peer = tiler.GetAxis(axis.split_pair_other_id);
      ss << "int32_t block_dim_offset = " << peer.Str() << " * " << tiler.Size(axis.size) << ";" << std::endl;
      ApiCall *call = FindIndirectLoadOpCall(this, true);
      // [SIMT 融合组·hoist 点 primary 优先] 通用查找按 DFS 序取第一个行为合格的
      // IndirectLoad，不校验是否融合组 primary：非 primary 成员先于 primary 时其
      // Generate 仅输出注释，且 evaluator_owns_output 判“非 primary”为 true 触发提前
      // return，primary 的 fused 调用与输出链全部丢失（空内核）。改为按已找到调用
      // 所属融合组定位可提升 primary（可提升谓词 + 成员名表归属，见
      // FindSimtHoistableFusedPrimaryOf）：命中即替换——找到的本身是 primary 时为
      // 自匹配（名表含 primary 自身），行为不变；裸 SIMT gather / 复位态 primary
      // （post-Reduce/边界化，契约须逐 tile）不替换，保持通用查找结果。
      ApiCall *fused_primary_call = call != nullptr ? FindSimtHoistableFusedPrimaryOf(this, call->node_name) : nullptr;
      if (fused_primary_call != nullptr) {
        call = fused_primary_call;
      }
      // 融合发射的 UB 归并（register_merge=false 且无 post-Reduce）不做提升：成员 value 只驻留
      // 单 tile 的 UB 目标，调用须在 tile 循环体内发射——逐 tile actual_size/offset 中的 tile 变量
      // 才在作用域内，且与后置向量链的迭代空间一致。
      bool per_tile_fused_ub_merge = false;
      if (call != nullptr) {
        const auto fused_il = std::dynamic_pointer_cast<af::AscNode>(call->node);
        per_tile_fused_ub_merge = fused_il != nullptr && ascgen_utils::indirect_load::IsSimtFusedPrimary(fused_il) &&
                                  !ascgen_utils::indirect_load::GetSimtFusedMergeInfo(fused_il).register_merge &&
                                  ascgen_utils::indirect_load::GetPostReduceConsumer(fused_il) == nullptr;
      }
      if (call != nullptr && !per_tile_fused_ub_merge) {
        const auto behavior =
            ascgen_utils::indirect_load::GetTemplateBehavior(std::dynamic_pointer_cast<af::AscNode>(call->node));
        const auto indirect_load = std::dynamic_pointer_cast<af::AscNode>(call->node);
        const bool has_post_reduce = ascgen_utils::indirect_load::GetPostReduceConsumer(indirect_load) != nullptr;
        const bool primary_alloc_at_hoist = !behavior.skips_ub_lifecycle || has_post_reduce;
        if (primary_alloc_at_hoist && !IsFindInUsedCalls(call)) {
          GE_CHK_STATUS_RET(call->AllocOutputs(tpipe, ss), "Codegen alloc hoisted IndirectLoad outputs failed");
        }
        // [SIMT 融合组·全组成员声明先于 fused 引用] L3（UB 归并）fused 调用的
        // OutputTargets 逐成员引用 UB 局部目标（含 primary 自身的输出）。primary 的
        // 声明存在空窗：kSimtOp 无 post-Reduce 的提升形态（L3 不要求链上有 Reduce，
        // 见 PlanSimtFusedEmission 的降级判定）上方守卫不触发，声明完全依赖祖先
        // cross-loop 归类——正是成员侧已消除的调度位置依赖。故 primary 与成员统一
        // 收口到组路径：上方守卫或祖先 cross-loop 已声明时跳过，否则与成员同点补
        // 声明。本提升点以提前返回替换整个子树的循环体发射，成员（含 primary）
        // 不再有各自的循环体发射点；skip_api_emit 抑制该成员的独立发射（fused 调用
        // 统一承担全组发射，亦防止后续结构变化后循环体内重复 AllocOutputs）。
        // L2（寄存器归并）value 不落 UB、OutputTargets 走 GM 输出链，无需成员 UB
        // 声明，整块跳过。
        if (indirect_load != nullptr && ascgen_utils::indirect_load::IsSimtFusedPrimary(indirect_load)) {
          const auto member_names = ascgen_utils::indirect_load::GetSimtFusedMemberNames(indirect_load);
          const auto merge_info = ascgen_utils::indirect_load::GetSimtFusedMergeInfo(indirect_load);
          // 名表契约：SetSimtFusedPrimary 写入含 primary 在内的全组成员名（primary 为
          // 首成员）；空表即名表契约破坏（fused 发射侧同口径断言）。名表重复名会使
          // 同一 ApiCall 被多次 AllocOutputs（redefinition），与名表契约同点校验。
          GE_ASSERT_TRUE(!member_names.empty(), "SIMT fused group of primary[%s] has an empty member list.",
                         call->node_name.c_str());
          GE_ASSERT_TRUE(std::find(member_names.begin(), member_names.end(), call->node_name) != member_names.end(),
                         "SIMT fused group member list of primary[%s] does not contain the primary itself.",
                         call->node_name.c_str());
          if (!merge_info.register_merge) {
            std::set<const ApiCall *> unique_members;
            for (const auto &member_name : member_names) {
              ApiCall *member_call = FindApiCallByNodeName(this, member_name);
              if (member_call == nullptr) {
                // 不在本提升子树内的成员沿用前导段/祖先 cross-loop 机制——与循环体
                // 发射路径同口径（同一张图不应因提升与否改变可编译性，不作硬性约束）
                GELOGW(
                    "SIMT fused group: member[%s] of primary[%s] is not found in the hoisted loop subtree; its "
                    "outputs are left to the ancestor cross-loop mechanism.",
                    member_name.c_str(), call->node_name.c_str());
                continue;
              }
              GE_ASSERT_TRUE(unique_members.emplace(member_call).second,
                             "SIMT fused group of primary[%s]: member[%s] resolves to a duplicate call.",
                             call->node_name.c_str(), member_name.c_str());
              const bool is_primary = member_call == call;
              if ((is_primary && primary_alloc_at_hoist) || IsFindInUsedCalls(member_call)) {
                // primary 已由上方守卫声明，或该成员已由祖先循环的 cross-loop 路径声明
                member_call->skip_api_emit = true;
                continue;
              }
              GE_CHK_STATUS_RET(member_call->AllocOutputs(tpipe, ss), "Codegen alloc SIMT fused %s[%s] outputs failed.",
                                is_primary ? "primary" : "member", member_name.c_str());
              member_call->skip_api_emit = true;
              GELOGI("SIMT fused group: %s[%s] outputs declared at the hoist point (skip_api_emit set).",
                     is_primary ? "primary" : "member", member_name.c_str());
            }
          }
        }
        std::string call_code;
        GE_CHK_STATUS_RET(call->Generate(tpipe, current_axis, call_code), "Codegen generate hoisted call failed");
        const std::vector<ascir::AxisId> hoisted_axes(current_axis.begin(), current_axis.end() - 1);
        GE_CHK_STATUS_RET(ascir_param::CollectCacheExecution(cache_context, indirect_load, hoisted_axes, af::kIdNone,
                                                             ascir_param::CacheExecutionMode::kNoGuard, {}),
                          "Record hoisted IndirectLoad execution failed");
        ss << call_code << std::endl;
        call->skip_api_emit = true;
        // 提升点结束本子树的充分条件：evaluator 同时产出最终结果（单 gather 与 L2 寄存器
        // 归并）。UB 归并的 fused evaluator 只写组员 UB 局部目标，归并/输出链与 Store 仍由
        // 本循环体的普通向量代码发射，提前返回会丢掉整条链与输出；此时继续发射循环体，
        // 组员自身发射已由 skip_api_emit 抑制，不会重复。
        const auto hoisted_indirect_load = std::dynamic_pointer_cast<af::AscNode>(call->node);
        const bool evaluator_owns_output =
            hoisted_indirect_load == nullptr ||
            !ascgen_utils::indirect_load::IsSimtFusedPrimary(hoisted_indirect_load) ||
            ascgen_utils::indirect_load::GetSimtFusedMergeInfo(hoisted_indirect_load).register_merge;
        if (evaluator_owns_output) {
          current_axis.pop_back();
          return af::SUCCESS;
        }
      }
    }
    if (tpipe.cv_fusion_type == ascir::CubeTemplateType::kUBFuse &&
        (axis.type == Axis::Type::kAxisTypeTileOuter ||
         (tpipe.cv_output_broadcast && axis.type == Axis::Type::kAxisTypeOriginal) ||
         (tpipe.is_dynamic && !tpipe.is_conv2d && !tpipe.is_inductor))) {
      ss << axis.loop_size.AsArg() << " = 1;" << std::endl;
    }
    std::string reduce_dim_a = "reduce_dim_a";
    ss << "for (" << axis.AsArg() << " = 0; " << axis << " < " << axis.loop_size.Str() << "; " << axis << "++) " << "{"
       << std::endl;
    if (tpipe.cv_fusion_type != ascir::CubeTemplateType::kUBFuse) {
      ss << tiler.CalcFromAxis(axis.id);
    }
    if (this->compute_stage == ComputeStage::kDefault) {
      GenerateEnCacheCondition(tiler, tpipe, axis, current_axis, ss, cache_context);
    }
    if (tpipe.cv_fusion_type != ascir::CubeTemplateType::kUBFuse) {
      std::set<ascir::AxisId> vectorized_axis;
      for (const auto &tensor : tpipe.tensors) {
        for (auto axis_id : tensor.second.vectorized_axis) {
          if (vectorized_axis.find(axis_id) == vectorized_axis.end()) {
            EmitInnerLoopSizeAndActualSize(*this, tiler, axis_id, ss);
            vectorized_axis.insert(axis_id);
          }
        }
      }
    } else if (axis.type == Axis::Type::kAxisTypeTileOuter) {
      const auto &tile_inner = tiler.GetAxis(axis.split_pair_other_id);
      af::Expression actual_size = af::Symbol(tile_inner.actual_size.name.c_str());
      tpipe.tiler.actual_sizes.emplace_back(std::make_pair(tile_inner.size_expr, actual_size));
      if (tpipe.cv_output_broadcast) {
        ss << tile_inner.actual_size.AsArg() << " = " << tpipe.CvAxisActualSize(tile_inner.id) << ";\n";
      } else {
        ss << tile_inner.actual_size.AsArg() << " = stageSize;" << std::endl;
      }
      auto ub_tensor = tpipe.GetTensor(tpipe.cube_output_tensor_id);
      GE_CHK_BOOL_RET_STATUS(ub_tensor != nullptr, af::FAILED,
                             "Codegen CV Fusion MatmulOutput UB tensor id[%ld] "
                             "not found",
                             tpipe.cube_output_tensor_id);
      ss << ub_tensor->Str() << "_actual_size = "
         << (tpipe.cv_output_broadcast ? tpipe.CvColumns(*ub_tensor) : tile_inner.actual_size.Str()) << ";"
         << std::endl;
    }
    GE_CHK_STATUS_RET(this->GenerateBody(tiler, tpipe, current_axis, ss, cache_context),
                      "Codegen generate body failed for normal loop");
    ss << "}" << std::endl;
    // 循环收尾恢复：本循环体内被赋值为当前tile尾部裁剪值的IsInner轴actual_size（见:1326的
    // GenInnerLoopSizeAndActualSize）恢复整块，保证循环外读者读到全量语义而非末次迭代残值。
    // 仅非CV：CV内核不走共享轴定义段（GenAxisSizeNew），无头部定义可恢复、轴级变量仍为
    // 其分支内的就地声明
    if (tpipe.cv_fusion_type != ascir::CubeTemplateType::kUBFuse) {
      ss << tiler.GenRestoreInnerActualSize(this->axis_id);
    }
    const std::string reduce_type = GetReduceType();
    if (IsReduceDoubleTile(tiler, tpipe, this->is_graph_has_reduce_node) && reduce_type == "Mean") {
      auto reduce_src_tensor = GetReduceInputTensor(tpipe, reduce_type);
      auto reduce_dst_tensor = GetReduceOutputTensor(tpipe, reduce_type);
      GE_CHK_BOOL_RET_STATUS(reduce_src_tensor != nullptr && reduce_dst_tensor != nullptr, af::FAILED,
                             "Mean reduce input/output tensor not found.");
      const ApiCall *reduce_call = GetReduceApiCall(*this, reduce_type);
      GE_CHK_BOOL_RET_STATUS(reduce_call != nullptr, af::FAILED, "Mean reduce call not found.");
      // 收尾Muls必须作用于循环结束后仍存活、且最终被Store读取的张量：reduce输出可能因插入
      // Ub2ub等缩短生命周期的拷贝而只在本循环内被消费，此时应缩放拷贝带出的跨循环张量。
      bool copied_out = false;
      const std::vector<const Tensor *> scale_tensors = ResolveMeanScaleTensors(tpipe, *this, *reduce_call, copied_out);
      GE_CHK_BOOL_RET_STATUS(!scale_tensors.empty(), af::FAILED,
                             "double-tile Mean scale target is not live after the reduce loop.");
      std::string dtype_name;
      // 缩放对象是 scale_tensor，dtype 需与真正被 Muls 写入的张量一致。
      Tensor::DtypeName(scale_tensors.front()->dtype, dtype_name);
      std::set<ascir::AxisId> r_from_axis;
      for (size_t i = 0; i < reduce_dst_tensor->axis_strides.size(); i++) {
        if ((reduce_src_tensor->axis_strides[i] != 0 || reduce_src_tensor->axis_size[i] != 1) &&
            reduce_dst_tensor->axis_strides[i] == 0) {  // 如果目标张量的轴步长为0
          auto axis_id = reduce_dst_tensor->axis[i];    // 获取当前轴ID
          // 定义递归函数用于收集原始轴
          std::function<void(int32_t)> collect_original_axes = [&tiler, &r_from_axis,
                                                                &collect_original_axes](int32_t current_axis_id) {
            auto axis = tiler.GetAxis(current_axis_id);  // 获取当前轴对象
            if (axis.type == ascir::Axis::Type::kAxisTypeOriginal) {
              r_from_axis.insert(current_axis_id);  // 如果是原始轴则加入集合
            } else {
              // 否则递归处理所有来源轴
              for (auto from_axis_id : axis.from) {
                collect_original_axes(from_axis_id);
              }
            }
          };
          collect_original_axes(axis_id);  // 从当前轴开始递归收集
        }
      }
      ss << "dimr_recip = 1.0f / (";
      uint32_t count = 0;
      for (auto axis_id : r_from_axis) {
        if (count == 0) {
          ss << tiler.AxisSize(axis_id);
          count++;
        } else {
          ss << " * " << tiler.AxisSize(axis_id);
        }
      }
      ss << ");" << std::endl;
      // 拷贝带出路径：循环内最后一次拷贝与循环后Muls之间存在读依赖，补向量屏障。
      if (copied_out) {
        ss << "AscendC::PipeBarrier<PIPE_V>();" << std::endl;
      }
      for (const Tensor *scale_tensor : scale_tensors) {
        ss << "Muls(" << scale_tensor->Str() << ", " << scale_tensor->Str() << ", " << "dimr_recip, "
           << KernelUtils::SizeAlign() << "(" << reduce_dim_a << ", 32 / sizeof(" << dtype_name << ")));" << std::endl;
      }
    }
  }
  current_axis.pop_back();
  return af::SUCCESS;
}

static const Axis &GetTileOutAxisAnother(const Tiler &tiler, const Axis &axis) {
  int32_t count = 0;
  for (auto &[id, cur_axis] : tiler.axis_map) {
    (void)id;
    if (cur_axis.type == ascir::Axis::Type::kAxisTypeTileOuter) {
      count++;
    }

    if (count > 1) {
      return cur_axis;
    }
  }
  return axis;
}

static const Axis &GetTileOutAxis(const Tiler &tiler, const Axis &axis) {
  for (auto &[id, cur_axis] : tiler.axis_map) {
    (void)id;
    if (cur_axis.type == ascir::Axis::Type::kAxisTypeTileOuter) {
      return cur_axis;
    }
  }
  return axis;
}

void Loop::GenerateEnCacheCondition(const Tiler &tiler, const TPipe &tpipe, const Axis &axis,
                                    const std::vector<ascir::AxisId> &current_axis, std::stringstream &ss,
                                    CacheContext &cache_context) const {
  (void)tpipe;
  if (!axis.is_split_b) {
    return;
  }
  af::Expression block_in_size = Zero;
  af::Expression block_in_extent = One;
  for (auto &[id, cur_axis] : tiler.axis_map) {
    (void)id;
    if (cur_axis.type == ascir::Axis::Type::kAxisTypeBlockInner) {
      block_in_size = af::Symbol(cur_axis.axis_size.name.c_str());
      block_in_extent = cur_axis.size;
      break;
    }
  }
  Axis tile_out_axis = GetTileOutAxis(tiler, axis);
  // is_reduce_double_tile 用于 A/R 声明，必须与循环嵌套深度无关：外层循环需要为更深层的
  // double-tile 调用预先声明 dis_enable_cache_a/r。is_deep_double_tile 用于判定「本层直接
  // 调用」是否走 A/R，与调用点 GetLoopCacheGuard 的 current_axis.size() 判定保持一致。
  const bool is_reduce_double_tile = IsReduceDoubleTile(tiler, tpipe, this->is_graph_has_reduce_node);
  const bool is_deep_double_tile = current_axis.size() > kDoubleTileAxisSize;
  bool is_cache_valid = this->IsBodyContainLoop() || axis.type == ascir::Axis::Type::kAxisTypeTileOuter ||
                        axis.type == ascir::Axis::Type::kAxisTypeMerged;
  const bool use_reduce_cache = is_reduce_double_tile && is_cache_valid;
  if (use_reduce_cache) {
    Axis thile_out_axis_another = GetTileOutAxisAnother(tiler, axis);
    for (auto body : this->bodys) {
      if (body.type == LoopType::LOOP) {
        // 内层循环中的调用更深，仍按 double-tile 使用 A 声明，声明与嵌套深度无关。
        ascir_param::BindCacheCondition(cache_context, ReduceCondition::kA, axis, tile_out_axis, block_in_extent);
        ss << "bool " << kEnCacheA << " = (" << axis << " < 1) || ((" << tiler.block_dim << " * "
           << block_in_size.Str().get() << " + " << axis << ") % " << tile_out_axis.loop_size << " < 1);" << std::endl;
        break;
      }
      // 输出会被原地改写的调用已不生成缓存守卫，跳过其 A/R 缓存条件声明。
      if (body.call->unit == af::ComputeUnit::kUnitNone || !body.call->enable_cache ||
          body.call->HasOutputMutatedInPlace()) {
        continue;
      }
      // 本层直接调用只有在深层 double-tile 时才使用 R；浅层由下方 fused/origin 声明覆盖。
      if (is_deep_double_tile) {
        ascir_param::BindCacheCondition(cache_context, ReduceCondition::kR, axis, thile_out_axis_another, One);
        ss << "bool " << kEnCacheR << " = (" << axis << " < 1) || ((" << axis << ") % "
           << thile_out_axis_another.loop_size << " < 1);" << std::endl;
      }
      break;
    }
  }
  // 非 A/R 路（原 else），或浅层 double-tile 的本层直接调用：发射 fused/origin 广播缓存条件，
  // 与调用点非 double-tile 时的 guard 同源，避免漏发 enable_cache_fused_brc_axis 导致编译失败。
  if (!use_reduce_cache || !is_deep_double_tile) {
    EmitDirectBroadcastEnCacheConditions(*this, tiler, axis, tile_out_axis, block_in_size, block_in_extent, ss,
                                         cache_context);
  }
}

// 递归遍历Loop树判断是否存在Mean类型reduce调用：存在时kernel头部一次性定义
// reduce_dim_a/dimr_recip供全部Mean循环复用，避免多个Mean循环并列时逐循环定义导致重复声明
static bool HasMeanReduceCall(const Loop &loop) {
  for (const auto &body : loop.bodys) {
    if (body.type == LoopType::CALL) {
      if (body.call->type == Mean::Type) {
        return true;
      }
    } else if (HasMeanReduceCall(*body.loop)) {
      return true;
    }
  }
  return false;
}

Status Loop::Generate(const Tiler &tiler, const TPipe &tpipe, std::string &result, ComputeStage stage) {
  std::vector<ascir::AxisId> current_axis;
  this->compute_stage = stage;
  CacheContext::AxisMap cache_axes;
  for (const auto &[id, axis] : tiler.axis_map) {
    cache_axes.emplace(id, &axis);
  }
  CacheContext cache_context{cache_axes, static_cast<uint32_t>(stage), {}, {}};
  cache_context.bindings[ReduceCondition::kControl].loop_extent = af::Symbol(2U);  // control 初始为 true。
  // 当前 Loop 树定义本次发射范围；记录的 stage 清理由公共采集层处理。
  std::function<void(Loop &)> reset = [&](Loop &loop) {
    for (const auto &body : loop.bodys) {
      if (body.type == LoopType::LOOP) {
        reset(*body.loop);
      } else {
        ascir_param::ResetCacheExecutions(body.call->node, cache_context.stage);
      }
    }
  };
  reset(*this);
  stringstream ss;
  if (tpipe.cv_output_broadcast && axis_id == af::kIdNone) {
    for (const auto &entry : tiler.axis_map) {
      const auto &axis = entry.second;
      if (axis.type == Axis::Type::kAxisTypeOriginal || axis.type == Axis::Type::kAxisTypeTileInner) {
        ss << axis.actual_size.AsArg() << " = " << tpipe.CvAxisActualSize(axis.id) << ";\n";
      }
    }
  }
  if (this->is_graph_has_reduce_node) {
    ss << "bool control_dis_enable_cache_a = true;" << std::endl;
  }
  // Mean辅助变量reduce_dim_a/dimr_recip在kernel头部只定义一次，各Mean循环内赋值、循环后Muls复用：
  // loop group排序可能产生多个Mean循环在同一父作用域并列（如reduce+brc+reduce的兄弟二级for），
  // 逐循环定义会重复声明
  if (HasMeanReduceCall(*this)) {
    ss << "uint32_t reduce_dim_a;" << std::endl;
    ss << "float dimr_recip;" << std::endl;
  }
  // [循环不变前导段] 调用的 tile 不变量初始化（如 fused policy TBuf 的 InitBuffer）在循环嵌套
  // 之外发射：逐 tile 调用形态的调用体位于 tile 循环内，InitBuffer 会按迭代重复消耗 UB 预算。
  GE_CHK_STATUS_RET(GenerateHoistedPreambles(tpipe, current_axis, stage, ss), "Generate hoisted call preambles failed");
  GE_CHK_STATUS_RET(this->GenerateLoop(tiler, tpipe, current_axis, ss, cache_context), "Generate loop failed");
  result = ss.str();
  return af::SUCCESS;
}

Status Loop::ActualSizeDefine(const Tiler &tiler, const TPipe &tpipe, std::string dtype_name, std::string &result) {
  std::stringstream ss;
  (void)dtype_name;
  const bool cv_broadcast =
      tpipe.cv_fusion_type == ascir::CubeTemplateType::kUBFuse && tpipe.cv_output_broadcast && !tpipe.is_conv2d;
  // Broadcast preserves original axes outside the tile; visit the nested tile capacity as well.
  if (this->axis_id == af::kIdNone ||
      (cv_broadcast && tiler.GetAxis(this->axis_id).type == Axis::Type::kAxisTypeOriginal)) {
    for (const auto &body : this->bodys) {
      if (body.type == LoopType::LOOP) {
        GE_CHK_STATUS_RET(body.loop->ActualSizeDefine(tiler, tpipe, dtype_name, result), "Get axis id failed.");
      }
    }
    return af::SUCCESS;
  }
  const auto &axis = tiler.GetAxis(this->axis_id);
  if (axis.type == Axis::Type::kAxisTypeTileOuter) {
    const auto &tile_inner = tiler.GetAxis(axis.split_pair_other_id);
    af::Expression actual_size = af::Symbol(tile_inner.actual_size.name.c_str());
    tpipe.tiler.actual_sizes.emplace_back(std::make_pair(tile_inner.size_expr, actual_size));
    ss << tile_inner.actual_size.AsArg() << " = stage_size";
    if (cv_broadcast && tpipe.cv_m_broadcast) {
      // The scheduled Vector span already includes M.
      ss << " / KernelUtils::Max(int64_t{1}, cv_m_size)";
    }
    ss << ";" << std::endl;
  }
  result = ss.str();
  return af::SUCCESS;
}

Status LoopAxisDistance(const std::vector<ascir::AxisId> &current_loop,
                        const std::vector<ascir::AxisId> &node_sched_axis, const ascir::AxisId node_loop_axis,
                        int32_t &distance) {
  if (node_sched_axis.size() == 0 || node_loop_axis == af::kIdNone) {
    distance = -1 * current_loop.size();
    return af::SUCCESS;
  }

  int32_t same_axis_num = 0;
  for (size_t i = 0; i < node_sched_axis.size() && i < current_loop.size(); ++i) {
    if (node_sched_axis[i] == current_loop[i]) {
      same_axis_num++;
    } else if (node_sched_axis[i] == node_loop_axis) {
      break;
    }
  }

  int32_t loop_axis_pos = -1;
  for (size_t i = 0; i < node_sched_axis.size(); ++i) {
    if (node_loop_axis == node_sched_axis[i]) {
      loop_axis_pos = i;
      break;
    }
  }

  GE_ASSERT_TRUE(loop_axis_pos >= 0, "Codegen node loop axis not found in node_sched_axis");

  if (static_cast<size_t>(same_axis_num) < current_loop.size()) {
    if (loop_axis_pos < same_axis_num) {
      distance = -(current_loop.size() - loop_axis_pos);
      return af::SUCCESS;
    } else {
      distance = -(current_loop.size() - same_axis_num);
      return af::SUCCESS;
    }
  } else {
    distance = (loop_axis_pos + 1) - current_loop.size();
    return af::SUCCESS;
  }

  return af::SUCCESS;
}

ApiTensor::ApiTensor()
    : id(af::kIdNone),
      reuse_id(af::kIdNone),
      reuse_from(nullptr),
      reuse_next(nullptr),
      share_prev(nullptr),
      share_next(nullptr),
      share_order(-1),
      write(nullptr) {}

Status ApiCall::Init(const ascir::NodeView &node) {
  this->unit = node->attr.api.unit;
  this->type = node->GetType();
  this->compute_type = node->attr.api.compute_type;
  for (auto tmp_buffer : node->attr.tmp_buffers) {
    if (tmp_buffer.id == -1L) {
      continue;
    }
    this->tmp_buf_id[tmp_buffer.buf_desc.life_time_axis_id] = tmp_buffer.id;
  }
  if (!IsOps<Output>(node)) {
    for (auto o : node->outputs()) {
      auto &t = this->outputs.emplace_back();
      t.id = o->attr.mem.tensor_id;
      t.reuse_id = o->attr.mem.reuse_id;
      t.write = this;
    }
  }
  GE_CHK_STATUS_RET(ParseAttr(node), "Codegen parse attr for node[%s] failed", node->GetNamePtr());
  this->node = node;
  this->graph_name = node->GetOwnerComputeGraph()->GetName();
  this->node_name = node->GetNamePtr();
  return af::SUCCESS;
}

Status ApiCall::PreProcess(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                           const std::vector<std::reference_wrapper<const Tensor>> &outputs,
                           std::string &result) const {
  stringstream ss;
  bool is_all_outputs_ub_scalar =
      std::all_of(outputs.begin(), outputs.end(),
                  [](const std::reference_wrapper<const Tensor> &t) { return t.get().is_ub_scalar; });
  bool is_any_output_need_two_loop =
      std::any_of(outputs.begin(), outputs.end(), [](const std::reference_wrapper<const Tensor> &t) {
        return t.get().alloc_type == af::AllocType::kAllocTypeQueue && t.get().que_buf_num_value == 2;
      });
  if (is_all_outputs_ub_scalar && !current_axis.empty()) {
    const auto loop_axis = tpipe.tiler.GetAxis(current_axis.back());
    // 如果当前节点输出tensor是ub_scalar，且ub的queue buffer num是2
    // 则代表存在一个输出节点的输出tensor不是ub_scalar，此时下一个节点的计算不在if (loop_axis < 1)的逻辑包含中
    // 而下一个节点依赖当前节点的输出tensor，因此需要改成if (loop_axis < 2)，保证DOUBLE_BUFFER流程中两个buffer都被计算
    if (is_any_output_need_two_loop) {
      ss << "if (" << loop_axis << " < 2) {" << std::endl;
    } else {
      ss << "if (" << loop_axis << " < 1) {" << std::endl;
    }
  }

  result = ss.str();
  return af::SUCCESS;
}

Status ApiCall::PostProcess(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                            const std::vector<std::reference_wrapper<const Tensor>> &outputs,
                            std::string &result) const {
  (void)tpipe;
  stringstream ss;
  bool is_all_outputs_ub_scalar =
      std::all_of(outputs.begin(), outputs.end(),
                  [](const std::reference_wrapper<const Tensor> &t) { return t.get().is_ub_scalar; });
  bool first_gen_get_value = true;
  for (size_t i = 0; i < outputs.size(); ++i) {
    const auto &ub = outputs[i].get();
    if (ub.is_ub_scalar && !current_axis.empty()) {
      GELOGD("t_name:%s, need_gen_get_value_of_ub_scalar:%d", ub.Str().c_str(),
             static_cast<int32_t>(ub.need_gen_get_value_of_ub_scalar));
      // 生成ub_scalar的变量初始化定义
      if (ub.need_gen_get_value_of_ub_scalar) {
        if (first_gen_get_value) {
          const bool cv_cube_input =
              tpipe.cv_fusion_type == ascir::CubeTemplateType::kUBFuse && ub.id == tpipe.cube_output_tensor_id;
          std::string sync_type = (this->type == Load::Type && !cv_cube_input) ? "MTE2_S" : "V_S";
          ss << "event_t eventID = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::";
          ss << sync_type;
          ss << "));" << std::endl;

          ss << "SetFlag<HardEvent::";
          ss << sync_type;
          ss << ">(eventID);" << std::endl;

          ss << "WaitFlag<HardEvent::";
          ss << sync_type;
          ss << ">(eventID);" << std::endl;

          first_gen_get_value = false;
        }
        std::string tmp;
        GE_CHK_STATUS_RET(ub.InitUbScalar(tmp), "Codegen init UB scalar for node[%s] failed", node_name.c_str());
        ss << tmp;
        if (ub.need_duplicate_value_of_ub_scalar && !is_all_outputs_ub_scalar) {
          GE_CHK_STATUS_RET(ub.GenDuplicateValueOfUbScalar(tmp),
                            "Codegen generate duplicate value of UB scalar for node[%s] failed", node_name.c_str());
          ss << tmp;
        }
      }
    }
  }

  if (is_all_outputs_ub_scalar && !current_axis.empty()) {
    ss << "}" << std::endl;
    // The scalar value is cached in a register, but its UB allocation can be
    // reused by other tensors between loop iterations. Restore the block each time.
    for (const auto &output : outputs) {
      const auto &ub = output.get();
      if (ub.need_gen_get_value_of_ub_scalar && ub.need_duplicate_value_of_ub_scalar) {
        std::string tmp;
        GE_CHK_STATUS_RET(ub.GenDuplicateValueOfUbScalar(tmp),
                          "Codegen generate duplicate value of UB scalar for node[%s] failed", node_name.c_str());
        ss << tmp;
      }
    }
  }

  result = ss.str();
  return af::SUCCESS;
}

Status ApiCall::GenerateFuncDefinition(const TPipe &tpipe, const Tiler &tiler, stringstream &ss) const {
  (void)tpipe;
  (void)tiler;
  (void)ss;
  return af::SUCCESS;
}

Status ApiCall::GenerateHoistedPreamble(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                                        std::string &result) const {
  (void)tpipe;
  (void)current_axis;
  result.clear();
  return af::SUCCESS;
}

Status ApiCall::Generate(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                         std::string &result) const {
  std::vector<reference_wrapper<const Tensor>> input_tensors;
  for (const auto &in : this->inputs) {
    auto tensor_ptr = tpipe.GetTensor(in->id);
    GE_CHK_BOOL_RET_STATUS(tensor_ptr != nullptr, af::FAILED, "Check[Param] tensor_ptr is nullptr");
    input_tensors.emplace_back(*tensor_ptr);
  }

  std::vector<reference_wrapper<const Tensor>> output_tensors;
  for (const auto &out : this->outputs) {
    auto tensor_ptr = tpipe.GetTensor(out.id);
    GE_CHK_BOOL_RET_STATUS(tensor_ptr != nullptr, af::FAILED, "Check[Param] tensor_ptr is nullptr");
    output_tensors.emplace_back(*tensor_ptr);
  }

  stringstream ss;
  // apicall pre process
  std::string pre_result;
  GE_CHK_STATUS_RET(PreProcess(tpipe, current_axis, output_tensors, pre_result),
                    "Codegen generate API call PreProcess failed");
  ss << pre_result;
  std::string local_result;
  std::vector<ascir::AxisId> local_axis;
  const auto *api_axis = &current_axis;
  if (tpipe.cv_fusion_type == ascir::CubeTemplateType::kUBFuse && tpipe.cv_output_broadcast && !tpipe.is_conv2d &&
      this->unit == af::ComputeUnit::kUnitVector) {
    // The callback rebases local tensors; these enclosing loops have extent one.
    // Keep semantic sizes intact for host model generation and keep GM addressing unchanged.
    local_axis = current_axis;
    local_axis.erase(std::remove_if(local_axis.begin(), local_axis.end(),
                                    [&tpipe](ascir::AxisId id) {
                                      const auto type = tpipe.tiler.GetAxis(id).type;
                                      return type == Axis::Type::kAxisTypeOriginal ||
                                             type == Axis::Type::kAxisTypeTileOuter;
                                    }),
                     local_axis.end());
    api_axis = &local_axis;
  }
  GE_CHK_STATUS_RET(Generate(tpipe, *api_axis, input_tensors, output_tensors, local_result),
                    "Codegen generate API call failed, api_name: %s", api_name_.c_str());
  ss << local_result;

  // apicall post process
  std::string post_result;
  GE_CHK_STATUS_RET(PostProcess(tpipe, current_axis, output_tensors, post_result),
                    "Codegen generate API call PostProcess failed");
  ss << post_result;

  result = ss.str();
  return af::SUCCESS;
}

static bool IsFirstRead(const ApiCall &call, const ApiTensor &tensor) {
  return !tensor.reads.empty() && tensor.reads[0] == &call;
}

static bool IsInShareQue(const ApiTensor &tensor) {
  return (tensor.share_prev != nullptr) || (tensor.share_next != nullptr);
}

static bool IsFirstShare(const ApiTensor &tensor) {
  return (tensor.share_prev == nullptr);
}

static bool IsLastShare(const ApiTensor &tensor) {
  return (tensor.share_next == nullptr);
}

/*
 * que共用只存在于 多个load的输出连接同一vec运算算子的输入场景
 *  load0 load1 load2
 *     \   |     /
 *        vec
 *
 * load0 load1 load2 的输出共用一个que
 */
BoolType ApiCall::WaitShareInputs(const TPipe &tpipe, const ApiTensor *in, const Tensor t,
                                  std::stringstream &ss) const {
  if (IsInShareQue(*in)) {
    if (in->share_prev == nullptr && IsFirstRead(*this, *in)) {
      auto t_que = tpipe.GetQue(t.que_id);
      GE_CHK_BOOL_RET_SPECIAL_STATUS(t_que == nullptr, BoolType::FAILED, "Codegen que[%ld] not found", t.que_id);
      ss << t_que->DequeBuf();
    }
    return BoolType::TRUE;
  }
  return BoolType::FALSE;
}

af::Status DefineShareOffsets(const TPipe &tpipe, const ApiTensor &out, const Tensor &t, std::stringstream &ss) {
  std::map<int32_t, const ApiTensor *> order_to_tensor;
  for (auto it = out.share_prev; it != nullptr; it = it->share_prev) {
    order_to_tensor.emplace(it->share_order, it);
  }
  for (auto it = &out; it != nullptr; it = it->share_next) {
    order_to_tensor.emplace(it->share_order, it);
  }
  const auto cur_order = out.share_order;
  int32_t prev_max = -1;
  for (auto it = out.share_prev; it != nullptr; it = it->share_prev) {
    if (it->share_order > prev_max) {
      prev_max = it->share_order;
    }
  }
  for (int32_t i = prev_max + 1; i <= cur_order; ++i) {
    if (i == 0) {
      continue;
    }
    auto prev_var_name = t.que_share_offset.name;
    if (i - 1 > 0) {
      prev_var_name += ("_part_" + std::to_string(i - 1));
    }
    auto prev_tensor = tpipe.GetTensor(order_to_tensor[i - 1]->id);
    GE_ASSERT_NOTNULL(prev_tensor, "Check[Param] tensor_ptr is nullptr");
    auto var_size = prev_var_name + " + " + GetQueueSliceByteSize(tpipe, *prev_tensor);
    const auto &cur_var_name = t.que_share_offset.name + "_part_" + std::to_string(i);
    decltype(t.que_share_offset) offset_var(cur_var_name);
    ss << offset_var.DefineConst(std::move(var_size)) << std::endl;
  }
  return af::SUCCESS;
}

BoolType ApiCall::AllocShareOutputs(const TPipe &tpipe, const ApiTensor &out, const Tensor t,
                                    std::stringstream &ss) const {
  std::string relative_offset;
  if (IsFirstShare(out)) {
    // 第一个share tensor 或 仅复用的tenosr 初始化为 uint32_t q<id>_reuse<id>_offset = 0;
    ss << t.que_share_offset.Define("0") << std::endl;
  }
  if (IsInShareQue(out)) {
    if (this->unit == af::ComputeUnit::kUnitMTE2 && t.position == af::Position::kPositionVecIn) {
      if (out.reuse_from != nullptr && out.share_prev == nullptr) {
        auto t_que = tpipe.GetQue(t.que_id);
        GE_CHK_BOOL_RET_SPECIAL_STATUS(t_que == nullptr, BoolType::FAILED, "Codegen que[%ld] not found", t.que_id);
        ss << t_que->AllocBuf();
      } else if (out.reuse_from == nullptr && out.share_prev == nullptr) {
        auto t_que = tpipe.GetQue(t.que_id);
        GE_CHK_BOOL_RET_SPECIAL_STATUS(t_que == nullptr, BoolType::FAILED, "Codegen que[%ld] not found", t.que_id);
        ss << t_que->AllocBuf();
      }
    }
    if (out.share_order == -1) {
      if (!IsFirstShare(out)) {
        auto tensor_ptr = tpipe.GetTensor(out.share_prev->id);
        GE_CHK_BOOL_RET_SPECIAL_STATUS(tensor_ptr == nullptr, BoolType::FAILED, "Check[Param] tensor_ptr is nullptr");
        auto prev_tensor = *tensor_ptr;
        relative_offset = t.que_share_offset.name + " + " + GetQueueSliceByteSize(tpipe, prev_tensor);
        ss << t.que_share_offset.Assign(relative_offset);
        ss << std::endl;
      }
    } else {
      // 需要按给定顺序计算offset
      if (DefineShareOffsets(tpipe, out, t, ss)) {
        GELOGE(af::FAILED, "Codegen define share offsets for node[%s] failed", node_name.c_str());
        return BoolType::FAILED;
      }
      auto cur_var_name = t.que_share_offset.name;
      std::string offset = "0";
      if (out.share_order > 0) {
        offset = t.que_share_offset.name + "_part_" + std::to_string(out.share_order);
      }
      ss << t.que_share_offset.Assign(offset);
      ss << std::endl;
    }
    return BoolType::TRUE;
  }
  return BoolType::FALSE;
}

bool IsUnitFirstRead(const ApiCall &call, const ApiTensor &tensor) {
  for (auto r : tensor.reads) {
    if (r->unit != call.unit) {
      continue;
    }

    if (r == &call) {
      return true;
    } else {
      return false;
    }
  }

  return false;
}

bool ApiCall::WaitInputVector(const TPipe &tpipe, const ApiTensor *in, const Tensor &t, std::stringstream &ss) const {
  if (t.position == af::Position::kPositionVecIn && IsFirstRead(*this, *in)) {
    auto t_que = tpipe.GetQue(t.que_id);
    GE_CHK_BOOL_RET_SPECIAL_STATUS(t_que == nullptr, false, "Codegen que[%ld] not found", t.que_id);
    if (t.que_id != tpipe.cube_output_que_id) {
      ss << t_que->DequeBuf();
    }
  } else if (t.position == af::Position::kPositionVecCalc && IsFirstRead(*this, *in)) {
    ss << "AscendC::PipeBarrier<PIPE_V>();" << std::endl;
  } else if (t.position == af::Position::kPositionVecOut && IsUnitFirstRead(*this, *in)) {
    if (this->type == IndirectLoad::Type) {
      // IndirectLoad SIMD 以标量循环（S 管道）读取 index，VecOut 生产者为向量写入时构成
      // 跨执行单元 V→S 读取，程序序不可见，PIPE_V 屏障不覆盖 S 单元。3510/9201/9202 上
      // 队列机制独占固定事件号，运行时申请事件号与固定号冲突时硬件以 set/wait 失配报核
      // 错误，故排空全部流水线；其余架构沿用 PIPE_V 屏障。
      ss << "#if defined(__NPU_ARCH__) && ((__NPU_ARCH__ == 3510) || (__NPU_ARCH__ == 9201) || "
            "(__NPU_ARCH__ == 9202))"
         << std::endl;
      ss << "  AscendC::PipeBarrier<PIPE_ALL>();" << std::endl;
      ss << "#else" << std::endl;
      ss << "  AscendC::PipeBarrier<PIPE_V>();" << std::endl;
      ss << "#endif" << std::endl;
    } else {
      ss << "AscendC::PipeBarrier<PIPE_V>();" << std::endl;
    }
  }
  return true;
}

bool ApiCall::WaitInputMte(const TPipe &tpipe, const ApiTensor *in, const Tensor &t, std::stringstream &ss) const {
  // 1. load->store 2. load->store store 3. load->vec store store
  if (this->type == Store::Type &&
      ((in->write->compute_type == ascir::ComputeType::kComputeLoad) && (in->write->type != Gather::Type) &&
       (in->write->type != IndirectLoad::Type)) &&
      IsUnitFirstRead(*this, *in)) {
    // TQueBind直连MTE2到MTE3, 无需同步
    const auto t_que = tpipe.GetQue(t.que_id);
    if (t_que == nullptr || !t_que->is_bind) {
      ss << tpipe.SyncMte2ToMte3(t) << std::endl;
    }
  }
  if ((t.position == af::Position::kPositionVecOut) && IsUnitFirstRead(*this, *in)) {
    // 1. vec->store 2. vec->vec store store 3. vec->store vec store
    auto t_que = tpipe.GetQue(t.que_id);
    GE_CHK_BOOL_RET_SPECIAL_STATUS(t_que == nullptr, false, "Codegen que[%ld] not found", t.que_id);
    ss << t_que->DequeBuf();
  } else if ((t.position == af::Position::kPositionVecIn) && IsFirstRead(*this, *in)) {
    // 1. load->store
    auto t_que = tpipe.GetQue(t.que_id);
    GE_CHK_BOOL_RET_SPECIAL_STATUS(t_que == nullptr, false, "Codegen que[%ld] not found", t.que_id);
    ss << t_que->DequeBuf();
  } else if (t.position == af::Position::kPositionGM && IsUnitFirstRead(*this, *in) && in->write->type == Store::Type) {
    // store->workspace->load
    ss << tpipe.SyncMte3ToMte2(t) << std::endl;
  }
  return true;
}

bool ApiCall::WaitInputs(const TPipe &tpipe, std::stringstream &ss) const {
  std::vector<int64_t> handled_tensors;
  for (auto in : this->inputs) {
    auto it = std::find(handled_tensors.begin(), handled_tensors.end(), in->id);
    if (it != handled_tensors.end()) {
      GELOGI("WaitInputs tensor id[%ld] from same tensor", in->id);
      continue;
    }
    handled_tensors.push_back(in->id);
    auto tensor_ptr = tpipe.GetTensor(in->id);
    GE_CHK_BOOL_EXEC(tensor_ptr != nullptr, return false, "tensor_ptr nullptr");
    auto t = *tensor_ptr;
    if (this->unit == af::ComputeUnit::kUnitVector) {
      BoolType ret = this->WaitShareInputs(tpipe, in, t, ss);
      GE_CHK_BOOL_RET_SPECIAL_STATUS(ret == BoolType::FAILED, false, "Func WaitShareInputs return FAILED");
      if (ret == BoolType::TRUE) {
        continue;
      }
      GE_CHK_BOOL_RET_SPECIAL_STATUS(!this->WaitInputVector(tpipe, in, t, ss), false,
                                     "Func WaitInputVector return false");
    } else if (this->unit == af::ComputeUnit::kUnitMTE2 && (t.que_id != tpipe.cube_output_que_id)) {
      GE_CHK_BOOL_RET_SPECIAL_STATUS(!this->WaitInputMte(tpipe, in, t, ss), false, "Func WaitInputMte return false");
    }
  }
  return true;
}

static bool IsInplaceOutput(const ApiCall &call, const ApiTensor &tensor) {
  for (auto in : call.inputs) {
    if (in->reuse_next == &tensor) {
      return true;
    }
  }
  return false;
}

// 被复用的 buffer 是否还有 Store(MTE3) 读者。向量算子覆盖写该 buffer 前需等待其读完。
static bool HasMte3StoreReader(const ApiTensor &reuse_from) {
  return std::any_of(reuse_from.reads.begin(), reuse_from.reads.end(),
                     [](const ApiCall *read) { return read != nullptr && read->type == Store::Type; });
}

// 复用若通过 FreeTensor->AllocTensor 的 que 途径完成（复用来源为 VecOut），que 的 free 事件
// 已保证 MTE3 读者完成；仅原地覆盖（TBuf 复用、复用来源非 VecOut 的 que 复用）需要显式同步。
static bool IsQueProtectedReuse(const TPipe &tpipe, const ApiTensor &out, const Tensor &t) {
  if (t.alloc_type != af::AllocType::kAllocTypeQueue || out.reuse_from == nullptr) {
    return false;
  }
  auto reused = tpipe.GetTensor(out.reuse_from->id);
  return reused != nullptr && reused->position == af::Position::kPositionVecOut;
}

Status ApiCall::HandleVecOutAlloc(const TPipe &tpipe, const ApiTensor &out, const Tensor &t,
                                  std::stringstream &ss) const {
  if (IsInplaceOutput(*this, out)) {
    return af::SUCCESS;
  }
  if (out.reuse_from == nullptr) {
    auto t_que = tpipe.GetQue(t.que_id);
    GE_CHK_BOOL_RET_STATUS(t_que != nullptr, af::FAILED, "Codegen que[%ld] not found", t.que_id);
    ss << t_que->AllocBuf();
    return af::SUCCESS;
  }
  if (out.reuse_from->write->unit == af::ComputeUnit::kUnitVector) {
    auto tensor_ptr = tpipe.GetTensor(out.reuse_from->id);
    GE_CHK_BOOL_RET_STATUS(tensor_ptr != nullptr, af::FAILED, "Check[Param] tensor_ptr is nullptr");
    if (tensor_ptr->position == af::Position::kPositionVecOut) {
      auto t_que = tpipe.GetQue(t.que_id);
      GE_CHK_BOOL_RET_STATUS(t_que != nullptr, af::FAILED, "Codegen que[%ld] not found", t.que_id);
      ss << t_que->AllocBuf();
    } else {
      ss << "AscendC::PipeBarrier<PIPE_V>();" << std::endl;
    }
    return af::SUCCESS;
  }
  if (out.reuse_from->write->unit == af::ComputeUnit::kUnitMTE2) {
    auto t_que = tpipe.GetQue(t.que_id);
    GE_CHK_BOOL_RET_STATUS(t_que != nullptr, af::FAILED, "Codegen que[%ld] not found", t.que_id);
    ss << t_que->AllocBuf();
  }
  return af::SUCCESS;
}

// AllocOutputs子路径: Queue类输出按算子单元与输出位置分派——共享输出由AllocShareOutputs处理
// (返回TRUE即已处理); MTE2的VecIn输出AllocBuf; Vector的VecOut/VecCalc各有专门处理
Status ApiCall::AllocQueueOutput(const TPipe &tpipe, const ApiTensor &out, const Tensor &t,
                                 std::stringstream &ss) const {
  BoolType ret = this->AllocShareOutputs(tpipe, out, t, ss);
  GE_CHK_BOOL_RET_STATUS(ret != BoolType::FAILED, af::FAILED, "AllocShareOutputs return BoolType::FAILED");
  if (ret == BoolType::TRUE) {
    GELOGI("tensor id %ld alloc with share", out.id);
  } else if (this->unit == af::ComputeUnit::kUnitMTE2 && t.position == af::Position::kPositionVecIn) {
    auto t_que = tpipe.GetQue(t.que_id);
    GE_CHK_BOOL_RET_STATUS(t_que != nullptr, af::FAILED, "Codegen que[%ld] not found", t.que_id);
    ss << t_que->AllocBuf();
  } else if (this->unit == af::ComputeUnit::kUnitVector && t.position == af::Position::kPositionVecOut) {
    GE_CHK_BOOL_RET_STATUS(this->HandleVecOutAlloc(tpipe, out, t, ss) == af::SUCCESS, af::FAILED,
                           "HandleVecOutAlloc failed");
  } else if (this->unit == af::ComputeUnit::kUnitVector && t.position == af::Position::kPositionVecCalc) {
    GE_CHK_STATUS_RET(AllocVecCalcOutput(tpipe, out, t, ss), "AllocVecCalcOutput failed");
  } else {
    std::runtime_error("Unsupported case.");
  }
  return af::SUCCESS;
}

Status ApiCall::AllocOutputs(const TPipe &tpipe, std::stringstream &ss) const {
  for (auto &out : this->outputs) {
    auto tensor_ptr = tpipe.GetTensor(out.id);
    GE_CHK_BOOL_RET_STATUS(tensor_ptr != nullptr, af::FAILED, "Check[Param] tensor_ptr is nullptr");
    auto t = *tensor_ptr;

    // 向量算子以原地覆盖方式复用某 buffer 时，若该 buffer 仍有 Store(MTE3) 读者未完成，
    // 覆盖写之前需要插入 MTE3->V 同步，避免 Store 读取到被改写的 buffer。
    if (this->unit == af::ComputeUnit::kUnitVector && out.reuse_from != nullptr &&
        HasMte3StoreReader(*out.reuse_from) && !IsQueProtectedReuse(tpipe, out, t)) {
      ss << tpipe.SyncMte3ToVec(t) << std::endl;
    }

    if (t.alloc_type == af::AllocType::kAllocTypeBuffer) {
      GE_CHK_STATUS_RET(AllocBufferOutput(tpipe, out, t, ss), "Codegen alloc buffer output failed");
      continue;
    }
    if (t.alloc_type != af::AllocType::kAllocTypeQueue) {
      continue;
    }
    GE_CHK_STATUS_RET(this->AllocQueueOutput(tpipe, out, t, ss), "Codegen alloc queue output failed");
    ss << tpipe.TensorActualSizeCalc(t.id);
    std::string tmp;
    if (!(t.alloc_type == af::AllocType::kAllocTypeBuffer && t.no_need_realloc)) {
      GE_CHK_STATUS_RET(tpipe.TensorAlloc(t, tmp), "Codegen alloc tensor failed");
    }
    ss << tmp;
  }  // end for
  return af::SUCCESS;
}

bool ApiCall::SyncOutputs(const TPipe &tpipe, std::stringstream &ss) const {
  for (auto &out : this->outputs) {
    auto tensor_ptr = tpipe.GetTensor(out.id);
    GE_CHK_BOOL_EXEC(tensor_ptr != nullptr, return false, "tensor_ptr nullptr");
    auto t = *tensor_ptr;
    if (t.alloc_type == af::AllocType::kAllocTypeQueue) {
      if (IsLastShare(out)) {  // 非共用 或者 最后一个共用
        if (t.position == af::Position::kPositionVecIn || t.position == af::Position::kPositionVecOut) {
          auto t_que = tpipe.GetQue(t.que_id);
          GE_CHK_BOOL_RET_SPECIAL_STATUS(t_que == nullptr, false, "Codegen que[%ld] not found", t.que_id);
          ss << t_que->EnqueBuf();
        }
      }
    } else if (t.alloc_type == af::AllocType::kAllocTypeBuffer && this->unit == af::ComputeUnit::kUnitMTE2) {
      // TBuf输出的MTE2搬运（如HoistInvariantLoads外提的Load）无队列同步语义，
      // 需显式MTE2->V事件同步，保证后续Vector消费在搬运完成后进行
      ss << tpipe.SyncMte2ToVec(t);
    } else {
      // do nothing
    }
  }

  return true;
}

bool ApiCall::IsReadOutersideWrite(ascir::AxisId &target_id) const {
  uint64_t count = 0;
  uint64_t total_count = 0;
  int64_t prev_depth = INT64_MAX;
  for (auto output : outputs) {
    for (auto read : output.reads) {
      total_count++;
      if (read->depth < depth) {
        count++;
        target_id = read->depth < prev_depth ? read->axis : target_id;
        prev_depth = read->depth < prev_depth ? read->depth : prev_depth;
      }
    }
  }
  return count == total_count;
}

static bool IsLastRead(const ApiCall &call, const ApiTensor &tensor) {
  return !tensor.reads.empty() && tensor.reads.back() == &call;
}

bool ApiCall::FreeInputs(const TPipe &tpipe, std::stringstream &ss) const {
  std::vector<ascir::QueId> freed_que;
  for (auto in : this->inputs) {
    if (!IsLastRead(*this, *in)) {
      continue;
    }
    auto tensor_ptr = tpipe.GetTensor(in->id);
    GE_CHK_BOOL_EXEC(tensor_ptr != nullptr, return false, "tensor_ptr nullptr");
    auto t = *tensor_ptr;
    auto reuse_next = in->reuse_next == nullptr ? nullptr : tpipe.GetTensor(in->reuse_next->id);
    auto it = find(freed_que.begin(), freed_que.end(), t.que_id);
    if (it != freed_que.end()) {
      continue;
    }
    if (!IsLastShare(*in)) {
      continue;
    }
    if (t.alloc_type == af::AllocType::kAllocTypeQueue) {
      if (t.que_id == tpipe.cube_output_que_id) {
        continue;
      }
      auto t_que = tpipe.GetQue(t.que_id);
      if (reuse_next == nullptr) {
        // 1 alloc -> load ..> vec ..> vec ..> vec -> free
        // 2 alloc -> vec ..> vec ..> store -> free
        // 3 alloc -> vec ..> store -> free -> alloc ..> vec -> free
        GE_CHK_BOOL_RET_SPECIAL_STATUS(t_que == nullptr, false, "Codegen que[%ld] not found", t.que_id);
        ss << t_que->FreeBuf();
        freed_que.push_back(t.que_id);
      } else if (t.position == af::Position::kPositionVecOut) {
        // vec ..> store -> free -> alloc -> vec
        GE_CHK_BOOL_RET_SPECIAL_STATUS(t_que == nullptr, false, "Codegen que[%ld] not found", t.que_id);
        ss << t_que->FreeBuf();
        freed_que.push_back(t.que_id);
      } else if (reuse_next != nullptr && reuse_next->position == af::Position::kPositionVecIn) {
        // alloc -> load -> vec -> free ..> alloc -> load
        GE_CHK_BOOL_RET_SPECIAL_STATUS(t_que == nullptr, false, "Codegen que[%ld] not found", t.que_id);
        ss << t_que->FreeBuf();
        freed_que.push_back(t.que_id);
      }
    }
  }
  return true;
}

bool ApiCall::FreeUnusedOutputs(const TPipe &tpipe, std::stringstream &ss) const {
  std::vector<ascir::QueId> freed_que;
  for (auto out : this->outputs) {
    if (out.reads.size() != 0) {
      continue;
    }
    auto tensor_ptr = tpipe.GetTensor(out.id);
    GE_CHK_BOOL_EXEC(tensor_ptr != nullptr, return false, "tensor_ptr nullptr");
    auto t = *tensor_ptr;
    auto it = find(freed_que.begin(), freed_que.end(), t.que_id);
    if (it != freed_que.end()) {
      continue;
    }
    if (t.alloc_type == af::AllocType::kAllocTypeQueue) {
      if (out.reuse_next == nullptr && IsLastShare(out)) {
        auto t_que = tpipe.GetQue(t.que_id);
        GE_CHK_BOOL_RET_SPECIAL_STATUS(t_que == nullptr, false, "Codegen que[%ld] not found", t.que_id);
        ss << t_que->FreeBuf();
        freed_que.push_back(t.que_id);
      } else if (t.position == af::Position::kPositionVecOut) {
        auto t_que = tpipe.GetQue(t.que_id);
        GE_CHK_BOOL_RET_SPECIAL_STATUS(t_que == nullptr, false, "Codegen que[%ld] not found", t.que_id);
        ss << t_que->FreeBuf();
        freed_que.push_back(t.que_id);
      }
    }
  }
  return true;
}
Status ApiCall::BuildApiParam(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                              const std::vector<std::reference_wrapper<const Tensor>> &input,
                              const std::vector<std::reference_wrapper<const Tensor>> &output) const {
  (void)tpipe;
  (void)current_axis;
  (void)input;
  (void)output;
  CodegenApiParamPtr api_param = af::ComGraphMakeShared<CodegenApiParam>();
  GE_CHK_STATUS_RET(CodegenApiParam::Register(this->node, api_param));
  return af::SUCCESS;
}

Status ApiCall::Generate(const TPipe &tpipe, const vector<ascir::AxisId> &current_axis,
                         const vector<std::reference_wrapper<const Tensor>> &input,
                         const vector<std::reference_wrapper<const Tensor>> &output, string &result) const {
  GE_CHK_STATUS_RET(BuildApiParam(tpipe, current_axis, input, output),
                    "BuildApiParam failed, graph name: %s, node name: %s", graph_name.c_str(), node_name.c_str());
  GE_CHK_STATUS_RET(GenerateApiCallString(tpipe, result), "GenerateApiCallString failed, graph name: %s, node name: %s",
                    graph_name.c_str(), node_name.c_str());
  return af::SUCCESS;
}

bool ApiCall::IsUnitLastRead(const ApiTensor &tensor) const {
  for (int32_t i = tensor.reads.size() - 1; i >= 0; i--) {
    if (tensor.reads[i]->unit == this->unit) {
      return (tensor.reads[i] == this);
    }
  }
  return false;
}

af::Status ApiCall::RegisterBasicDumpParam(const std::string &api_name,
                                           const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                                           const std::vector<std::reference_wrapper<const Tensor>> &outputs,
                                           const CombinedExpression &cal_count, const std::string &tmp_buf_name) const {
  auto api_param = std::make_shared<CodegenApiParam>();
  api_param->api_name = api_name;

  for (const auto &ref : outputs) {
    const auto &t = ref.get();
    api_param->output_params.emplace_back(t.name, true, CombinedExprFactory::Constant(0));
  }
  for (const auto &ref : inputs) {
    const auto &t = ref.get();
    api_param->input_params.emplace_back(t.name, !t.is_constant, CombinedExprFactory::Constant(0));
  }
  if (!tmp_buf_name.empty()) {
    api_param->tmp_buf_name = tmp_buf_name;
  }
  if (!cal_count.IsEmpty()) {
    api_param->cal_count = cal_count;
  }

  GE_CHK_STATUS_RET(CodegenApiParam::Register(this->node, api_param), "Codegen register api param for node[%s] failed",
                    this->node == nullptr ? "nullptr" : this->node->GetNamePtr());
  return af::SUCCESS;
}

// Semantic features refine names; their write failures remain warnings.
af::Status ApiCall::SetSemanticFeature(const std::string &semantic_feature) const {
  try {
    auto api_param = node == nullptr ? nullptr : CodegenApiParam::TryGetNodeApiParam(node);
    if (api_param != nullptr) {
      api_param->semantic_feature = semantic_feature;
      return af::SUCCESS;
    }
  } catch (...) {
  }
  GELOGW("Set template semantic feature failed");
  return af::SUCCESS;
}

namespace {
static void GenTemplateParams(const CodegenApiParam &api_param, stringstream &ss) {
  if (api_param.template_params.empty()) {
    return;
  }
  ss << "<";
  bool first = true;
  for (const auto &template_param : api_param.template_params) {
    if (first) {
      first = false;
    } else {
      ss << ", ";
    }
    ss << template_param;
  }
  ss << ">";
}

static void GenOuterLoopAxesPreProcess(const CodegenApiParam &api_param, const Tiler &tiler, stringstream &ss) {
  if (api_param.outer_loop_axes.empty()) {
    return;
  }
  for (size_t i = 0; i < api_param.outer_loop_axes.size(); i++) {
    std::string loop_iter = "outer_for_" + std::to_string(i);
    ss << "for (int " << loop_iter << " = 0; " << loop_iter << " < " << api_param.outer_loop_axes[i].ToStr(tiler)
       << "; " << loop_iter << "++) {" << std::endl;
  }
}

static void GenOuterLoopAxesPostProcess(const CodegenApiParam &api_param, stringstream &ss) {
  if (api_param.outer_loop_axes.empty()) {
    return;
  }
  for (size_t i = 0; i < api_param.outer_loop_axes.size(); i++) {
    ss << "}" << std::endl;
  }
}

static void GenApiCallCommon(const CodegenApiParam &api_param, const Tiler &tiler, stringstream &ss) {
  ss << api_param.api_name;
  GenTemplateParams(api_param, ss);
  ss << "(";
  for (const auto &output : api_param.output_params) {
    ss << output.name << (output.is_tensor ? "[" + output.offset.ToStr(tiler) + "]" : "") << ", ";
  }
  for (const auto &input : api_param.input_params) {
    ss << input.name << (input.is_tensor ? "[" + input.offset.ToStr(tiler) + "]" : "") << ", ";
  }
  if (!api_param.tmp_buf_name.empty()) {
    ss << api_param.tmp_buf_name << ", ";
  }
}

static void GenApiCallPreProcess(const CodegenApiParam &api_param, stringstream &ss) {
  if (api_param.api_pre_process.empty()) {
    return;
  }
  for (const auto &pre_process : api_param.api_pre_process) {
    ss << pre_process;
  }
}

static void GenApiCallPostProcess(const CodegenApiParam &api_param, stringstream &ss) {
  if (api_param.api_post_process.empty()) {
    return;
  }
  for (const auto &post_process : api_param.api_post_process) {
    ss << post_process;
  }
}
}  // namespace

Status ApiCall::GenDimensionParam(const CodegenApiParam &api_param, const Tiler &tiler, stringstream &ss) const {
  ss << api_param.cal_count.ToStr(tiler) << ");" << std::endl;
  return af::SUCCESS;
}

Status ApiCall::GenerateApiCallString(const TPipe &tpipe, std::string &result) const {
  auto api_param = CodegenApiParam::GetNodeApiParam(this->node);
  GE_ASSERT_NOTNULL(api_param, "ApiParam of graph %s node %s is null", graph_name.c_str(), node_name.c_str());
  stringstream ss;
  GenOuterLoopAxesPreProcess(*api_param, tpipe.tiler, ss);
  GenApiCallPreProcess(*api_param, ss);
  GenApiCallCommon(*api_param, tpipe.tiler, ss);
  GE_CHK_STATUS_RET(GenDimensionParam(*api_param, tpipe.tiler, ss),
                    "GenDimensionParam failed, graph name: %s, node name: %s", graph_name.c_str(), node_name.c_str());
  GenApiCallPostProcess(*api_param, ss);
  GenOuterLoopAxesPostProcess(*api_param, ss);
  result = ss.str();
  return af::SUCCESS;
}
