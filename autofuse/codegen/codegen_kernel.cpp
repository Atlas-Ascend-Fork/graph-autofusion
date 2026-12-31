/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "codegen_kernel.h"
#include "codegen_kernel_utils.h"

#include <sstream>
#include <string>
#include <functional>
#include <set>
#include <stack>
#include "attr_utils.h"
#include "ascir_ops.h"
#include "common_utils.h"
#include "common/ge_common/debug/log.h"
#include "graph/ascendc_ir/utils/asc_tensor_utils.h"
#include "common/checker.h"
#include "api_call/utils/api_call_factory.h"
#include "api_call/utils/api_call_utils.h"
#include "ascir_utils.h"
#include "backend/backend_spec.h"
#include "graph/symbolizer/symbolic_utils.h"
#include "ascendc_api_registry.h"
#include "indirect_load/indirect_load_graph_query.h"
#include "indirect_load/indirect_load_template_attrs.h"
#include "optimize/platform/platform_factory.h"
#include "optimize/schedule_utils.h"
#include "common/platform_context.h"
#include "common/l2_cache_hint_manager.h"
#include "codegen_graph_check.h"
#include "codegen_tiling_utils.h"
#include "codegen_bmm_broadcast_tiling.h"

using namespace std;
using namespace af::ops;
using namespace codegen;
using namespace af::ascir_op;
using namespace ascgen_utils;

namespace {
constexpr uint32_t kFuncIdBegin = 20000000U;
constexpr int kTensorApiLevel = 2;
constexpr int kBroadcastBatchModel = 5;
// tiling key 位域 MODEL/FULL_LOAD 维取值，与 v35 头文件 MAT_MUL_* 宏同值。
constexpr int kStreamKModel = 1;      // MAT_MUL_STREAM_K
constexpr int kSliceModel = 5;        // MAT_MUL_SLICE
constexpr int kBasicSplitKModel = 6;  // MAT_MUL_BASIC_SPLIT_K
constexpr int kSkSplitKModel = 7;     // MAT_MUL_SK_SPLIT_K
constexpr int kBFullLoad = 2;         // MAT_MUL_B_FULL_LOAD
constexpr const char kInputTensorDescName[] = "input_tensor_desc";
constexpr const char kOutputTensorDescName[] = "output_tensor_desc";
// int64/uint64 的 Duplicate 需要额外的临时空间，统一使用这个生成的张量名。
constexpr const char kInt64DupScratchTensor[] = "int64_dup_scratch_tensor";

// 只有 64 位整数 Duplicate 路径需要传入额外的临时缓冲区。
bool NeedInt64DupScratch(ge::DataType dtype) {
  return dtype == ge::DT_INT64 || dtype == ge::DT_UINT64;
}

// 根据数据类型生成可选的 Duplicate 临时缓冲区参数；其他类型保持原有调用形式。
std::string Int64DupScratchArg(ge::DataType dtype) {
  return NeedInt64DupScratch(dtype) ? std::string(", ") + kInt64DupScratchTensor : "";
}

// 标量常量块张量固定 32B，按“铺满整块”语义填充。int4x2_t 为打包类型，不支持从标量构造：
// 先把常量以 half 广播到 tbuf 后半段的暂存区，再 CastExtend 成 int4 写入块内（64 个 int4 = 32B）。
// 暂存区按向量寄存器宽度（256B）分配，使 CastExtend 内部的整寄存器加载不越出 tbuf。
constexpr uint32_t kScalarBlkTensorBytes = 32U;
constexpr uint32_t kInt4ScalarFillElems = kScalarBlkTensorBytes * 2U;
constexpr uint32_t kInt4ScalarHalfStagingBytes = 256U;
constexpr uint32_t kInt4ScalarHalfStagingOffset = kScalarBlkTensorBytes / sizeof(uint16_t);

bool IsInt4ScalarBlkTensor(const Tensor &tensor) {
  return tensor.dtype == ge::DT_INT4;
}

uint32_t ScalarBlkTensorTBufBytes(const Tensor &tensor) {
  return IsInt4ScalarBlkTensor(tensor) ? kScalarBlkTensorBytes + kInt4ScalarHalfStagingBytes : kScalarBlkTensorBytes;
}

std::string ScalarBlkTensorHalfStagingName(const std::string &blk_tensor_name) {
  return blk_tensor_name + "_half";
}

// half 暂存区绑定到 tbuf 后半段；two-stage 路径声明与赋值分离，one-shot 路径合并为一条定义。
void EmitScalarBlkTensorHalfStaging(std::stringstream &ss, const std::string &tbuf_name,
                                    const std::string &blk_tensor_name, bool with_decl) {
  const std::string half_name = ScalarBlkTensorHalfStagingName(blk_tensor_name);
  ss << (with_decl ? "LocalTensor<half> " : "") << half_name << " = " << tbuf_name << ".Get<half>()["
     << kInt4ScalarHalfStagingOffset << "];" << std::endl;
}

// 块张量填充语句。声明与 tbuf 初始化由调用方负责，AllocAndInit 与 two-stage 的 Define/Assign 共用。
void EmitScalarBlkTensorFill(std::stringstream &ss, const Tensor &tensor, const std::string &blk_tensor_name,
                             const std::string &const_value) {
  if (IsInt4ScalarBlkTensor(tensor)) {
    const std::string half_name = ScalarBlkTensorHalfStagingName(blk_tensor_name);
    ss << "Duplicate(" << half_name << "[0], static_cast<half>(" << const_value << "), static_cast<uint64_t>("
       << kInt4ScalarFillElems << "));" << std::endl;
    ss << "AscendC::PipeBarrier<PIPE_V>();" << std::endl;
    ss << "CastExtend(" << blk_tensor_name << "[0], " << half_name << "[0], {" << kInt4ScalarFillElems
       << "}, {1}, {1});" << std::endl;
  } else {
    ss << "Duplicate(" << blk_tensor_name << "[0], static_cast<" << tensor.type << ">(" << const_value
       << "), static_cast<uint64_t>(32/"
       << "sizeof(" << tensor.type << "))" << Int64DupScratchArg(tensor.dtype) << ");" << std::endl;
  }
  ss << "AscendC::PipeBarrier<PIPE_V>();" << std::endl;
}

// 检查当前内核是否真的会生成 64 位整数 Duplicate，避免无用地申请片上内存。
bool NeedInt64DupScratchAlloc(const TPipe &tpipe) {
  for (const auto &id : tpipe.need_gen_blk_tensors) {
    const Tensor *tensor = tpipe.GetTensor(id);
    if (tensor != nullptr && NeedInt64DupScratch(tensor->dtype)) {
      return true;
    }
  }
  for (const auto &pair : tpipe.tensors) {
    const Tensor &tensor = pair.second;
    if (tensor.need_gen_get_value_of_ub_scalar && tensor.need_duplicate_value_of_ub_scalar &&
        NeedInt64DupScratch(tensor.dtype)) {
      return true;
    }
  }
  return false;
}

void RecordBmmInputPackApi(const ge::AscNodePtr &node, bool register_pack) {
  if (node->GetType() != "Load") {
    return;
  }
  try {
    const auto previous = CodegenApiParam::TryGetNodeApiParam(node);
    if (previous != nullptr && previous->api_name == "CvMaterializeBmmInput") {
      // Cloned candidates must not retain a packing feature after falling back.
      (void)CodegenApiParam::Register(node, nullptr);
    }
    if (!register_pack) {
      return;
    }
    const auto bytes = af::GetSizeByDataType(node->outputs[0].attr.dtype);
    if (bytes != sizeof(int16_t) && bytes != sizeof(int32_t)) {
      return;
    }
    for (const auto &consumer : node->GetOutDataNodes()) {
      const auto view = GetBmmInputView(std::dynamic_pointer_cast<ge::AscNode>(consumer));
      if (view == node && CanPackBmmInput(view)) {
        auto params = std::make_shared<CodegenApiParam>();
        params->api_name = "CvMaterializeBmmInput";
        int64_t n = 0;
        params->semantic_feature = view->outputs[0].attr.repeats.back().GetConstValue(n)
                                       ? ascgen_utils::template_semantic::kRegisterGather
                                       : ascgen_utils::template_semantic::kAdaptive;
        (void)CodegenApiParam::Register(node, params);
        return;
      }
    }
  } catch (...) {
    // Observation failure leaves the current input plan unavailable; solving is unchanged.
  }
}

struct QueCollection {
  std::unordered_map<ascir::QueId, af::Position> que_id_to_src_position;
  std::set<ascir::QueId> need_bind_que_id;
  std::map<ascir::QueId, bool> direct_gm_ques;
};

Status AllocateQues(TPipe &tpipe, const QueCollection &collection) {
  for (const auto &iter : collection.que_id_to_src_position) {
    if (tpipe.ques.count(iter.first) > 0UL) {
      continue;
    }
    std::string position;
    GE_CHK_STATUS_RET(PositionValue(iter.second, position),
                      "Codegen get position value failed, que_id=%ld, position=%d", iter.first,
                      static_cast<int32_t>(iter.second));
    const bool need_que_bind = collection.need_bind_que_id.count(iter.first) > 0UL;
    if (need_que_bind) {
      std::string dst_position;
      GE_CHK_STATUS_RET(PositionValue(af::Position::kPositionVecOut, dst_position),
                        "Codegen get position value failed for target position kPositionVecOut");
      const auto new_que = tpipe.ques.emplace(iter.first, TQue{iter.first, iter.second, position, dst_position});
      GE_CHK_BOOL_RET_STATUS(new_que.second, af::FAILED, "Codegen emplace que [%ld] failed", iter.first);
    } else {
      const auto new_que = tpipe.ques.emplace(iter.first, TQue{iter.first, iter.second, position});
      GE_CHK_BOOL_RET_STATUS(new_que.second, af::FAILED, "Codegen emplace que [%ld] failed", iter.first);
    }
    tpipe.ques.at(iter.first).skip_init_for_simt_direct_gm = collection.direct_gm_ques.at(iter.first);
  }
  for (auto &[id, que] : tpipe.ques) {
    if (id != tpipe.cube_output_que_id) {
      que.is_cv_ub_fusion = (tpipe.cv_fusion_type == ascir::CubeTemplateType::kUBFuse);
    }
  }
  return af::SUCCESS;
}

std::string GetTensorName(const ascir::TensorAttr &tensor) {
  const auto node = tensor.anchor.GetOwnerNodeBarePtr();
  if (node != nullptr && node->GetType() == ScalarData::Type) {
    return GenValidName(node->GetName());
  }
  if (af::ascir::AscTensorUtils::IsConstTensor(tensor)) {
    return "scalar_" + std::to_string(tensor.attr.mem.tensor_id);
  }
  if (tensor.attr.mem.alloc_type == af::AllocType::kAllocTypeGlobal) {
    return "global_" + std::to_string(tensor.attr.mem.tensor_id);
  }
  return "local_" + std::to_string(tensor.attr.mem.tensor_id);
}

Type GetTensorType(const ascir::TensorAttr &tensor, std::string &dtype_name) {
  if (af::ascir::AscTensorUtils::IsConstTensor(tensor)) {
    return Type(dtype_name);
  }
  if (tensor.attr.mem.alloc_type == af::AllocType::kAllocTypeGlobal) {
    return Tensor::GlobalTensorTypes(dtype_name);
  }
  return Tensor::LocalTensorTypes(dtype_name);
}

ascir::SizeExpr GetTensorElementCount(const ascir::TensorAttr &tensor) {
  ascir::SizeExpr size_expr = af::ops::One;
  for (const auto &axis_size : tensor.attr.repeats) {
    size_expr = af::sym::Mul(size_expr, axis_size).Simplify();
  }
  return size_expr;
}

bool IsSameTensorMemory(const ascir::TensorAttr &lhs, const ascir::TensorAttr &rhs) {
  if (lhs.attr.dtype != rhs.attr.dtype || lhs.attr.repeats.empty() || rhs.attr.repeats.empty()) {
    return false;
  }
  return GetTensorElementCount(lhs).Simplify() == GetTensorElementCount(rhs).Simplify();
}

std::string GetSingleWorkspaceName(const ascir::ImplGraph &graph) {
  std::string workspace_name;
  for (const auto &node : graph.GetAllNodes()) {
    if (!IsOps<Workspace>(node)) {
      continue;
    }
    if (!workspace_name.empty()) {
      return "";
    }
    workspace_name = node->GetName();
  }
  return workspace_name;
}

ascir::TensorId GetCommonBmmWorkspaceTensorId(const std::vector<ascir::ScheduleGroup> &groups) {
  ascir::TensorId result = af::kIdNone;
  for (const auto &group : groups) {
    for (const auto &graph : group.impl_graphs) {
      if (!ascgen_utils::IsCubeType(graph)) {
        continue;
      }
      if (!ascgen_utils::IsMatMulTypeWithBatch(graph)) {
        return af::kIdNone;
      }
      size_t cube_count = 0U;
      for (const auto &node : graph.GetAllNodes()) {
        cube_count += node->attr.api.compute_type == af::ComputeType::kComputeCube ? 1U : 0U;
      }
      if (cube_count != 1U) {
        return af::kIdNone;
      }
      const auto workspace_name = GetSingleWorkspaceName(graph);
      const auto workspace = graph.FindNode(workspace_name.c_str());
      if (workspace == nullptr || workspace->GetInDataNodesSize() != 1U ||
          workspace->outputs[0].attr.dtype != ge::DT_FLOAT) {
        return af::kIdNone;
      }
      const auto store = std::dynamic_pointer_cast<af::AscNode>(*workspace->GetInDataNodes().begin());
      if (store == nullptr || !IsOps<Store>(store) || store->GetInDataNodesSize() != 1U) {
        return af::kIdNone;
      }
      const auto cube = std::dynamic_pointer_cast<af::AscNode>(*store->GetInDataNodes().begin());
      if (cube == nullptr || cube->attr.api.compute_type != af::ComputeType::kComputeCube) {
        return af::kIdNone;
      }
      const auto id = workspace->outputs[0].attr.mem.tensor_id;
      if (result != af::kIdNone && result != id) {
        return af::kIdNone;
      }
      result = id;
    }
  }
  return result;
}

// Only positive products are admitted, so runtime byte counts can be checked
// before each multiplication. Unknown expressions keep the original copy.
bool CollectByteSizeFactors(af::Expression expr, std::vector<af::Expression> &factors) {
  if (!expr.IsValid()) {
    return false;
  }
  int64_t value = 0;
  if (expr.IsVariableExpr() || (expr.GetConstValue(value) && value > 0)) {
    factors.push_back(expr);
    return true;
  }
  const auto args = expr.GetArgs();
  if (args.size() < 2U) {
    return false;
  }
  auto product = af::ops::One;
  for (const auto &arg : args) {
    product = af::sym::Mul(product, arg);
  }
  if (product == expr) {
    for (const auto &arg : args) {
      if (!CollectByteSizeFactors(arg, factors)) {
        return false;
      }
    }
    return true;
  }
  int64_t exponent = 0;
  if (args.size() == 2U && args[1].GetConstValue(exponent) && exponent > 0 &&
      exponent <= std::numeric_limits<uint64_t>::digits && af::sym::Pow(args[0], args[1]) == expr) {
    for (int64_t i = 0; i < exponent; ++i) {
      if (!CollectByteSizeFactors(args[0], factors)) {
        return false;
      }
    }
    return true;
  }
  return false;
}

bool HasGmByteSpan(const ascir::TensorAttr &tensor, const af::Expression &bytes) {
  if (tensor.attr.repeats.empty() || tensor.attr.repeats.size() != tensor.attr.strides.size()) {
    return false;
  }
  auto span = af::ops::One;
  for (size_t i = 0U; i < tensor.attr.repeats.size(); ++i) {
    std::vector<af::Expression> factors;
    if (tensor.attr.strides[i] != af::ops::Zero && !CollectByteSizeFactors(tensor.attr.strides[i], factors)) {
      return false;
    }
    span = span + (tensor.attr.repeats[i] - af::ops::One) * tensor.attr.strides[i];
  }
  const auto dtype_bytes = af::GetSizeByDataType(tensor.attr.dtype);
  return dtype_bytes > 0 && (span * af::Symbol(dtype_bytes)).Simplify() == bytes.Simplify();
}

af::AscNodePtr CommonUnaryInput(const af::AscNodePtr &node) {
  if (node == nullptr || node->GetInDataNodesSize() != 1U || node->inputs().size() != 1U) {
    return nullptr;
  }
  return std::dynamic_pointer_cast<af::AscNode>(*node->GetInDataNodes().begin());
}

bool IsCommonMRowBroadcastDtype(ge::DataType dtype) {
  return dtype == af::DT_FLOAT16 || dtype == af::DT_BF16 || dtype == af::DT_FLOAT;
}

bool IsCommonMatmulWorkspace(const std::vector<ascir::ScheduleGroup> &groups, const std::string &workspace_name,
                             const af::Expression &columns, ge::DataType dtype) {
  for (const auto &group : groups) {
    for (const auto &graph : group.impl_graphs) {
      if (!ascgen_utils::IsCubeType(graph)) {
        continue;
      }
      const auto workspace = graph.FindNode(workspace_name.c_str());
      const auto store = CommonUnaryInput(workspace);
      const auto mm = CommonUnaryInput(store);
      if (workspace == nullptr || !IsOps<Workspace>(workspace) || store == nullptr || !IsOps<Store>(store) ||
          mm == nullptr || !IsOps<MatMul>(mm) || mm->outputs().size() != 1U) {
        return false;
      }
      const auto &output = mm->outputs[0].attr;
      return output.dtype == dtype && output.repeats.size() == 2U && output.repeats[0] == af::ops::One &&
             output.repeats[1] == columns;
    }
  }
  return false;
}

bool HasCommonMulVectorFunc(const ascir::ImplGraph &graph, const af::AscNodePtr &node, ge::DataType dtype) {
  if (node == nullptr || !IsOps<VectorFunc>(node) || node->inputs().size() != 2U || node->outputs().size() != 1U ||
      node->outputs[0].attr.dtype != dtype) {
    return false;
  }
  const auto *name = af::AttrUtils::GetStr(node->GetOpDescBarePtr(), "sub_graph_name");
  af::AscGraph subgraph("vf_subgraph");
  if (name == nullptr || graph.FindSubGraph(*name, subgraph) != af::SUCCESS) {
    return false;
  }
  size_t muls = 0U;
  for (const auto &op : subgraph.GetAllNodes()) {
    if (IsOps<Mul>(op)) {
      if (op->outputs().size() != 1U || op->outputs[0].attr.dtype != af::DT_FLOAT) {
        return false;
      }
      ++muls;
    } else if (!IsOps<Data>(op) && !IsOps<Load>(op) && !IsOps<Cast>(op) && !IsOps<Store>(op) && !IsOps<Output>(op)) {
      return false;
    }
  }
  return muls == 1U;
}

bool IsDedicatedCommonRowBuffer(const TPipe &pipe, const Tensor &tensor) {
  const auto it = pipe.bufs.find(tensor.buf_id);
  return tensor.alloc_type == af::AllocType::kAllocTypeBuffer && tensor.position == af::Position::kPositionVecCalc &&
         it != pipe.bufs.end() && it->second.not_merge_tensors.size() == 1U &&
         it->second.not_merge_tensors.count(tensor.id) == 1U && it->second.merge_scopes.empty() &&
         !it->second.tmp_buf_reuse;
}

CommonMRowBroadcast FindCommonMRowBroadcast(const ascir::ImplGraph &graph,
                                            const std::vector<ascir::ScheduleGroup> &groups, const TPipe &pipe) {
  const auto workspace_name = GetSingleWorkspaceName(graph);
  if (workspace_name.empty()) {
    return {};
  }
  for (const auto &node : graph.GetAllNodes()) {
    if (!IsOps<Broadcast>(node) || node->outputs().size() != 1U) {
      continue;
    }
    const auto source = CommonUnaryInput(node);
    if (source == nullptr || source->outputs().size() != 1U || source->GetOutDataNodesSize() != 1U) {
      continue;
    }
    const bool has_cast = IsOps<Cast>(source);
    const auto load = has_cast ? CommonUnaryInput(source) : source;
    const auto workspace = CommonUnaryInput(load);
    if (load == nullptr || !IsOps<Load>(load) || load->outputs().size() != 1U || workspace == nullptr ||
        workspace->GetName() != workspace_name) {
      continue;
    }
    const auto dtype = load->outputs[0].attr.dtype;
    // Narrow MatMul outputs keep their existing promotion to FP32. A native
    // FP32 source can feed the broadcast directly when its buffer is persistent.
    if (!IsCommonMRowBroadcastDtype(dtype) || (!has_cast && dtype != af::DT_FLOAT)) {
      continue;
    }
    const auto &out = node->outputs[0];
    const auto users = out.anchor.GetPeerInDataAnchors();
    if (users.size() != 1U) {
      continue;
    }
    const auto vf = std::dynamic_pointer_cast<af::AscNode>(users.at(0)->GetOwnerNode());
    const auto x_it = pipe.tensors.find(source->outputs[0].attr.mem.tensor_id);
    const auto y_it = pipe.tensors.find(out.attr.mem.tensor_id);
    if (x_it == pipe.tensors.end() || y_it == pipe.tensors.end()) {
      continue;
    }
    const auto &x = x_it->second;
    const auto &y = y_it->second;
    int64_t columns = 0;
    if (x.dtype != af::DT_FLOAT || y.dtype != af::DT_FLOAT || x.is_ub_scalar || y.is_ub_scalar ||
        !IsDedicatedCommonRowBuffer(pipe, x) || !IsDedicatedCommonRowBuffer(pipe, y) || x.buf_id == y.buf_id ||
        x.vectorized_axis.size() != 2U || y.vectorized_axis.size() != 2U ||
        x.vectorized_axis.back() != y.vectorized_axis.back() || x.vectorized_axis_pos.size() != 2U ||
        x.vectorized_axis_pos[1] >= x.axis_size.size() || x.vectorized_axis_pos[0] >= x.axis_size.size() ||
        y.vectorized_axis_pos.size() != 2U || y.vectorized_axis_pos[1] >= y.axis_size.size() ||
        y.vectorized_axis_pos[0] >= y.axis_size.size() || x.vectorized_strides.size() != 2U ||
        x.vectorized_strides[1] != af::ops::One || y.vectorized_strides.size() != 2U ||
        y.vectorized_strides[1] != af::ops::One || !y.vectorized_strides[0].GetConstValue(columns) || columns <= 1 ||
        x.axis_size[x.vectorized_axis_pos[0]] != af::ops::One ||
        x.axis_size[x.vectorized_axis_pos[1]] != af::Symbol(columns) ||
        y.axis_size[y.vectorized_axis_pos[1]] != af::Symbol(columns) ||
        y.axis_size[y.vectorized_axis_pos[0]] == af::ops::One || !HasCommonMulVectorFunc(graph, vf, dtype) ||
        !IsCommonMatmulWorkspace(groups, workspace_name, af::Symbol(columns), dtype)) {
      continue;
    }
    const auto column_axis = pipe.tiler.axis_map.find(y.vectorized_axis.back());
    if (column_axis == pipe.tiler.axis_map.end() || column_axis->second.type != ascir::Axis::Type::kAxisTypeOriginal) {
      continue;
    }
    int32_t depth = 0;
    const auto &schedule = node->attr.sched;
    if (LoopAxisDistance({}, schedule.axis, schedule.loop_axis, depth) != af::SUCCESS || depth < 0 ||
        static_cast<size_t>(depth) > schedule.axis.size()) {
      continue;
    }
    const std::vector<ascir::AxisId> outer_axes(schedule.axis.begin(), schedule.axis.begin() + depth);
    if (pipe.tiler.TensorVectorizedOffset(outer_axes, x) != "0" ||
        pipe.tiler.TensorVectorizedOffset(outer_axes, y) != "0") {
      continue;
    }
    GELOGI("COMMON M broadcast row view candidate, graph=%s, node=%s, columns=%ld", graph.GetName().c_str(),
           node->GetNamePtr(), columns);
    return {y.id, columns};
  }
  return {};
}

std::string FindCommonCopyOutput(const ascir::ImplGraph &graph, const std::string &workspace_name,
                                 std::set<std::pair<std::string, std::string>> &copy_stores) {
  std::string result;
  for (const auto &output : graph.GetAllNodes()) {
    if (!IsOps<Output>(output) || output->GetInDataNodesSize() != 1U) {
      continue;
    }
    const auto store = std::dynamic_pointer_cast<af::AscNode>(*output->GetInDataNodes().begin());
    if (store == nullptr || !IsOps<Store>(store) || store->GetInDataNodesSize() != 1U ||
        store->GetOutDataNodesSize() != 1U) {
      continue;
    }
    const auto load = std::dynamic_pointer_cast<af::AscNode>(*store->GetInDataNodes().begin());
    if (load == nullptr || !IsOps<Load>(load) || load->GetInDataNodesSize() != 1U ||
        (*load->GetInDataNodes().begin())->GetName() != workspace_name ||
        load->outputs[0].attr.dtype != store->outputs[0].attr.dtype ||
        load->outputs[0].attr.axis != store->outputs[0].attr.axis ||
        load->outputs[0].attr.repeats != store->outputs[0].attr.repeats ||
        load->outputs[0].attr.strides != store->outputs[0].attr.strides) {
      continue;
    }
    af::Expression offset = af::ops::Zero;
    af::Expression load_offset = af::ops::Zero;
    (void)store->attr.ir_attr->GetAttrValue("offset", offset);
    (void)load->attr.ir_attr->GetAttrValue("offset", load_offset);
    if (offset != af::ops::Zero || load_offset != af::ops::Zero || !result.empty()) {
      return "";
    }
    result = GenValidName(output->GetName());
    copy_stores.emplace(graph.GetName(), store->GetName());
  }
  return result;
}

bool ValidateCommonIoViews(const ascir::FusedScheduledResult &fused, const ascir::ImplGraph &graph) {
  for (const auto &node : graph.GetAllNodes()) {
    if (node->GetInControlNodesSize() != 0U || node->GetOutControlNodesSize() != 0U) {
      return false;
    }
    if (!IsOps<Data>(node) && !IsOps<Output>(node)) {
      continue;
    }
    int64_t index = -1;
    if (node->attr.ir_attr->GetAttrValue("index", index) != af::GRAPH_SUCCESS || index < 0) {
      return false;
    }
    const auto &sizes = IsOps<Data>(node) ? fused.gm_tensor_sizes.input_sizes : fused.gm_tensor_sizes.output_sizes;
    if (static_cast<size_t>(index) >= sizes.size() ||
        !HasGmByteSpan(IsOps<Data>(node) ? node->outputs[0] : node->inputs[0], sizes[index])) {
      return false;
    }
  }
  return true;
}

bool IsDenseCommonView(const ascir::TensorAttr &tensor) {
  if (tensor.attr.axis.empty() || tensor.attr.axis.size() != tensor.attr.repeats.size() ||
      tensor.attr.repeats.size() != tensor.attr.strides.size() ||
      std::set<int64_t>(tensor.attr.axis.begin(), tensor.attr.axis.end()).size() != tensor.attr.axis.size()) {
    return false;
  }
  auto stride = af::ops::One;
  for (size_t i = tensor.attr.repeats.size(); i > 0U; --i) {
    const auto &repeat = tensor.attr.repeats[i - 1U];
    std::vector<af::Expression> factors;
    // Tiled repeats can contain divisions at any position. Prove density from
    // the positive strides and their recurrence; validate the full GM span too.
    const auto &actual_stride = tensor.attr.strides[i - 1U];
    if (!repeat.IsValid() || (actual_stride != af::ops::Zero && !CollectByteSizeFactors(actual_stride, factors)) ||
        (repeat != af::ops::One && tensor.attr.strides[i - 1U].Simplify() != stride.Simplify())) {
      return false;
    }
    stride = stride * repeat;
  }
  return true;
}

bool HasDataDependency(const af::NodePtr &node, const af::NodePtr &source) {
  std::vector<af::NodePtr> pending{node};
  std::unordered_set<af::NodePtr> visited;
  while (!pending.empty()) {
    const auto current = pending.back();
    pending.pop_back();
    if (current == source) {
      return true;
    }
    if (visited.insert(current).second) {
      for (const auto &input : current->GetInDataNodes()) {
        pending.push_back(input);
      }
    }
  }
  return false;
}

bool CanReuseCommonVectorOutput(const af::AscNodePtr &load, const af::AscNodePtr &store) {
  if (store == nullptr || !IsOps<Store>(store) || store->GetInDataNodesSize() != 1U ||
      store->GetOutDataNodesSize() != 1U || load->attr.sched.axis.empty() ||
      load->attr.sched.axis != store->attr.sched.axis || load->attr.sched.loop_axis != store->attr.sched.loop_axis ||
      load->attr.sched.exec_condition != af::ExecuteCondition::kNoCache ||
      store->attr.sched.exec_condition != af::ExecuteCondition::kNoCache) {
    return false;
  }
  const auto &reader = load->outputs[0].attr;
  const auto &writer = store->outputs[0].attr;
  af::Expression offset = af::ops::Zero;
  (void)store->attr.ir_attr->GetAttrValue("offset", offset);
  // One dense Load per tile, followed by a dependent Store to exactly that tile:
  // no core or later iteration can still need the GM elements being overwritten.
  return offset == af::ops::Zero && reader.dtype == writer.dtype && reader.axis == writer.axis &&
         reader.repeats == writer.repeats && reader.strides == writer.strides && HasDataDependency(store, load);
}

std::string FindCommonVectorOutput(const ascir::FusedScheduledResult &fused, const ascir::ImplGraph &graph,
                                   const std::string &workspace_name) {
  const auto workspace = graph.FindNode(workspace_name.c_str());
  if (workspace == nullptr || workspace->GetOutDataNodesSize() != 1U) {
    return "";
  }
  const auto load = std::dynamic_pointer_cast<af::AscNode>(*workspace->GetOutDataNodes().begin());
  if (load == nullptr || !IsOps<Load>(load) || !IsDenseCommonView(load->outputs[0])) {
    return "";
  }
  // Keep the existing copy-elimination proof authoritative when a direct copy
  // exists, including its rejected layouts and multiple-consumer cases.
  for (const auto &consumer : load->GetOutDataNodes()) {
    if (consumer->GetType() == Store::Type) {
      return "";
    }
  }
  for (const auto &fused_output : fused.output_nodes) {
    const auto output = graph.FindNode(fused_output->GetName().c_str());
    if (output != nullptr && IsOps<Output>(output) && output->GetInDataNodesSize() == 1U &&
        CanReuseCommonVectorOutput(load, std::dynamic_pointer_cast<af::AscNode>(*output->GetInDataNodes().begin()))) {
      return GenValidName(output->GetName());
    }
  }
  return "";
}

bool CollectCommonOutputReuse(const ascir::FusedScheduledResult &fused, const ascir::ScheduledResult &scheduled,
                              const std::string &workspace_name, CommonOutputReusePlan &plan) {
  size_t cube_groups = 0U;
  for (const auto &group : scheduled.schedule_groups) {
    if (group.impl_graphs.empty()) {
      return false;
    }
    const bool cube_group = ascgen_utils::IsCubeType(group.impl_graphs[0]);
    cube_groups += cube_group ? 1U : 0U;
    if (cube_group && group.impl_graphs.size() != 1U) {
      return false;
    }
    for (const auto &graph : group.impl_graphs) {
      if (ascgen_utils::IsCubeType(graph) != cube_group || GetSingleWorkspaceName(graph) != workspace_name ||
          !ValidateCommonIoViews(fused, graph)) {
        return false;
      }
      if (!cube_group) {
        auto output_name = FindCommonCopyOutput(graph, workspace_name, plan.copy_stores);
        const bool reuses_vector_output = output_name.empty();
        if (reuses_vector_output) {
          output_name = FindCommonVectorOutput(fused, graph, workspace_name);
        }
        if (output_name.empty() || (!plan.output_name.empty() && (plan.output_name != output_name ||
                                                                  plan.reuses_vector_output != reuses_vector_output))) {
          return false;
        }
        plan.output_name = output_name;
        plan.reuses_vector_output = reuses_vector_output;
        plan.vector_impl_names.insert(graph.GetName());
      }
    }
  }
  return cube_groups == 1U && !plan.output_name.empty();
}

bool HasFullCommonMmWriter(const ascir::ImplGraph &graph, const af::AscNodePtr &workspace,
                           const af::Expression &bytes) {
  size_t cube_count = 0U;
  for (const auto &node : graph.GetAllNodes()) {
    cube_count += node->attr.api.compute_type == af::ComputeType::kComputeCube ? 1U : 0U;
  }
  if (cube_count != 1U || workspace->GetInDataNodesSize() != 1U) {
    return false;
  }
  const auto store = std::dynamic_pointer_cast<af::AscNode>(*workspace->GetInDataNodes().begin());
  if (store == nullptr || !IsOps<Store>(store) || store->GetInDataNodesSize() != 1U ||
      !HasGmByteSpan(store->outputs[0], bytes)) {
    return false;
  }
  af::Expression offset = af::ops::Zero;
  (void)store->attr.ir_attr->GetAttrValue("offset", offset);
  const auto mm = std::dynamic_pointer_cast<af::AscNode>(*store->GetInDataNodes().begin());
  return offset == af::ops::Zero && mm != nullptr && mm->attr.api.compute_type == af::ComputeType::kComputeCube &&
         (mm->GetType() == kMatMul || mm->GetType() == kMatMulBias || mm->GetType() == kBatchMatMul ||
          mm->GetType() == kBatchMatMulBias);
}

bool HasFullCommonWorkspaceReaders(const af::AscNodePtr &workspace, const af::Expression &bytes) {
  size_t loads = 0U;
  for (const auto &node : workspace->GetOutDataNodes()) {
    const auto load = std::dynamic_pointer_cast<af::AscNode>(node);
    af::Expression offset = af::ops::Zero;
    if (load == nullptr || !IsOps<Load>(load) || load->GetInDataNodesSize() != 1U ||
        !HasGmByteSpan(load->outputs[0], bytes)) {
      return false;
    }
    (void)load->attr.ir_attr->GetAttrValue("offset", offset);
    if (offset != af::ops::Zero) {
      return false;
    }
    ++loads;
  }
  return loads != 0U;
}

bool ValidateCommonWorkspaceViews(const ascir::FusedScheduledResult &fused, const ascir::ScheduledResult &scheduled,
                                  const std::string &workspace_name, const CommonOutputReusePlan &plan) {
  const auto output = std::find_if(fused.output_nodes.begin(), fused.output_nodes.end(),
                                   [&](const auto &node) { return GenValidName(node->GetName()) == plan.output_name; });
  if (output == fused.output_nodes.end()) {
    return false;
  }
  const auto &bytes = fused.gm_tensor_sizes.output_sizes[std::distance(fused.output_nodes.begin(), output)];
  for (const auto &group : scheduled.schedule_groups) {
    for (const auto &graph : group.impl_graphs) {
      const auto workspace = graph.FindNode(workspace_name.c_str());
      if (workspace == nullptr || workspace->outputs[0].attr.mem.tensor_id != plan.workspace_id ||
          workspace->outputs[0].attr.dtype != (*output)->inputs[0].attr.dtype || plan.workspace_id == af::kIdNone) {
        return false;
      }
      // Workspace boundary nodes have no shape; check the actual writer and every reader.
      if (ascgen_utils::IsCubeType(graph) ? !HasFullCommonMmWriter(graph, workspace, bytes)
                                          : !HasFullCommonWorkspaceReaders(workspace, bytes)) {
        return false;
      }
    }
  }
  return true;
}

bool CollectCommonBufferSizes(const ascir::FusedScheduledResult &fused, CommonOutputReusePlan &plan) {
  const auto shape_vars = GetFrontendShapeVars(fused);
  auto append_size = [&](const std::string &name, const af::Expression &size) {
    std::vector<af::Expression> factors;
    if (!CollectByteSizeFactors(size, factors)) {
      return false;
    }
    for (const auto &factor : factors) {
      if (factor.IsVariableExpr() && std::find(shape_vars.begin(), shape_vars.end(), factor) == shape_vars.end()) {
        return false;
      }
    }
    plan.buffer_sizes.emplace_back(name, std::move(factors));
    return true;
  };
  for (size_t i = 0U; i < fused.output_nodes.size(); ++i) {
    if (!append_size(GenValidName(fused.output_nodes[i]->GetName()), fused.gm_tensor_sizes.output_sizes[i])) {
      return false;
    }
  }
  for (size_t i = 0U; i < fused.input_nodes.size(); ++i) {
    if (!IsOps<ScalarData>(fused.input_nodes[i]) &&
        !append_size(GenValidName(fused.input_nodes[i]->GetName()), fused.gm_tensor_sizes.input_sizes[i])) {
      return false;
    }
  }
  return true;
}

bool HasFlatCommonTiling(const ascir::FusedScheduledResult &fused) {
  if (fused.node_idx_to_scheduled_results.size() != 1U) {
    return false;
  }
  size_t common = 0U;
  size_t ub = 0U;
  for (const auto &result : fused.node_idx_to_scheduled_results[0]) {
    common += result.cube_type == ascir::CubeTemplateType::kCommon ? 1U : 0U;
    ub += result.cube_type == ascir::CubeTemplateType::kUBFuse ? 1U : 0U;
  }
  return common == 1U && ub <= 1U && common + ub == fused.node_idx_to_scheduled_results[0].size();
}

bool GetSingleConsumerByTensorId(const ascir::ImplGraph &graph, ascir::TensorId tensor_id, af::AscNodePtr &consumer) {
  size_t consumer_count = 0UL;
  for (const auto &node : graph.GetAllNodes()) {
    if (IsOps<Workspace>(node)) {
      continue;
    }
    for (const auto &input : node->inputs()) {
      if (input->attr.mem.tensor_id != tensor_id) {
        continue;
      }
      consumer = node;
      ++consumer_count;
    }
  }
  return consumer_count == 1UL && consumer != nullptr;
}

std::string GetWorkspacePathOutputName(const ascir::ImplGraph &graph, const std::string &workspace_name) {
  const auto workspace_node = graph.FindNode(workspace_name.c_str());
  if (workspace_node == nullptr || !IsOps<Workspace>(workspace_node) || workspace_node->outputs().size() != 1UL) {
    return "";
  }

  const ascir::TensorAttr *workspace_tensor = nullptr;
  auto tensor_id = workspace_node->outputs[0].attr.mem.tensor_id;
  size_t max_depth = 0UL;
  for (const auto &node : graph.GetAllNodes()) {
    (void)node;
    ++max_depth;
  }
  for (size_t depth = 0UL; depth < max_depth; ++depth) {
    af::AscNodePtr consumer;
    if (!GetSingleConsumerByTensorId(graph, tensor_id, consumer)) {
      return "";
    }
    if (IsOps<Output>(consumer)) {
      if (consumer->inputs().size() != 1UL) {
        return "";
      }
      if (workspace_tensor == nullptr || !IsSameTensorMemory(*workspace_tensor, *consumer->inputs()[0])) {
        return "";
      }
      return GenValidName(consumer->GetName());
    }
    if (consumer->outputs().size() != 1UL) {
      return "";
    }
    if (workspace_tensor == nullptr) {
      workspace_tensor = consumer->outputs()[0];
    }
    tensor_id = consumer->outputs()[0]->attr.mem.tensor_id;
  }
  return "";
}

std::string GetVectorGroupWorkspaceOutputName(const ascir::ScheduleGroup &schedule_group,
                                              const std::string &workspace_name) {
  std::string output_name;
  for (const auto &impl_graph : schedule_group.impl_graphs) {
    if (ascgen_utils::IsCubeType(impl_graph)) {
      return "";
    }
    if (GetSingleWorkspaceName(impl_graph) != workspace_name) {
      return "";
    }

    // vector读取外部输入时, 输出buffer可能与该输入复用, 复用会覆盖输入, 故禁用
    for (const auto &node : impl_graph.GetAllNodes()) {
      if (IsOps<Data>(node)) {
        return "";
      }
    }

    const auto current_output_name = GetWorkspacePathOutputName(impl_graph, workspace_name);
    if (current_output_name.empty() || (!output_name.empty() && output_name != current_output_name)) {
      return "";
    }
    output_name = current_output_name;
  }
  return output_name;
}

bool UpdateCommonCvReuseOutputName(const std::string &current_output_name, std::string &output_name) {
  if (current_output_name.empty()) {
    return true;
  }
  if (!output_name.empty() && output_name != current_output_name) {
    return false;
  }
  output_name = current_output_name;
  return true;
}

std::string GetCommonCvCubeReuseOutputName(const std::vector<ascir::ScheduleGroup> &schedule_groups,
                                           size_t group_index) {
  if (group_index >= schedule_groups.size() || schedule_groups[group_index].impl_graphs.size() != 1UL ||
      !ascgen_utils::IsCubeType(schedule_groups[group_index].impl_graphs[0])) {
    return "";
  }
  const auto workspace_name = GetSingleWorkspaceName(schedule_groups[group_index].impl_graphs[0]);
  if (workspace_name.empty()) {
    return "";
  }
  std::string output_name;
  for (size_t i = 0UL; i < schedule_groups.size(); ++i) {
    if (i == group_index) {
      continue;
    }
    const auto current_output_name = GetVectorGroupWorkspaceOutputName(schedule_groups[i], workspace_name);
    if (!UpdateCommonCvReuseOutputName(current_output_name, output_name)) {
      return "";
    }
  }
  return output_name;
}

std::string GetCommonCvVectorReuseOutputName(const std::vector<ascir::ScheduleGroup> &schedule_groups,
                                             size_t group_index) {
  if (group_index >= schedule_groups.size()) {
    return "";
  }
  std::string output_name;
  for (size_t i = 0UL; i < schedule_groups.size(); ++i) {
    if (i == group_index) {
      continue;
    }
    if (schedule_groups[i].impl_graphs.size() != 1UL || !ascgen_utils::IsCubeType(schedule_groups[i].impl_graphs[0])) {
      continue;
    }
    const auto workspace_name = GetSingleWorkspaceName(schedule_groups[i].impl_graphs[0]);
    if (workspace_name.empty()) {
      continue;
    }
    const auto current_output_name = GetVectorGroupWorkspaceOutputName(schedule_groups[group_index], workspace_name);
    if (!UpdateCommonCvReuseOutputName(current_output_name, output_name)) {
      return "";
    }
  }
  return output_name;
}

void AppendCommonCvVectorTilingFuncCall(const Kernel &kernel, const ascir::FusedScheduledResult &fused_schedule_result,
                                        const CodegenConfig &config, const std::string &graph_name, size_t index,
                                        bool enable_group_parallel, std::stringstream &res_ss,
                                        const std::string &workspace_arg_override = "") {
  if (config.is_inductor) {
    if (IsStaticSchedResult(fused_schedule_result)) {
      res_ss << "#ifdef INDUCTOR_CONST_TILING_DATA" << std::endl;
      res_ss << kernel.GenTilingFuncCall(graph_name, "kConstTilingData.tiling_data", index, enable_group_parallel,
                                         false, "kConstTilingData.tiling_data", workspace_arg_override)
             << std::endl;
      res_ss << "#else" << std::endl;
      res_ss << kernel.GenTilingFuncCall(graph_name, "t.tiling_data", index, enable_group_parallel, false,
                                         "t.tiling_data", workspace_arg_override)
             << std::endl;
      res_ss << "#endif" << std::endl;
    } else {
      res_ss << kernel.GenTilingFuncCall(graph_name, "t.tiling_data", index, enable_group_parallel, false,
                                         "t.tiling_data", workspace_arg_override)
             << std::endl;
    }
  } else {
    res_ss << kernel.GenTilingFuncCall(graph_name, "t", index, enable_group_parallel, false, "t",
                                       workspace_arg_override)
           << std::endl;
  }
}

void AppendInductorKernelTaskType(const ascir::FusedScheduledResult &fused_schedule_result,
                                  const std::string &kernel_task_type, std::stringstream &ss1) {
  if (ascgen_utils::IsCubeFusedScheduled(fused_schedule_result) && !IsConv2DFusedScheduled(fused_schedule_result)) {
    if (FindInductorFixpipeReluCube(fused_schedule_result).impl != nullptr) {
      ss1 << "    if constexpr (FUSION_MODE == 2) {\n"
             "      KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);\n"
             "    } else ";
    } else {
      ss1 << "    ";
    }
    ss1 << "if constexpr (MIX_MODE == 2) {" << std::endl;
    ss1 << "      KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);" << std::endl;
    if (ascgen_utils::IsJustCubeFixpip(fused_schedule_result)) {
      ss1 << "    } else if constexpr (MIX_MODE == 1) {\n"
             "      KERNEL_TASK_TYPE_DEFAULT("
          << GetMixedCvKernelTaskType(false) << ");\n";
    }
    ss1 << "    } else {" << std::endl;
    ss1 << "      KERNEL_TASK_TYPE_DEFAULT(" << kernel_task_type << ");" << std::endl;
    ss1 << "    }" << std::endl;
  } else {
    ss1 << "    KERNEL_TASK_TYPE_DEFAULT(" << kernel_task_type << ");" << std::endl;
  }
}

Status AppendKernelFuncPrologueByTilingKey(const ascir::FusedScheduledResult &fused_schedule_result,
                                           std::stringstream &ss, std::stringstream &ss1, bool use_list_tensor,
                                           const CodegenConfig &config, const std::string &kernel_task_type,
                                           bool &finished) {
  finished = false;
  std::string graph_name = GenValidName(fused_schedule_result.fused_graph_name.GetString());
  // rtLaunch：核型标注上移至 extern "C" 分派入口级（MIX/AIV 按入口拆分）。
  bool launch_decouple = false;
  if (config.is_inductor) {
    bool unused_is_batch = false;
    launch_decouple =
        ascgen_utils::IsCubeFusedScheduled(fused_schedule_result) && !IsConv2DFusedScheduled(fused_schedule_result) &&
        ascgen_utils::IsLaunchDecoupleCvVariantEnabled(fused_schedule_result, unused_is_batch, config.launch_decouple);
  }
  ss1 << Kernel::KernelFuncDeclare(graph_name, fused_schedule_result, use_list_tensor, config.is_inductor,
                                   IsConv2DFusedScheduled(fused_schedule_result), launch_decouple)
      << " {" << std::endl;
  // 纯 vector kernel 在分核架构上仍会编译/启动 cube pass，cube 核无 V pipe 且不执行
  // vector 代码，入口对 AIC 直接返回，避免 vector 专用指令流入 cube pass。
  // g_coreType 为编译期常量：cube pass 恒为 AIC，编译器实测会将其后不可达代码 DCE。
  if (kernel_task_type == kKernelTaskTypeAIVOnly || kernel_task_type == kKernelTaskTypeMixAIVOneZero) {
    ss1 << "    if (g_coreType == AIC) { return; }" << std::endl;
  }
  if (config.is_inductor) {
    if (launch_decouple) {
      return af::SUCCESS;
    }
    AppendInductorKernelTaskType(fused_schedule_result, kernel_task_type, ss1);
    return af::SUCCESS;
  }
  if (!ascgen_utils::IsCubeFusedScheduled(fused_schedule_result)) {
    ss1 << "  REGISTER_TILING_DEFAULT(" << "AutofuseTilingData);" << std::endl;
    if (IsEmptyTensorSence(fused_schedule_result)) {
      ss1 << std::endl << "}" << std::endl;
      ss << ss1.str();
      finished = true;
    } else {
      ss1 << "  GET_TILING_DATA(t, gm_tiling_data);" << std::endl;
      if (UseVvWorkspaceBase(fused_schedule_result)) {
        // compile_op passes a shifted pointer. CPU simulation already receives the allocation base.
        ss1 << "#if defined(AUTO_FUSE_DEVICE) && !defined(ASCENDC_CPU_DEBUG)\n"
               "  workspace = GetSysWorkSpacePtr();\n"
               "#endif\n";
      }
    }
  } else if (ascgen_utils::IsCubeCommonFusedScheduled(fused_schedule_result)) {
    // cv 兜底模板需要在具体cube实现前先引入含有模板宏定义的头文件防止核类型启动错误
    ss << "#ifndef INDUCTOR_CV_FUSION" << std::endl;
    ss << "#include \"autofuse_cube_tiling_data.h\"" << std::endl;
    ss << "#endif" << std::endl;
  }
  return af::SUCCESS;
}
}  // namespace

std::ostream &operator<<(std::ostream &os, const Code &obj) {
  return os << obj.Str();
}

Type::Type(const string &type_name) : name(type_name) {}

std::string Type::Str() const {
  return name;
}

Variable::Variable(const Type &var_type, const string &var_name) : type(var_type), name(var_name) {}

std::string Variable::Str() const {
  return name;
}

std::string Variable::AsArg() const {
  stringstream ss;
  ss << this->type << " " << this->name;
  return ss.str();
}

std::string Variable::Define(std::string &&init, bool define_const) const {
  std::stringstream ss;
  if (define_const) {
    ss << "const ";
  }

  if (init.empty()) {
    ss << type << " " << name << ";";
  } else {
    ss << type << " " << name << " = " << std::move(init) << ";";
  }
  return ss.str();
}

std::string Variable::Assign(std::string &value) const {
  std::stringstream ss;
  ss << name << " = " << value << ";";
  return ss.str();
}

Axis::Axis(const ascir::Axis &axis)
    : ascir::Axis(axis),
      Variable(kIntT, axis.name),
      loop_size(Variable(kInt64T, axis.name + "_loop_size")),
      elem_size(axis.name + "_elem_size"),
      actual_size(axis.name + "_actual_size"),
      axis_size(axis.name + "_axis_size"),
      tail_size(axis.name + "_tail_size"),
      size_expr(af::Symbol(axis.size.Str().get())) {}

Status Tensor::DtypeName(ge::DataType dtype, std::string &dtype_name) {
  static const std::string kTypeNames[] = {
      [ge::DT_FLOAT] = "float",     [ge::DT_FLOAT16] = "half",    [ge::DT_INT8] = "int8_t",
      [ge::DT_INT32] = "int32_t",   [ge::DT_UINT8] = "uint8_t",   "",
      [ge::DT_INT16] = "int16_t",   [ge::DT_UINT16] = "uint16_t", [ge::DT_UINT32] = "uint32_t",
      [ge::DT_INT64] = "int64_t",   [ge::DT_UINT64] = "uint64_t", [ge::DT_DOUBLE] = "",
      [ge::DT_BOOL] = "bool",       [ge::DT_STRING] = "",         [ge::DT_DUAL_SUB_INT8] = "",
      [ge::DT_DUAL_SUB_UINT8] = "", [ge::DT_COMPLEX64] = "",      [ge::DT_COMPLEX128] = "",
      [ge::DT_QINT8] = "",          [ge::DT_QINT16] = "",         [ge::DT_QINT32] = "",
      [ge::DT_QUINT8] = "",         [ge::DT_QUINT16] = "",        [ge::DT_RESOURCE] = "",
      [ge::DT_STRING_REF] = "",     [ge::DT_DUAL] = "",           [ge::DT_VARIANT] = "",
      [ge::DT_BF16] = "bfloat16_t", [ge::DT_UNDEFINED] = "",      [ge::DT_INT4] = "int4x2_t",
      [ge::DT_UINT1] = "",          [ge::DT_INT2] = "",           [ge::DT_UINT2] = "",
      [ge::DT_COMPLEX32] = "",
  };
  GE_CHK_BOOL_RET_STATUS((dtype < (sizeof(kTypeNames) / sizeof(kTypeNames[0])) && kTypeNames[dtype] != ""), af::FAILED,
                         "Codegen unsupported data type:%d", static_cast<int32_t>(dtype));
  dtype_name = kTypeNames[dtype];
  return af::SUCCESS;
}

const Type Tensor::GlobalTensorTypes(std::string &dtype_name) {
  return Type("GlobalTensor<" + dtype_name + ">");
}

const Type Tensor::LocalTensorTypes(std::string &dtype_name) {
  return Type("LocalTensor<" + dtype_name + ">");
}

Tensor::Tensor(const ascir::TensorAttr &tensor, std::string &dtype_name, const std::string &tensor_name)
    : Variable(GetTensorType(tensor, dtype_name), GetTensorName(tensor)),
      id(tensor.attr.mem.tensor_id),
      reuse_id(tensor.attr.mem.reuse_id),
      dtype(tensor.attr.dtype),
      alloc_type(tensor.attr.mem.alloc_type),
      position(tensor.attr.mem.position),
      axis(tensor.attr.axis),
      axis_size(tensor.attr.repeats),
      axis_strides(tensor.attr.strides),
      vectorized_axis(tensor.attr.vectorized_axis),
      vectorized_strides(tensor.attr.vectorized_strides),
      que_id(tensor.attr.que.id),
      buf_id(tensor.attr.buf.id),
      size(this->name + "_size"),
      actual_size(this->name + "_actual_size"),
      que_depth(this->name + "_que_depth"),
      que_buf_num(this->name + "_que_buf_num"),
      que_share_offset("q" + std::to_string(tensor.attr.que.id) + "_reuse" + std::to_string(tensor.attr.mem.reuse_id) +
                       "_offset"),
      const_value(""),
      const_value_expr(af::Symbol(0)),
      que_depth_value(tensor.attr.que.depth),
      que_buf_num_value(tensor.attr.que.buf_num),
      merge_scope(tensor.attr.opt.merge_scope),
      is_constant(af::ascir::AscTensorUtils::IsConstTensor(tensor)),
      ub_scalar_name(this->name + "_ub_scalar") {
  (void)tensor_name;
}

Tensor::Tensor(const ascir::TensorAttr &tensor, std::string &dtype_name, const ascir::SizeExpr &value,
               const std::string &tensor_name)
    : Tensor(tensor, dtype_name, tensor_name) {
  this->const_value_expr = value;
  this->is_constant = true;
}

Tensor::Tensor(const std::string &value, const ascir::TensorAttr &tensor, std::string &dtype_name,
               const std::string &tensor_name)
    : Tensor(tensor, dtype_name, tensor_name) {
  this->const_value = value;
  this->is_constant = true;
}

Status Tensor::Init() {
  for (auto vec_axis : this->vectorized_axis) {
    auto pos = std::find(this->axis.begin(), this->axis.end(), vec_axis);
    GE_ASSERT_TRUE((pos != this->axis.end()), "Codegen vectorized axis[%ld] not found", vec_axis);
    this->vectorized_axis_pos.push_back(pos - this->axis.begin());
  }

  // repeats 大于0的时候, 先初始化is_ub_scalar为true, 如有有其一repeate不是One, 则赋值为false, 认为不是ub_scalar场景
  is_ub_scalar = (this->axis_size.size() > 0U);
  for (auto &repeate : this->axis_size) {
    if (repeate != One) {
      is_ub_scalar = false;
      break;
    }
  }

  GELOGD("t_name:%s, axis_id:%s, size:%s, strides:%s, v_axis_id:%s, v_axis_pos:%s, v_strides:%s, is_ub_scalar:%d",
         name.c_str(), VectorToStr(this->axis).c_str(), VectorToStr(this->axis_size).c_str(),
         VectorToStr(this->axis_strides).c_str(), VectorToStr(this->vectorized_axis).c_str(),
         VectorToStr(this->vectorized_axis_pos).c_str(), VectorToStr(this->vectorized_strides).c_str(),
         static_cast<int32_t>(is_ub_scalar));

  return af::SUCCESS;
}

std::string Tensor::DefineScalarConst(const std::string &const_value) const {
  if (dtype == ge::DT_INT4) {
    return "const half " + name + " = " + const_value + ";";
  }
  return DefineConst(const_value.c_str());
}

Status Tensor::InitUbScalar(std::string &result) const {
  std::stringstream ss;
  std::string dtype_name;
  GE_CHK_STATUS_RET(Tensor::DtypeName(this->dtype, dtype_name), "data type:%d failed",
                    static_cast<int32_t>(this->dtype));
  ss << ub_scalar_name << " = ";
  ss << name << ".GetValue(0);" << std::endl;
  result = ss.str();
  return af::SUCCESS;
}

Status Tensor::GenDuplicateValueOfUbScalar(std::string &result) const {
  std::stringstream ss;
  std::string dtype_name;
  Tensor::DtypeName(this->dtype, dtype_name);

  std::string event_id = this->name + "_event_id";
  ss << "AscendC::PipeBarrier<PIPE_ALL>();" << std::endl;
  ss << "Duplicate(" << this->name << "[0], " << ub_scalar_name << ", " << "32/sizeof(" << dtype_name << ")"
     << Int64DupScratchArg(this->dtype) << ");" << std::endl;
  ss << "AscendC::PipeBarrier<PIPE_V>();" << std::endl;
  result = ss.str();
  return af::SUCCESS;
}

Status Tensor::DefineUbScalar(std::string &result) const {
  std::stringstream ss;
  std::string dtype_name;
  GE_CHK_STATUS_RET(Tensor::DtypeName(this->dtype, dtype_name), "data type:%d failed",
                    static_cast<int32_t>(this->dtype));
  ss << dtype_name << " " << ub_scalar_name << ";" << std::endl;
  result = ss.str();
  return af::SUCCESS;
}

Status Tensor::SetGlobalBuffer(Variable global, const std::string &offset, std::string &result) const {
  std::stringstream ss;
  std::string dtype_name;
  GE_CHK_STATUS_RET(Tensor::DtypeName(this->dtype, dtype_name), "Codegen get data type:%d failed",
                    static_cast<int32_t>(this->dtype));

  if (!offset.empty() && offset != "0") {
    ss << name << ".SetGlobalBuffer(" << "(__gm__ " << dtype_name << "*)((__gm__ uint8_t*)(" << global << ") + ("
       << offset << ")));";
  } else {
    ss << name << ".SetGlobalBuffer(" << "(__gm__ " << dtype_name << "*)" << global << ");";
  }
  result = ss.str();
  return af::SUCCESS;
}

Status codegen::PositionValue(ascir::Position position, std::string &result) {
  static std::unordered_map<size_t, std::string> position_values = {
      {static_cast<size_t>(af::Position::kPositionGM), "TPosition::GM"},
      {static_cast<size_t>(af::Position::kPositionVecIn), "TPosition::VECIN"},
      {static_cast<size_t>(af::Position::kPositionVecCalc), "TPosition::VECCALC"},
      {static_cast<size_t>(af::Position::kPositionVecOut), "TPosition::VECOUT"}};

  auto it = position_values.find(static_cast<size_t>(position));
  if (it == position_values.end()) {
    GELOGE(af::FAILED, "Codegen position value[%d] invalid, valid values are [GM, VECIN, VECCALC, VECOUT]",
           static_cast<int32_t>(position));
    return af::FAILED;
  }

  result = it->second;
  return af::SUCCESS;
}

MergeScope::MergeScope(ascir::MergeScopeId merge_scope_id, ascir::Position pos)
    : id(merge_scope_id),
      position(pos),
      size("m" + to_string(merge_scope_id) + "_size"),
      depth("m" + to_string(merge_scope_id) + "_que_depth"),
      buf_num("m" + to_string(merge_scope_id) + "_que_buf_num") {}

TQue::TQue(ascir::QueId que_id, ascir::Position pos, std::string &position_name)
    : Variable(Type("TQue<" + position_name + ", " + "1>"), "q" + to_string(que_id)),
      id(que_id),
      position(pos),
      size(this->name + "_size"),
      depth(this->name + "_depth"),
      buf_num(this->name + "_buf_num"),
      buf(Type("LocalTensor<uint8_t>"), name + "_buf") {}

TQue::TQue(const TQue &queue, const std::string &queue_name, const std::string &buffer_name)
    : Variable(queue.type, queue_name),
      id(queue.id),
      position(queue.position),
      merge_scopes(queue.merge_scopes),
      not_merge_tensors(queue.not_merge_tensors),
      share_group(queue.share_group),
      size(queue.size),
      depth(queue.depth),
      buf_num(queue.buf_num),
      buf(queue.buf.type, buffer_name),
      is_cv_ub_fusion(queue.is_cv_ub_fusion),
      skip_init_for_simt_direct_gm(queue.skip_init_for_simt_direct_gm),
      is_bind(queue.is_bind) {}

std::string CommonQueueSplitPlan::QueueAliasName() const {
  return "q" + std::to_string(queue_id) + "_mm";
}

std::string CommonQueueSplitPlan::BufferAliasName() const {
  return QueueAliasName() + "_buf";
}

bool CommonQueueSplitPlan::UsesMmQueue(const ApiCall &call) const {
  return std::any_of(call.inputs.begin(), call.inputs.end(),
                     [this](const ApiTensor *tensor) { return tensor != nullptr && tensor->id == mm_tensor_id; }) ||
         std::any_of(call.outputs.begin(), call.outputs.end(),
                     [this](const ApiTensor &tensor) { return tensor.id == mm_tensor_id; });
}

Status CommonQueueSplitPlan::GenerateQueueInit(const TPipe &tpipe, const TQue &queue, std::string &result) const {
  const auto *small = tpipe.GetTensor(small_tensor_id);
  GE_ASSERT_NOTNULL(small);
  const auto prefix = QueueAliasName();
  std::stringstream ss;
  for (const auto &name : ub_containers) {
    ss << "const uint64_t " << prefix << "_" << name << " = t->" << name << ";\n";
  }
  ss << "const uint64_t " << prefix << "_original_ub = " << original_ub_expr << ";\n";
  ss << "const uint64_t " << prefix << "_small_bytes = KernelUtils::BlkAlign<uint8_t>("
     << "static_cast<uint64_t>(" << small->size << ") * sizeof(float));\n";
  ss << "const uint64_t " << prefix << "_extra_bytes = static_cast<uint64_t>(" << queue.buf_num << ") * " << prefix
     << "_small_bytes;\n";
  ss << "const bool " << prefix << "_split = " << prefix << "_original_ub <= " << ub_limit << "ULL && " << prefix
     << "_extra_bytes <= " << ub_limit << "ULL - " << prefix << "_original_ub;\n";
  const Variable extra(queue.type, prefix + "_storage");
  ss << extra.Define() << "\nif (" << prefix << "_split) {\n";
  ss << tpipe << ".InitBuffer(" << queue << ", " << queue.buf_num << ", " << prefix << "_small_bytes);\n";
  ss << tpipe << ".InitBuffer(" << extra << ", " << queue.buf_num << ", t->q" << queue.id << "_size);\n";
  ss << "} else {\n";
  std::string original_init;
  GE_ASSERT_SUCCESS(tpipe.InitTQueBuffers(queue, original_init));
  ss << original_init << "\n}\n";
  ss << "auto &" << prefix << " = " << prefix << "_split ? " << extra << " : " << queue << ";\n";
  ss << "LocalTensor<uint8_t> " << BufferAliasName() << ";\n";
  result = ss.str();
  return af::SUCCESS;
}

TQue::TQue(ascir::QueId que_id, ascir::Position src_position, const std::string &src_position_name,
           const std::string &dst_position_name)
    : Variable(Type("TQueBind<" + src_position_name + ", " + dst_position_name + ", 1>"), "q" + to_string(que_id)),
      id(que_id),
      position(src_position),
      size(this->name + "_size"),
      depth(this->name + "_depth"),
      buf_num(this->name + "_buf_num"),
      buf(Type("LocalTensor<uint8_t>"), name + "_buf"),
      is_bind(true) {}

std::string TQue::AllocBuf() const {
  stringstream ss;
  // 两段式：buf句柄（q<id>_buf）在kernel头部声明（LocalTQueAlloc），各站点一律赋值——
  // 避免"首次调用点声明"被钉在某个for体内、兄弟循环引用时跨作用域（重定义/未定义）
  ss << this->buf.Str() << " = " << this->name << ".AllocTensor<uint8_t>();" << std::endl;
  return ss.str();
}

std::string TQue::FreeBuf() const {
  stringstream ss;
  ss << this->name << ".FreeTensor(" << this->buf << ");" << std::endl;
  return ss.str();
}

std::string TQue::EnqueBuf() const {
  stringstream ss;
  ss << this->name << ".EnQue(" << this->buf << ");" << std::endl;
  return ss.str();
}

std::string TQue::DequeBuf() const {
  stringstream ss;
  // 两段式：同TQue::AllocBuf，句柄头部声明、站点赋值
  ss << this->buf.Str() << " = " << this->name << ".DeQue<uint8_t>();" << std::endl;
  return ss.str();
}

TBuf::TBuf(ascir::BufId buf_id, const ascir::Position pos, std::string &position_name)
    : Variable(Type("TBuf<" + position_name + ">"), "b" + to_string(buf_id)),
      id(buf_id),
      position(pos),
      size(this->name + "_size"),
      buf(Type("LocalTensor<uint8_t>"), name + "_buf") {}

namespace {
// TBuf 合并后所有 buffer 共用的 TBuf 名，以及每个 buffer 的字节偏移变量名
constexpr char kMergedTBufName[] = "b_all";
constexpr size_t kMergeTBufMinCount = 32U;   // buffer 数达到该阈值才合并，避免影响普通图
constexpr size_t kDedupScalarMinCount = 2U;  // scalar blk tensor 数达到该阈值才做去重

std::string MergedTBufOffsetName(const ascir::BufId buf_id) {
  return "__off_b" + std::to_string(buf_id);
}

// TPipe::InitBuffer 会把每个 buffer 的长度按 32B 向上对齐后再累加地址，
// 这里保持同样的对齐粒度，使合并后每个 buffer 的起始地址与原实现逐字节一致
std::string TBufBlkAlignedSizeExpr(const ascir::BufId buf_id) {
  return "KernelUtils::BlkAlign<uint8_t>(t->b" + std::to_string(buf_id) + "_size)";
}
}  // namespace

std::string TBuf::GetTensorExpr(const std::string &dtype_name, const std::string &merged_buf,
                                const std::string &offset_expr) const {
  if (merged_buf.empty()) {
    return this->name + ".Get<" + dtype_name + ">()";
  }
  // GetWithOffset<T>(size, bufOffset)：size 是元素个数，bufOffset 是 32B 对齐的字节偏移。
  // size 由 blk 对齐后的字节数换算，保证 LocalTensor 的 dataLen 与原 Get<T>() 一致
  // （否则 GetSize() 会小一个尾部碎片，依赖 GetSize() 的 API 会少算元素）。
  return merged_buf + ".GetWithOffset<" + dtype_name + ">(" + TBufBlkAlignedSizeExpr(this->id) + " / sizeof(" +
         dtype_name + "), " + offset_expr + ")";
}

std::string TBuf::AllocBuf(const bool with_define) const {
  return this->AllocBuf(with_define, "", "");
}

std::string TBuf::AllocBuf(std::string buf_name, std::string dtype_name, const bool with_define) const {
  return this->AllocBuf(buf_name, dtype_name, with_define, "", "");
}

std::string TBuf::AllocBuf(const bool with_define, const std::string &merged_buf,
                           const std::string &offset_expr) const {
  stringstream ss;
  // 两段式：with_define=false 即站点赋值形态（b<id>_buf = ...），句柄已在 LocalTBufAlloc 头部声明
  if (with_define) {
    ss << this->buf.AsArg();
  } else {
    ss << this->buf.Str();
  }
  ss << " = " << this->GetTensorExpr("uint8_t", merged_buf, offset_expr) << ";";
  return ss.str();
}

std::string TBuf::AllocBuf(std::string buf_name, std::string dtype_name, const bool with_define,
                           const std::string &merged_buf, const std::string &offset_expr) const {
  stringstream ss;
  if (with_define) {
    ss << "LocalTensor<" << dtype_name << "> " << buf_name;
  } else {
    ss << buf_name;
  }
  ss << " = " << this->GetTensorExpr(dtype_name, merged_buf, offset_expr) << ";";
  return ss.str();
}

Tiler::Tiler(const std::string &tiling_data_type, const std::string &tiling_data_name)
    : tiling_data(Type{tiling_data_type}, tiling_data_name), gm_tiling(kGmAddrT, "gm_tiling"), block_dim("block_dim") {}

std::string Tiler::Offset(const std::vector<ascir::AxisId> &current_axis, const std::vector<ascir::AxisId> &axis,
                          const std::vector<ascir::SizeExpr> &strides) const {
  return Offset(current_axis, axis, strides, nullptr);
}

std::string Tiler::Offset(const std::vector<ascir::AxisId> &current_axis, const std::vector<ascir::AxisId> &axis,
                          const std::vector<ascir::SizeExpr> &strides, af::Expression *offset) const {
  if (offset != nullptr) {
    *offset = af::ops::Zero;
  }
  std::stringstream ss;
  bool is_first = true;

  for (auto iter = axis.begin(); iter != axis.end(); ++iter) {
    bool is_from = false;
    for (auto ca : current_axis) {
      if (this->IsFrom(ca, *iter)) {
        is_from = true;
        break;
      }
    }

    if (!is_from) {
      continue;
    }

    if (is_first) {
      is_first = false;
    } else {
      ss << " + ";
    }

    auto stride = strides[iter - axis.begin()];
    if (offset != nullptr && stride != 0) {
      *offset = *offset + af::Symbol(this->GetAxis(*iter).ascir::Axis::name.c_str()) * stride;
    }
    if (stride == 0) {
      ss << "0";
    } else if (stride == 1) {
      ss << "(int64_t)" << this->GetAxis(*iter);
    } else {
      ss << "(int64_t)" << this->GetAxis(*iter) << " * " << "(int64_t)" << this->Size(stride);
    }
  }

  if (is_first) {
    // Not axis in current_axis
    ss << "0";
  }
  return ss.str();
}

std::string Tiler::TensorVectorizedOffset(const std::vector<ascir::AxisId> &current_axis, const Tensor &tensor) const {
  std::vector<ascir::AxisId> current_vectorized_axis;
  for (auto a : current_axis) {
    if (find(tensor.vectorized_axis.begin(), tensor.vectorized_axis.end(), a) != tensor.vectorized_axis.end()) {
      current_vectorized_axis.emplace_back(a);
    }
  }
  return this->Offset(current_vectorized_axis, tensor.vectorized_axis, tensor.vectorized_strides);
}

std::string Tiler::Str() const {
  return tiling_data.Str();
}

void codegen::Tiler::AddSizeVar(ascir::SizeVar size) {
  std::string var_define;
  if (!(size.expr.IsConstExpr())) {
    var_define = std::string(size.expr.Str().get());
    std::string tiling_var = this->tiling_data.Str() + "->" + var_define;
    af::Expression tiling_sizevar = af::Symbol(tiling_var.c_str());
    this->sizes.emplace_back(std::make_pair(size.expr, tiling_sizevar));
  }
}

uint32_t codegen::Tiler::GetTilingCaseId() const {
  return this->tiling_case_id;
}

void codegen::Tiler::SetTilingCaseId(uint32_t tilingCaseId) {
  this->tiling_case_id = tilingCaseId;
}

Status codegen::Tiler::AddAxis(const ascir::Axis &axis) {
  auto [new_axis, insert_success] = this->axis_map.emplace(axis.id, codegen::Axis(axis));
  (void)new_axis;
  if (!insert_success) {
    GELOGE(af::FAILED, "Codegen insert axis[%ld] fail", axis.id);
    return af::FAILED;
  }
  return af::SUCCESS;
}

static bool GetSplitBAttr(const Tiler *tiler, const Axis &axis) {
  if (axis.type == ascir::Axis::Type::kAxisTypeTileInner || axis.type == ascir::Axis::Type::kAxisTypeTileOuter) {
    return true;
  }
  if (axis.type == ascir::Axis::Type::kAxisTypeInvalid) {
    return false;
  }
  for (const auto from : axis.from) {
    auto from_axis = tiler->GetAxis(from);
    if (GetSplitBAttr(tiler, from_axis)) {
      return true;
    }
  }
  return false;
}

void codegen::Tiler::AddAxisSplitBAttr() {
  for (auto &[id, cur_axis] : axis_map) {
    (void)id;
    cur_axis.is_split_b = GetSplitBAttr(this, cur_axis);
  }
}

bool Axis::IsOuter() const {
  return (type == ascir::Axis::Type::kAxisTypeBlockOuter || type == ascir::Axis::Type::kAxisTypeTileOuter);
}

bool Axis::IsInner() const {
  return (type == ascir::Axis::Type::kAxisTypeBlockInner || type == ascir::Axis::Type::kAxisTypeTileInner);
}

static bool IsMergeFromInner(const Tiler &tiler, const codegen::Axis &axis) {
  if (axis.from.size() == 0) {
    return axis.IsInner();
  }

  bool contain_inner = false;
  std::function<void(int32_t)> func = [&tiler, &contain_inner, &func](int32_t current_axis_id) {
    const auto &current_axis = tiler.GetAxis(current_axis_id);
    for (const auto &from : current_axis.from) {
      const auto &from_axis = tiler.GetAxis(from);
      if (from_axis.IsInner()) {
        contain_inner = true;
        break;
      } else if (from_axis.type == ascir::Axis::Type::kAxisTypeMerged) {
        func(from);
      }
    }
  };
  func(axis.id);
  return contain_inner;
}

bool Tiler::IsFrom(ascir::AxisId src, ascir::AxisId dst) const {
  if (src == dst) {
    return true;
  }

  const auto &axis = this->GetAxis(src);
  for (const auto &from : axis.from) {
    if (from == dst || IsFrom(from, dst)) {
      return true;
    }
  }

  return false;
}

bool Tiler::HasSameOriginAxis(ascir::AxisId src, ascir::AxisId dst) const {
  std::set<ascir::AxisId> src_origins;
  std::set<ascir::AxisId> dst_origins;
  std::function<void(int32_t, std::set<ascir::AxisId> &)> func = [this, &func](int32_t current_axis_id,
                                                                               std::set<ascir::AxisId> &origin_ids) {
    const auto &axis = this->GetAxis(current_axis_id);
    for (const auto &from : axis.from) {
      if (this->GetAxis(from).type == Axis::Type::kAxisTypeOriginal) {
        origin_ids.insert(from);
      } else {
        func(from, origin_ids);
      }
    }
  };

  func(src, src_origins);
  func(dst, dst_origins);

  for (auto id : src_origins) {
    if (dst_origins.count(id) != 0) {
      return true;
    }
  }
  return false;
}

std::string codegen::Tiler::Size(const ascir::SizeExpr &size, bool using_int_tiling_data) const {
  if (!size.IsValid()) {
    GELOGE(af::FAILED, "Tiler::Size input size is invalid");
    return "";
  }
  auto raw = size.Str();
  std::string const_expr_str = (raw != nullptr) ? std::string(raw.get()) : std::string();
  if (size.IsConstExpr()) {
    return (const_expr_str.find("Rational") != std::string::npos) ? af::SymbolicUtils::AsNumerDenomToString(size)
                                                                  : const_expr_str;
  }
  auto replaced = size.Replace(this->sizes);
  if (!replaced.IsValid()) {
    GELOGE(af::FAILED, "Tiler::Size Replace(sizes) failed, size=%s", const_expr_str.c_str());
    return "";
  }
  auto replaced_str = replaced.Str();
  if (replaced_str == nullptr) {
    GELOGE(af::FAILED, "Tiler::Size Str() returned null after replace, size=%s", const_expr_str.c_str());
    return "";
  }
  std::string str_ret(replaced_str.get());
  return (using_int_tiling_data || str_ret.find("Rational") != std::string::npos)
             ? af::SymbolicUtils::AsNumerDenomToString(replaced)
             : str_ret;
}

std::string codegen::Tiler::ActualSize(const ascir::SizeExpr &size, bool using_int_tiling_data) const {
  if (!size.IsValid()) {
    GELOGE(af::FAILED, "Tiler::ActualSize input size is invalid");
    return "";
  }
  auto replace_actual = size.Replace(this->actual_sizes);
  if (!replace_actual.IsValid()) {
    GELOGE(af::FAILED, "Tiler::ActualSize Replace(actual_sizes) failed");
    return "";
  }
  auto replaced = replace_actual.Replace(this->sizes);
  if (!replaced.IsValid()) {
    GELOGE(af::FAILED, "Tiler::ActualSize Replace(sizes) failed");
    return "";
  }
  auto cstr = replaced.Str();
  if (cstr == nullptr) {
    GELOGE(af::FAILED, "Tiler::ActualSize Str() returned null after replace");
    return "";
  }
  std::string str_ret(cstr.get());
  return (using_int_tiling_data || str_ret.find("Rational") != std::string::npos)
             ? af::SymbolicUtils::AsNumerDenomToString(replaced)
             : str_ret;
}

std::string Tiler::TensorActualSize(const Tensor &tensor) const {
  return TensorActualSize(tensor, nullptr);
}

std::string Tiler::TensorActualSize(const Tensor &tensor, af::Expression *full_size) const {
  if (full_size != nullptr) {
    *full_size = af::ops::One;
  }
  if (tensor.vectorized_axis.size() == 0) {
    return "1";
  }

  stringstream ss;
  int64_t count = 0;
  for (size_t i = 0; i < tensor.vectorized_axis.size(); i++) {
    auto &stride = tensor.vectorized_strides[i];
    if (stride == 0) {
      continue;
    }

    if (count >= 1) {
      ss << " + ";
    }

    auto axis = GetAxis(tensor.vectorized_axis[i]);
    auto axis_pos = tensor.vectorized_axis_pos[i];
    auto axis_size = tensor.axis_size[axis_pos];
    bool size_equal = af::SymbolicUtils::StaticCheckEq(axis_size, axis.size_expr) == af::TriBool::kTrue;
    const bool use_actual_size = axis.type == Axis::Type::kAxisTypeTileInner || size_equal;
    if (full_size != nullptr) {
      const auto &extent = use_actual_size ? axis.size : axis_size;
      *full_size = *full_size + (extent - af::ops::One) * stride;
    }
    if (use_actual_size) {
      ss << "(" + axis.actual_size.Str() + " - 1)";
    } else {
      ss << "(" + this->Size(axis_size) + " - 1)";
    }

    if (stride != 1) {
      ss << " * " << this->Size(stride);
    }
    count++;
  }

  ss << ((ss.str().size() == 0u) ? "1" : " + 1");
  return ss.str();
}

std::string Tiler::TensorVectorizedSize(const Tensor &tensor) const {
  if (tensor.vectorized_axis.size() == 0) {
    return "1";
  }
  stringstream ss;
  std::string blk_align;
  (void)KernelUtils::BlkAlign(tensor.dtype, blk_align);
  ss << blk_align << "(";
  int64_t count = 0;
  for (size_t i = 0; i < tensor.vectorized_axis.size(); i++) {
    auto axis_pos = tensor.vectorized_axis_pos[i];
    auto axis_size = tensor.axis_size[axis_pos];
    auto &stride = tensor.vectorized_strides[i];
    if (stride == 0) {
      continue;
    }
    if (count >= 1) {
      ss << " + ";
    }
    ss << "(" + this->Size(axis_size) + " - 1)";
    if (stride != 1) {
      ss << " * " << this->Size(stride);
    }
    count++;
  }

  ss << ((ss.str().size() == 0u) ? "1" : " + 1)");  // stride全为0的ub_scalar场景, size返回1
  return ss.str();
}

const Axis &Tiler::GetAxis(const ascir::AxisId id) const {
  auto iter = this->axis_map.find(id);
  if (iter == this->axis_map.end()) {
    GELOGE(af::FAILED, "Codegen axis[%ld] not found", id);
    throw std::runtime_error("Axis not found " + to_string(id));
  }

  return iter->second;
}

std::string codegen::Tiler::AxisSize(const ascir::AxisId id) const {
  return this->Size(this->GetAxis(id).size);
}

std::string codegen::Tiler::AxisSize(const Axis &axis) const {
  return this->Size(axis.size);
}

std::string codegen::Tiler::GenAxisSizeNew(const ascir::AxisId id) const {
  stringstream ss;

  const auto &axis = this->GetAxis(id);
  bool is_reduce_block = axis.type == ascir::Axis::Type::kAxisTypeBlockOuter && axis.from.size() > 1;
  if (axis.type == ascir::Axis::Type::kAxisTypeOriginal) {
    ss << "const " << axis.axis_size.AsArg() << " = " << this->AxisSize(axis) << ";" << endl;
    ss << "const " << axis.loop_size.AsArg() << " = " << axis.axis_size.Str() << ";" << endl;
    ss << "const " << axis.actual_size.AsArg() << " = " << axis.axis_size.Str() << ";" << endl;
  } else if (axis.IsOuter() && !is_reduce_block) {
    const auto &from = this->GetAxis(axis.from[0]);
    const auto &inner = this->GetAxis(axis.split_pair_other_id);
    ss << "const " << axis.axis_size.AsArg() << " = " << from.loop_size.Str() << " / " << inner.axis_size.Str() << ";"
       << endl;
    ss << "const " << axis.loop_size.AsArg() << " = " << axis.axis_size.Str() << " + (" << inner.tail_size << " > 0);"
       << endl;
  } else if (axis.IsInner()) {
    const auto &from = this->GetAxis(axis.from[0]);
    ss << "const " << axis.axis_size.AsArg() << " = " << this->AxisSize(axis) << ";" << endl;
    ss << "const " << axis.tail_size.AsArg() << " = " << from.loop_size << " % " << axis.axis_size << ";" << endl;
    // actual_size头部只定义一次（整块初值），与循环体内赋值（GenInnerLoopSizeAndActualSize）、
    // 循环收尾恢复（GenRestoreInnerActualSize）构成三段式，显式编码其作用域生命周期：
    // 循环外读者（如reduce+brc+reduce兄弟结构中brc的actual_size初始化器）处处可编译，
    // 且循环退出后读到整块全量语义而非末次迭代的尾部残值
    ss << axis.actual_size.AsArg() << " = " << axis.axis_size.Str() << ";" << endl;
  } else if (axis.type == ascir::Axis::Type::kAxisTypeMerged || is_reduce_block) {
    ss << "const " << axis.axis_size.AsArg() << " = ";
    for (const auto &f : axis.from) {
      ss << this->GetAxis(f).loop_size.Str() << " * ";
    }
    ss << "1;" << endl;

    ss << "const " << axis.loop_size.AsArg() << " = " << axis.axis_size.Str() << ";" << endl;
    ss << "const " << axis.actual_size.AsArg() << " = " << axis.axis_size.Str() << ";" << endl;
  }

  return ss.str();
}

std::string codegen::Tiler::GenInnerLoopSizeAndActualSize(const ascir::AxisId id, const ascir::AxisId loop_axis) const {
  stringstream ss;

  auto axis = this->GetAxis(id);
  if (!axis.IsInner()) {
    return "";
  }

  if (IsFrom(loop_axis, axis.split_pair_other_id)) {
    auto outter = this->GetAxis(axis.split_pair_other_id);
    // 赋值而非定义：actual_size已在kernel头部定义（GenAxisSizeNew的IsInner分支），
    // 此处在配对外层循环体内刷新为当前tile的尾部裁剪值
    ss << axis.actual_size.Str() << " = " << outter.Str() << " < " << outter.axis_size << " ? " << axis.axis_size.Str()
       << " : " << axis.tail_size.Str() << ";" << endl;
    ss << axis.loop_size.AsArg() << " = " << axis.actual_size.Str() << ";" << endl;

    af::Expression actual_size = af::Symbol(axis.actual_size.name.c_str());
    this->actual_sizes.emplace_back(std::make_pair(axis.size_expr, actual_size));
  }

  return ss.str();
}

// 循环收尾恢复：配对派生自loop_axis的IsInner轴，其actual_size在循环体内被赋值为当前tile
// 的尾部裁剪值（GenInnerLoopSizeAndActualSize）；循环退出后按同一谓词静态反查恢复整块，
// 保证循环外读者读到全量语义而非末次迭代残值（否则尾部形状下brc等循环外读者会欠算）。
// 推导集合⊇实际赋值集合，恢复未赋值轴只是写回头部初值，无操作冗余、无害
std::string codegen::Tiler::GenRestoreInnerActualSize(const ascir::AxisId loop_axis) const {
  stringstream ss;
  for (const auto &entry : this->axis_map) {
    const auto &axis = entry.second;
    if (!axis.IsInner() || !IsFrom(loop_axis, axis.split_pair_other_id)) {
      continue;
    }
    ss << axis.actual_size.Str() << " = " << axis.axis_size.Str() << ";" << endl;
  }
  return ss.str();
}

// [列分块] from（如 outerT）代表 merged 轴（如 outer={a0, a1T}）的 block 级展开值；merged 的
// 子轴在 tile 展开后没有独立循环变量，而下游 vectorized 子轴（a1t）的 tail 计算引用 a1T。
// 于是在 from 定义后按子轴行优先顺序派生：sub = (from / 后序子轴 loop_size 乘积) % sub_loop_size
void codegen::Tiler::AppendMergedSubAxisDerivations(stringstream &ss, const Axis &from) const {
  if (from.from.empty()) {
    return;
  }
  const auto merged = this->GetAxis(from.from[0]);
  if (merged.from.size() <= 1UL) {
    return;
  }
  for (size_t i = 0UL; i < merged.from.size(); ++i) {
    const auto sub = this->GetAxis(merged.from[i]);
    af::Expression stride = af::sym::kSymbolOne;
    for (size_t j = i + 1UL; j < merged.from.size(); ++j) {
      stride = af::sym::Mul(stride, af::Symbol(this->GetAxis(merged.from[j]).loop_size.Str().c_str()));
    }
    ss << "const int64_t " << sub.Str() << " = (" << from.Str() << " / " << stride.Str().get() << ") % "
       << sub.loop_size.Str() << ";" << std::endl;
  }
}

std::string codegen::Tiler::CalcFromAxis(const ascir::AxisId id, bool is_define) const {
  stringstream ss;
  auto axis = this->GetAxis(id);
  if (axis.IsInner()) {
    auto from = this->GetAxis(axis.from[0]);
    if (axis.type == Axis::Type::kAxisTypeTileInner) {
      // TileInner 的来源轴由 TileOuter 与 TileInner 两级展开：from = TileOuter * inner_size + inner。
      // block_dim_offset 是 BlockInner 对应的 BlockOuter 偏移，仅适用于 BlockInner。
      auto peer = this->GetAxis(axis.split_pair_other_id);
      ss << (is_define ? from.AsArg() : from.Str()) << " = " << peer.Str() << " * " << this->Size(axis.size) << " + "
         << axis.Str() << ";" << std::endl;
    } else {
      ss << (is_define ? from.AsArg() : from.Str()) << " = " << "block_dim_offset" << " + " << axis.Str() << ";"
         << std::endl;
    }
    // [列分块] 这里的 from（如 outerT）代表 merged 轴（如 outer={a0, a1T}）的 block 级展开值。
    // merged 的子轴在 tile 展开后没有独立循环变量，而下游 vectorized 子轴（a1t）的 tail
    // 计算引用 a1T。于是在 from 定义后按子轴行优先顺序派生：
    //   sub = (from / 后序子轴 loop_size 乘积) % sub_loop_size
    AppendMergedSubAxisDerivations(ss, from);
    ss << this->CalcFromAxis(from.id, is_define);
  } else if (axis.type == Axis::Type::kAxisTypeMerged) {
    for (size_t i = 0; i < axis.from.size(); i++) {
      auto &from = this->GetAxis(axis.from[i]);
      ss << (is_define ? from.AsArg() : from.Str()) << " = " << axis.Str();
      ss << " / ";
      ss << "(";
      for (size_t j = i + 1; j < axis.from.size(); j++) {
        ss << this->GetAxis(axis.from[j]).loop_size << " * ";
      }
      ss << "1)";
      ss << " % " << this->GetAxis(axis.from[i]).loop_size << ";" << std::endl;
    }
    for (auto from : axis.from) {
      ss << this->CalcFromAxis(from, is_define);
    }
  }

  return ss.str();
}

void codegen::Tiler::BlockOutterAxisDefine(const ascir::AxisId id, std::stringstream &ss) {
  auto axis = this->GetAxis(id);
  if (axis.IsInner()) {
    return;
  }
  for (size_t i = 0; i < axis.from.size(); i++) {
    auto &from = this->GetAxis(axis.from[i]);
    ss << from.AsArg() << " = " << axis.Str();
    ss << " / (";
    for (size_t j = i + 1; j < axis.from.size(); j++) {
      ss << this->GetAxis(axis.from[j]).loop_size << " * ";
    }
    ss << "1)";
    ss << " % " << this->GetAxis(axis.from[i]).loop_size << ";" << std::endl;
    if (from.type == Axis::Type::kAxisTypeMerged) {
      BlockOutterAxisDefine(axis.from[i], ss);
    }
  }
}

std::string codegen::Tiler::BlockOutterAxisDefine() {
  stringstream code;
  code << this->block_dim.Define("GetBlockIdx()") << std::endl;
  if (enable_group_parallel_) {
    code << "const uint32_t block_offset = " << tiling_data.name << "->ub_size;  // reuse as block_offset" << std::endl;
    code << this->block_dim.name << " = " << this->block_dim.name << " >= block_offset ? " << this->block_dim.name
         << " - block_offset : " << this->block_dim.name << " + GetBlockNum() - block_offset;" << std::endl;
    // block_dim范围在调用前校验了，此处不需要重复校验
  } else {
    code << "if (" << this->block_dim.name << " >= " << tiling_data.name << "->block_dim) {" << std::endl
         << "  return;" << std::endl
         << "}" << std::endl;
  }
  for (auto &[id, axis] : this->axis_map) {
    (void)id;
    if (axis.type != ascir::Axis::Type::kAxisTypeBlockOuter) {
      continue;
    }

    stringstream axis_value;
    axis_value << this->block_dim.name << " % " << axis.loop_size;
    code << axis.Define(axis_value.str(), true) << std::endl;
    if (axis.from.size() > 1) {
      BlockOutterAxisDefine(id, code);
    }
  }

  return code.str();
}

void Tiler::EnableGroupParallel(bool enable_group_parallel) {
  enable_group_parallel_ = enable_group_parallel;
}

std::string KernelUtils::Max() {
  return "KernelUtils::Max";
}

std::string KernelUtils::Sum() {
  return "KernelUtils::Sum";
}

Status KernelUtils::BlkNum(ge::DataType dtype, std::string &result) {
  std::stringstream ss;
  std::string dtype_name;
  GE_CHK_STATUS_RET(Tensor::DtypeName(dtype, dtype_name), "Codegen get data type:%d failed",
                    static_cast<int32_t>(dtype));
  ss << "KernelUtils::BlkNum<" << dtype_name << ">";
  result = ss.str();
  return af::SUCCESS;
}

Status KernelUtils::BlkAlign(ge::DataType dtype, std::string &result) {
  std::string dtype_name;
  GE_CHK_STATUS_RET(Tensor::DtypeName(dtype, dtype_name), "Codegen get data type:%d failed",
                    static_cast<int32_t>(dtype));
  result = "KernelUtils::BlkAlign<" + dtype_name + ">";
  return af::SUCCESS;
}

std::string KernelUtils::SizeAlign() {
  return "KernelUtils::SizeAlign";
}

std::string KernelUtils::FindNearestPower2() {
  return "KernelUtils::FindNearestPower2";
}

TPipe::TPipe(const std::string &tpipe_name, const Tiler &tpipe_tiler)
    : Variable(Type{"TPipe"}, tpipe_name), tiler(tpipe_tiler), tmp_buf(Type{"LocalTensor<uint8_t>"}, "tmp_buf") {}

bool TPipe::IsCvSingletonAxis(const Tensor &tensor, ascir::AxisId logical_axis) const {
  if (!cv_output_broadcast || logical_axis == af::kIdNone || tensor.axis.size() != tensor.axis_size.size()) {
    return false;
  }
  for (size_t i = 0UL; i < tensor.axis.size(); ++i) {
    if (tiler.IsFrom(tensor.axis[i], logical_axis) &&
        af::SymbolicUtils::StaticCheckEq(tensor.axis_size[i], af::sym::kSymbolOne) != af::TriBool::kTrue) {
      return false;
    }
  }
  return true;
}

bool TPipe::IsCvNarrowTensor(const Tensor &tensor) const {
  return IsCvSingletonAxis(tensor, cv_n_axis);
}

std::string TPipe::CvRows(const Tensor &tensor) const {
  return cv_m_broadcast && IsCvSingletonAxis(tensor, cv_m_axis) ? "1" : "curAivM";
}

std::string TPipe::CvColumns(const Tensor &tensor) const {
  return IsCvNarrowTensor(tensor) ? "1" : "curAivN";
}

std::string TPipe::CvAxisActualSize(ascir::AxisId axis) const {
  if (std::any_of(cv_batch_axes.begin(), cv_batch_axes.end(),
                  [this, axis](ascir::AxisId batch_axis) { return tiler.IsFrom(axis, batch_axis); })) {
    // A native BMM callback owns one matrix across all leading batch dimensions.
    return "1";
  }
  return tiler.IsFrom(axis, cv_n_axis) ? "curAivN" : "curAivM";
}

Status TPipe::AddTensor(const Tensor &tensor) {
  auto [ret, is_insert1] = this->tensors.emplace(tensor.id, tensor);
  GE_CHK_BOOL_RET_STATUS(is_insert1, af::FAILED, "Codegen tensor[%ld,%s] is already added", tensor.id,
                         tensor.name.c_str());

  auto &t = ret->second;
  if (t.merge_scope != af::kIdNone &&
      (t.alloc_type == af::AllocType::kAllocTypeQueue || t.alloc_type == af::AllocType::kAllocTypeBuffer)) {
    auto merge_scope = this->merge_scopes.find(t.merge_scope);
    if (merge_scope == this->merge_scopes.end()) {
      auto [new_scope, is_insert2] = this->merge_scopes.emplace(t.merge_scope, MergeScope{t.merge_scope, t.position});
      GE_CHK_BOOL_RET_STATUS(is_insert2, af::FAILED, "Codegen emplace merge_scope [%ld] failed", t.merge_scope);
      new_scope->second.tensors.push_back(t.id);
    } else {
      GE_CHK_BOOL_RET_STATUS(merge_scope->second.position == t.position, af::FAILED,
                             "Merge scope for tensor[%s] position mismatch between %d and %d", t.name.c_str(),
                             static_cast<int32_t>(t.position), static_cast<int32_t>(merge_scope->second.position));
      merge_scope->second.tensors.push_back(t.id);
    }
  }

  if (t.alloc_type == af::AllocType::kAllocTypeQueue) {
    GE_CHK_BOOL_RET_STATUS(t.que_id != af::kIdNone, af::FAILED, "Codegen tensor[%ld,%s] queue is none", t.id,
                           t.name.c_str());
    TQue *que = nullptr;
    auto iter = this->ques.find(t.que_id);
    GE_ASSERT_TRUE(iter != this->ques.end(), "Cannot find que with id [%ld], it may not be initialized correctly",
                   t.que_id);
    que = &iter->second;
    if (t.merge_scope != af::kIdNone) {
      que->merge_scopes.insert(t.merge_scope);
    } else {
      que->not_merge_tensors.insert(t.id);
    }
    que->share_group[t.reuse_id].push_back(t.id);
  } else if (t.alloc_type == af::AllocType::kAllocTypeBuffer) {
    GE_CHK_BOOL_RET_STATUS(t.buf_id != af::kIdNone, af::FAILED, "Codegen tensor[%ld,%s] buffer is none", t.id,
                           t.name.c_str());

    TBuf *buf = nullptr;
    auto iter = this->bufs.find(t.buf_id);
    if (iter == this->bufs.end()) {
      std::string position;
      GE_CHK_STATUS_RET(PositionValue(t.position, position), "Codegen get position value failed");
      auto [new_buf, is_insert5] = this->bufs.emplace(t.buf_id, TBuf{t.buf_id, t.position, position});
      GE_CHK_BOOL_RET_STATUS(is_insert5, af::FAILED, "Codegen emplace tbuf [%ld] failed", t.buf_id);
      buf = &new_buf->second;
    } else {
      buf = &iter->second;
    }

    GE_CHK_BOOL_RET_STATUS(buf->position == t.position, af::FAILED,
                           "Codegen buf position mismatch for tensor[%s] between %d and %d", t.name.c_str(),
                           static_cast<int32_t>(t.position), static_cast<int32_t>(buf->position));

    if (t.merge_scope != af::kIdNone) {
      buf->merge_scopes.insert(t.merge_scope);
    } else {
      buf->not_merge_tensors.insert(t.id);
    }
  }

  return af::SUCCESS;
}

Status TPipe::AddTensor(const ascir::TensorAttr &tensor_attr, const std::string &tensor_name) {
  auto tensor_val_name = GenValidName(tensor_name);
  std::string dtype_name;
  GE_CHK_STATUS_RET(Tensor::DtypeName(tensor_attr.attr.dtype, dtype_name), "Codegen get data type:%d failed",
                    static_cast<int32_t>(tensor_attr.attr.dtype));
  Tensor tensor(tensor_attr, dtype_name, tensor_val_name);
  GE_CHK_STATUS_RET(tensor.Init(), "Codegen tensor init failed");
  GE_CHK_STATUS_RET(this->AddTensor(tensor), "Codegen add tensor failed");
  return af::SUCCESS;
}

Status TPipe::AddTensor(const std::string &const_value, const ascir::TensorAttr &tensor_attr,
                        const std::string &tensor_name) {
  auto tensor_val_name = GenValidName(tensor_name);
  std::string dtype_name;
  GE_CHK_STATUS_RET(Tensor::DtypeName(tensor_attr.attr.dtype, dtype_name), "Codegen get data type:%d failed",
                    static_cast<int32_t>(tensor_attr.attr.dtype));

  // const_value预处理
  std::string pre_process_value;
  GE_CHK_STATUS_RET(ascgen_utils::ScalarValuePreProcess(const_value, dtype_name, pre_process_value),
                    "Scalar value pre process failed, ori_value:%s, dtype:%s", const_value.c_str(), dtype_name.c_str());
  GELOGD("ori_value:%s, dtype:%s, pre_process_value:%s", const_value.c_str(), dtype_name.c_str(),
         pre_process_value.c_str());
  Tensor tensor(pre_process_value, tensor_attr, dtype_name, tensor_val_name);
  GE_CHK_STATUS_RET(tensor.Init(), "Codegen tensor init failed");
  GE_CHK_STATUS_RET(this->AddTensor(tensor), "Codegen add tensor failed");

  return af::SUCCESS;
}

Status TPipe::AddTensor(const ascir::TensorAttr &tensor_attr, const ascir::SizeExpr &const_value,
                        const std::string &tensor_name) {
  auto tensor_val_name = GenValidName(tensor_name);
  std::string dtype_name;
  GE_CHK_STATUS_RET(Tensor::DtypeName(tensor_attr.attr.dtype, dtype_name), "Codegen get data type:%d failed",
                    static_cast<int32_t>(tensor_attr.attr.dtype));
  Tensor tensor(tensor_attr, dtype_name, const_value, tensor_val_name);
  GE_CHK_STATUS_RET(tensor.Init(), "Codegen tensor init failed");
  GE_CHK_STATUS_RET(this->AddTensor(tensor), "Codegen add tensor failed");

  return af::SUCCESS;
}

std::string TPipe::AllocTmpBuf(const TBuf &buf, const bool with_define) const {
  return this->AllocTmpBuf(buf, with_define, "", "");
}

std::string TPipe::AllocTmpBuf(const TBuf &buf, const bool with_define, const std::string &merged_buf,
                               const std::string &offset_expr) const {
  stringstream ss;
  if (with_define) {
    ss << this->tmp_buf.AsArg();
  } else {
    ss << this->tmp_buf.Str();
  }
  ss << "_" << to_string(buf.id) << " = " << buf.GetTensorExpr("uint8_t", merged_buf, offset_expr) << ";" << std::endl;
  return ss.str();
}

static bool IsNextNodeSupportScalar(const ascir::NodeView &node) {
  std::set<std::string> support_ub_scalar_nodes = {
      Load::Type,        Store::Type,   Div::Type,     TrueDiv::Type,   Mul::Type,        Add::Type,
      Sub::Type,         Minimum::Type, Maximum::Type, LogicalOr::Type, LogicalAnd::Type, Broadcast::Type,
      ClipByValue::Type, Eq::Type,      Ne::Type,      Gt::Type,        Lt::Type,         Ge::Type,
      Le::Type,          Pow::Type,     Where::Type,   RandInt::Type,   Rand::Type,       Randn::Type};
  return support_ub_scalar_nodes.count(node->GetType()) > 0U;
}

Status Kernel::OutputTensorIsUbScalar(const ascir::NodeView &node, bool &is_ub_scalar) const {
  is_ub_scalar = true;
  auto desc = node->GetOpDesc();
  for (auto output : node->outputs()) {
    auto output_index = af::ascir::AscTensorUtils::Index(*output);
    auto tensor_name = node->GetName() + "_" + desc->GetOutputNameByIndex(output_index);

    auto tensor_val_name = GenValidName(tensor_name);
    std::string dtype_name;
    GE_CHK_STATUS_RET(Tensor::DtypeName(output->attr.dtype, dtype_name), "Codegen get data type:%d failed",
                      static_cast<int32_t>(output->attr.dtype));
    Tensor tensor(*output, dtype_name, tensor_val_name);
    GE_CHK_STATUS_RET(tensor.Init(), "Codegen tensor init failed");

    if (!tensor.is_ub_scalar) {
      is_ub_scalar = false;
      break;
    }
  }
  GELOGI("node:%s, output tensor is_ub_scalar:%d", node->GetNamePtr(), static_cast<int32_t>(is_ub_scalar));
  return af::SUCCESS;
}

static bool IsOutputOnlyLink2VFNode(const ascir::TensorView &tensor) {
  for (const auto &peer_input : tensor.anchor.GetPeerInDataAnchors()) {
    auto output_node = std::dynamic_pointer_cast<af::AscNode>(peer_input->GetOwnerNode());
    if (output_node == nullptr || output_node->GetType() != VectorFunc::Type) {
      return false;
    }
  }
  return true;
}

Status Kernel::ParseUbScalarOptimizationInfo(const ascir::NodeView &node, Tensor &t, ascir::TensorId id,
                                             bool is_all_link_vf) {
  if (tpipe.cv_output_broadcast && !IsOps<Scalar>(node) && !IsOps<ScalarData>(node) && !IsOps<IndexExpr>(node)) {
    // A degenerate Cube/Cast value is still a UB tensor supplied per callback,
    // not a scalar parameter that can be hoisted out of that lifecycle.
    t.is_ub_scalar = false;
  }
  if (t.is_ub_scalar && !af::ops::IsOps<af::ascir_op::Scalar>(node) && !is_all_link_vf) {
    // 下游节点有其中之一输出tensor不是ub_scalar, 且下游节点支持scalar输入, 则本tensor需要生成get value
    bool a_tenor_of_next_node_is_not_ub_scalar = false;
    bool is_next_node_support_ub_scalar = false;
    for (auto &out : node->outputs()) {
      if (out == nullptr) {
        continue;
      }
      for (auto &peer_input : out->anchor.GetPeerInDataAnchors()) {
        auto next_node = std::dynamic_pointer_cast<af::AscNode>(peer_input->GetOwnerNode());
        t.need_duplicate_value_of_ub_scalar =
            IsSupportBlkTensorInput(next_node) ? true : t.need_duplicate_value_of_ub_scalar;
        bool is_ub_scalar;
        GE_CHK_STATUS_RET(OutputTensorIsUbScalar(next_node, is_ub_scalar));
        if (!is_ub_scalar) {
          a_tenor_of_next_node_is_not_ub_scalar = true;
          is_next_node_support_ub_scalar = IsNextNodeSupportScalar(next_node);
          break;
        }
      }
      if (a_tenor_of_next_node_is_not_ub_scalar) {
        this->ub_scalar_tensors.emplace_back(id);
        break;
      }
    }
    t.need_gen_get_value_of_ub_scalar = a_tenor_of_next_node_is_not_ub_scalar && is_next_node_support_ub_scalar;
    GELOGD("node:%s, tensor_id:%d, is_ub_scalar:%d, need_gen_get_value_of_ub_scalar:%d", node->GetNamePtr(),
           static_cast<int32_t>(id), static_cast<int32_t>(t.is_ub_scalar),
           static_cast<int32_t>(t.need_gen_get_value_of_ub_scalar));
  }
  return af::SUCCESS;
}

Status Kernel::JudgeIsLoadLinkStoreAndVec(const ascir::NodeView &node, Tensor &t, ascir::TensorId id) const {
  // todo: 解决load多引用场景，被store, vec 同时引用的缺少mte3到mte2的同步的问题,
  // 临时方案，从这里解析下是否该场景
  if ((node->attr.api.compute_type == ascir::ComputeType::kComputeLoad) &&
      (!optimize::ScheduleUtils::IsGatherLikeLoad(std::dynamic_pointer_cast<af::AscNode>(node)))) {
    bool link_to_store = false;
    bool link_to_vec = false;
    for (auto &out : node->outputs()) {
      GE_CHK_BOOL_RET_STATUS_NOLOG(out != nullptr, af::SUCCESS);  // 节点悬空认为合法
      for (auto &peer_input : out->anchor.GetPeerInDataAnchors()) {
        auto next_node = std::dynamic_pointer_cast<af::AscNode>(peer_input->GetOwnerNode());
        link_to_store = IsOps<Store>(next_node) ? true : link_to_store;
        link_to_vec = IsOps<Store>(next_node) ? link_to_vec : true;
      }
    }
    t.is_load_link_store_and_vec = link_to_store && link_to_vec;
    GELOGD("node:%s, tensor_id:%d, is_load_link_store_and_vec:%d", node->GetNamePtr(), static_cast<int32_t>(id),
           static_cast<int32_t>(t.is_load_link_store_and_vec));
  }
  return af::SUCCESS;
}

// 可以直接把标量操作数交给标量版接口（AscendC 的 Adds/Muls/Subs/Divs/Maxs/Mins/Ors/Ands）的二元计算节点；
// Pow 走独立的代码生成路径，Load/Store/Broadcast/Where/比较类消费者也不在其中，
// 归约结果经它们消费时保持原有处理
static bool IsScalarOperandBinaryComputeNode(const ascir::NodeView &node) {
  static const std::set<std::string> compute_nodes = {Div::Type,     TrueDiv::Type,   Mul::Type,
                                                      Add::Type,     Sub::Type,       Minimum::Type,
                                                      Maximum::Type, LogicalOr::Type, LogicalAnd::Type};
  return compute_nodes.count(node->GetType()) > 0U;
}

// 归约节点的输出在原始视图上各轴 repeats 全为 1（整行归约得到的标量），且全部消费者都直接把它当作标量操作数
// （其广播已在图优化阶段折叠）时，按 UB 标量处理：消费者取值后调用标量版接口，与原生 SoftmaxV2 等算子对行内
// 归约结果的处理一致。逐行归约结果（原始 repeats 不全为 1，仅按行分块后 repeats 才为 1）不满足条件，避免被
// 外提到循环外只计算一次。
bool Kernel::IsReduceOutputUsedAsScalarOperand(const ascir::NodeView &node) {
  const auto is_all_repeats_one = [](const std::vector<af::Expression> &repeats) {
    return std::all_of(repeats.begin(), repeats.end(), [](const af::Expression &repeat) {
      return af::SymbolicUtils::StaticCheckEq(repeat, af::sym::kSymbolOne) == af::TriBool::kTrue;
    });
  };
  for (const auto &output : node->outputs()) {
    if (output == nullptr) {
      continue;
    }
    GE_CHK_BOOL_RET_STATUS_NOLOG(is_all_repeats_one(output->attr.repeats), false);
    const auto &peer_inputs = output->anchor.GetPeerInDataAnchors();
    // 没有消费者的归约输出保持原有处理
    GE_CHK_BOOL_RET_STATUS_NOLOG(!peer_inputs.empty(), false);
    for (const auto &peer_input : peer_inputs) {
      const auto next_node = std::dynamic_pointer_cast<af::AscNode>(peer_input->GetOwnerNode());
      GE_CHK_BOOL_RET_STATUS_NOLOG(next_node != nullptr && IsScalarOperandBinaryComputeNode(next_node), false);
      const auto idx = static_cast<size_t>(peer_input->GetIdx());
      GE_CHK_BOOL_RET_STATUS_NOLOG(idx < next_node->inputs.Size(), false);
      GE_CHK_BOOL_RET_STATUS_NOLOG(is_all_repeats_one(next_node->inputs[idx].attr.repeats), false);
    }
  }
  return true;
}

Status Kernel::ParseOptimizeInfo(const ascir::NodeView &node, const ascir::TensorView &tensor) {
  // reduce 节点默认不按 ub_scalar 处理，除非其输出是整行归约的标量且已被消费者直接当作标量操作数
  std::set<std::string> force_non_ub_scalar = {Max::Type,
                                               Sum::Type,
                                               Min::Type,
                                               Mean::Type,
                                               Prod::Type,
                                               Any::Type,
                                               All::Type,
                                               Argmax::Type,
                                               ArgmaxWithValue::Type,
                                               Argmin::Type,
                                               ArgminWithValue::Type};
  ascir::TensorId id = tensor.attr.mem.tensor_id;
  auto tensor_ptr = this->tpipe.GetTensor(id);
  GE_CHK_BOOL_RET_STATUS(tensor_ptr != nullptr, af::FAILED, "Check[Param] tensor_ptr is nullptr");
  auto &t = *tensor_ptr;
  const bool keep_non_ub_scalar =
      force_non_ub_scalar.count(node->GetType()) > 0U && !IsReduceOutputUsedAsScalarOperand(node);
  t.is_ub_scalar = keep_non_ub_scalar ? false : t.is_ub_scalar;
  // 遍历下游节点不是白名单, 则返回, 下游节点是白名单
  GELOGD("node:%s, tensor_id:%d, is_ub_scalar:%d", node->GetNamePtr(), static_cast<int32_t>(id),
         static_cast<int32_t>(t.is_ub_scalar));
  bool is_all_link_vf = IsOutputOnlyLink2VFNode(tensor);
  GE_CHK_STATUS_RET(ParseUbScalarOptimizationInfo(node, t, id, is_all_link_vf));
  GE_CHK_STATUS_RET(JudgeIsLoadLinkStoreAndVec(node, t, id));
  ParseScalarNeedGenBlkTensors(node, id);

  return af::SUCCESS;
}

Status Kernel::ParseScalarNeedGenBlkTensors(const ascir::NodeView &node, ascir::TensorId id) {
  // 是scalar的节点，判断下是否支持 blk tensor 输入的 Ascir
  if (!IsOps<Scalar>(node) && !IsOps<ScalarData>(node) && !IsOps<IndexExpr>(node)) {
    return af::SUCCESS;
  }
  for (auto &out : node->outputs()) {
    GE_CHK_BOOL_EXEC(out != nullptr, continue);
    for (auto &peer_input : out->anchor.GetPeerInDataAnchors()) {
      auto next_node = std::dynamic_pointer_cast<af::AscNode>(peer_input->GetOwnerNode());
      if (IsSupportBlkTensorInput(next_node)) {
        this->tpipe.need_gen_blk_tensors.emplace_back(id);
        break;
      }
    }
  }
  return af::SUCCESS;
}

const TQue *TPipe::GetQue(const ascir::QueId id) const {
  auto iter = this->ques.find(id);
  GE_CHK_BOOL_EXEC(iter != this->ques.end(), return nullptr, "Codegen que[%d] not found", id);
  return &iter->second;
}

const TBuf &TPipe::GetBuf(const ascir::BufId id) const {
  auto iter = this->bufs.find(id);
  if (iter == this->bufs.end()) {
    GELOGE(af::FAILED, "Codegen buf[%d] not found", id);
    throw std::runtime_error("Buf not found " + to_string(id));
  }

  return iter->second;
}

const Tensor *TPipe::GetTensor(ascir::TensorId id) const {
  auto iter = tensors.find(id);
  GE_CHK_BOOL_EXEC(iter != tensors.end(), return nullptr, "Codegen tensor[%ld] not found", id);
  return &iter->second;
}

bool TPipe::HasTensor(ascir::TensorId id) const {
  return tensors.find(id) != tensors.end();
}

Tensor *TPipe::GetTensor(ascir::TensorId id) {
  auto iter = tensors.find(id);
  GE_CHK_BOOL_EXEC(iter != tensors.end(), return nullptr, "Codegen tensor[%ld] not found", id);
  return &iter->second;
}

Status TPipe::TensorAlloc(const Tensor &tensor, std::string &result) const {
  if (tensor.is_constant) {
    result = "";
    return af::SUCCESS;
  }

  std::stringstream ss;

  const Variable *buf;
  if (tensor.alloc_type == af::AllocType::kAllocTypeBuffer) {
    buf = &GetBuf(tensor.buf_id).buf;
  } else if (tensor.alloc_type == af::AllocType::kAllocTypeQueue) {
    auto t_que = GetQue(tensor.que_id);
    GE_CHK_BOOL_RET_STATUS(t_que != nullptr, af::FAILED, "Codegen que[%ld] not found", tensor.que_id);
    buf = &t_que->buf;
  } else if (tensor.alloc_type == af::AllocType::kAllocTypeGlobal) {
    buf = &tensor;
  } else {
    GELOGE(af::FAILED, "Codegen tensor[%ld, %s] alloc type[%d] not supported", tensor.id, tensor.name.c_str(),
           static_cast<int32_t>(tensor.alloc_type));
    return af::FAILED;
  }

  GE_CHK_BOOL_RET_STATUS(tensor.merge_scope == af::kIdNone, af::FAILED,
                         "Codegen tensor[%ld, %s] merge scope[%ld] not supported", tensor.id, tensor.name.c_str(),
                         tensor.merge_scope);

  std::string dtype_name;
  GE_CHK_STATUS_RET(Tensor::DtypeName(tensor.dtype, dtype_name), "Codegen get data type:%d failed",
                    static_cast<int32_t>(tensor.dtype));
  if (tensor.alloc_type == af::AllocType::kAllocTypeQueue) {
    ss << tensor << " = " << *buf << "[" << tensor.que_share_offset << "]" << ".template ReinterpretCast<" << dtype_name
       << ">();" << std::endl;
  } else {
    ss << tensor << " = " << *buf << ".template ReinterpretCast<" << dtype_name << ">();" << std::endl;
  }
  result = ss.str();
  return af::SUCCESS;
}

Status TPipe::InitTQueBuffers(const TQue &que, std::string &result) const {
  if (que.skip_init_for_simt_direct_gm) {
    result.clear();
    return af::SUCCESS;
  }
  stringstream ss;
  std::string blk_align;
  GE_CHK_STATUS_RET(KernelUtils::BlkAlign(ge::DT_UINT8, blk_align), "Codegen blk align failed");
  if (this->cv_fusion_type == ascir::CubeTemplateType::kUBFuse || !using_att_calc_qbt_size_) {
    if (using_global_tpipe_) {
      ss << "GetTPipePtr()->InitBuffer(" << que << ", " << que.buf_num << ", " << blk_align << "(" << que.size << "));";
    } else {
      ss << this->name << "." << "InitBuffer(" << que << ", " << que.buf_num << ", " << blk_align << "(" << que.size
         << "));";
    }
  } else {
    ss << "// ";
    ss << this->name << "." << "InitBuffer(" << que << ", " << que.buf_num << ", " << blk_align << "(" << que.size
       << "));" << std::endl;
    ss << this->name << "." << "InitBuffer(" << que << ", " << que.buf_num << ", t->q" << std::to_string(que.id)
       << "_size);";
  }
  result = ss.str();
  return af::SUCCESS;
}

Status TPipe::InitTBufBuffer(const TBuf &buf, std::string &result) const {
  stringstream ss;
  std::string blk_align;
  GE_CHK_STATUS_RET(KernelUtils::BlkAlign(ge::DT_UINT8, blk_align), "Codegen blk align failed");
  if (this->cv_fusion_type == ascir::CubeTemplateType::kUBFuse || !using_att_calc_qbt_size_) {
    if (using_global_tpipe_) {
      ss << "GetTPipePtr()->InitBuffer(" << buf << ", " << blk_align << "(" << buf.size << "));";
    } else {
      ss << this->name << "." << "InitBuffer(" << buf << ", " << blk_align << "(" << buf.size << "));";
    }
  } else {
    ss << "// ";
    ss << this->name << "." << "InitBuffer(" << buf << ", " << blk_align << "(" << buf.size << "));" << std::endl;
    ss << this->name << "." << "InitBuffer(" << buf << ", t->b" << std::to_string(buf.id) << "_size);";
  }

  result = ss.str();
  return af::SUCCESS;
}

std::string TPipe::TensorSizeCalc() const {
  stringstream ss;

  for (const auto &pair : this->tensors) {
    const auto &t = pair.second;
    if (t.alloc_type == af::AllocType::kAllocTypeQueue) {
      const TQue *que = GetQue(t.que_id);
      if (que != nullptr && que->skip_init_for_simt_direct_gm) {
        continue;
      }
      ss << t.size.DefineConst(this->tiler.TensorVectorizedSize(t)) << std::endl;
      ss << t.que_buf_num.DefineConst(to_string(t.que_buf_num_value)) << std::endl;
    } else if (t.alloc_type == af::AllocType::kAllocTypeBuffer) {
      ss << t.size.DefineConst(this->tiler.TensorVectorizedSize(t)) << std::endl;
    }
  }
  return ss.str();
}

std::string TPipe::TensorActualSizeCalc(const ascir::TensorId id) const {
  stringstream ss;
  auto t_ptr = GetTensor(id);
  GE_CHK_BOOL_EXEC(t_ptr != nullptr, return "", "t_ptr nullptr");
  auto &t = *t_ptr;
  if (this->cv_fusion_type != ascir::CubeTemplateType::kUBFuse) {
    ss << t.actual_size.Str() << " = " << this->tiler.TensorActualSize(t) << ";";
  } else if (!this->is_inductor && !this->is_dynamic && cv_output_broadcast) {
    const auto rows = CvRows(t);
    const auto columns = CvColumns(t);
    const auto actual_size = t.is_ub_scalar
                                 ? "1"
                                 : (t.id == cube_output_tensor_id ? "(" + rows + " - 1) * curAlignN + " + columns
                                                                  : rows + " * " + GenBlockAlignNExpr(t, columns));
    ss << t.actual_size.Str() << " = " << actual_size << ";";
  } else if (this->is_dynamic && !this->is_conv2d) {
    // CV UB tensors use the current fragment layout, not the original graph axes.
    const std::string actual_size = t.is_ub_scalar ? "1" : "curAivM * " + GenBlockAlignNExpr(t, "curAivN");
    ss << t.actual_size.Str() << " = " << actual_size << ";";
  } else {
    // Static CV and Conv callbacks also update actual_size; preserve their writable member.
    ss << t.actual_size.Str() << " = " << this->tiler.TensorActualSize(t) << ";";
  }
  ss << std::endl;

  return ss.str();
}

Status TPipe::MergeScopeSizeCalc(std::string &result) const {
  stringstream ss;

  for (const auto &pair : this->merge_scopes) {
    const auto &merge_scope = pair.second;
    stringstream tensor_size_sum;
    stringstream tensor_bufnum_max;

    tensor_size_sum << KernelUtils::Sum() << "(";
    tensor_bufnum_max << KernelUtils::Max() << "(";

    bool first = true;
    for (auto tid : merge_scope.tensors) {
      auto tensor = this->tensors.find(tid);
      if (tensor == this->tensors.end()) {
        GELOGE(af::FAILED, "Codegen tensor[%ld] not found", tid);
        return af::FAILED;
      }

      if (tensor->second.alloc_type != af::AllocType::kAllocTypeQueue &&
          tensor->second.alloc_type != af::AllocType::kAllocTypeBuffer) {
        GELOGE(af::FAILED, "Codegen tensor[%ld] is not alloc from que/buf", tid);
        return af::FAILED;
      }

      if (first) {
        first = false;
      } else {
        tensor_size_sum << ", ";
        if (tensor->second.alloc_type == af::AllocType::kAllocTypeQueue) {
          tensor_bufnum_max << ", ";
        }
      }

      std::string dtype_name;
      GE_CHK_STATUS_RET(Tensor::DtypeName(tensor->second.dtype, dtype_name), "Codegen get data type:%d failed",
                        static_cast<int32_t>(tensor->second.dtype));
      tensor_size_sum << tensor->second.size << " * " << "sizeof(" << dtype_name << ")";
      if (tensor->second.alloc_type == af::AllocType::kAllocTypeQueue) {
        tensor_bufnum_max << tensor->second.que_buf_num;
      }
    }

    tensor_size_sum << ")";
    tensor_bufnum_max << ")";

    ss << merge_scope.size.DefineConst(tensor_size_sum.str()) << std::endl;
    ss << merge_scope.buf_num.DefineConst(tensor_bufnum_max.str()) << std::endl;
  }

  result = ss.str();
  return af::SUCCESS;
}

Status TPipe::LocalTQueAlloc(std::string &result) const {
  stringstream ss;

  for (auto &[id, que] : this->ques) {
    if (id == this->cube_output_que_id || que.skip_init_for_simt_direct_gm) {
      continue;
    }
    // 规模表达式 = Max(合并域项, 非合并张量项, 共享组项): 三类项按此顺序独立追加
    stringstream tensor_size_max;
    stringstream tensor_bufnum_max;

    tensor_size_max << KernelUtils::Max() << "(";
    tensor_bufnum_max << KernelUtils::Max() << "(";

    bool is_first = true;

    GE_CHK_STATUS_RET(AppendMergeScopeMaxTerms(*this, que, tensor_size_max, tensor_bufnum_max, is_first),
                      "Codegen append merge scope max terms failed");
    GE_CHK_STATUS_RET(AppendNotMergeTensorMaxTerms(*this, que, tensor_size_max, tensor_bufnum_max, is_first),
                      "Codegen append not merge tensor max terms failed");
    GE_CHK_STATUS_RET(AppendShareGroupMaxTerms(*this, que, tensor_size_max),
                      "Codegen append share group max terms failed");

    tensor_size_max << ")";
    tensor_bufnum_max << ")";

    GenLocalTQueDefine(ss, que, tensor_size_max.str(), tensor_bufnum_max.str(),
                       this->cv_fusion_type == ascir::CubeTemplateType::kUBFuse, using_att_calc_qbt_size_);
    // 两段式：que的buf句柄（q<id>_buf）随TQue对象在此头部声明，各Alloc/Deque站点一律
    // 赋值（TQue::AllocBuf/DequeBuf）——声明不再钉在首次调用点所在的for体内；
    // UBFuse分支不声明TQue对象，buf句柄由CV路径自行管理
    if (this->cv_fusion_type != ascir::CubeTemplateType::kUBFuse) {
      ss << que.buf.AsArg() << ";" << std::endl;
    }
    std::string init;
    if (common_queue_split_plan != nullptr && id == common_queue_split_plan->queue_id) {
      GE_ASSERT_SUCCESS(common_queue_split_plan->GenerateQueueInit(*this, que, init));
    } else {
      GE_CHK_STATUS_RET(this->InitTQueBuffers(que, init), "Codegen init tque buffers failed");
    }
    ss << init << std::endl;
  }

  result = ss.str();
  return af::SUCCESS;
}

Status TPipe::BlkTensorAllocAndInit(std::string &result) const {
  // 遍历所有需要生成blk tensor 的 tensor id
  stringstream ss;
  // 常量值相同的 scalar blk tensor 共享同一份 TBuf + Duplicate，其余直接别名复用。
  // 这类 tensor 只作为只读输入使用，别名与原实现严格等价，但能避免 scalar TBuf 数量爆炸。
  const auto canonical = this->ScalarBlkTensorCanonicalMap();
  for (auto &id : this->need_gen_blk_tensors) {
    auto tensor_ptr = this->GetTensor(id);
    GE_CHK_BOOL_RET_STATUS(tensor_ptr != nullptr, af::FAILED,
                           "BlkTensorAllocAndInit failed: tensor id[%ld] in need_gen_blk_tensors not found", id);
    std::string scalar_t_buf_name = tensor_ptr->name + "_tbuf";
    std::string scalar_local_blk_tensor_name = "local_blk_tensor_of_" + tensor_ptr->name;
    const auto canonical_id = canonical.find(id);
    if (canonical_id != canonical.cend() && canonical_id->second != id) {
      const auto first_ptr = this->GetTensor(canonical_id->second);
      GE_CHK_BOOL_RET_STATUS(first_ptr != nullptr, af::FAILED, "BlkTensorAllocAndInit dedup tensor failed");
      ss << "LocalTensor<" << tensor_ptr->type << "> " << scalar_local_blk_tensor_name << " = local_blk_tensor_of_"
         << first_ptr->name << ";" << std::endl;
      continue;
    }
    // const_value 可能为空，此时需要由 const_value_expr 生成常量表达式，不能直接使用空串
    const auto const_value = this->ScalarBlkTensorConstValue(*tensor_ptr);
    const bool is_int4 = IsInt4ScalarBlkTensor(*tensor_ptr);
    const uint32_t tbuf_size = ScalarBlkTensorTBufBytes(*tensor_ptr);
    ss << "TBuf<TPosition::VECCALC> " << scalar_t_buf_name << ";" << std::endl;
    if (using_global_tpipe_) {
      ss << "GetTPipePtr()->InitBuffer(" << scalar_t_buf_name << ", " << tbuf_size << ");" << std::endl;
    } else {
      ss << "tpipe.InitBuffer(" << scalar_t_buf_name << ", " << tbuf_size << ");" << std::endl;
    }
    ss << "LocalTensor<" << tensor_ptr->type << "> " << scalar_local_blk_tensor_name << " = " << scalar_t_buf_name
       << ".Get<" << tensor_ptr->type << ">();" << std::endl;
    if (is_int4) {
      EmitScalarBlkTensorHalfStaging(ss, scalar_t_buf_name, scalar_local_blk_tensor_name, true);
    }
    EmitScalarBlkTensorFill(ss, *tensor_ptr, scalar_local_blk_tensor_name, const_value);
  }
  result = ss.str();
  return af::SUCCESS;
}

std::string TPipe::Int64DupScratchAlloc() const {
  if (!NeedInt64DupScratchAlloc(*this)) {
    return "";
  }
  std::stringstream ss;
  // 申请 512 字节临时空间，供 int64/uint64 Duplicate 的向量实现使用。
  ss << "TBuf<TPosition::VECCALC> " << kInt64DupScratchTensor << "_buffer;" << std::endl;
  if (using_global_tpipe_) {
    ss << "GetTPipePtr()->InitBuffer(" << kInt64DupScratchTensor << "_buffer, 16 * 16 * sizeof(uint16_t));"
       << std::endl;
  } else {
    ss << "tpipe.InitBuffer(" << kInt64DupScratchTensor << "_buffer, 16 * 16 * sizeof(uint16_t));" << std::endl;
  }
  ss << "LocalTensor<uint8_t> " << kInt64DupScratchTensor << " = " << kInt64DupScratchTensor
     << "_buffer.Get<uint8_t>();" << std::endl;
  return ss.str();
}

std::string TPipe::GenDuplicateBufAlloc(
    const std::set<std::pair<std::string, std::string>> &pre_api_extract_dup) const {
  std::stringstream ss;
  int32_t i = 1;
  for (auto [const_val, const_dtype] : pre_api_extract_dup) {
    const std::string index_str = std::to_string(i);
    ss << "TBuf<TPosition::VECCALC> builtin_tmp_buffer_" << index_str << ";" << std::endl;
    if (using_global_tpipe_) {
      ss << "GetTPipePtr()->InitBuffer(builtin_tmp_buffer_" << index_str << ", ONE_BLK_SIZE);" << std::endl;
    } else {
      ss << "tpipe.InitBuffer(builtin_tmp_buffer_" << index_str << ", ONE_BLK_SIZE);" << std::endl;
    }
    ss << "LocalTensor<uint8_t> builtin_tmp_buf_" << index_str << " = builtin_tmp_buffer_" << index_str
       << ".Get<uint8_t>();" << std::endl;
    std::string local_tensor_name = "local_blk_tensor_of_" + const_dtype + "_" + const_val;
    ss << "LocalTensor<" << const_dtype << "> " << local_tensor_name << " = builtin_tmp_buf_" << index_str
       << ".template ReinterpretCast<" << const_dtype << ">();" << std::endl;
    if (const_dtype == "half" || const_dtype == "float" || const_dtype == "double") {
      const_val += ".0";
    }
    ss << "Duplicate(" << local_tensor_name << "[0], (" << const_dtype << ")" << const_val << ", ONE_BLK_SIZE / sizeof("
       << const_dtype << "));" << std::endl;
    i++;
  }
  return ss.str();
}

bool TPipe::ShouldMergeTBufs() const {
  if (this->cv_fusion_type == ascir::CubeTemplateType::kUBFuse || !using_att_calc_qbt_size_) {
    return false;
  }
  if (this->bufs.size() < kMergeTBufMinCount) {
    return false;
  }
  for (const auto &pair : this->bufs) {
    if (pair.second.position != af::Position::kPositionVecCalc) {
      return false;
    }
  }
  return true;
}

bool TPipe::ShouldDedupScalarBlkTensors() const {
  if (this->cv_fusion_type == ascir::CubeTemplateType::kUBFuse) {
    return false;
  }
  return this->need_gen_blk_tensors.size() >= kDedupScalarMinCount;
}

// scalar blk tensor 的 Duplicate 常量实参：优先用已折叠的 const_value，为空时回退到 const_value_expr。
std::string TPipe::ScalarBlkTensorConstValue(const Tensor &tensor) const {
  return tensor.const_value.empty() ? tiler.Size(tensor.const_value_expr, true) : tensor.const_value;
}

// 常量值相同的 scalar blk tensor 只保留一份 TBuf + Duplicate：返回 id -> 首个同常量 tensor 的 id。
// 关闭去重时返回空 map，调用方退化为"每个 tensor 独立分配"的原行为。
std::map<ascir::TensorId, ascir::TensorId> TPipe::ScalarBlkTensorCanonicalMap() const {
  std::map<ascir::TensorId, ascir::TensorId> canonical;
  if (!this->ShouldDedupScalarBlkTensors()) {
    return canonical;
  }
  std::map<std::string, ascir::TensorId> first_of_const;
  for (const auto &id : this->need_gen_blk_tensors) {
    const auto tensor_ptr = this->GetTensor(id);
    if (tensor_ptr == nullptr) {
      continue;
    }
    const auto const_value = this->ScalarBlkTensorConstValue(*tensor_ptr);
    // Duplicate 的实参（dtype + 常量值 + 必要时的 int64 临时 buffer）即去重 key
    stringstream duplicate_args;
    duplicate_args << "static_cast<" << tensor_ptr->type << ">(" << const_value << "), static_cast<uint64_t>(32/"
                   << "sizeof(" << tensor_ptr->type << "))" << Int64DupScratchArg(tensor_ptr->dtype);
    const auto inserted = first_of_const.emplace(duplicate_args.str(), id);
    canonical.emplace(id, inserted.first->second);
  }
  return canonical;
}

// 按 LocalTBufAllocLoopTwice 的实际分配顺序收集 buf id：先连续 buf，再非 tmp 复用 buf，最后 tmp 复用 buf
Status TPipe::TBufAllocOrder(std::vector<ascir::BufId> &order) const {
  order.clear();
  std::set<ascir::BufId> allocated;
  for (const auto buf_id : this->contiguous_buf_ids) {
    const auto it = this->bufs.find(buf_id);
    GE_ASSERT_TRUE(it != this->bufs.cend(), "Codegen merged tbuf buf not found, buf_id = %ld", buf_id);
    order.emplace_back(buf_id);
    allocated.emplace(buf_id);
  }
  for (const auto &pair : this->bufs) {
    if (allocated.count(pair.first) > 0U || pair.second.tmp_buf_reuse) {
      continue;
    }
    order.emplace_back(pair.first);
  }
  for (const auto &pair : this->bufs) {
    if (pair.second.tmp_buf_reuse) {
      order.emplace_back(pair.first);
    }
  }
  return af::SUCCESS;
}

Status TPipe::MergedTBufPreamble(const std::vector<ascir::BufId> &order, std::string &result) const {
  GE_CHK_BOOL_RET_STATUS(!order.empty(), af::FAILED, "Codegen merged tbuf order is empty");
  stringstream ss;
  for (size_t i = 0U; i < order.size(); i++) {
    ss << "uint32_t " << MergedTBufOffsetName(order[i]) << " = ";
    if (i == 0U) {
      ss << "0u";
    } else {
      ss << MergedTBufOffsetName(order[i - 1U]) << " + " << TBufBlkAlignedSizeExpr(order[i - 1U]);
    }
    ss << ";" << std::endl;
  }
  const std::string total_size = MergedTBufOffsetName(order.back()) + " + " + TBufBlkAlignedSizeExpr(order.back());
  ss << "TBuf<TPosition::VECCALC> " << kMergedTBufName << ";" << std::endl;
  if (using_global_tpipe_) {
    ss << "GetTPipePtr()->InitBuffer(" << kMergedTBufName << ", " << total_size << ");" << std::endl;
  } else {
    ss << "tpipe.InitBuffer(" << kMergedTBufName << ", " << total_size << ");" << std::endl;
  }
  result = ss.str();
  return af::SUCCESS;
}

Status TPipe::LocalTBufAlloc(const TBuf &buf, std::string &result, const bool with_define) const {
  return this->LocalTBufAlloc(buf, result, with_define, "", "");
}

Status TPipe::LocalTBufAlloc(const TBuf &buf, std::string &result, const bool with_define,
                             const std::string &merged_buf, const std::string &offset_expr) const {
  stringstream ss;
  std::string reuse_dtype_name = "";
  std::vector<const Tensor *> reuse_buf_tensors;
  bool is_buf_reuse = true;
  stringstream tensor_size_max;
  const bool is_merged = !merged_buf.empty();

  GE_CHK_STATUS_RET(ParseTBufReuse(buf, reuse_dtype_name, is_buf_reuse, reuse_buf_tensors, tensor_size_max),
                    "Codegen parse tbuf reuse failed");
  if (this->cv_fusion_type == ascir::CubeTemplateType::kUBFuse) {
    ss << buf.size.DefineConst(tensor_size_max.str()) << std::endl;
  } else if (!using_att_calc_qbt_size_) {
    ss << buf.size.DefineConst(tensor_size_max.str()) << std::endl;
    if (!is_merged) {
      ss << buf.Define() << std::endl;
    }
  } else {
    ss << "// " << buf.size.DefineConst(tensor_size_max.str()) << std::endl;
    if (!is_merged) {
      ss << buf.Define() << std::endl;
    }
  }
  // 两段式：buf句柄（b<id>_buf）在此头部声明（merged/非merged 路径均需句柄），站点一律赋值
  // （AllocTBufTensor 调用 AllocBuf(false, ...)）。with_define=false 的调用方自行管理声明
  // （保持其原行为），不在此重复声明；UBFuse 分支不声明句柄，由 CV 路径自行解决
  if (with_define && this->cv_fusion_type != ascir::CubeTemplateType::kUBFuse) {
    ss << buf.buf.AsArg() << ";" << std::endl;
  }
  if (!is_merged) {
    std::string init;
    GE_CHK_STATUS_RET(this->InitTBufBuffer(buf, init), "Codegen init tbuf buffer failed");
    ss << init << std::endl;
  }

  GE_CHK_STATUS_RET(this->AllocTBufTensor(buf, with_define, is_buf_reuse, is_merged, merged_buf, offset_expr,
                                          reuse_dtype_name, reuse_buf_tensors, ss),
                    "Codegen tensor allocation failed");
  result = ss.str();
  return af::SUCCESS;
}

Status TPipe::AllocTBufTensor(const TBuf &buf, const bool with_define, const bool is_buf_reuse, const bool is_merged,
                              const std::string &merged_buf, const std::string &offset_expr,
                              const std::string &reuse_dtype_name, const std::vector<const Tensor *> &reuse_buf_tensors,
                              std::stringstream &ss) const {
  if (!is_buf_reuse) {
    // 两段式：b<id>_buf 句柄已在 LocalTBufAlloc 头部声明，站点一律赋值（AllocBuf(false, ...)）
    ss << (is_merged ? buf.AllocBuf(false, merged_buf, offset_expr) : buf.AllocBuf(false)) << std::endl;
    return af::SUCCESS;
  }
  const auto &first_tensor = reuse_buf_tensors[0];
  ss << (is_merged ? buf.AllocBuf(first_tensor->name, reuse_dtype_name, with_define, merged_buf, offset_expr)
                   : buf.AllocBuf(first_tensor->name, reuse_dtype_name, with_define))
     << std::endl;
  for (size_t i = 0UL; i < reuse_buf_tensors.size(); i++) {
    reuse_buf_tensors[i]->no_need_realloc = true;
    if (i == 0UL) {
      continue;
    }
    if (with_define) {
      ss << "LocalTensor<" << reuse_dtype_name << "> ";
    }
    ss << reuse_buf_tensors[i]->name << " = " << first_tensor->name << ";" << std::endl;
  }
  return af::SUCCESS;
}

Status TPipe::LocalTBufAllocMerged(const std::vector<ascir::BufId> &order, const bool with_define,
                                   std::string &result) const {
  stringstream ss;
  std::string tmp;
  GE_CHK_STATUS_RET(this->MergedTBufPreamble(order, tmp), "Codegen merged tbuf preamble failed");
  ss << tmp;
  for (const auto buf_id : order) {
    const auto it = this->bufs.find(buf_id);
    GE_ASSERT_TRUE(it != this->bufs.cend(), "Codegen merged tbuf buf not found, buf_id = %ld", buf_id);
    const auto &buf = it->second;
    GE_CHK_STATUS_RET(this->LocalTBufAlloc(buf, tmp, with_define, kMergedTBufName, MergedTBufOffsetName(buf_id)),
                      "Codegen TBuf alloc failed(merged).");
    ss << tmp;
    if (buf.tmp_buf_reuse) {
      ss << this->AllocTmpBuf(buf, with_define, kMergedTBufName, MergedTBufOffsetName(buf_id));
    }
  }
  result = ss.str();
  return af::SUCCESS;
}

Status TPipe::LocalTBufAllocLoopTwice(std::string &result, const bool with_define) const {
  stringstream ss;
  std::string tmp;
  if (this->ShouldMergeTBufs()) {
    std::vector<ascir::BufId> order;
    GE_CHK_STATUS_RET(this->TBufAllocOrder(order), "Codegen merged tbuf alloc order failed");
    GE_CHK_STATUS_RET(this->LocalTBufAllocMerged(order, with_define, tmp), "Codegen merged tbuf alloc failed");
    ss << tmp;
    ss << std::endl;
    result = ss.str();
    return af::SUCCESS;
  }
  // 优先分配需要连续的TBuf, 不会与tmp buf进行复用
  for (const auto buf_id : this->contiguous_buf_ids) {
    const auto it = this->bufs.find(buf_id);
    GE_ASSERT_TRUE(it != this->bufs.cend(), "buf not found, buf_id = %ld", buf_id);
    const auto &buf = it->second;
    GE_CHK_STATUS_RET(this->LocalTBufAlloc(buf, tmp, with_define), "Codegen TBuf alloc failed(no tmp buf).");
    ss << tmp;
  }
  std::set<ascir::BufId> allocated{this->contiguous_buf_ids.cbegin(), this->contiguous_buf_ids.cend()};
  for (auto &pair : this->bufs) {
    if (allocated.find(pair.first) != allocated.end()) {
      continue;
    }
    auto &buf = pair.second;
    if (!buf.tmp_buf_reuse) {
      GE_CHK_STATUS_RET(this->LocalTBufAlloc(buf, tmp, with_define), "Codegen TBuf alloc failed(no tmp buf).");
      ss << tmp;
    }
  }
  for (auto &pair : this->bufs) {
    auto &buf = pair.second;
    if (buf.tmp_buf_reuse) {
      GE_CHK_STATUS_RET(this->LocalTBufAlloc(buf, tmp, with_define), "Codegen TBuf alloc failed(tmp buf).");
      ss << tmp;
      ss << this->AllocTmpBuf(buf, with_define);
    }
  }
  ss << std::endl;
  result = ss.str();
  return af::SUCCESS;
}

Status TPipe::LocalTensorQueBufAlloc(std::string &result) const {
  stringstream ss;
  std::string tmp;
  ss << this->TensorSizeCalc();
  GE_CHK_STATUS_RET(this->MergeScopeSizeCalc(tmp), "Codegen merge scope size failed");
  ss << tmp;
  ss << std::endl;
  GE_CHK_STATUS_RET(this->LocalTQueAlloc(tmp), "Codegen alloc local tque failed");
  ss << tmp;
  GE_CHK_STATUS_RET(this->LocalTBufAllocLoopTwice(tmp), "Codegen alloc local tbuf failed");
  ss << tmp << std::endl;
  if (this->cv_fusion_type != ascir::CubeTemplateType::kUBFuse) {
    GE_CHK_STATUS_RET(this->SiteAllocTensorDefine(tmp), "Codegen define site alloc tensor failed");
    ss << tmp << std::endl;
  }

  result = ss.str();
  return af::SUCCESS;
}

Status TPipe::SiteAllocTensorDefine(std::string &result) const {
  stringstream ss;
  for (const auto &pair : this->tensors) {
    const auto &t = pair.second;
    if (t.alloc_type != af::AllocType::kAllocTypeQueue && t.alloc_type != af::AllocType::kAllocTypeBuffer) {
      continue;
    }
    if (!t.is_constant && !t.no_need_realloc) {
      ss << t.AsArg() << ";" << std::endl;
    }
    ss << t.actual_size.AsArg() << ";" << std::endl;
  }
  result = ss.str();
  return af::SUCCESS;
}

std::string TPipe::SyncMte3ToMte2(const Tensor in_tensor) const {
  stringstream ss;
  std::string event_name = in_tensor.Str() + "_e";
  std::string sync_name = in_tensor.Str() + "_s";

  ss << "auto " << event_name << " = tpipe.AllocEventID<HardEvent::MTE3_MTE2>();" << std::endl
     << "TQueSync<PIPE_MTE3, PIPE_MTE2> " << sync_name << ";" << std::endl
     << sync_name << ".SetFlag(" << event_name << ");" << std::endl
     << sync_name << ".WaitFlag(" << event_name << ");" << std::endl
     << "tpipe.ReleaseEventID<HardEvent::MTE3_MTE2>(" << event_name << ");" << std::endl;
  return ss.str();
}

std::string TPipe::SyncMte2ToMte3(const Tensor in_tensor) const {
  stringstream ss;
  std::string event_name = in_tensor.Str() + "_e";
  std::string sync_name = in_tensor.Str() + "_s";

  ss << "auto " << event_name << " = tpipe.AllocEventID<HardEvent::MTE2_MTE3>();" << std::endl
     << "TQueSync<PIPE_MTE2, PIPE_MTE3> " << sync_name << ";" << std::endl
     << sync_name << ".SetFlag(" << event_name << ");" << std::endl
     << sync_name << ".WaitFlag(" << event_name << ");" << std::endl
     << "tpipe.ReleaseEventID<HardEvent::MTE2_MTE3>(" << event_name << ");" << std::endl;
  return ss.str();
}

std::string TPipe::SyncMte3ToVec(const Tensor in_tensor) const {
  stringstream ss;
  std::string event_name = in_tensor.Str() + "_e_mte3_2_v";
  std::string sync_name = in_tensor.Str() + "_s_mte3_2_v";

  // MTE3->V 同步仅 vector 核有效；分核架构（A5 等）的 cube pass 中 PIPE_V 非法，
  // 对齐 kernel_event.h 官方 API 的裁剪方式，用 SPLIT_CORE_CUBE 在 cube pass 裁掉。
  ss << "#ifndef SPLIT_CORE_CUBE" << std::endl
     << "auto " << event_name << " = tpipe.AllocEventID<HardEvent::MTE3_V>();" << std::endl
     << "TQueSync<PIPE_MTE3, PIPE_V> " << sync_name << ";" << std::endl
     << sync_name << ".SetFlag(" << event_name << ");" << std::endl
     << sync_name << ".WaitFlag(" << event_name << ");" << std::endl
     << "tpipe.ReleaseEventID<HardEvent::MTE3_V>(" << event_name << ");" << std::endl
     << "#endif" << std::endl;
  return ss.str();
}

// MTE2产出TBuf后V侧消费前的完成等待，用于外提Load的数据同步（对齐MTE2_S事件使用模式，
// 不依赖局部tpipe对象，外提前导场景通用）。
std::string TPipe::SyncMte2ToVec(const Tensor in_tensor) const {
  stringstream ss;
  const std::string event_name = in_tensor.Str() + "_mte2_v_event";

  ss << "auto " << event_name << " = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));" << std::endl
     << "SetFlag<HardEvent::MTE2_V>(" << event_name << ");" << std::endl
     << "WaitFlag<HardEvent::MTE2_V>(" << event_name << ");" << std::endl;
  return ss.str();
}

Status TPipe::CollectQues(const ascir::ImplGraph &graph) {
  adaptive_queue_buffers = ascgen_utils::UsesAdaptiveQueueBuffers(graph);
  QueCollection collection;
  for (auto node : graph.GetAllNodes()) {
    if (node->attr.api.type == ge::ApiType::kAPITypeBuffer) {
      continue;
    }
    for (const auto &out_tensor : node->outputs()) {
      if (out_tensor->attr.mem.alloc_type != af::AllocType::kAllocTypeQueue) {
        continue;
      }
      const int64_t tensor_que_id = out_tensor->attr.que.id;
      const bool uses_direct_gm = ascgen_utils::indirect_load::GetTemplateBehavior(node).uses_direct_gm_pipeline;
      auto [direct_gm_iter, inserted] = collection.direct_gm_ques.emplace(tensor_que_id, uses_direct_gm);
      if (!inserted) {
        direct_gm_iter->second = direct_gm_iter->second && uses_direct_gm;
      }
      if (out_tensor->attr.mem.position == af::Position::kPositionVecIn) {
        collection.que_id_to_src_position.emplace(tensor_que_id, out_tensor->attr.mem.position);

        std::set<std::string> peer_node_types;
        for (const auto &peer_in_anchor : out_tensor->anchor.GetPeerInDataAnchorsPtr()) {
          if (peer_in_anchor != nullptr && peer_in_anchor->GetOwnerNodeBarePtr() != nullptr) {
            peer_node_types.emplace(peer_in_anchor->GetOwnerNodeBarePtr()->GetType());
          }
        }
        if ((peer_node_types.size() == 1U) && *peer_node_types.begin() == Store::Type) {
          collection.need_bind_que_id.emplace(tensor_que_id);
        }
      } else if (out_tensor->attr.mem.position == af::Position::kPositionVecOut) {
        collection.que_id_to_src_position.emplace(tensor_que_id, out_tensor->attr.mem.position);
      }
    }
  }
  return AllocateQues(*this, collection);
}

void TPipe::SetUsingAttCalcQBTSizeConfig(bool using_att_calc_qbt_size) {
  using_att_calc_qbt_size_ = using_att_calc_qbt_size;
}

void TPipe::SetUsingGlobalTpipe(bool using_global_tpipe) {
  using_global_tpipe_ = using_global_tpipe;
}

Kernel::Kernel(const std::string &kernel_name)
    : workspace_arg("workspace"),
      name(kernel_name),
      tiler(kernel_name + "TilingData", "t"),
      tpipe("tpipe", this->tiler),
      root_loop(af::kIdNone) {}

Kernel::~Kernel() {
  root_loop.Destruct();
}

std::shared_ptr<const CommonOutputReusePlan> CommonOutputReusePlan::Create(const ascir::FusedScheduledResult &fused,
                                                                           const ascir::ScheduledResult &scheduled,
                                                                           bool use_list_tensor) {
  if (use_list_tensor || scheduled.enable_group_parallel || scheduled.cube_type != ascir::CubeTemplateType::kCommon ||
      ascgen_utils::IsConv2DFusedScheduled(fused) || scheduled.schedule_groups.size() != 2U ||
      !HasFlatCommonTiling(fused) || fused.workspace_nodes.size() != 1U ||
      fused.gm_tensor_sizes.input_sizes.size() != fused.input_nodes.size() ||
      fused.gm_tensor_sizes.output_sizes.size() != fused.output_nodes.size()) {
    return nullptr;
  }
  auto plan = std::make_shared<CommonOutputReusePlan>();
  const auto &workspace = fused.workspace_nodes[0];
  plan->workspace_id = workspace->outputs[0].attr.mem.tensor_id;
  if (!CollectCommonOutputReuse(fused, scheduled, workspace->GetName(), *plan) ||
      !ValidateCommonWorkspaceViews(fused, scheduled, workspace->GetName(), *plan) ||
      !CollectCommonBufferSizes(fused, *plan)) {
    return nullptr;
  }
  if (plan->reuses_vector_output) {
    for (size_t i = 0U; i < scheduled.schedule_groups.size(); ++i) {
      if (!GetCommonCvCubeReuseOutputName(scheduled.schedule_groups, i).empty()) {
        plan->uses_legacy_vector_output = true;
      }
    }
  } else {
    // Preserve the original copy-elimination eligibility. Vector output reuse
    // explicitly retains any missing frontend dimensions in the tiling payload.
    for (const auto &group : scheduled.schedule_groups) {
      for (const auto &graph : group.impl_graphs) {
        if (!optimize::L2CacheHintManager::AllExprSymbolsInGraph(fused.gm_tensor_sizes, graph)) {
          return nullptr;
        }
      }
    }
  }
  return plan;
}

void CommonOutputReusePlan::PreserveShapeVars(const ascir::FusedScheduledResult &source,
                                              ascir::FusedScheduledResult &vector_result) {
  std::map<std::string, af::Expression> required;
  std::set<std::string> vector_names;
  for (const auto &results : source.node_idx_to_scheduled_results) {
    for (const auto &result : results) {
      const auto plan = Create(source, result, false);
      if (plan == nullptr || plan->uses_legacy_vector_output) {
        continue;
      }
      vector_names.insert(plan->vector_impl_names.begin(), plan->vector_impl_names.end());
      for (const auto &buffer : plan->buffer_sizes) {
        for (const auto &factor : buffer.second) {
          if (factor.IsVariableExpr()) {
            required.emplace(std::string(factor.Str().get()), factor);
          }
        }
      }
    }
  }
  if (required.empty()) {
    return;
  }
  for (auto &results : vector_result.node_idx_to_scheduled_results) {
    for (auto &result : results) {
      for (auto &group : result.schedule_groups) {
        std::set<std::string> fields;
        bool selected = false;
        for (const auto &graph : group.impl_graphs) {
          selected = selected || vector_names.count(graph.GetName()) != 0U;
        }
        if (selected) {
          // A declared size variable may be unused by the vector axes. Retain every
          // guard dimension as an input to each template and its tiling cache.
          for (const auto &var : group.runtime_shape_vars) {
            fields.insert(std::string(var.Str().get()));
          }
          for (const auto &var : required) {
            if (fields.insert(var.first).second) {
              group.runtime_shape_vars.push_back(var.second);
            }
          }
        }
      }
    }
  }
}

std::string CommonOutputReusePlan::GenerateGuard(const CodegenConfig &config, bool is_dynamic) const {
  // Legacy consumers have no external vector inputs. Keep their original
  // reuse proof without introducing runtime range checks or shape fields.
  if (uses_legacy_vector_output) {
    if (is_dynamic || config.is_inductor) {
      // Preserve the established AIC-only and AIV-only paths; exclude native MIX.
      if (config.is_inductor && config.launch_decouple) {
        return "const bool cv_reuse_common_output = cv_tiling_data.mix_mode != 1;\n";
      }
      return "constexpr bool cv_reuse_common_output = MIX_MODE != 1;\n";
    }
    return "#if defined(CV_SAFETY_FUSION_MIX_MODE) && !defined(CV_SAFETY_FUSION_AIV_ONLY)\n"
           "constexpr bool cv_reuse_common_output = false;\n#else\n"
           "constexpr bool cv_reuse_common_output = true;\n#endif\n";
  }
  std::stringstream ss;
  if (config.is_inductor) {
    ss << "#ifdef INDUCTOR_CONST_TILING_DATA\n"
          "const auto &cv_output_tiling = kConstTilingData.tiling_data;\n#else\n"
          "const auto &cv_output_tiling = t.tiling_data;\n#endif\n";
  } else if (is_dynamic) {
    ss << "const auto &cv_output_tiling = cv_tiling.tiling_data;\n";
  } else {
    ss << "const AutofuseTilingData cv_output_tiling{};\n";
  }
  ss << "bool cv_reuse_common_output = cv_output_tiling.workspace" << workspace_id << " == 0U;\n";
  if (reuses_vector_output) {
    // The layout proof covers the vector consumer, not a native AIV producer.
    // Keep MIX results in workspace until their in-place handoff is supported.
    if (is_dynamic || config.is_inductor) {
      ss << "cv_reuse_common_output = cv_reuse_common_output && "
         << (config.is_inductor && config.launch_decouple ? "cv_tiling_data.mix_mode" : "MIX_MODE") << " == 0;\n";
    } else {
      ss << "#ifdef CV_SAFETY_FUSION_MIX_MODE\ncv_reuse_common_output = false;\n#endif\n";
    }
  }
  size_t output_index = 0U;
  for (size_t i = 0U; i < buffer_sizes.size(); ++i) {
    if (buffer_sizes[i].first == output_name) {
      output_index = i;
    }
    const auto bytes = "cv_output_bytes_" + std::to_string(i);
    ss << "uint32_t " << bytes << " = 1U;\n";
    for (const auto &factor : buffer_sizes[i].second) {
      const auto value = factor.IsVariableExpr() ? "cv_output_tiling." + std::string(factor.Str().get())
                                                 : std::string(factor.Str().get());
      // A bounded 32-bit product uses a 64-bit intermediate. A full uint64
      // overflow check may lower to unsupported __multi3 on the device.
      ss << "if ((" << value << ") > 0 && static_cast<uint64_t>(" << value << ") <= UINT32_MAX && "
         << "static_cast<uint64_t>(" << bytes << ") * static_cast<uint32_t>(" << value << ") <= UINT32_MAX) { " << bytes
         << " *= static_cast<uint32_t>(" << value << "); } else { cv_reuse_common_output = false; }\n";
    }
    ss << "const uint64_t cv_output_addr_" << i << " = reinterpret_cast<uint64_t>(" << buffer_sizes[i].first << ");\n";
    ss << "cv_reuse_common_output = cv_reuse_common_output && " << bytes << " <= UINT64_MAX - cv_output_addr_" << i
       << ";\n";
  }
  const auto out_addr = "cv_output_addr_" + std::to_string(output_index);
  const auto out_size = "cv_output_bytes_" + std::to_string(output_index);
  ss << "cv_reuse_common_output = cv_reuse_common_output && " << out_addr << " != 0U;\n";
  for (size_t i = 0U; i < buffer_sizes.size(); ++i) {
    if (i == output_index) {
      continue;
    }
    const auto addr = "cv_output_addr_" + std::to_string(i);
    ss << "cv_reuse_common_output = cv_reuse_common_output && " << addr << " != 0U && (" << out_addr << " <= " << addr
       << " ? " << addr << " - " << out_addr << " >= " << out_size << " : " << out_addr << " - " << addr
       << " >= cv_output_bytes_" << i << ");\n";
  }
  return ss.str();
}

Status CommonOutputReusePlan::CreateDirectOutputGraph(const ascir::ImplGraph &source, ascir::ImplGraph &target) const {
  const auto copy = std::find_if(copy_stores.begin(), copy_stores.end(),
                                 [&](const auto &identity) { return identity.first == source.GetName(); });
  GE_ASSERT_TRUE(vector_impl_names.count(source.GetName()) == 1U);
  GE_ASSERT_TRUE(reuses_vector_output || copy != copy_stores.end());
  GE_ASSERT_TRUE(target.CopyFrom(source));
  // Keep node handles while removing the copied Store/Output from the private graph.
  af::AscNodePtr output;
  af::AscNodePtr gm;
  for (const auto &node : target.GetAllNodes()) {
    if (IsOps<Workspace>(node) && node->outputs[0].attr.mem.tensor_id == workspace_id) {
      gm = node;
    }
    if (IsOps<Output>(node) && GenValidName(node->GetName()) == output_name) {
      output = node;
    }
  }
  GE_ASSERT_NOTNULL(output);
  GE_ASSERT_NOTNULL(gm);
  if (!reuses_vector_output) {
    const auto store = target.FindNode(copy->second.c_str());
    GE_ASSERT_NOTNULL(store);
    GE_ASSERT_TRUE(store->GetInDataNodesSize() == 1U);
    const auto load = std::dynamic_pointer_cast<af::AscNode>(*store->GetInDataNodes().begin());
    GE_ASSERT_SUCCESS(optimize::ScheduleUtils::RemoveNode(target, output, gm->GetOutDataAnchor(0)));
    GE_ASSERT_SUCCESS(optimize::ScheduleUtils::RemoveNode(target, store, gm->GetOutDataAnchor(0)));
    if (load != nullptr && load->GetOutDataNodesSize() == 0U) {
      GE_ASSERT_SUCCESS(optimize::ScheduleUtils::RemoveNode(target, load, gm->GetOutDataAnchor(0)));
    }
  }
  // VF helper names come from their nodes, not the enclosing implementation name.
  for (const auto &node : target.GetAllNodes()) {
    if (IsOps<VectorFunc>(node)) {
      node->GetOpDesc()->SetName(node->GetName() + "_" + template_semantic::kOutputReuse);
    }
  }
  GE_ASSERT_SUCCESS(SetTemplateSemanticTransform(gm, template_semantic::kOutputReuse));
  return af::SUCCESS;
}

Status Kernel::BindWorkspaceInput(ascir::TensorId tensor_id, const std::string &input_name, size_t input_index) {
  GE_ASSERT_TRUE(!use_list_tensor_ && tpipe.tensors.count(tensor_id) != 0U);
  GE_ASSERT_TRUE(workspace_tensors.erase(tensor_id) == 1U);
  const auto offset_name = "workspace" + std::to_string(tensor_id);
  decltype(workspaces) retained_workspaces;
  for (const auto &workspace : workspaces) {
    if (workspace.Str() != offset_name) {
      retained_workspaces.emplace_back(workspace);
    }
  }
  workspaces.swap(retained_workspaces);
  // Variables have immutable names/types, so rebuild the private argument lists.
  decltype(outputs) retained_outputs;
  decltype(output_tensors) retained_tensors;
  for (size_t i = 0U; i < outputs.size(); ++i) {
    if (outputs[i].Str() != input_name) {
      retained_outputs.emplace_back(outputs[i]);
      retained_tensors.emplace_back(output_tensors[i]);
    }
  }
  outputs.swap(retained_outputs);
  output_tensors.swap(retained_tensors);
  inputs.emplace_back(GM_ADDR(input_name));
  input_tensors.emplace_back(tensor_id);
  input_name_to_index_[input_name] = input_index;
  // This is the former Workspace read: retain its existing cache policy.
  skip_l2_cache_hint_input_indices_.insert(input_index);
  return af::SUCCESS;
}

std::string Kernel::TilingKeyFuncDeclare(const std::string &impl_graph_name, const std::string &tiling_data) const {
  const char *flags[] = {"inline", "__aicore__"};
  const char *return_type = "void";

  std::stringstream ss;
  for (auto flag : flags) {
    ss << flag << " ";
  }
  ss << return_type << " ";
  ss << CamelToLowerSneak(impl_graph_name) << "(";
  if (use_list_tensor_) {
    ss << "ListTensorDesc &input_tensor_desc, ListTensorDesc &output_tensor_desc, ";
  } else {
    for (auto &input : this->inputs) {
      ss << input.AsArg() << ", ";
    }
    for (auto &output : this->outputs) {
      ss << output.AsArg() << ", ";
    }
  }
  ss << this->workspace_arg.AsArg() << ", ";
  for (auto &workspace : this->workspaces) {
    ss << workspace.AsArg() << ", ";
  }
  ss << "const " << tiling_data << " *t";
  ss << ")";
  return ss.str();
}

Status Kernel::GlobalTensorInit(std::string &result, const std::string &workspace_buffer_arg_override) const {
  std::stringstream ss;
  GE_CHK_STATUS_RET(AppendInputGlobalTensorInit(ss));
  GE_CHK_STATUS_RET(AppendOutputGlobalTensorInit(ss));
  GE_CHK_STATUS_RET(AppendConstTensorInit(ss));
  GE_CHK_STATUS_RET(AppendUbScalarTensorInit(ss));
  GE_CHK_STATUS_RET(AppendWorkspaceTensorInit(ss, workspace_buffer_arg_override));
  GE_CHK_STATUS_RET(GenL2CacheHintCode(ss));
  result = ss.str();
  return af::SUCCESS;
}

Status Kernel::AppendInputGlobalTensorInit(std::stringstream &ss) const {
  for (std::size_t i = 0; i < this->inputs.size(); i++) {
    const auto &tensor = this->tpipe.tensors.find(this->input_tensors[i]);
    if (tensor == this->tpipe.tensors.end()) {
      GELOGE(af::FAILED, "Codegen input tensor id[%ld] not found", this->input_tensors[i]);
      return af::FAILED;
    }
    if (tensor->second.is_constant) {
      continue;
    }

    ss << tensor->second.Define() << std::endl;
    std::string local_result;
    if (use_list_tensor_) {
      auto input_index = input_name_to_index_.at(this->inputs[i].Str());
      auto input = GM_ADDR("input_tensor_desc.GetDataPtr<__gm__ uint8_t>(" + std::to_string(input_index) + ")");
      GE_CHK_STATUS_RET(tensor->second.SetGlobalBuffer(input, "", local_result), "Codegen set global buffer failed");
    } else {
      GE_CHK_STATUS_RET(tensor->second.SetGlobalBuffer(this->inputs[i], "", local_result),
                        "Codegen set global buffer failed");
    }
    ss << local_result << std::endl;
  }
  return af::SUCCESS;
}

Status Kernel::AppendOutputGlobalTensorInit(std::stringstream &ss) const {
  for (std::size_t i = 0; i < this->outputs.size(); i++) {
    const auto &tensor = this->tpipe.tensors.find(this->output_tensors[i]);
    if (tensor == this->tpipe.tensors.end()) {
      GELOGE(af::FAILED, "Codegen output tensor id[%ld] not found", this->output_tensors[i]);
      return af::FAILED;
    }

    ss << tensor->second.Define() << std::endl;
    std::string local_result;
    if (use_list_tensor_) {
      auto output_index = output_name_to_index_.at(this->outputs[i].Str());
      auto output = GM_ADDR("output_tensor_desc.GetDataPtr<__gm__ uint8_t>(" + std::to_string(output_index) + ")");
      GE_CHK_STATUS_RET(tensor->second.SetGlobalBuffer(output, "", local_result), "Codegen set global buffer failed");
    } else {
      GE_CHK_STATUS_RET(tensor->second.SetGlobalBuffer(this->outputs[i], "", local_result),
                        "Codegen set global buffer failed");
    }
    ss << local_result << std::endl;
  }
  return af::SUCCESS;
}

Status Kernel::GenL2CacheHintCode(std::stringstream &ss) const {
  GE_CHK_BOOL_RET_SPECIAL_STATUS(gm_tensor_sizes_ == nullptr, af::SUCCESS, "no need to gen code for L2 cache hint");
  ss << "const int64_t kL2CacheSize = " << l2_size_ << ";" << std::endl;
  if (l2_hint_always_enabled_) {
    ss << "constexpr bool enable_l2_cache_hint = true;" << std::endl;
  } else {
    ss << "const int64_t total_gm_size = " << this->tiler.Size(gm_tensor_sizes_->total_size) << ";" << std::endl;
    ss << "const bool enable_l2_cache_hint = total_gm_size >= kL2CacheSize;" << std::endl;
  }
  std::vector<std::string> input_names;
  for (std::size_t i = 0; i < this->inputs.size(); i++) {
    const auto &tensor = this->tpipe.tensors.at(this->input_tensors[i]);
    if (tensor.is_constant) {
      continue;
    }
    const size_t input_index = input_name_to_index_.at(this->inputs[i].Str());
    if (skip_l2_cache_hint_input_indices_.find(input_index) == skip_l2_cache_hint_input_indices_.end()) {
      input_names.push_back(tensor.name);
    }
  }
  if (!input_names.empty()) {
    ss << "if (enable_l2_cache_hint) {" << std::endl;
    for (const auto &input_name : input_names) {
      ss << "  " << input_name << ".SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);" << std::endl;
    }
    ss << "}" << std::endl;
  }
  for (size_t i = 0; i < this->outputs.size(); i++) {
    const auto &tensor = this->tpipe.tensors.at(this->output_tensors[i]);
    size_t output_index = output_name_to_index_.at(this->outputs[i].Str());
    GE_ASSERT_TRUE(output_index < gm_tensor_sizes_->output_sizes.size(), "output_index[%zu] out of range[%zu]",
                   output_index, gm_tensor_sizes_->output_sizes.size());
    const auto &output_size = gm_tensor_sizes_->output_sizes[output_index];
    if (output_size.IsConstExpr()) {
      int64_t output_size_value = 0;
      GE_ASSERT_TRUE(output_size.GetConstValue(output_size_value));
      constexpr int64_t kL2SizeScaleThreshold = 2;
      if (output_size_value > (l2_size_ * kL2SizeScaleThreshold)) {
        ss << tensor.name << ".SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);" << std::endl;
      } else {
        GELOGD("outputs[%zu] is static-shaped, size = %ld, skip gen hint code", output_index, output_size_value);
      }
    } else {
      ss << "if (" << this->tiler.Size(output_size) << " > kL2CacheSize * 2) {" << std::endl;
      ss << "  " << tensor.name << ".SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);" << std::endl;
      ss << "}" << std::endl;
    }
  }
  return af::SUCCESS;
}

Status Kernel::AppendConstTensorInit(std::stringstream &ss) const {
  for (std::size_t i = 0; i < this->constant_tensors.size(); i++) {
    auto tensor = this->tpipe.tensors.find(this->constant_tensors[i]);
    if (tensor == this->tpipe.tensors.end()) {
      GELOGE(af::FAILED, "Codegen concat tensor id[%ld] not found", this->constant_tensors[i]);
      return af::FAILED;
    }
    GELOGD("const_value_expr: %s", tensor->second.const_value_expr.Str().get());

    string const_value = tensor->second.const_value.empty() ? tiler.Size(tensor->second.const_value_expr, true)
                                                            : tensor->second.const_value;
    ss << tensor->second.DefineScalarConst(const_value) << std::endl;
    GELOGD("Define ss value: %s", ss.str().c_str());
  }
  return af::SUCCESS;
}

Status Kernel::AppendUbScalarTensorInit(std::stringstream &ss) const {
  for (std::size_t i = 0; i < this->ub_scalar_tensors.size(); i++) {
    auto tensor = this->tpipe.tensors.find(this->ub_scalar_tensors[i]);
    GE_ASSERT_TRUE((tensor != this->tpipe.tensors.end()), "Codegen ub_scalar tensor id[%ld] not found",
                   this->ub_scalar_tensors[i]);

    std::string def_ub_scalar;
    GE_CHK_STATUS_RET(tensor->second.DefineUbScalar(def_ub_scalar));
    ss << def_ub_scalar;
    GELOGD("Define ub_scalar var: %s", def_ub_scalar.c_str());
  }
  return af::SUCCESS;
}

Status Kernel::AppendWorkspaceTensorInit(std::stringstream &ss,
                                         const std::string &workspace_buffer_arg_override) const {
  const auto workspace_buffer_arg =
      workspace_buffer_arg_override.empty() ? this->workspace_arg : GM_ADDR("workspace_reuse");
  if (!workspace_buffer_arg_override.empty()) {
    ss << workspace_buffer_arg.AsArg() << " = " << workspace_buffer_arg_override.c_str() << ";" << std::endl;
  }

  auto it_ws_tensors = this->workspace_tensors.begin();
  for (size_t i = 0UL; i < this->workspaces.size(); i++) {
    GELOGD("Define workspace tensor id: %ld", it_ws_tensors->first);
    auto tensor = this->tpipe.tensors.find(it_ws_tensors->first);
    if (tensor == this->tpipe.tensors.end()) {
      GELOGE(af::FAILED, "Codegen workspace tensor id[%ld] not found", it_ws_tensors->first);
      return af::FAILED;
    }

    ss << tensor->second.Define() << std::endl;
    std::stringstream offset_ss;
    offset_ss << this->workspaces[i];
    std::string local_result;
    GE_CHK_STATUS_RET(tensor->second.SetGlobalBuffer(workspace_buffer_arg, offset_ss.str(), local_result),
                      "Codegen set global buffer failed");
    ss << local_result << std::endl;
    it_ws_tensors++;
  }
  return af::SUCCESS;
}

Status Kernel::LocalTensorQueBufAlloc(std::string &result, const ascir::ImplGraph &graph) const {
  (void)graph;
  stringstream ss;
  std::string tmp;

  ss << this->tpipe.Define() << std::endl;
  ss << this->tpipe.Int64DupScratchAlloc();

  if (!this->pre_api_extract_dup.empty()) {
    ss << this->tpipe.GenDuplicateBufAlloc(this->pre_api_extract_dup) << std::endl;
  }

  GE_CHK_STATUS_RET(this->tpipe.BlkTensorAllocAndInit(tmp), "Codegen BlkTensorAllocAndInit failed");
  ss << tmp << std::endl;

  GE_CHK_STATUS_RET(this->tpipe.LocalTensorQueBufAlloc(tmp), "Codegen alloc local tensor que buf failed");
  ss << tmp << std::endl;

  result = ss.str();
  return af::SUCCESS;
}

Status Kernel::ParseWorkspaceTensor(const ascir::TensorAttr *tensor,
                                    const ascir::FusedScheduledResult &fused_schedule_result,
                                    std::set<int64_t> &output_indices,
                                    const std::unordered_map<ascir::TensorId, size_t> &output_tensorid_to_index,
                                    const std::map<size_t, std::string> output_index_to_name) {
  if (this->tpipe.tensors.find(tensor->attr.mem.tensor_id) == this->tpipe.tensors.cend()) {
    GE_CHK_STATUS_RET(this->tpipe.AddTensor(*tensor, "workspace"), "Codegen add tensor failed");
  }
  // workspace 复用 output节点场景需要将该节点添加到该kernel中 用于声明kernel函数入参及变量
  if (output_tensorid_to_index.find(tensor->attr.mem.tensor_id) != output_tensorid_to_index.cend()) {
    int64_t index;
    const auto &out_node = fused_schedule_result.output_nodes[output_tensorid_to_index.at(tensor->attr.mem.tensor_id)];
    GE_CHK_GRAPH_STATUS_RET(out_node->attr.ir_attr->GetAttrValue("index", index),
                            "Failed to get Workspace reuse Output index, node = %s", out_node->GetNamePtr());
    GE_ASSERT_TRUE(index >= 0, "invalid Workspace reuse Output index, node = %s, index = %ld, expected index >= 0",
                   out_node->GetNamePtr(), index);
    GE_ASSERT_TRUE(output_index_to_name.find(index) != output_index_to_name.cend(),
                   "Get workspace reuse output name failed.");
    const auto &output_name = output_index_to_name.at(index);
    GE_ASSERT_TRUE(!output_name.empty(), "Failed to get workspace reuse arg name, output_node = %s, index = %ld",
                   out_node->GetNamePtr(), index);
    if (output_indices.emplace(index).second) {
      this->outputs.emplace_back(GM_ADDR(GenValidName(output_name)));
      this->output_tensors.emplace_back(out_node->inputs[0].attr.mem.tensor_id);
    }
  }
  return af::SUCCESS;
}

namespace {
// GetTmpBuffer 会为 tmp 公式套上 v1 repeat cap 壳: Min(size, 65312)。CV UBFuse 的 tmp
// 内联公式不走 tiling 求解, stage 尺寸由 cube tiling 决定, 需求无法缩到 cap 以内, 因此
// 在 CV 收集点剥掉该壳取原始需求。数值须与 GetTmpBuffer 的 cap(255 * 256 + 32)保持一致。
// 非 cap 形态(无壳或常量非该值)原样返回; VV 路径不经此处理, 继续使用 capped size 参与
// host tiling 求解。
constexpr int64_t kMaxV1RepeatTmpBytes = 255LL * 256LL + 32LL;

// GetArgs 为非 const 接口, 此处按值传递以便调用。
af::Expression StripV1RepeatCap(af::Expression size) {
  if (!size.IsValid()) {
    return size;
  }
  auto args = size.GetArgs();
  if (args.size() != 2UL) {
    return size;
  }
  for (size_t i = 0UL; i < args.size(); i++) {
    int64_t cap_value = 0;
    if (args[i].IsConstExpr() && args[i].GetConstValue(cap_value) && cap_value == kMaxV1RepeatTmpBytes) {
      return args[1UL - i];
    }
  }
  return size;
}

bool NeedSyncAll(bool need_sync_all, const ascir::ScheduledResult &scheduled, size_t group_index) {
  return need_sync_all && !Kernel::CanSkipReduceGroupSync(scheduled, group_index);
}

std::string GroupTilingFieldName(size_t graph_id, size_t result_index, size_t group_index) {
  return "t.graph" + std::to_string(graph_id) + "_result" + std::to_string(result_index) + "_g" +
         std::to_string(group_index) + "_tiling_data";
}
}  // namespace

Status Kernel::ParseGraph(const ascir::ImplGraph &graph, const ascir::FusedScheduledResult &fused_schedule_result,
                          Kernel &kernel) {
  // Parse kernel input output
  GE_CHK_STATUS_RET(CheckGraphValidity(graph), "Graph: %s is invalid", graph.GetName().c_str());
  if (kernel.tpipe.cv_fusion_type == ascir::CubeTemplateType::kUBFuse) {
    for (const auto &node : graph.GetAllNodes()) {
      if (!ascir::GetCvBroadcastShape(*node).empty()) {
        kernel.tpipe.cv_output_broadcast = true;
        break;
      }
    }
  }
  kernel.tpipe.is_conv2d = ascgen_utils::IsConv2DFusedScheduled(fused_schedule_result);
  std::map<size_t, std::string> input_index_to_name;
  std::map<size_t, std::string> output_index_to_name;
  std::unordered_map<ascir::TensorId, size_t> output_tensorid_to_index;

  for (size_t i = 0U; i < fused_schedule_result.input_nodes.size(); ++i) {
    const auto &input = fused_schedule_result.input_nodes[i];
    GE_ASSERT_TRUE(IsOps<Data>(input) || IsOps<ScalarData>(input), "Codegen unsupported input[%s] type[%s]",
                   input->GetName().c_str(), input->GetType().c_str());
    const auto &normalized_name = GenValidName(input->GetName());
    kernel.input_name_to_index_[normalized_name] = i;
    input_index_to_name[i] = normalized_name;
    GELOGD("input_index = %zu, input_name = %s", i, normalized_name.c_str());
  }
  for (size_t i = 0U; i < fused_schedule_result.output_nodes.size(); ++i) {
    const auto &output = fused_schedule_result.output_nodes[i];
    const auto &normalized_name = GenValidName(output->GetName());
    kernel.output_name_to_index_[normalized_name] = i;
    output_index_to_name[i] = output->GetName();
    output_tensorid_to_index[output->inputs[0].attr.mem.tensor_id] = i;
    GELOGD("output_index = %zu, output_name = %s", i, normalized_name.c_str());
  }
  std::set<int64_t> input_indices;
  std::set<int64_t> output_indices;
  std::map<int64_t, std::pair<std::string, ascir::TensorId>> kernel_outputs;
  bool has_gather = false;
  for (const auto &node : graph.GetAllNodes()) {
    if (IsOps<Data>(node) || IsOps<ScalarData>(node)) {
      int64_t index;
      GE_CHK_GRAPH_STATUS_RET(node->attr.ir_attr->GetAttrValue("index", index), "Failed to get Data index, node = %s",
                              node->GetNamePtr());
      GE_ASSERT_TRUE(index >= 0, "invalid Data index, node=%s, index=%ld, expected>=0", node->GetNamePtr(), index);
      const auto &input_name = input_index_to_name[index];
      GE_ASSERT_TRUE(!input_name.empty(), "Failed to get arg name, input_node = %s, index = %ld", node->GetNamePtr(),
                     index);
      if (input_indices.emplace(index).second) {
        if (IsOps<Data>(node)) {
          kernel.inputs.emplace_back(GM_ADDR(GenValidName(input_name)));
        } else if (IsOps<ScalarData>(node)) {
          std::string dtype_name;
          GE_CHK_STATUS_RET(Tensor::DtypeName(node->outputs[0].attr.dtype, dtype_name), "data type:%d failed",
                            static_cast<int32_t>(node->outputs[0].attr.dtype));
          kernel.inputs.emplace_back(Variable(Type(dtype_name), input_name));
        }
        kernel.input_tensors.emplace_back(node->outputs[0].attr.mem.tensor_id);
      }
      continue;
    }
    if (IsOps<Output>(node)) {
      int64_t index;
      GE_CHK_GRAPH_STATUS_RET(node->attr.ir_attr->GetAttrValue("index", index), "Failed to get Data index, node = %s",
                              node->GetNamePtr());
      GE_ASSERT_TRUE(index >= 0, "invalid Data index, node=%s, index=%ld, expected>=0", node->GetNamePtr(), index);
      const auto &output_name = output_index_to_name[index];
      GE_ASSERT_TRUE(!output_name.empty(), "Failed to get arg name, output_node = %s, index = %ld", node->GetNamePtr(),
                     index);
      if (output_indices.emplace(index).second) {
        kernel_outputs[index] = std::make_pair(output_name, node->inputs[0].attr.mem.tensor_id);
      }
      continue;
    }
    has_gather =
        (has_gather || optimize::ScheduleUtils::IsGatherLikeLoad(std::dynamic_pointer_cast<af::AscNode>(node)));
  }
  for (const auto &pair : kernel_outputs) {
    kernel.outputs.emplace_back(GM_ADDR(GenValidName(pair.second.first)));
    kernel.output_tensors.emplace_back(pair.second.second);
  }

  std::vector<ascir::TensorId> workspace_tensor_id = GetWorkspaceTensorIdListInOneGraph(fused_schedule_result, graph);
  for (auto tId : workspace_tensor_id) {
    std::string workspaceStr = "workspace";
    workspaceStr = workspaceStr + std::to_string(tId);
    kernel.workspaces.emplace_back(Uint64(workspaceStr));
    kernel.workspace_tensors[tId] = "0";
  }

  for (auto node : graph.GetAllNodes()) {
    if (IsOps<Scalar>(node) || IsOps<IndexExpr>(node)) {
      // SIMT 求值器内联发射的 Scalar（ShouldSkipTpipeTensorCollection）不物化为张量、无全局常量，
      // 故不纳入全局常量收集；其余常量在全局常量缺失时仍按错误处理（保留原健壮性断言）。
      if (ascgen_utils::indirect_load::ShouldSkipTpipeTensorCollection(node)) {
        continue;
      }
      kernel.constant_tensors.emplace_back(node->outputs[0].attr.mem.tensor_id);
    }
  }

  // Parse for tiler
  for (auto axis : graph.GetAllAxis()) {
    GE_CHK_STATUS_RET(kernel.tiler.AddAxis(*axis), "Codegen add axis failed");
  }
  kernel.tiler.AddAxisSplitBAttr();

  for (auto size : graph.GetAllSizeVar()) {
    kernel.tiler.AddSizeVar(*size);
  }

  GE_ASSERT_SUCCESS(kernel.tpipe.CollectQues(graph));
  // Parse for tpipe
  for (auto node : graph.GetAllNodes()) {
    if (IsOps<Output>(node) || IsOps<Data>(node) || IsOps<ScalarData>(node)) {
      continue;
    }
    if (ascgen_utils::indirect_load::ShouldSkipTpipeTensorCollection(node) && !IsOps<Store>(node)) {
      continue;
    }

    auto desc = node->GetOpDesc();
    for (auto output : node->outputs()) {
      auto output_index = af::ascir::AscTensorUtils::Index(*output);
      auto tensor_name = node->GetName() + "_" + desc->GetOutputNameByIndex(output_index);
      if (IsOps<Scalar>(node)) {
        std::string const_value;
        auto ir_attr = node->attr.ir_attr.get();
        if (ir_attr->GetAttrValue("value", const_value) != af::GRAPH_SUCCESS) {
          GELOGE(af::FAILED, "GetAttrValue const value failed");
          return af::FAILED;
        }
        GELOGI("Scalar node const value %s", const_value.c_str());
        // 不要将const_value放在参数第二个位置，会导致overload出现歧义
        GE_CHK_STATUS_RET(kernel.tpipe.AddTensor(const_value, *output, tensor_name), "Codegen add tensor failed");
        GE_CHK_STATUS_RET(kernel.ParseOptimizeInfo(node, *output));
      } else if (IsOps<IndexExpr>(node)) {
        af::Expression expr;
        auto ir_attr = node->attr.ir_attr.get();
        if (ir_attr->GetAttrValue("expr", expr) != af::GRAPH_SUCCESS) {
          GELOGE(af::FAILED, "GetAttrValue index expr failed");
          return af::FAILED;
        }
        GE_CHK_STATUS_RET(kernel.tpipe.AddTensor(*output, expr, tensor_name), "Codegen add tensor failed");
        GE_CHK_STATUS_RET(kernel.ParseOptimizeInfo(node, *output));
      } else if (IsOps<Workspace>(node)) {
        GE_CHK_STATUS_RET(kernel.ParseWorkspaceTensor(output, fused_schedule_result, output_indices,
                                                      output_tensorid_to_index, output_index_to_name),
                          "Codegen parse workspace tensor failed");
        kernel.has_workspace_node = true;
      } else if (IsOps<Store>(node)) {
        if (ascgen_utils::indirect_load::ShouldSkipTpipeTensorCollection(node)) {
          // Skipped Store still needs a GM tensor entry for the downstream Output binding.
          std::string dtype_name;
          GE_CHK_STATUS_RET(Tensor::DtypeName(output->attr.dtype, dtype_name), "Codegen get output dtype failed");
          Tensor gm_output(*output, dtype_name, tensor_name);
          gm_output.alloc_type = af::AllocType::kAllocTypeGlobal;
          gm_output.position = af::Position::kPositionGM;
          gm_output.que_id = af::kIdNone;
          GE_CHK_STATUS_RET(gm_output.Init(), "Codegen init direct-GM output tensor failed");
          GE_CHK_STATUS_RET(kernel.tpipe.AddTensor(gm_output), "Codegen add direct-GM output tensor failed");
          continue;
        }
        // 1. 多个Store节点写同一个Output的不同offset场景
        // 2. 多个schedule group之间通过workspace承接输出
        if (kernel.tpipe.tensors.find(output->attr.mem.tensor_id) == kernel.tpipe.tensors.cend()) {
          GE_CHK_STATUS_RET(kernel.tpipe.AddTensor(*output, tensor_name), "Codegen add tensor failed");
        }
      } else {
        GE_CHK_STATUS_RET(kernel.tpipe.AddTensor(*output, tensor_name), "Codegen add tensor failed");
        GE_CHK_STATUS_RET(kernel.ParseOptimizeInfo(node, *output));
      }
    }
  }

  for (auto node : fused_schedule_result.input_nodes) {
    auto desc = node->GetOpDesc();
    for (auto output : node->outputs()) {
      auto tensor_name = node->GetName() + "_" + desc->GetOutputNameByIndex(af::ascir::AscTensorUtils::Index(*output));
      if (IsOps<ScalarData>(node)) {
        GELOGI("ScalarData node const value %s", node->GetName().c_str());
        GE_CHK_STATUS_RET(kernel.tpipe.AddTensor(GenValidName(node->GetName()), *output, tensor_name),
                          "Codegen add tensor failed");
        GE_CHK_STATUS_RET(kernel.ParseOptimizeInfo(node, *output));
      } else {
        GE_CHK_STATUS_RET(kernel.tpipe.AddTensor(*output, tensor_name), "Codegen add tensor failed");
      }
    }
  }

  for (auto node : fused_schedule_result.workspace_nodes) {
    GE_ASSERT_TRUE(IsOps<Workspace>(node), "fused_schedule_result node[%s] is not workspace", node->GetName().c_str());
    auto &output = node->outputs[0U];
    // workspace作为schedule group之间的输入时需要在此处AddTensor
    // 作为schedule group之间的输出时映射为store的输出，在Store节点被AddTensor
    if (kernel.tpipe.tensors.find(output.attr.mem.tensor_id) == kernel.tpipe.tensors.cend()) {
      GELOGD("Workspace node[%s] is input in a schedule group, tensor id[%ld]", node->GetName().c_str(),
             output.attr.mem.tensor_id);
      GE_CHK_STATUS_RET(kernel.tpipe.AddTensor(output, "workspace"), "Codegen add tensor failed");
    }
  }

  for (auto node : graph.GetAllNodes()) {
    for (auto tmp_buffer : node->attr.tmp_buffers) {
      if (tmp_buffer.id == -1) {
        continue;
      }
      auto it = kernel.tpipe.bufs.find(tmp_buffer.id);
      GELOGD("reuse tmp buffer id is %ld.", tmp_buffer.id);
      // CV UBFuse 使用无 v1 repeat cap 的原始 tmp 需求; 其余路径(含 VV 的 host tiling
      // 求解)保持 capped size 原样, 不引入额外拷贝。
      af::Expression stripped;
      const af::Expression *tmp_size = &tmp_buffer.buf_desc.size;
      if (kernel.tpipe.cv_fusion_type == ascir::CubeTemplateType::kUBFuse) {
        stripped = StripV1RepeatCap(tmp_buffer.buf_desc.size);
        tmp_size = &stripped;
      }
      if (it == kernel.tpipe.bufs.end()) {
        std::string position = "TPosition::VECCALC";
        ascir::Position tensor_position = af::Position::kPositionVecCalc;
        auto [new_buf, is_insert5] =
            kernel.tpipe.bufs.emplace(tmp_buffer.id, TBuf{tmp_buffer.id, tensor_position, position});
        GE_CHK_BOOL_RET_STATUS(is_insert5, af::FAILED, "Codegen emplace tbuf [%ld] failed", tmp_buffer.id);
        new_buf->second.tmp_buf_size_list.emplace_back(*tmp_size);
        new_buf->second.tmp_buf_reuse = true;
      } else {
        it->second.tmp_buf_size_list.emplace_back(*tmp_size);
        it->second.tmp_buf_reuse = true;
      }
    }
  }
  uint32_t total_blk_num = 0U;
  GetApiExtractDupSet(graph, kernel.pre_api_extract_dup, total_blk_num);
  kernel.SetEnableParallelCompile((!has_gather));
  GE_CHK_STATUS_RET(kernel.InitL2CacheHintInfo(fused_schedule_result, graph), "Init L2 cache hint failed");
  if (IsCVFusionUBGraph(graph, kernel.tpipe.cv_fusion_type)) {
    GE_CHK_STATUS_RET(kernel.tpipe.GetCVFusionCubeOutputUBTensorIdAndQueId(graph), "get cube output tensor id failed");
    // Keep the Vector row layout consistent with Host tiling for dynamic GE MM as well.
    kernel.tpipe.cv_n_batch = kernel.tpipe.cv_output_broadcast && UseCvNRowBatch(fused_schedule_result);
  }
  // Parse for loop
  return kernel.root_loop.ConstructFromNodes(graph.GetAllNodes(), kernel.tiler, kernel.tpipe);
}

Status Kernel::GenerateSubGraphFuncDef(const Loop *loop, std::stringstream &ss) const {
  // 用栈存储待处理的Loop节点，模拟递归调用栈
  GE_ASSERT_NOTNULL(loop);
  std::stack<const Loop *> loop_stack;
  loop_stack.push(loop);

  // 循环处理栈中所有节点，直到栈为空
  while (!loop_stack.empty()) {
    // 弹出栈顶节点（当前要处理的节点）
    const Loop *current_loop = loop_stack.top();
    loop_stack.pop();

    // 遍历当前节点的所有body
    for (auto &body : current_loop->bodys) {
      if (body.type == LoopType::LOOP) {
        GE_ASSERT_NOTNULL(body.loop);
        loop_stack.push(body.loop);
      } else if (body.type == LoopType::CALL) {
        GE_ASSERT_NOTNULL(body.call);
        GE_ASSERT_SUCCESS(body.call->GenerateFuncDefinition(tpipe, tiler, ss),
                          "gen func definition failed, api_name:%s", body.call->api_name_.c_str());
      }
    }
  }

  return af::SUCCESS;
}

size_t Kernel::CountCommonFallbackGroups(const ascir::FusedScheduledResult &fused_schedule_result) {
  if (fused_schedule_result.node_idx_to_scheduled_results.empty()) {
    return 0UL;
  }
  size_t count = 0UL;
  for (const auto &scheduled_result : fused_schedule_result.node_idx_to_scheduled_results.front()) {
    if (scheduled_result.cube_type == ascir::CubeTemplateType::kCommon) {
      count++;
    }
  }
  return count;
}

Status Kernel::Generate(const std::string &impl_graph_name, const std::string &tiling_data, std::string &result,
                        const ascir::ImplGraph &graph, const std::string &workspace_buffer_arg_override) {
  if (ascgen_utils::IsCubeType(graph)) {
    return af::SUCCESS;
  }
  this->tpipe.PrepareCommonQueueSplitPlan(this->root_loop, graph);
  stringstream ss;

  GE_ASSERT_SUCCESS(GenerateSubGraphFuncDef(&(this->root_loop), ss));

  ss << this->TilingKeyFuncDeclare(impl_graph_name, tiling_data) << " {" << std::endl;

  std::string tmp;
  for (auto &[id, axis] : tiler.axis_map) {
    if (axis.IsInner() || IsMergeFromInner(tiler, axis)) {
      continue;
    }

    if (axis.IsOuter() && !(axis.type == ascir::Axis::Type::kAxisTypeBlockOuter && axis.from.size() > 1)) {
      ss << tiler.GenAxisSizeNew(axis.split_pair_other_id);
    }
    ss << tiler.GenAxisSizeNew(id);
  }

  ss << this->tiler.BlockOutterAxisDefine();
  ss << std::endl;
  GE_CHK_STATUS_RET(this->GlobalTensorInit(tmp, workspace_buffer_arg_override), "Codegen global tensor init failed");
  ss << tmp;
  ss << std::endl;
  GE_CHK_STATUS_RET(this->LocalTensorQueBufAlloc(tmp, graph), "Codegen alloc local tensor que buf failed");
  ss << tmp;

  GE_CHK_STATUS_RET(this->root_loop.Generate(this->tiler, this->tpipe, tmp), "Codegen root loop Generate failed");
  ss << tmp;

  ss << "}" << std::endl;

  if (ascir::utils::IsCodegenCompileEnabled()) {
    std::string prefix = ascir::utils::GetDumpFilePrefix();
    if (!prefix.empty()) {
      (void)CodegenApiParam::DumpGraphApiParams(graph, this->tiler, prefix);
    }
  }

  result = ss.str();
  return af::SUCCESS;
}

std::string Kernel::GetIncludeApiHeaderFiles(const ascir::FusedScheduledResult &fused_schedule_result,
                                             bool enable_input_view) {
  std::set<std::string> api_header_list = {
      "basic_api/kernel_tpipe.h",
      "basic_api/kernel_tensor.h",
      "basic_api/kernel_type.h",
      "basic_api/kernel_operator_block_sync_intf.h",
      "basic_api/kernel_operator_data_copy_intf.h",
      "basic_api/kernel_common.h",
      "basic_api/kernel_operator_common_intf.h",
      "basic_api/kernel_operator_sys_var_intf.h",
      "basic_api/kernel_struct_binary.h",
      "basic_api/kernel_operator_limits_intf.h",
  };
  std::stringstream ss;
  for (const auto &header : api_header_list) {
    ss << "#include \"" << header << "\"" << std::endl;
  }
  const bool observe_input_api = enable_input_view && ascgen_utils::IsCubeFusedScheduled(fused_schedule_result) &&
                                 !ascgen_utils::IsConv2DFusedScheduled(fused_schedule_result);
  const auto input_view = observe_input_api ? FindBmmInputView(fused_schedule_result) : nullptr;
  const bool has_input_view = input_view != nullptr;
  const bool register_pack = CanPackBmmInput(input_view);
  if (has_input_view) {
    ss << "#define CV_BMM_INPUT_REGISTER_PACK " << (register_pack ? 1 : 0) << "\n";
    ss << R"(
#if CV_BMM_INPUT_REGISTER_PACK
#include "basic_api/reg_compute/kernel_reg_compute_intf.h"
template <typename T>
inline __simd_vf__ void CvPackBmmInputRows(__ubuf__ T *destination, __ubuf__ T *source,
                                         uint32_t count, uint32_t stride) {
  using namespace AscendC;
  using Bits = std::conditional_t<sizeof(T) == sizeof(int16_t), int16_t, int32_t>;
  using Offset = std::conditional_t<sizeof(T) == sizeof(uint16_t), uint16_t, uint32_t>;
  MicroAPI::RegTensor<Bits> index, values;
  MicroAPI::Arange(index, 0);
  const uint16_t lanes = static_cast<uint16_t>(GetVecLen() / sizeof(T));
  auto full_mask = MicroAPI::CreateMask<Bits, MicroAPI::MaskPattern::ALL>();
  MicroAPI::Muls(index, index, static_cast<Bits>(stride), full_mask);
  const uint16_t repeats = static_cast<uint16_t>((count + lanes - 1U) / lanes);
  for (uint16_t repeat = 0; repeat < repeats; ++repeat) {
    const uint32_t offset = static_cast<uint32_t>(repeat) * lanes;
    const uint32_t remaining = count > offset ? count - offset : 0U;
    uint32_t valid_count = remaining < lanes ? remaining : lanes;
    auto mask = MicroAPI::UpdateMask<Bits>(valid_count);
    MicroAPI::Gather(values, reinterpret_cast<__ubuf__ Bits *>(source),
                     reinterpret_cast<MicroAPI::RegTensor<Offset> &>(index), mask);
    MicroAPI::StoreAlign(reinterpret_cast<__ubuf__ Bits *>(destination) + repeat * lanes, values, mask);
    MicroAPI::Adds(index, index, static_cast<Bits>(lanes * stride), full_mask);
  }
}
#endif
// A batch-axis permutation consists of strided rows; preserve every input bit.
template <typename T, bool PackUnitN, uint64_t StaticBatch = 0, uint64_t StaticK = 0, uint64_t StaticN = 0>
__aicore__ inline void CvMaterializeBmmInput(GM_ADDR source, GM_ADDR destination,
                                           uint64_t batch = StaticBatch, uint64_t k = StaticK, uint64_t n = StaticN) {
  const uint64_t Batch = StaticBatch != 0 ? StaticBatch : batch;
  const uint64_t K = StaticK != 0 ? StaticK : k;
  const uint64_t N = StaticN != 0 ? StaticN : n;
  using namespace AscendC;
  constexpr uint64_t kMaxInputRowBytes = 32U * 1024U;
  constexpr uint64_t kMaxDmaStrideBytes = UINT32_MAX;
  if (N > kMaxInputRowBytes / sizeof(T) || (Batch - 1U) > kMaxDmaStrideBytes / (N * sizeof(T))) {
    // Runtime shapes may exceed the strided DMA limits; copy bounded row fragments instead.
    if ASCEND_IS_AIV {
      constexpr uint32_t kCopyBytes = 64U * 1024U;
      constexpr uint32_t kCopyElements = kCopyBytes / sizeof(T);
      TPipe pipe;
      TBuf<TPosition::VECCALC> buffer;
      pipe.InitBuffer(buffer, kCopyBytes);
      auto local = buffer.Get<T>();
      GlobalTensor<T> src, dst;
      src.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(source));
      dst.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(destination));
      const uint64_t columns = (N + kCopyElements - 1U) / kCopyElements;
      const uint64_t cores = GetBlockNum() * GetTaskRation();
      auto loaded = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_MTE3));
      auto stored = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_MTE2));
      for (uint64_t tile = GetBlockIdx(); tile < Batch * K * columns; tile += cores) {
        const uint64_t column = tile % columns * kCopyElements;
        const uint64_t row = tile / columns;
        const uint64_t batch_index = row / K;
        const uint64_t k_index = row % K;
        const uint32_t count = static_cast<uint32_t>(N - column < kCopyElements ? N - column : kCopyElements);
        DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> pad{false, 0, 0, 0};
        DataCopyPad(local, src[(k_index * Batch + batch_index) * N + column], copy, pad);
        SetFlag<HardEvent::MTE2_MTE3>(loaded);
        WaitFlag<HardEvent::MTE2_MTE3>(loaded);
        DataCopyPad(dst[row * N + column], local, copy);
        SetFlag<HardEvent::MTE3_MTE2>(stored);
        WaitFlag<HardEvent::MTE3_MTE2>(stored);
      }
    }
    SyncAll<false>();
    return;
  }
  if ASCEND_IS_AIV {
    constexpr uint32_t kBufferCount = 2;
    constexpr uint32_t kDmaBlockBytes = 32U;
    constexpr uint32_t kMaxBatchesPerCopy = 4U;
    constexpr uint32_t kMaxDenseBatchCopies = 64U;
    constexpr bool kPackUnitN = PackUnitN;
    const bool kGroupedUnitN = kPackUnitN && Batch > kMaxDenseBatchCopies;
    const uint32_t kBufferBytes = kGroupedUnitN ? 32U * 1024U : 64U * 1024U;
    const uint32_t kPaddedNBytes = ((N * sizeof(T) + kDmaBlockBytes - 1U) / kDmaBlockBytes) * kDmaBlockBytes;
    const uint32_t kDenseRows = kBufferBytes / kPaddedNBytes;
    const uint32_t kBatchCapacity = kDenseRows < kMaxBatchesPerCopy ? kDenseRows : kMaxBatchesPerCopy;
    const uint32_t kBatchRows = kGroupedUnitN ? kDmaBlockBytes / sizeof(T)
        : (N * sizeof(T) % kDmaBlockBytes == 0 && K > kDenseRows)
            ? (Batch < kBatchCapacity ? Batch : kBatchCapacity) : 1;
    const uint32_t kRowBytes = ((kBatchRows * N * sizeof(T) + kDmaBlockBytes - 1U) / kDmaBlockBytes) * kDmaBlockBytes;
    const uint32_t kOriginalRows = kBufferBytes / kRowBytes;
    constexpr uint32_t kBlockElements = kDmaBlockBytes / sizeof(T);
    const uint32_t kDenseRowsForUnitN =
        kBufferBytes / (Batch * sizeof(T)) / kBlockElements * kBlockElements;
    const uint64_t kGroupedRows = (K + kBlockElements - 1U) / kBlockElements * kBlockElements;
    const uint32_t kRows = kGroupedUnitN ? (kGroupedRows < kOriginalRows ? kGroupedRows : kOriginalRows)
        : (kPackUnitN && kDenseRowsForUnitN > 0 && kDenseRowsForUnitN < kOriginalRows)
            ? kDenseRowsForUnitN : kOriginalRows;
    const bool kDenseUnitN = kPackUnitN && Batch <= kBufferBytes / (kRows * sizeof(T));
    const uint64_t kTiles = (K + kRows - 1) / kRows;
    const uint64_t kBatchTiles = (Batch + kBatchRows - 1) / kBatchRows;
    TPipe pipe;
    TBuf<TPosition::VECCALC> buffer;
    pipe.InitBuffer(buffer, kBufferCount * kBufferBytes);
    auto local = buffer.Get<T>();
    TBuf<TPosition::VECCALC> packed_buffer;
    LocalTensor<T> packed;
    constexpr HardEvent kInputReady = kPackUnitN ? HardEvent::MTE2_V : HardEvent::MTE2_MTE3;
    event_t packed_ready = static_cast<event_t>(0);
    event_t packed_stored[kBufferCount];
    if constexpr (kPackUnitN) {
      // Pack the padded unit-N rows before storing, rather than issuing one GM burst per element.
      const uint32_t kPackedBytes = kRows * sizeof(T) * kBatchRows;
      pipe.InitBuffer(packed_buffer, kBufferCount * kPackedBytes);
      packed = packed_buffer.Get<T>();
      packed_ready = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_MTE3));
    }
    GlobalTensor<T> src, dst;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(source));
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(destination));
    const uint32_t cores = GetBlockNum() * GetTaskRation();
    event_t loaded[kBufferCount];
    event_t stored[kBufferCount];
    bool used[kBufferCount] = {};
    for (uint32_t slot = 0; slot < kBufferCount; ++slot) {
      loaded[slot] = static_cast<event_t>(pipe.FetchEventID(kInputReady));
      stored[slot] = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_MTE2));
      if constexpr (kPackUnitN) {
        packed_stored[slot] = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_V));
      }
    }
    uint32_t iteration = 0;
    for (uint64_t tile = GetBlockIdx(); tile < kBatchTiles * kTiles; tile += cores, ++iteration) {
      const uint32_t slot = iteration % kBufferCount;
      if (used[slot]) {
        WaitFlag<HardEvent::MTE3_MTE2>(stored[slot]);
        if constexpr (kPackUnitN) {
          WaitFlag<HardEvent::MTE3_V>(packed_stored[slot]);
        }
      }
      auto current = local[slot * (kBufferBytes / sizeof(T))];
      // Read neighbouring batches together to use complete source cache lines.
      const uint64_t batch = tile % kBatchTiles * kBatchRows;
      const uint64_t row = tile / kBatchTiles * kRows;
      const uint32_t batches = static_cast<uint32_t>(Batch - batch < kBatchRows ? Batch - batch : kBatchRows);
      const uint16_t rows = static_cast<uint16_t>(K - row < kRows ? K - row : kRows);
      // GM strides are bytes; local strides are 32-byte blocks.
      DataCopyExtParams load{rows, static_cast<uint32_t>(batches * N * sizeof(T)),
                            static_cast<uint32_t>((Batch - batches) * N * sizeof(T)),
                            static_cast<uint32_t>((kBatchRows - batches) * N * sizeof(T) / kDmaBlockBytes), 0};
      DataCopyPadExtParams<T> pad{false, 0, 0, 0};
      if (kDenseUnitN) {
        DataCopyExtParams dense_load{1, static_cast<uint32_t>(rows * Batch * sizeof(T)), 0, 0, 0};
        DataCopyPad(current, src[row * Batch], dense_load, pad);
      } else {
        DataCopyPad(current, src[(row * Batch + batch) * N], load, pad);
      }
      SetFlag<kInputReady>(loaded[slot]);
      WaitFlag<kInputReady>(loaded[slot]);
      if constexpr (kPackUnitN) {
        // Keep each batch in a separate packed region until all stores in this slot finish.
        for (uint32_t b = 0; b < batches; ++b) {
          auto packed_current = packed[slot * kRows * kBatchRows + b * kRows];
          const uint32_t source_offset = kDenseUnitN ? static_cast<uint32_t>(batch) + b : b;
          const uint32_t kSourceStride = kDenseUnitN ? Batch : kRowBytes / sizeof(T);
#if CV_BMM_INPUT_REGISTER_PACK
          CvPackBmmInputRows(reinterpret_cast<__ubuf__ T *>(packed_current.GetPhyAddr()),
                             reinterpret_cast<__ubuf__ T *>(current.GetPhyAddr()) + source_offset, rows, kSourceStride);
#endif
        }
        SetFlag<HardEvent::V_MTE3>(packed_ready);
        WaitFlag<HardEvent::V_MTE3>(packed_ready);
        DataCopyExtParams store{1, static_cast<uint32_t>(rows * sizeof(T)), 0, 0, 0};
        for (uint32_t b = 0; b < batches; ++b) {
          auto packed_current = packed[slot * kRows * kBatchRows + b * kRows];
          DataCopyPad(dst[(batch + b) * K + row], packed_current, store);
        }
        SetFlag<HardEvent::MTE3_V>(packed_stored[slot]);
      } else {
        DataCopyExtParams store{rows, static_cast<uint32_t>(N * sizeof(T)),
                               (kRowBytes - kPaddedNBytes) / kDmaBlockBytes, 0, 0};
        for (uint32_t b = 0; b < batches; ++b) {
          DataCopyPad(dst[((batch + b) * K + row) * N], current[b * N], store);
        }
      }
      SetFlag<HardEvent::MTE3_MTE2>(stored[slot]);
      used[slot] = true;
    }
    for (uint32_t slot = 0; slot < kBufferCount; ++slot) {
      if (used[slot]) {
        WaitFlag<HardEvent::MTE3_MTE2>(stored[slot]);
        if constexpr (kPackUnitN) {
          WaitFlag<HardEvent::MTE3_V>(packed_stored[slot]);
        }
      }
    }
  }
  // Every participating AIC/AIV reaches this barrier before native BMM reads B.
  SyncAll<false>();
}
)";
  }
  for (size_t graph_id = 0; graph_id < fused_schedule_result.node_idx_to_scheduled_results.size(); graph_id++) {
    auto scheduled_results = fused_schedule_result.node_idx_to_scheduled_results[graph_id];
    for (size_t i = 0; i < scheduled_results.size(); i++) {
      auto schedule_groups = scheduled_results[i].schedule_groups;
      for (size_t j = 0; j < schedule_groups.size(); j++) {
        auto schedule_graphs = schedule_groups[j].impl_graphs;
        for (size_t k = 0; k < schedule_graphs.size(); k++) {
          for (const auto &node : schedule_graphs[k].GetAllNodes()) {
            auto impl = ascgen_utils::GetAscIrCodegenImpl(node->GetType());
            GE_ASSERT_NOTNULL(impl, "GetAscIrCodegenImpl of node %s[%s] is null", node->GetTypePtr(),
                              node->GetNamePtr());
            if (observe_input_api) {
              RecordBmmInputPackApi(node, register_pack);
            }
            // Inductor includes individual API headers, not kernel_operator.h. Declare the assertion
            // before embedding the checked device helpers, without changing unchecked kernels.
            if (node->GetType() == ascgen_utils::template_semantic::kIndirectLoad &&
                ascgen_utils::indirect_load::GetNeedCheckBound(node) &&
                api_header_list.insert("utils/debug/asc_assert.h").second) {
              ss << "#include \"utils/debug/asc_assert.h\"\n";
            }
            for (const auto &header_str : impl->IncludeApiHeaderFiles()) {
              if (api_header_list.count(header_str) == 0) {
                api_header_list.insert(header_str);
                ss << "#include \"" << header_str << "\"" << std::endl;
              }
            }
          }
        }
      }
    }
  }
  return ss.str();
}

std::string Kernel::IncludeAndDefines(const ascir::FusedScheduledResult &fused_schedule_result,
                                      const std::string &kernel_task_type, bool use_tensor_desc, bool is_inductor) {
  std::stringstream ss;

  if (!is_inductor && UseGeMatmulSsbuf(fused_schedule_result)) {
    // compile_op includes the kernel before selecting usrWorkspace. Both it and the Cube headers need SSBUF.
    ss << "#if defined(AUTO_FUSE_DEVICE) && !defined(ASCENDC_CPU_DEBUG)\n"
          "#ifndef ENABLE_CV_COMM_VIA_SSBUF\n"
          "#define ENABLE_CV_COMM_VIA_SSBUF 1\n"
          "#endif\n"
          "#if !ENABLE_CV_COMM_VIA_SSBUF || __MIX_CORE_AIC_RATION__ == 1\n"
          "#error \"GE MatMul without a workspace prefix requires SSBUF communication\"\n"
          "#endif\n"
          "#define AF_MATMUL_CV_SSBUF 1\n"
          "#endif\n";
  }
  if (ascgen_utils::IsCubeFusedScheduled(fused_schedule_result) && !IsConv2DFusedScheduled(fused_schedule_result) &&
      GetMixedCvKernelTaskType(false) == kKernelTaskTypeMixAICOneOne) {
    ss << "#define AF_MATMUL_CV_SINGLE_AIV 1\n";
  }
  ss << Kernel::GetIncludeApiHeaderFiles(fused_schedule_result, is_inductor);
  if (!is_inductor && ascgen_utils::IsCubeFusedScheduled(fused_schedule_result) &&
      !IsConv2DFusedScheduled(fused_schedule_result) && !IsFrontendStaticSchedResult(fused_schedule_result)) {
    bool is_batch = false;
    bool is_conv = false;
    std::string input_type;
    std::string output_type;
    ascgen_utils::MatMulAttr matmul_attr;
    GE_ASSERT_SUCCESS(
        ascgen_utils::GetCubeInfo(fused_schedule_result, is_batch, is_conv, input_type, output_type, matmul_attr));
    AppendCvPlatformSelectionDefs(ss, fused_schedule_result, matmul_attr);
  }
  if (use_tensor_desc) {
    ss << "#include \"kernel_operator_list_tensor_intf.h\"" << std::endl;
  }
  ss << "#include \"autofuse_tiling_data.h\"" << std::endl;
  ss << std::endl;
  ss << "using namespace AscendC;" << std::endl;
  ss << std::endl;
  if (!is_inductor) {
    ss << "KERNEL_TASK_TYPE_DEFAULT(" << kernel_task_type << ");" << std::endl;
  }
  ss << std::endl;

  const static string kAscendcUtilsExtend = {
#include "utils_str.h"
  };

  const static string kAscendcBrcInline = {
#include "brc_inline_api_str.h"
  };

  ss << kAscendcUtilsExtend << kAscendcBrcInline << std::endl;

  return ss.str();
}

namespace {
// 核函数模板头：cube 融合核按形态选择模板参数——conv2d 为 tiling/布局参数；Inductor
// rtLaunch 动态形态只保留图常量转置 A_TRANS/B_TRANS（模式位核内运行时解码），静态形态为
// 7 参（constexpr 直调）；Inductor legacy 为 11 参（含 TILING_DATA_T 与 FUSION/UB/MIX 模式）；
// GE 为 7 参。非 cube 融合核无模板头。
void AppendKernelFuncTemplateHeader(std::stringstream &ss, const ascir::FusedScheduledResult &fused_schedule_result,
                                    bool is_inductor, bool is_conv2d, bool launch_decouple) {
  if (!ascgen_utils::IsCubeFusedScheduled(fused_schedule_result)) {
    return;
  }
  if (is_conv2d) {
    ss << "template<int8_t FmapTiling, int8_t WeightTiling, int8_t L1PingPong, int8_t L0PingPong, int8_t "
          "OutputOrder, int8_t IterOrder, int8_t GroupType, int8_t EnableSmallChannel, int8_t WeightUbTrans, "
          "int8_t FmapCopyMode, int8_t InnerBatch, int8_t DisContinuous, int8_t BatchOne, int8_t NoPad, int8_t "
          "SmallWeight, int8_t SmallKernel> "
       << std::endl;
  } else if (!is_inductor) {
    ss << "template <int8_t API_LEVEL, int8_t A_TRANS, int8_t B_TRANS, int8_t BATCH_MODEL, int8_t MODEL, int8_t "
          "FULL_LOAD, int8_t L0C2OUT_MODEL>"
       << std::endl;
  } else if (launch_decouple && !IsStaticSchedResult(fused_schedule_result)) {
    // 动态模式下沉：tiling key 模式位（API/BATCH_MODEL/MODEL/FULL_LOAD/L0C2OUT）退出模板参数，
    // 核内运行时解码 + 模式链字面量分派（每图 1 实例）；仅保留图常量转置 A_TRANS/B_TRANS。
    // 静态形态保持 7 参（constexpr 直调）。
    ss << "template <int8_t A_TRANS, int8_t B_TRANS>" << std::endl;
  } else if (launch_decouple) {
    // rtLaunch：mode 三元组与 TILING_DATA_T 退出模板参数（11→7），核内改运行时分支；
    // tiling 形参统一为非模板 CVAutofuseTilingData。
    ss << "template <int8_t API_LEVEL, int8_t A_TRANS, int8_t B_TRANS, int8_t BATCH_MODEL, int8_t MODEL, "
          "int8_t FULL_LOAD, int8_t L0C2OUT_MODEL>"
       << std::endl;
  } else {
    ss << "template <typename TILING_DATA_T, int8_t API_LEVEL, int8_t A_TRANS, int8_t B_TRANS, int8_t "
          "BATCH_MODEL, int8_t MODEL, int8_t "
          "FULL_LOAD, int8_t L0C2OUT_MODEL, int8_t FUSION_MODE, int8_t UB_MODE, int8_t MIX_MODE>"
       << std::endl;
  }
}

// 函数修饰符：rtLaunch 模板核函数去 __global__ 由分派入口调用，须 always_inline 进入口帧——
// 入口→非内联大帧模板的两层调用会使 Tensor 路径 AIC 块 SIMT 栈溢出静默死。
void AppendKernelFuncQualifiers(std::stringstream &ss, const ascir::FusedScheduledResult &fused_schedule_result,
                                bool is_inductor, bool is_conv2d, bool launch_decouple) {
  if (!ascgen_utils::IsCubeFusedScheduled(fused_schedule_result)) {
    ss << "extern \"C\" __global__ __aicore__ ";
  } else if (launch_decouple && is_inductor && !is_conv2d) {
    ss << "__aicore__ inline __attribute__((always_inline)) ";
  } else {
    ss << "__global__ __aicore__ ";
  }
}

// 输入输出形参：ListTensor 形态为 inputs/outputs 描述符；否则按节点逐个声明，标量输入为值参。
af::Status AppendKernelFuncIoParams(std::stringstream &ss, const ascir::FusedScheduledResult &fused_schedule_result,
                                    bool use_list_tensor) {
  if (use_list_tensor) {
    ss << GM_ADDR("inputs").AsArg() << ", " << GM_ADDR("outputs").AsArg() << ", ";
    return af::SUCCESS;
  }
  for (auto &input : fused_schedule_result.input_nodes) {
    if (!IsOps<ScalarData>(input)) {
      ss << GM_ADDR(GenValidName(input->GetName())).AsArg() << ", ";
      continue;
    }
    std::string dtype_name;
    GE_ASSERT_SUCCESS(Tensor::DtypeName(input->outputs[0].attr.dtype, dtype_name), "data type:%d failed",
                      static_cast<int32_t>(input->outputs[0].attr.dtype));
    ss << dtype_name << " " << GenValidName(input->GetName()) << ", ";
  }
  for (auto &output : fused_schedule_result.output_nodes) {
    ss << GM_ADDR(GenValidName(output->GetName())).AsArg() << ", ";
  }
  return af::SUCCESS;
}

// tiling 形参：Inductor cube 融合核 rtLaunch 形态统一为非模板 CVAutofuseTilingData 引用且恒
// 存在（核内运行时 fusion 分支需读 t；静态 const 场景形参绑定 kConstTilingData）；legacy 形态
// 为 TILING_DATA_T（静态 const 场景以宏包住，动态 BMM 输入视图另有 cv_input_plan）；Inductor
// 非 cube 核为 AutofuseTilingData；GE 为 gm_tiling_data 指针。
af::Status AppendKernelFuncTilingParam(std::stringstream &ss, const ascir::FusedScheduledResult &fused_schedule_result,
                                       bool is_inductor, bool launch_decouple) {
  const bool is_static = IsStaticSchedResult(fused_schedule_result);
  if (!is_inductor) {
    ss << ", " << GM_ADDR("gm_tiling_data").AsArg();
  } else if (!ascgen_utils::IsCubeFusedScheduled(fused_schedule_result)) {
    ss << ", AutofuseTilingData t";
  } else if (launch_decouple) {
    ss << ", const CVAutofuseTilingData &t";
  } else {
    ss << (is_static ? "\n#ifndef INDUCTOR_CONST_TILING_DATA\n, " : ", ");
    ss << "TILING_DATA_T t";
    if (!IsFrontendStaticSchedResult(fused_schedule_result) && FindBmmInputView(fused_schedule_result) != nullptr) {
      ss << ", CVTilingData cv_input_plan";
    }
    if (is_static) {
      ss << "\n#endif\n";
    }
  }
  return af::SUCCESS;
}
}  // namespace

std::string Kernel::KernelFuncDeclare(const std::string &graph_name,
                                      const ascir::FusedScheduledResult &fused_schedule_result, bool use_list_tensor,
                                      bool is_inductor, bool is_conv2d, bool launch_decouple) {
  std::stringstream ss;
  AppendKernelFuncTemplateHeader(ss, fused_schedule_result, is_inductor, is_conv2d, launch_decouple);
  AppendKernelFuncQualifiers(ss, fused_schedule_result, is_inductor, is_conv2d, launch_decouple);
  ss << "void " << CamelToLowerSneak(graph_name) << "(";
  GE_ASSERT_SUCCESS(AppendKernelFuncIoParams(ss, fused_schedule_result, use_list_tensor));
  ss << GM_ADDR("workspace").AsArg();
  GE_ASSERT_SUCCESS(AppendKernelFuncTilingParam(ss, fused_schedule_result, is_inductor, launch_decouple));
  ss << ")";
  return ss.str();
}

std::string Kernel::GenTilingFuncCall(const std::string &impl_graph_name, const std::string &tiling_data,
                                      uint32_t index, bool enable_group_parallel, bool need_sync_all,
                                      const std::string &workspace_tiling_data) const {
  return GenTilingFuncCall(impl_graph_name, tiling_data, index, enable_group_parallel, need_sync_all,
                           workspace_tiling_data, "");
}

std::string Kernel::GenTilingFuncCall(const std::string &impl_graph_name, const std::string &tiling_data,
                                      uint32_t index, bool enable_group_parallel, bool need_sync_all,
                                      const std::string &workspace_tiling_data,
                                      const std::string &workspace_arg_override) const {
  std::stringstream ss;
  ss << (index == 0 ? "    if (" : " else if (");
  const auto tiling_data_expr =
      tiling_data.find('.') == std::string::npos ? CamelToLowerSneak(tiling_data) : tiling_data;
  if (enable_group_parallel) {
    ss << "MatchTilingKeyAndBlockDim(" << tiling_data_expr << ", " << index << ")";
  } else {
    ss << tiling_data_expr << ".tiling_key == " << std::to_string(index);
  }
  ss << ") {" << std::endl;
  ss << "      " << CamelToLowerSneak(impl_graph_name) << "(";
  if (use_list_tensor_) {
    ss << kInputTensorDescName << ", " << kOutputTensorDescName << ", ";
  } else {
    for (auto &input : this->inputs) {
      ss << input.Str() << ", ";
    }
    for (auto &output : this->outputs) {
      ss << output.Str() << ", ";
    }
  }
  ss << (workspace_arg_override.empty() ? this->workspace_arg.Str() : workspace_arg_override) << ", ";
  for (auto &workspace : this->workspaces) {
    ss << workspace_tiling_data << "." << workspace.Str() << ", ";
  }
  ss << "&" << tiling_data;
  ss << ");" << std::endl;
  if (need_sync_all) {
    ss << "      SyncAll();" << std::endl;
  }
  ss << "    }";
  return ss.str();
}

std::string Kernel::GenTilingFuncCall(const std::string &impl_graph_name, const std::string &tiling_data) const {
  std::stringstream string_stream;
  string_stream << CamelToLowerSneak(impl_graph_name) << "(";
  if (use_list_tensor_) {
    string_stream << kInputTensorDescName << ", " << kOutputTensorDescName << ", ";
  } else {
    for (auto &input : this->inputs) {
      string_stream << input.Str() << ", ";
    }
    for (auto &output : this->outputs) {
      string_stream << output.Str() << ", ";
    }
  }
  string_stream << this->workspace_arg.Str() << ", ";
  for (auto &workspace : this->workspaces) {
    string_stream << "t." << workspace.Str() << ", ";
  }
  string_stream << "&" << tiling_data;
  string_stream << ");";
  return string_stream.str();
}

Status Kernel::GenSingleGroupKernelWithRegTilingKey(const ascir::FusedScheduledResult &fused_schedule_result,
                                                    const CodegenConfig &config, std::stringstream &ss,
                                                    std::stringstream &ss1, bool use_list_tensor) {
  std::string tiling_data_type = "AutofuseTilingData";
  std::unordered_set<const std::string *> kernel_file_ptr;
  auto schedule_graphs = fused_schedule_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs;
  std::vector<TilingFuncCall> func_calls;
  uint32_t tiling_key = 0U;
  for (size_t i = 0; i < schedule_graphs.size(); i++) {
    Kernel kernel(schedule_graphs[i].GetName());
    kernel.tiler.SetTilingCaseId(i);
    kernel.SetUsingAttCalcQBTSizeConfig(config.using_att_calc_qbt_size);
    kernel.SetUseListTensor(use_list_tensor);
    kernel.tpipe.is_inductor = config.is_inductor;
    GE_CHK_STATUS_RET(Kernel::ParseGraph(schedule_graphs[i], fused_schedule_result, kernel),
                      "Codegen parse graph failed");
    GE_CHK_STATUS_RET(kernel.GenerateKernelByNode(schedule_graphs[i], ss, kernel_file_ptr, false),
                      "Codegen generate kernel by node failed, graph[%s]", schedule_graphs[i].GetName().c_str());
    std::string tmp;
    GE_CHK_STATUS_RET(kernel.Generate(schedule_graphs[i].GetName(), tiling_data_type, tmp, schedule_graphs[i]),
                      "Codegen generate kernel for %s failed", schedule_graphs[i].GetName().c_str());
    ss << tmp;
    std::string func_call;
    if (ascgen_utils::IsCubeType(schedule_graphs[i])) {
      func_call = kernel.GenCubeTilingFuncCall(schedule_graphs[i]);
    } else {
      func_call = kernel.GenTilingFuncCall(schedule_graphs[i].GetName(), "t");
    }
    func_calls.emplace_back(func_call, kernel.has_workspace_node, false);
  }
  std::vector<TilingFuncCall> current;
  std::vector<std::vector<TilingFuncCall>> per_group_func_calls;
  per_group_func_calls.emplace_back(std::move(func_calls));
  AppendFuncCall(ss1, per_group_func_calls, current, 0, tiling_key,
                 ascgen_utils::IsCubeFusedScheduled(fused_schedule_result));
  return af::SUCCESS;
}

bool Kernel::CanSkipReduceGroupSync(const ascir::ScheduledResult &scheduled, size_t group_index) {
  if (group_index >= scheduled.schedule_groups.size() || group_index + 1U >= scheduled.schedule_groups.size()) {
    return false;
  }
  const auto has_template_semantic = [](const ascir::ScheduleGroup &group, const std::string &semantic) {
    return !group.impl_graphs.empty() &&
           std::all_of(group.impl_graphs.begin(), group.impl_graphs.end(), [&semantic](const auto &graph) {
             const auto actual = ascgen_utils::GetTemplateSemanticName(graph);
             return actual == semantic || actual.rfind(semantic + "/", 0U) == 0U ||
                    actual.rfind(semantic + "+", 0U) == 0U;
           });
  };
  if (!has_template_semantic(scheduled.schedule_groups[group_index], ascgen_utils::template_semantic::kReducePhase2) ||
      !has_template_semantic(scheduled.schedule_groups[group_index + 1U],
                             ascgen_utils::template_semantic::kReducePhase1)) {
    return false;
  }
  std::set<int64_t> current_workspaces;
  std::set<int64_t> next_workspaces;
  const auto collect = [](const ascir::ScheduleGroup &group, std::set<int64_t> &workspaces) {
    for (const auto &graph : group.impl_graphs) {
      for (const auto &node : graph.GetAllNodes()) {
        if (node == nullptr || !node->GetInControlNodes().empty() || !node->GetOutControlNodes().empty() ||
            IsOps<Output>(node)) {
          return false;
        }
        if (IsOps<Workspace>(node)) {
          if (node->outputs().size() != 1U || node->outputs[0].attr.mem.tensor_id < 0) {
            return false;
          }
          workspaces.insert(node->outputs[0].attr.mem.tensor_id);
        }
      }
    }
    return !workspaces.empty();
  };
  if (!collect(scheduled.schedule_groups[group_index], current_workspaces) ||
      !collect(scheduled.schedule_groups[group_index + 1U], next_workspaces)) {
    return false;
  }
  for (const auto id : current_workspaces) {
    if (next_workspaces.count(id) != 0U) {
      return false;
    }
  }
  return true;
}

Status Kernel::GenMulGroupKernelWithRegTilingKey(const ascir::FusedScheduledResult &fused_schedule_result,
                                                 const CodegenConfig &config, std::stringstream &ss,
                                                 std::stringstream &ss1, bool use_list_tensor) {
  std::string tiling_data_type = "AutofuseTilingData";
  std::unordered_set<const std::string *> kernel_file_ptr;
  uint32_t tiling_key = 0U;
  for (size_t graph_id = 0; graph_id < fused_schedule_result.node_idx_to_scheduled_results.size(); graph_id++) {
    auto scheduled_results = fused_schedule_result.node_idx_to_scheduled_results[graph_id];
    for (size_t i = 0; i < scheduled_results.size(); i++) {
      auto schedule_groups = scheduled_results[i].schedule_groups;
      // 空 group 的 result 在 host 侧按整条 result 作废，设备侧若继续展开剩余 group 会与 host 的 key 编号错位
      const bool has_empty_group = std::any_of(schedule_groups.begin(), schedule_groups.end(),
                                               [](const auto &group) { return group.impl_graphs.empty(); });
      if (has_empty_group) {
        continue;
      }
      auto enable_group_parallel = scheduled_results[i].enable_group_parallel;
      std::vector<std::vector<TilingFuncCall>> per_group_func_calls;
      ascir::CubeTemplateType cv_fusion_type = scheduled_results[i].cube_type;
      if (cv_fusion_type == ascir::CubeTemplateType::kCommon) {  // 暂时不处理兜底模板
        continue;
      }
      for (size_t j = 0; j < schedule_groups.size(); j++) {
        auto schedule_graphs = schedule_groups[j].impl_graphs;
        std::vector<TilingFuncCall> func_calls;
        bool vector_no_db_flag = true;
        for (size_t k = 0; k < schedule_graphs.size(); k++) {
          std::string tiling_data = "AscGraph" + std::to_string(graph_id) + "ScheduleResult" + std::to_string(i) + "G" +
                                    std::to_string(j) + "TilingData";
          Kernel kernel(schedule_graphs[k].GetName());
          kernel.SetUsingAttCalcQBTSizeConfig(config.using_att_calc_qbt_size);
          kernel.SetUseListTensor(use_list_tensor);
          kernel.tiler.SetTilingCaseId(k);
          kernel.tiler.EnableGroupParallel(enable_group_parallel);
          kernel.tpipe.cv_fusion_type = cv_fusion_type;
          kernel.tpipe.is_inductor = config.is_inductor;
          GE_CHK_STATUS_RET(Kernel::ParseGraph(schedule_graphs[k], fused_schedule_result, kernel), "Parse graph error");
          GE_CHK_STATUS_RET(kernel.GenerateKernelByNode(schedule_graphs[k], ss, kernel_file_ptr, false),
                            "Generate kernel by node failed");
          if (IsCVFusionUBGraph(schedule_graphs[k], cv_fusion_type)) {
            GE_CHK_STATUS_RET(
                kernel.GenerateVecFuncOfCVFusion(ss, vector_no_db_flag, IsConv2DFusedScheduled(fused_schedule_result),
                                                 false, false, "", false, config.launch_decouple),
                "Gen CV fusion Func failed");
          } else {
            std::string tmp;
            GE_CHK_STATUS_RET(kernel.Generate(schedule_graphs[k].GetName(), tiling_data, tmp, schedule_graphs[k]),
                              "Codegen generate kernel for %s failed", schedule_graphs[k].GetName().c_str());
            ss << tmp;
          }
          std::string filed_name = GroupTilingFieldName(graph_id, i, j);
          const bool need_sync_all =
              NeedSyncAll(kernel.has_workspace_node && j != schedule_groups.size() - 1, scheduled_results[i], j);
          std::string func_call;
          if (ascgen_utils::IsCubeType(schedule_graphs[k])) {
            func_calls.emplace_back(kernel.GenCubeTilingFuncCall(schedule_graphs[k]), kernel.has_workspace_node, true);
          } else if (cv_fusion_type == ascir::CubeTemplateType::kUBFuse) {
            GE_CHK_STATUS_RET(kernel.InitCVFusionAddr(ss1, vector_no_db_flag), "Init CV Fusion Addr failed");
            vector_no_db_flag = false;  // 和schedule约定，不开db的vector在前面
            continue;
          } else {
            func_calls.emplace_back(kernel.GenTilingFuncCall(schedule_graphs[k].GetName(), filed_name),
                                    kernel.has_workspace_node, need_sync_all);
          }
        }
        if (!func_calls.empty()) {
          per_group_func_calls.emplace_back(std::move(func_calls));
        }
      }
      std::vector<TilingFuncCall> current;
      AppendFuncCall(ss1, per_group_func_calls, current, 0, tiling_key,
                     ascgen_utils::IsCubeFusedScheduled(fused_schedule_result));
    }
  }
  return af::SUCCESS;
}

Status Kernel::GenKernelFuncWithRegTilingKey(const ascir::FusedScheduledResult &fused_schedule_result,
                                             const CodegenConfig &config, std::stringstream &ss, std::stringstream &ss1,
                                             bool use_list_tensor) {
  if (ascgen_utils::IsSingleGroup(fused_schedule_result)) {
    GE_ASSERT_SUCCESS(GenSingleGroupKernelWithRegTilingKey(fused_schedule_result, config, ss, ss1, use_list_tensor));
  } else {
    GE_ASSERT_SUCCESS(GenMulGroupKernelWithRegTilingKey(fused_schedule_result, config, ss, ss1, use_list_tensor));
  }
  return af::SUCCESS;
}

Status Kernel::GenSingleGroupKernelWithParseTilingData(const ascir::FusedScheduledResult &fused_schedule_result,
                                                       const std::vector<af::AscGraph> &schedule_graphs,
                                                       const CodegenConfig &config, std::stringstream &ss,
                                                       std::stringstream &ss1, bool use_list_tensor,
                                                       std::unordered_set<const std::string *> &kernel_file_ptr) {
  for (size_t i = 0; i < schedule_graphs.size(); i++) {
    Kernel kernel(schedule_graphs[i].GetName());
    kernel.SetUsingAttCalcQBTSizeConfig(config.using_att_calc_qbt_size);
    kernel.SetUseListTensor(use_list_tensor);
    kernel.tiler.SetTilingCaseId(i);
    kernel.tpipe.is_inductor = config.is_inductor;
    GE_CHK_STATUS_RET(Kernel::ParseGraph(schedule_graphs[i], fused_schedule_result, kernel),
                      "Codegen parse graph failed");
    GE_CHK_STATUS_RET(kernel.GenerateKernelByNode(schedule_graphs[i], ss, kernel_file_ptr, false),
                      "Codegen generate kernel by node failed, graph[%s]", schedule_graphs[i].GetName().c_str());
    std::string tmp;
    GE_CHK_STATUS_RET(kernel.Generate(schedule_graphs[i].GetName(), "AutofuseTilingData", tmp, schedule_graphs[i]),
                      "Codegen generate kernel for %s failed", schedule_graphs[i].GetName().c_str());
    ss << tmp;
    if (ascgen_utils::IsCubeType(schedule_graphs[i])) {
      ss1 << kernel.GenCubeTilingFuncCall(schedule_graphs[i]);
    } else {
      ss1 << kernel.GenTilingFuncCall(schedule_graphs[i].GetName(), "t", i);
    }
  }
  return af::SUCCESS;
}

std::string CommonMRowBroadcast::VectorAlignmentCondition() const {
  return std::to_string(columns) + " % (AscendC::GetVecLen() / sizeof(float)) == 0";
}

Status Kernel::GenCommonVectorImpl(const ascir::FusedScheduledResult &fused, const ascir::ImplGraph &graph,
                                   const CodegenConfig &config, size_t index, bool enable_group_parallel,
                                   bool use_list_tensor, ascir::TensorId cube_output_id,
                                   const std::vector<ascir::ScheduleGroup> &groups,
                                   const CommonOutputReusePlan *direct_output, const std::string &workspace_override,
                                   std::stringstream &ss, std::stringstream &calls,
                                   std::unordered_set<const std::string *> &kernel_files) {
  Kernel kernel(graph.GetName());
  kernel.SetUsingAttCalcQBTSizeConfig(config.using_att_calc_qbt_size);
  kernel.SetUseListTensor(use_list_tensor);
  kernel.tiler.SetTilingCaseId(index);
  kernel.tiler.EnableGroupParallel(enable_group_parallel);
  kernel.tpipe.cv_fusion_type = ascir::CubeTemplateType::kCommon;
  kernel.tpipe.is_inductor = config.is_inductor;
  GE_ASSERT_SUCCESS(Kernel::ParseGraph(graph, fused, kernel));
  kernel.tpipe.cube_output_tensor_id = cube_output_id;
  if (!use_list_tensor && !enable_group_parallel && direct_output == nullptr && workspace_override.empty() &&
      IsFrontendStaticSchedResult(fused)) {
    kernel.tpipe.common_m_row_broadcast = FindCommonMRowBroadcast(graph, groups, kernel.tpipe);
  }
  if (direct_output != nullptr && !direct_output->reuses_vector_output) {
    GE_ASSERT_SUCCESS(
        kernel.BindWorkspaceInput(direct_output->workspace_id, direct_output->output_name, fused.input_nodes.size()));
  }
  const bool is_dynamic = !IsFrontendStaticSchedResult(fused) || config.is_inductor;
  GE_ASSERT_SUCCESS(kernel.GenerateKernelByNode(graph, ss, kernel_files, is_dynamic));
  std::string result;
  GE_ASSERT_SUCCESS(kernel.Generate(graph.GetName(), "AutofuseTilingData", result, graph, workspace_override));
  ss << result;
  // Both legacy paths execute the same vector implementation; only its GM input differs.
  const auto workspace_arg =
      direct_output != nullptr && direct_output->uses_legacy_vector_output
          ? "(cv_reuse_common_output ? " + direct_output->output_name + " : " + kernel.workspace_arg.Str() + ")"
          : "";
  AppendCommonCvVectorTilingFuncCall(kernel, fused, config, graph.GetName(), index, enable_group_parallel, calls,
                                     workspace_arg);
  return af::SUCCESS;
}

namespace {
// 分派入口形参与模板核函数形参同名同序（GE 分派入口同款）：io 形参由节点名生成，
// 实参直接同名直传，避免 AutofuseLaunch 形态下 input0/output0 索引名 + cast 的中转。
af::Status GenCvEntryIoParamsAndArgs(const ascir::FusedScheduledResult &fused_schedule_result, std::string &params,
                                     std::string &args) {
  std::stringstream params_ss;
  std::stringstream args_ss;
  for (auto &input : fused_schedule_result.input_nodes) {
    const std::string input_name = GenValidName(input->GetName());
    if (IsOps<ScalarData>(input)) {
      std::string dtype_name;
      GE_ASSERT_SUCCESS(Tensor::DtypeName(input->outputs[0].attr.dtype, dtype_name), "data type:%d failed",
                        static_cast<int32_t>(input->outputs[0].attr.dtype));
      params_ss << dtype_name << " " << input_name << ", ";
    } else {
      params_ss << GM_ADDR(input_name).AsArg() << ", ";
    }
    args_ss << input_name << ", ";
  }
  for (auto &output : fused_schedule_result.output_nodes) {
    const std::string output_name = GenValidName(output->GetName());
    params_ss << GM_ADDR(output_name).AsArg() << ", ";
    args_ss << output_name << ", ";
  }
  params = params_ss.str();
  args = args_ss.str();
  return af::SUCCESS;
}

// cube_tiling_key 位域表：batch（BMM）与 matmul 两种位域布局。
struct CvBitField {
  const char *name;
  int shift;
  const char *mask;
};

const std::vector<CvBitField> &GetCvBatchBitFields() {
  static const std::vector<CvBitField> fields = {
      {"BATCH_API_LEVEL", 0, "0xF"},     {"BATCH_A_TRANS", 4, "0x3"}, {"BATCH_B_TRANS", 6, "0x3"},
      {"BATCH_ITER_MODEL", 8, "0xF"},    {"BMODEL", 12, "0xF"},       {"BATCH_FULL_LOAD", 16, "0xF"},
      {"BATCH_L0C2OUT_MODEL", 20, "0xF"}};
  return fields;
}

const std::vector<CvBitField> &GetCvMatmulBitFields() {
  static const std::vector<CvBitField> fields = {
      {"API_LEVEL", 0, "0xF"}, {"A_TRANS", 4, "0x3"},    {"B_TRANS", 6, "0x3"},       {"BATCH_MODEL", 8, "0xF"},
      {"MODEL", 12, "0xF"},    {"FULL_LOAD", 16, "0xF"}, {"L0C2OUT_MODEL", 20, "0xF"}};
  return fields;
}

// 分派入口内的 cube_tiling_key 位域解码段：静态 const 场景读 kConstTilingData 保持
// constexpr（分发折叠），动态场景经（&cv_tiling）成员访问逐字段 load。mode 三元组
// 退出分发（核内运行时分支自读），本段只产出数值模板实参。
std::string GenCvEntryTemplateArgsDecoding(bool is_batch, const std::string &const_prefix,
                                           const std::string &dyn_prefix) {
  const std::vector<CvBitField> &bit_fields = is_batch ? GetCvBatchBitFields() : GetCvMatmulBitFields();
  std::stringstream ss;
  ss << "#ifdef INDUCTOR_CONST_TILING_DATA" << std::endl;
  ss << "  constexpr int64_t tiling_key = " << const_prefix << ".cube_tiling_key;" << std::endl;
  for (const auto &field : bit_fields) {
    ss << "  constexpr int8_t " << field.name << " = static_cast<int8_t>((tiling_key >> " << field.shift << ") & "
       << field.mask << ");" << std::endl;
  }
  ss << "#else" << std::endl;
  ss << "  int64_t tiling_key = " << dyn_prefix << "->cube_tiling_key;" << std::endl;
  for (const auto &field : bit_fields) {
    ss << "  int8_t " << field.name << " = (tiling_key >> " << field.shift << ") & " << field.mask << ";" << std::endl;
  }
  ss << "#endif" << std::endl;
  return ss.str();
}

struct CvDispatchBranch {
  int api_level;
  int model;
  int full_load;
  int l0c2out_model;
  int iter_model;
  const char *matmul_tiling;
};

const std::vector<CvDispatchBranch> &GetCvMatmulDispatchBranches() {
  // api_level=2（Tensor）分支不可缺：缺失时 Tensor key 落兜底 return 静默空跑（输出全 0）。
  static const std::vector<CvDispatchBranch> branches = {
      {1, 0, 0, 0, 0, "MatMulV3BasicTilingData"},    {1, 5, 0, 0, 0, "MatMulV3BasicTilingData"},
      {1, 6, 0, 0, 0, "MatMulV3BasicTilingData"},    {1, 0, 2, 0, 0, "MatMulV3BasicTilingData"},
      {1, 0, 1, 0, 0, "MatMulV3BasicTilingData"},    {1, 1, 0, 0, 0, "MatMulV3BasicTilingData"},
      {1, 1, 0, 2, 0, "MatMulV3BasicTilingData"},    {1, 7, 0, 0, 0, "MatMulV3BasicTilingData"},
      {1, 7, 0, 2, 0, "MatMulV3BasicTilingData"},    {1, 2, 0, 0, 0, "MatMulV3KEqZeroBasicTilingData"},
      {1, 0, 2, 1, 0, "MatMulV3BasicTilingData"},    {1, 0, 0, 1, 0, "MatMulV3BasicTilingData"},
      {1, 0, 0, 2, 0, "MatMulV3BasicTilingData"},    {1, 0, 2, 2, 0, "MatMulV3BasicTilingData"},
      {1, 3, 0, 0, 0, "MatMulToMulBasicTilingData"}, {1, 4, 0, 0, 0, "MatMulFmaTilingData"},
      {2, 0, 0, 0, 0, "MatMulV3BasicTilingData"},    {2, 5, 0, 0, 0, "MatMulV3BasicTilingData"},
      {2, 6, 0, 0, 0, "MatMulV3BasicTilingData"},    {2, 0, 2, 0, 0, "MatMulV3BasicTilingData"},
      {2, 0, 1, 0, 0, "MatMulV3BasicTilingData"},    {2, 1, 0, 0, 0, "MatMulV3BasicTilingData"},
      {2, 1, 0, 2, 0, "MatMulV3BasicTilingData"},    {2, 7, 0, 0, 0, "MatMulV3BasicTilingData"},
      {2, 7, 0, 2, 0, "MatMulV3BasicTilingData"},    {2, 0, 2, 1, 0, "MatMulV3BasicTilingData"},
      {2, 0, 0, 1, 0, "MatMulV3BasicTilingData"},    {2, 0, 0, 2, 0, "MatMulV3BasicTilingData"},
      {2, 0, 2, 2, 0, "MatMulV3BasicTilingData"}};
  return branches;
}

const std::vector<CvDispatchBranch> &GetCvBatchDispatchBranches() {
  // 同上：api_level=2 分支不可缺。BroadcastBatch（ITER=kBroadcastBatchModel）有原生
  // Common 实现但无 CV UB epilogue，仅 api_level=2 的 key 可达。
  static const std::vector<CvDispatchBranch> branches = {{0, 0, 0, 0, 0, "BatchMatMulV3TilingData"},
                                                         {1, 0, 0, 0, 0, "BatchMatMulV3BasicTilingData"},
                                                         {1, 0, 1, 0, 0, "BatchMatMulV3BasicTilingData"},
                                                         {1, 0, 2, 0, 0, "BatchMatMulV3BasicTilingData"},
                                                         {1, 0, 0, 0, 1, "BatchMatMulV3IterBatchBasicTilingData"},
                                                         {1, 1, 0, 0, 0, "BatchMatMulV3BasicTilingData"},
                                                         {1, 1, 0, 2, 0, "BatchMatMulV3BasicTilingData"},
                                                         {0, 0, 0, 0, 1, "BatchMatMulV3TilingData"},
                                                         {1, 0, 0, 2, 1, "BatchMatMulV3IterBatchBasicTilingData"},
                                                         {1, 0, 0, 0, 3, "BatchMatMulV3MergeBatchBasicTilingData"},
                                                         {1, 0, 0, 0, 2, "BatchMatMulToMulBasicTilingData"},
                                                         {1, 2, 0, 0, 0, "MatMulV3KEqZeroBasicTilingData"},
                                                         {2, 0, 0, 0, 5, "CvBatchBroadcastTiling"},
                                                         {2, 0, 0, 0, 0, "BatchMatMulV3BasicTilingData"},
                                                         {2, 0, 1, 0, 0, "BatchMatMulV3BasicTilingData"},
                                                         {2, 0, 2, 0, 0, "BatchMatMulV3BasicTilingData"},
                                                         {2, 0, 0, 0, 1, "BatchMatMulV3IterBatchBasicTilingData"},
                                                         {2, 1, 0, 0, 0, "BatchMatMulV3BasicTilingData"},
                                                         {2, 1, 0, 2, 0, "BatchMatMulV3BasicTilingData"},
                                                         {2, 0, 0, 2, 1, "BatchMatMulV3IterBatchBasicTilingData"}};
  return branches;
}

// Tensor-only 模式发射门控：这些模式的 key 在 Tensor 平台只以 api_level=2 出现，
// Basic-only 平台（offset_x=avoid）才回落 api_level=1。
bool IsCvTensorOnlyMode(const CvDispatchBranch &branch, bool is_batch) {
  if (is_batch) {
    return branch.model == kStreamKModel;  // Stream-K
  }
  // Slice/Basic-Split-K/Stream-K/SK-Split-K 及 B-full-load 的 1V1/1V2 fixpipe
  return branch.model == kStreamKModel || branch.model == kSliceModel || branch.model == kBasicSplitKModel ||
         branch.model == kSkSplitKModel ||
         (branch.model == 0 && branch.full_load == kBFullLoad && branch.l0c2out_model != 0);
}

// 模式链启动函数：模式链分支若直接内联 cube 调用，各模式的 cube 特化（cube 接口自身
// always_inline）会随图函数扁平化进同一函数，并在通用入口与 _cube 入口各优化一遍，后端
// SROA 等 pass 耗时按分支数线性放大。动态形态下把分支内的 cube 调用改写为对 noinline
// 启动函数的调用：cube 调用文本原样移入启动函数体，分支只保留模式判断与调用。启动函数
// 为文件作用域模板（7 个模式位为模板参数，取分支内 constexpr 同名遮蔽值），实参经转发
// 引用包透传；名称按调用文本哈希得到，同一图内文本相同的调用点共用，重复发射经宏守卫
// 去重（与静态形态 _dyn_launch 包装同款）。入口到 cube 重代码之间只有这一层不内联调用。
constexpr char kCvLaunchTemplateArgs[] = "<API_LEVEL, A_TRANS, B_TRANS, BATCH_MODEL, MODEL, FULL_LOAD, L0C2OUT_MODEL>";

bool IsCvIdentifierChar(char c) {
  return c == '_' || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
}

bool IsCvCubeApiName(const std::string &name) {
  return name.rfind("mat_mul_v3", 0U) == 0U || name.rfind("batch_mat_mul_v3", 0U) == 0U;
}

// 定位 from 之后首个 cube 模板调用 `api<...>(args)`：模板实参列表收尾 '>' 后紧跟实参左括号
// （INDUCTOR_TILING_DATA 条件编译只重复被调名，'>(' 之前没有其他 '>'），name_begin 为被调名
// 起点，args_begin/args_end 为实参列表首尾（不含括号）。
bool FindCvCubeTemplateCall(const std::string &text, size_t from, size_t &name_begin, size_t &args_begin,
                            size_t &args_end) {
  const size_t size = text.size();
  for (size_t i = from; i < size; ++i) {
    if (!IsCvIdentifierChar(text[i]) || (i > 0U && IsCvIdentifierChar(text[i - 1U]))) {
      continue;
    }
    size_t name_end = i;
    while (name_end < size && IsCvIdentifierChar(text[name_end])) {
      ++name_end;
    }
    const size_t args_open =
        IsCvCubeApiName(text.substr(i, name_end - i)) ? text.find(">(", name_end) : std::string::npos;
    if (args_open == std::string::npos) {
      continue;
    }
    args_begin = args_open + 2U;
    size_t depth = 1U;
    for (args_end = args_begin; args_end < size; ++args_end) {
      if (text[args_end] == '(') {
        ++depth;
      } else if (text[args_end] == ')' && --depth == 0U) {
        break;
      }
    }
    if (args_end < size) {
      name_begin = i;
      return true;
    }
  }
  return false;
}

void AppendCvLaunchFunctionDef(std::stringstream &ss, const std::string &launch_name, const std::string &call_head) {
  const std::string defined_guard = launch_name + "_defined";
  ss << "#ifndef " << defined_guard << std::endl;
  ss << "#define " << defined_guard << std::endl;
  ss << "template <int8_t API_LEVEL, int8_t A_TRANS, int8_t B_TRANS, int8_t BATCH_MODEL, int8_t MODEL, int8_t "
        "FULL_LOAD, "
        "int8_t L0C2OUT_MODEL, typename... Args>"
     << std::endl;
  ss << "__aicore__ __attribute__((noinline)) void " << launch_name << "(Args &&...args) {" << std::endl;
  ss << call_head << "(static_cast<Args &&>(args)...);" << std::endl;
  ss << "}" << std::endl;
  ss << "#endif" << std::endl;
}

// cube 调用名可能位于条件编译内（INDUCTOR_TILING_DATA 下模板实参有两种写法，#ifdef 行在
// 调用名之前、#else/#endif 行在调用头之内）：调用头须从其前面的 #if 指令行起算，移入启动
// 函数的条件编译块才自平衡。
size_t ExtendCvCallBeginToDirectives(const std::string &text, size_t name_begin) {
  const size_t line_begin = text.rfind('\n', name_begin) + 1U;
  // 被调名不是所在行的首个非空白字符（同一行前面还有其他代码）时不回溯。
  if (text.find_first_not_of(" \t", line_begin) != name_begin) {
    return name_begin;
  }
  size_t begin = line_begin;
  while (begin >= 2U && text[begin - 1U] == '\n') {
    const size_t prev_begin = text.rfind('\n', begin - 2U) + 1U;
    const size_t first_non_space = text.find_first_not_of(" \t", prev_begin);
    if (first_non_space >= begin - 1U || text.compare(first_non_space, 3U, "#if") != 0) {
      break;
    }
    begin = prev_begin;
  }
  return begin;
}

// 调用头内的条件编译块须自平衡（#if 类指令行数等于 #endif 行数）。
bool IsCvDirectiveBalanced(const std::string &text) {
  size_t opens = 0U;
  size_t closes = 0U;
  size_t pos = text.find('#');
  while (pos != std::string::npos) {
    if (text.find_first_not_of(" \t", text.rfind('\n', pos) + 1U) == pos) {
      if (text.compare(pos, 3U, "#if") == 0) {
        ++opens;
      } else if (text.compare(pos, 6U, "#endif") == 0) {
        ++closes;
      }
    }
    pos = text.find('#', pos + 1U);
  }
  return opens == closes;
}

// 把 call_text 中的每个 cube 模板调用改写为启动函数调用，启动函数定义写入 definitions。
// 未识别到 cube 调用时返回空串（调用方保持原样发射）。
std::string RewriteCvCallsToLaunchFunctions(const std::string &call_text, const std::string &graph_name,
                                            std::stringstream &definitions) {
  std::string rewritten;
  size_t scan = 0U;
  bool found = false;
  while (scan < call_text.size()) {
    size_t name_begin = 0U;
    size_t args_begin = 0U;
    size_t args_end = 0U;
    if (!FindCvCubeTemplateCall(call_text, scan, name_begin, args_begin, args_end)) {
      break;
    }
    size_t call_begin = ExtendCvCallBeginToDirectives(call_text, name_begin);
    // 调用头止于模板实参列表收尾的 '>'（不含实参左括号），定义体再接转发实参列表。
    const size_t head_end = args_begin - 1U;
    if (!IsCvDirectiveBalanced(call_text.substr(call_begin, head_end - call_begin))) {
      call_begin = name_begin;
      if (!IsCvDirectiveBalanced(call_text.substr(call_begin, head_end - call_begin))) {
        GELOGW("CV mode chain launch rewrite skips unbalanced cube call, graph: %s", graph_name.c_str());
        rewritten += call_text.substr(scan, args_end + 1U - scan);
        scan = args_end + 1U;
        continue;
      }
    }
    const std::string call_head = call_text.substr(call_begin, head_end - call_begin);
    const std::string args = call_text.substr(args_begin, args_end - args_begin);
    uint64_t hash = 14695981039346656037ULL;
    for (const char c : call_head + args) {
      hash ^= static_cast<uint64_t>(static_cast<unsigned char>(c));
      hash *= 1099511628211ULL;
    }
    std::stringstream name_ss;
    name_ss << graph_name << "_cv_launch_" << std::hex << hash;
    const std::string launch_name = name_ss.str();
    AppendCvLaunchFunctionDef(definitions, launch_name, call_head);
    rewritten += call_text.substr(scan, call_begin - scan) + launch_name + kCvLaunchTemplateArgs + "(" + args + ")";
    scan = args_end + 1U;
    found = true;
  }
  if (!found) {
    return "";
  }
  return rewritten + call_text.substr(scan);
}

// 模式下沉：把 cube 调用文本包进模式链。分支条件用图函数作用域内运行时解码的
// 模式局部量（API_LEVEL/BATCH_MODEL/MODEL/FULL_LOAD/L0C2OUT_MODEL），分支体内以
// 同名 constexpr 局部量遮蔽后按字面量作模板实参调用（调用文本无需改写）；
// CV_MM/BMM_DISPATCH_SUPPORTED if constexpr 守卫与入口分派同口径，平台不可达
// 分支不实例化。发射门控（Tensor-only/avoid）与 IsCvTensorOnlyMode 同口径。
// context 语境守卫再按 constexpr 分支 key 裁剪 fusion/mix 不可达体（tiling 按
// 宿主选择规则设置 fusion/ub/mix：期望 mix = is_cv_safety_fusion_mode(key)、
// UB 能力 = is_cv_ub_supported_key(key)，均编译期可判——与 legacy 逐发射点
// is_cv_dispatch_supported 守卫同语义，主单元 cube 特化 ~84→~24）。
// 单个模式链分支：分支条件用图函数作用域内的运行时模式局部量判等，分支体内以同名
// constexpr 局部量遮蔽后发射调用。模式实参以文本给出：常规分支取分派表数值，BF16x9
// 仿真分支取平台宏。
void AppendCvModeChainBranch(std::stringstream &ss, bool first, const std::string &api_level,
                             const std::string &batch_model, const std::string &model, const std::string &full_load,
                             const std::string &l0c2out_model, const std::string &guard_call,
                             const std::string &call_text, CvFusionContext context) {
  ss << (first ? "if" : "} else if") << " (API_LEVEL == " << api_level << " && BATCH_MODEL == " << batch_model
     << " && MODEL == " << model << " && FULL_LOAD == " << full_load << " && L0C2OUT_MODEL == " << l0c2out_model
     << ") {" << std::endl;
  ss << "  if constexpr (" << guard_call << ") {" << std::endl;
  ss << "    constexpr int8_t API_LEVEL = " << api_level << ";" << std::endl;
  ss << "    constexpr int8_t BATCH_MODEL = " << batch_model << ";" << std::endl;
  ss << "    constexpr int8_t MODEL = " << model << ";" << std::endl;
  ss << "    constexpr int8_t FULL_LOAD = " << full_load << ";" << std::endl;
  ss << "    constexpr int8_t L0C2OUT_MODEL = " << l0c2out_model << ";" << std::endl;
  ss << "    constexpr int64_t cv_branch_key = API_LEVEL | (A_TRANS << 4) | (B_TRANS << 6) | (BATCH_MODEL << 8) | "
        "(MODEL << 12) | (FULL_LOAD << 16) | (L0C2OUT_MODEL << 20);"
     << std::endl;
  const bool guard_fusion = context != CvFusionContext::kNone;
  if (context == CvFusionContext::kUb) {
    ss << "    if constexpr (is_cv_ub_supported_key(cv_branch_key)) {" << std::endl;
  } else if (guard_fusion) {
    ss << "    if constexpr (is_cv_safety_fusion_mode(cv_branch_key) == " << static_cast<int>(context) << ") {"
       << std::endl;
  }
  ss << call_text << std::endl;
  if (guard_fusion) {
    ss << "    }" << std::endl;
  }
  ss << "  }" << std::endl;
}

std::string WrapCvCallWithModeChain(const std::string &call_text, bool is_batch, bool avoid_tensor_api,
                                    CvFusionContext context) {
  const auto &branches = is_batch ? GetCvBatchDispatchBranches() : GetCvMatmulDispatchBranches();
  const std::string key_prefix = is_batch ? "CV_BMM_DISPATCH_SUPPORTED" : "CV_MM_DISPATCH_SUPPORTED";
  std::stringstream ss;
  bool first = true;
  for (const auto &branch : branches) {
    if (IsCvTensorOnlyMode(branch, is_batch) && branch.api_level != kTensorApiLevel && !avoid_tensor_api) {
      continue;
    }
    const std::string guard_call =
        is_batch ? key_prefix + "(" + std::to_string(branch.api_level) + ", " + std::to_string(branch.model) + ", " +
                       std::to_string(branch.full_load) + ", " + std::to_string(branch.l0c2out_model) + ", " +
                       std::to_string(branch.iter_model) + ")"
                 : key_prefix + "(" + std::to_string(branch.api_level) + ", " + std::to_string(branch.model) + ", " +
                       std::to_string(branch.full_load) + ", " + std::to_string(branch.l0c2out_model) + ")";
    AppendCvModeChainBranch(ss, first, std::to_string(branch.api_level),
                            is_batch ? std::to_string(branch.iter_model) : "0", std::to_string(branch.model),
                            std::to_string(branch.full_load), std::to_string(branch.l0c2out_model), guard_call,
                            call_text, context);
    first = false;
  }
  if (!is_batch) {
    // BF16x9 仿真模式不在常规分派表内，与入口分派的 AppendInductorEmuBf16x9Dispatch 同口径补齐，
    // 否则动态形态下该 key 无可达分支、cube 不会被调用。
    ss << "#ifdef MAT_MUL_EMU_BF16X9" << std::endl;
    AppendCvModeChainBranch(ss, first, "MAT_MUL_TENSOR_LEVEL", "0", "MAT_MUL_EMU_BF16X9", "MAT_MUL_NO_FULL_LOAD",
                            "MAT_MUL_ON_THE_FLY",
                            "CV_MM_DISPATCH_SUPPORTED(MAT_MUL_TENSOR_LEVEL, MAT_MUL_EMU_BF16X9, "
                            "MAT_MUL_NO_FULL_LOAD, MAT_MUL_ON_THE_FLY)",
                            call_text, context);
    ss << "#endif" << std::endl;
  }
  ss << "}" << std::endl;
  return ss.str();
}

// 模式下沉包裹入口：仅动态 rtLaunch 图包裹（静态形态保持 7 参模板 + 编译期常量调用，
// 不包裹）；is_batch 与 avoid_tensor_api 由图属性推导，与分派入口同口径。分支内的 cube
// 调用改写为 noinline 启动函数调用，启动函数定义（文件作用域）写入 definitions。
std::string MaybeWrapCvCallWithModeChain(const std::string &call_text,
                                         const ascir::FusedScheduledResult &fused_schedule_result, bool launch_decouple,
                                         CvFusionContext context, std::stringstream &definitions) {
  if (!launch_decouple || IsStaticSchedResult(fused_schedule_result)) {
    return call_text;
  }
  bool is_batch = false;
  bool is_conv = false;
  std::string input_type;
  std::string output_type;
  ascgen_utils::MatMulAttr matmul_attr;
  GE_ASSERT_SUCCESS(
      ascgen_utils::GetCubeInfo(fused_schedule_result, is_batch, is_conv, input_type, output_type, matmul_attr));
  const bool avoid_tensor_api = is_conv || matmul_attr.offset_x == kAvoidTensorApiOffset;
  const std::string launch_calls = RewriteCvCallsToLaunchFunctions(
      call_text, GenValidName(fused_schedule_result.fused_graph_name.GetString()), definitions);
  if (launch_calls.empty()) {
    GELOGW("CV mode chain launch rewrite found no cube call, graph: %s",
           fused_schedule_result.fused_graph_name.GetString());
  }
  return WrapCvCallWithModeChain(launch_calls.empty() ? call_text : launch_calls, is_batch, avoid_tensor_api, context);
}
}  // namespace

Status Kernel::GenCommonCubeFuncForScheduleGroup(const ascir::FusedScheduledResult &fused_schedule_result,
                                                 const ascir::ImplGraph &graph, bool enable_group_parallel,
                                                 ascir::CubeTemplateType cube_type, const CodegenConfig &config,
                                                 const std::string &output, std::stringstream &ss,
                                                 std::stringstream &res_ss, bool use_list_tensor,
                                                 std::unordered_set<const std::string *> &kernel_file_ptr,
                                                 CvFusionContext context) {
  Kernel kernel(graph.GetName());
  kernel.SetUsingAttCalcQBTSizeConfig(config.using_att_calc_qbt_size);
  kernel.SetUseListTensor(use_list_tensor);
  kernel.tiler.SetTilingCaseId(0U);
  kernel.tiler.EnableGroupParallel(enable_group_parallel);
  kernel.tpipe.cv_fusion_type = cube_type;
  kernel.tpipe.is_inductor = config.is_inductor;
  GE_ASSERT_SUCCESS(Kernel::ParseGraph(graph, fused_schedule_result, kernel));
  const bool is_dynamic = !IsFrontendStaticSchedResult(fused_schedule_result) || config.is_inductor;
  GE_ASSERT_SUCCESS(kernel.GenerateKernelByNode(graph, ss, kernel_file_ptr, is_dynamic));
  // rtLaunch：kCommon cube 调用类型实参须统一 CVAutofuseTilingData（7 参模板作用域
  // 无 TILING_DATA_T，见 GenCubeCommonTilingSingleFuncCall 注释）。
  res_ss << MaybeWrapCvCallWithModeChain(
      kernel.GenCubeCommonTilingSingleFuncCall(graph, output, is_dynamic, config.launch_decouple),
      fused_schedule_result, config.launch_decouple, context, ss);
  return af::SUCCESS;
}

Status Kernel::AppendCommonDirectOutputCall(const ascir::FusedScheduledResult &fused_schedule_result,
                                            const ascir::ImplGraph &graph, const ascir::ImplGraph &direct_graph,
                                            size_t index, const ascir::ScheduledResult &scheduled,
                                            const CommonOutputReusePlan &plan, const CodegenConfig &config,
                                            ascir::TensorId cube_output_id, bool use_list_tensor, std::stringstream &ss,
                                            std::stringstream &direct_calls,
                                            std::unordered_set<const std::string *> &kernel_file_ptr, size_t graph_id,
                                            size_t common_index, size_t group_index) {
  GE_ASSERT_SUCCESS(
      GenCommonVectorImpl(fused_schedule_result, direct_graph, config, index, scheduled.enable_group_parallel,
                          use_list_tensor, cube_output_id, scheduled.schedule_groups, &plan,
                          plan.reuses_vector_output ? plan.output_name : "", ss, direct_calls, kernel_file_ptr));
  if (IsLogEnable(GE_MODULE_NAME, DLOG_INFO)) {
    // The device address guard selects the branch; the ATT candidate keeps its parent name.
    GELOGI(
        "[DFX] CV Common templates: graph=%zu result=%zu group=%zu tiling_key=%zu "
        "implementation=%s fallback_semantic_name=%s reuse_semantic_name=%s selection=runtime_guard",
        graph_id, common_index, group_index, index, graph.GetName().c_str(),
        NormalizeTemplateSemanticName(GetTemplateSemanticName(graph)).c_str(),
        NormalizeTemplateSemanticName(GetTemplateSemanticName(direct_graph)).c_str());
  }
  return af::SUCCESS;
}

Status Kernel::GenCommonVectorFuncForScheduleGroup(const ascir::FusedScheduledResult &fused_schedule_result,
                                                   size_t graph_id, size_t common_index, size_t group_index,
                                                   const ascir::ScheduledResult &scheduled,
                                                   const std::shared_ptr<const CommonOutputReusePlan> &plan,
                                                   const CodegenConfig &config, std::stringstream &ss,
                                                   std::stringstream &res_ss, bool use_list_tensor,
                                                   std::unordered_set<const std::string *> &kernel_file_ptr) {
  const auto &groups = scheduled.schedule_groups;
  const auto &graphs = groups[group_index].impl_graphs;
  std::stringstream original_calls;
  std::stringstream direct_calls;
  const auto override_name = plan == nullptr ? GetCommonCvVectorReuseOutputName(groups, group_index) : "";
  const auto cube_output_id = GetCommonBmmWorkspaceTensorId(groups);
  for (size_t i = 0U; i < graphs.size(); ++i) {
    if (plan != nullptr && plan->uses_legacy_vector_output) {
      GE_ASSERT_SUCCESS(GenCommonVectorImpl(fused_schedule_result, graphs[i], config, i,
                                            scheduled.enable_group_parallel, use_list_tensor, cube_output_id, groups,
                                            plan.get(), "", ss, original_calls, kernel_file_ptr));
      continue;
    }
    std::unique_ptr<ascir::ImplGraph> direct_graph;
    if (plan != nullptr) {
      direct_graph =
          std::make_unique<ascir::ImplGraph>((graphs[i].GetName() + "_" + template_semantic::kOutputReuse).c_str());
      GE_ASSERT_SUCCESS(plan->CreateDirectOutputGraph(graphs[i], *direct_graph));
    }
    GE_ASSERT_SUCCESS(GenCommonVectorImpl(fused_schedule_result, graphs[i], config, i, scheduled.enable_group_parallel,
                                          use_list_tensor, cube_output_id, groups, nullptr, override_name, ss,
                                          original_calls, kernel_file_ptr));
    if (direct_graph != nullptr) {
      GE_ASSERT_SUCCESS(AppendCommonDirectOutputCall(fused_schedule_result, graphs[i], *direct_graph, i, scheduled,
                                                     *plan, config, cube_output_id, use_list_tensor, ss, direct_calls,
                                                     kernel_file_ptr, graph_id, common_index, group_index));
    }
  }
  if (plan != nullptr && !plan->uses_legacy_vector_output) {
    res_ss << "if (cv_reuse_common_output) {\n"
           << direct_calls.str() << "\n} else {\n"
           << original_calls.str() << "\n}\n";
  } else {
    res_ss << original_calls.str();
  }
  return af::SUCCESS;
}

Status Kernel::GenCubeCommonFuncForScheduleGroup(
    const ascir::FusedScheduledResult &fused_schedule_result, const size_t graph_id, const size_t common_index,
    const size_t group_index, const CodegenConfig &config, std::stringstream &ss, std::stringstream &res_ss,
    const bool use_list_tensor, std::unordered_set<const std::string *> &kernel_file_ptr, CvFusionContext context) {
  const auto &scheduled = fused_schedule_result.node_idx_to_scheduled_results[graph_id][common_index];
  const auto &groups = scheduled.schedule_groups;
  const auto &graphs = groups[group_index].impl_graphs;
  const auto plan = CommonOutputReusePlan::Create(fused_schedule_result, scheduled, use_list_tensor);
  GE_ASSERT_TRUE(!graphs.empty());
  if (ascgen_utils::IsCubeType(graphs[0])) {
    const auto output = plan == nullptr ? GetCommonCvCubeReuseOutputName(groups, group_index)
                                        : "(cv_reuse_common_output ? " + plan->output_name + " : workspace)";
    return GenCommonCubeFuncForScheduleGroup(fused_schedule_result, graphs[0], scheduled.enable_group_parallel,
                                             scheduled.cube_type, config, output, ss, res_ss, use_list_tensor,
                                             kernel_file_ptr, context);
  }
  return GenCommonVectorFuncForScheduleGroup(fused_schedule_result, graph_id, common_index, group_index, scheduled,
                                             plan, config, ss, res_ss, use_list_tensor, kernel_file_ptr);
}

Status Kernel::GenCubeCommonFuncForAIV(const ascir::FusedScheduledResult &fused_schedule_result, const size_t graph_id,
                                       const size_t common_index, const size_t group_index, const CodegenConfig &config,
                                       std::stringstream &ss, std::stringstream &vec_ss, const bool use_list_tensor,
                                       std::unordered_set<const std::string *> &kernel_file_ptr) {
  vec_ss << "if ASCEND_IS_AIV {" << std::endl;
  vec_ss << "    #ifdef CV_SAFETY_FUSION_AIV_ONLY" << std::endl;
  vec_ss << "    SyncAll<true>();" << std::endl;
  vec_ss << "    #else" << std::endl;
  vec_ss << "    SyncAll<false>();" << std::endl;
  vec_ss << "    #endif" << std::endl;
  vec_ss << "    #ifdef CV_AIV_NUM" << std::endl;
  vec_ss << "        if (GetBlockIdx() >= CV_AIV_NUM) {" << std::endl;
  vec_ss << "            return;" << std::endl;
  vec_ss << "        }" << std::endl;
  vec_ss << "    #endif" << std::endl;
  if (!IsEmptyTensorSence(fused_schedule_result)) {
    vec_ss << "    GET_TILING_DATA(t, gm_tiling_data);" << std::endl;
    GE_ASSERT_SUCCESS(GenCubeCommonFuncForScheduleGroup(fused_schedule_result, graph_id, common_index, group_index,
                                                        config, ss, vec_ss, use_list_tensor, kernel_file_ptr,
                                                        CvFusionContext::kNone));
  }
  vec_ss << "}" << std::endl;
  return af::SUCCESS;
}

Status Kernel::GenCubeCommonFuncForAICMix(const ascir::FusedScheduledResult &fused_schedule_result,
                                          const size_t graph_id, const size_t common_index, const size_t group_index,
                                          const CodegenConfig &config, std::stringstream &ss,
                                          std::stringstream &cube_ss, const bool use_list_tensor,
                                          std::unordered_set<const std::string *> &kernel_file_ptr) {
  cube_ss << "    #ifdef CV_AIC_NUM" << std::endl;
  cube_ss << "      if ASCEND_IS_AIC {" << std::endl;
  cube_ss << "        if (GetBlockIdx() >= CV_AIC_NUM) {" << std::endl;
  cube_ss << "            SyncAll<false>();" << std::endl;
  cube_ss << "            return;" << std::endl;
  cube_ss << "        }" << std::endl;
  cube_ss << "      }" << std::endl;
  cube_ss << "    #endif" << std::endl;
  cube_ss << "    uint64_t vec_wss =  0U;" << std::endl;
  cube_ss << "    #ifdef CV_VEC_WSS" << std::endl;
  cube_ss << "        vec_wss =  CV_VEC_WSS;" << std::endl;
  cube_ss << "    #endif" << std::endl;
  GE_ASSERT_SUCCESS(GenCubeCommonFuncForScheduleGroup(fused_schedule_result, graph_id, common_index, group_index,
                                                      config, ss, cube_ss, use_list_tensor, kernel_file_ptr,
                                                      CvFusionContext::kNone));
  cube_ss << "    if ASCEND_IS_AIC {" << std::endl;
  cube_ss << "      SyncAll<false>();" << std::endl;
  cube_ss << "    }" << std::endl;
  return af::SUCCESS;
}

Status Kernel::GenCubeCommonFuncForAIC(const ascir::FusedScheduledResult &fused_schedule_result, const size_t graph_id,
                                       const size_t common_index, const size_t group_index, const CodegenConfig &config,
                                       std::stringstream &ss, std::stringstream &cube_ss, const bool use_list_tensor,
                                       std::unordered_set<const std::string *> &kernel_file_ptr) {
  cube_ss << "if ASCEND_IS_AIC {" << std::endl;
  cube_ss << "    #ifdef CV_AIC_NUM" << std::endl;
  cube_ss << "        if (GetBlockIdx() >= CV_AIC_NUM) {" << std::endl;
  cube_ss << "            SyncAll<false>();" << std::endl;
  cube_ss << "            return;" << std::endl;
  cube_ss << "        }" << std::endl;
  cube_ss << "    #endif" << std::endl;
  cube_ss << "    uint64_t vec_wss =  0U;" << std::endl;
  cube_ss << "    #ifdef CV_VEC_WSS" << std::endl;
  cube_ss << "        vec_wss =  CV_VEC_WSS;" << std::endl;
  cube_ss << "    #endif" << std::endl;
  GE_ASSERT_SUCCESS(GenCubeCommonFuncForScheduleGroup(fused_schedule_result, graph_id, common_index, group_index,
                                                      config, ss, cube_ss, use_list_tensor, kernel_file_ptr,
                                                      CvFusionContext::kNone));
  cube_ss << "    SyncAll<false>();" << std::endl;
  cube_ss << "}" << std::endl;
  return af::SUCCESS;
}

Status Kernel::GenCommonCubeMixChainOfCVFusion(const ascir::FusedScheduledResult &fused_schedule_result,
                                               size_t graph_id, size_t common_index, size_t group_index,
                                               const CodegenConfig &config, std::stringstream &ss,
                                               std::stringstream &cube_ss, bool use_list_tensor,
                                               std::unordered_set<const std::string *> &kernel_file_ptr,
                                               bool launch_decouple, bool compile_time_mix_mode) {
  // rtLaunch 双单元交叉门控：前端仅 mix_mode==2 时选 aiv handle（见设计约束），
  // AIV 单元（-D AF_AIV_UNIT）只保留 mix==2 的 kCommon 体，mix==1/0 分支不可达，
  // 整体裁掉（连同其 cube 调用点的实例化）；主单元（-D AF_MIX_UNIT）行为不变。
  // legacy/GE 两宏均未定义，三段全保留，文本与门控前逐字节一致。
  if (launch_decouple) {
    cube_ss << "#ifndef AF_AIV_UNIT" << std::endl;
  }
  cube_ss << (compile_time_mix_mode ? "if constexpr (MIX_MODE == 1) {" : "if (cv_tiling_data.mix_mode == 1) {")
          << std::endl;
  GE_ASSERT_SUCCESS(GenCubeCommonFuncForAICMixDynamic(fused_schedule_result, graph_id, common_index, group_index,
                                                      config, ss, cube_ss, use_list_tensor, kernel_file_ptr));
  cube_ss << (compile_time_mix_mode ? "} else if constexpr (MIX_MODE == 2) {"
                                    : "} else if (cv_tiling_data.mix_mode == 2) {")
          << std::endl;
  if (launch_decouple) {
    cube_ss << "#else" << std::endl;
    cube_ss << (compile_time_mix_mode ? "if constexpr (MIX_MODE == 2) {" : "if (cv_tiling_data.mix_mode == 2) {")
            << std::endl;
    cube_ss << "#endif" << std::endl;
  }
  // 主单元死路径裁剪：前端 mix_mode==2 恒走 aiv_handle，MIX 入口的 mix==2 分支
  // 不可达——主单元编译命令注入 -D AF_MIX_UNIT 裁剪。
  if (launch_decouple) {
    cube_ss << "#ifndef AF_MIX_UNIT" << std::endl;
  }
  GE_ASSERT_SUCCESS(GenCubeCommonFuncForAIVMixDynamic(fused_schedule_result, graph_id, common_index, group_index,
                                                      config, ss, cube_ss, use_list_tensor, kernel_file_ptr));
  if (launch_decouple) {
    cube_ss << "#endif" << std::endl;
  }
  return af::SUCCESS;
}

Status Kernel::GenCommonCubeMixZeroOfCVFusion(const ascir::FusedScheduledResult &fused_schedule_result, size_t graph_id,
                                              size_t common_index, size_t group_index, const CodegenConfig &config,
                                              std::stringstream &ss, std::stringstream &cube_ss, bool use_list_tensor,
                                              std::unordered_set<const std::string *> &kernel_file_ptr,
                                              bool launch_decouple) {
  // 共享闭括号：MIX/legacy 形态下关闭 else-if(mix==2)，AIV 形态下关闭 if(mix==2)。
  cube_ss << "}" << std::endl;
  // AIV 单元死路径裁剪：前端仅 mix_mode==2 选 aiv handle，else(mix==0) 分支
  // 在 AIV 单元不可达，整段（含闭括号）裁掉。共享闭括号已关闭 if(mix==2)，
  // 此处只发 else 头（不得再带闭括号）。
  if (launch_decouple) {
    cube_ss << "#ifndef AF_AIV_UNIT" << std::endl;
  }
  cube_ss << "else {" << std::endl;
  GE_ASSERT_SUCCESS(GenCubeCommonFuncForAICDynamic(fused_schedule_result, graph_id, common_index, group_index, config,
                                                   ss, cube_ss, use_list_tensor, kernel_file_ptr));
  cube_ss << "}" << std::endl;
  if (launch_decouple) {
    cube_ss << "#endif" << std::endl;
  }
  return af::SUCCESS;
}

Status Kernel::GenCommonCubeGroupOfCVFusion(const ascir::FusedScheduledResult &fused_schedule_result, size_t graph_id,
                                            size_t common_index, size_t group_index, const CodegenConfig &config,
                                            std::stringstream &ss, bool use_list_tensor,
                                            std::unordered_set<const std::string *> &kernel_file_ptr, bool is_dynamic,
                                            bool launch_decouple, bool compile_time_mix_mode, std::string &calls) {
  std::stringstream cube_ss;
  if (is_dynamic) {
    GE_ASSERT_SUCCESS(GenCommonCubeMixChainOfCVFusion(fused_schedule_result, graph_id, common_index, group_index,
                                                      config, ss, cube_ss, use_list_tensor, kernel_file_ptr,
                                                      launch_decouple, compile_time_mix_mode));
    GE_ASSERT_SUCCESS(GenCommonCubeMixZeroOfCVFusion(fused_schedule_result, graph_id, common_index, group_index, config,
                                                     ss, cube_ss, use_list_tensor, kernel_file_ptr, launch_decouple));
  } else {
    cube_ss << "#ifdef CV_SAFETY_FUSION_MIX_MODE" << std::endl;
    GE_ASSERT_SUCCESS(GenCubeCommonFuncForAICMix(fused_schedule_result, graph_id, common_index, group_index, config, ss,
                                                 cube_ss, use_list_tensor, kernel_file_ptr));
    cube_ss << "#else" << std::endl;
    GE_ASSERT_SUCCESS(GenCubeCommonFuncForAIC(fused_schedule_result, graph_id, common_index, group_index, config, ss,
                                              cube_ss, use_list_tensor, kernel_file_ptr));
    cube_ss << "#endif" << std::endl;
  }
  calls = cube_ss.str();
  return af::SUCCESS;
}

Status Kernel::GenCommonVectorGroupOfCVFusion(const ascir::FusedScheduledResult &fused_schedule_result, size_t graph_id,
                                              size_t common_index, size_t group_index, const CodegenConfig &config,
                                              std::stringstream &ss, bool use_list_tensor,
                                              std::unordered_set<const std::string *> &kernel_file_ptr, bool is_dynamic,
                                              std::string &calls) {
  std::stringstream vec_ss;
  if (is_dynamic) {
    GE_ASSERT_SUCCESS(GenCubeCommonFuncForAIVDynamic(fused_schedule_result, graph_id, common_index, group_index, config,
                                                     ss, vec_ss, use_list_tensor, kernel_file_ptr));
  } else {
    GE_ASSERT_SUCCESS(GenCubeCommonFuncForAIV(fused_schedule_result, graph_id, common_index, group_index, config, ss,
                                              vec_ss, use_list_tensor, kernel_file_ptr));
  }
  calls = vec_ss.str();
  return af::SUCCESS;
}

Status Kernel::GenCommonGroupCallsOfCVFusion(const ascir::FusedScheduledResult &fused_schedule_result, size_t graph_id,
                                             size_t common_index, size_t group_index, const ascir::ScheduleGroup &group,
                                             const CodegenConfig &config, std::stringstream &ss, bool use_list_tensor,
                                             std::unordered_set<const std::string *> &kernel_file_ptr, bool is_dynamic,
                                             bool launch_decouple, bool compile_time_mix_mode, std::string &calls) {
  // 区别cube group和vector group，cube group只有一张schedule_graphs
  if (ascgen_utils::IsCubeType(group.impl_graphs[0])) {
    return GenCommonCubeGroupOfCVFusion(fused_schedule_result, graph_id, common_index, group_index, config, ss,
                                        use_list_tensor, kernel_file_ptr, is_dynamic, launch_decouple,
                                        compile_time_mix_mode, calls);
  }
  return GenCommonVectorGroupOfCVFusion(fused_schedule_result, graph_id, common_index, group_index, config, ss,
                                        use_list_tensor, kernel_file_ptr, is_dynamic, calls);
}

Status Kernel::GenCubeCommonFuncOfCVFusion(const ascir::FusedScheduledResult &fused_schedule_result,
                                           const size_t graph_id, const size_t common_index,
                                           const CodegenConfig &config, std::stringstream &ss, std::stringstream &ss1,
                                           const bool use_list_tensor,
                                           std::unordered_set<const std::string *> &kernel_file_ptr, bool is_dynamic) {
  const auto &scheduled_results = fused_schedule_result.node_idx_to_scheduled_results[graph_id];
  // 宏标记口径与 GenCVKernelFuncWithMulGroup 的 fusion_mode_runtime 对齐（IsLaunchDecouple-
  // CvVariantEnabled 排除 conv2d），保证 conv2d 场景宏标记与模板形态同为 legacy。
  bool launch_decouple_is_batch = false;
  const bool launch_decouple = ascgen_utils::IsLaunchDecoupleCvVariantEnabled(
      fused_schedule_result, launch_decouple_is_batch, config.launch_decouple);
  const auto &schedule_groups = scheduled_results[common_index].schedule_groups;
  const bool compile_time_mix_mode =
      !IsConv2DFusedScheduled(fused_schedule_result) && !(config.is_inductor && launch_decouple);
  std::vector<std::vector<std::string>> per_group_func_calls;
  for (size_t j = 0U; j < schedule_groups.size(); j++) {
    GE_ASSERT_TRUE(!schedule_groups[j].impl_graphs.empty(), "schedule_graphs is empty");
    std::string group_calls;
    GE_ASSERT_SUCCESS(GenCommonGroupCallsOfCVFusion(fused_schedule_result, graph_id, common_index, j,
                                                    schedule_groups[j], config, ss, use_list_tensor, kernel_file_ptr,
                                                    is_dynamic, launch_decouple, compile_time_mix_mode, group_calls));
    // 保证cube处理代码在vector之前
    if (ascgen_utils::IsCubeType(schedule_groups[j].impl_graphs[0])) {
      per_group_func_calls.insert(per_group_func_calls.cbegin(), std::vector<std::string>{group_calls});
    } else {
      per_group_func_calls.emplace_back(std::vector<std::string>{group_calls});
    }
  }
  const auto output_reuse =
      CommonOutputReusePlan::Create(fused_schedule_result, scheduled_results[common_index], use_list_tensor);
  if (output_reuse != nullptr) {
    ss1 << "{\n" << output_reuse->GenerateGuard(config, is_dynamic);
  }
  AppendFuncCall(ss1, per_group_func_calls.cbegin(), per_group_func_calls.cend());
  if (output_reuse != nullptr) {
    ss1 << "}\n";
  }
  return af::SUCCESS;
}

Status Kernel::GenMulGroupKernelWithParseTilingData(const ascir::FusedScheduledResult &fused_schedule_result,
                                                    const size_t graph_id, const CodegenConfig &config,
                                                    std::stringstream &ss, std::stringstream &ss1, bool use_list_tensor,
                                                    std::unordered_set<const std::string *> &kernel_file_ptr) {
  auto scheduled_results = fused_schedule_result.node_idx_to_scheduled_results[graph_id];
  uint32_t function_id = kFuncIdBegin;
  const bool support_parallel_compile = !config.is_inductor;
  for (size_t i = 0; i < scheduled_results.size(); i++) {
    auto schedule_groups = scheduled_results[i].schedule_groups;
    auto enable_group_parallel = scheduled_results[i].enable_group_parallel;
    ascir::CubeTemplateType cv_fusion_type = scheduled_results[i].cube_type;
    if (cv_fusion_type == ascir::CubeTemplateType::kCommon) {
      GE_ASSERT_SUCCESS(GenCubeCommonFuncOfCVFusion(fused_schedule_result, graph_id, i, config, ss, ss1,
                                                    use_list_tensor, kernel_file_ptr));
      continue;
    } else if (cv_fusion_type == ascir::CubeTemplateType::kDefault) {
      ss1 << (i == 0 ? "  if" : " else if ") << "(t." << "graph" << std::to_string(graph_id)
          << "_tiling_key == " << std::to_string(i) << ") {" << std::endl;
    }
    std::vector<std::vector<std::string>> per_group_func_calls;
    bool enable_parallel_compile = true;
    for (size_t j = 0; j < schedule_groups.size(); j++) {
      std::vector<std::string> func_calls;
      auto schedule_graphs = schedule_groups[j].impl_graphs;
      bool vector_no_db_flag = true;
      for (size_t k = 0; k < schedule_graphs.size(); k++) {
        std::string tiling_data = "AscGraph" + std::to_string(graph_id) + "ScheduleResult" + std::to_string(i) + "G" +
                                  std::to_string(j) + "TilingData";
        Kernel kernel(schedule_graphs[k].GetName());
        kernel.SetUsingAttCalcQBTSizeConfig(config.using_att_calc_qbt_size);
        kernel.SetUseListTensor(use_list_tensor);
        kernel.tiler.SetTilingCaseId(k);
        kernel.tiler.EnableGroupParallel(enable_group_parallel);
        kernel.tpipe.cv_fusion_type = cv_fusion_type;
        kernel.tpipe.is_inductor = config.is_inductor;
        GE_CHK_STATUS_RET(Kernel::ParseGraph(schedule_graphs[k], fused_schedule_result, kernel),
                          "Codegen parse graph failed");
        GE_CHK_STATUS_RET(kernel.GenerateKernelByNode(schedule_graphs[k], ss, kernel_file_ptr, false),
                          "Gen api headers failed");

        std::string filed_name = GroupTilingFieldName(graph_id, i, j);
        const bool need_sync_all =
            NeedSyncAll(kernel.has_workspace_node && j != schedule_groups.size() - 1, scheduled_results[i], j);
        if (ascgen_utils::IsCubeType(schedule_graphs[k])) {
          func_calls.emplace_back(kernel.GenCubeTilingFuncCall(schedule_graphs[k]));
        } else if (cv_fusion_type == ascir::CubeTemplateType::kUBFuse) {
          GE_CHK_STATUS_RET(
              kernel.GenerateVecFuncOfCVFusion(ss, vector_no_db_flag, IsConv2DFusedScheduled(fused_schedule_result),
                                               false, false, "", false, config.launch_decouple),
              "Gen CV fusion Func failed");
          GE_CHK_STATUS_RET(kernel.InitCVFusionAddr(ss1, vector_no_db_flag), "Init CV Fusion Addr failed");
          vector_no_db_flag = false;  // 和schedule约定，不开db的vector在前面
          continue;
        } else {
          std::string tmp;
          GE_CHK_STATUS_RET(kernel.Generate(schedule_graphs[k].GetName(), tiling_data, tmp, schedule_graphs[k]),
                            "Codegen generate kernel for %s failed", schedule_graphs[k].GetName().c_str());
          ss << tmp;
          func_calls.emplace_back(kernel.GenTilingFuncCall(schedule_graphs[k].GetName(), filed_name, k,
                                                           enable_group_parallel, need_sync_all));
          enable_parallel_compile = (enable_parallel_compile && kernel.GetEnableParallelCompile());
        }
      }
      if (!func_calls.empty()) {
        per_group_func_calls.emplace_back(std::move(func_calls));
      }
    }
    auto max_group_per_compile_unit = GetMaxGroupPerCompileUnit(enable_parallel_compile);
    if (!enable_group_parallel || per_group_func_calls.size() <= static_cast<size_t>(max_group_per_compile_unit)) {
      AppendFuncCall(ss1, per_group_func_calls.cbegin(), per_group_func_calls.cend());
    } else {
      const auto kernel_args = PackingFuncArgs("const AutofuseTilingData", fused_schedule_result, use_list_tensor);
      const auto packing_func_names = Kernel::GenPackingFunctions(
          ss, kernel_args, per_group_func_calls, max_group_per_compile_unit, function_id, support_parallel_compile);
      GenPackingFunctionCalls(ss1, kernel_args, packing_func_names);
    }
    if (cv_fusion_type == ascir::CubeTemplateType::kDefault) {
      ss1 << "  }";
    }
  }
  if (support_parallel_compile) {
    FakeTilingIds(ss, function_id);
  }
  return af::SUCCESS;
}

Status Kernel::GenKernelFuncWithParseTilingData(const ascir::FusedScheduledResult &fused_schedule_result,
                                                const CodegenConfig &config, std::stringstream &ss,
                                                std::stringstream &ss1, bool use_list_tensor) {
  std::unordered_set<const std::string *> kernel_file_ptr;
  for (size_t graph_id = 0; graph_id < fused_schedule_result.node_idx_to_scheduled_results.size(); graph_id++) {
    auto scheduled_results = fused_schedule_result.node_idx_to_scheduled_results[graph_id];
    if ((fused_schedule_result.node_idx_to_scheduled_results.size() == 1) && (scheduled_results.size() == 1) &&
        (scheduled_results[0].schedule_groups.size() == 1)) {
      auto schedule_graphs = scheduled_results[0].schedule_groups[0].impl_graphs;
      GE_ASSERT_SUCCESS(GenSingleGroupKernelWithParseTilingData(fused_schedule_result, schedule_graphs, config, ss, ss1,
                                                                use_list_tensor, kernel_file_ptr));
    } else {
      GE_ASSERT_SUCCESS(GenMulGroupKernelWithParseTilingData(fused_schedule_result, graph_id, config, ss, ss1,
                                                             use_list_tensor, kernel_file_ptr));
      ss1 << std::endl;
      if ((graph_id + 1) < fused_schedule_result.node_idx_to_scheduled_results.size()) {
        ss1 << "  SyncAll();" << std::endl;
      }
    }
  }
  return af::SUCCESS;
}

Status Kernel::GenCubeCommonFuncForAIVDynamic(const ascir::FusedScheduledResult &fused_schedule_result,
                                              const size_t graph_id, const size_t common_index,
                                              const size_t group_index, const CodegenConfig &config,
                                              std::stringstream &ss, std::stringstream &vec_ss,
                                              const bool use_list_tensor,
                                              std::unordered_set<const std::string *> &kernel_file_ptr) {
  bool launch_decouple_is_batch = false;
  const bool launch_decouple = ascgen_utils::IsLaunchDecoupleCvVariantEnabled(
      fused_schedule_result, launch_decouple_is_batch, config.launch_decouple);
  vec_ss << "if ASCEND_IS_AIV {" << std::endl;
  vec_ss << (!IsConv2DFusedScheduled(fused_schedule_result) && !(config.is_inductor && launch_decouple)
                 ? "    if constexpr (MIX_MODE == 2) {"
                 : "    if (cv_tiling_data.mix_mode == 2) {")
         << std::endl;
  vec_ss << "      SyncAll<true>();" << std::endl;
  vec_ss << "    } else {" << std::endl;
  vec_ss << "      SyncAll<false>();" << std::endl;
  vec_ss << "    }" << std::endl;
  vec_ss << "    if (cv_tiling_data.cv_aiv_num != 0) {" << std::endl;
  vec_ss << "        if (GetBlockIdx() >= cv_tiling_data.cv_aiv_num) {" << std::endl;
  vec_ss << "            return;" << std::endl;
  vec_ss << "        }" << std::endl;
  vec_ss << "    }" << std::endl;
  if (!IsEmptyTensorSence(fused_schedule_result)) {
    GE_ASSERT_SUCCESS(GenCubeCommonFuncForScheduleGroup(fused_schedule_result, graph_id, common_index, group_index,
                                                        config, ss, vec_ss, use_list_tensor, kernel_file_ptr,
                                                        CvFusionContext::kMix2));
  }
  vec_ss << "}" << std::endl;
  return af::SUCCESS;
}

Status Kernel::GenCubeCommonFuncForAICDynamic(const ascir::FusedScheduledResult &fused_schedule_result,
                                              const size_t graph_id, const size_t common_index,
                                              const size_t group_index, const CodegenConfig &config,
                                              std::stringstream &ss, std::stringstream &cube_ss,
                                              const bool use_list_tensor,
                                              std::unordered_set<const std::string *> &kernel_file_ptr) {
  cube_ss << "if ASCEND_IS_AIC {" << std::endl;
  cube_ss << "    if (cv_tiling_data.cv_aic_num != 0) {" << std::endl;
  cube_ss << "        if (GetBlockIdx() >= cv_tiling_data.cv_aic_num) {" << std::endl;
  cube_ss << "            SyncAll<false>();" << std::endl;
  cube_ss << "            return;" << std::endl;
  cube_ss << "        }" << std::endl;
  cube_ss << "    }" << std::endl;
  cube_ss << "    uint64_t vec_wss =  0U;" << std::endl;
  cube_ss << "    if (cv_tiling_data.cv_vec_wss != 0) {" << std::endl;
  cube_ss << "        vec_wss = cv_tiling_data.cv_vec_wss;" << std::endl;
  cube_ss << "    }" << std::endl;
  GE_ASSERT_SUCCESS(GenCubeCommonFuncForScheduleGroup(fused_schedule_result, graph_id, common_index, group_index,
                                                      config, ss, cube_ss, use_list_tensor, kernel_file_ptr,
                                                      CvFusionContext::kMix0));
  cube_ss << "    SyncAll<false>();" << std::endl;
  cube_ss << "}" << std::endl;
  return af::SUCCESS;
}

Status Kernel::GenCubeCommonFuncForAICMixDynamic(const ascir::FusedScheduledResult &fused_schedule_result,
                                                 const size_t graph_id, const size_t common_index,
                                                 const size_t group_index, const CodegenConfig &config,
                                                 std::stringstream &ss, std::stringstream &cube_ss,
                                                 const bool use_list_tensor,
                                                 std::unordered_set<const std::string *> &kernel_file_ptr) {
  cube_ss << "    if (cv_tiling_data.cv_aic_num != 0) {" << std::endl;
  cube_ss << "      if ASCEND_IS_AIC {" << std::endl;
  cube_ss << "        if (GetBlockIdx() >= cv_tiling_data.cv_aic_num) {" << std::endl;
  cube_ss << "            SyncAll<false>();" << std::endl;
  cube_ss << "            return;" << std::endl;
  cube_ss << "        }" << std::endl;
  cube_ss << "      }" << std::endl;
  cube_ss << "    }" << std::endl;
  cube_ss << "    uint64_t vec_wss =  0U;" << std::endl;
  cube_ss << "    if (cv_tiling_data.cv_vec_wss != 0) {" << std::endl;
  cube_ss << "        vec_wss =  cv_tiling_data.cv_vec_wss;" << std::endl;
  cube_ss << "    }" << std::endl;
  GE_ASSERT_SUCCESS(GenCubeCommonFuncForScheduleGroup(fused_schedule_result, graph_id, common_index, group_index,
                                                      config, ss, cube_ss, use_list_tensor, kernel_file_ptr,
                                                      CvFusionContext::kMix1));
  cube_ss << "    if ASCEND_IS_AIC {" << std::endl;
  cube_ss << "      SyncAll<false>();" << std::endl;
  cube_ss << "    }" << std::endl;
  return af::SUCCESS;
}

Status Kernel::GenCubeCommonFuncForAIVMixDynamic(const ascir::FusedScheduledResult &fused_schedule_result,
                                                 const size_t graph_id, const size_t common_index,
                                                 const size_t group_index, const CodegenConfig &config,
                                                 std::stringstream &ss, std::stringstream &cube_ss,
                                                 const bool use_list_tensor,
                                                 std::unordered_set<const std::string *> &kernel_file_ptr) {
  cube_ss << "    uint64_t vec_wss =  0U;" << std::endl;
  cube_ss << "    if (cv_tiling_data.cv_vec_wss != 0) {" << std::endl;
  cube_ss << "        vec_wss =  cv_tiling_data.cv_vec_wss;" << std::endl;
  cube_ss << "    }" << std::endl;
  GE_ASSERT_SUCCESS(GenCubeCommonFuncForScheduleGroup(fused_schedule_result, graph_id, common_index, group_index,
                                                      config, ss, cube_ss, use_list_tensor, kernel_file_ptr,
                                                      CvFusionContext::kMix2));
  cube_ss << "    SyncAll<true>();" << std::endl;
  return af::SUCCESS;
}

namespace {
void AppendDynamicBmmInputMaterialization(const af::AscNodePtr &b_view, const std::string &input_name,
                                          const std::string &type, std::stringstream &ss1) {
  const auto &shape = b_view->outputs[0].attr.repeats;
  std::string static_dimensions;
  for (const auto &dim : shape) {
    int64_t value = 0;
    static_dimensions += ", " + std::to_string(dim.GetConstValue(value) ? value : 0);
  }
  if (CanPackBmmInput(b_view)) {
    ss1 << "  if (cv_input_plan.b_input_shape[2] == 1U) {\n"
        << "    CvMaterializeBmmInput<" << type << ", true" << static_dimensions << ">(" << input_name
        << ", cv_bmm_input, cv_input_plan.b_input_shape[0], cv_input_plan.b_input_shape[1], "
           "cv_input_plan.b_input_shape[2]);\n  } else {\n";
  }
  ss1 << "    CvMaterializeBmmInput<" << type << ", false" << static_dimensions << ">(" << input_name
      << ", cv_bmm_input, cv_input_plan.b_input_shape[0], cv_input_plan.b_input_shape[1], "
         "cv_input_plan.b_input_shape[2]);\n";
  if (CanPackBmmInput(b_view)) {
    ss1 << "  }\n";
  }
}

Status AppendBmmInputViewPrologue(const ascir::FusedScheduledResult &fused_schedule_result,
                                  const af::AscNodePtr &b_view, bool use_list_tensor, bool fusion_mode_runtime,
                                  std::stringstream &ss1) {
  GE_ASSERT_TRUE(!use_list_tensor, "Static BMM View expects individual tensor addresses");
  const auto &shape = b_view->outputs[0].attr.repeats;
  const auto input_name = GenValidName((*b_view->GetInDataNodes().begin())->GetName());
  std::string type;
  GE_ASSERT_SUCCESS(Tensor::DtypeName(b_view->outputs[0].attr.dtype, type));
  ss1 << "GM_ADDR cv_bmm_input = " << input_name << ";\n";
  const bool is_static_view = IsFrontendStaticSchedResult(fused_schedule_result);
  if (is_static_view) {
    ss1 << "constexpr const auto &cv_input_plan = kConstTilingData.extern_tiling_data.cv_tiling_data;\n"
        << "if constexpr (cv_input_plan.materialize_b) {\n";
  } else {
    if (fusion_mode_runtime) {
      ss1 << "const auto &cv_input_plan = t.cv_tiling_data;\n";
    }
    ss1 << "if (cv_input_plan.materialize_b) {\n";
  }
  // Keep the original workspace base: native APIs may obtain it from the kernel ABI.
  ss1 << "  constexpr uint64_t kBmmInputWorkspaceAlignment = 512U;\n";
  ss1 << "  const uint64_t cv_bmm_input_offset = "
         "((cv_input_plan.cv_vec_wss + cv_input_plan.b_workspace_offset + "
         "kBmmInputWorkspaceAlignment - 1U) / kBmmInputWorkspaceAlignment) * kBmmInputWorkspaceAlignment;\n";
  ss1 << "  cv_bmm_input = workspace + cv_bmm_input_offset;\n";
  if (is_static_view) {
    ss1 << "  CvMaterializeBmmInput<" << type << ", " << (CanPackBmmInput(b_view) ? "true" : "false") << ", "
        << shape[0].Str().get() << ", " << shape[1].Str().get() << ", " << shape[2].Str().get() << ">(" << input_name
        << ", cv_bmm_input);\n";
  } else {
    AppendDynamicBmmInputMaterialization(b_view, input_name, type, ss1);
  }
  ss1 << "}\n";
  return af::SUCCESS;
}

}  // namespace

struct Kernel::CvKernelContext {
  const ascir::FusedScheduledResult &result;
  const CodegenConfig &config;
  std::stringstream &definitions;
  std::stringstream &body;
  bool use_list_tensor;
  bool support_parallel_compile;
  bool specialize_ge_matmul;
  bool launch_decouple_enabled;
  bool fusion_mode_runtime;
  bool has_common_group = false;
  uint32_t function_id = kFuncIdBegin;
  std::unordered_set<const std::string *> headers;

  CvKernelContext(const ascir::FusedScheduledResult &fused, const CodegenConfig &options, std::stringstream &ss,
                  std::stringstream &ss1, bool list_tensor)
      : result(fused),
        config(options),
        definitions(ss),
        body(ss1),
        use_list_tensor(list_tensor),
        support_parallel_compile(!options.is_inductor),
        specialize_ge_matmul(!options.is_inductor && !IsConv2DFusedScheduled(fused)) {
    bool is_batch = false;
    launch_decouple_enabled = ascgen_utils::IsLaunchDecoupleCvVariantEnabled(fused, is_batch, options.launch_decouple);
    fusion_mode_runtime = options.is_inductor && launch_decouple_enabled;
  }
};

namespace {
// 设备侧 fusion/UB 判定 helper（is_cv_safety_fusion_mode / is_cv_ub_supported_key）发射：
// GE 侧 constexpr 路径与动态 rtLaunch 模式链语境裁剪共用（两处发射条件互斥）。
af::Status AppendCvDeviceModeHelperDefs(std::stringstream &definitions,
                                        const ascir::FusedScheduledResult &fused_schedule_result) {
  bool is_batch = false;
  bool is_conv = false;
  std::string input_type;
  std::string output_type;
  ascgen_utils::MatMulAttr matmul_attr;
  GE_ASSERT_SUCCESS(
      ascgen_utils::GetCubeInfo(fused_schedule_result, is_batch, is_conv, input_type, output_type, matmul_attr));
  AppendCvSafetyMixModeHelperDefs(definitions, is_batch, true);
  // native_iterbatch 与 constexpr 路径同口径（宿主选择规则须与设备侧判定一致）。
  AppendCvUbSupportedKeyHelperDef(definitions, is_batch ? "false" : "sizeof(" + output_type + ") == sizeof(float)",
                                  true, is_batch && ascir::HasCvBroadcast(fused_schedule_result));
  return af::SUCCESS;
}

// 模式下沉（动态 rtLaunch）：tiling key 模式位退出模板参数后，图函数体内运行时解码为模式
// 局部量，供模式链分支条件与 cube 调用（经 constexpr 同名遮蔽）使用。解码口径与分派入口
// 位域布局一致（A_TRANS/B_TRANS 为模板参数，不在此解码）。
void AppendCvModeBitsDecoding(std::stringstream &body) {
  body << "const int64_t cv_mode_tiling_key = gm_tiling_data.extern_tiling_data.cube_tiling_key;" << std::endl;
  body << "int8_t API_LEVEL = static_cast<int8_t>((cv_mode_tiling_key >> 0) & 0xF);" << std::endl;
  body << "int8_t BATCH_MODEL = static_cast<int8_t>((cv_mode_tiling_key >> 8) & 0xF);" << std::endl;
  body << "int8_t MODEL = static_cast<int8_t>((cv_mode_tiling_key >> 12) & 0xF);" << std::endl;
  body << "int8_t FULL_LOAD = static_cast<int8_t>((cv_mode_tiling_key >> 16) & 0xF);" << std::endl;
  body << "int8_t L0C2OUT_MODEL = static_cast<int8_t>((cv_mode_tiling_key >> 20) & 0xF);" << std::endl;
}
}  // namespace

Status Kernel::AppendCvKernelTilingPrologue(CvKernelContext &ctx) {
  if (ctx.specialize_ge_matmul) {
    GE_ASSERT_SUCCESS(AppendCvDeviceModeHelperDefs(ctx.definitions, ctx.result));
    ctx.body << "constexpr int64_t cv_cube_tiling_key = API_LEVEL | (A_TRANS << 4) | (B_TRANS << 6) | "
                "(BATCH_MODEL << 8) | (MODEL << 12) | (FULL_LOAD << 16) | (L0C2OUT_MODEL << 20);\n"
                "constexpr int MIX_MODE = is_cv_safety_fusion_mode(cv_cube_tiling_key);\n";
  }
  if (ctx.fusion_mode_runtime && !IsStaticSchedResult(ctx.result)) {
    // 模式下沉：模式链分支的语境裁剪需要设备侧 fusion/UB 判定 helper。GE 侧设备版在
    // specialize_ge_matmul 分支发射（!is_inductor），与本条件互斥不冲突。
    GE_ASSERT_SUCCESS(AppendCvDeviceModeHelperDefs(ctx.definitions, ctx.result));
  }
  if (ctx.config.is_inductor) {
    ctx.body << "#ifdef INDUCTOR_CONST_TILING_DATA" << std::endl;
    ctx.body << "const CVAutofuseTilingData& gm_tiling_data = kConstTilingData;" << std::endl;
    ctx.body << "#else" << std::endl;
    ctx.body << (ctx.fusion_mode_runtime ? "const CVAutofuseTilingData& gm_tiling_data = t;"
                                         : "const TILING_DATA_T& "
                                           "gm_tiling_data = t;")
             << std::endl;
    ctx.body << "#endif" << std::endl;
  } else {
    const auto tiling_type = IsConv2DFusedScheduled(ctx.result) ? "CVAutofuseTilingData" : "CVVectorTilingData";
    ctx.body << "GET_TILING_DATA_WITH_STRUCT(" << tiling_type << ", cv_tiling, gm_tiling_data);" << std::endl;
    ctx.body << "const auto &cv_tiling_data = cv_tiling.cv_tiling_data;" << std::endl;
  }
  if (ctx.fusion_mode_runtime && !IsStaticSchedResult(ctx.result)) {
    AppendCvModeBitsDecoding(ctx.body);
  }
  return af::SUCCESS;
}

Status Kernel::GenInductorFixpipKernel(CvKernelContext &ctx, bool has_b_view) {
  const auto &graphs = ctx.result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs;
  GE_ASSERT_TRUE(graphs.size() == 1U, "Pure Fixpip expects one Cube implementation");
  Kernel cube(graphs[0].GetName());
  cube.SetUseListTensor(ctx.use_list_tensor);
  cube.tpipe.cv_fusion_type = ascir::CubeTemplateType::kFixpip;
  cube.tpipe.is_inductor = true;
  GE_ASSERT_SUCCESS(Kernel::ParseGraph(graphs[0], ctx.result, cube));
  GE_ASSERT_SUCCESS(cube.GenerateKernelByNode(graphs[0], ctx.definitions, ctx.headers, false));
  // Packing requires AIV participation, but AIC-only native implementations must not run on AIV.
  if (has_b_view) {
    ctx.body << (ctx.fusion_mode_runtime ? "if (t.cv_tiling_data.mix_mode == 0) {" : "if constexpr (MIX_MODE == 0) {")
             << " if ASCEND_IS_AIV { return; } }\n";
  }
  ctx.body << cube.GenCubeTilingFuncCall(graphs[0], false, ctx.launch_decouple_enabled);
  return af::SUCCESS;
}

Status Kernel::AppendCvKernelFusionBranch(CvKernelContext &ctx) {
  ctx.body << (ctx.fusion_mode_runtime ? "if (t.cv_tiling_data.fusion_mode == 0) {"
                                       : (ctx.config.is_inductor ? "if constexpr (FUSION_MODE == 0) {"
                                                                 : "if (cv_tiling_data.fusion_mode == 0) {"))
           << std::endl;
  // AIV 编译单元死路径裁剪：前端仅 mix_mode==2 选 aiv_handle（mix=2 ⟹ fusion=1），
  // fusion if 的 UB 分支体在 AIV 单元不可达。#ifndef 仅 rtLaunch 形态生成、由 kCommon
  // 分支闭合（kCommon 兜底组须唯一，断言拦截——多余组会使 "} else {" 无法挂接）。
  const size_t common_group_count = Kernel::CountCommonFallbackGroups(ctx.result);
  if (ctx.fusion_mode_runtime) {
    GE_ASSERT_TRUE(common_group_count <= 1UL, "At most one kCommon fallback group is expected in CV fused graph");
  }
  ctx.has_common_group = common_group_count > 0UL;
  if (ctx.fusion_mode_runtime && ctx.has_common_group) {
    ctx.body << "#ifndef AF_AIV_UNIT" << std::endl;
  }
  if (ctx.specialize_ge_matmul) {
    ctx.body << "if constexpr (is_cv_ub_supported_key(cv_cube_tiling_key)) {" << std::endl;
  }
  return af::SUCCESS;
}

Status Kernel::GenCvKernelCommonCase(CvKernelContext &ctx, size_t graph_id, size_t i) {
  if (ctx.specialize_ge_matmul) {
    ctx.body << "}" << std::endl;
  }
  if (ctx.fusion_mode_runtime && ctx.has_common_group) {
    ctx.body << "#endif" << std::endl;  // 闭合 UB 体裁剪宏（kCommon 唯一兜底组）
  }
  ctx.body << "} else {" << std::endl;
  if (ctx.config.is_inductor) {
    ctx.body << "#ifdef INDUCTOR_CONST_TILING_DATA" << std::endl;
    ctx.body << "const CVTilingData& cv_tiling_data = kConstTilingData.cv_tiling_data;" << std::endl;
    ctx.body << "#else" << std::endl;
    ctx.body << "const CVTilingData &cv_tiling_data = t.cv_tiling_data;" << std::endl;
    ctx.body << "#endif" << std::endl;
  } else {
    ctx.body << "const auto &t = cv_tiling.tiling_data;" << std::endl;
  }
  GE_ASSERT_SUCCESS(GenCubeCommonFuncOfCVFusion(ctx.result, graph_id, i, ctx.config, ctx.definitions, ctx.body,
                                                ctx.use_list_tensor, ctx.headers, true));
  ctx.body << "}" << std::endl;
  return af::SUCCESS;
}

Status Kernel::PrepareCvKernelImpl(Kernel &kernel, CvKernelContext &ctx, const ascir::ImplGraph &graph,
                                   ascir::CubeTemplateType cv_fusion_type, size_t tiling_case_id,
                                   bool enable_group_parallel) {
  kernel.SetUsingAttCalcQBTSizeConfig(ctx.config.using_att_calc_qbt_size);
  kernel.SetUseListTensor(ctx.use_list_tensor);
  kernel.tiler.SetTilingCaseId(tiling_case_id);
  kernel.tiler.EnableGroupParallel(enable_group_parallel);
  kernel.tpipe.cv_fusion_type = cv_fusion_type;
  kernel.tpipe.is_inductor = ctx.config.is_inductor;
  GE_CHK_STATUS_RET(Kernel::ParseGraph(graph, ctx.result, kernel), "Codegen parse graph failed");
  GE_CHK_STATUS_RET(kernel.GenerateKernelByNode(graph, ctx.definitions, ctx.headers, true), "Gen api headers failed");
  return af::SUCCESS;
}

Status Kernel::GenCvKernelImpl(CvKernelContext &ctx, size_t graph_id, size_t i, size_t j, size_t k,
                               bool &vector_no_db_flag, bool &enable_parallel_compile,
                               std::vector<std::string> &func_calls) {
  const auto &scheduled_result = ctx.result.node_idx_to_scheduled_results[graph_id][i];
  const auto &schedule_groups = scheduled_result.schedule_groups;
  const auto &schedule_graphs = schedule_groups[j].impl_graphs;
  const auto cv_fusion_type = scheduled_result.cube_type;
  const auto enable_group_parallel = scheduled_result.enable_group_parallel;
  std::string tiling_data = "AscGraph" + std::to_string(graph_id) + "ScheduleResult" + std::to_string(i) + "G" +
                            std::to_string(j) + "TilingData";
  Kernel kernel(schedule_graphs[k].GetName());
  GE_ASSERT_SUCCESS(PrepareCvKernelImpl(kernel, ctx, schedule_graphs[k], cv_fusion_type, k, enable_group_parallel));

  const auto filed_name = GroupTilingFieldName(graph_id, i, j);
  const bool need_sync_all =
      NeedSyncAll(kernel.has_workspace_node && j != schedule_groups.size() - 1, scheduled_result, j);
  if (ascgen_utils::IsCubeType(schedule_graphs[k])) {
    // 模式下沉：cube 调用经模式链包裹（语境裁剪见 WrapCvCallWithModeChain）
    func_calls.emplace_back(
        MaybeWrapCvCallWithModeChain(kernel.GenCubeTilingFuncCall(schedule_graphs[k], true, ctx.fusion_mode_runtime),
                                     ctx.result, ctx.fusion_mode_runtime, CvFusionContext::kUb, ctx.definitions));
  } else if (cv_fusion_type == ascir::CubeTemplateType::kUBFuse) {
    GE_CHK_STATUS_RET(
        kernel.GenerateVecFuncOfCVFusion(ctx.definitions, vector_no_db_flag, IsConv2DFusedScheduled(ctx.result), true,
                                         ctx.config.is_inductor, "", false, ctx.fusion_mode_runtime),
        "Gen CV fusion Func failed");
    GE_CHK_STATUS_RET(kernel.InitCVFusionAddr(ctx.body, vector_no_db_flag, true, ctx.config.is_inductor,
                                              IsConv2DFusedScheduled(ctx.result), "", ctx.fusion_mode_runtime),
                      "Init CV Fusion Addr failed");
    vector_no_db_flag = false;  // 和schedule约定，不开db的vector在前面
    return af::SUCCESS;
  } else {
    std::string tmp;
    GE_CHK_STATUS_RET(kernel.Generate(schedule_graphs[k].GetName(), tiling_data, tmp, schedule_graphs[k]),
                      "Codegen generate kernel for %s failed", schedule_graphs[k].GetName().c_str());
    ctx.definitions << tmp;
    func_calls.emplace_back(
        kernel.GenTilingFuncCall(schedule_graphs[k].GetName(), filed_name, k, enable_group_parallel, need_sync_all));
    enable_parallel_compile = (enable_parallel_compile && kernel.GetEnableParallelCompile());
  }
  return af::SUCCESS;
}

Status Kernel::CollectCvKernelGroupCalls(CvKernelContext &ctx, size_t graph_id, size_t i,
                                         std::vector<std::vector<std::string>> &per_group_func_calls,
                                         bool &enable_parallel_compile) {
  const auto &schedule_groups = ctx.result.node_idx_to_scheduled_results[graph_id][i].schedule_groups;
  for (size_t j = 0; j < schedule_groups.size(); ++j) {
    std::vector<std::string> func_calls;
    bool vector_no_db_flag = true;
    for (size_t k = 0; k < schedule_groups[j].impl_graphs.size(); ++k) {
      GE_ASSERT_SUCCESS(
          GenCvKernelImpl(ctx, graph_id, i, j, k, vector_no_db_flag, enable_parallel_compile, func_calls));
    }
    if (!func_calls.empty()) {
      per_group_func_calls.emplace_back(std::move(func_calls));
    }
  }
  return af::SUCCESS;
}

namespace {
bool HasCvNRowBroadcast(const ascir::ScheduledResult &scheduled_result) {
  bool has_n_broadcast = false;
  for (const auto &group : scheduled_result.schedule_groups) {
    for (const auto &graph : group.impl_graphs) {
      for (const auto &node : graph.GetAllNodes()) {
        has_n_broadcast = has_n_broadcast || !ascir::GetCvBroadcastShape(*node).empty();
      }
    }
  }
  return has_n_broadcast;
}
}  // namespace

Status Kernel::GenCvKernelScheduledResult(CvKernelContext &ctx, size_t graph_id, size_t i) {
  const auto &scheduled_result = ctx.result.node_idx_to_scheduled_results[graph_id][i];
  const auto cv_fusion_type = scheduled_result.cube_type;
  if (cv_fusion_type == ascir::CubeTemplateType::kCommon) {
    return GenCvKernelCommonCase(ctx, graph_id, i);
  } else if (cv_fusion_type == ascir::CubeTemplateType::kDefault) {
    ctx.body << (i == 0 ? "  if" : " else if ") << "(t." << "graph" << std::to_string(graph_id)
             << "_tiling_key == " << std::to_string(i) << ") {" << std::endl;
  }
  const bool has_n_broadcast = HasCvNRowBroadcast(scheduled_result);
  if ((!ctx.config.is_inductor || has_n_broadcast) && cv_fusion_type == ascir::CubeTemplateType::kUBFuse &&
      !IsConv2DFusedScheduled(ctx.result)) {
    GE_ASSERT_SUCCESS(GenGeDynamicCvUbFuncs(ctx.result, graph_id, i, ctx.config, ctx.use_list_tensor, ctx.definitions,
                                            ctx.body, ctx.headers, ctx.fusion_mode_runtime));
    return af::SUCCESS;
  }
  std::vector<std::vector<std::string>> per_group_func_calls;
  bool enable_parallel_compile = true;
  GE_ASSERT_SUCCESS(CollectCvKernelGroupCalls(ctx, graph_id, i, per_group_func_calls, enable_parallel_compile));
  auto max_group_per_compile_unit = GetMaxGroupPerCompileUnit(enable_parallel_compile);
  if (per_group_func_calls.size() <= static_cast<size_t>(max_group_per_compile_unit)) {
    AppendFuncCall(ctx.body, per_group_func_calls.cbegin(), per_group_func_calls.cend());
  } else {
    const auto kernel_args = PackingFuncArgs("const AutofuseTilingData", ctx.result, ctx.use_list_tensor);
    const auto packing_func_names =
        Kernel::GenPackingFunctions(ctx.definitions, kernel_args, per_group_func_calls, max_group_per_compile_unit,
                                    ctx.function_id, ctx.support_parallel_compile);
    GenPackingFunctionCalls(ctx.body, kernel_args, packing_func_names);
  }
  if (cv_fusion_type == ascir::CubeTemplateType::kDefault) {
    ctx.body << "  }";
  }
  return af::SUCCESS;
}

namespace {
void AppendCvFixpipeReluBranch(std::stringstream &ss, const std::string &native_call, bool ge_fixpipe,
                               const ascir::FusedScheduledResult &fused, bool fusion_mode_runtime) {
  if (ge_fixpipe) {
    ss << "#ifdef GE_CV_DYNAMIC_FIXPIPE\n"
          "if constexpr (const int64_t key = cv_cube_tiling_key; "
       << GenCvFixpipeReluKeyExpr(fused) << ") {\n";
    ss << native_call << "} else {\n#endif\n";
  } else {
    ss << (fusion_mode_runtime ? "if (t.cv_tiling_data.fusion_mode == 2) {\n" : "if constexpr (FUSION_MODE == 2) {\n")
       << native_call << "} else ";
  }
}
}  // namespace

Status Kernel::GenCVKernelFuncWithMulGroup(const ascir::FusedScheduledResult &fused_schedule_result,
                                           const CodegenConfig &config, std::stringstream &ss, std::stringstream &ss1,
                                           bool use_list_tensor) {
  CvKernelContext ctx(fused_schedule_result, config, ss, ss1, use_list_tensor);
  GE_ASSERT_SUCCESS(AppendCvKernelTilingPrologue(ctx));
  const auto b_view = config.is_inductor ? FindBmmInputView(fused_schedule_result) : nullptr;
  if (b_view != nullptr) {
    GE_ASSERT_SUCCESS(
        AppendBmmInputViewPrologue(fused_schedule_result, b_view, use_list_tensor, ctx.fusion_mode_runtime, ss1));
  }
  if (config.is_inductor && ascgen_utils::IsJustCubeFixpip(fused_schedule_result)) {
    return GenInductorFixpipKernel(ctx, b_view != nullptr);
  }
  const bool ge_fixpipe = ctx.specialize_ge_matmul && !use_list_tensor;
  const bool allow_fixpipe = ge_fixpipe || config.is_inductor;
  const auto cube = allow_fixpipe ? FindFixpipeReluCube(fused_schedule_result, config.is_inductor) : FixpipeReluCube{};
  if (cube.impl != nullptr) {
    const auto &graph = *cube.impl;
    GE_ASSERT_TRUE(!use_list_tensor, "Fixpipe ReLU in graph %s does not support ListTensor", graph.GetName().c_str());
    Kernel kernel(graph.GetName());
    GE_ASSERT_SUCCESS(Kernel::ParseGraph(graph, fused_schedule_result, kernel));
    const auto output = GenValidName(fused_schedule_result.output_nodes.front()->GetName());
    // 模式下沉：动态 rtLaunch 形态下模式位为运行时局部量，cube 模板实参须经模式链取得 constexpr 遮蔽
    // （开关与模式量发射条件 fusion_mode_runtime 同口径；静态/GE 形态原样返回）。
    const auto native_call = MaybeWrapCvCallWithModeChain(
        kernel.GenCubeCommonTilingSingleFuncCall(graph, output, ge_fixpipe, ctx.launch_decouple_enabled, true),
        fused_schedule_result, ctx.fusion_mode_runtime, CvFusionContext::kNone, ctx.definitions);
    AppendCvFixpipeReluBranch(ss1, native_call, ge_fixpipe, fused_schedule_result, ctx.fusion_mode_runtime);
  }
  GE_ASSERT_SUCCESS(AppendCvKernelFusionBranch(ctx));
  for (size_t graph_id = 0; graph_id < fused_schedule_result.node_idx_to_scheduled_results.size(); ++graph_id) {
    const auto &scheduled_results = fused_schedule_result.node_idx_to_scheduled_results[graph_id];
    ctx.function_id = kFuncIdBegin;
    for (size_t i = 0; i < scheduled_results.size(); ++i) {
      GE_ASSERT_SUCCESS(GenCvKernelScheduledResult(ctx, graph_id, i));
    }
    if (!ascgen_utils::IsCubeCommonFusedScheduled(fused_schedule_result)) {
      if (ctx.specialize_ge_matmul) {
        ss1 << "}" << std::endl;
      }
      ss1 << "}" << std::endl;
    }
    if (ge_fixpipe && cube.impl != nullptr) {
      ss1 << "#ifdef GE_CV_DYNAMIC_FIXPIPE\n}\n#endif\n";
    }
    if (ctx.support_parallel_compile) {
      FakeTilingIds(ss, ctx.function_id);
    }
    return af::SUCCESS;
  }
  return af::SUCCESS;
}

int64_t Kernel::GetMaxGroupPerCompileUnit(bool enable_parallel_compile) {
  uint32_t max_group_per_compile_unit = std::numeric_limits<uint32_t>::max();
  if (enable_parallel_compile) {
    auto backend_spec = optimize::BackendSpec::GetInstance();
    if (backend_spec != nullptr) {
      max_group_per_compile_unit = backend_spec->max_group_num_per_compile_unit;
    }
  }
  return max_group_per_compile_unit;
}

af::Status Kernel::GenCubeCommonTiling(std::stringstream &ss, const bool is_batch, bool is_conv2d, bool is_dynamic,
                                       bool is_db, const std::string &callback_name, bool launch_decouple) const {
  if (is_conv2d) {
    // conv2d
    ss << "AscendC::TPipe pipe;" << std::endl;
    ss << "  conv2d_v2<";
    ss << "FmapTiling, WeightTiling, L1PingPong, L0PingPong, OutputOrder, IterOrder, GroupType, EnableSmallChannel, "
          "WeightUbTrans, FmapCopyMode, InnerBatch, DisContinuous, BatchOne, NoPad, SmallWeight, SmallKernel>(";
  } else {
    // rtLaunch：TILING_DATA_T 退出核函数模板参数，官方 fusion 模板类型实参统一为
    // CVAutofuseTilingData（口袋起点布局与原视图同构）。
    const char *tiling_type_arg = launch_decouple ? "CVAutofuseTilingData" : "TILING_DATA_T";
    if (is_dynamic) {
      ss << (is_batch ? "  batch_mat_mul_v3_fusion" : "  mat_mul_v3_fusion");
      ss << (is_db ? "_db" : "");
      // rtLaunch 开启：TILING_DATA_T 退出核函数模板参数，官方 fusion 模板类型实参
      // 统一为 CVAutofuseTilingData（tiling_type_arg）；legacy inductor 保持 TILING_DATA_T，
      // GE 不带类型实参（与 develop 侧 is_inductor 条件口径一致）。
      if (tpipe.is_inductor || launch_decouple) {
        ss << "<" << tiling_type_arg << ", ";
      } else {
        ss << "<";
      }
    } else {
      if (is_batch) {
        ss << "#ifdef INDUCTOR_TILING_DATA" << std::endl;
        ss << "  batch_mat_mul_v3<" << tiling_type_arg << ", " << std::endl;
        ss << "#else" << std::endl;
        ss << "  batch_mat_mul_v3<" << std::endl;
        ss << "#endif" << std::endl;
      } else {
        ss << "#ifdef INDUCTOR_TILING_DATA" << std::endl;
        ss << "  mat_mul_v3<" << tiling_type_arg << ", " << std::endl;
        ss << "#else" << std::endl;
        ss << "  mat_mul_v3<" << std::endl;
        ss << "#endif" << std::endl;
      }
    }
    ss << "API_LEVEL, A_TRANS, B_TRANS, BATCH_MODEL, MODEL, FULL_LOAD, L0C2OUT_MODEL";
    if (!callback_name.empty()) {
      ss << ", " << callback_name;
    }
    ss << ">(";
  }
  return af::SUCCESS;
}

namespace {
Status AppendConv2DInputArgs(std::stringstream &ss, const std::vector<Variable> &inputs,
                             const CubeTilingOptions &options) {
  ss << inputs[0].Str() << ", " << inputs[1].Str() << ", ";
  size_t next_input_idx = 2U;
  for (const bool is_present : {options.has_bias, options.has_offset_w, options.has_scale0}) {
    ss << (is_present ? inputs[next_input_idx++].Str() : "nullptr") << ", ";
  }
  return af::SUCCESS;
}

Status AppendMatMulInputArgs(std::stringstream &ss, const Kernel &kernel, const CubeTilingOptions &options) {
  // Native operand slots follow the Cube node edges, including repeated/aliased operands.
  // The graph boundary may also contain unused inputs or a different topological order.
  for (size_t i = 0U; i < options.input_tensor_ids.size(); ++i) {
    const auto iter = std::find(kernel.input_tensors.begin(), kernel.input_tensors.end(), options.input_tensor_ids[i]);
    GE_ASSERT_TRUE(iter != kernel.input_tensors.end(), "Cube operand is not a kernel input");
    const auto index = static_cast<size_t>(std::distance(kernel.input_tensors.begin(), iter));
    GE_ASSERT_TRUE(index < kernel.inputs.size());
    std::string operand = kernel.inputs[index].Str();
    const bool is_bias_slot = options.has_bias && i == 2U;
    const int64_t load_offset =
        is_bias_slot && i < options.input_load_offsets.size() ? options.input_load_offsets[i] : 0;
    if (load_offset > 0) {
      operand = "(GM_ADDR)(" + operand + " + " + std::to_string(load_offset) + ")";
    }
    if (options.has_b_view && i == 1U) {
      ss << "\n#ifdef CV_BMM_INPUT_VIEW\ncv_bmm_input,\n#else\n" << operand << ",\n#endif\n";
    } else {
      ss << operand << ", ";
    }
  }
  if (!options.has_bias) {
    ss << "nullptr, ";
  }
  if (!options.has_offset_w) {
    ss << "nullptr, ";
  }
  return af::SUCCESS;
}

Status AppendCubeInputArgs(std::stringstream &ss, const Kernel &kernel, const CubeTilingOptions &options) {
  return options.is_conv2d ? AppendConv2DInputArgs(ss, kernel.inputs, options)
                           : AppendMatMulInputArgs(ss, kernel, options);
}

void AppendCubeOutputArgs(std::stringstream &ss, const std::vector<GM_ADDR> &outputs,
                          const std::string &empty_output_arg) {
  for (const auto &output : outputs) {
    ss << output.Str() << ", ";
  }
  if (outputs.empty()) {
    ss << empty_output_arg << ", ";
  }
}

// Cube operand load 的 GM 字节偏移：常量 offset×dtype 字节数；非常量（符号）偏移仅告警并保持基址绑定
static int64_t GetCubeOperandLoadOffsetBytes(const af::AscNodePtr &load_asc) {
  if (load_asc == nullptr || load_asc->attr.ir_attr == nullptr) {
    return 0;
  }
  af::Expression load_offset = af::ops::Zero;
  if (load_asc->attr.ir_attr->GetAttrValue("offset", load_offset) != af::GRAPH_SUCCESS ||
      load_offset == af::ops::Zero) {
    return 0;
  }
  int64_t offset_elements = 0;
  if (load_offset.IsConstExpr() && load_offset.GetConstValue(offset_elements) && offset_elements > 0) {
    const auto dtype_bytes = af::GetSizeByDataType(load_asc->outputs[0].attr.dtype);
    return offset_elements * static_cast<int64_t>(dtype_bytes);
  }
  if (!load_offset.IsConstExpr()) {
    GELOGW("Cube operand load[%s] has non-const offset, GM operand keeps base address binding", load_asc->GetNamePtr());
  }
  return 0;
}

CubeTilingOptions GetCubeTilingOptions(const ascir::ImplGraph &impl_graph) {
  CubeTilingOptions options;
  options.is_conv2d = IsConv2DGraphType(impl_graph);
  if (options.is_conv2d) {
    options.has_bias = ascgen_utils::IsConv2DTypeWithBias(impl_graph);
    options.has_offset_w = ascgen_utils::IsConv2DTypeWithOffsetW(impl_graph);
    options.has_scale0 = ascgen_utils::IsConv2DTypeWithScale0(impl_graph);
  } else {
    for (const auto &node : impl_graph.GetAllNodes()) {
      if (!optimize::ScheduleUtils::IsCube(node)) {
        continue;
      }
      for (const auto &anchor : node->GetAllInDataAnchors()) {
        GE_ASSERT_NOTNULL(anchor->GetPeerOutAnchor());
        const auto load = anchor->GetPeerOutAnchor()->GetOwnerNode();
        GE_ASSERT_NOTNULL(load);
        const auto sources = load->GetInDataNodes();
        GE_ASSERT_TRUE(sources.size() == 1U, "Cube operand must have one GM source, but got [%zu]", sources.size());
        const auto source = std::dynamic_pointer_cast<af::AscNode>(*sources.begin());
        GE_ASSERT_NOTNULL(source);
        options.input_tensor_ids.push_back(source->outputs[0].attr.mem.tensor_id);
        options.input_load_offsets.push_back(
            GetCubeOperandLoadOffsetBytes(std::dynamic_pointer_cast<af::AscNode>(load)));
      }
      break;
    }
    options.is_batch = ascgen_utils::IsMatMulTypeWithBatch(impl_graph);
    options.has_bias = ascgen_utils::IsMatMulTypeWithBias(impl_graph);
    options.has_offset_w = ascgen_utils::IsMatMulTypeWithOffsetW(impl_graph);
    if (options.is_batch) {
      for (const auto &node : impl_graph.GetAllNodes()) {
        options.has_b_view = options.has_b_view || (GetBmmInputView(node) != nullptr);
      }
    }
  }
  return options;
}
Status AppendCvUbTilingCaseCall(const ascir::FusedScheduledResult &fused_schedule_result, const Kernel &cube,
                                Kernel &vector, const CubeTilingOptions &cube_options, bool non_db, bool is_inductor,
                                bool launch_decouple, const std::string &callback, uint64_t &case_id,
                                std::stringstream &definitions, std::stringstream &calls) {
  const bool ub_mode_runtime = is_inductor && launch_decouple;
  if (is_inductor) {
    calls << (ub_mode_runtime ? "if (t.cv_tiling_data.ub_mode == " : "if constexpr (UB_MODE == ") << (non_db ? 0 : 1)
          << ") {\n";
    calls << "#ifdef INDUCTOR_CONST_TILING_DATA\n";
    calls << "if (kConstTilingData.tiling_data.tiling_key == " << case_id << ") {\n";
    calls << "#else\nif (t.tiling_data.tiling_key == " << case_id << ") {\n#endif\n";
  } else {
    calls << "if (cv_tiling.tiling_data.tiling_key == " << case_id << ") {\n";
  }
  ++case_id;
  GE_ASSERT_SUCCESS(vector.InitCVFusionAddr(calls, non_db, true, is_inductor, false, callback, launch_decouple));
  auto options = cube_options;
  options.is_dynamic = true;
  options.is_cv_fuse = true;
  options.is_db = !non_db;
  options.launch_decouple = launch_decouple;
  // 模式下沉：cube 调用经模式链包裹（语境裁剪见 WrapCvCallWithModeChain）
  calls << MaybeWrapCvCallWithModeChain(cube.GenCubeTilingSingleFuncCall(options, callback), fused_schedule_result,
                                        launch_decouple, CvFusionContext::kUb, definitions);
  calls << "}\n";
  if (is_inductor) {
    calls << "}\n";
  }
  return af::SUCCESS;
}
}  // namespace

Status Kernel::GenGeDynamicCvUbFuncs(const ascir::FusedScheduledResult &fused_schedule_result, size_t graph_id,
                                     size_t result_id, const CodegenConfig &config, bool use_list_tensor,
                                     std::stringstream &ss, std::stringstream &calls,
                                     std::unordered_set<const std::string *> &kernel_file_ptr, bool launch_decouple) {
  const auto &groups = fused_schedule_result.node_idx_to_scheduled_results[graph_id][result_id].schedule_groups;
  const ascir::ImplGraph *cube_graph = nullptr;
  for (const auto &group : groups) {
    for (const auto &graph : group.impl_graphs) {
      if (ascgen_utils::IsCubeType(graph)) {
        cube_graph = &graph;
      }
    }
  }
  GE_ASSERT_NOTNULL(cube_graph);
  Kernel cube(cube_graph->GetName());
  cube.SetUseListTensor(use_list_tensor);
  cube.tpipe.cv_fusion_type = ascir::CubeTemplateType::kUBFuse;
  cube.tpipe.is_inductor = config.is_inductor;
  GE_ASSERT_SUCCESS(Kernel::ParseGraph(*cube_graph, fused_schedule_result, cube));
  GE_ASSERT_SUCCESS(cube.GenerateKernelByNode(*cube_graph, ss, kernel_file_ptr, true));
  const auto cube_options = GetCubeTilingOptions(*cube_graph);
  const bool static_inductor_shape = config.is_inductor && IsFrontendStaticSchedResult(fused_schedule_result);
  uint64_t case_id = 0U;
  for (size_t group_id = 0; group_id < groups.size(); ++group_id) {
    const auto &graphs = groups[group_id].impl_graphs;
    for (size_t impl_id = 0; impl_id < graphs.size(); ++impl_id) {
      const auto &graph = graphs[impl_id];
      if (ascgen_utils::IsCubeType(graph)) {
        continue;
      }
      // The allocator uses the same non_db marker when selecting queue buffer counts.
      const bool non_db = graph.GetName().find("non_db") != std::string::npos;
      const std::string callback = "AutoFusionVectorG" + std::to_string(graph_id) + "R" + std::to_string(result_id) +
                                   "G" + std::to_string(group_id) + "I" + std::to_string(impl_id);
      Kernel vector(graph.GetName());
      vector.SetUseListTensor(use_list_tensor);
      vector.SetUsingAttCalcQBTSizeConfig(config.using_att_calc_qbt_size);
      vector.tiler.SetTilingCaseId(impl_id);
      vector.tpipe.cv_fusion_type = ascir::CubeTemplateType::kUBFuse;
      vector.tpipe.is_inductor = config.is_inductor;
      GE_ASSERT_SUCCESS(Kernel::ParseGraph(graph, fused_schedule_result, vector));
      GE_ASSERT_SUCCESS(vector.GenerateKernelByNode(graph, ss, kernel_file_ptr, true));
      GE_ASSERT_SUCCESS(vector.GenerateVecFuncOfCVFusion(ss, non_db, false, true, config.is_inductor, callback,
                                                         static_inductor_shape, config.launch_decouple));
      GE_ASSERT_SUCCESS(AppendCvUbTilingCaseCall(fused_schedule_result, cube, vector, cube_options, non_db,
                                                 config.is_inductor, launch_decouple, callback, case_id, ss, calls));
    }
  }
  return af::SUCCESS;
}

std::string Kernel::GenCubeTilingSingleFuncCall(const CubeTilingOptions &options,
                                                const std::string &callback_name) const {
  auto effective_options = options;
  effective_options.has_b_view = effective_options.has_b_view && tpipe.is_inductor;
  std::stringstream ss;
  GE_CHK_STATUS(
      GenCubeCommonTiling(ss, effective_options.is_batch, effective_options.is_conv2d, effective_options.is_dynamic,
                          effective_options.is_db, callback_name, effective_options.launch_decouple),
      "GenCubeCommonTilingHead failed");
  if (this->use_list_tensor_) {
    ss << kInputTensorDescName << ", " << kOutputTensorDescName << ", ";
  } else {
    if (effective_options.is_conv2d) {
      GE_ASSERT_TRUE(this->inputs.size() >= 2U, "conv2d inputs num [%u] < 2", this->inputs.size());
    }
    GE_CHK_STATUS(AppendCubeInputArgs(ss, *this, effective_options), "Append cube input arguments failed");
    AppendCubeOutputArgs(ss, this->outputs, effective_options.is_cv_fuse ? "nullptr" : "output_0");
  }
  ss << this->workspace_arg.Str() << ", ";
  ss << "gm_tiling_data";
  if (effective_options.is_dynamic && !tpipe.is_inductor) {
    ss << " + __builtin_offsetof(CVAutofuseTilingData, matmul_tiling_data)";
  }
  if (effective_options.is_cv_fuse) {
    ss << (effective_options.is_dynamic && effective_options.is_db ? ", &CV_FUSION_ADDR_DB" : ", &CV_FUSION_ADDR");
  }
  ss << ");" << std::endl;
  return ss.str();
}

std::string Kernel::GenCubeCommonTilingSingleFuncCall(const ascir::ImplGraph &impl_graph,
                                                      const std::string &output_arg_override, bool is_dynamic,
                                                      bool launch_decouple, bool fixpipe_relu) const {
  auto options = GetCubeTilingOptions(impl_graph);
  options.has_b_view = options.has_b_view && tpipe.is_inductor;
  std::stringstream ss;
  GE_CHK_STATUS(GenCubeCommonTiling(ss, options.is_batch, options.is_conv2d, false, false, "", launch_decouple),
                "GenCubeCommonTilingHead failed");
  if (this->use_list_tensor_) {
    ss << kInputTensorDescName << ", " << kOutputTensorDescName << ", ";
  } else {
    if (options.is_conv2d) {
      auto min_inputs_num =
          2U + (options.has_bias ? 1U : 0U) + (options.has_offset_w ? 1U : 0U) + (options.has_scale0 ? 1U : 0U);
      GE_ASSERT_TRUE(this->inputs.size() >= min_inputs_num, "conv2d inputs num [%u] < min_inputs_num [%u]",
                     this->inputs.size(), min_inputs_num);
    } else {
      auto min_inputs_num = 1U + (options.has_bias ? 1U : 0U) + (options.has_offset_w ? 1U : 0U);
      GE_ASSERT_TRUE(this->inputs.size() >= min_inputs_num, "cube inputs num [%u] < min_inputs_num [%u]",
                     this->inputs.size(), min_inputs_num);
    }
    GE_CHK_STATUS(AppendCubeInputArgs(ss, *this, options), "Append cube input arguments failed");
    AppendCubeOutputArgs(ss, this->outputs,
                         output_arg_override.empty() ? this->workspace_arg.Str() : output_arg_override);
  }
  ss << this->workspace_arg.Str();
  // cube workspace的位置需要计算 workspace + vector的偏移
  ss << (fixpipe_relu ? ", gm_tiling_data" : " + vec_wss, gm_tiling_data");
  if (is_dynamic && !tpipe.is_inductor) {
    ss << " + __builtin_offsetof(CVAutofuseTilingData, matmul_tiling_data)";
  }
  ss << ");" << std::endl;
  return ss.str();
}

std::string Kernel::GenCubeTilingFuncCall(const ascir::ImplGraph &impl_graph, bool is_dynamic,
                                          bool launch_decouple) const {
  auto options = GetCubeTilingOptions(impl_graph);
  options.is_dynamic = is_dynamic;
  options.launch_decouple = launch_decouple;
  std::stringstream ss;
  if (tpipe.is_inductor && tpipe.cv_fusion_type == ascir::CubeTemplateType::kFixpip) {
    return GenCubeTilingSingleFuncCall(options);
  }
  if (is_dynamic) {
    options.is_cv_fuse = true;
    // rtLaunch 开启：UB_MODE 退出模板参数，核内改运行时 if 读 tiling 字段
    // （gm_tiling_data 即模板统一 tiling 引用，含 cv_tiling_data）。
    if (launch_decouple) {
      ss << "if (gm_tiling_data.cv_tiling_data.ub_mode == 0) {" << std::endl;
    } else {
      ss << (tpipe.is_inductor ? "if constexpr (UB_MODE == 0) {" : "if (cv_tiling_data.ub_mode == 0) {") << std::endl;
    }
    ss << GenCubeTilingSingleFuncCall(options);
    ss << "} else {" << std::endl;
    options.is_db = true;
    ss << GenCubeTilingSingleFuncCall(options);
    ss << "}" << std::endl;
  } else {
    ss << "#ifdef CV_UB_FUSION" << std::endl;
    options.is_cv_fuse = true;
    ss << GenCubeTilingSingleFuncCall(options);
    ss << "#else" << std::endl;
    options.is_cv_fuse = false;
    ss << GenCubeTilingSingleFuncCall(options);
    ss << "#endif" << std::endl;
  }
  return ss.str();
}

Status Kernel::GenKernelFuncByTilingKey(const ascir::FusedScheduledResult &fused_schedule_result, std::stringstream &ss,
                                        bool use_list_tensor, const CodegenConfig &config,
                                        const std::string &kernel_task_type) {
  std::stringstream ss1;
  bool finished = false;
  GE_ASSERT_SUCCESS(AppendKernelFuncPrologueByTilingKey(fused_schedule_result, ss, ss1, use_list_tensor, config,
                                                        kernel_task_type, finished));
  if (finished) {
    return af::SUCCESS;
  }
  if (use_list_tensor) {
    ss1 << "  ListTensorDesc " << kInputTensorDescName << "((__gm__ void *)inputs);" << std::endl;
    ss1 << "  ListTensorDesc " << kOutputTensorDescName << "((__gm__ void *)outputs);" << std::endl;
  }

  auto is_dynamic = !IsFrontendStaticSchedResult(fused_schedule_result);
  // cv 兜底模板当前没有区分c、v的tiling_key，默认都走tiling_data解析
  if (ascgen_utils::IsCubeFusedScheduled(fused_schedule_result) && (config.is_inductor || is_dynamic)) {
    GE_ASSERT_SUCCESS(GenCVKernelFuncWithMulGroup(fused_schedule_result, config, ss, ss1, use_list_tensor));
  } else if (ascgen_utils::CanUseTilingKey(fused_schedule_result) && !config.is_inductor &&
             !ascgen_utils::IsCubeCommonFusedScheduled(fused_schedule_result) &&
             ascgen_utils::IsTilingKeyCountWithinLimit(fused_schedule_result)) {
    GE_ASSERT_SUCCESS(GenKernelFuncWithRegTilingKey(fused_schedule_result, config, ss, ss1, use_list_tensor));
  } else {
    GE_ASSERT_SUCCESS(GenKernelFuncWithParseTilingData(fused_schedule_result, config, ss, ss1, use_list_tensor));
  }
  ss1 << std::endl << "}" << std::endl;
  ss << ss1.str();
  return af::SUCCESS;
}

void Kernel::SetUseListTensor(bool use_list_tensor) {
  use_list_tensor_ = use_list_tensor;
}

void Kernel::SetUsingAttCalcQBTSizeConfig(bool using_att_calc_qbt_size) {
  this->tpipe.SetUsingAttCalcQBTSizeConfig(using_att_calc_qbt_size);
}

void Kernel::SetEnableParallelCompile(bool enable_parallel_compile) {
  enable_parallel_compile_ = enable_parallel_compile;
}

bool Kernel::GetEnableParallelCompile() const {
  return enable_parallel_compile_;
}

Status Kernel::InitL2CacheHintInfo(const ascir::FusedScheduledResult &fused_scheduled_result,
                                   const ascir::ImplGraph &graph) {
  GE_CHK_BOOL_RET_SPECIAL_STATUS(!tpipe.is_inductor, af::SUCCESS, "not inductor");
  const auto &sizes = fused_scheduled_result.gm_tensor_sizes;
  if (sizes.input_sizes.empty() || sizes.output_sizes.empty()) {
    return af::SUCCESS;
  }
  GE_ASSERT_SUCCESS(optimize::L2CacheHintManager::GetL2Size(l2_size_), "Get l2_size failed");
  using CacheHints = optimize::L2CacheHintManager;
  const auto hint_mode = CacheHints::ResolveHintMode(sizes, graph, l2_size_);
  if (hint_mode == CacheHints::HintMode::kOmit) {
    return af::SUCCESS;
  }
  l2_hint_always_enabled_ = hint_mode == CacheHints::HintMode::kAlways;
  gm_tensor_sizes_ = &fused_scheduled_result.gm_tensor_sizes;
  skip_l2_cache_hint_input_indices_ = optimize::L2CacheHintManager::CollectSkipL2CacheHintIndices(graph);
  GELOGD("InitL2CacheHintInfo success");
  return af::SUCCESS;
}

void Kernel::AppendFuncCall(std::stringstream &ss, std::vector<std::vector<std::string>>::const_iterator begin,
                            std::vector<std::vector<std::string>>::const_iterator end) {
  for (auto it = begin; it != end; ++it) {
    for (const auto &call_statement : *it) {
      ss << call_statement;
    }
    ss << std::endl;
  }
}

void Kernel::AppendFuncCall(std::stringstream &ss, std::vector<std::vector<TilingFuncCall>> &per_group_func_calls,
                            std::vector<TilingFuncCall> &current, size_t depth, uint32_t &tiling_key, bool is_cube) {
  if (depth == per_group_func_calls.size()) {
    if (!is_cube) {
      ss << (tiling_key == 0U ? "  if " : " else if ") << "(TILING_KEY_IS(" << std::to_string(tiling_key) << ")) {"
         << std::endl;
    }
    for (const auto &tiling_func_call : current) {
      ss << "    " << tiling_func_call.func_call_ << std::endl;
      if (tiling_func_call.need_sync_all_) {
        ss << "    SyncAll();" << std::endl;
      }
    }
    if (!is_cube) {
      ss << "  }";
    }
    tiling_key++;
    return;
  }
  for (const auto &func_call : per_group_func_calls[depth]) {
    current.push_back(func_call);
    AppendFuncCall(ss, per_group_func_calls, current, depth + 1, tiling_key, is_cube);
    current.pop_back();
  }
}

std::vector<Variable> Kernel::PackingFuncArgs(const std::string &tiling_data_type,
                                              const ascir::FusedScheduledResult &fused_schedule_result,
                                              bool use_list_tensor) {
  std::vector<Variable> args;
  if (use_list_tensor) {
    args.emplace_back(Type("ListTensorDesc&"), kInputTensorDescName);
    args.emplace_back(Type("ListTensorDesc&"), kOutputTensorDescName);
  } else {
    for (auto &input : fused_schedule_result.input_nodes) {
      args.emplace_back(GM_ADDR(GenValidName(input->GetName())));
    }
    for (auto &output : fused_schedule_result.output_nodes) {
      args.emplace_back(GM_ADDR(GenValidName(output->GetName())));
    }
  }
  args.emplace_back(GM_ADDR("workspace"));
  args.emplace_back(Type(tiling_data_type + "&"), "t");
  return args;
}

std::vector<std::string> Kernel::GenPackingFunctions(std::stringstream &ss_define,
                                                     const std::vector<Variable> &kernel_args,
                                                     const std::vector<std::vector<std::string>> &per_group_func_calls,
                                                     int64_t max_group_per_compile_unit, uint32_t &function_id,
                                                     bool support_parallel_compile) {
  std::vector<std::string> func_names;
  auto remaining_groups = static_cast<int64_t>(per_group_func_calls.size());
  auto begin = per_group_func_calls.cbegin();
  while (remaining_groups > 0) {
    const auto num = std::min(remaining_groups, max_group_per_compile_unit);
    const auto end = begin + num;
    // 函数名需要以数字结尾, 但不能与tiling_key相同, 否则rts加载kernel会失败
    const auto &func_name = "packed_functions_8" + std::to_string(function_id);
    if (support_parallel_compile) {
      // codegen packing func definition
      ss_define << PackingFuncDeclare(func_name, kernel_args) << ";" << std::endl;
      ss_define << "#if TILING_KEY_VAR == " << function_id << std::endl;
    }
    ss_define << PackingFuncDeclare(func_name, kernel_args) << "{" << std::endl;
    AppendFuncCall(ss_define, begin, end);
    ss_define << "}" << std::endl;
    if (support_parallel_compile) {
      ss_define << "#endif" << std::endl;
    }
    remaining_groups -= num;
    begin += num;
    function_id += 1;
    func_names.emplace_back(func_name);
  }
  return func_names;
}

std::string Kernel::PackingFuncDeclare(const std::string &func_name, const std::vector<Variable> &kernel_args) {
  std::stringstream ss;
  ss << "extern \"C\" __aicore__ void ";
  ss << func_name << "(";
  std::vector<std::string> args;
  args.reserve(kernel_args.size());
  for (const auto &arg : kernel_args) {
    args.emplace_back(arg.AsArg());
  }
  ss << af::StringUtils::Join(args.cbegin(), args.cend(), ", ");
  ss << ")";
  return ss.str();
}

void Kernel::GenPackingFunctionCalls(stringstream &ss, const vector<Variable> &kernel_args,
                                     const vector<std::string> &func_names) {
  std::vector<std::string> args;
  args.reserve(kernel_args.size());
  for (const auto &arg : kernel_args) {
    args.emplace_back(arg.Str());
  }
  bool need_sync = false;
  const auto &func_args = af::StringUtils::Join(args.cbegin(), args.cend(), ", ");
  for (const auto &func_name : func_names) {
    if (need_sync) {
      ss << "    AscendC::PipeBarrier<PIPE_ALL>();" << std::endl;
    }
    std::string function_id = func_name.substr(func_name.rfind("_") + 1);
    ss << "    " << func_name << "(" << func_args << ");" << std::endl;
    need_sync = true;
  }
}

void Kernel::FakeTilingIds(stringstream &ss, uint32_t function_id_end) {
  if (function_id_end != kFuncIdBegin) {
    ss << "inline void fake_tiling_ids() {" << std::endl;
    ss << "  int32_t g_tilingKey = -1;" << std::endl;
    ss << "  if (TILING_KEY_IS(0)) {}" << std::endl;
    for (uint32_t function_id = kFuncIdBegin; function_id < function_id_end; ++function_id) {
      ss << "  if (TILING_KEY_IS(" << function_id << ")) {}" << std::endl;
    }
    ss << "}" << std::endl;
  }
}

Status Kernel::GenerateMacro(stringstream &ss) {
  std::stack<const Loop *> loop_stack;
  loop_stack.push(&(this->root_loop));
  while (!loop_stack.empty()) {
    const Loop *current_loop = loop_stack.top();
    loop_stack.pop();

    for (auto &body : current_loop->bodys) {
      if (body.type == LoopType::LOOP) {
        GE_ASSERT_NOTNULL(body.loop);
        loop_stack.push(body.loop);
      } else if (body.call->unit == af::ComputeUnit::kUnitCube) {
        string macro_result;
        body.call->GenerateMacro(macro_result);
        ss << macro_result << std::endl;
        break;
      }
    }
  }
  return af::SUCCESS;
}

Status Kernel::GenerateKernelByNode(const ascir::ImplGraph &graph, stringstream &ss,
                                    std::unordered_set<const std::string *> &kernel_file_ptr, bool is_dynamic) {
  this->tpipe.is_dynamic = is_dynamic;
  GE_CHK_STATUS_RET(GenerateMacro(ss), "Generate Macro failed");
  std::string npu_arch;
  GE_ASSERT_SUCCESS(ge::PlatformContext::GetInstance().GetCurrentPlatformString(npu_arch));
  const bool need_marco = (npu_arch == "3510" || npu_arch == "9201" || npu_arch == "9202");
  if (need_marco) {
    ss << "#if defined(__DAV_C310__) || "
          "(defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5102 || __NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201 || "
          "__NPU_ARCH__ == 9202))"
       << std::endl;
  }
  const bool need_int64_dup_scratch = NeedInt64DupScratchAlloc(this->tpipe);
  if (need_int64_dup_scratch) {
    // duplicate.h 会使用向量 Duplicate/Transpose 接口。先输出接口声明，
    // 再输出各个算子的 API 内容，避免某个节点提前插入 duplicate.h 后出现声明顺序问题。
    ss << "#include \"basic_api/kernel_operator_vec_duplicate_intf.h\"" << std::endl;
    ss << "#include \"basic_api/kernel_operator_vec_transpose_intf.h\"" << std::endl;
  }
  const std::string kMatMulTilingKeyDynamic = "mat_mul_tiling_key_dynamic.h";
  const std::string kBatchMatMulV3TilingKeyDynamic = "batch_mat_mul_v3_tiling_key_dynamic.h";
  for (const auto &node : graph.GetAllNodes()) {
    auto impl = ascgen_utils::GetAscIrCodegenImpl(node->GetType());
    GE_ASSERT_NOTNULL(impl, "GetAscIrCodegenImpl of node %s[%s] is null", node->GetTypePtr(), node->GetNamePtr());
    for (const auto &header_str : impl->LoadApiHeaderFiles(
             is_dynamic,
             !(this->tpipe.is_inductor && this->tpipe.cv_fusion_type == ascir::CubeTemplateType::kFixpip))) {
      const auto &file = AscendCApiRegistry::GetInstance().GetFileContent(header_str);
      if (file.empty() || kernel_file_ptr.find(&(file)) != kernel_file_ptr.end()) {
        continue;
      }
      kernel_file_ptr.insert(&(file));
      const bool is_matmul_tiling_key =
          header_str == kMatMulTilingKeyDynamic || header_str == kBatchMatMulV3TilingKeyDynamic ||
          header_str == "mat_mul_tiling_key.h" || header_str == "batch_mat_mul_v3_tiling_key.h";
      if (header_str == kBatchMatMulV3TilingKeyDynamic || header_str == "batch_mat_mul_v3_tiling_key.h") {
        ss << kCvBatchBroadcastTilingDef;
      }
      if (is_matmul_tiling_key) {
        ss << "#ifndef ASCENDC_TPL_KERNEL" << std::endl;
        ss << "#define ASCENDC_TPL_KERNEL" << std::endl;
        ss << "#define AF_UNDEF_ASCENDC_TPL_KERNEL" << std::endl;
        ss << "#endif" << std::endl;
      }
      ss << file;
      if (is_matmul_tiling_key) {
        ss << "#ifdef AF_UNDEF_ASCENDC_TPL_KERNEL" << std::endl;
        ss << "#undef ASCENDC_TPL_KERNEL" << std::endl;
        ss << "#undef AF_UNDEF_ASCENDC_TPL_KERNEL" << std::endl;
        ss << "#endif" << std::endl;
      }
    }
  }
  if (need_int64_dup_scratch) {
    const auto &file = AscendCApiRegistry::GetInstance().GetFileContent("duplicate.h");
    if (!file.empty() && kernel_file_ptr.find(&(file)) == kernel_file_ptr.end()) {
      kernel_file_ptr.insert(&(file));
      ss << file;
    }
  }
  if (need_marco) {
    ss << "#endif" << std::endl;
  }
  return af::SUCCESS;
}

Status Kernel::GlobalTensorDefine(std::string &result) const {
  std::stringstream ss;
  for (std::size_t i = 0; i < this->inputs.size(); i++) {
    const auto &tensor = this->tpipe.tensors.find(this->input_tensors[i]);
    GE_ASSERT_TRUE((tensor != this->tpipe.tensors.end()), "Codegen input tensor id[%ld] not found",
                   this->input_tensors[i]);
    if (tensor->second.is_constant) {
      continue;
    }
    ss << "    " << tensor->second.Define() << std::endl;
  }

  for (std::size_t i = 0; i < this->outputs.size(); i++) {
    const auto &tensor = this->tpipe.tensors.find(this->output_tensors[i]);
    GE_ASSERT_TRUE((tensor != this->tpipe.tensors.end()), "Codegen output tensor id[%ld] not found",
                   this->output_tensors[i]);
    ss << "    " << tensor->second.Define() << std::endl;
  }

  for (std::size_t i = 0; i < this->constant_tensors.size(); i++) {
    auto tensor = this->tpipe.tensors.find(this->constant_tensors[i]);
    GE_ASSERT_TRUE((tensor != this->tpipe.tensors.end()), "Codegen concat tensor id[%ld] not found",
                   this->constant_tensors[i]);
    GELOGD("const_value_expr: %s", tensor->second.const_value_expr.Str().get());

    string const_value = tensor->second.const_value.empty() ? tiler.Size(tensor->second.const_value_expr, true)
                                                            : tensor->second.const_value;
    ss << "    " << tensor->second.DefineScalarConst(const_value) << std::endl;
    GELOGD("Define ss value: %s", ss.str().c_str());
  }

  for (std::size_t i = 0; i < this->ub_scalar_tensors.size(); i++) {
    auto tensor = this->tpipe.tensors.find(this->ub_scalar_tensors[i]);
    GE_ASSERT_TRUE((tensor != this->tpipe.tensors.end()), "Codegen ub_scalar tensor id[%ld] not found",
                   this->ub_scalar_tensors[i]);

    std::string def_ub_scalar;
    GE_CHK_STATUS_RET(tensor->second.DefineUbScalar(def_ub_scalar), "Define ub_scalar failed");
    ss << "    " << def_ub_scalar;
    GELOGD("Define ub_scalar var: %s", def_ub_scalar.c_str());
  }
  ss << std::endl;
  result = ss.str();
  return af::SUCCESS;
}

Status Kernel::GlobalTensorAssign(std::string &result) const {
  std::stringstream ss;
  for (std::size_t i = 0; i < this->inputs.size(); i++) {
    const auto &tensor = this->tpipe.tensors.find(this->input_tensors[i]);
    GE_ASSERT_TRUE((tensor != this->tpipe.tensors.end()), "Codegen input tensor id[%ld] not found",
                   this->input_tensors[i]);
    if (tensor->second.is_constant) {
      continue;
    }
    std::string local_result;
    GE_CHK_STATUS_RET(tensor->second.SetGlobalBuffer(this->inputs[i], "", local_result),
                      "Codegen set global buffer failed");
    ss << local_result << std::endl;
  }

  for (std::size_t i = 0; i < this->outputs.size(); i++) {
    const auto &tensor = this->tpipe.tensors.find(this->output_tensors[i]);
    GE_ASSERT_TRUE((tensor != this->tpipe.tensors.end()), "Codegen output tensor id[%ld] not found",
                   this->output_tensors[i]);

    std::string local_result;
    GE_CHK_STATUS_RET(tensor->second.SetGlobalBuffer(this->outputs[i], "", local_result),
                      "Codegen set global buffer failed");
    ss << local_result << std::endl;
  }
  ss << std::endl;
  result = ss.str();
  return af::SUCCESS;
}

Status TPipe::GetCVFusionCubeOutputUBTensorIdAndQueId(const ascir::ImplGraph &graph) {
  for (auto node : graph.GetAllNodes()) {
    if (IsOps<Workspace>(node)) {
      for (auto &peer_input : node->outputs[0].anchor.GetPeerInDataAnchors()) {
        auto next_node = std::dynamic_pointer_cast<af::AscNode>(peer_input->GetOwnerNode());
        GE_ASSERT_NOTNULL(next_node, "Codegen CV Fusion get next node after workspace node failed");
        if (IsOps<Load>(next_node)) {
          this->cube_output_tensor_id = next_node->outputs[0].attr.mem.tensor_id;
          this->cube_output_que_id = next_node->outputs[0].attr.que.id;
          const auto shape = ascir::GetCvBroadcastShape(*next_node);
          if (!shape.empty()) {
            GE_ASSERT_EQ(shape.size(), 2UL);
            const auto *tensor = GetTensor(cube_output_tensor_id);
            GE_ASSERT_NOTNULL(tensor);
            GE_ASSERT_TRUE(!tensor->axis.empty());
            cv_output_broadcast = true;
            cv_batch_axes = ascir::GetCvBroadcastBatchAxes(*next_node);
            const auto source = ascir::GetCvBroadcastSourceShape(*next_node);
            cv_m_broadcast = ascir::IsCvMBroadcast(*next_node);
            cv_broadcast_n = source.size() == 2UL && source[1] != shape[1];
            cv_m_axis = ascir::GetCvBroadcastMAxis(*next_node);
            cv_m_size_expr = tiler.Size(shape[0]);
            cv_n_axis = ascir::GetCvBroadcastAxis(*next_node);
            GE_ASSERT_TRUE(cv_n_axis != af::kIdNone);
            cv_n_size_expr = tiler.Size(shape[1]);
            cv_n_tile_expr = cv_n_size_expr;
            for (const auto &axis : graph.GetAllAxis()) {
              if (axis->type == ascir::Axis::kAxisTypeTileInner && tiler.IsFrom(axis->id, cv_n_axis)) {
                cv_n_tile_expr = tiler.Size(axis->size);
              }
            }
            GE_ASSERT_TRUE(!cv_n_size_expr.empty() && !cv_n_tile_expr.empty());
          }
          return af::SUCCESS;
        }
      }
      GELOGE(af::FAILED, "Codegen CV Fusion Load node next to Workspace not found");
      return af::FAILED;
    }
  }
  GELOGE(af::FAILED, "Codegen CV Fusion get Workspace node failed");
  return af::FAILED;
}

static void AddCommaIfNeeded(bool &is_first, std::stringstream &tensor_size_max) {
  if (is_first) {
    is_first = false;
  } else {
    tensor_size_max << ", ";
  }
}

Status TPipe::ParseTBufReuse(TBuf buf, std::string &reuse_dtype_name, bool &is_buf_reuse,
                             std::vector<const Tensor *> &reuse_buf_tensors, std::stringstream &tensor_size_max) const {
  tensor_size_max << KernelUtils::Max() << "(";

  bool is_first = true;
  for (auto mid : buf.merge_scopes) {
    auto merge_scope = this->merge_scopes.find(mid);
    if (merge_scope == this->merge_scopes.end()) {
      GELOGE(af::FAILED, "Codegen merge scope not found:%ld", mid);
      return af::FAILED;
    }
    AddCommaIfNeeded(is_first, tensor_size_max);
    tensor_size_max << merge_scope->second.size;
  }

  for (auto tid : buf.not_merge_tensors) {
    auto tensor = this->tensors.find(tid);
    if (tensor == this->tensors.end()) {
      GELOGE(af::FAILED, "Codegen tensor not found:%ld", tid);
      return af::FAILED;
    }
    AddCommaIfNeeded(is_first, tensor_size_max);
    std::string dtype_name;
    GE_CHK_STATUS_RET(Tensor::DtypeName(tensor->second.dtype, dtype_name), "Codegen get data type:%d failed",
                      static_cast<int32_t>(tensor->second.dtype));
    if (is_buf_reuse) {
      if (reuse_dtype_name == "") {
        reuse_dtype_name = dtype_name;
      } else {
        if (reuse_dtype_name != dtype_name) {
          is_buf_reuse = false;
        }
      }
    }
    tensor_size_max << tensor->second.size << " * sizeof(" << dtype_name << ")";
    reuse_buf_tensors.push_back(&tensor->second);
  }

  for (auto tmp_buf_size : buf.tmp_buf_size_list) {
    AddCommaIfNeeded(is_first, tensor_size_max);
    if (this->cv_fusion_type == ascir::CubeTemplateType::kUBFuse) {
      tensor_size_max << this->tiler.ActualSize(tmp_buf_size);
    } else {
      tensor_size_max << this->tiler.Size(tmp_buf_size);
    }
  }

  if (reuse_buf_tensors.size() == 0) {
    is_buf_reuse = false;
  }
  tensor_size_max << ")";
  return af::SUCCESS;
}

Status TPipe::LocalTensorDefine(std::string &result) const {
  stringstream ss;
  for (auto &pair : this->tensors) {
    auto &t = pair.second;
    if (t.alloc_type != af::AllocType::kAllocTypeGlobal) {
      ss << "    " << t.AsArg() << ";" << std::endl;
    }
  }
  ss << std::endl;
  result = ss.str();
  return af::SUCCESS;
}

std::string TPipe::TensorSizeDefine() const {
  stringstream ss;

  for (auto &pair : this->tensors) {
    auto &t = pair.second;
    if ((t.alloc_type == af::AllocType::kAllocTypeQueue) || (t.alloc_type == af::AllocType::kAllocTypeBuffer)) {
      ss << "    " << t.size.Define() << std::endl;
      ss << "    " << t.actual_size.Define() << std::endl;
    }
  }
  return ss.str();
}

Status TPipe::TensorSizeAssign(std::string dtype_name, std::string &result) const {
  stringstream ss;
  (void)dtype_name;

  for (auto &pair : this->tensors) {
    auto &t = pair.second;
    if ((t.alloc_type == af::AllocType::kAllocTypeQueue) || (t.alloc_type == af::AllocType::kAllocTypeBuffer)) {
      if (t.is_ub_scalar || IsCvNarrowTensor(t)) {
        std::string tensor_dtype_name;
        GE_CHK_STATUS_RET(Tensor::DtypeName(t.dtype, tensor_dtype_name), "Codegen get data type:%d failed",
                          static_cast<int32_t>(t.dtype));
        ss << t.size.Str() << " = "
           << (!t.is_ub_scalar && (cv_n_batch || (cv_m_broadcast && !IsCvSingletonAxis(t, cv_m_axis))) ? "cv_m_size * "
                                                                                                       : "")
           << "KernelUtils::BlkAlign<" << tensor_dtype_name << ">(1);" << std::endl;
      } else if (cv_m_broadcast && IsCvSingletonAxis(t, cv_m_axis)) {
        std::string tensor_dtype_name;
        GE_ASSERT_SUCCESS(Tensor::DtypeName(t.dtype, tensor_dtype_name));
        ss << t.size.Str() << " = KernelUtils::BlkAlign<" << tensor_dtype_name << ">(cv_n_tile);" << std::endl;
      } else {
        // stage_size(元素个数)已归一: 主路径 = 求解器预算a0a1t(=行数*basen_align, 任意dtype的32B行对齐
        // 行宽均<=basen_align, 按此元素数分配即覆盖compute size且不超求解器预算);
        // 小a0a1t兜底时 = cube_ub元素数(容量, 更保守). CV与非CV统一使用stage_size.
        ss << t.size.Str() << " = stage_size;" << std::endl;
      }
    }
  }
  ss << std::endl;
  result = ss.str();
  return af::SUCCESS;
}

std::string TPipe::GenDuplicateBufDefine(
    const std::set<std::pair<std::string, std::string>> &pre_api_extract_dup) const {
  std::stringstream ss;
  int32_t i = 1;
  for (auto [const_val, const_dtype] : pre_api_extract_dup) {
    const std::string index_str = std::to_string(i);
    ss << "    TBuf<TPosition::VECCALC> builtin_tmp_buffer_" << index_str << ";" << std::endl;
    std::string local_tensor_name = "local_blk_tensor_of_" + const_dtype + "_" + const_val;
    ss << "    LocalTensor<" << const_dtype << "> " << local_tensor_name << ";" << std::endl;
    i++;
  }
  return ss.str();
}

std::string TPipe::GenDuplicateBufAssign(
    const std::set<std::pair<std::string, std::string>> &pre_api_extract_dup) const {
  std::stringstream ss;
  int32_t i = 1;
  for (auto [const_val, const_dtype] : pre_api_extract_dup) {
    const std::string index_str = std::to_string(i);
    if (using_global_tpipe_) {
      ss << "GetTPipePtr()->InitBuffer(builtin_tmp_buffer_" << index_str << ", ONE_BLK_SIZE);" << std::endl;
    } else {
      ss << "tpipe.InitBuffer(builtin_tmp_buffer_" << index_str << ", ONE_BLK_SIZE);" << std::endl;
    }
    ss << "LocalTensor<uint8_t> builtin_tmp_buf_" << index_str << " = builtin_tmp_buffer_" << index_str
       << ".Get<uint8_t>();" << std::endl;
    std::string local_tensor_name = "local_blk_tensor_of_" + const_dtype + "_" + const_val;
    ss << local_tensor_name << " = builtin_tmp_buf_" << index_str << ".template ReinterpretCast<" << const_dtype
       << ">();" << std::endl;
    if (const_dtype == "half" || const_dtype == "float" || const_dtype == "double") {
      const_val += ".0";
    }
    ss << "Duplicate(" << local_tensor_name << "[0], (" << const_dtype << ")" << const_val << ", ONE_BLK_SIZE / sizeof("
       << const_dtype << "));" << std::endl;
    i++;
  }
  return ss.str();
}

Status TPipe::BlkTensorDefine(std::string &result) const {
  // 遍历所有需要生成blk tensor 的 tensor id
  stringstream ss;
  // 同常量 tensor 只在首个 tensor 上声明 TBuf，其余复用（见 ScalarBlkTensorCanonicalMap）
  const auto canonical = this->ScalarBlkTensorCanonicalMap();
  for (auto &id : this->need_gen_blk_tensors) {
    auto tensor_ptr = this->GetTensor(id);
    GE_CHK_BOOL_RET_STATUS(tensor_ptr != nullptr, af::FAILED,
                           "BlkTensorAllocAndInit failed: tensor id[%ld] in need_gen_blk_tensors not found", id);
    std::string scalar_t_buf_name = tensor_ptr->name + "_tbuf";
    std::string scalar_local_blk_tensor_name = "local_blk_tensor_of_" + tensor_ptr->name;
    const auto canonical_id = canonical.find(id);
    if (canonical_id == canonical.cend() || canonical_id->second == id) {
      ss << "    TBuf<TPosition::VECCALC> " << scalar_t_buf_name << ";" << std::endl;
    }
    ss << "    LocalTensor<" << tensor_ptr->type << "> " << scalar_local_blk_tensor_name << ";" << std::endl;
    if (IsInt4ScalarBlkTensor(*tensor_ptr)) {
      ss << "    LocalTensor<half> " << ScalarBlkTensorHalfStagingName(scalar_local_blk_tensor_name) << ";"
         << std::endl;
    }
  }
  ss << std::endl;
  result = ss.str();
  return af::SUCCESS;
}

Status TPipe::BlkTensorAssign(std::string &result) const {
  // 遍历所有需要生成blk tensor 的 tensor id
  stringstream ss;
  // 同常量 tensor 只对首个 tensor 做 InitBuffer + Duplicate，其余直接别名（见 ScalarBlkTensorCanonicalMap）
  const auto canonical = this->ScalarBlkTensorCanonicalMap();
  for (auto &id : this->need_gen_blk_tensors) {
    auto tensor_ptr = this->GetTensor(id);
    GE_CHK_BOOL_RET_STATUS(tensor_ptr != nullptr, af::FAILED,
                           "BlkTensorAllocAndInit failed: tensor id[%ld] in need_gen_blk_tensors not found", id);
    std::string scalar_t_buf_name = tensor_ptr->name + "_tbuf";
    std::string scalar_local_blk_tensor_name = "local_blk_tensor_of_" + tensor_ptr->name;
    const auto canonical_id = canonical.find(id);
    if (canonical_id != canonical.cend() && canonical_id->second != id) {
      const auto first_ptr = this->GetTensor(canonical_id->second);
      GE_CHK_BOOL_RET_STATUS(first_ptr != nullptr, af::FAILED, "BlkTensorAssign dedup tensor failed");
      ss << scalar_local_blk_tensor_name << " = local_blk_tensor_of_" << first_ptr->name << ";" << std::endl;
      continue;
    }
    ss << (using_global_tpipe_ ? "GetTPipePtr()->InitBuffer(" : "tpipe.InitBuffer(") << scalar_t_buf_name << ", "
       << ScalarBlkTensorTBufBytes(*tensor_ptr) << ");" << std::endl;
    ss << scalar_local_blk_tensor_name << " = " << scalar_t_buf_name << ".Get<" << tensor_ptr->type << ">();"
       << std::endl;
    if (IsInt4ScalarBlkTensor(*tensor_ptr)) {
      EmitScalarBlkTensorHalfStaging(ss, scalar_t_buf_name, scalar_local_blk_tensor_name, false);
    }
    EmitScalarBlkTensorFill(ss, *tensor_ptr, scalar_local_blk_tensor_name, tensor_ptr->const_value);
  }
  ss << std::endl;
  result = ss.str();
  return af::SUCCESS;
}

static std::string GenGeStaticCvBroadcastGuard(const TPipe &tpipe, bool is_inductor, bool is_dynamic, bool is_conv2d) {
  if (is_inductor || is_dynamic || is_conv2d || !tpipe.cv_output_broadcast) {
    return "";
  }
  // Match the case index assigned by the host selector.
  return "#if defined(CV_UB_FUSION) && defined(CV_UB_CASE_ID) && CV_UB_CASE_ID == " +
         std::to_string(tpipe.tiler.GetTilingCaseId()) + "\n";
}

Status Kernel::GenerateVecFuncOfCVFusion(std::stringstream &result, bool vector_no_db_flag, bool is_conv2d,
                                         bool is_dynamic, bool is_inductor, const std::string &callback_name,
                                         bool static_inductor_shape, bool launch_decouple) {
  this->tpipe.is_inductor = is_inductor;
  const auto broadcast_guard = GenGeStaticCvBroadcastGuard(tpipe, is_inductor, is_dynamic, is_conv2d);
  std::string tiling_data_type = "AutofuseTilingData";
  // rtLaunch AIV 编译单元门控：本函数发射的 cmct/cube tiling 头与 CV 回调类
  // （向量 epilogue 上下文）仅被核内 fusion 的 UB 分支引用，AIV 单元（-D AF_AIV_UNIT）
  // 已裁该分支，整体跳过解析；主单元/legacy/GE 不定义该宏，输出逐字节不变。
  // 仅 rtLaunch 形态发射（launch_decouple），legacy 源零变化。
  // #else 分支保留前向声明，供 cube 模板默认参数（typename FusionOp = ...）解析。
  const std::string vector_class = callback_name.empty()
                                       ? (is_dynamic && !vector_no_db_flag ? "AutoFusionVectorDB" : "AutoFusionVector")
                                       : callback_name;
  if (launch_decouple) {
    result << "#ifndef AF_AIV_UNIT" << std::endl;
  }
  if (vector_no_db_flag) {
    if (is_conv2d) {
      result << R"(
// conv2d
#ifndef INDUCTOR_CV_FUSION
#include "autofuse_cube_tiling_data.h"
#endif
)" << std::endl;
    } else {
      result << R"(
#include "cmct/block/block_scheduler_policy.h"
#include "cmct/block/block_scheduler_utils.h"
#include "cmct/utils/status_utils.h"
#ifndef INDUCTOR_CV_FUSION
#include "autofuse_cube_tiling_data.h"
#endif
)" << std::endl;
    }
  }
  if (!is_dynamic) {
    result << (broadcast_guard.empty() ? (vector_no_db_flag ? "#ifdef CV_UB_NO_DB\n" : "#ifdef CV_UB_DB\n")
                                       : broadcast_guard);
  }
  result << "class " << vector_class << " {\n  public:\n";
  result << "    __aicore__ inline " << vector_class << "() {};\n";

  result << "    struct Arguments {" << std::endl;
  for (auto &input : this->inputs) {
    const bool is_gm_input = input.type.name == kGmAddrT.name;
    result << "     " << input.AsArg() << (is_gm_input ? "{nullptr};" : "{0};") << std::endl;
  }
  for (auto &output : this->outputs) {
    result << "     " << output.AsArg() << "{nullptr};" << std::endl;
  }
  if (is_dynamic) {
    if (is_inductor || !is_conv2d) {
      result << "     uint32_t stage_size_name{0};" << std::endl;
      result << "     uint32_t cube_ub_stage_size{0};" << std::endl;
      result << "     uint32_t cube_m_stage_size{0};" << std::endl;
    } else {
      result << "     GM_ADDR cv_tiling_data{nullptr};" << std::endl;
    }
  }
  if (tpipe.cv_output_broadcast) {
    result << "     int64_t cv_m_size{1};\n     int64_t cv_n_size{0};\n     int64_t cv_n_tile{0};\n";
  }
  result << "    };" << std::endl << std::endl;

  result << "    struct Params {" << std::endl;
  for (auto &input : this->inputs) {
    const bool is_gm_input = input.type.name == kGmAddrT.name;
    result << "     " << input.AsArg() << (is_gm_input ? "{nullptr};" : "{0};") << std::endl;
  }
  for (auto &output : this->outputs) {
    result << "     " << output.AsArg() << "{nullptr};" << std::endl;
  }
  if (is_dynamic) {
    if (is_inductor || !is_conv2d) {
      result << "     uint32_t stage_size_name{0};" << std::endl;
      result << "     uint32_t cube_ub_stage_size{0};" << std::endl;
      result << "     uint32_t cube_m_stage_size{0};" << std::endl;
    } else {
      result << "     GM_ADDR cv_tiling_data{nullptr};" << std::endl;
    }
  }
  if (tpipe.cv_output_broadcast) {
    result << "     int64_t cv_m_size{1};\n     int64_t cv_n_size{0};\n     int64_t cv_n_tile{0};\n";
  }
  result << "    };" << std::endl;
  for (auto &input : this->inputs) {
    const bool is_gm_input = input.type.name == kGmAddrT.name;
    result << "    " << input.AsArg() << (is_gm_input ? "{nullptr};" : "{0};") << std::endl;
  }
  for (auto &output : this->outputs) {
    result << "    " << output.AsArg() << "{nullptr};" << std::endl;
  }
  if (is_dynamic) {
    if (is_inductor || !is_conv2d) {
      result << "     uint32_t stage_size_name{0};" << std::endl;
      result << "     uint32_t cube_ub_stage_size{0};" << std::endl;
      result << "     uint32_t cube_m_stage_size{0};" << std::endl;
    } else {
      result << "     GM_ADDR cv_tiling_data{nullptr};" << std::endl;
    }
  }
  result << std::endl;
  auto ub_tensor = this->tpipe.GetTensor(this->tpipe.cube_output_tensor_id);
  GE_CHK_BOOL_RET_STATUS(ub_tensor != nullptr, af::FAILED,
                         "Codegen CV Fusion MatmulOutput UB tensor id[%ld] "
                         "not found",
                         this->tpipe.cube_output_tensor_id);
  std::string dtype_name;
  GE_CHK_STATUS_RET(Tensor::DtypeName(ub_tensor->dtype, dtype_name), "data type:%d failed",
                    static_cast<int32_t>(ub_tensor->dtype));
  const bool split_nm_columns =
      ((!is_dynamic && !is_inductor) || static_inductor_shape) && !is_conv2d && tpipe.cv_output_broadcast &&
      tpipe.cv_m_broadcast && tpipe.cv_broadcast_n &&
      (ub_tensor->dtype == af::DT_FLOAT16 || ub_tensor->dtype == af::DT_BF16 || ub_tensor->dtype == af::DT_FLOAT);
  tpipe.cv_split_nm_columns = split_nm_columns;
  if (!is_dynamic || split_nm_columns) {
    result << "    static constexpr bool kSplitNmColumns = " << (split_nm_columns ? "true" : "false") << ";\n";
  }
  std::string tmp;
  GE_CHK_STATUS_RET(this->tpipe.LocalTensorDefine(tmp), "Local tbuf define failed");
  result << tmp;
  if (!is_conv2d) {
    result << "    TPipe tpipe;" << std::endl << std::endl;
  } else {
    this->tpipe.SetUsingGlobalTpipe(true);
  }
  for (auto &[id, que] : this->tpipe.ques) {
    if (id == this->tpipe.cube_output_que_id) {
      continue;
    }
    result << "    " << que.Define() << std::endl;
    result << "    " << que.buf.AsArg() << ";" << std::endl;
  }
  result << std::endl;
  for (auto &pair : this->tpipe.bufs) {
    auto &buf = pair.second;
    result << "    " << buf.Define() << std::endl;
    result << "    " << buf.buf.AsArg() << ";" << std::endl;
    if (buf.tmp_buf_reuse) {
      result << "    " << this->tpipe.tmp_buf.AsArg() << "_" << to_string(buf.id) << ";" << std::endl;
    }
  }
  result << "    TBuf<TPosition::VECCALC> buf_cube;" << std::endl;

  if (!this->pre_api_extract_dup.empty()) {
    result << this->tpipe.GenDuplicateBufDefine(this->pre_api_extract_dup) << std::endl;
  }

  GE_CHK_STATUS_RET(this->tpipe.BlkTensorDefine(tmp), "Block tensor define failed");
  result << tmp;

  GE_CHK_STATUS_RET(this->GlobalTensorDefine(tmp), "Global tensor define in cv-ub-fuse case failed");
  result << tmp;

  result << this->tpipe.TensorSizeDefine() << std::endl;
  result << "    LocalTensor<" << dtype_name << "> cLocal_;" << std::endl;
  if (tpipe.cv_output_broadcast) {
    result << "    int64_t cv_m_size{1};\n     int64_t cv_n_size{0};\n    int64_t cv_n_tile{0};\n";
  }
  if (is_conv2d) {
    // conv2d
    result << "__aicore__ inline void Init(Params const& params, AscendC::LocalTensor<" << dtype_name
           << ">& cLocal, int64_t &stage_size1, int64_t &stage_size2) {";
    result << std::endl;
    result << "GET_TILING_DATA_WITH_STRUCT(Conv2DTilingData, tmpTilingData, tmpTilingGM);" << std::endl;
    result << "const int32_t ub_align_value = 32 / sizeof(" << dtype_name << ");" << std::endl;
    result << "const int32_t basen_align = (tmpTilingData.hoL0 + ub_align_value - 1) / "
              "ub_align_value * ub_align_value;"
           << std::endl;
    std::string npu_arch;
    int32_t vec_num = 2;
    GE_ASSERT_SUCCESS(ge::PlatformContext::GetInstance().GetCurrentPlatformString(npu_arch));
    if (npu_arch == "5102") {
      vec_num = 1;
    }
    result << "stage_size1 = KernelUtils::Max(tmpTilingData.nL0 / " << vec_num << ", 16) * basen_align;" << std::endl;
    if (is_dynamic && is_inductor) {
      result << "#ifdef INDUCTOR_CONST_TILING_DATA" << std::endl;
      result << "const uint32_t stage_size_name = GET_CV_STAGE_SIZE(kConstTilingData.tiling_data);" << std::endl;
      result << "#else" << std::endl;
      result << "const uint32_t stage_size_name = params.stage_size_name;" << std::endl;
      result << "#endif" << std::endl;
    } else {
      if (is_dynamic) {
        result << "GET_TILING_DATA_WITH_STRUCT(AutofuseTilingData, autofuse_tiling_size, params.cv_tiling_data);"
               << std::endl;
      } else {
        result << "AutofuseTilingData autofuse_tiling_size;" << std::endl;
      }
      result << "const uint32_t stage_size_name = GET_CV_STAGE_SIZE(autofuse_tiling_size);" << std::endl;
    }
    result << "const int32_t compute_size = stage_size_name > 144 ? stage_size_name : 144;" << std::endl;
    result << "int32_t stage_size = compute_size;" << std::endl;
    result << "stage_size2 = compute_size;" << std::endl;
  } else {
    result << "__aicore__ inline void Init(Params const& params, AscendC::LocalTensor<" << dtype_name
           << ">& cLocal, int64_t l1M, int64_t l1NAlign, int64_t ubOffset, int64_t &stage_size_type) {";
    result << std::endl;
    if (is_dynamic && is_inductor) {
      result << "#ifdef INDUCTOR_CONST_TILING_DATA" << std::endl;
      result << "const AutofuseTilingData& autofuse_tiling_size = kConstTilingData.tiling_data;" << std::endl;
      result << "const uint32_t stage_size_name = "
             << (tpipe.cv_output_broadcast ? "kConstTilingData.stage_size_name"
                                           : "GET_CV_STAGE_SIZE(autofuse_tiling_size)")
             << ";" << std::endl;
      result << "const int32_t basen_basem_align = kConstTilingData.cube_ub_stage_size * sizeof(" << dtype_name << ");"
             << std::endl;
      result << "stage_size_type = static_cast<int64_t>(kConstTilingData.cube_m_stage_size);" << std::endl;
      result << "#else" << std::endl;
      result << "const uint32_t stage_size_name = params.stage_size_name;" << std::endl;
      result << "const int32_t basen_basem_align = params.cube_ub_stage_size * sizeof(" << dtype_name << ");"
             << std::endl;
      result << "stage_size_type = static_cast<int64_t>(params.cube_m_stage_size);" << std::endl;
      result << "#endif" << std::endl;
    } else if (is_dynamic) {
      result << "const uint32_t stage_size_name = params.stage_size_name;" << std::endl;
      result << "const int32_t basen_basem_align = params.cube_ub_stage_size * sizeof(" << dtype_name << ");"
             << std::endl;
      result << "stage_size_type = static_cast<int64_t>(params.cube_m_stage_size);" << std::endl;
    } else {
      result << "#ifdef CV_NATIVE_ITERBATCH_FUSION\n"
                "GET_TILING_DATA_WITH_STRUCT(BatchMatMulV3IterBatchBasicTilingData, tmpTilingData, tmpTilingGM);\n"
                "#else\n"
                "GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tmpTilingData, tmpTilingGM);\n"
                "#endif\n";
      result << "const int32_t ub_align_value = 32;" << std::endl;
      result
          << "const int32_t basen_align = (tmpTilingData.baseN + ub_align_value - 1) / ub_align_value * ub_align_value;"
          << std::endl;
      result << "#ifdef AF_MATMUL_CV_SINGLE_AIV\n"
                "constexpr int64_t cv_task_ratio = 1;\n"
                "#else\n"
                "constexpr int64_t cv_task_ratio = 2;\n"
                "#endif\n";
      result << "#ifdef CV_NATIVE_ITERBATCH_FUSION\n"
                "const int32_t basen_basem_align = (tmpTilingData.baseM * tmpTilingData.iterBatchL0 + 1) * "
                "basen_align * sizeof("
             << dtype_name
             << ");\n"
                "#else\n"
                "const int32_t basen_basem_align = (tmpTilingData.baseM * basen_align * sizeof("
             << dtype_name << ")) / cv_task_ratio + basen_align * sizeof(" << dtype_name << ");\n#endif\n";
      // 非inductor: ascbc静态流程在device头烧录kConstTilingData(求解器完整结果);
      // 动态shape时params携带cv_tiling_data指针读GM tiling; TF等前端在线GE编译的
      // 静态图两者皆无, 回退到autofuse_tiling_data.h中烧录的求解器结果
      // (z0z1t预算), 行数按 预算/上确界行宽 就地推导, 与conv2d分支同一模式
      result << "#ifdef INDUCTOR_CONST_TILING_DATA" << std::endl;
      result << "stage_size_type = static_cast<int64_t>(kConstTilingData.cube_m_stage_size);" << std::endl;
      result << "const uint32_t stage_size_name = kConstTilingData.stage_size_name;" << std::endl;
      result << "#else" << std::endl;
      if (is_dynamic) {
        result << "stage_size_type = static_cast<int64_t>(params.cv_tiling_data->cube_m_stage_size);" << std::endl;
        result << "const uint32_t stage_size_name = params.cv_tiling_data->stage_size_name;" << std::endl;
      } else if (!broadcast_guard.empty()) {
        // The epilogue consumes Cube fragment rows independently of the Vector tile budget.
        result << "#ifdef CV_N_ROW_CAPACITY\n"
                  "stage_size_type = CV_N_ROW_CAPACITY;\n"
                  "#else\n";
        if (tpipe.cv_n_batch && !tpipe.cv_batch_axes.empty()) {
          // Keep the static GE callback batch equal to the host solver capacity.
          result << "stage_size_type = KernelUtils::Max(int64_t{1}, (static_cast<int64_t>(tmpTilingData.baseM) / "
                    "cv_task_ratio + "
                    "1) / 2);\n";
        } else {
          result << "stage_size_type = static_cast<int64_t>(tmpTilingData.baseM) / cv_task_ratio + 1;\n";
        }
        result << "#endif\n";
        // An untiled short N remains a logical width (e.g. 2). Each UB row
        // still has a 32-byte stride; reserve aligned storage for every dtype.
        result << "const uint32_t stage_size_name = " << (tpipe.cv_n_batch ? "stage_size_type" : "params.cv_m_size")
               << " * KernelUtils::BlkAlign<uint8_t>(params.cv_n_tile);\n";
      } else {
        result << "AutofuseTilingData autofuse_tiling_size;" << std::endl;
        result << "const uint32_t stage_size_name = " << (tpipe.cv_m_broadcast ? tpipe.cv_m_size_expr + " * " : "")
               << "GET_CV_STAGE_SIZE(autofuse_tiling_size);" << std::endl;
        result << "stage_size_type = static_cast<int64_t>(stage_size_name / basen_align);" << std::endl;
      }
      result << "#endif" << std::endl;
    }
    if (tpipe.cv_output_broadcast) {
      result << "int32_t stage_size = static_cast<int32_t>(stage_size_name);\n";
      result << (tpipe.cv_n_batch ? "cv_m_size = KernelUtils::Max(int64_t{1}, stage_size_type);\n"
                                  : "cv_m_size = params.cv_m_size;\n");
      result << "cv_n_size = params.cv_n_size;\n";
      result << "cv_n_tile = KernelUtils::Min(params.cv_n_tile, "
                "KernelUtils::Max(int64_t{1}, static_cast<int64_t>(stage_size) / cv_m_size));\n";
    } else {
      // stage_size is an element budget; preserve the existing small-stage fallback.
      result << "int32_t stage_size = stage_size_name > 144 ? stage_size_name : " << std::endl;
      result << "static_cast<int32_t>(basen_basem_align / sizeof(" << dtype_name << "));" << std::endl;
    }
  }
  GE_CHK_STATUS_RET(this->root_loop.ActualSizeDefine(this->tiler, this->tpipe, dtype_name, tmp),
                    "actual size define failed");
  result << tmp;
  if (is_conv2d) {
    result << ub_tensor->Str() << "_actual_size =  stage_size2;" << std::endl << std::endl;
  } else {
    result << ub_tensor->Str() << "_actual_size = stage_size;" << std::endl << std::endl;
  }
  GE_CHK_STATUS_RET(this->tpipe.TensorSizeAssign(dtype_name, tmp), "Tensor size assign failed");
  result << tmp;

  for (auto &input : this->inputs) {
    result << input << " = params." << input << ";" << std::endl;
  }
  for (auto &output : this->outputs) {
    result << output << " = params." << output << ";" << std::endl;
  }
  GE_CHK_STATUS_RET(this->GlobalTensorAssign(tmp), "Global tensor assign in cv-ub-fuse case failed");
  result << tmp;
  if (is_conv2d) {
    result << "GetTPipePtr()->InitBuffer(buf_cube, stage_size1 *  sizeof(" << dtype_name << "));" << std::endl;
  } else {
    // 行语义下 epilogue 读取 cLocal_ 上界 stageOffset+stageSize <= inputSize <= cube_ub,
    // buf_cube 只需 C fragment 容量 basen_basem_align, 不再按 stage_size 撑大
    result << "tpipe.InitBuffer(buf_cube, static_cast<uint32_t>(basen_basem_align));" << std::endl;
  }
  result << ub_tensor->name << " = buf_cube.Get<" << dtype_name << ">();" << std::endl;
  result << "cLocal = " << ub_tensor->name << ";" << std::endl << std::endl;
  result << "cLocal_ = " << ub_tensor->name << ";" << std::endl << std::endl;

  GE_CHK_STATUS_RET(this->tpipe.LocalTBufAllocLoopTwice(tmp, false), "Local tbuf define failed");
  result << tmp;

  result << this->tpipe.Int64DupScratchAlloc();
  if (!this->pre_api_extract_dup.empty()) {
    result << this->tpipe.GenDuplicateBufAssign(this->pre_api_extract_dup) << std::endl;
  }

  GE_CHK_STATUS_RET(this->tpipe.BlkTensorAssign(tmp), "Block tensor assign failed");
  result << tmp;

  GE_CHK_STATUS_RET(this->tpipe.LocalTQueAlloc(tmp), "Codegen alloc local tque failed");
  result << tmp;
  result << "}" << std::endl << std::endl;

  stringstream ss;
  GE_ASSERT_SUCCESS(this->GenerateSubGraphFuncDef(&(this->root_loop), ss));
  result << ss.str() << std::endl;
  if (is_conv2d) {
    result << "inline __aicore__ void auto_fusion_vector_stage1(int64_t offset, int64_t offsetH, int64_t offsetW, "
              "int64_t offsetCout, int64_t curAivN, int64_t curAlignN, int64_t shapeN, "
              "int64_t curAivM, int64_t shapeM, int64_t stageSize, int64_t stageOffset) {";
    result << "}" << std::endl;
    result << "inline __aicore__ void auto_fusion_vector_stage2(int64_t offset, int64_t offsetH, int64_t offsetW, "
              "int64_t offsetCout, int64_t curAivN, int64_t curAlignN, int64_t shapeN, "
              "int64_t curAivM, int64_t shapeM, int64_t stageSize, int64_t stageOffset) {";
  } else {
    result << "inline __aicore__ void auto_fusion_vector_stage1(int64_t offset, int64_t curAivM, int64_t curAivN, "
              "int64_t shapeN, int64_t shapeM, int64_t curAlignN, int64_t stageSize) {";
  }
  result << std::endl;
  result << "int64_t batch_num = offset / shapeN / shapeM;" << std::endl;
  if (is_conv2d) {
    result << "int64_t load_block_len = curAivN;" << std::endl;
    result << "int64_t load_src_stride = shapeN - curAivN;" << std::endl;
    result << "int64_t load_dst_stride = curAlignN - curAivN;" << std::endl;
  } else {
    result << "int64_t load_block_len = curAlignN;" << std::endl;
    result << "int64_t load_src_stride = shapeN - curAlignN;" << std::endl;
    result << "int64_t load_dst_stride = 0;" << std::endl;
    result << "if (shapeN < curAlignN) {" << std::endl;
    result << "load_block_len = curAivN;" << std::endl;
    result << "load_src_stride = 0;" << std::endl;
    result << "load_dst_stride = curAlignN - shapeN;" << std::endl;
    result << "}" << std::endl;
  }

  GE_CHK_STATUS_RET(this->root_loop.Generate(this->tiler, this->tpipe, tmp, ComputeStage::kCVFuseStage1),
                    "Codegen root loop Generate failed");
  result << tmp;
  result << "}" << std::endl;

  if (is_conv2d) {
    result << "inline __aicore__ void auto_fusion_vector_stage3(int64_t offset, int64_t offsetH, int64_t offsetW, "
              "int64_t offsetCout, int64_t curAivN, int64_t curAlignN, int64_t shapeN, "
              "int64_t curAivM, int64_t shapeM, int64_t stageSize, int64_t stageOffset) {";
  } else {
    result << "inline __aicore__ void auto_fusion_vector_stage2(int64_t offset, int64_t curAivM, int64_t curAivN, "
              "int64_t shapeN, int64_t shapeM, int64_t curAlignN, int64_t stageSize) {";
  }
  result << std::endl;
  result << "int64_t batch_num = offset / shapeN / shapeM;" << std::endl;
  result << "int64_t load_block_len = curAlignN;" << std::endl;
  result << "int64_t load_src_stride = shapeN - curAlignN;" << std::endl;
  result << "int64_t load_dst_stride = 0;" << std::endl;
  result << "if (shapeN < curAlignN) {" << std::endl;
  result << "load_block_len = curAivN;" << std::endl;
  result << "load_src_stride = 0;" << std::endl;
  result << "load_dst_stride = curAlignN - shapeN;" << std::endl;
  result << "}" << std::endl;
  GE_CHK_STATUS_RET(this->root_loop.Generate(this->tiler, this->tpipe, tmp, ComputeStage::kCVFuseStage2),
                    "Codegen root loop Generate failed");
  result << tmp;
  result << "}" << std::endl;

  if (is_conv2d) {
    result << "inline __aicore__ void operator()(int64_t offset, int64_t offsetH, int64_t offsetW, int64_t "
              "offsetCout, int64_t curAivN, int64_t curAlignN, int64_t shapeN, "
              "int64_t curAivM, int64_t shapeM, int64_t stageSize, int64_t stageOffset, uint8_t stage = 0) {"
           << std::endl
           << ub_tensor->name << " = cLocal_[stageOffset].template ReinterpretCast<" << dtype_name << ">();"
           << std::endl
           << "if (stage == 1) {" << std::endl
           << "  auto_fusion_vector_stage1(offset, offsetH, offsetW, offsetCout, curAivN, curAlignN, shapeN, curAivM, "
              "shapeM, stageSize, stageOffset);"
           << std::endl
           << "} else if (stage == 2) {" << std::endl
           << "  auto_fusion_vector_stage2(offset, offsetH, offsetW, offsetCout, curAivN, curAlignN, shapeN, curAivM, "
              "shapeM, stageSize, stageOffset);"
           << std::endl
           << "} else if (stage == 3) {" << std::endl
           << "  auto_fusion_vector_stage3(offset, offsetH, offsetW, offsetCout, curAivN, curAlignN, shapeN, curAivM, "
              "shapeM, stageSize, stageOffset);"
           << std::endl
           << "} else {" << std::endl
           << "  auto_fusion_vector_stage1(offset, offsetH, offsetW, offsetCout, curAivN, curAlignN, shapeN, curAivM, "
              "shapeM, stageSize, stageOffset);"
           << std::endl
           << "  auto_fusion_vector_stage2(offset, offsetH, offsetW, offsetCout, curAivN, curAlignN, shapeN, curAivM, "
              "shapeM, stageSize, stageOffset);"
           << std::endl
           << "  auto_fusion_vector_stage3(offset, offsetH, offsetW, offsetCout, curAivN, curAlignN, shapeN, curAivM, "
              "shapeM, stageSize, stageOffset);"
           << std::endl
           << "}" << std::endl
           << "}" << std::endl;
  } else if (tpipe.cv_m_broadcast) {
    result << "inline __aicore__ void operator()(int64_t offset, int64_t curAivM, int64_t curAivN, int64_t shapeN, "
              "int64_t shapeM, int64_t curAlignN, int64_t stageSize, int64_t stageOffset, uint8_t stage = 0";
    if (split_nm_columns) {
      result << ", bool replicateScalar = false";
    }
    result << ") {\n";
    result << "if (stage == 2 || curAivM <= 0 || curAivN <= 0 || cv_m_size <= 0 || cv_n_tile <= 0) { return; }\n";
    if (!tpipe.cv_batch_axes.empty()) {
      result << "if (offset < 0 || shapeN <= 0 || shapeM <= 0 || cv_n_size <= 0 || "
                "cv_m_size > INT64_MAX / cv_n_size) { return; }\n";
      result << "const int64_t source_batch = offset / shapeN / shapeM;\n";
      result << "const int64_t vector_batch_stride = cv_m_size * cv_n_size;\n";
      result << "if (source_batch > (INT64_MAX - (vector_batch_stride - 1)) / vector_batch_stride) { return; }\n";
    }
    if (split_nm_columns) {
      result << "const int64_t split_column = KernelUtils::Min(cv_n_size, ((cv_n_size + 63) / 64) * 32);\n"
                "const bool second = replicateScalar && AscendC::GetSubBlockIdx() == 1;\n"
                "const int64_t column_begin = second ? split_column : 0;\n"
                "const int64_t column_count = !replicateScalar ? cv_n_size : "
                "(second ? cv_n_size - split_column : split_column);\n";
    } else {
      result << "const int64_t column_begin = " << (tpipe.cv_broadcast_n ? "0" : "offset % shapeN") << ";\n";
      result << "const int64_t column_count = " << (tpipe.cv_broadcast_n ? "cv_n_size" : "curAivN") << ";\n";
    }
    result << "for (int64_t column = 0; column < column_count; column += cv_n_tile) {\n";
    result << "const int64_t width = KernelUtils::Min(cv_n_tile, column_count - column);\n";
    result << ub_tensor->name << " = cLocal_[stageOffset" << (tpipe.cv_broadcast_n ? "" : " + column")
           << "].template ReinterpretCast<" << dtype_name << ">();\n";
    if (!tpipe.cv_batch_axes.empty()) {
      result << "const int64_t vector_offset = source_batch * vector_batch_stride + column_begin + column;\n";
    } else {
      result << "const int64_t vector_offset = column_begin + column;\n";
    }
    result << "auto_fusion_vector_stage1(vector_offset, cv_m_size, width, cv_n_size, cv_m_size, curAlignN, cv_m_size * "
              "width);\n";
    result << "auto_fusion_vector_stage2(vector_offset, cv_m_size, width, cv_n_size, cv_m_size, curAlignN, cv_m_size * "
              "width);\n";
    result << "}\n}\n";
  } else if (tpipe.cv_output_broadcast) {
    result << "inline __aicore__ void operator()(int64_t offset, int64_t curAivM, int64_t curAivN, int64_t shapeN, "
              "int64_t shapeM, int64_t curAlignN, int64_t stageSize, int64_t stageOffset, uint8_t stage = 0) {\n";
    result << "if (stage == 2 || cv_n_size <= 0 || cv_n_tile <= 0) { return; }\n";
    result << "for (int64_t row = 0; row < curAivM; row += " << (tpipe.cv_n_batch ? "cv_m_size" : "1") << ") {\n";
    if (tpipe.cv_n_batch) {
      result << "const int64_t rows = KernelUtils::Min(cv_m_size, curAivM - row);\n";
    }
    result << ub_tensor->name << " = cLocal_[stageOffset + row * curAlignN].template ReinterpretCast<" << dtype_name
           << ">();\n";
    result << "for (int64_t column = 0; column < cv_n_size; column += cv_n_tile) {\n";
    result << "const int64_t width = KernelUtils::Min(cv_n_tile, cv_n_size - column);\n";
    result << "const int64_t vector_offset = (offset / shapeN + row) * cv_n_size + column;\n";
    const char *rows = tpipe.cv_n_batch ? "rows" : "1";
    const char *size = tpipe.cv_n_batch ? "rows * width" : "width";
    result << "auto_fusion_vector_stage1(vector_offset, " << rows << ", width, cv_n_size, shapeM, curAlignN, " << size
           << ");\n";
    result << "auto_fusion_vector_stage2(vector_offset, " << rows << ", width, cv_n_size, shapeM, curAlignN, " << size
           << ");\n";
    result << "}\n}\n}\n";
  } else {
    result << "inline __aicore__ void operator()(int64_t offset, int64_t curAivM, int64_t curAivN, int64_t shapeN, "
              "int64_t shapeM, int64_t curAlignN, int64_t stageSize, int64_t stageOffset, uint8_t stage = 0) {"
           << std::endl
           << ub_tensor->name << " = cLocal_[stageOffset].template ReinterpretCast<" << dtype_name << ">();"
           << std::endl
           << "if (stage == 1) {" << std::endl
           << "  auto_fusion_vector_stage1(offset, curAivM, curAivN, shapeN, shapeM, curAlignN, stageSize);"
           << std::endl
           << "} else if (stage == 2) {" << std::endl
           << "  auto_fusion_vector_stage2(offset, curAivM, curAivN, shapeN, shapeM, curAlignN, stageSize);"
           << std::endl
           << "} else {" << std::endl
           << "  auto_fusion_vector_stage1(offset, curAivM, curAivN, shapeN, shapeM, curAlignN, stageSize);"
           << std::endl
           << "  auto_fusion_vector_stage2(offset, curAivM, curAivN, shapeN, shapeM, curAlignN, stageSize);"
           << std::endl
           << "}" << std::endl
           << "}" << std::endl;
  }
  result << "};" << std::endl;
  if (!is_dynamic) {
    result << "#endif" << std::endl;  // Static CV callback selection
  }
  if (launch_decouple) {
    result << "#else" << std::endl;
    result << "class " << vector_class << ";" << std::endl;
    result << "#endif" << std::endl;  // AF_AIV_UNIT
  }
  return af::SUCCESS;
}

Status Kernel::InitCVFusionAddr(std::stringstream &result, bool vector_no_db_flag, bool is_dynamic, bool is_inductor,
                                bool is_conv2d, const std::string &callback_name, bool launch_decouple) {
  const bool ub_mode_runtime = is_inductor && launch_decouple;
  const auto broadcast_guard = GenGeStaticCvBroadcastGuard(tpipe, is_inductor, is_dynamic, is_conv2d);
  result << broadcast_guard;
  const auto emit_n_shape = [&](const std::string &address) {
    if (!tpipe.cv_output_broadcast) {
      return;
    }
    const auto qualify = [](std::string expression, const std::string &prefix) {
      size_t pos = 0UL;
      while ((pos = expression.find("t->", pos)) != std::string::npos) {
        expression.replace(pos, 3UL, prefix);
        pos += prefix.size();
      }
      return expression;
    };
    const auto emit = [&](const std::string &prefix) {
      result << address << ".cv_m_size = " << (tpipe.cv_m_broadcast ? qualify(tpipe.cv_m_size_expr, prefix) : "1")
             << ";\n";
      result << address << ".cv_n_size = " << qualify(tpipe.cv_n_size_expr, prefix) << ";\n";
      result << address << ".cv_n_tile = " << qualify(tpipe.cv_n_tile_expr, prefix) << ";\n";
    };
    if (is_inductor) {
      result << "#ifdef INDUCTOR_CONST_TILING_DATA\n";
      emit("kConstTilingData.tiling_data.");
      result << "#else\n";
      emit("t.tiling_data.");
      result << "#endif\n";
    } else if (is_dynamic) {
      emit("cv_tiling.tiling_data.");
    } else {
      result << "{ AutofuseTilingData cv_shape_tiling;\n";
      emit("cv_shape_tiling.");
      result << "}\n";
    }
  };
  if (vector_no_db_flag || !broadcast_guard.empty()) {
    result << "  " << (callback_name.empty() ? "AutoFusionVector" : callback_name) << "::Params CV_FUSION_ADDR;\n";
    if (is_dynamic && is_inductor) {
      // mode 运行时化（>=2）：UB_MODE 退出模板参数，改运行时 if 读 tiling 字段。
      result << "  " << (ub_mode_runtime ? "if (t.cv_tiling_data.ub_mode == 0) {" : "if constexpr (UB_MODE == 0) {")
             << std::endl;
    }
    for (auto input : this->inputs) {
      result << "  " << (is_dynamic && is_inductor ? "  " : "") << "CV_FUSION_ADDR." << input.Str() << " = "
             << input.Str() << ";" << std::endl;
    }
    size_t output_idx = 0;
    for (auto output : this->outputs) {
      result << "  " << (is_dynamic && is_inductor ? "  " : "") << "CV_FUSION_ADDR." << output.Str() << " = "
             << output.Str() << ";" << std::endl;
      result << "  " << (is_dynamic && is_inductor ? "  " : "") << "GM_ADDR output_" << output_idx++ << " = "
             << output.Str() << ";" << std::endl;
    }
    if (is_dynamic) {
      if (is_inductor) {
        result << "#ifdef INDUCTOR_CONST_TILING_DATA" << std::endl;
        result << "    CV_FUSION_ADDR.stage_size_name = kConstTilingData.stage_size_name;" << std::endl;
        result << "    CV_FUSION_ADDR.cube_ub_stage_size = kConstTilingData.cube_ub_stage_size;" << std::endl;
        result << "    CV_FUSION_ADDR.cube_m_stage_size = kConstTilingData.cube_m_stage_size;" << std::endl;
        result << "#else" << std::endl;
        result << "    CV_FUSION_ADDR.stage_size_name = t.stage_size_name;" << std::endl;
        result << "    CV_FUSION_ADDR.cube_ub_stage_size = t.cube_ub_stage_size;" << std::endl;
        result << "    CV_FUSION_ADDR.cube_m_stage_size = t.cube_m_stage_size;" << std::endl;
        result << "#endif" << std::endl;
        result << "  }" << std::endl;
      } else {
        if (is_conv2d) {
          result << "  CV_FUSION_ADDR.cv_tiling_data = gm_tiling_data;" << std::endl;
        } else {
          result << "  CV_FUSION_ADDR.stage_size_name = cv_tiling.stage_size_name;" << std::endl;
          result << "  CV_FUSION_ADDR.cube_ub_stage_size = cv_tiling.cube_ub_stage_size;" << std::endl;
          result << "  CV_FUSION_ADDR.cube_m_stage_size = cv_tiling.cube_m_stage_size;" << std::endl;
        }
      }
    }
  } else {
    if (is_dynamic) {
      result << "  " << (callback_name.empty() ? "AutoFusionVectorDB" : callback_name)
             << "::Params CV_FUSION_ADDR_DB;\n";
      if (is_inductor) {
        result << "  " << (ub_mode_runtime ? "if (t.cv_tiling_data.ub_mode != 0) {" : "if constexpr (UB_MODE != 0) {")
               << std::endl;
      }
      for (auto input : this->inputs) {
        result << "  " << (is_inductor ? "  " : "") << "CV_FUSION_ADDR_DB." << input.Str() << " = " << input.Str()
               << ";" << std::endl;
      }
      for (auto output : this->outputs) {
        result << "  " << (is_inductor ? "  " : "") << "CV_FUSION_ADDR_DB." << output.Str() << " = " << output.Str()
               << ";" << std::endl;
      }
      if (is_inductor) {
        result << "#ifdef INDUCTOR_CONST_TILING_DATA" << std::endl;
        result << "    CV_FUSION_ADDR_DB.stage_size_name = kConstTilingData.stage_size_name;" << std::endl;
        result << "    CV_FUSION_ADDR_DB.cube_ub_stage_size = kConstTilingData.cube_ub_stage_size;" << std::endl;
        result << "    CV_FUSION_ADDR_DB.cube_m_stage_size = kConstTilingData.cube_m_stage_size;" << std::endl;
        result << "#else" << std::endl;
        result << "    CV_FUSION_ADDR_DB.stage_size_name = t.stage_size_name;" << std::endl;
        result << "    CV_FUSION_ADDR_DB.cube_ub_stage_size = t.cube_ub_stage_size;" << std::endl;
        result << "    CV_FUSION_ADDR_DB.cube_m_stage_size = t.cube_m_stage_size;" << std::endl;
        result << "#endif" << std::endl;
        result << "  }" << std::endl;
      } else {
        if (is_conv2d) {
          result << "  CV_FUSION_ADDR_DB.cv_tiling_data = gm_tiling_data;" << std::endl;
        } else {
          result << "  CV_FUSION_ADDR_DB.stage_size_name = cv_tiling.stage_size_name;" << std::endl;
          result << "  CV_FUSION_ADDR_DB.cube_ub_stage_size = cv_tiling.cube_ub_stage_size;" << std::endl;
          result << "  CV_FUSION_ADDR_DB.cube_m_stage_size = cv_tiling.cube_m_stage_size;" << std::endl;
        }
      }
    }
  }
  emit_n_shape(vector_no_db_flag || !is_dynamic ? "CV_FUSION_ADDR" : "CV_FUSION_ADDR_DB");
  if (!broadcast_guard.empty()) {
    result << "#endif\n";
  }
  return af::SUCCESS;
}

static std::string GetScheduledResultInputOutput(const ascir::FusedScheduledResult &fused_schedule_result,
                                                 bool is_kernel_func_call) {
  std::stringstream ss;
  for (size_t i = 0U; i < fused_schedule_result.input_nodes.size(); i++) {
    auto &input = fused_schedule_result.input_nodes[i];
    if (IsOps<Data>(input)) {
      ss << (is_kernel_func_call ? "(uint8_t*)" : "void* ") << "input" << i << ", ";
    } else if (IsOps<ScalarData>(input)) {
      std::string dtype_name;
      GE_ASSERT_SUCCESS(Tensor::DtypeName(input->outputs[0].attr.dtype, dtype_name), "data type:%d failed",
                        static_cast<int32_t>(input->outputs[0].attr.dtype));
      ss << (is_kernel_func_call ? "" : (dtype_name + " ")) << "input" << i << ", ";
    }
  }
  int32_t index = 0;
  for (const auto &node : fused_schedule_result.output_nodes) {
    if (IsOps<Output>(node)) {
      ss << (is_kernel_func_call ? "(uint8_t*)" : "void* ") << "output" << index++ << ", ";
    }
  }
  return ss.str();
}

static std::string GetDynamicUbSize(const ascir::FusedScheduledResult &fused_schedule_result) {
  // 与 tiling so 导出的 GetDynamicUbSize 共用 CalcDynamicUbSize 单份实现；
  // -1（无 SIMT 保留区）映射回 <<<blockDim, nullptr>>> 语义。
  const int64_t dynamic_ub_size = ascgen_utils::CalcDynamicUbSize(fused_schedule_result);
  return dynamic_ub_size < 0 ? "nullptr" : std::to_string(dynamic_ub_size);
}

namespace {
struct InductorCvLaunchArgs {
  bool is_static;
  bool is_conv;
  const std::string &graph_name;
  const std::string &kernel_args;
  const std::string &ub_kernel_args;
  const char *ub_tiling_type;
  const char *ub_tiling_field;
  bool relu_fixpipe;
  const std::string &dynamic_ub_size;
};

void AppendInductorMatMulConstLaunchMacros(std::stringstream &ss, const InductorCvLaunchArgs &args) {
  ss << "#ifdef INDUCTOR_CONST_TILING_DATA" << std::endl;
  ss << "  #define _LAUNCH_MATMUL_UB(MATMUL_TILING, API, AT, BT, MD, FL, LO, UB) \\" << std::endl;
  ss << "    do { \\" << std::endl;
  if (!args.is_conv) {
    ss << "      if constexpr (!is_cv_dispatch_supported(CV_DISPATCH_KEY(API, AT, BT, 0, MD, FL, LO), 0, 0)) { "
          "return -1; } else { \\\n";
  }
  ss << "      " << args.graph_name << "<CVAutofuseTilingData, API, AT, BT, 0, MD, FL, LO, 0, UB, 0><<<blockDim, "
     << args.dynamic_ub_size << ", stream>>>(" << args.ub_kernel_args << "; \\" << std::endl;
  if (!args.is_conv) {
    ss << "      } \\\n";
  }
  ss << "    } while(0)" << std::endl;
  ss << "  #define _LAUNCH_MATMUL_SAFETY(MATMUL_TILING, API, AT, BT, MD, FL, LO, MODE, MIX) \\" << std::endl;
  ss << "    do { \\" << std::endl;
  if (!args.is_conv) {
    ss << "      if constexpr (!is_cv_dispatch_supported(CV_DISPATCH_KEY(API, AT, BT, 0, MD, FL, LO), MODE, MIX)) { "
          "return -1; } else { \\\n";
  }
  ss << "      " << args.graph_name << "<CVAutofuseTilingData, API, AT, BT, 0, MD, FL, LO, MODE, 0, MIX><<<blockDim, "
     << args.dynamic_ub_size << ", stream>>>(" << args.kernel_args << "; \\" << std::endl;
  if (!args.is_conv) {
    ss << "      } \\\n";
  }
  ss << "    } while(0)" << std::endl;
  ss << "#else" << std::endl;
}

void AppendInductorMatMulRuntimeLaunchMacros(std::stringstream &ss, const InductorCvLaunchArgs &args) {
  ss << "  #define _LAUNCH_MATMUL_UB(MATMUL_TILING, API, AT, BT, MD, FL, LO, UB) \\" << std::endl;
  ss << "    do { \\" << std::endl;
  if (!args.is_conv) {
    ss << "      if constexpr (!is_cv_dispatch_supported(CV_DISPATCH_KEY(API, AT, BT, 0, MD, FL, LO), 0, "
       << (args.relu_fixpipe && !args.is_static ? "UB" : "0") << ")) { return -1; } else { \\\n";
  }
  ss << "      using CvUbTilingT = " << args.ub_tiling_type << "<MATMUL_TILING>; \\" << std::endl;
  ss << "      const auto &ub_tiling = *reinterpret_cast<const CvUbTilingT *>(&tiling_data->" << args.ub_tiling_field
     << "); \\" << std::endl;
  ss << "      " << args.graph_name << "<CvUbTilingT, API, AT, BT, 0, MD, FL, LO, 0, UB, 0><<<blockDim, "
     << args.dynamic_ub_size << ", stream>>>(" << args.ub_kernel_args << "; \\" << std::endl;
  if (!args.is_conv) {
    ss << "      } \\\n";
  }
  ss << "    } while(0)" << std::endl;
  ss << "  #define _LAUNCH_MATMUL_SAFETY(MATMUL_TILING, API, AT, BT, MD, FL, LO, MODE, MIX) \\" << std::endl;
  ss << "    do { \\" << std::endl;
  if (!args.is_conv) {
    ss << "      if constexpr (!is_cv_dispatch_supported(CV_DISPATCH_KEY(API, AT, BT, 0, MD, FL, LO), MODE, MIX)) { "
          "return -1; } else { \\\n";
  }
  ss << "      using CvFullTilingT = CVAutofuseTilingDataT<MATMUL_TILING>; \\" << std::endl;
  ss << "      const auto &full_tiling = *reinterpret_cast<const CvFullTilingT *>(&tiling_data->extern_tiling_data); "
        "\\"
     << std::endl;
  ss << "      " << args.graph_name << "<CvFullTilingT, API, AT, BT, 0, MD, FL, LO, MODE, 0, MIX><<<blockDim, "
     << args.dynamic_ub_size << ", stream>>>(" << args.kernel_args << "; \\" << std::endl;
  if (!args.is_conv) {
    ss << "      } \\\n";
  }
  ss << "    } while(0)" << std::endl;
}

void AppendInductorBatchMatMulConstLaunchMacros(std::stringstream &ss, const InductorCvLaunchArgs &args) {
  ss << "#ifdef INDUCTOR_CONST_TILING_DATA" << std::endl;
  ss << "  #define _LAUNCH_BATCH_MATMUL_UB(MATMUL_TILING, API, AT, BT, ITER, BMODEL, FL, LO, UB) \\" << std::endl;
  ss << "    do { \\" << std::endl;
  if (!args.is_conv) {
    ss << "      if constexpr (!is_cv_dispatch_supported(CV_DISPATCH_KEY(API, AT, BT, ITER, BMODEL, FL, LO), 0, "
          "0)) { return -1; } else { \\\n";
  }
  ss << "      " << args.graph_name
     << "<CVAutofuseTilingData, API, AT, BT, ITER, BMODEL, FL, LO, 0, UB, 0><<<blockDim, " << args.dynamic_ub_size
     << ", stream>>>(" << args.ub_kernel_args << "; \\" << std::endl;
  if (!args.is_conv) {
    ss << "      } \\\n";
  }
  ss << "    } while(0)" << std::endl;
  ss << "  #define _LAUNCH_BATCH_MATMUL_SAFETY(MATMUL_TILING, API, AT, BT, ITER, BMODEL, FL, LO, MODE, MIX) \\"
     << std::endl;
  ss << "    do { \\" << std::endl;
  if (!args.is_conv) {
    ss << "      if constexpr (!is_cv_dispatch_supported(CV_DISPATCH_KEY(API, AT, BT, ITER, BMODEL, FL, LO), MODE, "
          "MIX)) { "
          "return -1; } else { \\\n";
  }
  ss << "      " << args.graph_name
     << "<CVAutofuseTilingData, API, AT, BT, ITER, BMODEL, FL, LO, MODE, 0, MIX><<<blockDim, " << args.dynamic_ub_size
     << ", stream>>>(" << args.kernel_args << "; \\" << std::endl;
  if (!args.is_conv) {
    ss << "      } \\\n";
  }
  ss << "    } while(0)" << std::endl;
  ss << "#else" << std::endl;
}

void AppendInductorBatchMatMulRuntimeLaunchMacros(std::stringstream &ss, const InductorCvLaunchArgs &args) {
  ss << "  #define _LAUNCH_BATCH_MATMUL_UB(MATMUL_TILING, API, AT, BT, ITER, BMODEL, FL, LO, UB) \\" << std::endl;
  ss << "    do { \\" << std::endl;
  if (!args.is_conv) {
    ss << "      if constexpr (!is_cv_dispatch_supported(CV_DISPATCH_KEY(API, AT, BT, ITER, BMODEL, FL, LO), 0, "
       << (args.relu_fixpipe && !args.is_static ? "UB" : "0") << ")) { return -1; } else { \\\n";
  }
  ss << "      using CvUbTilingT = " << args.ub_tiling_type << "<MATMUL_TILING>; \\" << std::endl;
  ss << "      const auto &ub_tiling = *reinterpret_cast<const CvUbTilingT *>(&tiling_data->" << args.ub_tiling_field
     << "); \\" << std::endl;
  ss << "      " << args.graph_name << "<CvUbTilingT, API, AT, BT, ITER, BMODEL, FL, LO, 0, UB, 0><<<blockDim, "
     << args.dynamic_ub_size << ", stream>>>(" << args.ub_kernel_args << "; \\" << std::endl;
  if (!args.is_conv) {
    ss << "      } \\\n";
  }
  ss << "    } while(0)" << std::endl;
  ss << "  #define _LAUNCH_BATCH_MATMUL_SAFETY(MATMUL_TILING, API, AT, BT, ITER, BMODEL, FL, LO, MODE, MIX) \\"
     << std::endl;
  ss << "    do { \\" << std::endl;
  if (!args.is_conv) {
    ss << "      if constexpr (!is_cv_dispatch_supported(CV_DISPATCH_KEY(API, AT, BT, ITER, BMODEL, FL, LO), MODE, "
          "MIX)) { "
          "return -1; } else { \\\n";
  }
  ss << "      using CvFullTilingT = CVAutofuseTilingDataT<MATMUL_TILING>; \\" << std::endl;
  ss << "      const auto &full_tiling = *reinterpret_cast<const CvFullTilingT *>(&tiling_data->extern_tiling_data); "
        "\\"
     << std::endl;
  ss << "      " << args.graph_name << "<CvFullTilingT, API, AT, BT, ITER, BMODEL, FL, LO, MODE, 0, MIX><<<blockDim, "
     << args.dynamic_ub_size << ", stream>>>(" << args.kernel_args << "; \\" << std::endl;
  if (!args.is_conv) {
    ss << "      } \\\n";
  }
  ss << "    } while(0)" << std::endl;
}

void AppendInductorTransposeLaunches(std::stringstream &ss, bool is_batch, const InductorCvLaunchArgs &args) {
  const char *prefix = is_batch ? "BATCH_" : "";
  const char *kernel_name = is_batch ? "BATCH_MATMUL" : "MATMUL";
  const char *kernel_suffix = is_batch ? ", ITER, BMODEL, FL, LO, " : ", MD, FL, LO, ";
  for (const int a_trans : {0, 1}) {
    for (const int b_trans : {0, 1}) {
      ss << (a_trans == 0 && b_trans == 0 ? "      " : "      } else ") << "CV_DISPATCH_IF (" << prefix
         << "A_TRANS == " << a_trans << " && " << prefix << "B_TRANS == " << b_trans << ") { \\\n";
      const std::string params =
          "(MATMUL_TILING, API, " + std::to_string(a_trans) + ", " + std::to_string(b_trans) + kernel_suffix;
      const std::string ub_launch = std::string("_LAUNCH_") + kernel_name + "_UB" + params;
      const std::string safety_launch = std::string("_LAUNCH_") + kernel_name + "_SAFETY" + params;
      ss << "        CV_DISPATCH_IF (FUSION_MODE == 0 && UB_MODE == 0) { " << ub_launch << "0); } \\\n";
      ss << "        else CV_DISPATCH_IF (FUSION_MODE == 0 && UB_MODE == 1) { " << ub_launch << "1); } \\\n";
      if (args.relu_fixpipe) {
        ss << "        else CV_DISPATCH_IF (FUSION_MODE == 2 && MIX_MODE == 0) { " << safety_launch << "2, 0); } \\\n";
      }
      ss << "        else CV_DISPATCH_IF (FUSION_MODE == 1 && MIX_MODE == 0) { " << safety_launch << "1, 0); } \\\n";
      ss << "        else CV_DISPATCH_IF (FUSION_MODE == 1 && MIX_MODE == 1) { " << safety_launch << "1, 1); } \\\n";
      ss << "        else CV_DISPATCH_IF (FUSION_MODE == 1 && MIX_MODE == 2) { " << safety_launch << "1, 2); } \\\n";
    }
  }
}

void AppendInductorMatMulLaunchMacros(std::stringstream &ss, const InductorCvLaunchArgs &args) {
  const bool is_conv = args.is_conv;
  // 定义宏简化分发逻辑：
  // - API, BMODEL, FL, LO, ITER 是具体常量（由 if-else 分支决定）
  // - A_TRANS, B_TRANS 是运行时值（需要嵌套 if 判断）
  // - FUSION_MODE, UB_MODE 是运行时值（需要嵌套 if 判断）
  ss << std::endl;
  ss << "  // Helper macro: A_TRANS/B_TRANS are runtime values, must use compile-time constants" << std::endl;
  if (args.is_static) {
    AppendInductorMatMulConstLaunchMacros(ss, args);
  }
  AppendInductorMatMulRuntimeLaunchMacros(ss, args);
  if (args.is_static) {
    ss << "#endif" << std::endl;
  }
  ss << "  #define _DISPATCH_MATMUL(API, MD, FL, LO, MATMUL_TILING) \\" << std::endl;
  ss << "    do { \\" << std::endl;
  if (!is_conv) {
    ss << "      if constexpr (!CV_MM_DISPATCH_SUPPORTED(API, MD, FL, LO)) { return -1; } else { \\\n";
  }
  AppendInductorTransposeLaunches(ss, false, args);
  ss << "      } \\" << std::endl;
  if (!is_conv) {
    ss << "      } \\\n";
  }
  ss << "    } while(0)" << std::endl;
  ss << std::endl;
}

void AppendInductorBatchMatMulLaunchMacros(std::stringstream &ss, const InductorCvLaunchArgs &args) {
  const bool is_conv = args.is_conv;
  // Batch matmul 宏：需要额外处理 BATCH_ITER_MODEL 和 BMODEL
  ss << "  // Batch matmul: additional parameters ITER and BMODEL" << std::endl;
  if (args.is_static) {
    AppendInductorBatchMatMulConstLaunchMacros(ss, args);
  }
  AppendInductorBatchMatMulRuntimeLaunchMacros(ss, args);
  if (args.is_static) {
    ss << "#endif" << std::endl;
  }
  ss << "  #define _DISPATCH_BATCH_MATMUL(API, BMODEL, FL, LO, ITER, MATMUL_TILING) \\" << std::endl;
  ss << "    do { \\" << std::endl;
  if (!is_conv) {
    ss << "      if constexpr (!CV_BMM_DISPATCH_SUPPORTED(API, BMODEL, FL, LO, ITER)) { return -1; } else { \\\n";
  }
  AppendInductorTransposeLaunches(ss, true, args);
  ss << "      } \\" << std::endl;
  if (!is_conv) {
    ss << "      } \\\n";
  }
  ss << "    } while(0)" << std::endl;
  ss << std::endl;
}

void AppendInductorBatchMatMulBasicDispatch(std::stringstream &ss, int api_level) {
  // 分支2: BASIC_LEVEL, BASIC, NO_FULL_LOAD, ON_THE_FLY, FOR_BATCH
  ss << "  } else CV_DISPATCH_IF (BATCH_API_LEVEL == " << api_level
     << " && BMODEL == 0 && BATCH_FULL_LOAD == 0 && BATCH_L0C2OUT_MODEL == 0 && "
        "BATCH_ITER_MODEL == 0) {"
     << std::endl;
  ss << "    _DISPATCH_BATCH_MATMUL(" << api_level << ", 0, 0, 0, 0, BatchMatMulV3BasicTilingData);" << std::endl;
  // 分支3: BASIC_LEVEL, BASIC, A_FULL_LOAD, ON_THE_FLY, FOR_BATCH
  ss << "  } else CV_DISPATCH_IF (BATCH_API_LEVEL == " << api_level
     << " && BMODEL == 0 && BATCH_FULL_LOAD == 1 && BATCH_L0C2OUT_MODEL == 0 && "
        "BATCH_ITER_MODEL == 0) {"
     << std::endl;
  ss << "    _DISPATCH_BATCH_MATMUL(" << api_level << ", 0, 1, 0, 0, BatchMatMulV3BasicTilingData);" << std::endl;
  // 分支4: BASIC_LEVEL, BASIC, B_FULL_LOAD, ON_THE_FLY, FOR_BATCH
  ss << "  } else CV_DISPATCH_IF (BATCH_API_LEVEL == " << api_level
     << " && BMODEL == 0 && BATCH_FULL_LOAD == 2 && BATCH_L0C2OUT_MODEL == 0 && "
        "BATCH_ITER_MODEL == 0) {"
     << std::endl;
  ss << "    _DISPATCH_BATCH_MATMUL(" << api_level << ", 0, 2, 0, 0, BatchMatMulV3BasicTilingData);" << std::endl;
  // 分支5: BASIC_LEVEL, BASIC, NO_FULL_LOAD, ON_THE_FLY, ITER_BATCH_SINGLE_BIAS
  ss << "  } else CV_DISPATCH_IF (BATCH_API_LEVEL == " << api_level
     << " && BMODEL == 0 && BATCH_FULL_LOAD == 0 && BATCH_L0C2OUT_MODEL == 0 && "
        "BATCH_ITER_MODEL == 1) {"
     << std::endl;
  ss << "    _DISPATCH_BATCH_MATMUL(" << api_level << ", 0, 0, 0, 1, BatchMatMulV3IterBatchBasicTilingData);"
     << std::endl;
}

void AppendInductorBatchMatMulStreamDispatch(std::stringstream &ss, int api_level, bool avoid_tensor_api) {
  // Native BMM Stream-K is registered only on Tensor-capable platforms.
  if (api_level == kTensorApiLevel || avoid_tensor_api) {
    // 分支6: STREAM_K, NO_FULL_LOAD, ON_THE_FLY, FOR_BATCH
    ss << "  } else CV_DISPATCH_IF (BATCH_API_LEVEL == " << api_level
       << " && BMODEL == 1 && BATCH_FULL_LOAD == 0 && BATCH_L0C2OUT_MODEL == 0 && "
          "BATCH_ITER_MODEL == 0) {"
       << std::endl;
    ss << "    _DISPATCH_BATCH_MATMUL(" << api_level << ", 1, 0, 0, 0, BatchMatMulV3BasicTilingData);" << std::endl;
    // 分支7: STREAM_K, NO_FULL_LOAD, 1V2_ND_ALIG_FIXPIPE, FOR_BATCH
    ss << "  } else CV_DISPATCH_IF (BATCH_API_LEVEL == " << api_level
       << " && BMODEL == 1 && BATCH_FULL_LOAD == 0 && BATCH_L0C2OUT_MODEL == 2 && "
          "BATCH_ITER_MODEL == 0) {"
       << std::endl;
    ss << "    _DISPATCH_BATCH_MATMUL(" << api_level << ", 1, 0, 2, 0, BatchMatMulV3BasicTilingData);" << std::endl;
  }
  if (api_level == 1) {
    // 分支8: HIGH_LEVEL, BASIC, NO_FULL_LOAD, ON_THE_FLY, ITER_BATCH_SINGLE_BIAS
    ss << "  } else CV_DISPATCH_IF (BATCH_API_LEVEL == 0 && BMODEL == 0 && BATCH_FULL_LOAD == 0 && "
          "BATCH_L0C2OUT_MODEL == 0 "
          "&& "
          "BATCH_ITER_MODEL == 1) {"
       << std::endl;
    ss << "    _DISPATCH_BATCH_MATMUL(0, 0, 0, 0, 1, BatchMatMulV3TilingData);" << std::endl;
  }
}

void AppendInductorBatchMatMulSpecialDispatch(std::stringstream &ss, int api_level) {
  // 分支9: BASIC_LEVEL, BASIC, NO_FULL_LOAD, 1V2_ND_ALIG_FIXPIPE, ITER_BATCH_SINGLE_BIAS
  ss << "  } else CV_DISPATCH_IF (BATCH_API_LEVEL == " << api_level
     << " && BMODEL == 0 && BATCH_FULL_LOAD == 0 && BATCH_L0C2OUT_MODEL == 2 && "
        "BATCH_ITER_MODEL == 1) {"
     << std::endl;
  ss << "    _DISPATCH_BATCH_MATMUL(" << api_level << ", 0, 0, 2, 1, BatchMatMulV3IterBatchBasicTilingData);"
     << std::endl;
  if (api_level == 1) {
    // 分支10: BASIC_LEVEL, BASIC, NO_FULL_LOAD, ON_THE_FLY, MERGE_BATCH
    ss << "  } else CV_DISPATCH_IF (BATCH_API_LEVEL == " << api_level
       << " && BMODEL == 0 && BATCH_FULL_LOAD == 0 && BATCH_L0C2OUT_MODEL == 0 && "
          "BATCH_ITER_MODEL == 3) {"
       << std::endl;
    ss << "    _DISPATCH_BATCH_MATMUL(" << api_level << ", 0, 0, 0, 3, BatchMatMulV3MergeBatchBasicTilingData);"
       << std::endl;
  }
  if (api_level == 1) {
    // 分支11: BASIC_LEVEL, BASIC, NO_FULL_LOAD, ON_THE_FLY, BATCH_MATMUL_TO_MUL
    ss << "  } else CV_DISPATCH_IF (BATCH_API_LEVEL == " << api_level
       << " && BMODEL == 0 && BATCH_FULL_LOAD == 0 && BATCH_L0C2OUT_MODEL == 0 && "
          "BATCH_ITER_MODEL == 2) {"
       << std::endl;
    ss << "    _DISPATCH_BATCH_MATMUL(" << api_level << ", 0, 0, 0, 2, BatchMatMulToMulBasicTilingData);" << std::endl;
  }
  if (api_level == 1) {
    // 分支12: BASIC_LEVEL, K_EQUAL_ZERO, NO_FULL_LOAD, ON_THE_FLY, FOR_BATCH
    ss << "  } else CV_DISPATCH_IF (BATCH_API_LEVEL == " << api_level
       << " && BMODEL == 2 && BATCH_FULL_LOAD == 0 && BATCH_L0C2OUT_MODEL == 0 && "
          "BATCH_ITER_MODEL == 0) {"
       << std::endl;
    ss << "    _DISPATCH_BATCH_MATMUL(" << api_level << ", 2, 0, 0, 0, MatMulV3KEqZeroBasicTilingData);" << std::endl;
  }
}

void AppendInductorBatchMatMulDispatch(std::stringstream &ss, bool avoid_tensor_api) {
  // Batch matmul: 参考 batch_matmul_dynamic.h 的 if constexpr 分支结构
  ss << "  // Batch matmul template dispatch (matching batch_matmul_dynamic.h if constexpr branches)" << std::endl;
  ss << std::endl;

  // 分支1: HIGH_LEVEL, BASIC, NO_FULL_LOAD, ON_THE_FLY, FOR_BATCH
  ss << "  CV_DISPATCH_IF (BATCH_API_LEVEL == 0 && BMODEL == 0 && BATCH_FULL_LOAD == 0 && BATCH_L0C2OUT_MODEL == 0 "
        "&& "
        "BATCH_ITER_MODEL == 0) {"
     << std::endl;
  ss << "    _DISPATCH_BATCH_MATMUL(0, 0, 0, 0, 0, BatchMatMulV3TilingData);" << std::endl;
  // BroadcastBatch has a native Common implementation, but no CV UB epilogue.
  ss << "  } else CV_DISPATCH_IF (BATCH_API_LEVEL == " << kTensorApiLevel
     << " && BMODEL == 0 && BATCH_FULL_LOAD == 0 && BATCH_L0C2OUT_MODEL == 0 && "
        "BATCH_ITER_MODEL == "
     << kBroadcastBatchModel << ") {" << std::endl;
  ss << "    _DISPATCH_BATCH_MATMUL(" << kTensorApiLevel << ", 0, 0, 0, " << kBroadcastBatchModel
     << ", CvBatchBroadcastTiling);" << std::endl;
  for (const int api_level : {1, 2}) {
    AppendInductorBatchMatMulBasicDispatch(ss, api_level);
    AppendInductorBatchMatMulStreamDispatch(ss, api_level, avoid_tensor_api);
    AppendInductorBatchMatMulSpecialDispatch(ss, api_level);
  }
  ss << "  } else {" << std::endl;
  ss << "    return -1;" << std::endl;
  ss << "  }" << std::endl;
}

void AppendInductorMatMulBasicDispatch(std::stringstream &ss, int api_level, bool avoid_tensor_api) {
  // 分支1: BASIC_LEVEL, NO_FULL_LOAD, BASIC, ON_THE_FLY
  ss << (api_level == 1 ? "  CV_DISPATCH_IF (API_LEVEL" : "  } else CV_DISPATCH_IF (API_LEVEL") << " == " << api_level
     << " && FULL_LOAD == 0 && MODEL == 0 && L0C2OUT_MODEL == 0) {" << std::endl;
  ss << "    _DISPATCH_MATMUL(" << api_level << ", 0, 0, 0, MatMulV3BasicTilingData);" << std::endl;
  // ASWT selects Tensor for Slice/Split-K; Basic-only platforms reset MODEL to BASIC.
  if (api_level == kTensorApiLevel || avoid_tensor_api) {
    // 分支2: NO_FULL_LOAD, SLICE, ON_THE_FLY
    ss << "  } else CV_DISPATCH_IF (API_LEVEL == " << api_level
       << " && FULL_LOAD == 0 && MODEL == 5 && L0C2OUT_MODEL == 0) {" << std::endl;
    ss << "    _DISPATCH_MATMUL(" << api_level << ", 5, 0, 0, MatMulV3BasicTilingData);" << std::endl;
    // 分支3: NO_FULL_LOAD, BASIC_SPLIT_K, ON_THE_FLY
    ss << "  } else CV_DISPATCH_IF (API_LEVEL == " << api_level
       << " && FULL_LOAD == 0 && MODEL == 6 && L0C2OUT_MODEL == 0) {" << std::endl;
    ss << "    _DISPATCH_MATMUL(" << api_level << ", 6, 0, 0, MatMulV3BasicTilingData);" << std::endl;
  }
  // 分支4: BASIC_LEVEL, B_FULL_LOAD, BASIC, ON_THE_FLY
  ss << "  } else CV_DISPATCH_IF (API_LEVEL == " << api_level
     << " && FULL_LOAD == 2 && MODEL == 0 && L0C2OUT_MODEL == 0) {" << std::endl;
  ss << "    _DISPATCH_MATMUL(" << api_level << ", 0, 2, 0, MatMulV3BasicTilingData);" << std::endl;
  // 分支5: BASIC_LEVEL, A_FULL_LOAD, BASIC, ON_THE_FLY
  ss << "  } else CV_DISPATCH_IF (API_LEVEL == " << api_level
     << " && FULL_LOAD == 1 && MODEL == 0 && L0C2OUT_MODEL == 0) {" << std::endl;
  ss << "    _DISPATCH_MATMUL(" << api_level << ", 0, 1, 0, MatMulV3BasicTilingData);" << std::endl;
}

void AppendInductorMatMulStreamDispatch(std::stringstream &ss, int api_level, bool avoid_tensor_api) {
  // Native MM Stream-K/SK-Split-K uses Tensor unless explicitly avoided.
  if (api_level == kTensorApiLevel || avoid_tensor_api) {
    // 分支6: BASIC_LEVEL, NO_FULL_LOAD, STREAM_K, ON_THE_FLY
    ss << "  } else CV_DISPATCH_IF (API_LEVEL == " << api_level
       << " && FULL_LOAD == 0 && MODEL == 1 && L0C2OUT_MODEL == 0) {" << std::endl;
    ss << "    _DISPATCH_MATMUL(" << api_level << ", 1, 0, 0, MatMulV3BasicTilingData);" << std::endl;
    // 分支7: BASIC_LEVEL, NO_FULL_LOAD, STREAM_K, 1V2_ND_ALIG_FIXPIPE
    ss << "  } else CV_DISPATCH_IF (API_LEVEL == " << api_level
       << " && FULL_LOAD == 0 && MODEL == 1 && L0C2OUT_MODEL == 2) {" << std::endl;
    ss << "    _DISPATCH_MATMUL(" << api_level << ", 1, 0, 2, MatMulV3BasicTilingData);" << std::endl;
    // 分支8: BASIC_LEVEL, NO_FULL_LOAD, SK_SPLIT_K, ON_THE_FLY
    ss << "  } else CV_DISPATCH_IF (API_LEVEL == " << api_level
       << " && FULL_LOAD == 0 && MODEL == 7 && L0C2OUT_MODEL == 0) {" << std::endl;
    ss << "    _DISPATCH_MATMUL(" << api_level << ", 7, 0, 0, MatMulV3BasicTilingData);" << std::endl;
    // 分支9: BASIC_LEVEL, NO_FULL_LOAD, SK_SPLIT_K, 1V2_ND_ALIG_FIXPIPE
    ss << "  } else CV_DISPATCH_IF (API_LEVEL == " << api_level
       << " && FULL_LOAD == 0 && MODEL == 7 && L0C2OUT_MODEL == 2) {" << std::endl;
    ss << "    _DISPATCH_MATMUL(" << api_level << ", 7, 0, 2, MatMulV3BasicTilingData);" << std::endl;
  }
  if (api_level == 1) {
    // 分支10: BASIC_LEVEL, NO_FULL_LOAD, K_EQUAL_ZERO, ON_THE_FLY
    ss << "  } else CV_DISPATCH_IF (API_LEVEL == " << api_level
       << " && FULL_LOAD == 0 && MODEL == 2 && L0C2OUT_MODEL == 0) {" << std::endl;
    ss << "    _DISPATCH_MATMUL(" << api_level << ", 2, 0, 0, MatMulV3KEqZeroBasicTilingData);" << std::endl;
  }
  // B-full-load always checks the API level; Basic-only platforms use ON_THE_FLY.
}

void AppendInductorMatMulSpecialDispatch(std::stringstream &ss, int api_level, bool avoid_tensor_api) {
  if (api_level == kTensorApiLevel || avoid_tensor_api) {
    // 分支11: B_FULL_LOAD, BASIC, 1V1_ND_ALIG_FIXPIPE
    ss << "  } else CV_DISPATCH_IF (API_LEVEL == " << api_level
       << " && FULL_LOAD == 2 && MODEL == 0 && L0C2OUT_MODEL == 1) {" << std::endl;
    ss << "    _DISPATCH_MATMUL(" << api_level << ", 0, 2, 1, MatMulV3BasicTilingData);" << std::endl;
  }
  // 分支12: BASIC_LEVEL, NO_FULL_LOAD, BASIC, 1V1_ND_ALIG_FIXPIPE
  ss << "  } else CV_DISPATCH_IF (API_LEVEL == " << api_level
     << " && FULL_LOAD == 0 && MODEL == 0 && L0C2OUT_MODEL == 1) {" << std::endl;
  ss << "    _DISPATCH_MATMUL(" << api_level << ", 0, 0, 1, MatMulV3BasicTilingData);" << std::endl;
  // 分支13: BASIC_LEVEL, NO_FULL_LOAD, BASIC, 1V2_ND_ALIG_FIXPIPE
  ss << "  } else CV_DISPATCH_IF (API_LEVEL == " << api_level
     << " && FULL_LOAD == 0 && MODEL == 0 && L0C2OUT_MODEL == 2) {" << std::endl;
  ss << "    _DISPATCH_MATMUL(" << api_level << ", 0, 0, 2, MatMulV3BasicTilingData);" << std::endl;
  if (api_level == kTensorApiLevel || avoid_tensor_api) {
    // 分支14: B_FULL_LOAD, BASIC, 1V2_ND_ALIG_FIXPIPE
    ss << "  } else CV_DISPATCH_IF (API_LEVEL == " << api_level
       << " && FULL_LOAD == 2 && MODEL == 0 && L0C2OUT_MODEL == 2) {" << std::endl;
    ss << "    _DISPATCH_MATMUL(" << api_level << ", 0, 2, 2, MatMulV3BasicTilingData);" << std::endl;
  }
  if (api_level == 1) {
    // 分支15: BASIC_LEVEL, NO_FULL_LOAD, TO_MUL, ON_THE_FLY
    ss << "  } else CV_DISPATCH_IF (API_LEVEL == " << api_level
       << " && FULL_LOAD == 0 && MODEL == 3 && L0C2OUT_MODEL == 0) {" << std::endl;
    ss << "    _DISPATCH_MATMUL(" << api_level << ", 3, 0, 0, MatMulToMulBasicTilingData);" << std::endl;
  }
  if (api_level == 1) {
    // 分支16: BASIC_LEVEL, NO_FULL_LOAD, TO_FMA_MUL, ON_THE_FLY
    ss << "  } else CV_DISPATCH_IF (API_LEVEL == " << api_level
       << " && FULL_LOAD == 0 && MODEL == 4 && L0C2OUT_MODEL == 0) {" << std::endl;
    ss << "    _DISPATCH_MATMUL(" << api_level << ", 4, 0, 0, MatMulFmaTilingData);" << std::endl;
  }
}

void AppendInductorEmuBf16x9Dispatch(std::stringstream &ss, const std::string &dispatch_name) {
  ss << "#ifdef MAT_MUL_EMU_BF16X9\n"
        "  } else if (API_LEVEL == MAT_MUL_TENSOR_LEVEL && MODEL == MAT_MUL_EMU_BF16X9 && "
        "FULL_LOAD == MAT_MUL_NO_FULL_LOAD && L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {\n"
     << "    " << dispatch_name
     << "(MAT_MUL_TENSOR_LEVEL, MAT_MUL_EMU_BF16X9, "
        "MAT_MUL_NO_FULL_LOAD, MAT_MUL_ON_THE_FLY, MatMulEmuBf16x9TilingData);\n"
        "#endif\n";
}

void AppendInductorMatMulDispatch(std::stringstream &ss, bool avoid_tensor_api) {
  // Matmul: 参考 mat_mul_v3.h 的 if constexpr 分支结构
  // 只检查 API_LEVEL, FULL_LOAD, MODEL, L0C2OUT_MODEL
  // BATCH_MODEL 固定为 0（matmul 不使用此参数）
  ss << "  // Matmul template dispatch (matching mat_mul_v3.h if constexpr branches)" << std::endl;
  ss << "  // BATCH_MODEL is fixed to 0 (not used in matmul)" << std::endl;
  ss << std::endl;

  for (const int api_level : {1, 2}) {
    AppendInductorMatMulBasicDispatch(ss, api_level, avoid_tensor_api);
    AppendInductorMatMulStreamDispatch(ss, api_level, avoid_tensor_api);
    AppendInductorMatMulSpecialDispatch(ss, api_level, avoid_tensor_api);
  }
  AppendInductorEmuBf16x9Dispatch(ss, "_DISPATCH_MATMUL");
  ss << "  } else {" << std::endl;
  ss << "    return -1;" << std::endl;
  ss << "  }" << std::endl;
}

constexpr const char *kInductorBatchMatMulTemplateArgs = R"(
#ifdef INDUCTOR_CONST_TILING_DATA
  constexpr int64_t tiling_key = kConstTilingData.extern_tiling_data.cube_tiling_key;
  constexpr int8_t BATCH_API_LEVEL = static_cast<int8_t>((tiling_key >> 0) & 0xF);
  constexpr int8_t BATCH_A_TRANS = static_cast<int8_t>((tiling_key >> 4) & 0x3);
  constexpr int8_t BATCH_B_TRANS = static_cast<int8_t>((tiling_key >> 6) & 0x3);
  constexpr int8_t BATCH_ITER_MODEL = static_cast<int8_t>((tiling_key >> 8) & 0xF);
  constexpr int8_t BMODEL = static_cast<int8_t>((tiling_key >> 12) & 0xF);
  constexpr int8_t BATCH_FULL_LOAD = static_cast<int8_t>((tiling_key >> 16) & 0xF);
  constexpr int8_t BATCH_L0C2OUT_MODEL = static_cast<int8_t>((tiling_key >> 20) & 0xF);
  constexpr int8_t FUSION_MODE = static_cast<int8_t>(kConstTilingData.extern_tiling_data.cv_tiling_data.fusion_mode);
  constexpr int8_t UB_MODE = static_cast<int8_t>(kConstTilingData.extern_tiling_data.cv_tiling_data.ub_mode);
  constexpr int8_t MIX_MODE = static_cast<int8_t>(kConstTilingData.extern_tiling_data.cv_tiling_data.mix_mode);
  (void)tiling_data;
#else
  int64_t tiling_key = tiling_data->cube_tiling_key;
  int8_t BATCH_API_LEVEL = (tiling_key >> 0) & 0xF;
  int8_t BATCH_A_TRANS = (tiling_key >> 4) & 0x3;
  int8_t BATCH_B_TRANS = (tiling_key >> 6) & 0x3;
  int8_t BATCH_ITER_MODEL = (tiling_key >> 8) & 0xF;
  int8_t BMODEL = (tiling_key >> 12) & 0xF;
  int8_t BATCH_FULL_LOAD = (tiling_key >> 16) & 0xF;
  int8_t BATCH_L0C2OUT_MODEL = (tiling_key >> 20) & 0xF;
  int8_t FUSION_MODE = tiling_data->cv_tiling_data.fusion_mode;
  int8_t UB_MODE = tiling_data->cv_tiling_data.ub_mode;
  int8_t MIX_MODE = tiling_data->cv_tiling_data.mix_mode;
#endif
)";

constexpr const char *kInductorMatMulTemplateArgs = R"(
#ifdef INDUCTOR_CONST_TILING_DATA
  constexpr int64_t tiling_key = kConstTilingData.extern_tiling_data.cube_tiling_key;
  constexpr int8_t API_LEVEL = static_cast<int8_t>((tiling_key >> 0) & 0xF);
  constexpr int8_t A_TRANS = static_cast<int8_t>((tiling_key >> 4) & 0x3);
  constexpr int8_t B_TRANS = static_cast<int8_t>((tiling_key >> 6) & 0x3);
  constexpr int8_t BATCH_MODEL = static_cast<int8_t>((tiling_key >> 8) & 0xF);
  constexpr int8_t MODEL = static_cast<int8_t>((tiling_key >> 12) & 0xF);
  constexpr int8_t FULL_LOAD = static_cast<int8_t>((tiling_key >> 16) & 0xF);
  constexpr int8_t L0C2OUT_MODEL = static_cast<int8_t>((tiling_key >> 20) & 0xF);
  constexpr int8_t FUSION_MODE = static_cast<int8_t>(kConstTilingData.extern_tiling_data.cv_tiling_data.fusion_mode);
  constexpr int8_t UB_MODE = static_cast<int8_t>(kConstTilingData.extern_tiling_data.cv_tiling_data.ub_mode);
  constexpr int8_t MIX_MODE = static_cast<int8_t>(kConstTilingData.extern_tiling_data.cv_tiling_data.mix_mode);
  (void)tiling_data;
#else
  int64_t tiling_key = tiling_data->cube_tiling_key;
  int8_t API_LEVEL = (tiling_key >> 0) & 0xF;
  int8_t A_TRANS = (tiling_key >> 4) & 0x3;
  int8_t B_TRANS = (tiling_key >> 6) & 0x3;
  int8_t BATCH_MODEL = (tiling_key >> 8) & 0xF;
  int8_t MODEL = (tiling_key >> 12) & 0xF;
  int8_t FULL_LOAD = (tiling_key >> 16) & 0xF;
  int8_t L0C2OUT_MODEL = (tiling_key >> 20) & 0xF;
  int8_t FUSION_MODE = tiling_data->cv_tiling_data.fusion_mode;
  int8_t UB_MODE = tiling_data->cv_tiling_data.ub_mode;
  int8_t MIX_MODE = tiling_data->cv_tiling_data.mix_mode;
#endif
)";

void AppendInductorCvDispatchChecks(std::stringstream &ss, bool is_batch, const std::string &tensor_b_full_load,
                                    bool relu_fixpipe, bool is_static, const ascir::FusedScheduledResult &fused) {
  // The host pass skips the device-only MatMul includes but also dispatches by native model.
  if (!is_batch) {
    ss << "#include \"arch35/mat_mul_v3_tiling_key_public.h\"\n";
  }
  // Reuse host selection rules: a runtime branch must not instantiate an unreachable kernel mode.
  AppendCvSafetyMixModeHelperDefs(ss, is_batch);
  AppendCvUbSupportedKeyHelperDef(ss, tensor_b_full_load, false, is_batch && ascir::HasCvBroadcast(fused));
  ss << "static inline constexpr bool is_cv_dispatch_supported(int64_t key, int fusion, int mix_or_ub) {\n";
  if (relu_fixpipe) {
    ss << "  const bool fixpipe_key = " << GenCvFixpipeReluKeyExpr(fused) << ";\n";
  }
  ss << "  return CV_TRANSPOSE_SUPPORTED((key >> 4) & 0x3, (key >> 6) & 0x3) &&\n"
        "         (";
  if (relu_fixpipe) {
    ss << "fusion == 2 ? fixpipe_key :\n          ";
  }
  ss << "fusion == 0 ? is_cv_ub_supported_key(key)";
  if (is_batch && ascir::HasCvBroadcast(fused)) {
    ss << " && ((key & ~0xF0LL) != 258 || mix_or_ub == 0)";
  }
  if (relu_fixpipe && !is_static) {
    ss << " && (mix_or_ub != 0 || !fixpipe_key)";
  }
  ss << " : mix_or_ub == is_cv_safety_fusion_mode(key));\n"
        "}\n"
        "#define CV_DISPATCH_KEY(API, AT, BT, ITER, MD, FL, LO) \\\n"
        "  ((API) | ((AT) << 4) | ((BT) << 6) | ((ITER) << 8) | ((MD) << 12) | ((FL) << 16) | ((LO) << 20))\n";
}

void AppendInductorCvLaunchDispatch(std::stringstream &ss, const InductorCvLaunchArgs &launch_args, bool is_batch,
                                    bool avoid_tensor_api) {
  const bool is_conv = launch_args.is_conv;
  const bool is_static = launch_args.is_static;
  if (is_batch) {
    AppendInductorBatchMatMulLaunchMacros(ss, launch_args);
    AppendInductorBatchMatMulDispatch(ss, avoid_tensor_api);
    ss << "  #undef _LAUNCH_BATCH_MATMUL_UB\n"
          "  #undef _LAUNCH_BATCH_MATMUL_SAFETY\n"
          "  #undef _DISPATCH_BATCH_MATMUL\n";
  } else {
    AppendInductorMatMulLaunchMacros(ss, launch_args);
    AppendInductorMatMulDispatch(ss, avoid_tensor_api);
    ss << "  #undef _LAUNCH_MATMUL_UB\n"
          "  #undef _LAUNCH_MATMUL_SAFETY\n"
          "  #undef _DISPATCH_MATMUL\n";
  }
  ss << "  #undef CV_DISPATCH_IF" << std::endl;
  if (!is_conv) {
    ss << "  #undef CV_DISPATCH_KEY" << std::endl;
  }
  if (is_static) {
    ss << "  #undef _KERNEL_ARGS" << std::endl;
    ss << "  #undef _UB_KERNEL_ARGS" << std::endl;
  }
}

void AppendInductorCvLaunch(std::stringstream &ss, const ascir::FusedScheduledResult &fused_schedule_result,
                            const std::string &graph_name, bool is_static, bool is_conv, bool is_batch,
                            bool avoid_tensor_api, bool relu_fixpipe) {
  ss << (is_batch ? kInductorBatchMatMulTemplateArgs : kInductorMatMulTemplateArgs);
  if (!is_conv) {
    ss << "#ifdef INDUCTOR_CONST_TILING_DATA\n#define CV_DISPATCH_IF if constexpr\n"
          "#else\n#define CV_DISPATCH_IF if\n#endif\n";
  } else {
    ss << "#define CV_DISPATCH_IF if\n";
  }
  std::string dynamic_kernel_args =
      GetScheduledResultInputOutput(fused_schedule_result, true) + "(uint8_t*)workspace, full_tiling";
  const std::string input_plan_arg =
      !IsFrontendStaticSchedResult(fused_schedule_result) && FindBmmInputView(fused_schedule_result) != nullptr
          ? ", tiling_data->cv_tiling_data"
          : "";
  dynamic_kernel_args += input_plan_arg;
  std::string static_kernel_args = GetScheduledResultInputOutput(fused_schedule_result, true) + "(uint8_t*)workspace";
  std::string kernel_args = dynamic_kernel_args + ")";
  std::string ub_dynamic_kernel_args =
      GetScheduledResultInputOutput(fused_schedule_result, true) + "(uint8_t*)workspace, ub_tiling" + input_plan_arg;
  std::string ub_kernel_args = ub_dynamic_kernel_args + ")";
  // Broadcast callbacks read the selected vector case and its dimensions.
  // Use the full typed view for them, including in a static graph's non-const build.
  const bool ub_needs_vector_tiling = ascir::HasCvBroadcast(fused_schedule_result);
  const char *ub_tiling_type = ub_needs_vector_tiling ? "CVAutofuseTilingDataT" : "CVAutofuseUbTilingDataT";
  const char *ub_tiling_field = ub_needs_vector_tiling ? "extern_tiling_data" : "stage_size_name";
  if (is_static) {
    ss << "#ifdef INDUCTOR_CONST_TILING_DATA" << std::endl;
    ss << "  #define _KERNEL_ARGS " << static_kernel_args << std::endl;
    ss << "  #define _UB_KERNEL_ARGS " << static_kernel_args << std::endl;
    ss << "#else" << std::endl;
    ss << "  #define _KERNEL_ARGS " << dynamic_kernel_args << std::endl;
    ss << "  #define _UB_KERNEL_ARGS " << ub_dynamic_kernel_args << std::endl;
    ss << "#endif" << std::endl;
    kernel_args = "_KERNEL_ARGS)";
    ub_kernel_args = "_UB_KERNEL_ARGS)";
  }

  const auto dynamic_ub_size = GetDynamicUbSize(fused_schedule_result);
  const InductorCvLaunchArgs launch_args{is_static,      is_conv,         graph_name,   kernel_args,    ub_kernel_args,
                                         ub_tiling_type, ub_tiling_field, relu_fixpipe, dynamic_ub_size};
  AppendInductorCvLaunchDispatch(ss, launch_args, is_batch, avoid_tensor_api);
}

}  // namespace

std::string Kernel::GenKernelFuncCallForInductor(const ascir::FusedScheduledResult &fused_schedule_result) {
  const bool is_cv = ascgen_utils::IsCubeFusedScheduled(fused_schedule_result);
  const char *tiling_data_name = is_cv ? "CVAutofuseTilingData" : "AutofuseTilingData";
  std::string graph_name = CamelToLowerSneak(GenValidName(fused_schedule_result.fused_graph_name.GetString()));
  std::string extern_c = "extern \"C\"";
  std::stringstream ss;
  bool is_static = IsStaticSchedResult(fused_schedule_result);
  const bool relu_fixpipe = FindInductorFixpipeReluCube(fused_schedule_result).impl != nullptr;
  bool is_batch = false;
  bool is_conv = false;
  bool avoid_tensor_api = false;
  std::string tensor_b_full_load = "false";
  if (is_cv) {
    std::string input_type;
    std::string output_type;
    ascgen_utils::MatMulAttr matmul_attr;
    GE_ASSERT_SUCCESS(
        ascgen_utils::GetCubeInfo(fused_schedule_result, is_batch, is_conv, input_type, output_type, matmul_attr),
        "Failed to get cube info from FusedScheduledResult");
    avoid_tensor_api = is_conv || matmul_attr.offset_x == kAvoidTensorApiOffset;
    tensor_b_full_load = is_batch ? "false" : "sizeof(" + output_type + ") == sizeof(float)";
    if (!is_conv) {
      AppendInductorCvDispatchChecks(ss, is_batch, tensor_b_full_load, relu_fixpipe, is_static, fused_schedule_result);
    }
  }
  // 适配AscendC新的单算子编译工程
  ss << "void init_" << graph_name << "(void) {}" << std::endl;
  ss << extern_c << " int64_t AutofuseLaunch(uint32_t blockDim, void* stream, ";
  ss << GetScheduledResultInputOutput(fused_schedule_result, false);
  ss << "void* workspace, " << tiling_data_name << "* tiling_data";
  ss << ")" << std::endl;
  ss << "{" << std::endl;

  // CV 场景下根据 tiling_key 分发到不同模板
  if (is_cv) {
    AppendInductorCvLaunch(ss, fused_schedule_result, graph_name, is_static, is_conv, is_batch, avoid_tensor_api,
                           relu_fixpipe);
  } else {
    ss << "  " << graph_name;
    ss << "<<<blockDim, " << GetDynamicUbSize(fused_schedule_result) << ", stream>>>(";
    ss << GetScheduledResultInputOutput(fused_schedule_result, true);
    ss << "(uint8_t*)workspace, *tiling_data);" << std::endl;
  }

  ss << "  return 0;" << std::endl;
  ss << "}" << std::endl;
  return ss.str();
}

namespace {
// 动态链 noinline 包装（文件作用域，双入口经宏守卫去重）：防止全部分派点
// always_inline 扁平化进入口形成巨型单函数导致编译时间放大。
void AppendCvEntryDynLaunchWrapper(std::stringstream &ss, const std::string &graph_name, const std::string &io_params,
                                   const std::string &io_args) {
  const std::string dyn_guard = graph_name + "_dyn_launch_defined";
  ss << "#ifndef " << dyn_guard << std::endl;
  ss << "#define " << dyn_guard << std::endl;
  ss << "template <int8_t API, int8_t AT, int8_t BT, int8_t T4, int8_t T5, int8_t FL, int8_t LO>" << std::endl;
  ss << "__aicore__ __attribute__((noinline)) void " << graph_name << "_dyn_launch(" << io_params
     << GM_ADDR("workspace").AsArg() << ", const CVAutofuseTilingData &t) {" << std::endl;
  ss << "  " << graph_name << "<API, AT, BT, T4, T5, FL, LO>(" << io_args << "workspace, t);" << std::endl;
  ss << "}" << std::endl;
  ss << "#endif" << std::endl;
}

// 入口签名与 tiling 形参：tiling 尾参仅在动态shape场景下随launch命令搬运；静态const场景
// kernel 读 kConstTilingData，形参整体裁剪。位域解码段由调用方按形态发射：静态形态
// 发全量解码（constexpr 直调用），模式下沉动态形态只发转置 2 位（SunkDynamicPath）。
void AppendCvEntrySignature(std::stringstream &ss, const std::string &entry_name, const std::string &io_params,
                            const std::string &kernel_task_type, bool is_aiv_entry) {
  ss << "extern \"C\" __global__ __aicore__ void " << entry_name << "(" << io_params;
  ss << GM_ADDR("workspace").AsArg() << std::endl;
  ss << "#ifndef INDUCTOR_CONST_TILING_DATA" << std::endl;
  ss << ", CVAutofuseTilingData tiling_data" << std::endl;
  ss << "#endif" << std::endl;
  ss << ")" << std::endl;
  ss << "{" << std::endl;
  ss << "  KERNEL_TASK_TYPE_DEFAULT(" << (is_aiv_entry ? kKernelTaskTypeAIVOnly : kernel_task_type) << ");"
     << std::endl;
  ss << "#ifdef INDUCTOR_CONST_TILING_DATA" << std::endl;
  ss << "  const CVAutofuseTilingData &cv_tiling = kConstTilingData;" << std::endl;
  ss << "#else" << std::endl;
  // 值参位于 launch 参数区（非 __gm__），直接引用绑定。
  ss << "  const CVAutofuseTilingData &cv_tiling = tiling_data;" << std::endl;
  ss << "#endif" << std::endl;
}

// 静态 const：解码值为 constexpr，直接作模板实参单点实例化；#else 保留动态回退全表分派
// （经 noinline 包装）。_LAUNCH 单发宏定义动态链包装调用（见入口前发射）。
void AppendCvEntryLaunchMacros(std::stringstream &ss, const std::string &graph_name, const std::string &io_args,
                               bool is_batch, bool is_static, const std::string &launch_single_name) {
  const std::string unified_dyn_args = io_args + "workspace, cv_tiling";
  const std::string unified_const_args = io_args + "workspace, kConstTilingData";
  if (is_static) {
    ss << "#ifdef INDUCTOR_CONST_TILING_DATA" << std::endl;
    ss << "  #define _KERNEL_ARGS " << unified_const_args << std::endl;
    ss << "#else" << std::endl;
    ss << "  #define _KERNEL_ARGS " << unified_dyn_args << std::endl;
    ss << "#endif" << std::endl;
  }
  const std::string unified_args_expr = is_static ? "_KERNEL_ARGS)" : (unified_dyn_args + ")");
  const std::string mode_args = is_batch ? "ITER, BMODEL, FL, LO" : "MD, FL, LO";
  const std::string template_batch_args = is_batch ? "ITER, BMODEL" : "0, MD";
  const std::string direct_tpl_args = is_batch ? "BATCH_API_LEVEL, BATCH_A_TRANS, BATCH_B_TRANS, BATCH_ITER_MODEL, "
                                                 "BMODEL, BATCH_FULL_LOAD, BATCH_L0C2OUT_MODEL"
                                               : "API_LEVEL, A_TRANS, B_TRANS, 0, MODEL, FULL_LOAD, L0C2OUT_MODEL";
  if (is_static) {
    ss << "#ifdef INDUCTOR_CONST_TILING_DATA" << std::endl;
    ss << "  " << graph_name << "<" << direct_tpl_args << ">(" << unified_args_expr << ";" << std::endl;
    ss << "#else" << std::endl;
  }
  ss << "  #define " << launch_single_name << "(MATMUL_TILING, API, AT, BT, " << mode_args << ") \\" << std::endl;
  ss << "    do { \\" << std::endl;
  ss << "      " << graph_name << "_dyn_launch<API, AT, BT, " << template_batch_args << ", FL, LO>("
     << unified_args_expr << "; \\" << std::endl;
  ss << "    } while(0)" << std::endl;
}

// _DISPATCH 宏：平台能力与转置维均经 if constexpr 编译期裁剪（守卫宏由 tiling 头的
// AppendCvPlatformSelectionDefs 提供，转置语义含 adj/unit-N 规整），不可达分支不
// 实例化包装与图模板；AIV 入口死分支另由 AF_AIV_UNIT 裁剪。
void AppendCvEntryDispatchMacro(std::stringstream &ss, bool is_batch, const std::string &dispatch_name,
                                const std::string &launch_single_name) {
  const std::string &a_trans = is_batch ? "BATCH_A_TRANS" : "A_TRANS";
  const std::string &b_trans = is_batch ? "BATCH_B_TRANS" : "B_TRANS";
  const char *platform_guard =
      is_batch ? "CV_BMM_DISPATCH_SUPPORTED(API, BMODEL, FL, LO, ITER)" : "CV_MM_DISPATCH_SUPPORTED(API, MD, FL, LO)";
  const std::string &suffix_args = is_batch ? ", ITER, BMODEL, FL, LO" : ", MD, FL, LO";
  ss << "  #define " << dispatch_name << "(";
  if (is_batch) {
    ss << "API, BMODEL, FL, LO, ITER, MATMUL_TILING) \\" << std::endl;
  } else {
    ss << "API, MD, FL, LO, MATMUL_TILING) \\" << std::endl;
  }
  ss << "    do { \\" << std::endl;
  ss << "      if constexpr (!" << platform_guard << ") { return; } else { \\" << std::endl;
  bool first_trans_branch = true;
  for (int at = 0; at < 2; at++) {
    for (int bt = 0; bt < 2; bt++) {
      ss << "      " << (first_trans_branch ? "if" : "else if") << " (" << a_trans << " == " << at << " && " << b_trans
         << " == " << bt << ") { \\" << std::endl;
      first_trans_branch = false;
      ss << "        if constexpr (!CV_TRANSPOSE_SUPPORTED(" << at << ", " << bt << ")) { return; } else { \\"
         << std::endl;
      ss << "        " << launch_single_name << "(MATMUL_TILING, API, " << at << ", " << bt << suffix_args << "); \\"
         << std::endl;
      ss << "        } \\" << std::endl;
      ss << "      } \\" << std::endl;
    }
  }
  ss << "      } \\" << std::endl;
  ss << "    } while(0)" << std::endl;
  ss << std::endl;
}

// 外层 if-else 链（含 api_level=2 层）：Tensor-only 模式发射门控见 IsCvTensorOnlyMode；
// api_level=1 的基本模式实例化由 _DISPATCH 宏的平台守卫在设备编译期裁剪。
void AppendCvEntryModeChain(std::stringstream &ss, bool is_batch, bool avoid_tensor_api, bool is_static,
                            const std::string &dispatch_name, const std::string &launch_single_name) {
  const auto &branches = is_batch ? GetCvBatchDispatchBranches() : GetCvMatmulDispatchBranches();
  size_t branch_idx = 0;
  for (const auto &branch : branches) {
    if (IsCvTensorOnlyMode(branch, is_batch) && branch.api_level != kTensorApiLevel && !avoid_tensor_api) {
      continue;
    }
    ss << "  " << (branch_idx == 0 ? "if" : "} else if") << " (";
    if (is_batch) {
      ss << "BATCH_API_LEVEL == " << branch.api_level << " && BMODEL == " << branch.model
         << " && BATCH_FULL_LOAD == " << branch.full_load << " && BATCH_L0C2OUT_MODEL == " << branch.l0c2out_model
         << " && BATCH_ITER_MODEL == " << branch.iter_model << ") {" << std::endl;
      ss << "    " << dispatch_name << "(" << branch.api_level << ", " << branch.model << ", " << branch.full_load
         << ", " << branch.l0c2out_model << ", " << branch.iter_model << ", " << branch.matmul_tiling << ");"
         << std::endl;
    } else {
      ss << "API_LEVEL == " << branch.api_level << " && FULL_LOAD == " << branch.full_load
         << " && MODEL == " << branch.model << " && L0C2OUT_MODEL == " << branch.l0c2out_model << ") {" << std::endl;
      ss << "    " << dispatch_name << "(" << branch.api_level << ", " << branch.model << ", " << branch.full_load
         << ", " << branch.l0c2out_model << ", " << branch.matmul_tiling << ");" << std::endl;
    }
    branch_idx++;
  }
  if (!is_batch) {
    AppendInductorEmuBf16x9Dispatch(ss, dispatch_name);
  }
  ss << "  } else {" << std::endl;
  ss << "    return;" << std::endl;
  ss << "  }" << std::endl;
  ss << "  #undef " << launch_single_name << std::endl;
  ss << "  #undef " << dispatch_name << std::endl;
  if (is_static) {
    ss << "#endif" << std::endl;
    ss << "  #undef _KERNEL_ARGS" << std::endl;
  }
  ss << "}" << std::endl;
}

constexpr int kTransposeOptionCount = 2;
// 动态（模式下沉）：模式位由图函数体内运行时解码 + 模式链接管（见
// WrapCvCallWithModeChain），入口只解码转置位做 4 臂直调（CV_TRANSPOSE_SUPPORTED
// 编译期裁剪不可达臂的图实例化）。每臂独立 if constexpr 块，臂间无同作用域前置
// if——用普通 if（命中即 return，臂条件互斥），不得用 else if。
void AppendCvEntrySunkDynamicPath(std::stringstream &ss, const std::string &graph_name, const std::string &io_args,
                                  bool is_batch) {
  const char *at_name = is_batch ? "BATCH_A_TRANS" : "A_TRANS";
  const char *bt_name = is_batch ? "BATCH_B_TRANS" : "B_TRANS";
  ss << "  const int64_t cv_entry_tiling_key = (&cv_tiling)->extern_tiling_data.cube_tiling_key;" << std::endl;
  ss << "  int8_t " << at_name << " = static_cast<int8_t>((cv_entry_tiling_key >> 4) & 0x3);" << std::endl;
  ss << "  int8_t " << bt_name << " = static_cast<int8_t>((cv_entry_tiling_key >> 6) & 0x3);" << std::endl;
  for (int at = 0; at < kTransposeOptionCount; at++) {
    for (int bt = 0; bt < kTransposeOptionCount; bt++) {
      ss << "  if constexpr (CV_TRANSPOSE_SUPPORTED(" << at << ", " << bt << ")) {" << std::endl;
      ss << "    if (" << at_name << " == " << at << " && " << bt_name << " == " << bt << ") {" << std::endl;
      ss << "      " << graph_name << "<" << at << ", " << bt << ">(" << io_args << "workspace, cv_tiling);"
         << std::endl;
      ss << "      return;" << std::endl;
      ss << "    }" << std::endl;
      ss << "  }" << std::endl;
    }
  }
}

// 入口分派体（通用入口与 Fixpipe ReLU 的 AIC-only 入口共用）：静态形态发全量位域解码 +
// 分派宏 + 模式链（模式链末尾关闭入口函数）；动态（模式下沉）形态只解码转置位做 4 臂直调。
void AppendCvEntryDispatchBody(std::stringstream &ss, const std::string &graph_name, const std::string &io_args,
                               bool is_batch, bool is_static, bool avoid_tensor_api, const std::string &dispatch_name,
                               const std::string &launch_single_name) {
  if (!is_static) {
    AppendCvEntrySunkDynamicPath(ss, graph_name, io_args, is_batch);
    ss << "}" << std::endl;
    return;
  }
  ss << GenCvEntryTemplateArgsDecoding(is_batch, "cv_tiling.extern_tiling_data", "(&cv_tiling)");
  AppendCvEntryLaunchMacros(ss, graph_name, io_args, is_batch, is_static, launch_single_name);
  AppendCvEntryDispatchMacro(ss, is_batch, dispatch_name, launch_single_name);
  AppendCvEntryModeChain(ss, is_batch, avoid_tensor_api, is_static, dispatch_name, launch_single_name);
}
}  // namespace

std::string Kernel::GenCvDispatchEntryForInductor(const ascir::FusedScheduledResult &fused_schedule_result,
                                                  const std::string &kernel_task_type, bool is_aiv_entry) {
  std::string graph_name = CamelToLowerSneak(GenValidName(fused_schedule_result.fused_graph_name.GetString()));
  const std::string entry_name = is_aiv_entry ? graph_name + "_aiv" : graph_name;
  const bool is_static = IsStaticSchedResult(fused_schedule_result);
  bool is_batch = false;
  bool avoid_tensor_api = false;
  {
    bool is_conv = false;
    std::string input_type;
    std::string output_type;
    ascgen_utils::MatMulAttr matmul_attr;
    if (ascgen_utils::GetCubeInfo(fused_schedule_result, is_batch, is_conv, input_type, output_type, matmul_attr) ==
        af::SUCCESS) {
      avoid_tensor_api = is_conv || matmul_attr.offset_x == kAvoidTensorApiOffset;
    }
  }
  std::string io_params;
  std::string io_args;
  GE_ASSERT_SUCCESS(GenCvEntryIoParamsAndArgs(fused_schedule_result, io_params, io_args), "Gen CV entry io failed");

  std::stringstream ss;
  // noinline 包装必须在入口签名之前发射（文件作用域模板定义，不能出现在入口函数体内）。
  if (is_static) {
    AppendCvEntryDynLaunchWrapper(ss, graph_name, io_params, io_args);
  }
  const std::string dispatch_name = is_batch ? "_DISPATCH_BATCH_MATMUL" : "_DISPATCH_MATMUL";
  const std::string launch_single_name = is_batch ? "_LAUNCH_BATCH_MATMUL" : "_LAUNCH_MATMUL";
  AppendCvEntrySignature(ss, entry_name, io_params, kernel_task_type, is_aiv_entry);
  AppendCvEntryDispatchBody(ss, graph_name, io_args, is_batch, is_static, avoid_tensor_api, dispatch_name,
                            launch_single_name);
  if (!is_aiv_entry && FindInductorFixpipeReluCube(fused_schedule_result).impl != nullptr) {
    // The generic entry has MIX metadata even when tiling selects native
    // Fixpipe. Publish an AIC-only entry in the same binary for that branch.
    AppendCvEntrySignature(ss, graph_name + "_cube", io_params, kKernelTaskTypeAICOnly, false);
    ss << "#ifdef INDUCTOR_CONST_TILING_DATA\n"
          "  if constexpr (cv_tiling.extern_tiling_data.cv_tiling_data.fusion_mode != 2) { return; }\n"
          "#else\n  if (cv_tiling.cv_tiling_data.fusion_mode != 2) { return; }\n#endif\n";
    AppendCvEntryDispatchBody(ss, graph_name, io_args, is_batch, is_static, avoid_tensor_api, dispatch_name,
                              launch_single_name);
  }
  return ss.str();
}

static ApiCallRegister<ApiCall> register_api_call("ApiCall");
