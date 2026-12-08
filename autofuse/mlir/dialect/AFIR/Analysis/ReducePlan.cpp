/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

//===- ReducePlan.cpp - 一个 reduce Op 的调度推论 ---------------*- C++ -*-===//

#include "dialect/AFIR/Analysis/ReducePlan.h"

#include <string>
#include <utility>

#include "dialect/AFIR/IR/AFIR.h"
#include "dialect/AFIR/IR/ReduceScratch.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"

using namespace mlir;

namespace mlir::afir {
namespace {

// 失败原因通过 diagnostic 返回，不在分析层输出诊断，契约见 ReducePlan.h。
// LoopGenerate 与能力查询复用分析结果，但需要按各自语境生成诊断。
LogicalResult failWithReason(std::string *diagnostic, llvm::StringRef reason) {
  if (diagnostic != nullptr) {
    diagnostic->assign(reason.begin(), reason.end());
  }
  return failure();
}

// 被归约的维：destination 在这一维不前进（stride 0），而 input 前进。
// Physical accumulation excludes broadcast dimensions (both strides zero).
// Mean denominator analysis additionally includes repeated broadcast dimensions.
LogicalResult collectReducedAxes(TensorDescAttr input, TensorDescAttr destination,
                                 llvm::SmallDenseSet<int64_t, 4> &reducedAxes, std::string *diagnostic,
                                 bool includeRepeatedBroadcasts = false) {
  ArrayRef<int64_t> axis = destination.getAxis();
  if (axis.empty() || input.getAxis() != axis) {
    return failWithReason(diagnostic, "input and destination do not agree on one non-empty axis list");
  }
  auto inputStrides = input.getStrides();
  auto destinationStrides = destination.getStrides();
  if (inputStrides.size() != axis.size() || destinationStrides.size() != axis.size()) {
    return failWithReason(diagnostic, "stride list length does not match the axis list");
  }
  auto repeats = input.getRepeats();
  if (includeRepeatedBroadcasts && !repeats.empty() && repeats.size() != axis.size()) {
    return failWithReason(diagnostic, "repeat list length does not match the axis list");
  }
  for (auto [index, axisId] : llvm::enumerate(axis)) {
    // Legacy Mean includes zero-stride axes when their logical repeat is not 1.
    // Missing optional repeats retain the stride-only descriptor convention.
    const bool repeated =
        includeRepeatedBroadcasts && !repeats.empty() && repeats[index].getValue().getValue().trim() != "1";
    if (mlir::afir::isZeroExpr(destinationStrides[index]) &&
        (!mlir::afir::isZeroExpr(inputStrides[index]) || repeated)) {
      reducedAxes.insert(axisId);
    }
  }
  if (reducedAxes.empty()) {
    return failWithReason(diagnostic, "no axis is reduced: no zero destination stride with an active input dimension");
  }
  return success();
}

// A scheduled loop axis may be a split or merge descendant of the original
// reduction axes. It is an accumulation axis only when every leaf in that
// provenance is reduced; a mixed A/R merged axis must not be treated as an
// accumulator because different A results would otherwise be folded together.
bool isDerivedOnlyFromReducedAxes(int64_t axisId, const llvm::SmallDenseSet<int64_t, 4> &reducedAxes,
                                  const llvm::DenseMap<int64_t, AxisAttr> &axesById,
                                  llvm::SmallDenseSet<int64_t, 8> &active) {
  if (reducedAxes.contains(axisId)) {
    return true;
  }
  auto found = axesById.find(axisId);
  if (found == axesById.end() || found->second.getFrom().empty() || !active.insert(axisId).second) {
    return false;
  }
  const bool reduced = llvm::all_of(found->second.getFrom(), [&](int64_t sourceId) {
    return isDerivedOnlyFromReducedAxes(sourceId, reducedAxes, axesById, active);
  });
  active.erase(axisId);
  return reduced;
}

// 语义查询和完整计划共用输入解析，保持对同一 reduce op 的合法性判断一致。
struct ReduceDescriptors {
  TensorDescAttr input;
  TensorDescAttr destination;
  ScheduleAttr sched;
};

FailureOr<ReduceDescriptors> getReduceDescriptors(Operation *op, std::string *diagnostic) {
  if (op == nullptr) {
    return failWithReason(diagnostic, "no operation");
  }
  auto destinationStyle = dyn_cast<AFIRDestinationStyleInterface>(op);
  const unsigned expectedDestinations = 1U;
  if (!destinationStyle || destinationStyle.getNumDestinations() != expectedDestinations) {
    return failWithReason(diagnostic, "operation is not destination-style with exactly one destination");
  }
  auto operandDescs = op->getAttrOfType<ArrayAttr>(kOperandDescsAttrName);
  auto destinationDescs = op->getAttrOfType<ArrayAttr>(kDestinationDescsAttrName);
  if (!operandDescs || operandDescs.empty() || !destinationDescs ||
      destinationDescs.size() != destinationStyle.getNumDestinations()) {
    return failWithReason(diagnostic, "missing operand or destination tensor descriptors");
  }
  auto input = dyn_cast<TensorDescAttr>(operandDescs[0]);
  auto destination = dyn_cast<TensorDescAttr>(destinationDescs[0]);
  if (!input || !destination) {
    return failWithReason(diagnostic, "operand or destination descriptor is not a tensor descriptor");
  }
  auto sched = op->getAttrOfType<ScheduleAttr>(kSchedAttrName);
  if (!sched || sched.getLoopAxis() < 0) {
    return failWithReason(diagnostic, "missing schedule attribute or loop axis");
  }
  return ReduceDescriptors{input, destination, sched};
}

}  // namespace

// 检查 stride 是否为字面量 0。bridge 将调度器零 stride 固定序列化为 "0"，
// 因此可按文本判断，不必为此引入 SymEngine。
// 无法确认时按非零处理，使不确定输入被拒绝，而不是误判归约后生成错误结果。
bool isZeroExpr(ExprAttr expr) {
  if (!expr) {
    return false;
  }
  return expr.getValue().getValue().trim() == "0";
}

FailureOr<ReduceAccumulationInfo> analyzeReduceAccumulation(Operation *op, std::string *diagnostic) {
  if (diagnostic != nullptr) {
    diagnostic->clear();
  }
  FailureOr<ReduceDescriptors> descs = getReduceDescriptors(op, diagnostic);
  if (failed(descs)) {
    return failure();
  }

  llvm::SmallDenseSet<int64_t, 4> reducedAxes;
  if (failed(collectReducedAxes(descs->input, descs->destination, reducedAxes, diagnostic))) {
    return failure();
  }

  llvm::DenseMap<int64_t, AxisAttr> axesById;
  if (auto func = op->getParentOfType<func::FuncOp>()) {
    if (auto graph = func->getAttrOfType<AscGraphAttrGroupsAttr>(kAscGraphAttrName)) {
      for (AxisAttr axis : graph.getAxes()) {
        axesById.try_emplace(axis.getId(), axis);
      }
    }
  }

  // 累加轴：调度路径（最外到 loop_axis）上属于归约维的轴。落在 `loop_axis` 之内的归约维
  // 由这一次 API 调用一并算完，不跨轮，因此不进这张表。
  //
  // 这里不检查 `vectorized_axis` 的根数、不读 scratch：一个归约沿哪些轴累加，与高阶
  // API 能不能把它表示成二维、与调度器给了几块缓冲都无关。按 `sched.getAxis()` 的顺序走，
  // 不依赖哈希序。
  ReduceAccumulationInfo info;
  for (int64_t axisId : descs->sched.getAxis()) {
    llvm::SmallDenseSet<int64_t, 8> active;
    if (reducedAxes.contains(axisId) || isDerivedOnlyFromReducedAxes(axisId, reducedAxes, axesById, active)) {
      info.accumulationAxes.push_back(axisId);
    }
    if (axisId == descs->sched.getLoopAxis()) {
      break;
    }
  }
  return info;
}

static std::string VectorizedCountsMessage(size_t destAxis, size_t destStride, size_t inputStride) {
  return "vectorized axes need >=2 identical axes, got " + std::to_string(destAxis) + "/" + std::to_string(destStride) +
         "/" + std::to_string(inputStride);
}

FailureOr<ReducePlan> buildReducePlan(Operation *op, std::string *diagnostic) {
  if (diagnostic != nullptr) {
    diagnostic->clear();
  }
  FailureOr<ReduceDescriptors> descs = getReduceDescriptors(op, diagnostic);
  if (failed(descs)) {
    return failure();
  }
  auto destinationStyle = cast<AFIRDestinationStyleInterface>(op);
  TensorDescAttr input = descs->input;
  TensorDescAttr destination = descs->destination;

  // 复用语义分析入口，避免重复遍历 provenance 后产生不一致的累加轴结论。
  FailureOr<ReduceAccumulationInfo> accumulation = analyzeReduceAccumulation(op, diagnostic);
  if (failed(accumulation)) {
    return failure();
  }

  ReducePlan plan;
  plan.accumulationAxes = std::move(accumulation->accumulationAxes);

  // pattern 与 first / last：连续的若干保留轴合成 A，连续的若干归约轴合成 R。这里按
  // destination 的 vectorized stride 分类；A/R 交替超过一次就无法表示成高阶 API 的二维
  // AR/RA 布局，必须拒绝而不是把不相邻的轴相乘后静默改变局部内存顺序。
  ArrayRef<int64_t> vectorizedAxis = destination.getVectorizedAxis();
  auto vectorizedStrides = destination.getVectorizedStrides();
  if (vectorizedAxis.size() < 2 || vectorizedStrides.size() != vectorizedAxis.size() ||
      input.getVectorizedAxis() != vectorizedAxis || input.getVectorizedStrides().size() != vectorizedAxis.size()) {
    return failWithReason(diagnostic, VectorizedCountsMessage(vectorizedAxis.size(), vectorizedStrides.size(),
                                                              input.getVectorizedStrides().size()));
  }
  auto inputVectorizedStrides = input.getVectorizedStrides();
  auto vectorizedIsReduced = [&](size_t position) {
    return isZeroExpr(vectorizedStrides[position]) && !isZeroExpr(inputVectorizedStrides[position]);
  };
  const bool startsReduced = vectorizedIsReduced(0);
  bool crossed = false;
  unsigned reducedCount = 0;
  for (auto [position, axisId] : llvm::enumerate(vectorizedAxis)) {
    const bool reduced = vectorizedIsReduced(position);
    if (reduced != startsReduced) {
      crossed = true;
    } else if (crossed) {
      return failWithReason(
          diagnostic,
          "kept and reduced vectorized axes alternate more than once, which no two-dimensional AR/RA layout "
          "can express");
    }
    (reduced ? plan.last.axes : plan.first.axes).push_back(axisId);
    reducedCount += reduced ? 1U : 0U;
  }
  if (plan.first.axes.empty() || plan.last.axes.empty()) {
    return failWithReason(diagnostic, plan.first.axes.empty() ? "every vectorized axis is reduced, leaving no kept axis"
                                                              : "no vectorized axis is reduced");
  }
  plan.pattern = startsReduced ? ReducePattern::RA : ReducePattern::AR;
  plan.tailLast = reducedCount == 1;

  // Roles belong to operand uses, independently of their order or physical buffer ids.
  auto scratch = getReduceScratchIndices(op, destinationStyle.getNumTmpBuffers(), diagnostic);
  if (failed(scratch)) {
    return failure();
  }
  plan.apiScratchIndex = scratch->api;
  if (plan.isAccumulating()) {
    if (!scratch->roundResult) {
      return failWithReason(diagnostic, "an accumulating reduce requires a round_result scratch operand");
    }
    plan.accumulationScratchIndex = scratch->roundResult;
  }
  return plan;
}

namespace {

// 一根调度轴的 `from` 链上所有 Original 轴，收进 `collected`（SetVector，去重且保序）。
// 拆分出来的 inner / outer 指向同一个来源，所以 `z1T` 与 `z1t` 一起走只会得到一个 `z1`。
LogicalResult collectOriginalAxes(int64_t axisId, const llvm::DenseMap<int64_t, AxisAttr> &axesById,
                                  llvm::SetVector<int64_t> &collected, llvm::SmallDenseSet<int64_t, 8> &active,
                                  std::string *diagnostic) {
  auto found = axesById.find(axisId);
  if (found == axesById.end()) {
    return failWithReason(diagnostic, "a reduced axis is not declared in the asc_graph axis list");
  }
  AxisAttr axis = found->second;
  if (axis.getAxisType() == AxisType::Original) {
    if (!axis.getSize()) {
      return failWithReason(diagnostic, "an original reduction axis has no size expression");
    }
    // 字面量尺寸必须为正。判在这里而不是等物化：物化那一步
    // （`materializeExtentValue`，下界 1）在下降侧，而能力查询只调本函数——两处判据不
    // 同就会出现「能力说支持、下降才失败」，候选被丢掉而诊断停在「下降失败」这一层。
    // 符号尺寸判不了，归运行期的 shape 合法性约束。
    int64_t literal = 0;
    if (!axis.getSize().getValue().getValue().getAsInteger(10, literal) && literal <= 0) {
      return failWithReason(
          diagnostic, "an original reduction axis has a non-positive literal size, got " + std::to_string(literal));
    }
    collected.insert(axisId);
    return success();
  }
  if (axis.getFrom().empty()) {
    return failWithReason(diagnostic, "a reduced axis is neither original nor derived: its provenance is lost");
  }
  // 环只可能来自坏掉的轴图；不防会栈溢出，而不是报错。
  if (!active.insert(axisId).second) {
    return failWithReason(diagnostic, "the axis provenance chain contains a cycle");
  }
  for (int64_t sourceId : axis.getFrom()) {
    if (failed(collectOriginalAxes(sourceId, axesById, collected, active, diagnostic))) {
      return failure();
    }
  }
  active.erase(axisId);
  return success();
}

}  // namespace

FailureOr<LogicalReductionDomain> analyzeLogicalReductionDomain(Operation *op, std::string *diagnostic) {
  if (diagnostic != nullptr) {
    diagnostic->clear();
  }
  FailureOr<ReduceDescriptors> descs = getReduceDescriptors(op, diagnostic);
  if (failed(descs)) {
    return failure();
  }

  llvm::SmallDenseSet<int64_t, 4> reducedAxes;
  if (failed(collectReducedAxes(descs->input, descs->destination, reducedAxes, diagnostic,
                                /*includeRepeatedBroadcasts=*/true))) {
    return failure();
  }

  llvm::DenseMap<int64_t, AxisAttr> axesById;
  auto func = op->getParentOfType<func::FuncOp>();
  if (func) {
    if (auto graph = func->getAttrOfType<AscGraphAttrGroupsAttr>(kAscGraphAttrName)) {
      for (AxisAttr axis : graph.getAxes()) {
        axesById.try_emplace(axis.getId(), axis);
      }
    }
  }
  if (axesById.empty()) {
    return failWithReason(diagnostic, "the function has no asc_graph axis list");
  }

  // 按 destination 的轴序走，而不是遍历 `reducedAxes` 这个哈希集合：分母是若干个表达式的
  // 乘积，顺序进产物（`afir.symbolic_eval` 的操作数序），哈希序会让同一份输入编出不同的
  // kernel 文本，lit 就钉不住了。
  llvm::SetVector<int64_t> originals;
  llvm::SmallDenseSet<int64_t, 8> active;
  for (int64_t axisId : descs->destination.getAxis()) {
    if (!reducedAxes.contains(axisId)) {
      continue;
    }
    if (failed(collectOriginalAxes(axisId, axesById, originals, active, diagnostic))) {
      return failure();
    }
  }
  if (originals.empty()) {
    return failWithReason(diagnostic, "the reduction domain is empty after tracing provenance");
  }

  LogicalReductionDomain domain;
  for (int64_t axisId : originals) {
    domain.originalAxes.push_back(axisId);
    domain.sizes.push_back(axesById.find(axisId)->second.getSize());
  }
  return domain;
}

// Match legacy: the scheduled Mean owns its denominator. A split Mean is
// scaled in phase 1 and the scheduler emits Sum in phase 2; producer kinds and
// workspace identities do not change the current Mean's original axes.
void annotateReductionDomains(ModuleOp module) {
  if (!module) {
    return;
  }
  module->walk([&](MeanOp mean) {
    FailureOr<LogicalReductionDomain> domain = analyzeLogicalReductionDomain(mean);
    if (failed(domain)) {
      return;
    }
    mean->setAttr(kReductionDomainAttrName,
                  ReductionDomainAttr::get(module.getContext(), domain->originalAxes, domain->sizes));
  });
}

FailureOr<LogicalReductionDomain> getProvenReductionDomain(Operation *op, std::string *diagnostic) {
  if (diagnostic != nullptr) {
    diagnostic->clear();
  }
  if (!op) {
    return failWithReason(diagnostic, "no operation");
  }
  auto carried = op->getAttrOfType<ReductionDomainAttr>(kReductionDomainAttrName);
  if (!carried) {
    return failWithReason(diagnostic,
                          "no 'afir.reduction_domain' was captured from the scheduled Mean axes before lowering");
  }
  LogicalReductionDomain domain;
  domain.originalAxes.assign(carried.getAxes().begin(), carried.getAxes().end());
  domain.sizes.assign(carried.getSizes().begin(), carried.getSizes().end());

  // 绑定校验。轴图此刻答不出来（跨阶段的合成图就答不出来，它那几根轴不在本函数的轴图里）
  // 不是错误——属性本身就是为那种情形存在的；答得出来而与属性不一致才是错误。
  FailureOr<LogicalReductionDomain> fromAxisGraph = analyzeLogicalReductionDomain(op);
  if (succeeded(fromAxisGraph) &&
      (fromAxisGraph->originalAxes != domain.originalAxes || fromAxisGraph->sizes != domain.sizes)) {
    return failWithReason(diagnostic,
                          "the carried 'afir.reduction_domain' no longer agrees with the axis graph: one of the two "
                          "was rewritten without the other");
  }
  return domain;
}

}  // namespace mlir::afir
