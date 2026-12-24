/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "conversion/AFIRToAscendC/Implementations/ElementwiseLocalView.h"

#include "conversion/AFIRToAscendC/Implementations/ElementwiseApiFamily.h"
#include "dialect/AFIR/IR/AFIR.h"
#include "dialect/AFIR/IR/SymbolicBuilder.h"
#include "dialect/AFIR/Support/SymbolicExpression.h"
#include "dialect/AFIR/IR/AFIRElementwiseSupport.h"
#include "dialect/AFIR/Analysis/BufferAlias.h"
#include "dialect/AFIR/Analysis/ResourceIds.h"
#include "dialect/AFIR/Support/SymbolicExpressionDetail.h"

#include "ascir/Dialect/Asc/IR/Asc.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/DenseSet.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/Matchers.h"
#include <limits>

using namespace mlir;
using namespace mlir::afir;

namespace mlir::ascend::kernel::elementwise {

namespace {

bool isProvenEqualToLiteral(ExprAttr expr, StringRef literal) {
  return expr && ProveExpressionsEqual(expr.getValue().getValue(), literal);
}

// `mergeBrcAxisRepeats` 合并后必须恰好剩外、内两组，对应 `BroadcastInlineOperands` 的
// `outerRepeat`/`innerRepeat` 两个字段，也是底层 AscendC broadcast API 的 `shape0`/
// `shape1` 两个形参——合并结果组数超过这个值就超出了该 API 能表达的形态。
constexpr size_t kInlineBroadcastMergedAxisCount = 2;

// `lhs * rhs` 的规范形式，与 `TransferPlan.cpp` 里同名的私有版本做同一件事，但这里要
// 导出给 `matchBroadcastInlineOperands` 用——两处各自是私有实现，不是共用的理由见
// `TransferPlan.cpp` 的注释（该函数也是文件内 `static`）。
FailureOr<ExprAttr> multiplyExpressionsHere(MLIRContext *context, ExprAttr lhs, ExprAttr rhs) {
  if (!lhs || !rhs) {
    return failure();
  }
  Result<std::string> product = MultiplyExpressions(lhs.getValue().getValue(), rhs.getValue().getValue());
  if (!product) {
    return failure();
  }
  return makeExprAttr(context, product.value());
}

// `mergeBrcAxisRepeats` 第一阶段的结果：剔除「两侧都是 1」的轴之后的 repeat/步长表，
// 以及每根保留轴在哪一侧是广播轴（`isAxisBrc*`，供第二阶段判断能否与前一根轴合并）。
struct FilteredBrcAxisRepeats {
  SmallVector<ExprAttr> repeatsNoOne0, repeatsNoOne1;
  SmallVector<ExprAttr> stridesNoOne0, stridesNoOne1;
  SmallVector<bool> isAxisBrc0, isAxisBrc1;
};

// 剔除两侧 repeat 都为 1 的轴；步长为 0（该轴不产生地址偏移）按 1 处理，配合调用方把
// `repeat * stride` 当缩放因子使用。两侧的「最内轴要求对齐」那一步都读**同一张**
// `otherStrides` 表——legacy 的两个 `MergeBrcAxisParams` 构造时传的是同一个实参，不是
// 各自的步长表。
FailureOr<FilteredBrcAxisRepeats> filterBroadcastAxisRepeats(MLIRContext *context, ArrayRef<ExprAttr> repeats0,
                                                             ArrayRef<ExprAttr> repeats1,
                                                             ArrayRef<ExprAttr> otherStrides) {
  FailureOr<ExprAttr> one = makeExprAttr(context, "1");
  if (failed(one)) {
    return failure();
  }
  FilteredBrcAxisRepeats result;
  for (auto [repeat0, repeat1, stride] : llvm::zip_equal(repeats0, repeats1, otherStrides)) {
    if (isProvenEqualToLiteral(repeat0, "1") && isProvenEqualToLiteral(repeat1, "1")) {
      continue;
    }
    result.repeatsNoOne0.push_back(repeat0);
    result.repeatsNoOne1.push_back(repeat1);
    ExprAttr strideOrOne = isProvenEqualToLiteral(stride, "0") ? *one : stride;
    result.stridesNoOne0.push_back(strideOrOne);
    result.stridesNoOne1.push_back(strideOrOne);
    const bool repeatsDiffer = !ProveExpressionsEqual(repeat0.getValue().getValue(), repeat1.getValue().getValue());
    result.isAxisBrc0.push_back(repeatsDiffer && isProvenEqualToLiteral(repeat0, "1"));
    result.isAxisBrc1.push_back(repeatsDiffer && isProvenEqualToLiteral(repeat1, "1"));
  }
  return result;
}

SmallVector<size_t> partitionBroadcastAxes(const FilteredBrcAxisRepeats &filtered) {
  SmallVector<size_t> partition = {0};
  bool previousIsSame = ProveExpressionsEqual(filtered.repeatsNoOne0[0].getValue().getValue(),
                                              filtered.repeatsNoOne1[0].getValue().getValue());
  for (size_t i = 1; i < filtered.repeatsNoOne0.size(); ++i) {
    const bool currentIsSame = ProveExpressionsEqual(filtered.repeatsNoOne0[i].getValue().getValue(),
                                                     filtered.repeatsNoOne1[i].getValue().getValue());
    const bool canMerge0 = (filtered.isAxisBrc0[i - 1] == filtered.isAxisBrc0[i]);
    const bool canMerge1 = (filtered.isAxisBrc1[i - 1] == filtered.isAxisBrc1[i]);
    if (previousIsSame != currentIsSame || !canMerge0 || !canMerge1) {
      partition.push_back(i);
      previousIsSame = currentIsSame;
    }
  }
  return partition;
}

FailureOr<std::pair<SmallVector<ExprAttr>, SmallVector<ExprAttr>>> mergeBroadcastPartitions(
    MLIRContext *context, const FilteredBrcAxisRepeats &filtered, ArrayRef<size_t> partition, ExprAttr one) {
  SmallVector<ExprAttr> merged0(partition.size());
  SmallVector<ExprAttr> merged1(partition.size());
  size_t start = 0;
  for (size_t i = 1; i < partition.size(); ++i) {
    const size_t end = partition[i];
    ExprAttr acc0 = one;
    ExprAttr acc1 = one;
    for (size_t j = start; j < end; ++j) {
      FailureOr<ExprAttr> next0 = multiplyExpressionsHere(context, acc0, filtered.repeatsNoOne0[j]);
      FailureOr<ExprAttr> next1 = multiplyExpressionsHere(context, acc1, filtered.repeatsNoOne1[j]);
      if (failed(next0) || failed(next1)) {
        return failure();
      }
      acc0 = *next0;
      acc1 = *next1;
    }
    merged0[i - 1] = acc0;
    merged1[i - 1] = acc1;
    start = end;
  }
  if (start < filtered.stridesNoOne0.size()) {
    FailureOr<ExprAttr> last0 =
        multiplyExpressionsHere(context, filtered.repeatsNoOne0[start], filtered.stridesNoOne0[start]);
    FailureOr<ExprAttr> last1 =
        multiplyExpressionsHere(context, filtered.repeatsNoOne1[start], filtered.stridesNoOne1[start]);
    if (failed(last0) || failed(last1)) {
      return failure();
    }
    merged0.back() = *last0;
    merged1.back() = *last1;
  }
  return std::make_pair(merged0, merged1);
}

// 合并连续的广播轴和非广播轴，与 legacy `MergeBrcAxisRepeats`
// （`common/common_utils.cpp:789`）逐步对齐，包括它的一个怪癖：合并后的「最后一组」不是
// 整组 repeat 的累乘，只取该组**第一个**位置的 `repeat * stride`——legacy 的 for 循环只
// 填到 `size()-2`，最后一格由循环外单独一行赋值覆盖。这与直觉不符，但在今天唯一验证过的
// 形态（每组恰好一根轴）里两者等价，而本函数的职责是复刻 legacy，不是重新设计这条合轴规则。
// 剔除「两侧都是 1」的轴之后两侧必然等长；返回的两个数组也必然等长（同一份 partition）。
FailureOr<std::pair<SmallVector<ExprAttr>, SmallVector<ExprAttr>>> mergeBrcAxisRepeats(
    MLIRContext *context, ArrayRef<ExprAttr> repeats0, ArrayRef<ExprAttr> repeats1, ArrayRef<ExprAttr> otherStrides) {
  FailureOr<ExprAttr> one = makeExprAttr(context, "1");
  if (failed(one)) {
    return failure();
  }
  FailureOr<FilteredBrcAxisRepeats> filtered = filterBroadcastAxisRepeats(context, repeats0, repeats1, otherStrides);
  if (failed(filtered)) {
    return failure();
  }
  SmallVector<ExprAttr> merged0, merged1;
  if (filtered->repeatsNoOne0.empty()) {
    merged0.push_back(*one);
    merged1.push_back(*one);
    return std::make_pair(merged0, merged1);
  }

  SmallVector<size_t> partition = partitionBroadcastAxes(*filtered);
  return mergeBroadcastPartitions(context, *filtered, partition, *one);
}

// 取某个 descriptor 在各向量化轴位置上的 repeat，按 `vectorizedAxis` 的顺序排列——
// 与 legacy `i0_vectorized_axis_pos` / `i1_vectorized_axis_pos` 同一件事。
FailureOr<SmallVector<ExprAttr>> vectorizedRepeats(TensorDescAttr descriptor) {
  SmallVector<ExprAttr> result;
  for (int64_t axisId : descriptor.getVectorizedAxis()) {
    const auto *found = llvm::find(descriptor.getAxis(), axisId);
    if (found == descriptor.getAxis().end()) {
      return failure();
    }
    const size_t index = std::distance(descriptor.getAxis().begin(), found);
    if (index >= descriptor.getRepeats().size()) {
      return failure();
    }
    result.push_back(descriptor.getRepeats()[index]);
  }
  return result;
}

// 两个操作数里哪一个带广播轴（恰好一个有）：按向量化轴逐一比较 repeat，`1` 对 `非 1` 的
// 一侧是广播侧。两侧都有、或都没有时 legacy 一律回退，所以这里也返回空。
std::optional<unsigned> findBroadcastOperandIndex(ArrayRef<ExprAttr> repeats0, ArrayRef<ExprAttr> repeats1) {
  bool operand0HasBrcAxis = false;
  bool operand1HasBrcAxis = false;
  for (auto [repeat0, repeat1] : llvm::zip_equal(repeats0, repeats1)) {
    operand0HasBrcAxis |= isProvenEqualToLiteral(repeat0, "1") && !isProvenEqualToLiteral(repeat1, "1");
    operand1HasBrcAxis |= isProvenEqualToLiteral(repeat1, "1") && !isProvenEqualToLiteral(repeat0, "1");
  }
  if (operand0HasBrcAxis == operand1HasBrcAxis) {
    return std::nullopt;
  }
  return operand0HasBrcAxis ? 0 : 1;
}

// `first_axis_v_stride`：沿广播侧自身的向量化轴走，读目的地同一位置的
// `vectorized_strides`，在第一个 repeat 不为 1 的位置之前，留最后一个非零值。
FailureOr<ExprAttr> computeFirstAxisVStride(MLIRContext *context, ArrayRef<ExprAttr> broadcastRepeats,
                                            TensorDescAttr destination) {
  if (destination.getVectorizedStrides().size() != broadcastRepeats.size()) {
    return failure();
  }
  FailureOr<ExprAttr> zero = makeExprAttr(context, "0");
  if (failed(zero)) {
    return failure();
  }
  ExprAttr firstAxisVStride = *zero;
  for (auto [repeat, destinationStride] : llvm::zip_equal(broadcastRepeats, destination.getVectorizedStrides())) {
    if (!isProvenEqualToLiteral(repeat, "1")) {
      break;
    }
    if (!isProvenEqualToLiteral(destinationStride, "0")) {
      firstAxisVStride = destinationStride;
    }
  }
  return firstAxisVStride;
}

std::optional<BroadcastInlineOperands> buildBroadcastInlineOperands(
    MLIRContext *context, unsigned broadcastIndex, TensorDescAttr broadcastDescriptor, TensorDescAttr otherDescriptor,
    TensorDescAttr destination, ArrayRef<ExprAttr> broadcastRepeats, ArrayRef<ExprAttr> otherRepeats) {
  if (otherDescriptor.getVectorizedStrides().size() != otherRepeats.size()) {
    return std::nullopt;
  }
  // `computeFirstAxisVStride` 按位置把 `broadcastRepeats`（广播侧的 `vectorized_axis`
  // 顺序）与 `destination.getVectorizedStrides()` 配对；只有两者的 `vectorized_axis`
  // 完全一致（根数和顺序都一致）时这种按位置配对才成立。destination 的 `vectorized_axis`
  // 是独立属性，调度允许其与广播侧重新排序，不能假设天然对齐。
  if (destination.getVectorizedAxis() != broadcastDescriptor.getVectorizedAxis()) {
    return std::nullopt;
  }

  FailureOr<std::pair<SmallVector<ExprAttr>, SmallVector<ExprAttr>>> merged =
      mergeBrcAxisRepeats(context, broadcastRepeats, otherRepeats, otherDescriptor.getVectorizedStrides());
  if (failed(merged)) {
    return std::nullopt;
  }
  const auto &[brcMerged, otherMerged] = *merged;
  if (brcMerged.size() != kInlineBroadcastMergedAxisCount || otherMerged.size() != kInlineBroadcastMergedAxisCount) {
    return std::nullopt;
  }
  if (!isProvenEqualToLiteral(brcMerged[0], "1") && !isProvenEqualToLiteral(otherMerged[0], "1")) {
    return std::nullopt;
  }

  FailureOr<ExprAttr> firstAxisVStride = computeFirstAxisVStride(context, broadcastRepeats, destination);
  if (failed(firstAxisVStride)) {
    return std::nullopt;
  }

  BroadcastInlineOperands result;
  result.broadcastOperandIndex = broadcastIndex;
  result.outerRepeat = otherMerged[0];
  result.innerRepeat = otherMerged[1];
  result.firstAxisVStride = *firstAxisVStride;
  return result;
}

}  // namespace

std::optional<BroadcastInlineOperands> matchBroadcastInlineOperands(Operation *op) {
  FailureOr<TensorDescAttr> operand0 = getOperandDescriptor(op, 0);
  FailureOr<TensorDescAttr> operand1 = getOperandDescriptor(op, 1);
  FailureOr<TensorDescAttr> destination = getDestinationDescriptor(op);
  if (failed(operand0) || failed(operand1) || failed(destination)) {
    return std::nullopt;
  }
  if (operand0->getVectorizedAxis().size() != operand1->getVectorizedAxis().size() ||
      operand0->getVectorizedAxis().empty()) {
    return std::nullopt;
  }
  FailureOr<SmallVector<ExprAttr>> repeats0 = vectorizedRepeats(*operand0);
  FailureOr<SmallVector<ExprAttr>> repeats1 = vectorizedRepeats(*operand1);
  if (failed(repeats0) || failed(repeats1)) {
    return std::nullopt;
  }

  std::optional<unsigned> broadcastIndexOrNone = findBroadcastOperandIndex(*repeats0, *repeats1);
  if (!broadcastIndexOrNone) {
    // 两侧都有广播轴、或都没有：legacy 两种都返回不支持。
    return std::nullopt;
  }
  const unsigned broadcastIndex = *broadcastIndexOrNone;
  const unsigned otherIndex = 1 - broadcastIndex;
  ArrayRef<ExprAttr> broadcastRepeats = broadcastIndex == 0 ? ArrayRef(*repeats0) : ArrayRef(*repeats1);
  ArrayRef<ExprAttr> otherRepeats = broadcastIndex == 0 ? ArrayRef(*repeats1) : ArrayRef(*repeats0);
  TensorDescAttr broadcastDescriptor = broadcastIndex == 0 ? *operand0 : *operand1;
  TensorDescAttr otherDescriptor = otherIndex == 0 ? *operand0 : *operand1;
  return buildBroadcastInlineOperands(op->getContext(), broadcastIndex, broadcastDescriptor, otherDescriptor,
                                      *destination, broadcastRepeats, otherRepeats);
}

bool isSingletonTensorInput(Operation *op, unsigned index) {
  auto partition = afir::getOperandPartition(op);
  if (failed(partition) || index >= partition->inputCount ||
      !isa<ascendc::LocalTensorType>(partition->inputs(op)[index].getType())) {
    return false;
  }
  auto descriptor = getOperandDescriptor(op, index);
  auto destination = getDestinationDescriptor(op);
  if (failed(descriptor) || failed(destination) || descriptor->getAxis() != destination->getAxis() ||
      descriptor->getVectorizedAxis().empty() || descriptor->getVectorizedAxis() != destination->getVectorizedAxis() ||
      descriptor->getRepeats().empty() || descriptor->getRepeats().size() != descriptor->getAxis().size() ||
      descriptor->getRepeats() == destination->getRepeats()) {
    return false;
  }
  // Broadcast on outer schedule axes does not require a scalar API when the
  // current vectorized domain itself contains only one element. Keep that case
  // on the tensor path so the tensor and scalar implementations cannot overlap.
  auto destinationRepeats = vectorizedRepeats(*destination);
  if (failed(destinationRepeats) ||
      llvm::all_of(*destinationRepeats, [](ExprAttr expr) { return isProvenEqualToLiteral(expr, "1"); })) {
    return false;
  }
  return llvm::all_of(descriptor->getRepeats(),
                      [](afir::ExprAttr expr) { return afir::ProveExpressionsEqual(expr.getValue().getValue(), "1"); });
}

FailureOr<TensorDescAttr> getOperandDescriptor(Operation *op, unsigned index) {
  auto descriptors = op->getAttrOfType<ArrayAttr>(kOperandDescsAttrName);
  if (!descriptors || index >= descriptors.size()) {
    return failure();
  }
  auto descriptor = dyn_cast<TensorDescAttr>(descriptors[index]);
  if (!descriptor) {
    return failure();
  }
  return descriptor;
}

FailureOr<TensorDescAttr> getDestinationDescriptor(Operation *op, unsigned index) {
  auto descriptors = op->getAttrOfType<ArrayAttr>(kDestinationDescsAttrName);
  if (!descriptors || index >= descriptors.size()) {
    return failure();
  }
  auto descriptor = dyn_cast<TensorDescAttr>(descriptors[index]);
  if (!descriptor) {
    return failure();
  }
  return descriptor;
}

namespace {
constexpr int64_t kDataBlockBits = 32 * 8;

// AFIR alias analysis resolves destination ties and memrefs. At conversion time
// also peel AscendC local views; conservatively treat slices of one TBuf as shared.
Value localStorageRoot(Value value) {
  while (value) {
    Value root = resolveBufferSlice(value).base;
    if (root && root != value) {
      value = root;
    } else if (auto sub = value.getDefiningOp<ascendc::LocalTensorSubIndexOp>()) {
      value = sub.getTensor();
    } else if (auto cast = value.getDefiningOp<ascendc::LocalTensorReinterpretCastOp>()) {
      value = cast.getIn();
    } else if (auto tensor = value.getDefiningOp<ascendc::TBufGetTensorOp>()) {
      return tensor.getBuffer();
    } else if (auto tensor = value.getDefiningOp<ascendc::TBufGetWithOffsetOp>()) {
      return tensor.getBuffer();
    } else {
      return value;
    }
  }
  return {};
}

bool hasUniqueAxes(ArrayRef<int64_t> axes) {
  // Inline storage capacity, not a limit on the number of axes.
  constexpr unsigned kInlineAxisSetCapacity = 4;
  llvm::SmallDenseSet<int64_t, kInlineAxisSetCapacity> seen;
  return llvm::all_of(axes, [&](int64_t axis) { return seen.insert(axis).second; });
}

bool sameStrides(TensorDescAttr lhs, TensorDescAttr rhs) {
  if (!lhs || !rhs || lhs.getVectorizedAxis() != rhs.getVectorizedAxis() ||
      lhs.getVectorizedStrides().size() != rhs.getVectorizedStrides().size()) {
    return false;
  }
  return llvm::all_of(llvm::zip(lhs.getVectorizedStrides(), rhs.getVectorizedStrides()),
                      [](auto pair) { return provablyEqual(std::get<0>(pair), std::get<1>(pair)); });
}

// Detect known invalid static geometry. Symbolic capacity is supplied by the same
// allocation/caller contract for equal and unequal layouts; it is not inferred
// from the logical LocalTensor shape.
//
// `useRealStrides` selects the stride table the span is computed from:
//  - false: 向量化 lane 步长——API 窗口内的发射寻址（含行垫整，如 fp16 短行垫到
//    数据块粒度），垫整缓冲由资源模型的 size_from_resource 分配保证；
//  - true: 视图自身的逻辑步长——逻辑 tile 寻址，广播轴步长为 0（重读同一元素
//    不扩展跨度）。步长符号化取不到字面量时返回 nullopt，由调用方按另一侧判定。
std::optional<int64_t> staticSpan(TensorDescAttr descriptor, bool useRealStrides) {
  // 入口挡住 axis/strides 长度不一致的描述子（手写 IR 或中间形态可能绕过方言
  // verifier 的等长不变量）：真实步长按下标取值，长度不齐按不可判定处理。
  if (useRealStrides && descriptor.getStrides().size() != descriptor.getAxis().size()) {
    return std::nullopt;
  }
  int64_t span = 1;
  for (size_t i = descriptor.getVectorizedAxis().size(); i > 0; --i) {
    auto position = axisPosition(descriptor, descriptor.getVectorizedAxis()[i - 1]);
    if (failed(position)) {
      return std::nullopt;
    }
    auto extent = getLiteralStride(descriptor.getRepeats()[*position]);
    auto stride = useRealStrides ? getLiteralStride(descriptor.getStrides()[*position])
                                 : getLiteralStride(descriptor.getVectorizedStrides()[i - 1]);
    if (failed(extent) || failed(stride) || *extent <= 0 || *stride < 0) {
      return std::nullopt;
    }
    if (*extent == 1) {
      continue;
    }
    // 真实步长模式下，广播轴步长为 0 表示重读同一元素，不扩展逻辑跨度——跳过，
    // 不能落到下面的单调守卫（0 < span 会误判为不可判定）。lane 模式保持原判定。
    if (useRealStrides && *stride == 0) {
      continue;
    }
    if (*stride < span || *stride > (std::numeric_limits<int64_t>::max() - span) / (*extent - 1)) {
      return std::nullopt;
    }
    span += (*extent - 1) * *stride;
  }
  return span;
}

LocalViewCompatibility checkLocalDescriptorCompatibility(TensorDescAttr desc, TensorDescAttr reference, bool whole) {
  if (whole) {
    // Only the explicit minimal tensor contract may use GetSize. A partial
    // scheduled view must never silently fall back to the buffer capacity.
    if (!desc.getVectorizedAxis().empty() || !desc.getVectorizedStrides().empty() || !desc.getRepeats().empty()) {
      return LocalViewCompatibility::MissingInformation;
    }
    return LocalViewCompatibility::Compatible;
  }
  if (!hasUniqueAxes(desc.getAxis()) || !hasUniqueAxes(desc.getVectorizedAxis()) ||
      desc.getAxis().size() != desc.getRepeats().size() ||
      desc.getVectorizedAxis().size() != desc.getVectorizedStrides().size() || desc.getVectorizedAxis().empty()) {
    return LocalViewCompatibility::MissingInformation;
  }
  if (desc.getVectorizedAxis() != reference.getVectorizedAxis()) {
    return LocalViewCompatibility::UnsupportedShape;
  }
  for (int64_t axis : reference.getVectorizedAxis()) {
    auto a = axisPosition(desc, axis);
    auto b = axisPosition(reference, axis);
    if (failed(a) || failed(b) || *b >= reference.getRepeats().size()) {
      return LocalViewCompatibility::MissingInformation;
    }
  }
  return LocalViewCompatibility::Compatible;
}
}  // namespace

bool hasSameLocalLayout(Operation *op, unsigned inputIndex) {
  auto input = getOperandDescriptor(op, inputIndex);
  auto destination = getDestinationDescriptor(op);
  if (failed(input) || failed(destination) || !sameStrides(*input, *destination)) {
    return false;
  }
  // An input reused across outer schedule iterations cannot be overwritten.
  return input->getAxis() == destination->getAxis() &&
         llvm::equal(input->getRepeats(), destination->getRepeats(), provablyEqual);
}

LocalViewCompatibility checkLocalViewCompatibility(Operation *op, ArrayRef<TensorDescAttr> descriptors,
                                                   bool *wholeTensor) {
  if (!op || !hasCanonicalDescriptors(op) || descriptors.empty() ||
      llvm::any_of(descriptors, [](TensorDescAttr desc) { return !desc; })) {
    return LocalViewCompatibility::MissingInformation;
  }
  const auto reference = descriptors.back();
  const bool whole = reference.getVectorizedAxis().empty();
  for (TensorDescAttr desc : descriptors) {
    auto compatibility = checkLocalDescriptorCompatibility(desc, reference, whole);
    if (compatibility != LocalViewCompatibility::Compatible) {
      return compatibility;
    }
  }
  if (wholeTensor) {
    *wholeTensor = whole;
  }
  return LocalViewCompatibility::Compatible;
}

namespace {

LocalViewCompatibility collectLocalViewTensors(Operation *op, const OperandPartition &partition,
                                               ArrayRef<unsigned> scalarInputs, SmallVectorImpl<VectorTensor> &tensors,
                                               SmallVectorImpl<TensorDescAttr> &descriptors,
                                               SmallVectorImpl<Value> &values) {
  for (auto [index, input] : llvm::enumerate(partition.inputs(op))) {
    if (input.getType().isIntOrIndexOrFloat() || llvm::is_contained(scalarInputs, index)) {
      continue;
    }
    auto desc = getOperandDescriptor(op, index);
    if (failed(desc)) {
      return LocalViewCompatibility::MissingInformation;
    }
    tensors.push_back({VectorTensor::Side::Operand, static_cast<unsigned>(index), *desc});
    descriptors.push_back(*desc);
    values.push_back(input);
  }
  auto destination = getDestinationDescriptor(op);
  if (failed(destination)) {
    return LocalViewCompatibility::MissingInformation;
  }
  tensors.push_back({VectorTensor::Side::Destination, 0, *destination});
  descriptors.push_back(*destination);
  values.push_back(partition.destinations(op)[0]);
  return LocalViewCompatibility::Compatible;
}

}  // namespace

LocalViewCompatibility analyzeElementwiseLocalView(Operation *op, ArrayRef<unsigned> scalarInputs, bool compactTail,
                                                   ElementwiseLocalView &view) {
  if (!op) {
    return LocalViewCompatibility::MissingInformation;
  }
  auto partition = getOperandPartition(op);
  if (failed(partition) || partition->destinationCount != 1) {
    return LocalViewCompatibility::MissingInformation;
  }
  SmallVector<VectorTensor> tensors;
  SmallVector<TensorDescAttr> descriptors;
  SmallVector<Value> values;
  auto collected = collectLocalViewTensors(op, *partition, scalarInputs, tensors, descriptors, values);
  if (collected != LocalViewCompatibility::Compatible) {
    return collected;
  }
  bool whole = false;
  auto compatibility = checkLocalViewCompatibility(op, descriptors, &whole);
  if (compatibility != LocalViewCompatibility::Compatible) {
    return compatibility;
  }
  view.vectorPlan.reset();
  view.apiWindowSize = 1;
  view.physicalSpan = false;
  view.extentSource = ExtentSource::Nominal;
  if (whole) {
    for (Value value : values) {
      auto type = dyn_cast<ascendc::LocalTensorType>(value.getType());
      if (!type || !type.hasRank() || type.getRank() != 1) {
        return LocalViewCompatibility::UnsupportedShape;
      }
    }
    return LocalViewCompatibility::Compatible;
  }
  auto plan = collapseVectorizedAxes(op, tensors, compactTail);
  if (failed(plan)) {
    return LocalViewCompatibility::MissingInformation;
  }
  view.vectorPlan = std::move(*plan);
  auto func = op->getParentOfType<func::FuncOp>();
  view.extentSource = func && func->hasAttr(kAscGraphAttrName) ? ExtentSource::Actual : ExtentSource::Nominal;
  return LocalViewCompatibility::Compatible;
}

namespace {

// 找循环体内“写的就是源这个视图”、且支配 op 的最近一次 destination-style 写入者。
// 同一块存储的其它视图（另一段子区域、或无法证明覆盖的别名视图）都不算；没有 AscendC
// 视图的区间覆盖分析，保守按“未覆盖”处理。
Operation *FindLastWriterOfSourceView(Operation *op, scf::ForOp loop, Value value, const DominanceInfo &dominance) {
  Operation *lastWriter = nullptr;
  loop.getBody()->walk([&](Operation *candidate) {
    if (candidate == op) {
      return;
    }
    auto partition = getOperandPartition(candidate);
    if (failed(partition)) {
      return;
    }
    const bool writesSource =
        llvm::any_of(partition->destinations(candidate), [&](Value destination) { return destination == value; });
    if (!writesSource || !dominance.dominates(candidate, op)) {
      return;
    }
    if (lastWriter == nullptr || dominance.dominates(lastWriter, candidate)) {
      lastWriter = candidate;
    }
  });
  return lastWriter;
}

// 写入者的调度是否允许每轮都重算。`exec_condition` 是缓存型标记：只在部分迭代执行，
// 其余迭代沿用上一轮结果。主流水线里这类算子会先被 ExecConditionPass 包进 `scf.if`，
// 属性检查主要给 `afir.vector_func` 内下不插守卫的形态兜底。
bool WriterRunsEveryIteration(Operation *writer) {
  auto sched = writer->getAttrOfType<afir::ScheduleAttr>(kSchedAttrName);
  return !sched || sched.getExecCondition() == afir::ExecCondition::NoCache;
}

// 写入者所在区域是否是 op 的祖先区域（或同一区域）：这样它的执行次数不少于 op。
// 写入者嵌得比 op 更深时，支配关系已经把它排除了。
// 注意：多数形态下本条被支配关系蕴含（MLIR 跨区域支配会把 op 归一到写入者所在区域，归不
// 进去直接为假）。保留它是为覆盖 `enclosingOpOk` 那一支——写入者恰好是 op 的祖先 op 时
// `dominates` 也返回真，本条同样返回真。属冗余防御，不是独立判据。
bool WriterRegionEnclosesOp(Operation *op, scf::ForOp loop, Operation *writer) {
  for (Operation *ancestor = op->getParentOp(); ancestor != nullptr; ancestor = ancestor->getParentOp()) {
    if (ancestor == writer->getParentOp()) {
      return true;
    }
    if (ancestor == loop.getOperation()) {
      break;
    }
  }
  return false;
}

// 这个使用是否在读 value。destination-style 的 op 看 inputs；其余（入队、对源建子视图等）
// 没有 inputs 可查，任何 operand 出现 value 都按读处理。
bool IsReadOfValue(Operation *user, Value value) {
  auto partition = getOperandPartition(user);
  if (succeeded(partition)) {
    return llvm::is_contained(partition->inputs(user), value);
  }
  return llvm::is_contained(user->getOperands(), value);
}

// 同一轮里 op 之后是否还有读者：op 把结果写进与源相同的存储后，源的内容已经没了。
// 读者按支配关系判定——op 支配的任何使用都在 op 之后执行，嵌套循环、条件区域一并覆盖；
// 循环之后的读者依赖“分配器按活跃区间复用”这一外部不变量，此处不查。
// 已知限制：读者集合只来自源视图的 SSA 使用者。同存储的兄弟视图（另一个
// reinterpret_cast/subindex）在 op 之前建好、op 之后才读，或经队列（enque/deque）把同一
// 块存储交出后再读，都不会出现在 value.getUsers() 里。正确区分“读源那段字节”还是“读目的
// 那段字节”依赖 reuse_id/slot_count 的槽位语义（后续项 2），因此这里不做“同根即读者”的
// 粗判：真实 IR 里结果正是经队列交出、再用 reinterpret_cast 读的，粗判会把正常消费一并拒掉。
bool HasLaterReader(Operation *op, Operation *writer, Value value, const DominanceInfo &dominance) {
  for (Operation *user : value.getUsers()) {
    if (user == op || user == writer || !dominance.dominates(op, user)) {
      continue;
    }
    if (IsReadOfValue(user, value)) {
      return true;
    }
  }
  return false;
}

}  // namespace

// 广播源这个视图，在 op 所在的循环里是否每轮都被无条件重写。
// 判据看的是“往这个视图写数据的 op”（destination-style 的 writer），不是 SSA 视图
// （reinterpret / subindex）由谁定义：视图的位置与数据新鲜度无关。要求写入的就是源这个
// 视图本身、支配 op、所在区域包住 op、不带 `exec_condition`，且同一轮 op 之后没有别的
// 读者——各条边界的理由见上面各 helper 的注释。
bool isSourceViewRewrittenEachIteration(Operation *op, Value value) {
  if (!op || !value) {
    return false;
  }
  auto loop = op->getParentOfType<scf::ForOp>();
  if (!loop) {
    return false;
  }
  if (isa<BlockArgument>(value)) {
    // 块参数（函数入参、循环携带值）没有循环体内的写入者。
    return false;
  }
  DominanceInfo dominance(loop.getOperation());
  Operation *lastWriter = FindLastWriterOfSourceView(op, loop, value, dominance);
  if (lastWriter == nullptr || !WriterRunsEveryIteration(lastWriter)) {
    return false;
  }
  if (!WriterRegionEnclosesOp(op, loop, lastWriter)) {
    return false;
  }
  return !HasLaterReader(op, lastWriter, value, dominance);
}

namespace {

LocalViewCompatibility checkWholeTensorShapes(Operation *op, const OperandPartition &partition,
                                              ArrayRef<unsigned> scalarInputs) {
  // GetSize counts the whole destination; every tensor input must have the same shape.
  auto destinationType = cast<ascendc::LocalTensorType>(partition.destinations(op)[0].getType());
  for (auto [index, input] : llvm::enumerate(partition.inputs(op))) {
    if (input.getType().isIntOrIndexOrFloat() || llvm::is_contained(scalarInputs, index)) {
      continue;
    }
    if (cast<ascendc::LocalTensorType>(input.getType()).getShape() != destinationType.getShape()) {
      return LocalViewCompatibility::UnsupportedShape;
    }
  }
  return LocalViewCompatibility::Compatible;
}

LocalViewCompatibility checkLocalTensorAliasing(Value value, Value destinationValue, TensorDescAttr desc,
                                                TensorDescAttr destination, bool requireDistinctStorage = false);

LocalViewCompatibility collectCompatibleLocalTensors(Operation *op, const OperandPartition &partition,
                                                     const ElementwiseLocalView &view,
                                                     SmallVectorImpl<TensorDescAttr> &descriptors,
                                                     SmallVectorImpl<Value> &values, bool broadcastInline) {
  bool hasBroadcast = false;
  const auto destinationDesc = view.vectorPlan->tensors.back().descriptor;
  for (const auto &tensor : view.vectorPlan->tensors) {
    auto desc = tensor.descriptor;
    Value value = tensor.side == VectorTensor::Side::Destination ? partition.destinations(op)[tensor.index]
                                                                 : partition.inputs(op)[tensor.index];
    // RegBased inline broadcast repeats outer rows through zero strides; the
    // innermost vector axis must still be a common continuous API window.
    for (auto [lane, axis] : llvm::enumerate(destinationDesc.getVectorizedAxis())) {
      auto a = axisPosition(desc, axis);
      auto b = axisPosition(destinationDesc, axis);
      if (!provablyEqual(desc.getRepeats()[*a], destinationDesc.getRepeats()[*b])) {
        if (!broadcastInline || tensor.side == VectorTensor::Side::Destination ||
            lane + 1 == destinationDesc.getVectorizedAxis().size() || !provablyOne(desc.getRepeats()[*a]) ||
            !isProvenEqualToLiteral(desc.getVectorizedStrides()[lane], "0")) {
          return LocalViewCompatibility::UnsupportedShape;
        }
        hasBroadcast = true;
      }
    }
    // Match the full logical domain by axis identity, not by LocalTensor shape positions.
    bool sameDomain = desc.getAxis().size() == destinationDesc.getAxis().size();
    bool broadcastDomain = sameDomain && desc.getStrides().size() == desc.getAxis().size();
    for (int64_t axis : destinationDesc.getAxis()) {
      auto a = axisPosition(desc, axis);
      auto b = axisPosition(destinationDesc, axis);
      const bool equal = succeeded(a) && provablyEqual(desc.getRepeats()[*a], destinationDesc.getRepeats()[*b]);
      sameDomain &= equal;
      broadcastDomain &=
          equal || (succeeded(a) && *a < desc.getStrides().size() && provablyOne(desc.getRepeats()[*a]) &&
                    isProvenEqualToLiteral(desc.getStrides()[*a], "0"));
    }
    if (!sameDomain) {
      Value destination = partition.destinations(op)[0];
      // In a scheduled view, the loads realize the logical strides. An outer
      // broadcast with identical local vector lanes can reuse the loaded tile.
      const bool scheduledOuterBroadcast =
          !broadcastInline && op->hasAttr(kSchedAttrName) && broadcastDomain && sameStrides(desc, destinationDesc) &&
          (checkLocalTensorAliasing(value, destination, desc, destinationDesc,
                                    /*requireDistinctStorage=*/true) == LocalViewCompatibility::Compatible ||
           isSourceViewRewrittenEachIteration(op, value));
      if (tensor.side == VectorTensor::Side::Destination ||
          !(broadcastInline ? broadcastDomain
                            : scheduledOuterBroadcast ||
                                  afir::elementwise::sourceBroadcastsToDestination(op, value, destination))) {
        return LocalViewCompatibility::UnsupportedShape;
      }
    }
    descriptors.push_back(desc);
    values.push_back(value);
  }
  // Keep the broadcast registrations disjoint from ordinary tensor implementations.
  return broadcastInline && !hasBroadcast ? LocalViewCompatibility::UnsupportedShape
                                          : LocalViewCompatibility::Compatible;
}

FailureOr<int64_t> localShapeCapacityBytes(Value value) {
  auto type = dyn_cast<ascendc::LocalTensorType>(value.getType());
  if (!type || !type.hasStaticShape()) {
    return int64_t{-1};
  }
  int64_t capacity = (type.getElementTypeBitWidth() + 7) / 8;
  for (int64_t size : type.getShape()) {
    if (size <= 0 || capacity <= 0 || capacity > std::numeric_limits<int64_t>::max() / size) {
      return failure();
    }
    capacity *= size;
  }
  return capacity;
}

// Reinterpreted types retain logical shapes, not allocation sizes. Measure the
// backing storage in bytes, including subindex offsets; -1 denotes runtime size.
FailureOr<int64_t> localStorageCapacityBytes(Value value) {
  if (Value tied = getTiedDestination(value)) {
    return localStorageCapacityBytes(tied);
  }
  if (auto cast = value.getDefiningOp<ascendc::LocalTensorReinterpretCastOp>()) {
    return localStorageCapacityBytes(cast.getIn());
  }
  if (auto sub = value.getDefiningOp<ascendc::LocalTensorSubIndexOp>()) {
    auto capacity = localStorageCapacityBytes(sub.getTensor());
    if (failed(capacity)) {
      return failure();
    }
    APInt index;
    if (!matchPattern(sub.getIndex(), m_ConstantInt(&index))) {
      return int64_t{-1};
    }
    if (index.isNegative() || index.getActiveBits() > std::numeric_limits<int64_t>::digits) {
      return failure();
    }
    if (*capacity < 0) {
      return int64_t{-1};
    }
    auto type = cast<ascendc::LocalTensorType>(sub.getTensor().getType());
    int64_t elementBytes = (type.getElementTypeBitWidth() + 7) / 8;
    int64_t offset = index.getSExtValue();
    if (elementBytes == 0 || offset > *capacity / elementBytes) {
      return failure();
    }
    return *capacity - offset * elementBytes;
  }
  // At a storage origin, resource sizing overrides the logical tensor shape.
  // Peel views first so a marker on a reinterpret cannot hide a known bound.
  auto buffer = getBufferDescAttr(value);
  if (buffer && buffer.getSizeFromResource()) {
    return int64_t{-1};
  }
  return localShapeCapacityBytes(value);
}

LocalViewCompatibility checkLocalTensorCapacity(TensorDescAttr desc, Value value) {
  auto laneSpan = staticSpan(desc, /*useRealStrides=*/false);
  auto realSpan = staticSpan(desc, /*useRealStrides=*/true);
  const bool staticGeometry =
      llvm::all_of(desc.getVectorizedAxis(),
                   [&](int64_t axis) {
                     auto position = axisPosition(desc, axis);
                     return succeeded(position) && succeeded(getLiteralStride(desc.getRepeats()[*position]));
                   }) &&
      llvm::all_of(desc.getVectorizedStrides(), [](ExprAttr stride) { return succeeded(getLiteralStride(stride)); });
  if (staticGeometry && !laneSpan && !realSpan) {
    return LocalViewCompatibility::UnsupportedShape;
  }
  auto capacity = localStorageCapacityBytes(value);
  auto type = cast<ascendc::LocalTensorType>(value.getType());
  int64_t elementBytes = (type.getElementTypeBitWidth() + 7) / 8;
  // A known backing allocation is a hard bound, including subview offsets.
  // Runtime resource sizes remain governed by the allocation contract.
  auto requiredSpan = laneSpan ? laneSpan : realSpan;
  if (failed(capacity) || elementBytes == 0 ||
      (requiredSpan && *capacity >= 0 && *requiredSpan > *capacity / elementBytes)) {
    return LocalViewCompatibility::UnsupportedShape;
  }
  // ATT sizes this buffer from the vectorized geometry: `AlignToBlock(repeats * aligned stride *
  // dtype size)` per tensor, max over the tensors sharing the resource
  // (`common/ub_expr/asc_graph_ub_expr_builder.cpp:89`). Addressing uses the same
  // `vectorized_strides`, and `staticSpan`'s monotonicity guard (`:433` above) gives
  // `laneSpan <= count * outermost aligned stride` — exactly that per-tensor size — so the walk
  // never leaves the allocation. The shape product and the origin-format `strides` bound
  // neither, so no cap is synthesized here.
  return LocalViewCompatibility::Compatible;
}

LocalViewCompatibility checkLocalTensorAlignment(const ElementwiseLocalView &view, size_t tensorIndex,
                                                 ascendc::LocalTensorType type) {
  // Each API invocation starts on a data block. Merged inner axes do not
  // introduce new API starts and therefore need no separate alignment test.
  for (size_t i = 0; i + view.apiWindowSize < view.vectorPlan->segments.size(); ++i) {
    auto stride = view.vectorPlan->segments[i].strides[tensorIndex];
    // A broadcast row keeps the same aligned base on every iteration.
    if (isProvenEqualToLiteral(stride, "0")) {
      continue;
    }
    const auto bits = type.getElementType().getIntOrFloatBitWidth();
    if (bits == 0 || kDataBlockBits % bits != 0 ||
        !afir::ProveExpressionMultipleOf(stride.getValue().getValue(), kDataBlockBits / bits)) {
      return LocalViewCompatibility::UnsupportedShape;
    }
  }
  return LocalViewCompatibility::Compatible;
}

LocalViewCompatibility checkLocalTensorAliasing(Value value, Value destinationValue, TensorDescAttr desc,
                                                TensorDescAttr destination, bool requireDistinctStorage) {
  const auto sourceRoot = localStorageRoot(value);
  const auto destinationRoot = localStorageRoot(destinationValue);
  const auto sourceBuffer = getBufferDescAttr(value);
  const auto destinationBuffer = getBufferDescAttr(destinationValue);
  // TQue and TBuf IDs are allocated independently; q0 and b0 are distinct resources.
  const bool sharedStorage = value == destinationValue || (sourceRoot && sourceRoot == destinationRoot) ||
                             (sourceBuffer && destinationBuffer && sourceBuffer.getBufferId() >= 0 &&
                              sourceBuffer.getBufferId() == destinationBuffer.getBufferId() &&
                              isCanonicalQueueResource(sourceBuffer) == isCanonicalQueueResource(destinationBuffer) &&
                              sourceBuffer.getSpace() == destinationBuffer.getSpace());
  if (sharedStorage && (requireDistinctStorage || !sameStrides(desc, destination))) {
    return LocalViewCompatibility::UnsupportedShape;
  }
  return LocalViewCompatibility::Compatible;
}

// A mixed-width view has no common row pitch in elements: a 32-byte padded row
// holds a different number of elements for each width, so its strides never
// compare equal with the destination's and the whole-window branch of
// `selectLocalApiWindow` is unreachable for it.
bool hasMixedElementWidths(ArrayRef<Value> values, Type destinationType) {
  return llvm::any_of(values, [&](Value value) {
    auto type = dyn_cast<ascendc::LocalTensorType>(value.getType());
    return type && type.getElementType() != destinationType &&
           type.getElementType().getIntOrFloatBitWidth() != destinationType.getIntOrFloatBitWidth();
  });
}

bool allowsStridedElements(ArrayRef<Value> values, Type destinationType, StridedElementPolicy policy) {
  if (policy == StridedElementPolicy::Reject) {
    return false;
  }
  return policy == StridedElementPolicy::Allow || hasMixedElementWidths(values, destinationType);
}

LocalViewCompatibility selectLocalApiWindow(ArrayRef<Value> values, bool unequal, StridedElementPolicy stridedElements,
                                            ElementwiseLocalView &view) {
  if (!view.vectorPlan->segments.empty() && !llvm::all_of(view.vectorPlan->segments.back().strides, provablyOne)) {
    auto destinationType = cast<ascendc::LocalTensorType>(values.back().getType()).getElementType();
    const bool sameElementType = llvm::all_of(values, [&](Value value) {
      auto type = dyn_cast<ascendc::LocalTensorType>(value.getType());
      return type && type.getElementType() == destinationType;
    });
    if (!unequal && sameElementType) {
      // Legacy TensorActualSize computes the physical span, including padding.
      // Equal domains/strides and element types keep every valid lane aligned.
      // Scalars were excluded above; mixed-width and broadcast views cannot use this path.
      view.physicalSpan = true;
      view.apiWindowSize = view.vectorPlan->segments.size();
    } else if (allowsStridedElements(values, destinationType, stridedElements)) {
      // One element per API call. Each call then starts on a data block and uses
      // storage distinct from the destination; `checkLocalTensorAccesses` verifies
      // both for every tensor once `apiWindowSize` is zero.
      view.apiWindowSize = 0;
    } else {
      return LocalViewCompatibility::UnsupportedShape;
    }
  }
  return LocalViewCompatibility::Compatible;
}

LocalViewCompatibility checkLocalTensorAccesses(ArrayRef<TensorDescAttr> descriptors, ArrayRef<Value> values,
                                                bool unequal, const ElementwiseLocalView &view) {
  const auto destination = descriptors.back();
  for (auto [tensorIndex, value] : llvm::enumerate(values)) {
    auto desc = descriptors[tensorIndex];
    auto type = dyn_cast<ascendc::LocalTensorType>(value.getType());
    if (!type) {
      return LocalViewCompatibility::UnsupportedShape;
    }
    auto result = checkLocalTensorCapacity(desc, value);
    if (result != LocalViewCompatibility::Compatible) {
      return result;
    }
    if (unequal || view.apiWindowSize == 0) {
      result = checkLocalTensorAlignment(view, tensorIndex, type);
      if (result != LocalViewCompatibility::Compatible) {
        return result;
      }
      result = checkLocalTensorAliasing(value, values.back(), desc, destination);
      if (result != LocalViewCompatibility::Compatible) {
        return result;
      }
    }
  }
  return LocalViewCompatibility::Compatible;
}

}  // namespace

LocalViewCompatibility prepareElementwiseLocalView(Operation *op, ArrayRef<unsigned> scalarInputs, bool compactTail,
                                                   ElementwiseLocalView &view, StridedElementPolicy stridedElements,
                                                   bool broadcastInline) {
  auto result = analyzeElementwiseLocalView(op, scalarInputs, compactTail, view);
  if (result != LocalViewCompatibility::Compatible) {
    return result;
  }
  auto partition = getOperandPartition(op);
  SmallVector<TensorDescAttr> descriptors;
  SmallVector<Value> values;
  if (!view.vectorPlan) {
    return broadcastInline ? LocalViewCompatibility::UnsupportedShape
                           : checkWholeTensorShapes(op, *partition, scalarInputs);
  }
  result = collectCompatibleLocalTensors(op, *partition, view, descriptors, values, broadcastInline);
  if (result != LocalViewCompatibility::Compatible) {
    return result;
  }
  const auto destination = descriptors.back();
  const bool unequal = llvm::any_of(descriptors, [&](auto desc) { return !sameStrides(desc, destination); });
  result = selectLocalApiWindow(values, unequal, stridedElements, view);
  if (result != LocalViewCompatibility::Compatible) {
    return result;
  }
  return checkLocalTensorAccesses(descriptors, values, unequal, view);
}

LocalViewCompatibility checkElementwiseLocalViews(Operation *op, bool *wholeTensor,
                                                  StridedElementPolicy stridedElements) {
  ElementwiseLocalView view;
  auto result = prepareElementwiseLocalView(op, {}, false, view, stridedElements);
  if (result == LocalViewCompatibility::Compatible && wholeTensor) {
    *wholeTensor = !view.vectorPlan;
  }
  return result;
}

}  // namespace mlir::ascend::kernel::elementwise
