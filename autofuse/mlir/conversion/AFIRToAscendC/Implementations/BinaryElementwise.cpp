/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

//===- BinaryElementwise.cpp - AFIR binary elementwise lowering -*- C++ -*-===//
//
// 结构与 `UnaryElementwise.cpp` 一致：每个 AFIR 二元 op 在这里注册一到两个
// implementation，一个 implementation 由「建哪个 AscendC op」「属于哪张扩展 API 可用实现
// 表」「要不要 tmp buffer」三件独立的事确定。判据写在 `ElementwiseApiFamily.h`，一元和
// 二元共用同一份。
//
// 比一元路径多出来的只有「有两个输入」带来的两条检查：两个输入的元素类型要相同，两个
// 输入的形状要和目的地相同。
//
// 操作数用 `afir::getOperandPartition()` 切，不用位置下标。二元 op 当前的布局确实是
// `lhs, rhs, dst`，但那是 ODS 的 `AttrSizedOperandSegments` 算出来的结果，不是这里可以
// 直接假定的前提：多一块 tmp buffer，布局就变了。下标写死不会报错，只会把 tmp buffer
// 当成 rhs 算进去。
//
// 本文件的 stable id 与注释都不出现芯片名。
//
//===----------------------------------------------------------------------===//

#include "conversion/AFIRToAscendC/Implementations/BinaryElementwise.h"
#include "conversion/AFIRToAscendC/VectorizedLoops.h"
#include "target/Ascend/AscendTargetProfile.h"
#include "dialect/AFIR/Analysis/VectorSegmentation.h"

#include "conversion/AFIRToAscendC/AscendCAttributes.h"
#include "conversion/AFIRToAscendC/Implementations/ElementwiseApiFamily.h"
#include "conversion/AFIRToAscendC/Implementations/ElementwiseStockCalls.h"
#include "conversion/AFIRToAscendC/Implementations/ElementwiseLocalView.h"
#include "conversion/AFIRToAscendC/Implementations/Synchronization.h"
#include "dialect/AFIR/Support/SymbolicExpression.h"
#include "dialect/AFIR/IR/AFIR.h"
#include "dialect/AFIR/IR/AFIRElementwiseSupport.h"
#include "dialect/AFIR/IR/SymbolicBuilder.h"
#include "target/Ascend/Capability/CapabilityProvider.h"
#include "target/Ascend/Capability/ImplementationRegistry.h"
#include "target/Ascend/Capability/ImplementationSelection.h"

#include <memory>
#include <optional>
#include <utility>

#include "ascir/Dialect/Asc/IR/Asc.h"
#include "llvm/ADT/StringRef.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"
#include "mlir/Transforms/DialectConversion.h"

using namespace mlir::afir;

namespace mlir::ascend::kernel {
namespace {

using ascend::instruction::CapabilityReason;
using ascend::instruction::CapabilitySupport;
using ascend::instruction::ImplementationKey;
using ascend::instruction::ImplementationRegistry;
using ascend::instruction::PatternBuildContext;
using elementwise::ApiFamily;

// 一个 implementation 收哪几种元素类型。位的拼写在 `ElementwiseApiFamily.h`，这里只写
// 集合。
//
// 这是一张集合，不是几个能起名字的族。 原先想给反复出现的那几个集合各起一个名字，
// 接到第三个 op 就不成立了——`bitwise_and` 是 {ui8, i16, ui16, i32}，`floor_div` 的
// mem 侧是 {f16, f32}、reg 侧是 {f16, f32, i16, i32}，`remainder` 的 mem 侧是
// {f32, i32}。这些集合两两都不是包含关系，也没有共同的概念，起名字只是把集合又拼写
// 一遍。所以注册处直接写出那几种类型，看得见、也对得上 legacy 的 `REG_ASC_IR`——
// 每一处的取值都是从那里抄来的，不是推出来的。
//
// 同一个 AFIR op 的两个 implementation 可以收不同的集合（`floor_div` / `remainder` 都
// 是）。ODS 那一层写并集，这里各说各的一半。
using elementwise::isSupportedElementType;
using elementwise::kBF16;
using elementwise::kF16;
using elementwise::kF32;
using elementwise::kI16;
using elementwise::kI32;
using elementwise::kI64;
using elementwise::kI8;
using elementwise::kUI16;
using elementwise::kUI32;
using elementwise::kUI64;
using elementwise::kUI8;

constexpr unsigned kBinaryInputCount = 2;

// add / mul / maximum / minimum 收的那一组。它是唯一一个真的重复出现、也真的有个名字
// 的集合，所以留一个常量；其余的在注册处写全。
constexpr uint32_t kArithmeticElementTypes = kF16 | kF32 | kI16 | kI32;

// reg 侧的 `sub` / `floor_div`：legacy 在那一侧比 mem 多收 ui8 / ui16。两侧写成同一个
// 集合会把 mem 侧放宽到它供不出来的类型上，所以单开一个。
//
// bf16 不在这里，尽管 `sub` 的 reg 侧收它。 两个 op 在这一位上不一样：
// `ascir_op_lowering_matrix.csv` 里 `Sub` 的 `reg_dtypes` 有 bf16，`FloorDiv` 的没有。
// 2026-10-20 一度把 `| kBF16` 加在这个共用常量上，于是 `floor_div` 被静默放宽到一个 legacy
// 两侧都不供的类型——两份拷贝（这里和 ODS）同时错，所以「ODS == 注册处」那种等号判据照不
// 出来，是 `OdsElementTypesAgreeWithRegistrationsAndLegacy` 的判据二（ODS ⊆ legacy 两列并集）
// 抓到的。两个 op 不一致的位要写在各自的注册处，不要塞进共用常量。
// 例外：`floor_div` 的 reg 行不含这里的 ui8——`FloorDivExtend` 分派没有 uint8_t 分支
// （见注册处注释），所以它在自己的注册处单写集合，不用这个共用常量。
constexpr uint32_t kArithmeticRegElementTypes = kArithmeticElementTypes | kUI8 | kUI16;

// 比较族的元素类型集合（从注册函数里移出：该函数已超长，不再往里加行）。mem 侧 i64
// 仅接 tensor 形态，标量形态与 `lt` 的 tensor 形态不接——compare.h 的 int64 标量重载
// 只支持 EQ/NE，且调度的 tmp 容量未保证 TmpDupInt64 的写入空间；reg 侧收满可建模集合。
constexpr uint32_t kCompareMemElementTypes = kF16 | kF32 | kI32;
constexpr uint32_t kCompareMemI64TensorElementTypes = kCompareMemElementTypes | kI64;
// 第二波扩表（i8 / ui32 / ui64）后 reg 侧收满可建模集合；legacy reg 列还多一个 bool，
// 仍建模不出来。
constexpr uint32_t kCompareRegElementTypes =
    kF16 | kF32 | kI16 | kI32 | kUI8 | kUI16 | kBF16 | kI64 | kI8 | kUI32 | kUI64;
// `logical_and` / `logical_or` / `logical_xor` 两侧共用的元素类型表：mem 侧 `REG_ASC_IR`
// 的 `T1` 是这五个加 i64。reg 侧更宽，i8 / ui32 / ui64 在第二波扩表后建模并接入，
// 只剩 bool 仍建模不出来；reg 侧还多一个 ui16。
constexpr uint32_t kLogicalElementTypes = kUI8 | kI16 | kI32 | kF16 | kF32 | kI64;
constexpr uint32_t kLogicalRegElementTypes = kLogicalElementTypes | kUI16 | kBF16 | kI8 | kUI32 | kUI64;

// 调度分给这个节点的 tmp buffer 与选中的调用之间是什么关系。
//
// 原先这里是一位布尔，Sub / Div 把它顶成了三态。 那一位同时说了两件事：capability
// 收不收 tmp 操作数、建 target op 时传不传那个实参。两件事此前从来一致，直到 Sub / Div:
// legacy 的 `CalcBinaryApiTmpSize` 对它们的 tensor-tensor 形态也分了一块（32 字节），
// 而这条路生成的是标准的 `AscendC::Sub` / `AscendC::Div`，四个实参，没有这块的位置。
// 真正用它的是标量形态的 `Subs` / `Divs`。
//
// 这块 UB 不能装作不存在：bridge 已经把它挂上了 AFIR op（`node.tmp_buffers` 是调度的
// 答案，不是 bridge 的），capability 那边答「不要 tmp」会直接判成 unsupported。也不能
// 硬塞给调用——那是另一个重载，或者根本不存在。所以第三档是必要的，不是图省事。
enum class TmpBufferUse {
  // 调度不分，调用不收。
  None,
  // 调度分了，调用收——包装的签名里有这个形参（哪怕包装自己没用它，如
  // `BitwiseAndExtend`）。
  Passed,
  // 调度分了，调用不收。目前只有 mem 侧的 `sub` / `div` 落在这一档。
  Unused,
};

constexpr bool schedulerGivesTmpBuffer(TmpBufferUse use) {
  return use != TmpBufferUse::None;
}

constexpr bool callTakesTmpBuffer(TmpBufferUse use) {
  return use == TmpBufferUse::Passed;
}

// 哪些操作数可以是标量，三个取值与 ODS 上 `scalarOperand` 那三个字符串一一对应
// （Elementwise.td）——同一根轴只此一处说法，两边对不上时 `getTensorTypes` 当场判
// unsupported，不会静默。
//
//   `None` 两个都是 tile；`Rhs` 标量只能在右；`Any` 哪一边都可以，但恰好一个。
//
// `None` 与另外两档建的是不同的 AscendC op（`Add` / `Adds`）。**而 `Any` 的两个方向建
// 的是同一个 op、同一组实参**：矩阵上带 `swap(2nd)` 的 8 个 op 全是可交换的（理由与
// 出处写在 Elementwise.td 的 `scalarOperand` 上），legacy 的 `binary_api_call.cpp` 对它们
// 也是交换完生成同一个不带模板实参的 `Adds`。所以标量在左不是第二个 implementation，
// 只是生成时把有形状的那个操作数放到第一个实参上（`emissionOrder`）。
//
// 不可交换的标量形态（Div / Sub / TrueDiv 的 `is_scalar_latter`）今天一个都没接；等接的
// 时候它们要的是第二种调用形状，那才是新的一档。
enum class ScalarOperand {
  None,
  Rhs,
  Any,
};

// 结果元素类型与输入的关系。`Same` 是这条路上此前的全部；`Uint8Logical` 是
// `logical_and` / `logical_or`——结果恒为 `ui8`，与输入 dtype 无关。
//
// 与一元那条路的 `Uint8Predicate` 不是同一个东西，别合并。 谓词族（isnan 这一类）
// 的输入集合被那条判据自己钉死成浮点，于是它不看注册处给的集合；逻辑族的输入集合
// 两侧不同（mem 侧五个，reg 侧更宽），仍然要按 implementation 各说各的。所以这里
// 只接管「结果是什么」，输入照旧走 `elementTypes`。
//
// `SameOrF32ForI32` 是 `truediv`：结果 dtype 既不是「与输入相同」也不是一个常数，而是
// 逐行的——`{f16->f16, f32->f32, i32->f32}`。这一档只加了 i32 那一行，没有改成
// 一张 (输入, 结果) 对表：对表化要动全部 45 个注册点，是它自己的一件事。
// 与一元那条路同一个枚举，也与 ODS 的 `resultRule` 同一个：见
// `AFIRElementwiseSupport.h` 的 `ResultElementRule`。
using afir::elementwise::ResultElementRule;

struct BinaryElementwiseMapping {
  ApiFamily family = ApiFamily::Any;
  ScalarOperand scalarOperand = ScalarOperand::None;
  ResultElementRule resultElementType = ResultElementRule::Same;
  uint32_t elementTypes = kArithmeticElementTypes;
  // 选中的 API 要不要调用方给的 tmp buffer。唯一依据是 pattern 的模板实参，注册处由
  // 同一个实参同时决定这里和建 op 的实参个数。
  bool needsTmpBuffer = false;
  uint32_t resultIndex = 0;
  ascend::ExecutionSpec executionSpec{ascend::ProcessorType::AICore, ascend::AICoreUnit::Vector,
                                      ascend::ExecutionModel::SIMD, ascend::InstructionForm::MemoryBased};
  bool singletonBroadcast = false;
  bool broadcastInline = false;
};

// 两个输入 + 一个目的地的类型，按生成顺序取出来而不是按 AFIR 操作数顺序：`lhs`
// 恒是有形状的那一个（生成时的第一个输入实参），`rhs` 是第二个实参——tensor 形态下它
// 是第二块 tile，标量形态下它为空、类型在 `rhsElement` 里。
//
// 按生成顺序而不是操作数顺序，是为了让下游只有一套代码：capability 的形状 / 元素类型
// 判据、lowering 建 op 都不必知道标量落在哪一边，那件事只在 `emissionOrder` 一处分流。
struct BinaryTensorTypes {
  ascendc::LocalTensorType lhs;
  ascendc::LocalTensorType rhs;
  Type rhsElement;
  ascendc::LocalTensorType destination;
};

// AFIR 的两个输入下标，按生成顺序：`tile` 恒是有形状的那一个，放到第一个实参上。
// `std::nullopt` 表示实际操作数与本形态对不上——tensor 形态收到标量、标量形态收到两块
// tile、`Any` 收到两个标量，三种都在这里一次挡掉。
struct BinaryOperandOrder {
  unsigned tile;
  unsigned other;
};

std::optional<BinaryOperandOrder> emissionOrder(ScalarOperand form, bool lhsIsTile, bool rhsIsTile) {
  switch (form) {
    case ScalarOperand::None:
      return lhsIsTile && rhsIsTile ? std::optional<BinaryOperandOrder>({0U, 1U}) : std::nullopt;
    case ScalarOperand::Rhs:
      return lhsIsTile && !rhsIsTile ? std::optional<BinaryOperandOrder>({0U, 1U}) : std::nullopt;
    case ScalarOperand::Any:
      if (lhsIsTile != rhsIsTile) {
        return lhsIsTile ? std::optional<BinaryOperandOrder>({0U, 1U}) : std::optional<BinaryOperandOrder>({1U, 0U});
      }
      return std::nullopt;
  }
  return std::nullopt;
}

// A scalar API may consume a one-element UB tensor, but never a row/vector
// broadcast. Prove the logical extent from descriptors, not padded allocation size.
std::optional<unsigned> scalarTensorInput(Operation *op, ScalarOperand form) {
  if (form == ScalarOperand::None) {
    return std::nullopt;
  }
  auto partition = afir::getOperandPartition(op);
  if (failed(partition) || partition->inputCount != kBinaryInputCount || partition->destinationCount != 1) {
    return std::nullopt;
  }
  auto inputs = partition->inputs(op);
  if (!isa<ascendc::LocalTensorType>(inputs[0].getType()) || !isa<ascendc::LocalTensorType>(inputs[1].getType())) {
    return std::nullopt;
  }
  for (unsigned i = 0; i < kBinaryInputCount; ++i) {
    if ((form == ScalarOperand::Rhs && i == 0) || !elementwise::isSingletonTensorInput(op, i)) {
      continue;
    }
    return i;
  }
  return std::nullopt;
}

// The scalar/scalar overload in true_div.h computes one quotient and duplicates
// it. A singleton tensor plus an SSA scalar has the same semantics.
std::optional<unsigned> singletonTrueDivInput(Operation *op) {
  if (!isa<afir::TrueDivOp>(op)) {
    return std::nullopt;
  }
  auto partition = afir::getOperandPartition(op);
  if (failed(partition) || partition->inputCount != 2 || partition->destinationCount != 1) {
    return std::nullopt;
  }
  auto inputs = partition->inputs(op);
  auto destination = dyn_cast<ascendc::LocalTensorType>(partition->destinations(op)[0].getType());
  if (!destination) {
    return std::nullopt;
  }
  for (unsigned index = 0; index < 2; ++index) {
    auto type = dyn_cast<ascendc::LocalTensorType>(inputs[index].getType());
    if (type && inputs[1 - index].getType() == type.getElementType() &&
        isSupportedElementType(kF16 | kF32 | kI32, type.getElementType()) &&
        afir::elementwise::matchesResultElementRule(type.getElementType(), destination.getElementType(),
                                                    ResultElementRule::SameOrF32ForI32) &&
        elementwise::isSingletonTensorInput(op, index)) {
      return index;
    }
  }
  return std::nullopt;
}

std::optional<BinaryOperandOrder> binaryOperandOrder(Operation *op, ScalarOperand form) {
  auto partition = afir::getOperandPartition(op);
  if (failed(partition) || partition->inputCount != kBinaryInputCount) {
    return std::nullopt;
  }
  auto inputs = partition->inputs(op);
  auto scalar = scalarTensorInput(op, form);
  return emissionOrder(form, isa<ascendc::LocalTensorType>(inputs[0].getType()) && scalar != 0U,
                       isa<ascendc::LocalTensorType>(inputs[1].getType()) && scalar != 1U);
}

// `allowInPlaceAnalysis` 决定标量读同步事件走哪个来源：能力查询（可能发生在计算算子尚未
// 下降时）传 true，取 `scalarReadEvents` 的就地分析兜底；下降 pattern 的门禁传 false，只读
// `recordedScalarReadEvents` 的属性，与 `materializeScalarOperand` 真正下降时的来源一致——
// 否则门禁会在属性缺席、就地分析又非空时通过，而下降因属性读到空集合必然失败。
elementwise::LocalViewCompatibility checkBinaryLocalViews(Operation *op, ScalarOperand form, bool allowInPlaceAnalysis,
                                                          bool *wholeTensor = nullptr, bool broadcastInline = false) {
  auto scalar = scalarTensorInput(op, form);
  if (form != ScalarOperand::None) {
    if (auto singleton = singletonTrueDivInput(op)) {
      scalar = singleton;
    }
  }
  if (scalar) {
    auto partition = afir::getOperandPartition(op);
    SmallVector<ascendc::HardEvent> events =
        allowInPlaceAnalysis ? scalarReadEvents(op, *scalar) : recordedScalarReadEvents(op, *scalar);
    if (events.empty() || !findFunctionPipe(op)) {
      return elementwise::LocalViewCompatibility::MissingInformation;
    }
  }
  SmallVector<unsigned> scalars;
  if (scalar) {
    scalars.push_back(*scalar);
  }
  elementwise::ElementwiseLocalView view;
  // 最后一段带 stride 的视图只有异宽形态（如 `f32` 输入、`ui8` 掩码结果）才退到逐元素；同宽视图的
  // 约束不变。判据与理由见 `elementwise::StridedElementPolicy`。
  auto result = elementwise::prepareElementwiseLocalView(
      op, scalars, broadcastInline, view, elementwise::StridedElementPolicy::MixedWidthOnly, broadcastInline);
  if (result == elementwise::LocalViewCompatibility::Compatible && wholeTensor) {
    *wholeTensor = !view.vectorPlan;
  }
  return result;
}

// 结果类型不在这里比：`verifyBufferizedElementwise` 已经强制「结果类型 == 目的地类型」，
// 而目的地在下面逐条比过了。
FailureOr<BinaryTensorTypes> getTensorTypes(Operation *op, ScalarOperand scalarOperand) {
  FailureOr<afir::OperandPartition> partition = afir::getOperandPartition(op);
  if (failed(partition) || partition->inputCount != kBinaryInputCount || partition->destinationCount != 1) {
    return failure();
  }
  OperandRange inputs = partition->inputs(op);
  // 形态与实际操作数必须对上，三种走法一次挡掉（见 `emissionOrder`）：tensor 形态的
  // implementation 收到标量会建出一个参数对不上的 `Add`，标量形态收到 tile 会把整块当成
  // 一个值，而「两个都是标量」连一块 tile 都没有。
  const std::optional<BinaryOperandOrder> order = binaryOperandOrder(op, scalarOperand);
  if (!order) {
    return failure();
  }
  BinaryTensorTypes types;
  auto lhs = dyn_cast<ascendc::LocalTensorType>(inputs[order->tile].getType());
  auto destination = dyn_cast<ascendc::LocalTensorType>(partition->destinations(op)[0].getType());
  if (!lhs || !destination) {
    return failure();
  }
  const Type rhsType = inputs[order->other].getType();
  types.lhs = lhs;
  types.rhs = dyn_cast<ascendc::LocalTensorType>(rhsType);
  types.rhsElement = types.rhs ? types.rhs.getElementType() : rhsType;
  if (scalarTensorInput(op, scalarOperand)) {
    types.rhs = {};
  }
  types.destination = destination;
  return types;
}

// 两个输入与目的地的元素类型。两个输入之间恒等——legacy 两侧都把它们绑在同一个模板
// 形参上，与结果 dtype 是不是同一个无关。目的地按 `relation` 分：`Same` 跟着输入，
// `Uint8Logical` 恒为 `ui8`，`SameOrF32ForI32` 只有 i32 那一行出 f32。
bool areElementTypesSupported(ResultElementRule relation, uint32_t allowed, Type lhsElement, Type rhsElement,
                              Type destinationElement) {
  if (rhsElement != lhsElement || !isSupportedElementType(allowed, lhsElement)) {
    return false;
  }
  // 三档（同 dtype / 恒 ui8 / i32 出 f32）全部由共用的那一条规则回答，ODS 的结果推导读的
  // 也是它——分开写就会分开错，而错法是静默的。
  return afir::elementwise::matchesResultElementRule(lhsElement, destinationElement, relation);
}

class BinaryElementwiseCapabilityProvider final : public ascend::instruction::CapabilityProvider {
 public:
  explicit BinaryElementwiseCapabilityProvider(std::shared_ptr<const BinaryElementwiseMapping> mapping)
      : mapping_(std::move(mapping)) {}

  CapabilitySupport queryLowering(Operation *operation,
                                  const ascend::instruction::QueryContext &context) const override {
    if (!operation || !mapping_ || !elementwise::hasCanonicalDescriptors(operation)) {
      return CapabilitySupport::unsupported(CapabilityReason::MissingInformation);
    }
    ascend::FeatureState executionSupport = context.target.getExecutionSupport(mapping_->executionSpec);
    if (executionSupport == ascend::FeatureState::Unavailable) {
      return CapabilitySupport::unsupported(CapabilityReason::TargetFeatureUnavailable);
    }
    if (executionSupport == ascend::FeatureState::Unknown) {
      return CapabilitySupport::undetermined(CapabilityReason::TargetFeatureNotModeled);
    }
    if (singletonTrueDivInput(operation).has_value() != mapping_->singletonBroadcast) {
      return CapabilitySupport::unsupported(CapabilityReason::UnsupportedShape);
    }
    bool wholeTensor = true;
    const elementwise::LocalViewCompatibility compatibility = checkBinaryLocalViews(
        operation, mapping_->scalarOperand, /*allowInPlaceAnalysis=*/true, &wholeTensor, mapping_->broadcastInline);
    if (compatibility == elementwise::LocalViewCompatibility::UnsupportedShape) {
      return CapabilitySupport::unsupported(CapabilityReason::UnsupportedShape);
    }
    if (compatibility == elementwise::LocalViewCompatibility::MissingInformation) {
      return CapabilitySupport::unsupported(CapabilityReason::MissingInformation);
    }

    if (std::optional<CapabilitySupport> family = elementwise::checkApiFamily(mapping_->family, context)) {
      return *family;
    }
    if (std::optional<CapabilitySupport> tmpBuffer = elementwise::checkTmpBuffer(operation, mapping_->needsTmpBuffer)) {
      return *tmpBuffer;
    }

    return queryTensorContract(operation, wholeTensor);
  }

  CapabilitySupport queryTensorContract(Operation *operation, bool wholeTensor) const {
    const bool rhsIsTile = mapping_->scalarOperand == ScalarOperand::None;
    FailureOr<BinaryTensorTypes> types = getTensorTypes(operation, mapping_->scalarOperand);
    if (failed(types)) {
      return CapabilitySupport::unsupported(CapabilityReason::UnsupportedType);
    }
    // Only the minimal whole-tensor contract uses the buffer size as its count.
    if (wholeTensor &&
        !(types->lhs.hasRank() && types->lhs.getRank() == 1 && types->destination.hasRank() &&
          types->destination.getRank() == 1 && (!rhsIsTile || (types->rhs.hasRank() && types->rhs.getRank() == 1)))) {
      return CapabilitySupport::unsupported(CapabilityReason::UnsupportedShape);
    }
    if (!areElementTypesSupported(mapping_->resultElementType, mapping_->elementTypes, types->lhs.getElementType(),
                                  types->rhsElement, types->destination.getElementType())) {
      return CapabilitySupport::unsupported(CapabilityReason::UnsupportedType);
    }
    return CapabilitySupport::supported();
  }

  CapabilitySupport queryInplace(Operation *operation, const ascend::instruction::InplaceQuery &query,
                                 const ascend::instruction::QueryContext &context) const override {
    if (!operation || !mapping_ || query.outputResultIndex != mapping_->resultIndex) {
      return CapabilitySupport::unsupported(CapabilityReason::MissingInformation);
    }
    FailureOr<afir::OperandPartition> partition = afir::getOperandPartition(operation);
    if (failed(partition) || partition->inputCount != kBinaryInputCount || partition->destinationCount != 1) {
      return CapabilitySupport::unsupported(CapabilityReason::MissingInformation);
    }
    // 只有输入可以与结果重叠。目的地本来就是结果，拿它来问是问错了问题。
    if (query.inputOperandIndex >= partition->inputCount) {
      return CapabilitySupport::unsupported(CapabilityReason::MissingInformation);
    }
    // 标量操作数不是一块存储，谈不上「与目的地共用」。不挡的话这里会给出
    // `AliasConstraint{1, 0}`——声称一个编译期常量可以被写进去。
    if (!isa<ascendc::LocalTensorType>(partition->inputs(operation)[query.inputOperandIndex].getType())) {
      return CapabilitySupport::unsupported(CapabilityReason::UnsupportedType);
    }
    if (scalarTensorInput(operation, mapping_->scalarOperand) == query.inputOperandIndex) {
      return CapabilitySupport::unsupported(CapabilityReason::UnsupportedShape);
    }
    if (query.accessMode != ascend::instruction::AliasAccessMode::ReadWriteInput) {
      return CapabilitySupport::unsupported(CapabilityReason::UnsupportedType);
    }
    if (!elementwise::hasSameLocalLayout(operation, query.inputOperandIndex)) {
      return CapabilitySupport::unsupported(CapabilityReason::UnsupportedShape);
    }
    CapabilitySupport lowering = queryLowering(operation, context);
    if (lowering.getState() != ascend::instruction::SupportState::Supported) {
      return lowering;
    }
    llvm::SmallVector<ascend::instruction::CapabilityConstraint, 4> constraints;
    constraints.emplace_back(
        ascend::instruction::AliasConstraint{query.inputOperandIndex, query.outputResultIndex, query.accessMode});
    return CapabilitySupport::supported(std::move(constraints));
  }

  CapabilitySupport queryScalarInput(Operation *, const ascend::instruction::ScalarInputQuery &,
                                     const ascend::instruction::QueryContext &) const override {
    // tensor-tensor 形态没有标量操作数映射；标量变体是另一组 implementation。
    return CapabilitySupport::unsupported(CapabilityReason::UnsupportedType);
  }

  CapabilitySupport queryBroadcastInline(Operation *operation, const ascend::instruction::BroadcastInlineQuery &,
                                         const ascend::instruction::QueryContext &context) const override {
    if (mapping_->broadcastInline) {
      return queryLowering(operation, context);
    }
    // This lowering requires all tensor operands and the result to have the same shape.  AFIR's
    // broadcast semantics do not imply that this particular AscendC implementation supports inline broadcast.
    return CapabilitySupport::unsupported(CapabilityReason::UnsupportedShape);
  }

 private:
  std::shared_ptr<const BinaryElementwiseMapping> mapping_;
};

// 施加过调度偏移之后的两个输入 tile、目的地 tile 与元素个数。
struct BinaryOperandTiles {
  Value lhs;
  Value rhs;
  Value destination;
  Value count;
};

template <typename SourceOp>
LogicalResult checkConversionLocalViews(SourceOp op, ScalarOperand form, bool broadcastInline = false) {
  const elementwise::LocalViewCompatibility compatibility =
      checkBinaryLocalViews(op, form, /*allowInPlaceAnalysis=*/false, nullptr, broadcastInline);
  if (compatibility != elementwise::LocalViewCompatibility::Compatible) {
    return failure();
  }
  return success();
}

template <typename SourceOp>
FailureOr<std::optional<unsigned>> materializeScalarOperand(SourceOp op, Value (&operands)[kBinaryInputCount],
                                                            ConversionPatternRewriter &rewriter, ScalarOperand form) {
  auto scalarIndex = scalarTensorInput(op, form);
  if (!scalarIndex) {
    return scalarIndex;
  }
  auto scalar = materializeScalarRead(op, operands[*scalarIndex], recordedScalarReadEvents(op, *scalarIndex), rewriter);
  if (failed(scalar)) {
    return failure();
  }
  operands[*scalarIndex] = *scalar;
  return scalarIndex;
}

FailureOr<Value> applyBinaryVectorizedWindow(BinaryOperandTiles &tiles, const afir::VectorPlan &segments,
                                             const VectorizedWindow &window, BinaryOperandOrder order) {
  if (window.tiles.size() != segments.tensors.size() || window.extents.size() != 1) {
    return failure();
  }
  for (auto [tensor, tile] : llvm::zip(segments.tensors, window.tiles)) {
    if (tensor.side == afir::VectorTensor::Side::Destination) {
      tiles.destination = tile;
      continue;
    }
    // 原始下标对回重排后的位置。
    if (tensor.index == order.tile) {
      tiles.lhs = tile;
    } else if (tensor.index == order.other) {
      tiles.rhs = tile;
    } else {
      return failure();
    }
  }
  return window.extents.front();
}

// `order` 是 `emissionOrder` 算出来的那一份，由调用方传进来——pattern 已经为了校验形态
// 算过一次，这里再算一遍就是第二份编码。
template <typename SourceOp, typename OpAdaptor>
FailureOr<BinaryOperandTiles> materializeOperandTiles(SourceOp op, OpAdaptor adaptor, BinaryOperandOrder order,
                                                      ConversionPatternRewriter &rewriter, ScalarOperand form,
                                                      bool compactTail, bool broadcastInline = false) {
  Value operands[kBinaryInputCount] = {adaptor.getLhs(), adaptor.getRhs()};
  FailureOr<std::optional<unsigned>> scalarIndex = materializeScalarOperand(op, operands, rewriter, form);
  if (failed(scalarIndex)) {
    return failure();
  }
  BinaryOperandTiles tiles;
  tiles.lhs = operands[order.tile];
  tiles.rhs = operands[order.other];
  tiles.destination = adaptor.getDestination();
  SmallVector<unsigned> scalarIndices;
  if (*scalarIndex) {
    scalarIndices.push_back(**scalarIndex);
  }
  elementwise::ElementwiseLocalView view;
  if (elementwise::prepareElementwiseLocalView(op, scalarIndices, compactTail, view,
                                               elementwise::StridedElementPolicy::MixedWidthOnly,
                                               broadcastInline) != elementwise::LocalViewCompatibility::Compatible) {
    return failure();
  }
  if (!view.vectorPlan) {
    tiles.count = rewriter.create<ascendc::LocalTensorGetSizeOp>(op.getLoc(), rewriter.getI32Type(), tiles.destination);
    return tiles;
  }
  const auto &segments = view.vectorPlan;
  FailureOr<SmallVector<Value>> ordered = orderTilesForPlan(*segments, operands, tiles.destination);
  if (failed(ordered)) {
    return failure();
  }
  FailureOr<VectorizedWindow> window = materializeVectorizedSegments(op, rewriter, *segments, view.extentSource,
                                                                     *ordered, view.apiWindowSize, view.physicalSpan);
  if (failed(window)) {
    return failure();
  }
  FailureOr<Value> count = applyBinaryVectorizedWindow(tiles, *segments, *window, order);
  if (failed(count)) {
    return failure();
  }
  tiles.count = *count;
  return tiles;
}

template <typename SourceOp, typename TargetOp, ScalarOperand Scalar, TmpBufferUse Tmp>
class BinaryElementwiseConversionPattern final : public OpConversionPattern<SourceOp> {
 public:
  using OpAdaptor = typename SourceOp::Adaptor;

  BinaryElementwiseConversionPattern(TypeConverter &typeConverter, MLIRContext *context, ImplementationKey key,
                                     std::shared_ptr<const BinaryElementwiseMapping> mapping, bool compactTail)
      : OpConversionPattern<SourceOp>(typeConverter, context),
        key_(std::move(key)),
        mapping_(std::move(mapping)),
        compactTail_(compactTail) {}

  LogicalResult matchAndRewrite(SourceOp op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    FailureOr<ImplementationKey> selected = ascend::instruction::getSelectedImplementation(op);
    if (failed(selected) || *selected != key_) {
      return rewriter.notifyMatchFailure(op, "another Ascend implementation was selected");
    }
    if (!adaptor.getDestination()) {
      return rewriter.notifyMatchFailure(op, "buffer-form binary elementwise op requires a destination");
    }
    // 两个输入的实际形态必须与本 pattern 注册的形态一致，并且生成顺序由同一个函数算——
    // capability 那边走的是 `getTensorTypes`，它查的是同一个 `emissionOrder`。走到这里
    // 对不上说明注册写反了：`Scalar` 与建 op 的实参类型不像 `Tmp` 那样由编译器兜住，
    // 两个输入都是一个 `Value`。
    const std::optional<BinaryOperandOrder> order = binaryOperandOrder(op, Scalar);
    if (!order) {
      return rewriter.notifyMatchFailure(op, "the selected implementation expects a different operand form");
    }
    if (failed(checkConversionLocalViews(op, mapping_->scalarOperand, mapping_->broadcastInline))) {
      return rewriter.notifyMatchFailure(op, "incompatible elementwise local views");
    }

    FailureOr<BinaryOperandTiles> tiles = materializeOperandTiles(
        op, adaptor, *order, rewriter, mapping_->scalarOperand, compactTail_, mapping_->broadcastInline);
    if (failed(tiles)) {
      return rewriter.notifyMatchFailure(op, "cannot build a supported AFIR elementwise plan");
    }

    // 这一条对 `Passed` 和 `Unused` 都要查：`Unused` 那档调用虽然不收这块，但调度分了
    // 它，缺了就说明拿到的不是这个 implementation 算过的那张图。
    if constexpr (schedulerGivesTmpBuffer(Tmp)) {
      if (!adaptor.getTmpBuffer()) {
        return rewriter.notifyMatchFailure(op, "the selected implementation expects a tmp buffer operand");
      }
    }
    Operation *targetOp = nullptr;
    if constexpr (callTakesTmpBuffer(Tmp)) {
      targetOp = rewriter.create<TargetOp>(op.getLoc(), tiles->destination, tiles->lhs, tiles->rhs,
                                           adaptor.getTmpBuffer(), tiles->count);
    } else {
      targetOp = rewriter.create<TargetOp>(op.getLoc(), tiles->destination, tiles->lhs, tiles->rhs, tiles->count);
    }
    if (failed(setExecutionSpec(targetOp, mapping_->executionSpec))) {
      return rewriter.notifyMatchFailure(op, "invalid AscendC execution spec mapping");
    }
    rewriter.replaceOp(op, adaptor.getDestination());
    return success();
  }

 private:
  ImplementationKey key_;
  std::shared_ptr<const BinaryElementwiseMapping> mapping_;
  bool compactTail_;
};

// 标量形态里方向要生成的那一类：`sub` / `div` / `truediv`。
//
// 与上面那个 pattern 只差一件事：建 op 时多带一个 `isScalarLatter`。它不是新算的——
// `emissionOrder` 已经把「有形状的那个是哪一个操作数」算出来了，`order->tile == 0` 就是
// 「标量在右」。所以方向只有一处编码，与 capability 查的是同一份。
//
// 为什么这一类要生成方向、可交换的那 8 个不用：legacy 的 `binary_api_call.cpp` /
// `truediv_api_call.cpp` 把方向编码成 `IS_SCALAR_LATTER` 这个 bool 模板实参
// （`Subs<T, false>` = 标量在左），因为 `a - s` 与 `s - a` 不是同一个结果；`Adds` 那一类
// 交换完生成的是逐字相同的调用。详见 `Elementwise.td` 的 `scalarOperand` 那段。
template <typename SourceOp, typename TargetOp, TmpBufferUse Tmp>
class BinaryScalarDirectionConversionPattern final : public OpConversionPattern<SourceOp> {
 public:
  using OpAdaptor = typename SourceOp::Adaptor;

  BinaryScalarDirectionConversionPattern(TypeConverter &typeConverter, MLIRContext *context, ImplementationKey key,
                                         std::shared_ptr<const BinaryElementwiseMapping> mapping, bool compactTail)
      : OpConversionPattern<SourceOp>(typeConverter, context),
        key_(std::move(key)),
        mapping_(std::move(mapping)),
        compactTail_(compactTail) {}

  LogicalResult matchAndRewrite(SourceOp op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    FailureOr<ImplementationKey> selected = ascend::instruction::getSelectedImplementation(op);
    if (failed(selected) || *selected != key_) {
      return rewriter.notifyMatchFailure(op, "another Ascend implementation was selected");
    }
    if (!adaptor.getDestination()) {
      return rewriter.notifyMatchFailure(op, "buffer-form binary elementwise op requires a destination");
    }
    if (auto singleton = singletonTrueDivInput(op)) {
      return rewriteSingletonBroadcast(op, adaptor, *singleton, rewriter);
    }
    const std::optional<BinaryOperandOrder> order = binaryOperandOrder(op, ScalarOperand::Any);
    if (!order) {
      return rewriter.notifyMatchFailure(op, "the selected implementation expects one tile and one scalar");
    }

    FailureOr<BinaryOperandTiles> tiles =
        materializeOperandTiles(op, adaptor, *order, rewriter, mapping_->scalarOperand, compactTail_);
    if (failed(tiles)) {
      return rewriter.notifyMatchFailure(op, "cannot build a supported AFIR elementwise plan");
    }
    if constexpr (schedulerGivesTmpBuffer(Tmp)) {
      if (!adaptor.getTmpBuffer()) {
        return rewriter.notifyMatchFailure(op, "the selected implementation expects a tmp buffer operand");
      }
    }

    // `tile` 是 AFIR 的哪个操作数，直接就是方向：0 = 标量在右 = `IS_SCALAR_LATTER` 为真。
    const bool isScalarLatter = order->tile == 0U;
    Operation *targetOp = nullptr;
    if constexpr (callTakesTmpBuffer(Tmp)) {
      targetOp = rewriter.create<TargetOp>(op.getLoc(), tiles->destination, tiles->lhs, tiles->rhs,
                                           adaptor.getTmpBuffer(), tiles->count, isScalarLatter);
    } else {
      targetOp = rewriter.create<TargetOp>(op.getLoc(), tiles->destination, tiles->lhs, tiles->rhs, tiles->count,
                                           isScalarLatter);
    }
    if (failed(setExecutionSpec(targetOp, mapping_->executionSpec))) {
      return rewriter.notifyMatchFailure(op, "invalid AscendC execution spec mapping");
    }
    rewriter.replaceOp(op, adaptor.getDestination());
    return success();
  }

 private:
  Value materializeSingletonQuotient(Location location, MutableArrayRef<Value> operands,
                                     ConversionPatternRewriter &rewriter) const {
    Type inputType = operands[0].getType();
    for (Value &operand : operands) {
      if (inputType.isInteger(32)) {
        operand = rewriter.create<arith::SIToFPOp>(location, rewriter.getF32Type(), operand);
      } else if (inputType.isF16()) {
        operand = rewriter.create<arith::ExtFOp>(location, rewriter.getF32Type(), operand);
      }
    }
    Value quotient = rewriter.create<arith::DivFOp>(location, operands[0], operands[1]);
    if (inputType.isF16()) {
      quotient = rewriter.create<arith::TruncFOp>(location, inputType, quotient);
    }
    return quotient;
  }

  LogicalResult rewriteSingletonBroadcast(SourceOp op, OpAdaptor adaptor, unsigned singleton,
                                          ConversionPatternRewriter &rewriter) const {
    elementwise::ElementwiseLocalView view;
    if (elementwise::prepareElementwiseLocalView(op, {singleton}, compactTail_, view) !=
            elementwise::LocalViewCompatibility::Compatible ||
        !view.vectorPlan) {
      return failure();
    }
    Value operands[] = {adaptor.getLhs(), adaptor.getRhs()};
    // Capture the source before any output write, including when storage is shared.
    auto scalar = materializeScalarRead(op, operands[singleton], recordedScalarReadEvents(op, singleton), rewriter);
    if (failed(scalar)) {
      return failure();
    }
    operands[singleton] = *scalar;
    Value quotient = materializeSingletonQuotient(op.getLoc(), operands, rewriter);
    auto ordered = orderTilesForPlan(*view.vectorPlan, operands, adaptor.getDestination());
    if (failed(ordered)) {
      return failure();
    }
    auto window = materializeVectorizedSegments(op, rewriter, *view.vectorPlan, view.extentSource, *ordered,
                                                /*apiWindowSize=*/1);
    if (failed(window) || window->tiles.size() != 1 || window->extents.size() != 1) {
      return failure();
    }
    auto duplicate =
        rewriter.create<ascendc::DuplicateL2Op>(op.getLoc(), window->tiles.front(), quotient, window->extents.front());
    if (failed(setExecutionSpec(duplicate, mapping_->executionSpec))) {
      return failure();
    }
    rewriter.replaceOp(op, adaptor.getDestination());
    return success();
  }

  ImplementationKey key_;
  std::shared_ptr<const BinaryElementwiseMapping> mapping_;
  bool compactTail_;
};

// 标量形态里按 AFIR 原次序生成的那一类：目前只有 `afir.pow`。
//
// 与上面两个 pattern 的分别就在这一件事上。`Adds` 那一类与 `Subs` 那一类生成的调用都
// 把有形状的操作数放在第一个输入位——前者因为可交换，后者因为方向由模板实参说。而 `Pow`
// 的可用实现是同名重载：`pow.h` / `pow_reg_base.h` 各有四个 `Pow`，(t,t) / (t,s) / (s,t) /
// (s,s)，`Power` 在哪个位置上收标量由 C++ 重载决议挑。legacy 的 `PowApiCall` 因此逐个位置
// 原样打印，一次都不交换——`x ^ s` 与 `s ^ x` 靠实参位置区分，没有模板实参可以承载方向。
//
// 所以这里 `emissionOrder` 只用来校验形态并找出哪个是 tile（count 与块内偏移要它），
// 生成用的是 AFIR 的原次序 `{0, 1}`。两件事分开：一件是「这张图合不合这个 implementation」，
// 一件是「实参怎么排」，在 `Adds` / `Subs` 两类里恰好是同一个答案，在这里不是。
template <typename SourceOp, typename TargetOp, TmpBufferUse Tmp>
class BinaryScalarInPlaceConversionPattern final : public OpConversionPattern<SourceOp> {
 public:
  using OpAdaptor = typename SourceOp::Adaptor;

  BinaryScalarInPlaceConversionPattern(TypeConverter &typeConverter, MLIRContext *context, ImplementationKey key,
                                       std::shared_ptr<const BinaryElementwiseMapping> mapping, bool compactTail)
      : OpConversionPattern<SourceOp>(typeConverter, context),
        key_(std::move(key)),
        mapping_(std::move(mapping)),
        compactTail_(compactTail) {}

  LogicalResult matchAndRewrite(SourceOp op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    FailureOr<ImplementationKey> selected = ascend::instruction::getSelectedImplementation(op);
    if (failed(selected) || *selected != key_) {
      return rewriter.notifyMatchFailure(op, "another Ascend implementation was selected");
    }
    if (!adaptor.getDestination()) {
      return rewriter.notifyMatchFailure(op, "buffer-form binary elementwise op requires a destination");
    }
    if (!binaryOperandOrder(op, ScalarOperand::Any)) {
      return rewriter.notifyMatchFailure(op, "the selected implementation expects one tile and one scalar");
    }

    // **发射次序是 AFIR 的原次序**，不是 `emissionOrder` 算出来的那一份。
    FailureOr<BinaryOperandTiles> tiles = materializeOperandTiles(op, adaptor, BinaryOperandOrder{0U, 1U}, rewriter,
                                                                  mapping_->scalarOperand, compactTail_);
    if (failed(tiles)) {
      return rewriter.notifyMatchFailure(op, "cannot build a supported AFIR elementwise plan");
    }
    if constexpr (schedulerGivesTmpBuffer(Tmp)) {
      if (!adaptor.getTmpBuffer()) {
        return rewriter.notifyMatchFailure(op, "the selected implementation expects a tmp buffer operand");
      }
    }
    Operation *targetOp = nullptr;
    if constexpr (callTakesTmpBuffer(Tmp)) {
      targetOp = rewriter.create<TargetOp>(op.getLoc(), tiles->destination, tiles->lhs, tiles->rhs,
                                           adaptor.getTmpBuffer(), tiles->count);
    } else {
      targetOp = rewriter.create<TargetOp>(op.getLoc(), tiles->destination, tiles->lhs, tiles->rhs, tiles->count);
    }
    if (failed(setExecutionSpec(targetOp, mapping_->executionSpec))) {
      return rewriter.notifyMatchFailure(op, "invalid AscendC execution spec mapping");
    }
    rewriter.replaceOp(op, adaptor.getDestination());
    return success();
  }

 private:
  ImplementationKey key_;
  std::shared_ptr<const BinaryElementwiseMapping> mapping_;
  bool compactTail_;
};

// 二元 + 一个由 ODS 属性来的实参 + 一块 tmp buffer。目前只有 `afir.axpy` 是这个
// 形状：生成的调用是 `AxpyExtend(dst, x1, x2, alpha, tmp, count)`，而 alpha 在 AFIR
// 上是属性不是操作数——它不参与三段划分，也不占一块缓冲。
//
// 常量恒建 f32，不跟 tile 的元素类型走。 包装的形参是 `const float alpha`（不是
// `const T&`），legacy 打的也是 `(float)0.800000`。这与一元那条路的
// `UnaryScalarAttrConversionPattern` **恰好相反**：`LeakyRelu` 的形参是 `const T&`，
// 给 f16 的 tile 配 f32 常量会让 T 同时推成 half 和 float。照抄那一段就会在这里错，
// 而且错得没有任何一层会报——`AxpyExtend` 的 `T` 由两个 tile 定死，alpha 是独立的
// 隐式转换，f16 常量照样编得过、只是多一次舍入。
//
// tmp buffer 这里恒收：`CalcAxpyTmpSize` 两个 dtype 分支都分一块，签名里也都有那个
// 形参。所以没有 `TmpBufferUse` 那根轴——这个形状只有一种取值。
template <typename SourceOp, typename TargetOp>
class BinaryScalarAttrConversionPattern final : public OpConversionPattern<SourceOp> {
 public:
  using OpAdaptor = typename SourceOp::Adaptor;

  BinaryScalarAttrConversionPattern(TypeConverter &typeConverter, MLIRContext *context, ImplementationKey key,
                                    std::shared_ptr<const BinaryElementwiseMapping> mapping, bool compactTail)
      : OpConversionPattern<SourceOp>(typeConverter, context),
        key_(std::move(key)),
        mapping_(std::move(mapping)),
        compactTail_(compactTail) {}

  LogicalResult matchAndRewrite(SourceOp op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    FailureOr<ImplementationKey> selected = ascend::instruction::getSelectedImplementation(op);
    if (failed(selected) || *selected != key_) {
      return rewriter.notifyMatchFailure(op, "another Ascend implementation was selected");
    }
    if (!adaptor.getDestination()) {
      return rewriter.notifyMatchFailure(op, "buffer-form binary elementwise op requires a destination");
    }
    if (!isa<ascendc::LocalTensorType>(adaptor.getRhs().getType())) {
      return rewriter.notifyMatchFailure(op, "the selected implementation expects a tile right operand");
    }
    if (!adaptor.getTmpBuffer()) {
      return rewriter.notifyMatchFailure(op, "the selected API requires a tmp buffer operand");
    }

    // Axpy 两个输入都是 tile，没有标量形态（`scalarOperand` 是 `"none"`）——生成顺序
    // 恒是 `{0, 1}`。
    FailureOr<BinaryOperandTiles> tiles = materializeOperandTiles(op, adaptor, BinaryOperandOrder{0U, 1U}, rewriter,
                                                                  mapping_->scalarOperand, compactTail_);
    if (failed(tiles)) {
      return rewriter.notifyMatchFailure(op, "cannot build a supported AFIR elementwise plan");
    }

    Value alpha = rewriter.create<arith::ConstantOp>(op.getLoc(), rewriter.getF32Type(), op.getAlphaAttr());
    Operation *targetOp = rewriter.create<TargetOp>(op.getLoc(), tiles->destination, tiles->lhs, tiles->rhs, alpha,
                                                    adaptor.getTmpBuffer(), tiles->count);
    if (failed(setExecutionSpec(targetOp, mapping_->executionSpec))) {
      return rewriter.notifyMatchFailure(op, "invalid AscendC execution spec mapping");
    }
    rewriter.replaceOp(op, adaptor.getDestination());
    return success();
  }

 private:
  ImplementationKey key_;
  std::shared_ptr<const BinaryElementwiseMapping> mapping_;
  bool compactTail_;
};

// 比较族。与 `BinaryElementwiseConversionPattern` 的差别全在建 op 那一行，两处：
//
//   - 多一个 `CMPMODE` 实参，它由是哪个 AFIR op 定死（`afir.eq` → `CMPMODE::EQ`），
//     不从 IR 上读——AFIR 这一层没有这个属性，六个 op 就是六个 op。所以它是模板实参：
//     注册处写错了当场编不过，而写成 mapping 字段的话只会生成一条比错的调用。
//   - mem 侧的 tmp buffer 排在 count 之后（`CompareExtend(dst, s0, s1, mode, size,
//     tmp)`），与这条路上其余包装相反。次序落在 ODS 的 `arguments` 上，这里照它写。
//
// `Rhs` 与 `Tmp` 两根轴照旧：标量形态建的是 `CompareScalarExtend`（另一个 TargetOp，
// 实参位置相同），reg 侧一块 tmp 都不收但调度照分——`TmpBufferUse::Unused`。
template <typename SourceOp, typename TargetOp, ascendc::CMPMODE Mode, ScalarOperand Scalar, TmpBufferUse Tmp>
class CompareConversionPattern final : public OpConversionPattern<SourceOp> {
 public:
  using OpAdaptor = typename SourceOp::Adaptor;

  CompareConversionPattern(TypeConverter &typeConverter, MLIRContext *context, ImplementationKey key,
                           std::shared_ptr<const BinaryElementwiseMapping> mapping, bool compactTail)
      : OpConversionPattern<SourceOp>(typeConverter, context),
        key_(std::move(key)),
        mapping_(std::move(mapping)),
        compactTail_(compactTail) {}

  LogicalResult matchAndRewrite(SourceOp op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    FailureOr<ImplementationKey> selected = ascend::instruction::getSelectedImplementation(op);
    if (failed(selected) || *selected != key_) {
      return rewriter.notifyMatchFailure(op, "another Ascend implementation was selected");
    }
    if (!adaptor.getDestination()) {
      return rewriter.notifyMatchFailure(op, "buffer-form binary elementwise op requires a destination");
    }
    // 与通用 pattern 同一条判据、同一个 `emissionOrder`。`eq` / `ne` 走 `Any`，标量在
    // 哪一边都生成同一个 `CompareExtend`——`EQ` / `NE` 可交换；`lt` / `le` / `gt` / `ge`
    // 注册的是 `Rhs`，标量在左这里就不成立。
    const std::optional<BinaryOperandOrder> order = binaryOperandOrder(op, Scalar);
    if (!order) {
      return rewriter.notifyMatchFailure(op, "the selected implementation expects a different operand form");
    }
    if constexpr (schedulerGivesTmpBuffer(Tmp)) {
      if (!adaptor.getTmpBuffer()) {
        return rewriter.notifyMatchFailure(op, "the selected implementation expects a tmp buffer operand");
      }
    }

    FailureOr<BinaryOperandTiles> tiles =
        materializeOperandTiles(op, adaptor, *order, rewriter, mapping_->scalarOperand, compactTail_);
    if (failed(tiles)) {
      return rewriter.notifyMatchFailure(op, "cannot build a supported AFIR elementwise plan");
    }

    Operation *targetOp = nullptr;
    if constexpr (callTakesTmpBuffer(Tmp)) {
      targetOp = rewriter.create<TargetOp>(op.getLoc(), tiles->destination, tiles->lhs, tiles->rhs, Mode, tiles->count,
                                           adaptor.getTmpBuffer());
    } else {
      targetOp = rewriter.create<TargetOp>(op.getLoc(), tiles->destination, tiles->lhs, tiles->rhs, Mode, tiles->count);
    }
    if (failed(setExecutionSpec(targetOp, mapping_->executionSpec))) {
      return rewriter.notifyMatchFailure(op, "invalid AscendC execution spec mapping");
    }
    rewriter.replaceOp(op, adaptor.getDestination());
    return success();
  }

 private:
  ImplementationKey key_;
  std::shared_ptr<const BinaryElementwiseMapping> mapping_;
  bool compactTail_;
};

template <typename SourceOp, typename TargetOp, ScalarOperand Scalar, TmpBufferUse Tmp>
ImplementationRegistry::PatternRegistration<BinaryElementwiseMapping> createPatternRegistration() {
  return [](RewritePatternSet &patterns, const PatternBuildContext &context, const ImplementationKey &key,
            std::shared_ptr<const BinaryElementwiseMapping> mapping) {
    patterns.add<BinaryElementwiseConversionPattern<SourceOp, TargetOp, Scalar, Tmp>>(
        context.typeConverter, patterns.getContext(), key, std::move(mapping),
        context.target.getFeatureState(ascend::TargetFeature::RegBasedApiFamily) == ascend::FeatureState::Available);
  };
}

// `Tmp` 一个实参同时决定 capability 里的 tmp buffer 判据和建 op 时的实参个数，所以两者
// 不可能各说各的——这正是它是模板实参而不是 mapping 字段的原因。**但两者不再是同一个
// 答案**：`Unused` 那档 capability 要收、建 op 不传。三个取值各自把这一对说死，能写出来
// 的组合就只有这三种。
//
// `Scalar` 没有这个性质：tile 和标量都是一个 `Value`，把 `Adds` 注册成
// `ScalarOperand::None` 照样编得过。它由 `matchAndRewrite` 开头那条 match failure 兜住，
// 不是由编译器。
template <typename SourceOp, typename TargetOp, ScalarOperand Scalar = ScalarOperand::None,
          TmpBufferUse Tmp = TmpBufferUse::None>
LogicalResult registerBinary(ImplementationRegistry &registry, llvm::StringRef id, ApiFamily family,
                             uint32_t elementTypes = kArithmeticElementTypes,
                             ResultElementRule resultElementType = ResultElementRule::Same,
                             bool broadcastInline = false) {
  if (failed(elementwise::checkFamilyMatchesHeader<TargetOp>(family))) {
    return failure();
  }
  elementwise::recordRegisteredFamily(SourceOp::getOperationName(), id, family, elementTypes);
  BinaryElementwiseMapping mapping{family, Scalar, resultElementType, elementTypes, schedulerGivesTmpBuffer(Tmp)};
  mapping.broadcastInline = broadcastInline;
  return registry.registerImplementation<SourceOp, BinaryElementwiseMapping, BinaryElementwiseCapabilityProvider>(
      ascend::instruction::ImplementationKind::AscendC, ascend::instruction::ImplementationId{id.str()}, mapping,
      createPatternRegistration<SourceOp, TargetOp, Scalar, Tmp>());
}

// 比较族的注册。capability 那一侧与 `logical_and` 逐字同形（结果恒 `ui8`、两个输入
// 同 dtype），所以复用 `BinaryElementwiseCapabilityProvider`；只有 pattern 换成上面
// 那个。`Mode` 与 `TargetOp` 都是模板实参——两者必须同时改，写岔了编不过。
template <typename SourceOp, typename TargetOp, ascendc::CMPMODE Mode, ScalarOperand Scalar, TmpBufferUse Tmp>
LogicalResult registerCompare(ImplementationRegistry &registry, llvm::StringRef id, ApiFamily family,
                              uint32_t elementTypes) {
  if (failed(elementwise::checkFamilyMatchesHeader<TargetOp>(family))) {
    return failure();
  }
  elementwise::recordRegisteredFamily(SourceOp::getOperationName(), id, family, elementTypes);
  return registry.registerImplementation<SourceOp, BinaryElementwiseMapping, BinaryElementwiseCapabilityProvider>(
      ascend::instruction::ImplementationKind::AscendC, ascend::instruction::ImplementationId{id.str()},
      BinaryElementwiseMapping{family, Scalar, ResultElementRule::Uint8, elementTypes, schedulerGivesTmpBuffer(Tmp)},
      [](RewritePatternSet &patterns, const PatternBuildContext &context, const ImplementationKey &key,
         std::shared_ptr<const BinaryElementwiseMapping> mapping) {
        patterns.add<CompareConversionPattern<SourceOp, TargetOp, Mode, Scalar, Tmp>>(
            context.typeConverter, patterns.getContext(), key, std::move(mapping),
            context.target.getFeatureState(ascend::TargetFeature::RegBasedApiFamily) ==
                ascend::FeatureState::Available);
      });
}

// 标量右操作数的一类。`Adds` / `Muls` / `Maxs` / `Mins` 两张支持表上是同一个调用、
// 都不要 tmp buffer，所以主行保持 `Any`；reg 侧更宽的集合在注册处另起 `extend_reg_base`
// 行。Level 2 标量 API 的 dtype 白名单比 tensor-tensor 窄。
template <typename SourceOp, typename TargetOp>
LogicalResult registerScalarBinary(ImplementationRegistry &registry, llvm::StringRef id) {
  // `Any`：这四个 op 的标量格两侧都是 `2nd+swap(2nd)`，而且都可交换——标量在左生成的是
  // 同一个 `Adds` / `Muls` / `Maxs` / `Mins`。
  return registerBinary<SourceOp, TargetOp, ScalarOperand::Any>(registry, id, ApiFamily::Any);
}

// 方向要生成的那一类的注册（`sub` / `div` / `truediv`）。与 `registerScalarBinary`
// 分开是因为这一类每个 op 每一侧都是一个独立的 implementation：mem 侧生成 `Subs` 并收
// tmp，reg 侧生成 `DivExtends` 不收，两侧的调用名与实参个数都不同，`ApiFamily::Any` 说不出。
template <typename SourceOp, typename TargetOp, TmpBufferUse Tmp>
LogicalResult registerScalarBinaryDirection(ImplementationRegistry &registry, llvm::StringRef id, ApiFamily family,
                                            uint32_t elementTypes,
                                            ResultElementRule resultElementType = ResultElementRule::Same,
                                            bool singletonBroadcast = false) {
  if (failed(elementwise::checkFamilyMatchesHeader<TargetOp>(family))) {
    return failure();
  }
  elementwise::recordRegisteredFamily(SourceOp::getOperationName(), id, family, elementTypes);
  BinaryElementwiseMapping mapping{family, ScalarOperand::Any, resultElementType, elementTypes,
                                   schedulerGivesTmpBuffer(Tmp)};
  mapping.singletonBroadcast = singletonBroadcast;
  return registry.registerImplementation<SourceOp, BinaryElementwiseMapping, BinaryElementwiseCapabilityProvider>(
      ascend::instruction::ImplementationKind::AscendC, ascend::instruction::ImplementationId{id.str()}, mapping,
      [](RewritePatternSet &patterns, const PatternBuildContext &context, const ImplementationKey &key,
         std::shared_ptr<const BinaryElementwiseMapping> mapping) {
        patterns.add<BinaryScalarDirectionConversionPattern<SourceOp, TargetOp, Tmp>>(
            context.typeConverter, patterns.getContext(), key, std::move(mapping),
            context.target.getFeatureState(ascend::TargetFeature::RegBasedApiFamily) ==
                ascend::FeatureState::Available);
      });
}

// 按 AFIR 原次序生成的标量形态的注册（目前只有 `pow`）。capability 与 `Any` 那一类
// 逐字相同，只有 pattern 换掉。
template <typename SourceOp, typename TargetOp, TmpBufferUse Tmp>
LogicalResult registerScalarBinaryInPlace(ImplementationRegistry &registry, llvm::StringRef id, ApiFamily family,
                                          uint32_t elementTypes) {
  if (failed(elementwise::checkFamilyMatchesHeader<TargetOp>(family))) {
    return failure();
  }
  elementwise::recordRegisteredFamily(SourceOp::getOperationName(), id, family, elementTypes);
  return registry.registerImplementation<SourceOp, BinaryElementwiseMapping, BinaryElementwiseCapabilityProvider>(
      ascend::instruction::ImplementationKind::AscendC, ascend::instruction::ImplementationId{id.str()},
      BinaryElementwiseMapping{family, ScalarOperand::Any, ResultElementRule::Same, elementTypes,
                               schedulerGivesTmpBuffer(Tmp)},
      [](RewritePatternSet &patterns, const PatternBuildContext &context, const ImplementationKey &key,
         std::shared_ptr<const BinaryElementwiseMapping> mapping) {
        patterns.add<BinaryScalarInPlaceConversionPattern<SourceOp, TargetOp, Tmp>>(
            context.typeConverter, patterns.getContext(), key, std::move(mapping),
            context.target.getFeatureState(ascend::TargetFeature::RegBasedApiFamily) ==
                ascend::FeatureState::Available);
      });
}

// `afir.axpy` 专属的标量-属性注册：两个平台共用同一个扩展包装 `AxpyExtend`（`axpy.h`
// 中立名），tmp 契约相同。家族与元素类型由实参指定，供 axpy 拆成共用行与 RegBased 行；
// 头文件校验按 `Shared` 走——中立头对 RegBased 家族不匹配（`headersMatchFamily`）。
template <typename SourceOp, typename TargetOp>
LogicalResult registerBinaryScalarAttrWithFamily(ImplementationRegistry &registry, llvm::StringRef id, ApiFamily family,
                                                 uint32_t elementTypes) {
  if (failed(elementwise::checkFamilyMatchesHeader<TargetOp>(ApiFamily::Shared))) {
    return failure();
  }
  elementwise::recordRegisteredFamily(SourceOp::getOperationName(), id, family, elementTypes);
  return registry.registerImplementation<SourceOp, BinaryElementwiseMapping, BinaryElementwiseCapabilityProvider>(
      ascend::instruction::ImplementationKind::AscendC, ascend::instruction::ImplementationId{id.str()},
      BinaryElementwiseMapping{family, ScalarOperand::None, ResultElementRule::Same, elementTypes,
                               schedulerGivesTmpBuffer(TmpBufferUse::Passed)},
      [](RewritePatternSet &patterns, const PatternBuildContext &context, const ImplementationKey &key,
         std::shared_ptr<const BinaryElementwiseMapping> mapping) {
        patterns.add<BinaryScalarAttrConversionPattern<SourceOp, TargetOp>>(
            context.typeConverter, patterns.getContext(), key, std::move(mapping),
            context.target.getFeatureState(ascend::TargetFeature::RegBasedApiFamily) ==
                ascend::FeatureState::Available);
      });
}

// 行广播使用独立的 mapping、capability 和 pattern。通用二元路径的
// `queryTensorContract` 和 `collapseVectorizedAxes` 要求张量形状一致，不适用于行广播。
// 设计见 docs/development/2026-11-10-afir-broadcast-inline-design.md。
struct BinaryBrcInlineMapping {
  ApiFamily family = ApiFamily::MemBased;
  ResultElementRule resultElementType = ResultElementRule::Same;
  uint32_t elementTypes = kArithmeticElementTypes;
  bool needsTmpBuffer = false;
  ascend::ExecutionSpec executionSpec{ascend::ProcessorType::AICore, ascend::AICoreUnit::Vector,
                                      ascend::ExecutionModel::SIMD, ascend::InstructionForm::MemoryBased};
};

class BinaryBrcInlineCapabilityProvider final : public ascend::instruction::CapabilityProvider {
 public:
  explicit BinaryBrcInlineCapabilityProvider(std::shared_ptr<const BinaryBrcInlineMapping> mapping)
      : mapping_(std::move(mapping)) {}

  CapabilitySupport queryLowering(Operation *operation,
                                  const ascend::instruction::QueryContext &context) const override {
    if (!operation || !mapping_ || !elementwise::hasCanonicalDescriptors(operation)) {
      return CapabilitySupport::unsupported(CapabilityReason::MissingInformation);
    }
    ascend::FeatureState executionSupport = context.target.getExecutionSupport(mapping_->executionSpec);
    if (executionSupport == ascend::FeatureState::Unavailable) {
      return CapabilitySupport::unsupported(CapabilityReason::TargetFeatureUnavailable);
    }
    if (executionSupport == ascend::FeatureState::Unknown) {
      return CapabilitySupport::undetermined(CapabilityReason::TargetFeatureNotModeled);
    }
    if (std::optional<CapabilitySupport> family = elementwise::checkApiFamily(mapping_->family, context)) {
      return *family;
    }
    // 行广播的两个操作数均为张量，复用 tensor-tensor 的 dtype 和 rank 检查。
    FailureOr<BinaryTensorTypes> types = getTensorTypes(operation, ScalarOperand::None);
    if (failed(types)) {
      return CapabilitySupport::unsupported(CapabilityReason::UnsupportedType);
    }
    if (!areElementTypesSupported(mapping_->resultElementType, mapping_->elementTypes, types->lhs.getElementType(),
                                  types->rhsElement, types->destination.getElementType())) {
      return CapabilitySupport::unsupported(CapabilityReason::UnsupportedType);
    }
    if (std::optional<CapabilitySupport> tmpBuffer = elementwise::checkTmpBuffer(operation, mapping_->needsTmpBuffer)) {
      return *tmpBuffer;
    }
    if (!elementwise::matchBroadcastInlineOperands(operation)) {
      return CapabilitySupport::unsupported(CapabilityReason::UnsupportedShape);
    }
    return CapabilitySupport::supported();
  }

  // 广播能力与 lowering 使用相同的判据，避免两处结果不一致。
  CapabilitySupport queryBroadcastInline(Operation *operation, const ascend::instruction::BroadcastInlineQuery &,
                                         const ascend::instruction::QueryContext &context) const override {
    return queryLowering(operation, context);
  }

  // 行广播不支持标量输入，与同一算子的 tensor-tensor 实现保持一致。
  CapabilitySupport queryScalarInput(Operation *, const ascend::instruction::ScalarInputQuery &,
                                     const ascend::instruction::QueryContext &) const override {
    return CapabilitySupport::unsupported(CapabilityReason::UnsupportedType);
  }

 private:
  std::shared_ptr<const BinaryBrcInlineMapping> mapping_;
};

template <typename SourceOp>
class BinaryBrcInlineConversionPattern final : public OpConversionPattern<SourceOp> {
 public:
  using OpAdaptor = typename SourceOp::Adaptor;

  BinaryBrcInlineConversionPattern(TypeConverter &typeConverter, MLIRContext *context, ImplementationKey key,
                                   std::shared_ptr<const BinaryBrcInlineMapping> mapping, StringRef wrappedApiName)
      : OpConversionPattern<SourceOp>(typeConverter, context),
        key_(std::move(key)),
        mapping_(std::move(mapping)),
        wrappedApiName_(wrappedApiName.str()) {}

  LogicalResult matchAndRewrite(SourceOp op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    FailureOr<ImplementationKey> selected = ascend::instruction::getSelectedImplementation(op);
    if (failed(selected) || *selected != key_) {
      return rewriter.notifyMatchFailure(op, "another Ascend implementation was selected");
    }
    if (!adaptor.getDestination()) {
      return rewriter.notifyMatchFailure(op, "buffer-form binary elementwise op requires a destination");
    }
    // 与 legacy 的 `BrcInlineGenerate` 一致，src0 / src1 保持 lhs / rhs 顺序。
    std::optional<elementwise::BroadcastInlineOperands> match = elementwise::matchBroadcastInlineOperands(op);
    if (!match) {
      return rewriter.notifyMatchFailure(op, "operands do not satisfy the row-broadcast-inline shape");
    }
    FailureOr<Value> shape0 = materializeExtentValue(op, rewriter, match->outerRepeat);
    FailureOr<Value> shape1 = materializeExtentValue(op, rewriter, match->innerRepeat);
    FailureOr<Value> firstAxisVStride = materializeStrideValue(op, rewriter, match->firstAxisVStride);
    if (failed(shape0) || failed(shape1) || failed(firstAxisVStride)) {
      return rewriter.notifyMatchFailure(op, "cannot materialize the row-broadcast-inline shape");
    }
    // 与 legacy 一致，非广播侧的 `is_input{0,1}_block_brc` 为 1。
    // 两个参数虽为编译期常量，仍按 C++ 接口完整传递。
    const bool input0IsBroadcast = match->broadcastOperandIndex == 0;
    Value isInput0BlockBrc = rewriter.create<arith::ConstantIntOp>(op.getLoc(), input0IsBroadcast ? 0 : 1, /*width=*/8);
    Value isInput1BlockBrc = rewriter.create<arith::ConstantIntOp>(op.getLoc(), input0IsBroadcast ? 1 : 0, /*width=*/8);
    auto targetOp = rewriter.create<ascendc::BinaryBrcInlineOp>(
        op.getLoc(), adaptor.getDestination(), adaptor.getLhs(), adaptor.getRhs(), *shape0, *shape1, isInput0BlockBrc,
        isInput1BlockBrc, *firstAxisVStride, rewriter.getStringAttr(wrappedApiName_));
    if (failed(setExecutionSpec(targetOp, mapping_->executionSpec))) {
      return rewriter.notifyMatchFailure(op, "invalid AscendC execution spec mapping");
    }
    rewriter.replaceOp(op, adaptor.getDestination());
    return success();
  }

 private:
  ImplementationKey key_;
  std::shared_ptr<const BinaryBrcInlineMapping> mapping_;
  std::string wrappedApiName_;
};

// `wrappedApiName` 是被包装的 AscendC API 名称，由 `TargetOp::getAPIName()` 提供；
// `id` 是 implementation 的注册名。二者独立，emitter 无需维护 AFIR 到 API 名称的映射。
template <typename SourceOp, TmpBufferUse Tmp = TmpBufferUse::None>
LogicalResult registerBinaryBrcInline(ImplementationRegistry &registry, llvm::StringRef id,
                                      llvm::StringRef wrappedApiName, uint32_t elementTypes = kArithmeticElementTypes) {
  BinaryBrcInlineMapping mapping;
  mapping.elementTypes = elementTypes;
  mapping.needsTmpBuffer = schedulerGivesTmpBuffer(Tmp);
  return registry.registerImplementation<SourceOp, BinaryBrcInlineMapping, BinaryBrcInlineCapabilityProvider>(
      ascend::instruction::ImplementationKind::AscendC, ascend::instruction::ImplementationId{id.str()}, mapping,
      [wrappedApiName = wrappedApiName.str()](RewritePatternSet &patterns, const PatternBuildContext &context,
                                              const ImplementationKey &key,
                                              std::shared_ptr<const BinaryBrcInlineMapping> mapping) {
        patterns.add<BinaryBrcInlineConversionPattern<SourceOp>>(context.typeConverter, patterns.getContext(), key,
                                                                 std::move(mapping), wrappedApiName);
      });
}

LogicalResult registerArithmeticTensorImplementations(ImplementationRegistry &registry) {
  // 这四个 op 的 tensor-tensor 形态在两套 API 家族上是同一个 `AscendC::` 调用，都不要
  // tmp buffer，也不查任何 feature。dtype 供给两侧不同（mem 只收 f16/f32/i16/i32）：
  // 主行保持 `Any`、只收两列交集（与拆行前逐字相同）；reg 侧多出的位（含第二波扩表的
  // i8/ui32/ui64）放在拆出的 `extend_reg_base` 行。两行的 dtype 集合**互斥**——reg 行
  // 刻意不收交集里的任何一位——所以任何 target 上至多一行可选，选择层不需要优先级，
  // 与 tensor/scalar 形态靠操作数形态互斥同一条设计。reg 集合里的 ui16 只有 `Mul`
  // 没有——`REG_ASC_IR(Mul)` 不声明 DT_UINT16，其余三个都收；交集位不在 reg 行的窄
  // 由 `kKnownNarrower` 钉住。收窄依据是 CANN 头的 static_assert，不是实测：
  // `kernel_operator_vec_binary_scalar_impl.h` 里 Adds(L252)/Muls(L306)/Maxs(L348)/
  // Mins(L390) 四张 SupportType 表——Adds/Maxs/Mins 无 ui16/ui32，Muls 另无 8 位；
  // 连续 `Mul`（`kernel_operator_vec_binary_continuous_impl.h` 的 MulImpl）同样无 8 位。
  if (failed(registerBinary<AddOp, ascendc::AddL2Op>(registry, "add.tensor_tensor", ApiFamily::Any)) ||
      failed(registerBinary<MulOp, ascendc::MulL2Op>(registry, "mul.tensor_tensor", ApiFamily::Any)) ||
      failed(registerBinary<MaximumOp, ascendc::MaxL2Op>(registry, "maximum.tensor_tensor", ApiFamily::Any)) ||
      failed(registerBinary<MinimumOp, ascendc::MinL2Op>(registry, "minimum.tensor_tensor", ApiFamily::Any)) ||
      failed(registerBinary<AddOp, ascendc::AddL2Op>(registry, "add.tensor_tensor.reg_base", ApiFamily::RegBased,
                                                     kUI8 | kUI16 | kBF16 | kI64 | kI8 | kUI32 | kUI64)) ||
      failed(registerBinary<MulOp, ascendc::MulL2Op>(registry, "mul.tensor_tensor.reg_base", ApiFamily::RegBased,
                                                     kBF16 | kI64 | kUI32 | kUI64)) ||
      failed(registerBinary<MaximumOp, ascendc::MaxL2Op>(registry, "maximum.tensor_tensor.reg_base",
                                                         ApiFamily::RegBased,
                                                         kUI8 | kUI16 | kBF16 | kI64 | kI8 | kUI32 | kUI64)) ||
      failed(registerBinary<MinimumOp, ascendc::MinL2Op>(registry, "minimum.tensor_tensor.reg_base",
                                                         ApiFamily::RegBased,
                                                         kUI8 | kUI16 | kBF16 | kI64 | kI8 | kUI32 | kUI64))) {
    return failure();
  }

  return success();
}

LogicalResult registerArithmeticBroadcastInlineImplementations(ImplementationRegistry &registry) {
  // 内联广播（brc_inline，第三批，设计见
  // docs/development/2026-11-10-afir-broadcast-inline-design.md）：`afir.add` /
  // `afir.mul` / `afir.minimum` / `afir.maximum` 的行广播 implementation，只在两个输入满足
  // `(1, A) op (B, A)` 这个行广播
  // 形态时命中，与上面那两个 tensor-tensor implementation 的判据互斥（后者要求两个输入
  // 同形）。只接 mem 侧——`brc_inline_api.h` 没有对等的寄存器包装（设计文档「开工前三条
  // 实测结论」第三条）。
  if (failed(registerBinaryBrcInline<AddOp>(registry, "add.row_broadcast_inline", "Add")) ||
      failed(registerBinaryBrcInline<MulOp>(registry, "mul.row_broadcast_inline", "Mul")) ||
      failed(registerBinaryBrcInline<MinimumOp>(registry, "minimum.row_broadcast_inline", "Min")) ||
      failed(registerBinaryBrcInline<MaximumOp>(registry, "maximum.row_broadcast_inline", "Max"))) {
    return failure();
  }

  return success();
}

LogicalResult registerArithmeticScalarImplementations(ImplementationRegistry &registry) {
  // tensor-scalar 形态：右操作数是一个标量 SSA 值，建的是 `Adds` / `Muls` / `Maxs` /
  // `Mins`。同一个 AFIR op 的第二个 implementation——选哪个由操作数形态定死，两者的
  // 判据互斥（见 `getTensorTypes`），不靠优先级。
  //
  // 要走包装的是 Sub / Div（`scalar_sub.h` / `scalar_div.h`，且只有 mem-based 一侧
  // 有），它们的标量形态还没接通；tensor-tensor 形态见下面那一组。
  if (failed(registerScalarBinary<AddOp, ascendc::AddsL2Op>(registry, "add.tensor_scalar")) ||
      failed(registerScalarBinary<MulOp, ascendc::MulsL2Op>(registry, "mul.tensor_scalar")) ||
      failed(registerScalarBinary<MaximumOp, ascendc::MaxsL2Op>(registry, "maximum.tensor_scalar")) ||
      failed(registerScalarBinary<MinimumOp, ascendc::MinsL2Op>(registry, "minimum.tensor_scalar")) ||
      failed(registerBinary<AddOp, ascendc::AddsL2Op, ScalarOperand::Any>(
          registry, "add.tensor_scalar.reg_base", ApiFamily::RegBased, kUI8 | kBF16 | kI64 | kI8 | kUI64)) ||
      failed(registerBinary<MulOp, ascendc::MulsL2Op, ScalarOperand::Any>(registry, "mul.tensor_scalar.reg_base",
                                                                          ApiFamily::RegBased, kBF16 | kI64 | kUI64)) ||
      failed(registerBinary<MaximumOp, ascendc::MaxsL2Op, ScalarOperand::Any>(
          registry, "maximum.tensor_scalar.reg_base", ApiFamily::RegBased, kUI8 | kBF16 | kI64 | kI8 | kUI64)) ||
      failed(registerBinary<MinimumOp, ascendc::MinsL2Op, ScalarOperand::Any>(
          registry, "minimum.tensor_scalar.reg_base", ApiFamily::RegBased, kUI8 | kBF16 | kI64 | kI8 | kUI64))) {
    return failure();
  }
  return success();
}

}  // namespace

LogicalResult registerArithmeticBinaryImplementations(ImplementationRegistry &registry) {
  if (failed(registerArithmeticTensorImplementations(registry)) ||
      failed(registerArithmeticBroadcastInlineImplementations(registry)) ||
      failed(registerArithmeticScalarImplementations(registry))) {
    return failure();
  }
  return success();
}

// ui16 / ui32 的 tensor-scalar 单独成族：连续 LocalTensor 接口 `Adds` / `Maxs` / `Mins`
// 不收这两种类型（`kernel_operator_vec_binary_scalar_impl.h` 的三张 SupportType 表），改走 fork 的
// reg 侧包装 `AddsExtend` / `MaxsExtend` / `MinsExtend`——包装里是一段寄存器标量接口
// `MicroAPI::Adds` / `Maxs` / `Mins` 的循环，接法与 `floor_div.tensor.extend_reg_base` 相同。与
// `registerArithmeticScalarImplementations` 里的 `*.tensor_scalar.reg_base` 三行按 dtype
// 互斥，所以选择层不需要优先级。
// `TmpBufferUse::Unused`：legacy 的 v2 实现在这两种 dtype 上同样不走连续 `Adds`，而是把标量
// `Duplicate` 到一块与输出等长的 tmp buffer 再调张量版接口，调度经 `CalcTmpBufSize` 分出这一块。
// 包装的调用不收它——函数签名里有 tmp，调用里没有，与比较算子的 reg 侧同一档。
LogicalResult registerUnsignedScalarArithmeticImplementations(ImplementationRegistry &registry) {
  constexpr uint32_t unsignedScalarTypes = kUI16 | kUI32;
  if (failed(registerBinary<AddOp, ascendc::AddsExtendRegBaseOp, ScalarOperand::Any, TmpBufferUse::Unused>(
          registry, "add.tensor_scalar.extend_reg_base", ApiFamily::RegBased, unsignedScalarTypes)) ||
      failed(registerBinary<MaximumOp, ascendc::MaxsExtendRegBaseOp, ScalarOperand::Any, TmpBufferUse::Unused>(
          registry, "maximum.tensor_scalar.extend_reg_base", ApiFamily::RegBased, unsignedScalarTypes)) ||
      failed(registerBinary<MinimumOp, ascendc::MinsExtendRegBaseOp, ScalarOperand::Any, TmpBufferUse::Unused>(
          registry, "minimum.tensor_scalar.extend_reg_base", ApiFamily::RegBased, unsignedScalarTypes))) {
    return failure();
  }
  return success();
}

LogicalResult registerBitwiseAndDivisionImplementations(ImplementationRegistry &registry) {
  // `bitwise_and`：二元一类里第一个两侧调用**不同名**的 op，形状与 `reciprocal` 那条
  // 一样——reg 侧是标准调用、不要 tmp，mem 侧走包装、要 tmp。于是两个 implementation，
  // 各自钉死一张支持表，由 `checkApiFamily` 按 target 分流。
  //
  // 包装其实一次都没用那块 tmp buffer（`bitwise_and.h` 里它只是个形参），但 legacy 照旧
  // 按 `CalcDefaultTmpSize` 给它留了一块。这里跟着留：少给的话调用的实参个数就对不上。
  //
  // 没有标量形态——legacy 两侧的 `IsNodeValid` 都明写拒绝标量输入。reg 侧比 mem 多收
  // i64（`REG_ASC_IR` 的 v2 表里有 `DT_INT64`），mem 侧没有，所以只有 reg 那行带上。
  if (failed(registerBinary<BitwiseAndOp, ascendc::BitwiseAndL2Op>(
          registry, "bitwise_and.tensor", ApiFamily::RegBased,
          kUI8 | kI16 | kUI16 | kI32 | kI64 | kI8 | kUI32 | kUI64)) ||
      failed(registerBinary<BitwiseAndOp, ascendc::BitwiseAndExtendOp, ScalarOperand::None, TmpBufferUse::Passed>(
          registry, "bitwise_and.tensor.extend", ApiFamily::MemBased, kUI8 | kI16 | kUI16 | kI32))) {
    return failure();
  }

  // step 4。`bitwise_or` / `bitwise_xor` 与 `bitwise_and` 同一张元素类型集合，但只有
  // reg 一侧（mem 侧 legacy 一个都不注册），而且 reg 侧也走包装——legacy 的
  // `BitwiseOrAscIrCodegenImplV2` / `BitwiseXorAscIrCodegenImplV2` 生成的是
  // `BitwiseOrExtend` / `BitwiseXorExtend`（`api_regbase/bitwise_or.h` /
  // `bitwise_xor.h`），不是标准调用 `AscendC::BitwiseOr` / `BitwiseXor`——两个支持表对这
  // 四位的转发是等价的，但生成的调用字面必须与 legacy 一致。不带 tmp，没有标量形态
  // （`IsNodeValid` 拒标量）。
  if (failed(registerBinary<BitwiseOrOp, ascendc::BitwiseOrExtendRegBaseOp>(
          registry, "bitwise_or.tensor", ApiFamily::RegBased,
          kUI8 | kI16 | kUI16 | kI32 | kI64 | kI8 | kUI32 | kUI64)) ||
      failed(registerBinary<BitwiseXorOp, ascendc::BitwiseXorExtendRegBaseOp>(
          registry, "bitwise_xor.tensor", ApiFamily::RegBased,
          kUI8 | kI16 | kUI16 | kI32 | kI64 | kI8 | kUI32 | kUI64))) {
    return failure();
  }

  // `floor_div`：二元里的 `neg`——两侧的包装**同名**（`FloorDivExtend`），只有扩展头
  // 不同。差别落在另外两件事上，两件都在这四个实参里说清了：
  //
  //   - mem 侧要一块 tmp buffer（装 `Div` 的中间商再交给 `Floor`），reg 侧不要；
  //   - mem 侧的 legacy 注册只给了 f16 / f32，reg 侧连整数一起收。
  //
  // i64 与 legacy 发同一个调用：reg 侧的 `FloorDivExtend` 对 i64 走 SIMT 逐元素实现，那份
  // 实现对 INT64_MIN / -1 没有溢出保护，这里照收不误，这一格的行为与 legacy 相同；
  // e2e `load_floor_div_i64_reg_base_store` 只钉除 0 输出 0 和向下取整，不碰这一格。
  // ui32 / ui64 走 `FloorDivUintImplVF` 的无符号除法分支，没有 INT_MIN / -1 这一格。
  // i8 与 ui8 不接：`FloorDivExtend` 的分派里既没有 int8_t 分支、也没有 uint8_t 分支
  // （int16 / int32 一支、uint16 / 32 / 64 一支、half / float 一支），实例化后静默空算。
  // ui8 是存量问题（此前注册集合一直含它），本波第一次把这张分派表读进注释，顺带把它
  // 钉住；i8 / ui8 两位由 `kKnownNarrower` 钉住。
  if (failed(registerBinary<FloorDivOp, ascendc::FloorDivExtendOp, ScalarOperand::None, TmpBufferUse::Passed>(
          registry, "floor_div.tensor.extend", ApiFamily::MemBased, kF16 | kF32)) ||
      failed(registerBinary<FloorDivOp, ascendc::FloorDivExtendRegBaseOp>(
          registry, "floor_div.tensor.extend_reg_base", ApiFamily::RegBased,
          kArithmeticElementTypes | kUI16 | kUI32 | kUI64 | kI64))) {
    return failure();
  }

  // `remainder`：比 `floor_div` 还整齐的一对——两侧同名、**都要 tmp buffer**，只有扩展
  // 头和收的元素类型不同。reg 侧那块 tmp 尺寸是 0，但仍然要有：它是拿来挑重载的，
  // 不是拿来算的（见 `OpVecBinary.td` 里那段）。所以两侧都是 `TmpBufferUse::Passed`。
  //
  // bf16 只有 reg 侧收，这里没有——AFIR 整个不建模 bf16。
  if (failed(registerBinary<RemainderOp, ascendc::RemainderExtendOp, ScalarOperand::None, TmpBufferUse::Passed>(
          registry, "remainder.tensor.extend", ApiFamily::MemBased, kF32 | kI32)) ||
      failed(registerBinary<RemainderOp, ascendc::RemainderExtendRegBaseOp, ScalarOperand::None, TmpBufferUse::Passed>(
          registry, "remainder.tensor.extend_reg_base", ApiFamily::RegBased, kF16 | kF32 | kI32 | kBF16))) {
    return failure();
  }
  return success();
}

LogicalResult registerSubDivImplementations(ImplementationRegistry &registry) {
  // `sub` / `div`：两侧都是 `BinaryApiCall`，legacy 的两个 impl 类逐行同形（连
  // `IsScalarInputSupported` / `IsInplaceSupported` 都一样），所以一起注册。
  //
  // mem 侧是这一批里第一个 `TmpBufferUse::Unused`。 它生成的是标准的 `AscendC::Sub` /
  // `AscendC::Div`，四个实参、没有 tmp 的位置；而调度按 `CalcBinaryApiTmpSize` 照样给
  // 这个节点分了一块（tensor 一支 32 字节）。那块 UB 是给标量形态的 `Subs` / `Divs` 的，
  // 这条路用不上，但收下它是必须的——bridge 已经把它挂上了 AFIR op。
  //
  // reg 侧是 fork 自己的包装（`SubExtend` / `DivExtend`，转发给同名的 `AscendC::` 调用），
  // 不要 tmp，所以是 `None`。两侧的 id 沿用 `_reg_base` 后缀那套命名。
  //
  // 元素类型：`sub` 的 mem 侧 `REG_ASC_IR` 就是算术那四个；reg 侧多收 ui8 / ui16 / bf16
  // / i64。i8 / ui32 / ui64 在第二波扩表后都已在位并随本行接入。
  // `div` 两侧都只有 f16 / f32。
  if (failed(registerBinary<SubOp, ascendc::SubL2Op, ScalarOperand::None, TmpBufferUse::Unused>(
          registry, "sub.tensor_tensor", ApiFamily::MemBased)) ||
      failed(registerBinary<SubOp, ascendc::SubExtendRegBaseOp>(
          registry, "sub.tensor_tensor.extend_reg_base", ApiFamily::RegBased,
          kArithmeticRegElementTypes | kBF16 | kI64 | kI8 | kUI32 | kUI64)) ||
      failed(registerBinary<DivOp, ascendc::DivL2Op, ScalarOperand::None, TmpBufferUse::Unused>(
          registry, "div.tensor_tensor", ApiFamily::MemBased, kF16 | kF32)) ||
      failed(registerBinary<DivOp, ascendc::DivExtendRegBaseOp>(registry, "div.tensor_tensor.extend_reg_base",
                                                                ApiFamily::RegBased, kF16 | kF32))) {
    return failure();
  }

  // 与 legacy 的内联广播 API 一致；Div 只接受浮点类型，不能沿用 Sub 的整数集合。
  // 两者保留调度分配的 tmp 契约，但内联广播 wrapper 不使用它。
  if (failed(registerBinaryBrcInline<SubOp, TmpBufferUse::Unused>(registry, "sub.row_broadcast_inline", "Sub")) ||
      failed(registerBinaryBrcInline<DivOp, TmpBufferUse::Unused>(registry, "div.row_broadcast_inline", "Div",
                                                                  kF16 | kF32))) {
    return failure();
  }

  // `sub` / `div` 的标量形态。**这里 tmp buffer 的取值与 tensor-tensor 那两条相反**：
  // `Subs` / `Divs` 真用那块（先把标量 `Duplicate` 成一个 block 再走 `BinaryRepeatParams`），
  // 而 tensor-tensor 生成的是不带 tmp 的四参 `AscendC::Sub` —— 同一个 op 的两种形态，一个
  // `Passed` 一个 `Unused`，调度两种都分。第一次出现「同 op 两档 tmp 取值不同」。
  //
  // reg 侧只有 `div`：`sub_reg_base.h` 里 `SubExtends` 也在，但 legacy v2 的
  // `IsScalarInputSupported` 对 Sub 返回 false（矩阵 `reg_scalar` 列），调度产不出那种图。
  // 接了就是一个谁也走不到的 implementation。
  //
  // 元素类型跟着各自 tensor-tensor 那一条：`sub` 的 mem 侧是算术四个，`div` 两侧 f16/f32。
  if (failed(registerScalarBinaryDirection<SubOp, ascendc::SubsOp, TmpBufferUse::Passed>(
          registry, "sub.tensor_scalar", ApiFamily::MemBased, kArithmeticElementTypes)) ||
      failed(registerScalarBinaryDirection<DivOp, ascendc::DivsOp, TmpBufferUse::Passed>(
          registry, "div.tensor_scalar", ApiFamily::MemBased, kF16 | kF32)) ||
      failed(registerScalarBinaryDirection<DivOp, ascendc::DivExtendsRegBaseOp, TmpBufferUse::None>(
          registry, "div.tensor_scalar.extend_reg_base", ApiFamily::RegBased, kF16 | kF32))) {
    return failure();
  }
  return success();
}

LogicalResult registerLogicalBinaryImplementations(ImplementationRegistry &registry) {
  // `logical_and` / `logical_or`：这条路上**第一对结果 dtype 与输入无关的 op**，也是
  // 第一对同时注册了 tensor 形态与标量形态的 op。`ResultElementRule::Uint8` 那个
  // 实参就是全部的新东西——目的地恒为 `ui8`，两个输入之间照旧要同 dtype。
  //
  // 两侧差三样——调用名、扩展头、要不要 tmp——这是第一对三样一起错开的。
  // `bitwise_and` 的 reg 侧生成的是不带扩展头的标准调用，`floor_div` / `remainder` 两侧
  // 同名，都只差其中两样：
  //
  //   - mem 侧 `LogicalAnd(dst, s0, s1, tmp, size)`（`logical.h`），tmp 是真用的，
  //     所以是 `Passed`；reg 侧 `LogicalAndExtend(dst, s0, s1, size)`
  //     （`logical_reg_base.h`），`None`。
  //   - mem 侧的 apiName 是裸名 `LogicalAnd` 而不是 `LogicalAndExtend`——它照样走扩展头，
  //     所以 id 上仍然用 `_reg_base` 区分两侧，不按 apiName 取名。
  //
  // 元素类型：mem 侧 `REG_ASC_IR` 的 `T1` 是这五个加 i64。reg 侧更宽（bf16 / i8 /
  // ui32 / ui64 / bool），那四位 AFIR 建模不出来，于是两侧写在同一个基础集合上——
  // 差异是 AFIR 的建模上限，不是 legacy 两侧真的一样。
  if (failed(registerBinary<LogicalAndOp, ascendc::LogicalAndExtendOp, ScalarOperand::None, TmpBufferUse::Passed>(
          registry, "logical_and.tensor_tensor", ApiFamily::MemBased, kLogicalElementTypes,
          ResultElementRule::Uint8)) ||
      failed(registerBinary<LogicalAndOp, ascendc::LogicalAndExtendRegBaseOp>(
          registry, "logical_and.tensor_tensor.extend_reg_base", ApiFamily::RegBased, kLogicalRegElementTypes,
          ResultElementRule::Uint8)) ||
      failed(registerBinary<LogicalOrOp, ascendc::LogicalOrExtendOp, ScalarOperand::None, TmpBufferUse::Passed>(
          registry, "logical_or.tensor_tensor", ApiFamily::MemBased, kLogicalElementTypes, ResultElementRule::Uint8)) ||
      failed(registerBinary<LogicalOrOp, ascendc::LogicalOrExtendRegBaseOp>(
          registry, "logical_or.tensor_tensor.extend_reg_base", ApiFamily::RegBased, kLogicalRegElementTypes,
          ResultElementRule::Uint8)) ||
      // 第 6 批。`logical_xor` 与上面两个逐字同形（四参无 tmp、结果恒 `ui8`），差别是
      // 只有 reg 侧：legacy 的 mem 侧（`ascir_builtin_ops_v1.cpp`）不注册 `LogicalXor`,
      // 所以没有 `.tensor_tensor` 那一半，也没有标量那一半。
      //
      // dtype 与上面两个同一份 reg 集合：v2 的 `REG_ASC_IR(LogicalXor)` 逐字声明了
      // ui16 / bf16 / i64（以及第二波接入的 i8 / ui32 / ui64），域与 And / Or 相同。
      // 早先「Xor 域里没有 ui16」的说法与 legacy 注册表不符，已按 v2 表更正。
      failed(registerBinary<LogicalXorOp, ascendc::LogicalXorExtendRegBaseOp>(
          registry, "logical_xor.tensor_tensor.extend_reg_base", ApiFamily::RegBased, kLogicalRegElementTypes,
          ResultElementRule::Uint8))) {
    return failure();
  }
  return success();
}

LogicalResult registerRegOnlyBinaryImplementations(ImplementationRegistry &registry) {
  // 第 6 批的三个二元，全是 reg-only。
  //
  // `fmod` / `mod` **指向同一个 AscendC op**：legacy 两个调度节点的 `GetApiName` 都是
  // `FmodExtend`、头都是 `fmod_reg_base.h`，与 `gelu`（两张支持表同一个调用）同一种情况。
  // `mod` 的 i8 不涉除法溢出：`FmodSimtCompute` 走 float 中介的 `fmodf`，i8 值域在 float
  // 里精确可表，INT8_MIN % -1 结果为 0。
  if (failed(registerBinary<FmodOp, ascendc::FmodExtendRegBaseOp, ScalarOperand::None, TmpBufferUse::Passed>(
          registry, "fmod.tensor.extend_reg_base", ApiFamily::RegBased, kF16 | kF32 | kBF16)) ||
      failed(registerBinary<ModOp, ascendc::FmodExtendRegBaseOp, ScalarOperand::None, TmpBufferUse::Passed>(
          registry, "mod.tensor.extend_reg_base", ApiFamily::RegBased, kF16 | kF32 | kBF16 | kI16 | kUI8 | kI8)) ||
      // `next_after` 只收 f32：`REG_ASC_IR(NextAfter)` 的域只有 `DT_FLOAT`。
      failed(registerBinary<NextAfterOp, ascendc::NextAfterExtendRegBaseOp, ScalarOperand::None, TmpBufferUse::Passed>(
          registry, "next_after.tensor.extend_reg_base", ApiFamily::RegBased, kF32))) {
    return failure();
  }

  // 第 7 批的六个二元，全是 reg-only、两输入同 dtype。
  //
  // `copy_sign` / `trunc_div` 走包装但**不要 tmp**（`XxxExtend(dst, src0, src1, size)`），
  // 与 `sub` / `div` 的 reg 那一半同形；其余四个要一块 tmp，与 `fmod` 同形。
  //
  // legacy 的 `HermitePolynomialH` / `He` / `PolyGamma` 形状看着也是二元带 tmp，**但不在
  // 这一批**：它们的 `n` 是另一个类型参数（`x` 是 `T` = f32、`n` 是 `U` = i32），而
  // `areElementTypesSupported` 开头就要求两个输入元素类型逐字相同。接它们要先在那一层
  // 开出「两侧 dtype 不同」这根轴，不是在这里多写一行。
  if (failed(registerBinary<CopySignOp, ascendc::CopySignExtendRegBaseOp>(registry, "copy_sign.tensor.extend_reg_base",
                                                                          ApiFamily::RegBased, kF16 | kF32 | kBF16)) ||
      failed(registerBinary<TruncDivOp, ascendc::TruncDivExtendRegBaseOp>(registry, "trunc_div.tensor.extend_reg_base",
                                                                          ApiFamily::RegBased, kF16 | kF32 | kBF16)) ||
      failed(registerBinary<Atan2Op, ascendc::Atan2ExtendRegBaseOp, ScalarOperand::None, TmpBufferUse::Passed>(
          registry, "atan2.tensor.extend_reg_base", ApiFamily::RegBased, kF16 | kF32 | kBF16)) ||
      // Bessel / Igamma 那几个 legacy 的域只有 `DT_FLOAT`。
      failed(registerBinary<ZetaOp, ascendc::ZetaExtendRegBaseOp, ScalarOperand::None, TmpBufferUse::Passed>(
          registry, "zeta.tensor.extend_reg_base", ApiFamily::RegBased, kF32)) ||
      failed(registerBinary<IgammaOp, ascendc::IgammaExtendRegBaseOp, ScalarOperand::None, TmpBufferUse::Passed>(
          registry, "igamma.tensor.extend_reg_base", ApiFamily::RegBased, kF32)) ||
      failed(registerBinary<IgammacOp, ascendc::IgammacExtendRegBaseOp, ScalarOperand::None, TmpBufferUse::Passed>(
          registry, "igammac.tensor.extend_reg_base", ApiFamily::RegBased, kF32))) {
    return failure();
  }

  // 第 8 批（二元 1 个）。`hypot` 与上面的 `zeta` / `igamma` 逐项同形——reg-only、
  // 两输入同 dtype、`TmpBufferUse::Passed`——只有可用实现不同：它走标准调用
  // `AscendC::Hypot`，所以 target op 是 `HypotL2Op`（不声明
  // `ApiExtensionOpInterface`，进 `kIsStockCall`）而不是一个 `XxxExtendRegBaseOp`。
  //
  // fork 里有一份 `api_regbase/hypot.h`（`HypotExtend`），但 legacy 一处都不加载它——
  // `HypotAscIrCodegenImplV2` 不覆写 `LoadApiHeaderFiles`。按文件名选择可用实现会生成一个
  // legacy 从不生成的调用。
  //
  // tmp 那块的尺寸是 0（`CalcVoidTmpSizeV2`），但形参在就照收：少一个实参就调不上
  // 那个重载，与 `remainder` 的 reg 那一半同一条理由。
  if (failed(registerBinary<HypotOp, ascendc::HypotL2Op, ScalarOperand::None, TmpBufferUse::Passed>(
          registry, "hypot.tensor", ApiFamily::RegBased, kF16 | kF32 | kBF16))) {
    return failure();
  }
  return success();
}

LogicalResult registerLogicalScalarImplementations(ImplementationRegistry &registry) {
  // 标量形态。三个而不是四个：reg 侧的 `logical_or` 一个标量都不收。
  //
  // 这不是漏了。`LogicalOrAscIrCodegenImplV2` 没有覆写 `IsScalarInputSupported`，也没有
  // 覆写 `IsScalarInputSupportedIfExchangeInputs`，基类两条都返回 `false`；另外三个
  // impl 类都覆写成了 `OnlySecondInputSupportScalar`。矩阵上那一格写的就是 `no`。
  // 那边换来的是另一套东西（`MicroApiCall` / `GenerateSimtScalarExpr`），这条路上还没有
  // 对应物。`logical_reg_base.h` 里的 `LogicalOrExtends` 这个函数是有的，但**没有哪条
  // legacy 判据会让它被选中**——可用实现里存在不等于这条路能生成它，所以不注册。
  //
  // 包装名两侧各按各的规矩派生，都不是 apiName 直接加后缀（见 `OpVecBinary.td`）：
  // mem 侧 `LogicalAndScalarExtend(dst, src, scalar, tmp, size)`，tmp 照旧 `Passed`；
  // reg 侧 `LogicalAndExtends(dst, src, scalar, size)`，`None`。
  //
  // 这一类没有走 `registerScalarBinary`：那个包装把家族写死成 `ApiFamily::Any`
  // （`Adds` / `Muls` 那几个两侧同一个调用），而这里两侧的调用不同名、tmp 需求也不同，
  // 正是它假定不成立的情形。
  if (failed(registerBinary<LogicalAndOp, ascendc::LogicalAndScalarExtendOp, ScalarOperand::Any, TmpBufferUse::Passed>(
          registry, "logical_and.tensor_scalar", ApiFamily::MemBased, kLogicalElementTypes,
          ResultElementRule::Uint8)) ||
      failed(registerBinary<LogicalAndOp, ascendc::LogicalAndExtendsRegBaseOp, ScalarOperand::Any>(
          registry, "logical_and.tensor_scalar.extend_reg_base", ApiFamily::RegBased, kLogicalRegElementTypes,
          ResultElementRule::Uint8)) ||
      failed(registerBinary<LogicalOrOp, ascendc::LogicalOrScalarExtendOp, ScalarOperand::Any, TmpBufferUse::Passed>(
          registry, "logical_or.tensor_scalar", ApiFamily::MemBased, kLogicalElementTypes, ResultElementRule::Uint8))) {
    return failure();
  }
  return success();
}

// `axpy`：两个平台共用同一个扩展包装 `AxpyExtend`（`axpy.h`，`api_regbase/` 下没有
// 对应文件）与 tmp 契约。f16/f32 由两侧共用行收；bf16/i64/ui64 只在 reg 侧可选，按
// 家族拆一行 RegBased 注册。它与上面所有 op 差的不是可用实现，是生成的形状：二元 +
// 一个由 ODS 属性来的实参 + 一块 tmp buffer，所以走自己的 pattern
// （`BinaryScalarAttrConversionPattern`），不走 `registerBinary` 那条。
LogicalResult registerAxpyImplementations(ImplementationRegistry &registry) {
  if (failed(registerBinaryScalarAttrWithFamily<AxpyOp, ascendc::AxpyExtendContiguousOp>(
          registry, "axpy.tensor_tensor", ApiFamily::Shared, kF16 | kF32)) ||
      failed(registerBinaryScalarAttrWithFamily<AxpyOp, ascendc::AxpyExtendContiguousOp>(
          registry, "axpy.tensor_tensor.reg_base", ApiFamily::RegBased, kBF16 | kI64 | kUI64))) {
    return failure();
  }
  return success();
}

LogicalResult registerTrueDivPowAxpyImplementations(ImplementationRegistry &registry) {
  // `truediv`：**第一个结果 dtype 逐行不同的 op**，也是第一个 mem 侧要说出**两个**扩展头
  // 的二元 op（`scalar_div.h` + `true_div.h`，`sign` 在一元那边先兑现过前置 A）。
  //
  // 两侧差的不只是头，是收哪几种输入：
  //
  //   - mem 侧 `TrueDivExtend`（`true_div.h`）收 {f16, f32, i32}，`ResultElementType::
  //     SameOrF32ForI32` 把 i32→f32 那一行说出来。要 tmp buffer 且是 `Passed`——i32 那支
  //     拿它装两份 `Cast` 结果，f32 那支一次没用但形参在签名里，与 `BitwiseAndExtend` /
  //     `AxpyExtend` 同一种情况（`CalcTrueDivTmpSize` 两支都分）。
  //   - reg 侧生成的就是 `afir.div` 的 reg 实现今天已经在生成的那个调用：v2 的
  //     `TrueDivAscIrCodegenImplV2` 写的 apiName 是 `DivExtend`、头是 `div_reg_base.h`，
  //     与 `DivAscIrCodegenImplV2` 逐字相同，所以直接复用 `DivExtendRegBaseOp`，不新建
  //     def。不要 tmp（`BinaryApiCall` 的签名里没有），结果 dtype 是 `Same`。
  //
  // 所以 i32 只有 mem 侧收：v2 的 `kTrueDivTypePairs` 是 {f16, f32, bf16}，bf16
  // AFIR 不建模。这一行就是这个 op 存在的全部理由——两侧都写成 `Same` + {f16, f32} 的话
  // `afir.truediv` 就是 `afir.div` 的逐字别名，用例全绿而覆盖面一个没涨。
  //
  // 标量形态只有 mem 侧：v2 的 `IsScalarInputSupported` 对 TrueDiv 返回 false（矩阵
  // `reg_scalar = no`），reg 侧接了就是死代码。mem 侧生成 `TrueDivExtends<T, U, LATTER>`，
  // 三个模板实参——`U` 即使与 `T` 相同也要写出来，否则方向那一位会落到 `U` 的位置上。
  if (failed(registerScalarBinaryDirection<TrueDivOp, ascendc::TrueDivExtendsOp, TmpBufferUse::Passed>(
          registry, "truediv.singleton_scalar.duplicate", ApiFamily::MemBased, kF16 | kF32 | kI32,
          ResultElementRule::SameOrF32ForI32,
          /*singletonBroadcast=*/true))) {
    return failure();
  }
  if (failed(registerBinary<TrueDivOp, ascendc::TrueDivExtendOp, ScalarOperand::None, TmpBufferUse::Passed>(
          registry, "truediv.tensor_tensor.extend", ApiFamily::MemBased, kF16 | kF32 | kI32,
          ResultElementRule::SameOrF32ForI32)) ||
      failed(registerBinary<TrueDivOp, ascendc::DivExtendRegBaseOp>(registry, "truediv.tensor_tensor.extend_reg_base",
                                                                    ApiFamily::RegBased, kF16 | kF32 | kBF16)) ||
      failed(registerScalarBinaryDirection<TrueDivOp, ascendc::TrueDivExtendsOp, TmpBufferUse::Passed>(
          registry, "truediv.tensor_scalar.extend", ApiFamily::MemBased, kF16 | kF32 | kI32,
          ResultElementRule::SameOrF32ForI32))) {
    return failure();
  }

  // `pow`：与 `remainder` 同形的一对——两侧同名、都要 tmp buffer，只有扩展头不同。
  // 新的只有一件事：两侧收的元素类型差得最远。mem 侧 legacy 的 `REG_ASC_IR(Pow)`
  // 只有 {i32, f16, f32}；reg 侧那一版是 {i8, ui8, ui16, ui32, i16, i32, f16, f32,
  // bf16}，AFIR 建模得出来的是其中六个。于是 ODS 那一层的并集有六种，而 mem 侧只认
  // 其中一半。
  //
  // 调用名是裸名 `Pow`（不是 `PowExtend`），与 `logical_and` 的 mem 侧同一种情况：
  // 照样走扩展头，所以 id 上仍然用 `_reg_base` 区分两侧，不按 apiName 取名。
  //
  // 没有标量形态：legacy 两侧都收（mem 侧只拒全标量，reg 侧那一格是 `any`），
  // 但要 L-4 的 swap 方向，这一轮只接 tensor-tensor。
  if (failed(registerBinary<PowOp, ascendc::PowOp, ScalarOperand::None, TmpBufferUse::Passed>(
          registry, "pow.tensor_tensor", ApiFamily::MemBased, kF16 | kF32 | kI32)) ||
      failed(registerBinary<PowOp, ascendc::PowRegBaseOp, ScalarOperand::None, TmpBufferUse::Passed>(
          registry, "pow.tensor_tensor.extend_reg_base", ApiFamily::RegBased,
          kArithmeticElementTypes | kUI8 | kUI16 | kBF16 | kI8 | kUI32))) {
    return failure();
  }

  // `pow` 的标量形态。**两侧都有**，而且用的是与 tensor-tensor **同一个 def**：两种形态
  // 生成的是同名重载，实参位置也相同，只有那个位置上的 SSA 值从 tile 变成标量。所以这里
  // 没有新的 AscendC op，只有一个按 AFIR 原次序生成的 pattern（见
  // `BinaryScalarInPlaceConversionPattern` 那段为什么不能交换）。
  //
  // 元素类型与各自 tensor-tensor 那一条相同：legacy 的 `IsScalarInputSupported` 只管
  // 「标量在这个位置行不行」，不另收窄 dtype。
  if (failed(registerScalarBinaryInPlace<PowOp, ascendc::PowOp, TmpBufferUse::Passed>(
          registry, "pow.tensor_scalar", ApiFamily::MemBased, kF16 | kF32 | kI32)) ||
      failed(registerScalarBinaryInPlace<PowOp, ascendc::PowRegBaseOp, TmpBufferUse::Passed>(
          registry, "pow.tensor_scalar.extend_reg_base", ApiFamily::RegBased,
          kArithmeticElementTypes | kUI8 | kUI16 | kBF16 | kI8 | kUI32))) {
    return failure();
  }

  if (failed(registerAxpyImplementations(registry))) {
    return failure();
  }
  return success();
}

LogicalResult registerEqualityCompareImplementations(ImplementationRegistry &registry) {
  // 比较族（eq / ne / lt / le / gt / ge）：六个 op 二十四个 implementation，也是这条
  // 路上第一批「一个 AscendC def 服务六个 AFIR op」。差别只有 `CMPMODE`，所以两侧各
  // 一个 tensor-tensor 与一个 tensor-scalar 的 def，模式由模板实参给。
  //
  // 两侧差三样，与 `logical_and` 那一对同一个形状，只是每一样的取值不同：
  //
  //   - 调用名相同（`CompareExtend` / `CompareScalarExtend`），差的是模板实参表：
  //     mem 侧一个都不打、`CMPMODE` 走实参位；reg 侧打 `<InT, 1, CMPMODE::XX>`。
  //   - 扩展头：`compare.h` + `compare_v2.h`（要 `utils.h` 前导）对
  //     `compare_reg_base.h`。id 上照旧用 `_reg_base` 后缀分两侧。
  //   - tmp buffer：mem 侧 `Passed`（`CalcXxTmpSize` 按 dtype 算一块，包装真用它）;
  //     reg 侧 `Unused`——`GetCompareSizeV2` 照样分 32 字节，而 `CompareExtend` 的签名里
  //     没有那个形参。这是 `sub` / `div` 之外第二处用上第三档的地方。
  //
  // mem 侧 i64 仅接 tensor-tensor 的 EQ / NE / GT / GE / LE，与 compare.h 的连续
  // 重载一致。标量重载只接受 EQ / NE，但调度的 tmp 容量未保证 TmpDupInt64 的写入空间。
  // 因此 mem 侧标量形态暂不接 i64。reg 侧使用独立的包装，不依赖该 tmp。
  if (failed(registerCompare<EqOp, ascendc::CompareExtendContiguousOp, ascendc::CMPMODE::EQ, ScalarOperand::None,
                             TmpBufferUse::Passed>(registry, "eq.tensor_tensor", ApiFamily::MemBased,
                                                   kCompareMemI64TensorElementTypes)) ||
      failed(registerCompare<EqOp, ascendc::CompareExtendContiguousRegBaseOp, ascendc::CMPMODE::EQ, ScalarOperand::None,
                             TmpBufferUse::Unused>(registry, "eq.tensor_tensor.extend_reg_base", ApiFamily::RegBased,
                                                   kCompareRegElementTypes)) ||
      failed(registerCompare<EqOp, ascendc::CompareScalarExtendContiguousOp, ascendc::CMPMODE::EQ, ScalarOperand::Any,
                             TmpBufferUse::Passed>(registry, "eq.tensor_scalar", ApiFamily::MemBased,
                                                   kCompareMemElementTypes)) ||
      failed(registerCompare<EqOp, ascendc::CompareScalarExtendContiguousRegBaseOp, ascendc::CMPMODE::EQ,
                             ScalarOperand::Any, TmpBufferUse::Unused>(registry, "eq.tensor_scalar.extend_reg_base",
                                                                       ApiFamily::RegBased, kCompareRegElementTypes)) ||
      failed(registerCompare<NeOp, ascendc::CompareExtendContiguousOp, ascendc::CMPMODE::NE, ScalarOperand::None,
                             TmpBufferUse::Passed>(registry, "ne.tensor_tensor", ApiFamily::MemBased,
                                                   kCompareMemI64TensorElementTypes)) ||
      failed(registerCompare<NeOp, ascendc::CompareExtendContiguousRegBaseOp, ascendc::CMPMODE::NE, ScalarOperand::None,
                             TmpBufferUse::Unused>(registry, "ne.tensor_tensor.extend_reg_base", ApiFamily::RegBased,
                                                   kCompareRegElementTypes)) ||
      failed(registerCompare<NeOp, ascendc::CompareScalarExtendContiguousOp, ascendc::CMPMODE::NE, ScalarOperand::Any,
                             TmpBufferUse::Passed>(registry, "ne.tensor_scalar", ApiFamily::MemBased,
                                                   kCompareMemElementTypes)) ||
      failed(registerCompare<NeOp, ascendc::CompareScalarExtendContiguousRegBaseOp, ascendc::CMPMODE::NE,
                             ScalarOperand::Any, TmpBufferUse::Unused>(registry, "ne.tensor_scalar.extend_reg_base",
                                                                       ApiFamily::RegBased, kCompareRegElementTypes))) {
    return failure();
  }
  return success();
}

LogicalResult registerLessEqualCompareImplementations(ImplementationRegistry &registry) {
  if (failed(registerCompare<LtOp, ascendc::CompareExtendContiguousOp, ascendc::CMPMODE::LT, ScalarOperand::None,
                             TmpBufferUse::Passed>(registry, "lt.tensor_tensor", ApiFamily::MemBased,
                                                   kCompareMemElementTypes)) ||
      failed(registerCompare<LtOp, ascendc::CompareExtendContiguousRegBaseOp, ascendc::CMPMODE::LT, ScalarOperand::None,
                             TmpBufferUse::Unused>(registry, "lt.tensor_tensor.extend_reg_base", ApiFamily::RegBased,
                                                   kCompareRegElementTypes)) ||
      failed(registerCompare<LtOp, ascendc::CompareScalarExtendContiguousOp, ascendc::CMPMODE::LT, ScalarOperand::Rhs,
                             TmpBufferUse::Passed>(registry, "lt.tensor_scalar", ApiFamily::MemBased,
                                                   kCompareMemElementTypes)) ||
      failed(registerCompare<LtOp, ascendc::CompareScalarExtendContiguousRegBaseOp, ascendc::CMPMODE::LT,
                             ScalarOperand::Rhs, TmpBufferUse::Unused>(registry, "lt.tensor_scalar.extend_reg_base",
                                                                       ApiFamily::RegBased, kCompareRegElementTypes)) ||
      failed(registerCompare<LeOp, ascendc::CompareExtendContiguousOp, ascendc::CMPMODE::LE, ScalarOperand::None,
                             TmpBufferUse::Passed>(registry, "le.tensor_tensor", ApiFamily::MemBased,
                                                   kCompareMemI64TensorElementTypes)) ||
      failed(registerCompare<LeOp, ascendc::CompareExtendContiguousRegBaseOp, ascendc::CMPMODE::LE, ScalarOperand::None,
                             TmpBufferUse::Unused>(registry, "le.tensor_tensor.extend_reg_base", ApiFamily::RegBased,
                                                   kCompareRegElementTypes)) ||
      failed(registerCompare<LeOp, ascendc::CompareScalarExtendContiguousOp, ascendc::CMPMODE::LE, ScalarOperand::Rhs,
                             TmpBufferUse::Passed>(registry, "le.tensor_scalar", ApiFamily::MemBased,
                                                   kCompareMemElementTypes)) ||
      failed(registerCompare<LeOp, ascendc::CompareScalarExtendContiguousRegBaseOp, ascendc::CMPMODE::LE,
                             ScalarOperand::Rhs, TmpBufferUse::Unused>(registry, "le.tensor_scalar.extend_reg_base",
                                                                       ApiFamily::RegBased, kCompareRegElementTypes))) {
    return failure();
  }
  return success();
}

LogicalResult registerGreaterEqualCompareImplementations(ImplementationRegistry &registry) {
  if (failed(registerCompare<GtOp, ascendc::CompareExtendContiguousOp, ascendc::CMPMODE::GT, ScalarOperand::None,
                             TmpBufferUse::Passed>(registry, "gt.tensor_tensor", ApiFamily::MemBased,
                                                   kCompareMemI64TensorElementTypes)) ||
      failed(registerCompare<GtOp, ascendc::CompareExtendContiguousRegBaseOp, ascendc::CMPMODE::GT, ScalarOperand::None,
                             TmpBufferUse::Unused>(registry, "gt.tensor_tensor.extend_reg_base", ApiFamily::RegBased,
                                                   kCompareRegElementTypes)) ||
      failed(registerCompare<GtOp, ascendc::CompareScalarExtendContiguousOp, ascendc::CMPMODE::GT, ScalarOperand::Rhs,
                             TmpBufferUse::Passed>(registry, "gt.tensor_scalar", ApiFamily::MemBased,
                                                   kCompareMemElementTypes)) ||
      failed(registerCompare<GtOp, ascendc::CompareScalarExtendContiguousRegBaseOp, ascendc::CMPMODE::GT,
                             ScalarOperand::Rhs, TmpBufferUse::Unused>(registry, "gt.tensor_scalar.extend_reg_base",
                                                                       ApiFamily::RegBased, kCompareRegElementTypes)) ||
      failed(registerCompare<GeOp, ascendc::CompareExtendContiguousOp, ascendc::CMPMODE::GE, ScalarOperand::None,
                             TmpBufferUse::Passed>(registry, "ge.tensor_tensor", ApiFamily::MemBased,
                                                   kCompareMemI64TensorElementTypes)) ||
      failed(registerCompare<GeOp, ascendc::CompareExtendContiguousRegBaseOp, ascendc::CMPMODE::GE, ScalarOperand::None,
                             TmpBufferUse::Unused>(registry, "ge.tensor_tensor.extend_reg_base", ApiFamily::RegBased,
                                                   kCompareRegElementTypes)) ||
      failed(registerCompare<GeOp, ascendc::CompareScalarExtendContiguousOp, ascendc::CMPMODE::GE, ScalarOperand::Rhs,
                             TmpBufferUse::Passed>(registry, "ge.tensor_scalar", ApiFamily::MemBased,
                                                   kCompareMemElementTypes)) ||
      failed(registerCompare<GeOp, ascendc::CompareScalarExtendContiguousRegBaseOp, ascendc::CMPMODE::GE,
                             ScalarOperand::Rhs, TmpBufferUse::Unused>(registry, "ge.tensor_scalar.extend_reg_base",
                                                                       ApiFamily::RegBased, kCompareRegElementTypes))) {
    return failure();
  }
  return success();
}

// Legacy BrcInlineTemplateV2 restricts broadcast inputs to RemovePad's types.
// Reuse continuous RegBased APIs inside the common vector loop plan: outer
// broadcast axes carry zero input strides, including alternating/bilateral axes.
// Do not use the MemBased mask/repeat wrapper on register-based targets.
LogicalResult registerRegBasedBroadcastInlineImplementations(ImplementationRegistry &registry) {
  constexpr uint32_t types = kArithmeticElementTypes | kUI16 | kUI32 | kBF16;
  if (failed(registerBinary<AddOp, ascendc::AddL2Op>(registry, "add.broadcast_inline.reg_base", ApiFamily::RegBased,
                                                     types, ResultElementRule::Same, true)) ||
      failed(registerBinary<MulOp, ascendc::MulL2Op>(registry, "mul.broadcast_inline.reg_base", ApiFamily::RegBased,
                                                     types & ~kUI16, ResultElementRule::Same, true)) ||
      failed(registerBinary<MinimumOp, ascendc::MinL2Op>(registry, "minimum.broadcast_inline.reg_base",
                                                         ApiFamily::RegBased, types, ResultElementRule::Same, true)) ||
      failed(registerBinary<MaximumOp, ascendc::MaxL2Op>(registry, "maximum.broadcast_inline.reg_base",
                                                         ApiFamily::RegBased, types, ResultElementRule::Same, true)) ||
      failed(registerBinary<SubOp, ascendc::SubExtendRegBaseOp>(
          registry, "sub.broadcast_inline.reg_base", ApiFamily::RegBased, types, ResultElementRule::Same, true)) ||
      failed(registerBinary<DivOp, ascendc::DivExtendRegBaseOp>(registry, "div.broadcast_inline.reg_base",
                                                                ApiFamily::RegBased, kF16 | kF32,
                                                                ResultElementRule::Same, true)) ||
      failed(registerBinary<TrueDivOp, ascendc::DivExtendRegBaseOp>(registry, "truediv.broadcast_inline.reg_base",
                                                                    ApiFamily::RegBased, kF16 | kF32 | kBF16,
                                                                    ResultElementRule::Same, true))) {
    return failure();
  }
  return success();
}

LogicalResult registerBinaryElementwiseImplementations(ImplementationRegistry &registry,
                                                       ascend::instruction::SelectionPolicyRegistry *) {
  // 广播与同形 tensor 注册通过 local-view 门禁互斥；其余注册保持原有优先级。
  if (failed(registerRegBasedBroadcastInlineImplementations(registry)) ||
      failed(registerArithmeticBinaryImplementations(registry)) ||
      failed(registerUnsignedScalarArithmeticImplementations(registry)) ||
      failed(registerBitwiseAndDivisionImplementations(registry)) || failed(registerSubDivImplementations(registry)) ||
      failed(registerLogicalBinaryImplementations(registry)) ||
      failed(registerRegOnlyBinaryImplementations(registry)) ||
      failed(registerLogicalScalarImplementations(registry)) ||
      failed(registerTrueDivPowAxpyImplementations(registry)) ||
      failed(registerEqualityCompareImplementations(registry)) ||
      failed(registerLessEqualCompareImplementations(registry)) ||
      failed(registerGreaterEqualCompareImplementations(registry))) {
    return failure();
  }
  return success();
}

}  // namespace mlir::ascend::kernel
