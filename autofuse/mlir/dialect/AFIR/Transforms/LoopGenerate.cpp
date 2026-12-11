/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

//===- LoopGenerate.cpp - Generate scheduled AFIR loops --------------------===//

#include "dialect/AFIR/Transforms/LoopGenerate.h"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <limits>
#include <memory>
#include <string>
#include <utility>

#include "dialect/AFIR/Analysis/ReducePlan.h"
#include "dialect/AFIR/Analysis/ResourceIds.h"
#include "dialect/AFIR/IR/AFIR.h"
#include "dialect/AFIR/IR/SymbolicBuilder.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;

namespace {

struct AxisValues {
  Value axisSize;
  Value loopSize;
  Value tailSize;
};

struct LoopTreeNode;

struct LoopTreeItem {
  explicit LoopTreeItem(Operation *operation) : operation(operation) {}
  explicit LoopTreeItem(std::unique_ptr<LoopTreeNode> loop) : loop(std::move(loop)) {}

  Operation *operation = nullptr;
  std::unique_ptr<LoopTreeNode> loop;
};

struct LoopTreeNode {
  explicit LoopTreeNode(int64_t axisId = -1, LoopTreeNode *parent = nullptr) : axisId(axisId), parent(parent) {}

  int64_t axisId;
  LoopTreeNode *parent;
  SmallVector<LoopTreeItem> items;
};

class FunctionLoopGenerator {
 public:
  FunctionLoopGenerator(func::FuncOp func, afir::SymbolBindingMap bindings)
      : func(func), context(func.getContext()), builder(context), tilingSymbols(std::move(bindings)) {}

  LogicalResult run() {
    if (afir::hasGeneratedLoops(func)) {
      return success();
    }
    graph = func->getAttrOfType<afir::AscGraphAttrGroupsAttr>(afir::kAscGraphAttrName);
    if (!graph) {
      return func.emitError("AFIR loop generation requires ") << mlir::afir::kAscGraphAttrName;
    }
    if (!llvm::hasSingleElement(func.getBody())) {
      return func.emitError("AFIR loop generation expects a single-block function");
    }

    Block &block = func.front();
    Operation *firstAfir = findFirstAfirOperation(block);
    if (firstAfir == nullptr) {
      return success();
    }
    builder.setInsertionPoint(firstAfir);

    if (failed(collectGraphAxes()) || failed(buildLoopTree(block))) {
      return failure();
    }
    eraseDeadScheduledDimQueries();
    if (failed(hoistLoopInvariantSetup(block, firstAfir)) || failed(generateAllAxisValues())) {
      return failure();
    }
    if (failed(validateLoopTreeValueScopes())) {
      return failure();
    }

    llvm::DenseMap<int64_t, Value> axisIndices;
    if (failed(emitTree(root, builder, axisIndices))) {
      return failure();
    }
    recordAxisBindingManifest();
    return success();
  }

  // 把这一趟打过的全部轴绑定登记到 func 上，供 MemoryAllocate 的结束校验逐条核对。
  // 顺序按 (轴 id, 角色) 排序，不按物化顺序——物化顺序随循环树形状变，而清单要能逐字节
  // 比对（lit 钉的是它的内容，不是它的生成次序）。
  void recordAxisBindingManifest() {
    if (boundAxisValues.empty()) {
      return;
    }
    SmallVector<std::pair<int64_t, int64_t>> sorted(boundAxisValues.begin(), boundAxisValues.end());
    llvm::sort(sorted);
    SmallVector<Attribute> manifest;
    manifest.reserve(sorted.size());
    for (auto [axisId, role] : sorted) {
      manifest.push_back(afir::AxisBindingAttr::get(context, axisId, static_cast<afir::AxisValueRole>(role)));
    }
    func->setAttr(afir::kAxisBindingsAttrName, ArrayAttr::get(context, manifest));
  }

  void eraseDeadScheduledDimQueries() {
    SmallVector<Operation *> deadQueries;
    llvm::DenseSet<Operation *> seen;
    for (Operation *operation : scheduledOperations) {
      for (Value result : operation->getResults()) {
        for (Operation *user : result.getUsers()) {
          auto dim = dyn_cast<memref::DimOp>(user);
          if (!dim || !dim.getResult().use_empty() || !seen.insert(user).second) {
            continue;
          }
          deadQueries.push_back(user);
        }
      }
    }
    for (Operation *operation : deadQueries) {
      operation->erase();
    }
  }

 private:
  LogicalResult collectHoistableSetup(Operation *operation, Operation *firstAfir, llvm::DenseSet<Operation *> &visiting,
                                      llvm::DenseSet<Operation *> &toHoist) {
    SmallVector<Operation *> worklist{operation};
    while (!worklist.empty()) {
      Operation *current = worklist.pop_back_val();
      if (current == nullptr || current->getBlock() != firstAfir->getBlock() || isBeforeInBlock(current, firstAfir)) {
        continue;
      }
      if (scheduledOperations.count(current)) {
        return current->emitError(
            "loop-invariant setup depends on a scheduled AFIR result; values a scheduled op reads from outside the "
            "loop must be loop-invariant");
      }
      if (!visiting.insert(current).second) {
        continue;
      }
      // Movement uses block order below, not traversal order. Reverse the operands
      // to retain the recursive traversal's diagnostic order with a LIFO worklist.
      toHoist.insert(current);
      for (Value operand : llvm::reverse(current->getOperands())) {
        if (Operation *definingOp = operand.getDefiningOp()) {
          worklist.push_back(definingOp);
        }
      }
    }
    return success();
  }

  // 调度出去的 Op 会被搬进 `scf.for`，而循环本身建在第一个 AFIR Op 的位置上。所以
  // 它读到的每一个不参与调度的值都必须排在那个位置之前，否则生成的是「用在定义之前」
  // ——MLIR 的 dominance 校验当场拒收（`operand #N does not dominate this use`）。
  //
  // 种子是「操作数的定义方不是调度出去的 Op」，不是「操作数是 `memref.alloc`」：
  // `memref.alloc` 只是其中最常见的一类，`Scalar` / `IndexExpr` 建出来的常量（`arith.constant`，
  // 带符号性的整数是 `afir.scalar`）是同样的东西。它们由 bridge 按 AscGraph 的节点次序就地建，
  // 节点排在第一个搬运之后时就会落在循环后面；legacy 把这一类统一物化在 kernel 顶部
  // （`AppendConstTensorInit` 跑在 `root_loop.Generate` 之前），这里的提升就是同一件事在 MLIR
  // 这一侧的落点。
  //
  // 调度出去的 Op 自己不在种子里——它们由循环树安排位置，跨作用域的情况由
  // `validateLoopTreeValueScopes` 判。
  LogicalResult hoistLoopInvariantSetup(Block &block, Operation *firstAfir) {
    llvm::DenseSet<Operation *> visiting;
    llvm::DenseSet<Operation *> toHoist;
    for (Operation *operation : scheduledOperations) {
      for (Value operand : operation->getOperands()) {
        Operation *producer = operand.getDefiningOp();
        if (producer == nullptr || scheduledOperations.count(producer) != 0 || producer->getBlock() != &block ||
            isBeforeInBlock(producer, firstAfir)) {
          continue;
        }
        if (failed(collectHoistableSetup(producer, firstAfir, visiting, toHoist))) {
          return failure();
        }
      }
    }

    SmallVector<Operation *> blockOperations;
    blockOperations.reserve(block.getOperations().size());
    for (Operation &operation : block) {
      blockOperations.push_back(&operation);
    }
    for (Operation *operation : blockOperations) {
      if (toHoist.count(operation)) {
        operation->moveBefore(firstAfir);
      }
    }
    return success();
  }

  static bool isBeforeInBlock(Operation *operation, Operation *other) {
    for (Operation *current = operation; current != nullptr; current = current->getNextNode()) {
      if (current == other) {
        return true;
      }
    }
    return false;
  }

  // 同步族不是 payload，没有 `afir.sched`——它谈的是「这条边在哪两个 pipe 之间」，
  // 不是「这段计算落在哪个轴上」。判据写成显式的类型清单而不是「没挂 sched 就放行」：
  // 后者会让一个真忘了标注 sched 的计算 Op 静默落到循环外，而那是算错不是报错。
  static bool isSynchronizationOperation(Operation &op) {
    return isa<afir::EventRecordOp, afir::EventWaitOp, afir::PipeBarrierOp, afir::BarrierAllOp, afir::SyncAllOp>(op);
  }

  // 尺寸序言：`afir.tiling_param` 是函数里所有运行期尺寸的根（SymbolicBuilder.h），
  // `afir.symbolic_eval` 是由它们算出来的那一层（`memref.alloc(%n)` 的动态范围就取自
  // 这里）。两者既不能当插入点——那会把 `arith.muli` 排在它依赖的值之前——也不进循环树：
  // 它们没有 `afir.sched` 可言，位置由「谁都要用它」决定，不由调度决定。
  //
  // `afir.scalar` 是字面量，同样没有 `afir.sched`：bridge 按节点次序就地建，排在首个被调度
  // 算子之后的由 `hoistLoopInvariantSetup` 提上去，与 `arith.constant` 那些标量同一处理。
  static bool isSizePrologueOperation(Operation &op) {
    return isa<afir::TilingParamOp, afir::SymbolicEvalOp, afir::ScalarOp>(op);
  }

  static Operation *findFirstAfirOperation(Block &block) {
    for (Operation &op : block) {
      if (afir::isAfirOperation(&op) && !isSizePrologueOperation(op)) {
        return &op;
      }
    }
    return nullptr;
  }

  LogicalResult collectGraphAxes() {
    for (afir::AxisAttr axis : graph.getAxes()) {
      if (axis.getId() < 0) {
        return func.emitError("AFIR axis id must be non-negative");
      }
      if (!graphAxesById.try_emplace(axis.getId(), axis).second) {
        return func.emitError("duplicate AFIR axis id ") << axis.getId();
      }
    }
    // `from` 是 split / merge 的来源轴引用，`AxisAttr` 自己不校验它。下游两处
    // （`generateMergedAxisSourceIndices` 与 block 偏移那支）拿它去 `graphAxesById.lookup`
    // 后直接 `getAxisType()`，查不到就是对空属性解引用；它同时还喂给
    // `AxisBindingAttr::get`，负值只会撞在 assert 上。在这里一次判掉，两处都拿到诊断。
    for (afir::AxisAttr axis : graph.getAxes()) {
      for (int64_t sourceId : axis.getFrom()) {
        if (!graphAxesById.count(sourceId)) {
          return func.emitError("AFIR axis ") << axis.getId() << " derives from unknown axis id " << sourceId;
        }
      }
    }
    return success();
  }

  FailureOr<SmallVector<int64_t>> getScheduledLoopAxes(Operation *operation) {
    auto sched = operation->getAttrOfType<afir::ScheduleAttr>(afir::kSchedAttrName);
    if (!sched || sched.getLoopAxis() < 0) {
      operation->emitError("AFIR loop generation requires afir.sched with a loop_axis");
      return failure();
    }
    // 「loop_axis 必须出现在 axis 里」是 ScheduleAttr 的不变量，但 `ScheduleAttr::get`
    // 只在 assert 里校验它——断言关掉就构造得出违反不变量的属性。这里不能把 verifier
    // 当成唯一门禁：漏判的后果不是取到错值，而是 `std::next(end())` 越界读。
    ArrayRef<int64_t> scheduledAxes = sched.getAxis();
    auto position = llvm::find(scheduledAxes, sched.getLoopAxis());
    if (position == scheduledAxes.end()) {
      operation->emitError("afir.sched loop_axis ") << sched.getLoopAxis() << " is not present in its axis list";
      return failure();
    }
    SmallVector<int64_t> path(scheduledAxes.begin(), std::next(position));
    for (int64_t id : path) {
      if (!graphAxesById.count(id)) {
        operation->emitError("afir.sched references unknown axis ") << id;
        return failure();
      }
    }
    return path;
  }

  static bool isReduceOp(Operation *op) {
    return afir::isReductionOp(op);
  }

  // A copy on the final reduce-to-store edge inherits the reduce schedule.
  // Place it immediately before the store once all escaped accumulation axes finish.
  static void placeFinalReduceCopy(Operation &op) {
    if (!isa<afir::Ub2ubOp>(op) || !op.getResult(0).hasOneUse()) {
      return;
    }
    Operation *store = *op.getResult(0).getUsers().begin();
    Operation *reduce = op.getOperand(0).getDefiningOp();
    if (store != op.getNextNode() || !isa<afir::StoreOp>(store) || store->getOperand(0) != op.getResult(0) ||
        !isReduceOp(reduce)) {
      return;
    }
    auto copySched = op.getAttrOfType<afir::ScheduleAttr>(afir::kSchedAttrName);
    auto storeSched = store->getAttrOfType<afir::ScheduleAttr>(afir::kSchedAttrName);
    if (!copySched || !storeSched || copySched.getExecCondition() != afir::ExecCondition::NoCache ||
        copySched != reduce->getAttr(afir::kSchedAttrName) || copySched.getAxis() != storeSched.getAxis()) {
      return;
    }
    ArrayRef<int64_t> axes = copySched.getAxis();
    auto outer = llvm::find(axes, storeSched.getLoopAxis());
    auto inner = llvm::find(axes, copySched.getLoopAxis());
    if (inner == axes.end() || outer >= inner) {
      return;
    }
    auto accumulation = afir::analyzeReduceAccumulation(reduce);
    if (failed(accumulation) || !std::all_of(std::next(outer), std::next(inner), [&](int64_t axis) {
          return llvm::is_contained(accumulation->accumulationAxes, axis);
        })) {
      return;
    }
    op.setAttr(afir::kSchedAttrName,
               afir::ScheduleAttr::get(op.getContext(), axes, *outer, afir::ExecCondition::NoCache));
  }

  void placeMaterializationBoundaries(Block &block) {
    // The signature pass leaves output materialization immediately after the
    // AFIR store. Move that boundary marker with its producer so tensor SSA
    // values do not escape an scf.for region.
    for (Operation &operation : block) {
      auto destination = dyn_cast<bufferization::MaterializeInDestinationOp>(operation);
      if (!destination) {
        continue;
      }
      Operation *producer = destination.getSource().getDefiningOp();
      auto placement = operationPlacement.find(producer);
      if (placement == operationPlacement.end()) {
        continue;
      }
      placement->second->items.emplace_back(&operation);
      boundaryOperations.insert(&operation);
      operationPlacement[&operation] = placement->second;
    }
  }

  static constexpr size_t kUnaryInputCount = 1;
  static constexpr size_t kBinaryInputCount = 2;
  static constexpr int64_t kClonedAllocCount = 2;
  static constexpr unsigned kUbBufferIdSetInlineCapacity = 8;
  static constexpr unsigned kPrivateTileSubgraphInlineCapacity = 8;
  static constexpr unsigned kInterveningOpSetInlineCapacity = 16;
  using UbBufferIdSet = llvm::SmallDenseSet<int64_t, kUbBufferIdSetInlineCapacity>;
  using PrivateTileOpSet = llvm::SmallDenseSet<Operation *, kPrivateTileSubgraphInlineCapacity>;

  // 可随消费者在 tile 循环之间迁移的算子：沿 tile 轴逐 tile 一一映射，一轮算完，且是单
  // destination、单结果的 destination-style 形态。第一条由 `AFIRTilewiseMap` 正向声明
  // （理由与边界在 `AFIR.h` 的 trait 定义处），后两条问 `getOperandPartition`。
  //
  // 输入个数只决定走哪条放置路径——一元随消费者迁移、二元走 `placeStreamingBinary`——所以
  // 两个判据共用这一个函数。搬运、广播、归约都不带那一位：搬运按显式下标映射重排、广播一个
  // 输入 tile 喂多个输出 tile、归约跨轮累加。原先这里逐个点名算子，名单漏一行就静默放行。
  static bool isStreamingTileOp(Operation *op, size_t inputCount) {
    if (!afir::isTilewiseMapOp(op) || op->getNumResults() != 1) {
      return false;
    }
    auto partition = afir::getOperandPartition(op);
    return succeeded(partition) && partition->inputCount == inputCount && partition->destinationCount == 1;
  }

  static bool isStreamingBinaryOp(Operation *op) {
    return isStreamingTileOp(op, kBinaryInputCount);
  }

  static bool isUnaryStreamingTileOp(Operation *op) {
    return isStreamingTileOp(op, kUnaryInputCount);
  }

  static void removeEmptyLoopNode(LoopTreeNode *node) {
    if (!node || !node->items.empty() || !node->parent) {
      return;
    }
    llvm::erase_if(node->parent->items, [&](const LoopTreeItem &item) { return item.loop.get() == node; });
  }

  bool isNextScheduledLoop(afir::ScheduleAttr schedule, ArrayRef<int64_t> path) {
    auto axes = schedule.getAxis();
    auto outer = llvm::find(axes, schedule.getLoopAxis());
    return !path.empty() && outer != axes.end() && std::next(outer) != axes.end() && *std::next(outer) == path.back() &&
           axes.take_front(std::distance(axes.begin(), std::next(outer))) == path.drop_back();
  }

  bool canStreamBinaryInput(Operation *producer, LoopTreeNode *producerScope, LoopTreeNode *current) {
    if (!producerScope || (!isa_and_nonnull<afir::LoadOp>(producer) && !isUnaryStreamingTileOp(producer) &&
                           !isStreamingBinaryOp(producer))) {
      return false;
    }
    return producerScope == current || isPrecedingSiblingLoop(producerScope, current);
  }

  std::optional<int64_t> findPoppedTileAxis(afir::ScheduleAttr schedule, ArrayRef<int64_t> path) {
    auto axes = schedule.getAxis();
    auto outer = llvm::find(axes, schedule.getLoopAxis());
    if (path.empty() || outer == axes.end() || std::next(outer) == axes.end() || *outer != path.back() ||
        axes.take_front(std::distance(axes.begin(), std::next(outer))) != path) {
      return std::nullopt;
    }
    int64_t nextAxis = *std::next(outer);
    afir::AxisAttr axis = graphAxesById.lookup(nextAxis);
    if (!axis || axis.getAxisType() != afir::AxisType::TileOuter) {
      return std::nullopt;
    }
    return nextAxis;
  }

  // A reduced operand can be invariant on a tile axis that the other operand
  // and result still traverse. Keep the binary op in the streaming input's
  // loop so it consumes each tile before the input buffer is reused.
  void placeStreamingBinary(Operation &op, SmallVectorImpl<LoopTreeNode *> &loopNodeStack,
                            SmallVectorImpl<int64_t> &currentPath) {
    if (!isStreamingBinaryOp(&op)) {
      return;
    }
    auto sched = op.getAttrOfType<afir::ScheduleAttr>(afir::kSchedAttrName);
    if (!sched) {
      return;
    }
    auto inputs = op.getAttrOfType<ArrayAttr>(afir::kOperandDescsAttrName);
    auto outputs = op.getAttrOfType<ArrayAttr>(afir::kDestinationDescsAttrName);
    ValueRange values = op.getOperands().take_front(kBinaryInputCount);
    if (!inputs || inputs.size() != values.size() || !outputs || outputs.size() != 1) {
      return;
    }
    if (isNextScheduledLoop(sched, currentPath)) {
      const int64_t axisId = currentPath.back();
      const auto type = graphAxesById.lookup(axisId).getAxisType();
      if ((type == afir::AxisType::TileOuter || type == afir::AxisType::Merged) &&
          streamingLoopStride(outputs[0], axisId) == AxisStride::Streaming) {
        placeStreamingBinaryInTile(op, loopNodeStack.back(), sched, values, inputs, axisId,
                                   /*requiresCompletedReduction=*/type == afir::AxisType::Merged);
        return;
      }
    }
    if (auto nextAxis = findPoppedTileAxis(sched, currentPath);
        nextAxis && tileAxisStride(outputs[0], *nextAxis) == AxisStride::Streaming) {
      placeStreamingBinaryAfterOuterOp(op, loopNodeStack, currentPath, sched, values, inputs, *nextAxis);
    }
  }

  static bool hasMatchingExecCondition(Operation *producer, afir::ScheduleAttr sched) {
    auto prodSched =
        producer ? producer->getAttrOfType<afir::ScheduleAttr>(afir::kSchedAttrName) : afir::ScheduleAttr();
    return prodSched && prodSched.getExecCondition() == sched.getExecCondition();
  }

  FailureOr<SmallVector<Operation *>> collectOuterOpStreamingTile(Operation &op, Operation *producer,
                                                                  Operation *otherProducer, LoopTreeNode *producerScope,
                                                                  LoopTreeNode *parent, int64_t axisId,
                                                                  Operation *&reduceOut) {
    LoopTreeNode *otherScope = operationPlacement.lookup(otherProducer);
    if (otherScope && otherScope->parent == parent && otherScope->axisId == axisId &&
        !isa<afir::LoadOp>(otherProducer)) {
      auto accumulation = afir::analyzeReduceAccumulation(otherProducer);
      if (failed(accumulation) || !llvm::is_contained(accumulation->accumulationAxes, axisId)) {
        return failure();
      }
      reduceOut = otherProducer;
      return getStreamingTileOperations(producer, otherProducer, &op, otherScope);
    }
    if (!otherScope || isAncestor(otherScope, parent)) {
      reduceOut = nullptr;
      return collectPrivateTileChain(producer, &op, producerScope);
    }
    return failure();
  }

  // 外层算子（如归约后的 ln/truediv）可能提前将循环栈弹回外层；若二元算子的流式输入私有链
  // 位于当前外层循环的直属子 tile 循环内，且另一操作数沿该轴不变（已完成归约或已位于外层），
  // 则在外层循环末尾新开兄弟 tile 循环并迁入私有链。
  void placeStreamingBinaryAfterOuterOp(Operation &op, SmallVectorImpl<LoopTreeNode *> &loopNodeStack,
                                        SmallVectorImpl<int64_t> &currentPath, afir::ScheduleAttr sched,
                                        ValueRange values, ArrayAttr inputs, int64_t axisId) {
    LoopTreeNode *parent = loopNodeStack.back();
    for (auto [index, value] : llvm::enumerate(values)) {
      Operation *producer = value.getDefiningOp();
      const size_t other = values.size() - 1 - index;
      LoopTreeNode *producerScope = operationPlacement.lookup(producer);
      if (!producerScope || producerScope->parent != parent || producerScope->axisId != axisId ||
          !hasMatchingExecCondition(producer, sched) || !canStreamBinaryInput(producer, producerScope, producerScope) ||
          tileAxisStride(inputs[index], axisId) != AxisStride::Streaming) {
        continue;
      }
      Operation *otherProducer = values[other].getDefiningOp();
      if (tileAxisStride(inputs[other], axisId) != AxisStride::Invariant) {
        continue;
      }
      Operation *reduce = nullptr;
      auto tile = collectOuterOpStreamingTile(op, producer, otherProducer, producerScope, parent, axisId, reduce);
      if (failed(tile) || hasConflictingNonQueueUbReuse(*tile, op, reduce, producerScope, parent)) {
        return;
      }
      auto next = std::make_unique<LoopTreeNode>(axisId, parent);
      for (Operation *operation : *tile) {
        next->items.emplace_back(operation);
        operationPlacement[operation] = next.get();
      }
      llvm::erase_if(producerScope->items, [&](const auto &item) { return llvm::is_contained(*tile, item.operation); });
      removeEmptyLoopNode(producerScope);
      LoopTreeNode *nextPtr = next.get();
      parent->items.emplace_back(std::move(next));
      loopNodeStack.push_back(nextPtr);
      currentPath.push_back(axisId);
      op.setAttr(afir::kSchedAttrName,
                 afir::ScheduleAttr::get(context, sched.getAxis(), axisId, sched.getExecCondition()));
      return;
    }
  }

  void placeStreamingBinaryInTile(Operation &op, LoopTreeNode *&current, afir::ScheduleAttr sched, ValueRange values,
                                  ArrayAttr inputs, int64_t axisId, bool requiresCompletedReduction) {
    for (auto [index, value] : llvm::enumerate(values)) {
      Operation *producer = value.getDefiningOp();
      const size_t other = values.size() - 1 - index;
      auto *producerScope = operationPlacement.lookup(producer);
      // 仅当本操作数沿当前 tile 轴流式变化且来源可安全落入本 tile 循环时，才把二元算子拉入该循环。
      if (!hasMatchingExecCondition(producer, sched) || !canStreamBinaryInput(producer, producerScope, current) ||
          streamingLoopStride(inputs[index], axisId) != AxisStride::Streaming) {
        continue;
      }
      Operation *otherProducer = values[other].getDefiningOp();
      const auto otherStride = streamingLoopStride(inputs[other], axisId);
      const bool otherInSameLoop = operationPlacement.lookup(otherProducer) == current;
      // 若另一操作数同样按 tile 轴流式变化，必须在同一循环中定义，否则仍会跨循环引用。
      if (otherStride == AxisStride::Streaming && !otherInSameLoop) {
        continue;
      }
      // 另一操作数在 tile 轴上不变且由当前循环内的归约产出时，需先结束当前归约循环，
      // 再开兄弟循环重载流式输入并消费归约结果，避免读到未累加完成的中间值。
      const bool needsCompletedReduction =
          otherStride == AxisStride::Invariant && otherInSameLoop && !isa<afir::LoadOp>(otherProducer);
      // 合并轴可能同时含有并行轴和归约轴。仅复用已完成归约的分离路径，
      // 由 separateCompletedReduction 证明整个合并轴都参与累加。
      if (requiresCompletedReduction && !needsCompletedReduction) {
        continue;
      }
      // A completed sibling reduction lets the existing tile-input placement
      // move the streaming input chain into the current loop.
      const bool hasCompletedReduction =
          producerScope != current && otherStride == AxisStride::Invariant &&
          isCompletedSiblingReduction(otherProducer, operationPlacement.lookup(otherProducer), current);
      if (otherStride == AxisStride::Unknown ||
          (producerScope != current && !needsCompletedReduction && !hasCompletedReduction) ||
          (needsCompletedReduction && !separateCompletedReduction(op, producer, otherProducer, current))) {
        return;
      }
      op.setAttr(afir::kSchedAttrName,
                 afir::ScheduleAttr::get(context, sched.getAxis(), axisId, sched.getExecCondition()));
      return;
    }
  }

  bool isReadOnlyKernelInput(Value value) {
    auto source = dyn_cast<BlockArgument>(value);
    if (!source || source.getOwner() != &func.front()) {
      return false;
    }
    auto argument = afir::getKernelArgAttr(func, source.getArgNumber());
    return argument && argument.getRole() == afir::KernelArgRole::Input;
  }

  bool isSafeExternalInvariantOperand(Value value, Attribute operandDesc, LoopTreeNode *scope) {
    if (tileAxisStride(operandDesc, scope->axisId) != AxisStride::Invariant) {
      return false;
    }
    Operation *producer = value.getDefiningOp();
    if (!producer || !operationPlacement.count(producer)) {
      return true;
    }
    LoopTreeNode *producerScope = operationPlacement.lookup(producer);
    if (producerScope != scope && isAncestor(producerScope, scope)) {
      return true;
    }
    return isCompletedSiblingReduction(producer, producerScope, scope);
  }

  static bool isCompletedSiblingReduction(Operation *producer, LoopTreeNode *producerScope, LoopTreeNode *scope) {
    if (!isPrecedingSiblingLoop(producerScope, scope)) {
      return false;
    }
    auto accumulation = afir::analyzeReduceAccumulation(producer);
    return succeeded(accumulation) && llvm::is_contained(accumulation->accumulationAxes, scope->axisId);
  }

  LogicalResult collectPrivateStreamingBinaryInputs(Operation *node, LoopTreeNode *scope,
                                                    SmallVectorImpl<Operation *> &inputsOut) {
    auto inputs = node->getAttrOfType<ArrayAttr>(afir::kOperandDescsAttrName);
    ValueRange values = node->getOperands().take_front(kBinaryInputCount);
    if (!inputs || inputs.size() != values.size()) {
      return failure();
    }
    bool foundStreamingInput = false;
    for (auto [index, value] : llvm::enumerate(values)) {
      Operation *defOp = value.getDefiningOp();
      if (defOp && operationPlacement.lookup(defOp) == scope) {
        foundStreamingInput = true;
        if (!llvm::is_contained(inputsOut, defOp)) {
          inputsOut.push_back(defOp);
        }
      } else if (!isSafeExternalInvariantOperand(value, inputs[index], scope)) {
        return failure();
      }
    }
    return success(foundStreamingInput);
  }

  LogicalResult collectPrivateTileNodeInputs(Operation *node, LoopTreeNode *scope,
                                             SmallVectorImpl<Operation *> &inputsOut) {
    if (auto load = dyn_cast<afir::LoadOp>(node)) {
      return success(isReadOnlyKernelInput(load.getInput()));
    }
    if (isUnaryStreamingTileOp(node)) {
      Operation *input = node->getOperand(0).getDefiningOp();
      if (!input) {
        return failure();
      }
      inputsOut.push_back(input);
      return success();
    }
    if (isStreamingBinaryOp(node)) {
      return collectPrivateStreamingBinaryInputs(node, scope, inputsOut);
    }
    return failure();
  }

  static FailureOr<SmallVector<Operation *>> orderClosedPrivateTileSubgraph(
      Operation *producer, llvm::function_ref<bool(Operation *)> isTargetUser, LoopTreeNode *scope,
      const PrivateTileOpSet &visited) {
    for (Operation *node : visited) {
      const bool closedToConsumer = llvm::all_of(node->getResult(0).getUsers(), [&](Operation *user) {
        return node == producer ? isTargetUser(user) : visited.contains(user);
      });
      if (!closedToConsumer) {
        return failure();
      }
    }

    SmallVector<Operation *> ordered;
    ordered.reserve(visited.size());
    for (const LoopTreeItem &item : scope->items) {
      if (item.operation != nullptr && visited.contains(item.operation)) {
        ordered.push_back(item.operation);
      }
    }
    if (ordered.size() != visited.size()) {
      return failure();
    }
    return ordered;
  }

  // Collect a closed private tile subgraph (including multi-input and repeated-operand
  // streaming binary ops) that can read the same GM tile(s) again after a reduction.
  FailureOr<SmallVector<Operation *>> collectPrivateTileChain(Operation *producer, LoopTreeNode *scope,
                                                              llvm::function_ref<bool(Operation *)> isTargetUser) {
    auto schedule = producer->getAttrOfType<afir::ScheduleAttr>(afir::kSchedAttrName);
    if (!schedule) {
      return failure();
    }
    PrivateTileOpSet visited;
    SmallVector<Operation *> worklist{producer};
    while (!worklist.empty()) {
      Operation *node = worklist.pop_back_val();
      if (!visited.insert(node).second) {
        continue;
      }
      if (operationPlacement.lookup(node) != scope || node->getNumResults() != 1 ||
          node->getAttr(afir::kSchedAttrName) != schedule || node->getResult(0).use_empty()) {
        return failure();
      }
      auto partition = afir::getOperandPartition(node);
      if (failed(partition) || partition->destinationCount != 1 || !partition->destinations(node).front().hasOneUse()) {
        return failure();
      }
      SmallVector<Operation *, kBinaryInputCount> nodeInputs;
      if (failed(collectPrivateTileNodeInputs(node, scope, nodeInputs))) {
        return failure();
      }
      for (Operation *input : nodeInputs) {
        if (!visited.contains(input)) {
          worklist.push_back(input);
        }
      }
    }
    return orderClosedPrivateTileSubgraph(producer, isTargetUser, scope, visited);
  }

  FailureOr<SmallVector<Operation *>> collectPrivateTileChain(Operation *producer, Operation *consumer,
                                                              LoopTreeNode *scope) {
    return collectPrivateTileChain(producer, scope, [&](Operation *user) { return user == consumer; });
  }

  static bool isChainSuffixAfterReduce(const LoopTreeNode *current, Operation *reduce, ArrayRef<Operation *> chain) {
    if (current->items.size() <= chain.size()) {
      return false;
    }
    auto suffix = ArrayRef<LoopTreeItem>(current->items).take_back(chain.size());
    if (!std::equal(suffix.begin(), suffix.end(), chain.begin(),
                    [](const LoopTreeItem &item, Operation *op) { return item.operation == op; })) {
      return false;
    }
    // The closed suffix has no users in the retained loop. Its external reads
    // are invariant, and every retained op already precedes the suffix in the
    // last iteration. Splitting preserves that order and relies on the planned
    // UB lifetimes for values that outlive the loop. Do not split across explicit
    // synchronization or nested loops.
    auto prefix = ArrayRef<LoopTreeItem>(current->items).drop_back(chain.size());
    for (const LoopTreeItem &item : llvm::reverse(prefix)) {
      if (!item.operation || isSynchronizationOperation(*item.operation)) {
        return false;
      }
      if (item.operation == reduce) {
        return true;
      }
    }
    return false;
  }

  FailureOr<SmallVector<Operation *>> getStreamingTileOperations(Operation *producer, Operation *reduce,
                                                                 Operation *consumer, LoopTreeNode *current) {
    // 即使 producer 是位于当前循环末尾的 LoadOp，也必须经由 collectPrivateTileChain
    // 校验 isReadOnlyKernelInput、单一使用者与私有 destination，防止推后读到被改写的 GM。
    if (isa<afir::LoadOp>(producer) && !current->items.empty() && current->items.back().operation == producer) {
      return collectPrivateTileChain(producer, consumer, current);
    }
    auto *previous = operationPlacement.lookup(producer);
    if (!previous) {
      return failure();
    }
    auto chain = collectPrivateTileChain(producer, consumer, previous);
    if (failed(chain) || current->items.empty() || !isReduceOp(reduce)) {
      return failure();
    }
    if (previous == current && isChainSuffixAfterReduce(current, reduce, *chain)) {
      return chain;
    }
    if (current->items.back().operation != reduce) {
      return failure();
    }
    if (previous != current) {
      return chain;
    }
    auto first = llvm::find_if(current->items, [&](const auto &item) { return item.operation == chain->front(); });
    if (first == current->items.end() ||
        !llvm::all_of(llvm::make_range(first, std::prev(current->items.end())), [](const LoopTreeItem &item) {
          return isa_and_nonnull<afir::LoadOp>(item.operation) || isUnaryStreamingTileOp(item.operation) ||
                 isStreamingBinaryOp(item.operation);
        })) {
      return failure();
    }
    return chain;
  }

  static std::optional<int64_t> getNonQueueUbBufferId(Value value) {
    if (!value) {
      return std::nullopt;
    }
    if (Value tied = afir::getTiedDestination(value)) {
      value = tied;
    }
    auto buffer = afir::getBufferDescAttr(value);
    if (!buffer || !buffer.getSpace() || buffer.getSpace().getValue() != afir::Space::UB ||
        afir::isCanonicalQueueResource(buffer) || buffer.getBufferId() < 0) {
      return std::nullopt;
    }
    return buffer.getBufferId();
  }

  static void collectWrittenNonQueueUbBufferIds(Operation *op, UbBufferIdSet &ids, bool includeTemporary = true) {
    auto partition = afir::getOperandPartition(op);
    if (failed(partition)) {
      return;
    }
    for (Value dest : partition->destinations(op)) {
      if (auto id = getNonQueueUbBufferId(dest)) {
        ids.insert(*id);
      }
    }
    if (!includeTemporary) {
      return;
    }
    const unsigned tmpBegin = partition->inputCount + partition->destinationCount;
    for (Value tmp : op->getOperands().slice(tmpBegin, partition->tmpBufferCount)) {
      if (auto id = getNonQueueUbBufferId(tmp)) {
        ids.insert(*id);
      }
    }
  }

  static void collectSubtreeOperations(const LoopTreeNode *node, SmallVectorImpl<Operation *> &ops) {
    for (const LoopTreeItem &item : node->items) {
      if (item.operation != nullptr) {
        ops.push_back(item.operation);
      } else if (item.loop) {
        collectSubtreeOperations(item.loop.get(), ops);
      }
    }
  }

  static void collectInterveningOperations(ArrayRef<Operation *> tile, LoopTreeNode *previous, LoopTreeNode *current,
                                           SmallVectorImpl<Operation *> &intervening) {
    bool seenTileStart = false;
    for (const LoopTreeItem &item : previous->items) {
      if (item.operation == tile.front()) {
        seenTileStart = true;
      }
      if (!seenTileStart) {
        continue;
      }
      if (item.operation != nullptr) {
        if (!llvm::is_contained(tile, item.operation)) {
          intervening.push_back(item.operation);
        }
      } else if (item.loop) {
        collectSubtreeOperations(item.loop.get(), intervening);
      }
    }
    if (previous == current) {
      return;
    }
    LoopTreeNode *parent = (current == previous->parent) ? current : current->parent;
    if (!parent) {
      return;
    }
    bool between = false;
    for (const LoopTreeItem &item : parent->items) {
      if (item.loop.get() == previous) {
        between = true;
        continue;
      }
      if (!between) {
        continue;
      }
      if (item.operation != nullptr) {
        intervening.push_back(item.operation);
      } else if (item.loop) {
        collectSubtreeOperations(item.loop.get(), intervening);
      }
      if (current != parent && item.loop.get() == current) {
        break;
      }
    }
  }

  static void collectTileNonQueueUbIds(ArrayRef<Operation *> tile, UbBufferIdSet &externalReadIds,
                                       UbBufferIdSet &tileWrittenIds) {
    for (Operation *op : tile) {
      collectWrittenNonQueueUbBufferIds(op, tileWrittenIds);
      auto partition = afir::getOperandPartition(op);
      if (failed(partition)) {
        continue;
      }
      for (Value input : partition->inputs(op)) {
        if (llvm::is_contained(tile, input.getDefiningOp())) {
          continue;
        }
        if (auto id = getNonQueueUbBufferId(input)) {
          externalReadIds.insert(*id);
        }
      }
    }
  }

  static void collectInterveningAndLiveUbIds(ArrayRef<Operation *> tile, ArrayRef<Operation *> intervening,
                                             Operation &consumer, Operation *reduce,
                                             UbBufferIdSet &interveningWrittenIds, UbBufferIdSet &liveAfterCurrentIds) {
    llvm::SmallDenseSet<Operation *, kInterveningOpSetInlineCapacity> interveningSet(intervening.begin(),
                                                                                     intervening.end());
    for (Operation *op : intervening) {
      collectWrittenNonQueueUbBufferIds(op, interveningWrittenIds);
      for (Value result : op->getResults()) {
        bool escapesIntervening = llvm::any_of(result.getUsers(), [&](Operation *user) {
          return !interveningSet.contains(user) && !llvm::is_contained(tile, user);
        });
        if (escapesIntervening) {
          if (auto id = getNonQueueUbBufferId(result)) {
            liveAfterCurrentIds.insert(*id);
          }
        }
      }
    }
    if (reduce != nullptr) {
      for (Value result : reduce->getResults()) {
        if (auto id = getNonQueueUbBufferId(result)) {
          liveAfterCurrentIds.insert(*id);
        }
      }
    }
    if (auto consumerPartition = afir::getOperandPartition(&consumer); succeeded(consumerPartition)) {
      for (Value input : consumerPartition->inputs(&consumer)) {
        if (!llvm::is_contained(tile, input.getDefiningOp())) {
          if (auto id = getNonQueueUbBufferId(input)) {
            liveAfterCurrentIds.insert(*id);
          }
        }
      }
    }
  }

  // 非队列 UB 资源按 buffer_id 物理复用同一 TBuf：推迟私有链跨过中间算子与归约循环时，
  // 必须确保外部操作数不被中间算子覆写，且私有链自身写入不覆写后续仍存活的归约结果。
  static bool hasConflictingNonQueueUbReuse(ArrayRef<Operation *> tile, Operation &consumer, Operation *reduce,
                                            LoopTreeNode *previous, LoopTreeNode *current) {
    SmallVector<Operation *> intervening;
    collectInterveningOperations(tile, previous, current, intervening);

    UbBufferIdSet externalReadIds;
    UbBufferIdSet tileWrittenIds;
    collectTileNonQueueUbIds(tile, externalReadIds, tileWrittenIds);

    UbBufferIdSet interveningWrittenIds;
    UbBufferIdSet liveAfterCurrentIds;
    collectInterveningAndLiveUbIds(tile, intervening, consumer, reduce, interveningWrittenIds, liveAfterCurrentIds);

    return llvm::any_of(externalReadIds, [&](int64_t id) { return interveningWrittenIds.contains(id); }) ||
           llvm::any_of(tileWrittenIds, [&](int64_t id) { return liveAfterCurrentIds.contains(id); });
  }

  bool separateCompletedReduction(Operation &consumer, Operation *producer, Operation *reduce, LoopTreeNode *&current) {
    if (!isReduceOp(reduce)) {
      return false;
    }
    auto accumulation = afir::analyzeReduceAccumulation(reduce);
    if (failed(accumulation) || !llvm::is_contained(accumulation->accumulationAxes, current->axisId)) {
      return false;
    }
    auto tile = getStreamingTileOperations(producer, reduce, &consumer, current);
    LoopTreeNode *previous = operationPlacement.lookup(producer);
    auto *parent = current->parent;
    auto next = std::make_unique<LoopTreeNode>(current->axisId, parent);
    if (succeeded(tile)) {
      if (hasConflictingNonQueueUbReuse(*tile, consumer, reduce, previous, current)) {
        return false;
      }
      for (Operation *operation : *tile) {
        next->items.emplace_back(operation);
        operationPlacement[operation] = next.get();
      }
      llvm::erase_if(previous->items, [&](const auto &item) { return llvm::is_contained(*tile, item.operation); });
      removeEmptyLoopNode(previous);
    } else if (!reloadSharedReductionInput(consumer, producer, previous, current, next.get())) {
      return false;
    }
    current = next.get();
    parent->items.emplace_back(std::move(next));
    return true;
  }

  enum class AxisStride { Unknown, Invariant, Streaming };

  static AxisStride tileAxisStride(Attribute attr, int64_t axis) {
    auto desc = dyn_cast<afir::TensorDescAttr>(attr);
    if (!desc || desc.getStrides().size() != desc.getAxis().size()) {
      return AxisStride::Unknown;
    }
    auto iter = llvm::find(desc.getAxis(), axis);
    if (iter == desc.getAxis().end()) {
      return AxisStride::Unknown;
    }
    auto stride = desc.getStrides()[iter - desc.getAxis().begin()];
    if (!stride) {
      return AxisStride::Unknown;
    }
    return afir::isZeroExpr(stride) ? AxisStride::Invariant : AxisStride::Streaming;
  }

  // Merged loop indices are decomposed into source indices when emitted. A
  // descriptor with no merged-axis entry is invariant only if every source
  // has zero stride; missing source metadata cannot prove either placement.
  AxisStride streamingLoopStride(Attribute attr, int64_t axisId) {
    const AxisStride direct = tileAxisStride(attr, axisId);
    if (direct != AxisStride::Unknown) {
      return direct;
    }
    auto axis = graphAxesById.lookup(axisId);
    if (!axis || axis.getAxisType() != afir::AxisType::Merged || axis.getFrom().empty()) {
      return AxisStride::Unknown;
    }
    AxisStride combined = AxisStride::Invariant;
    for (int64_t sourceId : axis.getFrom()) {
      const AxisStride source = tileAxisStride(attr, sourceId);
      if (source == AxisStride::Unknown) {
        return AxisStride::Unknown;
      }
      if (source == AxisStride::Streaming) {
        combined = AxisStride::Streaming;
      }
    }
    return combined;
  }

  // Two tile broadcasts feeding the same minimum must stay in the same
  // loop. Pull the later broadcast down when its cached input is already there.
  void placePairedTileBroadcast(Operation &op, LoopTreeNode *current, ArrayRef<int64_t> path) {
    auto broadcast = dyn_cast<afir::BroadcastOp>(op);
    if (!broadcast || path.empty() || !broadcast.getResult().hasOneUse()) {
      return;
    }
    auto minimum = dyn_cast<afir::MinimumOp>(*broadcast.getResult().getUsers().begin());
    auto load = broadcast.getInput().getDefiningOp<afir::LoadOp>();
    if (!minimum || !load || operationPlacement.lookup(load) != current) {
      return;
    }
    Value other = minimum.getLhs() == broadcast.getResult() ? minimum.getRhs() : minimum.getLhs();
    auto paired = other.getDefiningOp<afir::BroadcastOp>();
    if (!paired || operationPlacement.lookup(paired) != current) {
      return;
    }
    auto schedule = op.getAttrOfType<afir::ScheduleAttr>(afir::kSchedAttrName);
    auto pairedSchedule = paired->getAttrOfType<afir::ScheduleAttr>(afir::kSchedAttrName);
    auto loadSchedule = load->getAttrOfType<afir::ScheduleAttr>(afir::kSchedAttrName);
    auto minimumSchedule = minimum->getAttrOfType<afir::ScheduleAttr>(afir::kSchedAttrName);
    if (matchesPairedBroadcastSchedule(schedule, pairedSchedule, loadSchedule, minimumSchedule, path.back()) &&
        isNextScheduledLoop(schedule, path)) {
      op.setAttr(afir::kSchedAttrName, loadSchedule);
    }
  }

  // 仅当成对 broadcast 与对应 load 共享同一缓存执行条件与调度轴序列，且消费它们的 minimum
  // 已经落在该 tile 轴循环（axisId）内时，才把滞后的 broadcast 下移到同一循环。
  bool matchesPairedBroadcastSchedule(afir::ScheduleAttr schedule, afir::ScheduleAttr paired, afir::ScheduleAttr load,
                                      afir::ScheduleAttr minimum, int64_t axisId) {
    return schedule && paired && load && minimum && schedule.getExecCondition() != afir::ExecCondition::NoCache &&
           schedule.getExecCondition() == load.getExecCondition() && paired == load &&
           schedule.getAxis() == load.getAxis() && minimum.getAxis() == schedule.getAxis() &&
           minimum.getLoopAxis() == axisId;
  }

  bool hasInvariantTileDestination(Operation *op, int64_t axisId) {
    auto axis = graphAxesById.lookup(axisId);
    auto dest = op->getAttrOfType<ArrayAttr>(afir::kDestinationDescsAttrName);
    return axis.getAxisType() == afir::AxisType::TileOuter && dest && dest.size() == 1 &&
           tileAxisStride(dest[0], axisId) == AxisStride::Invariant &&
           tileAxisStride(dest[0], axis.getSplitPairOtherId()) == AxisStride::Invariant;
  }

  // A load of an invariant GM input can leave the tile loop if its sole
  // consumer runs in the parent, or move into a following sibling tile loop,
  // when its destination is private to the load.
  void placeInvariantInputLoads(Operation &consumer, LoopTreeNode *scope) {
    for (Value operand : consumer.getOperands()) {
      auto load = operand.getDefiningOp<afir::LoadOp>();
      if (!load || !operand.hasOneUse() || !load.getDestination() || !load.getDestination().hasOneUse()) {
        continue;
      }
      auto *previous = operationPlacement.lookup(load);
      const bool hoistToParent = previous && previous->parent == scope;
      const bool moveToSibling = previous && isPrecedingSiblingLoop(previous, scope);
      if ((!hoistToParent && !moveToSibling) || !isReadOnlyKernelInput(load.getInput()) || previous->items.empty()) {
        continue;
      }
      auto sched = load->getAttrOfType<afir::ScheduleAttr>(afir::kSchedAttrName);
      if (!sched || !keepsLoadCacheCondition(sched, consumer) || !llvm::is_contained(sched.getAxis(), scope->axisId) ||
          !hasInvariantTileDestination(load, previous->axisId)) {
        continue;
      }
      const bool needsUbCheck = moveToSibling || previous->items.back().operation != load;
      if (needsUbCheck && hasConflictingNonQueueUbReuse(ArrayRef<Operation *>{load.getOperation()}, consumer, nullptr,
                                                        previous, scope)) {
        continue;
      }
      llvm::erase_if(previous->items, [&](const LoopTreeItem &item) { return item.operation == load; });
      removeEmptyLoopNode(previous);
      scope->items.emplace_back(load);
      operationPlacement[load] = scope;
      load->setAttr(afir::kSchedAttrName,
                    afir::ScheduleAttr::get(context, sched.getAxis(), scope->axisId, sched.getExecCondition()));
    }
  }

  // A shared conversion cannot be moved out of a loop that still uses it.
  // Rebuild a private local view for the consumer in the later tile loop.
  //
  // 消费者的判据是「流式二元算子」，不是点名 ge / eq：这里要的只是「两个输入里有一个是被
  // 别人共享、搬不走的 cast」，与比较语义无关，下面也按 `kBinaryInputCount` 取操作数。
  void rebuildSharedCastForStreamingBinary(Operation &consumer, LoopTreeNode *scope) {
    auto target = consumer.getAttrOfType<afir::ScheduleAttr>(afir::kSchedAttrName);
    if (!isStreamingBinaryOp(&consumer) || !target || target.getExecCondition() != afir::ExecCondition::NoCache) {
      return;
    }
    // 两个操作数可能指向同一份共享 cast（`mul %c, %c` 这类求平方的形态）。逐个操作数各克隆
    // 一次会建出两份读同一块只读 tile 的副本；更糟的是当这份 cast 只被这两个操作数使用时，
    // 第一次改写之后它就只剩一个使用者，下面那条 `hasOneUse()` 会把第二个操作数整个跳过，
    // 留下一个指向兄弟循环的跨作用域引用。所以按 cast 结果记下已经建好的副本，同一份只克隆
    // 一次、两处操作数一起改写。
    llvm::SmallDenseMap<Value, Value, kBinaryInputCount> rebuilt;
    for (OpOperand &operand : consumer.getOpOperands().take_front(kBinaryInputCount)) {
      if (Value replacement = rebuilt.lookup(operand.get())) {
        operand.set(replacement);
        continue;
      }
      auto cast = operand.get().getDefiningOp<afir::CastOp>();
      auto load = cast ? cast.getInput().getDefiningOp<afir::LoadOp>() : afir::LoadOp{};
      auto *previous = cast ? operationPlacement.lookup(cast) : nullptr;
      if (!load || !previous || previous == scope || previous->parent != scope->parent ||
          previous->axisId != scope->axisId || operationPlacement.lookup(load) != previous ||
          cast.getResult().hasOneUse() || !load.getResult().hasOneUse() || !isReadOnlyKernelInput(load.getInput())) {
        continue;
      }
      if (canCloneSharedCastTileSchedule(cast, load, target)) {
        const Value shared = cast.getResult();
        cloneSharedCastTileInput(operand, load, cast, target, scope);
        if (operand.get() != shared) {
          rebuilt.try_emplace(shared, operand.get());
        }
      }
    }
  }

  bool canCloneSharedCastTileSchedule(afir::CastOp cast, afir::LoadOp load, afir::ScheduleAttr target) {
    auto schedule = cast->getAttrOfType<afir::ScheduleAttr>(afir::kSchedAttrName);
    return schedule && schedule.getAxis() == target.getAxis() && schedule.getLoopAxis() == target.getLoopAxis() &&
           schedule.getExecCondition() != afir::ExecCondition::NoCache &&
           load->getAttr(afir::kSchedAttrName) == schedule;
  }

  // A read-only GM tile can be loaded again after the reduction. Keep the
  // original load for its in-loop users, with an independent reuse ID for the reload.
  bool reloadSharedReductionInput(Operation &consumer, Operation *producer, LoopTreeNode *previous,
                                  LoopTreeNode *current, LoopTreeNode *next) {
    auto load = dyn_cast_or_null<afir::LoadOp>(producer);
    if (!load || previous != current || !isReadOnlyKernelInput(load.getInput())) {
      return false;
    }
    auto schedule = load->getAttrOfType<afir::ScheduleAttr>(afir::kSchedAttrName);
    auto alloc = getPrivateQueueAlloc(load.getDestination());
    if (!schedule || schedule.getExecCondition() != afir::ExecCondition::NoCache || !alloc ||
        !llvm::any_of(load.getResult().getUsers(),
                      [&](Operation *user) { return operationPlacement.lookup(user) == current; }) ||
        !reserveQueueReuseIds(1)) {
      return false;
    }
    OpBuilder cloner(&consumer);
    IRMapping mapping;
    cloneQueueAlloc(alloc, cloner, mapping);
    cloneTileOperation(producer, schedule, next, cloner, mapping);
    for (OpOperand &operand : consumer.getOpOperands().take_front(kBinaryInputCount)) {
      if (operand.get() == load.getResult()) {
        operand.set(mapping.lookup(load.getResult()));
      }
    }
    return true;
  }

  static memref::AllocOp getPrivateQueueAlloc(Value destination) {
    auto alloc = destination ? destination.getDefiningOp<memref::AllocOp>() : memref::AllocOp{};
    if (!alloc || !destination.hasOneUse()) {
      return {};
    }
    auto buffer = afir::getBufferDescAttr(destination);
    // 物化侧仅对队列资源按 reuse_id 分配独立 slot；普通 UB 资源忽略 reuse_id 且直接复用同一块
    // raw 存储。非队列缓冲若强行克隆会导致两处循环同址覆盖，因此这里返回空、放弃克隆，
    // 交由作用域校验报错。
    return buffer && afir::isCanonicalQueueResource(buffer) ? alloc : memref::AllocOp{};
  }

  bool reserveQueueReuseIds(int64_t count) {
    if (!hasMaxReuseId) {
      maxReuseId = 0;
      func.walk([&](memref::AllocOp alloc) {
        if (auto buffer = afir::getBufferDescAttr(alloc.getResult())) {
          maxReuseId = std::max(maxReuseId, buffer.getReuseId());
        }
      });
      hasMaxReuseId = true;
    }
    return maxReuseId <= std::numeric_limits<int64_t>::max() - count;
  }

  void cloneQueueAlloc(memref::AllocOp alloc, OpBuilder &cloner, IRMapping &mapping) {
    auto buffer = afir::getBufferDescAttr(alloc.getResult());
    Operation *copy = cloner.clone(*alloc, mapping);
    auto desc =
        afir::BufferDescAttr::get(context, buffer.getSpace(), buffer.getBufferId(), ++maxReuseId, buffer.getSlotCount(),
                                  buffer.getQueueDepth(), buffer.getSizeBytesExpr(), buffer.getSizeFromResource(),
                                  buffer.getAlignmentBytes(), buffer.getLifeTimeAxisId());
    afir::setBufferDescAttr(copy, desc);
  }

  void cloneTileOperation(Operation *node, afir::ScheduleAttr schedule, LoopTreeNode *scope, OpBuilder &cloner,
                          IRMapping &mapping) {
    Operation *copy = cloner.clone(*node, mapping);
    copy->setAttr(afir::kSchedAttrName, schedule);
    scope->items.emplace_back(copy);
    operationPlacement[copy] = scope;
    scheduledOperations.insert(copy);
  }

  void cloneSharedCastTileInput(OpOperand &operand, afir::LoadOp load, afir::CastOp cast, afir::ScheduleAttr schedule,
                                LoopTreeNode *scope) {
    auto loadAlloc = getPrivateQueueAlloc(load.getDestination());
    auto castAlloc = getPrivateQueueAlloc(cast.getDestination());
    if (!loadAlloc || !castAlloc || !reserveQueueReuseIds(kClonedAllocCount)) {
      return;
    }
    OpBuilder cloner(operand.getOwner());
    IRMapping mapping;
    cloneQueueAlloc(loadAlloc, cloner, mapping);
    cloneQueueAlloc(castAlloc, cloner, mapping);
    cloneTileOperation(load, schedule, scope, cloner, mapping);
    cloneTileOperation(cast, schedule, scope, cloner, mapping);
    operand.set(mapping.lookup(cast.getResult()));
  }

  // 原先这里只认 `afir.cast` 打头的链。链本身的合法性全由 `collectPrivateTileChain` 校验，
  // 入口算子凭什么只能是 cast 没有判据，所以改为同一条迁移规则。
  void placeTileInputChains(Operation &consumer, LoopTreeNode *scope) {
    for (Value value : consumer.getOperands()) {
      Operation *producer = value.getDefiningOp();
      if (!producer || (!isUnaryStreamingTileOp(producer) && !isStreamingBinaryOp(producer))) {
        continue;
      }
      auto *previous = operationPlacement.lookup(producer);
      if (!previous || previous == scope || !previous->parent) {
        continue;
      }
      // Sibling loops on the same merged axis traverse identical coordinates.
      const bool siblings = isPrecedingSiblingLoop(previous, scope);
      auto axis = graphAxesById.lookup(previous->axisId);
      if (axis.getAxisType() != afir::AxisType::TileOuter &&
          !(siblings && axis.getAxisType() == afir::AxisType::Merged)) {
        continue;
      }
      auto chain = collectPrivateTileChain(producer, &consumer, previous);
      if (failed(chain)) {
        continue;
      }
      auto schedule = producer->getAttrOfType<afir::ScheduleAttr>(afir::kSchedAttrName);
      auto consumerSchedule = consumer.getAttrOfType<afir::ScheduleAttr>(afir::kSchedAttrName);
      if (!consumerSchedule || consumerSchedule.getAxis() != schedule.getAxis()) {
        continue;
      }
      const bool invariant = previous->parent == scope && llvm::all_of(*chain, [&](Operation *node) {
                               return hasInvariantTileDestination(node, previous->axisId);
                             });
      if ((!siblings && !invariant) || !llvm::is_contained(schedule.getAxis(), scope->axisId) ||
          (schedule.getExecCondition() != afir::ExecCondition::NoCache &&
           schedule.getExecCondition() != consumerSchedule.getExecCondition())) {
        continue;
      }
      if (hasConflictingNonQueueUbReuse(*chain, consumer, nullptr, previous, scope)) {
        continue;
      }
      llvm::erase_if(previous->items, [&](const auto &item) { return llvm::is_contained(*chain, item.operation); });
      removeEmptyLoopNode(previous);
      for (Operation *node : *chain) {
        scope->items.emplace_back(node);
        operationPlacement[node] = scope;
        node->setAttr(afir::kSchedAttrName,
                      afir::ScheduleAttr::get(context, schedule.getAxis(), scope->axisId, schedule.getExecCondition()));
      }
    }
  }

  // The cross-loop reuse check protects external inputs and live-out values.
  // Within the target loop, protect prefix destinations at insertion and keep
  // the shared result live through its last user.
  static bool preservesSharedTileLifetime(ArrayRef<Operation *> chain, const LoopTreeNode &target, size_t firstUse,
                                          size_t lastUse, Value result) {
    UbBufferIdSet tileWrittenIds;
    for (Operation *op : chain) {
      collectWrittenNonQueueUbBufferIds(op, tileWrittenIds);
    }
    auto resultId = getNonQueueUbBufferId(result);
    for (auto [index, item] : llvm::enumerate(ArrayRef<LoopTreeItem>(target.items).take_front(lastUse))) {
      if (!item.operation) {
        return false;
      }
      UbBufferIdSet writes;
      // Temporaries used before insertion are released by the time the chain runs.
      // After insertion a temporary write can overwrite the still-live shared result.
      collectWrittenNonQueueUbBufferIds(item.operation, writes, /*includeTemporary=*/index >= firstUse);
      if (index < firstUse && llvm::any_of(writes, [&](int64_t id) { return tileWrittenIds.contains(id); })) {
        return false;
      }
      if (index >= firstUse && resultId && writes.contains(*resultId)) {
        return false;
      }
    }
    return true;
  }

  // Finish placement before considering fan-out. All users must consume the
  // same tile in a later sibling loop. Move the closed chain before its first use.
  void placeSharedTileInputChains(Block &block) {
    for (Operation &op : block) {
      LoopTreeNode *source = operationPlacement.lookup(&op);
      if (!source || !(isUnaryStreamingTileOp(&op) || isStreamingBinaryOp(&op))) {
        continue;
      }
      Value result = op.getResult(0);
      if (result.use_empty() || result.hasOneUse()) {
        continue;
      }
      LoopTreeNode *target = operationPlacement.lookup(*result.getUsers().begin());
      if (!isPrecedingSiblingLoop(source, target)) {
        continue;
      }
      auto axis = graphAxesById.lookup(source->axisId);
      if (!axis || (axis.getAxisType() != afir::AxisType::TileOuter && axis.getAxisType() != afir::AxisType::Merged)) {
        continue;
      }
      auto schedule = op.getAttrOfType<afir::ScheduleAttr>(afir::kSchedAttrName);
      auto chain = collectPrivateTileChain(&op, source, [&](Operation *user) {
        return operationPlacement.lookup(user) == target && user->getAttr(afir::kSchedAttrName) == schedule;
      });
      if (failed(chain)) {
        continue;
      }
      auto usesResult = [&](const LoopTreeItem &item) {
        return item.operation && llvm::is_contained(item.operation->getOperands(), result);
      };
      auto firstUseIt = llvm::find_if(target->items, usesResult);
      if (firstUseIt == target->items.end()) {
        continue;
      }
      auto lastUseIt = llvm::find_if(llvm::reverse(target->items), usesResult);
      const size_t firstUse = std::distance(target->items.begin(), firstUseIt);
      const size_t lastUse = std::distance(target->items.begin(), std::prev(lastUseIt.base()));
      if (!preservesSharedTileLifetime(*chain, *target, firstUse, lastUse, result) ||
          hasConflictingNonQueueUbReuse(*chain, *firstUseIt->operation, nullptr, source, target)) {
        continue;
      }
      llvm::erase_if(source->items,
                     [&](const LoopTreeItem &item) { return llvm::is_contained(*chain, item.operation); });
      removeEmptyLoopNode(source);
      SmallVector<LoopTreeItem> moved;
      for (Operation *node : *chain) {
        moved.emplace_back(node);
        operationPlacement[node] = target;
      }
      target->items.insert(target->items.begin() + firstUse, std::make_move_iterator(moved.begin()),
                           std::make_move_iterator(moved.end()));
    }
  }

  static bool keepsLoadCacheCondition(afir::ScheduleAttr loadSchedule, Operation &consumer) {
    if (loadSchedule.getExecCondition() == afir::ExecCondition::NoCache) {
      return true;
    }
    auto consumerSchedule = consumer.getAttrOfType<afir::ScheduleAttr>(afir::kSchedAttrName);
    return consumerSchedule && loadSchedule.getExecCondition() == consumerSchedule.getExecCondition();
  }

  LogicalResult buildLoopTree(Block &block) {
    SmallVector<int64_t> currentPath;
    SmallVector<LoopTreeNode *> loopNodeStack{&root};
    for (Operation &operation : block) {
      if (!afir::isAfirOperation(&operation) || isSizePrologueOperation(operation)) {
        continue;
      }
      // 同步原语留在当前层：它与邻居的相对顺序就是它的全部语义，跟着当前循环节点
      // 走既保住了这个顺序，也不会凭空把它提到循环外或压进更深一层。
      if (isSynchronizationOperation(operation)) {
        loopNodeStack.back()->items.emplace_back(&operation);
        operationPlacement[&operation] = loopNodeStack.back();
        continue;
      }
      placeFinalReduceCopy(operation);
      placeStreamingBinary(operation, loopNodeStack, currentPath);
      placePairedTileBroadcast(operation, loopNodeStack.back(), currentPath);
      FailureOr<SmallVector<int64_t>> operationLoopPath = getScheduledLoopAxes(&operation);
      if (failed(operationLoopPath)) {
        return failure();
      }

      size_t common = 0;
      // Find the common prefix of the current path and the operation path.
      while (common < currentPath.size() && common < operationLoopPath->size() &&
             currentPath[common] == (*operationLoopPath)[common]) {
        ++common;
      }
      currentPath.resize(common);
      loopNodeStack.resize(common + 1);
      for (size_t index = common; index < operationLoopPath->size(); ++index) {
        auto childLoopNode = std::make_unique<LoopTreeNode>((*operationLoopPath)[index], loopNodeStack.back());
        LoopTreeNode *childLoopNodePtr = childLoopNode.get();
        loopNodeStack.back()->items.emplace_back(std::move(childLoopNode));
        loopNodeStack.push_back(childLoopNodePtr);
        currentPath.push_back((*operationLoopPath)[index]);
        loopTreeAxisIds.insert((*operationLoopPath)[index]);
      }
      placeInvariantInputLoads(operation, loopNodeStack.back());
      placeTileInputChains(operation, loopNodeStack.back());
      rebuildSharedCastForStreamingBinary(operation, loopNodeStack.back());
      loopNodeStack.back()->items.emplace_back(&operation);
      operationPlacement[&operation] = loopNodeStack.back();
      scheduledOperations.insert(&operation);
    }

    placeSharedTileInputChains(block);
    placeMaterializationBoundaries(block);
    return success();
  }

  LogicalResult generateAllAxisValues() {
    zero = builder.create<arith::ConstantIndexOp>(func.getLoc(), 0);
    one = builder.create<arith::ConstantIndexOp>(func.getLoc(), 1);
    for (afir::AxisAttr axis : graph.getAxes()) {
      if (failed(generateAxisValue(axis.getId()))) {
        return failure();
      }
    }
    for (afir::AxisAttr axis : graph.getAxes()) {
      if (!isMergedLike(axis)) {
        continue;
      }
      SmallVector<Value> sourceStrides(axis.getFrom().size(), one);
      Value stride = one;
      for (size_t position = axis.getFrom().size(); position > 0; --position) {
        size_t index = position - 1;
        sourceStrides[index] = stride;
        if (index > 0) {
          AxisValues source = computedAxisValuesById.lookup(axis.getFrom()[index]);
          stride = builder.create<arith::MulIOp>(func.getLoc(), source.loopSize, stride);
        }
      }
      mergedAxisSourceStrides[axis.getId()] = std::move(sourceStrides);
    }
    for (int64_t id : loopTreeAxisIds) {
      afir::AxisAttr axis = graphAxesById.lookup(id);
      if (axis.getAxisType() == afir::AxisType::BlockOuter) {
        blockIndex = builder.create<afir::BlockIdOp>(func.getLoc(), builder.getIndexType(),
                                                     builder.getI64IntegerAttr(/*dimension=*/0));
        break;
      }
    }
    return success();
  }

  FailureOr<AxisValues> generateSplitInnerAxisValue(afir::AxisAttr axis, int64_t id) {
    if (axis.getFrom().size() != 1) {
      func.emitError("split inner axis must have exactly one source axis: ") << id;
      return failure();
    }
    FailureOr<Value> size =
        afir::materializeSymbolicExpr(builder, func.getLoc(), axis.getSize(), tilingSymbols, builder.getIndexType());
    FailureOr<AxisValues> source = generateAxisValue(axis.getFrom().front());
    if (failed(size) || failed(source)) {
      return failure();
    }
    Value tail = builder.create<arith::RemSIOp>(func.getLoc(), source->loopSize, *size);
    return AxisValues{*size, *size, tail};
  }

  FailureOr<AxisValues> generateSplitOuterAxisValue(afir::AxisAttr axis, int64_t id) {
    // BlockOuter 可以由多条源轴合并而来，这时它就是一条 Merged 轴，没有配对的 inner。
    if (axis.getAxisType() == afir::AxisType::BlockOuter && axis.getFrom().size() > 1) {
      FailureOr<Value> product = multiplySourceLoopSizes(axis);
      if (failed(product)) {
        return failure();
      }
      return AxisValues{*product, *product, zero};
    }
    if (axis.getFrom().size() != 1 || axis.getSplitPairOtherId() < 0) {
      func.emitError("split outer axis requires one source and a paired inner axis: ") << id;
      return failure();
    }
    FailureOr<AxisValues> source = generateAxisValue(axis.getFrom().front());
    FailureOr<AxisValues> inner = generateAxisValue(axis.getSplitPairOtherId());
    if (failed(source) || failed(inner)) {
      return failure();
    }
    Value axisSize = builder.create<arith::DivSIOp>(func.getLoc(), source->loopSize, inner->axisSize);
    Value hasTail = builder.create<arith::CmpIOp>(func.getLoc(), arith::CmpIPredicate::ne, inner->tailSize, zero);
    Value tailIncrement = builder.create<arith::SelectOp>(func.getLoc(), hasTail, one, zero);
    Value loopSize = builder.create<arith::AddIOp>(func.getLoc(), axisSize, tailIncrement);
    return AxisValues{axisSize, loopSize, zero};
  }

  FailureOr<AxisValues> generateAxisValueByType(afir::AxisAttr axis, int64_t id) {
    switch (axis.getAxisType()) {
      case afir::AxisType::Original: {
        FailureOr<Value> size = afir::materializeSymbolicExpr(builder, func.getLoc(), axis.getSize(), tilingSymbols,
                                                              builder.getIndexType());
        if (failed(size)) {
          return failure();
        }
        return AxisValues{*size, *size, zero};
      }
      case afir::AxisType::Merged: {
        FailureOr<Value> product = multiplySourceLoopSizes(axis);
        if (failed(product)) {
          return failure();
        }
        return AxisValues{*product, *product, zero};
      }
      case afir::AxisType::TileInner:
      case afir::AxisType::BlockInner:
        return generateSplitInnerAxisValue(axis, id);
      case afir::AxisType::TileOuter:
      case afir::AxisType::BlockOuter:
        return generateSplitOuterAxisValue(axis, id);
      case afir::AxisType::Invalid:
        func.emitError("cannot generate loop for invalid axis ") << id;
        return failure();
    }
    llvm_unreachable("unknown afir::AxisType");
  }

  // 失败时故意不把 id 从 activeCalculatingAxes 里摘掉：这一趟已经报过错，整个 pass 要
  // 失败退出，留着它不会影响后续判环。
  FailureOr<AxisValues> generateAxisValue(int64_t id) {
    auto existing = computedAxisValuesById.find(id);
    if (existing != computedAxisValuesById.end()) {
      return existing->second;
    }
    if (!graphAxesById.count(id)) {
      func.emitError("axis relation references unknown axis ") << id;
      return failure();
    }
    if (!activeCalculatingAxes.insert(id).second) {
      func.emitError("cyclic AFIR axis relation at axis ") << id;
      return failure();
    }

    FailureOr<AxisValues> result = generateAxisValueByType(graphAxesById.lookup(id), id);
    if (failed(result)) {
      return failure();
    }

    activeCalculatingAxes.erase(id);
    tagAxisValue(result->axisSize, id, afir::AxisValueRole::AxisSize);
    if (result->loopSize != result->axisSize) {
      tagAxisValue(result->loopSize, id, afir::AxisValueRole::LoopSize);
    }
    if (result->tailSize != zero) {
      tagAxisValue(result->tailSize, id, afir::AxisValueRole::TailSize);
    }
    computedAxisValuesById[id] = *result;
    return result;
  }

  FailureOr<Value> multiplySourceLoopSizes(afir::AxisAttr axis) {
    if (axis.getFrom().empty()) {
      func.emitError("merged axis has no source axes: ") << axis.getId();
      return failure();
    }
    Value product = one;
    for (int64_t sourceId : axis.getFrom()) {
      FailureOr<AxisValues> source = generateAxisValue(sourceId);
      if (failed(source)) {
        return failure();
      }
      product = builder.create<arith::MulIOp>(func.getLoc(), product, source->loopSize);
    }
    return product;
  }

  static bool isAncestor(const LoopTreeNode *ancestor, const LoopTreeNode *node) {
    for (const LoopTreeNode *current = node; current != nullptr; current = current->parent) {
      if (current == ancestor) {
        return true;
      }
    }
    return false;
  }

  static bool isPrecedingSiblingLoop(LoopTreeNode *producerLoopNode, LoopTreeNode *consumerLoopNode) {
    if (!producerLoopNode || !consumerLoopNode || producerLoopNode == consumerLoopNode || !producerLoopNode->parent ||
        producerLoopNode->parent != consumerLoopNode->parent || producerLoopNode->axisId != consumerLoopNode->axisId) {
      return false;
    }
    bool seenProducer = false;
    for (const LoopTreeItem &item : producerLoopNode->parent->items) {
      if (item.loop.get() == producerLoopNode) {
        seenProducer = true;
      } else if (item.loop.get() == consumerLoopNode) {
        return seenProducer;
      }
    }
    return false;
  }

  // 归约结果仅可跨出其累加轴对应的循环，并将消费者重定向到 tied destination。
  // destination 在外层可见；生产者与消费者的依赖由该存储上的内存副作用表达。
  LogicalResult redirectAccumulatedOperand(OpOperand &operand, Operation *producer, LoopTreeNode *producerLoopNode,
                                           LoopTreeNode *consumerLoopNode, Operation *consumer) {
    // 仅分析累加语义；布局与 scratch 要求由后续实现检查，不能在此归为调度错误。
    std::string reason;
    FailureOr<afir::ReduceAccumulationInfo> accumulation = afir::analyzeReduceAccumulation(producer, &reason);
    if (failed(accumulation)) {
      return producer->emitError(afir::kInvalidScheduleDiagnostic)
             << ": '" << producer->getName().getStringRef()
             << "' result escapes its schedule scope but its reduction semantics cannot be analyzed: " << reason
             << "; only an accumulating reduce may escape, so either this schedule annotation is broken or the value "
                "needs tensor lifetime lowering first";
    }
    // 非累加结果不能逃出循环，否则消费者只会读到最后一轮的独立结果。
    if (!accumulation->isAccumulating()) {
      return consumer->emitError("tensor SSA value crosses sibling/outer schedule scopes: '")
             << producer->getName().getStringRef()
             << "' accumulates along no scheduled axis, so each round produces an independent result and this "
                "reference would observe only the last one; tensor lifetime lowering is required first";
    }
    auto destinationStyle = dyn_cast<afir::AFIRDestinationStyleInterface>(producer);
    if (!destinationStyle || destinationStyle.getNumDestinations() == 0) {
      return producer->emitError(afir::kInvalidScheduleDiagnostic)
             << ": accumulated result requires a tied destination";
    }

    LoopTreeNode *destinationScope = consumerLoopNode;
    // 若生产者与消费者分属同一累加轴上的前后兄弟循环，说明归约循环已完整结束后再进入消费循环，
    // 归约结果只需跨出这一层累加轴即可由兄弟循环安全消费。
    if (isPrecedingSiblingLoop(producerLoopNode, consumerLoopNode) &&
        llvm::is_contained(accumulation->accumulationAxes, producerLoopNode->axisId)) {
      destinationScope = consumerLoopNode->parent;
    }
    for (LoopTreeNode *node = producerLoopNode; node != destinationScope; node = node->parent) {
      if (node == nullptr) {
        // 走到根都没遇到消费者所在的节点：两者分属互不包含的作用域（兄弟循环）。
        return producer->emitError(afir::kInvalidScheduleDiagnostic)
               << ": accumulated result has consumers in different scopes";
      }
      if (!llvm::is_contained(accumulation->accumulationAxes, node->axisId)) {
        return producer->emitError(afir::kInvalidScheduleDiagnostic)
               << ": '" << producer->getName().getStringRef() << "' result escapes loop axis " << node->axisId
               << " that it does not reduce";
      }
    }
    return replaceAccumulatedResultWithDestination(operand, producer, destinationStyle);
  }

  LogicalResult replaceAccumulatedResultWithDestination(OpOperand &operand, Operation *producer,
                                                        afir::AFIRDestinationStyleInterface destinationStyle) {
    FailureOr<afir::OperandPartition> partition = afir::getOperandPartition(producer);
    if (failed(partition)) {
      return producer->emitError(afir::kInvalidScheduleDiagnostic) << ": invalid destination operand partition";
    }
    auto result = dyn_cast<OpResult>(operand.get());
    if (!result) {
      return failure();
    }
    for (unsigned index = 0; index < partition->destinationCount; ++index) {
      FailureOr<unsigned> tied = destinationStyle.getTiedResultIndex(index);
      if (succeeded(tied) && *tied == result.getResultNumber()) {
        operand.set(partition->destinations(producer)[index]);
        return success();
      }
    }
    return producer->emitError(afir::kInvalidScheduleDiagnostic) << ": accumulated result has no tied destination";
  }

  LogicalResult validateLoopTreeValueScopes() {
    for (Operation *operation : scheduledOperations) {
      LoopTreeNode *operationLoopNode = operationPlacement.lookup(operation);
      for (OpOperand &operand : operation->getOpOperands()) {
        Operation *producer = operand.get().getDefiningOp();
        if (!scheduledOperations.count(producer)) {
          continue;
        }
        LoopTreeNode *producerLoopNode = operationPlacement.lookup(producer);
        if (!isAncestor(producerLoopNode, operationLoopNode)) {
          if (failed(redirectAccumulatedOperand(operand, producer, producerLoopNode, operationLoopNode, operation))) {
            return failure();
          }
        }
      }
      for (Value result : operation->getResults()) {
        for (Operation *user : result.getUsers()) {
          if (scheduledOperations.count(user) || boundaryOperations.count(user)) {
            continue;
          }
          return user->emitError("scheduled AFIR tensor result escapes its loop body");
        }
      }
    }
    return success();
  }

  // 每项生成后刷新插入点，避免继续使用已被移入子循环的后继 Op 迭代器。
  // 子循环的插入点须在 emitLoop 返回后更新。
  LogicalResult emitTree(LoopTreeNode &loop, OpBuilder &currentBuilder, llvm::DenseMap<int64_t, Value> axisIndices) {
    for (LoopTreeItem &item : loop.items) {
      if (item.operation != nullptr) {
        item.operation->moveBefore(currentBuilder.getInsertionBlock(), currentBuilder.getInsertionPoint());
        currentBuilder.setInsertionPointAfter(item.operation);
        continue;
      }
      FailureOr<Operation *> loopOperation = emitLoop(*item.loop, currentBuilder, axisIndices);
      if (failed(loopOperation)) {
        return failure();
      }
      // 块轴不生成 `scf.for`，它的子树直接用本层 builder 生成，插入点已经停在最后一项之后。
      if (*loopOperation != nullptr) {
        currentBuilder.setInsertionPointAfter(*loopOperation);
      }
    }
    return success();
  }

  // 返回本层新建的 `scf.for`；块轴不建循环，返回空。
  FailureOr<Operation *> emitLoop(LoopTreeNode &loop, OpBuilder &currentBuilder,
                                  llvm::DenseMap<int64_t, Value> axisIndices) {
    afir::AxisAttr axis = graphAxesById.lookup(loop.axisId);
    AxisValues values = computedAxisValuesById.lookup(loop.axisId);
    if (axis.getAxisType() == afir::AxisType::BlockOuter) {
      if (!blockIndex) {
        return func.emitError("missing block-axis runtime values");
      }
      Value index = currentBuilder.create<arith::RemSIOp>(func.getLoc(), blockIndex, values.loopSize);
      tagAxisValue(index, loop.axisId, afir::AxisValueRole::AxisIndex);
      axisIndices[loop.axisId] = index;
      generateMergedAxisSourceIndices(loop.axisId, index, currentBuilder, axisIndices);
      if (failed(emitTree(loop, currentBuilder, std::move(axisIndices)))) {
        return failure();
      }
      return static_cast<Operation *>(nullptr);
    }

    bool isBlockInner = axis.getAxisType() == afir::AxisType::BlockInner;
    Value upperBound = values.loopSize;
    if (isBlockInner && axisIndices.count(axis.getSplitPairOtherId())) {
      Value outerIndex = axisIndices.lookup(axis.getSplitPairOtherId());
      AxisValues outer = computedAxisValuesById.lookup(axis.getSplitPairOtherId());
      Value isFull =
          currentBuilder.create<arith::CmpIOp>(func.getLoc(), arith::CmpIPredicate::slt, outerIndex, outer.axisSize);
      upperBound = currentBuilder.create<arith::SelectOp>(func.getLoc(), isFull, values.axisSize, values.tailSize);
      tagAxisValue(upperBound, loop.axisId, afir::AxisValueRole::ActualSize);
    }

    Value blockOffset;
    if (isBlockInner && axis.getFrom().size() == 1 && axisIndices.count(axis.getSplitPairOtherId())) {
      Value outerIndex = axisIndices.lookup(axis.getSplitPairOtherId());
      blockOffset = currentBuilder.create<arith::MulIOp>(func.getLoc(), outerIndex, values.axisSize);
    }

    auto forOp = currentBuilder.create<scf::ForOp>(func.getLoc(), zero, upperBound, one);
    forOp->setAttr(afir::kAxisBindingAttrName,
                   afir::AxisBindingAttr::get(context, loop.axisId, afir::AxisValueRole::Loop));
    boundAxisValues.insert({loop.axisId, static_cast<int64_t>(afir::AxisValueRole::Loop)});
    Block &loopBody = *forOp.getBody();
    OpBuilder bodyBuilder =
        loopBody.empty() ? OpBuilder(&loopBody, loopBody.end()) : OpBuilder(&loopBody, std::prev(loopBody.end()));
    axisIndices[loop.axisId] = forOp.getInductionVar();
    if (axis.getAxisType() == afir::AxisType::TileOuter) {
      generatePairedInnerActualSize(loop.axisId, forOp.getInductionVar(), bodyBuilder);
    } else if (axis.getAxisType() == afir::AxisType::Merged) {
      generateMergedAxisSourceIndices(loop.axisId, forOp.getInductionVar(), bodyBuilder, axisIndices);
    }
    if (blockOffset) {
      Value sourceIndex = bodyBuilder.create<arith::AddIOp>(func.getLoc(), blockOffset, forOp.getInductionVar());
      int64_t sourceId = axis.getFrom().front();
      tagAxisValue(sourceIndex, sourceId, afir::AxisValueRole::AxisIndex);
      axisIndices[sourceId] = sourceIndex;
      afir::AxisAttr sourceAxis = graphAxesById.lookup(sourceId);
      if (isMergedLike(sourceAxis)) {
        generateMergedAxisSourceIndices(sourceId, sourceIndex, bodyBuilder, axisIndices);
      } else {
        generatePairedInnerActualSize(sourceId, sourceIndex, bodyBuilder);
      }
    }
    if (failed(emitTree(loop, bodyBuilder, std::move(axisIndices)))) {
      return failure();
    }
    return forOp.getOperation();
  }

  void generatePairedInnerActualSize(int64_t outerId, Value outerIndex, OpBuilder &currentBuilder) {
    afir::AxisAttr outer = graphAxesById.lookup(outerId);
    int64_t innerId = outer.getSplitPairOtherId();
    if (innerId < 0 || !graphAxesById.count(innerId)) {
      return;
    }
    afir::AxisAttr inner = graphAxesById.lookup(innerId);
    if (!isInner(inner) || inner.getSplitPairOtherId() != outerId) {
      return;
    }
    AxisValues outerValues = computedAxisValuesById.lookup(outerId);
    AxisValues innerValues = computedAxisValuesById.lookup(innerId);
    Value isFull = currentBuilder.create<arith::CmpIOp>(func.getLoc(), arith::CmpIPredicate::slt, outerIndex,
                                                        outerValues.axisSize);
    Value actual =
        currentBuilder.create<arith::SelectOp>(func.getLoc(), isFull, innerValues.axisSize, innerValues.tailSize);
    tagAxisValue(actual, innerId, afir::AxisValueRole::ActualSize);
  }

  void generateMergedAxisSourceIndices(int64_t mergedAxisId, Value mergedIndex, OpBuilder &currentBuilder,
                                       llvm::DenseMap<int64_t, Value> &axisIndices) {
    afir::AxisAttr mergedAxis = graphAxesById.lookup(mergedAxisId);
    if (!isMergedLike(mergedAxis)) {
      return;
    }
    const SmallVector<Value> &sourceStrides = mergedAxisSourceStrides.find(mergedAxisId)->second;
    for (auto [index, sourceId] : llvm::enumerate(mergedAxis.getFrom())) {
      AxisValues source = computedAxisValuesById.lookup(sourceId);
      Value quotient = mergedIndex;
      if (index + 1 < mergedAxis.getFrom().size()) {
        quotient = currentBuilder.create<arith::DivSIOp>(func.getLoc(), mergedIndex, sourceStrides[index]);
      }
      Value sourceIndex = currentBuilder.create<arith::RemSIOp>(func.getLoc(), quotient, source.loopSize);
      tagAxisValue(sourceIndex, sourceId, afir::AxisValueRole::AxisIndex);
      axisIndices[sourceId] = sourceIndex;
      afir::AxisAttr sourceAxis = graphAxesById.lookup(sourceId);
      if (isMergedLike(sourceAxis)) {
        generateMergedAxisSourceIndices(sourceId, sourceIndex, currentBuilder, axisIndices);
      } else {
        generatePairedInnerActualSize(sourceId, sourceIndex, currentBuilder);
      }
    }
  }

  // 把物化出来的标量值认回它所属的轴。这条引用在 IR 结构上不存在——轴在循环生成后
  // 已散成普通的 arith 值——所以必须显式写在定义 op 上，供 `TransferPlan` 反查。
  void tagAxisValue(Value value, int64_t axisId, afir::AxisValueRole role) {
    Operation *definition = value.getDefiningOp();
    if (definition == nullptr) {
      return;
    }
    afir::addAxisBinding(definition, afir::AxisBindingAttr::get(context, axisId, role));
    boundAxisValues.insert({axisId, static_cast<int64_t>(role)});
  }

  static bool isInner(afir::AxisAttr axis) {
    return axis.getAxisType() == afir::AxisType::BlockInner || axis.getAxisType() == afir::AxisType::TileInner;
  }

  // Merged 和多来源 BlockOuter 都须拆回源轴序号，与合并尺寸的计算保持一致。
  static bool isMergedLike(afir::AxisAttr axis) {
    if (axis.getAxisType() == afir::AxisType::Merged) {
      return true;
    }
    return axis.getAxisType() == afir::AxisType::BlockOuter && axis.getFrom().size() > 1;
  }

  func::FuncOp func;
  MLIRContext *context;
  OpBuilder builder;
  afir::AscGraphAttrGroupsAttr graph;
  llvm::DenseMap<int64_t, afir::AxisAttr> graphAxesById;
  llvm::DenseMap<int64_t, AxisValues> computedAxisValuesById;
  llvm::DenseMap<int64_t, SmallVector<Value>> mergedAxisSourceStrides;
  llvm::DenseSet<int64_t> activeCalculatingAxes;
  afir::SymbolBindingMap tilingSymbols;
  llvm::SetVector<int64_t> loopTreeAxisIds;
  LoopTreeNode root;
  llvm::DenseMap<Operation *, LoopTreeNode *> operationPlacement;
  llvm::DenseSet<Operation *> scheduledOperations;
  llvm::DenseSet<Operation *> boundaryOperations;
  // 已生成的 (轴 id, 角色)，最终写入函数的 afir.axis_bindings。
  llvm::DenseSet<std::pair<int64_t, int64_t>> boundAxisValues;
  Value zero;
  Value one;
  Value blockIndex;
  bool hasMaxReuseId = false;
  int64_t maxReuseId = 0;
};

}  // namespace

namespace mlir {
namespace afir {

LogicalResult generateAFIRLoops(func::FuncOp func, SymbolBindingMap bindings) {
  return FunctionLoopGenerator(func, std::move(bindings)).run();
}

bool hasGeneratedLoops(func::FuncOp func) {
  WalkResult found = func.walk([](Operation *op) {
    return op->hasAttr(kAxisBindingAttrName) ? WalkResult::interrupt() : WalkResult::advance();
  });
  return found.wasInterrupted();
}

}  // namespace afir
}  // namespace mlir
