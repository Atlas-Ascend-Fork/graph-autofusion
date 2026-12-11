/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "bridge/AfirBuilder/WorkspaceViews.h"
#include <map>
#include "dialect/AFIR/Support/SymbolicExpression.h"
#include "dialect/AFIR/Support/SymbolicExpressionDetail.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/STLExtras.h"
#include "mlir/IR/Diagnostics.h"

namespace mlir::afir::bridge {
namespace {
// A GM view proven to have no holes in storage.
struct DenseExtent {
  std::string elements;
  // Original axes in physical order, innermost first.
  std::vector<std::string> axisOrder;
};

// The next axis of a dense view: its stride must equal the extent multiplied out
// so far. The axis list is the logical order from the scheduler and the
// physically innermost axis need not come last: after a reduction or transpose
// (the mean output of var_mean) it comes first. Density is therefore decided by
// pairing strides, not by walking the list. Two axes with the same stride
// overlap: the extent only grows, so the one skipped here never matches again
// and the axes still pending reject the view.
FailureOr<size_t> matchNextDenseAxis(const TensorDescDTO &view, llvm::ArrayRef<size_t> pending, StringRef extent) {
  for (size_t axis : pending) {
    if (ProveExpressionsEqual(view.strides[axis], extent)) {
      return axis;
    }
  }
  return failure();
}

// Axes that take part in the density check. A repeat of 1 never advances the
// element offset. A stride of 0 with a larger repeat is a broadcast view, which
// a flat workspace cannot hold.
FailureOr<std::vector<size_t>> collectDenseAxes(const TensorDescDTO &view) {
  std::vector<size_t> axes;
  for (auto [index, repeat] : llvm::enumerate(view.repeats)) {
    if (ProveExpressionsEqual(repeat, "1")) {
      continue;
    }
    if (ProveExpressionsEqual(view.strides[index], "0")) {
      return failure();
    }
    axes.push_back(index);
  }
  return axes;
}

// Free symbols of the sizes of the original axes among `axes`.
FailureOr<llvm::StringSet<>> collectOriginalAxisSymbols(llvm::ArrayRef<AxisInfo> axes) {
  llvm::StringSet<> originalSymbols;
  for (const auto &axis : axes) {
    if (axis.type != "original") {
      continue;
    }
    auto size = Expression::Parse(axis.size);
    if (!size) {
      return failure();
    }
    auto symbols = detail::ExpressionAccess::GetFreeSymbols(size.value());
    if (!symbols) {
      return failure();
    }
    const auto &free = symbols.value();
    originalSymbols.insert(free.begin(), free.end());
  }
  return std::move(originalSymbols);
}

// The expression may only be built from symbols in `allowed`.
LogicalResult requireSymbolsWithin(StringRef expression, const llvm::StringSet<> &allowed) {
  auto parsed = Expression::Parse(expression.str());
  if (!parsed) {
    return failure();
  }
  auto symbols = detail::ExpressionAccess::GetFreeSymbols(parsed.value());
  if (!symbols) {
    return failure();
  }
  const auto &free = symbols.value();
  return LogicalResult::success(
      llvm::all_of(free, [&](const std::string &symbol) { return allowed.contains(symbol); }));
}

// The extent may only be built from sizes of original axes of the template. A
// stage-local tile variable would not survive into the reader stage.
LogicalResult requireOriginalAxisSymbols(StringRef extent, const TemplateInfo &tmpl) {
  auto originalSymbols = collectOriginalAxisSymbols(tmpl.axes);
  if (failed(originalSymbols)) {
    return failure();
  }
  return requireSymbolsWithin(extent, *originalSymbols);
}

// Expand merged sources from inner to outer. Tile and block parts of the
// same original axis collapse only when they are consecutive.
LogicalResult appendOriginalAxes(const TemplateInfo &tmpl, int64_t id, size_t remaining,
                                 std::vector<std::string> &order) {
  if (remaining == 0) {
    return failure();
  }
  const auto axis = llvm::find_if(tmpl.axes, [&](const AxisInfo &candidate) { return candidate.id == id; });
  if (axis == tmpl.axes.end()) {
    return failure();
  }
  if (axis->type == "original") {
    if (order.empty() || order.back() != axis->name) {
      order.push_back(axis->name);
    }
    return success();
  }
  if (axis->from.empty() || (axis->type != "merged" && axis->from.size() != 1)) {
    return failure();
  }
  for (int64_t source : llvm::reverse(axis->from)) {
    if (failed(appendOriginalAxes(tmpl, source, remaining - 1, order))) {
      return failure();
    }
  }
  return success();
}

FailureOr<std::vector<std::string>> consumedAxisOrder(const TensorDescDTO &view, const TemplateInfo &tmpl,
                                                      llvm::ArrayRef<size_t> consumed) {
  std::vector<std::string> order;
  for (size_t dim : consumed) {
    if (dim >= view.axis.size() || failed(appendOriginalAxes(tmpl, view.axis[dim], tmpl.axes.size(), order))) {
      return failure();
    }
  }
  return order;
}

// Scheduled repeats cover the full GM domain. Collapse only proven dense GM
// strides, not UB vectorized_strides. Cancel stage-local tile symbols before
// using the view in another stage.
FailureOr<DenseExtent> denseExtent(const TensorDescDTO &view, const TemplateInfo &tmpl) {
  if (view.repeats.empty() || view.repeats.size() != view.strides.size()) {
    return failure();
  }
  auto pending = collectDenseAxes(view);
  if (failed(pending)) {
    return failure();
  }
  std::string extent = "1";
  std::vector<size_t> consumed;
  while (!pending->empty()) {
    FailureOr<size_t> next = matchNextDenseAxis(view, *pending, extent);
    if (failed(next)) {
      return failure();
    }
    auto product = MultiplyExpressions(extent, view.repeats[*next]);
    if (!product) {
      return failure();
    }
    extent = product.value();
    consumed.push_back(*next);
    pending->erase(llvm::find(*pending, *next));
  }
  if (failed(requireOriginalAxisSymbols(extent, tmpl))) {
    return failure();
  }
  auto order = consumedAxisOrder(view, tmpl, consumed);
  if (failed(order)) {
    return failure();
  }
  return DenseExtent{extent, std::move(*order)};
}

// Both views list the very same original axes, but multiply them out in a
// different order.
bool axisOrdersDisagree(const std::vector<std::string> &left, const std::vector<std::string> &right) {
  // Stages can name their original shape axes differently. Compare order
  // when both views use the same original names.
  const bool sameAxes = llvm::all_of(left, [&](StringRef axis) { return llvm::is_contained(right, axis); }) &&
                        llvm::all_of(right, [&](StringRef axis) { return llvm::is_contained(left, axis); });
  return sameAxes && left != right;
}

// Every Load in `reader` that reads the workspace has to multiply its elements
// out over the original axes in the writer's order, as long as both name the
// same axes. Equal element counts alone would let a transposed read through.
LogicalResult readersFollowWriterOrder(const TemplateInfo &reader, const NodeInfo &source,
                                       const std::vector<std::string> &writerOrder) {
  for (const auto &consumer : reader.nodes) {
    const bool readsSource = llvm::any_of(
        consumer.input_names, [&](StringRef input) { return llvm::is_contained(source.output_names, input); });
    if (consumer.type != "Load" || !readsSource) {
      continue;
    }
    auto read = denseExtent(consumer.output.tensor, reader);
    if (failed(read) || axisOrdersDisagree(writerOrder, read->axisOrder)) {
      return failure();
    }
  }
  return success();
}

// Resolve only original shape symbols, in their owning stage. Relation edges
// must point to an earlier stage, so recursive substitution cannot form a cycle
// or accidentally equate a stage-local tiling variable with a global extent.
FailureOr<llvm::StringSet<>> collectOriginalStageSymbols(const PlanInfo &plan, int64_t stage) {
  llvm::StringSet<> originalSymbols;
  bool foundStage = false;
  for (const auto &tmpl : plan.templates) {
    if (tmpl.stage_id != stage) {
      continue;
    }
    foundStage = true;
    auto symbols = collectOriginalAxisSymbols(tmpl.axes);
    if (failed(symbols)) {
      return failure();
    }
    originalSymbols.insert(symbols->begin(), symbols->end());
  }
  if (!foundStage) {
    return failure();
  }
  return std::move(originalSymbols);
}

FailureOr<std::string> normalizeWorkspaceExtent(const PlanInfo &plan, int64_t stage, StringRef extent) {
  auto originalSymbols = collectOriginalStageSymbols(plan, stage);
  if (failed(originalSymbols)) {
    return failure();
  }
  auto expression = Expression::Parse(extent.str());
  if (!expression) {
    return failure();
  }
  auto symbols = detail::ExpressionAccess::GetFreeSymbols(expression.value());
  if (!symbols) {
    return failure();
  }
  std::map<std::string, std::string> replacements;
  for (const auto &symbol : symbols.value()) {
    if (!originalSymbols->contains(symbol)) {
      return failure();
    }
    const VarRelationInfo *binding = nullptr;
    for (const auto &relation : plan.var_relations) {
      if (relation.dst_stage == stage && relation.dst_var == symbol) {
        if (binding || relation.src_stage < 0 || relation.src_stage >= stage) {
          return failure();
        }
        binding = &relation;
      }
    }
    if (binding) {
      auto value = normalizeWorkspaceExtent(plan, binding->src_stage, binding->src_expr);
      if (failed(value)) {
        return failure();
      }
      replacements.emplace(symbol, *value);
    }
  }
  auto normalized = detail::ExpressionAccess::Substitute(expression.value(), replacements);
  if (!normalized) {
    return failure();
  }
  return normalized.value().Serialize();
}

const NodeInfo *writerFor(const TemplateInfo &tmpl, const NodeInfo &workspace) {
  if (workspace.input_names.size() != 1) {
    return nullptr;
  }
  const NodeInfo *writer = nullptr;
  for (const auto &node : tmpl.nodes) {
    if (node.type != "Store" || !llvm::is_contained(node.output_names, workspace.input_names.front())) {
      continue;
    }
    if (writer) {
      return nullptr;
    }
    writer = &node;
  }
  return writer;
}
}  // namespace

static LogicalResult mergeWorkspaceWriterExtent(const PlanInfo &plan, const TemplateInfo &reader,
                                                const TemplateInfo &candidate, const NodeInfo &sink,
                                                const NodeInfo &source, Location loc,
                                                std::optional<std::string> &extent) {
  const int64_t id = source.output.buffer.bufferId;
  auto reject = [&](StringRef reason) -> LogicalResult {
    return emitError(loc) << "InvalidWorkspace: workspace " << id << " in stage " << reader.stage_id
                          << " cannot recover its source view: " << reason;
  };
  const NodeInfo *writer = writerFor(candidate, sink);
  if (!writer || writer->output.buffer.space != Space::GM || sink.output.buffer.space != Space::GM) {
    return reject("writer is not a unique GM Store");
  }
  if (writer->output.tensor.dtype != source.output.tensor.dtype) {
    return reject("writer/reader dtype mismatch");
  }
  auto current = denseExtent(writer->output.tensor, candidate);
  if (failed(current)) {
    return reject("writer GM layout is not provably dense and stage independent");
  }
  // Each writer template is held to the reader's axis order, which also keeps
  // the writer templates in agreement.
  if (failed(readersFollowWriterOrder(reader, source, current->axisOrder))) {
    return reject("read/write GM views disagree");
  }
  auto normalized = normalizeWorkspaceExtent(plan, candidate.stage_id, current->elements);
  if (failed(normalized)) {
    return reject("writer extent has invalid cross-stage shape bindings");
  }
  if (extent && !ProveExpressionsEqual(*extent, *normalized)) {
    return reject("writer templates disagree");
  }
  extent = *normalized;
  return success();
}

static LogicalResult findWorkspaceWriterExtent(const PlanInfo &plan, const TemplateInfo &reader, const NodeInfo &source,
                                               Location loc, std::optional<std::string> &extent) {
  const int64_t id = source.output.buffer.bufferId;
  auto reject = [&](StringRef reason) -> LogicalResult {
    return emitError(loc) << "InvalidWorkspace: workspace " << id << " in stage " << reader.stage_id
                          << " cannot recover its source view: " << reason;
  };
  std::optional<int64_t> writerStage;
  for (const auto &candidate : plan.templates) {
    for (const auto &sink : candidate.nodes) {
      if (sink.type != "Workspace" || sink.output.buffer.bufferId != id || sink.input_names.empty()) {
        continue;
      }
      if (candidate.stage_id < 0 || candidate.stage_id >= reader.stage_id) {
        return reject("writer is not in an earlier stage");
      }
      if (writerStage && *writerStage != candidate.stage_id) {
        return reject("multiple writer stages");
      }
      writerStage = candidate.stage_id;
      if (failed(mergeWorkspaceWriterExtent(plan, reader, candidate, sink, source, loc, extent))) {
        return failure();
      }
    }
  }
  if (!extent) {
    return reject("no matching writer");
  }
  for (const auto &candidate : plan.templates) {
    if (candidate.stage_id != *writerStage) {
      continue;
    }
    const auto count = llvm::count_if(candidate.nodes, [&](const NodeInfo &node) {
      return node.type == "Workspace" && node.output.buffer.bufferId == id && !node.input_names.empty();
    });
    if (count != 1) {
      return reject("each writer template must write this workspace exactly once");
    }
  }
  return success();
}

static FailureOr<std::string> resolveWorkspaceReaderExtent(const PlanInfo &plan, const TemplateInfo &reader,
                                                           const NodeInfo &source, StringRef extent, Location loc) {
  const int64_t id = source.output.buffer.bufferId;
  auto reject = [&](StringRef reason) -> FailureOr<std::string> {
    emitError(loc) << "InvalidWorkspace: workspace " << id << " in stage " << reader.stage_id
                   << " cannot recover its source view: " << reason;
    return failure();
  };
  bool hasConsumer = false;
  std::string readerExtent;
  for (const auto &consumer : reader.nodes) {
    for (const auto &input : consumer.input_names) {
      if (!llvm::is_contained(source.output_names, input)) {
        continue;
      }
      hasConsumer = true;
      if (consumer.type != "Load") {
        return reject("source consumer is not a Load");
      }
      auto readExtent = denseExtent(consumer.output.tensor, reader);
      auto normalizedReadExtent = succeeded(readExtent)
                                      ? normalizeWorkspaceExtent(plan, reader.stage_id, readExtent->elements)
                                      : FailureOr<std::string>(failure());
      if (failed(normalizedReadExtent) || !ProveExpressionsEqual(extent.str(), *normalizedReadExtent) ||
          consumer.output.tensor.dtype != source.output.tensor.dtype) {
        return reject("read/write GM views disagree");
      }
      readerExtent = readExtent->elements;
    }
  }
  if (!hasConsumer) {
    return reject("no Load consumer");
  }
  return readerExtent;
}

static FailureOr<TensorValueDTO> buildWorkspaceSourceView(const TemplateInfo &reader, const NodeInfo &source,
                                                          const std::string &readerExtent, Location loc) {
  constexpr unsigned kDecimalRadix = 10;
  constexpr unsigned kBitsPerByte = 8;
  auto reject = [&](StringRef reason) -> FailureOr<TensorValueDTO> {
    emitError(loc) << "InvalidWorkspace: workspace " << source.output.buffer.bufferId << " in stage " << reader.stage_id
                   << " cannot recover its source view: " << reason;
    return failure();
  };
  // The shared object is a flat GM storage view. Each Load/Store keeps its
  // own scheduled descriptor and offset calculation. No writer-local axis
  // or tiling variable is imported into the reader stage.
  TensorValueDTO resolved = source.output;
  resolved.tensor = TensorDescDTO{};
  resolved.tensor.dtype = source.output.tensor.dtype;
  int64_t staticExtent = ShapedType::kDynamic;
  int64_t parsedExtent;
  if (!StringRef(readerExtent).getAsInteger(kDecimalRadix, parsedExtent)) {
    if (parsedExtent < 0) {
      return reject("negative extent");
    }
    staticExtent = parsedExtent;
  }
  resolved.tensor.shape = {staticExtent};
  resolved.tensor.shape_exprs = {readerExtent};
  Type elementType = parseDtype(loc.getContext(), resolved.tensor.dtype);
  if (!elementType) {
    return reject("unsupported element type");
  }
  auto bytes = MultiplyExpressions(readerExtent, std::to_string(elementType.getIntOrFloatBitWidth() / kBitsPerByte));
  if (!bytes) {
    return reject("cannot compute reader view byte size");
  }
  // This is the GM view size. The actual allocation remains in workspace_plan.
  resolved.buffer.sizeBytesExpr = bytes.value();
  return resolved;
}

LogicalResult resolveWorkspaceSourceViews(PlanInfo &plan, Location loc) {
  for (auto &reader : plan.templates) {
    if (!reader.buffer_form) {
      continue;
    }
    for (auto &source : reader.nodes) {
      if (source.type != "Workspace" || !source.input_names.empty() || !source.output.tensor.shape.empty()) {
        continue;
      }
      const int64_t id = source.output.buffer.bufferId;
      auto reject = [&](StringRef reason) -> LogicalResult {
        return emitError(loc) << "InvalidWorkspace: workspace " << id << " in stage " << reader.stage_id
                              << " cannot recover its source view: " << reason;
      };
      if (id < 0 || reader.stage_id < 0 || source.output.buffer.space != Space::GM) {
        return reject("missing workspace identity or stage");
      }
      std::optional<std::string> extent;
      if (failed(findWorkspaceWriterExtent(plan, reader, source, loc, extent))) {
        return failure();
      }
      auto readExtent = resolveWorkspaceReaderExtent(plan, reader, source, *extent, loc);
      if (failed(readExtent)) {
        return failure();
      }
      auto resolved = buildWorkspaceSourceView(reader, source, *readExtent, loc);
      if (failed(resolved)) {
        return failure();
      }
      source.output = *resolved;
      source.outputs = {*resolved};
      for (auto &consumer : reader.nodes) {
        for (size_t i = 0; i < consumer.input_names.size(); ++i) {
          if (llvm::is_contained(source.output_names, consumer.input_names[i])) {
            if (i >= consumer.inputs.size()) {
              return reject("missing consumer descriptor");
            }
            consumer.inputs[i] = *resolved;
          }
        }
      }
    }
  }
  return success();
}
}  // namespace mlir::afir::bridge
