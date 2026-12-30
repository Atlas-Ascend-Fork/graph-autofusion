/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AUTOFUSE_COMMON_INDIRECT_LOAD_GRAPH_QUERY_H
#define AUTOFUSE_COMMON_INDIRECT_LOAD_GRAPH_QUERY_H

#include <cstddef>
#include <utility>
#include <vector>
#include "ascir.h"

namespace ascgen_utils::indirect_load {
af::AscNodePtr GetPostReduceConsumer(const af::AscNodePtr &node);
af::AscNodePtr GetPostReduceInputProducer(const af::AscNodePtr &node);
// Returns the SIMT/normal materialization boundary, which may precede the Reduce input.
af::AscNodePtr GetSimtPostReduceLocalProducer(const af::AscNodePtr &node);
// Returns true when a node downstream of the post Reduce consumes the IndirectLoad value itself.
bool IsSimtValueConsumedByPostReduceTail(const af::AscNodePtr &node);
// Returns the terminal tensor ID of a chain whose API emission is skipped.
ascir::TensorId FindSkippedChainResultTensor(const af::AscNodePtr &root);
bool ShouldSkipTpipeTensorCollection(const af::AscNodePtr &node);

// 双 gather 水平融合：按 GetAllNodes 顺序收集图中全部 IndirectLoad 节点（确定性顺序）。
std::vector<af::AscNodePtr> GetAllIndirectLoadNodes(const af::AscGraph &graph);

af::AscNodePtr GetInputProducer(const af::AscNodePtr &node, size_t input_index);
af::AscNodePtr GetOnlyOutputConsumer(const af::AscNodePtr &node);
af::AscNodePtr FindIndirectLoadNode(const af::AscGraph &graph);
af::Status ValidateSingleIndirectLoadNode(const af::AscGraph &graph, af::AscNodePtr &node);
bool GetPrebuiltYTilingCase(const af::AscGraph &graph, af::AxisId &tile_id,
                            std::pair<af::AxisPtr, af::AxisPtr> &tiling);
}  // namespace ascgen_utils::indirect_load

#endif  // AUTOFUSE_COMMON_INDIRECT_LOAD_GRAPH_QUERY_H
