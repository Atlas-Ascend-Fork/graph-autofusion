/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "elu_api_call.h"

#include <sstream>
#include "attr_utils.h"
#include "ascir_ops.h"
#include "common_utils.h"
#include "common/ge_common/debug/log.h"
#include "graph/ascendc_ir/utils/asc_tensor_utils.h"
#include "common/checker.h"
#include "api_call/utils/api_call_factory.h"
#include "codegen/expression_convert_struct.h"

namespace codegen {
using namespace std;
using namespace af::ops;
using namespace af::ascir_op;
using namespace ascgen_utils;

Status EluApiCall::Generate(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                            const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                            const std::vector<std::reference_wrapper<const Tensor>> &outputs,
                            std::string &result) const {
  auto x = inputs[0].get();
  auto y = outputs[0].get();

  (void)RegisterBasicDumpParam(this->api_name_, inputs, outputs, CombinedExprFactory::SymbolVar(x.actual_size.Str()));

  stringstream ss;
  ss << this->api_name_ << "(" << y << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, y) << "], " << x << "["
     << tpipe.tiler.TensorVectorizedOffset(current_axis, x) << "], "
     << "(float)" << std::to_string(this->alpha) << ", "
     << "(float)" << std::to_string(this->scale) << ", "
     << "(float)" << std::to_string(this->input_scale) << ", " << x.actual_size << ");" << std::endl;
  result = ss.str();

  return af::SUCCESS;
}

Status EluApiCall::ParseAttr(const ascir::NodeView &node) {
  GE_CHK_GRAPH_STATUS_RET(node->attr.ir_attr->GetAttrValue("alpha", this->alpha),
                          "Failed to get Elu alpha attr, node = %s", node->GetNamePtr());
  GE_CHK_GRAPH_STATUS_RET(node->attr.ir_attr->GetAttrValue("scale", this->scale),
                          "Failed to get Elu scale attr, node = %s", node->GetNamePtr());
  GE_CHK_GRAPH_STATUS_RET(node->attr.ir_attr->GetAttrValue("input_scale", this->input_scale),
                          "Failed to get Elu input_scale attr, node = %s", node->GetNamePtr());
  GELOGI("name:%s, alpha:%f, scale:%f, input_scale:%f", node->GetNamePtr(), this->alpha, this->scale,
         this->input_scale);
  return af::SUCCESS;
}

static ApiCallRegister<EluApiCall> register_elu_api_call("EluApiCall");
}  // namespace codegen
