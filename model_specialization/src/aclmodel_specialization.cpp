/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file aclmodel_specialization.cpp
 * \brief Public model specialization entry point.
 */

#include "aclmodel_specialization.h"

#include <cinttypes>
#include <new>
#include <stdexcept>

#include "acl_spec_optimizer.h"
#include "feature_manager.h"
#include "model_spec_log.h"
#include "spec_scope_launch.h"

using model_spec::AclSpecOptimizer;
using model_spec::FeatureManager;

namespace {
aclError OptimizeModelImpl(aclmdlRI modelRI, aclmdlRISpecOptions *options, bool isScopeJit) {
  const char *apiName = isScopeJit ? "aclmdlRISpecOptimizeByFlag" : "aclmdlRISpecOptimize";
  try {
    FeatureManager featureManager;
    if (!featureManager.Init(options, isScopeJit)) {
      // 非法配置项的名称、当前值与期望值已由 CompileOptionFeature 校验时逐项输出，此处补充结论。
      MODEL_SPEC_DLOGE("%s invalid configuration: model=%p options=%p specCompileOptionCount=%" PRIu64
                       " specSKFeatureCount=%" PRIu64
                       ", reason=invalid specCompileOptions or specSKFeatures, "
                       "expected each option non-null and kernelName pattern valid",
                       apiName, modelRI, static_cast<const void *>(options),
                       options == nullptr ? 0UL : options->specCompileOptionCount,
                       options == nullptr ? 0UL : options->specSKFeatureCount);
      return ACL_ERROR_INVALID_PARAM;
    }
    AclSpecOptimizer optimizer;
    const aclError result = optimizer.Init(modelRI);
    if (result != ACL_SUCCESS) {
      return result;
    }
    return optimizer.Optimize(modelRI, featureManager);
  } catch (const std::bad_alloc &) {
    MODEL_SPEC_DLOGE("%s allocation exception: model=%p", apiName, modelRI);
    return ACL_ERROR_BAD_ALLOC;
  } catch (const std::length_error &) {
    MODEL_SPEC_DLOGE("%s length exception: model=%p", apiName, modelRI);
    return ACL_ERROR_BAD_ALLOC;
  } catch (const std::invalid_argument &) {
    MODEL_SPEC_DLOGE("%s invalid argument exception: model=%p", apiName, modelRI);
    return ACL_ERROR_INVALID_PARAM;
  } catch (const std::exception &error) {
    MODEL_SPEC_DLOGE("%s exception: model=%p reason=%s", apiName, modelRI, error.what());
    return ACL_ERROR_FAILURE;
  } catch (...) {
    MODEL_SPEC_DLOGE("%s unknown exception: model=%p", apiName, modelRI);
    return ACL_ERROR_FAILURE;
  }
}

aclError SpecScopeEntry(aclrtStream stream, model_spec::SpecScopeMarkerKind kind) {
  const char *apiName =
      kind == model_spec::SpecScopeMarkerKind::Begin ? "aclmdlRISpecScopeBegin" : "aclmdlRISpecScopeEnd";
  try {
    return model_spec::LaunchSpecScopeMarker(stream, kind);
  } catch (const std::bad_alloc &) {
    MODEL_SPEC_DLOGE("%s allocation exception: stream=%p", apiName, stream);
    return ACL_ERROR_BAD_ALLOC;
  } catch (const std::length_error &) {
    MODEL_SPEC_DLOGE("%s length exception: stream=%p", apiName, stream);
    return ACL_ERROR_BAD_ALLOC;
  } catch (const std::invalid_argument &) {
    MODEL_SPEC_DLOGE("%s invalid argument exception: stream=%p", apiName, stream);
    return ACL_ERROR_INVALID_PARAM;
  } catch (const std::exception &error) {
    MODEL_SPEC_DLOGE("%s exception: stream=%p reason=%s", apiName, stream, error.what());
    return ACL_ERROR_FAILURE;
  } catch (...) {
    MODEL_SPEC_DLOGE("%s unknown exception: stream=%p", apiName, stream);
    return ACL_ERROR_FAILURE;
  }
}
}  // namespace

aclError aclmdlRISpecOptimize(aclmdlRI modelRI, aclmdlRISpecOptions *options) {
  return OptimizeModelImpl(modelRI, options, false);
}

aclError aclmdlRISpecOptimizeByFlag(aclmdlRI modelRI, aclmdlRISpecOptions *options) {
  return OptimizeModelImpl(modelRI, options, true);
}

aclError aclmdlRISpecScopeBegin(aclrtStream stream) {
  return SpecScopeEntry(stream, model_spec::SpecScopeMarkerKind::Begin);
}

aclError aclmdlRISpecScopeEnd(aclrtStream stream) {
  return SpecScopeEntry(stream, model_spec::SpecScopeMarkerKind::End);
}
