/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "kernel_compile_features.h"
#include "../../common/string_pattern.h"

#include <algorithm>
#include <iterator>
#include <limits>
#include <utility>
#include "model_spec_log.h"

namespace model_spec {
namespace detail {
namespace {
bool PrepareKernelNamePattern(const std::string &pattern, std::string &normalized) {
  return string_pattern::TrimAndValidatePattern(pattern, normalized) == string_pattern::PatternStatus::Valid;
}

bool Invalid(const std::string &field, const char *reason) {
  MODEL_SPEC_DLOGE("Static compile options: %s: %s", field.c_str(), reason);
  return false;
}

template <typename T>
bool CheckArray(const T *data, uint64_t count, const std::string &field) {
  // 零数量允许空指针；这里只校验输入约定和容量上限，实际可读长度由调用方保证。
  if (count != 0 && data == nullptr) {
    return Invalid(field, "nonzero count requires a non-null array");
  }
  if (count > static_cast<uint64_t>(std::numeric_limits<ptrdiff_t>::max()) / sizeof(T) ||
      count > std::vector<T>().max_size()) {
    return Invalid(field, "count exceeds addressable array capacity");
  }
  return true;
}

bool CopyStrings(const char *const *data, uint64_t count, const std::string &field, std::vector<std::string> &out) {
  // 追加深拷贝而非覆盖，供同类型名单合并使用；编译参数按完整字符串保存，不拆分。
  if (!CheckArray(data, count, field)) {
    return false;
  }
  if (count > out.max_size() - out.size()) {
    return Invalid(field, "combined count exceeds string vector capacity");
  }
  for (uint64_t i = 0; i < count; ++i) {
    if (data[i] == nullptr || data[i][0] == '\0') {
      return Invalid(field + "[" + std::to_string(i) + "]", "string must not be null or empty");
    }
    out.emplace_back(data[i]);
  }
  return true;
}

// 把一个 SK feature 的 kernelNames 转成多条 KernelOptionRule
bool AppendKernelFeatureRules(const aclmdlRISpecSKFeature &feature, const std::string &field,
                              const std::vector<std::string> &arguments, std::vector<KernelOptionRule> &output,
                              bool skipEarlyStart = false) {
  std::vector<std::string> patterns;
  if (!CopyStrings(feature.kernelNames, feature.kernelNameCount, field + ".kernelNames", patterns)) {
    return false;
  }

  for (size_t i = 0; i < patterns.size(); ++i) {
    KernelOptionRule rule;
    if (!PrepareKernelNamePattern(patterns[i], rule.kernelPattern)) {
      return Invalid(field + ".kernelNames[" + std::to_string(i) + "]", "invalid SuperKernel name pattern");
    }
    rule.compileArguments = arguments;
    rule.skipEarlyStart = skipEarlyStart;
    output.push_back(std::move(rule));
  }
  return true;
}

bool ConvertDebugSyncAll(const aclmdlRISpecSKFeature &feature, const std::string &field, const aclmdlRISpecOptions &,
                         std::vector<KernelOptionRule> &output) {
  return AppendKernelFeatureRules(feature, field, {}, output, true);
}

bool ConvertDebugPerOpMaxCoreNum(const aclmdlRISpecSKFeature &feature, const std::string &field,
                                 const aclmdlRISpecOptions &, std::vector<KernelOptionRule> &output) {
  return AppendKernelFeatureRules(feature, field, {"-D__ASCENDC_SUPER_KERNEL_DEBUG__"}, output);
}

bool IsEarlyStartArgument(const std::string &argument) {
  return argument == "-D__ASCENDC_SUPERKERNEL_EARLY_START_V3" || argument == "-D__ASCENDC_ENABLE_SET_NEXT_TASK_START" ||
         argument == "-D__ASCENDC_ENABLE_WAIT_PRE_TASK_END";
}

bool ConvertEarlyStart(const aclmdlRISpecSKFeature &feature, const std::string &field, const aclmdlRISpecOptions &,
                       std::vector<KernelOptionRule> &output) {
  return AppendKernelFeatureRules(feature, field,
                                  {"-D__ASCENDC_SUPERKERNEL_EARLY_START_V3", "-D__ASCENDC_ENABLE_SET_NEXT_TASK_START",
                                   "-D__ASCENDC_ENABLE_WAIT_PRE_TASK_END"},
                                  output);
}

bool ConvertDcciDisableOnKernel(const aclmdlRISpecSKFeature &currentFeature, const std::string &,
                                const aclmdlRISpecOptions &options, std::vector<KernelOptionRule> &output) {
  // 第一个 disable feature 统一处理所有 DCCI 名单，避免重复转换产生 -D、-U、-D 的顺序。
  const auto firstDisable = std::find_if(options.specSKFeatures, options.specSKFeatures + options.specSKFeatureCount,
                                         [](const aclmdlRISpecSKFeature &feature) {
                                           return std::string_view(feature.feature) == "DCCI_DISABLE_ON_KERNEL";
                                         });
  if (&currentFeature != firstDisable) {
    return true;
  }
  // InitSk 已保证 disable 名单非空；sub-combine 全局启用 GM DCCI，与是否命中名单无关。
  // 先保存全局 -D，再保存 before/after 的 -U；Get 按规则顺序追加参数，
  // 因此命中 before/after 的 kernel 最终取消宏定义，且不受输入 feature 排列顺序影响。
  output.push_back({".*", {"-D__ASCENDC_SUPER_KERNEL_ENABLE_GM_GET_SET_VALUE_DCCI__"}});
  for (size_t i = 0; i < options.specSKFeatureCount; ++i) {
    const auto &feature = options.specSKFeatures[i];
    const std::string_view name(feature.feature);
    if (name != "DCCI_BEFORE_KERNEL_START" && name != "DCCI_AFTER_KERNEL_END") {
      continue;
    }
    if (!AppendKernelFeatureRules(feature, "specSKFeatures[" + std::to_string(i) + "]",
                                  {"-U__ASCENDC_SUPER_KERNEL_ENABLE_GM_GET_SET_VALUE_DCCI__"}, output)) {
      return false;
    }
  }
  return true;
}

struct SkConverter {
  const char *feature;
  bool (*convert)(const aclmdlRISpecSKFeature &, const std::string &, const aclmdlRISpecOptions &,
                  std::vector<KernelOptionRule> &);
};
// 集中登记当前需要处理的SK feature转换入口；convert为nullptr或表外feature暂不处理。
constexpr SkConverter SK_OPTIONS[] = {
    {"PRELOAD_CODE", nullptr},
    {"SPLIT_MODE", nullptr},
    {"STREAM_FUSION", nullptr},
    {"DCCI_DISABLE_ON_KERNEL", ConvertDcciDisableOnKernel},
    {"DEBUG_SYNC_ALL", ConvertDebugSyncAll},
    {"KERNEL_MAP", nullptr},
    {"AUTO_OP_PARALLEL", nullptr},
    {"DCCI_BEFORE_KERNEL_START", nullptr},
    {"DEBUG_OP_EXEC_TRACE", nullptr},
    {"DEBUG_CROSS_CORE_SYNC_CHECK", nullptr},
    {"OPT_EXTEND_OPTION", nullptr},
    {"DEBUG_EXTEND_OPTION", nullptr},
    {"DCCI_AFTER_KERNEL_END", nullptr},
    {"AGGRESSIVE_OPT_STRATEGIES", nullptr},
    {"UBUF_LOCK_IGNORE_KERNEL", nullptr},
    {"EARLY_START", ConvertEarlyStart},
    {"DEBUG_PER_OP_MAX_CORE_NUM", ConvertDebugPerOpMaxCoreNum},
};

constexpr bool StringEqual(const char *lhs, const char *rhs) {
  while (*lhs != '\0' && *rhs != '\0') {
    if (*lhs != *rhs) {
      return false;
    }
    ++lhs;
    ++rhs;
  }
  return *lhs == *rhs;
}

constexpr bool UniqueSkOptions() {
  for (size_t i = 0; i < std::size(SK_OPTIONS); ++i) {
    for (size_t j = i + 1; j < std::size(SK_OPTIONS); ++j) {
      if (StringEqual(SK_OPTIONS[i].feature, SK_OPTIONS[j].feature)) {
        return false;
      }
    }
  }
  return true;
}
// 编译期间拒绝重复feature名，避免查询时只找到第一项而掩盖配置表错误。
static_assert(UniqueSkOptions(), "Each SK feature name must have exactly one descriptor");
}  // namespace

bool CompileOptionFeature::Init(const aclmdlRISpecOptions *options) {
  // 本对象由临时Manager初始化；任一步失败时由Manager丢弃，不覆盖旧的有效配置。
  rules_.clear();
  return options == nullptr || (InitBasic(options) && InitSk(options));
}

bool CompileOptionFeature::InitBasic(const aclmdlRISpecOptions *options) {
  const auto count = options->specCompileOptionCount;
  const auto *basicOptions = options->specCompileOptions;
  auto &rules = rules_[CompileOptionType::BASIC];
  if (!CheckArray(basicOptions, count, "specCompileOptions") || count > rules.max_size()) {
    return Invalid("specCompileOptions", "invalid rule array");
  }
  for (uint64_t i = 0; i < count; ++i) {
    const auto field = "specCompileOptions[" + std::to_string(i) + "]";
    const auto &option = basicOptions[i];
    KernelOptionRule rule;
    // nullptr表示全局规则，与局部规则共用列表并保留输入顺序；空串仍由模式校验拒绝。
    if (!PrepareKernelNamePattern(option.kernelName == nullptr ? ".*" : option.kernelName, rule.kernelPattern)) {
      return Invalid(field + ".kernelName", "invalid SuperKernel name pattern");
    }
    if (!CopyStrings(option.compileOptions, option.compileOptionCount, field + ".compileOptions",
                     rule.compileArguments)) {
      return false;
    }
    rules.push_back(std::move(rule));
  }
  return true;
}

bool CompileOptionFeature::InitSk(const aclmdlRISpecOptions *options) {
  if (!CheckArray(options->specSKFeatures, options->specSKFeatureCount, "specSKFeatures")) {
    return false;
  }
  // DCCI 转换会读取整个 feature 数组，因此先统一校验名称和名单数量，再执行转换。
  for (size_t i = 0; i < options->specSKFeatureCount; ++i) {
    const auto &feature = options->specSKFeatures[i];
    if (feature.feature == nullptr || feature.feature[0] == '\0') {
      return Invalid("specSKFeatures[" + std::to_string(i) + "].feature", "feature must not be null or empty");
    }
    if (feature.kernelNameCount == 0) {
      return Invalid("specSKFeatures[" + std::to_string(i) + "].kernelNameCount", "kernel list must not be empty");
    }
  }
  for (size_t i = 0; i < options->specSKFeatureCount; ++i) {
    const auto &feature = options->specSKFeatures[i];
    const auto field = "specSKFeatures[" + std::to_string(i) + "]";
    const auto converter = std::find_if(std::begin(SK_OPTIONS), std::end(SK_OPTIONS), [&](const SkConverter &item) {
      return std::string_view(item.feature) == feature.feature;
    });
    if (converter == std::end(SK_OPTIONS) || converter->convert == nullptr) {
      continue;
    }
    if (!converter->convert(feature, field, *options, rules_[CompileOptionType::SK])) {
      return Invalid(field + "." + converter->feature, "invalid SK feature configuration");
    }
  }
  return true;
}

std::vector<std::string> CompileOptionFeature::Get(CompileOptionType type, std::string_view entry,
                                                   bool enableSk) const {
  if (type != CompileOptionType::BASIC && type != CompileOptionType::SK) {
    MODEL_SPEC_DLOGE("Unknown static compile option channel: %u (expected BASIC or SK)", static_cast<unsigned>(type));
    return {};
  }
  std::vector<std::string> result;
  if (type == CompileOptionType::SK && enableSk) {
    result.emplace_back("--enable-super-kernel");
  }
  const auto rules = rules_.find(type);
  if (rules == rules_.end()) {
    return result;
  }
  const std::string kernelName(entry);
  const bool skipEarlyStart =
      type == CompileOptionType::SK &&
      std::any_of(rules->second.begin(), rules->second.end(), [&](const KernelOptionRule &rule) {
        return rule.skipEarlyStart && string_pattern::MatchPattern(rule.kernelPattern, kernelName).matched;
      });
  for (const auto &rule : rules->second) {
    const auto match = string_pattern::MatchPattern(rule.kernelPattern, kernelName);
    if (match.status != string_pattern::PatternStatus::Valid) {
      MODEL_SPEC_DLOGE("invalid SuperKernel name pattern: [%s]", rule.kernelPattern.c_str());
      continue;
    }
    if (match.matched) {
      for (const auto &argument : rule.compileArguments) {
        if (skipEarlyStart && IsEarlyStartArgument(argument)) {
          continue;
        }
        if (type == CompileOptionType::BASIC) {
          result.push_back(argument);
          continue;
        }
        // SK规则可能因多个模式同时命中而重复；只保留首次出现的完整参数。
        if (std::find(result.begin(), result.end(), argument) == result.end()) {
          result.push_back(argument);
        }
      }
    }
  }
  return result;
}

}  // namespace detail
}  // namespace model_spec
