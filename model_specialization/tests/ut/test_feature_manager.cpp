/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "feature_manager.h"

#include <algorithm>
#include <future>
#include <iterator>
#include <limits>
#include <thread>
#include <utility>
#include <vector>
#include "gtest/gtest.h"

namespace model_spec {
namespace {
using Arguments = std::vector<std::string>;

class FeatureManagerTest : public testing::Test {
 protected:
  FeatureManager manager;
  aclmdlRISpecOptions options{};
  const uint64_t defaultJobs = std::max<uint64_t>(1, std::thread::hardware_concurrency() * 7ULL / 10);
};

TEST_F(FeatureManagerTest, DefaultsAndInvalidQueries) {
  EXPECT_EQ(manager.Get<Feature::COMPILE_JOBS>(), 0U);
  EXPECT_FALSE(manager.Get<Feature::ENABLE_SK>());
  EXPECT_TRUE(manager.Get<Feature::BASIC_COMPILE_OPTIONS>("add").empty());
  EXPECT_TRUE(manager.Get<Feature::SK_COMPILE_OPTIONS>("add").empty());

  ASSERT_TRUE(manager.Init(nullptr));
  EXPECT_EQ(manager.Get<Feature::COMPILE_JOBS>(), defaultJobs);
  EXPECT_FALSE(manager.Get<Feature::ENABLE_SK>());
  EXPECT_TRUE(manager.Get<Feature::BASIC_COMPILE_OPTIONS>("add").empty());
  EXPECT_TRUE(manager.Get<Feature::SK_COMPILE_OPTIONS>("add").empty());
  EXPECT_TRUE(manager.Get<Feature::BASIC_COMPILE_OPTIONS>("").empty());
  EXPECT_TRUE(manager.Get<Feature::SK_COMPILE_OPTIONS>("").empty());
}

TEST_F(FeatureManagerTest, JobsAndEnableSkAreModelLevelOptions) {
  options.jobs = 0;
  options.enableSK = false;
  ASSERT_TRUE(manager.Init(&options));
  EXPECT_EQ(manager.Get<Feature::COMPILE_JOBS>(), defaultJobs);
  EXPECT_FALSE(manager.Get<Feature::ENABLE_SK>());

  options.jobs = 8;
  options.enableSK = true;
  ASSERT_TRUE(manager.Init(&options));
  EXPECT_EQ(manager.Get<Feature::COMPILE_JOBS>(), 8U);
  EXPECT_TRUE(manager.Get<Feature::ENABLE_SK>());
  EXPECT_EQ(manager.Get<Feature::SK_COMPILE_OPTIONS>("add"), (Arguments{"--enable-super-kernel"}));
}

TEST_F(FeatureManagerTest, NegativeJobsUseAutomaticCpuCount) {
  for (int64_t jobs : {int64_t{-1}, int64_t{-2}, std::numeric_limits<int64_t>::min()}) {
    options.jobs = static_cast<uint64_t>(jobs);
    ASSERT_TRUE(manager.Init(&options));
    EXPECT_EQ(manager.Get<Feature::COMPILE_JOBS>(), defaultJobs) << jobs;
  }
}

TEST_F(FeatureManagerTest, PositiveJobsArePreserved) {
  for (uint64_t jobs : {uint64_t{1}, uint64_t{8}, static_cast<uint64_t>(std::numeric_limits<int64_t>::max())}) {
    options.jobs = jobs;
    ASSERT_TRUE(manager.Init(&options));
    EXPECT_EQ(manager.Get<Feature::COMPILE_JOBS>(), jobs);
  }
}

TEST_F(FeatureManagerTest, ScopeModeIsLocalAndChangesOnlyAfterSuccessfulInitialization) {
  FeatureManager other;
  EXPECT_FALSE(manager.Get<Feature::IS_SCOPE_JIT>());
  aclmdlRISpecOptions invalid{};
  invalid.specCompileOptionCount = 1;
  for (bool scope : {true, false}) {
    ASSERT_TRUE(manager.Init(nullptr, scope));
    EXPECT_EQ(manager.Get<Feature::IS_SCOPE_JIT>(), scope);
    EXPECT_FALSE(other.Get<Feature::IS_SCOPE_JIT>());
    EXPECT_FALSE(manager.Init(&invalid, !scope));
    EXPECT_EQ(manager.Get<Feature::IS_SCOPE_JIT>(), scope);
  }
  ASSERT_TRUE(manager.Init(nullptr, true));
  ASSERT_TRUE(manager.Init(nullptr));
  EXPECT_FALSE(manager.Get<Feature::IS_SCOPE_JIT>());
}

TEST_F(FeatureManagerTest, BasicCompileOptionsUseGlobalAndPatternRules) {
  const char *globalArgs[] = {"-DGLOBAL=1"};
  const char *addArgs[] = {"-O2", "-DADD=1"};
  const char *matmulArgs[] = {"-O3", "-DMATMUL=1"};
  aclmdlRISpecCompileOption basic[] = {
      {nullptr, 1, globalArgs},
      {"addcustom.*", 2, addArgs},
      {"matmul_.*", 2, matmulArgs},
  };
  options.specCompileOptionCount = 3;
  options.specCompileOptions = basic;
  ASSERT_TRUE(manager.Init(&options));

  EXPECT_EQ(manager.Get<Feature::BASIC_COMPILE_OPTIONS>("addcustom_tiling"),
            (Arguments{"-DGLOBAL=1", "-O2", "-DADD=1"}));
  EXPECT_EQ(manager.Get<Feature::BASIC_COMPILE_OPTIONS>("matmul_aic_only"),
            (Arguments{"-DGLOBAL=1", "-O3", "-DMATMUL=1"}));
  EXPECT_EQ(manager.Get<Feature::BASIC_COMPILE_OPTIONS>("AddCustom_tiling"), (Arguments{"-DGLOBAL=1"}));
}

TEST_F(FeatureManagerTest, BasicCompileOptionsAreDeepCopied) {
  {
    std::string pattern = "add.*";
    std::string argument = "-O2";
    const char *args[] = {argument.c_str()};
    aclmdlRISpecCompileOption basic{pattern.c_str(), 1, args};
    options.specCompileOptionCount = 1;
    options.specCompileOptions = &basic;
    ASSERT_TRUE(manager.Init(&options));
  }
  auto result = manager.Get<Feature::BASIC_COMPILE_OPTIONS>("addcustom");
  ASSERT_EQ(result, (Arguments{"-O2"}));
  result[0] = "-O0";
  EXPECT_EQ(manager.Get<Feature::BASIC_COMPILE_OPTIONS>("addcustom"), (Arguments{"-O2"}));
}

TEST_F(FeatureManagerTest, InvalidBasicInputsFail) {
  aclmdlRISpecCompileOption basic{};
  options.specCompileOptionCount = 1;
  options.specCompileOptions = &basic;

  for (const char *pattern : {"", " \t ", "[a-z]", "^add", "add$", "add+", "add?", "(add)", "add|mul", "*add"}) {
    basic.kernelName = pattern;
    EXPECT_FALSE(manager.Init(&options)) << pattern;
  }

  basic.kernelName = "add.*";
  basic.compileOptionCount = 1;
  basic.compileOptions = nullptr;
  EXPECT_FALSE(manager.Init(&options));

  const char *badArgs[] = {nullptr};
  basic.compileOptions = badArgs;
  EXPECT_FALSE(manager.Init(&options));
  badArgs[0] = "";
  EXPECT_FALSE(manager.Init(&options));

  basic.compileOptionCount = 0;
  basic.compileOptions = nullptr;
  EXPECT_TRUE(manager.Init(&options));
}

TEST_F(FeatureManagerTest, EnableSkControlsSkOptionEmission) {
  const char *debugNames[] = {".*"};
  aclmdlRISpecSKFeature debugFeature{"DEBUG_PER_OP_MAX_CORE_NUM", 1, debugNames};
  options.specSKFeatureCount = 1;
  options.specSKFeatures = &debugFeature;

  options.enableSK = false;
  ASSERT_TRUE(manager.Init(&options));
  EXPECT_TRUE(manager.Get<Feature::SK_COMPILE_OPTIONS>("add").empty());

  options.enableSK = true;
  ASSERT_TRUE(manager.Init(&options));
  EXPECT_EQ(manager.Get<Feature::SK_COMPILE_OPTIONS>("add"),
            (Arguments{"--enable-super-kernel", "-D__ASCENDC_SUPER_KERNEL_DEBUG__"}));
}

TEST_F(FeatureManagerTest, SkFeaturesGenerateKernelSpecificOptions) {
  const char *debugNames[] = {"add.*", "matmul_.*"};
  const char *dcciNames[] = {"add.*"};
  aclmdlRISpecSKFeature skFeatures[] = {
      {"DEBUG_PER_OP_MAX_CORE_NUM", 2, debugNames},
      {"DCCI_DISABLE_ON_KERNEL", 1, dcciNames},
  };
  options.enableSK = true;
  options.specSKFeatureCount = std::size(skFeatures);
  options.specSKFeatures = skFeatures;
  ASSERT_TRUE(manager.Init(&options));

  EXPECT_EQ(manager.Get<Feature::SK_COMPILE_OPTIONS>("addcustom"),
            (Arguments{"--enable-super-kernel", "-D__ASCENDC_SUPER_KERNEL_DEBUG__",
                       "-D__ASCENDC_SUPER_KERNEL_ENABLE_GM_GET_SET_VALUE_DCCI__"}));
  EXPECT_EQ(manager.Get<Feature::SK_COMPILE_OPTIONS>("matmul_123"),
            (Arguments{"--enable-super-kernel", "-D__ASCENDC_SUPER_KERNEL_DEBUG__",
                       "-D__ASCENDC_SUPER_KERNEL_ENABLE_GM_GET_SET_VALUE_DCCI__"}));
  EXPECT_EQ(manager.Get<Feature::SK_COMPILE_OPTIONS>("relu"),
            (Arguments{"--enable-super-kernel", "-D__ASCENDC_SUPER_KERNEL_ENABLE_GM_GET_SET_VALUE_DCCI__"}));
}

TEST_F(FeatureManagerTest, DcciUndefinesFollowGlobalDefineRegardlessOfFeatureOrder) {
  aclmdlRISpecOptions config{};
  const char *disable[] = {"add.*"};
  const char *before[] = {"add.*", "before.*"};
  const char *after[] = {"add.*", "after.*"};
  aclmdlRISpecSKFeature features[] = {
      {"DCCI_DISABLE_ON_KERNEL", 1, disable}, {"DCCI_BEFORE_KERNEL_START", 2, before},
      {"DCCI_DISABLE_ON_KERNEL", 1, disable}, {"DCCI_AFTER_KERNEL_END", 2, after},
      {"DCCI_DISABLE_ON_KERNEL", 1, disable},
  };
  config.enableSK = true;
  config.specSKFeatureCount = 5;
  config.specSKFeatures = features;
  for (size_t i = 0; i < 5; ++i) {
    ASSERT_TRUE(manager.Init(&config));
    for (const char *name : {"addcustom", "before_kernel", "after_kernel"}) {
      EXPECT_EQ(manager.Get<Feature::SK_COMPILE_OPTIONS>(name),
                (Arguments{"--enable-super-kernel", "-D__ASCENDC_SUPER_KERNEL_ENABLE_GM_GET_SET_VALUE_DCCI__",
                           "-U__ASCENDC_SUPER_KERNEL_ENABLE_GM_GET_SET_VALUE_DCCI__"}));
    }
    EXPECT_EQ(manager.Get<Feature::SK_COMPILE_OPTIONS>("relu"),
              (Arguments{"--enable-super-kernel", "-D__ASCENDC_SUPER_KERNEL_ENABLE_GM_GET_SET_VALUE_DCCI__"}));
    std::swap(features[0], features[i]);
  }
}

TEST_F(FeatureManagerTest, EverySkFeatureRequiresNonemptyKernelList) {
  aclmdlRISpecSKFeature feature{};
  options.enableSK = true;
  options.specSKFeatureCount = 1;
  options.specSKFeatures = &feature;
  const char *names[] = {".*"};
  feature.kernelNames = names;
  for (const char *name :
       {"PRELOAD_CODE", "SPLIT_MODE", "STREAM_FUSION", "DCCI_DISABLE_ON_KERNEL", "DEBUG_SYNC_ALL", "KERNEL_MAP",
        "AUTO_OP_PARALLEL", "DCCI_BEFORE_KERNEL_START", "DEBUG_OP_EXEC_TRACE", "DEBUG_CROSS_CORE_SYNC_CHECK",
        "OPT_EXTEND_OPTION", "DEBUG_EXTEND_OPTION", "DCCI_AFTER_KERNEL_END", "AGGRESSIVE_OPT_STRATEGIES",
        "UBUF_LOCK_IGNORE_KERNEL", "EARLY_START", "DEBUG_PER_OP_MAX_CORE_NUM", "unknown-feature"}) {
    SCOPED_TRACE(name);
    feature.feature = name;
    feature.kernelNameCount = 0;
    EXPECT_FALSE(manager.Init(&options));
    feature.kernelNameCount = 1;
    EXPECT_TRUE(manager.Init(&options));
  }
}

TEST_F(FeatureManagerTest, DcciDisableUsesOnlyCount) {
  aclmdlRISpecOptions config{};
  aclmdlRISpecSKFeature feature{"DCCI_DISABLE_ON_KERNEL", 1, nullptr};
  config.enableSK = true;
  config.specSKFeatureCount = 1;
  config.specSKFeatures = &feature;
  ASSERT_TRUE(manager.Init(&config));
  EXPECT_EQ(manager.Get<Feature::SK_COMPILE_OPTIONS>("relu"),
            (Arguments{"--enable-super-kernel", "-D__ASCENDC_SUPER_KERNEL_ENABLE_GM_GET_SET_VALUE_DCCI__"}));
  const char *names[] = {nullptr};
  feature.kernelNames = names;
  for (const char *name : {"", "[a-z]", "*add"}) {
    names[0] = name;
    ASSERT_TRUE(manager.Init(&config));
    EXPECT_EQ(manager.Get<Feature::SK_COMPILE_OPTIONS>("relu"),
              (Arguments{"--enable-super-kernel", "-D__ASCENDC_SUPER_KERNEL_ENABLE_GM_GET_SET_VALUE_DCCI__"}));
  }
}

TEST_F(FeatureManagerTest, DcciRulesValidateAndOwnBoundaryNames) {
  aclmdlRISpecOptions config{};
  const char *disable[] = {"add.*"};
  std::string pattern = "before.*";
  const char *boundary[] = {pattern.c_str()};
  aclmdlRISpecSKFeature features[] = {
      {"DCCI_DISABLE_ON_KERNEL", 1, disable},
      {"DCCI_BEFORE_KERNEL_START", 1, boundary},
  };
  config.enableSK = true;
  config.specSKFeatureCount = std::size(features);
  config.specSKFeatures = features;
  ASSERT_TRUE(manager.Init(&config));
  pattern = ".*";
  EXPECT_EQ(manager.Get<Feature::SK_COMPILE_OPTIONS>("before_kernel"),
            (Arguments{"--enable-super-kernel", "-D__ASCENDC_SUPER_KERNEL_ENABLE_GM_GET_SET_VALUE_DCCI__",
                       "-U__ASCENDC_SUPER_KERNEL_ENABLE_GM_GET_SET_VALUE_DCCI__"}));
  EXPECT_EQ(manager.Get<Feature::SK_COMPILE_OPTIONS>("relu"),
            (Arguments{"--enable-super-kernel", "-D__ASCENDC_SUPER_KERNEL_ENABLE_GM_GET_SET_VALUE_DCCI__"}));
  for (const char *name : {"DCCI_BEFORE_KERNEL_START", "DCCI_AFTER_KERNEL_END"}) {
    features[1] = {name, 1, nullptr};
    EXPECT_FALSE(manager.Init(&config));
    features[1].kernelNames = boundary;
    for (const char *bad : {"", "[a-z]", "*add"}) {
      boundary[0] = bad;
      EXPECT_FALSE(manager.Init(&config));
    }
  }
}

TEST_F(FeatureManagerTest, EmptyRepeatedDcciListIsRejectedBeforeConversion) {
  const char *names[] = {".*"};
  aclmdlRISpecSKFeature features[] = {
      {"DCCI_DISABLE_ON_KERNEL", 1, names},
      {"DCCI_DISABLE_ON_KERNEL", 0, nullptr},
  };
  options.enableSK = true;
  options.specSKFeatureCount = std::size(features);
  options.specSKFeatures = features;
  EXPECT_FALSE(manager.Init(&options));
  std::swap(features[0], features[1]);
  EXPECT_FALSE(manager.Init(&options));
}

TEST_F(FeatureManagerTest, IgnoredKnownSkFeaturesDoNotReadKernelNames) {
  const char *badNames[] = {nullptr};
  aclmdlRISpecSKFeature features[] = {
      {"PRELOAD_CODE", 1, badNames},
      {"SPLIT_MODE", 1, badNames},
      {"STREAM_FUSION", 1, badNames},
      {"KERNEL_MAP", 1, badNames},
      {"AUTO_OP_PARALLEL", 1, badNames},
      {"DCCI_BEFORE_KERNEL_START", 1, badNames},
      {"DEBUG_OP_EXEC_TRACE", 1, badNames},
      {"DEBUG_CROSS_CORE_SYNC_CHECK", 1, badNames},
      {"OPT_EXTEND_OPTION", 1, badNames},
      {"DEBUG_EXTEND_OPTION", 1, badNames},
      {"DCCI_AFTER_KERNEL_END", 1, badNames},
      {"AGGRESSIVE_OPT_STRATEGIES", 1, badNames},
      {"UBUF_LOCK_IGNORE_KERNEL", 1, badNames},
  };
  options.enableSK = true;
  options.specSKFeatureCount = sizeof(features) / sizeof(features[0]);
  options.specSKFeatures = features;

  ASSERT_TRUE(manager.Init(&options));
  EXPECT_EQ(manager.Get<Feature::SK_COMPILE_OPTIONS>("add"), (Arguments{"--enable-super-kernel"}));
}

TEST_F(FeatureManagerTest, EarlyStartIsSuppressedForKernelsMatchedByDebugSyncAll) {
  const char *earlyNames[] = {"add.*", "relu"};
  const char *debugNames[] = {"add.*"};
  aclmdlRISpecSKFeature features[] = {
      {"EARLY_START", std::size(earlyNames), earlyNames},
      {"DEBUG_SYNC_ALL", 1, debugNames},
  };
  options.enableSK = true;
  options.specSKFeatureCount = std::size(features);
  options.specSKFeatures = features;

  ASSERT_TRUE(manager.Init(&options));
  EXPECT_EQ(manager.Get<Feature::SK_COMPILE_OPTIONS>("add_100000"), (Arguments{"--enable-super-kernel"}));
  EXPECT_EQ(manager.Get<Feature::SK_COMPILE_OPTIONS>("relu"),
            (Arguments{"--enable-super-kernel", "-D__ASCENDC_SUPERKERNEL_EARLY_START_V3",
                       "-D__ASCENDC_ENABLE_SET_NEXT_TASK_START", "-D__ASCENDC_ENABLE_WAIT_PRE_TASK_END"}));
}

TEST_F(FeatureManagerTest, EarlyStartAndDebugAreOrderIndependentAndRespectEnableSk) {
  const char *names[] = {".*", "relu"};
  const Arguments enabled{"--enable-super-kernel", "-D__ASCENDC_SUPERKERNEL_EARLY_START_V3",
                          "-D__ASCENDC_ENABLE_SET_NEXT_TASK_START", "-D__ASCENDC_ENABLE_WAIT_PRE_TASK_END"};
  for (bool early : {false, true}) {
    for (bool debug : {false, true}) {
      std::vector<aclmdlRISpecSKFeature> features;
      if (early) {
        features.push_back({"EARLY_START", std::size(names), names});
        features.push_back({"EARLY_START", std::size(names), names});
      }
      if (debug) {
        features.push_back({"DEBUG_SYNC_ALL", std::size(names), names});
      }
      options.enableSK = true;
      options.specSKFeatureCount = features.size();
      options.specSKFeatures = features.data();
      constexpr size_t ORDER_VARIANT_COUNT = 2;
      for (size_t order = 0; order < ORDER_VARIANT_COUNT; ++order) {
        ASSERT_TRUE(manager.Init(&options));
        EXPECT_EQ(manager.Get<Feature::SK_COMPILE_OPTIONS>("relu"),
                  early && !debug ? enabled : Arguments{"--enable-super-kernel"});
        std::reverse(features.begin(), features.end());
      }
      options.enableSK = false;
      ASSERT_TRUE(manager.Init(&options));
      EXPECT_TRUE(manager.Get<Feature::SK_COMPILE_OPTIONS>("relu").empty());
    }
  }
}

TEST_F(FeatureManagerTest, DebugSyncAllPreservesBasicArgumentsAndOtherSkFeatures) {
  const char *names[] = {"relu"};
  const char *basicArguments[] = {"-D__ASCENDC_SUPERKERNEL_EARLY_START_V3", "-D__ASCENDC_ENABLE_SET_NEXT_TASK_START",
                                  "-D__ASCENDC_ENABLE_WAIT_PRE_TASK_END", "-O2", "-O2"};
  aclmdlRISpecCompileOption basic[] = {{nullptr, std::size(basicArguments), basicArguments}};
  aclmdlRISpecSKFeature features[] = {
      {"EARLY_START", std::size(names), names},
      {"DEBUG_PER_OP_MAX_CORE_NUM", std::size(names), names},
      {"DEBUG_SYNC_ALL", std::size(names), names},
  };
  options.enableSK = true;
  options.specCompileOptions = basic;
  options.specCompileOptionCount = std::size(basic);
  options.specSKFeatures = features;
  options.specSKFeatureCount = std::size(features);

  const Arguments expectedBasic(std::begin(basicArguments), std::end(basicArguments));
  const Arguments expectedSk{"--enable-super-kernel", "-D__ASCENDC_SUPER_KERNEL_DEBUG__"};
  ASSERT_TRUE(manager.Init(&options));
  EXPECT_EQ(manager.Get<Feature::BASIC_COMPILE_OPTIONS>("relu"), expectedBasic);
  EXPECT_EQ(manager.Get<Feature::SK_COMPILE_OPTIONS>("relu"), expectedSk);

  std::reverse(std::begin(features), std::end(features));
  ASSERT_TRUE(manager.Init(&options));
  EXPECT_EQ(manager.Get<Feature::BASIC_COMPILE_OPTIONS>("relu"), expectedBasic);
  EXPECT_EQ(manager.Get<Feature::SK_COMPILE_OPTIONS>("relu"), expectedSk);
  EXPECT_EQ(manager.Get<Feature::SK_COMPILE_OPTIONS>("add"), Arguments{"--enable-super-kernel"});
}

TEST_F(FeatureManagerTest, DebugSyncAllPreservesDcciDefineAndUndefineOrder) {
  const char *all[] = {".*"};
  const char *add[] = {"add.*"};
  aclmdlRISpecSKFeature features[] = {
      {"EARLY_START", 1, all},
      {"DEBUG_SYNC_ALL", 1, add},
      {"DCCI_DISABLE_ON_KERNEL", 1, all},
      {"DCCI_BEFORE_KERNEL_START", 1, add},
      {"DCCI_AFTER_KERNEL_END", 1, add},
  };
  options.enableSK = true;
  options.specSKFeatureCount = std::size(features);
  options.specSKFeatures = features;
  const Arguments expectedAdd{"--enable-super-kernel", "-D__ASCENDC_SUPER_KERNEL_ENABLE_GM_GET_SET_VALUE_DCCI__",
                              "-U__ASCENDC_SUPER_KERNEL_ENABLE_GM_GET_SET_VALUE_DCCI__"};
  for (size_t i = 0; i < std::size(features); ++i) {
    std::swap(features[0], features[i]);
    ASSERT_TRUE(manager.Init(&options));
    EXPECT_EQ(manager.Get<Feature::SK_COMPILE_OPTIONS>("add_kernel"), expectedAdd);
    const auto relu = manager.Get<Feature::SK_COMPILE_OPTIONS>("relu");
    EXPECT_NE(std::find(relu.begin(), relu.end(), "-D__ASCENDC_SUPERKERNEL_EARLY_START_V3"), relu.end());
    EXPECT_NE(std::find(relu.begin(), relu.end(), "-D__ASCENDC_ENABLE_SET_NEXT_TASK_START"), relu.end());
    EXPECT_NE(std::find(relu.begin(), relu.end(), "-D__ASCENDC_ENABLE_WAIT_PRE_TASK_END"), relu.end());
    EXPECT_NE(std::find(relu.begin(), relu.end(), "-D__ASCENDC_SUPER_KERNEL_ENABLE_GM_GET_SET_VALUE_DCCI__"),
              relu.end());
    EXPECT_EQ(std::find(relu.begin(), relu.end(), "-U__ASCENDC_SUPER_KERNEL_ENABLE_GM_GET_SET_VALUE_DCCI__"),
              relu.end());
  }
}

TEST_F(FeatureManagerTest, EarlyStartAndDebugValidateAndOwnTheirPatterns) {
  char pattern[] = "relu";
  const char *names[] = {pattern};
  aclmdlRISpecSKFeature features[] = {{"EARLY_START", 1, names}, {"DEBUG_SYNC_ALL", 1, names}};
  options.enableSK = true;
  options.specSKFeatureCount = std::size(features);
  options.specSKFeatures = features;
  ASSERT_TRUE(manager.Init(&options));
  pattern[0] = 'x';
  EXPECT_EQ(manager.Get<Feature::SK_COMPILE_OPTIONS>("relu"), Arguments{"--enable-super-kernel"});
  for (const char *feature : {"EARLY_START", "DEBUG_SYNC_ALL"}) {
    features[0].feature = feature;
    for (const char *invalid : {static_cast<const char *>(nullptr), "", "[", "*"}) {
      names[0] = invalid;
      EXPECT_FALSE(manager.Init(&options));
      EXPECT_EQ(manager.Get<Feature::SK_COMPILE_OPTIONS>("relu"), Arguments{"--enable-super-kernel"});
    }
    features[0].kernelNames = nullptr;
    EXPECT_FALSE(manager.Init(&options));
    features[0].kernelNames = names;
  }
}

TEST_F(FeatureManagerTest, InvalidSkFeatureInputsFail) {
  aclmdlRISpecSKFeature feature{};
  options.enableSK = true;
  options.specSKFeatureCount = 1;
  options.specSKFeatures = &feature;

  EXPECT_FALSE(manager.Init(&options));
  feature.feature = "";
  EXPECT_FALSE(manager.Init(&options));
  feature.feature = "unknown-feature";
  feature.kernelNameCount = 1;
  EXPECT_TRUE(manager.Init(&options));
  EXPECT_EQ(manager.Get<Feature::SK_COMPILE_OPTIONS>("add"), (Arguments{"--enable-super-kernel"}));

  feature.feature = "DEBUG_PER_OP_MAX_CORE_NUM";
  feature.kernelNameCount = 1;
  feature.kernelNames = nullptr;
  EXPECT_FALSE(manager.Init(&options));

  const char *badNames[] = {nullptr};
  feature.kernelNames = badNames;
  EXPECT_FALSE(manager.Init(&options));
  badNames[0] = "";
  EXPECT_FALSE(manager.Init(&options));
  badNames[0] = "[";
  EXPECT_FALSE(manager.Init(&options));
}

TEST_F(FeatureManagerTest, RepeatedSkFeatureUsesNormalRuleProcessing) {
  const char *names[] = {".*"};
  aclmdlRISpecSKFeature features[] = {
      {"DEBUG_PER_OP_MAX_CORE_NUM", 1, names},
      {"DEBUG_PER_OP_MAX_CORE_NUM", 1, names},
  };
  options.enableSK = true;
  options.specSKFeatureCount = std::size(features);
  options.specSKFeatures = features;
  ASSERT_TRUE(manager.Init(&options));
  EXPECT_EQ(manager.Get<Feature::SK_COMPILE_OPTIONS>("add"),
            (Arguments{"--enable-super-kernel", "-D__ASCENDC_SUPER_KERNEL_DEBUG__"}));
}

TEST_F(FeatureManagerTest, CountPointerMismatchAndOverflowRejectedBeforeReading) {
  options.specCompileOptionCount = 1;
  EXPECT_FALSE(manager.Init(&options));
  options.specCompileOptionCount = 0;
  options.specSKFeatureCount = 1;
  EXPECT_FALSE(manager.Init(&options));
  options.specSKFeatureCount = 0;

  aclmdlRISpecCompileOption basic{".*", 0, nullptr};
  options.specCompileOptions = &basic;
  options.specCompileOptionCount = std::numeric_limits<uint64_t>::max();
  EXPECT_FALSE(manager.Init(&options));

  options.specCompileOptionCount = 1;
  const char *args[] = {"-O2"};
  basic.compileOptions = args;
  basic.compileOptionCount = std::numeric_limits<uint64_t>::max();
  EXPECT_FALSE(manager.Init(&options));
}

TEST_F(FeatureManagerTest, FailedReinitializationPreservesPreviousConfiguration) {
  const char *args[] = {"-O2"};
  aclmdlRISpecCompileOption basic{"add.*", 1, args};
  const char *names[] = {"add.*"};
  aclmdlRISpecSKFeature feature{"DEBUG_PER_OP_MAX_CORE_NUM", 1, names};
  options.jobs = 4;
  options.enableSK = true;
  options.specCompileOptionCount = 1;
  options.specCompileOptions = &basic;
  options.specSKFeatureCount = 1;
  options.specSKFeatures = &feature;
  ASSERT_TRUE(manager.Init(&options));

  options.jobs = 16;
  feature.kernelNames = nullptr;
  EXPECT_FALSE(manager.Init(&options));
  EXPECT_EQ(manager.Get<Feature::COMPILE_JOBS>(), 4U);
  EXPECT_TRUE(manager.Get<Feature::ENABLE_SK>());
  EXPECT_EQ(manager.Get<Feature::BASIC_COMPILE_OPTIONS>("add"), (Arguments{"-O2"}));
  EXPECT_EQ(manager.Get<Feature::SK_COMPILE_OPTIONS>("add"),
            (Arguments{"--enable-super-kernel", "-D__ASCENDC_SUPER_KERNEL_DEBUG__"}));

  ASSERT_TRUE(manager.Init(nullptr));
  EXPECT_EQ(manager.Get<Feature::COMPILE_JOBS>(), defaultJobs);
  EXPECT_FALSE(manager.Get<Feature::ENABLE_SK>());
  EXPECT_TRUE(manager.Get<Feature::BASIC_COMPILE_OPTIONS>("add").empty());
  EXPECT_TRUE(manager.Get<Feature::SK_COMPILE_OPTIONS>("add").empty());
}

TEST_F(FeatureManagerTest, ConcurrentGetReadsStableConfiguration) {
  const char *args[] = {"-O2"};
  aclmdlRISpecCompileOption basic{"add_.*", 1, args};
  options.specCompileOptions = &basic;
  options.specCompileOptionCount = 1;
  ASSERT_TRUE(manager.Init(&options));

  std::vector<std::future<bool>> futures;
  for (int i = 0; i < 8; ++i) {
    futures.emplace_back(std::async(std::launch::async, [&]() {
      for (int j = 0; j < 100; ++j) {
        if (manager.Get<Feature::BASIC_COMPILE_OPTIONS>("add_123") != Arguments{"-O2"}) {
          return false;
        }
      }
      return true;
    }));
  }
  for (auto &future : futures) {
    EXPECT_TRUE(future.get());
  }
}

}  // namespace
}  // namespace model_spec
