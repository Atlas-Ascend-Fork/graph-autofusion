/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <map>
#include <set>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "base/model_info.h"
#include "cache/group_level_cache_gen.h"
#include "common/code_printer.h"
#include "extra_info_gen/extra_info_config.h"
#include "extra_info_gen/extra_info_generator.h"
#include "final_tiling_log_gen.h"
#include "tiling_data_gen/tiling_data_generator.h"

namespace att {
namespace {

TEST(Issue347GeneratorCoverage, GroupLevelCacheEmitsDefinitions) {
  ge::CodePrinter printer;
  cache::GroupLevelCacheGen cache_gen;
  EXPECT_EQ(cache_gen.GenFixedSizeHashMapDef(printer), af::SUCCESS);
  EXPECT_EQ(cache_gen.GenGroupCacheTypes(printer, 4U), af::SUCCESS);
  EXPECT_EQ(cache_gen.GenGroupCacheFunctions(printer, "Issue347TilingData"), af::SUCCESS);
  const std::string generated = printer.GetOutputStr();
  EXPECT_NE(generated.find("using GroupLevelCache = FixedSizeHashMap<kInputShapeSize, 4, TilingDataCopy>;"),
            std::string::npos);
  EXPECT_NE(generated.find("FindGroupCache"), std::string::npos);
  EXPECT_NE(generated.find("SaveGroupCache"), std::string::npos);
  EXPECT_NE(generated.find("Issue347TilingData"), std::string::npos);
}

TEST(Issue347GeneratorCoverage, FinalTilingLogHelpersCoverNullAndNormal) {
  const std::string null_log = final_tiling::GenFinalTilingLogHelpers(true);
  const std::string normal_log = final_tiling::GenFinalTilingLogHelpers(false);
  EXPECT_FALSE(null_log.empty());
  EXPECT_FALSE(normal_log.empty());
  EXPECT_NE(null_log, normal_log);
}

TEST(Issue347GeneratorCoverage, ExtraInfoSkipsTaggedCaseAndReadsKnownKey) {
  ExtraInfoConfig config;
  ModelInfo skipped;
  skipped.tiling_case_id = 7U;
  skipped.sub_case_tag = "issue347_skip";
  ModelInfo active;
  active.tiling_case_id = 8U;
  std::vector<ModelInfo> models{skipped, active};
  TilingDataGenerator tiling_data_generator(models, config);
  ExtraInfoGenerator generator(config, models, tiling_data_generator);

  std::map<std::string, std::string> definitions;
  EXPECT_EQ(generator.GetExtraTilingDataDef(definitions), af::SUCCESS);

  std::set<std::string> vars;
  EXPECT_EQ(generator.GetExtraTilingVars(active.tiling_case_id, vars), af::SUCCESS);
  EXPECT_NE(generator.GetExtraTilingVars(99U, vars), af::SUCCESS);
}

}  // namespace
}  // namespace att
