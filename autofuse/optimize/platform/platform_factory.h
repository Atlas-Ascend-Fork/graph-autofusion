/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPTIMIZE_PLATFORM_PLATFORM_FACTORY_H
#define OPTIMIZE_PLATFORM_PLATFORM_FACTORY_H

#include <string>
#include <memory>
#include <functional>
#include <unordered_map>
#include "base_platform.h"

namespace optimize {
using PlatformCreator = std::function<std::unique_ptr<BasePlatform>()>;

class PlatformFactory {
 public:
  static PlatformFactory &GetInstance();

  PlatformFactory(const PlatformFactory &) = delete;
  PlatformFactory &operator=(const PlatformFactory &) = delete;

  void RegisterPlatform(const std::string &platform_name, PlatformCreator creator);

  BasePlatform *GetPlatform();

 private:
  PlatformFactory() = default;
  std::unordered_map<std::string, PlatformCreator> platform_name_to_creators_;
  std::unordered_map<std::string, std::unique_ptr<BasePlatform>> platform_name_to_instances_;
};

template <typename T>
class PlatformRegistrar {
 public:
  template <typename... Args>
  explicit PlatformRegistrar(const std::string &platform_name, Args... args) {
    PlatformFactory::GetInstance().RegisterPlatform(platform_name, [args...] { return std::make_unique<T>(args...); });
  }
};
}  // namespace optimize

#endif
