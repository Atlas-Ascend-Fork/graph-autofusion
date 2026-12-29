/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!

* \file sk_common.cpp
* \brief Utility functions for ELF symbol extraction and caching
*/

#include "sk_common.h"

#include <acl/acl.h>
#include <unordered_map>
#include <string>
#include <cstring>
#include <elf.h>
#include <mutex>
#include "runtime/rt_external_kernel.h"
#include "securec.h"
#include "sk_log.h"

namespace {

constexpr const char *ASCEND950_SOC_NAME = "Ascend950";
constexpr const char *ASCEND960DT_SOC_NAME = "Ascend960DT";
constexpr const char *ASCEND960PR_SOC_NAME = "Ascend960PR";

std::once_flag g_skRuntimeConfigInitFlag;
SkRuntimeConfig g_skRuntimeConfig;

SkRuntimeConfig BuildSkRuntimeConfig() {
  SkRuntimeConfig config;
  const char *socName = aclrtGetSocName();
  if (socName == nullptr) {
    SK_DLOGI("SK runtime config: soc name is null, fallback to arch=%s, eventCoreNum=%u, tickUsMultiplier=%u",
             to_string(config.kernelArch), config.eventCoreNum, config.tickUsMultiplier);
    return config;
  }

  if (strstr(socName, ASCEND950_SOC_NAME) != nullptr) {
    config.kernelArch = SkKernelArch::DAV_3510;
    config.eventCoreNum = SK_EVENT_DAV_3510_CORE_NUM;
    config.tickUsMultiplier = SK_DAV_3510_TICK_US_MULTIPLIER;
  } else if (strstr(socName, ASCEND960DT_SOC_NAME) != nullptr) {
    config.kernelArch = SkKernelArch::DAV_9201;
    config.eventCoreNum = SK_EVENT_DAV_9201_CORE_NUM;
    config.tickUsMultiplier = SK_DAV_9201_TICK_US_MULTIPLIER;
  } else if (strstr(socName, ASCEND960PR_SOC_NAME) != nullptr) {
    config.kernelArch = SkKernelArch::DAV_9202;
    config.eventCoreNum = SK_EVENT_DAV_9202_CORE_NUM;
    config.tickUsMultiplier = SK_DAV_9202_TICK_US_MULTIPLIER;
  }

  SK_DLOGI("SK runtime config initialized: socName=%s, arch=%s, eventCoreNum=%u, tickUsMultiplier=%u", socName,
           to_string(config.kernelArch), config.eventCoreNum, config.tickUsMultiplier);
  return config;
}

}  // namespace

void InitSkRuntimeConfig() {
  std::call_once(g_skRuntimeConfigInitFlag, []() { g_skRuntimeConfig = BuildSkRuntimeConfig(); });
}

const SkRuntimeConfig &GetSkRuntimeConfig() {
  return g_skRuntimeConfig;
}

SkKernelArch GetCurrentSkKernelArch() {
  return GetSkRuntimeConfig().kernelArch;
}

const char *GetSkKernelArchSymbolSuffix(SkKernelArch arch) {
  switch (arch) {
    case SkKernelArch::DAV_2201:
      return "dav_2201";
    case SkKernelArch::DAV_3510:
      return "dav_3510";
    case SkKernelArch::DAV_9201:
      return "dav_9201";
    case SkKernelArch::DAV_9202:
      return "dav_9202";
    default:
      return "unknown";
  }
}

namespace {

enum class SymBindType : uint8_t {
  LOCAL = 0,
  GLOBAL = 1,
  WEAK = 2,
};

const char *SymBindTypeToStr(SymBindType bindType) {
  switch (bindType) {
    case SymBindType::LOCAL:
      return "LOCAL";
    case SymBindType::GLOBAL:
      return "GLOBAL";
    case SymBindType::WEAK:
      return "WEAK";
    default:
      return "UNKNOWN";
  }
}

struct FuncSymbolInfo {
  std::string name;
  uint64_t size;
  SymBindType bindType;
};
using SkFuncSymbolTable = std::unordered_map<uint64_t, FuncSymbolInfo>;
using SkBinSymbolTable = std::unordered_map<aclrtBinHandle, SkFuncSymbolTable>;

struct ElfSymbolTables {
  const Elf64_Sym *symTbl;
  size_t symSize;
  const char *strTbl;
  size_t strTblSize;
};

static bool ValidateElfSectionRange(size_t binSize, uint64_t offset, uint64_t size) {
  return offset <= binSize && size <= binSize - offset;
}

struct CompatMetaSections {
  bool hasAic = false;
  bool hasAiv = false;
  bool invalidAic = false;
  bool invalidAiv = false;
  size_t aicOffset = 0;
  size_t aicSize = 0;
  size_t aivOffset = 0;
  size_t aivSize = 0;
};

struct MetaTlvHeader {
  uint16_t type;
  uint16_t length;
};

static SkCompatModeResult ParseCompatSection(const char *data, size_t size) {
  constexpr uint32_t COMPAT_MODE_ENABLED = 1U;
  bool foundCompatMode = false;
  uint32_t compatMode = 0U;
  size_t pos = 0;
  while (pos < size) {
    MetaTlvHeader header{};
    if (size - pos < sizeof(header) || memcpy_s(&header, sizeof(header), data + pos, sizeof(header)) != 0) {
      return SkCompatModeResult::UNKNOWN;
    }
    pos += sizeof(header);
    if (header.length > size - pos) {
      return SkCompatModeResult::UNKNOWN;
    }
    if (header.type == RT_FUNCTION_TYPE_COMPAT_MODE) {
      if (header.length < sizeof(uint32_t)) {
        return SkCompatModeResult::UNKNOWN;
      }
      uint32_t value = 0;
      if (memcpy_s(&value, sizeof(value), data + pos, sizeof(value)) != 0) {
        return SkCompatModeResult::UNKNOWN;
      }
      if (value > COMPAT_MODE_ENABLED || (foundCompatMode && value != compatMode)) {
        return SkCompatModeResult::UNKNOWN;
      }
      foundCompatMode = true;
      compatMode = value;
    }
    pos += header.length;
  }
  return compatMode == COMPAT_MODE_ENABLED ? SkCompatModeResult::COMPATIBLE : SkCompatModeResult::NATIVE;
}

constexpr char COMPAT_META_SECTION_PREFIX[] = ".ascend.meta.";
constexpr char COMPAT_META_AIC_SUFFIX[] = "_mix_aic";
constexpr char COMPAT_META_AIV_SUFFIX[] = "_mix_aiv";

struct ElfSectionView {
  const Elf64_Shdr *sections = nullptr;
  const char *names = nullptr;
  size_t namesSize = 0;
  uint16_t sectionNum = 0;
};

static bool BuildElfSectionView(const char *binAddr, size_t binSize, ElfSectionView &view) {
  if (binAddr == nullptr || binSize < sizeof(Elf64_Ehdr)) {
    return false;
  }
  const auto *ehdr = reinterpret_cast<const Elf64_Ehdr *>(binAddr);
  if (std::memcmp(ehdr->e_ident, ELFMAG, SELFMAG) != 0 || ehdr->e_ident[EI_CLASS] != ELFCLASS64 ||
      ehdr->e_ident[EI_DATA] != ELFDATA2LSB || ehdr->e_shentsize != sizeof(Elf64_Shdr) || ehdr->e_shnum == 0 ||
      ehdr->e_shoff > binSize ||
      static_cast<uint64_t>(ehdr->e_shnum) > (binSize - ehdr->e_shoff) / sizeof(Elf64_Shdr) ||
      ehdr->e_shstrndx >= ehdr->e_shnum) {
    return false;
  }
  const auto *sections = reinterpret_cast<const Elf64_Shdr *>(binAddr + ehdr->e_shoff);
  const auto &namesHdr = sections[ehdr->e_shstrndx];
  if (!ValidateElfSectionRange(binSize, namesHdr.sh_offset, namesHdr.sh_size)) {
    return false;
  }
  view.sections = sections;
  view.names = binAddr + namesHdr.sh_offset;
  view.namesSize = namesHdr.sh_size;
  view.sectionNum = ehdr->e_shnum;
  return true;
}

static bool CollectCompatMetaSections(const ElfSectionView &view, size_t binSize,
                                      std::unordered_map<std::string, CompatMetaSections> &sectionsByFunction) {
  for (uint16_t i = 0; i < view.sectionNum; ++i) {
    const auto &section = view.sections[i];
    if (section.sh_name >= view.namesSize) {
      return false;
    }
    const size_t nameAvail = view.namesSize - section.sh_name;
    const size_t nameLength = strnlen(view.names + section.sh_name, nameAvail);
    if (nameLength == nameAvail) {
      return false;
    }
    const std::string sectionName(view.names + section.sh_name, nameLength);
    if (sectionName.compare(0, sizeof(COMPAT_META_SECTION_PREFIX) - 1U, COMPAT_META_SECTION_PREFIX) != 0) {
      continue;
    }
    const size_t prefixSize = sizeof(COMPAT_META_SECTION_PREFIX) - 1U;
    const size_t aicSuffixSize = sizeof(COMPAT_META_AIC_SUFFIX) - 1U;
    const size_t aivSuffixSize = sizeof(COMPAT_META_AIV_SUFFIX) - 1U;
    const bool isAic =
        sectionName.size() >= prefixSize + aicSuffixSize &&
        sectionName.compare(sectionName.size() - aicSuffixSize, aicSuffixSize, COMPAT_META_AIC_SUFFIX) == 0;
    const bool isAiv =
        sectionName.size() >= prefixSize + aivSuffixSize &&
        sectionName.compare(sectionName.size() - aivSuffixSize, aivSuffixSize, COMPAT_META_AIV_SUFFIX) == 0;
    if (!isAic && !isAiv) {
      continue;
    }
    const size_t suffixSize = isAic ? aicSuffixSize : aivSuffixSize;
    const std::string funcName = sectionName.substr(prefixSize, sectionName.size() - prefixSize - suffixSize);
    auto &metaSections = sectionsByFunction[funcName];
    bool &hasSection = isAic ? metaSections.hasAic : metaSections.hasAiv;
    bool &invalidSection = isAic ? metaSections.invalidAic : metaSections.invalidAiv;
    size_t &sectionOffset = isAic ? metaSections.aicOffset : metaSections.aivOffset;
    size_t &sectionSize = isAic ? metaSections.aicSize : metaSections.aivSize;
    if (hasSection) {
      invalidSection = true;
      continue;
    }
    hasSection = true;
    sectionOffset = section.sh_offset;
    sectionSize = section.sh_size;
    if (section.sh_type == SHT_NOBITS || !ValidateElfSectionRange(binSize, section.sh_offset, section.sh_size)) {
      invalidSection = true;
    }
  }
  return true;
}

static SkCompatModeResult ResolveCompatMode(const char *binAddr, const CompatMetaSections &metaSections) {
  // Parse the compatibility mode field from an A6 MIX_AIC_1_1 kernel Binary.
  if (!metaSections.hasAic || !metaSections.hasAiv || metaSections.invalidAic || metaSections.invalidAiv) {
    return SkCompatModeResult::UNKNOWN;
  }
  const auto aicMode = ParseCompatSection(binAddr + metaSections.aicOffset, metaSections.aicSize);
  const auto aivMode = ParseCompatSection(binAddr + metaSections.aivOffset, metaSections.aivSize);
  if (aicMode == SkCompatModeResult::UNKNOWN || aivMode == SkCompatModeResult::UNKNOWN) {
    return SkCompatModeResult::UNKNOWN;
  }
  return aicMode == SkCompatModeResult::COMPATIBLE || aivMode == SkCompatModeResult::COMPATIBLE
             ? SkCompatModeResult::COMPATIBLE
             : SkCompatModeResult::NATIVE;
}

static bool BuildCompatModeIndex(const char *binAddr, size_t binSize,
                                 std::unordered_map<std::string, SkCompatModeResult> &functionModes) {
  ElfSectionView view;
  if (!BuildElfSectionView(binAddr, binSize, view)) {
    return false;
  }
  std::unordered_map<std::string, CompatMetaSections> sectionsByFunction;
  if (!CollectCompatMetaSections(view, binSize, sectionsByFunction)) {
    return false;
  }
  for (const auto &entry : sectionsByFunction) {
    functionModes[entry.first] = ResolveCompatMode(binAddr, entry.second);
  }
  return true;
}

static bool FindElfSymbolTables(const char *binAddr, size_t binSize, ElfSymbolTables &tables) {
  constexpr size_t ELF64_EHDR_SIZE = sizeof(Elf64_Ehdr);
  constexpr size_t ELF64_SHDR_SIZE = sizeof(Elf64_Shdr);

  if (binSize < ELF64_EHDR_SIZE) {
    SK_LOGE("Invalid ELF: binSize=%zu < minimum header size %zu", binSize, ELF64_EHDR_SIZE);
    return false;
  }

  const Elf64_Ehdr *ehdr = reinterpret_cast<const Elf64_Ehdr *>(binAddr);

  if (ehdr->e_shoff > binSize || ehdr->e_shoff + static_cast<uint64_t>(ehdr->e_shnum) * ELF64_SHDR_SIZE > binSize) {
    SK_LOGE("Invalid ELF: shoff=0x%lx, shnum=%u exceed binSize=%zu", static_cast<uint64_t>(ehdr->e_shoff),
            ehdr->e_shnum, binSize);
    return false;
  }

  if (ehdr->e_shstrndx >= ehdr->e_shnum) {
    SK_LOGE("Invalid ELF: e_shstrndx=%u >= e_shnum=%u", ehdr->e_shstrndx, ehdr->e_shnum);
    return false;
  }

  const Elf64_Shdr *shHdr = reinterpret_cast<const Elf64_Shdr *>(binAddr + ehdr->e_shoff);

  const Elf64_Shdr &shstrtabHdr = shHdr[ehdr->e_shstrndx];
  if (!ValidateElfSectionRange(binSize, shstrtabHdr.sh_offset, shstrtabHdr.sh_size)) {
    SK_LOGE("Invalid ELF: shstrtab offset=0x%lx size=0x%lx exceed binSize=%zu",
            static_cast<uint64_t>(shstrtabHdr.sh_offset), static_cast<uint64_t>(shstrtabHdr.sh_size), binSize);
    return false;
  }

  const char *shStrTbl = binAddr + shstrtabHdr.sh_offset;
  size_t shStrTblSize = shstrtabHdr.sh_size;

  tables.symTbl = nullptr;
  tables.symSize = 0;
  tables.strTbl = nullptr;
  tables.strTblSize = 0;

  for (uint16_t i = 0; i < ehdr->e_shnum; ++i) {
    if (shHdr[i].sh_type == SHT_NULL || shHdr[i].sh_type == SHT_NOBITS) {
      continue;
    }

    if (shHdr[i].sh_name >= shStrTblSize) {
      continue;
    }

    const char *secName = shStrTbl + shHdr[i].sh_name;
    size_t secNameMaxLen = shStrTblSize - shHdr[i].sh_name;

    if (!ValidateElfSectionRange(binSize, shHdr[i].sh_offset, shHdr[i].sh_size)) {
      continue;
    }

    if (strncmp(".symtab", secName, secNameMaxLen) == 0) {
      tables.symTbl = reinterpret_cast<const Elf64_Sym *>(binAddr + shHdr[i].sh_offset);
      tables.symSize = shHdr[i].sh_size;
    } else if (strncmp(".strtab", secName, secNameMaxLen) == 0) {
      tables.strTbl = binAddr + shHdr[i].sh_offset;
      tables.strTblSize = shHdr[i].sh_size;
    }
  }
  return (tables.symTbl != nullptr && tables.strTbl != nullptr);
}

static void ExtractFunctionSymbols(const ElfSymbolTables &tables, SkFuncSymbolTable &funcSymTable) {
  constexpr size_t ELF64_SYM_SIZE = sizeof(Elf64_Sym);
  size_t symCount = tables.symSize / ELF64_SYM_SIZE;

  for (size_t i = 0; i < symCount; ++i) {
    const Elf64_Sym &sym = tables.symTbl[i];

    if ((sym.st_info & 0xf) != STT_FUNC || sym.st_size == 0) {
      continue;
    }

    if (sym.st_name >= tables.strTblSize) {
      continue;
    }

    const char *name = tables.strTbl + sym.st_name;
    if (name == nullptr || name[0] == '\0') {
      continue;
    }

    SymBindType bindType = (sym.st_info >> 4) == STB_WEAK     ? SymBindType::WEAK
                           : (sym.st_info >> 4) == STB_GLOBAL ? SymBindType::GLOBAL
                                                              : SymBindType::LOCAL;
    funcSymTable[sym.st_value] = {name, sym.st_size, bindType};
  }
}

SkFuncSymbolTable BuildFuncSymbolTable(const char *binAddr, size_t binSize) {
  SkFuncSymbolTable funcSymTable;
  if (binAddr == nullptr || binSize == 0) {
    SK_LOGE("Invalid bin parameters: binAddr=%p, binSize=%zu", binAddr, binSize);
    return funcSymTable;
  }
  ElfSymbolTables tables;
  if (!FindElfSymbolTables(binAddr, binSize, tables)) {
    SK_LOGE("Failed to find valid symtab or strtab sections");
    return funcSymTable;
  }
  ExtractFunctionSymbols(tables, funcSymTable);
  SK_LOGI("total %zu function symbols found", funcSymTable.size());
  return funcSymTable;
}

}  // namespace

SkCompatModeResult GetKernelCompatMode(const char *binAddr, size_t binSize, const std::string &funcName) {
  std::unordered_map<std::string, SkCompatModeResult> functionModes;
  if (!BuildCompatModeIndex(binAddr, binSize, functionModes)) {
    return SkCompatModeResult::UNKNOWN;
  }
  const auto it = functionModes.find(funcName);
  return it == functionModes.end() ? SkCompatModeResult::UNKNOWN : it->second;
}

SkCompatModeResult SkKernelCompatModeCache::Get(aclrtBinHandle binHdl, const char *binAddr, size_t binSize,
                                                const std::string &funcName) {
  auto it = entries_.find(binHdl);
  if (it == entries_.end() || it->second.binSize != binSize) {
    BinaryEntry entry;
    entry.binSize = binSize;
    entry.valid = BuildCompatModeIndex(binAddr, binSize, entry.functionModes);
    it = entries_.insert_or_assign(binHdl, std::move(entry)).first;
  }
  if (!it->second.valid) {
    return SkCompatModeResult::UNKNOWN;
  }
  const auto modeIt = it->second.functionModes.find(funcName);
  return modeIt == it->second.functionModes.end() ? SkCompatModeResult::UNKNOWN : modeIt->second;
}

void SkKernelCompatModeCache::Clear() {
  entries_.clear();
}

bool GetFuncSymbolInfo(aclrtBinHandle binHdl, const char *binAddr, size_t binSize, uint64_t funcAddr,
                       std::string &symbolName, uint64_t &funcSize, std::string &symbolBind)

{
  if (binAddr == nullptr || binSize == 0) {
    SK_LOGE("Invalid bin parameters: binAddr=%p, binSize=%zu", binAddr, binSize);
    return false;
  }
  static SkBinSymbolTable symbolTable;
  static std::mutex symbolTableMutex;
  std::lock_guard<std::mutex> lock(symbolTableMutex);
  auto cacheIt = symbolTable.find(binHdl);
  if (cacheIt == symbolTable.end()) {
    SK_LOGI("Building symbol table for binHdl=%p", binHdl);
    cacheIt = symbolTable.emplace(binHdl, BuildFuncSymbolTable(binAddr, binSize)).first;
  }

  const auto &funcSymTable = cacheIt->second;
  auto it = funcSymTable.find(funcAddr);
  if (it != funcSymTable.end()) {
    symbolName = it->second.name;
    funcSize = it->second.size;
    symbolBind = SymBindTypeToStr(it->second.bindType);
    SK_LOGI("Found symbol: name=%s, addr=0x%lx, size=0x%lx, bind=%s", symbolName.c_str(), funcAddr, funcSize,
            symbolBind.c_str());
    return true;
  }
  SK_LOGW("Function symbol not found for addr=0x%lx", funcAddr);
  return false;
}

std::string GetSocName() {
  SK_LOGI("Init socName");
  const char *socNameTmp = aclrtGetSocName();
  if (socNameTmp == nullptr) {
    SK_LOGE("Failed to get soc name");
    return "";
  }
  std::string socName(socNameTmp);
  SK_LOGI("Soc name: %s", socName.c_str());
  return socName;
}

// ==================== Device Core Number Utilities ====================

aclError GetDeviceCoreNums(int64_t &cubeNum, int64_t &vecNum) {
  cubeNum = 0;
  int32_t deviceId = 0;
  aclError ret = aclrtGetDevice(&deviceId);
  if (ret != ACL_SUCCESS) {
    uint32_t deviceCount = 0;
    ret = aclrtGetDeviceCount(&deviceCount);
    if (ret != ACL_SUCCESS) {
      SK_LOGE("[DeviceCores] Failed to get device count, ret=%d", ret);
      return ACL_ERROR_INVALID_PARAM;
    }
    if (deviceCount == 0) {
      SK_LOGE("[DeviceCores] No available devices");
      return ACL_ERROR_INVALID_PARAM;
    }
    deviceId = 0;
  }
  ret = aclrtGetDeviceInfo(deviceId, ACL_DEV_ATTR_CUBE_CORE_NUM, &cubeNum);
  if (ret != ACL_SUCCESS) {
    SK_LOGE("[DeviceCores] Failed to get cube core num, ret=%d", ret);
    return ACL_ERROR_INVALID_PARAM;
  }
  if (cubeNum <= 0) {
    SK_LOGE("[DeviceCores] Invalid cube core num: %ld, expected > 0", cubeNum);
    return ACL_ERROR_INVALID_PARAM;
  }
  vecNum = 0;
  ret = aclrtGetDeviceInfo(deviceId, ACL_DEV_ATTR_VECTOR_CORE_NUM, &vecNum);
  if (ret != ACL_SUCCESS) {
    SK_LOGE("[DeviceCores] Failed to get vec core num, ret=%d", ret);
    return ACL_ERROR_INVALID_PARAM;
  }
  if (vecNum <= 0) {
    SK_LOGE("[DeviceCores] Invalid vec core num: %ld, expected > 0", vecNum);
    return ACL_ERROR_INVALID_PARAM;
  }
  SK_LOGI("[DeviceCores] Get core nums: cube=%ld, vec=%ld", cubeNum, vecNum);
  return ACL_SUCCESS;
}
