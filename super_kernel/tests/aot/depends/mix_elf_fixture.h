/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once

#include <algorithm>
#include <cstdint>
#include <elf.h>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "runtime/kernel.h"

namespace sk::test {
using MetaSection = std::pair<std::string, std::vector<uint8_t>>;

inline std::vector<uint8_t> BuildCompatTlv(const std::vector<uint8_t> &value) {
  const uint16_t type = RT_FUNCTION_TYPE_COMPAT_MODE;
  const auto length = static_cast<uint16_t>(value.size());
  std::vector<uint8_t> result(sizeof(type) + sizeof(length) + value.size());
  auto out = std::copy_n(reinterpret_cast<const uint8_t *>(&type), sizeof(type), result.begin());
  out = std::copy_n(reinterpret_cast<const uint8_t *>(&length), sizeof(length), out);
  std::copy(value.begin(), value.end(), out);
  return result;
}

// Only the section table, section names and per-function TLVs are needed by the host parser.
inline std::vector<uint8_t> BuildElfWithMetaSections(const std::vector<MetaSection> &meta) {
  constexpr size_t EXTRA_SECTIONS = 2U;  // SHT_NULL and .shstrtab
  const size_t count = meta.size() + EXTRA_SECTIONS;
  if (count > std::numeric_limits<uint16_t>::max()) {
    throw std::length_error("too many test ELF sections");
  }
  std::vector<Elf64_Shdr> sections(count);
  std::string names(1, '\0');
  std::vector<uint8_t> buffer(sizeof(Elf64_Ehdr) + count * sizeof(Elf64_Shdr));
  for (size_t i = 0; i < meta.size(); ++i) {
    auto &section = sections[i + 1U];
    section.sh_name = static_cast<Elf64_Word>(names.size());
    names += meta[i].first;
    names.push_back('\0');
    section.sh_type = SHT_NOTE;
    section.sh_offset = buffer.size();
    const auto &data = meta[i].second;
    section.sh_size = data.size();
    buffer.insert(buffer.end(), data.begin(), data.end());
  }
  auto &table = sections.back();
  table.sh_name = static_cast<Elf64_Word>(names.size());
  names += ".shstrtab";
  names.push_back('\0');
  table.sh_type = SHT_STRTAB;
  table.sh_offset = buffer.size();
  table.sh_size = names.size();
  buffer.insert(buffer.end(), names.begin(), names.end());

  Elf64_Ehdr header{};
  std::copy_n(ELFMAG, SELFMAG, header.e_ident);
  header.e_ident[EI_CLASS] = ELFCLASS64;
  header.e_ident[EI_DATA] = ELFDATA2LSB;
  header.e_shoff = sizeof(header);
  header.e_shentsize = sizeof(Elf64_Shdr);
  header.e_shnum = static_cast<Elf64_Half>(count);
  header.e_shstrndx = static_cast<Elf64_Half>(count - 1U);
  auto out = std::copy_n(reinterpret_cast<const uint8_t *>(&header), sizeof(header), buffer.begin());
  std::copy_n(reinterpret_cast<const uint8_t *>(sections.data()), count * sizeof(Elf64_Shdr), out);
  return buffer;
}
}  // namespace sk::test
