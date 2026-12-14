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
 * \file test_spec_optimizer_utils.cpp
 * \brief Host tests for optimizer output directories and ELF resource IDs.
 */

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <elf.h>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <type_traits>
#include <utility>
#include <vector>

#include <boost/filesystem.hpp>
#include <gtest/gtest.h>

#include "acl_spec_optimizer.h"

namespace model_spec {
namespace {
constexpr uint32_t TEST_MODEL_ID = 17;
constexpr uint16_t WIRE_RESOURCE_ID_SIZE = 64;
constexpr mode_t PERMISSION_BITS_MASK = 0777;
constexpr mode_t OWNER_ONLY_PERMISSIONS = 0700;
}  // namespace

TEST(SpecOutputDirectoryTest, SameModelGetsUniqueDirectoriesAndRestrictedPermissions) {
  SpecOutputDirectory first;
  SpecOutputDirectory second;
  ASSERT_EQ(first.Create(TEST_MODEL_ID), ACL_SUCCESS);
  ASSERT_EQ(second.Create(TEST_MODEL_ID), ACL_SUCCESS);
  EXPECT_NE(first.Path(), second.Path());
  struct stat info {};
  ASSERT_EQ(stat(first.Path().c_str(), &info), 0);
  EXPECT_EQ(info.st_mode & PERMISSION_BITS_MASK, OWNER_ONLY_PERMISSIONS);
  EXPECT_NE(first.Path().find("_" + std::to_string(TEST_MODEL_ID) + "_"), std::string::npos);
  EXPECT_EQ(first.Create(TEST_MODEL_ID), ACL_ERROR_INVALID_PARAM);
}

TEST(SpecOutputDirectoryTest, CleanupRemovesOnlyOwnedDirectoryAndDoesNotFollowSymlinks) {
  SpecOutputDirectory neighbor;
  ASSERT_EQ(neighbor.Create(TEST_MODEL_ID), ACL_SUCCESS);
  const auto protectedFile = boost::filesystem::path(neighbor.Path()) / "keep.elf";
  std::ofstream(protectedFile.string()) << "keep";
  std::string removedPath;
  {
    SpecOutputDirectory current;
    ASSERT_EQ(current.Create(TEST_MODEL_ID), ACL_SUCCESS);
    removedPath = current.Path();
    std::ofstream((boost::filesystem::path(removedPath) / "task.elf").string()) << "temporary";
    boost::filesystem::create_directory_symlink(neighbor.Path(), boost::filesystem::path(removedPath) / "link");
  }
  EXPECT_FALSE(boost::filesystem::exists(removedPath));
  EXPECT_TRUE(boost::filesystem::exists(protectedFile));
}

TEST(SpecOutputDirectoryTest, UncreatedDirectoryHasNothingToClean) {
  SpecOutputDirectory directory;
  EXPECT_TRUE(directory.Path().empty());
}

TEST(SpecOutputDirectoryTest, InvalidTemporaryRootFailsWithoutDeletingExistingFiles) {
  SpecOutputDirectory parent;
  ASSERT_EQ(parent.Create(TEST_MODEL_ID), ACL_SUCCESS);
  const std::string existingFile = parent.Path() + "/not-a-directory";
  std::ofstream(existingFile) << "keep";
  const char *previous = std::getenv("TMPDIR");
  const bool hadPrevious = previous != nullptr;
  const std::string saved = hadPrevious ? previous : "";
  ASSERT_EQ(setenv("TMPDIR", existingFile.c_str(), 1), 0);
  SpecOutputDirectory directory;
  const aclError result = directory.Create(TEST_MODEL_ID);
  if (hadPrevious) {
    EXPECT_EQ(setenv("TMPDIR", saved.c_str(), 1), 0);
  } else {
    EXPECT_EQ(unsetenv("TMPDIR"), 0);
  }
  EXPECT_EQ(result, ACL_ERROR_FAILURE);
  EXPECT_TRUE(directory.Path().empty());
  EXPECT_TRUE(boost::filesystem::exists(existingFile));
}

namespace {
constexpr size_t STRING_TABLE_INDEX = 1;
constexpr size_t FIRST_META_SECTION_INDEX = STRING_TABLE_INDEX + 1;
constexpr size_t STRING_TABLE_NAME_OFFSET = sizeof("");
constexpr size_t META_SECTION_NAME_OFFSET = sizeof("\0.shstrtab");
constexpr uint16_t FEATURE_TLV_TYPE = 4;
constexpr uint8_t L2_CACHE_FEATURE = 3;
constexpr uint8_t DEBUG_FEATURE = 1;
constexpr uint8_t ASSERT_FEATURE = 5;
constexpr uint8_t PRINT_FEATURE = 4;

struct MetaEntry {
  uint16_t type;
  uint16_t length;
  std::vector<uint8_t> value;
};

// {4, 4, feature} is the shape every asc-devkit feature header contributes to .ascend.meta:
// l2cache = 3, debug = 1, assert = 5 and print = 4. Each is eight bytes, so in a kernel built
// with any of them the resource ID is not the first entry of the section.
MetaEntry FeatureEntry(uint8_t feature) {
  std::vector<uint8_t> value(sizeof(uint32_t), 0);
  value.front() = feature;
  return {FEATURE_TLV_TYPE, sizeof(uint32_t), std::move(value)};
}

MetaEntry ResourceIdEntry(char digit) {
  return {SPEC_RESOURCE_ID_TLV_TYPE, SPEC_RESOURCE_ID_TLV_LENGTH,
          std::vector<uint8_t>(SPEC_RESOURCE_ID_TLV_LENGTH, static_cast<uint8_t>(digit))};
}

std::vector<uint8_t> MakeMetaSection(const std::vector<MetaEntry> &entries) {
  std::vector<uint8_t> section;
  for (const auto &entry : entries) {
    const uint16_t head[]{entry.type, entry.length};
    const auto *headBytes = reinterpret_cast<const uint8_t *>(head);
    section.insert(section.end(), headBytes, headBytes + sizeof(head));
    section.insert(section.end(), entry.value.begin(), entry.value.end());
  }
  return section;
}

template <typename T>
void AppendObject(std::vector<uint8_t> &bytes, const T &object) {
  static_assert(std::is_trivially_copyable_v<T>);
  const auto *data = reinterpret_cast<const unsigned char *>(&object);
  bytes.insert(bytes.end(), data, data + sizeof(object));
}

std::vector<uint8_t> MakeElfWithMetaSections(const std::vector<std::vector<uint8_t>> &metaSections) {
  constexpr char names[] = "\0.shstrtab\0.ascend.meta\0";
  if (metaSections.size() > std::numeric_limits<Elf64_Half>::max() - FIRST_META_SECTION_INDEX) {
    throw std::length_error("too many ELF fixture sections");
  }
  const size_t sectionCount = FIRST_META_SECTION_INDEX + metaSections.size();
  const size_t stringsOffset = sizeof(Elf64_Ehdr) + sectionCount * sizeof(Elf64_Shdr);

  Elf64_Ehdr header{};
  static_assert(SELFMAG <= sizeof(header.e_ident));
  std::copy_n(ELFMAG, SELFMAG, header.e_ident);
  header.e_ident[EI_CLASS] = ELFCLASS64;
  header.e_ident[EI_DATA] = ELFDATA2LSB;
  header.e_ident[EI_VERSION] = EV_CURRENT;
  header.e_version = EV_CURRENT;
  header.e_ehsize = sizeof(header);
  header.e_shoff = sizeof(header);
  header.e_shentsize = sizeof(Elf64_Shdr);
  header.e_shnum = static_cast<Elf64_Half>(sectionCount);
  header.e_shstrndx = STRING_TABLE_INDEX;

  std::vector<uint8_t> bytes;
  AppendObject(bytes, header);
  AppendObject(bytes, Elf64_Shdr{});
  Elf64_Shdr strings{};
  strings.sh_name = STRING_TABLE_NAME_OFFSET;
  strings.sh_type = SHT_STRTAB;
  strings.sh_offset = stringsOffset;
  strings.sh_size = sizeof(names);
  AppendObject(bytes, strings);
  size_t nextOffset = stringsOffset + sizeof(names);
  for (const auto &metaSection : metaSections) {
    if (metaSection.size() > std::numeric_limits<size_t>::max() - nextOffset) {
      throw std::length_error("ELF fixture section offsets overflow");
    }
    Elf64_Shdr section{};
    section.sh_name = META_SECTION_NAME_OFFSET;
    section.sh_type = SHT_NOTE;
    section.sh_offset = nextOffset;
    section.sh_size = metaSection.size();
    AppendObject(bytes, section);
    nextOffset += metaSection.size();
  }
  AppendObject(bytes, names);
  for (const auto &metaSection : metaSections) {
    bytes.insert(bytes.end(), metaSection.begin(), metaSection.end());
  }
  return bytes;
}

std::vector<uint8_t> MakeElf(char digit = 'a') {
  return MakeElfWithMetaSections({MakeMetaSection({ResourceIdEntry(digit)})});
}

template <typename T>
void CheckObjectRange(const std::vector<uint8_t> &bytes, size_t offset) {
  static_assert(std::is_trivially_copyable_v<T>);
  if (offset > bytes.size() || sizeof(T) > bytes.size() - offset) {
    throw std::out_of_range("object outside ELF fixture");
  }
}

template <typename T>
T ReadObject(const std::vector<uint8_t> &bytes, size_t offset) {
  CheckObjectRange<T>(bytes, offset);
  T object{};
  const std::string objectBytes(bytes.begin() + offset, bytes.begin() + offset + sizeof(object));
  auto *destination = static_cast<std::byte *>(static_cast<void *>(&object));
  std::transform(objectBytes.begin(), objectBytes.end(), destination,
                 [](char byte) { return static_cast<std::byte>(byte); });
  return object;
}

template <typename T>
void WriteObject(std::vector<uint8_t> &bytes, size_t offset, const T &object) {
  CheckObjectRange<T>(bytes, offset);
  std::copy_n(reinterpret_cast<const unsigned char *>(&object), sizeof(object), bytes.data() + offset);
}

size_t SectionOffset(const std::vector<uint8_t> &bytes, size_t index) {
  CheckObjectRange<Elf64_Ehdr>(bytes, 0);
  if (index >= (bytes.size() - sizeof(Elf64_Ehdr)) / sizeof(Elf64_Shdr)) {
    throw std::out_of_range("section header outside ELF fixture");
  }
  return sizeof(Elf64_Ehdr) + index * sizeof(Elf64_Shdr);
}
}  // namespace

TEST(SpecResourceIdTest, ReadsNonNullTerminatedResourceId) {
  const auto bytes = MakeElf();
  std::string result;
  ASSERT_TRUE(ReadSpecResourceId(bytes.data(), bytes.size(), result));
  EXPECT_EQ(result, std::string(WIRE_RESOURCE_ID_SIZE, 'a'));
}

TEST(SpecResourceIdTest, RejectsEveryTruncatedPrefixWithoutChangingOutput) {
  const auto bytes = MakeElf();
  for (size_t size = 0; size < bytes.size(); ++size) {
    std::string result = "unchanged";
    EXPECT_FALSE(ReadSpecResourceId(bytes.data(), size, result)) << size;
    EXPECT_EQ(result, "unchanged");
  }
}

TEST(SpecResourceIdTest, RejectsInvalidHeadersAndNullInput) {
  auto bytes = MakeElf();
  std::string result;
  EXPECT_FALSE(ReadSpecResourceId(nullptr, bytes.size(), result));
  bytes[EI_MAG0] = 0;
  EXPECT_FALSE(ReadSpecResourceId(bytes.data(), bytes.size(), result));
  bytes = MakeElf();
  bytes[EI_DATA] = ELFDATA2MSB;
  EXPECT_FALSE(ReadSpecResourceId(bytes.data(), bytes.size(), result));
  bytes = MakeElf();
  auto header = ReadObject<Elf64_Ehdr>(bytes, 0);
  header.e_shoff = std::numeric_limits<uint64_t>::max();
  WriteObject(bytes, 0, header);
  EXPECT_FALSE(ReadSpecResourceId(bytes.data(), bytes.size(), result));
}

TEST(SpecResourceIdTest, RejectsInvalidSectionBoundsAndNames) {
  auto bytes = MakeElf();
  std::string result;
  auto section = ReadObject<Elf64_Shdr>(bytes, SectionOffset(bytes, FIRST_META_SECTION_INDEX));
  section.sh_offset = std::numeric_limits<uint64_t>::max();
  WriteObject(bytes, SectionOffset(bytes, FIRST_META_SECTION_INDEX), section);
  EXPECT_FALSE(ReadSpecResourceId(bytes.data(), bytes.size(), result));
  bytes = MakeElf();
  section = ReadObject<Elf64_Shdr>(bytes, SectionOffset(bytes, FIRST_META_SECTION_INDEX));
  section.sh_name = std::numeric_limits<uint32_t>::max();
  WriteObject(bytes, SectionOffset(bytes, FIRST_META_SECTION_INDEX), section);
  EXPECT_FALSE(ReadSpecResourceId(bytes.data(), bytes.size(), result));
  bytes = MakeElf();
  section = ReadObject<Elf64_Shdr>(bytes, SectionOffset(bytes, STRING_TABLE_INDEX));
  ASSERT_LE(section.sh_offset, bytes.size());
  ASSERT_LE(section.sh_size, bytes.size() - section.sh_offset);
  std::fill_n(bytes.data() + section.sh_offset, section.sh_size, 'x');
  EXPECT_FALSE(ReadSpecResourceId(bytes.data(), bytes.size(), result));
}

TEST(SpecResourceIdTest, RejectsMissingOrInvalidResourcePayload) {
  auto bytes = MakeElf();
  std::string result;
  bytes.back() = 'z';
  EXPECT_FALSE(ReadSpecResourceId(bytes.data(), bytes.size(), result));
  bytes = MakeElf();
  auto section = ReadObject<Elf64_Shdr>(bytes, SectionOffset(bytes, FIRST_META_SECTION_INDEX));
  section.sh_size = SPEC_RESOURCE_ID_TLV_LENGTH - 1;
  WriteObject(bytes, SectionOffset(bytes, FIRST_META_SECTION_INDEX), section);
  EXPECT_FALSE(ReadSpecResourceId(bytes.data(), bytes.size(), result));
  bytes = MakeElf();
  section = ReadObject<Elf64_Shdr>(bytes, SectionOffset(bytes, FIRST_META_SECTION_INDEX));
  section.sh_type = SHT_NOBITS;
  WriteObject(bytes, SectionOffset(bytes, FIRST_META_SECTION_INDEX), section);
  EXPECT_FALSE(ReadSpecResourceId(bytes.data(), bytes.size(), result));
}

TEST(SpecResourceIdTest, WireFormatMatchesAscDevkitMetadataEntry) {
  // Pins what this repository hard-codes. The defining header lives in asc-devkit and is not
  // reachable from this build, so a rename or renumbering there cannot fail here; this only
  // catches an accidental local edit and records where the other half of the contract lives.
  constexpr uint16_t WIRE_RESOURCE_ID_TYPE = 6;
  constexpr size_t WIRE_RESOURCE_ID_ENTRY_SIZE = 68;
  constexpr uint16_t TLV_HEADER_FIELD_COUNT = 2;
  EXPECT_EQ(SPEC_RESOURCE_ID_SECTION_NAME, ".ascend.meta");
  EXPECT_EQ(SPEC_RESOURCE_ID_TLV_TYPE, WIRE_RESOURCE_ID_TYPE);
  EXPECT_EQ(SPEC_RESOURCE_ID_TLV_LENGTH, WIRE_RESOURCE_ID_SIZE);
  // sizeof(BinaryMetaSpecializationResourceId): a two-field BaseTlv head plus the value.
  EXPECT_EQ(TLV_HEADER_FIELD_COUNT * sizeof(uint16_t) + SPEC_RESOURCE_ID_TLV_LENGTH, WIRE_RESOURCE_ID_ENTRY_SIZE);
  std::string result = "unchanged";
  for (const uint16_t neighbouringType : {uint16_t{WIRE_RESOURCE_ID_TYPE - 1}, uint16_t{WIRE_RESOURCE_ID_TYPE + 1}}) {
    auto entry = ResourceIdEntry('a');
    entry.type = neighbouringType;
    const auto bytes = MakeElfWithMetaSections({MakeMetaSection({entry})});
    EXPECT_FALSE(ReadSpecResourceId(bytes.data(), bytes.size(), result)) << neighbouringType;
  }
  auto shortEntry = ResourceIdEntry('a');
  shortEntry.length = SPEC_RESOURCE_ID_TLV_LENGTH - 1;
  shortEntry.value.pop_back();
  const auto bytes = MakeElfWithMetaSections({MakeMetaSection({shortEntry})});
  EXPECT_FALSE(ReadSpecResourceId(bytes.data(), bytes.size(), result));
  EXPECT_EQ(result, "unchanged");
}

TEST(SpecResourceIdTest, ReadsResourceIdAmongTheFeatureEntries) {
  // A kernel's .ascend.meta is the concatenation of every contributing header's entry, so the
  // resource ID is neither the first nor necessarily the last entry of the section.
  const std::vector<std::vector<MetaEntry>> layouts{
      {FeatureEntry(L2_CACHE_FEATURE), FeatureEntry(DEBUG_FEATURE), FeatureEntry(ASSERT_FEATURE), ResourceIdEntry('a')},
      {FeatureEntry(L2_CACHE_FEATURE), ResourceIdEntry('a'), FeatureEntry(PRINT_FEATURE)},
  };
  for (const auto &entries : layouts) {
    const auto bytes = MakeElfWithMetaSections({MakeMetaSection(entries)});
    std::string result;
    ASSERT_TRUE(ReadSpecResourceId(bytes.data(), bytes.size(), result));
    EXPECT_EQ(result, std::string(SPEC_RESOURCE_ID_TLV_LENGTH, 'a'));
  }
}

TEST(SpecResourceIdTest, RejectsRepeatedResourceIdWhereverItIsDuplicated) {
  std::string result = "unchanged";
  // ld.lld -r concatenates same-name entries rather than replacing them.
  const auto repeatedInOneSection =
      MakeElfWithMetaSections({MakeMetaSection({ResourceIdEntry('a'), ResourceIdEntry('b')})});
  EXPECT_FALSE(ReadSpecResourceId(repeatedInOneSection.data(), repeatedInOneSection.size(), result));
  // objcopy --add-section on an existing section appends a second section of the same name.
  const auto repeatedAcrossSections =
      MakeElfWithMetaSections({MakeMetaSection({ResourceIdEntry('a')}), MakeMetaSection({ResourceIdEntry('b')})});
  EXPECT_FALSE(ReadSpecResourceId(repeatedAcrossSections.data(), repeatedAcrossSections.size(), result));
  EXPECT_EQ(result, "unchanged");
  // A single entry stays unambiguous even when the section itself is duplicated.
  const auto singleAcrossSections = MakeElfWithMetaSections(
      {MakeMetaSection({FeatureEntry(L2_CACHE_FEATURE)}), MakeMetaSection({ResourceIdEntry('b')})});
  ASSERT_TRUE(ReadSpecResourceId(singleAcrossSections.data(), singleAcrossSections.size(), result));
  EXPECT_EQ(result, std::string(SPEC_RESOURCE_ID_TLV_LENGTH, 'b'));
}

TEST(SpecResourceIdTest, RejectsSectionThatCarriesOnlyFeatureEntries) {
  std::string result = "unchanged";
  const auto bytes =
      MakeElfWithMetaSections({MakeMetaSection({FeatureEntry(L2_CACHE_FEATURE), FeatureEntry(DEBUG_FEATURE)})});
  EXPECT_FALSE(ReadSpecResourceId(bytes.data(), bytes.size(), result));
  EXPECT_EQ(result, "unchanged");
}

std::vector<uint8_t> MakeKernelBinary() {
  return MakeElf('b');
}
}  // namespace model_spec
