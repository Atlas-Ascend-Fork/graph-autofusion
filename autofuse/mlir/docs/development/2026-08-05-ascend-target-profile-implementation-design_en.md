# Ascend Target Profile Implementation Design

> Status: The Target Profile, typed `NpuArch`, execution specification capability query, and the first official AFIRToAscendC lowering are complete
> First design: 2026-08-05
> Last updated: 2026-08-12
> Owning architecture: [AFIR Op Capability Architecture Design](../design/2026-08-05-afir-op-capability-architecture-design_en.md)

# 1 Introduction

## 1.1 Current Problems

Autofuse MLIR already has a unified hardware target model, an independent Target selection entry, and the official AFIRToAscendC Target-dependent pipeline, but
the schedule, ATT, memory planner, Kernel compilation entries, and other consumers are not all integrated yet. Unmigrated code may still receive scattered parameters;
later wiring must uniformly consume
the same read-only `TargetProfile`, without re-introducing platform name branches or a second set of hardware facts.

This design solves three concrete problems:

1. How to convert the device facts in CANN `platform_config/*.ini` into a strongly typed, read-only hardware model;
2. Which fields the hardware model contains, and the source, unit, missing behavior, and consumers of each field;
3. How the compilation pipeline, the capability provider (i.e. the query implementation judging whether a backend implementation is applicable), and the future schedule and
   ATT use the same model.

## 1.2 Design Conclusions

Each compilation constructs one `TargetProfile`, which is read-only after construction. The Profile contains device identity, `NpuArch`, compute units, memory hierarchy, registers,
hardware features, execution model capabilities, direct transfer edges, and optional rates on the edges. It does not contain AFIR Op names, AscendC API names, conversion patterns,
scheduling choices, cost estimation results, or CCE intrinsic lists.

Product mode accepts only a platform name, such as `--target=Ascend910B1`, and then reads the raw CANN INI bytes embedded into the tool at build time. Development test mode can use
`--target-profile=<file>` to read an explicit INI file. The two modes are mutually exclusive, and the CANN installation directory on the user's machine is not searched.

The raw fields in the configuration file are interpreted only once by the Target loader. Later code can only query strongly typed fields, cannot read the INI, and cannot write
platform branches of the form `if (socVersion == "...")`.

## 1.3 Scope

This document includes:

- The hardware modeling of `TargetProfile`;
- The mapping of CANN INI fields to the hardware model;
- Loading of the built-in Profiles and external test Profiles;
- Lifecycle, diagnostics, build-time embedding, and usage;
- The test design of the loader, model, and built-in resources.

This document does not migrate generic scalar, broadcast inline, inplace, or resource consumers, the ATT cost algorithms, CCE Intrinsic lowering, or
PTO-ISA lowering. This phase implements only the Target execution capability query, and validates the wiring of the provider and conversion with `afir.add -> ascendc.add_l2`.

## 1.4 Document Structure

- Chapter 2 explains the current code facts and the overall data flow;
- Chapter 3 defines the hardware model, field sources, loading, and validation;
- Chapters 4-5 describe the non-functional constraints and performance;
- Chapter 6 gives the C++ interfaces and usage examples;
- Chapters 7-10 describe directory changes, error handling, compatibility, testing, and acceptance.

# 2 Overall Description

## 2.1 Current Code Facts

Autofuse's `mlir/target/Ascend` already contains the Target Profile base data model, the synthetic INI loader, the 910/950 built-in resources,
`TargetSelection`, and the unified selection-loading entry. `af-opt` has integrated the mutually exclusive `--target=<platform>` and
`--target-profile=<file>`: when either is specified, a read-only Profile is constructed at optimizer startup and kept until the end of this
`MlirOptMain` call; when neither is specified, the legacy behavior is kept. The official AFIRToAscendC pipeline already uses
`TargetSelectionRequirement::Required`, making selection and conversion share the same Profile and frozen registry. The schedule, ATT,
memory planner, Kernel compilation entries, and other consumers remain to be migrated.

The earlier investigation of CANN `platform_config` confirmed:

- Both the A2/A3 and A5 configurations contain core counts, GM/L2/L1/L0/UB capacities, UB block/bank, and memory rate;
- The checked A5 configuration additionally contains `vector_reg_width`, `predicate_reg_width`, `wide_reg_width`, and
  `Intrinsic_vectorized_*`;
- All currently built-in supported Profiles contain `version.NpuArch`: `2201` for the 910 series and `3510` for the 950 series; external test
  Profiles may still omit this field, and execution capability returns `Unknown` when missing;
- In CANN 9.1.0, the `SoCInfo.memory_size` of `Ascend910A/B/PremiumA/ProA/ProB` and `Ascend910B2C` is empty, and the GM capacity cannot be guessed;
- Execution models follow controlled architecture capability rules: all supported architectures support SIMD + MemoryBased, and A5 (the 950 series) additionally supports
  SIMD + RegBased and SIMT; SIMT does not distinguish MemoryBased/RegBased;
- NDDMA still has no confirmed open source of facts and remains `Unknown`.

## 2.2 Software Functions

The Target Profile module provides the following functions:

- Queries the raw INI compiled into the tool by platform name;
- Loads development-test INIs by explicit path;
- Parses, canonicalizes, and validates hardware facts;
- Keeps explicit strong typing, units, and missing states for every field;
- Constructs a stable hardware facts summary (fingerprint) for diagnostics, cache keys, and test comparison;
- Provides read-only queries for capability, schedule, ATT, memory planner, and future CCE providers.

## 2.3 Data Flow

```text
Platform name -> built-in INI bytes query ─┐
                                            ├-> CANN INI parser -> field mapping and unit canonicalization
External test file -> file read ───────────┘
  -> Basic field validation
  -> TargetProfile (one per compilation, read-only afterwards)
       ├── capability provider queries strongly typed hardware features and the full execution specification
       ├── schedule queries core and on-chip capacity (integrated at migration)
       ├── memory planner queries capacity, banks, and alignment (integrated at migration)
       └── ATT reads the optional rates of direct edges and builds its own cost model (integrated at migration)
```

The Target loader is the only interpreter of the raw configuration fields. `TargetProfile` is the only query entry for hardware facts in the compilation chain. ATT's startup overhead,
overlap relations, cycle estimation, and benefits are not written back into the Profile.

## 2.4 Product Environment

Generating AFIR, AscendC IR, and AscendC C++ requires only the Profile resources bundled with Autofuse, and does not require CANN installed. The existing
`compiler/python/ascendc_compile.py` compiles AscendC C++ with `bisheng` from the CANN Toolkit, so generating Kernel binaries still requires the
CANN Toolkit; real-device execution additionally requires runtime, drivers, and an NPU.

This phase copies only the raw CANN INIs required by the explicitly supported platforms, not the full `platform_config` directory. The resources come from `/opt/cann/aarch64-linux/data/platform_config` of
CANN 9.1.0 in the `cann-volume` volume, under the CANN Open Software License Agreement
Version 2.0 applicable to the repository root. The source version is for audit and traceability, and does not mean the hardware facts change with CANN versions.

# 3 Requirement Analysis and Design

## 3.1 Input and Built-in Resources

### 3.1.1 Target Selection

The Target-dependent pipeline has only two kinds of input, with no third priority layer designed:

| Mode | Command line | Usage | CANN dependency |
|---|---|---|---|
| Built-in platform | `--target=<platform>` | Product usage and normal CPU validation | None |
| External file | `--target-profile=<file>` | loader UTs, new-platform bring-up | None |

When Capability, the official AFIRToAscendC, or other Target-dependent pipelines are enabled, specifying both or neither fails initialization.
Existing `af-opt` usages that do not use these pipelines may omit the Target. The external file mode does not override built-in platforms, nor degrade to a default platform.

The platform name allows only letters, digits, underscores, and hyphens, forbidding path separators and `..`. The built-in mode looks up valid platform names in the generated read-only index; platforms
declared as aliases in the parameter manifest share one canonical INI, but keep their own `identity.socVersion` when constructing the Profile.

### 3.1.2 Source Resources and Build Artifacts

The base feature source directory is:

```text
autofuse/mlir/target/Ascend/
├── AscendTargetProfile.h
├── AscendTargetProfile.cpp
├── TargetSelection.h
├── TargetSelection.cpp
├── TargetProfileLoader.h
├── TargetProfileLoader.cpp
└── Profiles/
    ├── manifest.txt
    ├── generate_builtin_profiles.py
    └── platform_config/
        └── <canonical-platform>.ini
```

`manifest.txt` uses the `A:A|B|C|D` format: the left side `A` denotes the canonical `A.ini`, and the right side means requesting A/B/C/D all loads that file.
Alias platforms use the hardware facts in the canonical INI while keeping the `identity.socVersion` at request time. At build time,
`generate_builtin_profiles.py` mechanically generates the private `BuiltinTargetProfiles.inc`, embedding only the raw bytes referenced by the manifest without interpreting fields;
the generated file is in the build directory and is not committed to the source repository.

Currently 46 platform names are supported: 910B1-B4, B4-1, 910_9362/9372/9381/9382/9391/9392, and all 34 950 platforms, using 38
canonical INIs in total. The remaining CANN 910 configurations are used only for volume comparison tests and do not enter the product support index.

### 3.1.3 Delivery and Runtime Lifecycle

The generated read-only INI bytes are compiled into the library owning the Target Profile and delivered together with `af-opt` or the product compiler using that library. The `.run` package does not install standalone
`<platform>.ini` files or resource directories, and does not look up built-in Profiles through installation paths, the current working directory, or environment variables.

The built-in mode obtains a `MemoryBufferRef` after hitting the resource by platform name; the external file mode also obtains a
`MemoryBufferRef` after reading `--target-profile=<file>`. Both sources enter the same parser, field units, missing semantics, basic validation, and fingerprint format.

The Profile is constructed only once when the Autofuse compilation task initializes. The generated source, object files, Kernel binaries, and real-device execution do not read the Profile.
Adding or officially modifying built-in platforms requires rebuilding and redelivering the tools; temporary new platforms and tests still use external INI buffers, without requiring changes to the built-in table.

## 3.2 Hardware Model

### 3.2.1 Modeling Principles

The Profile is grouped into seven sets by hardware facts:

1. Device identity: used for selection, diagnostics, and fingerprint;
2. Core topology: describes the number and composition of available execution units;
3. Memory resources: each `MemorySpace` uniquely represents one shared or core-local resource;
4. Compute access rights: describes which memory resources Cube and Vector can directly read and write;
5. Direct transfer edges: describes whether a hardware direct connection exists between two memory resources, with its transfer engine and optional rate;
6. Compute and register specifications: describes the static resources of Cube, Vector, and RegBased;
7. Strongly typed hardware features (typed feature): giving callers capability judgment independent of platform strings.

The ownership of each `MemorySpace` is fixed type semantics, not stored as Profile instance data: GM and L2 belong to no compute unit; L1, L0A, L0B,
and L0C belong to Cube; UB belongs to Vector. `getMemoryOwner()` provides this mapping centrally, and other modules must not maintain a second ownership table themselves. The model does not allow
the same `MemorySpace` to have independent instances on multiple compute units.

The Target Profile stores only direct edges, without searching multi-hop paths. When the memory planner needs to put Cube output into Vector UB, it reads the same graph: A2/A3
selects `Cube.L0C -> GM -> Vector.UB`, and A5 may select `Cube.L0C -> Vector.UB`. Path legality is decided by the edges, and cost comparison is done by the planner/ATT.

All strings and containers are owned by the Profile itself. Profile members must not store `StringRef` or `ArrayRef` pointing into parser buffers.

### 3.2.2 Data Structures

The `ExecutionUnit` in legacy code contains the processor, the AICore execution unit, and the SIMT execution model at the same time. The current implementation has separated the processor, the AICore
unit, the execution model, and the instruction form into separate models:

```cpp
enum class NpuArch {
  V2201,
  V3510,
  Unknown,
};

enum class ProcessorType {
  AICore,
  AICPU,
};

enum class AICoreUnit {
  Cube,
  Vector,
};

enum class ExecutionModel {
  SIMD,
  SIMT,
};

enum class InstructionForm {
  MemoryBased,
  RegBased,
};

struct ExecutionSpec {
  ProcessorType processor;
  std::optional<AICoreUnit> unit;
  std::optional<ExecutionModel> executionModel;
  std::optional<InstructionForm> instructionForm;
};

enum class MemorySpace {
  GM,
  L2,
  L1,
  L0A,
  L0B,
  L0C,
  UB,
};

enum class TargetFeature {
  BF16,
  InfNan,
  NDDMA,
};

enum class FeatureState {
  Available,
  Unavailable,
  Unknown,
};

enum class CubeVectorTopology {
  Combined,
  Split,
  Unknown,
};

struct TargetIdentity {
  std::string socVersion;
  std::string shortSocVersion;
  NpuArch npuArch;
};

struct CoreTopology {
  int64_t aiCoreCount;
  int64_t cubeCoreCount;
  int64_t vectorCoreCount;
  CubeVectorTopology cubeVectorTopology;
};

struct MemorySpec {
  std::optional<int64_t> capacityBytes;
  std::optional<int64_t> blockBytes;
  std::optional<int64_t> bankBytes;
  std::optional<int64_t> bankCount;
  std::optional<int64_t> subBankCount;
  std::optional<int64_t> bankGroupCount;
};

struct MemoryResource {
  MemorySpace space;
  MemorySpec spec;
};

enum class AccessMode {
  Read,
  Write,
};

struct ComputeAccess {
  AICoreUnit unit;
  MemorySpace space;
  AccessMode mode;
};

enum class TransferEngine {
  MTE1,
  MTE2,
  MTE3,
  Fixpipe,
};

struct TransferEdge {
  MemorySpace source;
  MemorySpace destination;
  TransferEngine engine;
  std::optional<int64_t> bytesPerCycle;
};

struct ComputeUnitSpec {
  std::optional<int64_t> frequencyMHz;
  std::optional<int64_t> vectorCalculationBytes;
  std::optional<int64_t> vectorRegisterBytes;
  std::optional<int64_t> predicateRegisterBytes;
  std::optional<int64_t> wideRegisterBytes;
};

```

`TransferEngine` uses hardware pipeline names, not the generalized `DataMove`:

| Pipeline | Main directions currently modeled |
|---|---|
| `MTE1` | `L1 -> L0A/L0B` |
| `MTE2` | `GM -> L1/L0A/L0B/UB`, `L1 -> UB` |
| `MTE3` | `L1/UB -> GM`, `UB -> L1` |
| `Fixpipe` | `L0C -> L1/GM/UB` |

The same pair of `MemorySpace`s can form multiple `TransferEdge`s through different pipelines. `hasDirectTransfer(source, destination)` answers only
whether at least one direct edge exists; pipeline contention and performance computation must read the concrete edge's `engine` and `bytesPerCycle`.

`TargetProfile` owns the preceding structures and provides read-only accessors. There are no set methods, and internal mutable containers are not exposed.

Resource existence and resource specification are two independent facts: the existence of a `MemoryResource` entry means that `MemorySpace` exists; a field being
`std::nullopt` in `MemorySpec` means the resource exists but that specification item is unknown. GM and L2 always exist; Cube local memory exists only when the Cube Core count is greater than 0; UB
exists only when the Vector Core count is greater than 0. Callers must no longer infer resource existence from whether capacity fields are empty.

`CoreTopology` is the only source of truth for compute unit existence. `cubeCoreCount` or `vectorCoreCount` greater than 0 means the corresponding unit exists, and equal to 0
means it does not; both fields must appear in the INI. When a compute unit exists but `ComputeUnitSpec` fields are missing, the specification query succeeds and returns the corresponding
`std::nullopt`; "specification unknown" must not be interpreted as "the unit does not exist".

`NpuArch` is the strongly typed representation of `version.NpuArch`. The loader centrally completes the string conversions `2201 -> V2201` and `3510 -> V3510`;
missing or unrecognized values use `Unknown`. No `AICoreGeneration` or per-platform generation table is added. The manifest maintains only the canonical platform,
alias, and INI resource relationships.

`ExecutionSpec` describes how Ascend processors execute, and is not part of the AscendC language model. Its combination constraints are fixed as:

- `AICore + Vector + SIMD` must specify `MemoryBased` or `RegBased`;
- For `AICore + Vector + SIMT`, `instructionForm` must be empty, since SIMT does not distinguish MemoryBased/RegBased;
- Use `std::nullopt` for inapplicable dimensions, without filling fake default values;
- Both attribute read/write and Target capability queries must validate these combination constraints first.

### 3.2.3 First-Phase Field Mapping

The following table lists the fields to implement in the first phase. Capacities are canonicalized to bytes, frequencies to MHz, and rates to bytes/cycle. Fields without explicit units in the
CANN schema must have their units confirmed first, and must not enter public accessors before confirmation.

| Category | CANN section/key | Canonical field | Required | Missing behavior | Main consumers |
|---|---|---|---|---|---|
| Identity | `version.SoC_version` | `identity.socVersion` | Yes | loader failure | Diagnostics, fingerprint |
| Identity | `version.Short_SoC_version` | `identity.shortSocVersion` | No | Empty value | Diagnostics |
| Identity | `version.NpuArch` | `identity.npuArch` | No | `Unknown` | Execution capability query, diagnostics, fingerprint |
| Core | `SoCInfo.ai_core_cnt` | `topology.aiCoreCount` | Yes | loader failure | schedule |
| Core | `SoCInfo.cube_core_cnt` | `topology.cubeCoreCount` | Yes | loader failure | schedule, Cube provider |
| Core | `SoCInfo.vector_core_cnt` | `topology.vectorCoreCount` | Yes | loader failure | schedule, Vector provider |
| Core | `SoCInfo.cube_vector_combine` | `topology.cubeVectorTopology` | No | `Unknown` | schedule |
| Memory | `SoCInfo.memory_size` | `GM.capacityBytes` | No | GM exists, capacity unknown | memory planner |
| Memory | `SoCInfo.l2_size` | `L2.capacityBytes` | No | L2 exists, capacity unknown | schedule, ATT |
| Memory | `AICoreSpec.l1_size` | `Cube.L1.capacityBytes` | No | L1 exists when Cube exists, capacity unknown | schedule, memory planner |
| Memory | `AICoreSpec.l0_a_size` | `Cube.L0A.capacityBytes` | No | L0A exists when Cube exists, capacity unknown | Cube schedule |
| Memory | `AICoreSpec.l0_b_size` | `Cube.L0B.capacityBytes` | No | L0B exists when Cube exists, capacity unknown | Cube schedule |
| Memory | `AICoreSpec.l0_c_size` | `Cube.L0C.capacityBytes` | No | L0C exists when Cube exists, capacity unknown | Cube schedule |
| Memory | `AICoreSpec.ub_size` | `Vector.UB.capacityBytes` | No | UB exists when Vector exists, capacity unknown | Vector schedule, memory planner |
| UB organization | `AICoreSpec.ubblock_size` | `Vector.UB.blockBytes` | No | UB exists, block spec unknown | Alignment, memory planner |
| UB organization | `AICoreSpec.ubbank_size` | `Vector.UB.bankBytes` | No | unknown | bank conflict analysis |
| UB organization | `AICoreSpec.ubbank_num` | `Vector.UB.bankCount` | No | unknown | bank conflict analysis |
| UB organization | `AICoreSpec.ubsubbank_num` | `Vector.UB.subBankCount` | No | unknown | A5 bank analysis |
| UB organization | `AICoreSpec.ubbank_group_num` | `Vector.UB.bankGroupCount` | No | unknown | bank conflict analysis |
| Compute | `AICoreSpec.cube_freq` | Cube `frequencyMHz` | No | unknown | ATT |
| Compute | `VectorCoreSpec.vec_freq` | Vector `frequencyMHz` | No | unknown | ATT |
| Compute | `AICoreSpec.vec_calc_size` or `VectorCoreSpec.vec_calc_size` | `vectorCalculationBytes` | No | unknown | Vector schedule |
| Registers | `AICoreSpec.vector_reg_width` or `VectorCoreSpec.vector_reg_width` | `vectorRegisterBytes` | No | unknown | RegBased resource computation |
| Registers | `AICoreSpec.predicate_reg_width` or `VectorCoreSpec.predicate_reg_width` | `predicateRegisterBytes` | No | unknown | RegBased resource computation |
| Registers | `AICoreSpec.wide_reg_width` or `VectorCoreSpec.wide_reg_width` | `wideRegisterBytes` | No | unknown | RegBased resource computation |
| Feature | `SoCInfo.support_bf16` | `BF16` | No | `Unknown` | dtype capability |
| Feature | `SoCInfo.support_inf_nan` | `InfNan` | No | `Unknown` | Numeric semantics selection |
| Compute access | core-local buffer semantics | `ComputeAccess` | Yes | The corresponding access entries are not created | schedule, memory planner |
| Transfer declaration | The `AICoreintrinsicDtypeMap` section | Closed-world transfer graph input | Yes | loader failure | loader |
| Direct path | Transfer intrinsics already mapped in `AICoreintrinsicDtypeMap.*` | `TransferEdge` | No | The corresponding edges are not created | memory planner, provider |
| Baseline path | The GM→UB MTE2 and UB→GM MTE3 paths not consistently enumerated by the INI schema | `TransferEdge` | Yes | Supplemented by the schema adapter when GM, UB, and Vector all exist | memory planner |
| Rate | `AICoreMemoryRates.*`, `VectorCoreMemoryRates.*` | The existing `TransferEdge.bytesPerCycle` | No | Edges kept, rate empty | ATT Cost Model |

The currently built-in A2/A3 and A5 Profiles all declare `cube_vector_combine=split`, with Cube Core and Vector Core existing independently in the hardware topology.
Whether `VectorCoreSpec` is a separate section is only a difference of the CANN configuration schema, and cannot be used to judge the hardware topology. A2/A3 have no separate
`VectorCoreSpec`, with Vector-related fields stored in `AICoreSpec`; A5 provides both `AICoreSpec` and `VectorCoreSpec`, with Vector specifications preferring the
latter. The loader can only select the section by the explicit source of the same field, and must not fill missing Vector facts with fields of different semantics such as `cube_freq`.

Topology independence and cross-unit memory access are two dimensions. `Vector.UB` represents the Vector-side UB resource; `cube_vector_combine=split` only says
Cube Core and Vector Core are independent, and cannot be used to judge whether `Cube.L0C` can transfer directly to `Vector.UB`. That fact is expressed by `TransferEdge`,
not inferred through UB capacity, INI section layout, or topology.

After the loader completes canonicalization, the `TransferEdge` set uses closed-world semantics: direct edges absent from the set are unavailable. The loader may create edges only per explicit INI
intrinsic mappings and the baseline schema rules above, and must confirm that source, destination, and related compute units exist before creating them. Rate fields may only
annotate already-created edges, not create new edges. `AICoreSpec.support_fixpipe` is no longer canonicalized into an independent `TargetFeature`; Fixpipe capability is expressed only by a concrete
`TransferEdge.engine == Fixpipe`, avoiding two sets of facts from a Boolean and the transfer graph.

### 3.2.4 Architecture Capability Rules

Execution model capability is not provided externally as an independent `SIMT` and `RegBased` Boolean pair. `TargetProfile` queries the full
`ExecutionSpec`, preventing callers from freely combining multiple independent features into hardware-unsupported forms.

The controlled architecture capability rules are:

| Canonical architecture | `Vector + SIMD + MemoryBased` | `Vector + SIMD + RegBased` | `Vector + SIMT` |
|---|---:|---:|---:|
| `V2201` | `Available` | `Unavailable` | `Unavailable` |
| `V3510` | `Available` | `Available` | `Available` |
| `Unknown` | `Available` | `Unknown` | `Unknown` |

A5 corresponds to `NpuArch::V3510`, and A2/A3 correspond to `NpuArch::V2201`. The canonical platform and aliases read the same INI, so they naturally get the
same `NpuArch` and execution capabilities. The provider, conversion, and emitter must not branch by
`SoC_version` prefixes or concrete models.

`Unknown` still supports `Vector + SIMD + MemoryBased`, because it is the baseline capability of all current hardware. This way external or synthetic
Profiles lacking `NpuArch` do not break the existing Add L2 lowering. Only the new A5 forms return `Unknown` when the architecture is unknown.

The direct path from Cube to Vector UB is parsed from the path declarations in the INI, not derived through `NpuArch`. The current configuration establishes the `Fixpipe` direct edge of `Cube.L0C -> Vector.UB` through
`Intrinsic_fix_pipe_l0c2ub` in `AICoreintrinsicDtypeMap`.

The currently built-in A2/A3 Profiles do not contain that edge, and the A5 Profile contains it. `AICoreMemoryRates.l0_c_to_ub_rate` exists in both generations of configurations,
describing only the rate of an existing edge, and cannot create edges. Without the direct connection, the memory planner can still search the multi-hop path `Cube.L0C -> GM -> Vector.UB`;
the Target Profile itself does not implement path search or shortest-path strategies.

Register widths remain inputs of RegBased resource computation, but are no longer used to decide whether the hardware has the RegBased execution form. Whether a
concrete AscendC API can be used is still judged by that implementation's provider combining the execution spec, dtype, shape, and operand constraints.

NDDMA remains an independent `TargetFeature`. It returns `Unknown` until the source of facts is confirmed. `Unknown` means the model lacks facts,
and `Unavailable` means the hardware explicitly does not support it. The Capability provider must not treat `Unknown` as support.

### 3.2.5 CCE Intrinsic Reserved Boundary

The public implementation kind reserves the enum value for a future `CCE Intrinsic Implementation`. This phase neither exposes the full intrinsic dtype map in the INI as an
instruction list, nor registers, queries, or lowers CCE Intrinsics. The loader maps only the confirmed transfer intrinsics into `TransferEdge`s,
and consumers do not touch intrinsic strings.

Only when it is decided in the future to lower AFIR directly to CCE Intrinsics should the CCE instruction model be designed per real provider query needs, deciding whether the
intrinsic dtype map enters the Target Profile or a separate CCE instruction Profile. The current AscendC API path queries only the AscendC API provider
and necessary typed target features, without checking underlying CCE instructions item by item.

### 3.2.6 Configuration Fields Not Modeled for Now

The first phase does not expose everything just because the INI contains it. The following fields enter the public model only when real consumers appear:

- Stream count and depth;
- AICPU count and CPU cache configuration;
- `DtypeMKN`;
- unzip engine;
- Fields dedicated to runtime, virtualization, and the simulator.

The loader may ignore these unconsumed fields, but must not automatically interpret unknown fields as features. When adding fields, the field source, unit, missing behavior,
consumers, and tests must be supplemented.

## 3.3 Loading, Canonicalization, and Validation

### 3.3.1 Loading Steps

```text
Validate TargetSelection
  -> Built-in platform: query the embedded canonical INI bytes
     External file: read the explicit INI file
  -> Parse section/key/value and map the modeled fields
  -> Validate field ranges and inter-field relationships
  -> Compute the fingerprint in a stable order
  -> Return the read-only TargetProfile
```

The loader closes the file after reading. The Profile owns all strings and containers itself, keeping no file handles, parser buffers, or non-owning
references to external paths.

### 3.3.2 Validation Rules

- The platform name must pass character set and length validation; the external path must be a readable regular file;
- A single Profile is at most 256 KiB, a single line at most 4096 bytes, and at most 4096 fields; external files are size-checked before reading, and the buffer entry validates again;
- External paths and buffer identifiers in diagnostics must escape control characters, preventing forged multi-line diagnostics;
- Required integers must parse fully as non-negative `int64_t`, and parse failures must not be silently converted to `0`;
- `ai_core_cnt` must be greater than zero; `cube_core_cnt` and `vector_core_cnt` must exist and be non-negative;
- Capacity, UB block, and compute specification fields may be missing, staying `nullopt` when missing; when explicitly provided they must be greater than zero;
- `AICoreintrinsicDtypeMap` must exist; canonical edges may connect only existing resources, and the final edge set uses closed-world semantics;
- Bank, sub-bank, and group counts must be greater than zero and pass multiplication overflow checks;
- The canonical INI's `SoC_version` must match the manifest's canonical platform; after construction, identity uses the requested platform alias;
- Register widths, when present, must be positive and satisfy the granularity specified by the CANN schema;
- Initialization fails when an explicit feature value contradicts related resources; queries or attribute writes fail when the execution spec's field combination is illegal;
- Unrecognized fields do not cause failure, but do not enter the public model or fingerprint.

### 3.3.3 Fingerprint

The fingerprint computes SHA-256 over all canonicalized public hardware facts. Inputs are serialized by fixed field names and stable order, including the schema version, identity
(including `npuArch`), core, memory, register, feature, and rate. Execution capability is derived from `npuArch` and versioned rules, and the capability matrix is not
copied again into the fingerprint. Memory fields encode only stable memory space names, not execution units. The fingerprint
contains no absolute file paths, loading times, or container iteration orders.

The canonicalized fingerprint judges whether two compilation tasks see the same hardware facts; the CANN source directory and version are recorded separately for audit. Platforms sharing the same set of parameters still have different fingerprints due to different `identity.socVersion`.

## 3.4 Derived Models and Ownership

`TargetProfile` stores canonicalized facts. Consumers needing graph structures or strategy computations construct their own read-only models on top of it:

| Derived model | Input | Output | Owner |
|---|---|---|---|
| `MemoryModel` | memory, UB organization, access rights, direct edges | memory places, capacities, alignments, legal paths | Compilation task context |
| ATT Cost Model | direct-edge rates, frequencies, profiling | startup, overlap, cycles, benefits | ATT |

One compilation task holds the Profile and the derived models it needs. Passes and providers hold only `const` references valid during queries. Mutable
global singletons, process-level implicit current platforms, and registration depending on static initialization order are forbidden.

## 3.5 Consistency with the PyAsc `ascendc` Op

### 3.5.1 Hardware Capability, Implementation Selection, and Target IR Attributes

PyAsc's `ascendc` dialect describes "which AscendC API to call and what its parameters are". In the current code,
`ascendc::Hardware` (defined in `externals/pyasc/include/ascir/Dialect/Asc/IR/Core/Attributes.td`) is only the memory location enum used by
`LocalMemAllocator` and the emitter. It does not describe core counts, L2 capacity, RegBased, SIMT, or NDDMA.

The compilation chain must distinguish three kinds of protocols:

| Information | Single source of truth | Downstream handling |
|---|---|---|
| What the hardware supports | `TargetProfile` | The provider queries with the full `ExecutionSpec` |
| Which backend implementation an AFIR Op selects | The kind and stable ID in `ascend.implementation` | Conversion locates the selected registry entry |
| What code that implementation generates | The `unit`, `execution_model`, and optional `instruction_form` on the AscendC Op | The emitter only reads IR, without re-guessing the implementation type |
| The argument arrangement and execution spec from AFIR to the AscendC API | The AscendC implementation registration entry and typed mapping | The provider and conversion share the same mapping |
| The IR shape and parameter types of the AscendC API | PyAsc ODS/API Op definitions | Used as type checking of the target IR and emitter input |
| The `GM/UB/L1/L0A/L0B/L0C` memory locations | The Profile's `MemorySpace` | Mapped to `ascendc::Hardware` through an explicit adapter |

The `kind` of `ascend.implementation` selects the backend implementation path; the current protocol supports `ascendc_api`, `cce_intrinsic`, and `pto_isa`; `id`
selects the concrete implementation within that path. For the AscendC path, `id` corresponds to a concrete AscendC API implementation; for the CCE Intrinsic or PTO-ISA paths,
`id` corresponds to their respective intrinsic or instruction implementations. The current registry registers only AscendC implementations, but the selection protocol is not limited to AscendC.

`ascend.implementation` adds no execution model or instruction form fields. It is the stable backend implementation selection protocol; the execution attributes of the target Op after lowering are
the code generation protocol. The two have different lifecycles and consumers, and must not be merged.

### 3.5.2 Memory Enums Must Be Mapped Explicitly

`MemorySpace` and PyAsc's `ascendc::Hardware` must not rely on numeric equality. Their value sets are also not fully identical: the Profile has L2,
while PyAsc `Hardware` currently has BIAS and FIXBUF but no L2.

The planned lowering adapter provides explicit conversion:

```cpp
FailureOr<ascendc::Hardware>
mapMemorySpaceToAscendC(MemorySpace space);
```

The mapping rules are:

- `GM`, `UB`, `L1`, `L0A`, `L0B`, and `L0C` map to the same-named PyAsc `Hardware`;
- `L2` has no direct PyAsc local-memory representation and must not be forcibly mapped; plans needing L2 must complete L2 transfers before lowering or choose dedicated APIs supporting
  L2;
- `BIAS` and `FIXBUF` extend `MemorySpace` only when the Profile adds the corresponding physical resources and lowering really needs them; they must not be added to the Target Profile just because
  PyAsc has the enum values.

The adapter uses an exhaustive `switch`, returning failure for unrecognized values. UTs must cover all legal mappings and the negative paths of L2/unknown values.

### 3.5.3 Call Order from AFIR to PyAsc Ops

Lowering must not create PyAsc Ops first and defer legality checks to the PyAsc verifier or later toolchains. The correct order is:

```text
The same Target Profile + registry
  -> Query the AscendC candidates of the AFIR Op
  -> The provider queries the Target Profile with mapping.executionSpec, then checks dtype, operands, and shapes
  -> Obtain the selected ImplementationKey
  -> Conversion creates the PyAsc ascendc Op with the same typed mapping
  -> Write mapping.executionSpec explicitly into the target IR
  -> The emitter only reads target IR attributes and generates code
```

The selection attribute stores only the kind and stable ID, not the Target fingerprint. The pipeline passes the same read-only Target
Profile and registry to selection and conversion; the pattern creates the corresponding PyAsc Op per `ImplementationKey`, and must not re-query capabilities from the platform name. If the Profile, IR, or
registry changes after selection, the pipeline must clear the legacy selection and re-run selection; conversion does not call the provider again to judge whether the attribute became
stale.

The AscendC execution attributes used by the current Add L2 and later implementations, for example:

```mlir
// Current Add L2: SIMD + MemoryBased
ascendc.add_l2 ... {
  ascendc.unit = "AiCore.Vector",
  ascendc.execution_model = "SIMD",
  ascendc.instruction_form = "MemoryBased"
}

// A5 SIMD + RegBased
ascendc.add ... {
  ascendc.unit = "AiCore.Vector",
  ascendc.execution_model = "SIMD",
  ascendc.instruction_form = "RegBased"
}

// A5 SIMT: no instruction_form written
ascendc.add ... {
  ascendc.unit = "AiCore.Vector",
  ascendc.execution_model = "SIMT"
}
```

IR strings follow the spelling of the existing external protocol, such as `"AiCore.Vector"`. C++ types use the unified `AICore`; the
conversion between enums and strings exists only in the AscendC attribute module.

### 3.5.4 Target Consistency with the Existing `bisheng` Kernel Compilation Chain

Autofuse currently already uses `compiler/python/ascendc_compile.py` to call `bisheng` in the CANN Toolkit to compile Kernels. PyAsc provides only the
Ascend/EmitAsc dialects and the emitter; this project does not use PyAsc's `asc.runtime.compiler` Python compilation wrapper.

The full chain is:

```text
AFIR
  -> AFIRToAscendC
  -> PyAsc Ascend/EmitAsc IR
  -> AscendC C++ source
  -> compiler/python/ascendc_compile.py
  -> bisheng --npu-arch=<arch>
  -> Kernel binary
```

The current `get_soc_type(args)` generates `--npu-arch` from `args.soc_version`. After Target Profile integration, the top-level compilation task must select the
target platform only once: the same canonicalized `socVersion` is used both to load the Profile and passed to the existing Kernel compilation entry. The external Profile mode uses the file's validated
`identity.socVersion`. Source generation can finish in a normal CPU environment without CANN; CANN and
`bisheng` availability is checked only when a Kernel binary is requested.

This phase adds no new PyAsc compilation target type and does not change the public parameters of `ascendc_compile.py`. How to connect the canonicalized target in the MLIR
compilation task to the existing `soc_version` parameter is product pipeline wiring work; the wiring must add a target consistency check, and must not let Capability select implementations per one
platform while `bisheng` compiles per another.

### 3.5.5 Consistency Failure Behavior

The current chain must fail on the following situations, rather than silently using another set of information:

- Selection and conversion not using the same Target Profile and registry held by the pipeline;
- A Profile memory location that cannot be mapped to PyAsc `Hardware`;
- The target Op required by the selected implementation not registered in the PyAsc ODS;
- The Profile declaring a feature as `Unknown`, but the provider using it as `Available`.

When requesting a Kernel binary, the `soc_version` in the compilation task must match the Profile's `identity.socVersion`; on mismatch, fail before calling
`bisheng`.

# 4 Non-functional Requirements

## 4.1 Maintainability

- The CANN 9.1.0 INI is the platform source of truth; the source keeps the canonical INIs of supported platforms, with field interpretation centralized in the loader;
- Adding a platform only adds INIs, manifest mappings, and tests, without modifying passes; alias platforms share the canonical INI specified by the manifest;
- Adding a public field must also add the mapping, unit, validation, accessor, and tests;
- No arbitrary string key-value query is provided, preventing consumers from re-depending on CANN field names.

## 4.2 Testability

The parser, field mapping, feature construction, fingerprint, and built-in resource queries can all be tested with synthetic INIs, without depending on CANN or NPU. Real configurations are used only for
authorized compatibility and embedding result validation.

## 4.3 Portability

The loader depends only on LLVM/MLIR's file and string infrastructure, without calling CANN runtime. Normal x86_64, AArch64, and macOS CPU environments can all
load Profiles and generate source.

## 4.4 Reliability, Thread Safety, and Determinism

The Profile is immutable after construction. Different compilation tasks share no mutable state, so different platforms can be compiled in parallel. All output orders and
fingerprints use explicit sorting, and must not depend on `DenseMap`, `StringMap`, or file directory traversal orders.

## 4.5 Feature Cross-Impacts

| Scenario | Applicability | Conclusion |
|---|---|---|
| SuperKernel Python API | Not applicable | The Python API or wheels are not modified |
| SuperKernel C++/AOT API | Not applicable | `libascendsk.so` or the AOT ABI is not modified |
| Autofuse graph optimization | Applicable | Later passes only read the Profile; this phase does not migrate graph rewrites |
| Autofuse Codegen/Backend | Applicable | The compilation task context and capability provider use the Profile |
| AscendC API / Runtime | Partially applicable | Source generation does not call runtime; Kernels continue to be compiled by the existing `ascendc_compile.py` and `bisheng` |
| Python/C++ mixed binding | Not applicable | This phase adds no external bindings |
| Build and packaging | Applicable | The canonical INIs of supported platforms generate read-only bytes linked into the tool, without installing standalone Profile files |
| Testing and coverage | Applicable | Adds loader UTs, generator tests, LIT, and delivery STs without external resources |
| Performance and logging | Applicable | Parsed once per compilation; no logs printed at per-Op queries |
| Compatibility | Applicable | The new command-line inputs are not yet released externally; the default behavior of existing interfaces is unchanged |

# 5 Performance

## 5.1 Compilation Duration

Built-in platforms and external test inputs parse one INI only at each compilation task's initialization. Later capability queries use enums and read-only data, without re-parsing
files.

## 5.2 Execution Performance

The Target Profile affects only compile time, adding no Kernel runtime calls, memory copies, or logs.

## 5.3 Memory and Artifact Size

Each compilation task holds one owning Profile. The tool includes 46 supported platform aliases and 38 canonical INIs, without embedding the full CANN
`platform_config` directory. As the platform count keeps growing, prefer reusing the canonical/alias mappings in the manifest, without introducing differential inheritance or runtime merging logic.

# 6 API Design and Usage

## 6.1 Base Loading Interfaces

The base features provide three explicit entries: Target selection, built-in platforms, and external buffers, all constructing the same owning `TargetProfile`:

```cpp
class TargetProfileLoader {
public:
  static FailureOr<TargetProfile>
  load(const TargetSelection &selection, raw_ostream &diagnostic);
  static FailureOr<TargetProfile>
  loadBuiltin(StringRef platform, raw_ostream &diagnostic);
  static FailureOr<TargetProfile>
  loadFromBuffer(MemoryBufferRef buffer, raw_ostream &diagnostic);
};
```

`TargetSelection` already encapsulates the either-or rule of `--target` and `--target-profile`; `load(selection)` performs regular file
checks and reads only for explicit external paths, without searching CANN installation directories. Callers must guarantee that `MemoryBufferRef` is valid before `loadFromBuffer` returns; the returned
`TargetProfile` has copied strings and containers, storing no buffers or file handles. `loadBuiltin` accepts no resource root directory and searches no environment variables.

## 6.2 Profile Query Interfaces

```cpp
class TargetProfile {
public:
  const TargetIdentity &getIdentity() const;
  const CoreTopology &getCoreTopology() const;

  bool hasMemory(MemorySpace space) const;
  FailureOr<MemorySpec>
  getMemorySpec(MemorySpace space) const;
  bool hasComputeUnit(AICoreUnit unit) const;
  FailureOr<ComputeUnitSpec>
  getComputeUnitSpec(AICoreUnit unit) const;

  FeatureState getFeatureState(TargetFeature feature) const;
  bool hasFeature(TargetFeature feature) const;

  FeatureState
  getExecutionSupport(const ExecutionSpec &spec) const;

  ArrayRef<MemoryResource> getMemoryResources() const;
  ArrayRef<ComputeAccess> getComputeAccesses() const;
  bool canAccess(AICoreUnit unit,
                 MemorySpace space,
                 AccessMode mode) const;

  ArrayRef<TransferEdge> getTransferEdges() const;
  bool hasDirectTransfer(
      MemorySpace source,
      MemorySpace destination) const;

  StringRef getFingerprint() const;
};
```

`hasFeature()` returns `true` only when the state is `Available`. Callers needing to distinguish explicit non-support from missing information must use
`getFeatureState()`.

Resources are queried directly by `MemorySpace`. Ownership is given by the fixed mapping of `getMemoryOwner()`, not parsed from Profile data, nor guessed by consumers.

Callers do not need to call `hasMemory()` before `getMemorySpec()`, nor `hasComputeUnit()` before
`getComputeUnitSpec()`. Specification queries already uniformly include existence semantics: failure means the resource or unit does not exist; success with fields as
`std::nullopt` means the object exists but that specification is unknown. `hasMemory()` and `hasComputeUnit()` serve only pure Boolean existence checks, avoiding callers repeatedly
assembling conditions for "exists and queryable".

`canAccess()` queries only a compute unit's direct read/write rights on a resource; `hasDirectTransfer()` queries only whether a direct edge exists between two resources.
Both interfaces internally check the existence of the related compute units and resources uniformly. The loader further guarantees that the canonicalized graph produces no access entries or transfer edges pointing to non-existent objects.
Callers do not branch by reading `NpuArch`, intrinsic names, or concrete platforms themselves.

`getExecutionSupport()` is the only legality query entry for SIMD, SIMT, MemoryBased, and RegBased, and internally checks whether the requested AICore
unit exists. Callers must not check core counts before querying execution capability, nor query multiple features separately and combine them themselves.

## 6.3 Product Mode Usage Example

The following is the initialization call chain already adopted by the current `af-opt`. The caller first resolves the Target selection, then constructs a read-only Profile valid
during the optimizer call. Normal pipelines use `Optional`; when the AFIRToAscendC product pipeline is enabled, `Required` is used.

```cpp
TargetSelectionRequirement requirement =
    afirToAscendCPipelineEnabled
        ? TargetSelectionRequirement::Required
        : TargetSelectionRequirement::Optional;
auto selection = resolveTargetSelection(
    target, targetProfile,
    requirement, llvm::errs());
if (failed(selection)) {
  return failure();
}
if (selection->has_value()) {
  auto profile = TargetProfileLoader::load(selection->value(), llvm::errs());
  if (failed(profile)) {
    return failure();
  }
  // Hold the profile until this optimizer/pipeline call ends.
}
```

On loading failure, the compilation task stops creating the pipeline. It must not switch to a default platform, nor continue with a partial Profile.

## 6.4 Capability Provider Usage Example

The following example shows how the provider uses the full execution spec in the implementation mapping. The Target Profile answers only whether the hardware supports
that combination; the dtype, operand, and shape conditions of the concrete AscendC API are still judged by the provider.

```cpp
FeatureState state =
    context.target.getExecutionSupport(mapping.executionSpec);
if (state == FeatureState::Unknown) {
  return CapabilitySupport::undetermined(
      CapabilityReason::TargetFeatureNotModeled);
}
if (state == FeatureState::Unavailable) {
  return CapabilitySupport::unsupported(
      CapabilityReason::TargetFeatureUnavailable);
}

return queryAscendCApiConstraints(op, request, context);
```

The conversion pattern writes the AscendC IR with the same `mapping.executionSpec`:

```cpp
if (failed(setExecutionSpec(targetOp, mapping.executionSpec))) {
  return rewriter.notifyMatchFailure(
      op, "invalid AscendC execution spec");
}
```

The attribute adapter provides paired interfaces:

```cpp
FailureOr<ExecutionSpec>
getExecutionSpec(Operation *op);

LogicalResult setExecutionSpec(
    Operation *op, const ExecutionSpec &spec);
```

The setter validates the full combination before writing, forbidding SIMD without `instruction_form` and forbidding SIMT carrying
`instruction_form`. The emitter may validate attributes, but must not fill default values by platform or implementation ID.

The AscendC API path does not query the CCE intrinsic list. When direct lowering to CCE Intrinsics starts in the future, the corresponding instruction model is designed and integrated per real query needs.

## 6.5 schedule, memory planner, and ATT Usage Examples

These consumers are not migrated yet. The following only specifies the future usage, without adding pass interfaces.

```cpp
const CoreTopology &topology = target.getCoreTopology();
auto ub = target.getMemorySpec(MemorySpace::UB);
if (failed(ub)) {
  return emitScheduleFailure("Vector UB does not exist");
}
if (!ub->capacityBytes) {
  return emitScheduleFailure("Vector UB capacity is not modeled");
}

int64_t vectorCoreCount = topology.vectorCoreCount;
int64_t ubBudgetBytes = *ub->capacityBytes;

if (target.hasDirectTransfer(MemorySpace::L0C,
                             MemorySpace::UB)) {
  // A5 can transfer directly; the planner records this candidate edge.
} else {
  // A2/A3 lets the planner search L0C -> GM -> UB in the TransferEdge graph.
}
```

The schedule uses core counts, capacities, and `ComputeAccess` to enumerate legal schemes; the memory planner searches paths in the `TransferEdge` graph; ATT uses the edges' optional
`bytesPerCycle` to compare costs. None of the three may modify the Profile, and path search and cost selection are not written back into the Profile.

## 6.6 External Test Files and Negative Examples

```cpp
auto buffer = llvm::MemoryBuffer::getFile(testProfilePath);
if (!buffer) {
  return failure();
}
auto profile = TargetProfileLoader::loadFromBuffer(
    (*buffer)->getMemBufferRef(), llvm::errs());
```

Returns failure when the file is unreadable, required fields such as core counts or the transfer declaration section are missing, integers are invalid, or fields contradict. Optional specification misses keep
`std::nullopt`, and optional feature misses keep `Unknown`; only consumers actually depending on that specification or feature reject or return
`undetermined`.

## 6.7 API Checklist

| Check item | Sub-item | Involved | Description |
|---|---|---|---|
| API description | Whether API review is needed | Yes | Target fields and lifecycles serve multiple MLIR modules |
| API description | Whether supplementary documentation is needed | Yes | Update the mapping table and usage examples when adding fields |
| API compatibility | Whether behavior is compatible | Yes | The new CLI must not change the existing behavior of pipelines without Target enabled |
| API compatibility | Whether ABI/API is compatible | No | This phase only adds MLIR internal C++ interfaces |
| API constraints | Whether violations are reported clearly | Yes | Uses stable error codes and section/key locations |
| API testing | Whether independent API cases are needed | Yes | loader, built-in index, accessor, and parallel session UTs |

# 7 Software Design

## 7.1 Key Technologies

### 7.1.1 Target Profile Module Ownership

The Target Profile, built-in INI resources, and `TargetProfileLoader` are implemented and maintained by Autofuse MLIR's `target/Ascend` module. Other passes query hardware facts only through
strongly typed accessors, and must not parse INIs or maintain field mappings themselves.

Autofuse internally maintains only one canonicalized field semantics. Built-in resources and external Profile fixtures must go through the same loader, avoiding different input paths producing
different units, missing behaviors, or fingerprint orders.

### 7.1.2 Determinism

The parser looks up fields by section/key, but must sort before generating fingerprints and diagnostic lists. The platform directory must not automatically form the support
list through unordered traversal; supported platforms follow the stable order in the manifest.

## 7.2 Changes to Submodules

The current implementation and later wiring points are as follows:

| Directory | Changes |
|---|---|
| `mlir/target/Ascend/` | Added the Profile, loader, TargetSelection, raw INIs, manifest, and build-time resource generator |
| `mlir/target/Ascend/` | Added the typed `NpuArch`, `ExecutionSpec`, fixed `MemorySpace` ownership, compute access rights, and direct transfer edges |
| `mlir/target/Ascend/` | Later adds the adapter from Profile to the PyAsc memory enum |
| `mlir/tools/af-opt/` | Receives the Target selection and holds the read-only Profile during the optimizer lifecycle |
| `mlir/conversion/AFIRToAscendC/` | The mapping stores the execution spec; the provider queries the Profile; conversion writes AscendC execution attributes |
| `mlir/externals/pyasc/` | Currently only as the Ascend/EmitAsc dialect and emitter dependency; this phase does not integrate the PyAsc Python compilation project |
| `compiler/python/ascendc_compile.py` | Continues using the existing `bisheng` compilation path; validates `soc_version` consistency with the Profile device identity at product pipeline wiring |
| `mlir/test/ut/target/` | loader, model, fingerprint, and thread-safety UTs |
| `mlir/test/lit/target/` | CLI exclusivity, diagnostics, and Profile printing tests |
| CMake | Integrates the loader and Capability sub-modules into the Target library |

This phase does not modify the `AFIRToAscendCQueue` demo, and does not migrate the schedule, ATT, or memory planner.

## 7.3 Flow and Rollback Boundary

The Target module validates the parser with synthetic fixtures, and validates built-in loading with the raw INIs of CANN 9.1.0's supported platforms; it does not copy the full
`platform_config` directory. The product `--target=<platform>` CLI loading is complete; the AFIRToAscendC product pipeline already requires the
Target, and other pipelines still choose `Optional` or `Required` per whether they depend on the Target.

On rollback, the Target library, generation steps, and CLI wiring can be deleted, without affecting the existing AFIR dialect, bridge, and queue demo. Legacy passes must not retain forced dependencies on the Profile
after rollback.

## 7.4 Error Handling

### 7.4.1 System Errors

When the external Profile file does not exist, is not a regular file, or fails to read, the loader returns failure with the source mode and the safely handled path. Unregistered built-in platforms
or incomplete generated resources are build/initialization errors. Diagnostics must not output the full configuration.

### 7.4.2 API Errors

Diagnostics distinguish at least:

- `TargetSelectionConflict`: both inputs appear or both are missing;
- `TargetNameInvalid`: the platform name contains illegal characters;
- `TargetProfileNotFound`: the built-in platform is unregistered or the external file does not exist;
- `TargetProfileParseError`: INI syntax or integer parsing fails;
- `TargetProfileMissingField`: a required field is missing;
- `TargetProfileInvalidValue`: illegal range, unit, or field relationship;
- `TargetProfileIdentityMismatch`: the requested platform is inconsistent with `SoC_version`;
- `TargetFeatureNotModeled`: the feature queried by the consumer is `Unknown`.
- `TargetExecutionSpecInvalid`: the execution spec field combination is illegal;
- `TargetExecutionSpecUnavailable`: the current architecture explicitly does not support that execution spec.

# 8 Security and Compatibility Check

## 8.1 Security Check

- The platform name is validated for character set and length before built-in resource queries; the external Profile accepts only explicit regular files, with total size, line length, and field count limited;
- External paths and buffer identifiers escape control characters before entering diagnostics, preventing forged multi-line logs;
- All integers are range-validated before being used as capacities, counts, and multiplication inputs;
- Fingerprint and bank-related multiplications use checked arithmetic;
- The loader stores no file handles or parser buffer references;
- No sensitive information, public network addresses, runtime handles, or mutable global objects are introduced;
- Passes do not branch by chip model, platform name, or framework name.

## 8.2 Compatibility Check

This phase does not modify the external Python/C++ APIs or shared library ABI. The Target module's internal C++ types and query interfaces changed, with all in-repo callers migrated in sync;
these types are currently not exported externally through Python bindings or installed headers. The audited built-in Profiles enter the current build artifacts with the Target library,
without adding installation directories. Existing demo pipelines that do not load Target Profiles keep their original behavior; after the full Capability pipeline is enabled, the Target must be explicitly
selected.

The current built-in INIs have completed manual license and source audits. The SHA-256 of the 38 canonical INIs is recorded in `Profiles/SHA256SUMS`, with the generator UT
checking that the list matches the Profile directory exactly and validating each file's content. The build needs to cover first builds, incremental rebuilds after INI changes, offline builds, and
`--no-autofuse`; delivery validation needs to confirm the tool can still load built-in platforms after leaving the source Profile directory.

# 9 Test Design

## 9.1 Test Boundary

Test inputs are synthetic INIs, the audited built-in Profile resources, and Target selection parameters. Test outputs are the generated built-in index, canonicalized fields, feature
states, fingerprints, stable diagnostics, and per-file SHA-256 integrity results. Tests need no CANN runtime or NPU.

## 9.2 Test Cases

| Category | Key test item | Test method | Type |
|---|---|---|---|
| Field mapping | identity, core, GM/L2/L1/L0A/B/C/UB, fixed owner, bank, register, edge rate | synthetic A2/A3 and A5 fixtures | gtest |
| Resource existence | GM/L2 always exist; Cube/Vector local memory exists with the corresponding core | synthetic Profile fixture | gtest |
| Specification unknown | The query succeeds and fields are `nullopt` when a resource or unit exists but capacity, block, frequency, etc. are missing | synthetic Profile fixture | gtest |
| Core required fields | loader failure when `cube_core_cnt` or `vector_core_cnt` is missing; with value 0, the corresponding resources, accesses, and edges do not exist | synthetic Profile fixture | gtest |
| Feature | available/unavailable/unknown of BF16, InfNan, and NDDMA | three minimal fixture groups | gtest |
| Execution capability | `NpuArch=2201` supports SIMD + MemoryBased, rejecting SIMD + RegBased and SIMT | combination query | gtest |
| Execution capability | A5 supports SIMD + MemoryBased, SIMD + RegBased, and SIMT | combination query | gtest |
| Architecture parsing | `2201 -> V2201`, `3510 -> V3510`, missing/unknown values -> `Unknown` | loader/profile fixture | gtest |
| Compute access | Cube reads L0A/L0B and writes L0C; Vector reads and writes UB; undeclared accesses return false | Profile/loader fixture | gtest |
| Unified query | `getExecutionSupport()` directly returns unavailable when the Vector Core does not exist, and the provider does not re-check the core count | Profile/provider fixture | gtest |
| Transfer closed world | Failing when the intrinsic map section is missing; edges not produced for non-existent resources; baseline edges supplemented only when GM/UB/Vector all exist | synthetic Profile fixture | gtest |
| Cross-unit memory access | A2/A3 has only L0C→GM→UB, multi-hop reachable without a direct edge; A5 has the L0C→UB direct edge | built-in Profile fixture | gtest |
| Rate negative | `l0_c_to_ub_rate` cannot create a missing direct edge, only annotating declared edges | synthetic Profile fixture | gtest |
| Execution attributes | Round-trip of the two SIMD forms and SIMT; SIMD missing form and SIMT carrying form fail | attribute adapter UT | gtest |
| PyAsc mapping | Six mappable memory locations; L2/unknown values fail | adapter UT | gtest |
| Feature gap | NDDMA stays unknown when it has no source | negative assertion | gtest |
| Input selection | The two inputs are mutually exclusive, both missing, invalid platform names | CLI/LIT | LIT |
| Built-in resource generation | Duplicate manifest aliases, missing files, invalid platform names, wrong canonical/alias order; generated bytes identical to the raw INI | unittest/CMake |
| Support scope | The 12 910 platforms and all 34 950 platforms load; other 910 platforms return unknown | manifest + gtest | gtest |
| Two-source consistency | The same INI loaded through built-in bytes and external buffer separately | Same canonicalized fields and fingerprint | gtest |
| Parsing exceptions | Missing files, duplicate fields, invalid integers, overflow, zero capacity | failure and error code assertions | gtest |
| Consistency | The requested platform mismatching `SoC_version` | failure assertion | gtest |
| Consistency | selection/conversion sharing the Profile; re-running selection after IR or Profile changes | pipeline fixture | gtest/LIT |
| Add lowering | `ascendc.add_l2` explicitly writes Vector + SIMD + MemoryBased | conversion check | LIT |
| Compilation target consistency | The Profile device identity inconsistent with the existing compilation entry's `soc_version` | Fail before calling `bisheng` | pytest |
| Determinism | Different section/key orders but identical facts | Same fingerprint | gtest |
| Concurrency | Two sessions loading different platforms | No shared state or crosstalk | gtest |
| Built-in resource delivery | The tool loads by platform name after leaving the source INI and current working directory; INI changes trigger incremental rebuilds | build dependency + package fixture | ST |
| Offline source generation | Loading the built-in Profile and generating AscendC C++ without CANN | isolated environment | ST/E2E |

## 9.3 Test Locations and Commands

Current test files:

```text
mlir/test/ut/target/TargetProfileLoaderTest.cpp
mlir/test/ut/target/AscendTargetProfileTest.cpp
mlir/test/ut/target/TargetSelectionTest.cpp
mlir/test/ut/target/BuiltinTargetProfilesGeneratorTest.py
mlir/test/lit/target/target-profile-options.mlir
```

The independently runnable `check-ascend-target-profile` and the Target CLI LIT are provided. The CLI LIT covers legacy, built-in Profiles, external
Profiles, argument conflicts, unknown platforms, invalid platform names, and missing files; the loader UTs cover total file/buffer size, line length, field count, and diagnostic escaping
boundaries. The 2026-08-12 verification round had all 43 Target Profile C++ tests and 7 Python tests passing, and all 49 Capability C++
tests passing. Build commands are limited to `-j 8`.

# 10 Acceptance Criteria

- The first-phase fields in Section 3.2.3 of this document all have unique mappings, units, validations, and accessors;
- `--target` and `--target-profile` are mutually exclusive, with errors diagnosable and no fallback to a default platform;
- The Profile is constructed once per compilation and read-only afterwards, with no mutable global current platform;
- `hasMemory()`/`hasComputeUnit()` answer only existence; specification queries use failure for a non-existent object and `nullopt` for unknown specifications, and callers do not repeat combined judgments;
- `cube_core_cnt` and `vector_core_cnt` are required fields and the only source of truth for compute unit existence;
- The `TransferEdge` output by the loader is a closed-world result, producing no edges referencing non-existent resources; `TargetFeature` contains no independent Fixpipe Boolean;
- The `NpuArch=2201` and `NpuArch=3510` fixtures correctly distinguish the SIMD + MemoryBased, SIMD + RegBased, and SIMT combinations;
- The A2/A3 Profile has `Cube.L0C -> GM` and `GM -> Vector.UB` but not `Cube.L0C -> Vector.UB`; the A5 Profile has the direct edge;
- Rate fields can only be attached to declared edges and cannot create paths;
- AFIR lowering completes the Capability query before creating PyAsc Ops, and conversion writes the same execution spec into the target IR;
- `ascend.implementation` selects the backend implementation path by kind and the concrete implementation within the path by stable ID, without adding execution model or
  instruction form;
- The emitter only reads execution attributes in the AscendC IR, without re-guessing by platform or implementation ID;
- `MemorySpace` maps to PyAsc `Hardware` through an explicit adapter, with negative diagnostics for L2 and unknown values;
- NDDMA stays unknown until its source of facts is determined;
- The AscendC API provider does not re-check CCE intrinsics;
- The same canonicalized Profile gets the same fingerprint after field order changes;
- A normal CPU environment without CANN can generate AscendC C++ using built-in platforms;
- When requesting a Kernel binary, the existing `bisheng` compilation path continues to be used, validating `soc_version` consistency with the Profile device identity before calling;
- The manifest and INIs generate the read-only built-in index linked into the delivered tool; the tool can load by platform name after leaving the source Profile directory, and the generated Kernel
  artifacts neither carry nor read the Profile;
- Modifying built-in Profiles requires rebuilding the tool, and temporary platforms and tests can use external files through `--target-profile=<file>`.

## 10.1 Phased Development Gates

The Target selection value object, unified parser/schema, owning Profile, synthetic INI fixtures, basic diagnostics, fingerprint, built-in resources, and
the `af-opt` CLI loading are complete. Currently only the identity, core, and memory fields with confirmed units are integrated; unknown optional fields stay unmodeled,
without guessing values.

The following items block only their corresponding product capabilities, not the preceding infrastructure:

1. Real built-in platforms: the first batch of 910/950 platform screening, manual source and license audits, per-file SHA-256 records, and built-in resource integration are complete;
2. Execution models: the typed `NpuArch -> execution capability`, AscendC execution attributes, and Add L2 wiring are complete;
3. RegBased resources: after confirming the CANN schema units of `vector_reg_width`, `predicate_reg_width`, and `wide_reg_width`, add the corresponding
   bytes accessors; they are used for resource computation, not for re-judging the RegBased execution form;
4. Product pipeline: the `af-opt` Target selection, Profile lifecycle, and official AFIRToAscendC Required Target wiring are complete;
5. Kernel binary: pass the same canonicalized Target to the existing `soc_version` entry, and complete the consistency check before calling `bisheng`.

## 10.2 Design Document Check Results

- [x] Cross-feature impacts: checked item by item for the Autofuse backend, build delivery, APIs, testing, and performance;
- [x] Coding red lines: path inputs, integer overflow, resource lifecycles, platform branches, determinism, and global objects have been checked;
- [x] Test design: resource existence and unknown specifications, core required fields, unified execution capability judgment, the transfer closed world, field mapping, exceptions, and build embedding are covered;
- [x] Performance evaluation: the Profile is loaded once per compilation, and consumers perform only read-only queries;
- [x] Readability: current facts, future reservations, and pre-implementation to-be-confirmed items are distinguished.
