# AFIR/AscendC Op Capability Architecture Design

English | [简体中文](./2026-08-05-afir-op-capability-architecture-design.md)

> Status: Capability infrastructure D0-D2 is complete; `afir.add` has a vertical lowering sample. The canonical AFIR Attr/Bridge/MemoryAllocate integration belongs to
> the 2026-08-13 AFIR dialect refactoring, and this file does not claim that integration is complete; full source generation, CANN compilation, and device E2E still need separate acceptance.
> Date: 2026-08-05
> Status re-check date: 2026-08-14
> Document type: Architecture design

> Current code facts: `AFIR_BRIDGE_OPERATION_REGISTRY` serves only the typed bridge of the codegen migration period. The Ascend Target Profile,
> ImplementationRegistry, CapabilityQuery, owning query results, the selection attribute/helper/pass, conversion preflight,
> `populateEnabledPatterns`, and mock standard conversion are implemented, and `af-opt --target`/`--target-profile` wiring is complete.
>
> Next-phase scope: complete the status convergence between this file and the implementation document, with the AFIR dialect refactoring integrating canonical descriptors; the consumer migration of scalar, broadcast inline,
> inplace, and resource remains a later independent task;
> the built-in Profile resources have completed manual source and license audits, with per-file SHA-256 of the 38 canonical INIs recorded and validated by UTs;
> the Profile delivery audit gate is closed.

> Dialect boundary update (2026-08-13): the concrete implementation of AFIR tensor/buffer dual forms, `memref`, Traits/Interfaces, Scalar, and the verifier is in
> [the AFIR dialect refactoring implementation scheme](../development/2026-08-13-afir-dialect-refactoring-implementation-design_en.md). This document maintains only
> the boundaries of Capability, Target, implementation selection, and backend lowering, without redefining AFIR Ops.

The current status matrix follows. "Completed" in the architecture document means only that the corresponding infrastructure or IR stage is complete, not that CANN source generation or device delivery is complete:

| Capability/stage | Current status | Evidence boundary | Later actions |
|---|---|---|---|
| Target Profile, registry, CapabilityQuery, selection/preflight | Completed | UT/LIT and `af-opt` Target wiring | Keep read-only, stable order, and the existing compatibility boundary |
| `afir.add -> ascendc.add_l2` | D2 completed | Official pattern, selection/conversion, and AFIR/AscendC IR LIT | Add source generation, CANN compilation, and device E2E |
| scalar/broadcast inline/inplace | Protocol and fixtures completed | provider/query conventions and negative tests; does not mean legacy consumers have migrated | Consumer migration is a separate design, not claimed complete in this file |
| resource query | The provider data model is complete | The `ResourceRequirements` interface can return owning results; not yet integrated with the canonical AFIR owner | The AFIR dialect refactoring provides `ResourceOwnerContext` after Schedule→MLIR and persists descriptors |
| Canonical `TensorDescAttr`/`BufferDescAttr`, Bridge, MemoryAllocate, the official four-phase pipeline | Not complete | Belongs to the 2026-08-13 AFIR dialect refactoring | The implementation scheme is the sole development entry |
| CANN source, Kernel compilation, and device E2E | Not complete | No complete commercial-chain proof yet | Record environment, commands, and results separately |

# 1 Introduction

## 1.1 Purpose

This document designs the Op Capability system after the Autofuse compilation chain migrates to MLIR. It must answer: given an AFIR Op, input types and shapes,
the target platform, and the necessary schedule context, can the current AscendC implementation handle it; if not, what is the reason.

The legacy ASCIR mixed Op semantics, backend restrictions, optimization strategies, performance estimation, and final code generation in a set of C++ virtual methods. The new architecture does not copy the old methods one by one,
but first determines the single source of truth of each information category, then provides stable
query entries for can-fuse, schedule, ATT, memory planning, lowering, and codegen.

## 1.2 Scope

This document includes:

- The responsibility boundaries of AFIR inherent semantics, Ascend target information, AscendC API capabilities, and strategy/cost;
- The Ascend instruction implementation registry, the Capability query interface, and result types;
- The expression of scalar, broadcast inline, inplace, lowering, and resource requirements;
- The relationship of bridge registry, conversion patterns, and the support matrix with Capability;
- The migration ownership of legacy ASCIR capabilities, future migration boundaries, and the test and compatibility schemes.

This document defines the architecture and migration boundaries, with D0-D2 landed per this document. Currently only the AscendC API path is implemented. CCE Intrinsic and PTO-ISA only reserve
implementation kinds; this phase registers, queries, and lowers none of them. The planned-for-deprecation `AFIRToAscendCQueue` demo is not an official implementation or fallback.

This phase does not migrate can-fuse, schedule, ATT, the memory planner, or other legacy consumers. This document only specifies how these consumers will query and
consume Capability later; concrete pass changes, timing adjustments, and behavioral compatibility are designed separately when migration actually starts.

AFIR Core's current refactoring scope is defined by [the AFIR dialect refactoring implementation scheme](../development/2026-08-13-afir-dialect-refactoring-implementation-design_en.md). Capability
must not write AscendC implementation details back into AFIR ODS, Traits, Interfaces, or public Op attributes.

## 1.3 Document Structure

This document is organized in the following order. The first reading need not start from the legacy interface inventory.

The text uses "current code facts" for behavior already existing in the repository, and "planned" for interfaces or directories not yet implemented. The two are not mixed.

| Part | Question answered |
|---|---|
| Overall Description | Why Capability is needed; what the target compilation chain is; what layering is finally adopted |
| Requirement Analysis and Design | Who defines each layer, who queries it, what it returns, and how missing items are handled |
| API Design | What the Target and C++ query interfaces look like; how registration and query relate |
| Software Design | Code directories, data flow, relationships with existing mechanisms, extension, and future migration boundaries |
| Performance, security, compatibility, and testing | Engineering constraints and acceptance conditions that implementation must satisfy |
| Appendix A | The legacy ASCIR Capability inventory and consumption stages |
| Appendix B | Per-item migration examples from legacy interfaces to the new architecture |

# 2 Overall Description

## 2.1 Software Overview

### 2.1.1 Project Introduction

The legacy ASCIR registers `AscIrCodegen` and `AscIrAtt` objects per hardware platform. The same object answers scalar, inplace, and broadcast inline,
while also providing API names, headers, temporary buffers, and ATT performance entries. Different compilation stages all depend on this registry, so backend restrictions, optimization strategies, and
code generation details cannot evolve independently.

After Autofuse fully migrates to MLIR, the compilation chain starts from AFIR graph construction:

```text
AFIR graph construction
  -> AFIR semantic validation and analysis
  -> can-fuse and schedule candidate generation
  -> ATT legality filtering and cost evaluation
  -> memory planning and inplace decisions
  -> Selecting Ascend instruction implementations and executing conversion
  -> typed AscendC dialect Ops
  -> translation/emission
```

While codegen migrates first, there is also a transitional path:

```text
legacy ScheduledResult -> bridge -> AFIR -> AscendC conversion
```

The bridge is only responsible for constructing legacy scheduler results into AFIR Ops. After schedule, ATT, and codegen all migrate, the target compilation chain no longer depends on the bridge.
Capability serves the complete compilation chain and must not be put into the bridge registry.

### 2.1.2 Product Environment

Ordinary users specify only the target platform, for example:

```text
--target=Ascend910B1
```

The Autofuse repository stores the CANN raw `platform_config/*.ini` corresponding to supported platforms, embedding the raw bytes into the Target library at build time.
`TargetProfileLoader` constructs the read-only `TargetProfile` from the built-in bytes. AFIR passes, AscendC IR, and AscendC C++ source generation do not require
CANN installed locally.

The repository stores only the necessary configurations of explicitly supported platforms, not the whole CANN configuration directory. Before committing and compiling these files, redistribution licenses must be confirmed, with
source, license, and checksums recorded. The source version is for tracing configurations, and does not mean hardware facts depend on that CANN version. Compiling AscendC C++ into Kernel
binaries still requires the CANN Toolkit or an equivalent toolchain; real-device execution additionally requires runtime, drivers, and an NPU.

Development, testing, and new-platform bring-up can use `--target-profile=<file>` to load an external Profile directly. When Capability, the official
AFIRToAscendC, or other Target-dependent pipelines are enabled, `--target` and `--target-profile` must specify exactly one. Existing `af-opt` usages not using these
pipelines may omit the Target. The system designs no multi-layer loading priority and provides no `--cann-root` compilation entry.

## 2.2 Software Functions

The Capability system provides:

- The AFIR dialect describing backend-neutral Op semantics and always-true constraints;
- The Ascend Target Profile providing hardware resources and typed target features;
- Each AscendC lowering implementation registering conversion patterns, parameter mappings, and API capabilities;
- Passes obtaining candidate implementations, support states, reasons, and constraints through the unified query entry;
- can-fuse, schedule, ATT, and the memory planner selecting only among legal candidates;
- The translator/emitter generating the final AscendC API calls from typed backend Ops.

## 2.3 Architecture Conclusions

### 2.3.1 Layered Architecture

```mermaid
flowchart TB
  T["Platform name or development Profile"] --> TP["Ascend Target Profile"]
  TP --> HF["Hardware resources and typed features"]

  G["AFIR graph construction"] --> A["AFIR Op"]
  A --> S["AFIR traits, verifier, semantic interfaces"]

  R["AscendC implementation registration"] --> IR["This compilation's Ascend instruction implementation registry"]
  CCE["Reserved: CCE Intrinsic"] -.-> IR
  PTO["Reserved: PTO-ISA"] -.-> IR
  IR --> Q["CapabilityQuery"]
  Q --> CQ["Generic CapabilityQuery"]
  Q --> LQ["LoweringQuery"]
  A --> Q
  HF --> Q

  S --> P["can-fuse, schedule, ATT, memory planning"]
  CQ --> P
  LQ --> C["implementation selection"]
  C --> CV["conversion"]
  CV --> AC["AscendC dialect Op"]
  AC --> E["translation/emission"]
```

The responsibilities of the five parts in the diagram:

1. **The AFIR semantic layer** defines the Op's own semantics and always-true legality, without depending on AscendC.
2. **The Ascend Target Profile** defines platform hardware facts, storing no Op names or API names.
3. **The Ascend instruction implementation registry** records which implementations this pipeline actually loaded. This phase has only AscendC API implementations.
4. **The capability providers and query entry** judge whether the current Op satisfies a concrete implementation's dtype, shape, operand, and target conditions.
5. **The strategy and cost modules** select implementations from legal candidates. Capability does not decide which candidate is faster or worth adopting.

The information from implementation selection to code generation falls into three categories:

| Protocol | Question answered | Sole definer |
|---|---|---|
| Target Profile | What the hardware supports | `TargetProfile` provides strongly typed execution capability queries per `NpuArch` |
| `ascend.implementation` | Which backend implementation the AFIR Op selects | kind selects the implementation path, and the stable ID selects the concrete implementation within the path |
| AscendC Op attributes | What code the selected implementation generates | `unit`, `execution_model`, and the optional `instruction_form` |

The implementation mapping stores the full execution spec the implementation requires. The provider queries the Target Profile with it, and conversion writes the same
spec into the AscendC IR. The emitter consumes only the IR, without reading platform names or implementation IDs to re-guess the execution form.

`ImplementationKind` currently defines the three parallel paths `AscendC`, `CCEIntrinsic`, and `PTOISA`, serialized as
`ascendc_api`, `cce_intrinsic`, and `pto_isa`. Therefore `ascend.implementation` can express PTO-ISA or CCE Intrinsic implementations;
that only the AscendC path has completed registration and lowering does not mean the selection protocol can only select AscendC APIs.

### 2.3.2 Key Decisions

| Question | Decision |
|---|---|
| Does AFIR store AscendC capabilities | No. AFIR defines only inherent semantics; AscendC API capabilities are defined by concrete implementations |
| Where hardware information comes from | Constructed from the built-in Ascend Target Profile in the repo; passes do not judge by SoC strings |
| How to judge whether lowering is implemented | By whether this compilation pipeline actually loaded the corresponding conversion pattern |
| How patterns and capabilities avoid drift | One typed registration function integrates the pattern, parameter mapping, and capability provider simultaneously |
| Where the execution model and instruction form go | Defined as requirements by the mapping, written explicitly into AscendC IR by conversion; not written into `ascend.implementation` |
| Does the bridge registry store Capability | No; it keeps only bridge mapping/construction |
| Who decides API names | The typed AscendC Op's translator/emitter |
| How CCE Intrinsic and PTO-ISA are handled | Only parallel implementation kinds are reserved; this phase registers, queries, and lowers none |
| Who decides cost and benefit | ATT, schedule, and memory policy; not entering Capability |

### 2.3.3 Backend Capability Carrier Trade-offs

| Scheme | Advantages | Main problems | Conclusion |
|---|---|---|---|
| AFIR Ops directly implementing AscendC-specific `OpInterface` | Direct queries, type-safe | AFIR depends on AscendC in reverse; adding implementations requires modifying AFIR | Not adopted |
| AscendC external interface model | AFIR does not link the backend, fitting MLIR's extension style | When one Op has multiple AscendC implementations, the model still manages candidates internally; cannot directly express which patterns this pipeline loaded | Not as the main body |
| An independent `OperationName -> Boolean` master table | Simple to implement | Would duplicate patterns, providers, and emitters, eventually forming a new legacy registry | Not adopted |
| This compilation's implementation registry + per-implementation provider | Supports multiple implementations of one Op; stays in sync with actually loaded patterns; unified consumer entry | Needs a small type erasure and registration completeness check | Adopted |

The external interface model can still serve some backend-neutral semantics later, but the main body of AscendC dynamic capability is implementation registry entries and providers.
Only when a second backend genuinely appears and the common protocol is insufficient should the common abstraction be extended, without pre-designing a universal plugin system.

## 2.4 Design Constraints

- The AFIR dialect must not include or link AscendC backend implementations;
- The Op set in `.td` represents only AFIR's expressible range, not the backend support range;
- Passes maintain no Op-name string whitelists or SoC-model `if` chains;
- SIMD, SIMT, MemoryBased, and RegBased must be queried as the complete execution spec, not split into freely combinable Booleans;
- SIMT does not distinguish MemoryBased/RegBased, and SIMT target Ops carry no `instruction_form`;
- Conversion patterns, parameter mappings, and capability providers integrate from the same implementation registration point;
- The Target Profile, implementation registry, and query objects stay read-only within one compilation;
- No mutable global registry is used, and no static initialization order is depended on;
- Queries must validate operand/result subscripts, mask lengths, and required contexts first;
- Insufficient information and explicit non-support are different states; insufficient information must not default to support;
- Phase 1 adds no cross-pass Capability cache;
- Implementation first covers the three capability scenarios of elementwise/scalar, broadcast-related, and inplace, but the infrastructure does not bind to concrete Op names;
- This document's phase triggers no build; later build commands are uniformly limited to `-j 8`.

## 2.5 Assumptions and Dependencies

- The CANN raw configurations have completed manual source and license audits under the CANN Open Software License Agreement Version 2.0; per-file
  SHA-256 is recorded in `target/Ascend/Profiles/SHA256SUMS` and validated by the generator UT.
- The unified representation of scalars in AFIR is undetermined. The query interface uses the operand mask produced by `ScalarValueAnalysis`, without pre-binding rank-0,
  `ScalarOp`, or the legacy repeats representation.
- AFIR ODS may mix legacy backend dtype restrictions. During implementation, judge whether a constraint belongs to AFIR semantics or AscendC API capability.
- The official `AFIRToAscendC` currently has only basic ABI, function signature, and loop generation; the queue demo cannot be evidence that compute Ops already have lowerings.

# 3 Requirement Analysis and Design

## 3.1 Overall Description

One query starts from the AFIR Op and obtains results in the following order:

```text
AFIR Op
  -> Query the implementation candidates this pipeline registered for the Op
  -> Call each candidate's own capability provider
  -> The provider reads the Op, the Target Profile, and necessary context
  -> Returns supported / unsupported / undetermined, reasons, and constraints
  -> Consumers do strategy or cost selection only among supported candidates
```

The following functional requirements define each layer separately. Each fact is fully defined in one section only.

### 3.1.1 The Relationship Between the Architecture Document and Development Documents

This file answers "why this layering, who owns the facts, and what the interface boundaries are". It does not elaborate each class's member layout, CMake wiring, or per-file changes.
Concrete implementation schemes go into separate development design documents, but are not mechanically split into 7 documents per the 7 functional requirements. Phase 1 suggests maintaining only the following 3:

| This document's functional requirement | Concrete implementation landing | Development design document (planned) |
|---|---|---|
| 3.2.1 AFIR inherent semantics | ODS, `verify()`, semantic traits/interfaces, `ScalarValueAnalysis` | Follows the `dialect/AFIR` implementation PR description, no separate document |
| 3.2.2 Ascend Target Profile | Built-in raw INIs, build-time byte embedding, the Profile loader, and the strongly typed hardware model | [`2026-08-05-ascend-target-profile-implementation-design.md`](../development/2026-08-05-ascend-target-profile-implementation-design_en.md) |
| 3.2.3-3.2.5 Registration, AscendC capabilities, and unified queries | registry, pattern wiring, mapping, provider, result types, and diagnostics | [`2026-08-05-ascend-instruction-registry-and-capability-query-implementation-design.md`](../development/2026-08-05-ascend-instruction-registry-and-capability-query-implementation-design_en.md) |
| 3.2.6-3.2.7 Consumer usage and coverage status | How can-fuse, schedule, ATT, and the memory planner query and consume; lowerability/support matrix derivation | This document's Sections 3.2.6 and 5.4-5.5; no separate development document |

Every development document must give: the current code entry, target directory, data structures, interface usage examples, normal/exception flows, test cases, performance impact, and
rollback boundaries. Tests do not separately copy a set of Capability rules, but follow the corresponding implementation document's description.

Until these development documents complete, this document's 7 functional requirements serve only as architecture contracts and implementation acceptance bases, not meaning the corresponding code exists.

## 3.2 Functional Requirements

### 3.2.1 Functional Requirement 1: AFIR Inherent Semantics

1. Introduction

   AFIR describes only backend-neutral properties holding for all legal AFIR. It does not answer whether AscendC supports scalar, inplace, or
   broadcast inline, nor store API names and costs.

2. Input

   The input is the AFIR Op, operand/result types, attributes, and shapes, needing no target, schedule, or AscendC version.

3. Processing

   - Always-true shape, type, and attribute constraints go into ODS or `verify()`;
   - elementwise uses the standard `Elementwise` trait;
   - `Commutative` means only that semantics allow exchanging operands, and must not be inferred from some backend's implementation capability;
   - Broadcast and Reduction add small semantic interfaces only when shared consumers genuinely exist;
   - `ScalarValueAnalysis` identifies which operands are scalars, without judging whether the backend accepts them.

4. Output

   The output is verifier results, standard traits, or semantic descriptions. When an Op has not declared some semantics, generic passes must not guess by Op name.

### 3.2.2 Functional Requirement 2: Ascend Target Profile

1. Introduction

   The Target Profile describes only platform facts, such as core topology, L1/L0/UB/GM capacities, alignment, direct transfer edges, raw bytes/cycle, and
   typed features. It contains no AFIR Op names, AscendC API names, conversion patterns, or benefit judgments.

2. Input

   The product input is a platform name, such as `Ascend910B1`. The loader queries the raw INI bytes embedded into the tool at build time by name, and constructs the
   `TargetProfile`.
   After configuration loading completes, the platform name's role ends. Later passes and capability providers query typed features or the full execution spec,
   and must not write model judgments like `if (socVersion == "Ascend910B1")`.

   The development test input is an explicit Profile file. Target-dependent pipelines require exactly one of the two inputs; unknown platforms, specifying both, or specifying neither in such
   pipelines are initialization errors.

3. Processing

   Each compilation loads and validates the Profile once before the pass pipeline starts. The loader checks required fields, ranges, units, and mutual constraints, then constructs the
   read-only target model. Data the Profile does not provide must not be guessed and filled by consumers. The loader converts `version.NpuArch` into the strongly typed
   `NpuArch`, and the Target Profile queries execution capability directly from it, without building per-platform generation lists or an extra generation mapping layer.

   Resource existence and specification completeness are modeled separately. GM and L2 always exist; Cube local memory and Vector UB exist with the Cube Core and Vector Core
   respectively. `cube_core_cnt` and `vector_core_cnt` are required fields and the only fact of compute unit existence. When a resource or compute unit exists but capacity,
   block, frequency, or similar specifications are missing, the query succeeds and returns `nullopt`; only when the object does not exist does the query return failure.

   The direct transfer edges and bytes/cycle in the Profile are device facts. Execution model capability comes from controlled architecture rules: all supported architectures support
   `Vector + SIMD + MemoryBased`, and A5 (the 950 series) additionally supports `Vector + SIMD + RegBased` and `Vector + SIMT`. SIMT does not distinguish
   MemoryBased/RegBased. A2/A3 and A5 both have independent Cube Cores and Vector Cores. Each `MemorySpace`'s owner is fixed type
   semantics; the Profile uses compute access rights and direct transfer edges to express the hardware graph. A2/A3's Cube output reaching Vector UB requires
   `Cube.L0C -> GM -> Vector.UB`, while A5 additionally has the
   `Cube.L0C -> Vector.UB` direct connection. The loader creates edges per the explicit transfer intrinsics in `AICoreintrinsicDtypeMap`, and must not infer direct connections from `NpuArch`,
   `cube_vector_combine`, UB capacity, or `l0_c_to_ub_rate`. Startup overhead, path search, overlap relations, estimated cycles, and benefits belong to
   the memory planner/ATT Cost Model.

   `TransferEdge.engine` uses concrete hardware pipeline names, not the generalized `DataMove`:

   | Transfer pipeline | Main directions currently modeled |
   |---|---|
   | `MTE1` | `L1 -> L0A/L0B` |
   | `MTE2` | `GM -> L1/L0A/L0B/UB`, `L1 -> UB` |
   | `MTE3` | `L1/UB -> GM`, `UB -> L1` |
   | `Fixpipe` | `L0C -> L1/GM/UB` |

   The INI's `Intrinsic_data_move_*` is the raw configuration protocol. The loader converts them into the corresponding `MTE1`, `MTE2`, or `MTE3`;
   `Intrinsic_fix_pipe_*` converts into `Fixpipe`. The same `MemorySpace` pair can have multiple direct edges provided by different pipelines.
   `hasDirectTransfer(source, destination)` means only that at least one direct edge exists. When the memory planner and ATT compute pipeline contention and cost,
   they must read the concrete `TransferEdge`'s `engine` and `bytesPerCycle`.

   The loader's canonicalized `TransferEdge` set uses closed-world semantics: direct edges not appearing are unavailable. Edges can be created only when source, destination, and
   related compute units all exist; the GM↔UB baseline edges are supplemented only when GM, UB, and the Vector Core all exist. The whole
   `AICoreintrinsicDtypeMap` section missing is a loader failure. `support_fixpipe` does not form an independent `TargetFeature`; Fixpipe capability is expressed only by the concrete
   `TransferEdge.engine`.

   Consumers use semantic queries, without assembling "exists and valid" conditions themselves. Use `hasMemory()` or
   `hasComputeUnit()` when only Boolean existence matters; use `getMemorySpec()` or `getComputeUnitSpec()` directly when specifications are needed; use only
   `getExecutionSupport()` for execution form judgment; use only `canAccess()` or `hasDirectTransfer()` for access and transfer judgment. These interfaces handle the existence of related objects
   uniformly internally, and the provider no longer reads core counts separately.

   ATT uses the Target Profile's device facts to build its own cost model; the Target Profile does not carry cost computation responsibilities.

4. Output

   The output is the read-only `TargetProfile` and a stable fingerprint. Missing or contradictory required fields fail initialization; missing optional features keep the
   "unmodeled" state, with providers using that feature returning `undetermined`, not treated as support. The IR stores only the necessary canonicalized target description,
   without C++ references or the full configuration text.

   When lowering to PyAsc `ascendc` Ops, no second hardware fact model is built. PyAsc Ops describe API calls and parameters; the Target Profile remains the
   only source of cores, capacities, and features. `MemorySpace` maps to PyAsc `Hardware` through an explicit adapter. The PyAsc Python compilation
   project does not participate in the current chain; AscendC C++ continues to be compiled by the existing `compiler/python/ascendc_compile.py` calling `bisheng`. The Profile's
   `socVersion` must match the existing compilation entry's `soc_version`, and must not let source generation and Kernel compilation select different platforms.

### 3.2.3 Functional Requirement 3: Ascend Instruction Implementation Registration

1. Introduction

   An "implementation" means the concrete method of converting a category of AFIR Ops into backend IR. This phase's implementation kind is only the AscendC API; the public registration protocol reserves enum values for
   CCE Intrinsic and PTO-ISA, without implementing related functionality.

2. Input

   Each registration entry contains:

   - The AFIR Op type;
   - The implementation kind and strongly typed implementation identifier;
   - The conversion pattern registration; the current implementation requires entries to carry patterns; later generic Capability-only entries may omit patterns but must not
     enter lowering candidates;
   - The typed mapping from AFIR operand/result to backend parameters;
   - The typed execution spec the implementation requires;
   - The implementation's `instruction::CapabilityProvider`.

3. Processing

   The backend pipeline creates complete implementation registration entries through one typed registration function. The entry binds the source Op, implementation kind and ID,
   typed mapping, capability provider, and optional conversion pattern registration simultaneously. Capability queries use the provider and
   mapping; lowering queries filter only implementations with conversion patterns. This way, graph optimization can query capabilities in pipelines
   without loading conversion patterns, while lowering selection still selects only implementations the current pipeline can convert.

   After registration completes, the registry is frozen. An entry missing mapping, provider, or a stable implementation ID is a development-period wiring error, failing at freeze; if an
   entry participates in lowering, it must additionally have complete pattern registration. The registry does not centrally store scalar, broadcast inline, or
   inplace Booleans, nor API name strings.

4. Output

   Capability query output is read-only capability results grouped by `OperationName` and returned per implementation. Lowering query output contains only
   implementation candidates whose patterns the current pipeline has loaded. A valid query with no registered entries returns a successful empty container; this is not equivalent to some capability being explicitly unsupported.

### 3.2.4 Functional Requirement 4: AscendC API Capability

1. Introduction

   The capability provider answers: "Can the current AFIR Op use this concrete AscendC API implementation?" The AscendC API capability is the single source of truth of
   scalar, broadcast inline, inplace, dtype, shape, and resource constraints in the current implementation path.

   The current AscendC API path no longer checks underlying CCE Intrinsics. Later, if AFIR lowers directly to CCE Intrinsic or PTO-ISA,
   new implementation registration entries and providers judge independently.

2. Input

   Each query contains three kinds of information:

   - The current AFIR Op: types, shapes, attributes, constant values, and dynamic dims;
   - The current `TargetProfile`;
   - Query-specific requests: operand masks, broadcast patterns, alias requests, and other information the current IR or analyses already provide.

   The current canonical AFIR path has already generated buffer-form through the ScheduleToAfir Bridge; therefore queries directly read the `TensorDescAttr` and `BufferDescAttr` aligned by operand/result/
   destination subscripts on Ops. `repeats`, `strides`, `vectorized_strides`, format, tile,
   and layout come only from `TensorDescAttr`; `space`, `buffer_id`, `reuse_id`, `slot_count`, `queue_depth`, `size_bytes_expr`,
   `alignment_bytes`, and `life_time_axis_id` come only from the corresponding `BufferDescAttr`. Function-level workspace without SSA owners is read from
   `func.func`'s `afir.workspace_plan`. This way Capability does not read back `outputs`, `AscTensorGroupsAttr`, or legacy DTOs.

   The resource query neither re-receives the preceding descriptor fields nor infers Schedule bindings or lifecycles itself. The provider reads canonical descriptors through
   backend-neutral accessors and returns the current implementation's required `ResourceRequirements` (such as
   scratch/workspace sizes, alignment, and additional resource constraints); selection merges the provider's results into the corresponding `BufferDescAttr` or
   `afir.workspace_plan`, with `AFIRToAscendC` responsible for materialization after selection. Kernel Workspace still belongs to the ATT/tiling/kernel ABI
   chain, but its resource requirements are canonicalized in AFIR through the same `BufferDescAttr`, not mixed with Op-level scratch.

3. Processing

   | Query | What the provider judges | Returned constraints |
   |---|---|---|
   | lowering | Whether the parameter mapping, dtype, rank, shape, and target are handleable | Implementation availability conditions |
   | scalar | Which operand positions allow scalars; whether all-scalar is allowed | Operand mask and combination constraints |
   | broadcast inline | Whether the consumer accepts the given broadcast pattern | Operand, axis, stride, and dynamic dim constraints |
   | inplace | Whether the specified input/result may alias | Alias pair, read/write, dtype, and alignment constraints |
   | resource | Computing an implementation's required scratch, alignment, and execution resources from canonical `TensorDescAttr`/`BufferDescAttr` | `ResourceRequirements` |

   For ordinary resources already bound by the Schedule, `BufferDescAttr.size_bytes_expr`, bindings, slot/depth, and lifetime are existing facts the provider must not silently override.
   The provider may only add implementation-specific scratch/workspace requirements, or propose verifiable minimal constraints on existing fields; if requirements conflict with the canonical
   descriptor, selection must fail. Symbols like `q<id>_size`/`b<id>_size` are resolved into TilingData/axis SSA by the later `AFIRMemoryAllocatePass`;
   TilingData does not constitute a second resource fact.

   The lowering provider first queries the Target Profile with the mapping's full execution spec, then checks the API-specific dtype, shape, operand, and resource constraints.
   If CANN/PyAsc provides stable structured API metadata, mechanical information such as targets, dtypes, and overloads can be generated. Operand-level scalar,
   broadcast inline, inplace alias, shape combinations, and workspace semantics are still explicitly defined by the provider. Capabilities must not be inferred by scanning headers and discovering
   API symbols.

4. Output

   Each candidate of the lowering, scalar, broadcast inline, and inplace queries returns `CapabilitySupport`; the resource query returns a resource candidate carrying
   `ResourceRequirements`:

   - `Supported`: current information suffices and constraints are satisfied;
   - `Unsupported`: constraints explicitly unsatisfied;
   - `Undetermined`: missing necessary information the current query has declared it needs, such as dynamic shapes, tensor layout, or expression bindings; after future schedule/tiling migration, corresponding
     context-required reasons may be added;
   - Stable reason codes and structured constraints;
   - The corresponding `instruction::ImplementationKey` when supported.

### 3.2.5 Functional Requirement 5: Layering of Generic Capability Queries and Lowering Queries

1. Introduction

   `instruction::CapabilityQuery` is the unified facade of all consumers, but it provides two entries of different responsibilities:

   - `queryCapability()` queries an Op's or a concrete implementation's generic capabilities, for fusion, graph optimization, schedule, and memory
     policy;
   - `queryLowering()` queries backend implementations convertible in the current pipeline, for lowering selection.

   The two entries share the frozen registry, provider, typed mapping, and `QueryContext`, maintaining no two sets of capability facts. `queryLowering()` must not
   be treated as the generic query entry of scalar, broadcast inline, or inplace.

2. Input

   The input is the AFIR `Operation *`, the current version's `instruction::QueryContext`, the read-only implementation registry, and the typed query request. The request may
   omit the implementation, meaning querying all registered implementations of that Op; or specify an `ImplementationKey`, meaning querying only that implementation.

3. Processing

   1. Validate the Op, implementation key, operand/result subscripts, mask length, and required context;
   2. Find all candidates of the current Op from the registry, or locate the unique implementation the request specifies;
   3. Call the corresponding provider capability method for each candidate;
   4. `queryCapability()` returns each implementation's state, reason, and structured constraints, without cost-sorting for consumers;
   5. `queryLowering()` calls only lowering provider methods and filters entries without conversion patterns.

   When the request specifies no implementation, multiple implementations' results must not be implicitly folded into one Boolean or three states. Callers may check "at least one
   implementation supports" or consume results per implementation key; if aggregation is truly needed, an `AnyImplementation` or
   `AllImplementations` strategy must be explicitly specified.

   Selection writes the implementation key per query results. Conversion reads that key and executes the corresponding pattern, without calling the provider again,
   nor re-writing a set of dtype, shape, or operand judgments. Conversion uses the selected entry's mapping to write the same execution spec explicitly into
   the AscendC Op. If Capability query inputs change, selection must re-run first.

4. Output

   Valid calls return the corresponding implementation candidate containers. With no registered candidates, a successful empty container is returned, without constructing fake candidates or
   reasons; invalid call parameters, a specified key not belonging to the current Op, an unfrozen registry, or corrupted internal state return `FailureOr` failure and diagnostics.
   Registered candidates missing necessary information keep `Undetermined`, not converted into `Supported` or `Unsupported`.

### 3.2.6 Functional Requirement 6: Providing Legal Candidates to the Strategy Layer

1. Introduction

   This requirement defines only the boundary between Capability and consumers, without designing the concrete algorithms of schedule, ATT, or the memory planner.
   Capability answers "can it", and consumers answer "whether to". This phase specifies only consumers' calling conventions, without modifying these consumers'
   existing implementations; pass boundaries, timing, and behavioral compatibility are designed separately when migration actually starts.

2. Input

   Consumers receive candidates, support states, reasons, and constraints. Graph dependencies, liveness, candidate schedules, costs, and profiling data are maintained by their own modules,
   not written back into Capability.

3. Processing

   - can-fuse hands only candidates allowed by both AFIR semantics and Capability to fusion rules;
   - schedule arranges implementations only among legal candidates;
   - ATT computes costs and benefits only for legal candidates;
   - The memory planner first queries alias capability, then combines use-count, liveness, and benefits to select inplace;
   - The broadcast pass first queries the consumer's inline capability, then decides whether to delete or keep explicit Broadcasts.

4. Output

   Consumers output selection results or skip reasons, without modifying Capability. The schedule search space, ATT cost formulas, the memory planner's benefit model,
   and profiling data formats are outside this design.

### 3.2.7 Functional Requirement 7: Coverage Status and the Single Source of Truth

1. Introduction

   The support matrix reports only coverage status, without carrying Capability database responsibilities. Each status has a unique source.

2. Input and Processing

   | Status or fact | Sole source | Meaning |
   |---|---|---|
   | `declared` | AFIR ODS | The dialect has declared the Op |
   | `bridgeable` | The bridge registry | The migration-period bridge can construct the Op |
   | `lowerable` | The conversion patterns loaded by the current pipeline | Corresponding lowering code exists |
   | dynamic Capability | The corresponding implementation's provider | Availability under the specified target, dtype, shape, and operand conditions |
   | `E2E verified` | The test inventory and CI results | The specified combination has passed end-to-end validation |

   `lowerable` cannot be inferred from `.td` or the bridge registry. Dynamic Capability must carry the query context, and must not be written as a global static column.

3. Output

   The support matrix independently reports the preceding statuses, without providing an ambiguous overall `supported`. The codegen transition period additionally reports `bridgeable`; after full migration,
   bridgeable is not part of the target compilation chain's coverage status.

## 3.3 Non-functional Requirements

### 3.3.1 Maintainability

- AFIR semantic interfaces split by semantic family, without designing a universal Capability interface;
- AscendC providers and corresponding patterns live in adjacent backend code;
- Passes use only the unified query entry, maintaining no Op whitelists;
- Reason codes use stable enums, with diagnostic text generated uniformly;
- The modification points of adding Ops, implementations, or target features are clearly bounded by the "extension flow".

### 3.3.2 Testability

- The Target Profile loader, implementation registry, providers, and query entries can be tested separately;
- Verifiers and traits use textual MLIR + FileCheck;
- Pass tests validate only behavior, without copying providers' dtype/shape conditions;
- The support matrix derives from registration and test results;
- A normal CPU environment covers the test of "generating AscendC C++ without CANN installed".

### 3.3.3 Portability

- AFIR semantics depend on neither AscendC, the CANN Toolkit version, nor device models;
- Target features use enums, bitsets, or typed accessors, without SoC string branches;
- The Profile is delivered with Autofuse MLIR, and source generation does not depend on CANN installation paths;
- Future implementation kinds extend through the public registration protocol, without modifying existing AFIR verifiers.

### 3.3.4 Reliability

- Operand/result subscripts and mask lengths are validated before access;
- Missing information returns `Undetermined`;
- Providers, the registry, and the Target Profile are read-only during pipeline runs;
- Passes must not reuse un-preserved analyses after rewriting IR;
- Candidates are sorted by implementation kind and stable ID, without registration order, addresses, or hash traversal orders.

### 3.3.5 Feature Cross-Impacts

| Scenario | Applicability | Conclusion |
|---|---|---|
| SuperKernel Python | Not applicable | The Python package and interfaces are not modified |
| SuperKernel C++/AOT | Not applicable | `libascendsk.so` or the AOT ABI is not modified |
| Autofuse graph optimization | Partially applicable | This phase defines only the query conventions of can-fuse/scalar/broadcast/inplace consumers, without modifying existing passes |
| Autofuse Codegen/Backend | Applicable | Adds Target, implementation registration, providers, queries, and the official conversion |
| AscendC API / Runtime | Partially applicable | Generated C++ does not call runtime; compiling Kernels still depends on the toolchain |
| Python/C++ mixed binding | Not applicable | pyautofuse and CPython lifecycles are not modified |
| Build and packaging | Applicable | Raw INIs are built into read-only bytes linked into the Target library, without installing standalone Profile files |
| Testing and coverage | Applicable | Adds gtest, lit, negatives, and AscendC E2E |
| Performance and logging | Applicable | Queries are compile-time traversals, adding no default per-Op logs |
| Compatibility | Applicable | The legacy path is kept; MLIR tools gain the Target input |

# 4 Performance

## 4.1 Compilation Duration

The implementation registry indexes by `OperationName`, with a single query's cost being O(1) lookup plus the candidate count. Ordinary provider queries usually traverse only operands and
rank; the resource provider additionally traverses layout arrays and `Expression` nodes. The Target Profile parses once per compilation.

Phase 1 caches no per-Op Capability results. Queries themselves are small, while cross-pass caches easily produce invalidation errors. Only after benchmarks prove obvious
regressions, introduce invalidatable caches through MLIR's `AnalysisManager`; the cache key must include the target fingerprint, registry version, query type,
and related analysis versions.

## 4.2 Execution Performance

Capability queries affect only compile time. Final Kernel performance is decided by the strategy-selected lowering, schedule, inline, and inplace, validated with
ATT and E2E A/B. Integrating the query interface does not automatically enable any optimization.

## 4.3 Memory and Artifact Size

Each compilation holds one Target Profile and implementation registry. Registration entries store type identifiers, factories, mappings, and providers, without creating resident objects per
Operation. Query results use enums, bitsets, `SmallVector`s, and implementation handles, storing no large strings.

The source repository adds only the raw INIs of explicitly supported platforms. The build mechanically generates read-only bytes linked into the tool, without copying the full CANN configuration directory, and without delivering standalone INIs in the
installed state. Phase 1 adds no cross-pass caches, resident runtime memory, or wheel content.

# 5 API Design

## 5.1 Target Input

The MLIR tools plan two mutually exclusive inputs:

```text
--target=<platform name>          # product mode, loading from the built-in Profile
--target-profile=<file>   # development test mode, loading the specified Profile directly
```

When a Target-dependent pipeline starts, specifying both or neither errors; existing tool flows not using Target may specify neither. The production
pipeline receives the equivalent Target selection result, without searching CANN installation directories itself.

## 5.2 Core C++ Interfaces

This section freezes only the calling contracts, not class member layouts, template implementations, CMake wiring, or the concrete files of resource accessors. The concrete implementation is in
`docs/development/2026-08-05-ascend-instruction-registry-and-capability-query-implementation-design.md`.

The public query contract contains three states: `Supported`, `Unsupported`, and `Undetermined`. Results must carry stable reasons and structured constraints;
result objects own their constraints, and consumers may read constraint views only while the result object is alive. Resource queries return additional structured resource requirements, with size fields using
the existing `mlir::afir::Expression`.

### 5.2.1 Implementation Kinds and Registration Entries

The registry entry is the sole binding unit of provider, mapping, pattern registration, and implementation key. This phase's implementation kind is only
`instruction::ImplementationKind::AscendC`; `instruction::ImplementationKind::CCEIntrinsic` and
`instruction::ImplementationKind::PTOISA` reserve enum values only.
The entry's uniqueness, ownership, stable order, and pattern binding are in the development design document.

`instruction::QueryContext` currently contains only the `TargetProfile`, held by the caller, read-only, and valid only during one query. In future schedule or
tiling migrations this type may be extended, but not-yet-existing analysis objects must not be faked into the current interface's dependencies.

### 5.2.2 CapabilityQuery and LoweringQuery

`instruction::CapabilityQuery` is the passes' unified facade, split into two entries of different responsibilities:

- `queryCapability()` serves fusion, graph optimization, schedule, and memory policy, querying an Op's or a concrete implementation's
  generic capabilities such as scalar, broadcast inline, and inplace;
- `queryLowering()` serves lowering selection, querying backend implementation candidates fully convertible in the current pipeline.

The two entries share the frozen registry, provider, typed mapping, and `instruction::QueryContext`. Capability queries do not depend on whether conversion
patterns are loaded; lowering queries return only entries with conversion patterns. Concrete method signatures, request payloads, candidate containers, and error codes are in the
development design document.

`queryCapability()` returns each registered implementation's independent result when no implementation is specified; with a specified implementation, only that implementation's result. It does not implicitly aggregate multiple implementations into one Boolean or three states. Callers needing "any implementation supports" or "all implementations support" must execute the aggregation strategy explicitly.

Invalid call parameters, a specified key mismatching the Op, an unfrozen registry, or corrupted internal state return failure. Valid calls with no registered candidates return a successful
empty container. Providers do not convert `Undetermined` into `Supported`, and queries do not cost-sort for consumers.

## 5.3 Registration Interfaces

The registration function must generate complete entries, validating the binding of source Op, implementation kind/id, mapping, and provider before freezing. Entries participating in lowering
must additionally provide pattern registration; entries serving only generic Capability queries may omit patterns. Concrete entry fields, template
builders, ownership, and pattern wiring are in
`docs/development/2026-08-05-ascend-instruction-registry-and-capability-query-implementation-design.md`.

The conversion pass loads all patterns enabled by the current pipeline at once. Each pattern binds one
`instruction::ImplementationKey` fixedly, and can match only when the
selection attribute is consistent with that key.

## 5.4 Usage Examples

The following examples show how a pass goes from Target initialization to Capability queries. `TargetSelection`, the loader, registry/query,
the official AscendC registration function, the selection helper/pass, conversion preflight, and the first `afir.add -> ascendc.add_l2` pattern are implemented;
the canonical AFIR Attr/Bridge/MemoryAllocate integration belongs to this dialect refactoring and is not yet implemented. The resource query's full layout reading and `Expression` result examples are in
`docs/development/2026-08-05-ascend-instruction-registry-and-capability-query-implementation-design.md`.

The caller is the final implementation selection pass. The input is the current buffer-form AFIR `Operation *`, and the output is the
`instruction::ImplementationKey` written into the IR, or
a diagnosable failure result.

```cpp
// 1. Compilation initialization: product mode specifies only the platform name.
TargetSelection selection =
    TargetSelection::builtinPlatform("Ascend910B1");
FailureOr<TargetProfile> target =
    TargetProfileLoader::load(selection, llvm::errs());
if (failed(target)) {
  return emitTargetDiagnostic(selection);
}

// 2. The same pipeline registers complete entries (pattern registration, mapping, and provider), then freezes the registry.
mlir::ascend::instruction::ImplementationRegistry registry(
    mlirContext);
if (failed(registerAscendCImplementations(registry)) ||
    failed(registry.freeze())) {
  return emitRegistrationDiagnostic();
}

// 3. The pass creates a read-only context for this query. The current context has only target.
mlir::ascend::instruction::CapabilityQuery capabilities(registry);
mlir::ascend::instruction::QueryContext context{*target};

// 4. Graph optimization queries generic capabilities: no concrete backend implementation specified.
CapabilityQueryRequest inplaceRequest{
    CapabilityKind::Inplace, op, std::nullopt,
    InplaceQuery{/* input/result alias pair */}};
FailureOr<mlir::ascend::instruction::Candidates> inplace =
    capabilities.queryCapability(inplaceRequest, context);
if (failed(inplace)) {
  return failure();
}
// The caller continues analyzing lifecycles and benefits from per-implementation results.

// 5. Lowering selection queries the fully convertible implementations.
FailureOr<mlir::ascend::instruction::Candidates> candidates =
    capabilities.queryLowering(op, context);
if (failed(candidates)) {
  return failure();  // Invalid call parameters; the query entry already produced diagnostics.
}

// The provider returns supported/unsupported/undetermined and reasons.
if (candidates->getSupported().empty()) {
  return skipOrFailAccordingToPassPolicy(op, candidates->getAll());
}

// 6. Single candidates are selected directly; multiple candidates are selected by an explicit policy, then the result is written into the IR.
FailureOr<mlir::ascend::instruction::ImplementationKey> selected =
    selectImplementation(op, *candidates, context, selectionPolicy);
if (failed(selected)) {
  return emitImplementationDiagnostic(op);
}
return setSelectedImplementation(op, *selected);
```

The normal path is "load the target → register implementations → query candidates → strategy selection → write the selection attribute". The later conversion pass executes the corresponding
patterns per the attribute. If the Profile is missing, registration incomplete, or parameters invalid,
initialization or queries fail directly; if the API explicitly does not support, Capability returns the reason, required lowering fails at selection, and optional optimizations skip; if information is
insufficient, `Undetermined` is returned, and strategies must not treat it as support.

`instruction::QueryContext` is held by the caller, neither saved nor owned by `instruction::CapabilityQuery`. In future schedule or tiling migrations,
only this context type is extended with optional read-only fields; the query methods' and providers' parameter lists stay unchanged. New fields must have clear
lifecycles and ownership, and must not be replaced by mutable global objects. They enter queries only when schedule/tiling affects Capability legality; if they
affect only benefit comparison, they continue being used by ATT or the schedule cost model.

The development test mode replaces step 1 with `--target-profile=<file>`, with the remaining steps unchanged. `--target` and `--target-profile` cannot be used simultaneously.

## 5.5 scalar operand Position Example

`Commutative` means AFIR semantics allow exchanging inputs; which scalar positions the backend supports is another matter.

If a non-commutative Op's AscendC API supports both `(tensor, scalar)` and `(scalar, tensor)`, two mapping candidates can be registered:

```text
TensorScalar: operand 0 -> tensor, operand 1 -> scalar, scalarOperands = {1}
ScalarTensor: operand 0 -> scalar, operand 1 -> tensor, scalarOperands = {0}
```

If both positions' overloads, mappings, and constraints are fully identical, they may also merge into one candidate with `scalarOperands = {0, 1}`. The whole process
keeps the `operand0 op operand1` order, adds no `Commutative`, and does not exchange inputs. all-scalar is allowed only when the provider explicitly supports it.

## 5.6 API Checklist

| Check item | Involved | Description |
|---|---|---|
| API review | Yes | Target input, registration protocol, result types, and query interfaces are all new MLIR internal interfaces |
| Documentation update | Yes | This document defines responsibilities, default behaviors, and the extension flow |
| External ABI/API | No | The public C++/Python ABI is not modified; MLIR tools add internal Target options |
| Error diagnostics | Yes | Invalid calls return failure; non-support returns stable reason codes |
| Independent API tests | Yes | Covering Target, registration, queries, missing implementations, and multi-compilation contexts |

# 6 Software Design

## 6.1 Planned Directory Structure

The following is the logical directory, not meaning this phase creates all files at once. The public registration protocol is used jointly by Target, schedule, ATT, and conversion,
so it lives in `target/Ascend/Capability`, not in any conversion path. AscendC APIs, CCE Intrinsic, and PTO-ISA
are parallel instruction implementation paths, each owning providers, typed mappings, and conversion patterns.

```text
autofuse/mlir/
├── dialect/AFIR/
│   ├── IR/                         # ODS, verifiers, backend-neutral traits/interfaces
│   └── Transforms/                 # generic analyses and transforms
├── target/Ascend/
│   ├── Profiles/                   # supported platforms' CANN raw INIs and the source manifest
│   ├── AscendTargetProfile.*       # the read-only target model
│   ├── TargetProfileLoader.*       # built-in/explicit Profile loading and validation
│   └── Capability/                 # the public registration protocol, query results, registry, and unified query entry
├── conversion/AFIRToAscendC/
│   ├── Capability/                 # AscendC API providers and typed mappings
│   ├── Patterns/                   # AFIR -> AscendC conversion patterns
│   └── RegisterAscendCImplementations.*
│                                    # binding provider, mapping, and pattern registration
├── conversion/AFIRToCCEIntrinsic/  # long-term: created only when supporting direct AFIR lowering
│   ├── Capability/                 # CCE Intrinsic providers and typed mappings
│   ├── Patterns/                   # AFIR -> CCE Intrinsic conversion patterns
│   └── RegisterCCEIntrinsicImplementations.*
├── conversion/AFIRToPTOISA/        # long-term: created only when supporting direct AFIR lowering
│   ├── Capability/
│   ├── Patterns/
│   └── RegisterPTOISAImplementations.*
├── tools/af-opt/                   # Target input and pipeline assembly
└── test/
    ├── ut/target/                  # Profile loader/target model UTs
    ├── ut/conversion/              # registry/provider/query UTs
    └── lit/                        # verifier, pass, and lowering tests
```

At build time, the manifest and raw INIs mechanically generate read-only byte arrays and the platform index, linked into the Target library. The generation step parses no fields and maintains no
second Profile format. Delivered tools depend on no standalone INI or installation path; the generated source, object files, and Kernel binaries likewise carry no Profile.

## 6.2 Capability Ownership Matrix

| Fact | Sole definer | Main consumers | Missing behavior |
|---|---|---|---|
| operand/result semantic roles | AFIR ODS/semantic interfaces | Generic analyses, schedule | Semantics not claimed |
| Always-true shape/type legality | ODS + `verify()` | All stages | verifier failure |
| bridge constructibility | The bridge registry | The codegen transition path | bridge failure |
| Hardware resources and features | The Ascend Target Profile | schedule, ATT, providers | Initialization failure or feature unavailable |
| Memory/Compute object existence | The Ascend Target Profile's unified query interface | schedule, memory planner, provider | Specification query failure means the object does not exist; field `nullopt` means the specification is unknown |
| `MemorySpace` fixed owner | The Target module's `getMemoryOwner()` | schedule, memory planner | GM/L2 have no owner, and the rest are fixed per enum semantics |
| Compute access rights | The Ascend Target Profile's `ComputeAccess` | schedule, memory planner | Undeclared means not directly accessible |
| Buffer direct transfer capability and its pipeline | The Ascend Target Profile's `TransferEdge` | memory planner, provider, ATT | Undeclared means no direct connection; when edges exist, read `MTE1/MTE2/MTE3/Fixpipe` and the optional rate |
| Multi-hop transfer paths and cost selection | memory planner, ATT Cost Model | schedule, conversion | No legal path or strategy failure |
| SIMD/SIMT and MemoryBased/RegBased combinations | The Ascend Target Profile's execution spec query | provider | unavailable or undetermined |
| Whether lowering exists | The current pipeline's conversion registration | query, conversion, the support matrix | Empty candidates |
| The AFIR-to-API parameter mapping | The implementation registration entry's typed mapping | provider, conversion | Registration failure |
| The AFIR Op's selected backend implementation | The `ascend.implementation` kind and stable ID | selection, conversion | Failure on missing attributes, unknown kind, or unknown ID |
| Execution unit, execution model, and instruction form | AscendC Op attributes | conversion, emitter | Failure on illegal combinations or missing attributes |
| Dynamic constraints like scalar/inline/inplace | The corresponding AscendC API provider | passes, conversion | unsupported |
| Resource requirements | The corresponding implementation provider, with sizes computed using AFIR `Expression` | schedule, ATT, memory planner | `undetermined` on missing attributes or unconstructable expressions |
| The Profile-to-PyAsc memory mapping | The Profile-to-PyAsc adapter | conversion | Failure when the memory enum cannot be mapped |
| Kernel compilation target | The canonicalized Target selection and the existing `ascendc_compile.py` | `bisheng` Kernel compilation | Failure when `soc_version` mismatches the Profile device identity |
| Cost and benefit | ATT/schedule/memory policy | Strategy selection | Handled per policy |
| API names, overloads, and headers | The AscendC Op translator/emitter | emission | translation failure |
| E2E status | Tests and CI | Support reporting | Not verified |

## 6.3 Normal Flow

```text
Parse the Target input and load the Ascend Target Profile
  -> Register and freeze the Ascend instruction implementation registry
  -> AFIR verifier and semantic analysis
  -> Consumers query the current Op's candidate implementations
  -> Providers return states, reasons, constraints, and (for resource queries) structured resource requirements
  -> Strategies select among legal candidates
  -> selection writes only ascend.implementation's kind and stable ID
  -> conversion reads the selection attribute and writes the mapping's execution spec into AscendC dialect Ops
  -> translation/emission reads only the AscendC IR
```

The Target Profile, registry, and providers are read-only during pipeline runs. Different compilation tasks construct independent objects, may use different targets and
implementation sets, and share no mutable global state.

## 6.4 Relationships with Existing Mechanisms

### 6.4.1 `AFIR_BRIDGE_OPERATION_REGISTRY`

- Serves only the migration-period `ScheduledResult -> AFIR` typed construction;
- Adds no scalar, inplace, inline, dtype, target, or API fields;
- The target compilation chain starts from AFIR graph construction, and Capability queries do not depend on bridgeable status.

### 6.4.2 conversion patterns

- Whether an AFIR Op has AscendC lowering is decided by whether this pipeline loaded the corresponding conversion pattern;
- The typed registration function integrates pattern, mapping, provider, and implementation identifier simultaneously;
- selection calls the provider, and patterns execute per the selection attribute, without copying dtype/rank conditions;
- The queue demo TypeSwitch does not count toward official lowerability.

### 6.4.3 The Support Matrix

- Reports declared, migration-period bridgeable, lowerable, dynamic Capability, and E2E verified separately;
- Dynamic results must carry target, dtype, shape, and operand fixtures;
- UTs check that implementation identifiers do not duplicate and every registration entry has pattern, mapping, and provider;
- No whole-backend Op string master table is maintained.

### 6.4.4 ATT Cost Model

- The Target Profile provides cores, capacities, access rights, direct transfer edges, and optional rates on edges;
- Providers provide legal implementations and resource requirements;
- The ATT Cost Model computes startup overhead, overlap, cycles, and benefits;
- Capability stores no performance estimates, and ATT must not select illegal implementations as low-cost candidates.

## 6.5 Extension Flow

### 6.5.1 Adding an AFIR Op

1. Define inherent semantics, types/attrs, and the verifier in ODS;
2. Add a bridge mapping only when the codegen transition path needs it;
3. When AscendC lowering is needed, add one complete registration entry: pattern, mapping, provider;
4. Add provider/query UTs and lowering lit; add E2E after meeting delivery requirements;
5. Derive the support matrix from registration and test results.

### 6.5.2 Adding an AscendC API Implementation

1. Define the pattern, the typed mapping containing the execution spec, and the provider in the `AFIRToAscendC` backend;
2. Integrate into this pipeline through the single registration function;
3. The provider queries whether the Target Profile supports the mapping's execution spec, then declares the API's actually supported dtype, shape, scalar, inline,
   inplace, and resource constraints;
4. conversion writes the same execution spec into the AscendC IR;
5. Add registration completeness, capability query, attribute validation, and lowering tests;
6. Do not modify AFIR ODS, the bridge registry, or the Target Profile schema unless new real semantics or hardware facts appear.

### 6.5.3 Adding a Hardware Capability Field

1. First confirm that at least one schedule, ATT, resource analysis, or provider genuinely needs that device fact;
2. Confirm the raw Profile contains that field, with the loader completing parsing, range, and unit validation;
3. Consumers read typed features, without branching by platform names or fingerprints;
4. Add consistency and negative tests for at least two target fixtures;
5. Do not modify AFIR ODS, the bridge registry, or the conversion pattern set.

When adding transfer capability, the loader/schema adapter maps confirmed intrinsics into `TransferEdge`s. Rate fields may only supplement existing edges'
`bytesPerCycle`, not create edges. Consumers query only resources, access rights, and direct edges, and must not maintain `NpuArch`, A2/A3, A5, intrinsic
names, or concrete SoC judgments. Multi-hop path search stays in the memory planner, not added to Target Profile interfaces.

When adding architecture-level execution forms, the Target module's unique execution capability rules and full combination tests must be extended. Platform name judgments are not added in providers.

### 6.5.4 Enabling CCE Intrinsic or PTO-ISA

This phase only reserves `instruction::ImplementationKind::CCEIntrinsic` and
`instruction::ImplementationKind::PTOISA` in the public enum, creating no directories, registering no candidates, and executing no lowering.

Only when the compilation chain needs to directly execute `AFIR -> CCE Intrinsic dialect` is `AFIRToCCEIntrinsic` created. That path is parallel to
`AFIRToAscendC`, independently providing:

1. The CCE Intrinsic capability provider;
2. The typed mapping from AFIR operands to intrinsic parameters;
3. `AFIR -> CCE Intrinsic` conversion patterns;
4. The registration function binding provider, mapping, and pattern registration to the same implementation identifier;
5. The corresponding backend IR's verifier, translation/emission, and tests.

The same AFIR Op can register both AscendC API and CCE Intrinsic candidates. The public query entry distinguishes candidates by
`instruction::ImplementationKind + instruction::ImplementationId`, with selection writing the selected
`instruction::ImplementationKey` into the attribute; conversion allows only
the pattern bound to that key to match. The AscendC provider judges only AscendC API availability, without checking underlying CCE Intrinsics; the direct intrinsic path's
constraints are defined separately by the CCE Intrinsic provider.

If CCE Intrinsic is only an internal implementation detail of the AscendC API and the AFIR pipeline cannot select it directly, then
`AFIRToCCEIntrinsic` is not created, and intrinsic candidates are not exposed to the public registry. PTO-ISA extends under the same conditions and boundaries.

## 6.6 Capability Infrastructure Implementation Phases

P0-P1 common infrastructure and Profile delivery audits are complete: source, applicable licenses, and per-file
SHA-256 of the 38 canonical INIs are recorded, with UTs checking list completeness and file contents. D2 has integrated the first official compute lowering.

### 6.6.1 P0: Freeze Facts and Gates

- Keep the legacy interface inventory and call anchors in the appendix;
- Completed per-file checksums, redistribution license audits, and first-batch supported platform records of built-in Profiles;
- Inventoried AscendC structured metadata, distinguishing generatable fields and hand-written combination constraints;
- Established the registration completeness and support matrix consistency test framework;
- Legacy path behavior unchanged.

### 6.6.2 P1: Establish Common Infrastructure (completed)

- Implemented the minimal Target Profile loader/adapter;
- Implemented result types, the Ascend instruction implementation registry, the provider protocol, and the unified query entry;
- Validated owning results, the registry, and lowering queries with mock providers; real lowering integrates after official compute Op patterns appear;
- Covered unknown targets, invalid Profiles, incomplete registration, different dtypes/shapes, and multiple compilation contexts.

### 6.6.3 P2: Cover Representative Capability Scenarios

- Completed one official `afir.add -> ascendc.add_l2` lowering, validating the registry, provider, selection, and conversion vertical chain;
- Completed Add mapping's execution spec and AscendC execution attribute explicitization;
- Covered one operand-position-dependent scalar scenario;
- Covered one explicit broadcast or consumer inline scenario;
- Covered one inplace scenario where the backend allows aliasing;
- Concrete Ops are selected per official pattern and emission completeness; the infrastructure does not depend on Op names.
- The resource query constructs static or dynamic `Expression`s from AFIR tensor/layout attributes, without depending on the not-yet-migrated schedule/tiling context.

### 6.6.4 P3: Solidify Consumer Usage Conventions (not migrated this phase)

- Provide query examples and failure handling conventions for can-fuse, schedule, ATT, the memory planner, and broadcast passes;
- Clarify that these consumers can only consume Capability results, and must not copy providers' dtype, shape, operand, or target judgments;
- This phase modifies no legacy consumers, MLIR consumers, or pass timing;
- When truly migrating a consumer later, create a separate development design document explaining pass boundaries, timing, graph rewrite equivalence, compatibility strategy, and A/B validation.

### 6.6.5 P4: Later Extension and Retirement Boundaries (not implemented for now)

- Extend other Ops by actual callers and E2E priority;
- Delete only when legacy methods are confirmed to have no production callers and the legacy stage has retired;
- Legacy interfaces without implementations or callers are not mechanically migrated;
- Finally delete the API name/string factory path.

## 6.7 Error Handling

### 6.7.1 System Errors

Unregistered built-in platforms, built-in resource generation errors, external Profile file read failures, Profile parsing failures, illegal required fields, registry freeze failures, and
MLIR context initialization failures are all reported before Target-dependent pipelines start.
The Target Profile, registry, and providers hold no runtime handles or cross-SO resources, calling no backend/runtime during destruction.

### 6.7.2 API Errors

- A Target-dependent pipeline without a Target, with both Targets specified, or with an unknown platform: initialization failure;
- Empty Ops, out-of-range subscripts, wrong mask lengths: diagnose and return failure;
- Registration entries missing pattern, mapping, provider, or with duplicate identifiers: registry freeze fails;
- Valid queries with non-support: return reason codes, without printing high-frequency default logs;
- Missing required context: return `Undetermined` with the corresponding reason;
- Required lowering with no supported candidates: selection failure;
- Optional optimizations unsupported: skip the optimization, with reasons viewable via debug remarks.

# 7 Security Check

- No passwords, tokens, accounts, public network addresses, domains, emails, or sensitive large arrays are added;
- Platform names are used only at built-in Profile query and loader boundaries; passes/providers do not hard-code chip models;
- operand/result indexes, mask lengths, and Profile values are validated before use;
- Later resource byte computations use checked arithmetic, preventing overflow and division by 0;
- The Target Profile, registry, and providers hold no runtime, stream, event, or file borrowed resources;
- Graph rewrites must keep both data and control edge equivalence;
- Registration and candidate traversal do not depend on `unordered_map` order or object addresses;
- No per-Op default-on logs are added;
- The Target module's internal C++ interfaces and struct layouts migrate in-repo callers in sync, without modifying external Python/C++ APIs or shared library ABIs;
- No global or static singletons calling across SOs during destruction are used.

Conclusion: the architecture does not touch any coding red line. Later implementations' graph rewrites, resource computations, Profile parsers, and built-in resource generation need per-item re-review against this section.

# 8 Compatibility Check

- legacy ASCIR optimize, ATT, and codegen stay as-is during migration;
- `FusedScheduledResult`, `CodegenResult`, Python bindings, and the public C++ ABI are unchanged;
- AFIR textual IR stores no AscendC API names or Capability Booleans;
- No registered implementations return empty candidates; registered providers explicitly rejecting return unsupported. Neither case may generate illegal Kernels;
- The `AFIRToAscendCQueue` demo is not a fallback;
- `af-opt`, production pipelines, and tests call the same implementation registration function;
- A normal CPU environment without CANN installed can still generate AscendC C++; Kernel binary compilation and device execution continue using the existing toolchain;
- Built-in Profile changes must trigger incremental rebuilds; delivered tools can run after leaving the source INIs, covering offline builds and `--no-autofuse`.

# 9 Test Design

## 9.1 Test Boundary

Test inputs include legal/illegal platform names, built-in/explicit Profiles, AFIR Ops, operand masks/indexes, static/dynamic shapes, different dtypes,
with/without implementation registration, multiple candidates, tensor/layout Expressions, alias pairs, and multiple `MLIRContext`s. schedule/tiling contexts belong to future
consumer migration tests, not this phase's infrastructure inputs.

Validation outputs include candidate states, reasons, constraints, diagnostics, consumer usage contracts, registered patterns, AscendC IR, generated source, and device or
simulator numerics. This phase validates calling conventions with mock consumers, without migrating existing consumer passes.

## 9.2 Test Case Design

| Category | Key test item | Method | Type |
|---|---|---|---|
| Target Profile | Load built-in raw Profiles by platform name, checking fields, units, and fingerprints | loader fixture | UT/gtest |
| Existence and specifications | Failing when core counts are missing; removing corresponding resources when cores are 0; keeping objects and returning `nullopt` when specifications are missing | synthetic Profile fixture | UT/gtest |
| Hardware resource graph | `MemorySpace` fixed owners, compute unit read/write rights, and direct transfer edges correctly constructed | Profile/loader fixture | UT/gtest |
| Unified execution query | `getExecutionSupport()` returns unavailable when the Vector Core does not exist, with providers not re-checking core counts | Profile/provider fixture | UT/gtest |
| Transfer closed world | Failing when the intrinsic map section is missing, edges not referencing non-existent resources, and baseline GM↔UB created only when resources and Vector exist | synthetic Profile fixture | UT/gtest |
| Transfer pipelines | `Intrinsic_data_move_*` mapping to `MTE1/MTE2/MTE3` respectively, and `Intrinsic_fix_pipe_*` mapping to `Fixpipe` | synthetic Profile fixture, checking `TransferEdge.engine` | UT/gtest |
| Cross-unit memory access | A2/A3 has only L0C→GM→UB, while A5 additionally has the L0C→UB direct connection | built-in Profile fixture | UT/gtest |
| Rate negative | Rates only annotate declared edges, and cannot create the L0C→UB direct connection | synthetic Profile fixture | UT/gtest |
| Target exceptions | Unknown platforms, conflicting inputs, missing/illegal/contradictory fields | Check initialization failures | UT/gtest/lit |
| No-CANN source generation | Completing AFIR to AscendC C++ in a normal CPU environment | Isolating CANN installation paths | ST/E2E |
| Profile delivery | Tools loading built-in platforms after leaving source INIs, with complete license and checksum information | package test + OAT | ST |
| Registration gate | Missing pattern/mapping/provider, duplicate identifiers, post-freeze modification | registry fixture | UT/gtest |
| lowering query | No candidates, one candidate, multiple candidates, and target conditions | query fixture | UT/gtest |
| resource query | Reading layout, repeats, strides, vectorized_strides, space, binding, size/alignment, and lifetime from SSA-position-aligned `TensorDescAttr`/`BufferDescAttr` and `afir.workspace_plan`, constructing static and dynamic `Expression`s; validating failure on conflicts with TilingData symbols | provider/query fixture | UT/gtest/lit |
| Query result lifecycle | Provider temporary constraints, CapabilitySupport copy/move, reading after candidate freezing, and concurrent read-only access | owning result fixture | UT/gtest |
| scalar | Operand positions, all-scalar, two mappings of non-commutative Ops | provider/query fixture | UT/gtest |
| broadcast usage contract | Pattern support/non-support, dynamic dims and stride negatives | analysis + mock consumer | UT/gtest/lit |
| inplace usage contract | alias capability separated from use-count/liveness policy | query + mock memory policy | UT/gtest/lit |
| AFIR semantics | elementwise/commutative, Broadcast/Reduction verifier | textual IR + FileCheck | UT/lit |
| conversion | Provider conditions consistent with pattern behavior for the current Op | conversion lit | UT/lit |
| Support matrix | Registration entries, patterns, providers, lit, and E2E status consistent | derived matrix check | UT/gtest |
| ATT | Illegal candidates not entering cost; the same legal capability may have different costs | mock cost model | UT/gtest |
| Multi-compilation tasks | Different targets and registration sets not affecting each other | multi-context fixture | UT/gtest |
| Concurrency and determinism | Parallel read-only queries, with repeated runs giving the same reasons and IR | stress/hash | UT/gtest |
| E2E | The three scenarios of elementwise/scalar, broadcast-related, and inplace | Source, numerics, and device/simulator | ST/E2E |
| Performance | Query counts, compilation duration, peak memory | benchmark | Benchmark |
| Compatibility | MLIR off/compare, legacy behavior unchanged | Existing Autofuse E2E | ST/E2E |

Negative cases cover at least:

- scalars appearing at positions the implementation does not support;
- Non-commutative Ops not gaining support by exchanging operands;
- all-scalar combinations not declared supported;
- broadcast axes, strides, or dynamic conditions unsatisfied;
- Other capabilities not letting conversion continue when the Op has no official pattern;
- One candidate of the same Op rejected while another candidate is available;
- Analyses not preserved after IR rewrites must not be reused.

## 9.3 Test Commands

The current baseline command is:

```bash
AF_CANN_VOLUME=cann-volume \
bash autofuse/mlir/scripts/enter_dev_container.sh -- \
bash scripts/test/run_autofuse_test.sh -u -m mlir -j 8
```

`check-ascend-target-profile`, `check-afir-capability`, the Target CLI LIT, selection/conversion preflight,
AscendC execution attribute validation, the official `afir.add -> ascendc.add_l2` conversion, and corresponding LIT tests are provided. The no-CANN source generation ST and device E2E remain to be supplemented.

# 10 Acceptance Criteria

- The AFIR dialect does not depend on the AscendC backend;
- The Target Profile is the sole source of hardware facts, with passes not judging by SoC strings;
- Specification queries uniformly distinguish "the object does not exist" from "the object exists but the specification is unknown", with consumers not repeatedly combining existence and field validity judgments;
- `getExecutionSupport()` includes compute unit existence internally, and providers maintain no second core judgment;
- The transfer graph uses closed-world semantics, with Fixpipe expressed only by concrete transfer edges and no independent Feature Boolean;
- Cube/Vector independent topology, `MemorySpace` fixed owners, compute access rights, and direct transfer edges are modeled separately; consumers parse no INIs or platform models;
- The Target Profile does no multi-hop path search; A2/A3's L0C→GM→UB and A5's L0C→UB are selected by the memory planner based on the same graph;
- Ordinary users specify only platform names, and a normal CPU environment generates AscendC C++ without CANN;
- The bridge registry stores only bridge mappings;
- Whether this pipeline loaded conversion patterns decides whether lowering exists;
- Every implementation integrates pattern, mapping, and provider from the same registration point;
- The resource query can construct owning implementation-specific scratch `Expression`s from AFIR tensor/layout attributes;
- AFIR Core defines no AscendC `tmp_buffers` attribute; scratch is described by providers and materialized by the backend materializer;
- Kernel Workspace and Op-level scratch stay type-distinct in `ResourceRequirements`, but finally land separately in `afir.workspace_plan` or the corresponding
  Op's `BufferDescAttr`, without introducing a third resource attribute set;
- The AscendC API provider is the sole source of current dynamic Op Capability;
- CCE Intrinsic and PTO-ISA only reserve implementation kinds this phase;
- The provider/query protocols and fixtures of the three capability categories of scalar, broadcast-related, and inplace are working; legacy consumer migration is outside this file;
- Capability is separated from ATT/schedule/memory policy;
- `IsNodeValid` is split into the verifier and dynamic legality, with no context-free Boolean kept;
- API names, call classes, and headers do not enter AFIR Capability;
- Missing registered implementations return empty candidates with required lowering failing, and incomplete registration fails initialization;
- Multi-compilation tasks and parallel queries have no mutable global state, with deterministic results;
- interface/query UTs, pass lit tests, negatives, and the support matrix gate pass; CANN source generation, Kernel compilation, and device E2E are recorded separately as unfinished gates;
- External Python/C++ APIs, ABIs, and legacy paths stay compatible.

## 10.1 Design Document Check Results

- [x] Cross-feature impacts: checked SuperKernel, Autofuse optimize/codegen, AscendC/runtime, Python/C++, build delivery,
  testing, performance, and compatibility. Impacts concentrate in the Autofuse MLIR target/capability/backend and built-in Profile generation.
- [x] Coding red lines: input indexes, integers/resources, ABI/API, graph rewrite determinism, runtime lifecycles, logs, and global object constraints have been checked.
- [x] Test design: Target Profile, registration/query, pass/lowering, negatives, multi-compilation tasks, and determinism are covered; the three capability categories' provider/query fixtures are covered, with CANN source and device E2E still to be supplemented.
- [x] Performance evaluation: the Target Profile loads once per compilation, with queries being O(1) indexing plus O(candidate count × (operand count + rank));
  Phase 1 uses no cross-pass caches or per-Op runtime queries.
- [x] Contribution conventions: this requirement is new internal architecture; link a Requirement Issue before implementation, with commit messages using
  `<type>: <short description>`.

## 10.2 Development Admission Conclusion

The architecture responsibilities, query contexts, result ownership, implementation registration, and the binding of selection attributes with conversion patterns are closed. Capability infrastructure
D0-D2 is complete, including owning query results, the registry, the lowering provider/query protocol, the selection attribute/helper/pass, conversion
preflight, `populateEnabledPatterns`, and the first official `afir.add -> ascendc.add_l2` compute pattern. The canonical AFIR
`TensorDescAttr`/`BufferDescAttr`, ScheduleToAfir Bridge, `AFIRMemoryAllocatePass` two-phase transformation, and official pipeline wiring belong to
this AFIR dialect refactoring and are not yet implemented; after the three documents are unified they serve as that implementation's development baseline.

Profile delivery audits and the execution model protocol are complete. The following items block later product integration separately:

- Source generation and device E2E: validating that the emitter only reads AscendC IR attributes and generates expected code;
- Product Kernel compilation: passing the same canonicalized Target selection to the existing `soc_version` entry, validating consistency before calling `bisheng`.

# 11 Appendix A: The Legacy ASCIR Capability Inventory

## 11.1 Platform Version Relationships

The legacy base classes split into V1 and V2: V1 serves A2/A3, and V2 serves A5. The new architecture does not migrate into two Capability base classes. Platform differences are expressed by
the Ascend Target Profile's typed features, the AscendC API provider's target conditions, and implementation candidates.

A5-exclusive VF programming is called RegBased in the new document; the legacy `IsVectorFunctionSupported` and `GetMicro*` belong to this path, not ordinary
Vector capability. SIMT is likewise A5-exclusive, but is a different implementation approach from RegBased. A2/A3 support neither RegBased nor SIMT.

## 11.2 The Legacy Method Inventory

The legacy base classes are in `inc/graph_metadef/graph/ascendc_ir/ascir_registry.h`, with V2 extensions in
`v35/ascir/ascir_codegen_v2.h`. Per-Op implementations are in `ascir/generator/v1_ascir_codegen_impl.h` and
`v35/ascir/generator/v2_ascir_codegen_impl.h`.

The V1/V2 numbers in the table below come from textual statistics of the two implementation headers, serving only to illustrate interface scale and duplication, not meaning every override has independent semantics.

| Legacy method | Default behavior | V1/V2 definition counts | Main consumption stage | Semantics mixed in the legacy interface | New ownership |
|---|---|---:|---|---|---|
| `CalcTmpBufSize` | empty | 48/76 | buffer allocation, codegen | backend resource requirements | The implementation provider's `queryResource`; reading repeats, strides, vectorized_strides, size/alignment, and lifetime scope from canonical `TensorDescAttr`/`BufferDescAttr`, returning resource requirements with `mlir::afir::Expression` |
| `GetApiTilingTypeName` | empty | 2/1 | ATT, tiling, emission | tiling schema/API name | typed tiling schema and emission |
| `GetInstNum` | 0 | 0/0 | V2 partition/cost | instruction estimation placeholder | Enters the cost model when real consumers appear |
| `GetApiCallName` | empty | 70/136 | API factory, codegen | emitter class selection | typed backend Ops |
| `GetApiName` | empty | 70/140 | API factory, codegen | API spelling | translator/emitter |
| `LoadApiHeaderFiles` | empty | 54/84 | source assembly | header/source injection | translator/emitter |
| `IncludeApiHeaderFiles` | empty | 70/110 | source assembly | include selection | translator/emitter |
| `IsVectorFunctionSupported` | false | 0/21 | V2 partition/scalar | A5 RegBased support | AscendC implementation capability |
| `GetMicroApiCallName` | empty | 0/25 | A5 RegBased codegen | RegBased emitter class selection | typed backend Ops |
| `GetMicroApiName` | empty | 0/27 | A5 RegBased codegen | RegBased API names | typed implementation + emitter |
| `GetMicroInstNum` | 1 | 0/0 | No production callers found | RegBased instruction estimation placeholder | Enters the cost model on demand |
| `IsSimtScalarSupported` | false | 0/35 | schedule/codegen | A5 SIMT + dtype/arity | AscendC SIMT implementation capability |
| `GenerateSimtScalarExpr` | failed | 0/34 | codegen | SIMT string generation | typed SIMT Ops/conversion + emitter |
| `IsScalarInputSupported` | false | 20/10 | scalar optimization | operand positions and combinations | scalar query |
| `IsScalarInputSupportedIfExchangeInputs` | false | 8/6 | scalar optimization | backend positions + exchange strategy | scalar query + AFIR `Commutative` + policy |
| `IsInplaceSupported` | false | 19/20 | buffer allocation | backend alias feasibility | inplace query; liveness left to the memory planner |
| `IsBrcInlineSupported` | false | 6/7 | broadcast/ATT/codegen | consumer backend whitelist | broadcast analysis + consumer provider |
| `GetConversionDtype` | original dtype | 0/53 | dtype consistency | backend legalization | TypeConverter/lowering plan |
| `IsNodeValid` | true | 58/125 | codegen graph check | structure, type, backend, and context mixed | verifier + dynamic capability/legality |

`AscIrAtt`'s `GetApiPerf` and `GetAscendCApiPerfTable` belong to the ATT Cost Model, not hard Capability.

## 11.3 Legacy Call Chain Anchors

| Capability family | Main callers | Stage conclusion |
|---|---|---|
| scalar | `optimize/graph_pass/scalar_broadcast_optimization.cpp` | optimize/can-transform |
| broadcast inline | V1/V2 brc templates, ATT `ExeTimePassManager`, `BinaryApiCall::Init` | legality, ATT, and codegen duplicate judgments |
| inplace | `optimize/buffer_allocate/buf_que_allocator.cpp` | memory planning + policy |
| node validity | `codegen/codegen_graph_check.cpp` | Mixed validation that is too late |
| dtype conversion | `optimize/graph_completeness/dtype_consistency.cpp` | Legalization before lowering |
| temporary buffer | `BufQueAllocator::GetAndSetNodeTempBuffer` | resource/memory planning |
| RegBased/SIMT | The V2 partitioner, indirect-load candidates, SIMT emitters | schedule/can-fuse + codegen |
| API name/header | API factories, kernel source assembly | emission |
| ATT performance | model info/perf expressions | cost/profitability |

# 12 Appendix B: Legacy Interface Migration Examples

## 12.1 `IsScalarInputSupported`

The legacy interface returns only Booleans, unable to fully express operand positions, all-scalar combinations, dtype, shape, and target.

The new architecture has `ScalarInputQuery` carrying the complete operand mask; the AscendC API provider returns the support state, reason, and constraints. Whether to exchange operands
is decided by AFIR `Commutative` semantics and pass policy. Non-commutative Ops express themselves with two mapping candidates even when the backend supports scalars at both positions, without exchanging inputs.

## 12.2 `IsBrcInlineSupported`

The legacy implementation scattered per-Op Booleans, broadcast scene analysis, ATT, and codegen judgments across places.

The new architecture has `BroadcastPatternAnalysis` uniformly computing operands, axes, strides, and dynamic conditions; the consumer's AscendC provider judges
whether the pattern is legal; the broadcast pass and ATT separately decide whether to adopt it and its cost.

## 12.3 `IsInplaceSupported`

The legacy implementation returned a backend Boolean, with the allocator additionally appending reference counts, dtype, and lifecycle judgments.

The new architecture has the provider return the allowed input/result alias pairs and backend constraints; the memory planner then combines use-count, liveness,
buffer sizes, and benefits to decide whether to use inplace. AFIR Ops keep functional semantics.

## 12.4 `IsNodeValid`

The legacy method mixed multiple kinds of checks. The new architecture splits into:

- Always-true structure, type, and shape entering the ODS verifier or `verify()`;
- AscendC dtype, rank, shape, and target restrictions entering the corresponding provider;
- schedule/tiling conditions entering context-carrying queries;
- selection selecting implementations using the current Op's query results, and conversion executing per the selection attribute;
- No context-free `isNodeValid()` Boolean is kept.

## 12.5 `GetApiName` / `GetApiCallName`

Legacy codegen selected emitters and assembled APIs through string factories. The new architecture has conversion patterns construct typed AscendC Ops,
with translator/emitters deciding API names, overloads, template parameters, and includes. Early stages hold only
`instruction::ImplementationKey`, without querying API name strings.
