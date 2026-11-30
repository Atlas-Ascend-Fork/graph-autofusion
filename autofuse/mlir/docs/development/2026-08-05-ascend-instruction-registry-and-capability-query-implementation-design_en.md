# Development Scheme of the Ascend Instruction Capability and AFIR Lowering

> Status: The D0-D2 common infrastructure, Target CLI wiring, and the first official AscendC compute lowering are complete; the canonical AFIR Attr/Bridge/MemoryAllocate
> integration belongs to the 2026-08-13 AFIR dialect refactoring, and CANN source generation, Kernel compilation, and device E2E are still accepted separately
> Date: 2026-08-09
> Final review: 2026-08-14
> Owning architecture: [AFIR Op Capability Architecture Design](../design/2026-08-05-afir-op-capability-architecture-design_en.md)

# 1 Introduction

## 1.1 Purpose

This document defines the development scheme of the AFIR Op Capability, Ascend implementation selection, and standard MLIR conversion. It focuses on two problems:

- How implementations such as AscendC APIs register and provide capability queries;
- How to select implementations on buffer-form AFIR and ensure that conversion executes only the selected patterns.

## 1.2 Scope

This phase's design includes:

- Ascend instruction implementation registration, the capability provider, and unified queries;
- Implementation selection attributes on buffer-form AFIR;
- The wiring of standard conversion patterns from AFIR to AscendC;
- The scalar, broadcast inline, inplace, and resource query interfaces;
- The UT, LIT, and later E2E verification schemes.

This document assumes the upstream has already produced buffer-form AFIR ready for backend lowering. The unification of AFIR tensor/memref, ODS definitions,
`BufferizableOpInterface`, memory planning, and the migration of the existing `afir.bufferized.*` are the responsibility of separate designs and are not part of this requirement.

This phase does not migrate can-fuse, schedule, ATT, or the memory planner, and only explains how they will query Capability later; it does not implement CCE Intrinsic,
PTO-ISA, or the planned-for-deprecation `AFIRToAscendCQueue` demo.

## 1.3 Document Structure

- Chapter 2 gives the conclusions and constraints;
- Chapter 3 explains the data flow and the four functions;
- Chapters 5 and 6 give the APIs, directories, lifecycles, and migration steps;
- Chapters 7-10 describe security, compatibility, testing, and acceptance.

# 2 Overall Description

## 2.1 Software Overview

### 2.1.1 Project Introduction

AFIR is the unified graph IR after Autofuse migrates to MLIR. This document receives the buffer-form AFIR produced by upstream bufferization, selects
Ascend instruction implementations on top of it, and converts to concrete backend IR. How the upstream produces buffer-form AFIR is not designed in this document.

### 2.1.2 Product Environment

Generating AFIR, executing Capability queries, and generating AscendC C++ source depend only on the built-in `TargetProfile` and do not require CANN installed locally.
Compiling AscendC C++ into Kernel binaries still requires the CANN Toolkit.

This document only adds Autofuse MLIR internal interfaces, without modifying public Python/C++ APIs or the ABI.

## 2.2 Software Functions

The target compilation chain is:

```text
buffer-form AFIR
  -> Ascend implementation selection
       Queries the final buffer type, layout, alias, and target
       Writes ascend.implementation
  -> AFIRToAscendC conversion
       Loads all registered patterns of the current pipeline at once
       Only the pattern specified by the attribute matches successfully
  -> AscendC dialect
  -> translation / emission
```

## 2.3 Design Constraints

- The AFIR dialect does not depend on AscendC, CCE Intrinsic, or PTO-ISA implementations;
- Capability only answers "can it", and the selection strategy answers "which one";
- The implementation selection attribute is a discardable lowering plan, not inherent AFIR semantics;
- Conversion uses the standard pass-level `RewritePatternSet`, and does not dynamically create pattern sets per Op;
- The registry, provider, Target Profile, and query are read-only within one compilation;
- No raw entry pointers, mutable global registries, or static initialization order are used;
- Results are not decided by SoC names, Op name string whitelists, or pattern registration order;
- Buffer size, alignment, shape, and index computations must be validated for range and overflow.

## 2.4 Assumptions and Dependencies

- `TargetProfile` is constructed by an independent loader and stays read-only during the pipeline lifecycle;
- The upstream has already produced valid buffer-form AFIR; its concrete ODS, bufferization, and memory planning schemes are defined by separate designs;
- AFIR Op attributes can provide the repeats, strides, and vectorization information required by resource queries;
- `mlir::afir::Expression` continues to be the owning symbolic resource size value object;
- Phase 1 only requires one official compute lowering vertical run-through, and does not hard-code concrete Ops as architectural premises;
- Before this document's implementation starts, the upstream must clarify the stable input conventions of buffer-form AFIR.

## 2.5 Current Code Facts

The following infrastructure is currently implemented and verified:

- The owning `CapabilitySupport`/candidate result, the frozen read-only `ImplementationRegistry`, and `CapabilityQuery`;
- The selection attribute/helper, `SelectImplementationPass`, multi-candidate policy validation, and stable diagnostics;
- Conversion preflight, `populateEnabledPatterns`, and mock standard conversion;
- The independent test target `check-afir-capability`;
- The Target selection and read-only Profile lifecycle wiring of `af-opt --target=<platform>` / `--target-profile=<file>`.

D0-D2 currently integrate the official `afir.add -> ascendc.add_l2` compute pattern and the selection/conversion vertical sample;
scalar, broadcast inline, inplace, resource query, and `soc_version`/Kernel compilation consistency remain later gates.

The preceding is the current code facts. `ImplementationRegistry::registerImplementation()` still requires non-empty pattern registration
for D2 lowering entries; when a D3 entry of "no pattern, participating only in generic Capability queries" is allowed in the future, the registration completeness validation, pattern population,
and related UTs must be adjusted in sync, and this planned interface must not be misread as current behavior.

# 3 Requirement Analysis and Design

## 3.1 Overall Description

This phase completes implementation query, selection, and conversion on buffer-form AFIR:

```text
buffer-form AFIR
  -> queryCapability (called on demand by generic capability consumers)
  -> queryLowering (dedicated to lowering selection)
  -> Single candidate: select directly; multiple candidates: hand to an explicit selection policy
  -> Write the selected implementation attribute
  -> Conversion patterns rewrite per the selected implementation
```

## 3.2 Functional Requirements

### 3.2.1 Functional Requirement 1: Ascend Instruction Implementation Registration and Query

1. Introduction

   An implementation candidate represents the complete path from some AFIR Op to one Ascend instruction implementation. This phase registers only AscendC APIs; CCE Intrinsic and
   PTO-ISA keep only the implementation kinds.

2. Input

   Each registration entry contains:

   - The source AFIR Op type;
   - The implementation kind and stable ID;
   - A read-only Capability provider;
   - The strongly typed operand/result mapping held by the backend (typed mapping);
   - The conversion pattern registrar. The current D0-D2 implementation requires this registrar to be non-empty; the D3 plan allows entries participating only in generic Capability queries to provide no
     pattern, but they must not enter lowering candidates.

3. Processing

   The typed builder constructs the provider and pattern registration from the same mapping, avoiding maintaining parameter positions separately in two places. The Registry binds to one
   `MLIRContext` and takes the Op name from `SourceOp::getOperationName()`. After registration completes, `freeze()` executes and the registry becomes read-only.

   `CapabilityQuery::queryCapability()` looks up the registration entry by the current Op and calls the provider's capability methods;
   `CapabilityQuery::queryLowering()` looks up only the entries convertible by the current pipeline and calls the provider's lowering methods. The two
   query entries share the same registry, provider, typed mapping, and `QueryContext`, but whether lowering patterns are loaded affects only
   `queryLowering()`, not the generic capability query.

   Invalid call parameters, a specified implementation not belonging to the current Op, an unfrozen registry, or a corrupted registry return failure; a valid query with no candidates
   returns an empty set; unsupported and undetermined are both normal candidate states carrying stable reasons.

4. Output

   The Query returns owning candidate values, containing no registry entry pointers. Candidates are sorted by implementation kind and stable ID, without maintaining
   `stableOrder`. The generic capability query without a specified implementation returns the result of each implementation, without implicitly folding into a single Boolean; with a specified implementation,
   only that implementation's result is returned.

### 3.2.2 Functional Requirement 2: Final Implementation Selection

1. Introduction

   The final selection receives the buffer-form AFIR produced by the upstream. At this point, buffer type, layout, memory space, alignment, and alias are already determined.

2. Input

   The input is buffer-form AFIR Ops, a read-only Target Profile, the frozen registry, and an optional selection policy.

3. Processing

   `SelectImplementationPass` calls `queryLowering` and selects only among supported candidates:

   - With exactly one supported candidate, select it directly;
   - With multiple candidates, call the explicit policy;
   - Without a policy, implicit selection by registration order is not allowed;
   - When the IR already has a selection attribute, first validate that the implementation is still in the registry and the current Op is still supported, then re-select per the current 0/1/multi-candidate rules and overwrite the attribute;
     an existing attribute cannot bypass the constraint that multiple candidates require a policy.

   If the IR, Target Profile, or registry has changed, the pipeline must clear the legacy attribute first and then run selection. If externally loaded IR keeps selection attributes,
   selection validates the attribute first, avoiding silently accepting unknown or stale implementation identifiers.

   The selection result is written into the discardable attribute `ascend.implementation`. The attribute stores only the kind and stable ID, not the entry,
   provider, pattern, cost, or API spelling. The kind and stable ID must use readable strings; integer enum values, hash values, or registration ordinals are forbidden.
   The stable ID describes the implementation form, such as `add.tensor_scalar`, and must not depend on the concrete spelling of the current AscendC API.

4. Output

   The output is still buffer-form AFIR, with only the serializable selection attribute added. Unknown IDs, malformed attributes, or no available implementation make the pass fail and locate the
   current Op.

### 3.2.3 Functional Requirement 3: Standard MLIR Conversion

1. Introduction

   The conversion pass loads all enabled patterns in the current registry once at the beginning. Each pattern binds one
   `ImplementationKey` fixedly.

2. Input

   The input is buffer-form AFIR with selection attributes, a `TypeConverter`, the Target Profile, and the frozen registry.

3. Processing

   Before calling the MLIR conversion driver, the conversion pass checks that every Op to be lowered has a correctly formatted selection attribute, and confirms that the kind and
   stable ID exist in the current registry. This check only validates whether the selection result can locate an implementation, and does not re-judge whether the implementation supports the current Op.

   Patterns execute in the following order:

   1. Validate that the Op satisfies the agreed buffer form;
   2. Read the already pass-checked `ascend.implementation`;
   3. Return match failure when the attribute is inconsistent with its own implementation key;
   4. When the attribute is consistent, create the AscendC Op per the typed mapping.

   Multiple patterns can coexist, but only the selected implementation can match, and the result does not depend on pattern benefit or registration order.
   Conversion no longer calls the provider. Its precondition is that the selection pass has already succeeded under the same Target Profile and registry, and no
   Capability query input was modified between the two passes. When loading external IR with selection attributes, or when intermediate passes modified inputs such as dtype, shape, layout, or alias,
   the selection pass must be re-run first.

4. Output

   On success, the AFIR Op and the selection attribute are replaced together by the AscendC Op; after conversion ends, no buffer-form AFIR
   compute Ops requiring lowering may remain.

### 3.2.4 Functional Requirement 4: Resource Capability

1. Introduction

   The provider returns the temporary buffers, workspace, alignment, memory space, lifetime, and execution resources required by the implementation.
   Capability is not responsible for deciding whether to allocate or reuse resources.

2. Input

   The provider reads data from the current Op's schedule/layout attributes, the Target Profile, and the query context. `ResourceQuery` describes only the requested
   resource kinds, without copying repeats, strides, vectorized axes, or vectorized strides.

3. Processing

   Sizes are expressed with `mlir::afir::Expression`. Static values and units are validated at construction; insufficient information returns undetermined; explicit non-support returns
   unsupported; invalid attributes, out-of-range, overflow, or division by zero return failure.

   AFIR Core no longer defines `tmp_buffers`. The provider is the source of truth of resource requirements, returning an owning `ResourceRequirements`; in the phase where the current
   Schedule has not yet migrated to MLIR, no caller writes canonical AFIR. In the future, after selection has `ResourceOwnerContext` available, it writes temporary buffers with
   SSA owners into the corresponding `BufferDescAttr`, and writes temporary/workspace resources without SSA owners into
   `afir.workspace_plan` of `func.func` by stable owner ordinal. `life_time_axis_id` is an owner/Schedule fact and is not inferred by the provider.

4. Output

   The resource result owns all constraints and expressions, returns no temporary `ArrayRef`, and stores no Operation or Target Profile references.

## 3.3 Non-functional Requirements

### 3.3.1 Maintainability

Adding an implementation only modifies the corresponding backend's mapping, provider, pattern, and a single registration entry. AFIR ODS, the bridge registry, and the Target Profile
maintain no backend support lists.

### 3.3.2 Testability

Registry/query, the selection pass, and conversion are tested in layers. Tests construct inputs through IR fixtures, without copying provider
support matrices.

### 3.3.3 Portability

A normal CPU environment can load the built-in Target Profile, run the passes, and generate AscendC C++. Kernel binary compilation and device E2E depend on CANN
and Ascend devices.

### 3.3.4 Reliability

The registry and provider are read-only during pass runs; different `MLIRContext`s use different registries; candidate sorting is stable; query results own their data;
no cross-registry raw pointers exist.

### 3.3.5 Feature Cross-Impacts

| Scenario | Applicability | Conclusion |
|---|---|---|
| SuperKernel Python API | Not applicable | The Python package and wheels are not modified |
| SuperKernel C++/AOT API | Not applicable | `libascendsk.so` and the AOT ABI are not modified |
| Autofuse graph optimization | Applicable | Later consumers can query Capability; this phase does not migrate passes |
| Autofuse Codegen/Backend | Applicable | Adds selection and conversion wiring; buffer-form AFIR is provided by the upstream |
| AscendC API / Runtime | Applicable | Generates AscendC IR; this phase adds no runtime calls |
| Python/C++ mixed binding | Not applicable | pyautofuse is not modified |
| Build and packaging | Applicable | Adds MLIR internal libraries and test targets, without changing public package interfaces |
| Testing and coverage | Applicable | Adds gtest, LIT, and later AscendC E2E |
| Performance and logging | Applicable | Selection queries candidates once per Op, adding no default per-Op logs |
| Compatibility | Applicable | The new path does not change legacy external behavior; bufferization migration is not part of this requirement |

# 4 Performance

## 4.1 Compilation Duration

The registry indexes by `OperationName`; a single query's complexity is the lookup cost plus the current Op's candidate count. Selection and conversion each traverse the Ops to be
lowered once; Phase 1 adds no cross-pass cache.

## 4.2 Execution Performance

This scheme changes only compile-time IR and code generation, adding no Kernel runtime calls. Final Kernel performance is verified by later implementation selection policies and E2E.

## 4.3 Memory and Artifact Size

Each compilation holds only one Target Profile, registry, and a few pattern objects. Candidates and selection attributes store only small values; API
source code, whole-backend Op string tables, or cross-pass `Operation *` caches are not stored.

# 5 API Design

## 5.1 Added/Modified API Description

The following are all planned MLIR internal interfaces.

The following interfaces are all in the `mlir::ascend::instruction` namespace. The namespace expresses the layer of Ascend NPU instructions, and type names no longer repeat
the `Ascend`, `Instruction`, or `AFIR` prefixes. Public interfaces keep full words, without abbreviations such as `instr` or `Impl`. To highlight the interface subjects, the following
declarations omit the namespace shell.

```cpp
enum class ImplementationKind {
  AscendC,
  CCEIntrinsic,
  PTOISA,
};

struct ImplementationId {
  std::string value;
};

struct ImplementationKey {
  OperationName sourceOp;
  ImplementationKind kind;
  ImplementationId id;
};

enum class SupportState {
  Supported,
  Unsupported,
  Undetermined,
};

enum class CapabilityReason {
  None,
  QueryNotImplemented,
  UnsupportedType,
  UnsupportedShape,
  UnsupportedTarget,
  TargetFeatureNotModeled,
  TargetFeatureUnavailable,
  MissingInformation,
  ResourceExpressionError,
};

enum class ValuePositionKind {
  Operand,
  Result,
};

struct ValuePosition {
  ValuePositionKind kind;
  uint32_t index;
};

struct ScalarOperandConstraint {
  SmallVector<uint32_t, 2> allowedOperandIndices;
  bool allowsAllScalar;
};

struct TypeConstraint {
  ValuePosition value;
  SmallVector<Type, 4> allowedTypes;
};

struct RankConstraint {
  ValuePosition value;
  int64_t minimumRank;
  int64_t maximumRank;
};

enum class ShapeRelation {
  Equal,
  BroadcastCompatible,
};

struct ShapeConstraint {
  ValuePosition lhs;
  ValuePosition rhs;
  ShapeRelation relation;
};

struct AlignmentConstraint {
  ValuePosition value;
  uint64_t alignmentBytes;
};

struct TargetFeatureConstraint {
  TargetFeature feature;
};

enum class AliasAccessMode {
  ReadOnlyInput,
  ReadWriteInput,
};

struct AliasConstraint {
  uint32_t inputOperandIndex;
  uint32_t outputResultIndex;
  AliasAccessMode accessMode;
};

using CapabilityConstraint = std::variant<
    ScalarOperandConstraint, TypeConstraint, RankConstraint,
    ShapeConstraint, AlignmentConstraint, TargetFeatureConstraint,
    AliasConstraint>;

struct CapabilitySupport {
  SupportState state;
  CapabilityReason reason;
  SmallVector<CapabilityConstraint, 4> constraints;
};

struct QueryContext {
  const TargetProfile &target;
};

struct Candidate {
  ImplementationKey key;
  CapabilitySupport support;
};

class Candidates {
 public:
  Candidates() = default;
  explicit Candidates(SmallVector<Candidate, 2> candidates);

  ArrayRef<Candidate> getAll() const;
  SmallVector<Candidate, 2> getSupported() const;
  bool hasUndetermined() const;

 private:
  SmallVector<Candidate, 2> candidates_;
};

enum class ResourceLifetime {
  Operation,
  Region,
  Function,
};

struct ExecutionResourceRequirement {
  ExecutionUnit unit;
  uint32_t count;
};

struct TemporaryBufferRequirement {
  mlir::afir::Expression sizeInBytes;
  uint64_t alignmentBytes;
  MemorySpace memorySpace;
  ResourceLifetime lifetime;
};

struct WorkspaceRequirement {
  mlir::afir::Expression sizeInBytes;
  uint64_t alignmentBytes;
  MemorySpace memorySpace;
};

struct ResourceRequirements {
  SmallVector<TemporaryBufferRequirement, 2> temporaryBuffers;
  std::optional<WorkspaceRequirement> workspace;
  SmallVector<ExecutionResourceRequirement, 2> executionResources;
};

struct ResourceSupport {
  CapabilitySupport support;
  std::optional<ResourceRequirements> requirements;
};

struct ResourceCandidate {
  ImplementationKey key;
  ResourceSupport resource;
};

using ResourceCandidates = SmallVector<ResourceCandidate, 2>;
```

`CapabilityReason` uses a stable enum; `CapabilityConstraint` is a closed typed variant, not using arbitrary strings as logical inputs.
The subscripts of `ValuePosition` are validated at the query entry; both ends of the rank range are inclusive; the units of alignment and all resource sizes are bytes; the unit of the execution resource
count is the number of the corresponding execution unit. `ShapeRelation` expresses only binary relations without extra parameters: equality and broadcast-compatible; decomposable
multi-input relations use multiple `ShapeConstraint`s. Parameterized or N-ary relations such as Reduce, Concat, Split, Gather, Transpose, and Matmul are not expanded into
parameterless enum values, nor do they add arbitrary expression strings. The inherent semantics of such Ops are guaranteed by the dialect verifier or shape inference, and the provider checks
the extra restrictions imposed by the concrete implementation; only when both real providers and consumers need machine-readable constraints are the corresponding owning typed
constraints added, together with the static parameter canonicalization, dynamic parameter error semantics, and ValuePosition range validation.

When `CapabilitySupport` is `Supported`, the reason must be `None`; `Unsupported` and `Undetermined` must carry non-empty reasons.
When a target feature is `Unknown`, return `Undetermined + TargetFeatureNotModeled`; when explicitly `Unavailable`, return
`Unsupported + TargetFeatureUnavailable`.
When `ResourceSupport` is supported, it must carry requirements, and other states must not carry them. The size, alignment, and memory
space of workspace appear as a whole, and the state of "no workspace but a workspace alignment exists" must not occur.

The `SmallVector` of `CapabilitySupport`, the index sets in constraints, and the resource containers are all owned by the result object itself. `mlir::Type` and
`OperationName` are immutable handles managed by the `MLIRContext`, so results can be copied/moved, but must not be used after the owning `MLIRContext` is destroyed.
`Expression` owns its expression nodes itself. Results store no provider temporary `ArrayRef`, `Operation *`, or Target Profile references.
Capability constraints are not written into IR; only the finally selected implementation kind/ID is serialized into the selection attribute. The unified diagnostic function converts typed
constraints into text.

`Candidates` owns all candidates itself. The read-only view returned by `getAll()` is valid only while `Candidates` is alive; `getSupported()` returns
owning values, avoiding filtered results referencing internal temporary storage. A valid query with no registered candidates returns a successful empty `Candidates`. Only invalid call parameters, an unfrozen registry,
or corrupted internal state return `FailureOr` failure; "no candidates" does not correspond to a `CapabilityReason`.

Generic capability queries and lowering queries use different result semantics. The generic query returns per-implementation results of all registered implementations when no implementation is specified;
with a specified implementation, only that implementation's result is returned. It does not implicitly fold multiple implementations into one Boolean or three states. If callers
need "any implementation supports" or "all implementations support", they must aggregate explicitly in their own policy layer. The lowering query still returns the
`Candidates` convertible by the current pipeline, containing only entries with conversion patterns.

Query requests carry structured payloads matching the capability types; axis, stride, alias pairs, or scalar operand masks must not be encoded as strings:

```cpp
enum class CapabilityKind {
  ScalarInput,
  BroadcastInline,
  Inplace,
};

struct ScalarInputQuery {
  llvm::SmallVector<uint32_t, 2> scalarOperandIndices;
  bool allScalar = false;
};

struct BroadcastInlineQuery {
  // The structured pattern generated by BroadcastPatternAnalysis.
  BroadcastPattern pattern;
};

struct InplaceQuery {
  uint32_t inputOperandIndex;
  uint32_t outputResultIndex;
  AliasAccessMode accessMode;
};

using CapabilityQueryDetail =
    std::variant<ScalarInputQuery, BroadcastInlineQuery, InplaceQuery>;

struct CapabilityQueryRequest {
  CapabilityKind kind;
  Operation *op;
  std::optional<ImplementationKey> implementation;
  CapabilityQueryDetail detail;
};
```

The implementation must validate that `kind` matches the `detail`'s variant type, and validate all operand/result subscripts. If the request still lacks dynamic shape, layout,
or alias analysis results, the provider returns `Undetermined`; an invalid request structure itself returns `FailureOr` failure at the query entry.

Provider interface:

```cpp
class CapabilityProvider {
 public:
  virtual ~CapabilityProvider() = default;

  virtual CapabilitySupport queryLowering(
      Operation *op, const QueryContext &context) const = 0;

  virtual CapabilitySupport queryScalarInput(
      Operation *op, const ScalarInputQuery &query,
      const QueryContext &context) const;

  virtual CapabilitySupport queryBroadcastInline(
      Operation *op, const BroadcastInlineQuery &query,
      const QueryContext &context) const;

  virtual CapabilitySupport queryInplace(
      Operation *op, const InplaceQuery &query,
      const QueryContext &context) const;

  virtual FailureOr<ResourceSupport> queryResource(
      Operation *op, const ResourceQuery &query,
      const QueryContext &context) const;
};
```

Uncovered optional queries default to `Unsupported` and `QueryNotImplemented`, and must not default to support. External callers cannot hold or call concrete
providers directly; all capability queries must go through the `CapabilityQuery` facade.

Registry and query:

```cpp
class ImplementationRegistry {
 public:
  explicit ImplementationRegistry(MLIRContext &context);

  template <typename SourceOp, typename Mapping,
            typename Provider, typename Pattern>
  LogicalResult registerImplementation(
      ImplementationKind kind,
      ImplementationId id, Mapping mapping);

  LogicalResult freeze();
  bool isFrozen() const;
  bool contains(const ImplementationKey &key) const;
};

class CapabilityQuery {
 public:
  explicit CapabilityQuery(const ImplementationRegistry &registry);

  FailureOr<Candidates> queryCapability(
      const CapabilityQueryRequest &request,
      const QueryContext &context) const;

  FailureOr<Candidates> queryLowering(
      Operation *op, const QueryContext &context) const;
};
```

An empty `implementation` of `queryCapability()` means querying all implementations of that Op in the current registry; with a value, the key's
`sourceOp` must be validated as consistent with the requested Op, and only that entry is queried. `queryLowering()` serves only selection, and does not handle generic scalar, broadcast inline,
or inplace judgments. The resource query later uses the same facade, but its return type remains `ResourceCandidates`, not mixed with ordinary Capability results.

The typed registration builder creates one read-only `Mapping`, and uses it to construct the `Provider` and `Pattern` registration; callers can no longer
separately pass in a provider that might use a different mapping. `freeze()` validates that the source Op, kind, ID, provider, and pattern registration
are complete and the key is unique. `contains()` is used only after freezing to validate whether the selection result can locate an enabled entry, without exposing the entry, provider, or pattern
addresses.

The equivalent structure of the registry's internal entries is as follows. It is not a public query interface, but the fields must not be fewer than these when implementing:

```cpp
struct PatternBuildContext;

struct RegistrationEntry {
  ImplementationKey key;
  std::shared_ptr<const void> mappingOwner;
  std::unique_ptr<const CapabilityProvider> provider;
  std::function<void(RewritePatternSet &,
                     const PatternBuildContext &)> addPattern;
};
```

`registerImplementation<SourceOp, Mapping, Provider, Pattern>()` constructs `key` from `SourceOp::getOperationName()` and puts the passed-in
`Mapping` into a `shared_ptr<const Mapping>`. The provider holds this typed mapping; the `addPattern` closure also captures the same typed
mapping and explicitly passes `key` when creating the Pattern. `mappingOwner` is only responsible for the type-erased lifetime, not exposed to callers or participating in queries.
Therefore the provider and pattern cannot be given two mappings separately by the registering caller.

The parameters of `addPattern` are exactly `RewritePatternSet` and the `PatternBuildContext` defined later. `addPattern` may be empty, meaning only that the entry
participates in generic Capability queries without participating in lowering; if the entry is declared as a lowering implementation, `freeze()` must reject the empty
pattern registration. After construction, the Pattern fixedly saves its own `ImplementationKey`; at match time it only compares the selection attribute, not selecting implementations by entry address,
pattern benefit, or registration order. The Registry sorts by key and rejects duplicate keys or empty providers at `freeze()`. Candidates copy only
the key and support result, without storing entry addresses. The implementation may use an equivalent private type-erasure class instead of `shared_ptr<const void>`, but the ownership and
binding relationships must not change.

The minimal interface of the selection policy handles only multiple supported candidates:

```cpp
class SelectionPolicy {
 public:
  virtual ~SelectionPolicy() = default;

  virtual FailureOr<ImplementationKey> choose(
      Operation *op, ArrayRef<Candidate> supported,
      const QueryContext &context) const = 0;
};

FailureOr<ImplementationKey> selectImplementation(
    Operation *op, const Candidates &candidates,
    const QueryContext &context, const SelectionPolicy *policy);
```

`selectImplementation()` returns failure for 0 supported candidates, and directly returns its key for 1 candidate; only when the candidate count is greater than 1 does it call
`policy->choose()`. With multiple candidates but `policy == nullptr`, it returns failure. The helper must validate that the key returned by the policy belongs to the passed-in supported
set, must not accept other implementations in the registry, and must not use registration order as a fallback.

The selection attribute is read/written only through helpers:

```cpp
FailureOr<ImplementationKey> getSelectedImplementation(Operation *op);

LogicalResult setSelectedImplementation(
    Operation *op, const ImplementationKey &selected);

void clearSelectedImplementation(Operation *op);

LogicalResult validateSelectedImplementations(
    Operation *root, const ImplementationRegistry &registry,
    function_ref<bool(Operation *)> requiresSelection);
```

The attribute name is fixed as `ascend.implementation`, and the value uses `DictionaryAttr` to store the validated kind and ID. The helpers read/write the attribute through the
discardable attribute API; the Source Op is taken from the Operation where the attribute resides. IR dumps should directly show the implementation type and form.
`validateSelectedImplementations()` traverses, before the conversion driver starts, the buffer-form AFIR compute Ops that this conversion target requires lowering,
checking attribute existence and correct format, and confirming through `registry.contains()` that the kind and ID locate the enabled
entry of the current Op. Missing attributes, unknown kind/ID, or a mismatched source Op make the helper produce diagnostics directly at the current Op and return failure.
An attribute fragment example:

```mlir
"ascend.implementation" = {
  kind = "ascendc_api",
  id = "add.tensor_scalar"
}
```

`kind` uses stable names such as `ascendc_api`, `cce_intrinsic`, and `pto_isa`. The stable ID is unique within the same source Op and kind; renaming the
stable ID invalidates saved intermediate IR, so it must not change due to class name, file name, or API spelling adjustments. When diagnostics need more information, query the registry by kind and
stable ID, without copying provider, pattern, or API information into the attribute. If the Ascend target dialect defines a dedicated typed
attribute in the future, an equivalent custom printing form can be provided; this phase still uses `DictionaryAttr`.

The dependencies required by pattern construction are passed in explicitly:

```cpp
struct PatternBuildContext {
  TypeConverter &typeConverter;
  const TargetProfile &target;
};

void populateEnabledPatterns(
    RewritePatternSet &patterns,
    const ImplementationRegistry &registry,
    const PatternBuildContext &context);
```

`PatternBuildContext::target` is used only for the target parameters needed to construct backend IR, and must not re-judge in conversion patterns whether the implementation
is legal. Implementation legality is decided only by the provider query at the selection stage.

## 5.2 Usage

The product pipeline constructs one registry and passes the same read-only instance to the selection and conversion passes:

```cpp
auto registry = std::make_shared<
    mlir::ascend::instruction::ImplementationRegistry>(mlirContext);
if (failed(registerAscendCImplementations(*registry)) ||
    failed(registry->freeze())) {
  return failure();
}

// Precondition: the upstream pipeline has already produced valid buffer-form AFIR.
passManager.addPass(
    mlir::ascend::instruction::createSelectImplementationPass(
        registry, targetProfile, selectionPolicy));
passManager.addPass(createConvertAFIRToAscendCPass(
    registry, targetProfile));
```

The normal path of the selection pass. `selectionPolicy` is a nullable pointer; the single-candidate path does not depend on the policy:

```cpp
auto candidates = capabilities.queryLowering(op, queryContext);
if (failed(candidates)) {
  return signalPassFailure();
}

auto selected = selectImplementation(
    op, *candidates, queryContext, selectionPolicy);
if (failed(selected) ||
    failed(setSelectedImplementation(op, *selected))) {
  return signalPassFailure();
}
```

The conversion pass first performs attribute preflight, then wires into standard MLIR dialect conversion:

```cpp
ConversionTarget target(context);
configureAFIRToAscendCConversionTarget(target);

RewritePatternSet patterns(context);
populateEnabledPatterns(patterns, registry, patternBuildContext);

if (failed(validateSelectedImplementations(
        root, registry, requiresAscendLowering)) ||
    failed(applyFullConversion(root, target, std::move(patterns)))) {
  return signalPassFailure();
}
```

`configureAFIRToAscendCConversionTarget()` marks the AscendC dialect and the retained non-compute Ops as legal, and marks the buffer-form AFIR compute Ops that must be lowered this time as illegal. The attribute preflight and the `ConversionTarget` use the same set of to-be-lowered Op definitions, and must not each maintain their own
string whitelists. Both call the same typed Op classification helper inside the conversion module; that helper is not a Capability public interface. This way unknown IDs
produce pinpoint diagnostics before entering the driver; the driver is only responsible for verifying that all illegal Ops are rewritten by the selected patterns.

The conversion pattern handles only the implementation specified by the attribute:

```cpp
auto selected = getSelectedImplementation(op);
if (failed(selected) || *selected != implementationKey) {
  return rewriter.notifyMatchFailure(
      op, "another Ascend implementation was selected");
}

return lowerToAscendC(op, adaptor, rewriter);
```

This pattern does not re-query Capability. The pipeline must guarantee entering conversion directly after selection succeeds; if the input IR already has selection attributes,
selection must still run first to validate or refresh the attributes.

Negative behaviors:

- A buffer-form Op missing the selection attribute: conversion preflight fails with a diagnostic at the current Op;
- The attribute kind/ID is unregistered or the source Op does not match: conversion preflight fails with a diagnostic at the current Op;
- No supported candidates: selection failure;
- Multiple candidates but no selection policy: selection failure;
- The provider returns unsupported/undetermined: selection must not select that implementation;
- The pattern's ID is inconsistent with the attribute: ordinary match failure, without rewriting the IR.

## 5.3 API Checklist

| Check item | Sub-item | Involved | Description |
|---|---|---|---|
| API description | Whether API review is needed | Yes | The registry, provider, selection attribute, and passes |
| API description | Whether supplementary documentation is needed | Yes | Architecture document, development scheme, and usage examples |
| API compatibility | Whether behavior is compatible | Yes | Adds an internal lowering path, keeping the legacy path unchanged |
| API compatibility | Whether ABI/API is compatible | No (external) | Only MLIR internal interfaces are added |
| API constraints | Whether violations are reported clearly | Yes | Invalid buffer form, unknown IDs, no candidates, and stale selection attributes |
| API testing | Whether independent cases are needed | Yes | gtest, LIT, and later E2E |

# 6 Software Design

## 6.1 Key Data Structures

- The registry is held by the compilation pipeline and bound to one `MLIRContext`; read-only after `freeze()`;
- The provider, mapping, and pattern registration are owned by the registry entry, with lifecycles covering the two passes;
- The Target Profile, registry, and selection policy are held by the pipeline as read-only session objects, and passes store no references to temporary objects;
- Candidates, Capability results, and resource results all own their data;
- The selection attribute is managed by the `MLIRContext`, storing no C++ addresses;
- `QueryContext` borrows the Target Profile only during synchronous queries, and is not stored into results.

## 6.2 Key Technologies and Algorithms

### 6.2.1 Candidate Sorting

The registry indexes by source Op. Query results are sorted by `kind + stable ID`, ensuring consistency across runs. The selection policy does not use container traversal
order.

### 6.2.2 Capability and Lowering Queries

Generic consumers query scalar, broadcast inline, or inplace through `CapabilityQuery::queryCapability()`. When the request does not specify an
implementation, the query evaluates every registered provider of the current Op separately; with a specified implementation, only the corresponding provider is called.
Results keep the implementation key, state, reason, and typed constraints, and callers are responsible for explicitly aggregating multiple implementations' results.

`LoweringQuery` still provides lowering-specific candidates through `CapabilityQuery::queryLowering()`. It traverses only the entries of the current pipeline with conversion
patterns, and calls the provider's `queryLowering()`. Selection consumes only the lowering results and writes the selection attribute; Conversion finds the pattern bound to the same registry entry per the selection attribute,
without querying the provider again. This avoids both duplicate computation and the pattern re-implementing a copy of dtype, shape, or
target judgments.

### 6.2.3 Attribute Invalidation

The final selection happens after the upstream produces buffer-form AFIR. No pass that changes dtype, shape, layout, alias,
or related attributes is arranged between selection and conversion. If such a pass is inserted later, the selection attribute must be cleared and selection re-run. Even externally loaded IR with selection attributes
must run selection first; conversion is not responsible for judging whether the attribute became stale due to IR or Target Profile changes.

## 6.3 Flow Design

```text
Construct the Target Profile and registry
  -> Register AscendC implementations
  -> freeze registry
  -> Consumers call queryCapability on demand
  -> Receive the upstream buffer-form AFIR
  -> Validate the agreed buffer form
  -> queryLowering
  -> implementation selection
  -> Write the discardable attribute
  -> populate all enabled patterns
  -> Preflight each to-be-lowered Op's selection attribute and registry key
  -> configure ConversionTarget
  -> applyFullConversion
```

Exception paths do not modify Capability facts. The selection pass should complete the current Op's validation before writing the attribute; missing or unknown selection attributes are located directly by conversion
preflight, and pattern rewrite failures and remaining illegal Ops are diagnosed by the MLIR conversion driver.

## 6.4 Changes to Submodules

```text
mlir/target/Ascend/
  Capability/                   # registry, query, result, and resource types
  Transforms/                   # implementation selection pass and attribute helpers

mlir/conversion/AFIRToAscendC/
  Capability/                   # AscendC providers and typed mappings
  Patterns/                     # standard AFIR -> AscendC patterns
  RegisterAscendCImplementations.*
```

`AFIRToCCEIntrinsic` and `AFIRToPTOISA` are not created this phase. Parallel directories are added when direct lowering to the corresponding backend IR happens in the future.

## 6.5 Phased Implementation and Rollback Boundaries

To avoid confusion with the P0-P4 phases of Section 6.6 of the overall architecture, this document uses D0-D3 for the internal milestones of this development scheme:

1. D0 (completed): implement the owning result, registry, `CapabilityProvider::queryLowering`, and
   `CapabilityQuery::queryLowering`, using a mock implementation for UTs;
2. D1 (completed): implement the selection attribute, selection pass, conversion preflight, and the standard conversion of mock patterns, covering
   single candidate, multiple candidates, and unknown IDs;
3. D2 (completed): integrate the first official `afir.add -> ascendc.add_l2` AscendC compute pattern, completing the selection/conversion
   vertical sample and AFIR/AscendC IR LIT; source generation, CANN compilation, and device E2E remain independent acceptance gates;
4. D3 (to be developed): first implement `CapabilityKind`, the typed `CapabilityQueryRequest`, the per-implementation
   `CapabilityQuery::queryCapability()`, and the provider's default capability interfaces, then migrate scalar, broadcast inline, inplace,
   and resource queries with `afir.add`; the capability registry does not depend on conversion patterns, and `queryLowering()` filters only convertible entries.

D0-D1 belong to the common infrastructure of the overall architecture's P1, and D2-D3 enter the overall architecture's P2 by actual capability scenarios. The facts and gates of the overall architecture's P0 still use the original numbering,
not redefined by this document.

Each phase is committed independently. When any phase fails, only that phase is rolled back, without modifying legacy optimize/codegen behavior and without using the queue demo as a fallback.

## 6.6 Error Handling

### 6.6.1 System Errors

Memory allocation failures are handled by standard container/MLIR error paths; when Profile, registry, or pattern initialization fails, the related passes do not start. Depending on global object
destruction to release cross-shared-library resources is forbidden.

### 6.6.2 API Errors

Invalid operand/result indexes, wrong buffer forms, unknown implementations, duplicate registrations, an unfrozen registry, and expression errors return
failure and produce MLIR diagnostics. Valid but unsupported cases return structured support results, without printing default per-Op logs.

# 7 Security Check

- Validates all operand/result indexes, masks, shapes, strides, alignments, and memory spaces;
- Buffer and workspace sizes use checked arithmetic, rejecting negative values, overflow, and division by zero;
- No dangling pointers to entries, Operations, or the Target Profile are stored;
- Graph rewrites keep both data and control edges;
- Candidate and pattern selection does not depend on unordered containers or pointer addresses;
- No SoC models, accounts, paths, or non-open runtime interfaces are hard-coded;
- This phase adds no runtime resources and involves no asynchronous memory lifecycles.

# 8 Compatibility Check

- Public Python/C++ APIs, the ABI, scripts, and existing delivery package interfaces are not modified;
- Upstream bufferization and the `afir.bufferized.*` migration are handled by separate designs, not modified in this requirement;
- The bridge registry continues to be responsible only for transitional AFIR construction, storing no Capability;
- The legacy optimize/codegen behaviors not entering this pipeline are unchanged;
- The Target Profile and selection attribute use version-stable kind/IDs, failing explicitly on unknown values.

# 9 Test Design

## 9.1 Test Boundary

- gtest: registry, provider, query, owning-data results, the selection helper, and multiple contexts;
- LIT: buffer-form input validation, selection diagnostics, and conversion;
- E2E: validating AscendC C++ after the official pattern is integrated; Kernel binaries and device execution are verified in the CANN environment.

## 9.2 Test Case Design

| Test category | Key test item | Test method | Type |
|---|---|---|---|
| Function | A valid query with no registered candidates returns a successful empty `Candidates` | empty registry fixture | gtest |
| Generic Capability | Returns per-implementation results when no implementation is specified, without implicitly folding into three states | multi-implementation provider fixture | gtest |
| Generic Capability | With a specified implementation, validates the source Op, key, and current context | keyed query fixture | gtest |
| Generic Capability | Returns failure when `kind` does not match the typed request payload | malformed request fixture | gtest |
| Capability layering | An entry without a conversion pattern can participate in generic Capability but does not enter lowering candidates | registry fixture | gtest |
| Capability states | Supported/Unsupported/Undetermined each keep reason and typed constraints | provider fixture | gtest |
| Function | `getAll()` view lifetime and the `getSupported()` owning copy | result copy/move fixture | gtest |
| Function | Single-candidate selection and attribute writing | mock provider | gtest/LIT |
| Function | Multiple patterns with only the selected implementation matching | conversion fixture | LIT |
| Exception | Input not satisfying the agreed buffer form | verifier/conversion diagnostic | LIT |
| Exception | Duplicate registration, unfrozen, unknown ID | registry/selection/conversion preflight fixture | gtest/LIT |
| Exception | Multiple candidates without a policy, or the policy returning a non-candidate key | selection fixture | gtest/LIT |
| Exception | Unsupported, undetermined, stale, or unknown selection attributes | provider/selection fixture | gtest/LIT |
| Resource | Dynamic/static Expression, overflow, missing layout | AFIR fixture | gtest/LIT |
| Determinism | Different registration orders produce the same candidate order | repeated fixture | gtest |
| Concurrency | Two MLIRContexts using different targets/registries | parallel fixture | gtest |
| E2E | AFIR to AscendC C++ | CPU emission/device fixture | ST/E2E |

## 9.3 Test Commands

`check-afir-capability` has been added, reusing the `check-autofuse-mlir` LIT target. All build commands use `-j 8`. At minimum run:

```bash
cmake --build build --target check-afir-capability -j 8
cmake --build build --target check-autofuse-mlir -j 8
git diff --check
```

In the latest verification, `check-afir-capability` 29/29 and `check-autofuse-mlir` 27/27 passed; after the official pattern is merged, the corresponding
LIT/E2E must still be added. Device E2E runs only in environments with CANN and the target device.

# 10 Acceptance Criteria

- After the registry is frozen it is read-only, candidate results own their data, ordering is stable, and no entry pointers are contained;
- Selection receives only buffer-form AFIR satisfying the upstream conventions;
- The selection attribute stores only kind/ID, and unknown or stale selections can be located to a concrete Op;
- Single candidates do not depend on the policy; multiple candidates without a policy, or with a policy returning a non-candidate key, fail deterministically;
- The selection attribute format and registry lookup preflight complete before the conversion driver;
- Conversion loads enabled patterns at once, and only patterns specified by attributes can match;
- Capability is queried only once at the selection stage, and conversion does not re-query or copy dtype/shape conditions;
- Resource requirements are defined by the provider, and canonical AFIR uses only `BufferDescAttr` and `afir.workspace_plan` to store materialized facts;
- Public APIs/ABI, legacy optimize/codegen, and the queue demo are not modified;
- gtest, LIT, negative cases, and the first official AscendC lowering validation pass.

## 10.1 D2 Development Admission Judgment

The D0-D2 common infrastructure and the first official `afir.add -> ascendc.add_l2` compute lowering are complete; this file can no longer be marked as "waiting for D2".
The remaining gates are:

- The canonical `TensorDescAttr`/`BufferDescAttr`, ScheduleToAfir Bridge, and two-phase `AFIRMemoryAllocatePass` integration move to the
  2026-08-13 AFIR dialect refactoring implementation scheme;
- The migration of legacy consumers of scalar, broadcast inline, inplace, and resource is a separate consumer design, not extended in this file;
- AscendC source generation, CANN Kernel compilation, Profile identity and `soc_version` consistency, and device E2E are verified separately.

## 10.2 Design Document Check Results

- [x] Cross-feature impacts: checked item by item for SuperKernel, Autofuse, AscendC, bindings, build, testing, performance, and compatibility;
- [x] Coding red lines: indexes, integers, lifecycles, graph rewrite determinism, global state, and runtime boundaries have been checked;
- [x] Test design: interfaces, passes, negatives, concurrency, determinism, and E2E are covered;
- [x] Performance evaluation: adds only linear traversal and candidate queries, with no runtime overhead or cross-pass cache;
- [x] Interface examples: the normal/exception calling styles of the pipeline, selection, and conversion are given;
- [x] Final review: interfaces, lifecycles, error semantics, phase boundaries, and test gates are closed; D0-D2 are complete, approving entry into D3/later consumer and
  canonical AFIR integration development.
