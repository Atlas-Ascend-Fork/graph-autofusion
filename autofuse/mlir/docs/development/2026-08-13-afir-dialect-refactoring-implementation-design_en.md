# AFIR Dialect Refactoring Implementation Scheme

> Status: To be implemented
> Date: 2026-08-13
> Document type: Implementation scheme
> Applicable scope: The AFIR, ScheduleToAfir bridge, storage binding application, and AFIR-to-AscendC backend of `autofuse/mlir`

# Document Structure

The reading order: Chapters 1-2 confirm the problems, facts, and this phase's boundary; Chapters 3-5 determine the IR, attributes, and Bridge interfaces; Chapters 6-8 determine
memref-to-AscendC materialization, load/store rules, and the Capability boundary; Chapters 9-12 give the file split, testing, implementation order, and acceptance criteria.
The text uses three implementation states: `[New in this phase, requires full implementation]` means this delivery must complete it; `[Interface reserved this phase, returning unsupported when unimplemented]` means only a stable boundary and diagnostics are established;
`[Future evolution, not pre-embedded]` means this round adds no interfaces, attributes, or passes. Unlabeled "current facts" come from the current checkout.

# 1 Introduction

## 1.1 Purpose

The current `ScheduleToAfir` already receives the legacy Schedule's `ScheduledResult`. That result contains complete buffer locations, queue/buffer numbers, reuse numbers, and
double-buffering counts. This document converts these facts into verifiable buffer-form AFIR, and defines how to subsequently materialize generic `memref`s into AscendC
`GlobalTensor`/`LocalTensor`. Developers can split the ODS, Bridge, Pass, Capability, and test tasks accordingly.

## 1.2 Scope

This phase includes:

- The unified rules of AFIR Ops' logical and buffer forms, and the roles of inputs, outputs, computation, constants, and data transfers;
- Generic `memref` types, layouts, storage hierarchies, and Schedule binding attributes;
- The complete one-way mapping of `ScheduledResult -> Bridge DTO -> AFIR`;
- Applying the existing Schedule results' bindings, without re-implementing the reuse/lifetime planner; but the Schedule's already-produced temporary buffer lifecycle grouping semantics must be fully migrated and validated;
- The merged `memref -> AscendC GlobalTensor/LocalTensor` materialization phase inside `AFIRMemoryAllocatePass`;
- The boundaries of Capability queries, implementation selection, and the existing conversion;
- The current semantics of load/store; Bufferization at Schedule migration is marked `[Future evolution, not pre-embedded]`;
- UT, LIT, E2E, RDV, and CANN device validation.

This phase does not include:

- `[Future evolution, not pre-embedded]` One-Shot Bufferize; it is introduced only when the Schedule migrates to MLIR in the future and inputs no longer carry buffer semantics themselves;
- Generic buffer reuse, lifecycle re-analysis, conflict resolution, or new scheduling algorithms; this phase only applies the existing `life_time_axis_id`/`reuse_id` results to
  canonical `BufferDescAttr`, without re-deriving lifecycles;
- Behavior changes to legacy `codegen`, ATT, Workspace, `GenKernelEntry`, SuperKernel, and the external Python/C++ APIs;
- Introducing `TQueue`, `TBuffer`, or other AscendC types into AFIR Core.

## 1.3 Product Environment

The AFIR verifier, Bridge, and binding application stages run in a normal MLIR/C++ build environment; the merged `AFIRMemoryAllocatePass`'s AscendC type registration, Capability
selection, source generation, and kernel compilation depend on the CANN Toolkit. Device RDV additionally requires an available Ascend device, runtime, and corresponding test environment. This document adds no
Python package, run package installation path, or external runtime interface.

## 1.4 Software Functions

This design delivers four capabilities:

1. Keeping tensor/layout/Schedule expressions with `TensorDescAttr`, and uniformly storing queue, buffer, temporary resources, and workspace in `BufferDescAttr`s attached aligned by operand/result/destination;
2. The Bridge directly converting `ScheduledResult` into verifiable memref buffer-form AFIR; each input, output, and destination simultaneously carries the corresponding tensor descriptor and buffer descriptor;
3. The merged `AFIRMemoryAllocatePass` first applying the existing Schedule binding/lifetime, then resolving `size_bytes_expr` and materializing memref views into AscendC resources;
4. Deterministic verifier/diagnostics and commercial test boundaries for load/store index mappings, special Op capabilities, dynamic shapes, resource conflicts, and unsupported capabilities.

# 2 Current Facts, Constraints, and Target Chain

## 2.1 Current Code Facts

| Location | Current fact | This phase's handling |
|---|---|---|
| `mlir/dialect/AFIR/IR/AFIRAttrs.td` | `AscTensorGroupsAttr` simultaneously stores layout, `PositionConfig`, `AllocType`, `tensor_id`, `position_id`, `que_id`, `que_depth`, `que_buf_num`, `buf_id`, and `reuse_id` | New attribute layering; after migration the legacy aggregate attribute is deleted, with lifecycle semantics uniformly migrated to canonical `BufferDescAttr` |
| `mlir/dialect/AFIR/IR/AFIROpBase.td` | The common `outputs` and `tmp_buffers` still exist; some base classes use optional `destination` for buffer form | Delete `tmp_buffers`, carrying temporary resources with `BufferDescAttr`; replace subscript inference with result/destination binding |
| `mlir/bridge/AfirBuilder/AfirBuilder.h` | `TensorInfo` still receives legacy fields such as `alloc_type`, `position`, `que_depth`, `que_id`, and `buf_id` | Add the Bridge DTO, with `AfirBuilder` no longer receiving legacy types |
| `mlir/conversion/AFIRToAscendC/AFIRMemoryAllocate.cpp` | Currently reads `outputs`/`AscTensorGroupsAttr`, creates AscendC buffers per `Position`, and uses `AllocType`, queue, and buffer numbers | Add the canonical binding stage within the same Pass, then enter AscendC materialization; the existing algorithm is the behavioral baseline, with reuse not rewritten this phase |
| `mlir/conversion/AFIRToAscendC/AFIRToAscendCPipeline.cpp` | The current official chain mainly integrates selection and conversion | This phase integrates `AFIRLoopGeneratePass`, `AFIRMemoryAllocatePass`, selection, and conversion; no legacy compatibility entry is kept |
| Capability provider | Implementations such as `BinaryElementwise` require `ascendc::LocalTensorType` | The merged Pass's materialization phase converts generic memrefs into backend types, with Capability not reading the legacy Schedule in reverse |
| `AFIREnums.td`, legacy compute registry | `Gather`, `Split`, `Transpose`, `Cube`/MatMul compute types or legacy node mappings already exist, but do not mean AFIR Ops are implemented | Before implementations exist in AFIR ODS, Bridge registry, Capability, and conversion, the Bridge must explicitly reject these nodes with unsupported diagnostics |
| `mlir/dialect/AFIR/IR/Ops/Data.cpp` | The logical form of `load/store` allows different source and result rank/shape, but requires shaped tensors and the same element type | Keep AFIR's transfer semantics; elementwise rules applicable only to same-shape cases must not be applied |

## 2.2 Design Constraints and Assumptions

1. `ScheduledResult` is this phase's only source of buffer facts. The Bridge does not guess scheduling results, and generates numbers neither from SSA names, pointer addresses, nor unordered container orders.
2. Buffer-form AFIR uses generic `memref`. The canonical descriptor's `space` represents storage hierarchies such as GM, UB, L1, L2, and L0A/L0B/L0C; it does not represent
   `VECTOR_IN/VECTOR_OUT/VECTOR_CALC`, which are AFIR roles, mapped to AscendC `TPosition` only at materialization.
3. `que_buf_num` is the slot count, and `que_depth` is the queue pipeline depth; the two are not the same field. Missing `que_depth` on queue resources errors this phase, and must not silently use
   `que_buf_num` or hard-code a backend value; non-queue resources carry no `que_depth`.
4. The legacy Schedule's reuse and lifecycle results are already validated. This phase only applies and validates the results; the generic reuse/lifetime planner is a later independent requirement.
5. Any new interface must complete IR/verifier/bridge/pass tests in a normal MLIR environment without CANN devices; AscendC kernel compilation and device validation are separately marked as environment dependencies.

This phase also completes the function role migration: `FunctionRole::Template` is renamed to `FunctionRole::KernelBody`, keeping the numeric value `0` to avoid temporary-object misinterpretation within the same compilation
session, but the textual attribute changes from `template` to `kernel_body`. No legacy text alias is kept; the Bridge, LoopGenerate, MemoryAllocate,
PipelineSync, the Dialect verifier, ABI helpers, AFIR template-signature related tests, and all MLIR fixtures must complete the replacement in the same change.
`KernelEntry` keeps the numeric value `1` and the `kernel_entry` text unchanged. The legacy `template` attribute is uniformly reported as `InvalidFunctionRole` in the canonical verifier.

## 2.3 This Phase's Target Chain

```mermaid
flowchart TD
  S[ScheduledResult] --> B[ScheduleToAfir Bridge]
  B --> A[buffer-form AFIR]
  A --> V[AFIR binding/shape verifier]
  V --> M[memref binding apply]
  M --> L[memref -> AscendC LocalTensor/GlobalTensor materialization]
  L --> C[Capability query and implementation selection]
  C --> E[AFIRToAscendC conversion]
```

The logical tensor-form AFIR remains the dialect's generic input form, but this phase's Schedule path does not go through it for bufferization; the Bridge directly generates
buffer-form AFIR. Only after the Schedule migrates to MLIR in the future is the `[Future evolution, not pre-embedded]` One-Shot Bufferize or an equivalent AFIR Bufferization extension added before the Bridge.

# 3 Target IR, Roles, and the Op Capability Matrix

## 3.1 The Two Forms

The same Op name keeps two forms:

```text
Logical form:   tensor operands -> tensor results
buffer-form: memref compute operands, memref destination -> memref results
```

Ordinary destination-style compute Ops put compute inputs first and destinations last; each result is bound one-to-one with one destination, whose type, element type,
rank, shape, and layout must satisfy that Op's rules. buffer-form does not allow mixing tensor/memref. `load/store` is not an ordinary compute Op and follows Chapter 7's transfer rules.

## 3.2 Role Traits and Query Interfaces

Two orthogonal label sets are distinguished here: data values/graph boundaries use the canonical `RoleAttr`, and Ops actually performing memory transfers use direction Traits. The two must not be merged into one enum:

Function roles are also separated from Op roles: `KernelBody` means the private function containing the AFIR computation body, with the legacy `Template` name renamed to
`KernelBody` this phase; `KernelEntry` means the externally callable kernel function entry, responsible for the AscendC ABI. `KernelBody` is "the kernel code itself" and
`KernelEntry` is "the kernel function entry", not two resource domains. The Bridge may generate both, but only the `KernelBody` containing AFIR Ops enters
`AFIRLoopGeneratePass`, `AFIRMemoryAllocatePass`, selection, and conversion; `KernelEntry` must not retain AFIR Ops, otherwise the verifier fails.

```text
AFIR_Input       The graph's input endpoint (usually the entry function's external GM value, recorded in TensorDescAttr.role)
AFIR_Output      The graph's output endpoint (the external GM buffer represented by function arguments; canonical write-back goes uniformly through store destinations)
AFIR_Compute     The Op/value role producing computation results
AFIR_Constant    The value role of compile-time constants, scalar constants, and index expressions
AFIR_TransferIn  Reading from external storage into on-chip views (direction Trait)
AFIR_TransferOut Writing on-chip views back to external storage (direction Trait)
```

`AFIRRoleInterface` is implemented as the canonical target role query; it reads the target role from destination/result descriptors, returning
`failure()` on absence or conflict. This round's allocator can still consume descriptors directly, but must not mistake a missing interface for a missing role. Value roles and transfer directions are expressed by
`TensorDescAttr.role` and the `AFIR_TransferIn`/`AFIR_TransferOut` traits respectively. `AFIRDataMoveInterface` inherits MLIR's
`MemoryEffectsOpInterface`; Traits guarantee ODS static marking, and the Interface serves the Bridge, binding application, materialization, and Capability queries.
`AFIR_Input`/`AFIR_Output` represent the graph's input/output boundaries, `AFIR_Compute` represents compute values, and `AFIR_Constant` represents constant values; these are value roles,
not disguised as four Op Traits;
`AFIR_TransferIn`/`AFIR_TransferOut` mark only the directions of transfer Ops such as `load/store`. The main role is not `space`, nor temporarily guessed by operand subscripts or Op names.

The combination relationships of the two label sets:

| Scenario | Graph/data role | Transfer direction | Description |
|---|---|---|---|
| Function input `%gm_in` | `AFIR_Input` | None | Only marks the external input endpoint, not meaning a GM→UB copy has occurred |
| `load %gm_in outs(%ub)` | `%gm_in` is Input; `load` is a transfer Op | `AFIR_TransferIn` | Reads external storage and writes the on-chip target, deriving queue/`que_id` |
| Intermediate compute `add/matmul/...` | `AFIR_Compute` | None | Reads and writes compute buffers, deriving buffer/`buf_id` |
| `store %ub outs(%gm_out)` | `%gm_out` is Output; `store` is a transfer Op | `AFIR_TransferOut` | Writes the on-chip source back to external storage, deriving queue/`que_id` |
| Temporary workspace write-back/reload | `AFIR_Compute` | `AFIR_TransferOut` or `AFIR_TransferIn` | Transfers may occur, but it is not a graph Output/Input |

Other capabilities add small Interfaces per actual consumers, without designing an all-semantics "mega interface":

| Interface status | Applicable Ops | Responsible for |
|---|---|---|
| `[New in this phase, requires full implementation]` `AFIRDataMoveInterface` | `load/store` and future transfer-like Ops | Reuses MLIR memory effects; direction fixed by the `AFIR_TransferIn/AFIR_TransferOut` Traits |
| `[New in this phase, requires full implementation]` `AFIRDestinationStyleInterface` | Unary/binary/ternary/variadic computation | Compute inputs, destinations, tied results, and result counts |
| `[New in this phase, requires full implementation]` `AFIRIndexingMapInterface` | Ops needing explicit mappings such as `load/store`, broadcast, reduce, split, concat, and gather | Validates the rank, offset, size, and stride correspondence between `indexing_maps` and endpoint views; adds no mapping attributes |
| `[New in this phase, requires full implementation]` `AFIRBroadcastInterface` | Binary, ternary, `broadcast`, and `select/where` | Broadcast axes and result shape derivation |
| `[New in this phase, requires full implementation]` `AFIRReductionInterface` | `max/min/sum/mean/prod/any/all` | Reduction axes, result rank, and read/write effects |
| `[New in this phase, requires full implementation]` `AFIRCastInterface` | `cast` | Source/target element type and layout preservation rules |
| `[Interface reserved this phase, returning unsupported when unimplemented]` `AFIRGatherInterface` | `gather` | Index tensors, axes, boundary modes, and index-dependent shapes |
| `[Interface reserved this phase, returning unsupported when unimplemented]` `AFIRSplitInterface` | `split`/`slice`-like Ops | Split axes, sections, each result's offset/size, and multi-result binding |
| `[Interface reserved this phase, returning unsupported when unimplemented]` `AFIRLayoutTransformInterface` | `transdata`/transpose-like Ops | Permutation, source/target formats, tile mappings, and layout changes |
| `[Interface reserved this phase, returning unsupported when unimplemented]` `AFIRMatmulInterface` | `matmul`/`batch_matmul` and bias/offset variants | M/N/K, batch dims, transpose flags, bias/offset, and Cube resource requirements |
| `[Interface reserved this phase, returning unsupported when unimplemented]` `AFIRConvolutionInterface` | `conv2d` and bias/offset variants | N/C/H/W, kernels, strides, dilations, padding, groups, and Cube resource requirements |
| `[New in this phase, requires full implementation]` `AFIRScalarInterface` | `scalar`, `index_expr` | Compile-time/runtime scalar sources, dtypes, and conversion rules; reserved Ops like `axpy` reuse it later |

## 3.3 This Phase's Op Capability Matrix

The current checkout's ODS/Bridge implemented set is mainly the first half of the table; `gather`, `split`/`slice`, `transdata`/transpose, and the matmul series already exist in
legacy Schedule/Codegen or the `ComputeType` enum, but have no corresponding AFIR ODS/Bridge/conversion yet. They must be explicitly listed in this design, handled per
`[Interface reserved this phase, returning unsupported when unimplemented]`, and must not be treated as supported capabilities this phase. "Entering AscendC" in the table means that after future inclusion in the full chain there must be corresponding
conversion/Capability diagnostics; undeclared supported combinations must return
`unsupported`, without generating half-finished IR.

| Op set | Role/form | Operands and results | destination, read/write, and alias | shape/layout rules | AscendC scope |
|---|---|---|---|---|---|
| `load` | `AFIR_TransferIn`; logical tensor or buffer-form memref | Logical 1->1; buffer form is source memref + destination memref -> 1 memref | Reads GM/external source, writes the UB destination; the result and destination are equivalent aliases | Same element type; must carry `indexing_maps : AffineMapArrayAttr`, with identity or non-trivial mappings given explicitly | MTE2/load pattern |
| `store` | `AFIR_TransferOut`; logical tensor or buffer-form memref | Logical 1->0/1 (per existing ODS); buffer form is source memref + destination memref -> no result | Reads the UB source, writes the GM/external destination; no result alias | Must carry source/destination `indexing_maps`; not inferred back from load | MTE3/store pattern |
| `scalar`, `index_expr` | `AFIR_Constant`; logical form | 0->1 shaped result | No memory effects; not participating in destinations | Scalar value attribute/expression legality; not expanded into global analyses | Only as Capability scalar inputs; no independent buffer materialization |
| `abs/exp/ln/sqrt/rsqrt/reciprocal/erf/tanh/relu/neg/sigmoid/logical_not/isnan/isfinite/leaky_relu` | `AFIR_Compute`; logical and destination-style buffer forms | Unary 1->1 | Reads input, writes destination/result; the buffer result and destination are equivalent | Unary same-shape; per-element layout must be mappable | Vector elementwise |
| `add/sub/mul/div/minimum/maximum/truediv/pow/bitwise_and/floor_div/gelu/sign/logical_or/logical_and` | `AFIR_Compute`; logical and buffer forms | Binary 2->1 | Reads two inputs, writes destination; only destination and result may alias | Broadcasting defined by `AFIRBroadcastInterface`; destination must be the broadcast result shape | Vector elementwise |
| `ge/eq/ne/gt/le/lt` | `AFIR_Compute`; logical and buffer forms | Binary 2->1, results usually `ui8` | Same as binary compute; comparison results do not alias inputs | Broadcasting as above, with result element types constrained by ODS | Vector compare |
| `clip_by_value` | `AFIR_Compute`; logical and buffer forms | Ternary 3->1 | Reads three inputs, writes destination; alias only with destination | Three inputs broadcast to the result; layout must provide index mappings | Vector elementwise |
| `select/where` | `AFIR_Compute`; logical and buffer forms | condition + two values -> 1 | Reads condition/values, writes destination; no implicit alias with any input | condition/value broadcast rules defined by the Interface | Vector select |
| `broadcast` | `AFIR_Compute`; logical and buffer forms | Unary 1->1 | Reads input, writes destination | Explicit target shape/layout; guessing axes from operand subscripts is forbidden | Vector broadcast |
| `concat` | `AFIR_Compute`; logical and buffer forms | variadic inputs + axis -> 1 | Reads all inputs, writes destination; no implicit alias with inputs | Dimensions equal except the concat axis; axis range checked | Vector concat |
| `[Interface reserved this phase, returning unsupported when unimplemented]` `gather` | `AFIR_Compute`; logical and buffer forms | data memref/tensor + index memref/tensor + axis -> 1 result | Reads data and indices, writes destination; no alias with inputs by default | Index-dependent shape; axis, negative index, out-of-bounds strategy, and batch dims must be explicit in `AFIRGatherInterface` | Capability selects Vector/SIMT per target; unsupported before registration |
| `[Interface reserved this phase, returning unsupported when unimplemented]` `indirect_load` | `AFIR_TransferIn`/`AFIR_Compute`; logical and buffer forms | source + index/offset tensor -> 1 destination/result | Reads the external source and index, writes the on-chip destination; no alias with source | The index/offset element type, boundaries, and vectorization mapping are defined by `AFIRIndexingMapInterface` | MTE2/Vector gather-load; unsupported before registration |
| `[Interface reserved this phase, returning unsupported when unimplemented]` `split`/`slice` | `AFIR_Compute`; logical and buffer forms | 1 input + axis/sections -> variadic results; buffer form is 1 input + N destinations -> N results | Reads one input, writes N destinations; each result is equivalent to its destination; results must not be defaulted as input view aliases | Split axis, sections, and offset/size must be complete; zero-copy alias allowed only with explicit disjoint view proof | Vector/transfer patterns; unsupported before registration |
| `[Interface reserved this phase, returning unsupported when unimplemented]` `transdata`/transpose | `AFIR_Compute`, optionally with `AFIR_TransferIn/Out` direction Traits; logical and buffer forms | source + permutation/format attrs -> 1 result; buffer form adds destination | Reads source, writes destination; no alias with source by default | `AFIRLayoutTransformInterface` provides permutation, ND/NZ/5HD formats, and tile mappings; ordinary broadcast rules must not be applied | TransData/transpose backend patterns; available formats decided by the target profile |
| `[Interface reserved this phase, returning unsupported when unimplemented]` `matmul`, `batch_matmul`, `matmul_bias`, `matmul_offset`, `matmul_offset_bias`, and batch variants | `AFIR_Compute`; Cube; logical and destination-style buffer forms | A, B, optional bias/offset + destination -> 1 result | Reads matrix inputs and optional bias/offset, writes destination; only result and destination may alias | `AFIRMatmulInterface` validates M/N/K, batch broadcasting, transpose_x1/x2, layout, dtype, and accumulator types | Cube/MatMul Capability; must provide tiling, workspace, and temporary resource requirements |
| `[Interface reserved this phase, returning unsupported when unimplemented]` `conv2d`, `conv2d_bias`, `conv2d_offset`, `conv2d_offset_bias` | `AFIR_Compute`; Cube; logical and destination-style buffer forms | input, weight, optional bias/offset + destination -> 1 result | Reads input/weight/bias/offset, writes destination; no alias with inputs | `AFIRMatmulInterface` cannot express convolution; `AFIRConvolutionInterface` must validate NCHW/NHWC, stride, dilation, padding, groups, and layout | Cube/Conv2D Capability; unsupported before the convolution interface and tiling are complete |
| `[Interface reserved this phase, returning unsupported when unimplemented]` `remove_pad`, `pad`, `round` | `AFIR_Compute`; logical and buffer forms | Unary input + pad/round attrs -> 1 result | Reads input, writes destination; no alias by default | Pad regions, fill values, round mode, and shape changes must be explicitly attributed; ordinary same-shape unary rules must not be applied | Vector/layout patterns; unsupported before registration |
| `[Interface reserved this phase, returning unsupported when unimplemented]` `axpy` | `AFIR_Compute`; logical and buffer forms | `x1,x2,alpha` -> 1 result | Reads two inputs and scalar alpha, writes destination; no alias with inputs | Broadcasting and alpha dtype/range defined by `AFIRBroadcastInterface`/`AFIRScalarInterface` | Vector elementwise; unsupported before registration |
| `max/min/sum/mean/prod/any/all` | `AFIR_Compute`; logical and buffer forms | input + axis -> 1 | Reads input, writes destination; in-place not forced | Reduction axis, result rank, and layout by `AFIRReductionInterface` | Vector reduce; explicit errors when Capability does not support |
| `[Interface reserved this phase, returning unsupported when unimplemented]` `argmax` | `AFIR_Compute`; Reduce; logical and buffer forms | input + axis -> value/index results (the result count is fixed by ODS) | Reads input, writes value/index destinations; each result aliases only its corresponding destination | axis, tie-break, index dtype, and result rank must be explicit | Vector/Cube/Target-specific reduce; unsupported before registration |
| `[Interface reserved this phase, returning unsupported when unimplemented]` `reduce_store` | `AFIR_TransferOut` + `AFIRReductionInterface` | reduce source + GM destination -> no result | Reads the on-chip source, performs the reduction and writes the GM destination; no implicit alias | The reduction axis and target shape must be proven by mappings | MTE3 + reduce backend; must not be mistaken for an ordinary store |
| `cast` | `AFIR_Compute`; logical and buffer forms | Unary 1->1 | Reads input, writes destination; no alias with inputs | Changes only allowed element types, with shape/layout unchanged | Vector cast |
| `symbolic_eval` | Non-data role | Symbolic inputs/results per existing ODS | No buffer bindings, not entering materialization | Validates only the expression and symbol scope | Not entering AscendC conversion |

This phase's current ODS has no separate `afir.input`/`afir.output` Ops, so no pseudo-Ops existing only for marking are invented. The Bridge marks per the following rules:

| Marking object | Role marking | Rule |
|---|---|---|
| Function entry block arguments, corresponding to externally passed GM tensors/memrefs | `AFIR_Input` | Written into `afir.arg_descs[arg_index]`; means only the graph input, not a completed GM→UB transfer |
| Block arguments serving as external output buffers | `AFIR_Output` | Written into the corresponding `arg_descs[arg_index]`; means only the graph output boundary, with actual write-back completed by `afir.store` destinations |
| `load` Op | Not marked `AFIR_Input`, marked `AFIR_TransferIn` | `load` is a transfer action; its external source value can simultaneously have `AFIR_Input` |
| `store` Op | Not marked `AFIR_Output`, marked `AFIR_TransferOut` | `store` is a transfer action; its external target value can simultaneously have `AFIR_Output` |
| Unary, binary, reduce, matmul, transdata, and other Ops producing computation results | `AFIR_Compute` | Result descriptors go into `result_descs`; even when the result ultimately connects to the function output, the Op itself is Compute |
| `scalar`, `index_expr`, and compile-time constants | `AFIR_Constant` | Not participating in Queue/Buffer resource creation |

Therefore, role-marked objects must be separated from resource-derived objects: `Input/Output` are decided by function boundaries and external connections, `TransferIn/TransferOut` by
`load/store`'s actual read/write directions, and `Compute` by compute Ops. The Bridge does not guess by Op name, but generates and validates these markings jointly from function arguments, `store` destinations, data flow, and
Schedule bindings.

## 3.4 Scalar Minimal Capability

This phase introduces no global `ScalarValueAnalysis`. Only a local, testable `[New in this phase, requires full implementation]` interface is provided:

```cpp
enum class ScalarKind { CompileTime, Runtime, NotScalar, Undetermined };
ScalarKind classifyScalar(mlir::Value value);
```

The judgment priority is fixed: `afir.scalar` with a legal static value or compile-time constant -> `CompileTime`; single-element tensor/memref read at runtime with an element type representable as
a scalar -> `Runtime`; explicitly non-single-value shaped values -> `NotScalar`; insufficient information, dynamic rank, or custom unknown Ops -> `Undetermined`.
`index_expr` is classified as `CompileTime` only when its expression is evaluable at compile time, otherwise `Undetermined`. Capability consumes only the classification result, without guessing from
`Value` pointers or Op names. Negative tests cover wrong attributes, dynamic values, and single-element but unproven memrefs. This minimal classification suffices for this phase's constants and Capability
inputs, without adding a complex type system for one-time needs.

# 4 Attribute Layering and Storage Binding

## 4.1 Target Attributes (the Tensor/Buffer Two-Layer Model)

The existing `AscTensorGroupsAttr` is converged into two canonical attribute categories: `TensorDescAttr` and `BufferDescAttr`. The two are not mutually exclusive kinds of
descriptors: the logical form needs only tensor descriptors; the buffer form needs tensor descriptors and buffer descriptors aligned by SSA positions.

- `TensorDescAttr` describes only tensor/value and Schedule semantics, keeping symbolic scheduling facts such as `repeats`, `strides`, and `vectorized_strides`;
- `indexing_maps : AffineMapArrayAttr` is carried explicitly by all `load/store`; even one-to-one transfers must write two identity maps, with rank-changing, transpose, slice, and broadcast using non-trivial maps;
- `BufferDescAttr` uniformly describes all resource fields, including ordinary queue/buffers, temporary buffers, and workspace;
- `BufferDescAttr` aligns with the same operand/result/destination subscripts as `TensorDescAttr`, no longer indirectly referencing the resource table through `TensorDescAttr.buffer_ref`;
- `buffer_id` is the resource fact itself; resource reuse is determined by `(func.func, resource domain, buffer_id, reuse_id)`, not depending on the address where the attribute resides.

Resource attributes hang directly on the Op/function boundaries that produce or consume SSA values. The function-level `workspace_plan` describes only workspaces/scratches without corresponding ordinary SSA values.
The concrete definitions:

```text
TensorDescAttr
  axis: ArrayAttr<IntegerAttr> = []
  repeats: ArrayAttr<ExprAttr> = []
  strides: ArrayAttr<ExprAttr> = []
  vectorized_axis: ArrayAttr<IntegerAttr> = []
  vectorized_strides: ArrayAttr<ExprAttr> = []
  role: RoleAttr (required)

indexing_maps : AffineMapArrayAttr (all load/store must carry)
  indexing_maps[0] = source view map
  indexing_maps[1] = destination view map
  The two maps share one transfer iteration space; identity must also be written explicitly

BufferDescAttr (the canonical description of all resources)
  space: SpaceAttr (required)
  buffer_id: i64 = -1
  reuse_id: i64 = -1
  slot_count: i64 = -1
  queue_depth: i64 = -1
  size_bytes_expr: Optional<ExprAttr>
  alignment_bytes: i64 = -1
  life_time_axis_id: Optional<i64>
```

The ODS contract frozen this phase is as follows; TableGen, Bridge, and golden IR must follow it:

| Definition | This phase's fixed content |
|---|---|
| `RoleAttr` | Enum `Input=0`, `Output=1`, `Compute=2`, `Constant=3`; `TensorDescAttr.role` is mandatory |
| `SpaceAttr` | Enum `GM=0`, `UB=1`, `L1=2`, `L2=3`, `L0A=4`, `L0B=5`, `L0C=6`; `VECTOR_*` is not put into space |
| `TensorDescAttr` | The 5 array parameters above + mandatory `role`; each array's length must match the corresponding view rank/axis rules; no `format`/`tile_mapping` this phase, with special layout Ops having a separate attribute design |
| `BufferDescAttr` | The 8 fields above; `size_bytes_expr` and `alignment_bytes` are mandatory only when the resource needs materialization; non-queue `queue_depth` must be `-1` |
| Descriptor containers | Uniformly use `ArrayAttr`, with elements being exactly `TensorDescAttr` or `BufferDescAttr`; no custom `ArrayAttr<...>` types are added |
| `indexing_maps` | Uses the existing `AffineMapArrayAttr`; only `load/store` mandatorily carries exactly two maps, with other Ops not auto-attached transfer maps |
| `FunctionRole` | Target enum `KernelBody=0` and `KernelEntry=1`, with textual values `kernel_body`/`kernel_entry`; the legacy `template` text and `Template` enum name are rejected after this phase's migration |

The corresponding TableGen parameters are frozen as follows; field order, types, defaults, and optionality must not be rewritten by individual implementations:

```tablegen
// AFIREnums.td
def AFIR_RoleEnum : I32EnumAttr<"Role", "AFIR value role", [
  I32EnumAttrCase<"Input", 0, "input">,
  I32EnumAttrCase<"Output", 1, "output">,
  I32EnumAttrCase<"Compute", 2, "compute">,
  I32EnumAttrCase<"Constant", 3, "constant">
]> {
  let cppNamespace = "::mlir::afir";
  let underlyingType = "uint8_t";
}

def AFIR_SpaceEnum : I32EnumAttr<"Space", "AFIR memory space", [
  I32EnumAttrCase<"GM", 0, "gm">,
  I32EnumAttrCase<"UB", 1, "ub">,
  I32EnumAttrCase<"L1", 2, "l1">,
  I32EnumAttrCase<"L2", 3, "l2">,
  I32EnumAttrCase<"L0A", 4, "l0a">,
  I32EnumAttrCase<"L0B", 5, "l0b">,
  I32EnumAttrCase<"L0C", 6, "l0c">
]> {
  let cppNamespace = "::mlir::afir";
  let underlyingType = "uint8_t";
}

// AFIRAttrs.td
def RoleAttr : AFIR_Attr<"Role", "role"> {
  let parameters = (ins "::mlir::afir::Role":$value);
  let assemblyFormat = "`<` $value `>`";
}

def SpaceAttr : AFIR_Attr<"Space", "space"> {
  let parameters = (ins "::mlir::afir::Space":$value);
  let assemblyFormat = "`<` $value `>`";
}

def TensorDescAttr : AFIR_Attr<"TensorDesc", "tensor_desc"> {
  let parameters = (ins
    OptionalArrayRefParameter<"int64_t">:$axis,
    OptionalArrayRefParameter<"ExprAttr">:$repeats,
    OptionalArrayRefParameter<"ExprAttr">:$strides,
    OptionalArrayRefParameter<"int64_t">:$vectorized_axis,
    OptionalArrayRefParameter<"ExprAttr">:$vectorized_strides,
    "RoleAttr":$role
  );
}

def BufferDescAttr : AFIR_Attr<"BufferDesc", "buffer_desc"> {
  let parameters = (ins
    "SpaceAttr":$space,
    DefaultValuedParameter<"int64_t", "-1">:$buffer_id,
    DefaultValuedParameter<"int64_t", "-1">:$reuse_id,
    DefaultValuedParameter<"int64_t", "-1">:$slot_count,
    DefaultValuedParameter<"int64_t", "-1">:$queue_depth,
    OptionalParameter<"ExprAttr">:$size_bytes_expr,
    DefaultValuedParameter<"int64_t", "-1">:$alignment_bytes,
    AFIR_OptionalInt64Parameter<"optional lifetime axis id">:$life_time_axis_id
  );
}
```

`TensorDescAttr`'s five array parameters default to empty; `role` is mandatory. `BufferDescAttr.space` is mandatory, and `size_bytes_expr` is optional but enforced non-empty by the
verifier when the resource needs materialization; `life_time_axis_id` may be omitted in ordinary queue/buffer descriptors, and must be explicitly written as
`-1` or a valid loop axis in temporary buffers and `workspace_plan`, with the remaining `int64_t` fields defaulting to `-1`. The custom assembly format can be implemented without changing the preceding parameters' order and optionality; descriptor
containers still use ordinary `ArrayAttr`, with the verifier checking that elements are exactly the corresponding attribute types.

The public Interface methods implemented this phase are also fixed to the minimal set:

```cpp
// All names below are in namespace ::mlir::afir. Role is the generated AFIR
// enum type. Data-move direction is an ODS trait (AFIR_TransferIn or
// AFIR_TransferOut); memory effects reuse MLIR's MemoryEffectsOpInterface.
::mlir::FailureOr<Role> getRole();
unsigned getNumDestinations();
::mlir::FailureOr<unsigned> getTiedResultIndex(unsigned destinationIndex);
::mlir::FailureOr<::llvm::SmallVector<::mlir::AffineMap>> getIndexingMapList();
::mlir::LogicalResult verifyIndexingMaps();
```

`AFIRRoleInterface`'s `getRole()` returns the canonical write-target's role; when destination and result descriptors coexist, the two must be consistent.
Logical tensor-form or missing descriptors return `failure()`, without faking default roles. `AFIRDataMoveInterface` inherits MLIR's
`MemoryEffectsOpInterface`, no longer copying memory-effect records or defining a second direction enum;
direction is uniquely provided by the `AFIR_TransferIn`/`AFIR_TransferOut` Traits. `AFIRDestinationStyleInterface` provides
destination/tied-result methods, and `AFIRIndexingMapInterface` provides map methods. `AFIRBroadcastInterface`, `AFIRReductionInterface`, and
`AFIRCastInterface` add only verifier-required dedicated query methods this phase, without adding generic "mega interfaces"; the Gather, Split, LayoutTransform,
Matmul, and Convolution interfaces remain reserved, returning only `unsupported` when unregistered.

`AFIRBroadcastInterface::verifyBroadcastShape()` is currently implemented, covered by `broadcast` for both logical tensor-form and
buffer-form; buffer-form additionally validates destination/result tying, exposing input read and
destination write effects through MLIR's `MemoryEffectsOpInterface`. Other broadcast-related Ops (such as conditional `select/where`) are still integrated separately per later Op tasks.

Meanwhile, the standard tensor/memref forms of `load/store/add` have been restored to ODS canonical element-type constraints: data transfers share
`I8/UI8/I16/UI16/I32/UI32/I64/UI64/F16/F32`, and `add` uses `I16/I32/F16/F32`. The migration-period AscendC
`GlobalTensor/LocalTensor` shaped intermediates remain parseable, with their capability checks continuously handled by later Capability/Conversion verifiers, avoiding mistaking
legacy typed intermediates for standard memref buffer-form.

`getIndexingMapList()`'s naming avoids the `getIndexingMaps()` accessor that ODS generates for the `indexing_maps` attribute. The standard `memref` buffer-form's
`load/store` must provide exactly two maps through the verifier; the existing AscendC `GlobalTensor/LocalTensor` typed intermediates serve only as a migration compatibility boundary and are not yet forced to have maps, tightening later once their producers uniformly generate memrefs.

The verifier's stable error categories are fixed as `MissingDescriptor`, `DescriptorCountMismatch`, `DescriptorTypeMismatch`,
`InvalidRole`, `InvalidSpace`, `InvalidBinding`, `InvalidLifetime`, `InvalidIndexingMaps`, `InvalidAlias`,
`InvalidReturnBoundary`, and `UnsupportedOperation`. Diagnostics must include the owner, operand/result/destination index, and field name;
function roles, function signatures, or canonical `store` return values violating conventions uniformly use `InvalidReturnBoundary`.

The minimal attachment combinations per Op scenario:

| Scenario | Required attributes | Optional attributes |
|---|---|---|
| logical form computation | `TensorDescAttr` | None |
| buffer-form computation | `TensorDescAttr` + `BufferDescAttr` aligned per operand/result/destination | `indexing_maps` per Op capability needs |
| One-to-one mapped `load/store` | source/destination-aligned `TensorDescAttr` + `BufferDescAttr` + two identity `indexing_maps` | None |
| Non-one-to-one transfer/transform Ops with rank/shape/index changes | source/destination-aligned `TensorDescAttr` + `BufferDescAttr` + non-identity `indexing_maps` | None |
| Function-level workspaces, temporary buffers, or external resource tables | `BufferDescAttr` arrays | No ordinary value descriptors needed |

Therefore the logical form touches only `TensorDescAttr`; the buffer form reads both descriptors on the same operand/result/destination subscript. Resource fields are no longer duplicated between
`TensorDescAttr` and `BufferDescAttr`.

The Bridge selects the legacy `que_id` or `buf_id` to write into `BufferDescAttr.buffer_id` per the Op's role and transfer direction, keeping `tensor_id`,
`position_id`, `alloc_type`, `que_id`, `buf_id`, and other original fields in the DTO for validation and diagnostics. `indexing_maps` describes only cross-view index relationships,
without carrying dynamic offset/size/stride.

## 4.2 Attribute Attachment Positions and Multi-Result Rules `[New in this phase, requires full implementation]`

This section solves only the problem of "where the split descriptors attach and how they correspond to SSA values", without adding resource semantics. The `memref` type expresses the operable
buffer type and the derived memory space; `TensorDescAttr` expresses tensor layout, Schedule expressions, and role; `BufferDescAttr` expresses resources.
Since SSA values themselves cannot directly carry arbitrary
dialect attributes, descriptors hang as array attributes on Ops or function boundaries, and must be aligned by result, operand, or destination index.

- Each Op producing SSA results carries `TensorDescAttr`s and `BufferDescAttr`s aligned by result index in `afir.result_descs` and `afir.result_buffer_descs` respectively; multi-results must have the same number of descriptors.
- Function block arguments use `afir.arg_descs` and `afir.arg_buffer_descs`, aligned by argument index. KernelBody returns no tensor/memref,
  with function types unified as `() -> ()`; external outputs are written back to GM through `afir.store` destinations, and the function no longer maintains `return_descs` or `return_buffer_descs`.
- Destination-style Ops carry descriptors by destination operand index in `afir.destination_descs` and `afir.destination_buffer_descs`; the result descriptors' binding relationship is returned by
  `AFIRDestinationStyleInterface`, not depending on the implicit trailing position of the `outputs` array.
- Every buffer-form result, argument, operand, and destination must simultaneously have tensor and buffer descriptors; failing when the two arrays' lengths differ,
  resource fields are missing, or the same resource key's fields are incompatible.
- `load/store` must use the existing `indexing_maps : AffineMapArrayAttr` to store source/destination view index mappings; `indexing_maps[0]` and `[1]`
  share the same transfer iteration space. offset/size/stride are not stored in that attribute, but expressed by the source/destination's view-producing Ops, memref layouts, or their
  dynamic SSA operands; `memref.subview` is only an optional implementation, not an AFIR mandate. The source/target
  layout fields are still provided by the corresponding `TensorDescAttr`s, with the transfer direction not redundantly stored in that attribute but decided by the ODS
  `AFIR_TransferIn`/`AFIR_TransferOut` Traits. When `store` has no result, the target descriptor still goes in
  `destination_descs`, and must not hang information on a non-existent result.
- Code reading legacy `outputs` before migration completes must simultaneously validate canonical descriptors; any inconsistency fails immediately, reporting the op, result index, and source.

The attributes' uses in the pipeline:

| Attribute | Generated by | Used where | Problem solved |
|---|---|---|---|
| `result_descs` + `result_buffer_descs` | The ScheduleToAfir Bridge | The AFIR verifier, `AFIRMemoryAllocatePass`'s binding and materialization stages | Determines each computation result's tensor layout, role, and resource facts |
| `operand_descs` + `operand_buffer_descs` | The ScheduleToAfir Bridge | Operand read/write effects, Capability queries, and materialization | Clarifies each input operand's tensor/layout and resource facts |
| `arg_descs` + `arg_buffer_descs` | The Bridge at function entry modeling | Binding apply, and materializing function arguments into GlobalTensor/LocalTensor | SSA block arguments have no defining Op and need an independent descriptor source |
| `destination_descs` + `destination_buffer_descs` | The Bridge per the Schedule's destination bindings | destination-style verifiers, tied/alias validation, and buffer resource binding | Clarifies which destination `outs(%dst)` corresponds to; guessing by operands' trailing positions is forbidden |
| `workspace_plan` | The Bridge, selection, or owner scope | Workspace/scratch materialization and lifecycle validation without SSA owners | Carries function-level workspace resources, without replacing Ops' buffer descriptors |
| `indexing_maps` | The Bridge per `load/store`'s source/target views, with two identity maps also generated explicitly | `load/store` verifiers, transfer materialization, and MTE2/MTE3 conversion | Expresses only source/destination index relationships; not duplicating subview offset/size/stride, layout/format, or direction |

The boundaries between the two must keep the following relationships:

| Attribute | Describes | Example | Not responsible for |
|---|---|---|---|
| `TensorDescAttr`'s layout/Schedule fields | A tensor/memref's own tensor semantics | `axis`, `repeats`, `strides`, `vectorized_axis`, `vectorized_strides` | Not describing resource requests, queue/buffer IDs, or another tensor's shape; format/tile is separately defined by later special layout Ops |
| `indexing_maps` | The index relationship from source view to target view | Two `AffineMap`s sharing an iteration space, such as identity, permutation, or broadcast maps | Not copying source/target layouts, not storing subview ranges, not storing `TransferIn/TransferOut` |
| `BufferDescAttr` | One bindable or requestable resource | `space`, `buffer_id`, `reuse_id`, slot/depth, size/alignment, lifetime | Not describing a tensor's repeats/strides or the Op role |

The verifier combines the three: first validating source/destination's `TensorDescAttr` and `BufferDescAttr` separately, then validating that `indexing_maps` can be legally realized on the two views. `transdata`/
transpose's format changes belong to `TensorDescAttr`'s layout field + `AFIRLayoutTransformInterface`; if it also performs external-to-on-chip transfers, layering
the `AFIR_TransferIn/AFIR_TransferOut` Traits on top, rather than stuffing format or direction into `indexing_maps`.

The consumption order is fixed: the Bridge generates descriptors → the verifier checks counts, types, and aliases → binding apply generates `StorageView`s → the memref materialization pass
reads `TensorDescAttr`/`BufferDescAttr`/`indexing_maps` → AscendC conversion generates backend resources and calls. Capability does not directly read the legacy
`AscTensorGroupsAttr` or legacy `TensorInfo`.

`destination_descs` and `destination_buffer_descs` are not a second fact that can be modified independently of SSA values. They must be consistent with the destination value's
`arg_descs`/`arg_buffer_descs` or the defining Op's `result_descs`/`result_buffer_descs`; binding apply fails immediately when descriptors' tensor layouts, resource fields, or resource keys conflict.

`indexing_maps`' determinism validation rules:

1. `load`/`store` must have exactly two maps, corresponding to source and destination; missing, duplicated, mis-ordered, or rank-mismatched maps fail the verifier.
2. Identity transfers must also explicitly write two identity maps; the verifier generates no default maps, and does not guess maps from operand order.
3. `indexing_maps` expresses only the affine relationship from the shared transfer iteration space to source/destination indexes; dynamic offset/size/stride must come from actual views or their SSA
   operands, and must not be encoded into custom fields outside the maps.
4. The Bridge, binding application, and AscendC materialization all directly consume the same set of maps; store's map direction is still the current Op's source view -> destination view, without requiring inversion.

The following is this phase's target IR example spanning entry, transfer, computation, and write-back; types and irrelevant attributes are omitted:

```text
func.func @f(%gm_in, %gm_out, %ub_dst, %out_dst)
    {afir.arg_descs = [
       tensor_desc(role=Input), tensor_desc(role=Output),
       tensor_desc(role=Input), tensor_desc(role=Output)],
     afir.arg_buffer_descs = [
       buffer(space=GM, buffer_id=-1), buffer(space=GM, buffer_id=-1),
       buffer(space=UB, buffer_id=1, slot_count=2, queue_depth=2),
       buffer(space=UB, buffer_id=3)]} {
  %x = afir.load %gm_in outs(%ub_dst)
       {afir.operand_descs = [tensor_desc(role=Input)],
        afir.operand_buffer_descs = [buffer(space=GM, buffer_id=-1)],
        afir.destination_descs = [tensor_desc(role=Input)],
        afir.destination_buffer_descs = [buffer(space=UB, buffer_id=1, slot_count=2, queue_depth=2)],
        indexing_maps = [
          affine_map<(d0) -> (d0)>,
          affine_map<(d0) -> (d0)>]}
  %y = afir.add %x, %x outs(%out_dst)
       {afir.operand_descs = [tensor_desc(role=Input), tensor_desc(role=Input)],
        afir.operand_buffer_descs = [buffer(space=UB, buffer_id=1), buffer(space=UB, buffer_id=1)],
        afir.result_descs = [tensor_desc(role=Compute)],
        afir.result_buffer_descs = [buffer(space=UB, buffer_id=3)],
        afir.destination_descs = [tensor_desc(role=Compute)],
        afir.destination_buffer_descs = [buffer(space=UB, buffer_id=3)]}
  afir.store %y outs(%gm_out)
       {afir.operand_descs = [tensor_desc(role=Compute)],
        afir.operand_buffer_descs = [buffer(space=UB, buffer_id=3)],
        afir.destination_descs = [tensor_desc(role=Output)],
        afir.destination_buffer_descs = [buffer(space=GM, buffer_id=-1)],
        indexing_maps = [
          affine_map<(d0) -> (d0)>,
          affine_map<(d0) -> (d0)>]}
}
```

In this example, `arg_descs`/`arg_buffer_descs` describe the four function entry tensors and their resource facts; `load`'s two `indexing_maps` explicitly describe the
GM-to-UB one-to-one index mapping, and the target `destination_buffer_descs[0]` decides the queue/`que_id`; `add`'s `result_descs[0]` and
`result_buffer_descs[0]` describe `%y`, while `destination_descs[0]` and `destination_buffer_descs[0]` describe `%out_dst`, with the two validated as tied/alias by
`AFIRDestinationStyleInterface`; `store` has no result, so it describes the GM write-back only through operand/destination descriptors and `indexing_maps`.

The current AFIR buffer-form `add` syntax can be written as:

```text
%r = afir.add %a, %b outs(%dst) : (memref<...>, memref<...>, memref<...>) -> memref<...>
```

Here only `%r` is the SSA result; `%dst` is the caller-provided destination memref, also the computation's write buffer, not a second result.
The verifier requires `%r` and `%dst` types to be consistent, with `AFIRDestinationStyleInterface` marking the two as tied/alias. Therefore, `add`'s result description goes in
`result_descs[0]` and the destination description in `destination_descs[0]`. `load`'s target description goes in `destination_descs[0]`, with the source/target
rank-changing correspondence in `indexing_maps`; `store` describes the write-back target through `destination_descs[0]` and
`destination_buffer_descs[0]` even without a result. All of the above are new interfaces this phase, with final names and ODS attachment methods landing in sync with the one-shot migration of the existing `outputs`.

## 4.3 Role-to-Position and Queue/Buffer Inference

Roles decide resource usage, and `space` decides the storage hierarchy. Queue/Buffer are not stored as independent AFIR attributes, but derived deterministically per the following rules:

| Data role/transfer direction | Typical legacy Position | AscendC materialization location | Resource domain derivation and legacy ID source |
|---|---|---|---|
| `load` + `AFIR_TransferIn` (external source endpoints may carry `AFIR_Input`) | `VECTOR_IN` | `VECIN` | Derived as queue, writing into the corresponding `BufferDescAttr.buffer_id = que_id` |
| `store` + `AFIR_TransferOut` (external target endpoints may carry `AFIR_Output`) | `VECTOR_OUT` | `VECOUT` | Derived as queue, writing into the corresponding `BufferDescAttr.buffer_id = que_id` |
| Ordinary compute Ops, `AFIR_Compute` | `VECTOR_CALC` | `VECCALC` | Derived as buffer, writing into the corresponding `BufferDescAttr.buffer_id = buf_id` |
| `AFIR_Constant` | Decided by the Schedule's storage | Decided by storage/target | No automatic queue creation; when transferred into UB via load, derived from load's TransferIn role |

`VECTOR_IN/VECTOR_OUT/VECTOR_CALC` are the backend mapping of roles to AscendC `TPosition`, not three memory spaces. Canonical buffer-form consumers
query `AFIRRoleInterface` (plus the `AFIR_TransferIn`/`AFIR_TransferOut` direction Traits) at resource validation; roles serve only to confirm canonical target
semantics, with the resource domain still decided jointly by `space` and the Transfer trait, then reading `BufferDescAttr.buffer_id`. The legacy `AllocType` serves only consistency validation, failing when roles conflict with legacy values; new AFIR consumers do not read `AllocType`.

`AFIR_Input`/`AFIR_Output` represent only the graph's input/output endpoints; appearing alone they cannot prove a transfer occurred, and cannot select `que_id` or `buf_id` by endpoint names alone.
When endpoints explicitly connect to `load/store`, the endpoint roles and `AFIR_TransferIn/AFIR_TransferOut` jointly confirm a queue transfer; if an endpoint directly serves as a
GM argument or result without a transfer Op, no queue is automatically created from `Input/Output`. The existing Schedule's `Position`, `AllocType`, and corresponding IDs must still be consistent with this
derivation, otherwise the Bridge fails. Therefore, AFIR does not serialize an independent resource domain field: the resource domain is derived from the roles and directions of `load/store/compute`, with resource numbers and
other resource fields uniformly landing in the `BufferDescAttr` aligned with the corresponding SSA positions; `TensorDescAttr` no longer stores resource reference fields.

## 4.4 ID Scopes, Conflicts, and Reverse Mapping

The resource key's scope is "a single `func.func` symbol + the resource domain derived from the Op role + `BufferDescAttr.buffer_id`". Thus `que_id=1` and `buf_id=1`,
although both may finally write `buffer_id=1`, come from the Transfer/queue domain and the Compute/buffer domain respectively, so the internal resource table must keep two keys and merging is forbidden.
The Bridge DTO stores the original `que_id`, `buf_id`, and derivation sources for diagnostics and tracing.

- Records with the same scope, same derived resource domain, and same `buffer_id` must have compatible memory space, element type, layout, alignment, and slot counts; otherwise fail.
- Negative values mean unallocated; unallocated values must not be faked as 0, nor enter the materialized resource table.
- When `que_id` and `buf_id` are both non-negative, exactly one must be selected into `buffer_id` by the legacy `AllocType` and role; failure when undeterminable, when roles conflict with AllocType, or when the two IDs
  point to the same logical tensor.
- No internal renumbering depending on traversal order. Domain labels exist only in the Bridge/materialization stages' internal keys, not serialized as AFIR attributes.

## 4.5 `que_buf_num` and `que_depth`

`que_buf_num -> BufferDescAttr.slot_count`, meaning `InitBuffer`'s slot count, with legal values `>=1`. `que_depth -> BufferDescAttr.queue_depth`, meaning the queue
pipeline depth, with legal values being queue and `>=1`. `slot_count=2` means only double buffering, and cannot imply `queue_depth=2`; the two must be kept separately. When a queue record lacks either field,
the Bridge returns a locatable error; a buffer record's `queue_depth` must be empty. Backend materialization must not swallow missing fields with fixed values, and target profile defaults may be added only after an explicit
compatibility strategy in the future.

## 4.6 `BufferDescAttr`: Unified Resource Description and Migrating Temporary Buffer Lifecycles

This phase directly deletes the legacy attribute names and legacy attachment methods, without dual-track round-trip compatibility; but deleting `TmpBufDescAttr/tmp_buffers` **does not mean deleting temporary
buffers' lifecycle semantics**. The legacy `TmpBufDesc.life_time_axis_id` participated in temporary buffer grouping and reuse, and must be migrated as-is into canonical `BufferDescAttr`:

- Delete the common `tmp_buffers` attribute from `AFIR_CommonAttrs`;
- Delete `TmpBufDescAttr` and `TmpBufDescArrayAttr`;
- Delete builders', parsers', verifiers', and the backend's reads and writes of these two legacy names;
- The Bridge maps `TmpBufDesc.size` to `size_bytes_expr` and `TmpBufDesc.life_time_axis_id` to
  `life_time_axis_id`;
- No round-trip or implicit importer of legacy attributes is kept. Legacy attribute leftovers fail ODS/Bridge checks directly, until callers complete migration.

The migration basis is the legacy allocator's actual behavior: `BufQueAllocator::InitNodeTmpBuffInfo` writes `life_time_axis_id` into temporary buffers'
`group_id`; a value of `-1` participates in API-level scratch reuse by node use intervals, and non-negative values enter the corresponding loop-level `kLoopTmpBuff` grouping. Therefore,
`life_time_axis_id` is not a diagnostic field, and cannot be replaced by generic derivation of "SSA definition to last use".

The new design keeps only one canonical resource description attribute. It represents both the Schedule-bound queue/buffers and temporary buffers/workspaces; ordinary SSA values
carry `BufferDescAttr` directly in their corresponding operand/result/destination descriptors, and only workspaces without corresponding SSA owners appear in
`afir.workspace_plan`:

```text
BufferDescAttr
  space: GM | UB | L1 | L2 | L0A | L0B | L0C
  buffer_id: int64 (filled on Schedule binding; -1 means unallocated)
  reuse_id: int64 (filled on Schedule binding; -1 means no reuse)
  slot_count: int64 (filled when queue/buffer needs it)
  queue_depth: int64 (filled when queue needs it)
  size_bytes_expr: ExprAttr (mandatory for internally requested resources)
  alignment_bytes: int64 (mandatory for internally requested resources)
  life_time_axis_id: int64 (mandatory for temporary buffers/workspace)

operand_buffer_descs/result_buffer_descs/destination_buffer_descs = ArrayAttr<BufferDescAttr>
afir.workspace_plan = ArrayAttr<BufferDescAttr>
```

`life_time_axis_id` is a lifecycle **scope/grouping constraint**, not a lifecycle start/end position:

| Value | Legacy semantics | The new pass's handling |
|---|---|---|
| `-1` | API/function-level temporary buffer | Scoped by the function/Kernel call; following the Schedule's given use intervals, with reuse allowed only when non-overlapping and other attributes are compatible |
| `>= 0` | loop-level temporary buffer, the value being the loop axis id | Can be grouped and reused only within the same loop axis scope; must not be merged with `-1` or other axes' plans |

Therefore it cannot be inferred or omitted by the `ResourceRequirements` provider alone. The Schedule/legacy `TmpBuffer` is the validated source of lifecycle facts; Capability
providers provide only size, alignment, and space resource requirements, and selection/Bridge must merge `life_time_axis_id` from the scheduling context into
`BufferDescAttr`. For provider temporary resources without Schedule bindings, selection must write `-1` or an explicit loop axis per a clear owner (Op/region/function); missing, negative (except `-1`), or cross-region unresolvable values fail directly, without defaulting to API level.

`reuse_id` and `life_time_axis_id` are two independent constraints: `reuse_id` expresses the sharing/reuse relationship the Schedule already decided, while `life_time_axis_id` bounds the visible
lifecycle scope. When both exist, they must match simultaneously; reuse across lifecycle groups merely because `reuse_id` matches is not allowed. Within one lifecycle group,
`size_bytes_expr` (taking the maximum requirement or per the existing allocator rules), `alignment_bytes`, `space`, element type/layout, and binding compatibility must also be validated;
conflicts fail immediately, without automatically expanding lifecycles or implicitly copying.

`BufferDescAttr` is the DTO's serializable representation after the implementation is selected; it is not one runtime allocation. `AFIRMemoryAllocatePass` reads the attribute to complete resource grouping,
and materializes resources into the function/loop's corresponding AscendC scopes; this phase adds no runtime free, reusing the existing allocator/codegen scope management. API-level resources
are valid within the Kernel call scope, loop-level resources within the corresponding loop iteration scope, and must not be used by later disjoint scopes after leaving their scope.

Attachment and indexing must also stay deterministic: an Op's `afir.operand_buffer_descs[i]`, `afir.result_buffer_descs[i]`, and
`afir.destination_buffer_descs[i]` correspond to the `i`-th SSA operand/result/destination respectively; a function's `afir.workspace_plan[i]` corresponds to the `i`-th
workspace requirement. Array order is written by the Bridge in Schedule descriptor order, and must not be reordered by `Operation *` addresses or unordered container orders.
`binding`, `life_time_axis_id`, and size/layout validations all use owner + index as the diagnostic context.

The corresponding provider-side DTO uses the
`ResourceRequirements` already defined in [the Capability query implementation design](2026-08-05-ascend-instruction-registry-and-capability-query-implementation-design_en.md), carrying only requirement facts, without MLIR
`Operation *` or allocated pointers. It contains `TemporaryBufferRequirement`, the optional `WorkspaceRequirement`, and
`ExecutionResourceRequirement` result categories. Their landing points in canonical AFIR are fixed as:

| Capability result | Canonical AFIR landing point | Rule |
|---|---|---|
| `TemporaryBufferRequirement` | The producing Op's `BufferDescAttr`, or `afir.workspace_plan[i]` when there is no SSA owner | `sizeInBytes`, `alignmentBytes`, and `memorySpace` merge into `size_bytes_expr`, `alignment_bytes`, and `space`; `life_time_axis_id` must be provided by Schedule/owner |
| `WorkspaceRequirement` | `func.func`'s `afir.workspace_plan[i]` | Not hung on ordinary operands/results; lifecycle validated by the function ABI/owner |
| `ExecutionResourceRequirement` | The selection result's provider-owned requirement, consumed by conversion/ABI | Not disguised as buffer size, and not written into `BufferDescAttr`'s storage fields |

`BufferDescAttr` is AFIR's only storage resource fact carrier, also both the Capability provider's input and selection's output. The provider returns
`ResourceRequirements`, and selection must merge and validate conflicts per the preceding table; later materialization reads only canonical descriptors and the selected execution resource
requirements, no longer reading `tmp_buffers`.

The current ScheduleToAfir is still the legacy Schedule's adaptation bridge and has not yet called providers in MLIR; therefore this phase freezes only the persistence protocol, without claiming
that `ResourceRequirements -> BufferDescAttr` is connected. After the Schedule migrates to MLIR in the future, the call order is fixed:

1. Schedule/owner first constructs the read-only `ResourceOwnerContext`, containing `owner_kind` (Op, region, KernelBody), the owner's stable id, the owning function,
   the optional `loop_axis_id`, and a stable `ordinal`; providers are not responsible for inferring these fields.
2. selection calls `queryResource(op, context, request)` after canonical descriptors complete binding validation; the provider returns only
   `ResourceRequirements`' size, alignment, memory space, and execution resources, without returning lifecycle groupings.
3. `TemporaryBufferRequirement`s with SSA owners are written into that Op's corresponding `BufferDescAttr`; temporary buffers without SSA owners and all
   `WorkspaceRequirement`s are stably sorted by `owner_kind + ordinal` and written into `func.func`'s `afir.workspace_plan`.
4. selection writes `ResourceOwnerContext.loop_axis_id` into `life_time_axis_id`; function/KernelBody-level owners use `-1`, failing on missing or unresolvable values, with default filling forbidden. `WorkspaceRequirement`'s lifecycle belongs to the ABI/owner contract, not provider capability facts.

Therefore the provider's current "has interface, no callers" is the expected state, not constituting an implemented capability of this phase's AFIR pipeline; when truly connected,
`ResourceOwnerContext` construction, call sites, attribute merging, and corresponding positive/negative tests must be added.

`size_bytes_expr` is the requested resource's byte count, not an element count; `alignment_bytes` is the byte alignment requirement. Both must complete checked arithmetic in static cases,
and must stay as controlled expressions in dynamic cases, without being directly converted into unbounded integers. The lifecycle field must also remain a compile-time fact, not converted into runtime-unknown values.

`size_bytes_expr`'s handling rule: the Bridge must fill symbolic expressions for resources the Schedule knows; when the current Schedule bridge's legacy `ScheduledResult` has no independent size field,
it constructs the byte count expression from the retained `repeats` and element byte sizes, failing directly when it cannot be safely constructed. `vectorized_strides`, view layout, and similar fields describe access methods,
serving as no extra factors in the current resource request byte count formula; `alignment_bytes` is also separately checked-checked at the resource materialization stage, rather than written back into the size formula.
Other producers directly constructing canonical AFIR can provide equivalent static or symbolic expressions. The expression must not be left empty, nor silently overridden by another source in passes.
`AFIRMemoryAllocatePass` directly reads the expression, resolving its symbols into `TilingData` members,
`AxisAttr`/loop SSA, or static constants, generating checked index/byte-size SSA; `TilingData` is the ABI carrier of dynamic values, not a second resource fact.
Expressions and TilingData field names need no separate "write-back Attr" stage, resolving once at materialization.

Therefore this phase's fact flow is:

```text
Bridge(Schedule BufferDescAttr.size_bytes_expr)
  -> AFIR dialect verifier
  -> AFIRLoopGeneratePass
  -> AFIRMemoryAllocatePass
       1. applyCanonicalStorageBindings
       2. resolve size_bytes_expr + materialize scheduled resources
  -> SelectImplementationPass
       1. Capability Provider(ResourceRequirements)
       2. merge requirement into BufferDescAttr/workspace_plan
  -> ConvertAFIRToAscendCPass
       1. materialize implementation-specific scratch/workspace
       2. lower selected API
```

Deleting legacy attributes loses no temporary buffer, workspace, alignment, or lifecycle information; if providers, Schedule bindings, or owners do not provide complete requirements,
selection must fail, without generating empty plans, defaulting `life_time_axis_id=-1`, or keeping the legacy `tmp_buffers`.

## 4.7 This Phase's Binding Application

This phase does not require registering binding application as an independent pass. The recommendation is adding an explicit
`applyCanonicalStorageBindings()` stage inside the existing `AFIRMemoryAllocatePass`: reading the Schedule-produced, SSA-position-aligned `TensorDescAttr/BufferDescAttr`, building a stable resource table,
associating each SSA value with a `StorageView` (resource key, offset, size, stride), and validating all descriptors. This internal stage re-computes no lifecycles and
decides no new reuse relationships, but must carry `BufferDescAttr.life_time_axis_id` as-is into the resource table, validating its consistency with `reuse_id` and loop/region scopes;
temporary buffers' lifecycles must not be dropped because the new IR uses memrefs. Same-`reuse_id` reuse relationships directly follow Schedule results; missing bindings, inconsistent descriptors,
missing/illegal `life_time_axis_id`, dynamically unsafely evaluable sizes, or checked arithmetic overflow fail. Traversal uses the stable order of block order + result index.

`[Future evolution, not pre-embedded]` If future non-AscendC backends or independent passes consuming `StorageView` before materialization appear, a separate design extracts
`AFIRStorageBindingApplyPass`; this phase does not pre-embed that pass.

## 4.8 Merging Binding Application with the Existing `AFIRMemoryAllocatePass`

The current [`AFIRMemoryAllocate.cpp`](../../conversion/AFIRToAscendC/AFIRMemoryAllocate.cpp) is not an equivalent implementation of 4.7, but a legacy path bundling multiple layers of responsibilities:

Two existing chains need special distinction: the current MLIR `AFIRMemoryAllocatePass` **does not read** `life_time_axis_id`; it aggregates queue resources only by `reuse_id`,
then derives `firstProducer/lastConsumer` through SSA producer/use operation order, requiring lifecycles within the same block. The real consumer of
`life_time_axis_id` is the legacy `BufQueAllocator -> MemReuseManager`: the former writes it into `TmpBuffInfo.group_id`, and the latter distinguishes API-level
`kTmpBuff` from loop-level `kLoopTmpBuff` by it, with legacy codegen's `ApiCall::Init` looking up allocated temporary buffer ids by axis. Therefore, canonical
buffer-form migration cannot claim "reusing the existing MLIR pass's lifetime implementation"; the merged Pass must integrate the Schedule's axis facts into resource grouping, keeping
legacy semantic equivalence.

| Current `AFIRMemoryAllocatePass` logic | Ownership in this design | Migration handling |
|---|---|---|
| Checking `afir.loop_generated`, traversing AFIR | loop prerequisite | Only validates the current `KernelBody` has completed loop materialization; logical/tensor-form rewrites no longer supported |
| Reading `outputs: AscTensorGroupsAttr`, selecting `que_id/buf_id` by `AllocType` | 4.7's internal binding stage | Changed to reading operand/result/destination-aligned `BufferDescAttr`; legacy attribute leftovers error directly |
| `collectLocalTensors`, `buildMemoryGroups` | The materialization stage's resource table construction | Re-computes no reuse/lifetime; uses `BufferDescAttr`'s `reuse_id` and `life_time_axis_id`, doing only compatibility checks, lifecycle scope validation, and deterministic grouping |
| `createResources` | The same pass's AscendC materialization stage | Keeps AscendC `Pipe/Queue/TBuf` creation, with resource domains from role derivation and numbers from `buffer_id`; the binding stage itself must not create AscendC Ops |
| `createLocalBuffers`, `getOrCreateGlobalTensor` | The same pass's AscendC materialization stage | Kept as the materialization logic of memref views into `LocalTensor/GlobalTensor`, reading `StorageView` and SSA-aligned descriptors |
| `rewriteScheduledOperations`, deleting logical boundaries | The new buffer-form/AscendC materialization path | The new Bridge already generates memref operands/destinations, no longer performing legacy tensor→buffer rewrites; only memref→AscendC types and resource binding |

Therefore, the target chain can register only one merged pass, with two non-confusable stages inside:

```text
ScheduledResult -> Bridge(buffer-form AFIR)
  -> AFIRMemoryAllocatePass
       1. applyCanonicalStorageBindings (backend-neutral, keeping `life_time_axis_id`)
       2. materializeAscendCResources (AscendC-specific, materializing per lifecycle group)
  -> Selection -> Conversion
```

The migrated `AFIRMemoryAllocatePass` accepts only canonical buffer-form. Tensor-form, `outputs`, `AscTensorGroupsAttr`, or legacy
`tmp_buffers` in the input fail with `failure()` immediately, keeping no legacy branch within the same pass and providing no round-trip importer. The pass validates all
operand/result/destination descriptor arrays at function level first, before any IR rewrite; missing descriptors, inconsistent array lengths, or resource field conflicts generate no partial resources.

After canonical mode succeeds, the existing `afir.memory_allocated` marker is set for later stages such as `AFIRPipelineSync`; the new
`afir.ascendc_materialized` marker prevents canonical mode's repeated execution. Both markers' setting must happen after the whole function's materialization succeeds, not mid-way.

> **Erratum (2026-09-14, AFIR public-surface refactoring acceptance 8)**: the four stage
> marker attributes described in this section (and below in "repeated runs should fail on the
> `afir.ascendc_materialized` marker", and above in "checking `afir.loop_generated`") **have all been deleted**, with the criterion changed to asking the IR directly: materialized functions carry `ascendc` dialect ops, and loop-materialized
> functions carry `#afir.axis_binding`. The reason is D5 — pass execution status is neither payload nor candidate identity and should not
> appear in `afir`'s public namespace; also, a fully correct form of hand-written IR merely lacking markers would be misjudged as
> "never run". The criteria and their boundaries are in `conversion/AFIRToAscendC/LoweringStage.h`.

Canonical mode's temporary resource handling order is fixed: first build lifecycle groups by `life_time_axis_id`, then build reuse records within groups by `reuse_id` and the stable
`BufferDescAttr` appearance order, finally checking size/alignment/memory-space/layout/binding compatibility and creating AscendC resources. `-1`, different
loop axes, or different functions' plans must not enter the same group; same-group plans' actual release/recycling locations follow the Schedule/existing allocator's scope rules, with the pass not re-inventing a planner from
MLIR use order. If a loop axis has no corresponding `scf.for`/scheduling scope, or a plan crosses a disallowed region boundary, error before creating any
AscendC resources and keep the IR unmaterialized. The materialization stage must also be transactional: complete all lifecycle/compatibility validations first, then create Pipes/Queues/TBufs and views;
any error during creation deletes the temporary Ops this stage created, leaving no half-finished resources that later passes could mistake as valid.

The current implementation has one more difference that must be explicitly handled in the migration task: `createResources()` uses `que_buf_num` to set the queue's buffer count, but
`QueueType::get(..., 1)` fixes queue depth to 1, with the code not reading `que_depth`. Therefore 4.7's saved `queue_depth` cannot claim to have been materialized by the existing file;
the merged pass's materialization stage must add queue depth reading and validation, or the verifier explicitly rejects non-default depths in this phase.

# 5 ScheduleToAfir Bridge Design

## 5.1 DTO `[New in this phase, requires full implementation]`

The Bridge and `AfirBuilder` use explicit DTOs, without passing legacy `TensorInfo` directly into ODS builders:

```cpp
struct ScheduleBindingDTO {
  int64_t tensorId;
  int64_t positionId;
  int64_t allocType;       // transitional validation only, not entering canonical AFIR
  int64_t queueId;         // -1 means unallocated
  int64_t bufferId;        // -1 means unallocated
  int64_t reuseId;         // -1 means no reuse group
  int64_t queueDepth;      // mandatory for queues, -1 for buffers
  int64_t queueBufferCount;// mandatory for queues, mapping slot_count
};

struct TensorDescDTO {
  ShapeExprs shape;
  ElementType dtype;
  LayoutExprs layout;
  AxisExprs repeats;
  AxisExprs strides;
  AxisExprs vectorizedStrides;
  SmallVector<int64_t> axis;
  SmallVector<int64_t> vectorizedAxis;
  Format format;
  TileMapping tileMapping;
  AFIRRole role;
};

struct BufferDescDTO {
  Space space;
  int64_t bufferId;          // canonical buffer_id; -1 means not yet allocated
  int64_t reuseId;           // -1 means no reuse
  int64_t slotCount;         // queue/buffer slot count
  int64_t queueDepth;        // queue depth; -1 for non-queues
  Expr sizeBytesExpr;
  int64_t alignmentBytes;
  int64_t lifeTimeAxisId;    // mandatory for temporary resources, -1 meaning API/function level
};
```

`ScheduleBindingDTO` stores only the migration-period raw source fields; it is not embedded into `TensorDescAttr`. `TensorDescDTO` stores the Schedule's tensor facts,
including the mandatory `repeats`, `strides`, and `vectorizedStrides`; `BufferDescDTO` stores all resource facts. DTOs are read-only after construction,
with `AfirBuilder` receiving only DTOs, resource tables, and `MLIRContext`, not `af::AscTensorAttr`, `Position`, or `AllocType`.

## 5.2 Mapping Rules

| Legacy field | DTO | Canonical AFIR | Rule |
|---|---|---|---|
| `tensor_id` | `schedule.tensorId` | Bridge DTO/source metadata | Only a source/diagnostic ID, not an SSA identity |
| `position` | `space + role` | `BufferDescAttr.space` + `TensorDescAttr.role` | GM/L1/L2/L0 map directly; VECTOR_* validated by role |
| `alloc_type` | `schedule.allocType` | Not written into canonical | Only validates queue/buffer inference consistency |
| `que_id` | `schedule.queueId` | `BufferDescAttr.buffer_id` | Used by `load/store` and other Transfer roles; domain labels exist only in internal resource keys |
| `buf_id` | `schedule.bufferId` | `BufferDescAttr.buffer_id` | Used by Compute roles; domain labels exist only in internal resource keys |
| `reuse_id` | `schedule.reuseId` | `BufferDescAttr.reuse_id` | Original value kept, -1 meaning no reuse |
| `que_buf_num` | `schedule.queueBufferCount` | `BufferDescAttr.slot_count` | Mandatory for queues and >=1 |
| `que_depth` | `schedule.queueDepth` | `BufferDescAttr.queue_depth` | Mandatory for queues and >=1, not derived from slot_count |
| `repeats`/`strides`/`vectorized_strides` | Schedule tensor facts | `TensorDescAttr` | Must be kept as `ArrayAttr<ExprAttr>`, not replaced by memref layouts or indexing maps |
| `position_id` | `schedule.positionId` | Bridge DTO/source metadata | Transitional source field, defaulting to -1 |

## 5.3 Bridge Processing Flow

1. Reads nodes, inputs, and outputs in the scheduler registry's stable order, without using `unordered_map` traversal results to decide IR order.
2. Validates shape expressions, dtype, layout array lengths, non-negative IDs, `queueBufferCount/queueDepth` ranges, and integer multiplication overflow for each tensor.
3. After generating canonical Ops, consumers query `AFIRRoleInterface` target roles; the Bridge writes descriptors per Schedule bindings,
   then cross-validates against legacy `alloc_type`, the two IDs, and `Position`. Transfer queue/buffer domains are decided by Op traits and `space`.
4. Generates `TensorDescAttr`, `BufferDescAttr` resource tables, and the two `indexing_maps` required by each `load/store`; multi-results generate complete descriptor arrays per result index.
5. Generates buffer-form AFIR: compute Ops directly carry memref operands/destinations; load/store directly carry source and target memrefs; tensor-form generation followed by
   One-Shot Bufferize is not done.
6. The Bridge returns only modules completing DTO/descriptor validation; the pipeline then runs the dialect verifier and
   `AFIRMemoryAllocatePass`'s binding stage. Any missing or conflicting item returns `failure()` with owner/index location, without generating partial resources.

## 5.4 Typical Mapping Example `[New in this phase, requires full implementation]`

The input is a tensor the scheduler determined as `VECTOR_IN + queueId=1 + queBufNum=2 + queDepth=2`, with the success result:

```text
TensorDescAttr(role=Input,
               repeats=[Expr("...")], strides=[Expr("...")],
               vectorized_strides=[Expr("...")])
BufferDescAttr(space=UB, buffer_id=1, reuse_id=0,
               slot_count=2, queue_depth=2,
               size_bytes_expr=Expr("q1_size"))
Op trait: AFIR_TransferIn
Bridge DTO(schedule.que_id=1, schedule.que_buf_num=2, schedule.que_depth=2, ...)
```

If the same function has both `que_id=1` and `buf_id=1`, the internal resource table gets `("queue", 1)` and `("buffer", 1)` by role; if two same-domain records'
layouts or slot_counts are incompatible, the Bridge reports the conflict with tensor_id, node name, and field name.

## 5.5 Bridge Modification Scope

This phase modifies `mlir/bridge/ScheduleToAfir/*` and `mlir/bridge/AfirBuilder/*`: adding DTOs, mapping functions, descriptor attachment, conflict diagnostics, and multi-result support; synchronously
updating the AFIR bridge registry and corresponding CMake targets. The current registry contains only `Load/Store/Broadcast/Cast/Add/Sub/Mul/Div/Abs/Exp/Relu/Sqrt/Neg`;
before adding `Gather/Split/Slice/TransData/Transpose/MatMul/BatchMatMul` and bias/offset variants, ODS, DTO shape information, Interfaces,
Capability providers, conversion patterns, and positive/negative tests must be added simultaneously. Legacy `TensorInfo` may temporarily remain as the upstream Schedule's raw input type, but in this change
`AfirBuilder`, MemoryAllocate, Capability, and conversion no longer receive or read it; only one Bridge adaptation point reads and immediately converts to DTOs, with no legacy AFIR
dual-track or round-trip path.

# 6 The memref-to-AscendC Materialization Stage Inside `AFIRMemoryAllocatePass`

## 6.1 Responsibilities and Boundary `[New in this phase, requires full implementation]`

This phase adds no independently registered `AFIRMemRefToAscendCPass`, instead adding an explicit materialization stage in the existing `AFIRMemoryAllocatePass`. That stage's input/output is:

```text
buffer-form AFIR(memref)
  -> Validates space/StorageView/TensorDesc binding
  -> Creates or queries GlobalTensor/LocalTensor
  -> Writes AscendC view, TPosition, slot/depth attributes
  -> Capability selection + existing AFIRToAscendC conversion
```

This internal stage does no generic bufferization, changing no dtype, shape, layout, alias, or the Schedule's resource keys; it only materializes
generic memref views into backend types. Materialization failures must carry op, result index, resource key, and reason.

## 6.2 Resource and Role Mapping

| memref/AFIR information | AscendC output | Basis |
|---|---|---|
| `space=GM` | `GlobalTensorType` | storage hierarchy |
| `space=UB` + the `AFIR_TransferIn` trait | `LocalTensorType` + `TPosition::VECIN` | Op trait |
| `space=UB` + the `AFIR_TransferOut` trait | `LocalTensorType` + `TPosition::VECOUT` | Op trait |
| `space=UB` + no transfer trait | `LocalTensorType` + `TPosition::VECCALC` | resource binding |
| `AFIR_TransferIn`/`AFIR_TransferOut` binding | AscendC queue resources | Derived from the Op transfer direction trait; `buffer_id` comes from `que_id` |
| Ordinary UB binding | AscendC buffer resources | Derived from descriptors; `buffer_id` comes from `buf_id` |
| L1/L2/L0 | Backend types decided by the target profile and provider | Chip types are not hard-coded in AFIR Core |

`que_id/buf_id` map to `buffer_id` through Schedule bindings; synchronization and producer-consumer relationships are produced by conversion's internal
`AFIRPipelineSync`/backend analyses, and IDs must not be treated as synchronization semantics.
`slot_count` serves resource slot counts, and `queue_depth` serves queue initialization depth, validated and passed separately.

## 6.3 Views, Sizes, and Dynamic Shapes

The materialization stage creates backend views per `StorageView(offset, size, stride)`. All `element_count * element_bytes`, offset, and stride computations use checked
arithmetic; zero lengths, negatives, division by zero, and unprovable dynamic values fail directly. Unless the target profile explicitly provides runtime shape materialization capability, dynamic shapes can only remain controlled
symbolic expressions, not forcibly converted into unbounded integers in C++. The pass performs no implicit reshape; all load/store directly read the two
`indexing_maps`, with identity, rank-changing, slice, and broadcast cases neither guessed nor completed by the pass. View offset/size/stride come from endpoint
view-producing Ops, memref layouts, or dynamic SSA operands, not back-derived from maps.

## 6.4 Registration and CMake Wiring

No second pass factory is added; `AFIRToAscendCPipeline.cpp` adds the merged pass in the following order:

```text
AFIR loop/schedule prerequisites (existing)
-> AFIRMemoryAllocatePass
     -> applyCanonicalStorageBindings
     -> materializeAscendCResources
-> SelectImplementationPass (existing)
-> ConvertAFIRToAscendCPass (existing)
```

`AFIRMemoryAllocatePass` keeps the existing `af-opt`/DialectRegistry/CMake registration names, with internal stages distinguished by private helpers and explicit markers. The new pipeline
keeps no legacy logical-form or legacy pipeline compatibility entries; repeated runs should fail on the `afir.ascendc_materialized` marker, without generating a second resource set.

# 7 load/store Handling Strategy and the Bufferization Boundary

## 7.1 This Phase's Decisions

AFIR keeps `load` and `store`, because they express scheduled transfers between GM/on-chip views, not equivalent to MLIR `memref.load/store`'s single-element indexed access.
This phase's Bridge directly generates buffer-form AFIR:

- `load`: source memref + UB destination, with the result memref equivalent to the destination; reads the source, writes the destination;
- `store`: UB source memref + GM destination, with no result; reads the source, writes the destination;
- Both must carry exactly two `indexing_maps`. Missing bindings, endpoint spaces, or mappings in descriptors fails; even one-to-one mappings must not have identity back-filled by the verifier.

MLIR's `tensor` dialect has no same-named tile load/store; it uses `tensor.extract/insert` for element or slice operations. `memref.load/store` is indexed
single-element access, unable to carry the Schedule's merged axes, vectorized axes, and GM/UB transfer directions. Therefore AFIR does not need to delete load/store for name avoidance, nor convert them
to scalar `memref.load/store` first and then restore; that would lose the scheduling mappings this phase must keep.

`memref.copy` expresses only whole-block copies with compatible shapes, ranks, layouts, and element types. It could serve as an internal implementation of some future "standard memref copy" path, but once
AFIR `load/store` is changed to `memref.copy`, the existing AFIRToAscendC load/store patterns would no longer see that semantics, requiring separate `memref.copy -> AscendC` patterns.
To avoid two lowerings this phase, no rewrite to `memref.copy` is done now, keeping AFIR transfer Ops.

## 7.2 rank-changing Rules

The logical form continues allowing load/store sources and results to differ in rank/shape, but must satisfy: same element type; two `indexing_maps` giving the relationship from the shared transfer iteration space to source/target
indexes; endpoint views/layouts or SSA operands providing actual offsets, sizes, and strides; source and target element totals equal in static cases, and provable by the same
symbolic constraints in dynamic cases. Unprovable cases fail the Bridge/verifier.
The current `indexing_maps` carries only affine dimension/symbol spaces, not the SSA constraints binding dynamic memref dims to the same symbols. Therefore, before introducing explicit
shared shape bindings, the verifier rejects whenever either end contains dynamic dimensions, per "unable to prove equal element totals"; equal map symbol counts only prove
both maps use the same symbol space scale, not substituting dynamic shape equality proofs.
The mapping's direction is always the Op's "source view -> target view": `load` is external source to on-chip target, and `store` is on-chip source to external target; the verifier or backend
is not required to invert first. If the target mapping cannot be expressed by the same map set, the scheduler must directly provide the complete `indexing_maps`, without guessing or implicitly completing.

## 7.3 Bufferization at Future Schedule Migration `[Future evolution, not pre-embedded]`

When inputs become tensor-form AFIR in the future, a separate design adds the AFIR Bufferization extension; this phase pre-embeds no interface, registration model, or pass:

- `[Corrected]` The original wording was "ordinary destination-style compute Ops **can** implement `bufferization::BufferizableOpInterface` and
  `DestinationStyleOpInterface` external models", which does not hold: in the current form, adopting `DestinationStyleOpInterface` has two hard failures
  (the logical tensor form having no `destination` yet a tensor result; mid-lowering the `destination` holding AscendC types),
  while `BufferizableOpInterface` has no consumers before the Schedule migration produces tensor-form inputs. Their reuse boundaries, bases, and reversal conditions
  are governed uniformly by ADR-21 / ADR-22, with the argument in the 2026-09-09 public DSL architecture document 4.1 — **this section does not repeat it; that section prevails**;
  its 4.1.4 specifies the transitional constraint "the logical tensor form must not grow" before ADR-22 lands;
- load/store uses the custom `AFIRIndexingMapInterface` to describe read/write and result-destination alias relationships; `indexing_maps` is that interface's sole index mapping source; only when mappings satisfy standard copy conditions may
  `memref.copy` be chosen, with rank-changing cases continuing to bufferize into AFIR buffer-form load/store;
- Conflict copies are inserted by Bufferization analyses as explicit temporary tensors/copies, and must not be pretended complete in this phase;
- Ops without registered models must fail deterministically, without relying on `allow-unknown-ops` defaulting to already-bufferized.

# 8 Capability and Backend Conversion Boundary

## 8.1 Responsibilities

The Capability provider answers only whether, under the target profile, a certain AFIR Op with dtype, shape/layout, memory space, and resource plan is supported, returning necessary
workspace, temporary buffer, alignment, and execution resource requirements. It is not responsible for deciding allocation, reuse, or Schedule lifecycle scopes, reading neither `AllocType`,
legacy DTOs, nor unmaterialized AscendC queue pointers. Temporary resources' `life_time_axis_id` is provided by the Schedule/owner scope, with selection only merging that determined
fact with the provider's size/alignment/memory-space requirement into `BufferDescAttr`; if the provider requires a certain minimal scope, it participates only as a constraint in validation, not replacing the schedule-produced axis id.

The merged `AFIRMemoryAllocatePass`'s materialization stage first provides the type facts needed by `LocalTensorType/GlobalTensorType`; selection then queries Capability; conversion finally generates
AscendC IR and source. The current provider's requirement on `LocalTensorType` thus has a clear upstream materialization source.

## 8.2 Selection Attribute Consistency

selection's input facts include Op roles, memref element types, shapes/layouts, StorageViews, and operand/result/destination-aligned
`TensorDescAttr`/`BufferDescAttr`; after selection succeeds, it updates or writes the corresponding `BufferDescAttr` or `workspace_plan`. Any pass changing
dtype, shape, layout, alias, or binding must re-run selection; this phase's merged pass's materialization stage is forbidden from changing these fields. Discovering legacy selection attributes inconsistent with canonical descriptors fails, without keeping stale results.

## 8.3 AscendC-Specific Strategies

`TQueue/TBuffer`, `TPosition`, synchronization, and API names appear only in the `AFIRToAscendC` backend. load/store usually uses queues, and ordinary compute results usually use
buffers; this is the AscendC provider/materialization strategy, not AFIR semantics. PTO-ISA or other backends may use different resource and synchronization implementations.

# 9 Software Design, File Scope, and Error Handling

## 9.1 File Modification Scope `[New in this phase, requires full implementation]`

| Module | `[New in this phase, requires full implementation]` changes |
|---|---|
| AFIR ODS/IR | `mlir/dialect/AFIR/IR/AFIRAttrs.td`, `AFIROpBase.td`, each `Ops/*.td/.cpp`; adds `AFIRInterfaces.td/.h/.cpp` and verifier utils |
| Bridge | `mlir/bridge/ScheduleToAfir/*`, `mlir/bridge/AfirBuilder/*`; adds DTOs, descriptor attachment, conflict diagnostics, and multi-result mapping |
| Binding application/materialization | Adjusts `AFIRMemoryAllocate.*`, implementing canonical binding apply and memref-to-AscendC type/resource conversion within the same pass; reuse not redone |
| Backend | Adjusts `AFIRMemoryAllocate.*`, `AFIRPipelineSync.*`, `AscendCKernelABI.*`; the legacy `AFIRTemplateFunctionSignature` does not enter the new pipeline |
| Pipeline/build | Adjusts `AFIRToAscendCPipeline.*`, related CMake, `af-opt` registration, and test lit configuration |
| Resource description | Deletes the common `tmp_buffers`/`TmpBufDescAttr`, adding `BufferDescAttr` and the standard `ArrayAttr<BufferDescAttr>` (`afir.workspace_plan`); explicitly carrying and validating `life_time_axis_id` |

`ascir`, `graph_metadef`, legacy `codegen`, ATT, Workspace, `GenKernelEntry`, SuperKernel, and the external Python/C++ ABI are not modified.

## 9.2 Error Handling

| Error | Handling |
|---|---|
| Unknown role, Position, AllocType, or Queue/Buffer domain not derivable from roles | Bridge/verifier fails immediately with `failure()`, containing op/node/tensor_id |
| TransferIn/TransferOut missing `que_id`, `que_buf_num`, or `que_depth` | Fails; no default queue generated |
| Compute missing `buf_id` or carrying queue-only fields | Fails |
| Temporary resources missing `life_time_axis_id`, or the axis id not `-1`/a valid loop axis | Fails; must not default to API-level lifecycles |
| `life_time_axis_id` inconsistent with `reuse_id`/region scope, or different lifecycle groups attempting merge | Fails; scope expansion or silent copying forbidden |
| Same-domain same-ID layout/space/dtype/slot incompatible | Fails; no automatic renumbering or silent merging |
| `que_id` and `buf_id` numerically equal | Split into two entries by role-derived internal domains, without merging |
| Missing descriptors, inconsistent array lengths, unaligned multi-results | Fails reporting result/operand index |
| Dynamic shapes, size/offset/stride overflow or zero lengths | Fails; only the controlled symbolic path when the target profile explicitly supports it |
| stale selection/binding attributes | Fails, requiring re-running the corresponding pass |
| Capability `unsupported/undetermined` | Keeps structured diagnostics and stops conversion, without generating incomplete AscendC |
| Pass re-materializing or input already AscendC type | Deterministic failure or no-op via the materialized marker, without duplicate allocation |

## 9.3 Lifecycles and Ownership

Temporary resources' compile-time ownership belongs to the Op/`func.func` workspace where `BufferDescAttr` resides; `life_time_axis_id` decides its API/function or loop scope,
and `reuse_id` decides the Schedule-approved sharing/reuse relationship. `AFIRMemoryAllocatePass` may recycle or reuse only after covering the corresponding scopes at all use points; exception paths write no
`afir.memory_allocated`/`afir.ascendc_materialized`, and leave no half-finished AscendC resources; materialization failures roll back this round's created Pipes/Queues/TBufs/views. All descriptors, StorageViews, and resource tables are used within one
compilation session; the pass stores no `Operation *`, `TargetProfile`, or runtime pointers into asynchronous tasks. This phase adds no runtime/aclrt calls; future async
copies must keep source/destination memory valid until the synchronization point, checking size > 0 and return codes.

## 9.4 API Checklist

| Check item | Involved | Conclusion |
|---|---|---|
| API description/review | Yes | ODS Traits/Interfaces, Bridge DTOs, pass factories, and descriptor attachment positions reviewed before implementation |
| Documentation supplement | Yes | This document as the development baseline; actual commands, diagnostic samples, and CMake targets supplemented after implementation |
| Behavior compatibility | Yes | Legacy Schedule/Codegen/ATT paths unchanged; canonical conflicts with legacy attributes fail |
| ABI/API compatibility | No | Python/C++ external signatures, shared library exports, and installation paths unchanged |
| Constraint failures | Yes | Missing fields, illegal ranges, unregistered models, and unsupported/undetermined all have structured diagnostics |
| Independent API tests | Yes | Bridge DTOs, role queries, binding apply, and materialization factories each have UT/LIT, see Chapter 11 |

# 10 Non-functional Requirements and Cross-Feature Impacts

## 10.1 Design Constraints, Security, and Compatibility

- shape, size, offset, stride, slot, depth, and IDs are range-checked before entering indexes, loops, or allocations, using checked arithmetic.
- Graph rewrites only replace representations, deleting neither data nor control edges; stable orders use block order, topological order, and explicit result indexes.
- No chip models, platform strings, accounts, keys, public network addresses, or default resource sizes are hard-coded.
- AFIR Core does not depend on AscendC; CMake must keep normal MLIR builds and the `--no-autofuse` incremental path.
- Legacy Codegen/ATT/SuperKernel's inputs, outputs, and ABI are unchanged; this phase only replaces Autofuse MLIR's internal AFIR consumers, adding no feature flags or legacy input adapters.

## 10.2 Cross-Feature Impacts

| Scenario | Applicability | Conclusion |
|---|---|---|
| SuperKernel Python API | Not applicable | Python options, wheels, and pytest APIs are not changed; regression tests confirm no import path changes |
| SuperKernel C++/AOT API | Not applicable | `libascendsk.so`, the AOT ABI, and device cases are not changed |
| Autofuse graph optimization | Applicable | The Bridge converts only scheduled graphs; data/control edges kept, with pass order and canonical descriptor dependencies written into the pipeline |
| Autofuse Codegen/Backend | Applicable | Adds memref materialization and AscendC resource mapping; covering generated IR, source, and unsupported diagnostics |
| AscendC API/Runtime | Applicable | Materialized only at the backend; validating queue depth, slot counts, view lifecycles, and return values |
| Python/C++ mixed binding | Not applicable | This phase adds no pyautofuse or CPython interfaces; Bridge unit tests cover C++ DTOs |
| Build and packaging | Applicable | Adds CMake targets/registration; validating incremental, offline, `--no-autofuse`, and `build.sh --pkg -j 8` |
| Testing and coverage | Applicable | See Chapter 11, which must cover positives, exceptions, E2E, RDV, and device chains |
| Performance and logging | Applicable | Binding application is one linear stable traversal; massive per-Op default logs are forbidden; recording compile-time overhead and artifact changes |
| Compatibility | Applicable | This phase directly replaces AFIR consumers; legacy attrs, legacy logical forms, and the Queue demo do not enter the official pipeline, failing on leftovers |

## 10.3 Performance Evaluation

- Bridge, descriptor validation, and binding application all traverse linearly in stable function/block/result order, with expected compile-time complexity `O(number of SSA values + number of resources)`; no new whole-graph reuse/lifetime analysis is introduced.
- `AFIRMemoryAllocatePass`'s resource grouping only applies the Schedule's already-computed `reuse_id`/`life_time_axis_id`, adding no runtime scheduling or extra copies; memref-to-AscendC materialization changes only compile-time representation.
- New fields and descriptors may increase IR text and memory usage, without changing the kernel ABI or device-side data layout; default-on massive per-Op logs are forbidden. Implementation uses MLIR pass wall time, IR size, and generated source size for baseline comparison.

## 10.4 Security Check and Compatibility Check Conclusion

shape, size, offset, stride, slot, depth, and IDs must complete range validation and checked arithmetic before serving as array indexes, loop counts, or resource request parameters;
dynamic values travel only along explicit symbolic paths. All materialization failure paths roll back created backend resources and write no completion markers. Legacy Codegen, ATT, SuperKernel, Python/C++
interfaces, installation paths, and script arguments are not modified this phase; canonical AFIR mixed with legacy attributes fails deterministically.

# 11 Test Design and Commercial Acceptance

## 11.1 Test Matrix

| Category | Must-test content | Fixtures/files (added or reused this phase) | Expected |
|---|---|---|---|
| ODS/Interface UT | Each role Trait, `AFIRRoleInterface`, destination/result tying, missing Interfaces | TableGen generation and `AFIRDialect` compile gates; buffer-form load/store/add/broadcast adding AFIR gtest/LIT | Interface declarations, MLIR `MemoryEffectsOpInterface` inheritance, and generated code stable; missing or conflicting target roles return diagnostics |
| Attributes/LIT | canonical attrs print/parse, defaults, all descriptor attachment points, descriptor pairing and SSA/rank alignment, `BufferDescAttr` field boundaries, lifetime axis references, legacy `tmp_buffers` rejection; positive round-trip and negative coverage | `mlir/test/lit/smoke/afir_attrs.mlir`, `mlir/test/lit/smoke/afir_attrs_invalid.mlir`, `mlir/test/lit/smoke/afir_transfer_ops_invalid.mlir` (positives run parse-print twice) | New IR stable; missing descriptors, types, array counts, axis/rank, binding, workspace ownership, and lifetime axis references all have deterministic diagnostics |
| Bridge positive | input/output/compute/constant, load/store, multi-results, memref buffer form | `mlir/test/lit/bridge/schedule_to_afir_*.mlir` | Descriptors, roles, resource domains, and IDs complete |
| indexing maps | load/store's identity, static rank-changing, and shared symbol counts; missing maps, 1/3 maps, non-`AffineMapAttr`, iteration rank/symbol count mismatch, endpoint map result rank mismatch, element type/static element count mismatch, dynamic element counts unprovable | `smoke/afir_transfer_ops.mlir`, `smoke/afir_transfer_ops_invalid.mlir` + Bridge/verifier gtest | memref buffer-form load/store all have exactly two explicit `indexing_maps`, each aligned with the corresponding endpoint rank and sharing the dimension/symbol space; dynamic transfers fail deterministically while there is no shared shape binding; legacy typed intermediates keep migration compatibility |
| destination/tied result | logical load/store, memref load/store, resultless store, same-shape and broadcast buffer add; destination/result type mismatch, add input dtype/shape/broadcast result mismatch, and store buffers wrongly carrying results | `smoke/afir_transfer_ops.mlir`, `smoke/afir_transfer_ops_invalid.mlir` | Destination counts, tied results, broadcast results, and runtime operand/result counts stable; illegal alias/result counts/shape/dtype fail deterministically |
| Minimal complete chain | Two buffer-form `load`s -> `add` -> resultless `store`, validating the three Op categories can chain | `smoke/afir_transfer_ops.mlir::load_add_store_pipeline` | Depends only on this phase's `Load/Store/Add`, completing the round-trip-able minimal transfer-compute-write-back chain |
| broadcast | logical tensor-form, buffer-form destination/result tying, legal shape broadcasting; rank, dims, element type, memref without destination, tensor/memref mixing, and destination/result mismatch | `smoke/afir_broadcast_ops.mlir`, `smoke/afir_broadcast_ops_invalid.mlir` | Legal broadcasts round-trip; memrefs must use destination-style buffer form; illegal inputs fail the verifier deterministically, with buffer-form reading input and writing destination |
| Bridge exceptions | Unknown enums, missing IDs, illegal queue depth/slot, inconsistent shape/layout lengths, same-domain conflicts | `schedule_to_afir_invalid_*.mlir`/gtest | Failures with diagnostics containing node/tensor/result index |
| ID domains | `que_id=1` vs `buf_id=1`, role derivation, same-domain compatible/incompatible descriptors, reverse mapping | Bridge gtest | The two resources do not merge; conflicts fail deterministically |
| Binding application | Existing Schedule binding application, SSA independence, view offset/stride, stable traversal | `AFIRMemoryAllocate` internal stage LIT/UT | Reuse not re-computed, dtype/shape/layout unchanged |
| Temporary buffer lifecycles | `life_time_axis_id=-1`, loop axes 0/1, missing/illegal axes, different axes not reusing, same-group size/alignment/space conflicts, cross-loop/region use | `buffer_desc_lifetime_*.mlir` + allocator gtest | Legacy API/loop lifecycle semantics fully migrated; illegal or cross-group reuse fails deterministically before resource creation |
| Dynamics and safety | Dynamic shapes, zero lengths, negative offsets, multiplication overflow, division by zero, symbolic constraints | negative LIT + gtest | All rejected or going through explicit controlled symbolic paths |
| load/store | Same-shape, rank-changing, missing mappings, read/write alias, memref mixing | `afir_load_store_*.mlir` | Only legal mappings pass; not wrongly changed to memref.load/store |
| Gather/Split | gather axis/index out of range, negative index strategies, split multi-results, sections/offset/size, illegal alias | `afir_gather_split_*.mlir` + Bridge gtest | Shapes and destinations aligned; unregistered capabilities deterministically unsupported |
| TransData/Transpose | permutation, ND/NZ/5HD formats, tile mappings, source/target memory space and layout incompatibility | `afir_transdata_*.mlir` | elementwise/broadcast rules not applied; backend patterns explicitly error or generate correct IR |
| MatMul/Cube | M/N/K, batch, transpose_x1/x2, bias/offset, dtype/accumulator, missing workspace/tiling | `afir_matmul_*.mlir` + Capability UT | Only destination/result alias allowed; Capability handles resource requirements and unsupported reasons |
| Materialization | GM/UB/L1/L0, VECIN/VECOUT/VECCALC, queue/buffer, slot/depth, repeated runs | `AFIRMemoryAllocate` LIT | Correct AscendC types/resources generated; repeated materialization handled deterministically |
| Capability/selection | stale bindings, unsupported/undetermined, `BufferDescAttr` conflicts | Extended existing Capability fixtures | No half-finished conversions generated |
| Backend E2E | AscendC IR, C++ source, LocalTensor/GlobalTensor, source compilation | `mlir/test/lit/conversion` + CANN ST | IR and source both verifiable, with compilation errors locatable |
| Compatibility regression | Legacy Schedule, legacy Codegen/ATT, `--no-autofuse` | Existing autofuse UT/ST/RDV | Legacy behavior unchanged |
| Device RDV | load/compute/store, single/double buffering, queue depths, dynamic size boundaries | CANN device RDV | Correct results, no out-of-bounds/leaks/synchronization errors |

`[Future evolution, not pre-embedded]` The "unregistered Bufferizable model" negative cases are added with the future Bufferization design; not implemented, registered, or included in this phase's test gates this phase.

## 11.2 Test Commands

The documentation stage triggers no full build; after implementation, parallelism is limited per repo conventions:

```bash
sh build.sh -u --module=autofuse_framework -j 8
sh build.sh -s --module=autofuse_e2e -j 8
AF_CANN_VOLUME=cann-volume bash mlir/scripts/enter_dev_container.sh -- \
  cmake --build /workspace/build --target check-autofuse-mlir -j 8
git diff --check
```

Expected: AFIR UT/LIT, Bridge, conversion, and E2E all pass; without a CANN environment, at least IR, verifier, Bridge, the merged pass's internal binding stage, and failure diagnostics tests complete,
and un-run device tests must not be described as passed.

## 11.3 Acceptance Criteria

- The Schedule path directly produces buffer-form AFIR(memref), without depending on this phase's One-Shot Bufferize;
- Every included Op has explicit role Traits in ODS, and can query compute inputs, destinations, read/write effects, and shape/layout capabilities through Interfaces;
- The sources, role derivations, scopes, missing behaviors, and conflict behaviors of `que_id`, `buf_id`, `buffer_id`, `reuse_id`, `que_buf_num`, `que_depth`, `tensor_id`, and `position_id` are all testable;
- `que_id=1` and `buf_id=1` are not wrongly merged; same-domain incompatible bindings fail deterministically;
- `BufferDescAttr`/`afir.workspace_plan` fully carry temporary buffers, workspace, alignment, and `life_time_axis_id` information; `-1`'s API/function-level and
  `>=0`'s loop-level lifecycles, Schedule bindings, Op/region ownership, and kernel ABI semantics fully migrate; legacy `tmp_buffers` names and attachment methods no longer exist;
- `AFIRMemoryAllocatePass` internally completes memref-to-AscendC materialization, with Capability/conversion no longer reading legacy Schedules or implicit `outputs` subscripts;
- All load/store explicitly carry two `indexing_maps`: identity maps fully serialized; rank-changing, transpose, slice, and broadcast using
  non-trivial maps; Bridge, verifier, and backend materialization do not implicitly guess or invert; related positive/negative tests complete;
- Generated AscendC IR/source, CANN compilation, and device RDV pass, with legacy Codegen/ATT/SuperKernel regressions passing;
- `check-autofuse-mlir`, dedicated tests, and `git diff --check` pass.

# 12 Implementation Order and Deliverables

1. **Function role migration**: uniformly replace `FunctionRole::Template`, the `template` textual attr, and related helpers/fixtures with `KernelBody` and `kernel_body`; legacy text keeps no alias.
2. **ODS and attribute basics**: add role Traits/Interfaces, `TensorDescAttr`, `BufferDescAttr`/standard array attributes, and verifiers; directly delete legacy `tmp_buffers`,
   requiring explicit migration and scope validation of `life_time_axis_id` for every temporary plan.
3. **Op form unification (this phase's scope limited to `load/store/add`)**: complete `add`'s buffer-form destination/result tying and alias rules; add
   mappings, transfer directions, and memory-effect verifiers for `load/store`, and solidify the minimal runnable case with one `load -> add -> store` complete chain. Other unary, binary, ternary, broadcast,
   reduction, and special Ops' destination/result rules are developed separately later, not blocking this step's acceptance.
4. **Extended Op modeling**: this step first completes `broadcast`'s logical/buffer forms, destination/result tying, shape verifiers, and memory effects,
   solidifying behavior with positive and negative LIT tests. Later, per `gather/indirect_load`, `split/slice`, `transdata/transpose`, `matmul/batch_matmul`, `conv2d`,
   `argmax/reduce_store`, and `pad/remove_pad/round/axpy`, add ODS, Bridge registry, shape/layout verifiers,
   Capability, and conversion per Interface and matrix category; any uncompleted capability stays deterministically `unsupported`, without pre-embedding its implementation in this step.
5. **Bridge DTO**: implement complete field mappings, domain labels, conflict diagnostics, multi-results, and descriptor attachment; solidify legacy Schedule behavior with Bridge gtest/LIT first.
6. **Merged binding and materialization**: implement `applyCanonicalStorageBindings` and `materializeAscendCResources` as two internal stages in `AFIRMemoryAllocatePass`, completing checked arithmetic, dynamic shapes, stable orders, type/resource creation, slot/depth passing, and repeated-run protection; no second registered pass is added.
7. **Capability/Conversion migration**: switch provider inputs to canonical descriptors and `BufferDescAttr`, adjusting `AFIRMemoryAllocate`, `AFIRPipelineSync`,
   `AscendCKernelABI`; `SelectImplementationPass` writes only selection results and resource requirements, with `ConvertAFIRToAscendCPass` executing final lowering.
8. **Legacy attribute cleanup**: delete consumers of `outputs`, `AscTensorGroupsAttr`, and legacy `TmpBufDescAttr/tmp_buffers`; no round-trip compatibility path for legacy resource plans.
9. **Commercial validation**: run all UT/LIT/E2E/RDV of Chapter 11, recording devices, CANN versions, commands, and results; failing items must not claim delivery complete.

`[Future evolution, not pre-embedded]` When the Schedule migrates to MLIR in the future, separate design and implementation tasks introduce One-Shot Bufferize, standard/custom BufferizableOpInterface, and conflict copy rules; that task
must not reverse-expand this phase's implementation scope.

# 13 Appendix A: Development Comparison from Legacy IR to Canonical buffer-form IR

This appendix serves file-by-file, layer-by-layer verification before coding. Examples are of two kinds: code marked "current IR" comes from existing tests in the checkout, in principle parseable by the current parser;
code marked "target IR" is the ODS/Bridge target form determined by this design, with attribute spellings and custom printing formats landing with implementation, but data edges and resource semantics
must stay consistent.

## 13.1 Change Points Master Table

| Layer | Current implementation | Target implementation | Content that must be deleted/added |
|---|---|---|---|
| AFIR common attributes | Each Op's `outputs: AscTensorGroupsAttr[]` simultaneously carries layout, Position, AllocType, tensor/queue/buffer/reuse fields; common `tmp_buffers` carries temporary resources | Two canonical attribute categories, `TensorDescAttr` and `BufferDescAttr`; descriptors aligned per result/argument/destination; load/store using `indexing_maps`; temporary resources carrying `life_time_axis_id` | Delete `outputs`, `AscTensorGroupsAttr`, `TmpBufDescAttr`, `TmpBufDescArrayAttr`, and their consumers |
| AFIR types | The logical form is mainly `tensor`; buffer form gradually appears through optional `destination` and backend types | The Schedule path directly generates `memref` buffer-form; AFIR Core depends only on generic memref, introducing no AscendC types | Complete memref verifiers, layout/memory-space checks, and result/destination tying |
| Op roles | Mainly inferred from Op names, Position, and `AllocType` | ODS Traits/Interfaces marking `Input/Output/Compute/Constant`; `TransferIn/TransferOut` separately marking transfer directions | Adding role, transfer, destination, and shape/layout capability Interfaces |
| load/store | `tensor -> tensor`, describing transfer resources through `outputs`; store currently can still have results | The AFIR transfer semantics of `memref source + memref destination`; canonical store has no result, with write-back expressed by destination | Adding the mandatory two-`indexing_maps` verifier; mis-lowering rank-changing transfers into ordinary `memref.load/store` is forbidden |
| Compute Ops | `tensor operands -> tensor result`; some Ops already have optional `outs` | `memref operands + memref destination -> memref result`, with result and destination tied/alias | Unifying destination access and alias validation for unary/binary/ternary/variadic/reduce |
| Multi-results/special Ops | Result and resource information depending on `outputs` array positions | Every result and destination has explicit descriptors; split and other multi-results aligned by index | Adding multi-result descriptors and split/gather/transdata/matmul Interfaces |
| Bridge | `TensorInfo` passed directly into `AfirBuilder`, with the builder generating `AscTensorGroupsAttr` | `ScheduledResult -> DTO -> memref + TensorDesc/BufferDesc/indexing_maps` | The DTO keeps raw `que_id/buf_id/reuse_id/que_buf_num/que_depth/tensor_id/position_id`, with canonical IR keeping only canonical fields |
| Storage binding | `AFIRMemoryAllocatePass` reading legacy `outputs`, then building resources by AllocType | The same pass first `applyCanonicalStorageBindings`, then `materializeAscendCResources` | The new path reads no legacy attrs; the binding stage keeps `life_time_axis_id` and Schedule reuse results |
| Temporary buffers | The legacy `TmpBuffer.life_time_axis_id` participating in `BufQueAllocator/MemReuseManager` grouping; the current MLIR pass not yet reading it | `BufferDescAttr.life_time_axis_id` explicitly carrying API/loop lifecycle groups | Lifecycle semantics not deleted; missing/illegal axes or cross-group reuse must fail |
| Backend | Capability/Conversion directly seeing AscendC `LocalTensorType` or legacy attributes | The materialization stage provides the types LocalTensor/GlobalTensor need, with Capability reading canonical descriptors/plans | The backend reading back `AscTensorGroupsAttr`, legacy `TensorInfo`, or implicit subscripts is forbidden |
| Pipeline | The current official chain is mainly selection + conversion, with legacy MemoryAllocate targeting logical AFIR | `Bridge -> AFIR dialect verifier -> AFIRLoopGeneratePass -> AFIRMemoryAllocatePass(binding+materialization) -> selection -> conversion` | One-Shot Bufferize is not introduced this phase; the merged pass keeps two stages internally |

### 13.1.1 File-Level Change List

| File/directory | Main changes |
|---|---|
| `mlir/dialect/AFIR/IR/AFIRAttrs.td` | Deletes `TmpBufDesc*` and legacy aggregate resource fields; adds `TensorDescAttr`, `BufferDescAttr`, defining `space` and binding fields directly inside resource descriptors |
| `mlir/dialect/AFIR/IR/AFIROpBase.td` | Deletes the common `outputs/tmp_buffers`; adds descriptor attachment attributes, role traits, and destination/result constraint base classes |
| `mlir/dialect/AFIR/IR/Ops/*.td/.cpp` | load/store mappings; compute Op buffer-forms; split multi-results; gather, transdata/transpose, matmul, conv/reduce Interfaces and verifiers |
| `mlir/dialect/AFIR/IR/AFIRInterfaces.td/.h/.cpp` `[Implemented this phase/integrated on demand]` | `AFIRRoleInterface`, `AFIRDataMoveInterface`, `AFIRDestinationStyleInterface`, `AFIRIndexingMapInterface`, and current Ops' needed Interfaces; directions provided by `AFIR_TransferIn`/`AFIR_TransferOut` Traits, with special Op interfaces reserved only |
| `mlir/bridge/ScheduleToAfir/*` | Generating DTOs, roles/directions, temporary resource plans, and lifecycle axes from `ScheduledResult`; completing conflict and multi-result diagnostics |
| `mlir/bridge/AfirBuilder/*` | No longer receiving legacy `TensorInfo` to generate `AscTensorGroupsAttr`; instead creating memrefs, `TensorDescAttr`, `BufferDescAttr`, and `indexing_maps` |
| `mlir/conversion/AFIRToAscendC/AFIRMemoryAllocate.*` | Canonical-mode binding apply, `StorageView`, lifecycle group validation, and memref→AscendC materialization; the legacy mode finally deleted |
| `mlir/conversion/AFIRToAscendC/Capability/*` | provider/selection changed to reading canonical descriptors and `BufferDescAttr`, no longer depending on AscendC types as AFIR input facts |
| `mlir/conversion/AFIRToAscendC/AFIRToAscendCPipeline.*` | Integrating the merged MemoryAllocate; clarifying pass order and repeated-materialization markers |
| `mlir/test/lit`, AFIR gtest, Bridge gtest, E2E/RDV | Old/new IR goldens, attribute verifiers, roles/multi-results, lifecycles, materialization, Capability unsupported, and device regressions |

## 13.2 Current Actual IR: logical tensor-form

The following form is taken from existing `mlir/test/lit/demo/afir_memory_allocate.mlir`'s structure, omitting loop and graph attributes:

```mlir
func.func @old(%lhs: tensor<?xf16>, %rhs: tensor<?xf16>) -> tensor<?xf16> {
  %x = afir.load %lhs {
    outputs = [#afir.asc_tensor<
      axis = [2],
      repeats = [#afir.expr<"tile_size">],
      vectorized_axis = [2],
      vectorized_strides = [#afir.expr<"1">],
      tensor_id = 3,
      alloc_type = Queue,
      reuse_id = 0,
      que_id = 0,
      que_depth = 2,
      que_buf_num = 2,
      position = <vector_in, depth = 2, is_double_buffer = true>>]
  } : tensor<?xf16> -> tensor<?xf16>

  %y = afir.add %x, %x {
    outputs = [#afir.asc_tensor<
      axis = [2],
      repeats = [#afir.expr<"tile_size">],
      vectorized_axis = [2],
      vectorized_strides = [#afir.expr<"1">],
      tensor_id = 5,
      alloc_type = Buffer,
      reuse_id = 9,
      buf_id = 7,
      position = <vector_calc>>]
  } : (tensor<?xf16>, tensor<?xf16>) -> tensor<?xf16>

  %out = afir.store %y {
    outputs = [#afir.asc_tensor<tensor_id = 2, position = <gm>>]
  } : tensor<?xf16> -> tensor<?xf16>
  return %out : tensor<?xf16>
}
```

This IR's problems: `outputs[0]` describes both `%x/%y/%out`'s layout and the resource domain, numbers, queue depth, and reuse; `%out`'s store result
easily makes downstream mistake it for another computation result; temporary buffer lifecycles are also not expressed in this IR.

## 13.3 Target Actual Semantics: canonical buffer-form

The following is the target IR before Bridge output and MemoryAllocate materialization. `#afir.space<...>`, `#afir.tensor_desc<...>`, etc. are this phase's new features'
custom attribute printing forms; implementation may use equivalent generic forms, but fields and index relationships must not change.

```mlir
func.func @new(
    %lhs_gm: memref<?xf16, #afir.space<GM>>,
    %rhs_gm: memref<?xf16, #afir.space<GM>>,
    %out_gm: memref<?xf16, #afir.space<GM>>,
    %lhs_ub: memref<?xf16, #afir.space<UB>>,
    %rhs_ub: memref<?xf16, #afir.space<UB>>,
    %out_ub: memref<?xf16, #afir.space<UB>>)
    attributes {
      afir.arg_descs = [
       #afir.tensor_desc<role = Input>, #afir.tensor_desc<role = Input>,
       #afir.tensor_desc<role = Output>, #afir.tensor_desc<role = Compute>,
       #afir.tensor_desc<role = Compute>, #afir.tensor_desc<role = Compute>],
      afir.arg_buffer_descs = [
        #afir.buffer_desc<space = #afir.space<GM>, buffer_id = -1>,
        #afir.buffer_desc<space = #afir.space<GM>, buffer_id = -1>,
        #afir.buffer_desc<space = #afir.space<GM>, buffer_id = -1>,
        #afir.buffer_desc<space = #afir.space<UB>, buffer_id = 0,
          reuse_id = 0, slot_count = 2, queue_depth = 2,
          size_bytes_expr = #afir.expr<"q0_size">, alignment_bytes = 32>,
        #afir.buffer_desc<space = #afir.space<UB>, buffer_id = 1,
          reuse_id = 0, slot_count = 2, queue_depth = 2,
          size_bytes_expr = #afir.expr<"q1_size">, alignment_bytes = 32>,
        #afir.buffer_desc<space = #afir.space<UB>, buffer_id = 7,
          reuse_id = 9, slot_count = 1,
          size_bytes_expr = #afir.expr<"b7_size">, alignment_bytes = 32>],
      afir.workspace_plan = [#afir.buffer_desc<space = #afir.space<UB>, buffer_id = 99,
        size_bytes_expr = #afir.expr<"tile_size * 2">,
        alignment_bytes = 32, life_time_axis_id = -1>]
    } {
  %x = afir.load %lhs_gm outs(%lhs_ub)
      {
        afir.operand_descs = [#afir.tensor_desc<role = Input>],
        afir.operand_buffer_descs = [#afir.buffer_desc<space = #afir.space<GM>, buffer_id = -1>],
        afir.result_descs = [#afir.tensor_desc<role = Compute>],
        afir.result_buffer_descs = [#afir.buffer_desc<space = #afir.space<UB>, buffer_id = 0,
          slot_count = 2, queue_depth = 2, size_bytes_expr = #afir.expr<"q0_size">,
          alignment_bytes = 32>],
        afir.destination_descs = [#afir.tensor_desc<role = Compute>],
        afir.destination_buffer_descs = [#afir.buffer_desc<space = #afir.space<UB>, buffer_id = 0,
          slot_count = 2, queue_depth = 2, size_bytes_expr = #afir.expr<"q0_size">,
          alignment_bytes = 32>],
        indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>]}
      : (memref<?xf16, #afir.space<GM>>,
         memref<?xf16, #afir.space<UB>>)
        -> memref<?xf16, #afir.space<UB>>

  %y = afir.add %x, %x outs(%out_ub)
      {
        afir.operand_descs = [#afir.tensor_desc<role = Compute>, #afir.tensor_desc<role = Compute>],
        afir.operand_buffer_descs = [#afir.buffer_desc<space = #afir.space<UB>, buffer_id = 0>,
          #afir.buffer_desc<space = #afir.space<UB>, buffer_id = 0>],
        afir.result_descs = [#afir.tensor_desc<role = Compute>],
        afir.result_buffer_descs = [#afir.buffer_desc<space = #afir.space<UB>, buffer_id = 7,
          reuse_id = 9, slot_count = 1, size_bytes_expr = #afir.expr<"b7_size">,
          alignment_bytes = 32>],
        afir.destination_descs = [#afir.tensor_desc<role = Compute>],
        afir.destination_buffer_descs = [#afir.buffer_desc<space = #afir.space<UB>, buffer_id = 7,
          reuse_id = 9, slot_count = 1, size_bytes_expr = #afir.expr<"b7_size">,
          alignment_bytes = 32>]}
      : (memref<?xf16, #afir.space<UB>>,
         memref<?xf16, #afir.space<UB>>,
         memref<?xf16, #afir.space<UB>>)
        -> memref<?xf16, #afir.space<UB>>

  afir.store %y outs(%out_gm)
      {
        afir.operand_descs = [#afir.tensor_desc<role = Compute>],
        afir.operand_buffer_descs = [#afir.buffer_desc<space = #afir.space<UB>, buffer_id = 7,
          reuse_id = 9, slot_count = 1, size_bytes_expr = #afir.expr<"b7_size">,
          alignment_bytes = 32>],
        afir.destination_descs = [#afir.tensor_desc<role = Output>],
        afir.destination_buffer_descs = [#afir.buffer_desc<space = #afir.space<GM>, buffer_id = -1>],
        indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>]}
      : (memref<?xf16, #afir.space<UB>>,
         memref<?xf16, #afir.space<GM>>)
  return
}
```

In the target IR only `%x` and `%y` are compute/transfer Ops' SSA results; `outs(%lhs_ub)`, `outs(%out_ub)`, and `outs(%out_gm)` are destination
operands, not second results. Every operand/result/destination has same-subscript `TensorDescAttr` and `BufferDescAttr`; `load`/`store`'s
queue resources are derived by the `AFIR_TransferIn`/`AFIR_TransferOut` traits, and `add`'s buffer resources by `Compute`. Temporary buffers' lifecycles do not hang on ordinary
`TensorDescAttr`s, but on the corresponding `BufferDescAttr.life_time_axis_id`s.

## 13.4 Target Syntax of Special Ops

Special Ops must not apply binary elementwise rules, and must express at least the following information in ODS, descriptor arrays, and Interfaces:

```mlir
// split: two results, two destinations, descriptors aligned by result/destination index.
%s0, %s1 = afir.split %x outs(%d0, %d1)
    {sections = [4, 4], axis = 1 : i32,
     afir.result_descs = [
       #afir.tensor_desc<role = Compute>,
       #afir.tensor_desc<role = Compute>],
     afir.result_buffer_descs = [#afir.buffer_desc<space = #afir.space<UB>, buffer_id = 8>,
                                 #afir.buffer_desc<space = #afir.space<UB>, buffer_id = 9>],
     afir.destination_descs = [#afir.tensor_desc<role = Compute>,
                               #afir.tensor_desc<role = Compute>],
     afir.destination_buffer_descs = [#afir.buffer_desc<space = #afir.space<UB>, buffer_id = 8>,
                                      #afir.buffer_desc<space = #afir.space<UB>, buffer_id = 9>]}
    : (memref<8x8xf16, #afir.space<UB>>,
       memref<8x4xf16, #afir.space<UB>>,
       memref<8x4xf16, #afir.space<UB>>)
      -> (memref<8x4xf16, #afir.space<UB>>,
          memref<8x4xf16, #afir.space<UB>>)

// transdata/transpose: layout changes, must carry explicit mappings.
%t = afir.transdata %x outs(%tdst)
    {format = #afir.format<ND>, target_format = #afir.format<NZ>,
     indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                      affine_map<(d0, d1) -> (d1, d0)>]}
    : (memref<128x256xf16, #afir.space<GM>>,
       memref<128x256xf16, #afir.space<UB>>)
      -> memref<128x256xf16, #afir.space<UB>>

// matmul: M/N/K, transpose, and accumulator rules validated by AFIRMatmulInterface.
%mm = afir.matmul %a, %b outs(%mm_dst)
    {transpose_a = false, transpose_b = false,
     afir.matmul = #afir.matmul_desc<m = 128, n = 256, k = 64,
       accumulator = f32>,
     afir.operand_descs = [#afir.tensor_desc<role = Input>, #afir.tensor_desc<role = Input>],
     afir.operand_buffer_descs = [#afir.buffer_desc<space = #afir.space<L0A>, buffer_id = 10>,
                                  #afir.buffer_desc<space = #afir.space<L0B>, buffer_id = 11>],
     afir.result_descs = [#afir.tensor_desc<role = Compute>],
     afir.result_buffer_descs = [#afir.buffer_desc<space = #afir.space<L0C>, buffer_id = 12,
       size_bytes_expr = #afir.expr<"m * n * 4">, alignment_bytes = 32>],
     afir.destination_descs = [#afir.tensor_desc<role = Compute>],
     afir.destination_buffer_descs = [#afir.buffer_desc<space = #afir.space<L0C>, buffer_id = 12,
       size_bytes_expr = #afir.expr<"m * n * 4">, alignment_bytes = 32>]}
    : (memref<128x64xf16, #afir.space<L0A>>,
       memref<64x256xf16, #afir.space<L0B>>,
       memref<128x256xf32, #afir.space<L0C>>)
      -> memref<128x256xf32, #afir.space<L0C>>
```

The special Ops' concrete mnemonics, attribute names, and assembly formats above still follow the final ODS; development acceptance's hard constraints are: stable multi-result indexes, explicit
destination counts, no loss of layout/shape mappings, and deterministic `unsupported` when Capability does not support, without first generating a half-finished Op lacking a resource plan.

## 13.5 Development Change Order

1. First change ODS/Attrs/Interfaces so the target IR can print, parse, and complete the verifier; AscendC conversion is not connected at this point.
2. Modify the Bridge, mapping `TensorInfo` into target memrefs, `TensorDescAttr`, `BufferDescAttr`, and `indexing_maps`; compare every field against legacy/new IR golden fixtures.
3. Add canonical mode in `AFIRMemoryAllocatePass`, first binding `StorageView`s, then materializing AscendC per role, binding, and `life_time_axis_id`.
4. Modify Capability/Conversion to read only target descriptors and `BufferDescAttr`; delete reads of `outputs`, `AscTensorGroupsAttr`, and legacy DTOs.
5. Connect `addAFIRToAscendCPipeline`, ensuring the order `Bridge -> AFIR dialect verifier -> AFIRLoopGeneratePass -> AFIRMemoryAllocatePass
   -> selection -> conversion`; this phase inserts no One-Shot Bufferize, and deletes the legacy selection/conversion-only pipeline interface.
6. Finally delete legacy attribute consumers, and run Appendix A's test matrix of IR round-trip, Bridge, Pass, Capability, source generation, and device regressions.

# 14 Appendix B: AFIR Dialect Complete Definition Quick Reference

This appendix uses the current checkout's ODS as the fact baseline, for independent reading by AFIR, Bridge, pass, and backend developers. "Current" in the table means already
registered in `mlir/dialect/AFIR/IR/AFIROps.td` and its sub-files; entries with this phase's status labels mean this refactoring adds or completes them, and the current parser cannot parse them directly yet.

## 14.1 Dialect Basic Information

| Item | Definition |
|---|---|
| Dialect name | `afir` |
| C++ namespace | `::mlir::afir` |
| Full name | AFIR (Ascend Frontend IR) |
| Current input | Mainly standard MLIR `tensor` types; some Ops support buffer form through optional `destination` |
| This phase's target input | The Schedule path directly generates standard `memref` buffer-form AFIR; AFIR Core does not depend on AscendC types |
| Type parsing | Currently no AFIR-specific tensor/memref types defined; using standard MLIR type constraints and custom dialect parser/printer |
| Attribute storage | Currently using operation attributes, not MLIR properties |
| Downstream | `AFIRMemoryAllocatePass`, Capability/selection, and `AFIRToAscendC` conversion |

## 14.2 AFIR Enum Definitions

| Enum | Current values | Usage |
|---|---|---|
| `FunctionRole` | `KernelBody`, `KernelEntry` | `KernelBody` is the private function containing the AFIR code body; `KernelEntry` is the external ABI entry; the legacy `Template` is fully replaced this phase |
| `Position` | `GM`, `VECTOR_IN`, `VECTOR_OUT`, `VECTOR_CALC`, `L1`, `L2`, `L0A`, `L0B`, `L0C`, `INVALID` | Current legacy resource locations; after refactoring GM/L1/L2/L0* migrate to `BufferDescAttr.space`, with `VECTOR_*` derived by Op role/Transfer Traits |
| `AllocType` | `Global`, `L1`, `L2`, `Buffer`, `Queue`, `Invalid` | Current legacy allocation types; canonical AFIR no longer uses it as the resource domain fact source |
| `ComputeUnit` | `None`, `MTE1`, `MTE2`, `MTE3`, `Scalar`, `Vector`, `Cube`, `Invalid` | Op execution units and backend selection |
| `ComputeType` | `Load`, `Store`, `ReduceStore`, `Elementwise`, `Broadcast`, `Reduce`, `Transpose`, `Concat`, `Gather`, `Cube`, `Split`, `Invalid` | Op compute/transfer categories |
| `AxisType` | `Original`, `BlockOuter`, `BlockInner`, `TileOuter`, `TileInner`, `Merged`, `Invalid` | Schedule loop axis types |
| `AscGraphType` | `Compute`, `Invalid` | Graph-level types |

## 14.3 Current AFIR Attribute Definitions

| Attribute | Current syntax/fields | Purpose | Refactoring handling |
|---|---|---|---|
| `FunctionRoleAttr` | `#afir.function_role<kernel_body\|kernel_entry>` | Function role | Target syntax; the legacy `template` serves only as a pre-migration fact, not entering canonical IR |
| `ExprAttr` | `#afir.expr<"...">` | SymEngine-backed symbolic expressions | Kept; used for shapes, sizes, axes, and safe arithmetic |
| `PositionConfigAttr` | `#afir.pos_config<position, depth = ..., is_double_buffer = ...>` | Position, depth, and double-buffer flags | Legacy transition; canonical resources directly use `BufferDescAttr`'s `space` and binding fields |
| `AscTensorGroupsAttr` | `#afir.asc_tensor<axis, repeats, strides, vectorized_axis, vectorized_strides, tensor_id, alloc_type, reuse_id, position_id, que_id, que_depth, que_buf_num, buf_id, position>` | Currently aggregating tensor layout, scheduling bindings, and queue/Buffer resources | Deleted; converged into `TensorDescAttr` and `BufferDescAttr`, with transfer mappings using `indexing_maps` |
| `AxisAttr` | `#afir.axis<id, name, axis_type, bind_block, size, align, from, split_pair_other_id>` | Defines Schedule loop axes | Kept; supplemented with reference validation against `life_time_axis_id` |
| `TmpBufDescAttr` | `#afir.tmp_buf_desc<{size = "...", life_time_axis_id = ...}>` | Current temporary buffer sizes and lifecycle axes | Name deleted; fields migrated to `BufferDescAttr` |
| `AscGraphAttrGroupsAttr` | `#afir.asc_graph<tiling_key, axes, type, size_var>` | Graph-level tiling keys, axes, and size variables | Kept; as the source of symbolic bindings and loop contexts |
| `ScalarValueAttr` | `#afir.value<{value = "..."}>` | Scalar/output nodes' string values | Kept, aligned with `afir.scalar` verifiers when necessary |
| `TmpBufDescArrayAttr` | `Array<TmpBufDescAttr>` | Current `tmp_buffers` array element type | Deleted |
| `AscTensorGroupsArrayAttr` | `Array<AscTensorGroupsAttr>` | Current `outputs` array element type | Deleted |

## 14.4 Target Canonical Attribute Definitions

| Attribute | Key fields | Attachment positions | Usage |
|---|---|---|---|
| `TensorDescAttr` `[New in this phase, requires full implementation]` | `axis`, `repeats`, `strides`, `vectorized_axis`, `vectorized_strides`, `role` | `operand_descs[i]`, `result_descs[i]`, `arg_descs[i]`, `destination_descs[i]` | Provides tensor/Schedule descriptors for each SSA value; no format/tile fields stored this phase |
| `BufferDescAttr` `[New in this phase, requires full implementation]` | `size_bytes_expr`, `alignment_bytes`, `space`, `life_time_axis_id`, `buffer_id`, `reuse_id`, `slot_count`, `queue_depth` | `operand_buffer_descs[i]`, `result_buffer_descs[i]`, `arg_buffer_descs[i]`, `destination_buffer_descs[i]`, or `workspace_plan[i]` | Provides resource facts for the corresponding SSA value or ownerless workspaces |
| `ArrayAttr<BufferDescAttr>` `[New in this phase, requires full implementation]` | `Array<BufferDescAttr>` | Ops' operand/result/destination attributes or `func.func`'s `workspace_plan` | Expresses only index-aligned containers, adding no new resource semantics |

## 14.5 Common Op Attributes

| Attribute | Type | Current meaning | Target handling |
|---|---|---|---|
| `indexing_maps` `[New in this phase, requires full implementation]` | `AffineMapArrayAttr` | Input/output index mappings | Kept; all `load/store` must carry exactly two source/destination maps (identity also written explicitly), included in TensorDesc layout/shape verifiers |
| `loop_axis` | optional `i32`, default `-1` | The Op's associated loop axis | Kept; validated against `AxisAttr` and `life_time_axis_id` |
| `ir_attr_def` | `DictionaryAttr`, default `{}` | Legacy/IR-specific additional attributes | Kept transitionally, migrated per category to dedicated Op attributes or Interfaces |
| `tmp_buffers` | `TmpBufDescArrayAttr` | Current temporary resources | Deleted, changed to each Op's `BufferDescAttr` or `afir.workspace_plan` |
| `outputs` | `AscTensorGroupsArrayAttr` | Current per-result aggregate tensor descriptors | Deleted, changed to `result_descs`/`destination_descs`/`arg_descs` |
| `afir.operand_descs` / `afir.result_descs` / `afir.arg_descs` / `afir.destination_descs` `[New in this phase, requires full implementation]` | `ArrayAttr<TensorDescAttr>` | Aligned by operand/result/argument/destination index respectively | Each SSA value's unique tensor descriptor source |
| `afir.operand_buffer_descs` / `afir.result_buffer_descs` / `afir.destination_buffer_descs` `[New in this phase, requires full implementation]` | `ArrayAttr<BufferDescAttr>` | The corresponding Op's operand/result/destination | Aligned with corresponding tensor descriptors by SSA index |
| `afir.arg_buffer_descs` `[New in this phase, requires full implementation]` | `ArrayAttr<BufferDescAttr>` | `func.func` function boundaries | Aligned with `arg_descs` by block argument index |
| `afir.workspace_plan` `[New in this phase, requires full implementation]` | `ArrayAttr<BufferDescAttr>` | Function-level workspace/temporary resource plans | Lifecycles not inferred by Capability alone |

## 14.6 Current Op Master Table: Data and Transfer Categories

| Op | ODS form | Operands/results | Current type constraints | ComputeType/Unit | Key rules |
|---|---|---|---|---|---|
| `afir.scalar` | Nullary | 0 -> 1 | I8/UI8/I16/UI16/I32/UI32/I64/UI64/F16/F32; value as the corresponding scalar attr | `Invalid/Scalar` | Compile-time scalar attribute; no destination |
| `afir.index_expr` | Nullary | 0 -> 1 | I8/UI8/I16/UI16/I32/UI32/I64/UI64/F16/F32 | `Invalid/Vector` | Symbolic/index expression values; no destination |
| `afir.load` | Bufferizable unary | logical 1 -> 1; buffer form input + destination -> result | ODS `I8/UI8/I16/UI16/I32/UI32/I64/UI64/F16/F32`; standard Tensor/MemRef constrained, with legacy AscendC shaped intermediates staying migration-compatible; rank/shape may differ | `Load/MTE2` | Target result tied with destination; target usually UB, adding the `AFIR_TransferIn` marker this phase |
| `afir.store` | Custom BaseOp | logical 1 -> optional 1; canonical buffer form source + destination -> 0 | Same as `load`'s ODS data transfer type constraints; result/destination optional | `Store/MTE3` | This phase adds the canonical resultless store; target descriptors in destinations; marked `AFIR_TransferOut` |
| `afir.symbolic_eval` | Independent Op | variadic inputs -> 1 | `AnyType` | No ComputeType/Unit | `expr`, `positive_args`, `overflow_checked`, `safety_verified`; no memory effects |

## 14.7 Current Op Master Table: Unary Compute Categories

| Op set | ODS form | Input/result | element type | Trait/Interface | ComputeType/Unit |
|---|---|---|---|---|---|
| `abs`, `exp`, `ln`, `sqrt`, `rsqrt`, `reciprocal`, `erf`, `tanh`, `sigmoid` | Unary math | 1 -> 1, same shape | F16/F32 | `Pure`, `SameOperandsAndResultType` | `Elementwise/Vector` |
| `relu` | Unary math | 1 -> 1, same shape | I32/F16/F32 | `Pure`, same shape | `Elementwise/Vector` |
| `neg` | Unary math | 1 -> 1, same shape | I16/I32/F16/F32 | `Pure`, same shape | `Elementwise/Vector` |
| `logical_not` | Unary math | 1 -> 1, same shape | UI8/I16/I32/F16/F32 | `Pure`, same shape | `Elementwise/Vector` |
| `isnan`, `isfinite` | Unary base | 1 -> 1 | Input F16/F32, result UI8 | `Pure` | `Elementwise/Vector` |
| `leaky_relu` | Unary + scalar attr | tensor + `negative_slop: F32Attr` -> 1 | Input/result F16/F32 | `Pure`, same shape | `Elementwise/Vector` |
| `afir.broadcast` | Unary | 1 -> 1 | I8/UI8/I16/UI16/I32/UI32/UI64/F16/F32 | `Pure` | `Broadcast/Vector` |
| `afir.cast` | Unary type-changing | 1 -> 1 | Input I4/I8/UI8/I16/I32/UI32/I64/UI64/F16/F32/BF16; result I4/I8/UI8/I16/UI16/I32/UI32/I64/UI64/F16/F32/BF16 | `Pure` | `Elementwise/Vector` |

## 14.8 Current Op Master Table: Binary, Comparison, and Conditional Categories

| Op set | Input/result | element type | Result rules | Trait/Interface | ComputeType/Unit |
|---|---|---|---|---|---|
| `add` | 2 -> 1; currently has the optional destination buffer form | ODS `I16/I32/F16/F32`; standard Tensor/MemRef constrained, with legacy AscendC shaped intermediates staying migration-compatible | broadcast/compatible shapes | `InferTypeOpInterface`; adding `AFIRDestinationStyleInterface` this phase | `Elementwise/Vector` |
| `sub`, `mul`, `div`, `minimum`, `maximum`, `truediv`, `pow`, `bitwise_and`, `floor_div`, `gelu`, `sign` | 2 -> 1 | Constrained per ODS type lists: F16/F32, some including I16/I32/UI8/UI16 | `InferTensorTypeAdaptor`; result shapes after broadcast | `Pure` | `Elementwise/Vector` |
| `logical_or`, `logical_and` | 2 -> 1 | Inputs UI8/I16/I32/F16/F32; results UI8 | Same shape/broadcast compatible | `Pure`, `InferTensorTypeAdaptor` | `Elementwise/Vector` |
| `ge`, `eq`, `ne`, `gt`, `le`, `lt` | 2 -> 1 | Inputs per each Op's ODS list; results uniformly UI8 | Comparison result shapes are the broadcast input results | `Pure`, `InferTensorTypeAdaptor` | `Elementwise/Vector` |
| `clip_by_value` | 3 -> 1 | F16/F32 | Three inputs broadcast to the result shape | `Pure`, `InferTensorTypeAdaptor` | `Elementwise/Vector` |
| `select`, `where` | condition + 2 values -> 1 | condition UI8; values/results I16/I32/I64/F16/F32 | condition/value broadcasting | `Pure`, `InferTensorTypeAdaptor` | `Elementwise/Vector` |

## 14.9 Current Op Master Table: Transform, Reduction, and Extended Categories

| Op | ODS form | Operands/results | Attributes | Types/rules | ComputeType/Unit |
|---|---|---|---|---|---|
| `afir.concat` | Variadic | N inputs -> 1 | `concat_axis: I32Attr` | I8/UI8/I16/UI16/I32/UI32/I64/F16/F32; dimensions outside axis compatible | `Concat/Vector` |
| `afir.max`, `min` | Unary reduce | 1 -> 1 | `axis: I32Attr` | F16/F32; result shapes derived from axis | `Reduce/Vector` |
| `afir.sum` | Unary reduce | 1 -> 1 | `axis: I32Attr` | I32/F32 | `Reduce/Vector` |
| `afir.mean` | Unary reduce | 1 -> 1 | `axis: I32Attr` | F32 | `Reduce/Vector` |
| `afir.prod`, `any`, `all` | Unary reduce | 1 -> 1 | `axis: I32Attr` | F32 | `Reduce/Vector` |
| `gather`, `split`/`slice`, `transdata`/`transpose`, `matmul`/`batch_matmul`, `conv2d` | Currently unregistered; interfaces reserved this phase | Defined by the corresponding Interfaces | axis/index/sections, layout mappings, M/N/K, convolution parameters, etc. | Must return deterministic `unsupported` before registration | Gather/Split/Transpose/Cube etc. per target profile |

## 14.10 Current Traits, Interfaces, and Verifier Capabilities

| Capability | Current source | Current coverage | Refactoring target |
|---|---|---|---|
| `Pure` | MLIR Trait | Most pure compute, broadcast, cast, condition, concat, and reduce | Kept; buffer-form compute Ops switch to explicit memory effects |
| `MemoryEffectsOpInterface` | Declared by `AFIR_Bufferizable*` and `store` | load/store and destination-style base classes | Uniformly reading source, writing destination, and result/destination alias semantics |
| `ConditionallySpeculatable` | bufferizable base classes, store | Currently declared | Kept with transfer/resource constraints supplemented |
| `SameOperandsAndResultType` | Unary math | Unary same-shape computations | buffer-form adds memref layout/space checks |
| `InferTensorTypeAdaptor` | Binary, condition, concat, reduce | broadcast/axis result shape derivation | Keeping the logical tensor form; buffer form uses destination/result verifiers |
| `AFIRRoleInterface` | `[Implemented this phase]` | buffer-form load/store/add/broadcast querying canonical target roles; missing/conflicting returns failure | `Input/Output/Compute/Constant` provided by descriptors, with transfer directions still provided by Transfer traits |
| `AFIRDataMoveInterface` | `[New in this phase, requires full implementation]` | No current implementation | Reuses MLIR memory effects; `load -> AFIR_TransferIn`, `store -> AFIR_TransferOut` as the direction's sole source |
| `AFIRDestinationStyleInterface` | `[New in this phase, requires full implementation]` | No current implementation | Destination counts, result tying, and alias queries |
| `AFIRIndexingMapInterface` | `[New in this phase, requires full implementation]` | No current implementation | `indexing_maps` vs endpoint views' rank, offset/size/stride validation, covering all transfer/transform Ops |
| `AFIRBroadcastInterface` | `[New in this phase, requires full implementation]` | No current implementation | Broadcast axes and result shapes |
| `AFIRReductionInterface` | `[New in this phase, requires full implementation]` | No current implementation | Reduction axes, result ranks, and write relationships |
| `AFIRLayoutTransformInterface` | `[Interface reserved this phase, returning unsupported when unimplemented]` | No current implementation | transdata/transpose's format/layout changes |
| `AFIRGatherInterface`, `AFIRSplitInterface`, `AFIRMatmulInterface`, `AFIRConvolutionInterface` | `[Interface reserved this phase, returning unsupported when unimplemented]` | No current implementation | Special Ops' operands/results, shapes, layouts, and resource requirements |

## 14.11 AFIR's Two Usage Forms

| Form | Example | Applicable stage | Constraints |
|---|---|---|---|
| logical tensor-form | `%r = afir.add %a, %b : (tensor<...>, tensor<...>) -> tensor<...>` | Generic AFIR, future Schedule migration, and Bufferization inputs | tensor operands/results; no destination |
| canonical buffer-form | `%r = afir.add %a, %b outs(%dst) : (memref<...>, memref<...>, memref<...>) -> memref<...>` | The current ScheduleToAfir output, before MemoryAllocate | memref operand/destination/result; `%r` and `%dst` types and layouts must match |
| transfer buffer-form | `%r = afir.load %src outs(%dst) {indexing_maps = [identity, identity]} : (memref<GM>, memref<UB>) -> memref<UB>` | MTE2/MTE3 transfers | Directions by Op Traits; two `indexing_maps` giving source/target view mappings |
| canonical store | `afir.store %src outs(%dst) : (memref<UB>, memref<GM>)` | Writing back external outputs | No result; destination descriptors must exist |

## 14.12 Developers' Minimal Rules for Using AFIR

1. First confirm whether the Op is in B.6-B.9's "current" set; Ops marked `[Interface reserved this phase, returning unsupported when unimplemented]` can currently only generate `unsupported` diagnostics.
2. logical form uses `tensor`; the Schedule path directly uses buffer-form `memref`, with One-Shot Bufferize not inserted this phase.
3. Compute Ops' destinations must be passed explicitly through `outs(%dst)`; results are tied with destinations, and destinations are not treated as second results.
4. `load`/`store`'s directions are fixed by the `AFIR_TransferIn/AFIR_TransferOut` Traits; `indexing_maps` must explicitly write two identity or non-trivial affine maps.
5. Every result, function argument, and destination must have corresponding descriptors; multi-results align by SSA index.
6. `TensorDescAttr` directly describes a single value's layout, Schedule expressions, and role; the same SSA index's `BufferDescAttr` describes space, ID/reuse/slot/depth,
   temporary resource sizes, alignment, and `life_time_axis_id`; the two cannot replace each other, nor associate indirectly through `buffer_ref`.
7. Queue/Buffer resource domains are derived by roles, with numbers using `buffer_id`; `que_id`/`buf_id` remain only in Bridge DTOs and diagnostics as sources.
8. Any dtype, shape, layout, alias, binding, or lifecycle field conflicts must fail deterministically at the verifier/Bridge/MemoryAllocate stages.
