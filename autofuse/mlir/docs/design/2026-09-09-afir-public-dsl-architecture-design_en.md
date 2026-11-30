# AFIR DSL Architecture Refactoring Design

English | [简体中文](./2026-09-09-afir-public-dsl-architecture-design.md)

| | |
|---|---|
| **Date** | 2026-09-09 |
| **Status** | In implementation. Everything within this phase's scope has landed; the remaining four items (exiting `TQue` / Op completion / Schedule migration / ATT migration) and the performance baseline are in 5.7 |
| **Supersedes** | `2026-09-06-afir-ascendnpu-kernel-dsl-capability-design.md` |

---

## Summary

**Goal**: refactor AFIR from "the internal carrier format of fused scheduling results" into a **publicly exposable Ascend bottom-layer complete Kernel DSL**.

**Status quo**: AFIR's current problem is not "low Op coverage", but that **the attributes of values were encoded as attributes of Ops.**

This makes the IR unable to reuse MLIR's existing mechanisms, unable to survive rewrites, and unsafe to expose publicly. **Continuing to add Ops on the wrong encoding foundation only amplifies the cost.**

**Target architecture** — four-layer namespaces, with the public surface and the internal surface physically separated:

| Layer | Namespace | One-sentence responsibility | Form | External |
|---|---|---|---|---|
| Payload IR | `afir` | What this kernel **is** | Dialect (Op + Type + Attr) | **Public, stable** |
| Scheduling transforms | `transform.afir.*` | **How** to obtain it | transform dialect extension | **Public** |
| Candidate identity and selection | `afplan` | **Which** candidate this is and why it was selected | **Attributes only, no Ops** | Internal |
| Migration and provenance | adapter namespace | Where it came from and fields not yet modeled | Attributes only | Internal, with deletion conditions |

**This phase does**: namespace division of labor, moving value attributes into Types, SSA-izing resources, converging the attribute system, migrating Schedule to transform, P0 semantic completion, and making the completeness criteria executable. (Capability's cost interface, originally listed in this phase, was changed to be handled together with the ATT module migration, see 3.5.)

**This phase does not do**: ATT internal structure migration, unifying the symbolic systems, the P1/P2 semantic families, the external open-source operation plan, or the per-Op ODS and conversion pattern implementation details.

---

# 1 Analysis

## 1.1 Background

We are currently in the legacy Codegen module migration phase and need to reuse the legacy Schedule module. Compute optimization and Buffer allocation are done by the Schedule module, meaning the current AFIR mainly carries code generation capability. So the current AFIR's input is the compute graph that has already completed buffer-allocation optimization.

## 1.2 Problem Analysis

This introduces an information encoding problem. In MLIR, the standard structure for the inherent attributes of an SSA value (address space, layout, shape/stride) is the **Type**. AFIR instead makes them `ArrayAttr`s hung on Ops and aligned by subscript:

- Each Op carries 6 descriptor arrays: `{operand, result, destination} × {tensor, buffer}`;
- The func carries 2 more (`arg_descs` / `arg_buffer_descs`) plus an `afir.num_inputs`;
- The space / role / stride of the same SSA value is **stored once per use site**, requiring runtime cross-validation of consistency;
- While `memref`'s built-in memory space and layout extension points are **completely unused**.

| Statistic | Value |
|---|---|
| `afir.` prefixed attribute name constants | **61** (`AFIRAttributes.h`, 75 string constants in total) |
| Flat attributes duplicating `BufferDescAttr` fields | **At least 6 groups** |
| Files directly coupled to descriptor encoding | **24** (18 non-test: 6 dialect definitions + 12 consumers) |
| Dead fields caused by tensor/buffer form mutual exclusion | **Always half of the 6 arrays** |
| The space / layout carried by `MemRefType::get()` | **None** (`bridge/AfirBuilder/AfirBuilder.cpp:98`) |

Three code sites best illustrate the cost:

1. **`AFIRVerifierUtils.cpp:98` (`getCanonicalTargetRole`)** — the role is stored twice (`destination_descs` and `result_descs`), so a piece of code is needed to check that the two copies are consistent. **Under the Type scheme this inconsistency is structurally impossible**, and the check would not need to exist at all.

2. **`AFIRVerifierUtils.cpp` (`regularOperandCount = getNumOperands() - destinationCount`)** — positional arithmetic slices the operands into two segments, then indexes three arrays by subscript. **None of RAUW / canonicalize / DCE / fold maintains these arrays**; every rewrite requires manual re-slicing. The very reason `AFIR_RejectUnknownAttributes` exists is that this design cannot survive attribute drift, so the dictionary had to be locked down.

3. **`MemoryAllocate/CanonicalBindings.cpp`** — must maintain the `CanonicalValueInfo` / `CanonicalBindings` side tables to look values back up into descriptors. **These side tables are exactly what the Type could have provided for free.**

## 1.3 Problem Inventory

Code locations follow `reorg/mlir-inductor-launch-pipeline`, with paths relative to `autofuse/mlir/` (ATT-related relative to `autofuse/`).

### 1.3.1 Architecture Problems

| # | Problem | Location | Impact |
|---|---|---|---|
| A1 | **Value attributes encoded as Op attributes** (root cause) | `dialect/AFIR/IR/AFIROpBase.td:41-56` | Cannot reuse MLIR mechanisms; cannot survive rewrites; D1-D3 all derive from this |
| A2 | Public surface and internal surface not separated | The whole dialect | Public exposure would freeze autofuse internal structures into the public IR |
| A3 | Schedule has no IR representation; scheduling decisions descend as attributes | `optimize/autoschedule` ↔ `bridge/ScheduleToAfir` | The scheduling process is invisible, non-replayable, and not independently regression-testable |
| A4 | The cost model is outside AFIR and only recognizes AscendC | `att/gen_model_info/api_perf_register/`, `bridge/PlanSelector` | **Once the PTO-ISA backend is integrated, plan selection will silently go wrong**; **not mitigated this phase**, handled with the ATT migration (see 3.5) |
| A5 | ATT carries its own hardware model, bypassing TargetProfile | `att/base/arch_param.h` | Two fact sources, an order of magnitude apart in precision; touches red line Graph-2 |
| A6 | AFIR Core depends on backend dialects through string comparison | `dialect/AFIR/IR/AFIROpBase.td:33` | Violates the "Core does not bind to backends" foundational principle; touches red line Graph-2 |

### 1.3.2 Design Problems

| # | Problem | Location | Impact |
|---|---|---|---|
| D1 | 6 parallel desc arrays per Op, plus 2 more on func + `num_inputs` | `AFIROpBase.td:41-56`, `AFIRVerifierUtils.cpp` | The two forms are mutually exclusive, so half the arrays are always dead fields |
| D2 | Multiple copies of the same fact requiring runtime cross-validation | `AFIRVerifierUtils.cpp:98` | No single source of truth |
| D3 | Subscript coupling that MLIR rewrite mechanisms do not maintain | Positional arithmetic in `AFIRVerifierUtils.cpp` | Every rewrite requires manual re-slicing |
| D4 | Three parallel encodings: structured Attr / flat string keys / nested dictionaries | `AFIRAttributes.h` | See I2, I3 |
| D5 | IR attributes recording pass execution status | `afir.loop_generated` / `memory_allocated` / `ascendc_materialized` / `pipeline_synchronized` | The IR is not self-describing; passes are not composable |
| D6 | Re-inventing existing MLIR mechanisms | `afir.arg_descs` / `arg_buffer_descs` / `num_inputs` | `arg_attrs` / `res_attrs` are maintained automatically by MLIR |
| D7 | Two symbolic systems | ATT `af::Expression` ↔ AFIR `afir::Expression` | The same SymEngine backend, two wrappers + string round-trips, with metadata easily lost |
| D8 | `memref`'s memory space and layout completely unused | `bridge/AfirBuilder/AfirBuilder.cpp:98` | Forces `MemoryAllocate` to maintain a value→desc side table |

### 1.3.3 Implementation Problems

| # | Problem | Location | Handling |
|---|---|---|---|
| I1 | `ir_attr_def` declared on all 54 Ops, **zero reads and zero writes** | `AFIROpBase.td:47` | Moved out of Core to the adapter (3.7), **not deleted** (the Schedule migration will use it) |
| I2 | Two buffer id attributes, `afir.buf_id` and `afir.buffer_id` | `AFIRAttributes.h:36-37` | Merged into one |
| I3 | 6 groups of flat attributes duplicating `BufferDescAttr`; 6 axis-related ones duplicating `AxisAttr` | `AFIRAttributes.h` | Merged into one (buffer group + `axis_desc` in step 2; the other 5 axis-related ones in step 3b, see 5.1) |
| I4 | AscendC memory space uses magic numbers (visible in LIT as `memref<16xf16, 22 : i32>`) | `AscendCKernelABI.cpp:88` | Converged into a single-point mapping; AFIR uses `#afir.space` throughout |
| I5 | **53 of** the 54 Ops lack ODS `summary` / `description` | `dialect/AFIR/IR/Ops/*.td` | The external exposure tiers (`stable` / `experimental`) enforce completion, gate in 2.5 |
| I6 | `afir.is_inductor`: a framework type judgment **actually written into IR** (the only write site, no read site) | `AFIRAttributes.h:77`, `bridge/AfirBuilder/AfirBuilder.cpp:1088` | **The goal is to delete this parameter entirely**, not just move it out of IR; touches red line Graph-2, see 3.7 |
| I7 | Descriptor encoding has **no equivalence / round-trip tests** | `test/` | Hard precondition of migration (5.3) |

---

# 2 Target Architecture

## 2.1 Positioning

**The answer this document gives**: what AFIR provides is the whole of the **kernel semantic layer + programmable scheduling interface + target capability mapping framework**. The three together form a horizontal capability that a generic operator IR does not provide: the same kernel semantics, through programmable scheduling scripts, produce multiple candidates, which are then decided by capability and cost evaluation onto which backend's which implementation.

## 2.2 The Four-Layer Namespaces

See the layering table in the summary. The dependency direction is one-way:

```
afir            ← does not know transform.afir exists
transform.afir  → depends on afir
afplan          → attached to afir's funcs, but not depended on by afir semantics
adapter         → depends on all three; not the reverse
```

## 2.3 Definitions and Ownership Criteria

> **Definition**　`afir` describes what a single candidate looks like; `afplan` is **internal attributes produced by the scheduling stage (i.e. `transform.afir.*` after migration)**, describing "**which candidate this is, why it was selected, and how to dispatch among candidates at runtime**".

The definition states "what it is", but for the four-layer division to hold, we also need a rule that independently judges "which layer a piece of information belongs to" — otherwise `afplan` will gradually absorb all hard-to-classify fields and degrade into yet another attribute dictionary.

**Criterion**　When there is only one candidate in the candidate set, does this information still affect the generated kernel code?

- **Yes** → `afir`. Example: `tiling_key` still decides the TilingData structure and entry dispatch.
- **No**, it only affects distinguishing and dispatching among candidates → `afplan`. Example: `plan_id`, `score_func`, `template_counts_per_stage`.

The criterion cannot look only at the source. `transform.afir.*` produces **both** the kernel body (loops / buffers / space / layout → `afir`) and candidate metadata (→ `afplan`) at the same time; "produced by scheduling" is a real property of `afplan`, but insufficient to separate the two categories.

**Verification**　Look at the **last consumer** of this information in the compilation flow:

| Last consumer | Ownership |
|---|---|
| lowering / verifier / backend code generation, affecting the generated kernel or its ABI | **`afir`** (public) |
| PlanSelector, or the candidate-dispatch part of the entry / tiling generators | **`afplan`** |
| The transform interpreter (disappears when the scheduling stage ends) | **`transform.afir`** |
| Only the bridge reads it when constructing AFIR, or nothing reads it today | **adapter** |

This step can be done with grep directly. The following table is the actual read sites in the current code (paths relative to `autofuse/mlir/`):

| Information | Current read sites | Ownership |
|---|---|---|
| `tiling_key` | `GenKernelEntry.cpp:99,103` — enters kernel entry dispatch and TilingData | `afir` |
| `plan_id` / `subgraph_id` | `PlanMetadata.cpp:27` (`readPlanMetadata`), consumed via `TilingProgramSpec.cpp:47`, `GenAggregateKernelEntry.cpp:98-99` | `afplan` |
| `stage_id` / `template_id` | `GenTilingData.cpp:235,278` | `afplan` |
| `template_counts_per_stage` | `GenKernelEntry.cpp:283` | `afplan` |
| `score_func` | **No read site** (registered only in the known-attribute table at `AFIRDialect.cpp:89`) | `afplan`, see below |
| `shape_guards` / `shape_asserts` | **No read site** | To be confirmed, see below |
| `frontend_shape_vars` | `TilingProgramSpec.cpp:105` — the shape parameter list of the host tiling function | `afir` |
| `is_inductor` | **No read site** | adapter |
| `ir_attr_def` | **No read site** | adapter (3.7) |

> The table above is the read-site census **before migration**, with line numbers matching the code before step 7 landed. The ownership conclusions are unchanged; the encoding has landed in step 7 of 5.1 as `#afplan.candidate` / `#afplan.variant` / `#afplan.stages`; `stage_count`, which the census missed at the time (its value always equals the length of `template_counts_per_stage`, zero read sites), was discovered and deleted during implementation.

`tiling_key` is the item easiest to mis-own: it looks like a number for "which tiling was selected", but after fixing the candidate to one, it **still** decides the TilingData structure and entry dispatch (`GenKernelEntry.cpp:99,103`), so it belongs to `afir`. The criterion and verification agree on this item, needing no exception handling.

### The Three Write-Only Attributes

`score_func`, `shape_guards` / `shape_asserts`, and `is_inductor` currently **have only write sites and no read sites**. Per attribute:

| Attribute | Write sites |
|---|---|
| `score_func` | `AfirBuilder.cpp:926` (template level), `:1091` (plan level) |
| `is_inductor` | `AfirBuilder.cpp:1088` |
| `shape_guards` / `shape_asserts` | `AfirBuilder.cpp:1097` / `:1098` |

The criterion cannot decide ownership from this alone; the real consumers must be investigated first:

- **`shape_guards` / `shape_asserts`**: if truly used to express "under which shapes this kernel variant is valid", it is a kernel semantic contract → `afir` (public); if it is just the bridge passing through to external ATT, it belongs to the adapter. **This document plans for the former, to be confirmed at implementation.**
- **`score_func`**: the consumer is outside MLIR (ATT scoring), so it belongs to `afplan`.
- **`is_inductor`**: no matter who the consumer is, it should not stay in the IR, and **the goal is to delete this parameter entirely** (red line Graph-2, see I6 and 3.7).

"Write-only" is itself a signal: it means the attribute's consumer is outside the repository, or the attribute has become ineffective. The implementation phase should confirm them one by one, without defaulting to keeping them.

### Layer Ownership

Three more items involve no concrete attributes and are placed directly by layer: the scheduling transforms themselves belong to `transform.afir`; the scheduling results (loops / buffers / space / layout) are already the `afir` body; cost formulas belong to the Capability / Implementation layer (3.5).

Attribute naming avoids stutter: `#afplan.candidate<>`, `#afplan.space<>`, `#afplan.cost<>`. `afplan` is registered as an **attributes-only dialect** (no Ops, no Types), with registration cost near zero.


## 2.4 Target Data Flow

```mermaid
flowchart TD
  F[Inductor fused subgraph] --> A[adapter: DTO to afir]
  A --> P0["afir tensor form (unscheduled)"]
  P0 --> T["transform.afir scripts A/B/C"]
  T --> P1["afir buffer form × N, each with #afplan.candidate"]
  P1 --> C["Capability query: SupportState + constraints + Cost"]
  C --> S[PlanSelector: static selection / dynamic multi-plan retention]
  S --> L[Lowering to the target API dialect]
  L --> E[AscendC source + TilingData + entry + host tiling + Launch]
```

External users thereby get three usages: writing kernels by hand with `afir` only; `afir` + custom `transform.afir` scripts; and fully automatic scheduling.

## 2.5 Stability Tiering

Once exposed, `afir`'s Op mnemonics, Types, and Attribute names become API/ABI contracts. **Before exposure is the one and only zero-cost refactoring window** — this is the strongest justification for this refactoring.

| Tier | Meaning | Change requirements |
|---|---|---|
| `stable` | Public contract, externally dependable | Breaking changes require a major version + migration diagnostics |
| `experimental` | Public but may change | Explicitly marked; may change within minor versions |
| `internal` | Not external; `afplan` and the adapter are entirely here | Free evolution |

The `stable` and `experimental` tiers mandatorily require ODS `summary` / `description` — they go directly into the generated external documentation. The gate script is `tools/af-mlir-tools/check_afir_ods_docs.py`; missing entries block the PR.

### Tiering Criteria (added 2026-09-13)

The table above says what each tier **means**, but not **how to judge which tier an Op belongs to**. Without criteria, tiering degenerates into subjective labeling: whoever writes it decides, and nothing would catch a mislabel.

The criteria are set by "what pins down this Op's form", three items accumulating progressively:

| Tier | Criteria |
|---|---|
| `internal` | Default. Fails all items below |
| `experimental` | Three items hold simultaneously: **(a)** it has a producer — the bridge or some pass produces it; **(b)** it has a registered target implementation, i.e. completeness criterion C4 holds for it; **(c)** an end-to-end case covers the code it produces. ODS `summary` / `description` are mandatory |
| `stable` | All `experimental` requirements, plus: the form has remained unchanged for at least one full version cycle; and **the time point and scope of external exposure are determined** (the 3.0 to-be-confirmed item, not yet determined) |

The three criteria are not filler: **(a)** an Op form without a producer has never been exercised by real input; **(b)** an Op without an implementation cannot generate target code, and exposing it equals exposing an interface that fails at compile time; **(c)** having an implementation but never running end-to-end verifies only "it can be translated", not "the translation is correct". All three are mechanically checkable facts, not judgments.

**Those satisfying (a)(b)(c) today**: `afir.add` / `afir.load` / `afir.store` / `afir.block_id` (the currently working Vector fusion path) and the three sync-family Ops (`afir.event_record` / `afir.event_wait` / `afir.pipe_barrier`), plus `afir.tiling_param`, are all `experimental`. The rest stay `internal` — they have ODS definitions but no registered implementations, so C4 does not hold for them.

**This phase freezes no `stable` tier**. The second precondition of `stable` (the exposure time point and scope) is still the 3.0 to-be-confirmed item; labeling any Op `stable` before it is determined means constraining later refactoring with a promise that does not exist yet, and the sentence at the start of 2.5 — "before exposure is the one and only zero-cost refactoring window" — is precisely the strongest justification of this refactoring.

---

# 3 Refactoring Scheme

## 3.0 Design Constraints and Premises

### Constraints

1. **Migration period**: AFIR is designed per the standard reasonable scheme, **not sacrificing IR design quality for legacy compatibility**. All legacy differences are absorbed by an independent adapter layer, and the adapter must have explicit deletion conditions.
2. **External exposure**: see 2.5.
3. **AFIR Core does not bind to backends**: it contains no AscendC / PTO / CCE API names, chip model strings, or fixed event numbers, and **does not indirectly depend on backends through dialect namespace string comparison**.
4. **The AscendC side is minimally modified**: differences from AscendC (including memory space encoding) are absorbed in a single-point mapping at the conversion boundary; no magic numbers appear on the AFIR side.
5. **No API cloning**: no Op per backend API variant. A few orthogonal primitives + verifiable strongly typed family attributes.
6. **Do not re-invent standard dialects**: control flow uses `scf`, buffers use `memref`, views use `memref.subview`, and transforms use the `transform dialect`. AFIR only adds Ascend-specific semantics.
7. Keep or reduce compatibility of the existing Autofuse ABI, build entries, script arguments, and run package layout; introduce no new CANN dependencies.

### Assumptions and To-Be-Confirmed Items

| Assumption / dependency | Status |
|---|---|
| MLIR/LLVM 21.1.8 baseline; `memref`'s memory space and layout extension points available | Confirmed |
| The `Scheduler`'s graph rewrite sequence can map to transform ops | Form confirmed (3.4); per-item mapping to be confirmed |
| ATT is **not migrated** this phase; the target form splits performance formulas by implementation granularity | Confirmed (phasing in 3.5) |
| A cost interface is **not provided** short-term; all `ImplementationKind`s have no cost provider; implementation selection goes through rule judgment | Confirmed (the original assumption "covering only AscendC" has been corrected, see 3.5) |
| SymEngine is the common symbolic backend of ATT and AFIR | Confirmed (`ge::Symbol` and `afir::Expression` share the same origin) |
| **The transform dialect is usable and extensible on the current LLVM baseline** | **Confirmed** (LLVM/MLIR 21.1.8, `smoke/transform_dialect_baseline.mlir`). But it is not the only precondition of step 9, see the step 9 paragraph of "Landed form and differences from the original" in 5.1 |
| L0C→UB is supported only by 3510/5102 (`FixpipeConfig.isToUB`); V2201 can only do L0C→L1/GM | Confirmed (3.6.2) |
| AscendC exposes L0-level `Mmad` / `MmadMx`, not only the whole Matmul template | Confirmed (`basic_api/kernel_operator_mm_intf.h`) |
| **The time point and scope of external exposure** | After the stable-layer definition is complete |
| **The Capability modeling granularity of epilogue capabilities** (how relu / quant / layout / channel-split per-arch differences enter the constraint table) | **To be confirmed** (decides the epilogue attribute schema of 3.6.2) |
| **The state management scheme in conversion for the stateful `SetFixPipe*` configuration** | **To be confirmed** (a lowering risk, see 3.6.2) |
| **The real condition behind `is_inductor`**: what capability the disjunction `enable_autofuse_pgo \|\| is_inductor_scene` represents, and how to name it | **To be confirmed** (decides whether the parameter can be deleted entirely; needs ATT-side cooperation, see 3.7) |
| **The layout derivation strategy**: layout specified by the bridge, derived by a pass, or a mixture | **To be confirmed** (ADR-16 fixed the representation but not the source; on the Cube path A/B/C's layouts and transfer transforms must be consistent — a constraint propagation problem, see Appendix C.5) |

## 3.1 Value Attributes Move into Types

**Status quo**　`MemRefType::get(shape, elem)`, with no space and no layout; space is provided by `BufferDescAttr` (D8).

**Scheme**

- Define `#afir.space<gm|ub|l1|l2|l0a|l0b|l0c>` as the memref memory space.
- Define `#afir.layout` as the memref layout, using **orthogonal decomposition** rather than a flat enumeration (ADR-16):

  | Dimension | Values | Description |
  |---|---|---|
  | Outer layout | `row_major` / `col_major` | The matrix interpretation when unblocked |
  | Block layout | `none` / `row_major` / `col_major` | Whether internally blocked into fixed-size base blocks (fractal) |
  | Base block size | Integer **parameters** | For example 512B for A/B operands and 1024B for accumulators; not enum values. **At landing, the unit changes from bytes to element counts per dimension**, for the reason see the step 6 paragraph of 5.1 |

  A flat enumeration (`nd|nz|dn|fractal`) explodes with combinations; orthogonal decomposition is composable, and with the base block size parameterized no new enum items are needed across generations. The mapping query reuses MLIR's built-in `MemRefLayoutAttrInterface` (no separate `LayoutInterface` is invented), and **backends are not allowed to guess by strings**; what is actually provided is a multi-result affine map of "logical index → physical index space" rather than a linear offset, for the reason see the step 6 paragraph of 5.1.
- **An orthogonal `role` dimension is added beyond `space`** (ADR-18). `space` is the physical location (the buffer planner allocates by physical capacity and must be kept), while `role` is the semantic role (matmul left/right operand, accumulator, vector, scalar). `role` decides which pipeline processes the value and which Ops are legal on it, stable across generations; `space` changes across generations. The two do not replace each other.
- The AscendC-side integer memory space encoding is concentrated in the single-point mapping `getAscendCGlobalMemorySpaceAttr()` (`AscendCKernelABI.cpp:88`, already used in 5 places), and **no magic numbers appear on the AFIR side** (constraint 4, solving I4).

**Type boundary criteria** (fixed in writing, avoiding re-arguing per Op):

| Storage nature | Type |
|---|---|
| Addressable on-chip / off-chip storage (GM / UB / L1 / L0A / L0B / L0C / workspace) | Standard `memref` + `#afir.space` + `#afir.layout` |
| Handle-like (token / event) | A dedicated opaque Type, produced and consumed only by the corresponding Ops. **No queue type**; for the reason see ADR-12 |

**No `!afir.tile` / `!afir.fragment` is set.**　L0A / L0B / L0C are **addressable on-chip storage** (AscendC's `LocalTensor` addresses into them), and layout constraints can be carried by the blocking dimension of `#afir.layout`, with no dedicated type needed. If dedicated types were used instead, `memref.alloc` (ADR-10), `memref.view` (ADR-11), `memref.subview` (double buffering taking the stage) and destination-passing accumulation (ADR-2) would all fail, and the conclusion of 3.6.1 that "the inner pipeline needs no new Op" would not hold either. Real registers, if needing modeling in the future, will be evaluated separately then.

**Benefit**　`memref`'s built-in verifier takes effect; `subview` / `cast` automatically keep space and layout; conversion patterns can match directly on Types; the `MemoryAllocate` side tables can be simplified.

**Open item: where does layout come from**　This section fixes the **representation** of layout, not its **source** — specified by the bridge, derived by a pass, or a mixture. On the Cube path, the layouts of A/B/C and the transfer-time transforms must be mutually consistent; this is a **constraint propagation problem**, not per-value independent decisions. The reference system's approach is an independent layout inference pass (constraint grouping + per-group selection, Appendix C.5). Listed as a 3.0 to-be-confirmed item.

> This item is a **precondition of Cube support** — the root cause of NZ / fractal being inexpressible is that layout did not enter the Type.

### 3.1.1 Boundary Semantics: Existing Mechanisms to Be Promoted into IR

Tail blocks are handled by generated code: the loop preamble derives `actual_size` by a three-way judgment on the outer index (`codegen/codegen_kernel.cpp:998`), and all downstream size expressions become the underlying API's computation parameters after **symbolic substitution** via `size.Replace(actual_sizes)` (`codegen_kernel.cpp:848`).

**Scheme: express the same semantics with standard MLIR** (ADR-17).

```mlir
%tile   = memref.alloc() : memref<128x256xf16, #afir.space<ub>>
%actual = affine.min affine_map<(d0)[s0] -> (128, s0 - d0)>(%i)[%N]   // tail block judgment
%v      = memref.subview %tile[0, 0] [%actual, 256] [1, 1]            // valid region
afir.reduce %v ...
```

`memref.subview`'s dynamic size is designed exactly for this. Compared with making the valid region a type field, symbolic extents have three advantages: **always visible at compile time** (foldable, range-analyzable, with ready-made simplification for `affine.min`), **naturally N-dimensional per axis**, and **reusing standard dialects** (constraint 6).

This is one place where AFIR's existing design is better than the reference system (see Appendix B for details); the migration task is to promote `actual_size` from generated code into an SSA value in the IR, not to add a new concept.

## 3.2 Resource Identity and Lifecycle Become SSA

**Status quo**　Carried by `BufferDescAttr`'s `buffer_id` / `reuse_id` / `slot_count` / `queue_depth` / `life_time_axis_id`.

**Scheme**

- **Allocation reuses `memref.alloc` / `memref.dealloc`, without introducing `afir.alloc`** (ADR-10). Space and layout are already in the type; `memref.alloc() : memref<128xf16, #afir.space<ub>>` already carries all the information, and a custom Op adds no expressive power.
- **Reuse is expressed as "the same base + individual views", without introducing `afir.reuse`** (ADR-11):

```mlir
%pool = memref.alloc() : memref<2048xi8, #afir.space<ub>>
%a = memref.view %pool[%c0][] : memref<2048xi8, #afir.space<ub>>
                             to memref<128xf16, #afir.space<ub>>
// After %a's live range ends, the same pool goes to %b
%b = memref.view %pool[%c0][] : memref<2048xi8, #afir.space<ub>>
                             to memref<256xi8,  #afir.space<ub>>
```

- **No queue / ring buffer abstraction is built** (ADR-12). Multi-buffering depth is expressed as the stage dimension of the memref (such as `memref<2x128xf16, #afir.space<ub>>`), and inter-stage dependencies are carried by the tokens / events of 3.6.
- The lifecycle is the def-use range, directly reusing MLIR's `Liveness` analysis.
- `BufferDescAttr` **keeps only the planning results** (alignment, size expressions); identity and ownership move to SSA.

**Why no queue**　AscendC's `TQue` bundles two things: the allocation of on-chip storage, and the automatic synchronization insertion of MTE2/MTE3 transfers (`EnQue` / `DeQue`). The cost of bundling is that **TQueue space and TBuffer space cannot reuse each other**, causing obvious on-chip space waste. AFIR's direction is decoupling — **storage goes to memref, synchronization goes to tokens / events**. After decoupling, a queue is no longer a resource but only a synchronization pattern, with no need to model it in the IR.

Backend feasibility is confirmed: the forked AscendC dialect provides both the direct management path (`TBufOp` / `TPipeInitBufferOp` / `TBufGetWithOffsetOp`) and explicit synchronization primitives (`SetFlagOp` / `WaitFlagOp` / `PipeBarrierOp`), without depending on `TQue`'s enque/deque.

**This decision strongly couples 3.2 with 3.6.**　Giving up `TQue`'s automatic synchronization means correctness is guaranteed by AFIR itself. Completeness criterion **C2 is upgraded from "expected to achieve" to "a precondition of this scheme"**: managing on-chip buffers directly with an incomplete token / event layer has a failure mode of silent data races, not compile errors. A race checker is mandatory in testing; LIT alone is not enough (see 5.3).

**Benefit**　Resource ownership is traceable and release points verifiable; the `CanonicalValueInfo` / `CanonicalBindings` side tables can be greatly simplified or eliminated; after the TQueue / TBuffer partition disappears, on-chip space can be reused uniformly.

**Algorithm essentials**　Collect definitions and uses in stable topological order and compute live intervals. Reuse is allowed only when space, size, alignment, and layout are compatible and the intervals do not overlap.


## 3.3 Attribute System Convergence

**Status quo**　61 attribute name constants, three parallel encodings (D4).

**Scheme** (ordered by risk from low to high, independently committable)

| Action | Content |
|---|---|
| Delete dead code | `ir_attr_def` removed from `AFIR_CommonAttrs` (carried by the adapter instead, 3.7) |
| Eliminate duplicated encodings | Choose one of `afir.buf_id` and `afir.buffer_id`; `alignment_bytes` / `life_time_axis_id` merged with `BufferDescAttr`; the 6 axis-related flat attributes merged with `AxisAttr` (`axis_desc` deleted with step 2, the other 5 in step 3b) |
| Change destinations per ADR-12 | `queue_depth` / `slot_count` no longer merged into `BufferDescAttr`, becoming the memref stage dimension; `reuse_id` becomes the structural expression of "same base + view" (ADR-11) |
| Eliminate nested dictionaries | `afir.dim_symbols` (`id`/`arg`/`dim`/`expr`), `afir.var_relations` (`dst_stage`/`src_stage`/`dst_var`/`src_expr`), and `afir.api_tiling_fields` become strongly typed Attrs |
| Remove stage markers | `loop_generated` / `memory_allocated` / `ascendc_materialized` / `pipeline_synchronized` are no longer IR state. Pipeline order is guaranteed by the fixed pipeline; legality checks use a `ConversionTarget` legality predicate |
| Reuse MLIR mechanisms | `arg_descs` / `arg_buffer_descs` / `num_inputs` switch to `func`'s `arg_attrs` / `res_attrs` |

**Benefit**　Each fact has exactly one encoding; `AFIR_RejectUnknownAttributes` is no longer offset by the escape hatch.

**Discipline**　New attributes prefer strongly typed Attrs; introducing a `DictionaryAttr` requires stating the reason and deletion conditions in review.

## 3.4 Schedule Migrates to `transform.afir`

**Status quo**　`optimize/autoschedule` is confirmed to be **transform-style**:

```
AscGraph → GenTilingCase / PrepareTilingCases → PruneTilingCase
         → ProcessOneTilingCase (per candidate):
              Scheduler::DoScheduler()
                SelectLoopAxis → TileSplit → BlockSplit → ApplyTiling
                → ApplyBlockSplit → FindVectorizedAxes
                → RemoveRedundantBroadcastNode / ModifyStoreAfterReduce
         → std::vector<AutoScheduleOutput>
```

The `Apply*` series **rewrites in place** on `ascir::ImplGraph` / `NodeView`; multiple candidates = applying different `TilingCase`s to the same input graph. This is exactly the shape of the transform dialect.

**Scheme**

- The payload is always `afir` (tensor form in, buffer form out). **The Schedule migration produces no new data dialect.**
- Each `Apply*` maps to one transform op: `transform.afir.tile` / `split` / `bind_block` / `vectorize` / `assign_space` / `plan_buffer`, etc. (the per-item mapping list is to be confirmed at implementation; the reference baseline is in Appendix C.3).
- Candidate generation = applying different transform scripts on the same payload; pruning and selection happen outside the transforms.

**Benefit**　The scheduling process becomes **replayable, diffable, and independently regression-testable** (currently scheduling decisions appear only in the final attributes, with the intermediate process invisible); candidate generation changes from a C++ loop into script application.

**Reversal condition**　If after migration the Schedule degrades into "compute the complete plan first, then construct the IR in one shot", the transform dialect is over-design, and it should fall back to bridge construction + `afplan` attributes (ADR-3).

**The expression form of candidates (a later topic)**　This scheme expresses N candidates as N transform scripts. The reference system uses another form: scheduling is a **trace with sampling points**, candidates = the same script + N sets of sampled values, and search is assigning values to the sampling points (Appendix C.2). If adopted, `afplan`'s expression volume would compress significantly, and candidate generation would decouple from the search strategy. **Not changed this phase**; to be evaluated after 3.4 lands and the `transform.afir` op set stabilizes.

**Risk**　The transform dialect has a learning curve, and script serialization and version management are new costs. Precondition validation is in the 3.0 to-be-confirmed items.

## 3.5 ATT: Cost Model Ownership and Hardware Parameter Unification

**Status quo**　ATT does four things of different natures:

| # | Responsibility | Code location | Nature |
|---|---|---|---|
| 1 | Per-AscendC-API performance formulas | `att/gen_model_info/api_perf_register/` | Backend-bound |
| 2 | Symbolic constraint modeling (axes / align / value_range / parent-child constraints) | `att/base/model_info.h` | Overlaps with AFIR |
| 3 | Tuning space solving | `att/generator/solver_pass/` | **The solver generates host C++ source and solves at runtime** |
| 4 | Host tiling code generation | `att/gen_tiling_impl`, `generator/tiling_data_gen/` | emitter |

**ATT is not a transform; it is a "cost model provider + host code emitter". No dialect is built.**

**Target form**

| ATT component | Goes where | Description |
|---|---|---|
| Performance formula library | **The Capability / Implementation layer** | Cost is an attribute of the "implementation", not of the "semantics" |
| Symbolic constraint modeling | **`afir`'s `AxisAttr` + `ExprAttr`** | The same SymEngine backend with two wrappers; needs unification |
| Tuning space solving | **Kept as an emitter**, with input changed to `afir` + `#afplan.space<>` | Solving happens at runtime |
| Host tiling generation | **Converged into `GenTilingData` / `TilingFuncEmitter`** | Two parallel paths currently exist |

The cost query extends the Capability layer:

```
CapabilityQuery(op, dtype, shape, layout, profile)
  → SupportState + 7 constraint categories      (existing)
  → Cost                          (new; ATT's performance formulas go here)
```

**The reason is correctness, not architectural purity**: ATT's formulas are per AscendC API. The same `afir.add` has different costs on AscendC / PTO-ISA / CCE. Today the cost model is outside AFIR and recognizes only AscendC — **once the PTO-ISA backend is integrated, plan selection will score PTO implementations with AscendC costs, and it will not report an error** (A4).

**Phasing**

This phase **does not migrate ATT** and **does not pre-define the cost interface** — the originally planned "interface first" has been falsified, see below.

| Item | This phase | Later |
|---|---|---|
| The `getCost` interface | ~~Defined per implementation, interface first~~　**deferred to the ATT module migration** | Defined with the ATT migration; the return form must be a **symbolic expression** |
| cost provider implementation | **Not done** | AscendC / PTO-ISA / CCE providers added per kind |
| ATT internal structure | Untouched | Performance formulas split by implementation |
| `att/base/arch_param.h` | **Deferred to the ATT module migration** | Landed with the ATT migration |
| Symbolic system unification | Untouched | `ExprAttr` unified inside IR |

> **Why the cost interface was deferred**　It was once landed per ADR-9's "interface first" as `CapabilityProvider::queryCost` (`Cost{double cycles}`), and was reverted together with the implementation after review. Three reasons: ATT's cost is a symbolic expression (`af::Expression`) to begin with; the same model is both evaluated at compile time with static shapes substituted and emitted as host C++ solved at runtime, and `Cost{double}` replicated only the first half; this scheme natively targets dynamic shapes, with no concrete element count available at compile time, so that provider would always return `Undetermined` on production paths; and implementation selection never relied on cost but on rule judgment (`DataMovementSelectionPolicy` selects `data_copy` / `data_copy_pad_extend` by `TargetFeature`), with cost comparison happening at plan granularity and necessarily solved at runtime.
>
> A4 therefore **remains an unmitigated opening**. Three acceptance items at ATT migration: **(a)** cost is defined at implementation granularity; **(b)** it returns symbolic expressions, with scalars being the special case when all symbols are foldable; **(c)** an implementation without a provider must manifest as "cannot compute" rather than 0, so that when PTO-ISA is integrated what is missing is a provider, not a wrongly scored result.

**Hardware parameter unification (handled at ATT migration, a known problem)**　`att/base/arch_param.h` currently has only two groups of hard-coded constants (`kV1ArchHardwareConfig{512,256}` / `kV2ArchHardwareConfig{128,256}`), bypassing the 40 data-driven TargetProfiles. Change to TargetProfile queries. **A performance model using wrong hardware parameters silently produces wrong plan selections** (A5).
> **Why it cannot be done first**　A full search of `autofuse/att/` for `TargetProfile` finds zero hits; today there is only the `mlir → att` direction, and for ATT to query TargetProfile a reverse interface must be built first; and the TargetProfile side also has no data source — `platform_config/*.ini` contains no cache line field (`MemorySpec::blockBytes` is the UB block, a different semantics that cannot substitute). The real defect is not "hard-coding exists" but "silent fallback": `arg_list_reorder.cpp` already takes the data-driven path, and `kDefaultCacheLineSize` is only the silent fallback when the value cannot be obtained — while "using wrong hardware parameters without erroring" is exactly A5's failure form. Two acceptance items at ATT migration: **(a)** taking the fallback produces a diagnostic and must not be silent; **(b)** cache line is first modeled in TargetProfile with the data source completed, then ATT queries it.

**Symbolic system unification (handled at ATT migration, a known problem)**　ATT uses `af::Expression` (= `ge::Symbol`/`ge::SymbolicUtils`), AFIR uses `afir::Expression` serialized into canonical strings, with SymEngine underneath for both. Direction: **inside IR, `ExprAttr` is the canonical form, and the ATT side changes to consume it**, avoiding `value_range` / `align` / `prompt_align` being lost in round-trips (D7).

**The reverse constraint on AFIR**　Because tile size is solved at runtime, tile-related shapes / strides in AFIR **must stay symbolic until host tiling generation, and must not be folded into constants midway**.

## 3.6 Kernel Semantic Completion (P0)

Complete the three P0 families on the correct encoding foundation.

| Family | Gap | Dependencies |
|---|---|---|
| Kernel program container | `afir.kernel` / `func` / `return`; kernel_arg classification (GM pointers / scalars / workspace / descriptor); thread / core / cluster mapping | None |
| Pipeline and synchronization | SSA-ized `token` / `await` / `event_record` / `event_wait` / `pipe_barrier`; **`!afir.token` carries the producer/consumer pipe pair** (ADR-19); pairing validation and event slot allocation; `pipeline` / `stage_loop` | **3.2** |
| Cube / MMA | **Only one Op, `afir.matmul`**, with the level decided by operand space (L0A/L0B → tile primitives, GM/L1 → macro forms); accumulation uses destination-passing + the `acc_phase` attribute; the L0C write-back is `afir.copy` + epilogue attributes | **3.1's layout**, **3.2's memref resources**, and **this section's synchronization** |

The P1 / P2 families (scan / sort / topk / quant, gather / scatter, atomic, conv) continue the existing priorities and are outside this round's scope.

> **The kernel program container**　`afir.kernel` / `func` / `return` are **not newly invented** (constraint 6): `func.func` / `func.return` already provide the symbol name, parameter list, parameter attributes, regions, and returns, and the `SymbolTable` / inliner / `FunctionOpInterface` family of facilities all hang on them. The Ascend-specific parts are only two things, each expressed with one attribute: whether the function is a kernel body or an entry (`#afir.function_role`), and what each parameter is (`#afir.kernel_arg<role = input|output|workspace|tiling (, index = N)?>`, hung on the parameter's own definition point).
>
> `#afir.kernel_arg` collects four things at once: a pair of **mutually exclusive** integer attributes `afir.input_index` / `afir.output_index` (hanging both is legal IR, discoverable only after the fact at the consumer), the count attribute `afir.num_inputs` (always equal to `arg_descs`' length, with consumers additionally doing positional arithmetic via `take_front(N)`), and two unwritten reverse-inference rules (workspace recognized by type equality, TilingData recognized by struct name). AscendC's C++ signature still requires workspace / tiling in the last two positions, but that positional convention is demoted from an **inference basis** to a **checked convention**.
>
> The vocabulary contains no "scalar" for now: today no producer or consumer produces scalar kernel parameters; adding it to the enum would place a term with neither implementation nor use case on the public surface.
>
> **thread / core / cluster mapping: the scaffolding exists, the hierarchy does not.** The logic block index is expressed by `afir.block_id` (backend-neutral, demoted to `GetBlockIdx` on the AscendC side), and the block-dimension split is expressed by `AxisType::BlockOuter` + `AxisAttr.bind_block`. What is missing is the hierarchy beyond multi-core (sub-block / cluster) and binding validation, which depends on hierarchy modeling in TargetProfile and belongs to Op completeness.

> **Pipeline and synchronization**　`!afir.token<from, to>` (ADR-19) is AFIR's first owned type — payload types all reuse standard dialects (constraint 6), and owned types exist only to express Ascend semantics that standard dialects cannot express; the cross-pipe ordering edge is exactly such a thing.
>
> **The pipe vocabulary is `afir::Pipe`, one value per asynchronous engine**: `transfer_in` / `transfer_out` / `transfer_local` (three transfer engines), `vector` / `cube` / `scalar` (three compute engines), and `fixpipe` (post-processing and write-out of multiply-accumulate results). It is AFIR's own abstract vocabulary; which physical pipe it maps to is a lowering matter (ADR-20). The verifier rejects `from == to` — within the same pipe, program order is execution order, and a same-pipe token is an empty edge that blocks nothing, while the author believed they had blocked some dependency.
>
> `afir.event_record` / `afir.event_wait` / `afir.pipe_barrier` are all registered with AscendC implementations. `HardEvent` itself is an enum of pipe pairs (`mte2_v` / `mte1_m` / `m_fix` / …), which is exactly where ADR-19's token-carrying pipe pair pays off: the mapping is a table lookup, and the lowering phase needs no re-inference of direction. Of the 42 ordered pairs of the seven engines, `HardEvent` covers 33, and the remaining 9 have no corresponding hardware event — when lookup fails, capability query reports `UnsupportedTarget`, and implementation selection rejects at **compile time** (criterion C4), rather than generating an enum value that cannot be looked up.
>
> The verifier pins "a token can be waited on only once": a token represents a concrete event slot, and by the second wait that event has already been consumed and will not block in hardware. **Cross-iteration edges are carried by `scf.for`'s iter_args**, not by event ID reuse:
>
> ```mlir
> %t0 = afir.event_record : !afir.token<from = transfer_out, to = transfer_in>
> scf.for %i = ... iter_args(%w = %t0) -> (!afir.token<...>) {
>   afir.event_wait %w        // waits for the event recorded by the previous iteration
>   ... write ...                //   ← the double-buffered WAR is blocked by this edge
>   ... read ...
>   %next = afir.event_record
>   scf.yield %next
> }
> ```
>
> In SSA, wait consumes the block argument rather than the record's result, and there is **no** same-iteration use-def edge between them — the edge spans exactly one iteration. AscendC achieves the same effect with event ID reuse, at the cost that the pairing is invisible in the IR and the verifier cannot check it.
>
> **The race checker recognizes this edge.** happens-before has three sources: SSA value dependencies, same-pipe program order, and explicit synchronization. record hangs on the `from` pipe's chain and wait on the `to` pipe's chain, walking the same graph as the first two categories. The checker's internal legacy `ExecutionStream` C++ enum has been merged into the dialect's `afir::Pipe` — the checker and the synchronization primitives must talk about the same thing; keeping two copies is D2.
>
> **Event slots are fetched one by one via `FetchEventID`, with no allocation.** DAG coloring, the profile slot cap, and over-cap diagnostics are optimizations: the path works, and without it there is only a possibility of exceeding slots.
>
> **Loop generation lets through the "size preamble" and the sync family.** `AFIRLoopGenerate` originally required every AFIR Op in the function body to carry `afir.sched`. Synchronization primitives have no scheduling — they talk about "between which two pipes this edge lies" and stay at the current loop level (relative order is their entire semantics); `afir.tiling_param` / `afir.symbolic_eval` are the roots of runtime sizes and stay at the top of the entry block (everyone needs them). Both categories are written as explicit type lists rather than "letting through anything without sched": the latter would let a compute Op that genuinely forgot its annotation silently land outside the loop — a wrong computation, not an error.
>
> **The automatic synchronization producer covers only V→V.** `AFIRPipelineSync`'s queue path still produces `ascendc` enque / deque — `TQue`'s enqueue/dequeue carry implicit synchronization, and layering explicit tokens on top would be double synchronization; that segment must be changed together with exiting `TQue` (ADR-11/12). This does not affect the **hand-written** path: as soon as any AFIR sync Op appears in the function, `AFIRPipelineSync` skips entirely, and the user's own synchronization graph enters lowering as-is.

### 3.6.1 The Cube Inner Pipeline Needs No New Ops

The inner pipeline (L1→L0 double buffering + K-loop accumulation + L0C write-back) can be fully expressed by combining the already-planned components:

```mlir
%a_l0 = memref.alloc() : memref<2x64x64xf16, #afir.layout<fractal>, #afir.space<l0a>>
%acc  = memref.alloc() : memref<64x64xf32,   #afir.space<l0c>>

scf.for %k = %c0 to %K step %c64 {                      // ADR-6
  %s   = arith.remsi %k, %c2                            // double buffering = the stage dimension, ADR-12
  %a_s = memref.subview %a_l0[%s, 0, 0] ...
  %t   = afir.copy %a_l1[...] to %a_s -> !afir.token     // L1→L0, nz→fractal, a copy with layout transform
  afir.await %t
  afir.matmul %a_s, %b_s outs(%acc) {acc_phase = partial}
}
afir.copy %acc to %out {epilogue = ...}                  // L0C write-back
```

| Element | Expression | Basis |
|---|---|---|
| Tile-level matmul | `afir.matmul`, operands in L0A/L0B | ADR-1 (space into the type) |
| L1→L0 with layout transform | `afir.copy` (different layouts at the two ends) | 3.1 + the data movement family |
| L0A/L0B double buffering | The memref stage dimension + `subview` | ADR-12 |
| ADR-13 | Cube has only one Op, `afir.matmul`, with the level decided by operand space | Splitting `mma` / `matmul` into two Ops (HIVM's approach); or adding `gemm` / `gemv` | space is already in the type, so the level need not be carried by the Op name (HIVM had to split because it did not put space into the type); `gemm`'s α/β/bias/activation belong to epilogue fusion, and `gemv`'s N=1 belongs to implementation selection — PTO having an independent `TGEMV_IMPL` is exactly where the selection mechanism applies, not a reason to build Ops | Level semantics appearing that cannot be distinguished by operand space and cannot be expressed by the verifier |
| ADR-14 | Accumulation uses destination-passing + the `acc_phase` attribute | AscendC-style `isBias` / `cmatrixInitVal` flags | PTO's `TMATMUL_ACC_IMPL(cOut, cIn, a, b)` shape naturally fits SSA and ADR-2; the flag style would make the K loop's first round and later rounds two call forms | Both backends only provide flag-style interfaces |
| ADR-15 | The L0C write-back is `afir.copy` + epilogue attributes, without building `afir.fixpipe` | An independent `afir.fixpipe` Op | PTO models it as `TMOV`; the two backends' common abstraction is "L0C write-out + optional epilogue". An independent Op would clone AscendC's `FixpipeParams` shape | The epilogue parameter surface growing beyond what copy attributes can carry |
| ADR-16 | `#afir.layout` uses orthogonal decomposition (outer layout × block layout × base block byte count parameters) | The flat enumeration `nd\|nz\|dn\|fractal` | The flat enumeration explodes with combinations, and base block sizes changing across generations would require new enum items; orthogonal decomposition is composable and parameterizable | Layouts appearing that the three-dimensional decomposition cannot express |
| ADR-17 | Boundary semantics with `memref.subview` + symbolic extents | The reference system's valid-region type fields (`(RowValid, ColValid)`, possibly DYNAMIC) | Symbolic extents are always compile-time visible (foldable, range-analyzable), naturally N-dimensional per axis, and reuse standard dialects; type fields are opaque to the compiler when DYNAMIC and bind a 2D assumption. AFIR's existing `actual_size` mechanism is already this form; migration is a promotion, not an addition | Boundary semantics appearing that symbolic extents cannot express |
| ADR-18 | `space` (physical location) and `role` (semantic role) coexist orthogonally | Replacing physical names (l0a/l0b/l0c) with role names (left/right/acc) | The buffer planner allocates by physical capacity, so physical names cannot be dropped; `role` decides pipeline ownership and Op legality and is stable across generations. The two have different duties and do not replace each other | Physical capacity allocation being fully delegated to the backend |
| ADR-19 | `!afir.token` carries the producer/consumer pipe pair | An untyped generic token | Hardware and both backends organize synchronization by pipe pairs (AscendC's `SetFlag`/`WaitFlag` is exactly that); without pipes, lowering would have to re-infer, and the verifier could not find pairing errors | The target hardware's synchronization no longer being organized by pipe pairs |
| ADR-20 | The isomorphism with AscendC / PTO-ISA in layout, location, and synchronization concepts is **the result of multi-backend mapping**, not borrowing | — | These concepts are decided by hardware construction, and the two backends are themselves isomorphic; the type system being close to the backend is the precondition of feasible lowering. AFIR's differentiation lies in scheduling, capability negotiation, and artifact delivery, unrelated to the type system (see 2.1) | — |
| The K loop | `scf.for` | ADR-6 |
| L0C accumulation | destination-passing + `acc_phase` | ADR-2, ADR-14 |
| L0C write-back + epilogue | `afir.copy` + epilogue attributes | ADR-15 |

Conclusion: **the inner pipeline adds no Op surface, but turns 3.1 / 3.2 / synchronization from "should do" into Cube's hard preconditions**.

**The Cube data flow is a verifiable rule**　The hardware-defined legal path is:

```
GM → L1 → L0A/L0B → Cube → L0C → (L1 | UB | GM)
```

This is not a style convention but hardware construction, and the two backends are isomorphic. `AFIRVerifyKernelPass` should check it as a graph rule: a Cube computation's operands must be in L0A/L0B, its result in L0C, and L0C's destinations are constrained by 3.6.2's per-arch capabilities. Violations report compile-time errors, rather than waiting for lowering failure.

### 3.6.2 Backend Facts: Fixpipe and Mmad

The following are the measured results of CANN's `asc/include/basic_api` and `pto-isa/include/pto`, the basis of 3.6.1's modeling choices.

**Fixpipe's target locations are hardware-dependent**

| arch | What L0C can write to |
|---|---|
| The V220 family (2201 / 3003 / 3113 / 3510 / 5102) | **L1, GM** |
| 3510 and 5102 additionally: `FixpipeConfig.isToUB` | **UB** |
| M300(3002) / M310(3102) | L1 / UB, GM |

That is, **V3510 can keep the epilogue on-chip, while V2201 cannot** — it must be queried through TargetProfile. This directly decides that MM+epilogue fusion has different benefits on 910B and 950, hence `NpuArch` models V2201/V3510 differently.

**Fixpipe's epilogue capabilities vary by hardware** (`FixpipeParamsV220` vs `FixpipeParamsArch3510`)

| Capability | V220 | Arch3510 extras |
|---|---|---|
| relu | `reluEn` (bool) | `preReluMode`, `preClipReluMode`, `reluScalar`, `vectorRelu` |
| Quantization | `quantPre`(`QuantMode_t`), `deqScalar`; the deq tensor goes through the `cbufWorkspace` overload | Same as left |
| layout | `CO2Layout` = NZ / ROW_MAJOR / COLUMN_MAJOR; nz2nd parameters | `TransformParams<format>` (NZ→no parameters, ROW_MAJOR→`Nz2NdParams`, COLUMN_MAJOR→`Nz2DnParams`) |
| Others | `unitFlag`, `isChannelSplit` | `dualDstCtl`, `subBlockId`, `fixShiftVal` |

**PTO-ISA models the same thing as MOV**: `TMOV_IMPL(dst, src)`, with overloads carrying `preQuantScalar` or `FpTileData`. The two backends differ greatly in shape, but the common abstraction is "L0C write-out + optional epilogue" — the direct basis for modeling it as `afir.copy` + epilogue attributes rather than an independent `afir.fixpipe` Op (ADR-15).

**Accumulation: follow PTO's shape, not AscendC's**

- AscendC `MmadParams`: `isBias` (the comment is literally "whether to accumulate the initial matrix"), `cmatrixSource`, `cmatrixInitVal` — **flag style**
- PTO `TMATMUL_ACC_IMPL(cOut, cIn, a, b)` — **explicit in/out operands**

AFIR takes PTO's form (destination-passing, naturally fitting SSA and ADR-2), converting to flags when lowering to AscendC (ADR-14).

**`unitFlag` / `AccPhase`: matmul and fixpipe are coupled**

Both backends have this concept — AscendC's `unitFlag` (appearing in both `MmadParams` and `FixpipeParams*`) and PTO's `AccPhase` (`Unspecified` / `Partial` / `Final`, with comments saying it is for "unit-flag aware TMATMUL paths"). The semantics: **the K loop's last mmad can automatically trigger write-back**.

This is a cross-Op hardware optimization. AFIR carries it as the `acc_phase` attribute on `afir.matmul`, translated by the conversion pattern into `unitFlag` / `AccPhase`; without expressing it, the optimization is lost.

**One lowering risk**: AscendC's `SetFixPipeConfig` / `SetFixpipeNz2ndFlag` / `SetFixpipePreQuantFlag` / `SetFixPipeClipRelu` / `SetFixPipeAddr` are **stateful side-channel configurations** — `Fixpipe`'s behavior depends on global state set earlier, not only on its own parameters. AFIR puts these into `afir.copy`'s epilogue attributes, with `AFIRToAscendC` responsible for emitting the `Set*` at the right places and keeping them undisturbed by other Ops. This is an implementation constraint requiring explicit state management and tests in conversion.


**The token carries a pipe pair**　`!afir.token<from_pipe, to_pipe>`. The reason is that hardware and both backends organize synchronization by pipe pairs — AscendC's `SetFlag` / `WaitFlag` is already a pipe pair, and so is the reference system (Appendix B). Without pipe information, the token would require re-inference at lowering, and pipe pairing errors could not be found at the verifier stage.

**Synchronization algorithm essentials**　Construct the dependency DAG from `MemoryEffectsOpInterface`, explicit tokens, and alias analysis. Event allocation is DAG coloring; exceeding the profile's event slots returns diagnostics. Using "insert a global barrier by default" to mask dependency errors is forbidden — when safety cannot be proven, fail and name the producer, consumer, and resource.

**Op organization**　Files split by `Kernel/Control`, `Type/Layout`, `Memory`, `Compute`, `Sync`, and `Resource`; each family provides TableGen verifiers, Interfaces, and at least one set of positive and negative LIT tests.

## 3.7 The Adapter Layer and Legacy Compatibility

**Scheme**

- The adapter carries: `ir_attr_def` (**not deleted**, moved out of `AFIR_CommonAttrs` into a func-level named attribute under the adapter namespace, such as `#af_migration.pending<>`), `original_graph_name` (write site `AfirBuilder.cpp:909`), and `origin_vars` (`:1096`). Both have only write sites and no read sites.
- **`is_inductor` does not enter the adapter; the goal is to delete it entirely** (write site `AfirBuilder.cpp:1088`, no read site). The reason goes beyond red line Graph-2: AFIR should not perceive the upper integration framework; the same logic holds for all frontends.

  The status quo is that `is_inductor_scene` has over ten behavior branches in ATT, and **the vast majority look like `enable_autofuse_pgo || is_inductor_scene`** (`att/generator/tiling_code_gen_impl.cpp`, `axes_reorder_solver_gen.cpp`, etc.). This recurring disjunction shows it is acting as a code name for some **common underlying condition**, not a real framework identity.

  **Path**: ① this phase moves the attribute out of the IR; ② identify the real condition behind `enable_autofuse_pgo || is_inductor_scene` and name it as a capability or option; ③ replace all branches with that capability and delete the parameter. ②③ need ATT-side cooperation and are outside this phase's scope, recorded as to-be-confirmed items.
- **`frontend_shape_vars` does not belong to the adapter**: it is genuinely read at `TilingProgramSpec.cpp:105` as the host tiling function's shape parameter list, belonging to the kernel's host-side ABI → `afir` (public).
- Every adapter payload must record its **deletion condition**. `ir_attr_def`'s deletion condition: the Schedule module migration completes and all its fields become strongly typed Attrs.
- When the Schedule migration lands, the fields are known, so **strongly typed Attrs should be built directly, rather than reusing dictionaries**.
- The adapter provides **bidirectional** conversion, ensuring old and new forms can convert into each other and any migration step can roll back independently.

**Benefit**　AFIR Core has no untyped escape hatch; legacy compatibility is centralized and exit-able.

## 3.8 Key Interfaces

The external interface surface of this refactoring is **the IR itself**. C++ interface changes concentrate in the Capability layer:

```cpp
// Cost query, same origin as the existing capability query (3.5). **Not landed this phase**; defined with the ATT module migration;
// the return form must be a symbolic expression rather than a scalar; for the reason see 3.5.
FailureOr<Expr> getCost(const ImplementationKey &impl,
                        Operation *op,
                        const ShapeContext &shape,
                        const TargetProfile &profile);

// Layout mapping query (3.1)
FailureOr<LayoutMapping> getLayoutMapping(Value value);

// Resource use and lifecycle queries (3.2)
FailureOr<KernelResourceUse> getResourceUse(Operation *op);
FailureOr<AsyncDependency>   getAsyncDependency(Operation *op);
LogicalResult verifyKernelResources(Operation *kernel, const TargetProfile &profile);
```

The preceding are **planned interfaces**, with signatures adjusted per the existing Capability naming conventions at implementation.

**Legality checking runs in four stages, in order**:

```
Stage 1  TYPE            element type compatibility
Stage 2  SHAPE           shape and rank relationships
Stage 3  LAYOUT          layout, alignment, and blocking constraints
Stage 4  TARGET PROFILE  target capabilities and resource caps
```

The value of staging is twofold: **diagnostic quality** (a type error no longer needs to report a layout error), and **the first three stages are hardware-independent with only the fourth querying the profile** — this is the executable form of "AFIR Core does not bind to backends" (constraint 3). The existing 7 constraint categories are grouped into the four stages this way, without adding constraint types.

**Error handling contract**: everything returns `FailureOr` / `LogicalResult`; failures must include the Op, operand index, field, and constraint source; **returning unsupported and then continuing to generate partial resources is forbidden**. When constraints are unsatisfied, return the three-state `SupportState` + the enum `CapabilityReason`. If resources were created but later planning fails, the pass commits only the complete plan and writes no half-finished markers. When encountering legacy forms the adapter cannot convert during migration, report the missing fields and the source module; **the backend must not guess**.

**Provider constraints**: must not modify AFIR semantics, and must not allocate runtime resources during queries.

## 3.9 Submodules Involved

| Directory | Change |
|---|---|
| `mlir/dialect/AFIR/IR` | Type / layout / space definitions; attribute convergence; `AFIR_CommonAttrs` slimming; removing the dialect string comparison of `AFIR_LegacyAscendCShapedType`; completing ODS docs |
| `mlir/dialect/AFIR/Transforms` | Adds shape/layout, buffer plan, async dependency, resource verify, and completeness check passes |
| `mlir/dialect/AFPlan` (new) | An attributes-only dialect: candidate / space / cost |
| `mlir/transform` (new) | The `transform.afir.*` extension, taking over `optimize/autoschedule` |
| `mlir/conversion/AFIRToAscendC` | The 12 consumer files change to reading Types and SSA; `getAscendCGlobalMemorySpaceAttr()` becomes the single point of space mapping |
| `mlir/target/Ascend` | TargetProfile extends with ATT hardware parameters; Capability adds the cost query |
| `mlir/bridge` | Converges into the adapter: DTO→AFIR, legacy attribute passthrough, and deletion condition annotations |
| `autofuse/optimize/autoschedule` | Migrates to transform ops (in phases, keeping the legacy path until the switch completes) |
| `autofuse/att` | arch parameters go through TargetProfile; the cost provider interface connects (formula splitting and symbolic unification are later) |
| `mlir/test` | round-trip, negative, conversion, completeness, and device E2E |
| `mlir/docs` | This document; Op reference (generated); coverage matrix (generated) |

---

# 4 Design Decision Records (ADR)

| # | Decision | Alternatives | Reason | Reversal condition |
|---|---|---|---|---|
| ADR-1 | Buffers use standard `memref` + `#afir.space` / `#afir.layout` | A custom `!afir.buffer` | Reuses MLIR's bufferization / subview / alias / verifier infrastructure | memref cannot express some required semantics and has no extension point |
| ADR-2 | Keep a single dialect with two forms (tensor form ↔ buffer form) | Splitting into two dialects | Avoids maintaining two copies before and after allocation. **The discriminator of the form is the `destination`'s type, not its existence** — the original wording "the `destination` operand is sufficient to distinguish" is corrected per ADR-22, see 4.1 | Irreconcileable divergence in the two forms' verifier / lowering protocols |
| ADR-3 | Schedule migrates to `transform.afir.*` | Bridge construction + `afplan` attributes | The `Scheduler` is already transform-style, multi-candidate, and needs replayability | The Schedule degrades into one-shot generation after migration |
| ADR-4 | ATT builds no dialect; cost merges into Capability with the solver kept as an emitter | Building an `att` dialect | ATT is a cost provider + host emitter, not a transform | ATT gains transform semantics needing IR expression |
| ADR-5 | `afplan` as an independent attributes-only namespace | Keeping it inside `afir` marked `internal` | On external exposure, users should not see internal fields like `score_func` | Abandoning the external exposure goal |
| ADR-6 | Control flow reuses `scf` | Custom AFIR control flow | Reuses canonicalization / iter_args / region infrastructure | Ascend control flow semantics cannot be expressed with `scf` + AFIR attributes |
| ADR-7 | `ir_attr_def` moves to the adapter rather than being deleted | Deleting directly | The Schedule migration needs to pass through not-yet-modeled fields | Removed per the deletion condition after the Schedule migration completes |
| ADR-8 | Naming uses `afplan` | `afsched` / `aftune` / `afvariant` | The whole repo already uses "plan" for this concept (`PlanSelector` / `plan_id` / `kPlanModuleKind`); `afsched` would mislead into carrying scheduling facts | If the team prefers emphasizing tuning semantics, switching to `aftune` does not affect the architecture |
| ADR-9 | ~~cost interface first, implementation covering only AscendC~~　**Reversed**: the cost interface is defined together with the ATT migration; implementation selection goes through **rule judgment** (parameters + TargetProfile capabilities), not cost comparison | Interface first (the original decision) | A scalar `Cost` cannot carry ATT's symbolic expressions, so the premise of "only swapping the function body" does not hold; this scheme natively targets dynamic shapes with no concrete shape to substitute at compile time, and interface-first would only produce a dead interface always returning `Undetermined`. See 3.5 | — |
| ADR-10 | Allocation reuses `memref.alloc` / `memref.dealloc` | Defining `afir.alloc` / `afir.dealloc` | Space and layout are already in the type, so a custom Op adds no expressive power; memory effects / `Liveness` / buffer-deallocation come for free. `alloc`+`dealloc` is chosen over `alloca` because criterion C1 requires traceable release points | On-chip resources appearing that memref allocation semantics cannot express |
| ADR-11 | Reuse expressed as "the same base + individual `memref.view`s" | An `afir.reuse` relation Op; or keeping `reuse_id` | Structured facts cannot be faked, and alias analysis is visible for free; a relation-assertion Op and `reuse_id` are the same disease in a different shell | — |
| ADR-12 | No queue / ring buffer abstraction; multi-buffering uses the memref stage dimension + token/event | `afir.queue_alloc` / `queue_acquire` / `queue_release` | AscendC `TQue` is no longer used: after decoupling storage from synchronization, a queue is only a synchronization pattern rather than a resource, and decoupling also eliminates the TQueue/TBuffer space non-reuse waste | The backend mandating queue semantics that cannot be replaced by `TBuf` + explicit flags |
| ADR-21 | This phase defines a custom `AFIRDestinationStyleInterface`, not implementing the standard `DestinationStyleOpInterface` / `BufferizableOpInterface` | Directly adopting the standard interfaces; or registering external models | In the current form they cannot be adopted: the logical tensor form has no `destination` yet has a tensor result, failing the upstream verifier; in mid-lowering the `destination` holds AscendC types, while the upstream only accepts tensor / memref. `BufferizableOpInterface` has no consumers — input enters MLIR already in buffer form. See 4.1 for details | ADR-22's form transformation lands (both hard failures disappearing simultaneously); or the Schedule migration produces tensor-form inputs (giving `BufferizableOpInterface` consumers) |
| ADR-22 | After the Schedule migration, the tensor form aligns with linalg: `destination` changes from `Optional` to mandatory, with the tensor form carrying a tensor `destination`; the buffer form keeps the memref result | A separate op-name group for the tensor form only, letting it adopt standard DPS | Maintains ADR-2's single-dialect dual form: the op name count directly decides the sizes of the bridge registry, capability, and AscendC implementation tables; splitting the group doubles the three tables and adds a new mismatch surface between the groups. The transformation is cheapest while the logical tensor form has no producers, and the point where it becomes expensive is exactly when it is most needed to be done. See 4.1 for details | The two forms' lowering protocols diverging as described in ADR-2's reversal condition |

---

## 4.1 The Reuse Boundary of the Standard destination-style / bufferization Interfaces

This section is the basis of ADR-21 and ADR-22, and corrects the form criterion in ADR-2's reason column.

### 4.1.1 The Two Hard Failures

The upstream `DestinationStyleOpInterface` comes with `verifyDestinationStyleOpInterface`, and the PassManager by default validates fully after every
pass, so "adopting the interface" equals "every round of validation must pass". In the current form there are two unsurpassable points:

1. **The logical tensor form has no `destination`**. AFIR's `destination` is `Optional`
   (`AFIROpBase.td:293`); the logical form has zero destinations but one tensor result
   (`Ops/Elementwise.cpp:188`'s `verifyLogicalForm`). The upstream requires the tensor result count to equal the tensor init
   count, and thus reports "expected the number of tensor results (1) to be equal to the number of output tensors (0)".
   **This is not the same thing as linalg's dual form**: both of linalg's forms carry `outs`, varying in the type of `outs` and whether there is a result;
   AFIR varies the very presence of `destination`. ADR-22 changes exactly this item.
2. **Mid-lowering, the `destination` holds AscendC types**. Operand types are relaxed to `AFIR_TargetShapedType`
   (`AFIROpBase.td:31`, accepted in `:36`'s `AFIR_BufferizableShapedType`): after `AFIRMemoryAllocatePass`
   and before `ConvertAFIRToAscendCPass`, the op name is still `afir.*` while the `destination` is already `!ascendc.local_tensor<...>`
   (`test/lit/conversion/afir-to-ascendc-binary-l2-buffer-desc.mlir:35`; the criterion is in
   `Transforms/LoweringStage.cpp:28`). The upstream hard-errors on init operands that are not tensor / memref.
   The ownership of this item is in the 2026-09-14 layering document 2.4, blocked by ADR-11/12.

There is also one **non-blocking item**: AFIR operands split into three segments `inputs | destinations | tmpBuffers`, while the upstream has only a two-segment split;
`tmpBuffers` would be counted into the input segment while `afir.operand_descs` aligns by input count (`AFIRDialect.cpp:539`). But this does not
constitute failure — two of the three segments still need `getNumTmpBuffers` to answer separately, and adopting the standard interface would not save that method. Recorded here so it is not
repeatedly cited as a blocking reason.

### 4.1.2 `BufferizableOpInterface` Has No Consumers

The Schedule completes buffer decisions outside MLIR, and the Bridge directly produces memref buffer form
(`ScheduleToAfir.cpp:794`'s `info.buffer_form = true` holds unconditionally); none of `addPlanCandidateLoweringPipeline`'s nine steps is a bufferize pass. Therefore implementing that interface in this phase equals implementing an external model that is never called.
Only after the Schedule migration produces tensor-form inputs does the interface gain consumers, at which point re-evaluate per ADR-21's reversal condition.

### 4.1.3 Why the Buffer Form Keeps the memref Result (an Intentional Deviation)

The upstream DPS documentation suggests "a destination-style op without tensor init should not have OpResults", though its verifier does not check this.
AFIR **intentionally** keeps the result, because it carries happens-before:

> The destination-style write expresses "this storage has been written" as a new result; the Ops reachable by following it downstream are exactly the consumers covered by this write
> (`Analysis/RaceCheck.cpp:157`)

The `load -> add -> store` chain walks exactly along the result (`test/lit/conversion/afir-aggregate-launch.mlir:52`, `:58`:
`afir.store` consumes `%computed` rather than `%compute_tile`). Removing the result, such ordering edges could only fall back to memory effects,
and `RaceCheck`'s two edge categories would collapse into one. Two other consumers are the alias chain at `Analysis/BufferAlias.cpp:227` and
the descriptor lookup at `AFIRDialect.cpp:227`.

**The result carries load and must not be deleted as redundant.** The risk of dual SSA names (result and destination referring to the same storage) has been closed as a
hard failure: `Transforms/ExecConditionPass.cpp:86`'s `detachResults`, when dissolving the result, reports
`InvalidBinding` (`:97`) if it cannot tie and there are users, rather than silently falling back.

The load-bearing relationship still holds after ADR-22 lands — `RaceCheck` and `AFIRPipelineSync` cannot move up to the tensor layer along with the transformation,
for the reason in 4.1.5.

**The leftover reuse gap**: the upstream `BufferViewFlowAnalysis` walks the alias chain through `ViewLikeOpInterface::getViewSource()`,
but the result→destination edge is not a `ViewLikeOpInterface`, invisible to the upstream — which is exactly why `BufferAlias.cpp:212`'s
`resolveBufferSlice` must hand-walk the chain (the other two edge kinds on the chain, `memref::CastOp` / `memref::SubViewOp`, the upstream walks by itself).
Per ADR-1 "reuse alias infrastructure" and ADR-11 "structured facts cannot be faked, alias analysis is visible for free", this edge should implement
`ViewLikeOpInterface` (a single method, `getViewSource()` returning the tied destination; each op has at most one destination,
so a single value suffices). This item is an unfulfilled item of ADR-1 / ADR-11, scheduled separately, not changed together with ADR-22.

### 4.1.4 Transitional Constraint: The Logical Tensor Form Must Not Grow

ADR-22's transformation cost is decided by the amount of code depending on the logical tensor form, not by the op shapes. The current baseline (measured 2026-10-13):

| Dependency surface | Count | Location |
|---|---|---|
| UT instances | 7 | `AFIRElementwiseContractTest.cpp` ×4, `AFIRToAscendCPipelineTest.cpp`, `AFIRRoleInterfaceTest.cpp`, `KernelBodySignatureTest.cpp` |
| lit instances | 29 | 15 files, concentrated in the verifier / parser cases of `test/lit/smoke/` and `test/lit/demo/` |
| Bridge branches | 4 | `AfirBuilder.cpp`'s `!buffer_form` branches |

Comparison surface: 304 buffer-form instances with `outs(` in lit. **The production path has no logical-form producers**
(`ScheduleToAfir.cpp:794`'s `info.buffer_form = true` holds unconditionally); the three items above are that form's entire user base.
The 29 lit transformations are mechanical (adding an `outs(%init)` with the corresponding initial value), but the count must be honestly counted.

**Constraint**: before ADR-22 lands, no pass, lit case, or producer may be added for the logical tensor form. That form's users stay at the scale of the table above,
keeping ADR-22's transformation cost at the current scale. This constraint is enforced by code review, with no automated gate.

> Counting rule: op instances are counted by lines starting with `= afir.<op> `, excluding comment lines; the logical form means those without `outs(` whose operands are
> `tensor<...>`. Do not cite the table's numbers before re-computing under a changed rule — the first version here once counted 781 because the regex's `exp` matched
> `#afir.expr`, and wrongly claimed lit had no logical forms.

### 4.1.5 Why the Race Check and Sync Insertion Cannot Move Up to the Tensor Layer

After ADR-22 aligns the tensor form with linalg, a natural question is: since transforms can all move to the tensor layer, can
`RaceCheck` and `AFIRPipelineSync` also move up? **No** — but the reason is not "pipe ownership needs buffer-layer information"; that reason does not hold,
recorded here so it is not raised repeatedly.

**Pipe ownership is not the obstacle.** `getPipe` (`Analysis/RaceCheck.cpp:55`) takes as input only ODS traits
(`AFIRTransferIn` / `AFIRTransferOut`) and the sync primitives' token types (`from` / `to`), falling back to
`Pipe::Vector`. All of these are op-kind-level static facts, reading neither memref nor `#afir.space`, equally available at the tensor layer.

**The real reason is that racing is created by allocation.** Under value semantics, "two accesses pointing to the same storage" is inexpressible: two different tensor
SSA values are two different values, and DPS's `outs(%init)` is only a hint of "hoping for in-place"; whether it is the same storage is decided by bufferization.
`isBufferValue` (`RaceCheck.cpp:49`) accepting only `MemRefType` is the implementation manifestation of this, not its cause.

Looking at `HazardKind` (`Analysis/RaceCheck.h:41`) category by category:

| Category | Tensor-layer counterpart | Description |
|---|---|---|
| RAW | Yes | It is the use-def chain itself; this category could theoretically move up |
| WAR / WAW | **No** | Mainly from buffer reuse (ADR-11's "same base + individual views") and multi-buffer rotation |

The decisive spot is `RaceFinding::iterationDistance`'s rule (`RaceCheck.h:50`): "single buffering is 1, S-way rotation is
S" — such collisions **exist only because the same physical buffer is reused across iterations**. The tensor layer produces a new value per iteration, with nothing to collide
with; that hazard is not missed but not yet created.

Therefore moving up to the tensor layer would yield a checker that finds only one of the three categories, while the two missed categories are exactly the two that exist only after allocation. Given that UB capacity
makes reuse the norm rather than a corner case, this is not an acceptable approximation: a race checker's false negatives have no observation point.

**The upstream counterpart sits on the same boundary.** In the linalg world, RaceCheck's equivalent is One-Shot Bufferize's conflict analysis
(MLIR `docs/Bufferization.md:183`: "RaW conflicts are detected with an analysis of SSA use-def chains"),
which happens at the tensor→buffer moment, not before. The difference is in **disposition**: the upstream inserts copies at that moment to avoid conflicts
(same document `:400`, "... will insert a buffer copy for the conflicting write"),
while AFIR can only error at the buffer layer — because by the time AFIR receives the IR, the Schedule has already finished deciding allocation and no longer holds the hand that could change it.

**Corollary (a connected conclusion of ADR-22)**: the buffer form keeping the memref result is not a transitional compromise. Even if the Schedule moves into MLIR
and all transforms complete at the tensor layer, `RaceCheck` and `AFIRPipelineSync` remain at the buffer layer, still needing the
happens-before carrier described in 4.1.3.

**Corollary (the real direction worth moving up)**: what is worth moving up is not "moving to the tensor layer" but "merging conflict analysis into allocation decisions" —
turning it from after-the-fact checking into still-avoidable (adding a buffer level, or inserting a copy). That window is the moment the Schedule moves into MLIR, i.e.
the tensor→buffer boundary itself, not before it. This item is designed together with the Schedule moving into MLIR (its expression mechanism is ADR-3),
outside ADR-21 / ADR-22.

---

# 5 Implementation and Verification

## 5.1 Migration Order

Ordered by risk↑ / benefit↓. Each step is independently committable and rollback-able.

| Step | Content | Status |
|---|---|---|
| 0 | `add_mlir_doc` doc target + ODS documentation PR gate | Landed |
| 1 | `ir_attr_def` moved out of `AFIR_CommonAttrs` | Landed |
| 2 | Deleting flat duplicated attributes (buffer group + `axis_desc`) | Landed |
| 3 | space into memref memory space | Landed (`BufferDescAttr.space` kept until step 9) |
| 3b | Axis flat attribute unification | Landed |
| 4 | ~~ATT arch parameters through TargetProfile~~ | **Deferred** to the ATT migration (3.5) |
| 5 | ~~Capability adding `getCost`~~ | **Deferred** to the ATT migration; ADR-9 reversed (3.5) |
| 6 | `#afir.layout` into memref layout | Landed (representation; source undetermined) |
| 7 | `afplan` split + plan metadata convergence | Landed |
| 8 | Buffer identity / lifecycle SSA-ization | **Partial**: converged to "one copy at the definition point" + sizes SSA-ized; ADR-11/12 forms not landed |
| 8b | Race checker infrastructure | Landed (deliberately not wired as a gate) |
| 9 | Schedule migrating to `transform.afir` | **Not done this phase**, tied to the unlanded part of step 8 |
| 10 | P0 semantic completion (kernel container / sync / Cube) | **Partial**: the kernel container and sync family have landed, with Cube awaiting Op completion |

There are two hard scheduling constraints: step 3b must be after step 3 and before step 6 (otherwise, after `#afir.layout` lands, the replacement paths would need re-changing per the new layout); and step 8 must be done together with introducing `memref.alloc` / `memref.view`, not separately.

### Landed Form and Differences from the Original

Where each step's landing differs from 5.1's original wording is recorded here. Only **forms** are recorded, not the process.

**Step 3 (space into memref) — `BufferDescAttr.space` is kept.** Tensor-form Ops also carry buffer descriptors, and the `tensor` type has no memory space extension point; deleting the field would make that form lose space information outright. This itself is the legacy encoding: space is a scheduling result and per 2.4 should appear only on the buffer form after scheduling; the production path (`ScheduleToAfir`) unconditionally takes the buffer form, leaving the tensor form only demos and hand-written fixtures. **The precondition of deletion is making the tensor form no longer carry scheduling results, which belongs to step 9.** During coexistence, `verifyCanonicalBufferDescriptors` enforces "the type's space matches the descriptor's space", so the two copies do not diverge.

**Step 3b (axis flat attributes) — what is merged is duplication between references; `AxisAttr` is untouched.** `AxisAttr` is the axis's *definition* (id / type / size expression), while those 5 flat attributes are *references* to axes, with no overlap. After landing they split into three routes by nature:

| Original attribute | Nature | Destination |
|---|---|---|
| `sched_axis` + `loop_axis` | One scheduling fact split into two attributes, with nowhere to express their mutual constraints | Merged into `#afir.sched<axis = [...], loop_axis = N>` |
| `axis_id` + `axis_role` | A back-reference that does not exist in the IR structure, with roles as free strings | Merged into `#afir.axis_binding<axis = N, role = ...>`, with role entering the `AxisValueRole` enum |
| `vectorized_axis` | A shadow copy: its value is the local-side `TensorDescAttr.vectorized_axis` | Deleted, with the only read site reading that descriptor |

Replacement path: `scf.for` carries `#afir.axis_binding<axis = N, role = loop>`, and the scalars materialized by loop generation carry `role = axis_index | axis_size | loop_size | tail_size | actual_size`, with `TransferPlan::findAxisValue` looking back by (axis, role). After the roles are enumerated, a typo changes from "value not found → silent fallback to identity transfer" to a parse-time failure.

**Step 6 (`#afir.layout`) — the interface contract forced three forms differing from 3.1.**

| 3.1 original | Landed form | Reason |
|---|---|---|
| Base block **byte count** parameters | Base block **per-dimension lengths** (element counts) `tile = [T0, T1]` | `getAffineMap()` takes neither shape nor element type, so the conversion cannot be computed; byte count can be back-computed as `product(tile) × element width`, and storing it separately would be a second encoding (D2) |
| Three scalars suffice | `rank` stored additionally | `getAffineMap()` takes no rank and must not return NULL, while memref validates `map.getNumDims() == rank` at construction |
| "Logical index → physical offset" | A **multi-result** affine map: logical subscripts → physical subscript space | A linear offset needs the length of a whole matrix edge, which the interface cannot get from shape. Changed to `(m, n) -> (n floordiv N0, m floordiv M0, m mod M0, n mod N0)`, depending only on base block sizes |

> **The cost of point 3**: the blocked form thereby leaves MLIR's strided toolchain. `getStridesAndOffset` necessarily returns failure on it, and all facilities premised on "layout is strided or a single-result map" fail or degrade — the result type inference of `memref.subview` / `expand_shape`, the memref→LLVM lowering, and stride-dependent alias analysis. This is not an implementation deficiency, as blocked layouts are not strided to begin with; but it is a real boundary: **currently no producer produces blocked layouts so it is not hit; once the layout source problem lands, the L1 / L0 transfers and splits on the Cube path will hit it head-on**. Then either use dedicated transfer Ops, or keep strided beyond the blocking dimensions.

Three more: the four (outer, tiling) combinations correspond one-to-one to Ascend's two-letter format names (`row_major × none` = ND, `col_major × none` = DN, `col_major × row_major` = FRACTAL_NZ, `row_major × col_major` = FRACTAL_ZN) — hardware-side naming was already two-dimensional, an independent corroboration of ADR-16; layout acts only on the last two dimensions, with leading dimensions (such as the stage dimension) passed through as-is; identity may be written explicitly, but judging "is it contiguous ND" always uses `getLayout().isIdentity()`, not "whether there is a `LayoutAttr`" — the latter answers wrongly for both null layout and `strided<>`.

**This step lands only the representation, not the source** (whether layout is specified by the bridge or derived by a pass is still the 3.0 to-be-confirmed item). The current Vector production paths are all contiguous ND, and production code gains only one gate: `verifyCanonicalKernelArguments` rejects non-identity layouts on kernel parameters. When the Cube route opens GM-side NZ inputs, this must be relaxed along with adding the layout conventions at the boundary.

**Step 7 (the `afplan` split) — what is converged is mainly validation.** The candidate identity fields migrate to `#afplan.candidate<subgraph, plan>` / `#afplan.variant<stage, template>` / `#afplan.stages<template_counts>`, with `stage_count` deleted (always the length of `template_counts`). "Candidate numbering must be non-negative" was previously scattered across five read sites each checking once; now the attribute verifier pins it once; `readPlanMetadata` and the `PlanMetadata` struct disappear entirely — `CandidateAttr` itself is that struct.

`afplan.*` attributes are discardable, so misspelled names are silently ignored; hence `AFPlanDialect::verifyOperationAttribute` validates both names and value types. The `-1` sentinel no longer enters the IR (unspecified means no attribute attached), but "no attribute attached" and "failing on negative" are not equivalent — "no `#afplan.variant`" means "this func is not a template" downstream, and partial absence would silently pass. The gap is closed at the production point: `validatePlanTemplateVariants` requires "as long as a plan declares a dispatch table, every template must give its coordinates".

**Step 8 (buffer SSA-ization) — landed only as "one copy at the definition point".** The same value's planning results were previously stored once per use site (four arrays aligned by subscript), with consistency relying on consumer cross-validation; now one `afir.buffer_desc` is stored only at the value's definition point, with uses following SSA. This is the core of D2 / D3.

ADR-11/12's "same base + `memref.view`" form and the deletion of `buffer_id` / `slot_count` / `queue_depth` are **not done**, with two blocking facts:

1. **`buffer_id` is part of the host-side ABI**, not pure identity. TilingData's field names `q{id}_size` / `b{id}_size` are assembled from it, and host tiling fills values by those names. Per 2.3's criterion it belongs to `afir`. The precondition of deletion is that resource size fields are no longer named by buffer id — that is an ABI form change, with the names' origin in ATT.
2. **`TQue`'s slot rotation cannot be expressed in memref.** `slot_count` / `queue_depth` describe N-slot rotation with enqueue/dequeue order; the pool + `memref.view` form has no "which slot is next" state, and the implicit synchronization of `AllocTensor` / `FreeTensor` has nowhere to go. **This is today the only item truly blocking ADR-11/12**, to be solved together with exiting `TQue`.

> There was once a third — "the symbolic `size_bytes_expr` is not yet an SSA value at the bridge stage". Resolved: `afir.tiling_param "q0_size" : index` fetches the runtime parameter by **symbol name**, and `materializeRuntimeSize` materializes one size expression into an index value at the top of the entry block, so UB local tensors are `memref<?xf16>` with dynamic dimensions given by the entry block's **size preamble** (the contiguous run of `afir.tiling_param` and `afir.symbolic_eval` at the block head).
>
> **By name, not by ordinal.** The ordinal scheme (the shape of IREE's `hal.interface.constant.load ordinal(N)`) was rejected: IREE's push constants never had names, while `q0_size` is an already-existing meaningful name — it is simultaneously the host-side TilingData field name. **Nor is it expanded into N scalar kernel parameters** (Triton / `gpu`'s approach): each additional tiling value would require changing the body signature and all call sites, while `GenKernelEntry` takes the per-stage sub-struct and passes it to the template.
>
> Incidentally closing a real hole in C3: loop generation and resource materialization previously **each built an `emitasc.member` on the spot** — backend ops appearing in AFIR-phase function bodies. Now both bind the same `afir.tiling_param`, with `emitasc.member` appearing only once in lowering; the ABI validation stays in `AscendCKernelABI.cpp`, and what moved is only the "building backend ops" action. The host ABI is byte-for-byte unchanged.

**Step 8b (the race checker) — in place, but deliberately not wired into the pipeline as a gate.** `AFIRAnalysis` landed as the dependency graph + alias analysis (`dialect/AFIR/Analysis/BufferAlias.*` and `RaceCheck.*`), with the entry `af-opt --afir-race-check`.

**Formalizing the double-buffered WAR hazard**　The cross-iteration direction has two kinds with different conclusions: `earlier`@i vs `later`@(i+d) is incidentally covered by same-iteration ordering; the reverse, `later`@i vs `earlier`@(i+d), **is covered by nothing** — value dependencies do not cross iterations, and the only thing that could cover it is "both being on the same flow". This is exactly the form where the consumer is still reading the i-th data while the producer is already writing the i+d-th into the same storage. d is given by ADR-12's stage-dimension rotation subscripts: alias analysis recognizes `(iv + phase) mod S` as `Rotating{S, phase}`, and two rotating subscripts are equal at distance d iff `d ≡ phase_a - phase_b (mod S)`, so **S-way rotation pushes the distance to S, and it cannot be pushed away**. This derivation has three premises; missing any one is a false negative: sibling loops rotate independently, multi-dimensions align only at common multiples, and the stride is 1.

**The alias analysis boundary (prefer over-reporting to under-reporting)**　Traces through `memref.subview` (static or rotating offset, unit stride), `memref.cast`, and destination-style ties. Unrecognizable forms (nested subviews, non-unit strides, cycles) all degrade to "the whole block". Different bases are always judged NoAlias: AFIR has no pointer arithmetic. Unmodeled: `scf.if` branch mutual exclusion, cross-block and cross-function accesses, and ADR-11's pool + `memref.view` reuse (that form is not landed, so there is nothing to analyze yet).

**Why it is not wired as a gate**　AFIR-layer synchronization today covers only V→V, and the queue path's ordering is still filled in by `TQue`'s enque/deque. Therefore on existing kernels the checker would honestly report every cross-flow loop-carried WAR — **that is not a false positive**; it is exactly the inventory of edges that exiting `TQue` must produce. Wiring it as a gate equals recording unfinished work as regression failures.

**Why coverage is in UT not LIT**　The race's failure form is "the IR is fully legal, but a happens-between edge is missing". A missing ordering edge has no shape in the output text; LIT can only assert what the checker **reports**, not what it **should report**. `test/ut/dialect/AFIRRaceCheckTest.cpp` therefore constructs, one by one, forms known to race / known not to race, pinning both sides — without the negative side, an "always report" checker would also pass.

**Step 9 (the Schedule migration) — the real precondition is not the transform dialect's availability.** That the transform dialect is usable and extensible on the current baseline is verified (`smoke/transform_dialect_baseline.mlir`). But after building the extension per 3.4 and porting `AscGraph`'s axis algebra primitives one by one, the node-level layer hits expressive limits: AFIR has an invariant pinned by `verifyDescriptorList` — **the axis count of `#afir.tensor_desc` equals the value's shaped rank**. Axis splitting must change the axis table and the node's tensor view simultaneously, and the latter changes the rank, which in buffer form is the memref's rank. Changing only `#afir.sched` without the tensor view compiles, but that is dropping `DoApplyTensorAxisSplit` — the axis table and node views would diverge from then on, with nothing noticing.

Therefore step 9 is bound together with ADR-11/12's buffer form: once sizes are SSA values and the buffer form is settled, node-level `apply_*` has a landing place. Before that, landing the graph-level axis algebra alone is meaningless — it changes only the axis table, and cannot change any kernel.

**Parallel work line**: spreading the AscendC lowering of the existing 54 Ops from the current 4 to the full set. It depends on no new semantics and directly decides the usable scope of the current Vector fusion scenario.

## 5.2 Completeness Criteria (Executable)

Turn completeness from a documentation table into runnable checks — otherwise "complete" is forever a subjective judgment and cannot gate PRs.

| # | Criterion | Current |
|---|---|---|
| C1 | The source, address space, shape/stride, ownership, and release point of any SSA buffer are traceable | Partial (ownership not SSA-ized) |
| C2 | Every async operation's completion condition is expressible, and all consumers' waits are verifiable | Not met |
| C3 | Vector / Cube / Scalar / MTE data flow and control flow expressible with AFIR only | Not met |
| C4 | Target code generatable through deterministic lowering, with unsupported returning the reason at compile time | Mechanism in place, coverage narrow |

Implement `af-opt --afir-verify-kernel-complete` (or an equivalent pass), with a set of positive and negative LIT tests per criterion as a PR gate.

**Each criterion is narrowed into a proposition decidable on a single kernel function.** The original criteria talk about expressive power ("any SSA buffer is...", "... expressible with AFIR only"), and the way to test expressive power is "every kernel we care about passes":

| Criterion | Decidable form |
|---|---|
| C1 | Every memref value is ranked with an address space on the type; every `memref.alloc` has a paired `memref.dealloc`. The latter half is exactly the only reason ADR-10 chose `alloc`+`dealloc` over `alloca` |
| C2 | The race checker has zero findings on that function. The two are the same proposition stated two ways — "all consumers' waits are verifiable" holds iff no pair of accesses lacks happens-before |
| C3 | Only AFIR and the standard dialects it reuses appear in the function body. Backend dialects (`ascendc` / `emitasc` / `emitc`) appearing at the AFIR layer mean some semantics can only be bypassed by premature lowering |
| C4 | Every AFIR Op has an implementation findable in the implementation registry. Today's failure when not found is `applyFullConversion`'s one generic "failed to legalize"; this check replaces it with a named diagnosis, happening **before** lowering starts |

**By default only C3 runs**; the other three require explicit naming (`=criteria=c1,c3`). This is not lowering the bar, but honestly reflecting the "Current" column above. Making all four default would make this pass fail on every production kernel today, then immediately be added to an ignore list and never looked at again. With per-criterion opt-in, each criterion can independently turn from red to green, and **turning green is an explicit commit** — adding it to the default set.

C3's "current" is still unmet: that column means full coverage of Vector / **Cube** / Scalar / MTE, and the Cube family has no Ops yet. But on the Vector path it genuinely works, and is pinned at the pipeline's real positions — `afir-tiling-param-lowering.mlir` and `afir-dynamic-tile-extent.mlir` each have a RUN of "C3 still passes after loop generation", rather than being pinned to a hand-written fixture.

## 5.3 Test Strategy

> **Hard discipline**: every field migration must **first add round-trip and negative LIT tests locking equivalence, then change production code**. The current descriptor encoding has no equivalence tests (I7); changing directly would silently lose information without erroring.

> **`genVerifyDecl` is not a full-path gate** (the W2 review conclusion, holding for every later step). Converging untyped attributes into strongly typed attributes with verifiers makes one think invariants now hold everywhere — in fact the ODS-generated `verify` runs on only two paths: textual parsing, and explicitly calling `getChecked`. **`Attr::get` puts it inside an `assert`** (`StorageUniquerSupport.h`), and whether the assert is compiled in depends on build options; `Dialect::verifyOperationAttribute` also checks only attribute names and types, not internal invariants.
>
> The consequences fall into two categories: obtaining a value violating the invariant (tolerable, predictably wrong behavior), or consumers **deleting their original explicit checks because "the verifier guarantees it"** (intolerable, with the failure form degrading from a diagnostic to an out-of-bounds read or abort). Hence two rules: **the bridge constructing attributes from external input always goes through `getChecked`** (the scheduler's values have no prior validation; being wrong should be a diagnostic, not an assert); **before consumers delete checks, ask "is the consequence of a miss getting a wrong value, or UB"** — the latter must be kept, with the verifier as the second gate. In W2, `LoopGenerate`'s `loop_axis` containment check is the latter: a miss would reach `std::next(end())`.

Four test layers: **IR/ODS** (parsing, printing, type inference, Interfaces, verifier) → **analysis/transforms** (layout, buffer plan, lifetime, async DAG, event allocation, completeness) → **backend** (AFIR→AscendC typed IR, source generation, CANN compilation) → **runtime** (CPU simulator, real NPU, boundary masks, cross-block, double buffering, error paths). Stubs: mock implementation provider, mock TargetProfile, mock cost model.

| Category | Key test item | Method | Case type |
|---|---|---|---|
| **Equivalence** | **IR semantics equivalent before and after each field migration** | **Bidirectional conversion of old/new forms + round-trip diff** | **UT/LIT (hard precondition)** |
| Function | parse-print after space/layout into Types; SSA resources; transform script application | round-trip + expected IR | UT/LIT |
| Function | Capability queries; multi-candidates judged by `SelectionPolicy` per TargetProfile capabilities | mock provider / mock TargetProfile comparison | UT |
| Exception | Out-of-range views, negative/overflow sizes, un-waited, duplicate release, wrong scope, legacy forms unconvertible | Diagnostic text and failure location | UT/LIT |
| Completeness | One positive and negative set each for C1-C4 | `af-opt --afir-verify-kernel-complete` | LIT |
| **Data races** | **Double-buffered WAR hazards, uncovered producers, cross-stage read/write overlap** | **race checker (dependency graph + alias analysis, not LIT)** | **UT/ST (precondition of step 10)** |
| layout | ND/NZ/fractal, strides, transpose, mask | layout map comparison | UT/ST |
| backend | implementation selection, AscendC lowering | typed IR, source diff, CANN compile | ST |
| Runtime | GM→UB→Vector→GM; GM→L0→MMA→GM | CPU simulator + NPU | E2E/RDV |
| Performance | Compilation duration; plan selection result comparison; overlap and barrier counts | benchmark against baseline | Benchmark |
| Compatibility | Existing bridge inputs, legacy descriptors, `--no-autofuse`, incremental builds | Original commands and installation tests | UT/ST |
| Feature cross-impact | Autofuse optimize / codegen full chain | End-to-end pipeline | E2E |

```bash
sh build.sh -u --module=autofuse_framework --enable-mlir -j 8
sh build.sh -s --module=autofuse_e2e -j 8
bash scripts/test/run_autofuse_test.sh -u -s -m mlir -j 8
```

```bash
cmake --build build --target af-opt -j 8
ctest --test-dir build -R 'AFIR|Mlir' --output-on-failure -j 8
```

## 5.4 Performance Verification

**Compilation duration**　Expected improvements: after space / layout enter Types, side tables simplify, reducing per-Op attribute parsing and lookups. Expected additions: transform script interpretation and matching, layout / lifetime analysis traversals — shape / layout facts should be cached per function, using stable topological order, avoiding whole-module O(n²) searches. Validation and planning for large kernels provide a statistics log switch, **with no per-Op logs printed by default**. Acceptance: no more than 10% degradation on existing E2E cases (threshold to be confirmed against the baseline).

**Execution performance**　The goal of explicit tokens / events is eliminating unnecessary global synchronization, letting MTE / Vector / Cube overlap. Lowering must check: whether waits cover only real producers; whether barriers are over-inserted due to alias uncertainty; whether double buffering keeps enough parallel stages.

**Selection results**　Cost model ownership changes plan selection results. **Benchmarks must compare the plans selected before and after the refactoring**, with differences attributable to cost model correction rather than introduced bugs.

**Artifacts**　Attribute convergence should reduce IR volume; `afplan` has no Ops, so registration has a negligible binary size impact; artifacts contain only the selected implementations.

## 5.5 External Documentation Generation and Timing

There are two externally exposed documents, both of which must be **generated** rather than hand-written, otherwise they will drift during P0.

**① Op reference — `mlir-tblgen -gen-dialect-doc`**

The mechanism is already used in three places in the repo (`api/ascendc`'s Asc / EmitAsc / Passes), while AFIR's `dialect/AFIR/IR/CMakeLists.txt` currently has no doc target. One line suffices:

```cmake
add_mlir_doc(AFIROps AFIR Dialects/ -gen-dialect-doc -dialect afir)
```

The precondition is ODS `summary` / `description` — currently 53 of 54 Ops are missing (I5), so generating today yields 53 empty shells.

**② Coverage matrix — generated from `ImplementationRegistry`**

Answers "which Op has an implementation on which backend". Without it, user-written IR parses, passes the verifier, then dies at `SelectImplementation` — currently 54 Ops have only 4 lowerings, and this gap must be externally visible. The repo has a ready paradigm: `docs/guides/pyasc_ascendc_op_coverage.md` + `tools/af-mlir-tools/scan_pyasc_coverage.py`; changing the data source to `ImplementationRegistry` guarantees no drift.

**Timing — no "document supplementing" stage**

| When | What |
|---|---|
| 5.1 step 0 (immediately) | The doc target joins the build; the coverage matrix generation script in place |
| When each family's migration completes | That family's ODS docs complete, as a PR gate |
| When the `stable` tier freezes | Docs finalized and released externally |

The key is the second item: **a `stable`-tier Op missing `summary` / `description` blocks the PR**. This way documentation quality rises monotonically with the refactoring, rather than being supplemented in one final batch. The external release time point equals the freezing time point of the stability tiering, i.e. the 3.0 to-be-confirmed item.

## 5.6 Acceptance Criteria

**Architecture**

| # | Acceptance item | Status |
|---|---|---|
| 1 | The four namespaces registered, with one-way dependencies guaranteed by tests | **Direction guaranteed, but the namespaces do not reach four**. `transform.afir` comes with step 9 and the adapter with the Schedule migration; present are `afir` and `afplan`. The direction is pinned by two halves — `tools/af-mlir-tools/check_afir_layering.py` (source containing no `afplan`, CMake not linking `AFPlanDialect`, already in pre-commit) and `test/ut/dialect/AFIRLayeringTest.cpp` (a context loading only `afir` can parse and validate kernel bodies). The two halves cannot replace each other: an `#include` not exercised by cases cannot be caught at runtime, while the script cannot see semantics |
| 2 | `afir`'s public surface contains no backend API names, chip strings, or framework judgments, and no dialect namespace string comparison | Met |
| 3 | The three stability tiers complete, with public-tier ODS docs at 100% and PRs blocked on missing entries | Met, with criteria stricter than the original: 2.5 added three mechanically checkable tiering criteria; the gate expanded from "only `stable`" to "both `stable` and `experimental`" — the moment an Op rises to `experimental` it is already externally visible. No Op is frozen as `stable` this phase |
| 4 | The doc target and coverage matrix generation script enter the build, with reproducible artifacts | Met |

**Encoding**

| # | Acceptance item | Status |
|---|---|---|
| 5 | `memref` carries space and layout; `AfirBuilder` no longer produces space-less memrefs | Met |
| 6 | Buffer identity and lifecycle expressed by SSA; `BufferDescAttr` keeps only planning result fields | **Partial**: converged to "one copy at the definition point", with sizes SSA-ized; `buffer_id` / `slot_count` / `queue_depth` remain, see step 8's two blocking facts |
| 7 | Attribute name constant count significantly below the baseline (61); no duplicated encodings; Core has no `DictionaryAttr` escape hatch | Met |
| 8 | Stage marker attributes removed, with pipeline order dependencies explained in design and comments | Met |

**Modules**

| # | Acceptance item | Status |
|---|---|---|
| 9 | ~~The Schedule's `Apply*` sequence has corresponding transform ops~~ | **Not counted in this phase**: step 9's real precondition is the buffer form, not the transform dialect's availability |
| 10 | ~~Capability provides `getCost`~~ | **Not counted in this phase**: with the ATT migration, see 3.5 |
| 11 | `PlanSelector` no longer directly depends on `att::ModelInfo` internals | Met |

**Quality**

| # | Acceptance item | Status |
|---|---|---|
| 12 | C1-C4 executable via `af-opt`, all passing | **Half-met**: the executable checks are in place with positive/negative LIT tests per criterion; "all passing" is not achieved, with only C3 run by default |
| 13 | Every migration step has preceding round-trip / negative equivalence cases | Met |
| 14 | Compilation duration degrades no more than the threshold; plan selection differences attributable | **Not done, and what is missing is not running a benchmark once but the baseline**. 5.4's threshold itself says "to be confirmed against the baseline"; the repository has no benchmark artifacts, nor a specification of "on which machine, with which E2E cases, measuring which segment". Comparison numbers without a specification are worse than no numbers — they get cited as conclusions. The next step is fixing the specification first, then producing the artifacts |
| 15 | The race checker in place, with double-buffered WAR hazards and uncovered producers covered by cases | Met. **But it is not a gate yet** — see step 8b. The criterion escalates with exiting `TQue` to "zero findings on production kernels" |
| 16 | `docs/README.md` index updated; this document's status annotations accurate | Met |

## 5.7 Remaining Work

This section is the only inventory of "what is not done yet". Beyond it, everything within this phase's scope has landed.

| # | Remaining item | What blocks it |
|---|---|---|
| 1 | **Exiting `TQue`** (ADR-11/12's pool + `memref.view`, including deleting `slot_count` / `queue_depth`) | Slot rotation cannot be expressed in memref (step 8's blocking fact 2). It simultaneously decides half of C1 (ownership), C2, and the queue path's synchronization producer — four things being one |
| 2 | **Op completion** | The only path to C4 turning green. Of the 54 Ops, 4 compute/transfer Ops plus the three sync-family Ops have registered implementations today. Each implementation added should replace one **not-yet-completed** Op as the C4 negative in `afir-verify-kernel-complete.mlir`, not loosening the criterion. C4 turning green is an explicit commit: adding `c4` to `--afir-verify-kernel-complete`'s default set |
| 3 | **Schedule migration** (step 9) | Bound to item 1, see the step 9 paragraph of "Landed form and differences from the original" |
| 4 | **ATT migration** | The cost interface, arch parameters, symbolic system unification, and the origin of `q{id}_size` naming. Three / two acceptance items recorded in 3.5 respectively |
| 5 | **The performance baseline of acceptance item 14** | Independent of the four above: what is missing is the specification, not workload, see 5.6 |

Two items that are **not** blockers, recorded here to avoid being mistaken as omissions:

- **Event slot allocation** (DAG coloring, the profile slot cap, over-cap diagnostics). The path works; without it there is only a possibility of exceeding slots. The risk rises once hand-written synchronization becomes a first-class usage, but the nature is unchanged.
- **`dialect/AFIR/Analysis/RaceCheck.cpp`'s collection loop does not collect `afir.pipe_barrier`**, deliberately: it is a total-order point within a single pipe, and the model already assumes same-pipe program order is execution order — the same reason making `!afir.token<from = X, to = X>` rejected by the verifier. Adding it would only yield an edge that already holds.

There is also one known **layering problem**, with the scheme in [AFIR Layering Refactoring Design](2026-09-14-afir-layering-refactor_en.md): passes that hold for any backend, such as `AFIRMemoryAllocate` / `AFIRPipelineSync`, today live under `conversion/AFIRToAscendC/`. They are not misplaced there — **their products are `ascendc` ops**, and moving them as-is into `dialect/AFIR/Transforms/` would make the AFIR layer depend on the backend dialect in reverse. The criterion for moving is "whether the product is AFIR", so that refactoring's bulk is **splitting** (analysis into the AFIR layer, emission staying in conversion) rather than **moving**; `LoopGenerate` (an AFIR-layer algorithm + a conversion-layer thin shell) is the ready template. It does not block this section's five items, nor do they block it.

---

# Appendix A　Review Checks

## A.1 Feature Cross-Impacts

Per [cross_feature_check.md](../../../../docs/guidelines/cross_feature_check.md).

| Scenario | Applicability | Description |
|------|--------|------|
| SuperKernel Python API | Not applicable | `super_kernel/*.py`, option parsing, and wheel content are not touched |
| SuperKernel C++/AOT API | Not applicable | `libascendsk.so`'s exported symbols and the AOT path are not changed |
| Autofuse graph optimization | **Applicable** | 3.4 changes the graph rewrite carrier. Rewrite equivalence and determinism must be guaranteed (red lines Graph-3, 5), and pass timing dependencies explained (Graph-4) |
| Autofuse Codegen/Backend | **Applicable** | Descriptor encoding changes affect 12 consumer files; 3.5 affects the tiling generation path. Generated code, tiling, and kernel execution validation need coverage |
| AscendC API / Runtime interaction | **Applicable (limited)** | No runtime/AscendC calls are added; space mapping happens only at the `getAscendCGlobalMemorySpaceAttr()` single point. Confirming the async copy lifecycle constraints still hold under 3.2's SSA model is needed (Graph-7) |
| Python/C++ mixed binding | Not applicable | AFIR currently has no Python bindings; none are added this time |
| Build and packaging | **Applicable (low)** | The new dialect and transform extension need CMake integration. `build.sh --pkg -j 8`, `--no-autofuse`, and incremental builds must be validated (Graph-10) |
| Testing and coverage | **Applicable** | See 5.3; each step first adds round-trip and negative cases |
| Performance and logging | **Applicable** | See 5.4 |
| Compatibility | **Applicable** | See A.3 |

## A.2 Coding Red Lines

Per [Coding Redlines](../../../../docs/guidelines/codeing_redline_en.md). Only involved items are listed.

| Red line | Conclusion |
|---|---|
| General-2 Validate external inputs before indexing/length use | shape, stride, offset, size, alignment, loop bound, event id, and multi-buffer stage counts must be range-checked before use |
| General-3 Integer overflow/division by 0 | All byte counts and address computations use checked arithmetic, rejecting zero lengths, negatives, overflow, and division by 0 |
| General-4 Exception branches release resources | 3.2's SSA resource model must cover exception paths; buffer / event / workspace ownership is explicitly defined |
| General-7 No expanding the modification scope | Each commit is limited to one step of 5.1; problems in 1.3 outside this round's scope are recorded, not modified |
| Graph-1 API/ABI compatibility | After external exposure the IR is the API, see 2.5 and A.3 |
| **Graph-2 No hard-coded chip/platform/framework types** | **Currently violated in three places**: `afir.is_inductor` (I6), the `"ascendc"` string comparison at `AFIROpBase.td:33` (A6), and `att/base/arch_param.h`'s V1/V2 hard-coding (A5). The first two are handled this round; the `arch_param.h` item is deferred to the ATT module migration, see 3.5 |
| Graph-3 Graph rewrite equivalence | 3.4's transform migration must keep data and control edge equivalence |
| Graph-4 Pass timing dependency explanation | After 3.3 removes stage markers, pipeline order becomes an implicit contract, explained in design and code comments |
| Graph-5 Graph rewrite determinism | Traversal order in the descriptor → SSA migration must be stable, with hash orders forbidden |
| Graph-6 Hot path logs | The per-Op logs of validation and planning passes are off by default |
| Graph-7 runtime/AscendC lifecycles | The async copy's source/destination lifecycles cover at least the completion token |
| Graph-10 Incremental/offline builds | CMake integration of the new dialect and transform extension |

Not involved: General-1 (sensitive information), Graph-8 (non-open runtime interfaces), Graph-9 (Python bindings), Graph-12 (global object destruction). General-5, 6, and Graph-11 follow normal coding standards.

## A.3 Compatibility and Interfaces

| Item | Impact | Strategy |
|---|---|---|
| IR serialization format | **Changed** | Adapter bidirectional conversion; legacy forms parseable or given explicit migration diagnostics |
| Existing `load`/`store`/`add` semantics | Kept | Semantics unchanged, only the encoding carrier changed |
| `memref.load/store` single-element semantics | Unaffected | Does not replace AFIR's region transfer semantics |
| New Types / Attrs | New mnemonics | New namespace used, with existing field meanings unchanged |
| C++ Capability interfaces | Mostly additions | Existing query signatures unchanged; `getCost` is not added this phase, landing with the ATT migration (3.5) |
| Autofuse / SuperKernel ABI | Unchanged | The Python/C++ external interfaces, installation paths, script arguments, and run package layout are not changed |
| The MLIR codegen path | Off by default | Double-gated by `ENABLE_AUTOFUSE_MLIR` + `AF_ENABLE_MLIR_CODEGEN`, with the legacy path unaffected |
| TargetProfile | Extended fields | Legacy profiles with undeclared fields get `Unknown` with diagnostics, and **must not be treated as supported by default** |
| After external exposure | New contracts | The three-tier stability layering + the deprecation flow (2.5) |

**Needing API review**: `afir`'s public surface is the API. **Needing supplementary documentation**: the `stable` tier mandatorily requires ODS summary/description, with the Op reference generated.

---

# Appendix B　Reference System Survey: PTO-ISA

PTO (Parallel Tile Operation) is CANN's tile-level virtual ISA, 90+ standard instructions, integrated into PyPTO and TileLang-Ascend. Its relationship to AFIR is both a **downstream backend** (`ImplementationKind::PTOISA`) and a **same-layer reference system**. This appendix records the survey conclusions and their influence on this design.

## B.1 Positioning Relationship

PTO self-describes two styles: **PTO-Auto** (the compiler chooses placement, inserts synchronization, and schedules) and **PTO-Manual** (the programmer controls all three). Its README states that Auto Mode is currently mainly for CPU simulation.

**AFIR does exactly the three things PTO-Auto promises.** So the two are not parallel competitors: AFIR sits above it, with PTO-Manual as one lowering target. This is also a concrete support of 2.1's strategic premise.

## B.2 Adopted Design Points and Their Destinations

| Point | Source nature | Destination |
|---|---|---|
| Location intent decides pipeline and legality | PTO's concrete choice | 3.1's `role` dimension (ADR-18, **orthogonal to space, not replacing it**) |
| Staged legality checking | Common compilation practice | 3.8's four stages (Type → Shape → Layout → TargetProfile) |
| Layout orthogonal decomposition (outer × block × base block byte count) | Common technique (CUTE / cuTLASS / Triton same category) | 3.1's `#afir.layout` (ADR-16) |
| Synchronization organized by pipe pairs | **Decided by hardware**, as in AscendC's `SetFlag`/`WaitFlag` | 3.6's `!afir.token<from, to>` (ADR-19) |
| The Cube's fixed data flow | **Decided by hardware** | 3.6.1's verifier rules |
| SSA / DPS dual-form semantic equivalence | Independent corroboration | Already ADR-2; supplementary discipline: the two forms' semantics must be equivalent, and the verifier must not diverge by form |

The last two items being marked "decided by hardware" means: any IR correctly modeling the Ascend Cube reaches the same form, which does not constitute borrowing from PTO (ADR-20).

## B.3 Explicitly Not Adopted

| Not adopted | Reason |
|---|---|
| ~200 named variants (`TADDS` scalar variants, `TROWSUM`/`TCOLSUM` axis variants, `TMATMUL_ACC`/`_BIAS`/`_MX`) | **PTO is an ISA, where one variant per instruction is right; AFIR is an IR and must attribute-ize** (constraint 5). This is the best living textbook for that constraint |
| Tiles strictly two-dimensional | AFIR uses N-dimensional `memref`; 2D is a foundational assumption of PTO's type system and cannot be inherited |
| Tiles being the minimal scheduling/transfer unit (sub-tiles not extractable) | Conflicts with `memref.subview`'s expressive power and with 3.1.1's boundary scheme |
| Valid region as a type field, limited to contiguous prefixes | See ADR-17. AFIR's symbolic extents have stronger compile-time visibility and are naturally N-dimensional |

---

# Appendix C　Reference System Survey: Triton / TileLang / TVM

## C.1 Positioning Differences: What Cannot Be Directly Applied

All three are GPU-first (Triton / TileLang target CUDA, TVM is multi-backend but GPU-focused), with an execution model of **SIMT + warp/thread hierarchy**, not isomorphic to Ascend's **SIMD + pipe**. Therefore **the concrete forms of parallel mapping and layout cannot be directly transplanted**; what can be borrowed is the **compiler structure**, not the hardware abstraction. This appendix records only the latter.

## C.2 Scheduling as Trace, Candidates as Samples (TVM)

TVM's scheduling primitives include a category of sampling primitives: `SamplePerfectTile`, `SamplePartitionedTile`, `SampleCategorical`, `SampleComputeLocation`. Scheduling is therefore a **trace with random variables**, replayable (`trace_apply.cc`, `search_strategy/replay_trace.cc`); search is assigning values to these sampling points.

**Impact on AFIR**: multi-plan candidates are currently implicitly treated as N independent results. Under the trace model, candidates could be expressed as "**one `transform.afir` script with sampling points + N sets of sampled values**". This would compress `afplan`'s expression volume significantly and decouple candidate generation from the search strategy.

**Status**: worth evaluating, affecting 3.4 and `afplan`'s design. Not changed this phase, recorded as a later topic.

## C.3 The Reference List of the `transform.afir.*` Op Set (TVM)

3.4 notes "the per-item mapping list of `Apply*` is to be confirmed at implementation". TVM's TIR scheduling primitives can serve as that list's comparison baseline:

| Category | Primitives |
|---|---|
| Loop transforms | `Split` `Fuse` `Reorder` `Merge` `LoopPartition` `AddUnitLoop` `Unroll` `Vectorize` `Parallel` `Bind` |
| Compute placement | `ComputeAt` `ReverseComputeAt` `ComputeInline` `ReverseComputeInline` |
| Caching and storage | `CacheRead` `CacheWrite` `CacheIndex` `CacheInplace` `ReadAt` `WriteAt` `SetScope` `StorageAlign` `RollingBuffer` |
| Layout | `TransformLayout` `TransformBlockLayout` `ReIndex` `ReindexCacheRead/Write` |
| Reduction | `RFactor` `DecomposeReduction` `FuseReductionEpilogue` |
| Tensorization | `Blockize` `Tensorize` |
| Sampling (see C.2) | `Sample*` |

Three places correspond directly to AFIR:

- **`Blockize` / `Tensorize`** — replacing a segment of inner loops with one hardware primitive call. This is exactly what the Cube scenario "converging the M/N/K inner layers into `afir.matmul` on L0" (3.6.1) needs, and TVM's approach is a mature reference.
- **`CacheRead` / `CacheWrite` + `SetScope`** — the scheduling-primitive form of "moving a tensor to some on-chip space". AFIR currently builds this directly in the bridge, and after migrating to `transform.afir` it should correspond to this group.
- **`RFactor` / `DecomposeReduction`** — reduction decomposition. AFIR's reduce is currently a single-axis attribute (the P1 gap in 1.3); refer to these when completing it.

## C.4 Software Pipelining: Pass Decomposition and the auto/manual Unification

**Triton's decomposition** (`Transforms/Pipeliner/`): the scheduler and the expander are separated — `AssignLatencies` → `ScheduleLoops` (producing the modulo schedule) → `LowerLoops` → `PipelineExpander` (generating the prologue and the new loop). Source comments state explicitly that "software pipelining usually falls into two pieces: making the modulo schedule, and rewriting loops and emitting the prologue".

**TileLang's unified construction**: `T.Pipelined(start, stop, num_stages, order, stage, sync, group)` —
- `num_stages=0`: no pipelining;
- Only `num_stages` given: the compiler derives the schedule;
- `order` + `stage` given: fully manual scheduling, with depth derived from `max(stage)+1`.

**auto and manual are in the same construction**, not two syntaxes.

**Impact on AFIR**: 3.6 lists `pipeline` / `stage_loop` without defining forms. Suggestion: semantically adopt TileLang's "same construction, two modes" (AFIR's scheduler can emit the auto form, and manual optimization gives explicit stages); for implementation, split **scheduling** and **expansion** into two passes per Triton's way, for separate testing and replacement.

## C.5 Layout Derivation Is AFIR's Open Item (TileLang)

TileLang has an independent `src/transform/layout_inference/` using **union-find for constraint propagation** — merging values that must share the same layout into groups, then selecting a layout per group; with `layout_cost_model.cc` choosing among multiple legal layouts.

**Impact on AFIR**: ADR-16 fixed layout's **representation**, but the whole text never answered **where layout comes from** — specified by the bridge? derived by a pass? a mixture? On the Cube path, A/B/C's layouts and the transfer-time transforms must be mutually consistent — a constraint propagation problem, not per-value independent decisions.

**Recorded as an open item**: the layout derivation strategy is undetermined; suggest listing it among 3.0's to-be-confirmed items.

## C.6 Understood but Not Adopted for Now: Triton Linear Layout

Triton has unified its former encoding family (`BlockedEncoding` / `SwizzledSharedEncoding` / `NvidiaMmaEncoding` / `DotOperandEncoding` and a dozen others) with **linear layouts**. The principle defines a layout as an **XOR-linear function** of "hardware position → logical tensor index", requiring only the basis vectors at power-of-two positions, with the rest derived by the linear law `L(t1⊕t2, w1⊕w2) = L(t1,w1) ⊕ L(t2,w2)`. Layouts thereby become composable and invertible, and conversion legality becomes an algebraic problem.

**Why not adopted for now**: it builds on XOR linearity and power-of-two hierarchies, with benefits coming from GPU's need to frequently convert and validate between register ↔ shared ↔ mma layers. AFIR's layout variety is far smaller, and ADR-16's three-way orthogonal decomposition suffices; introducing the linear algebra machinery is not worth the complexity.

**Listed as ADR-16's reversal condition**: if the three-way decomposition is proven unable to express some required layout, linear layout is the existing mature fallback.

## C.7 Known Gap: The Measured Feedback Loop (TVM MetaSchedule)

MetaSchedule's composition includes `builder` / `runner` / `measure_callback` / `database` / `feature_extractor` / `cost_model` / `mutator` / `postproc` / `module_equality`, forming a **measured feedback loop**: extract features → cost model prediction → measure → feed back to the database → evolutionary search (`evolutionary_search.cc`).

Two points worth recording:

- **feature_extractor and cost_model are separated** — AFIR/ATT computes analytical performance formulas directly from scheduling results, coupling the model with features. After separation the model is replaceable (analytical formulas or learned models).
- **The measured loop** — ATT is a purely analytical model with no measured feedback. `module_equality`'s de-duplication role corresponds to AFIR's existing `schedule_fingerprint`.

**Status**: outside this phase's scope, recorded as a known gap.
