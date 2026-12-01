# elementwise / broadcast Closeout: Development Design

> 2026-10-16 · Upstream:
> the [elementwise remaining-issues list](2026-09-22-afir-elementwise-remaining-issues_en.md),
> the [broadcast design](2026-09-23-afir-broadcast-design_en.md),
> the [vectorized axis segmentation unification](2026-09-28-afir-vectorized-axis-collapse-design_en.md), and
> the [generalization case test design](2026-10-12-afir-elementwise-broadcast-generalization-test-design_en.md)
>
> This document follows the sections of `docs/guidelines/design_document_template.md` and **replaces the "next steps"
> sections of the four documents above** as the sole work list for the elementwise / broadcast line's closeout stage. The individual documents remain the sources of detail.

# Introduction

## Purpose

Bring elementwise / broadcast from "several shapes verified" to an acceptable endpoint:
**on the two platform tiers A2/A3 and A5, every elementwise / broadcast graph legacy can run must also run on the MLIR path,
with no reliance on fallback.**

Target readers: developers and reviewers continuing AFIR codegen.

## Scope

**Included**:

- The `afir` elementwise family and `afir.broadcast` (including its movement-side dependencies `Load` / `Store` / `Nddma` / `RemovePad`).
- Two platform tiers: mem-based (NpuArch 2201, A2 ≡ A3) and reg-base (NpuArch 3510, A5).
- The only entry is inductor (`Codegen::GenerateForInductor`).
- Porting legacy's own e2e cases into this repo's MLIR case set.

**Excluded**:

- CV (Cube) fusion. Already blocked at the code level: graphs with `IsCubeFusedScheduled` return `kNotSupported` right at the
  `RunMlirCodegen` entry (`CodegenOrchestration.cpp:351`), and this design does not change that.
- The non-elementwise families: reduce / concat / gather / transpose / split / topn / argmax / indirect-load and friends.
- IR-form optimization (ADR-21 / ADR-22, `ViewLikeOpInterface`). Per the 2026-10-16 decision **suspended**,
  neither in this design nor as a prerequisite of any item.
- The TensorFlow entry (`Codegen::Generate`).

Components involved: Autofuse Codegen/Backend (the MLIR side) and the test framework. **Autofuse graph optimization is not involved** —
N1 was thought to need scheduling-side changes, but measurement showed that is a deliberate convention and all defects are on the MLIR side (see Functional Requirement 1).
SuperKernel, packaging, and Python APIs are not involved.

# Overall Description

## Software Overview

### Project Introduction

The MLIR codegen path hooks into `Codegen::GenerateForInductor`, controlled by the two switches `ENABLE_AUTOFUSE_MLIR` and
`AF_ENABLE_MLIR_CODEGEN`. Elementwise / broadcast is the first op family fully wired on this path; the four prior documents have made the mem side's
single-op surface, multi-axis shape surface, and broadcast cascade surface quantifiable.

What this stage must answer is no longer "does this op work" but "**against legacy's full set, what is still missing**".

### Product Environment

- Depends on the AscendC headers provided by CANN Toolkit (the `autofuse/ascendc` and `autofuse/v35/ascendc`
  API sets, corresponding to the mem / reg sides) and tikicpulib (the CPU simulator).
- No external API changes: the MLIR path is one branch inside `Codegen`, adding no exported symbols and touching no Python bindings.
- `AF_ENABLE_MLIR_CODEGEN`'s semantics gain one value this stage (see Functional Requirement 1); it is a **test-only environment variable**,
  not a product configuration item.

## Software Functions

1. Fix N1 (two MLIR-side spots: withdraw `afir.nddma`'s self-consistency criterion and tighten Store's GM offset fallback), opening the reg-side surface it blocked entirely. **Landed.**
2. Turn "did MLIR really take over this graph" into an observable, assertable fact (strict mode + unsupported-reason labels).
3. Fill element types **breadth-first**: first make dtype's source of truth machine-readable, then add the element types legacy accepts but AFIR does not model
   (bf16 first).
4. Evaluate and schedule **VectorFunc**: A5's secondary fusion, entirely untouched by MLIR today.
5. Complete ops: A5 is still missing 83 elementwise node types.
6. Close the remaining shape generalization boundaries (unaligned tail axis, innermost axis being a broadcast axis, one capability/pattern drift).
7. Port legacy's own e2e cases into the MLIR case set, and along the way reduce the case-template cost.

## Design Constraints

- **CANN / AscendC**: the supply tables of new dtypes and new ops must match the sets the AscendC headers actually accept;
  never widen to the union of legacy's registries — when the two differ, the headers win.
- **Do not relax the verifier**: rejection may only happen at the capability layer, and verifier failures are hard failures
  (the two-kind split in `CapabilityShortfall.h`).
- **ABI/API**: no external API changes. `AutofuseTilingData`'s field layout does not change because of this design.
- **Build**: parallelism always `-j 6` (`-j 8` on this machine gets killed by the OOM killer).
- **Logging**: no new high-frequency logs enabled by default; strict mode's diagnostics print only when the environment variable is on.

## Assumptions and Dependencies

Verified (measured or confirmed by code reading on 2026-10-16):

- The 10 NPU E2E cases of `run_npu_e2e.sh` have all passed on the board (user-measured). **Real-device verification is no longer a debt.**
- A2 and A3 are equivalent: `Ascend910B1.ini` and `Ascend910_9381.ini` differ only in the `SoC_version` /
  `Short_SoC_version` name strings and `cube_freq` (1850 → 1800); both have `NpuArch` 2201,
  `ub_size` 196608, and 24/48 cores. **A3 does not get its own table entry.**
- Fallback really exists, but only for the "capability shortfall" kind: `codegen.cpp:403` does **not return** on `kNotSupported`
  and continues into legacy; `kFailed` returns failure directly. The classification point is `CodegenOrchestration.cpp:378`.
- Unmodeled node types go through `emitCapabilityShortfall` (`ScheduleToAfir.cpp:1087`), i.e. **silent fallback**.
- VF fusion exists only on A5: `PlatformV1::PartitionSubFunctions` is an empty implementation
  (`autofuse/optimize/platform/v1/platformv1.cpp:30`); only V2 really partitions.

To confirm (each with its confirmation method in the corresponding functional requirement):

- ~~**How large a slice VF actually swallows**~~: **measured (2026-10-17)**; of the reg-side 200 cases, 110 have `VectorFunc` in their scheduling artifacts
  (55%), of which only 17 are "only VF missing". The evolving conclusions are in Functional Requirement 4 item 4:
  Functional Requirement 5 is orthogonal to VF and can go first.
- Whether ATT-side tiling's dtype routing fully keeps up after new dtypes are added (the byte-count computation of `b{id}_size`).
- Whether `Frexp` (1 in 2 out) and `Arange` (0 in 1 out) join this stage, see Functional Requirement 5.

# Requirement Analysis and Design

## Overall Introduction

The gap decomposes along **four mutually independent axes**, whose intersection is the entirety of "legacy can run it and we cannot":

```
Axis 1  node types      A2/A3 short 5 (none simple vector ops); A5 short 83
Axis 2  element types   AFIR models only 6: f16 f32 i16 i32 ui8 ui16
                        missing bf16 / i8 / i64 / ui32 / ui64 / bool
Axis 3  graph structure A5 scheduling fuses multi-node subgraphs into VectorFunc — zero MLIR coverage
Axis 4  shape / layout  unaligned tail axis, innermost axis being a broadcast axis, nddma N1 (closed)
```

**The four axes cannot substitute or compensate for each other**: adding ops does not fix dtype, adding dtype does not fix VF,
and what VF swallows is exactly **multi-node graphs made of already-wired ops** — so it is not a "later" item.

The data flow is unchanged: Schedule (legacy) → Bridge (`ScheduleToAfir`) → AFIR → lowering → AscendC →
kernel + tiling. This design adds things only at the Bridge, conversion, and AFIR analysis layers; **Schedule is untouched**.

### Item Ordering (updated 2026-10-17)

The four axes are independent of each other, but **the items' kickoff order is not**, because the scheduling basis comes from measurement:

```
FR 2 (takeover table) ──┬─→ FR 4's measurement ──→ the VF number decides the order of "FR 4 implementation" and "FR 5"
                        │                      (the document's original words: this number decides their order)
                        └─→ FR 3's benefit also lands on the A5 half, visible only with the same table

FR 6's F-4 ────────────────────────→ the prerequisite of FR 7 (case porting)
```

Two hard dependencies, do not skip:

1. **FR 2's takeover table is the shared scheduling basis of FR 3 / 4 / 5.** Until it is complete (see Functional Requirement 2's status),
   starting FR 3 or FR 5 is guessing the order.
2. **F-4 is FR 7's prerequisite.** Porting non-elementwise legacy cases in today does not make them "green after fallback"
   but red on the spot (14 cells measured on the mem side).

Current position: FR 1 and FR 2 are closed (both sides' takeover tables are out), and **FR 4's measurement is closed** (2026-10-17).
That number is not 17 but 110 / 200: 17 is only the "only VF missing" cell count, while "contains VF and cannot enter without wiring VF" is
110 cells (55%). The ordering it settles: **FR 5 (op completion) is orthogonal to VF and can go first**; VF's big share
(48 cells) unlocks only together with FR 6's F-4. FR 4's **implementation** gets its own document; FR 3, 5, 6, 7 not started.

*Update (2026-10-26)*: FR 3 and FR 5 have advanced with full-scale measurement — the dtype source of truth is collected with a gate, bf16
has its bit opened, and op completion reached batch 7 (bridge whitelist 47 → 99). The full 200-cell reg-side takeover table re-measurement is in
`2026-10-26-legacy-takeover-table-reg-full200.txt`: takeover 15 → 63, fallback 117 → 69,
hard-failure 66 unchanged, 0 cells worse. FR 6 and 7 still not started.

## Functional Requirement 1: N1 — Wiring `afir.nddma` and Store's GM Offset (**Landed, 2026-10-17**)

1. Introduction

   > **This section's original plan ("the scheduling side's `GenNddmaNode` copies `strides`") was wrong and is corrected.**
   > The original text treated a movement node's `strides` as "missed copying", but it is a **deliberate** convention: a movement node's
   > descriptor merges both sides into one — `strides` records its own side's GM layout, and `vectorized_strides`
   > records the on-chip side. Legacy's `NddmaApiCall` takes `input_stride` and the GM
   > offset exactly from the `strides` column (`v35/codegen/reg_api_call/reg_nddma_api_call.cpp:74/76` →
   > `codegen/api_call/utils/api_call_utils.cpp:116`'s `gm_tensor.axis_strides`;
   > `codegen_kernel.cpp:428` loads `attr.strides` into `Tensor::axis_strides`); the convention is written in the comment at
   > `v35/optimize/template/nddma_template.cpp:858`, and `IsTailBroadcastNddmaNode`'s
   > scoring criterion is built on it. Copying it over per the original plan would change legacy's `input_stride` for the `[8,1] → [8,128]` cell from `{1,0}` to `{64,1}` and the GM offset from `z0×1` to `z0×64+z1`: **mis-addressing legacy's own nddma
   > movement**. The other origin, `GenLoadToGenNddmaNode` (`v35/optimize/un_alignment_strategy.cpp:261`),
   > only changes the node type and copies nothing; its two columns are unequal to begin with — the inequality is why it converts to nddma.
   >
   > So **not one scheduling-side line changes**, and both defects are on the MLIR side (below). The original plan's "independent commit + separate v35 ST
   > verification" is thereby retired: legacy's artifacts stay verbatim unchanged.

2. Input

   Any reg-side (NpuArch 3510) graph with `afir.nddma`: `Load → Broadcast` fused away by `NddmaTemplate`,
   and non-contiguous tail axes converted over by `LoadToNddmaTemplate`.

3. Processing (two spots, both MLIR-side)

   - **Withdraw `Nddma.cpp`'s `resultDescriptorIsSelfConsistent`**. It requires
     `strides == vectorized_strides` on the vectorized axes, while this family's definition is precisely that the two columns describe the two sides, so it judged the whole family
     "upstream gave it wrong". What it got wrong is **ownership**. This tier asks the GM stride per axis via `globalAxisUnitStride` and
     takes the on-chip stride from `collapseVectorizedAxes`'s segments; nobody needs that equation.
   - **Tighten Store's GM offset fallback** (`TransferPlan.cpp`). The real victim is the downstream `afir.store`: its
     local descriptor is **borrowed from upstream**, and when upstream is nddma it borrows the input tensor's row pitch, which
     `OffsetContext::strideOf` falls back to on scheduling axes the GM cannot answer. Added
     `localStridesAreLayoutProxy`: only when the two vectorized-axis columns say the same thing does that column fill `localStrides`;
     otherwise the whole thing stays empty; when empty, `axisUnitStride`, when there is no child branch below, asks **upward** along `from` to the GM
     descriptor (`z0T` multiplies back `stride(z0) = 128` into `128 × z0t_size`).
     The criterion judges by descriptor and **not by "whether upstream is a movement op"**: by the lowering moment `afir.nddma` may
     already have been swapped for that AscendC call, and the operand's defining op no longer carries the `AFIRTransferIn` trait — measured, a criterion written that way answers "usable" and the GM offset still misses one factor of 128.

4. Output (measured)

   - The `add_subdirectory` line in `test/e2e/cpu/CMakeLists.txt` is opened, and `load_broadcast_nddma_store`'s four cells
     (`[8,1]` / `[1,8]` / `[1024,1]` / `[1,2,1,8]`) pass numerically, **without changing a single word of the case files**. The instrumentation that turns red is `[1024,1] → [1024,128]`: 69
     blocks; when the offset misses one factor of 128, 130982 / 131072 elements are wrong; `[8,128]` has one block and happens to be all green,
     so that cell cannot be omitted.
   - Probe (`af-capability-probe`, run before and after the change):
     **reg side 68 → 165 lines `ok`** (line-by-line: 95 cells `unsupported → ok`, 0 cells worse),
     and the mem side's two tables **verbatim identical**. Both sides' `DRIFT` stays 0; the mem side's 2 `FAILED` lines (T3's
     `[1,8] → [128,8]` and `[1,1,8] → [4,4,8]`) are present before and after — pre-existing items, not this change's.
   - All four targets of `bash ./mlir-test.sh` green (check-ut / check-lit / check-st / check-e2e).

## Functional Requirement 2: Strict Mode — Making "Who Took Over This Graph" Assertable (**Landed, 2026-10-17**)

> **Status**: the strict bit, gate labels, the gauge script, and 6 instrumentation points have landed; both sides' takeover tables are out
> (mem 38 lines + reg 200 lines), with **unknown 0 and missing-binary 0**. This section's acceptance criteria are met.

1. Introduction

   Today the inductor path silently falls back on "capability shortfall", so **running legacy's suite all green proves
   nothing**: falling back is green too. This requirement adds a strict bit enabled only in tests, judging shortfall as failure as well,
   and prints the unsupported reason as aggregatable labels.

2. Input

   `AF_ENABLE_MLIR_CODEGEN`'s values gain a tier (say `strict`), or a new read-once environment variable is added;
   the value parsing stays in the same place as the existing `ReadMlirCodegenOptions`, with no separate configuration channel.

   **Landed value table** (`CodegenOrchestration.h`): `"1"` enables with default semantics unchanged; `"strict"` enables and is strict;
   all other spellings (including unset, `"STRICT"`, `"strict "`, `"strict1"`) are off. **No prefix / case-insensitive /
   boolean-approximate matching** — guessing wrong turns fallback into failure and kills the whole compilation.

3. Processing

   - In strict mode `classify()` always returns `kFailed`, so `GenerateForInductor` fails directly and
     cases turn red instead of quietly walking legacy.
   - Reason labels reuse the probe's existing buckets (`UnsupportedOperation` / capability shortfall / `DRIFT` / `kFailed`),
     bucketed by **which gate stopped the graph**, not by op.
   - **Default behavior unchanged by a single word**: without the strict bit, fallback semantics are exactly today's.

   **Two differences from the original plan in the landing**:

   - **Labels go through a structured gate enum, not diagnostic-text bucketing.** The original plan said "reuse the probe's existing buckets", but the
     probe's buckets come from **parsing diagnostic text**, and `support/CapabilityShortfall.h` explicitly states product code must not classify by
     text (both failure kinds use the `UnsupportedOperation` prefix today). So the product side adds the `MlirCodegenGate` enum, and in strict mode each exit prints one line

     ```text
     AF_MLIR_STRICT gate=<which gate> shortfall=<yes|no|unknown> graph=<graph name>
     ```

     Gate values: `none` (takeover) / `cube-fusion` / `soc-version` / `candidate-preparation` /
     `pipeline-session` / `lowering` / `artifact-assembly` / `exception`. The stance matches the probe's
     `Bucket()` (by gate, not by op), but the criterion is structure, not strings, so **the probe's `Bucket()` need not be extracted for sharing**; aggregation goes directly by `gate`.
   - **`shortfall` is a separate three-state bit.** Strict mode compresses the conclusion to `kFailed`, so "capability-shortfall
     fallback" and "really broken" become indistinguishable in status — yet those are two of the table's three states. This bit records the fact the observer sees
     (whether the default tier would fall back) and cannot be inferred from `gate`: the same `lowering` gate can give both. In the exception branch the observer is already out of scope (built inside the `try` together with `MLIRContext`); when it cannot answer, print
     `unknown` — **never casually fill `no`**; filling it turns "don't know" into "no".

   **Two gates are deliberately not tightened in strict mode**: the switch itself not being on (strict mode is one of its values), and Cube fusion
   (explicitly out of scope; tightening would turn legacy's whole Cube case set red). So `kNotSupported` in strict mode has only these two origins, and "fallback" versus "out of scope" stay separable, with the `gate=cube-fusion` label
   sparing the takeover table from **guessing which cases are Cube by name**.

4. Output

   A table with legacy cases as rows: `case → {takeover / fallback(first diagnostic) / hard-failure}`.
   This table is the acceptance instrument for every later item of this design and the measurement tool of Functional Requirement 4's to-confirm item.

   **The gauge**: `autofuse/mlir/test/probe/legacy_takeover_table.sh` (same directory and nature as `af-capability-probe` —
   asserts nothing, hooks no `check-*` target). In strict mode it runs legacy's
   `*_codegen` stage case by case, collecting each case into one row by the `AF_MLIR_STRICT` labels, with four states:
   `takeover` / `fallback` / `hard-failure` / `out-of-scope`, plus a `no-mlir-call` bucket specifically for
   **status-unknown** rows (the case never called codegen, or the binary was not built) — the acceptance criteria require this bucket to be 0,
   so it must be listed separately rather than mixed into `fallback`.

   When one case contains multiple graphs, take the **worst** cell: if any graph is not taken over, the case is not a takeover.

   **Prerequisites and two known stance limits** (both written in the script header; read before reading the table):

   - Running it requires first configuring the build into the legacy ST tier
     (`bash scripts/test/run_autofuse_test.sh -s -m backend --enable-mlir -j 6`),
     **which overwrites the tier configuration `mlir-test.sh` uses** (MLIR's own test targets configure with `cmake -U RUN_TEST`;
     the two tiers are mutually exclusive); after measuring, delete `build/CMakeCache.txt` to restore. The script does not reconfigure for you; it does "build + run + collect" on the configured directory.
   - **The entry is TF, not inductor.** Legacy's `*_codegen` cases go through `Codegen::Generate`
     (`MlirCallerScene::kTensorFlow`). The scene bit reaches ATT (`is_inductor_scene`), and ATT sits inside the candidate-preparation gate — so **the inductor-versus-TF difference at `gate=candidate-preparation` is
     unmeasurable by this table**; the other gates (bridge, capability, pattern, artifact assembly) are scene-independent. Aligning this stance needs an inductor-entry switch added to legacy's case template, belonging to Functional Requirement 7.
   - **The reg side was once unmeasurable; now unlocked (2026-10-17)**: `autofuse/tests/v35/st/optimize/runtime_stub.h`'s
     `RuntimeStubV2` overrides `rtGetSocVersion` (`"Ascend910_9591"`) and `rtGetSocSpec`
     (NpuArch 3510) but **not `aclrtGetSocName`**, so it inherits the base class's `"Ascend910B1"`.
     Legacy reads only NpuArch so it never mattered, but MLIR's `ResolveSocVersion` reads exactly
     `aclrtGetSocName` — with the case's `CodegenOptions{}` soc_version empty, MLIR queries TargetProfile by the **mem-side**
     Ascend910B1 against a reg-base scheduling artifact. **The 169 lines measured that way report no errors and
     look like a normal table, but every row is computed against the wrong target**, so that round measured only the mem side.
     **The unlock**: add an `aclrtGetSocName` override to `RuntimeStubV2` returning `Ascend950PR_9599`
     (that ini's `NpuArch=3510` matches the arch the same stub's `rtGetSocSpec` answers; the value matches
     `mlir/test/e2e/cpu/AddCpuCase.cmake`'s `reg_base` branch). **`rtGetSocVersion` was not touched** —
     that `"Ascend910_9591"` indeed has no corresponding ini under `platform_config/` (that side has `Ascend950DT_9591`), but legacy reads it, and changing it would move legacy's platform routing.
     **The blast radius was measured**: 178 files use this stub, and two v35 matmul cases carry it via
     `codegen/codegen_tiling_cube.cpp:461` into `compile_info.soc_version` and then into generated
     tiling text. With MLIR off, the full v35 backend ST ran once: **147 + 146 all green**,
     with both matmul cases' codegen and e2e stages Passed.

   **The mem side's first measurement (2026-10-17, 38 `*_codegen` cases)**:

   | Status | Count | Note |
   |---|---|---|
   | `takeover` | 13 | MLIR-emitted artifacts |
   | `hard-failure` | 21 | Blocked, with `shortfall=no` |
   | `out-of-scope` | 1 | `inductor_matmul_elemwise`, `gate=cube-fusion` |
   | `no-hook-call` | 3 | The hook point was never called, attributed one by one (below) |

   Gate distribution: `candidate-preparation` 14, `lowering` 7, `cube-fusion` 1, `none` 13.

   **Two substantive conclusions from this measurement**:

   1. **Those 21 rows are red today in the default tier (`AF_ENABLE_MLIR_CODEGEN=1`) too, not silent fallbacks.**
      Measured on three cells (`compare_test` / `concat_all_aligned_test` / `sub_abs_test`), unrelated to strict mode —
      when `shortfall=no`, `classify()` returns `kFailed` in both tiers.
      That is, **the premise "graphs MLIR cannot take fall back silently" does not hold for the mem-side legacy suite**:
      they are hard failures.
      Of them, 14 rows stop at `candidate-preparation`, and **that gate has no "capability shortfall" vocabulary** —
      `PlanSelector.cpp:99` treats candidate enumeration failure as "broken" across the board. Yet concat / topn / reduce /
      int64 comparison graphs' node types were never modeled by MLIR, and they should take the capability-shortfall route.
      So the repo's convention (**rejection may only happen at the capability layer**) is broken on the non-elementwise families:
      **the first gate is plan selection, and it cannot answer "unsupported", only "broken".**
      This is the other half of the same problem class as F-1's `DRIFT`, but larger: F-1 is 4 cells, this is 14.
      **This section does not fix it** (fixing means changing PlanSelector's failure classification, beyond strict mode's scope); tracked.
   2. **The 3 `no-hook-call` rows are attributed, none broken**: `conv2d_elemwise_test` and
      `matmul_elemwise_test` call `TilingLib::Generate`, and `pgo_add_abs_test` calls
      `GenerateKernel` / `GenerateTilingData` / `GenerateTiling` directly — the hooks exist only at `Codegen::Generate`
      and `Codegen::GenerateForInductor`, exactly the known limitation recorded in the 2026-08-26 launch design
      (the four Handle functions of `pyautofuse.cpp` also bypass this way). So this bucket is not "status unknown",
      but the gauge cannot separate it from "binary not built", **so every row needs one manual attribution**, as the footnote requires.

   **One measurement mistake, recorded here**: the first version used `ctest --output-on-failure`, which prints
   output **only when a case fails** — cases that "took over and thus went green" yielded no labels at all, and 17 rows were recorded as never entering MLIR, even `add_abs_test`
   (the UT's own fixture) was among them. The criterion: a table with 0 takeovers must be a measurement mistake. Changed to `-V`.

   **The reg side's first measurement (2026-10-17, 200 `*_codegen_v2` cases)**:

   | Status | Count | Note |
   |---|---|---|
   | `takeover` | **3** | `load_leaky_relu` / `load_tanh` / `remainder_int32` |
   | `fallback` | **116** | Clean fallback: 107 "the bridge does not know this node type" + 9 "no implementation at the capability layer" |
   | `hard-failure` | 79 | 55 at `candidate-preparation`, 24 at `lowering` |
   | `out-of-scope` | 2 | `gate=cube-fusion` |

   Unknown 0, missing-binary 0. Gate distribution: `lowering` 140, `candidate-preparation` 55,
   `cube-fusion` 2, `none` 3.

   **Compared with the mem side, the two sides' failure shapes differ completely**: mem side 0 clean fallbacks and 21 hard failures;
   reg side 116 clean fallbacks and 79 hard failures. The reason is that on the reg side most graphs are stopped at the
   **bridge layer** by "this node type is unmodeled" (carrying the capability-shortfall mark, hence fallback), while mem-side node types are mostly known,
   failing only at deeper gates. **This difference shows F-4 is not "all graphs hard-fail"; it appears only in the cluster where
   "the bridge knows the node type but plan selection cannot enumerate candidates".**

   **The number Functional Requirement 4 wants (VF's share)**:

   Of `fallback`'s 107 rows, by node type, **`VectorFunc` takes 17 cells**, the largest single bucket
   (followed by `IndirectLoad` 8, `Gather` 3, `Transpose` / `Floor` 2 each, the rest 1 each).
   **17 / 200 = 8.5%, and that is a lower bound** — it counts "VF is the first thing that stopped this graph"; graphs containing VF but
   blocked earlier by other gaps are not included.

   Per this design's Functional Requirement 4's original words ("if VF hits only a tiny few graphs, A as a transition is acceptable"):
   8.5% is not tiny, but is far from "basically none of A5's multi-node graphs go through MLIR" — that judgment was inferred from
   "any two-plus adjacent common elementwise nodes get fused" and did not materialize into case counts.
   **There are two candidate causes, to be separated before choosing**: are these 200 cases mostly single-op graphs (below
   `kMinVfNodesNum = 2`), or are multi-node graphs blocked by earlier gaps so VF never gets its turn?
   The former means VF is really only a moderate gap; the latter means this number will still grow. **How to tell**: count over the 169 case directories whether the scheduling artifacts contain `VectorFunc` nodes and compare with these 17 cells — the difference is the "contains VF but blocked earlier" ones.
   That step belongs to Functional Requirement 4's measurement and is not yet done.

   **The instrumentation that turns red** (`test/ut/bridge/CodegenOrchestrationTest.cpp`):

   | Case | What it pins |
   |---|---|
   | `StrictValueIsTheOnlySpellingThatEnablesStrictMode` | The value whitelist, half of it counterexamples |
   | `StrictModeTurnsCapabilityShortfallIntoFailure` | Same graph, same instrumentation; default falls back, strict turns red |
   | `StrictModeStillFallsBackForCubeFusion` | The Cube gate is not tightened even in strict mode |
   | `StrictModeKeepsHardFailureFailing` | Strict mode only upgrades fallback, never downgrades failure |
   | `StrictModeLabelsTheGateThatStoppedTheGraph` | Four cells pin `gate=` and `shortfall=` cell by cell, requiring the label to be **exactly one line** |
   | `DefaultModeEmitsNoGateLabel` | The default tier outputs not one extra byte |

   Mutation verification: short-circuit that `if (strict)` in `classify()`, rebuild —
   **only `StrictModeTurnsCapabilityShortfallIntoFailure` turns red**, the other three stay green — showing those cells are
   mutually independent criteria, not the same thing written four times. The gate-attribution cell's "exactly one line" specifically guards against
   "a wrong insertion point turning no existing case red, only moving one takeover-table row into another bucket".

## Functional Requirement 3: Element-Type Completion (Breadth-First)

1. Introduction

   Per the 2026-10-16 decision, go **breadth-first**: dtype first, then ops.

   Today AFIR's supply table has only 6 bits — `kF16` / `kF32` / `kI16` / `kI32` / `kUI8` / `kUI16`
   (`Implementations/ElementwiseApiFamily.h:72`). **What legacy accepts but we do not model:
   bf16 / i8 / i64 / ui32 / ui64 / bool.**

   One claim scattered in comments needs correcting: "AFIR does not model bf16 at all" is **inaccurate**. The Bridge can build it
   (`ScheduleToAfir.cpp:52` emits `"bfloat16"`, `AfirBuilder.cpp:171` parses it into `BFloat16Type`, and
   `ElementByteWidth` has a bf16 row). What really blocks is the two supply-table layers: the ODS `defvar`s
   (e.g. `Elementwise.td:628`'s `AFIR_AddElementTypes = [I16, I32, F16, F32]`) and those 6 bits above.

2. Input

   Each op's two sides' element-type sets actually accepted by the AscendC headers. **The headers are authoritative, not legacy's registries**;
   when they disagree, narrow by the headers and write the difference at the registration site.

3. Processing

   **Collect the source of truth first, then add bits** — the order cannot be reversed:

   - **Step one (L-18 item 1)**: today one op's dtype facts are written 3~4 times — the ODS `defvar`,
     the ODS `logicalResultElementType`, the conversion registration's bitmask (one per side), and
     `Ops/Cast.cpp`'s table. Of these, **the ODS copy can be derived mechanically as the union of conversion's two copies**
     ("whether AFIR can express it" = the union of the two sides' "can it supply it"); today it is hand-written a third time.
     Collect it into one machine-readable source of truth + one gate, or the next step is 47 ops × 3 hand edits each, with errors that never turn red.
   - **Step two**: add `kBF16`, opening the bit op by op after checking the headers; then handle
     i8 / i64 / ui32 / ui64 / bool the same way.
   - bool needs separate explanation: legacy's `DT_BOOL` is mostly carried as `uint8_t` on the AscendC side;
     before wiring, confirm whether it is the same bit as `kUI8`; **if not, do not merge them**.

4. Output

   - Of the 83 gap ops, **35 need bf16 and 43 need at least one dtype unmodeled today**; after this step,
     Functional Requirement 5's workable surface grows from 31 (f32-only) to all 83.
   - In A5's legacy suite, **40 / 169 case directories have bf16 in their names**, going from "cannot build a single graph"
     to "can start being wired".

## Functional Requirement 4: VectorFunc — A5's Secondary Fusion, Currently Zero Coverage

1. Introduction

   **This is the largest structural gap newly identified by this design**, untouched by all four upstream documents.

   A5's scheduling performs a **secondary fusion** during buffer allocation: adjacent nodes in the fused subgraph that support reg-base
   are clustered again into a small subgraph, replaced by a `VectorFunc` node whose body is a **nested AscGraph**
   (with its own Data / Load / Store / Output), and codegen emits an independent
   `inline __simd_vf__ void <name>(__local_mem__ T *...)` function for it, looping element-wise by `GetVecLen()`
   inside, with the kernel body just calling it.

   Landing points:

   - The partitioner `autofuse/v35/optimize/partition/vector_func_partitioner.cpp` (1711 lines),
     driven by `PlatformV2::PartitionSubFunctions`, called at
     `autofuse/optimize/buffer_allocate/buf_que_allocator.cpp:912` — **unconditionally for every impl graph**;
   - Emission `autofuse/v35/codegen/vec_func_call/vec_func_call.cpp` (734 lines),
     whose artifact carries the `#if defined(__DAV_C310__) || ...` architecture gate;
   - The node type is registered as `VectorFunc` in `ascir_builtin_ops_v2.cpp`.

   **Trigger condition (confirmed by code reading)**: adjacent all-VF-capable node count ≥ `kMinVfNodesNum = 2`
   (`vector_func_partitioner.cpp:31`; single-node `Arange` is an exception). VF-capable is decided by
   `AscIrCodegen::IsVectorFunctionSupported`, with the base class defaulting `false`
   (`ascir_registry.h:145`); 22 impls in v2 override it, and **the unconditionally-true ones are exactly the most common batch**:
   `Abs` `Exp` `Ln` `Sqrt` `Rsqrt` `Neg` `Relu` `Add` `Sub` `Mul` `Div` `TrueDiv`
   `Maximum` `Minimum` `Where` `LeakyRelu`, plus `Cast` / `Compare` / `Broadcast` /
   `Arange` / `BitwiseNot` / `IndirectLoad` with conditions.

   **So today's actual consequence**: on A5, any graph with two-plus adjacent common elementwise nodes has `VectorFunc` in its
   scheduling artifacts; the Bridge does not know the type and reports `UnsupportedOperation` at `ScheduleToAfir.cpp:1087`,
   falling back to legacy whole. That is — **on A5, multi-node graphs made of the 43 ops we already wired
   mostly never go through MLIR**, while single-op graphs do.

   One important positive conclusion: **the 34 SIMT transcendental functions do not participate in VF** (none overrides
   `IsVectorFunctionSupported` except `Rsqrt`; default false), so Functional Requirement 5's benefit **will not be eaten by VF**.
   The two are orthogonal.

2. Input

   A `FusedScheduledResult` carrying `VectorFunc` nodes: the node's own input / output anchors, plus the subgraph hanging
   beneath it (every node inside has its own `sched` and view attributes).

3. Processing

   This stage **does evaluation and measurement only, no implementation**. The implementation design is at
   `docs/development/2026-10-18-afir-vector-func-implementation-design.md` (out 2026-10-18).
   That document revised the size estimate here **down one grade**: the register-level ops, types, emission, and `vec_scope` /
   `vf_for` **already exist** in the vendored PyAsc (`api/ascendc`), and the tile-level → register-level lowering also exists in
   upstream `experimental/asctile`'s `AscVF`, so what is new is "one AFIR region op + the four
   materialization passes' boundaries + one mechanical replacement + one porting and capability decision", not building a layer from zero.

   The two things this stage must produce:

   - **Measurement (completed, 2026-10-17; conclusions in item 4 of this section)**: the original plan was "use strict mode to count the cases falling back because of
     `VectorFunc`", but **measured, that stance cannot answer this question** — strict mode reports only the first gate that stopped the
     graph, and in graphs containing VF but blocked earlier by other gaps, VF never appears. So it changed to counting the scheduling artifacts themselves:
     turning MLIR off so all 200 cases walk legacy, and counting each one's generated `__simd_vf__` functions
     (`test/probe/vf_node_census.sh`). The probe side added the `vf=<a>/<b>` column per the original plan.
   - **The boundary of the two candidate routes**, for the implementation stage's selection:

     | Route | Approach | Cost | Risk |
     |---|---|---|---|
     | A　flatten | The Bridge flattens the VF subgraph into ordinary afir nodes, emitting reg APIs per node | No new IR structures; reuses all existing implementations | **Gives up VF's benefit** (intermediate results stay in registers instead of UB), not verbatim identical to legacy's artifact, possible performance regression; UB usage grows and may hit tiling |
     | B　model | Build a new region-carrying `afir.vector_func`, lowered into `__simd_vf__` functions | New op + nested bridge + new emitter + tiling integration | Large workload; the relation between the `__DAV_C310__` architecture gate and the CPU simulator needs pre-verification |

     **Initial leaning: B**, because A changes the performance characteristics yet still cannot answer "equivalent to legacy" — and this design's
     acceptance criterion is "whatever legacy can run, we can run"; once A makes some graphs fail tiling from UB growth,
     it cannot even hold the functional goal. **But selection is undecided until the measurement is out**: if VF hits only a tiny few graphs,
     A as a transition is acceptable.

     **Selection settled 2026-10-18: B.** The measurement gives a 55% hit surface, so A's premise (hits only a tiny few graphs)
     does not hold; moreover the implementation design's code reading found A is not just a performance problem — **VF's intermediate results have no UB allocation at all**,
     and after flattening every intermediate result needs a UB block, while the UB budget is set by legacy's buffer allocation and ATT with MLIR only reading
     `tiling.q*_size`, so A either overflows UB or must redo allocation, the latter crossing "Schedule untouched".
     The reasons and B's two emission forms (in-place `__VEC_SCOPE__` / outlined `__simd_vf__`) are in the implementation design.

4. Output (**measurement completed, 2026-10-17**)

   Two gauges with complementary stances, neither asserting anything:

   - `test/probe/vf_node_census.sh`: turns MLIR off, lets the reg side's 200 cases all walk legacy, and counts each one's
     generated `__simd_vf__` functions. It answers "**does scheduling fuse VF at all**", independent of any
     gate on the MLIR side — exactly the wanted property. Artifact:
     `docs/development/2026-10-17-vf-node-census-reg.txt`.
   - `test/probe/af-capability-probe` gains a column `vf=<impl graph count with VF>/<total impl graphs>`,
     applied to the cascade slices' 112 cells.

   **Of the reg side's 200 cases, 110 (55%) have `VectorFunc` in their scheduling artifacts**, while only 17 cells record VF as the
   primary cause on the takeover table. Crossed with the takeover table (the gauge's own `-t` cross table):

   | Takeover-table status | With VF | Without VF |
   |---|---|---|
   | `takeover` | 0 | 3 |
   | `fallback`, primary cause exactly VF | 17 | — |
   | `fallback`, another primary cause | 34 | 65 |
   | `hard-failure` | 58 | 21 |
   | `out-of-scope` (Cube) | 1 | 1 |
   | Subtotal | **110** | 90 |

   The `takeover` column's 0 / 3 is a self-consistency check: the bridge must reject on seeing `VectorFunc`, so taken-over cells
   cannot contain VF. A non-0 measurement would mean the two tables were not from the same round.

   **Of the two candidate causes, (a) is overturned.** It is not "these 200 cases are mostly single-op graphs below
   `kMinVfNodesNum = 2`" — 110 / 200 passed that threshold. What holds is (b): VF is a necessary condition over a large
   surface, but other gates sit upstream of it, so the takeover table records those cells under other causes.

   **So the 17 number's direction must be read in reverse.** It is not the lower bound of "how much VF blocks" but the count of
   "**only VF missing**" cells — the **upper bound** of what wiring VF alone unlocks now (the next gap may still surface behind these 17).
   The count of "VF is a necessary condition" is 110. Use the two numbers separately:

   - **Scheduling looks at 110**: without VF, this 55% never gets in; adding ops and dtypes wins back not one cell;
   - **Delivery looks at 17**: wiring VF alone unlocks only 8.5% now.

   Overlap with the other items (crossed from the same table, by gate):

   | Gate | With VF | Without VF |
   |---|---|---|
   | `candidate-preparation` (i.e. F-4) | 48 | 7 |
   | `lowering` (node types / dtype / no implementation) | 61 | 79 |
   | `none` (taken over) | 0 | 3 |
   | `cube-fusion` | 1 | 1 |

   **The 48 cells move only when both F-4 and VF are fixed**; fixing F-4 alone unlocks at most 7 cells. Of these 48, **44 are the
   `indirect_load_*` family** (`IndirectLoad` is one of the conditionally VF-capable ones), and the remaining 4 are
   `binary_api_scalar` / `floordiv_mul_le_select` / `load_compare_cast_sum_store` /
   `ub_scalar_brc_abs_add` — that is, the F-4 × VF intersection **is not ordinary elementwise but the IndirectLoad
   family**, and that family itself still lacks `IndirectLoad`'s bridge modeling (8 other cells cite it as the primary cause on the takeover table).
   That is the answer to the FR 4 vs FR 5 ordering: **FR 5 (op completion)'s benefit lands in the 90 VF-free cells, orthogonal to VF, and can go first**; VF itself
   unlocks nothing big unless F-4 is solved together.

   Two new pieces of evidence for the selection (route A / B). **This stage does not set the selection; the selection is already B in the implementation design**
   (`2026-10-18-afir-vector-func-implementation-design.md`, which adds one more hard reason rejecting A:
   VF's intermediate results have no UB allocation, and flattening would need allocation and tiling redone):

   - The hit surface is 55%, not "a tiny few graphs". By item 3 above's own criterion ("if VF hits only a tiny few graphs,
     A as a transition is acceptable"), **A's premise does not hold**.
   - Route B's listed to-verify risk (the relation between the `__DAV_C310__` architecture gate and the CPU simulator) **measures as non-existent**:
     the reg-side CPU E2E targets compile with `-D__DAV_C310__ -D__NPU_ARCH__=3510` (see
     `backend_e2e_v2/<case>/CMakeFiles/<case>_e2e_v2.dir/flags.make`), and a VF-containing
     legacy kernel (`add_abs_test_e2e_v2`, three shapes) passes numerically on the CPU simulator.
     That is, the `__simd_vf__` form is verifiable within the existing CPU E2E framework, no board needed.

   The VF labels of the cascade slices' 112 cells (`--reg-base --topo`):

   | Cells | Conclusion |
   |---|---|
   | T5 / T5c / T5d / T5e, 10 each, 40 total | All `vf=a/a` (no candidate template without VF), and the rejection reason is exactly `VectorFunc` — the diamond's three ops (`abs` / `neg` / `add`) meet the threshold |
   | T1 / T4 / T7, 10 total | `vf=0`, rejection reason `afir.nddma` — **VF is not upstream of them; that reason is real** |
   | 4 cells (T3 at `[8,1] -> [8,128]` etc.) | `vf>0` but the verdict is still ok: some candidate template has VF, and plan selection picked the one without |
   | The other 58 | `vf=0` and ok |

   The mem side's same 112 cells are all `vf=0/b`, consistent with "V1 produces no `VectorFunc`" — a built-in control group.

   **This rewrites the cascade slices' reading**: the three controls T5c / T5d / T5e "all ten cells pass" is a **mem-side** fact
   (see Functional Requirement 6 and that comment in the probe); on the reg side they are all stopped by VF. So the conclusion "the diamond itself is fine and the criterion is whether the fork point is single-input single-output" holds only on the mem side; on the reg side the diamond's criterion is unmeasurable today,
   because VF stops it first.

## Functional Requirement 5: Op Completion (A5 Short 83)

1. Introduction

   Diffing legacy's two `REG_ASC_IR` registries' `ComputeType::kComputeElewise` ops against the bridge
   whitelist's 47 (`BridgeOperationRegistryTest.cpp:79`) yields the whole op-axis gap.

2. Input

   `autofuse/ascir/generator/ascir_builtin_ops_v1.cpp` (mem side, 48 elementwise) and
   `autofuse/v35/ascir/generator/ascir_builtin_ops_v2.cpp` (the reg side declaring 86 more).

3. Processing

   **A2 / A3: 43 of 48 covered, short 5**, and none of the 5 is a simple vector op —

   | Op | Why not completed |
   |---|---|
   | `MaskedFill` | Deliberately deleted: `MaskedFillInputReorderPass` rewrites it into `Select` before scheduling, so the bridge never sees the type |
   | `Pad` | A layout-transformation family (same family as `RemovePad`), not elementwise, separate line |
   | `FlashSoftmax` | A composite op with reduce semantics |
   | `Nop` | A no-op |
   | `VectorFunc` | See Functional Requirement 4; V1 platforms produce none |

   **Conclusion: A2/A3's op surface is already complete. What remains on that side is all dtype, shape, and topology, not op wiring.**

   **A5: short 83**, decomposed by form (machine-counted, 2026-10-16):

   | Cut | Distribution |
   |---|---|
   | In / out | 1-in-1-out **58**, 2-in-1-out **21**, 3-in-1-out 1 (`Fma`), 0-in-1-out 1 (`Arange`), 1-in-2-out 1 (`Frexp`), special 1 (`VectorFunc`) |
   | Mechanism | Via `SimtFloatUnaryAscIrCodegenImplV2` **34**; the other 48 via the general `AscIrCodegenV2` |
   | dtype | f32-only **31**; need bf16 35; need at least one unmodeled dtype 43 |

   **The 34 SIMT unary ops are the "no new mechanism" kind**: 1 in 1 out, `ComputeType::kComputeElewise`,
   **no tmp buffer** (`CalcTmpBufSize` returns `CalcVoidTmpSizeV2`), with the complexity all inside the AscendC headers
   (`bessel_j0.h` 170 lines, `zeta.h` 645 lines); what MLIR must emit is one `XxxExtend` call plus
   2~3 leading headers. And this mechanism **is already verified** — `Erf` / `Tanh` / `Rsqrt` sit on the same base class,
   all three wired. The per-op cost is L-19's measured magnitude: 40~130 lines of product code, about 330 lines of tests.

   Scheduling suggestion: the 31 f32-only ones can be wired before dtype (not touching the common mechanism); the rest after
   Functional Requirement 3 lands. The three special forms are adjudicated separately —

   - `Frexp` (1 in **2 out**): AFIR's destination-style has one result today, needing multi-output support. **Not this stage**; tracked.
   - `Arange` (0 in 1 out): an input-free generator with no source tile; also entangled with VF's `Arange` single-node exception. **Not this stage**; tracked.
   - `VectorFunc`: see Functional Requirement 4.

4. Output

   The bridge whitelist grows from 47 to 47 + N, with each growth also updating
   `BridgeOperationRegistryTest`'s hard-coded count and name list — **those two spots are deliberately required to be hand-edited**
   (growth must be one reviewed change); kept.

## Functional Requirement 6: The Remaining Shape / Layout Boundaries

1. Introduction

   Axis 4's three items all already have minimal reproductions; no further probing needed.

2. Input / Processing / Output (item by item)

   **F-1　One capability / pattern drift (priority; it is a broken invariant)**

   - Symptom: all 4 `DRIFT`s hit `[8,1] → [8,128]` (form B, tail axis aligned), f32 / f16 twice each:
     the capability layer said supported, and only the pattern failed. The repo's convention is that rejection may only happen at the capability layer.
   - Landing point: how the elementwise / `Cast` patterns treat "the source is an on-chip tensor decomposed from two window segments".
   - Criterion: both sides' `DRIFT` and `kFailed` buckets of `af-capability-probe` stay 0.

   *Progress (2026-10-26)*: **does not reproduce; this item is struck out.** The `DRIFT` bucket is 0 (`failed to legalize` zero hits),
   and that bucket is still implemented in the probe (`CapabilityBoundaryProbe.cpp:214`), so the 0 is a real 0, not an unprobed one; the four cells the document named (`[8,1] → [8,128]`'s f32 / f16) are `ok` in every scenario T0~T7.
   Which change closed it was not attributed one by one — `9453c9eda` fixed one `failed to legalize`, but its self-described
   form is "a dynamic-shape 1D graph", not the same as these four cells; locating it needs a bisect, not worth it.

   **The criterion's other half (`kFailed` stays 0) was not met, and is unrelated to F-1**: measured, of 126 cells
   **120 are `afir.broadcast`'s ODS type domain lacking BF16** (`Broadcast.td:23`'s
   `AFIR_BroadcastElementTypes` missing the BF16 bit), 5 are `afir.cast` not supporting bf16 → f16,
   and 1 the rest. That is the dtype axis's business (Functional Requirement 3): bf16's gate opening only opened the elementwise side.
   This criterion mixes F-1 with the whole dtype axis into one number and should be split — F-1 looks only at `DRIFT`.

   **Do not just add a bit to the defvar for those 120 cells**: the ODS type domain is by convention the union of the two conversion sides' "can it supply it";
   first check whether broadcast's implementations can actually supply bf16.

   *Progress (2026-10-26)*: **checked — it can; the bit is opened and the 120 hard failures cleared to zero.** Checking the headers tier by tier (**the headers authoritative, not legacy's registries**), three of this op's four implementations can supply bf16:

   | Implementation | The call emitted | bf16 | Basis |
   |---|---|---|---|
   | `broadcast.tensor.extend_reg_base` | `BroadcastExtend` | **Yes** | `v35/ascendc/api_regbase/broadcast_extend_impl.h:260`'s `static_assert(SupportBytes<T, 1, 2, 4, 8>())` checks only byte width |
   | `broadcast.tensor.duplicate` / `_reg_base` | `AscendC::Duplicate` | **Yes** | Both `dav_c220` and `dav_3510`'s `kernel_operator_vec_duplicate_impl.h` list `bfloat16_t` in `SupportType` |
   | `broadcast.tensor.segmented` | `broadcast.h`'s wrapper `Broadcast` | **Yes (corrected)** | The old dispatch chain the "no" judgment cited was rewritten by `de183a1f` (feat: Broadcast ASCIR opens DT_BF16 support): today's `ascendc/api/broadcast.h` `SupportType<T, int16_t, uint16_t, half, float, bfloat16_t, int32_t, uint32_t>` routes to `BroadcastCommon`, with bf16 inside and no longer reaching `ASSERT(false)` |

   So the ODS's `AFIR_BroadcastElementTypes` and `kExtendElementTypes` each open a bit; the mem segmented tier does not open,
   so **its bf16 broadcast answers unsupported at the capability layer and the whole graph falls back cleanly**, instead of failing at the verifier.
   The constant-source two tiers also stay closed this time — that tier's criterion for which kinds to accept is "who legacy's unqualified `Duplicate` binds to"
   (`ui8` was already narrowed once for this, see `kKnownNarrower`), needing a separate check; **tracked**.

   **Two claims in the original table need correcting.** First, the line on `Broadcast.td` saying "no BF16, and not an omission" read `REG_ASC_IR`'s
   **declaration**, not the AscendC header; the two disagree on this op. Second, the gate
   `ElementTypeMatrixTest`'s criterion two (**ODS ⊆ the union of legacy's two columns**) implicitly assumes "legacy's declaration = the set the header can supply", which does not hold on this op. Criterion two therefore gains an exception snapshot
   `kOdsWiderThanLegacy`: pinning the extra bits dead, **plus one more check — every bit pinned there must have an implementation actually registered with it**. Criterion two's target, "ODS accepts, nobody supplies, falls back for nothing", thus still holds, and both were mutation-verified (deleting the snapshot row / withdrawing the registered bit each turns red as expected).

   *Measured (probe, 2026-10-26, one pass per side locally)*:

   | Side | FAILED | ok | unsupported | DRIFT |
   |---|---|---|---|---|
   | mem (Ascend910B1) | 126 → **5** | 358 → 358 | 191 → 312 | 0 → 0 |
   | reg (Ascend950PR_9599) | 118 → **75** | 200 → **210** | 355 → 388 | 0 → 0 |

   The mem side's remaining 5 cells are all `afir.cast` not supporting bf16 → f16, another criterion. The reg side's remaining 70 cells are **another
   gap**: all bf16 with **not a single diagnostic**, and 70 cells both before and after the change — unrelated to the ODS item, shaped like the
   `candidate-preparation` class (same family as Functional Requirement 6's F-4). The reg side's newly passing 6 broadcast cells are all `inner=normal`; the `inner=brc` cluster remains in those 70.

   **The benefit is only on the probe side; 0 cells on the takeover table — measured, not inferred.** In the two 2026-10-26 takeover tables,
   rows carrying this diagnostic were already 0 (`grep 'afir.broadcast'` hits 0 in both tables), and what this change really must verify is the other side: **after opening one bit, graphs build one layer deeper and may hit other hard failures** (when VF's gate opened, the reg side's hard failures measured 79 → 89, see Functional Requirement 4). So the takeover table must be measured before and after.

   The reg side's full 200 cells measured (2026-10-26, remote AF_MLIR_0814, `-j 40`, in the isolated worktree
   `/mnt/workspace/agent/claude/brc-bf16-wt`, with the baseline at **6a525700** —
   the same baseline as `2026-10-26-legacy-takeover-table-reg-full200.txt`, so this one change is the only difference and the baseline need not re-run):

   | | takeover | fallback | hard-failure | out-of-scope |
   |---|---|---|---|---|
   | Baseline 6a525700 | 63 | 69 | 66 | 2 |
   | + this change | 63 | 69 | 66 | 2 |

   The gate distribution is likewise identical item by item (`candidate-preparation` 55, `cube-fusion` 2, `lowering` 80,
   `none` 63). **Line-by-line over the 200 cells, even the primary-cause diagnostic column is identical** (differing only in trailing whitespace).

   The mem side's 38 cells were also measured, but **not compared against the published mem table** —
   `2026-10-26-legacy-takeover-table-mem-f4.txt`'s baseline is `cc7d56b2` (after F-4), not the same as this
   worktree's `6a525700`. Instead both a before and after measurement were taken in the same worktree, differing only by this one patch:

   | | takeover | fallback | hard-failure | no-hook-call | out-of-scope |
   |---|---|---|---|---|---|
   | Baseline 6a525700 | 13 | 1 | 20 | 3 | 1 |
   | + this change | 13 | 1 | 20 | 3 | 1 |

   Likewise 38 cells line-by-line identical (including the primary-cause diagnostic column). Along the way this was a stance cross-check: these five numbers equal that mem table's
   **"before F-4"** column one by one, confirming `6a525700` is exactly the pre-F-4 baseline and the gauge side is wired correctly.

   So this change has neither benefit nor cost, and no new input graphs to port into `LegacyGraphGuardSt`.
   A separate numerical-guard case: `test/e2e/cpu/cases/load_broadcast_bf16_reg_base_store`, reg platform,
   two shapes (a 256B-aligned tail axis and a 10B padded one), bit-for-bit comparison, output pre-filled with a sentinel, and the generated code pinned to
   `BroadcastExtend<bfloat16_t,`.

   **F-2　Unaligned tail axis (the mem side's largest single blocker)**

   - Symptom: broadcast shapes whose tail axis is under 32B report unsupported (f16's `[1,8] → [128,8]` tail axis 16B,
     `[1,5] → [33,5]` tail axis 20B).
   - Handling: requires changing the API form, not adjusting the criterion. Opening the criterion will not compile one more graph (measured in the C-2 round).
   - Note: `Broadcast`'s 32B tail-axis alignment is a **correctness invariant**; violating it silently computes wrong.
     After opening this gate, numerics must be verified, with the output buffer filled with a sentinel rather than 0.

   **F-3　The innermost axis is a broadcast axis (the only blocker on aligned shapes)**

   - Symptom: 28 / 28 all report unsupported.
   - Relation to F-2: after F-2 closes, F-3's profile changes — **do F-2 first, then re-measure F-3**.

   *Progress (2026-10-26)*: **both F-2 and F-3 need correcting, and they are not two items but one.** Re-measured the mem-side
   broadcast sweep (4 non-bf16 dtypes, the 380 of 475 cells), cut by the true criterion — the criterion is **whether the row pitch equals the row length**
   (i.e. whether the tail axis's byte count is a multiple of 32B), not the document's original "tail axis under 32B":

   | | Innermost is a broadcast axis | Innermost is not a broadcast axis |
   |---|---|---|
   | Row pitch ≠ row length | 119 unsup / 17 ok | **164 ok / 0 unsup** |
   | Row pitch == row length | 28 unsup / 52 ok | **50 ok / 0 unsup** |

   **Form A (innermost not a broadcast axis), all 214 cells pass, aligned or not** — after the `afir-broadcast-tail-pitch.mlir`
   round brought the row pitch in, "unaligned tail axis" as an independent blocker **no longer exists**. "28 / 28 all report
   unsupported" equally does not hold: the cells with the innermost as broadcast axis and row pitch equal to row length have 52 that are ok.

   The 147 unsupported cells were attributed cell by cell by primary cause (temporarily inserting a counter at each of `classifySegments`' nine
   exits and the capability layer's fifteen exits, with exit conservation: `S0_entry 740 = S1_constant_source 222 + E0_entry 518`,
   `E0_entry 518 = E8 42 + supported 476`, `Q14 264 = S1 222 + E8 42`; `S2_collapse_failed` and
   `Q09`/`Q10` never walked once), then E8's entry was made a primary cause with an `error:` prefix, so each cell is readable:

   | Cluster | Count | True criterion | Assignment |
   |---|---|---|---|
   | **E8**: `row pitch ≠ row length && the innermost segment is a broadcast segment` | **30** | `classifySegments`'s `if (shape.broadcastIsInner) return failure();` | **F-2 and F-3's only real blocker** |
   | ui8 stuck on `afir.broadcast` | 51 | `kDuplicateElementTypes` lacks ui8 | The known narrow dtype difference (`kKnownNarrower` snapshot), not a shape issue |
   | Stuck on `afir.load` | 66 | The Load side's lowering (tiles whose source tail axis is 1) | **New gap**, not F-2 / F-3 |

   30 + 51 + 66 = 147, the three clusters disjoint. So on this line **only E8's 30 cells need work**; the other 117
   would not change by a single word of broadcast work.

   *Landing point (2026-10-26, to be implemented)*: form A's padded approach is **replacing `dst_k` with the row pitch** — in the wrapper's
   `BroadcastFirstDim`, `dst_k` doubles as both row length and row pitch, so swapping one number fixes it
   (the `if (shape_.pitch) inner = *pitch;` section in `SegmentedBroadcastEmitter`). Form B takes
   `BroadcastCommon`'s other branch (`ascendc/api/broadcast.h:304`), where `dst_k` does not double as this,
   so the same trick does not hold — that is what that comment means by "what the two sides must match is another pair of numbers".

   But in that branch **the row pitch is always a whole 32B tier** (the definition of padding), so
   `AscendC::Broadcast<T, 2, 1>(dst, src, {dst_m, pitch}, {src_m, 1})`'s alignment premise is naturally satisfied, and
   the wrapper's shape requirements on both sides fall only on the non-broadcast position (`m`), which swapping `pitch` does not touch. **So this branch very likely needs no new API, only feeding pitch to form B too** —
   `emitWindowCall`'s code shape for replacing `inner` already covers it. The scope of the document's original "requires changing the API form, not adjusting the criterion" needs correcting: it targets
   **the old density criterion** (measured in the C-2 round that opening it compiles no more graphs), while E8 is not that; E8 blocks
   "the pitch is computable but nobody has verified form B".

   **The next step is not to open E8 directly**: per that correctness invariant, first verify numerics on the CPU simulator with a form-B padded
   shape (output filled with a sentinel, not 0), confirming that `AscendC::Broadcast<T,2,1>` with `dst_k = pitch` writes
   a layout matching the side `afir.store` reads by row pitch; only if it does not match does changing the API come up.

   *Progress (2026-10-26)*: **verified — it matches, E8 is opened, and no new API is needed.**

   The landing point is smaller than expected: form A needs "the row pitch swapped on both sides together" because `emitWindowCall`'s `sourceK` and
   `destinationK` emit the same `inner`; while form B's `sourceK` emits the **literal `one_`**,
   so swapping `inner` can only move the destination side — and only that side needs moving. What is emitted is

        Broadcast(dst, src, M, 1, 0, M, pitch, 0, tmp)   →   AscendC::Broadcast<T, 2, 1>

   The wrapper branch (`ascendc/api/broadcast.h:304`'s `src_k == 1 && src_m == dst_m`) puts its shape requirements on both sides only on the non-broadcast position (`m`), which swapping `dst_k` does not touch. So the code change is just removing
   that early exit in `classifySegments`, with `emitWindowCall` untouched.

   **Numerical evidence** (CPU simulator, sentinel-filled, element-wise comparison): `load_broadcast_segmented_store` adds
   two cells, `_33x1` (`[33,1] → [33,5]`, tail axis 20B, row pitch 32B) and `_2x3x5x7x1`
   (`[2,3,5,7,1] → [2,3,5,7,11]`, tail axis 44B, row pitch 48B, the broadcast segment innermost with three ordinary segments outside,
   covering "a padded window call nested in multi-level loops"). Both pass, and the generated code's `dst_k` really emits the row pitch
   (`_33x1` emits `c8_idx`, with the row length 5).

   **Probe** (mem side, before and after): `ok` 358 → **400** (+42, exactly E8's hit count),
   `unsupported` 312 → 269, hard failures 5 → 5 **unchanged**; per-cell migration goes only one direction, **42 cells
   `unsupported` → `ok`, 0 cells worse**. None of the reg side's three numbers moved (it takes the `Extend` tier and does not pass this criterion).

   **Takeover table** (remote AF_MLIR_0814, `-j 40`, the same isolated worktree, compared against the run just before E8):
   the mem side's 38 cells are **line-by-line fully identical, including the primary-cause diagnostic column** — not one cell worse (exactly what opening a gate must guard against;
   in the VF round hard failures measured 79 → 89) and not one cell flipped to takeover. The reg side need not be measured: none of the probe's three numbers moved,
   and this criterion is not on the `Extend` tier's path. So this item's benefit likewise lies only on the probe side.

   **Case moves**: the second shard of `afir-broadcast-unsupported.mlir` (`broadcast_padded_tail_inner_is_broadcast`)
   is the dedicated negative written for this criterion, and turns red on the spot after opening — by design. It moves to the positive
   `afir-broadcast-tail-pitch-inner-brc.mlir`, paired with form A's cell, the two cells' difference being exactly **which side to swap**; the original file's `CHECK-COUNT-3` becomes `CHECK-COUNT-2`. That shard's original rationale, "what the two sides must match is another pair of numbers, not solvable by emitting the same row pitch", needs correcting: the first half is right (indeed not emitting the same row pitch), the second half unnecessary
   — swapping only the destination side is correct. Two mutation verifications, both measured: adding the early exit back → SELECT / IR / CPP all three red;
   removing the pitch substitution → IR / CPP red while **SELECT stays green** (the capability layer cannot see the wrongly emitted number).

   **One open exposure to record**: this branch relies on the scheduling-side invariant "the row pitch is always a multiple of 32B" for
   `AscendC::Broadcast<T,2,1>`'s alignment requirement to be naturally satisfied, and **codegen does not check it** — the same
   exposure as form A's branch, not newly introduced here. If broken, it silently computes wrong. Plugging it needs a capability-layer criterion "the row pitch is divisible by 32B", and divisibility of a symbolic row pitch can only go through expression-tree structural criteria, beyond this item's scope; **tracked**.

   **What remains**: of this line's original 147 cells, E8's 30 are collected; the other 117 are unrelated to broadcast — 66 stuck on
   `afir.load` (tiles whose source tail axis is 1; the Load side's lowering, a **new gap**), and 51 the known ui8 narrow dtype difference.

   **F-4　Plan selection cannot answer "unsupported" (newly identified, 2026-10-17; tracked, not fixed this stage)**

   - Symptom: of the mem side's 38 legacy cases, **14 cells stop at `candidate-preparation`**, all
     `shortfall=no` — hard failures. The blocked ones are concat / topn / reduce / int64 comparison graphs whose
     **node types MLIR never modeled**; they should take the capability-shortfall route, not the broken route.
   - Landing point: `bridge/PlanSelector/PlanSelector.cpp:99` attributes candidate enumeration failure to "broken" across the board.
     The structural cause is that **the first gate is plan selection** (`PrepareMlirCandidates` runs before any
     lowering), and this gate's vocabulary has no "capability shortfall". So the repo's convention
     (**rejection may only happen at the capability layer**) is broken wholesale on the non-elementwise families.
   - Relation to F-1: the other half of the same problem class, but a different magnitude — F-1 is 4 `DRIFT` cells (the capability layer says supported while the
     pattern fails), F-4 is 14 cells (the capability layer is never even asked).
   - Relation to Functional Requirement 7: **it is the porting prerequisite**. Porting these cases into the MLIR case set today will not make them
     "green after fallback" but red on the spot.
   - Why not fixed this stage: fixing means changing PlanSelector's failure classification, beyond strict mode's scope; and
     it first needs deciding which enumeration failures are "we cannot take this graph" versus really broken — a separate attribution.
   - Criterion (for when fixing): these 14 cells flip from `hard-failure` to `fallback` with `shortfall` becoming `yes`,
     and `af-capability-probe`'s `kFailed` buckets on both sides not growing.

## Functional Requirement 7: Legacy e2e Case Porting and Template Convergence

1. Introduction

   Port legacy's own e2e cases into the MLIR case set. Note the user has said: the testers' repo holds more cases;
   **this stage ports this repo's only**.

2. Input

   - mem side: `autofuse/tests/st/backend_e2e`, 44 case directories, about **28 in scope** after excluding cube / reduce /
     concat / transpose / topn / argmax by name;
   - reg side: `autofuse/tests/v35/st/backend_e2e_v2`, 169 directories, about **155** likewise after exclusion.

   These two numbers are estimated by directory name; **the precise in-scope set is given by Functional Requirement 2's table** (judged by the
   node types in the graphs, not guessed from names).

3. Processing

   Collect the templates before porting, or the porting cost is amplified per L-19's measurement:

   - **L-19's measurement**: in four "no new mechanism" op commits, product code was 79~135 lines while tests were 323~415.
     One CPU E2E case is 4 files 215 lines, of which `CMakeLists.txt` (14 lines) and `Case.h` (30 lines)
     are verbatim templates, `Case.cpp`'s graph-building section is highly similar, and the only truly op-specific part is `KernelTest.cpp`'s numerical reference.
   - **Convergence target**: the E2E templates collapse into one CMake function + one header template, with new cases writing only the graph-building section and the
     numerical reference. **This spot originally said "a single case drops from 215 lines to under 100"; that number is corrected and deleted**
     (the reason is in the two progress notes below: the graph-building section and the numerical reference are not templates; squeezing them squeezes the wrong thing).

     *Progress (2026-10-26)*: **the templates are collected, but the 100-line number is unreachable and needs correcting.** Measured over 73 cases,
     a case's 201 lines (median) include `Case.cpp` 70 + `KernelTest.cpp` 80 as the graph-building section and numerical reference,
     not templates — the only verbatim repetition is `CMakeLists.txt` (14 → **12**) and `Case.h`
     (30 → **19**; 38 → 28 for those with their own constants). The method: CMake's two source lists default to fixed names under the case directory; `Case.h` collapses into the `AF_MLIR_E2E_CPU_CASE_BEGIN/END` macro pair (also removing the two stringify macros
     **copied per case, 73 times each**). So a new case's actual size is around 180 lines, and going lower means touching the rationale comments in `Case.cpp` / `KernelTest.cpp`, contrary to the repo's comment-density requirements.
     Two cases were converted as samples; the other 71 untouched.

     *Progress (2026-10-27)*: **all 71 converted; this section closes.** The 74 cases are now uniform: `Case.h` uses
     `AF_MLIR_E2E_CPU_CASE_BEGIN/END`, and `CMakeLists.txt` no longer writes `GENERATOR_SOURCES` /
     `TEST_SOURCES` (taking `add_mlir_e2e_cpu_case`'s defaults). 142 files +145 / -1082 lines,
     with `Case.h` totaling 2144 -> 1391 lines and a per-case median of 190.
     **One conversion lesson worth recording**: the first version deleted "template lines" by line regex and mistakenly deleted the first line of `load_broadcast_duplicate_store`'s own `static_assert(kInputShapes.begin()->element_count == 1U, ...)` — it
     begins with `static_assert(kInput`, the same shape as the two meant for deletion. Changed to deleting by **statement** (deleting only the
     `kInputShapes.size()` / `kOutputShapes.size()` pair, consuming the balanced `);`), and the count of cases with content preserved rose from 7 to 12, the extra 5 being exactly the mistakenly deleted cases' own `static_assert`s and `using`s.
   - **Not doing**: do not drop lit's two `--target` positive cases to save lines — that pair is the only evidence of the two sides'
     "differences", and both the E5 / E2 rounds caught reversed families with it.

4. Output

   The ported cases enter `check-e2e-cpu`, re-run once in strict mode (otherwise green may come from fallback).

   *Progress (2026-10-26)*: **landed, but the form differs from this section's original conception in two ways, corrected.**

   First, **what is ported is the input graphs and shapes, not the cases themselves**. Legacy cases give the **pre-scheduling** ComputeGraph
   (`ShareGraph::Xxx` factories → internal `CreateXxxAscGraph` + `ConstructVVAscGraphAxisInfo` setting symbolic
   axes s0..sN), scheduled by the Optimizer; while `check-e2e-cpu` wants the **post-scheduling**, concrete-shaped impl
   graph. The two harnesses are not on the same layer, so porting as-is means rewriting each plus hand-writing numerical references (about 330 lines per cell per L-19's magnitude). The actual approach translates the input graphs into `AscGraphBuilder` chains, landing in **our ST tier**
   (`test/st/bridge/LegacyGraphGuardSt.cpp`): the real Optimizer schedules → `GenerateForInductor`.

   Second, **the assertion surface is only "a kernel can be generated, and it must be MLIR-generated"**, without numerical comparison (uncomputable under
   symbolic shapes too). In strict mode fallback counts as failure, so when an op's lowering disappears and a graph quietly falls back to legacy, it turns red.

   Scope and remainder: after deduplicating legacy's two e2e sets, **183 input graphs** (the denominator being `ShareGraph::Xxx` factories, not
   case directories — deduplicating by directory name gives 204), filtered by the two takeover tables' takeovers to **74**, with
   **73 / 76 cases ported** (`LoadWhereReduceStore` not ported; the reason is written in that file). **The other 109 graphs cannot produce a kernel in MLIR today** — that is the gap list itself — **so each gap fixed lets the corresponding graph port in at about 10 lines' cost**, without re-reading legacy's graph-building code one by one.

   *Rescreen (2026-10-26, after the takeover table reached reg 67)*: **74 -> 78, remaining 109 -> 105**; the node-type classification was also added (the original text recorded this as "not yet done") — of the 105, **only 82 are in scope**, with 22 in the reduce / matmul / gather / transpose / concat / indirect_load / rand families and 1 unclassifiable.
   *Delimitation (2026-10-27)*: **cases legacy itself does not run do not count as gaps.** Of the 183, 26 factories are referenced only by disabled cases
   (the "targets to fix" list in `backend_e2e_v2/CMakeLists.txt` line 4 + 5 with no registration
   lines); they have no runnable legacy case to compare against, so even fixing them cannot be verified. After removing them the denominator is **157**, remaining
   **79**, of which in-scope **60**. These 26 were delineated only after being measured once (1 takeover / 3 fallback /
   4 hard-failure / 18 generators that fail to build), not simply crossed out.

   The screening method, the item-by-item list, and the two stances' comparison are in `2026-10-26-feature7-remaining-graphs-rescreen.txt`.
   The original's "corresponding fallback 132 cells + hard failures 17" counted **cells** not graphs; the two are not the same unit and are no longer cited.

## Non-functional Requirements

### Maintainability

This stage has two template debts on the critical path, both expanded above: **L-18** (dtype's source of truth not machine-readable, written 3~4 times)
is solved in Functional Requirement 3's step one, and **L-19** (test templates are seventy percent of a new op's cost) in Functional Requirement 7.
L-20 (three Chinese comment sections not yet rewritten paragraph by paragraph) and L-5 (the constant block's reservation in ATT and allocation in MLIR,
not wrong today but failing as a runtime UB overflow with no case turning red) stay as-is, untouched this stage.

### Testability

- Entries: `bash ./mlir-test.sh` (fixed `-u -s -m mlir -j 6`, one run at a time),
  `check-e2e-cpu-<case-name>`, `run_npu_e2e.sh`, and `af-capability-probe` (a gauge, not CI-wired).
- The new strict mode is this stage's most important testing capability: it makes "takeover" assertable.
- Coverage goal: every functional requirement must have something **that turns red**; "read the code and it seems right" is not accepted.

### Portability

Two platform tiers, two AscendC API sets. New dtypes / ops must state what each side accepts; disagreement is the norm
(`floor_div`'s two side sets differ), and **quietly widening one side for consistency is forbidden**.

### Reliability

- Strict mode affects only the test path; default behavior unchanged.
- `kFailed`'s default semantics are kept: a newly added unmarked failure path just reports one more failure, never hiding a real bug.
- N1 concerns numerical correctness (silent wrong results), so it must have numerical cases with multiple block shapes, not just compilation passing:
  the `[1024,1] → [1024,128]` cell is the only one that can detect it (see Functional Requirement 1).

### Cross-Feature Impact

Item by item per `docs/guidelines/cross_feature_check.md`:

| Scenario | Applicable | Analysis |
|------|--------|----------|
| SuperKernel Python API | No | This design does not touch `super_kernel/`, the Python package, or wheel contents |
| SuperKernel C++/AOT API | No | No exported symbol or struct changes in `libascendsk.so` |
| Autofuse graph optimization | No | N1 was originally listed here (`nddma_template.cpp`); measurement showed it is a deliberate convention, and changing it would mis-address legacy's nddma movement; in the end not one spot changed and legacy's artifacts stayed verbatim unchanged |
| Autofuse Codegen/Backend | **Yes** | The main body is all here: dtype supply tables, new ops' implementations, shape criteria, strict-mode classification |
| AscendC API / Runtime interaction | **Yes** | New ops emit new `*Extend` calls and leading headers; the leading-header list must be compiled (not read), and `ApiExtensionHeader` carries the **generated name** (e.g. `x_reg_base.h`) rather than `x.h` |
| Python/C++ mixed binding | No | `autofuse/compiler/py_module/` unchanged |
| Build and packaging | **Partially** | Only adds CMake case targets and one template function; installation paths and run-package contents unchanged. Note `build.sh --pkg` breaks the test configuration (afterwards `mlir-test.sh` reports no rule for check-ut); delete `build/CMakeCache.txt` to restore |
| Testing and coverage | **Yes** | Adds UT / lit / CPU E2E and ports legacy e2e; strict mode itself needs positive and negative cases |
| Performance and logging | **Yes** | See "Performance"; no new default-enabled logging |
| Compatibility | **Partially** | `AF_ENABLE_MLIR_CODEGEN` gains one value, backward compatible (old values' semantics unchanged); no artifact or installation path changes |

## Performance

### Compilation Time

- New dtype bits and new ops' registrations are table lookups, `O(1)`, with no new graph traversals.
- Functional Requirement 2's strict mode changes only the classification's return value, adding no traversal.
- If Functional Requirement 5 wires all 34 SIMT ops, `ImplementationRegistry`'s table grows about 70%;
  registration is a one-time startup behavior and lookup hashes by `OperationName`, so the impact is negligible. **But measure it once**;
  do not extrapolate.

### Execution Performance

- N1 changes no kernel structure, only Store's offset source, with no performance impact; after the fix, the reg side's newly added graphs
  (95 cells measured on the probe) switch from legacy to MLIR artifacts, **still needing one kernel-text cross-check and one on-board measurement**.
- VF route A (flatten) changes the performance characteristics (intermediate results move from registers back to UB), the main reason for leaning route B;
  no conclusion before the route is chosen.
- New ops' kernels emit the same AscendC API as legacy, so execution performance should match;
  verbatim comparison needs a baseline generated first from the pre-change code (the build directory does not normally keep `kernel.cpp`).

### Memory and Artifact Size

- New ops only add compile-time registry entries and header includes in generated code, with no resident-memory growth.
- New dtypes do not change `b{id}_size`'s computation stance, but bf16's 2-byte strides need ATT-side routing confirmed
  (see the to-confirm item in Assumptions and Dependencies).

## API Design

### New/Modified API Description

- No external C/C++ / Python API changes.
- `AF_ENABLE_MLIR_CODEGEN`: gains one value for strict mode. It is a test-only environment variable, parsed still in
  `ReadMlirCodegenOptions` in one place, with no new configuration channel.
- AFIR internals: one ODS line, one bridge mapping line, and one implementation registration line each for a new op;
  new dtypes' bits and the `defvar` source of truth. These are dialect-internal contracts, not external APIs.

### API Check Items

| Check item | Sub-item | Involved | Description |
|--------|----------|----------|------|
| API description | Whether API review is required | No | No external API changes |
| API description | Whether supplementary documentation is required | Yes | This document + each op's ODS description |
| API compatibility | Whether behavior is compatible | Yes | Default (non-strict) behavior unchanged by a single word |
| API compatibility | Whether ABI/API is compatible | Yes | No exported symbol or struct layout changes |
| API constraints | Whether violations are reported clearly | Yes | Capability shortfall goes through `emitCapabilityShortfall` and broken goes through `kFailed`; the two kinds are not mixed |
| API testing | Whether standalone API cases are required | Yes | Strict mode's positive and negative cases (ST) |

## Software Design

### Key Data Structures

- The `ElementTypes` bitmask (`ElementwiseApiFamily.h:72`): the spot extended this stage.
  It **holds spellings, not sets**; which kinds each implementation accepts stays written at its own registration site — do not merge.
- The dtype source of truth (new): one machine-readable table, from which the ODS `defvar`s are generated or validated.
- `AFIRBridgeOpMapping` (the bridge whitelist row): new ops' landing point.
- VF-related data structures are not introduced this stage.

### Key Technologies/Algorithms

- dtype union derivation: the ODS's `elementTypes` = the union of the two sides' implementation bitmasks.
  This is a mechanical rule, which is exactly why it can be machine-readable.
- New SIMT unary ops' lowering: reuses the existing `*Extend` call + leading-header declaration, with no new algorithm.

### Flow Design

The main flow is unchanged. Strict mode inserts only at the one branch point of `classify()`; the exception flow (`kFailed`) and
the cleanup flow (MLIRContext lifetime) are both unchanged.

### Changes to Submodules

| Directory | Changes |
|---|---|
| `autofuse/mlir/dialect/AFIR/Analysis/` | N1: `localStridesAreLayoutProxy` and the `axisUnitStride` branch asking upward to GM |
| `autofuse/mlir/bridge/CodegenOrchestration/` | Strict mode's value parsing and classification |
| `autofuse/mlir/conversion/AFIRToAscendC/Implementations/` | dtype bits, new ops' implementations and registrations |
| `autofuse/mlir/dialect/AFIR/IR/Ops/` | New ops' ODS lines and dtype `defvar`s changed to come from the source of truth |
| `autofuse/mlir/bridge/AfirBuilder/` | New ops' bridge mapping lines |
| `autofuse/mlir/test/` | lit / UT / CPU E2E / probe labels / template convergence / legacy case porting |

### Error Handling

#### System Errors

The MLIR side's exceptions are already wrapped by `RunMlirCodegen`'s try, with failures landing in `classify()` across the board;
no new allocation paths.

#### API Errors

To `Codegen` callers there are only two conclusions: success, or failure with a diagnostic. In strict mode "capability shortfall" also counts as failure,
with the diagnostic text keeping the original label for aggregation.

## Security Check

Per `docs/guidelines/编码红线.md`:

- **1 Hardcoded sensitive info**: none. No new keys or public addresses; no hardcoded chip-type or framework-type judgments
  (platform differences go through TargetProfile and NpuArch, never `if soc == "..."`).
- **2 External input as index/length**: N1's `strides` come from graph attributes and are used to compute GM offsets —
  exactly where it can go wrong. `localStridesAreLayoutProxy` first checks that the `axis`/`strides` and
  `vectorized_axis`/`vectorized_strides` pairs have equal lengths; on mismatch it always answers "unusable"
  (the conservative direction), with no hard indexing by subscript and no truncation.
- **3 Integer overflow**: new dtypes change element byte widths, so `count * sizeof(T)`-style computations need re-checking.
  One same-form risk is already on record: the comparison family's reg side emits `static_cast<uint16_t>(count)`,
  and count > 65535 truncates silently; today's UB budget cannot reach it, **left unchanged by judgment**, but if a new dtype changes
  the per-tile element-count cap, re-check this one.
- **4 Resource release**: no new resources.
- **5 Memory allocation**: no new allocation paths.
- **6 Undefined behavior**: none.
- **7 No unjustified scope expansion**: this design explicitly excludes ADR-21 / ADR-22, L-5, and L-20.
- **Graph-autofusion / ABI compatibility**: no exported symbol changes.
- **Graph-rewrite determinism**: this design does not rewrite graphs, and N1 ultimately did not touch the scheduling side.

## Compatibility Check

- No script parameter changes (`build.sh` / `mlir-test.sh` unchanged), no installation directory or dynamic library name changes, no Python package changes.
- `AF_ENABLE_MLIR_CODEGEN`'s old values' semantics unchanged.
- New ops will fail `BridgeOperationRegistryTest`'s count assertion — **that is by design**,
  updated together with the change.

## Test Design

### Test Boundary

- Entries: `mlir-test.sh` (the four targets UT / lit / ST / CPU E2E), `check-e2e-cpu-<name>`,
  `run_npu_e2e.sh`, and `af-capability-probe`.
- Exits: all four targets green with exit code 0; the probe's `kFailed` / `DRIFT` buckets stay 0.
- Stubbing: CPU E2E uses the runtime stub for the default platform; reg-side cases switch to
  `Ascend950PR_9599` / NpuArch 3510 via `PLATFORM reg_base`.
- Verification data: shapes must not use a single axis nor only powers of 2 (those keep every pass's count aligned, so tail-block criteria
  cannot probe); numerical cases prefer values exactly representable in the target dtype, comparing equality rather than tolerance.

### Test Case Design

| Test category | Key test item | Test method | Case type |
|----------|------------|----------|----------|
| Function | The nddma four cells numerically correct after N1's fix | `check-e2e-cpu-load_broadcast_nddma_store*` | E2E |
| Function | N1's effect on both sides' rejection profiles | Run `af-capability-probe` before and after, line-by-line comparison | Probe |
| Function | Unsupported graphs turn red in strict mode | Build a graph with an unmodeled node type | ST |
| Function | New dtypes' lowering and numerics | At least one E2E per dtype (bf16 first) | E2E + lit |
| Function | New ops' two-side differences | One pair of `--target` lit positives per op | lit |
| Exception | Capability shortfall and hard failure not mixed | Negative: a verifier failure must not be treated as fallback | UT + lit |
| Exception | The dtype source of truth disagreeing with the ODS | The gate script | UT/script |
| Performance | New ops' kernels verbatim against legacy | Generate a baseline from the pre-change code first, then compare | Manual verification |
| Compatibility | Default (non-strict) behavior unchanged | Existing full regression | UT/ST/E2E |
| Cross-feature | Each side's own supply table | Run the probe once per platform tier | Probe + E2E |

**Every functional requirement's completion criterion requires an instrumentation that turns red**, recorded at landing as "what changed, which case turned red on the spot".

### Test Commands

```bash
bash ./mlir-test.sh
```

```bash
make -C build af-capability-probe -j 6
```

```bash
bash autofuse/mlir/test/run_npu_e2e.sh --mode mlir
```

```bash
sh build.sh -s --module=autofuse_e2e -j 8
```

## Acceptance Criteria

1. **N1 closed** (met): `load_broadcast_nddma_store`'s four cells numerically correct in `check-e2e-cpu`;
   the reg side's probe 68 → 165 lines `ok` (95 flips, 0 worse), the mem side verbatim unchanged.
2. **Measurable**: strict mode landed, producing both legacy case sets' (44 + 169) takeover tables;
   no "status unknown" rows in the tables.
   *Progress (2026-10-17)*: **met**. Mechanism + gauge + both tables (mem 38 lines, reg 200 lines),
   unknown 0, missing-binary 0. Tables at `2026-10-17-legacy-takeover-table-mem.txt` and
   `-reg.txt`.
3. **dtype**: the dtype source of truth machine-readable with a gate; bf16 with E2E numerical evidence on both sides;
   A5's 40 bf16 case directories going from "cannot build" to a definite status (takeover / tracked with unlock conditions).
   *Progress (2026-10-26)*: the source of truth and gate are met (`support/AfirElementTypes.h`), and bf16's bit is open.
   In the full table, all 28 bf16 cases have definite statuses: 18 takeover, 10 clean fallback, 0 hard failure
   (fallback primary causes subdivided into VF not modeling bf16 and individual ops lacking implementations). **i8 / i64 / ui32 / ui64 remain in the named-only table**,
   corresponding to int64 11 cells, int8 4 cells, and bool (dtype value 12) 4 cells of fallback.
   *Addition (2026-10-26, same day's second round)*: **bf16's gate had opened only on the elementwise side**; `afir.broadcast`
   's ODS type domain lacked the BF16 bit all along, so bf16's broadcast graphs failed at the verifier — 120 of the probe mem side's 126 hard failures
   and 43 of the reg side's 118 were it. The bit was opened after checking the headers tier by tier (evidence and remaining gaps in
   Functional Requirement 6's F-1 section), with mem-side hard failures 126 → 5 and reg side 118 → 75, neither side's `ok` dropping.
   **On the takeover table this item's benefit is 0 cells** — in both 2026-10-26 tables, rows carrying this diagnostic are 0.
4. **VF**: produce VF's blocked-case share, and set route A / B from it; the implementation gets its own document.
   *Progress (2026-10-26, re-measured)*: **the share 110 / 200 is unchanged, but "only VF missing" went 17 → 8**, and
   "VF is a necessary condition for that 55%" is disproven — of the 48 cells won back this round, 24 contain VF (the census is taken with
   MLIR off, measuring whether legacy scheduling fuses VF, not whether MLIR must wire it). The implementation side's M1 / M2 have landed
   (`7530b4de` / `c561127a`), so Functional 4 is no longer "zero coverage". Of the remaining 8 cells, 6 are stuck on VF's
   dtype whitelist and 2 on the `Scalar` inside the VF subgraph. Details and the new table in
   `2026-10-26-vf-node-census-reg.txt` and the VF implementation design's "re-measurement" section.
5. **Ops**: A2/A3's 5 gaps each have a written "not completing" ruling (given in this document);
   A5's 83 all tracked, each with form, dtype needs, and mechanism assignment; every wired one has lit on both sides + one E2E.
   *Progress (2026-10-26)*: seven batches wired, bridge whitelist 47 → 99. In the full table, 48 cells flipped from `fallback`
   to `takeover` with 0 worse. Among the remaining fallback rows still blocked by "the bridge does not accept this node type",
   the main ones are the polynomial family (Chebyshev / ShiftedChebyshev / Hermite / Laguerre / Legendre),
   Gather / Bitwise / Transpose / Rand families, and singletons like Frexp / Fma / IndirectLoad.
   *Progress (2026-10-27)*: batch 8 wired `log10` / `hypot`, bridge whitelist 99 → 101. Both are
   **standard calls**: `log10` is the empty combination named in batch 6's comment (`MathLibraryOp` but no tmp,
   tripping `UnaryElementwiseConversionPattern`'s `static_assert`); the fix is not loosening that
   `static_assert` but changing the supply — `Adv/Math.td` never had a same-named `UnaryMathOp`, so build one as `UnaryL2Op` in the Autofuse
   subtree; `hypot`'s pitfall is the reverse — the fork has `api_regbase/hypot.h`'s `HypotExtend`, but legacy never loads it anywhere, so picking supply by filename would emit a call legacy never emits.
   Takeover table 69 → 71, with the cell-by-cell check showing only the two expected rows changing, 198 rows verbatim unchanged, 0 worse; see
   `2026-10-27-legacy-takeover-table-reg-b8.txt`.
   **Stance correction**: "the bridge does not accept the node type" is **26 cells** in scope, not the full table's original 27
   (the singleton family sums to 13, not 14). This batch consumed 2, leaving 24.
   **A newly identified blocker**: batch 9 (the polynomial family's eight) pushes `autofuse/tests/libcodegen.so`'s `.text` past
   `R_AARCH64_CALL26`'s ±128 MiB on aarch64; the legacy ST tier fails to link and the takeover table cannot measure.
   Even the clean tree's `.text` already occupies 98.1%. **This is a prerequisite for every later op batch**; the numbers and candidate directions are in the
   remaining-work master table's "blockers" section.
   *Progress (2026-10-28)*: that blocker **is solved** (`21f9611a`, `libcodegen.so`'s `.text`
   126 → 101 MiB and headroom 2.1 → 28.4 MB, with the criterion being the takeover table cell-by-cell unchanged, measured 0 row differences). Batch 9 then wired the polynomial family's eight, bridge whitelist 101 → 109, takeover table 71 → 79, hard failures unchanged, 192 rows verbatim unchanged,
   0 worse; see `2026-10-28-legacy-takeover-table-reg-b9.txt`. What this batch introduced is the axis of "an integer
   `ir_attr` landing in a template-argument slot" (`ChebyshevPolynomialTExtend<float, 3>(...)`),
   not eight new ops.
   *Progress (2026-10-28, step 2a)*: wired `ceil2int` / `floor_to_int`, bridge whitelist 109 → 111,
   takeover table 79 → 81, hard failures unchanged, 198 rows verbatim unchanged, 0 worse; see
   `2026-10-28-legacy-takeover-table-reg-s2a.txt`. This batch introduces `ResultElementRule::Int32`
   (the result always signless i32) and a pattern of "a standard `AscendC::Cast` with a fixed RoundMode".
   **Correcting one would-emit-a-nonexistent-call error**: the comparison table's `reg_api_name` column gives this family legacy's
   `GetApiName()`, not the emitted function name — CANN has no `AscendC::FloorToInt`; what is actually emitted is
   `AscendC::Cast(dst, src, RoundMode::CAST_FLOOR, count)`.
   **`round_to_int` / `trunc_to_int` were written once and reverted**: they are stuck on `afir.store`'s "the two ends' dtypes
   must be equal" (the graph legacy schedules stores i32 while the GM side is f32), the same gate as the uint8 family; wiring them requires first defining the semantics of such stores, a separate piece of work.
   "The bridge does not accept the node type" in scope drops from 16 to 14 cells.
   *Progress (2026-10-28, step 3)*: **`fma` was written once and reverted wholesale; the takeover table stays 81.**
   The implementation itself ran through (the ternary path's existing pattern reused directly — `TernaryOperandTiles`' `condition`
   is just the naming of "the first of the three sources", which `clip_by_value` has long used with `conditionIsMask = false`;
   `FmaL2Op` declares `arguments` in pattern order, emitted by the emitter as
   `AscendC::Fma(dst, s0, s1, s2, tmp, count)`, so tmp-before-count needs no new
   pattern). The revert reason is measured: **1 of 2 cells got worse**: `abs_fma_test` fallback → takeover, while
   `abs_fma_bf16_test` fallback → **hard failure** (takeover 81 → 82, hard-failure 11 → 12,
   198 rows verbatim unchanged).
   The blocker is the same gate as `round_to_int` / `trunc_to_int`: legacy's own scheduled signature
   `(%data0: bf16[s0], ..., %output: f32[s0])` with `Store(Cast(Fma) -> bf16)`,
   giving `afir.store` one bf16 end and one f32. **This axis has no dtype knob** — narrowing the registered set cannot block it,
   for that `afir.fma` in this graph is f32 to begin with (lifted by
   `FmaAscIrCodegenImplV2::GetConversionDtype`'s `bf16->f32`), and the hard failure happens at the bridge's store-building verifier, earlier than implementation selection.
   So the prerequisite "define the semantics of stores whose two ends' dtypes differ" now blocks step 2b's 2 cells + `fma`'s 1 cell,
   and is the primary cause of 9 of the takeover table's 11 hard failures; details and the measurement method are in the master table's step 3 section.
   *Progress (2026-10-28, prerequisite landed)*: **the lowest-risk half of that prerequisite has landed** — `AfirBuilder.cpp`
   's `buildBufferNodeOp` compares the two ends' element types once before building movement nodes (Load/Store/Nddma),
   and on mismatch walks `CapabilityShortfall` fallback, without touching `afir.store` itself's "both ends must share a dtype" invariant
   (no quiet loosening by byte width). The takeover table checked cell by cell: 81 takeovers unchanged, hard failures
   11 → **2** (step 2a's 9 all flipped to fallback, the other 191 of 198 rows verbatim unchanged); a production-side spot check of
   `sign_uint8_test_codegen_v2` went from crash to `OK` under the default configuration. The remaining 2 hard failures are two other
   unrelated matters (`afir.cast`'s operand type constraint, `Scalar inf` literal parsing).
   *Progress (2026-10-28, step 3 re-wired)*: with the prerequisite cleared, `fma` was re-wired with code verbatim
   identical to the reverted version. Takeover table 81 → **82** (`abs_fma_test` fallback → takeover, 0 worse). `abs_fma_bf16_test`
   remains in fallback — no longer a hard failure, with the primary-cause diagnostic switched to "Store's two ends bf16/f32 differ, rejected" — exactly the prerequisite working; what blocks it is not `fma`'s dtype registration but the half of "a store whose two ends' dtypes differ but byte widths match" still without defined semantics; the prerequisite only plugged the hard failure without opening takeover. So step 3 ultimately delivers 1 cell,
   and the `Fma` node type is removed from `kRegOnlyElementwiseOps`.
   *Correction (2026-10-28)*: **the half-prerequisite "a store whose two ends' dtypes differ but byte widths match" never needed to exist** —
   `abs_fma_bf16_test`'s bf16(2B)/f32(4B) were never equal-width, and the "reinterpret" framing was wrong from the start. The real blocker was one missing line in legacy's case template: `AbsFmaBf16FusedGraph`'s `Output` node
   lacked `y.y.dtype = af::DT_BF16`, falling to the ODS default f32 — verbatim the same symptom as `6a525700d` (filling 12 bf16 cases'
   missing Output dtypes). Checked the other 9 still stuck (`afir.bitwise_not/or/xor`
   three, `load_logicaland/or_store`, `sign_uint8`, and `float/half/int16/int32/
   uint8_logical_not`) — all missing the same line. After `share_graph.cc` fills them one by one (`round_to_int` /
   `trunc_to_int` have no registered implementations yet, filled in along the way so the filling is not wasted): takeover table 82 → **95** (+13),
   both suites succeeded, lit 220/220, 187 rows verbatim unchanged, hard failures still 2, out-of-scope still 2.
   `d5930fcd`'s clean capability rejection is kept as-is, without touching `afir.store`'s own semantics.
   **This batch was measured twice, the first time worse**: the ODS wrote `SI64Attr` while the bridge built `getI64IntegerAttr`,
   the verifier rejected, and eight cells went from clean fallback to hard failure; lit cannot catch it in principle (lit starts from "the attribute is already written",
   never walking the bridge's construction path), so a UT walking `BuildAfirModule` and asserting
   `mlir::verify` was added, with a mutation check. "The bridge does not accept the node type" in scope drops from 26 to 16 cells.
6. **Shapes**: the probe's `kFailed` / `DRIFT` stay 0; after F-2 closes, re-measure F-3 and update the profile;
   F-4's (plan selection cannot answer "unsupported", newly identified 2026-10-17) 14 cells flip from `hard-failure`
   to `fallback`.
   *Progress (2026-10-26)*: **F-4 has landed, measured on both sides**; see
   `2026-10-26-f4-plan-selection-shortfall.txt` and `2026-10-26-legacy-takeover-table-mem-f4.txt`.
   That number is not 14: the reg side has 39 cells (hard-failure 66 → 27, fallback 69 → 108), and the mem side 3
   (hard-failure 20 → 17). Both sides' takeovers unchanged cell by cell, 0 worse;
   `af-capability-probe`'s `FAILED` 128 → 126 and `DRIFT` 0 → 0.
   **The scope differs from this document's original conception**: the marking covers only the class "the template criteria rejected all of some stage's templates"
   (26 queue-resources + 11 elementwise-broadcast + 2 data-movement); the remaining 16 cells
   (`gate=candidate-preparation` but dying in the field validation after ATT, `AttSchemaAdapter.cpp:130`)
   are ATT and `TilingFieldSchema` disagreeing on tiling_key spellings — a defect, not a capability boundary, **unmarked**,
   remaining hard failures and tracked for judgment. F-4 is Functional 7's prerequisite, so this unblocks it.
7. **Cases**: the E2E templates converge, with the verbatim-repeated parts collected; the ported cases re-run once in strict mode.
   **F-4 is the porting prerequisite**: non-elementwise cases ported in today will not "go green after fallback" but turn red on the spot.
   *Correction (2026-10-27)*: **the originally written "a single case under 100 lines" was a wrong metric and has been removed.** Measured, a case's
   190 lines (median) include `Case.cpp`'s graph-building section and `KernelTest.cpp`'s numerical reference at about 150 lines,
   which are **not templates** — each case's graph and expected values differ by nature, and squeezing them squeezes away the "comments must state the reason" requirement. The only verbatim repetition is `CMakeLists.txt` and `Case.h`, so the metric becomes "the verbatim-repeated parts are collected" — verifiable and not inducing wrong optimizations.
   *Progress (2026-10-27)*: **met**. All 74 cases collected (originally only 3 converted as samples):
   `Case.h` collapsed into the `AF_MLIR_E2E_CPU_CASE_BEGIN/END` macro pair (including removing the two stringify macros
   **copied per case**), and `CMakeLists.txt`'s two source lists take `add_mlir_e2e_cpu_case`'s defaults
   (`<case dir>/Case.cpp` and `/KernelTest.cpp`). 142 files +145 / -1082 lines,
   with `Case.h` totaling 2144 -> 1391 lines. The cases' own content was preserved one by one: 12 cases keep their own
   constants, `static_assert`s, or `using`s between the two macros (e.g. `load_broadcast_duplicate_store`'s
   `element_count == 1U` and `load_axpy_store`'s `kAlpha`).
8. **Documentation**: this document updates statuses as items land; the four superseded documents' "next steps" sections gain pointers to this document.

---

### Design Document Check Results

- [x] **Cross-feature impact**: filled in item by item per `cross_feature_check.md` (see "Cross-Feature Impact").
  The applicable items are Codegen/Backend, AscendC API interaction, testing and coverage, and performance and logging; build/packaging and compatibility
  are partially applicable; the two SuperKernel items, Python binding, and Autofuse graph optimization are not applicable.
- [x] **Coding red lines**: checked item by item per `编码红线.md` (see "Security Check"). Three highlights — N1's
  offset source (rule 2), the byte-width and count-truncation re-check from new dtypes (rule 3), and
  the scope boundary explicitly excluding ADR-21/22 and L-5/L-20 (rule 7). No violations.
- [x] **Test design**: six kinds by change type — UT / lit / ST / CPU E2E / NPU E2E / probe —
  with every functional requirement requiring an instrumentation that turns red; see "Test Case Design".
- [x] **Performance evaluation**: three spots — compile-time registry growth, the reg-side artifact switch after N1's fix, and VF route A's
  UB usage change — each given an assessment and the "measure it, do not extrapolate" note.
