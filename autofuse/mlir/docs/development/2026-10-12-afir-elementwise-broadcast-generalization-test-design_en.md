# elementwise / broadcast Generalization Cases: Test Design

**Date**: 2026-10-12
**Predecessors**: `2026-09-28-afir-vectorized-axis-collapse-design.md` (the two sections on segment unification and the probe and "generalization weight"),
`2026-09-23-afir-broadcast-design.md`, `2026-09-30-afir-remove-pad-design.md`
**Baseline measured this time**: 2026-10-12, `af-capability-probe` run once on each side; data in "Overall Introduction"

---

# Introduction

## Purpose

Design for the connected elementwise / broadcast ops a **case set orthogonally expanded by factor**, so that "this class of ops has generalization capability"
turns from a qualitative judgment into an inventory that can be recomputed and compared: each cell either has numeric evidence (E2E), or structural evidence (lit / UT),
or is recorded as a **rejection with unlock conditions** (the probe inventory); a fourth state, "nobody measured it", is not allowed.

The factors expand along the five items named by the user: multiple axes, aligned / unaligned, gapped / contiguous broadcast, multi-node mixed cascades,
and the known-yet-unimplemented `afir.nddma` scenarios.

Target readers: Autofuse MLIR codegen developers and reviewers.

## Scope

**Done this time** (all inside `autofuse/mlir/test/`, without changing product code):

- `test/probe/CapabilityBoundaryProbe.cpp`: add the **graph topology** dimension (**landed on 2026-10-12**; results in Functional Requirement 6),
  add **check-in baseline comparison** (today it only prints tables and asserts nothing), and carry the **hit criterion label** on diagnostic lines;
- `test/e2e/cpu/`: `add_mlir_e2e_cpu_case` gains a `DTYPE` parameter and `KernelTest`'s element type is parameterized;
  add a cascade case directory that takes representative cells by factor;
- `test/lit/conversion/`: add structural cases for "adjacent broadcast segments" and the cascade forms (the adjacent grade was collected on 2026-10-11; today there is only one lit);
- Inventory files: check the expected states of the probe's output into version control, as the ratchet of generalization progress.

**Not done this time**, each with its own reason:

| Not done | Reason |
|---|---|
| Fix `GenNddmaNode` missing the copy of `strides` | It is a **scheduler-side** one-line change, and it would change legacy's own generation results as well, so it must be verified separately against v35's ST suite. See Functional Requirement 5's N1; the case is ready and pending it |
| Change the API form of mem's two-segment window (unaligned closing axis) | The padding has nowhere to be expressed on `BroadcastFirstDim`'s `dst_inner_offset`; `autofuse/ascendc/api/broadcast.h` must change. An independent PR (the two faces of the same change as RemovePad's P3 truncation) |
| Raise the counter cap of `broadcast.h`'s whole-block copy pass | Same as above, a wrapper-side change. This design records it in the matrix as a **known hard cap** (F7), not as a blind spot |
| The runtime (symbolic) size dimension | It is a real factor (`provablyEqual` failing seals the segment, in the direction of one more loop rather than wrong numbers), but it pulls on the `afir.symbolic_eval` / `tiling_param` line, orthogonal to this round's five factors. Left for the next round; the construction method is recorded at the end of "Test Boundary" |
| camodel performance verification | The second parallel build + run path; an independent PR (declared in the predecessor document's "Performance") |
| reduce / transpose / gather / concat / split | Their segment semantics differ; each op is analyzed separately. This design's factor table does not hold for them |

# General Overview

## Software Overview

### Project Introduction

The elementwise family on the Autofuse MLIR side is fully connected on both sides (all 46 rows of the bridge registry are `Both`), and broadcast has three grades of
implementations: constant-source `Duplicate`, mem-side segmented `Segmented`, and reg-side `Extend`. The predecessor document used one gauge
(`af-capability-probe`, 380 broadcast graphs + 13 elementwise controls) to measure "which cell is supported"; the conclusion is that
**only one cell is fully usable**: the tail axis is 32B aligned and the innermost axis is not a broadcast axis.

This design does not change these implementations; it answers only one question: **after the case set is spread by factor, where do the generalization gaps fall and what blocks each of them.**

### Product Environment Introduction

- Downstream: the `RunMlirCodegen` of `libaihac_codegen.so`, switched by `AF_ENABLE_MLIR_CODEGEN=1`;
- CPU E2E links per-chip libraries against CANN's tikicpulib simulator; no NPU is needed;
- The two-side platform is decided simultaneously by `soc_version` + **NpuArch** (missing either, the scheduler and MLIR disagree),
  with numbers taken from `target/Ascend/Profiles/platform_config/`;
- The Python package, run package, and external APIs are not involved.

## Software Functions

1. A **factor → criterion** table: which concrete criterion each factor value can cross (with file:line), with no reasons like "looks richer";
2. The three carriers each answer one question and do not do each other's work: the probe answers "which cell is supported", lit answers "what is emitted", and E2E answers "whether it computes correctly";
3. The probe is upgraded from a gauge to an **inventory with a check-in baseline**: hard failures / drift are constantly 0, and expected-state changes must explicitly change the baseline;
4. `afir.nddma`'s known gaps are registered item by item, each with **unlock conditions** and a ready case.

## Design Constraints

- The probe hooks into no `check-*` target (a full two-side run takes ~3 minutes); the ratchet comparison runs manually / on demand as an independent target;
- Each CPU E2E cell is **one generator executable + one kernel compilation**; cell count converts directly into build time, so no full cross-product by factor;
- Build parallelism `-j 6` (`-j 8` on this machine gets killed by the OOM killer, manifesting as exit 137 with no error line);
- lit's minimal func cannot pass the kernel ABI check, and creating an afir op in conversion rolls back the whole pattern
  (reported on the root op), so in lit the cascade form can only reach "two ops with fixed descriptors adjacent";
  real cascade evidence can only come from the probe and E2E;
- No new hardcoded chip type judgments: the platform dimension goes through the existing dispatch of `PLATFORM reg_base` / `--reg-base` parameter selection.

## Assumptions and Dependencies

- The probe and the CPU E2E generator take **exactly the same two steps** (`Optimizer::Optimize` → `RunMlirCodegen`),
  so a cell the probe reports `ok` also goes down the MLIR path in E2E. This is an existing fact, not an assumption newly introduced by this design;
- `LD_LIBRARY_PATH` must match the one used by CPU E2E, otherwise a segfault occurs in `ScheduleUtils::ClearAllSizeVar`
  (it hangs on the first graph, looking like a graph construction error);
- "Fall back to legacy when unsupported is reported" holds on real graphs (fixed and measured on 2026-10-09: 0 `kFailed` among 773 graphs on both sides).
  This design's ratchet pins this as an invariant.

# Requirements Analysis and Design

## Overall Introduction

**Baseline measured on 2026-10-12** (`af-capability-probe`, 380 broadcast graphs + 13 elementwise controls, once per side):

| Side | ok | unsupported | kFailed | DRIFT bucket | elementwise control | Wall time |
|---|---|---|---|---|---|---|
| mem (Ascend910B1) | **125** | 255 | 0 | 0 | 13 / 13 | 89.8 s |
| reg (Ascend950PR_9599) | **0** | 380 | 0 | 0 | 13 / 13 | 86.2 s |

mem side by dtype: f32 41 / 95, i32 41 / 95, f16 32 / 95, **ui8 11 / 95**.

The reg side's 380 rejections **split into two places, and split very cleanly**:

- **326 rejected at `afir.nddma`**;
- **54 rejected at `afir.broadcast`, and all of them ui8**; not a single non-ui8 graph **reaches broadcast** (0).

This is more precise than the predecessor document's "reg side 48 / 48 all rejected and none reaches broadcast", and it yields the conclusion this design ranks by:

> **N1 (the scheduler-side `GenNddmaNode` missing the copy of `strides`) is the single-point prerequisite of everything on the reg side.** The two broadcast grades on the reg side
> (`Extend` / `Duplicate`) still have zero real-graph evidence, and the reason is not whether the tail axis is aligned — non-ui8 graphs are all
> blocked upstream by `afir.nddma` and never reach the broadcast layer at all.

Those 54 ui8 entries have one more unexplained layer: both `kExtendElementTypes` and `kSegmentedElementTypes` **contain ui8**
(`Broadcast.cpp:221` / `:528`), so what blocks them is another criterion, and **today's diagnostic cannot say which one**
(`has no supported Ascend implementation` only says "this op has no implementation"). This is exactly what Functional Requirement 2 adds.

Control flow:

```
Factor table (F1..F9)
   │
   ├─> Probe (all dimensions, no assertions → with baseline assertions)   Output: inventory + the criterion hit by each cell
   │        │
   │        └─ ok cells ──> pick representative cells ──> CPU E2E (numbers)
   │        └─ unsupported cells ──> register, with unlock conditions
   │
   └─> lit / UT (fixed descriptors, answering "what is emitted")
```

**The order is design content, not flowchart decoration**: the E2E representative cells must be picked from the set the probe reports `ok`. Writing E2E first and checking support later
produces **fake-green cases** — when MLIR reports unsupported, `GenerateForInductor` continues with legacy and returns success,
with all numbers correct anyway.

## Functional Requirements

### Functional Requirement 1: The Factor → Criterion Table

1. Introduction

   Every factor must state which criterion it can cross. Factor values that cross no criterion do not enter the matrix — that would be padding the case set with water.

2. Inputs

   | Factor | Values | Which criterion it crosses |
   |---|---|---|
   | **F1 rank / segment count** | 1, 2, 3, 4, 5 | `classifySegments`'s `count < 2` (a single segment is given to the `Duplicate` grade); `windowStart = min(front, count-2)`; `kNddmaMaxDims = 5` (`Nddma.cpp:86`) |
   | **F2 tail axis bytes vs 32B** | 4 / 8 / 16 / 20 / 28 / 32 / 44 / 128 / 512 | mem's two-segment window `provablyEqual(outer.strides[dst], inner.extent)`: under `kAligned`, the outer segment's stride takes `Align(Z, 32/sizeof(T))` and the inner segment's extent is `Z`; when not divisible, they differ on the spot (from `Broadcast.cpp:275` on) |
   | **F3 dtype** | f32 / f16 / i32 / ui8 | How many elements fit in one 32B grade is decided by it; the same shape with another dtype crosses F2's boundary; `kDuplicateElementTypes` lacks ui8 (`Broadcast.cpp:109`, because in legacy ui8 binds to the wrapper overload rather than `AscendC::Duplicate`) |
   | **F4 whether the innermost axis is a broadcast axis** | brc / normal | The divide between forms A / B: `provablyLiteral(outer.strides[src], brcInner ? "1" : "0")`. **The only blocker on aligned shapes** (measured 28 / 28, all of this kind): the innermost broadcast axis has only 1 element on the source tile yet occupies a full 32B grade, so the source's stride on the next-inner axis is `32/sizeof(T)` rather than 1 |
   | **F5 broadcast segment topology** | Single segment / **adjacent** `[brc][brc][normal]` / **gapped** `[brc][normal][brc]` / all broadcast | The `broadcastSegments` list and `windowStart`. The adjacent grade was collected only on 2026-10-11 (rejected before), and today there is only one lit, `afir-broadcast-adjacent-brc.mlir`, with **zero numeric evidence**; all broadcast goes through the `Duplicate` grade |
   | **F6 blocking passes** | Single pass / multiple passes + tail block | The invariant that the split axis always lands on segment 0 (the `front()` of `getTileInnerAxis`); `materializeTailAwareTileSize`. In the two-segment window, `dst_k` is both the row length and the row pitch; if the split axis lands on the inner segment, it silently computes wrong |
   | **F7 inner whole-block element count** | ≤ 64 f32 / > 64 | The else branch of `broadcast.h`'s `BroadcastFirstDim` sets the mask in counter mode yet gives `dstRepeatStride` per row; anything beyond one repeat scatters to wrong addresses. A **known hard cap**; cells > 64 are expected-fail, not blind spots |
   | **F8 graph topology** | T1..T7, see below | `classifySegments`'s "exactly one source and exactly one destination"; `classifyNddmaDims`'s `plan.tensors.size() != 1`; descriptors on one SSA must agree (`InvalidBinding: conflicting canonical descriptors`); tmpBuffer contention; pipeline synchronization |
   | **F9 platform side** | mem / reg | Which side `ApiFamily` picks; the reg-side scheduler fuses `Load → Broadcast` into `Nddma`, so F1..F7 on the reg side first pass the `afir.nddma` gate |

   **F8's seven topologies** (today the probe has only T1, and E2E only T1 plus pure elementwise T0):

   | Code | Graph | What it can cross |
   |---|---|---|
   | T0 | `load → abs → store` (control) | Distinguishes "this boundary is broadcast-specific" from "it belongs to the transfer layer" — `afir.load`'s multi-segment transfer boundary belongs to the latter |
   | T1 | `load → brc → store` | The current baseline |
   | T2 | `load → brc → abs → store` | The broadcast result **enters computation**: brc's tmpBuffer contends with the downstream op's tmp, and `PIPE_V → PIPE_V` synchronization |
   | T3 | `add(load(y), brc(load(x))) → store` | **The most realistic inductor form**, with zero coverage today. Two operands' descriptors land on the same op, hitting directly "exactly one source and exactly one destination" and nddma's `tensors.size() != 1` |
   | T4 | `load → brc → brc → store` | The second brc's source is an **on-chip** tensor rather than the Load's result, and `globalAxisUnitStride` cannot answer for it |
   | T5 | One `brc` result with two consumers (diamond) | Descriptor consistency on the same SSA; the `Or`-unreachable invariant still holds under multiple consumers |
   | T6 | `load → brc → cast(f16) → store` | dtype changes mid-graph → the 32B grade changes within one graph; the crossing of F2 / F3 |
   | T7 | Two `store`s after `brc` (multi-output) | Multi-output offsets take each tensor's own stride |

3. Processing

   The matrix **does not fully cross-product**. A full cross-product of 9 factors is tens of thousands of cells, while there are only a dozen-odd criteria — the trimming rule is
   **"every criterion is isolated by at least one cell"**: one cell violates only one criterion (the predecessor document's mutation verification already stumbled once;
   "one cell violating two criteria at once, masking each other" makes the criteria look redundant).

   The concrete cut: F1..F4 and F6 are covered by the probe's shape × dtype sweep (already present, 380 cells); F5 by broadcast axis subsets
   (already present); **F8 opens a separate slice**: 7 topologies × 4 representative shape cells (one per quadrant of F2 × F4) × 2 dtypes
   ≈ 56 cells, not cross-producted with the 380.

4. Outputs

   The table goes into this document; the trimmed cell count goes into the probe code's comments (beside each shape group / topology, note which kind it governs, following the existing style).

### Functional Requirement 2: The Probe Gains Criterion Labels and the Graph Topology Dimension

1. Introduction

   Two things, independent of each other: the diagnostic must be readable as to **which criterion blocked it**; the sweep must have the **graph topology** dimension.

2. Inputs

   - Criterion labels: the `capability: no implementation` bucket today only says "this op has no implementation".
     Replace each `return failure()` of `classifySegments` / `classifyNddmaDims` with a labeled failure
     (the label is the **criterion name**, not a shape description), surfaced by the provider into the diagnostic.
     **It does not serve the probe only**: the reg side's 54 ui8 entries cannot be attributed today precisely because there are no labels.
   - Graph topology dimension: beside `BuildBroadcastGraph`, add the six graph-building functions T2 / T3 / T4 / T5 / T6 / T7,
     sharing the same "broadcast axes are determined by in being 1 on that axis and out not being 1" style.

3. Processing

   - The label adds one string construction only on the **failure path**; the success path does not change by one line (the success path is on the compile-time hot path);
   - The topology slice prints its own table separate from the existing sweep, keeping the trailing `tail=<N>B` / `inner=brc|normal` columns and adding `topo=T<N>`;
   - The probe still hooks into no `check-*` and remains an independent executable.

4. Outputs

   Two tables (shape sweep, topology slice), each row carrying status + criterion label + a signature column; the `kFailed` and `DRIFT` cells in the bucket counts are constantly 0.

### Functional Requirement 3: The Inventory Ratchet (Baseline Check-in + Comparison)

1. Introduction

   The probe asserts nothing today, so "has generalization advanced" can only be judged by a human comparing two printed outputs. This requirement checks the **expected state**
   into version control, making changes require explicit acknowledgment.

2. Inputs

   `test/probe/expected/mem.txt` and `reg.txt`: each line is `<signature> <ok|unsupported> [<criterion label>]`;
   the signature is `dtype shape_in->shape_out topo`, **without** the plan name, without SSA numbers, and without the call form.

3. Processing

   The probe gains `--expect <file>`: compare line by line; differences fall into three kinds with different dispositions —

   | Difference | Meaning | Disposition |
   |---|---|---|
   | A `kFailed` or `DRIFT` appears | Hard failure / capability and pattern drift | **Red**. These two are invariants and may never be non-zero under any circumstances (a verifier failure is not a fallback; rejection may only be rejected at the capability layer) |
   | Expected `ok`, measured `unsupported` | Generalization regression | **Red** |
   | Expected `unsupported`, measured `ok` | Generalization advance | **Red**, with a prompt "please update the baseline". Advances must also be signed explicitly once; otherwise the next regression has no anchor |
   | The criterion label changed while the status did not | Another criterion took over the blocking | **Red**, same prompt. This kind happens most easily quietly, and it means the original criterion's isolation is gone |

   **The ratchet records the whole graph's ok / unsupported, not the concrete plan.** Do not write the expectation as "which template was selected" —
   the plan is a performance choice of the cost model; pinning it amounts to using tests to force a result that should be decided by the cost model.

4. Outputs

   One command after `make -C build af-capability-probe -j 6` yields the verdict; a non-zero exit code is red. The baseline file's diff
   is this PR's generalization bill.

### Functional Requirement 4: CPU E2E Representative Cells and dtype Parameterization

1. Introduction

   Numeric evidence can only come from E2E. Cell count is build time, so **one cell, one reason**, and **pick only from the set the probe reports `ok`**.

2. Inputs

   One framework change: `add_mlir_e2e_cpu_case` gains a `DTYPE` parameter (today the dtype is burned into each `Case.cpp`;
   `load_axpy_half_store` got its f16 by copying an entire directory). It is a **consistency change**, not an opportunistic one:
   F3 is one of this design's factors; without parameterization one can only copy directories per dtype, and 4 dtypes × representative cell count doubles directly.
   `CaseConfig.h` is already generated by `file(GENERATE)`; adding one `kElementType` constant and one
   `using ElementType` suffices, and `KernelTest`'s reference value computation is already shape-based and dtype-independent.

   **Landed (2026-10-12)**: 8 cells were picked from the `ok` cells of the topology slice, all passing element by element, with zero regression on the existing 70 cells
   (`check-ut` / `check-lit` / `check-st` / `check-e2e` all green). Registered cell count 70 → 78.

   | New cell | Topology | Shape / dtype | One reason |
   |---|---|---|---|
   | `load_broadcast_abs_store_1x8` | T2 | `[1,8]→[128,8]` f32 | The broadcast result enters computation, form A |
   | `load_broadcast_abs_store_1x1x8` | T2 | `[1,1,8]→[4,4,8]` f32 | The downstream op computes on that on-chip tensor **after the multi-segment broadcast decomposition**; adjacent broadcast segments previously had only lit, and this is their first numeric evidence |
   | `load_broadcast_add_store_8x1` | T3 | `[8,1]+[8,128]` f32 | The most realistic inductor form; one op simultaneously carries a broadcast-origin on-chip tensor and an ordinary load-in one |
   | `load_broadcast_chain_store_1x1x8` | T4 | `[1,1,8]→[4,4,8]` f32 | The second broadcast pass's source is on-chip; the expected value is computed as **one** broadcast, and the equivalence itself is what is being tested |
   | `load_broadcast_cast_store_1x8` | T6 | `[1,8]→[128,8]` f16→f32 | The same axis string crosses both sides of the 32B boundary (tail axis 16B → 32B after cast) |
   | `load_broadcast_cast_store_1x1x8` | T6 | `[1,1,8]→[4,4,8]` f16→f32 | The dtype change stacked on the multi-segment decomposition |
   | `load_broadcast_two_output_store_1x8` | T7 | `[1,8]→[128,8]` f32 | Two Stores share one source, each computing its own GM offset (form A) |
   | `load_broadcast_two_output_store_8x1` | T7 | `[8,1]→[8,128]` f32 | Same as above, form B |
   | `load_broadcast_diamond_store_1x8` | T5 | `[1,8]→[128,8]` f32 | Broadcast as the fork point, form A; the fork point's result and `add`'s result share one non-queue `b<id>` |
   | `load_broadcast_diamond_store_8x1` | T5 | `[8,1]→[8,128]` f32 | Same as above, form B (the innermost axis is the broadcast axis; the plan places the broadcast elsewhere) |

   **The last two rows (T5) are not among the 8 cells above**; they were unlocked only after C-3 was closed (see Functional Requirement 6):
   that one first blocked on the binding layer's `alignment_bytes` and then on the non-queue resource's member layout; only after both fixes did it truly work.
   Also not among those 8 cells are `load_broadcast_abs_store_8x1` and `load_broadcast_cast_store_8x1`
   — unlocked by the single-element window change (commit `59a972e6`), belonging to C-1.
   Together with the elementwise side's `load_abs_diamond_store_128x8`, the registered cell count is now **83**.

   Two shared helpers were added when landing — the two existing broadcast cases had each hand-copied one, and adding 5 directories would mean copying 7 times:
   `support/E2eCase.h`'s `BindBroadcast` (graph-building side, character-for-character the same convention as the probe's same-named function) and
   `support/E2eCaseConfig.h`'s `BroadcastSourceIndex` (numbers side). The latter sits in `E2eCaseConfig.h`
   because `KernelTest` runs in the device-side binary and cannot include headers carrying `AscGraph`. **The two existing cases were
   not converted to use them** — that would be a rework unrelated to this requirement.

   The `DTYPE` parameter was **not done this round**: T6's green cell exists only on an f16 source, so hard-writing `DT_FLOAT16` in the directory suffices,
   with no requirement of "the same graph scanned over four dtypes" triggered. The line in the API Design section stays; add it when needed.

   The existing 6 cells (`Duplicate` ×2, form A, form B, form B multi-pass, four broadcast segments) are all kept.

3. Processing

   - The cascade forms live in **one** new directory expanded by parameters, not one directory per cell — they share the same reference value computation;
   - `CheckGeneratedKernel` must keep the `..._subgraph0_plan0` assertion: it is the only evidence of "no legacy fallback";
     without it, the whole case stays all green even after falling back;
   - **Do not assert "a certain API is absent"**: the same graph has four templates on the reg side; the appearance of `BroadcastExtend` is not evidence of fallback;
   - Expected values must be exactly representable in the target dtype (the f16 cell follows `load_axpy_half_store`'s choice).

4. Outputs

   One target per cell, `check-e2e-cpu-<name>`; element-by-element comparison. New cell count ≤ 8 per the table above; build time impact in "Performance".

### Functional Requirement 5: Registering the Known `afir.nddma` Gaps

1. Introduction

   The user-named "known yet-unimplemented nddma scenarios". Each entry gives **landing point, symptom, unlock conditions, and where the case is**,
   not just a "to be supported".

2. Inputs / Processing / Outputs (item by item)

   **N1  The scheduler-side `GenNddmaNode` missing the copy of `strides` — the single-point prerequisite of everything on the reg side**

   - Landing point: `autofuse/v35/optimize/template/nddma_template.cpp:111-112` copies only `repeats` and
     `vectorized_strides`, leaving `strides` describing the input **before** the broadcast;
   - Symptom: `afir.nddma` reports unsupported at `resultDescriptorIsSelfConsistent` (`Nddma.cpp:148`) and the whole graph falls back.
     **Measured on 2026-10-12: of the reg side's 380 graphs, 326 are rejected here, and not a single non-ui8 graph reaches broadcast.**
     The real victim is the downstream `afir.store`: `OffsetContext::strideOf` falls back to the local `strides`, so the GM offset takes the input's row pitch —
     **it compiles, runs to completion, and produces wrong results**, and only multi-block shapes reveal it (`[8,128]` with one block is all green;
     `[1024,128]` has 69 blocks with 131042 / 131072 elements wrong);
   - Unlock condition: the scheduler-side copies `strides` over too (from the same source as the other two items). It **changes legacy's own
     generation results at the same time**, so it must be verified separately against v35's ST suite, not slipped into a test PR;
   - Case ready: `test/e2e/cpu/cases/load_broadcast_nddma_store/` four cells (`[8,1]` / `[1,8]` / `[1024,1]` /
     `[1,2,1,8]`, each governing one kind; the reasons are written in that CMakeLists), and the `add_subdirectory` line at
     `test/e2e/cpu/CMakeLists.txt:73` is commented out today. Once N1 is solved, **just uncomment; no case file changes**.

   **N2  Dimensionality beyond `kNddmaMaxDims = 5`**

   - Landing point: `Nddma.cpp:86` / `:276`; over the limit reports unsupported, and legacy splits outer loops per its `CreateNddmaCall`;
   - Symptom: zero cases — no graph hitting it can be built today;
   - Unlock condition: first have a graph with **post-split** dimensionality ≥ 6. Note that "which dimensions it splits into" is not the segment count produced by axis merging:
     `classifyNddmaDims` makes **another cut** on top of the on-chip segments by GM contiguity, so rank 6 does not guarantee 6 dimensions;
   - The construction method given by this design: rank 6, with broadcast axes distributed at gaps (ensuring every segment breaks on the GM side). **Build it in the probe first**,
     confirm it really hits the `dims.size() > kNddmaMaxDims` label (the labels of Functional Requirement 2 exist exactly for such confirmation),
     and then decide whether it gets an E2E.

   **N3  The second origin `LoadToNddmaTemplate` (a load-in with a non-contiguous tail axis and not a single broadcast axis)**

   - Landing point: `afir.nddma` has two origins; this one emits the same wrapper, so `classifyNddmaDims` **does not require a broadcast axis**;
   - Symptom: **zero coverage, and today's probe cannot trigger it** — the reg side's elementwise control is 13 / 13 all ok
     (including tail-unaligned `[33,5]` / `[2,3,5,7]`), showing this origin was not triggered on those shapes;
   - Unlock condition: first know under what conditions the scheduler takes `LoadToNddmaTemplate`. **This is a "find out first, then start work" item**,
     not a case gap — adding shapes without knowing the trigger condition is laying bricks for a shape that may not exist (that round of 2026-09-23 already stumbled once).

   **N4  The reg side's two broadcast grades (`Extend` / `Duplicate`) have zero real-graph evidence**

   - Symptom: only lit. The reason is **not** whether the tail axis is aligned (the reg side closed tail-axis padding on 2026-10-11); it is N1 blocking upstream;
   - The only things reaching broadcast are ui8 (54 entries), and those 54 are rejected by another criterion whose identity **today's diagnostic cannot state**
     (both grades' dtype sets contain ui8). So N4's first step is Functional Requirement 2's criterion labels, not adding cases;
   - Unlock condition: N1 + criterion labels. With both in place, the reg side's E2E directly reuses those four cells of `load_broadcast_nddma_store`.

   **Ranking**: N1 is the single-point prerequisite; before it is solved, N4 cannot possibly advance, and N2 / N3 can only stay at "find out the trigger conditions".
   The mem side's ranking is unchanged: the largest single blocker is still the unaligned tail axis (requiring an API form change), and **the only blocker on aligned shapes is F4
   "the innermost axis is a broadcast axis"** (28 / 28).

### Functional Requirement 6: Measured Results of the Topology Slice and the Three Gaps It Exposed (2026-10-12)

1. Introduction

   The topology dimension is measured. **It broke on the spot two invariants that had previously been constantly 0** — `kFailed` (hard failure, not fallback) and
   `DRIFT` (the capability layer answers supported while the pattern fails). The 380-cell shape sweep had 0 on both sides, while the 112-cell cascade slice
   produced 26 hard failures and 4 drifts.

2. Inputs

   Gauge: `af-capability-probe --topo`, 12 topologies × 5 shape cells × f32/f16 (T4 can be built only on the two-broadcast-axes
   cell), 112 graphs in total, 11 seconds. mem side (Ascend910B1):

   | Topology | ok | Fallback | **Hard failures** | Notes |
   |---|---|---|---|---|
   | T0 control (no broadcast) | 10 | 0 | 0 | |
   | T1 baseline `brc → store` | 4 | 6 | 0 | Consistent with the 380-cell sweep's conclusion |
   | T2 `brc → abs` | 2 | 6 | **2** | `failed to legalize operation 'afir.abs'` (DRIFT) |
   | T3 `add(full, brc)` | 2 | 2 | **6** | `BindingConflict: node 'load0' ... incompatible tensor layout` |
   | **T3c control** (neither input has broadcast) | **10** | 0 | 0 | The binary operator itself is fine |
   | T4 `brc → brc` | 1 | 1 | 0 | f32 passes, f16 falls back |
   | T5 `brc` as the fork point | 0 | 0 | **10** | `InvalidBinding: conflicting descriptors for one canonical resource` |
   | **T5c control** unary fork + unary consumer | 0 | 0 | **10** | **Fails without broadcast too** |
   | **T5d control** binary fork + binary consumer | **10** | 0 | 0 | Same shape as the existing E2E `load_add_diamond_store` |
   | **T5e control** unary fork + binary consumer | 0 | 0 | **10** | |
   | T6 `brc → cast` | 2 | 6 | **2** | `failed to legalize operation 'afir.cast'` (DRIFT) |
   | T7 multi-output | 4 | 6 | 0 | In step with T1 — multi-output itself does not additionally block |

3. Processing

   Three gaps, each isolated by a control cell, not guessed from shapes:

   **C-1  `brc → computation` / `brc → cast` drifts on the "innermost axis is a broadcast axis" cell.** All four drifts hit
   `[8,1] → [8,128]` (form B, tail axis aligned), twice each on f32 / f16; on the other shapes T1 itself already falls back,
   so the downstream op never gets to report. **This is drift, not lack of capability**: the capability layer answered supported and only the pattern failed, while the repo's
   convention is that rejection may only be rejected at the capability layer. The landing point is how the elementwise / Cast patterns regard
   "the source is the on-chip tensor decomposed out of the two-segment window".

   **C-2  `add(full, brc)`'s queue conflict originates on that stride-0 Load.** (Changed to fallback; see below) T3's six cells hard-fail,
   while the control cell replacing the broadcast side with a whole-shape Load (T3c) passes all ten cells over five shapes. So it is not "the binary operator has two
   inputs"; it is that **a Load with a broadcast-axis stride of 0 and a whole-shape Load share one queue** (the diagnostic names
   `load0` exactly, `buffer_id=0 reuse_id=0`, saying two tensors with different layouts were placed into the same resource).
   **And it passes on `[8,1] → [8,128]`**, so it is not wholesale unsupported; some criterion answers wrong on the other layouts —
   there is a ready minimal reproduction (the probe's T3 / T3c pair).

   **Changed to a clean fallback (not fixed into support).** Field-by-field instrumentation measured that what disagrees is the **tensor view**:
   one side `repeats = [128, ...] strides = [8, ...]` (whole-shape Load), the other side
   `repeats = [1, ...] strides = [0, ...]` (a Load with broadcast-axis stride 0).
   `CheckResourceCompatibility`'s equality assertion presumes "tensors on the same queue today are necessarily the same
   tile"; broadcast breaks that, so a legal schedule is judged a `BindingConflict` hard failure without fallback.
   Changed to: when the difference **can be explained by stride 0**, report `emitCapabilityShortfall` (whole-graph fallback to legacy);
   what cannot be explained remains a hard failure. The criterion is written narrow to preserve the half of "the scheduler really did give two views that do not match";
   the UT `BroadcastTileSharingOneQueueIsCapabilityShortfallNotConflict` pins this with a pair of assertions.
   **It was not fixed into support**: measured, after relaxing that assertion these six cells do not become ok; they go on to report
   `afir.broadcast` unsupported — the real blocker is broadcast's own shape criterion, so relaxing merely swaps the hard failure for
   another rejection, not one more graph compiles, and there is nothing numeric to verify. Supporting it requires first closing that quadrant.

   **C-3  The ten hard-failing cells of "`brc` as the fork point" have nothing to do with broadcast; the criterion is "the fork point is unary".** Three control cells clamp it down:
   T5d (fork point binary, consumer binary, same shape as the existing green case `load_add_diamond_store`)
   passes all ten; T5c (unary fork + unary consumer) and T5e (unary fork + binary consumer) fail all ten each.
   **What varies is the fork point, not the consumer, and not broadcast** — `afir.broadcast` hangs along only because it is also in the
   single-input single-output grade. This is a gap predating this requirement, to which the existing case set is fully blind (the only diamond case's fork point is
   `Add`).

   **Fixed (2026-10-12, immediately after this round).** The criterion sits in `registerResource`: a unary fork point's result is placed by the scheduler into a
   **non-queue compute buffer**, and a unary op's tmp buffer shares **the same id space** with ordinary compute buffers
   (see that comment in `ScheduleToAfir`), so the two can land on the same `b<id>`. That place previously required
   the descriptors on the same storage to be character-for-character identical, while these two differ only in `alignment_bytes` (the tmp buffer is fixed at 32 by the
   bridge; the compute buffer is -1), so the whole graph reports
   `InvalidBinding: conflicting descriptors for one canonical resource`.
   **The earlier guess of "unary reuses the input buffer in place" does not hold** — of the two conflicting descriptors, one is a tmp buffer and
   the other is the next op's result, unrelated to the input.
   It is invisible on a linear chain: there, a unary result goes straight into a queue, and on the non-queue side there is only the tmp buffer, so
   "the fork point is unary" is the condition that squeezes a second tensor into non-queue space.
   The fix changes `alignment_bytes` from an "identity field" to a "requirement field": it states a tensor's byte requirement on this storage
   (-1 = no requirement); when multiple tensors share it, take the least common multiple, analogous to `slot_count` taking the max.
   On the legacy side, every TBuf's bytes already go through `BlkAlign<uint8_t>`, and taking 32 matches it.
   Measured: T5c / T5e pass all ten cells each; the new E2E cell `load_abs_diamond_store` (differing from
   `load_add_diamond_store` only in the fork point) has correct numbers.


   **T5 (broadcast as the fork point) still cannot be collected, but the reason changed, and it is another gap.** After unbinding, it
   reached the next layer and exposed a contradiction previously unreachable: the on-chip resource's byte count is filled by ATT into `b<id>_size`,
   that number being `max(per tensor of the same id) ⊔ Σ(same reuse group)`, while MLIR's
   `materializeLocalMember` lays out the members of the same group **sequentially** (the next one's offset = the previous offset + the previous
   byte count). So when two members with `reuse_id = -1` are in the same group, ATT gives the max and MLIR wants the sum,
   and the second member's offset lands outside the resource. **The failure mode is not an error but a runtime out-of-bounds abort** —
   on the CPU simulator the exact words were `offset is 32, which can not be larger than data len 32`, and not one byte of output
   was written (the sentinel value left as is). T5's `[1,8] -> [128,8]` f32 is measured to be exactly this shape: the fork point's result and
   `add`'s result both land on the non-queue `b1`, neither carrying a reuse_id.
   **Also fixed.** The fix is not a rejection but laying out by each member's own `view.offset`: for two members with `reuse_id = -1`
   both offsets are 0, meaning "reusing this storage in time", and legacy emits exactly one in-place computation for this shape
   (`Add(dst, dst, other)`). Previously `materializeLocalMember` accumulated offsets for queue and non-queue alike —
   correct on queues (accumulation is laying out slots), while on non-queue it required `b<id>_size` to be the sum of member byte counts,
   and that number is given by ATT as `max(per tensor of the same id) ⊔ Σ(same reuse group)`.
   "One buffer, one storage; member size and resource size are the same number" was already written on
   `materializeLocalMemberSize`'s non-queue branch, so this aligns two places rather than establishing a new rule.
   The impact surface is only non-queue multi-member groups; before the change there were 0 in the green cases.
   T5 thereby becomes "4 cells ok, 6 cells reporting `afir.broadcast` unsupported", the same profile as T1 / T2 / T6 / T7; the new E2E `load_broadcast_diamond_store` in two cells (form A `[1,8] -> [128,8]` and form B
   `[8,1] -> [8,128]`) has correct numbers. **It is this item's only numeric evidence** — before the change this graph reported no error;
   it simply wrote not one byte of output.

4. Outputs

   Three items go into "next steps", each with a minimal reproduction (a pair of cells in the probe). **C-3 does not belong to this requirement**:
   it is not a broadcast generalization gap; it belongs to the elementwise line; this design is only responsible for measuring and isolating it — it was fixed in an
   independent change immediately after this round, as above.

   Thereby, `afir.broadcast`'s cascading usable surface today is: **the broadcast result can enter computation, can change dtype, can be written to
   multiple outputs, can chain two passes, and can even serve as the fork point; but all of it holds only in the "tail axis aligned" quadrant.**
   This sentence is jointly supported by the 12 broadcast cascade E2E cells plus the 112-cell inventory, not inferred.

   "The innermost axis is not a broadcast axis" is **no longer the boundary of the usable surface**: T2 / T6's form B was closed by the single-element window change
   (commit `59a972e6`), and T5's form B has the E2E
   `load_broadcast_diamond_store_8x1`. The remaining unsupported cells' criterion is the tail axis byte count —
   f16's `[1,8] -> [128,8]` tail axis 16B and `[1,5] -> [33,5]` tail axis 20B, both under 32B.
   That one is a real hardware invariant (violating it silently computes wrong), so part of it **should be rejected in the first place**;
   it is not a gap waiting to be closed.

## Nonfunctional Requirements

### Maintainability

- Beside each shape group / topology of the probe, it must be written which kind it governs (the existing style already does this); "casually add a shape" is not accepted;
- The baseline file records only signatures and states, not plans, SSA numbers, or call forms — those drift with scheduling order; pinning them amounts to changing the baseline on every change;
- The cascade E2E share one reference value computation, not copied per form.

### Testability

- The three carriers' exits differ: the `VectorPlan` structure (UT), AscendC text (lit), kernel execution results (E2E),
  and the whole-graph state inventory (probe). One question is answered on exactly one layer;
- The ratchet itself needs mutation verification: hand-edit one line to flip some cell from `ok` to `unsupported`, and the comparison must go red.

### Portability

No new platform judgments. The platform dimension goes through the existing two-way dispatch (`soc_version` + NpuArch), with numbers taken from profile files.
The CPU simulator and the NPU compile the same `dav_c220` header, so this batch of cases needs no NPU.

### Reliability

- The probe does not touch product code paths; the criterion labels add one string construction only on failure paths;
- The ratchet's two invariants (`kFailed` constantly 0, `DRIFT` constantly 0) go red on comparison failure, with no "known failure" whitelist allowed.

### Cross-Feature Impact

Item by item per `docs/guidelines/cross_feature_check.md`:

| Scenario | Applicability | Analysis |
|------|--------|----------|
| SuperKernel Python API | Not applicable | All changes are in `autofuse/mlir/test/`; `super_kernel/` is untouched |
| SuperKernel C++/AOT API | Not applicable | No exported symbols added; `libascendsk.so` untouched |
| Autofuse graph optimization | **Applicable (read-only)** | Cases produce graphs through `Optimizer::Optimize`, changing no pass. N1's unlock **would** change the scheduler (`GenNddmaNode`) and is excluded from this round's scope, with a note that it must be verified separately against v35 ST |
| Autofuse Codegen/Backend | **Applicable (read-only)** | Goes through `RunMlirCodegen`, changing no codegen. The criterion labels are **diagnostic text** changes that do not change verdicts; confirm no existing lit CHECK matches the diagnostic text verbatim |
| AscendC API / Runtime interaction | Not applicable | No new `rt*` / `aclrt*` calls; E2E runs the CPU simulator |
| Python/C++ mixed bindings | Not applicable | `autofuse/compiler/py_module/` untouched |
| Build and packaging | **Applicable** | `AddCpuCase.cmake` gains the `DTYPE` parameter, plus new case directories and `add_subdirectory`. Confirm `--no-autofuse` and incremental builds are unaffected; the probe still enters no `check-*` target, so CI duration is unchanged |
| Testing and coverage | **Applicable** | The entirety of this design |
| Performance and logging | **Applicable (weak)** | The build time of ≤ 8 new E2E cells, see "Performance"; no logging enabled by default |
| Compatibility | **Applicable (weak)** | `DTYPE` is an **optional** parameter defaulting to f32; the existing 70 registered cells change not one line |

## Performance

### Compilation Duration

- Probe: **measured 0.23 s / graph** (393 graphs, 89.8 s). Counting the F8 slice as ≈ 56 cells, the increment is ≈ 13 s; one run per side
  totals still within 4 minutes. It hooks into no `check-*` and enters no CI duration;
- CPU E2E: one generator executable + one kernel compilation per cell. Today 70 registered cells (59 directories hung on
  `check-e2e-cpu`); ≤ 8 new cells ≈ **+11%**. Per-cell time **to be measured** (not measured this round; not fabricated);
- `DTYPE` parameterization adds no cells; it merely replaces "copy a directory to change dtype" with a parameter.

### Execution Performance

No runtime paths involved. The criterion labels exist only on failure paths, and failure paths end with a whole-graph fallback to legacy, once per graph.

### Memory and Artifact Size

One executable per E2E cell (existing magnitude), ≤ 8 new cells. Two baseline files of plain text, ≈ 400 lines each.
They enter neither the run package nor the wheel.

## API Design

### Description of New/Modified APIs

All are test-side APIs, with no external ABI/API:

| API | Form | Compatibility |
|---|---|---|
| `add_mlir_e2e_cpu_case(... DTYPE <name>)` | A new **optional** single-value parameter, default `float`; the generated `CaseConfig.h` gains one `kElementType` and `using ElementType` | The existing 70 registered cells change not one line |
| `af-capability-probe --expect <file>` | A new optional parameter; without it the behavior is character-for-character today's (print only, exit code 0) | No callers |
| `af-capability-probe --topo` | A new optional parameter running only the F8 slice | Same as above |
| Criterion labels | `classifySegments` / `classifyNddmaDims`'s failures return with labels, surfaced by the provider into the diagnostic | **Diagnostic text changes**: grep the existing lit for CHECKs matching the original text |

### API Check Items

| Check Item | Sub-item | Involved | Description |
|--------|----------|----------|------|
| API description | Whether API review is required | No | Test-side APIs |
| API description | Whether supplementary documentation is required | Yes | This document + the run instructions in the probe file header |
| API compatibility | Whether behavior is compatible | Yes | Both `DTYPE` / `--expect` are optional; default behavior unchanged |
| API compatibility | Whether ABI/API is compatible | No | No exported symbols |
| API constraints | Whether errors are clearly reported when constraints are violated | Yes | A `DTYPE` value it does not recognize gives `message(FATAL_ERROR)` (following the existing `PLATFORM` style); missing / extra baseline lines are reported line by line |
| API testing | Whether standalone API test cases are required | Yes | The ratchet's mutation verification (hand-flipping one cell must go red) |

## Software Design

### Key Data Structures

- One probe line: `{dtype, shape_in, shape_out, topo, status, criterion_label, tail_bytes, inner_is_brc}`.
  Today it is a string assembled by `snprintf`; after adding two columns it becomes a struct + one formatting site, easing field-by-field comparison with the baseline;
- One baseline line: `<signature> <state> [<label>]`, the signature being the first four fields. **Nothing beyond state and label is recorded.**

### Key Technologies/Algorithms

The ratchet's comparison is a line-by-line set comparison, not a text diff: order is decided by the sweep's loop order, and adding one dtype or shape
shifts everything. Index by signature, reporting missing / extra / state-changed / label-changed as four separate kinds.

### Process Design

The main flow is in "Overall Introduction". Two exception flows:

- The probe segfaults on some graph → progress is printed to stderr and flushed per graph, so one can see which graph it hung on (existing behavior).
  A wrong `LD_LIBRARY_PATH` is exactly this phenomenon; check that line first;
- A missing baseline file → `--expect` errors and exits 2, never silently passing.

### Changes to Submodules

| Directory | Changes |
|---|---|
| `test/probe/` | Six graph-building functions, the criterion label column, `--expect` / `--topo`, `expected/{mem,reg}.txt` |
| `test/e2e/cpu/AddCpuCase.cmake` | The `DTYPE` optional parameter → `CaseConfig.h` |
| `test/e2e/cpu/cases/<new directory>/` | The cascade representative cells (T2..T7) in one directory, expanded by parameters |
| `test/e2e/cpu/cases/load_broadcast_segmented_store/` | Adds the adjacent broadcast segment and rank 5, two cells |
| `test/e2e/cpu/CMakeLists.txt` | The new directory's `add_subdirectory`; after N1 unlocks, uncomment the nddma line |
| `test/lit/conversion/` | Structural cases of the cascade forms (limited by lit's minimal func; see "Design Constraints") |
| `conversion/AFIRToAscendC/Implementations/Broadcast.cpp` / `Nddma.cpp` | **Only** failures return with labels; not one line of verdict changes |

### Error Handling

#### System Errors

The probe's `GmAlloc` / file-open failures follow the existing style (`FAIL()` and freeing what was allocated). Baseline file read failure exits 2.

#### API Errors

A `DTYPE` value it does not recognize gives `FATAL_ERROR` at CMake configure time; ratchet differences exit 1 with a non-zero code, printing the four kinds of differences separately.

## Security Check

Per `docs/guidelines/编码红线.md`:

- **Hardcoded sensitive information**: none. Test data is obviously placeholder values like `index * 0.25 - 3.0`, with no keys / addresses / accounts;
- **External inputs as indices**: E2E shapes come from CMake-generated constants, and `AddCpuCase.cmake` already validates "positive integers,
  element counts fitting in uint32_t"; the probe's shapes are literals in code;
- **Integer overflow**: the largest new cell's element count is `[2,3,5,7,32] = 6720`, far from the boundary; `DTYPE` changes `sizeof`,
  while the element-count validation on the CMake side counts elements, independent of dtype;
- **Resource release**: `KernelTest`'s allocation failure path frees one by one per the existing style; the probe's `StderrCapture` is already RAII
  and non-copyable;
- **ABI/API compatibility**: no exported symbols; `DTYPE` is optional;
- **Graph rewrite equivalence / determinism**: this time no pass changes. The ratchet's comparison indexes by signature, not depending on container traversal order;
- **Hardcoded chip types**: the platform dimension goes through the existing two-way dispatch, with no new chip name judgments. No chip names appear in the probe file or lit stable ids;
- **runtime / AscendC lifecycles**: no such calls added.

## Compatibility Check

- `DTYPE` optional, defaulting to f32 → the existing 70 registered cells unchanged;
- The probe without the new parameters behaves character-for-character identically;
- `build.sh` parameters, installation paths, dynamic library names, and the Python package are unchanged;
- **The criterion labels change diagnostic text** — the only change that might affect existing cases: the first landing step is to grep
  `test/lit/` for CHECKs matching the original text `has no supported Ascend implementation`.

## Test Design

### Test Boundary

- **Entries**: `af-capability-probe` (whole-graph inventory), `af-opt` running the conversion pipeline (lit),
  `check-e2e-cpu-<name>` (numbers), and `collapseVectorizedAxes` (called directly in UT);
- **Exits**: inventory lines (probe), AscendC text (lit), kernel execution results (E2E), `VectorPlan` (UT);
- **Stubs**: none. The probe and E2E run the real scheduler; lit uses handwritten AFIR;
- **Verification data**: E2E reference values are recomputed on the host by shape (the existing `KernelTest` style is already so, independent of dtype);
- **Construction methods not in this round are recorded here** (the symbolic size dimension): `AscGraphBuilder::Sym` registers the runtime size name and
  then passes it as the axis size to `Loops`. The expected direction is `provablyEqual` failing → sealing the segment → one more loop rather than wrong numbers;
  first confirm that a `tiling_param` newly created in conversion can legalize.

### Test Case Design

| Test Category | Key Test Item | Test Method | Case Type |
|----------|------------|----------|----------|
| Functional | F1..F7 each cell's support recomputable | The probe's 380 cells + `--expect` comparison | Inventory |
| Functional | F8's seven topologies' support | The probe's `--topo` slice ≈ 56 cells | Inventory |
| Functional | Adjacent broadcast segment `[brc][brc][normal]` computes correctly | `[1,1,8] → [4,4,8]` element by element | E2E |
| Functional | Rank 5 multi-segment decomposition computes correctly | `[2,3,5,1,32] → [2,3,5,7,32]` | E2E |
| Functional | Broadcast as one operand of a binary | T3 `add(y, brc(x))` | E2E |
| Functional | The broadcast result enters computation (tmp contention + `PIPE_V` sync) | T2 `brc → abs` | E2E |
| Functional | Broadcast chained, source on-chip | T4 `brc → brc` | E2E |
| Functional | One brc, two consumers, descriptor consistency | T5 diamond | E2E |
| Functional | dtype changes mid-graph | T6 `brc → cast(f16)` | E2E |
| Functional | The segmented grade's f16 numbers | `[8,1] → [8,128]` f16 | E2E |
| Exception | Hard failures / drift constantly 0 | The probe's two buckets; comparison goes red | Inventory (invariants) |
| Exception | A cell expected ok regresses | `--expect`'s second kind of difference | Inventory |
| Exception | The blocking criterion swapped while the state did not | `--expect`'s fourth kind of difference | Inventory |
| Exception | Inner whole block > 64 f32 (F7's hard cap) | The probe records it as expected-fail, **no E2E written** (the CPU simulator `SIGABRT`s) | Inventory |
| Exception | N2 dimensionality ≥ 6 | The probe builds a rank 6 gapped broadcast, confirming it hits the `kNddmaMaxDims` label | Inventory |
| Compatibility | The existing 70 registered cells' generated kernels character-for-character unchanged | Run once before and after changing `AddCpuCase.cmake`, copying `kernel.cpp` for a character-for-character diff | E2E |
| Compatibility | Existing lit does not match diagnostic text verbatim | grep + full `bash ./mlir-test.sh` | lit |
| Cross-feature | The reg side's four cells' numbers after N1 unlocks | Uncomment `CMakeLists.txt:73`, changing no case file | E2E (pending) |
| Performance | The new cells' build time | `check-e2e-cpu` wall time before/after comparison | Manual verification |

**Mutation verification plan** (following the predecessor document's three dispositions: blind spot / redundancy / conservative boundary):

| Mutation | Expectation | Disposition when not red |
|---|---|---|
| Hand-edit one cell's expected state | The ratchet goes red | If it cannot go red, the comparison is not wired up; fix the comparison first |
| Delete some criterion label | The ratchet's fourth kind of difference goes red | — |
| F4's source stride form judged backwards | In the probe, aligned cells shift from 52 ok | — |
| The cascade E2E's reference values computed on the wrong broadcast axis | The corresponding cells go red | If not red, that cell's shape cannot distinguish (one-dimensional degeneration); change the shape |
| The adjacent broadcast segment criterion changed back to "reject" | `[1,1,8] → [4,4,8]` goes red | If not red, that cell does not take that path; first confirm the label it hits |

**One rule written here, because it is the easiest to violate**: **cells the probe reports `unsupported` must not be written as E2E.**
After fallback, `GenerateForInductor` returns success and the numbers are all correct anyway — that is fake green; the `..._subgraph0_plan0` assertion
can only prove "no fallback", not "correctly rejected". The evidence of rejection is in the inventory.

### Test Commands

```bash
# 1. Probe (not hooked into check-*, run manually; start only one at a time)
make -C build af-capability-probe -j 6
LP=$(grep -ho 'LD_LIBRARY_PATH=[^";]*' \
     build/autofuse/mlir/test/e2e/cpu/cases/load_add_store/CTestTestfile.cmake | head -1 | sed 's/^LD_LIBRARY_PATH=//')
AF_ENABLE_MLIR_CODEGEN=1 LD_LIBRARY_PATH="$LP" \
  build/autofuse/mlir/test/probe/af-capability-probe \
  --expect autofuse/mlir/test/probe/expected/mem.txt
AF_ENABLE_MLIR_CODEGEN=1 LD_LIBRARY_PATH="$LP" \
  build/autofuse/mlir/test/probe/af-capability-probe --reg-base \
  --expect autofuse/mlir/test/probe/expected/reg.txt
```

```bash
# 2. Full lit + UT (local wrapper script, carrying its own LLVM_BUILD_DIR / CANN environment)
bash ./mlir-test.sh
```

```bash
# 3. Single E2E cell (do not run the generator manually: a wrong library path silently falls back to legacy)
make -C build check-e2e-cpu-load_broadcast_segmented_store_1x1x8 -j 6
```

Expected results: on both sides the probe's `kFailed` / `DRIFT` are 0 and match the baseline (exit code 0);
`mlir-test.sh` all green; every `check-e2e-cpu-*` equal element by element.

## Acceptance Criteria

1. **The factor table lands**: F1..F9's every value states in the probe code or the E2E CMakeLists comments which kind of criterion it governs,
   with no reasons like "looks richer";
2. **The inventory is recomputable**: `--expect` exits 0 on both sides; the baseline files enter version control, and the PR's diff is the generalization bill;
3. **The two invariants**: the `kFailed` and `DRIFT` buckets measured 0 (this round's baseline already satisfies it: 0 each across 773 graphs on both sides);
4. **The F8 topology dimension is measured (achieved 2026-10-12)**: the 12 topologies (including 4 controls) each have inventory lines; every `ok` kind
   has E2E numbers (8 cells, passing element by element), and the three hard-failing kinds each have control cells isolating them;
5. **All new E2E cells are picked from the `ok` set**, and each cell's CMakeLists carries one line of "which kind it governs";
6. **Zero regression on existing cases**: the 70 registered cells' generated kernels character-for-character unchanged (generated once before and after changing `AddCpuCase.cmake` for comparison);
   `mlir-test.sh` all green;
7. **The four nddma gaps are registered**, each with landing point, symptom, unlock conditions, and case location; N1 notes "one scheduler-side line + separate v35 ST verification",
   `load_broadcast_nddma_store`'s four cells stay ready, and unlocking changes only the `add_subdirectory` line;
8. **Every mutation verification has a disposition**, with not-red ones filed under one of blind spot / redundancy / conservative boundary, leaving no unreasoned "not red but kept" cells;
9. This document cross-references the "generalization weight" section of the `2026-09-28` one; that section's "reg side 48/48 all rejected and none reaches
   broadcast" is corrected per this round's measurement to **326 rejected at `afir.nddma`, 54 rejected at `afir.broadcast` (all ui8)**.

---

### Design Document Check Results

- [x] **Cross-feature impact**: filled in per `cross_feature_check.md` item by item (see "Cross-Feature Impact"). Three applicable items:
      Autofuse graph optimization / codegen are **read-only** (this round changes no pass or codegen verdict, only diagnostic text), build and packaging
      (`AddCpuCase.cmake` gains an optional parameter + new case directories), and testing and coverage (the entirety of this design).
      N1's unlock would change the scheduler and affect legacy's generation results, explicitly excluded from this round's scope.
- [x] **Coding red lines**: checked per `编码红线.md` (see "Security Check"). No hardcoded sensitive information or chip type judgments;
      external inputs as indices reuse `AddCpuCase.cmake`'s existing validation; resource release follows the existing RAII and failure path style;
      no exported symbols, hence no ABI/API impact; graph rewrite logic unchanged, and the ratchet comparison does not depend on container traversal order.
- [x] **Test design**: the four layers' division of labor — inventory (probe 380 + 56 cells, with the baseline ratchet) / E2E (≤ 8 new numeric cells, all picked from the `ok` set) /
      lit (structure) / UT (`VectorPlan`) — plus five mutation verifications and three not-red dispositions.
- [x] **Performance evaluation**: probe **measured 0.23 s / graph** (393 graphs, 89.8 s), F8 slice increment ≈ 13 s, and not entering CI targets;
      E2E adds ≤ 8 cells ≈ +11% build volume, with per-cell time marked as to-be-measured and no numbers fabricated; no runtime paths or new logging involved.
