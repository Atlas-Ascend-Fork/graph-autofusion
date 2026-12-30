# Introduction

## Purpose

This document describes the design of the new `CyclicExternalLiftPass` (cyclic external lift) pass introduced in the Autofuse graph optimization stage. The pass moves the "contiguous outer-axis Broadcast following Load/Gather inside a loop" to before Store, eliminating the broadcast overhead incurred on every loop iteration. The target audience is Autofuse graph-optimization and codegen developers and reviewers; the goal is for the reader to understand the pass's trigger conditions, rewrite semantics, fail-closed boundaries, and test coverage.

## Scope

This design covers only the Autofuse optimize graph-optimization layer:

- New `cyclic_external_lift_pass.{h,cpp}` and the broadcast-view utility `broadcast_view_utils.h`;
- Extraction of broadcast-view helpers from `broadcast_backward_pass.cpp` down into `broadcast_view_utils.h`, renaming `TensorInfo` to `BroadcastTensorInfo`;
- Pass registration and ordering in the V1/V2 PassRunner.

Out of scope: the GE-side `CyclicExternalLiftPass` (GE maintains its own copy), SuperKernel, codegen/tiling algorithm changes, and changes to Inductor ascir lowering graph forms.

# Overview

## Software Overview

### Project Introduction

The cyclic-external-lift capability was first implemented in GE's autofuse post_process (adaptation-related passes). Graphs lowered through the Inductor path do not go through that GE pass, so the in-loop broadcast overhead cannot be eliminated. This pass ports the capability into the Autofuse optimize stage so that Inductor-originated graphs are also covered.

The lifted graph form is `Data → Load/Gather → Broadcast (outer-axis contiguous expansion) → compute → Store → Output`. In multi-core/UB scenarios, Broadcast immediately following Load means the broadcast is re-executed on every loop iteration; moving it before Store lets the loop body operate only on the compact form, with broadcast performed once before output.

### Product Environment Introduction

This pass belongs to the Autofuse optimize component and runs during AscIR graph optimization. It adds no CANN Toolkit, AscendC, runtime, or Python interface. Build integration is handled by `autofuse/optimize/CMakeLists.txt` via `GLOB_RECURSE`, so new `.cpp` files are picked up automatically without explicit registration.

## Software Functionality

1. Identify liftable graphs whose Broadcast chain follows Load/Gather (Cast may be interleaved);
2. Collect the broadcast axis set and lift only "outer-axis contiguous, consistent input repeats" broadcasts;
3. Delete the in-loop Broadcast nodes and collapse the corresponding axis repeats/strides;
4. Re-insert the Broadcast chain before Store along the broadcast axes and re-order the topology;
5. Fail-closed: return SUCCESS without mutation when any condition is not met.

## Design Constraints

- Do not change codegen/tiling algorithms; re-inserted Broadcast nodes rely on the existing Broadcast codegen expansion;
- Preserve data-edge equivalence and determinism of graph rewrites (coding redlines Autofuse 3, 5);
- Do not add external interfaces or default-on high-frequency logging (coding redline 6);
- Keep the fail-closed semantics consistent with the GE version, while adapting the implementation layer to AF's AscGraph/ScheduleUtils.

## Assumptions and Dependencies

- The view helpers extracted from `broadcast_backward_pass` (e.g. `GetPeerOutNodeSafe`/`GetOutputTensorAttr`) remain semantically identical;
- The Broadcast chain after Load is assumed to be "expand one axis per node", the same precondition the GE version relies on;
- Inductor-lowered graphs satisfy the `Load→Broadcast→…→Store` form; this assumption is verified by E2E ST (see test design).

# Requirements Analysis and Design

## Overall Introduction

A single pass run performs one read-only whole-graph scan plus a few local rewrites. The control flow first probes the whole graph to decide whether lifting is possible (fail-closed), and only after confirmation deletes nodes, updates attributes, and re-inserts nodes. In the data flow, only the Broadcast position is moved; the operator set and dependency relations are unchanged.

## Functional Requirements

### Functional Requirement 1: Contiguous Outer-Axis Broadcast Lifting

1. Introduction

   Move the contiguous outer-axis Broadcast chain following Load to before Store.

2. Input

   An AscIR fused subgraph containing `Load`/`Gather` and several `Broadcast` nodes, where the broadcast chain may interleave single-input `Cast`.

3. Processing

   - Iterate over all Broadcast nodes, walk back along the peer edge to Load/Gather, confirming "Broadcast precedes compute";
   - Collect broadcast axis ids, map them to graph-level axis indices; require `*axis_index.rbegin() + 1 == axis_index.size()` (outer-axis contiguous);
   - Verify that all Loads have consistent input repeats on the broadcast axes;
   - Verify that the repeat differences of non-Data/Scalar/Output/Broadcast/Load/Cast/Gather nodes versus graph-level repeats (view-op special axes) do not fall within the broadcast axes;
   - Verify that Store's dtype is supported by Broadcast;
   - Delete Broadcast and collapse repeat=1, stride=0 on the broadcast axes for non-Store/Data/Scalar/Output nodes;
   - Re-insert the Broadcast chain before Store along the broadcast axes and re-sort the topology.

4. Output

   The rewritten graph: in-loop Broadcast nodes are gone, a Broadcast chain is added before Store, and the topology order is refreshed.

### Functional Requirement 2: Fail-closed Skip

1. Introduction

   When any condition is not met, the pass leaves the graph unchanged and returns SUCCESS.

2. Input

   Any graph that does not satisfy the preconditions above.

3. Processing

   Check in order: reduce presence, Broadcast position, UB-scalar input, outer-axis contiguity, repeat consistency, view-op axis position, dtype support. On a hit, return SUCCESS (no mutation) and log the reason via `GELOGI`.

4. Output

   The original graph unchanged.

## Non-functional Requirements

### Maintainability

View helpers are centralized in `broadcast_view_utils.h`, shared by `cyclic_external_lift_pass` and `broadcast_backward_pass` to avoid duplication.

### Testability

New UT covers the positive path and five skip branches; backend E2E ST covers generated-kernel execution. The test framework reuses `autofuse/tests/ut/optimize` and `autofuse/tests/st/backend_e2e`.

### Portability

No chip/platform/framework special-casing; pure ascir graph operations; registered in both V1 and V2 pipelines.

### Reliability

The pass is overall fail-closed. Note: some internal invariants use `GE_ASSERT_*`; if the preceding guards do not cover an edge form of a real model, compilation aborts instead of skipping (see Error Handling).

### Cross-feature Impact

Per `cross_feature_check.md`:

| Dimension | Verdict | Notes |
|-----------|---------|-------|
| SuperKernel Py/C++ | N/A | Pure Autofuse graph pass |
| Autofuse graph optimization | Applicable | Delete/insert Broadcast, change repeat/stride, re-order topo |
| Autofuse Codegen/Backend | Applicable | Re-inserted Broadcast chain before Store must be expanded by codegen |
| AscendC/Runtime | N/A | No runtime/aclrt/AscendC calls |
| Python/C++ binding | N/A | No pyautofuse/CPython impact |
| Build & packaging | N/A | GLOB auto-collects new files |
| Test & coverage | Applicable | New UT/E2E ST; 80% coverage gate |
| Performance & logging | Applicable | Four whole-graph scans of compile-time cost; GELOGI only on fail-closed branches |
| Compatibility | Applicable | Graph rewrite fail-closed on uncovered forms, see below |

## Performance

### Compile Time

A single run contains several whole-graph traversals (GetBroadcastAxis / GetViewOpSpecialIndex / IsDtypeNotSupport / CheckBroadcastAxisInputRepeat / DelBroadcastInfo / InsertBroadcastNode), all O(node count). For Inductor hot models, only liftable graphs reach re-insertion; fail-closed branches return early.

### Execution Performance

Positive gain: eliminates in-loop broadcast instructions, letting the loop body process the compact form. Negative cost: one extra Broadcast before Store, executed only at output time.

### Memory and Artifact Size

No new resident structures; `BroadcastTensorInfo` is a stack-local temporary.

## Interface Design

### Added/Modified Interfaces

- `class CyclicExternalLiftPass : public BaseGraphPass`, implementing `Status RunPass(AscGraph &graph)`;
- `broadcast_view_utils.h` adds inline utilities: `GetOutputTensorAttrAt`/`GetTensorInfoAtOutput`/`IsUbScalar`/`GetAllBroadcastAxes`/`DeleteNodeWithRelink`/`InsertBroadcastBeforeNode`, etc.

### Interface Checklist

| Item | Sub-item | Involved | Notes |
|------|----------|----------|-------|
| Interface | Needs interface review | No | Internal pass, no external interface |
| Interface | Needs documentation | Yes | This document |
| Compatibility | Behavior compatible | Yes | Only adds a pass, no existing behavior change |
| Compatibility | ABI/API compatible | Yes | Helper extraction does not change signatures |
| Constraints | Clear error on violation | Partial | Fail-closed branches use GELOGI; invariants use GE_ASSERT |
| Test | Needs standalone interface case | No | Covered by UT |

# Software Design

## Key Data Structures

`BroadcastTensorInfo` (axis/repeats/strides/dtype/sched_axis/broadcast_info), renamed from `TensorInfo` in `broadcast_backward_pass.cpp` and extracted; stack-local temporary, no lifecycle management burden.

## Key Techniques/Algorithms

- Broadcast axis collection: `GetAllBroadcastAxes` aligns by axis-id lookup, judging "output repeat != 1 AND (input axis missing OR input repeat=1&stride=0)";
- Broadcast re-insertion: `InsertBroadcastBeforeNode` inserts chain-wise from Store toward peer, consuming each axis's repeat (set to 1)/stride (set to 0) and calling `RecalculateStridesFromRepeats`;
- Topology reorder: `TopologicalSorting` after re-insertion rebuilds node order.

## Flow Design

1. Whole-graph reduce presence check → skip if present;
2. GetBroadcastAxis: collect broadcast axes, skip on failure;
3. GetBroadcastAxisIndexAndRepeats: axis id → index; outer-axis contiguity check;
4. CheckBroadcastAxisInputRepeat: input repeat consistency check;
5. GetViewOpSpecialIndex: view-op axis position check;
6. IsDtypeNotSupport: dtype check;
7. DelBroadcastInfo: delete Broadcast + collapse repeat/stride;
8. InsertBroadcastNode: re-insert before Store;
9. TopologicalSorting.

Exception flow: any failed guard returns early. Rollback flow: no accumulated side effects (mutations are concentrated in steps 7-8, and preceding guards have exhausted unsafe forms).

## Changes to Sub-modules

| Module/File | Change |
|-------------|--------|
| `optimize/graph_pass/cyclic_external_lift_pass.{h,cpp}` | New pass |
| `optimize/graph_pass/broadcast_view_utils.h` | New common utilities |
| `optimize/graph_pass/broadcast_backward_pass.cpp` | Helper extraction, `TensorInfo→BroadcastTensorInfo` |
| `optimize/platform/v1/pass_runner_v1.h`, `v35/optimize/pass_runner_v2.h` | Register pass |
| `tests/ut/optimize/test_cyclic_external_lift_pass.cpp` | New UT |
| `tests/st/backend_e2e/cyclic_external_lift_test/` | New E2E ST |

## Error Handling

### System Errors

No external resource allocation; no memory/file/runtime failure paths.

### Interface Errors

On unsatisfied lift conditions, log the reason via `GELOGI` and return SUCCESS (fail-closed). Internal invariant failures use `GE_ASSERT_*` (aborting compilation); we must continuously confirm the preceding guards cover all real graph forms, otherwise an "unsupported graph" may be misjudged as a "compilation failure".

# Security Check

Per `codeing_redline.md`:

- Graph rewrite equivalence (Autofuse 3): `DeleteNodeWithRelink` bypass-relinks before deleting Broadcast; re-insertion uses `ReplaceNodeDataAnchors + AddEdge` to preserve data-edge equivalence;
- Graph rewrite determinism (Autofuse 5): node iteration uses ordered `GetAllNodes` traversal plus vector collection, no unordered_map iteration-order or pointer-address-order dependence;
- Pass ordering dependency (Autofuse 4): registered after `RedundantBroadcastEliminatePass` and before `BroadcastBackwardPass`, relying on "cyclic external lift before broadcast backward movement":
  - Lifting moves broadcast before Store, then BroadcastBackwardPass handles compute-side broadcast; reordering would change broadcast form.
- Logging (Autofuse 6): GELOGI/GELOGD only on fail-closed branches, not on default high-frequency paths;
- No sensitive information, no external input used as index/length, no rt*/aclrt* calls, no new external interface.

# Compatibility Check

- No new/modified external interfaces, script parameters, config items, install paths, or dynamic-library symbols;
- For existing graphs: graphs already lifted by GE have no "Load-then-Broadcast" by the time they reach AF, so the pass no-ops; unlifted graphs fail-closed as designed;
- `broadcast_backward_pass.cpp` undergoes only "extraction + rename" pure refactoring with no behavior change.

# Test Design

## Test Boundaries

UT targets `CyclicExternalLiftPass::RunPass` with minimal stubs: the shared graph builder manually constructs a 5-axis `Data→Load→Broadcast×N→Add→Store` graph; backend E2E ST goes through `build_backend` to compile and verify the generated kernel.

## Test Case Design

| Category | Key item | Method | Type |
|----------|----------|--------|------|
| Functional | Contiguous outer-axis broadcast lifted before Store | Assert broadcast chain deleted, 3 Broadcasts before Store with expected axis/repeats/strides/dtype | UT |
| Functional | V1 pipeline takes effect | Assert brc_a/brc_c deleted | UT |
| Exception | Skip on reduce | Assert original broadcast retained | UT |
| Exception | Skip when Broadcast not after Load | Assert mid_brc retained | UT |
| Exception | Skip on UB-scalar input | Assert original broadcast retained | UT |
| Exception | Skip on non-contiguous outer axis | Assert brc_b/brc_d retained | UT |
| Exception | Skip when view-op axis falls in broadcast axis | Assert brc_a/brc_b retained | UT |
| Cross-feature | Kernel generation correct | cyclic_external_lift_test_e2e | E2E ST |

Uncovered branches (`CheckBroadcastAxisInputRepeat` repeat inconsistency, `IsDtypeNotSupport` dtype unsupported, view-op axis outside broadcast axis liftable) are not yet covered; add them if CI coverage drops below 80%.

## Test Commands

```bash
sh build.sh -u --module=autofuse_framework -j 8   # optimize_ut
sh build.sh -s --module=autofuse_e2e -j 8          # backend E2E ST
cmake --build build --target optimize_ut -j 8
```

# Acceptance Criteria

- [ ] Compilation passes: `optimize_ut` and `cyclic_external_lift_test_e2e` have no compile errors;
- [ ] `optimize_ut` all pass (including the 7 new cases);
- [ ] Incremental line coverage >= 80% (under the classification rule for `autofuse/optimize/graph_pass/**`);
- [ ] backend E2E ST passes, generated kernel matches golden;
- [ ] No precision regression: graphs that do not meet lift conditions remain unchanged.
