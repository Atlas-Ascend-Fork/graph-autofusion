/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <limits>
#include <map>
#include <sstream>
#include <type_traits>
#include <vector>
#define OP_LOGD(...) ((void)0)
#define OP_LOGI(...) ((void)0)
#define OP_LOGW(...) ((void)0)
#define OP_LOGE(...) ((void)0)
#define OP_NAME "NativeEvaluationContract"
#define private public
#include "axes_native_core.h"
#undef private

template <typename Base>
class NativeSolver : public Base {
 public:
  explicit NativeSolver(const AxesReorderSolverInput &input) : Base(input) {}

 protected:
  bool CalUsedCoreNum(double &value) override {
    value = 1.0;
    return true;
  }
  bool CalRealUsedCoreNum(int64_t &value) override {
    value = 1;
    return true;
  }
  bool SatisfyThresholdUBSize() override {
    return true;
  }
  bool SatisfyUBSizeCacheLine(uint32_t) override {
    return true;
  }
  double GetPerf() override {
    return 1.0;
  }
};

class CoreCostSolver : public AxesReorderSolver {
 public:
  CoreCostSolver(const AxesReorderSolverInput &input, double core_cost, bool nonmonotone = false,
                 bool narrow_minimum = false)
      : AxesReorderSolver(input), core_cost_(core_cost), nonmonotone_(nonmonotone), narrow_minimum_(narrow_minimum) {}
  double Objective() {
    return GetPerf();
  }
  int64_t Blocks() {
    int64_t blocks = 0;
    CalRealUsedCoreNum(blocks);
    return blocks;
  }
  uint32_t InfeasibleObjectiveCalls() const {
    return infeasible_objective_calls_;
  }

 protected:
  bool CalUsedCoreNum(double &value) override {
    value = 64.0 / input_.local_buffer_vars[0]->value / input_.pure_mc_vars[0]->value;
    return true;
  }
  bool CalRealUsedCoreNum(int64_t &value) override {
    double fractional = 0;
    CalUsedCoreNum(fractional);
    value = static_cast<int64_t>(std::ceil(fractional));
    return true;
  }
  bool SatisfyThresholdUBSize() override {
    return input_.local_buffer_vars[0]->value >= 1;
  }
  bool SatisfyUBSizeCacheLine(uint32_t) override {
    return true;
  }
  double GetPerf() override {
    if (Blocks() > static_cast<int64_t>(input_.core_num)) {
      ++infeasible_objective_calls_;
    }
    if (narrow_minimum_) {
      return Blocks() == 13 ? 1.0 : 100.0 + std::abs(Blocks() - 16);
    }
    if (nonmonotone_) {
      const auto blocks = Blocks();
      // Descriptor/model branches can separate a better basin from the initial local minimum.
      if (blocks >= 12) {
        return 100.0 + (blocks - 16) * (blocks - 16);
      }
      if (blocks >= 3) {
        return 200.0 + (blocks - 8) * (blocks - 8);
      }
      return 10.0 + (blocks - 1) * (blocks - 1);
    }
    return core_cost_ * Blocks() + input_.local_buffer_vars[0]->value * input_.pure_mc_vars[0]->value;
  }

 private:
  double core_cost_;
  bool nonmonotone_;
  bool narrow_minimum_;
  uint32_t infeasible_objective_calls_{0U};
};

void InitThresholdVariables(TilingVariable &tile, TilingVariable &loop, Variable **parents, bool nonmonotone) {
  tile.value = 1;
  tile.mc_related = true;
  tile.prompt_align = 1;
  tile.upper_bound = [](Variable **) -> int64_t { return 64; };
  loop.upper_bound_vars = parents;
  loop.upper_bound = [](Variable **vars) -> int64_t { return (64 + vars[0]->value - 1) / vars[0]->value; };
  if (nonmonotone) {
    loop.upper_bound = [](Variable **) -> int64_t { return 1; };
  }
}

bool CheckRefinedSolution(CoreCostSolver &solver, const TilingVariable &tile, const TilingVariable &loop,
                          int64_t expected_blocks, double max_objective) {
  // Original threshold tiling uses 16 blocks and tile 4. Refinement must preserve legality and lower cost.
  const bool valid = solver.InfeasibleObjectiveCalls() == 0U && solver.Blocks() == expected_blocks && tile.value > 0 &&
                     tile.value <= 64 && solver.Objective() <= max_objective;
  if (!valid) {
    std::fprintf(stderr, "blocks=%ld expected=%ld tile=%ld loop=%ld objective=%g ceiling=%g infeasible=%u\n",
                 solver.Blocks(), expected_blocks, tile.value, loop.value, solver.Objective(), max_objective,
                 solver.InfeasibleObjectiveCalls());
  }
  return valid;
}

bool CheckThresholdObjectiveRefinement(bool enable_refinement, double core_cost, int64_t expected_blocks,
                                       bool nonmonotone = false, bool preserve_penalty_seed = false,
                                       bool narrow_minimum = false, bool equal_order = false,
                                       bool enable_local_core_refinement = false) {
  TilingVariable tile;
  TilingVariable loop;
  Variable *parents[] = {&tile};
  InitThresholdVariables(tile, loop, parents, nonmonotone);
  TilingVariable *variables[] = {&tile};
  TilingVariable *all_variables[] = {&loop, &tile};
  TilingVariable *multicore[] = {&loop};
  Constraint ub;
  ub.type = ConstraintType::LOCAL_BUFFER;
  ub.rel_tiling_vars = variables;
  ub.rel_hw_spec = 64;
  ub.eval = [](TilingVariable **vars, Variable **, int64_t limit) { return vars[0]->value - limit; };
  Constraint *constraints[] = {&ub};
  tile.rel_cons = constraints;
  tile.rel_cons_size = 1;
  uint32_t order[] = {0};
  AxesReorderSolverInput input;
  input.core_num = nonmonotone ? 32 : 16;
  input.ub_size = 64;
  input.ub_threshold = 0.01;
  input.corenum_threshold = nonmonotone ? 0.5 : 1.0;
  input.tiling_vars = all_variables;
  input.tiling_vars_size = 2;
  input.pure_mc_vars = multicore;
  input.pure_mc_vars_size = 1;
  input.local_buffer_vars = variables;
  input.local_buffer_vars_size = 1;
  input.ordered_local_buffer_vars = variables;
  input.ordered_to_canonical = order;
  input.all_cons = constraints;
  input.all_cons_size = 1;
  input.preserve_reduce_store_penalty_seed = preserve_penalty_seed;
#if AF_AXES_EQUAL_ORDER
  input.enable_local_core_refinement = enable_local_core_refinement;
#else
  (void)enable_local_core_refinement;
#endif
  CoreCostSolver solver(input, core_cost, nonmonotone, narrow_minimum);
  if (!solver.Run(true, false, enable_refinement, equal_order)) {
    return false;
  }
  const auto max_objective = (nonmonotone || narrow_minimum) ? 100.0 : core_cost * 16 + 4;
  return CheckRefinedSolution(solver, tile, loop, expected_blocks, max_objective);
}

class BalanceSeedSolver : public NativeSolver<AxesReorderSolver> {
 public:
  explicit BalanceSeedSolver(const AxesReorderSolverInput &input) : NativeSolver(input) {}

 protected:
  bool CalUsedCoreNum(double &value) override {
    value = 512.0 * 16.0 / input_.local_buffer_vars[0]->value / input_.pure_mc_vars[0]->value;
    return true;
  }

  bool CalRealUsedCoreNum(int64_t &value) override {
    const auto tiles = std::ceil(16.0 / input_.local_buffer_vars[0]->value);
    value = static_cast<int64_t>(std::ceil(512.0 * tiles / input_.pure_mc_vars[0]->value));
    return true;
  }

  double GetPerf() override {
    const auto tile = input_.local_buffer_vars[0]->value;
    const auto loop = input_.pure_mc_vars[0]->value;
    if (tile == 8 && loop == 19) {
      return 10.0;
    }
    double cores = 0;
    CalUsedCoreNum(cores);
    return 50.0 + std::abs(cores - 37.0);
  }
};

bool CheckBalancedThresholdSeed(bool enable_refinement, int64_t expected_tile, bool enable_core_search = true,
                                bool equal_order = false, bool preserve_penalty_seed = false) {
  TilingVariable tile;
  tile.value = 1;
  tile.mc_related = true;
  tile.upper_bound = [](Variable **) -> int64_t { return 16; };
  TilingVariable loop;
  Variable *parents[] = {&tile};
  loop.upper_bound_vars = parents;
  loop.upper_bound_vars_size = 1;
  loop.upper_bound = [](Variable **vars) -> int64_t { return 512 * ((16 + vars[0]->value - 1) / vars[0]->value); };
  TilingVariable *local[] = {&tile};
  TilingVariable *all[] = {&loop, &tile};
  TilingVariable *multicore[] = {&loop};
  Constraint ub;
  ub.type = ConstraintType::LOCAL_BUFFER;
  ub.rel_tiling_vars = local;
  ub.rel_hw_spec = 16;
  ub.eval = [](TilingVariable **vars, Variable **, int64_t limit) { return vars[0]->value - limit; };
  Constraint *constraints[] = {&ub};
  tile.rel_cons = constraints;
  tile.rel_cons_size = 1;
  uint32_t order[] = {0};
  AxesReorderSolverInput input;
  input.core_num = 56;
  input.ub_size = 16;
  input.ub_threshold = 0.01;
  input.corenum_threshold = 1.0;
  input.tiling_vars = all;
  input.tiling_vars_size = 2;
  input.pure_mc_vars = multicore;
  input.pure_mc_vars_size = 1;
  input.local_buffer_vars = local;
  input.local_buffer_vars_size = 1;
  input.ordered_local_buffer_vars = local;
  input.ordered_to_canonical = order;
  input.all_cons = constraints;
  input.all_cons_size = 1;
  input.preserve_reduce_store_penalty_seed = preserve_penalty_seed;
  BalanceSeedSolver solver(input);
  if (!solver.Run(true, false, enable_refinement, equal_order, enable_core_search) || tile.value != expected_tile ||
      loop.value != 19) {
    std::fprintf(stderr, "balance seed: refine=%d tile=%lld expected=%lld loop=%lld\n", enable_refinement,
                 static_cast<long long>(tile.value), static_cast<long long>(expected_tile),
                 static_cast<long long>(loop.value));
    return false;
  }
  return true;
}

bool CheckInfeasibleMidpointSkipped() {
  TilingVariable tile;
  tile.upper_bound = [](Variable **) -> int64_t { return 1; };
  TilingVariable loop;
  loop.upper_bound = [](Variable **) -> int64_t { return 64; };
  TilingVariable *local[] = {&tile};
  TilingVariable *multicore[] = {&loop};
  TilingVariable *all[] = {&loop, &tile};
  uint32_t order[] = {0};
  AxesReorderSolverInput input;
  input.core_num = 4;
  input.ub_size = 1;
  input.tiling_vars = all;
  input.tiling_vars_size = 2;
  input.pure_mc_vars = multicore;
  input.pure_mc_vars_size = 1;
  input.local_buffer_vars = local;
  input.local_buffer_vars_size = 1;
  input.ordered_local_buffer_vars = local;
  input.ordered_to_canonical = order;
  CoreCostSolver solver(input, 0.0);
  if (!solver.Run(false, true, false, false, false) || solver.Blocks() != 4 || loop.value != 16 ||
      solver.InfeasibleObjectiveCalls() != 0U) {
    std::fprintf(stderr, "midpoint: blocks=%lld loop=%lld infeasible=%u\n", static_cast<long long>(solver.Blocks()),
                 static_cast<long long>(loop.value), solver.InfeasibleObjectiveCalls());
    return false;
  }
  return true;
}

class SingleIterationSolver : public CoreCostSolver {
 public:
  SingleIterationSolver(const AxesReorderSolverInput &input, bool can_count_cores)
      : CoreCostSolver(input, 0.0), can_count_cores_(can_count_cores) {}

 protected:
  bool CalRealUsedCoreNum(int64_t &value) override {
    return can_count_cores_ && CoreCostSolver::CalRealUsedCoreNum(value);
  }

  double GetPerf() override {
    return static_cast<double>(input_.pure_mc_vars[0]->value);
  }

 private:
  bool can_count_cores_;
};

bool CheckSingleIterationProbe(int64_t ub_limit, int64_t expected_tile, int64_t expected_loop,
                               bool can_count_cores = true, bool full_axis = false) {
  TilingVariable tile;
  TilingVariable loop;
  Variable *parents[] = {&tile};
  InitThresholdVariables(tile, loop, parents, false);
  tile.value = 8;
  tile.prompt_align = 8;
  loop.value = 2;
  TilingVariable *local[] = {&tile};
  TilingVariable *multicore[] = {&loop};
  Constraint ub;
  ub.type = ConstraintType::LOCAL_BUFFER;
  ub.rel_tiling_vars = local;
  ub.rel_hw_spec = ub_limit;
  ub.eval = [](TilingVariable **vars, Variable **, int64_t limit) { return vars[0]->value - limit; };
  Constraint *constraints[] = {&ub};
  AxesReorderSolverInput input;
  input.core_num = 4;
  input.pure_mc_vars = multicore;
  input.pure_mc_vars_size = 1;
  input.local_buffer_vars = local;
  input.local_buffer_vars_size = 1;
  input.ordered_local_buffer_vars = local;
  input.all_cons = constraints;
  input.all_cons_size = 1;
  SingleIterationSolver solver(input, can_count_cores);
  if (full_axis) {
    tile.upper_bound = [](Variable **) -> int64_t { return 16; };
    solver.ProbeFullAxisTile();
  } else {
    solver.ProbeSingleIterationTile();
  }
  return (!can_count_cores || solver.Blocks() == 4) && tile.value == expected_tile && loop.value == expected_loop;
}

class FullAxisBudgetSolver : public CoreCostSolver {
 public:
  FullAxisBudgetSolver(const AxesReorderSolverInput &input, bool accept)
      : CoreCostSolver(input, 0.0), accept_(accept) {}

  uint32_t CoreBudget() const {
    return input_.core_num;
  }

 protected:
  bool CalUsedCoreNum(double &value) override {
    value = 128.0 * (150.0 / input_.local_buffer_vars[0]->value) / input_.pure_mc_vars[0]->value;
    return true;
  }

  double GetPerf() override {
    const auto tile = input_.local_buffer_vars[0]->value;
    const auto loop = input_.pure_mc_vars[0]->value;
    if (tile == 75 && loop == 5) {
      return 5343.809016590394;
    }
    if (!accept_) {
      return 100000.0;
    }
    if (tile == 150 && loop == 2) {
      // The first budget improves the baseline, but the second budget is better.
      return 5000.0;
    }
    if (tile == 150 && loop == 3) {
      return 4665.307165008353;
    }
    return 100000.0;
  }

 private:
  bool accept_;
};

bool CheckFullAxisBudgetCap(bool accept, bool ub_reject = false) {
  TilingVariable tile;
  TilingVariable loop;
  Variable *parents[] = {&tile};
  InitThresholdVariables(tile, loop, parents, false);
  tile.value = 75;
  tile.upper_bound = [](Variable **) -> int64_t { return 150; };
  loop.value = 5;
  loop.upper_bound_vars = parents;
  loop.upper_bound = [](Variable **vars) -> int64_t { return 128 * ((150 + vars[0]->value - 1) / vars[0]->value); };
  TilingVariable *local[] = {&tile};
  TilingVariable *multicore[] = {&loop};
  TilingVariable *all[] = {&loop, &tile};
  Constraint ub;
  ub.type = ConstraintType::LOCAL_BUFFER;
  ub.rel_tiling_vars = local;
  ub.rel_hw_spec = ub_reject ? 100 : 1000;
  ub.eval = [](TilingVariable **vars, Variable **, int64_t limit) { return vars[0]->value - limit; };
  Constraint *constraints[] = {&ub};
  AxesReorderSolverInput input;
  input.core_num = 64;
  input.tiling_vars = all;
  input.tiling_vars_size = 2;
  input.pure_mc_vars = multicore;
  input.pure_mc_vars_size = 1;
  input.local_buffer_vars = local;
  input.local_buffer_vars_size = 1;
  input.ordered_local_buffer_vars = local;
  input.all_cons = constraints;
  input.all_cons_size = 1;
  FullAxisBudgetSolver solver(input, accept);
  solver.ProbeFullAxisTile();
  const bool valid = solver.CoreBudget() == 64 && tile.value == (accept ? 150 : 75) && loop.value == (accept ? 3 : 5);
  if (!valid) {
    std::fprintf(stderr, "full-axis retry: accept=%d ub_reject=%d tile=%lld loop=%lld core=%u\n", accept, ub_reject,
                 static_cast<long long>(tile.value), static_cast<long long>(loop.value), solver.CoreBudget());
  }
  return valid;
}

class PartitionBoundarySolver : public CoreCostSolver {
 public:
  PartitionBoundarySolver(const AxesReorderSolverInput &input, int64_t preferred)
      : CoreCostSolver(input, 0.0), preferred_(preferred) {}
  uint32_t CoreBudget() const {
    return input_.core_num;
  }

 protected:
  bool CalUsedCoreNum(double &value) override {
    const auto tile = input_.local_buffer_vars[0]->value;
    const auto parts = 156 / tile + (156 % tile != 0);
    value = 64.0 * parts / input_.pure_mc_vars[0]->value;
    return true;
  }
  double GetPerf() override {
    return input_.local_buffer_vars[0]->value == preferred_ ? 1.0 : 10.0;
  }

 private:
  int64_t preferred_;
};

bool CheckPartitionBoundary(int64_t preferred, int64_t ub_limit, int64_t expected, int64_t alignment = 4) {
  TilingVariable tile;
  TilingVariable loop;
  Variable *parents[] = {&tile};
  InitThresholdVariables(tile, loop, parents, false);
  tile.value = 60;
  tile.align = alignment;
  tile.prompt_align = 4;
  tile.upper_bound = [](Variable **) -> int64_t { return 156; };
  loop.value = 5;
  loop.upper_bound = [](Variable **vars) -> int64_t {
    return 64 * (156 / vars[0]->value + (156 % vars[0]->value != 0));
  };
  TilingVariable *local[] = {&tile};
  TilingVariable *multicore[] = {&loop};
  TilingVariable *all[] = {&loop, &tile};
  Constraint ub;
  ub.type = ConstraintType::LOCAL_BUFFER;
  ub.rel_tiling_vars = local;
  ub.rel_hw_spec = ub_limit;
  ub.eval = [](TilingVariable **vars, Variable **, int64_t limit) { return vars[0]->value - limit; };
  Constraint *constraints[] = {&ub};
  AxesReorderSolverInput input;
  input.core_num = 64;
  input.tiling_vars = all;
  input.tiling_vars_size = 2;
  input.pure_mc_vars = multicore;
  input.pure_mc_vars_size = 1;
  input.local_buffer_vars = local;
  input.local_buffer_vars_size = 1;
  input.ordered_local_buffer_vars = local;
  input.all_cons = constraints;
  input.all_cons_size = 1;
  PartitionBoundarySolver solver(input, preferred);
  solver.ProbeFullAxisTile();
  if (tile.value != expected || solver.CoreBudget() != 64 || (expected == 60 && loop.value != 5)) {
    std::fprintf(stderr, "partition: preferred=%lld tile=%lld loop=%lld budget=%u\n", static_cast<long long>(preferred),
                 static_cast<long long>(tile.value), static_cast<long long>(loop.value), solver.CoreBudget());
    return false;
  }
  return true;
}

class AlignedTileSolver : public CoreCostSolver {
 public:
  explicit AlignedTileSolver(const AxesReorderSolverInput &input) : CoreCostSolver(input, 0.0) {}

 protected:
  bool CalUsedCoreNum(double &value) override {
    value = 256.0 / input_.local_buffer_vars[0]->value / input_.pure_mc_vars[0]->value;
    return true;
  }

  double GetPerf() override {
    const auto tile = input_.local_buffer_vars[0]->value;
    if (tile == 20) {
      return 1256.860924765102;
    }
    if (tile == 32) {
      return 1157.3592521127134;
    }
    return 100000.0;
  }
};

bool CheckAlignedOuterTileProbe() {
  TilingVariable tile;
  TilingVariable loop;
  Variable *parents[] = {&tile};
  InitThresholdVariables(tile, loop, parents, false);
  tile.value = 20;
  tile.upper_bound = [](Variable **) -> int64_t { return 256; };
  loop.value = 1;
  loop.upper_bound_vars = parents;
  loop.upper_bound = [](Variable **vars) -> int64_t { return 256 * ((256 + vars[0]->value - 1) / vars[0]->value); };
  TilingVariable *local[] = {&tile};
  TilingVariable *multicore[] = {&loop};
  TilingVariable *all[] = {&loop, &tile};
  Constraint ub;
  ub.type = ConstraintType::LOCAL_BUFFER;
  ub.rel_tiling_vars = local;
  ub.rel_hw_spec = 1000;
  ub.eval = [](TilingVariable **vars, Variable **, int64_t limit) { return vars[0]->value - limit; };
  Constraint *constraints[] = {&ub};
  AxesReorderSolverInput input;
  input.core_num = 64;
  input.tiling_vars = all;
  input.tiling_vars_size = 2;
  input.pure_mc_vars = multicore;
  input.pure_mc_vars_size = 1;
  input.local_buffer_vars = local;
  input.local_buffer_vars_size = 1;
  input.ordered_local_buffer_vars = local;
  input.all_cons = constraints;
  input.all_cons_size = 1;
  AlignedTileSolver solver(input);
  solver.ProbeAlignedOuterTile(tile, 32);
  return tile.value == 32 && loop.value == 1;
}

int CheckLegacyAndPgoSolver() {
  TilingVariable variable;
  variable.value = 1;
  variable.upper_bound = [](Variable **) -> int64_t { return 16; };
  TilingVariable *variables[] = {&variable};
  Constraint constraint;
  constraint.type = ConstraintType::LOCAL_BUFFER;
  constraint.rel_tiling_vars = variables;
  constraint.rel_hw_spec = 8;
  constraint.eval = [](TilingVariable **vars, Variable **, int64_t limit) { return vars[0]->value - limit; };
  Constraint *constraints[] = {&constraint};
  variable.rel_cons = constraints;
  variable.rel_cons_size = 1;
  uint32_t order[] = {0};
  AxesReorderSolverInput input;
  input.core_num = 1;
  input.ub_size = 16;
  input.tiling_vars = variables;
  input.tiling_vars_size = 1;
  input.local_buffer_vars = variables;
  input.local_buffer_vars_size = 1;
  input.ordered_local_buffer_vars = variables;
  input.ordered_to_canonical = order;
  input.all_cons = constraints;
  input.all_cons_size = 1;
  NativeSolver<AxesReorderSolver> solver(input);
  if (!solver.Run(false, false, false, AF_AXES_EQUAL_ORDER) || variable.value != 8) {
    return 1;
  }
  NativeSolver<AxesReorderPgoSolver> pgo(input);
  const std::vector<std::vector<uint32_t>> expected{{1}, {2}, {4}, {8}};
  if (!pgo.PgoSolverGenerateAllTilingData() || pgo.GetTilingDataList() != expected) {
    return 2;
  }
  variable.upper_bound = [](Variable **) -> int64_t { return 0; };
  NativeSolver<AxesReorderSolver> empty(input);
  return empty.Run(true, true, true, AF_AXES_EQUAL_ORDER) && empty.IsEmptyTensor() ? 0 : 3;
}

int CheckThresholdSearchVariants() {
  if (!CheckBalancedThresholdSeed(false, 15) || !CheckBalancedThresholdSeed(true, 8) ||
      !CheckBalancedThresholdSeed(true, 8, false) || !CheckBalancedThresholdSeed(false, 15, false) ||
      !CheckBalancedThresholdSeed(true, 15, false, true) || !CheckBalancedThresholdSeed(true, 8, true, false, true)) {
    return 5;
  }
  if (!CheckThresholdObjectiveRefinement(false, 8.0, 16) || !CheckThresholdObjectiveRefinement(true, 8.0, 3) ||
      !CheckThresholdObjectiveRefinement(true, 0.0, 16) || !CheckThresholdObjectiveRefinement(false, 8.0, 16, true) ||
      !CheckThresholdObjectiveRefinement(true, 8.0, 3, false, true) ||
      !CheckThresholdObjectiveRefinement(true, 8.0, 1, true) ||
      !CheckThresholdObjectiveRefinement(true, 8.0, 16, true, true)) {
    return 4;
  }
  return 0;
}

int CheckPartitionVariants() {
  if (!CheckPartitionBoundary(80, 156, 80) || !CheckPartitionBoundary(52, 156, 52) ||
      !CheckPartitionBoundary(80, 60, 60) || !CheckPartitionBoundary(60, 156, 60) ||
      !CheckPartitionBoundary(84, 156, 84, 6)) {
    return 11;
  }
  if (!CheckFullAxisBudgetCap(true) || !CheckFullAxisBudgetCap(false) || !CheckFullAxisBudgetCap(false, true) ||
      !CheckAlignedOuterTileProbe()) {
    return 10;
  }
  return 0;
}

int main() {
  const int partition_result = CheckPartitionVariants();
  if (partition_result != 0) {
    return partition_result;
  }
  if (!CheckSingleIterationProbe(16, 16, 1) || !CheckSingleIterationProbe(12, 8, 2) ||
      !CheckSingleIterationProbe(16, 8, 2, false)) {
    return 8;
  }
  if (!CheckSingleIterationProbe(16, 16, 1, true, true) || !CheckSingleIterationProbe(12, 8, 2, true, true)) {
    return 9;
  }
  if (!CheckInfeasibleMidpointSkipped()) {
    return 7;
  }
  // A coarse 16 -> 12 budget step jumps over the legal 13-block minimum.
  // Ordinary and non-opted-in equal-order search keep their existing budgets.
  if (!CheckThresholdObjectiveRefinement(false, 8.0, 16, false, false, true) ||
      !CheckThresholdObjectiveRefinement(true, 8.0, 16, false, false, true)) {
    return 6;
  }
#if AF_AXES_EQUAL_ORDER
  if (!CheckThresholdObjectiveRefinement(true, 8.0, 16, false, false, true, true) ||
      !CheckThresholdObjectiveRefinement(true, 8.0, 13, false, false, true, true, true)) {
    return 6;
  }
#endif
  const int threshold_result = CheckThresholdSearchVariants();
  return threshold_result == 0 ? CheckLegacyAndPgoSolver() : threshold_result;
}
