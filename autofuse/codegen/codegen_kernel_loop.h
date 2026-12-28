/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef __CODEGEN_KERNEL_LOOP_H__
#define __CODEGEN_KERNEL_LOOP_H__

#include <set>
#include <utility>
#include <sstream>
#include "ascir.h"
#include "ascgen_log.h"
#include "ascir_ops_utils.h"
#include "codegen_api_param/codegen_api_param.h"
#include "ascir_node_param/ascir_param_builder.h"

namespace codegen {
// 前向声明，避免循环依赖
class Tiler;
class TPipe;
class Tensor;
class ApiCall;
struct Loop;
class Axis;

enum class LoopType : int8_t { CALL = 0, LOOP };
enum class BoolType : int8_t { FALSE = 0, TRUE = 1, FAILED = 2 };

struct LoopBody {
  LoopType type;
  union {
    ApiCall *call;
    Loop *loop;
  };
};

struct ApiTensor {
  ascir::TensorId id;
  ascir::ReuseId reuse_id;
  struct ApiTensor *reuse_from;
  struct ApiTensor *reuse_next;
  struct ApiTensor *share_prev;
  struct ApiTensor *share_next;
  mutable int32_t share_order;
  const ApiCall *write;
  std::vector<const ApiCall *> reads;

  ApiTensor();
};

enum class ApiScene : int8_t {
  kDefault = 0,   // 非CV融合场景
  kCVFuseUBLoad,  // CV融合场景, load节点的输入tensor在UB上(Cube的输出)
};

enum class ComputeStage : int8_t {
  kDefault = 0,   // 非CV融合场景
  kCVFuseStage1,  // CV融合场景阶段1, Cube输出Tensor的生命周期之内
  kCVFuseStage2,  // CV融合场景阶段2, Cube输出Tensor的生命周期之外
};

struct ApiCallContext {
  ApiScene scene = ApiScene::kDefault;
  ComputeStage stage = ComputeStage::kDefault;

  bool isCVFusion() const {
    return scene != ApiScene::kDefault;
  }
};

class ApiCall {
 public:
  // Constructor and Destructor
  virtual ~ApiCall() = default;
  explicit ApiCall(const std::string &api_name) noexcept : api_name_(api_name) {}

  // Public Member Function
  virtual Status Init(const ascir::NodeView &node);
  virtual Status ParseAttr(const ascir::NodeView &node) {
    (void)node;
    return af::SUCCESS;
  }
  // 调用执行时是否会原地覆盖输入的有效数据（如 Reduce 通过 isReuseSource 复用输入 buffer）。
  virtual bool MutatesInputInPlace() const {
    return false;
  }
  // 输出是否会被下游调用原地改写；若是，该输出 buffer 不能跨循环迭代缓存复用。
  bool HasOutputMutatedInPlace() const {
    for (const auto &output : outputs) {
      for (const ApiCall *reader : output.reads) {
        if (reader != nullptr && reader->MutatesInputInPlace()) {
          return true;
        }
      }
    }
    return false;
  }
  virtual Status BuildApiParam(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                               const std::vector<std::reference_wrapper<const Tensor>> &input,
                               const std::vector<std::reference_wrapper<const Tensor>> &output) const;
  virtual Status GenerateApiCallString(const TPipe &tpipe, std::string &result) const;
  virtual Status GenDimensionParam(const CodegenApiParam &api_param, const Tiler &tiler, std::stringstream &ss) const;
  virtual Status PreProcess(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                            const std::vector<std::reference_wrapper<const Tensor>> &outputs,
                            std::string &result) const;
  virtual Status GenerateFuncDefinition(const TPipe &tpipe, const Tiler &tiler, std::stringstream &ss) const;
  virtual Status Generate(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                          const std::vector<std::reference_wrapper<const Tensor>> &input,
                          const std::vector<std::reference_wrapper<const Tensor>> &output, std::string &result) const;
  virtual Status PostProcess(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                             const std::vector<std::reference_wrapper<const Tensor>> &outputs,
                             std::string &result) const;
  virtual Status Generate(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                          std::string &result) const;
  // [循环不变前导段] 调用的 tile 不变量附属代码：由 Loop 在循环嵌套之外（kernel 作用域）每
  // kernel 发射一次，Generate 的调用体只引用前导段定义的名字。逐 tile 调用形态下调用体位于
  // tile 循环内，只允许执行一次的初始化（如 TBuf InitBuffer）不能随调用体进循环。current_axis
  // 取调用所在循环链（与调用点同序）。默认无前导段。
  virtual Status GenerateHoistedPreamble(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                                         std::string &result) const;
  virtual Status GenerateMacro(std::string &result) const {
    (void)result;
    return af::SUCCESS;
  }
  virtual bool AreContiguousBufsPreferred() const {
    return false;
  }
  bool FreeInputs(const TPipe &tpipe, std::stringstream &ss) const;
  bool FreeUnusedOutputs(const TPipe &tpipe, std::stringstream &ss) const;
  bool SyncOutputs(const TPipe &tpipe, std::stringstream &ss) const;
  bool WaitInputs(const TPipe &tpipe, std::stringstream &ss) const;
  bool IsReadOutersideWrite(ascir::AxisId &target_id) const;
  Status AllocOutputs(const TPipe &tpipe, std::stringstream &ss) const;
  bool IsUnitLastRead(const ApiTensor &tensor) const;

  // 快速注册基本 dump 信息（api_name, inputs, outputs, tmp_buf, cal_count）
  // 供旧式 Generate 调用，不需要迁移到 BuildApiParam 即可输出初版 dump
  af::Status RegisterBasicDumpParam(const std::string &api_name,
                                    const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                                    const std::vector<std::reference_wrapper<const Tensor>> &outputs,
                                    const CombinedExpression &cal_count = CombinedExpression{},
                                    const std::string &tmp_buf_name = "") const;
  af::Status SetSemanticFeature(const std::string &semantic_feature) const;

  // Public Member Variables
  std::string api_name_;
  ascir::AxisId axis;
  // Non-owning; assigned when added to the loop tree.
  const Loop *owner_loop{nullptr};
  std::string type;  // ascir type
  int64_t depth;
  ascir::ComputeUnit unit;
  ascir::ComputeType compute_type;
  std::vector<ApiTensor> outputs;
  std::vector<const ApiTensor *> inputs;
  bool enable_cache{false};
  bool is_input_tbuf_contiguous = false;
  bool skip_api_emit{false};
  // [SIMT 融合组·早位成员自身位置声明] 位置在 primary 之前的成员，其输出声明须在成员自己的
  // 循环体位置发射（拓扑序上早于其消费者），而非在 primary 发射点补发（晚于中间消费者，
  // use-before-declaration）。GenerateCallBody 在成员位置 AllocOutputs 后置位，primary 发射点
  // 的 AllocSimtFusedMember 据此跳过，防 redefinition。
  bool simt_outputs_declared_at_member{false};
  std::vector<ascir_param::ReduceCacheCondition> enable_cache_with_condition;
  // 用于标记Call节点执行状态
  // broadcast cache场景：在Call节点外生成控制条件
  af::ExecuteCondition exec_condition;
  ApiCallContext api_call_context = {ApiScene::kDefault, ComputeStage::kDefault};
  std::unordered_map<int64_t, int64_t> tmp_buf_id;
  af::AscNodePtr node;
  std::string graph_name;
  std::string node_name;

 private:
  bool WaitInputVector(const TPipe &tpipe, const ApiTensor *in, const Tensor &t, std::stringstream &ss) const;
  bool WaitInputMte(const TPipe &tpipe, const ApiTensor *in, const Tensor &t, std::stringstream &ss) const;
  BoolType WaitShareInputs(const TPipe &tpipe, const ApiTensor *in, const Tensor t, std::stringstream &ss) const;
  BoolType AllocShareOutputs(const TPipe &tpipe, const ApiTensor &out, const Tensor t, std::stringstream &ss) const;
  Status HandleVecOutAlloc(const TPipe &tpipe, const ApiTensor &out, const Tensor &t, std::stringstream &ss) const;
  // AllocOutputs的Queue输出分派子路径(TBuf/VecCalc子路径已拆至codegen_kernel_utils)
  Status AllocQueueOutput(const TPipe &tpipe, const ApiTensor &out, const Tensor &t, std::stringstream &ss) const;
};

struct Loop {
  using CacheContext = ascir_param::CacheExecutionContext;
  ascir::AxisId axis_id;
  struct Loop *parent;
  std::vector<LoopBody> bodys;
  std::set<const ApiCall *> used_calls = {};
  // 本循环体作用域内已按张量向量化视图发射 actual_size/loop_size 的 IsInner 轴：
  // 子循环的 IndirectLoad 内轴发射据此去重，同一作用域内不重复定义 loop_size。
  std::set<ascir::AxisId> emitted_inner_axes = {};
  bool is_graph_has_reduce_node = false;  // 当前图上是否有reduce节点
  bool is_ar = false;                     // 如果图上有reduce节点  是否为AR
  explicit Loop(const ascir::AxisId axis);
  ComputeStage compute_stage = ComputeStage::kDefault;

  void AddLoop(Loop *loop);
  void AddCall(ApiCall *call);

  /* 将会通过new 申请内存，需要通过Destruct释放 */
  Status ConstructFromNodes(ascir::NodeViewVisitorConst nodes, const Tiler &tiler, TPipe &tpipe);
  void Destruct();

  Status Generate(const Tiler &tiler, const TPipe &tpipe, std::string &result,
                  ComputeStage stage = ComputeStage::kDefault);
  const Tensor *GetReduceOutputTensor(const TPipe &tpipe, const std::string &reduce_type) const;
  const Tensor *GetReduceInputTensor(const TPipe &tpipe, const std::string &reduce_type) const;
  void CollectTensorCrossLoop(std::map<ascir::AxisId, std::map<Loop *, std::vector<ApiCall *>>> &api_calls);
  Status ActualSizeDefine(const Tiler &tiler, const TPipe &tpipe, std::string dtype_name, std::string &result);

 private:
  Status GenerateLoop(const Tiler &tiler, const TPipe &tpipe, std::vector<ascir::AxisId> &current_axis,
                      std::stringstream &ss, CacheContext &cache_context);
  Status GenerateBody(const Tiler &tiler, const TPipe &tpipe, std::vector<ascir::AxisId> &current_axis,
                      std::stringstream &ss, CacheContext &cache_context);
  Status GenerateNestedLoop(const Tiler &tiler, const TPipe &tpipe, Loop &loop,
                            const std::vector<ApiCall *> &cross_loop_calls, std::vector<ascir::AxisId> &current_axis,
                            std::stringstream &ss, CacheContext &cache_context);
  Status GenerateCallBody(const TPipe &tpipe, const TPipe *mm_queue_pipe, size_t body_index,
                          std::vector<ascir::AxisId> &current_axis, std::stringstream &ss, CacheContext &cache_context);
  Status PrepareSimtFusedOutputs(const TPipe &tpipe, const TPipe *mm_queue_pipe, size_t body_index,
                                 std::stringstream &ss);
  Status AllocSimtFusedMember(ApiCall &member, const ApiCall &primary, bool emitted_before, const TPipe &tpipe,
                              std::stringstream &ss) const;
  // 本循环体内 call 之后是否存在同组 SIMT fused primary（即 call 为早位成员）。
  bool HasLaterSimtFusedPrimary(size_t body_index) const;
  Status GenerateCachedCall(ApiCall &call, const TPipe &tpipe, const TPipe &call_tpipe,
                            std::vector<ascir::AxisId> &current_axis, std::stringstream &ss,
                            CacheContext &cache_context) const;
  // [循环不变前导段] 按循环树 DFS 收集本 stage 将发射的调用并发射其前导段（current_axis 取
  // 调用所在循环链）。
  Status GenerateHoistedPreambles(const TPipe &tpipe, std::vector<ascir::AxisId> &current_axis, ComputeStage stage,
                                  std::stringstream &ss) const;
  void GenerateEnCacheCondition(const Tiler &tiler, const TPipe &tpipe, const Axis &axis,
                                const std::vector<ascir::AxisId> &current_axis, std::stringstream &ss,
                                CacheContext &cache_context) const;
  bool IsFindInUsedCalls(const ApiCall *call) const;
  std::string GetReduceType() const;
  bool IsHaveReduceType(const std::string &type) const;
  bool IsBodyContainLoop() const;
};
}  // namespace codegen
#endif
