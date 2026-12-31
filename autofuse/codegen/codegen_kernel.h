/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef __CODEGEN_KERNEL_H__
#define __CODEGEN_KERNEL_H__

#include <set>
#include <utility>
#include "ascir.h"
#include "ascgen_log.h"
#include "ascir_ops_utils.h"
#include "schedule_result.h"
#include "codegen_kernel_loop.h"

namespace codegen {
class Code {
 public:
  virtual std::string Str() const = 0;
};

class Type : public Code {
 public:
  const std::string name;

  explicit Type(const std::string &type_name);
  std::string Str() const override;
};

const Type kVoidT{"void"};
const Type kIntT{"int"};
const Type kInt32T{"int32_t"};
const Type kInt64T{"int64_t"};
const Type kUint32T{"uint32_t"};
const Type kUint64T{"uint64_t"};
const Type kHalfT{"half"};
const Type kGmAddrT{"GM_ADDR"};

class Variable : public Code {
 public:
  const Type type;
  const std::string name;

  Variable(const Type &var_type, const std::string &var_name);
  std::string Str() const override;
  std::string AsArg() const;
  std::string Define(std::string &&init = "", bool define_const = false) const;
  inline std::string DefineConst(std::string &&init = "") const {
    return Define(std::move(init), true);
  }
  std::string DefineConstReciprocal() const;
  std::string Assign(std::string &value) const;
};

struct Int : public Variable {
  explicit inline Int(const std::string &int_name) : Variable(kIntT, int_name) {}
};

struct Int64 : public Variable {
  explicit inline Int64(const std::string &int64_name) : Variable(kInt64T, int64_name) {}
};

struct GM_ADDR : public Variable {
  explicit inline GM_ADDR(std::string gm_addr_name) : Variable{kGmAddrT, gm_addr_name} {};
};

struct Uint32 : public Variable {
  explicit inline Uint32(const std::string &uint32_name) : Variable(kUint32T, uint32_name) {}
};

struct Uint64 : public Variable {
  explicit inline Uint64(const std::string &uint64_name) : Variable(kUint64T, uint64_name) {}
};

class Axis : public ascir::Axis, public Variable {
 public:
  using ascir::Axis::type;
  explicit Axis(const ascir::Axis &axis);

  Variable loop_size;
  Int elem_size;
  Int64 actual_size;
  Int64 axis_size;
  Int tail_size;

  ascir::SizeExpr elem_size_expr;
  ascir::SizeExpr actual_size_expr;
  af::Expression size_expr;

  bool is_split_b{false};

  bool IsOuter() const;
  bool IsInner() const;
};

class Tensor : public Variable {
 public:
  static Status DtypeName(ge::DataType dtype, std::string &dtype_name);
  static const Type GlobalTensorTypes(std::string &dtype_name);
  static const Type LocalTensorTypes(std::string &dtype_name);

  ascir::TensorId id;
  ascir::ReuseId reuse_id;
  ge::DataType dtype;
  af::AllocType alloc_type;
  ascir::Position position;

  vector<ascir::AxisId> axis;
  vector<ascir::SizeExpr> axis_size;
  vector<ascir::SizeExpr> axis_strides;
  vector<uint32_t> vectorized_axis_pos;
  vector<ascir::AxisId> vectorized_axis;
  vector<ascir::SizeExpr> vectorized_strides;

  ascir::QueId que_id;
  ascir::BufId buf_id;

  Uint32 size; /** Que/Buf size in element number */
  Uint32 actual_size;
  Uint32 que_depth;
  Uint32 que_buf_num;
  Uint32 que_share_offset;
  std::string share_pre_size{"0"}; /* 共用场景，前一个size */

  std::string const_value;          /** Constant node value */
  ascir::SizeExpr const_value_expr; /** Constant node value */
  uint32_t que_depth_value;
  uint32_t que_buf_num_value;

  ascir::MergeScopeId merge_scope;
  bool is_constant{false};
  bool is_ub_scalar{false};
  bool is_load_link_store_and_vec{false};  // 该tensor 是load 直连store, load连vec的场景
  bool need_gen_get_value_of_ub_scalar{false};
  bool need_duplicate_value_of_ub_scalar{false};

  std::string ub_scalar_name;
  bool isAr{false};
  mutable bool no_need_realloc = false;

  // 常量标量定义；int4x2_t 不支持标量构造，寄存器常量以 half 承载。
  std::string DefineScalarConst(const std::string &const_value) const;
  Status InitUbScalar(std::string &result) const;
  Status GenDuplicateValueOfUbScalar(std::string &result) const;
  Status DefineUbScalar(std::string &result) const;
  explicit Tensor(const ascir::TensorAttr &tensor, std::string &dtype_name, const std::string &tensor_name = "");
  explicit Tensor(const ascir::TensorAttr &tensor, std::string &dtype_name, const ascir::SizeExpr &value,
                  const std::string &tensor_name = "");
  explicit Tensor(const std::string &value, const ascir::TensorAttr &tensor, std::string &dtype_name,
                  const std::string &tensor_name = "");
  Status Init();

  // For GlobalTensor
  Status SetGlobalBuffer(Variable global, const std::string &offset, std::string &result) const;

  bool IsUbScalar() const {
    return is_ub_scalar && need_gen_get_value_of_ub_scalar;
  }
  bool IsConstScalar() const {
    return is_constant;
  }
  bool IsAnyScalar() const {
    return IsUbScalar() || IsConstScalar();
  }
  std::string GetScalarValue() const {
    return IsUbScalar() ? ub_scalar_name : (const_value.empty() ? Str() : const_value);
  }
  inline ascir::SizeExpr GetTensorSize() const {
    ascir::SizeExpr size_expr = af::Symbol(1);
    for (size_t i = 0; i < axis_size.size(); i++) {
      size_expr = af::sym::Mul(size_expr, axis_size[i]);
    }
    return size_expr;
  }
};
using TensorPtr = std::shared_ptr<Tensor>;
using ConstTensorPtr = std::shared_ptr<const Tensor>;
Status PositionValue(ascir::Position position, std::string &result);

class MergeScope {
 public:
  ascir::MergeScopeId id;
  ascir::Position position;
  std::vector<ascir::TensorId> tensors;

  Uint32 size;
  Uint32 depth;
  Uint32 buf_num;

  MergeScope(ascir::MergeScopeId merge_scope_id, ascir::Position pos);
};

class TQue : public Variable {
 public:
  ascir::QueId id;
  ascir::Position position;
  std::set<ascir::MergeScopeId> merge_scopes;
  std::set<ascir::TensorId> not_merge_tensors;
  std::map<ascir::ReuseId, std::vector<ascir::TensorId>> share_group;

  Uint32 size;
  Uint32 depth;
  Uint32 buf_num;

  Variable buf;
  bool is_cv_ub_fusion{false};
  bool skip_init_for_simt_direct_gm{false};
  bool is_bind{false};

  TQue(ascir::QueId que_id, ascir::Position pos, std::string &position_name);
  TQue(const TQue &queue, const std::string &queue_name, const std::string &buffer_name);
  TQue(ascir::QueId que_id, ascir::Position src_position, const std::string &src_position_name,
       const std::string &dst_position_name);
  std::string AllocBuf() const;
  std::string EnqueBuf() const;
  std::string DequeBuf() const;
  std::string FreeBuf() const;
};

struct CommonQueueSplitPlan {
  ascir::QueId queue_id = af::kIdNone;
  ascir::TensorId mm_tensor_id = af::kIdNone;
  ascir::TensorId small_tensor_id = af::kIdNone;
  uint64_t ub_limit = 0U;
  std::vector<std::string> ub_containers;
  std::string original_ub_expr;

  std::string QueueAliasName() const;
  std::string BufferAliasName() const;
  bool UsesMmQueue(const ApiCall &call) const;
  Status GenerateQueueInit(const TPipe &tpipe, const TQue &queue, std::string &result) const;
};

struct CodegenConfig;

struct CommonOutputReusePlan {
  std::string output_name;
  ascir::TensorId workspace_id = af::kIdNone;
  bool reuses_vector_output = false;
  bool uses_legacy_vector_output = false;
  std::set<std::string> vector_impl_names;
  std::set<std::pair<std::string, std::string>> copy_stores;
  std::vector<std::pair<std::string, std::vector<af::Expression>>> buffer_sizes;

  static std::shared_ptr<const CommonOutputReusePlan> Create(const ascir::FusedScheduledResult &fused,
                                                             const ascir::ScheduledResult &scheduled,
                                                             bool use_list_tensor);
  static void PreserveShapeVars(const ascir::FusedScheduledResult &source, ascir::FusedScheduledResult &vector_result);
  std::string GenerateGuard(const CodegenConfig &config, bool is_dynamic) const;
  Status CreateDirectOutputGraph(const ascir::ImplGraph &source, ascir::ImplGraph &target) const;
};

class TBuf : public Variable {
 public:
  ascir::BufId id;
  ascir::Position position;
  std::set<ascir::MergeScopeId> merge_scopes;
  std::set<ascir::TensorId> not_merge_tensors;
  std::vector<af::Expression> tmp_buf_size_list;

  Uint32 size;

  Variable buf;

  bool tmp_buf_reuse{false};
  TBuf(ascir::BufId buf_id, const ascir::Position pos, std::string &position_name);
  std::string AllocBuf(const bool with_define = true) const;
  std::string AllocBuf(std::string buf_name, std::string dtype_name, const bool with_define = true) const;
  // TBuf 合并：不单独声明 TBuf，而是从合并后的大 TBuf(merged_buf) 上按字节偏移(offset_expr)切片
  std::string AllocBuf(const bool with_define, const std::string &merged_buf, const std::string &offset_expr) const;
  std::string AllocBuf(std::string buf_name, std::string dtype_name, const bool with_define,
                       const std::string &merged_buf, const std::string &offset_expr) const;
  std::string GetTensorExpr(const std::string &dtype_name, const std::string &merged_buf,
                            const std::string &offset_expr) const;
};

class Tiler : public Code {
 public:
  Variable tiling_data;
  Variable gm_tiling;

  Int block_dim;
  std::map<ascir::AxisId, codegen::Axis> axis_map;
  std::vector<std::pair<af::Expression, af::Expression>> sizes;
  mutable std::vector<std::pair<af::Expression, af::Expression>> actual_sizes;

  explicit Tiler(const std::string &tiling_data_type = "TilingData", const std::string &tiling_data_name = "t");

  // parse
  void AddSizeVar(ascir::SizeVar size);
  Status AddAxis(const ascir::Axis &axis);
  bool IsFrom(ascir::AxisId src, ascir::AxisId dst) const;
  bool HasSameOriginAxis(ascir::AxisId src, ascir::AxisId dst) const;
  void AddAxisSplitBAttr();

  /* TilingCaseId读取 */
  uint32_t GetTilingCaseId() const;
  void SetTilingCaseId(uint32_t tilingCaseId);
  void EnableGroupParallel(bool enable_group_parallel);

  // generate
  std::string Str() const override;
  std::string Size(const ascir::SizeExpr &size, bool using_int_tiling_data = false) const;
  std::string ActualSize(const ascir::SizeExpr &size, bool using_int_tiling_data = false) const;
  std::string Offset(const std::vector<ascir::AxisId> &current_axis, const std::vector<ascir::AxisId> &axis,
                     const std::vector<ascir::SizeExpr> &strides) const;
  std::string Offset(const std::vector<ascir::AxisId> &current_axis, const std::vector<ascir::AxisId> &axis,
                     const std::vector<ascir::SizeExpr> &strides, af::Expression *offset) const;
  std::string TensorVectorizedOffset(const std::vector<ascir::AxisId> &current_axis, const Tensor &tensor) const;
  std::string TensorVectorizedSize(const Tensor &tensor) const;
  std::string ShareTensorVectorizedSize(const Tensor &tensor) const;
  std::string TensorActualSize(const Tensor &tensor) const;
  std::string TensorActualSize(const Tensor &tensor, af::Expression *full_size) const;
  const Axis &GetAxis(const ascir::AxisId id) const;
  std::string AxisSize(const ascir::AxisId id) const;
  std::string AxisSize(const Axis &axis) const;
  std::string AxisName(const ascir::AxisId axis_id) const;

  /**
   * 定义Block外轴，并用blockidx初始化。
   */
  std::string BlockOutterAxisDefine();
  void BlockOutterAxisDefine(const ascir::AxisId id, std::stringstream &ss);
  /* 尾块生成处理 */
  std::string GenAxisSizeNew(const ascir::AxisId id) const;
  std::string GenInnerLoopSizeAndActualSize(const ascir::AxisId id, const ascir::AxisId loop_axis) const;
  // 循环收尾恢复：将配对派生自loop_axis的IsInner轴actual_size恢复为整块值（三段式的恢复段，
  // 见GenAxisSizeNew的IsInner分支头部定义与GenInnerLoopSizeAndActualSize循环内赋值）
  std::string GenRestoreInnerActualSize(const ascir::AxisId loop_axis) const;
  std::string CalcFromAxis(const ascir::AxisId id, bool is_define = true) const;
  // [列分块] 为 merged 轴的 block 级展开值派生各子轴的块内索引。
  void AppendMergedSubAxisDerivations(std::stringstream &ss, const Axis &from) const;

 private:
  uint32_t tiling_case_id;
  bool enable_group_parallel_ = false;
};

struct CommonMRowBroadcast {
  ascir::TensorId output_id{af::kIdNone};
  int64_t columns{0};

  bool AppliesTo(ascir::TensorId id) const {
    return columns > 0 && output_id == id;
  }
  std::string VectorAlignmentCondition() const;
};

class TPipe : public Variable {
 public:
  const Tiler &tiler;
  Variable tmp_buf;
  map<ascir::TensorId, Tensor> tensors;
  map<ascir::MergeScopeId, MergeScope> merge_scopes;
  map<ascir::QueId, TQue> ques;
  std::shared_ptr<const CommonQueueSplitPlan> common_queue_split_plan;
  CommonMRowBroadcast common_m_row_broadcast;
  map<ascir::BufId, TBuf> bufs;
  std::set<ascir::QueId> load_store_qids;
  std::set<ascir::QueId> non_load_store_qids;
  std::string reuse_dtype_name = "";
  std::vector<ascir::TensorId> need_gen_blk_tensors;
  ascir::CubeTemplateType cv_fusion_type{ascir::CubeTemplateType::kDefault};
  bool is_inductor{false};
  bool is_dynamic{false};
  bool is_conv2d{false};
  bool cv_output_broadcast{false};
  bool cv_m_broadcast{false};
  bool cv_n_batch{false};
  bool cv_split_nm_columns{false};
  bool cv_broadcast_n{true};
  std::vector<ascir::AxisId> cv_batch_axes;
  ascir::AxisId cv_m_axis{af::kIdNone};
  std::string cv_m_size_expr;
  bool IsCvSingletonAxis(const Tensor &tensor, ascir::AxisId axis) const;
  std::string CvRows(const Tensor &tensor) const;
  std::string CvColumns(const Tensor &tensor) const;
  std::string CvAxisActualSize(ascir::AxisId axis) const;
  ascir::AxisId cv_n_axis{af::kIdNone};
  std::string cv_n_size_expr;
  std::string cv_n_tile_expr;
  bool IsCvNarrowTensor(const Tensor &tensor) const;
  ascir::TensorId cube_output_tensor_id = af::kIdNone;
  ascir::TensorId cube_output_que_id = af::kIdNone;
  bool adaptive_queue_buffers = false;
  std::vector<ascir::BufId> contiguous_buf_ids;

  TPipe(const std::string &tpipe_name, const Tiler &tpipe_tiler);
  Status AddTensor(const Tensor &tensor);
  Status AddTensor(const ascir::TensorAttr &tensor_attr, const std::string &tensor_name = "");
  Status AddTensor(const std::string &const_value, const ascir::TensorAttr &tensor_attr,
                   const std::string &tensor_name = "");
  Status AddTensor(const ascir::TensorAttr &tensor_attr, const ascir::SizeExpr &const_value,
                   const std::string &tensor_name = "");

  const TQue *GetQue(const ascir::QueId id) const;
  const TBuf &GetBuf(const ascir::BufId id) const;
  const Tensor *GetTensor(ascir::TensorId id) const;
  Tensor *GetTensor(ascir::TensorId id);
  // 静默存在性查询：探测性回溯（如 fused 成员输入解析的逐级穿透）miss 时不应打
  // ERROR 日志——健康回退路径保持日志干净，真正缺失仍由 GetTensor/上游断言报错。
  bool HasTensor(ascir::TensorId id) const;

  Status InitTQueBuffers(const TQue &que, std::string &result) const;
  Status InitTBufBuffer(const TBuf &buf, std::string &result) const;

  Status TensorAlloc(const Tensor &tensor, std::string &result) const;
  std::string TensorSizeCalc() const;
  std::string TensorActualSizeCalc(const ascir::TensorId id) const;
  Status MergeScopeSizeCalc(std::string &result) const;
  Status LocalTBufAlloc(const TBuf &buf, std::string &result, const bool with_define = true) const;
  Status LocalTBufAlloc(const TBuf &buf, std::string &result, const bool with_define, const std::string &merged_buf,
                        const std::string &offset_expr) const;
  Status LocalTBufAllocLoopTwice(std::string &result, const bool with_define = true) const;
  std::string AllocTmpBuf(const TBuf &buf, const bool with_define = true) const;
  std::string AllocTmpBuf(const TBuf &buf, const bool with_define, const std::string &merged_buf,
                          const std::string &offset_expr) const;
  std::string GenDuplicateBufAlloc(const std::set<std::pair<std::string, std::string>> &pre_api_extract_dup) const;
  Status LocalTQueAlloc(std::string &result) const;
  void PrepareCommonQueueSplitPlan(const Loop &loop, const af::AscGraph &graph);
  Status LocalTensorQueBufAlloc(std::string &result) const;
  Status SiteAllocTensorDefine(std::string &result) const;
  std::string SyncMte3ToMte2(const Tensor in_tensor) const;
  std::string SyncMte2ToMte3(const Tensor in_tensor) const;
  std::string SyncMte2ToVec(const Tensor in_tensor) const;
  std::string SyncMte3ToVec(const Tensor in_tensor) const;
  Status CollectQues(const ascir::ImplGraph &graph);
  void AddBlkTensor(const ascir::TensorId &tensorid) {
    need_gen_blk_tensors.emplace_back(tensorid);
  }
  bool IsNeedGenBlkTensor(const ascir::TensorId &tensorid) const {
    return std::find(need_gen_blk_tensors.begin(), need_gen_blk_tensors.end(), tensorid) != need_gen_blk_tensors.end();
  }
  Status BlkTensorAllocAndInit(std::string &result) const;
  std::string Int64DupScratchAlloc() const;
  void SetUsingAttCalcQBTSizeConfig(bool using_att_calc_qbt_size);
  void SetUsingGlobalTpipe(bool using_global_tpipe);
  Status GetCVFusionCubeOutputUBTensorIdAndQueId(const ascir::ImplGraph &graph);
  Status LocalTensorDefine(std::string &result) const;
  std::string TensorSizeDefine() const;
  Status TensorSizeAssign(std::string dtype_name, std::string &result) const;
  std::string GenDuplicateBufDefine(const std::set<std::pair<std::string, std::string>> &pre_api_extract_dup) const;
  std::string GenDuplicateBufAssign(const std::set<std::pair<std::string, std::string>> &pre_api_extract_dup) const;
  Status BlkTensorDefine(std::string &result) const;
  Status BlkTensorAssign(std::string &result) const;

 private:
  Status ParseTBufReuse(TBuf buf, std::string &reuse_dtype_name, bool &is_buf_reuse,
                        std::vector<const Tensor *> &reuse_buf_tensors, std::stringstream &tensor_size_max) const;
  // 单个 kernel 函数内 TBuf 数量超过阈值时，把 b* buffer 合并成一个 TBuf，每个 buffer 通过
  // GetWithOffset 按 blk 对齐偏移切片（地址布局与逐个 InitBuffer 完全一致）。
  // 数量正常的图（以及 CV/UBFuse、非 att 计算 size 的路径）保持逐 buffer 分配，生成代码不变。
  bool ShouldMergeTBufs() const;
  bool ShouldDedupScalarBlkTensors() const;
  std::string ScalarBlkTensorConstValue(const Tensor &tensor) const;
  std::map<ascir::TensorId, ascir::TensorId> ScalarBlkTensorCanonicalMap() const;
  Status TBufAllocOrder(std::vector<ascir::BufId> &order) const;
  Status MergedTBufPreamble(const std::vector<ascir::BufId> &order, std::string &result) const;
  Status LocalTBufAllocMerged(const std::vector<ascir::BufId> &order, bool with_define, std::string &result) const;
  Status AllocTBufTensor(const TBuf &buf, bool with_define, bool is_buf_reuse, bool is_merged,
                         const std::string &merged_buf, const std::string &offset_expr,
                         const std::string &reuse_dtype_name, const std::vector<const Tensor *> &reuse_buf_tensors,
                         std::stringstream &result) const;
  bool using_att_calc_qbt_size_ = true;
  bool using_global_tpipe_ = false;
};

struct CodegenConfig {
  bool is_inductor;
  bool using_att_calc_qbt_size;  // 是否使用att计算tque/tbuf/tmpbuf
  // Inductor CV rtLaunch 分派入口形态（不走 <<<）。pyautofuse codegen_bin 入口传入 true；
  // 缺省 false 时生成物与 legacy 链路（AutofuseLaunch + <<<>>>）完全一致。
  bool launch_decouple = false;
};

// 模式链包裹的 fusion 语境：UB（fusion_mode==0 分支）/ MIX_n（safety 的 mix==n 分支）。
// 语境用于模式链分支内 constexpr key 裁剪（与 legacy is_cv_dispatch_supported 同语义）。
enum class CvFusionContext : int { kNone = -1, kMix0 = 0, kMix1 = 1, kMix2 = 2, kUb = 3 };

class KernelUtils {
 public:
  static std::string Max();
  static std::string Sum();
  static Status BlkNum(ge::DataType dtype, std::string &result);
  static Status BlkAlign(ge::DataType dtype, std::string &result);
  static std::string SizeAlign();
  static std::string FindNearestPower2();
};

struct TilingFuncCall {
  TilingFuncCall(std::string func_call, bool has_workspace_node, bool need_sync_all)
      : func_call_(std::move(func_call)), has_workspace_node_(has_workspace_node), need_sync_all_(need_sync_all) {}
  std::string func_call_;
  bool has_workspace_node_;
  bool need_sync_all_;
};

struct CubeTilingOptions {
  std::vector<ascir::TensorId> input_tensor_ids;
  // 与 input_tensor_ids 一一对应的 operand load 节点 ir_attr offset（字节，常量）；
  // 当前仅 bias 槽位（has_bias && 第 3 个 anchor）消费该偏移，其余 operand 维持基址绑定。
  std::vector<int64_t> input_load_offsets;
  bool has_b_view{false};
  bool is_batch{false};
  bool is_cv_fuse{false};
  bool has_bias{false};
  bool has_offset_w{false};
  bool has_scale0{false};
  bool is_conv2d{false};
  bool is_dynamic{false};
  bool is_db{false};
  // rtLaunch 运行时形态（GenCubeTilingFuncCall 的 launch_decouple 透传），驱动
  // GenCubeCommonTiling 的官方 fusion 模板 tiling 实参类型选择。
  bool launch_decouple{false};
};

class Kernel {
 public:
  GM_ADDR workspace_arg;
  std::vector<Variable> inputs;
  std::vector<ascir::TensorId> input_tensors;
  std::vector<GM_ADDR> outputs;
  std::vector<ascir::TensorId> output_tensors;
  std::vector<ascir::TensorId> constant_tensors;
  std::vector<ascir::TensorId> ub_scalar_tensors;
  std::vector<Uint64> workspaces;
  std::map<ascir::TensorId, std::string> workspace_tensors;
  std::set<std::pair<std::string, std::string>> pre_api_extract_dup;

  std::string name;
  bool has_workspace_node{false};

  Tiler tiler;
  TPipe tpipe;
  Loop root_loop;

  explicit Kernel(const std::string &kernel_name);
  ~Kernel();

  static Status ParseGraph(const ascir::ImplGraph &graph, const ascir::FusedScheduledResult &fused_schedule_result,
                           Kernel &kernel);
  Status Generate(const std::string &impl_graph_name, const std::string &tiling_data, std::string &result,
                  const ascir::ImplGraph &graph, const std::string &workspace_buffer_arg_override = "");
  static std::string GetIncludeApiHeaderFiles(const ascir::FusedScheduledResult &fused_schedule_result,
                                              bool enable_input_view = false);
  static bool CanSkipReduceGroupSync(const ascir::ScheduledResult &scheduled, size_t group_index);
  static std::string IncludeAndDefines(const ascir::FusedScheduledResult &fused_schedule_result,
                                       const std::string &kernel_task_type, bool use_tensor_desc = false,
                                       bool is_inductor = false);
  std::string TilingKeyFuncDeclare(const std::string &impl_graph_name, const std::string &tiling_data) const;
  std::string GenTilingFuncCall(const std::string &impl_graph_name, const std::string &tiling_data, uint32_t index,
                                bool enable_group_parallel = false, bool need_sync_all = false,
                                const std::string &workspace_tiling_data = "t") const;
  std::string GenTilingFuncCall(const std::string &impl_graph_name, const std::string &tiling_data, uint32_t index,
                                bool enable_group_parallel, bool need_sync_all,
                                const std::string &workspace_tiling_data,
                                const std::string &workspace_arg_override) const;
  std::string GenTilingFuncCall(const std::string &impl_graph_name, const std::string &tiling_data) const;
  // launch_decouple：rtLaunch 运行时形态判定（与 fusion_mode_runtime 同口径，排除
  // conv2d）；缺省 false 走 legacy constexpr 形态（GE 路径不受影响）。
  std::string GenCubeTilingFuncCall(const ascir::ImplGraph &impl_graph, bool is_dynamic = false,
                                    bool launch_decouple = false) const;
  std::string GenCubeTilingSingleFuncCall(const CubeTilingOptions &options,
                                          const std::string &callback_name = "") const;
  af::Status GenCubeCommonTiling(std::stringstream &ss, const bool is_batch, bool is_conv2d = false,
                                 bool is_dynamic = false, bool is_db = false, const std::string &callback_name = "",
                                 bool launch_decouple = false) const;
  // launch_decouple：kCommon 兜底组的 cube 调用经此重载生成——rtLaunch 7 参模板作用域
  // 无 TILING_DATA_T，缺省 false 发射 mat_mul_v3<TILING_DATA_T> 会编译期 undeclared。
  std::string GenCubeCommonTilingSingleFuncCall(const ascir::ImplGraph &impl_graph,
                                                const std::string &output_arg_override = "", bool is_dynamic = false,
                                                bool launch_decouple = false, bool fixpipe_relu = false) const;
  static std::string KernelFuncDeclare(const std::string &graph_name,
                                       const ascir::FusedScheduledResult &fused_schedule_result,
                                       bool use_list_tensor = false, bool is_inductor = false, bool is_conv2d = false,
                                       bool launch_decouple = false);
  Status BindWorkspaceInput(ascir::TensorId tensor_id, const std::string &input_name, size_t input_index);
  Status GlobalTensorInit(std::string &result, const std::string &workspace_buffer_arg_override = "") const;
  Status GlobalTensorAssign(std::string &result) const;
  Status GlobalTensorDefine(std::string &result) const;
  Status LocalTensorQueBufAlloc(std::string &result, const ascir::ImplGraph &graph) const;
  static Status GenKernelFuncByTilingKey(const ascir::FusedScheduledResult &fused_schedule_result,
                                         std::stringstream &ss, bool use_list_tensor = false,
                                         const CodegenConfig &config = {false, true},
                                         const std::string &kernel_task_type = "");
  void SetUseListTensor(bool use_list_tensor);
  Status ParseOptimizeInfo(const ascir::NodeView &node, const ascir::TensorView &tensor);
  // 归约输出是否为整行归约得到的标量，且已被消费者直接当作标量操作数
  static bool IsReduceOutputUsedAsScalarOperand(const ascir::NodeView &node);
  Status ParseScalarNeedGenBlkTensors(const ascir::NodeView &node, ascir::TensorId id);
  Status OutputTensorIsUbScalar(const ascir::NodeView &node, bool &is_ub_scalar) const;
  Status GenerateKernelByNode(const ascir::ImplGraph &graph, std::stringstream &ss,
                              std::unordered_set<const std::string *> &kernel_file_ptr, bool is_dynamic);
  Status GenerateMacro(std::stringstream &ss);
  Status GenerateSubGraphFuncDef(const Loop *loop, std::stringstream &ss) const;
  void SetUsingAttCalcQBTSizeConfig(bool using_att_calc_qbt_size);
  void SetEnableParallelCompile(bool enable_parallel_compile);
  bool GetEnableParallelCompile() const;
  Status InitL2CacheHintInfo(const ascir::FusedScheduledResult &fused_scheduled_result, const ascir::ImplGraph &graph);
  // kCommon 兜底组计数：rtLaunch AIV 单元仅在有兜底组时生成（见 codegen.cpp 调用处）。
  static size_t CountCommonFallbackGroups(const ascir::FusedScheduledResult &fused_schedule_result);
  static Status GenGeDynamicCvUbFuncs(const ascir::FusedScheduledResult &fused_schedule_result, size_t graph_id,
                                      size_t result_id, const CodegenConfig &config, bool use_list_tensor,
                                      std::stringstream &ss, std::stringstream &calls,
                                      std::unordered_set<const std::string *> &kernel_file_ptr,
                                      bool launch_decouple = false);
  Status GenerateVecFuncOfCVFusion(std::stringstream &result, bool vector_no_db_flag, bool is_conv2d,
                                   bool is_dynamic = false, bool is_inductor = false,
                                   const std::string &callback_name = "", bool static_inductor_shape = false,
                                   bool launch_decouple = false);
  // launch_decouple：rtLaunch 运行时形态判定（与 fusion_mode_runtime 同口径，排除
  // conv2d）；缺省 false 走 legacy constexpr 形态（GE 路径不受影响）。
  Status InitCVFusionAddr(std::stringstream &result, bool vector_no_db_flag, bool is_dynamic = false,
                          bool is_inductor = false, bool is_conv2d = false, const std::string &callback_name = "",
                          bool launch_decouple = false);
  static std::string GenKernelFuncCallForInductor(const ascir::FusedScheduledResult &fused_schedule_result);
  // Inductor CV rtLaunch 分派入口（launch_decouple 开启时替代 AutofuseLaunch，由
  // pyautofuse codegen_bin 入口驱动）：
  // extern "C" __global__ 入口函数体内承载原 host 侧位域解码/分发树，tiling 末参按值
  // 仅在动态形态下存在，随 launch 命令搬运至参数区并供运行期分发；静态 const 场景读
  // kConstTilingData。模板经引用直吃该值参（无视图 memcpy 中转）。is_aiv_entry=true
  // 时生成 AIV 入口（KERNEL_TYPE_AIV_ONLY），否则生成 MIX 入口（kernel_task_type 标注）。
  // 双 bin 拆分谓词为编译单元归属（AIV bin 含核内不可达死分支，由 AF_AIV_UNIT 宏裁剪）。
  static std::string GenCvDispatchEntryForInductor(const ascir::FusedScheduledResult &fused_schedule_result,
                                                   const std::string &kernel_task_type, bool is_aiv_entry);
  Status ParseUbScalarOptimizationInfo(const ascir::NodeView &node, Tensor &t, ascir::TensorId id, bool is_all_link_vf);
  Status JudgeIsLoadLinkStoreAndVec(const ascir::NodeView &node, Tensor &t, ascir::TensorId id) const;

 private:
  static std::vector<std::string> GenPackingFunctions(std::stringstream &ss_define,
                                                      const std::vector<Variable> &kernel_args,
                                                      const std::vector<std::vector<std::string>> &per_group_func_calls,
                                                      int64_t max_group_per_compile_unit, uint32_t &function_id,
                                                      bool support_parallel_compile);
  static void GenPackingFunctionCalls(std::stringstream &ss, const std::vector<Variable> &kernel_args,
                                      const std::vector<std::string> &func_names);
  static std::string PackingFuncDeclare(const std::string &func_name, const std::vector<Variable> &kernel_args);
  static void AppendFuncCall(std::stringstream &ss, std::vector<std::vector<std::string>>::const_iterator begin,
                             std::vector<std::vector<std::string>>::const_iterator end);
  static void AppendFuncCall(std::stringstream &ss, std::vector<std::vector<TilingFuncCall>> &per_group_func_calls,
                             std::vector<TilingFuncCall> &current, size_t depth, uint32_t &tiling_key,
                             bool is_cube = false);
  static std::vector<Variable> PackingFuncArgs(const std::string &tiling_data_type,
                                               const ::ascir::FusedScheduledResult &fused_schedule_result,
                                               bool use_list_tensor);
  static void FakeTilingIds(std::stringstream &ss, uint32_t function_id_end);
  Status ParseWorkspaceTensor(const ascir::TensorAttr *tensor, const ascir::FusedScheduledResult &fused_schedule_result,
                              std::set<int64_t> &output_indices,
                              const std::unordered_map<ascir::TensorId, size_t> &output_tensorid_to_index,
                              const std::map<size_t, std::string> output_index_to_name);
  static Status GenSingleGroupKernelWithRegTilingKey(const ascir::FusedScheduledResult &fused_schedule_result,
                                                     const CodegenConfig &config, std::stringstream &ss,
                                                     std::stringstream &ss1, bool use_list_tensor);
  static Status GenMulGroupKernelWithRegTilingKey(const ascir::FusedScheduledResult &fused_schedule_result,
                                                  const CodegenConfig &config, std::stringstream &ss,
                                                  std::stringstream &ss1, bool use_list_tensor);
  static Status GenKernelFuncWithRegTilingKey(const ascir::FusedScheduledResult &fused_schedule_result,
                                              const CodegenConfig &config, std::stringstream &ss,
                                              std::stringstream &ss1, bool use_list_tensor);
  static Status GenSingleGroupKernelWithParseTilingData(const ascir::FusedScheduledResult &fused_schedule_result,
                                                        const std::vector<af::AscGraph> &schedule_graphs,
                                                        const CodegenConfig &config, std::stringstream &ss,
                                                        std::stringstream &ss1, bool use_list_tensor,
                                                        std::unordered_set<const std::string *> &kernel_file_ptr);
  static Status GenMulGroupKernelWithParseTilingData(const ascir::FusedScheduledResult &fused_schedule_result,
                                                     const size_t graph_id, const CodegenConfig &config,
                                                     std::stringstream &ss, std::stringstream &ss1,
                                                     bool use_list_tensor,
                                                     std::unordered_set<const std::string *> &kernel_file_ptr);
  static Status GenKernelFuncWithParseTilingData(const ascir::FusedScheduledResult &fused_schedule_result,
                                                 const CodegenConfig &config, std::stringstream &ss,
                                                 std::stringstream &ss1, bool use_list_tensor);
  static int64_t GetMaxGroupPerCompileUnit(bool enable_parallel_compile);
  static Status GenCubeCommonFuncOfCVFusion(const ascir::FusedScheduledResult &fused_schedule_result,
                                            const size_t graph_id, const size_t common_index,
                                            const CodegenConfig &config, std::stringstream &ss, std::stringstream &ss1,
                                            const bool use_list_tensor,
                                            std::unordered_set<const std::string *> &kernel_file_ptr,
                                            bool is_dynamic = false);
  static Status GenCubeCommonFuncForScheduleGroup(
      const ascir::FusedScheduledResult &fused_schedule_result, const size_t graph_id, const size_t common_index,
      const size_t group_index, const CodegenConfig &config, std::stringstream &ss, std::stringstream &res_ss,
      const bool use_list_tensor, std::unordered_set<const std::string *> &kernel_file_ptr, CvFusionContext context);
  // kCommon 调度组按实现类型拆分：cube 组生成 cube 核函数定义，vector 组按输出复用计划生成实现。
  static Status GenCommonCubeFuncForScheduleGroup(const ascir::FusedScheduledResult &fused_schedule_result,
                                                  const ascir::ImplGraph &graph, bool enable_group_parallel,
                                                  ascir::CubeTemplateType cube_type, const CodegenConfig &config,
                                                  const std::string &output, std::stringstream &ss,
                                                  std::stringstream &res_ss, bool use_list_tensor,
                                                  std::unordered_set<const std::string *> &kernel_file_ptr,
                                                  CvFusionContext context);
  // 输出复用计划下的直出实现：为第 index 个实现生成直出图的调用，写入 direct_calls。
  static Status AppendCommonDirectOutputCall(const ascir::FusedScheduledResult &fused_schedule_result,
                                             const ascir::ImplGraph &graph, const ascir::ImplGraph &direct_graph,
                                             size_t index, const ascir::ScheduledResult &scheduled,
                                             const CommonOutputReusePlan &plan, const CodegenConfig &config,
                                             ascir::TensorId cube_output_id, bool use_list_tensor,
                                             std::stringstream &ss, std::stringstream &direct_calls,
                                             std::unordered_set<const std::string *> &kernel_file_ptr, size_t graph_id,
                                             size_t common_index, size_t group_index);
  static Status GenCommonVectorFuncForScheduleGroup(const ascir::FusedScheduledResult &fused_schedule_result,
                                                    size_t graph_id, size_t common_index, size_t group_index,
                                                    const ascir::ScheduledResult &scheduled,
                                                    const std::shared_ptr<const CommonOutputReusePlan> &plan,
                                                    const CodegenConfig &config, std::stringstream &ss,
                                                    std::stringstream &res_ss, bool use_list_tensor,
                                                    std::unordered_set<const std::string *> &kernel_file_ptr);
  // kCommon 的调度组按实现类型分派：cube 组与 vector 组各自生成调用文本。
  static Status GenCommonGroupCallsOfCVFusion(const ascir::FusedScheduledResult &fused_schedule_result, size_t graph_id,
                                              size_t common_index, size_t group_index,
                                              const ascir::ScheduleGroup &group, const CodegenConfig &config,
                                              std::stringstream &ss, bool use_list_tensor,
                                              std::unordered_set<const std::string *> &kernel_file_ptr, bool is_dynamic,
                                              bool launch_decouple, bool compile_time_mix_mode, std::string &calls);
  // kCommon 的 cube 调度组按形态拆分：动态形态为 mix 链与 mix==0 体，legacy 形态为宏门控体。
  static Status GenCommonCubeGroupOfCVFusion(const ascir::FusedScheduledResult &fused_schedule_result, size_t graph_id,
                                             size_t common_index, size_t group_index, const CodegenConfig &config,
                                             std::stringstream &ss, bool use_list_tensor,
                                             std::unordered_set<const std::string *> &kernel_file_ptr, bool is_dynamic,
                                             bool launch_decouple, bool compile_time_mix_mode, std::string &calls);
  static Status GenCommonCubeMixChainOfCVFusion(const ascir::FusedScheduledResult &fused_schedule_result,
                                                size_t graph_id, size_t common_index, size_t group_index,
                                                const CodegenConfig &config, std::stringstream &ss,
                                                std::stringstream &cube_ss, bool use_list_tensor,
                                                std::unordered_set<const std::string *> &kernel_file_ptr,
                                                bool launch_decouple, bool compile_time_mix_mode);
  static Status GenCommonCubeMixZeroOfCVFusion(const ascir::FusedScheduledResult &fused_schedule_result,
                                               size_t graph_id, size_t common_index, size_t group_index,
                                               const CodegenConfig &config, std::stringstream &ss,
                                               std::stringstream &cube_ss, bool use_list_tensor,
                                               std::unordered_set<const std::string *> &kernel_file_ptr,
                                               bool launch_decouple);
  static Status GenCommonVectorGroupOfCVFusion(const ascir::FusedScheduledResult &fused_schedule_result,
                                               size_t graph_id, size_t common_index, size_t group_index,
                                               const CodegenConfig &config, std::stringstream &ss, bool use_list_tensor,
                                               std::unordered_set<const std::string *> &kernel_file_ptr,
                                               bool is_dynamic, std::string &calls);
  Status AppendInputGlobalTensorInit(std::stringstream &ss) const;
  Status AppendOutputGlobalTensorInit(std::stringstream &ss) const;
  Status AppendConstTensorInit(std::stringstream &ss) const;
  Status AppendUbScalarTensorInit(std::stringstream &ss) const;
  static Status GenCommonVectorImpl(const ascir::FusedScheduledResult &fused, const ascir::ImplGraph &graph,
                                    const CodegenConfig &config, size_t index, bool enable_group_parallel,
                                    bool use_list_tensor, ascir::TensorId cube_output_id,
                                    const std::vector<ascir::ScheduleGroup> &groups,
                                    const CommonOutputReusePlan *direct_output, const std::string &workspace_override,
                                    std::stringstream &ss, std::stringstream &calls,
                                    std::unordered_set<const std::string *> &kernel_files);
  Status AppendWorkspaceTensorInit(std::stringstream &ss, const std::string &workspace_buffer_arg_override) const;
  Status GenL2CacheHintCode(std::stringstream &ss) const;
  struct CvKernelContext;
  static Status AppendCvKernelTilingPrologue(CvKernelContext &ctx);
  static Status GenInductorFixpipKernel(CvKernelContext &ctx, bool has_b_view);
  static Status AppendCvKernelFusionBranch(CvKernelContext &ctx);
  static Status GenCvKernelCommonCase(CvKernelContext &ctx, size_t graph_id, size_t result_id);
  static Status PrepareCvKernelImpl(Kernel &kernel, CvKernelContext &ctx, const ascir::ImplGraph &graph,
                                    ascir::CubeTemplateType cv_fusion_type, size_t tiling_case_id,
                                    bool enable_group_parallel);
  static Status GenCvKernelImpl(CvKernelContext &ctx, size_t graph_id, size_t result_id, size_t group_id,
                                size_t impl_id, bool &vector_no_db_flag, bool &enable_parallel_compile,
                                std::vector<std::string> &func_calls);
  static Status CollectCvKernelGroupCalls(CvKernelContext &ctx, size_t graph_id, size_t result_id,
                                          std::vector<std::vector<std::string>> &per_group_func_calls,
                                          bool &enable_parallel_compile);
  static Status GenCvKernelScheduledResult(CvKernelContext &ctx, size_t graph_id, size_t result_id);
  static Status GenCVKernelFuncWithMulGroup(const ascir::FusedScheduledResult &fused_schedule_result,
                                            const CodegenConfig &config, std::stringstream &ss, std::stringstream &ss1,
                                            bool use_list_tensor);

 private:
  static Status GenCubeCommonFuncForAIV(const ascir::FusedScheduledResult &fused_schedule_result, size_t graph_id,
                                        const size_t common_index, const size_t group_index,
                                        const CodegenConfig &config, std::stringstream &ss, std::stringstream &vec_ss,
                                        const bool use_list_tensor,
                                        std::unordered_set<const std::string *> &kernel_file_ptr);
  static Status GenCubeCommonFuncForAIC(const ascir::FusedScheduledResult &fused_schedule_result, size_t graph_id,
                                        const size_t common_index, const size_t group_index,
                                        const CodegenConfig &config, std::stringstream &ss, std::stringstream &cube_ss,
                                        const bool use_list_tensor,
                                        std::unordered_set<const std::string *> &kernel_file_ptr);
  static Status GenCubeCommonFuncForAICMix(const ascir::FusedScheduledResult &fused_schedule_result,
                                           const size_t graph_id, const size_t common_index, const size_t group_index,
                                           const CodegenConfig &config, std::stringstream &ss,
                                           std::stringstream &cube_ss, const bool use_list_tensor,
                                           std::unordered_set<const std::string *> &kernel_file_ptr);
  static Status GenCubeCommonFuncForAICMixDynamic(const ascir::FusedScheduledResult &fused_schedule_result,
                                                  const size_t graph_id, const size_t common_index,
                                                  const size_t group_index, const CodegenConfig &config,
                                                  std::stringstream &ss, std::stringstream &cube_ss,
                                                  const bool use_list_tensor,
                                                  std::unordered_set<const std::string *> &kernel_file_ptr);
  static Status GenCubeCommonFuncForAIVMixDynamic(const ascir::FusedScheduledResult &fused_schedule_result,
                                                  const size_t graph_id, const size_t common_index,
                                                  const size_t group_index, const CodegenConfig &config,
                                                  std::stringstream &ss, std::stringstream &cube_ss,
                                                  const bool use_list_tensor,
                                                  std::unordered_set<const std::string *> &kernel_file_ptr);
  static Status GenCubeCommonFuncForAICDynamic(const ascir::FusedScheduledResult &fused_schedule_result,
                                               const size_t graph_id, const size_t common_index,
                                               const size_t group_index, const CodegenConfig &config,
                                               std::stringstream &ss, std::stringstream &cube_ss,
                                               const bool use_list_tensor,
                                               std::unordered_set<const std::string *> &kernel_file_ptr);
  static Status GenCubeCommonFuncForAIVDynamic(const ascir::FusedScheduledResult &fused_schedule_result,
                                               const size_t graph_id, const size_t common_index,
                                               const size_t group_index, const CodegenConfig &config,
                                               std::stringstream &ss, std::stringstream &vec_ss,
                                               const bool use_list_tensor,
                                               std::unordered_set<const std::string *> &kernel_file_ptr);
  std::map<std::string, size_t> input_name_to_index_;
  std::map<std::string, size_t> output_name_to_index_;
  bool use_list_tensor_ = false;
  bool enable_parallel_compile_ = true;
  const ascir::GmTensorSizes *gm_tensor_sizes_{};
  std::set<size_t> skip_l2_cache_hint_input_indices_;
  int64_t l2_size_ = 0;
  bool l2_hint_always_enabled_ = false;
};
}  // namespace codegen

std::ostream &operator<<(std::ostream &os, const codegen::Code &obj);

Status LoopAxisDistance(const std::vector<ascir::AxisId> &current_loop,
                        const std::vector<ascir::AxisId> &node_sched_axis, const ascir::AxisId node_loop_axis,
                        int32_t &distance);
#endif
