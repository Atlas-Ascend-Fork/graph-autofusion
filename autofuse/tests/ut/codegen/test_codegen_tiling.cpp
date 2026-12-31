/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"

#include "autofuse_config/auto_fuse_config.h"
#include "gen_tiling_impl.h"
#include "final_tiling_log_gen.h"
#define private public
#define protected public
#include "high_perf_tiling_code_gen_impl.h"
#include "codegen.h"
#include "codegen_kernel.h"
#include "codegen_tiling.h"
#include "codegen_tiling_data.h"
#include "codegen_tiling_utils.h"
#include "codegen_tiling_cube_wrapper.h"
#include "ascendc_api_registry.h"
#include "common_utils.h"
#include "ascir_ops.h"
#include "ascir_ops_utils.h"
#include "schedule_result.h"
#include "runtime_stub.h"
#include "platform_context.h"
#include "../../common/att/soc_perf_test_config.h"
#include "ascgraph_info_complete.h"
#include "asc_graph_utils.h"
#include "optimize/pre_process/pre_process.h"
#if defined(FALSE)
#pragma push_macro("FALSE")
#undef FALSE
#define AUTOFUSE_TEST_PUSHED_FALSE 1
#endif
#if defined(TRUE)
#pragma push_macro("TRUE")
#undef TRUE
#define AUTOFUSE_TEST_PUSHED_TRUE 1
#endif
#if defined(FAILED)
#pragma push_macro("FAILED")
#undef FAILED
#define AUTOFUSE_TEST_PUSHED_FAILED 1
#endif
#include "transpose/transpose_api_call.h"
#ifdef AUTOFUSE_TEST_PUSHED_FAILED
#pragma pop_macro("FAILED")
#undef AUTOFUSE_TEST_PUSHED_FAILED
#endif
#ifdef AUTOFUSE_TEST_PUSHED_TRUE
#pragma pop_macro("TRUE")
#undef AUTOFUSE_TEST_PUSHED_TRUE
#endif
#ifdef AUTOFUSE_TEST_PUSHED_FALSE
#pragma pop_macro("FALSE")
#undef AUTOFUSE_TEST_PUSHED_FALSE
#endif
#include "optimize/optimize.h"
#include "share_graph.h"
#include "tests/common/inductor_pgo_codegen_test_utils.h"
#include "ascir_node_param/ascir_node_param.h"
#include "att/gen_model_info/parser/ascend_graph_parser.h"
#include "att/gen_model_info/expr_gen/exe_time_pass.h"
#include "att/gen_model_info/gen_model_info.h"
#include "att/gen_model_info/utils/node_expr_id.h"
#include "tests/ut/att/testcase/gen_model_info/core/test_brc_buf_graph.h"
#include "tests/ut/att/utils/graph_construct_utils.h"
#include <cstdlib>
#include <fstream>
#include <filesystem>
#include <set>
#include <stdexcept>
#include <sys/wait.h>
#include <unistd.h>

namespace {
// RAII guard so a failed ASSERT_* mid-test still restores the environment
// instead of leaking the MLIR codegen configuration into later tests.
struct ScopedMlirCodegenEnv {
  ScopedMlirCodegenEnv() {
    const char *old_value = getenv("AUTOFUSE_DFX_FLAGS");
    saved_value = old_value == nullptr ? "" : old_value;
    had_value = old_value != nullptr;
    setenv("AUTOFUSE_DFX_FLAGS", "--mlir_codegen_config=mlir;", 1);
  }
  ~ScopedMlirCodegenEnv() {
    if (had_value) {
      setenv("AUTOFUSE_DFX_FLAGS", saved_value.c_str(), 1);
    } else {
      unsetenv("AUTOFUSE_DFX_FLAGS");
    }
  }

 private:
  std::string saved_value;
  bool had_value = false;
};

std::pair<int, std::string> execute_command(const std::string &command) {
  std::array<char, 128> buffer;
  std::string output;
  std::unique_ptr<FILE, decltype(&pclose)> pipe(popen(command.c_str(), "r"), pclose);

  if (!pipe) {
    throw std::runtime_error("Failed to open pipe");
  }

  while (fgets(buffer.data(), buffer.size(), pipe.get()) != nullptr) {
    output += buffer.data();
  }

  return {WEXITSTATUS(pclose(pipe.release())), output};
}

bool CompileCode(const std::string &code, bool append_main = true) {
  std::string cmake_dir = CMAKE_BINARY_DIR;
  // 临时目录
  std::string temp_dir = cmake_dir + "/tests/ut/temp_compile_codegen_tiling";
  std::filesystem::remove_all(temp_dir);
  std::filesystem::create_directories(temp_dir);
  // 生成的 C++ 文件路径
  std::string source_file = temp_dir + "/temp_codegen_infershape.cpp";
  // 生成 C++ 代码
  std::ofstream source_stream(source_file);
  source_stream << code;
  if (append_main) {
    source_stream << R"(
        int main() {
            return 0;
        }
    )";
  }
  source_stream.close();
  // 头文件路径
  std::string ascend_install_path = ASCEND_INSTALL_PATH;
  std::string include_path = "-I" + ascend_install_path + "/include/ ";
  std::string link_path = "-L" + ascend_install_path + "/lib64";
  // 编译代码
  std::string compile_command = "g++ -std=c++17 " + include_path + " " + link_path + " " + source_file + " -lc_sec";
  auto [compile_exit_code, compile_output] = execute_command(compile_command);
  // 清理临时目录
  std::filesystem::remove_all(temp_dir);
  return compile_exit_code == 0;
}

bool CompileAndRunCode(const std::string &code) {
  const std::string temp_dir = std::string(CMAKE_BINARY_DIR) + "/tests/ut/temp_run_codegen_tiling";
  std::filesystem::remove_all(temp_dir);
  std::filesystem::create_directories(temp_dir);
  const std::string source_file = temp_dir + "/temp_codegen_tiling.cpp";
  const std::string binary_file = temp_dir + "/temp_codegen_tiling";

  std::ofstream source_stream(source_file);
  source_stream << code;
  source_stream.close();

  const std::string compile_command = "g++ -std=c++17 " + source_file + " -o " + binary_file;
  const auto [compile_exit_code, compile_output] = execute_command(compile_command);
  if (compile_exit_code != 0) {
    std::filesystem::remove_all(temp_dir);
    return false;
  }

  const auto [run_exit_code, run_output] = execute_command(binary_file);
  std::filesystem::remove_all(temp_dir);
  return run_exit_code == 0;
}

void ExpectSystemHeaders(const std::string &source, const std::vector<std::string> &required,
                         const std::vector<std::string> &forbidden) {
  for (const auto &header : required) {
    EXPECT_NE(source.find("#include <" + header + ">"), std::string::npos) << header;
  }
  for (const auto &header : forbidden) {
    EXPECT_EQ(source.find("#include <" + header + ">"), std::string::npos) << header;
  }
}

std::string GetSplitContent(const std::string &combined, const std::string &key) {
  const std::string begin_marker = "// AUTOFUSE_SPLIT_FILE_BEGIN: " + key + "\n";
  const std::string end_marker = "// AUTOFUSE_SPLIT_FILE_END: " + key + "\n";
  const size_t begin = combined.find(begin_marker);
  if (begin == std::string::npos) {
    return {};
  }
  const size_t content_begin = begin + begin_marker.size();
  const size_t end = combined.find(end_marker, content_begin);
  if (end == std::string::npos) {
    return {};
  }
  return combined.substr(content_begin, end - content_begin);
}

uint64_t StableSourceHash(const std::string &source) {
  uint64_t hash = 1469598103934665603ULL;
  for (const unsigned char ch : source) {
    hash = (hash ^ ch) * 1099511628211ULL;
  }
  return hash;
}

using autofuse::tests::ScopedAutofusePgoFlag;

bool g_soc_codegen_func_called = false;

bool SuccessSocCodegenFunc(const std::string &op_name, const ascir::FusedScheduledResult &fused_schedule_result,
                           std::map<std::string, std::string> &options,
                           std::map<std::string, std::string> &tiling_file_name_to_content, bool is_inductor_scene) {
  (void)op_name;
  (void)fused_schedule_result;
  (void)options;
  (void)tiling_file_name_to_content;
  (void)is_inductor_scene;
  g_soc_codegen_func_called = true;
  return true;
}

bool VectorOnlyCvCodegenFunc(const std::string &op_name, const ascir::FusedScheduledResult &fused_schedule_result,
                             std::map<std::string, std::string> &options,
                             std::map<std::string, std::string> &tiling_file_name_to_content, bool is_inductor_scene) {
  for (const auto &results : fused_schedule_result.node_idx_to_scheduled_results) {
    for (const auto &result : results) {
      EXPECT_EQ(result.schedule_groups.size(), 1U);
      for (const auto &group : result.schedule_groups) {
        EXPECT_FALSE(ascgen_utils::IsCubeGroupType(group));
      }
    }
  }
  return SuccessSocCodegenFunc(op_name, fused_schedule_result, options, tiling_file_name_to_content, is_inductor_scene);
}

class ScopedSocPlatformState {
 public:
  ScopedSocPlatformState() {
    has_state_ = ge::PlatformContext::GetInstance().GetPlatformInfo(saved_info_) == af::SUCCESS;
    std::string npu_arch;
    has_state_ =
        has_state_ && ge::PlatformContext::GetInstance().GetPlatformTarget(npu_arch, saved_soc_) == af::SUCCESS;
  }

  ~ScopedSocPlatformState() {
    if (has_state_) {
      (void)ge::PlatformContext::GetInstance().SetPlatformTarget(saved_info_, saved_soc_);
      return;
    }
    ge::PlatformContext::GetInstance().Reset();
  }

 private:
  bool has_state_{false};
  ge::PlatformInfo saved_info_{};
  std::string saved_soc_;
};
}  // namespace

namespace {

static void CreateElemwiseGraphWithRelu(af::AscGraph &graph) {
  auto n = graph.CreateSizeVar(1);
  auto c = graph.CreateSizeVar(64);
  auto h = graph.CreateSizeVar(56);
  auto w = graph.CreateSizeVar(56);

  auto z_n = graph.CreateAxis("z_n", n);
  auto z_c = graph.CreateAxis("z_c", c);
  auto z_h = graph.CreateAxis("z_h", h);
  auto z_w = graph.CreateAxis("z_w", w);

  af::ascir_op::Data data0("data0", graph);
  data0.attr.sched.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  data0.y.dtype = ge::DT_FLOAT;
  *data0.y.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  data0.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data0.y.strides = {c * h * w, h * w, w, af::ops::One};
  *data0.y.repeats = {n, c, h, w};
  data0.ir_attr.SetIndex(0);

  af::ascir_op::Load load0("load0");
  load0.attr.sched.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  load0.x = data0.y;
  *load0.y.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  load0.y.dtype = ge::DT_FLOAT;
  *load0.y.strides = {c * h * w, h * w, w, af::ops::One};
  *load0.y.repeats = {n, c, h, w};

  af::ascir_op::Relu relu("relu");
  graph.AddNode(relu);
  relu.x = load0.y;
  relu.attr.sched.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  relu.y.dtype = ge::DT_FLOAT;
  *relu.y.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  *relu.y.repeats = {n, c, h, w};
  *relu.y.strides = {c * h * w, h * w, w, af::ops::One};
  relu.attr.api.compute_type = af::ComputeType::kComputeElewise;

  af::ascir_op::Store store_op("store");
  store_op.attr.sched.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  store_op.x = relu.y;
  *store_op.y.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  store_op.y.dtype = ge::DT_FLOAT;
  *store_op.y.strides = {c * h * w, h * w, w, af::ops::One};
  *store_op.y.repeats = {n, c, h, w};

  af::ascir_op::Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = ge::DT_FLOAT;
  output_op.ir_attr.SetIndex(0);
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  auto x1Local = graph.FindNode("data0");
  x1Local->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  x1Local->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareUB;
  x1Local->outputs[0].attr.mem.position = af::Position::kPositionVecIn;
}

static void VerifyTilingCodeBasic(const std::map<std::string, std::string> &res) {
  auto pos = res.at("tiling_def_and_tiling_const").find("extern \"C\" int64_t FindBestTilingKey");
  ASSERT_NE(pos, std::string::npos);
  auto static_shape_pos =
      res.at("tiling_def_and_tiling_const").find("extern \"C\" bool AutofuseIsStaticShape() {\n  return true;");
  ASSERT_NE(static_shape_pos, std::string::npos);
  auto tiling_func_pos = res.at("tiling_def_and_tiling_const").find("extern \"C\" ge::graphStatus TilingFunc");
  ASSERT_NE(tiling_func_pos, std::string::npos);
  auto get_size_pos = res.at("tiling_def_and_tiling_const").find("extern \"C\" size_t GetTilingDataSize()");
  ASSERT_NE(get_size_pos, std::string::npos);
  auto tiling_data_pos = res.at("tiling_def_and_tiling_const").find("AutofuseTilingData");
  ASSERT_NE(tiling_data_pos, std::string::npos);
}

static void CreateConv2DOffsetBiasGraph(af::AscGraph &conv2d_offset_bias_graph) {
  auto n_ob = conv2d_offset_bias_graph.CreateSizeVar(1);
  auto c_ob = conv2d_offset_bias_graph.CreateSizeVar(64);
  auto h_ob = conv2d_offset_bias_graph.CreateSizeVar(56);
  auto w_ob = conv2d_offset_bias_graph.CreateSizeVar(56);

  auto z_n_ob = conv2d_offset_bias_graph.CreateAxis("z_n", n_ob);
  auto z_c_ob = conv2d_offset_bias_graph.CreateAxis("z_c", c_ob);
  auto z_h_ob = conv2d_offset_bias_graph.CreateAxis("z_h", h_ob);
  auto z_w_ob = conv2d_offset_bias_graph.CreateAxis("z_w", w_ob);

  af::ascir_op::Data data0_ob("data0", conv2d_offset_bias_graph);
  data0_ob.attr.sched.axis = {z_n_ob.id, z_c_ob.id, z_h_ob.id, z_w_ob.id};
  data0_ob.y.dtype = ge::DT_FLOAT16;
  *data0_ob.y.axis = {z_n_ob.id, z_c_ob.id, z_h_ob.id, z_w_ob.id};
  data0_ob.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data0_ob.y.strides = {c_ob * h_ob * w_ob, h_ob * w_ob, w_ob, af::ops::One};
  *data0_ob.y.repeats = {n_ob, c_ob, h_ob, w_ob};
  data0_ob.ir_attr.SetIndex(0);

  af::ascir_op::Load load0_ob("load0");
  load0_ob.attr.sched.axis = {z_n_ob.id, z_c_ob.id, z_h_ob.id, z_w_ob.id};
  load0_ob.x = data0_ob.y;
  *load0_ob.y.axis = {z_n_ob.id, z_c_ob.id, z_h_ob.id, z_w_ob.id};
  load0_ob.y.dtype = ge::DT_FLOAT16;
  *load0_ob.y.strides = {c_ob * h_ob * w_ob, h_ob * w_ob, w_ob, af::ops::One};
  *load0_ob.y.repeats = {n_ob, c_ob, h_ob, w_ob};

  af::ascir_op::Data data1_ob("data1", conv2d_offset_bias_graph);
  data1_ob.y.dtype = ge::DT_FLOAT16;
  data1_ob.attr.sched.axis = {z_n_ob.id, z_c_ob.id, z_h_ob.id, z_w_ob.id};
  *data1_ob.y.axis = {z_n_ob.id, z_c_ob.id, z_h_ob.id, z_w_ob.id};
  data1_ob.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data1_ob.y.repeats = {af::ops::One, af::ops::One, af::ops::One, af::ops::One};
  *data1_ob.y.strides = {af::ops::Zero, af::ops::Zero, af::ops::Zero, af::ops::Zero};
  data1_ob.ir_attr.SetIndex(1);

  af::ascir_op::Load load1_ob("load1");
  load1_ob.x = data1_ob.y;
  load1_ob.attr.sched.axis = {z_n_ob.id, z_c_ob.id, z_h_ob.id, z_w_ob.id};
  load1_ob.y.dtype = ge::DT_FLOAT16;
  *load1_ob.y.axis = {z_n_ob.id, z_c_ob.id, z_h_ob.id, z_w_ob.id};
  *load1_ob.y.strides = {af::ops::Zero, af::ops::Zero, af::ops::Zero, af::ops::Zero};
  *load1_ob.y.repeats = {af::ops::One, af::ops::One, af::ops::One, af::ops::One};

  af::ascir_op::Data data2_ob("data2", conv2d_offset_bias_graph);
  data2_ob.y.dtype = ge::DT_FLOAT;
  data2_ob.attr.sched.axis = {z_c_ob.id};
  *data2_ob.y.axis = {z_c_ob.id};
  data2_ob.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data2_ob.y.repeats = {c_ob};
  *data2_ob.y.strides = {af::ops::One};
  data2_ob.ir_attr.SetIndex(2);

  af::ascir_op::Load load2_ob("load2");
  load2_ob.x = data2_ob.y;
  load2_ob.attr.sched.axis = {z_c_ob.id};
  load2_ob.y.dtype = ge::DT_FLOAT;
  *load2_ob.y.axis = {z_c_ob.id};
  *load2_ob.y.strides = {af::ops::One};
  *load2_ob.y.repeats = {c_ob};

  af::ascir_op::Data data3_ob("data3", conv2d_offset_bias_graph);
  data3_ob.y.dtype = ge::DT_FLOAT16;
  data3_ob.attr.sched.axis = {z_c_ob.id};
  *data3_ob.y.axis = {z_c_ob.id};
  data3_ob.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data3_ob.y.repeats = {c_ob};
  *data3_ob.y.strides = {af::ops::One};
  data3_ob.ir_attr.SetIndex(3);

  af::ascir_op::Load load3_ob("load3");
  load3_ob.x = data3_ob.y;
  load3_ob.attr.sched.axis = {z_c_ob.id};
  load3_ob.y.dtype = ge::DT_FLOAT16;
  *load3_ob.y.axis = {z_c_ob.id};
  *load3_ob.y.strides = {af::ops::One};
  *load3_ob.y.repeats = {c_ob};

  af::ascir_op::Conv2DOffsetBias conv2d_offset_bias("conv2d_offset_bias");
  conv2d_offset_bias.attr.sched.axis = {z_n_ob.id, z_c_ob.id, z_h_ob.id, z_w_ob.id};
  conv2d_offset_bias.x = load0_ob.y;
  conv2d_offset_bias.filter = load1_ob.y;
  conv2d_offset_bias.bias = load2_ob.y;
  conv2d_offset_bias.offset_w = load3_ob.y;
  conv2d_offset_bias.y.dtype = ge::DT_FLOAT;
  *conv2d_offset_bias.y.axis = {z_n_ob.id, z_c_ob.id, z_h_ob.id, z_w_ob.id};
  *conv2d_offset_bias.y.repeats = {n_ob, c_ob, h_ob, w_ob};
  *conv2d_offset_bias.y.strides = {c_ob * h_ob * w_ob, h_ob * w_ob, w_ob, af::ops::One};
  conv2d_offset_bias.attr.api.compute_type = af::ComputeType::kComputeCube;
  conv2d_offset_bias.ir_attr.SetStrides({1, 1});
  conv2d_offset_bias.ir_attr.SetPads({1, 1, 1, 1});
  conv2d_offset_bias.ir_attr.SetDilations({1, 1});
  conv2d_offset_bias.ir_attr.SetGroups(1);
  conv2d_offset_bias.ir_attr.SetData_format("NCHW");
  conv2d_offset_bias.ir_attr.SetOffset_x(0);
  conv2d_offset_bias.ir_attr.SetEnable_hf32(false);

  af::ascir_op::Store store_ob("store");
  store_ob.attr.sched.axis = {z_n_ob.id, z_c_ob.id, z_h_ob.id, z_w_ob.id};
  store_ob.x = conv2d_offset_bias.y;
  *store_ob.y.axis = {z_n_ob.id, z_c_ob.id, z_h_ob.id, z_w_ob.id};
  store_ob.y.dtype = ge::DT_FLOAT;
  *store_ob.y.strides = {c_ob * h_ob * w_ob, h_ob * w_ob, w_ob, af::ops::One};
  *store_ob.y.repeats = {n_ob, c_ob, h_ob, w_ob};

  af::ascir_op::Output output_ob("output");
  output_ob.x = store_ob.y;
  output_ob.y.dtype = ge::DT_FLOAT;
  output_ob.ir_attr.SetIndex(0);
  optimize::AscGraphInfoComplete::CompleteApiInfo(conv2d_offset_bias_graph);
}

static void CreateElemwiseGraphWithReluDynamic(af::AscGraph &graph) {
  auto n = graph.CreateSizeVar("n");
  auto c = graph.CreateSizeVar("c");
  auto h = graph.CreateSizeVar("h");
  auto w = graph.CreateSizeVar("w");

  auto z_n = graph.CreateAxis("z_n", n);
  auto z_c = graph.CreateAxis("z_c", c);
  auto z_h = graph.CreateAxis("z_h", h);
  auto z_w = graph.CreateAxis("z_w", w);

  af::ascir_op::Data data0("data0", graph);
  data0.attr.sched.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  data0.y.dtype = ge::DT_FLOAT;
  *data0.y.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  data0.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data0.y.strides = {c * h * w, h * w, w, af::ops::One};
  *data0.y.repeats = {n, c, h, w};
  data0.ir_attr.SetIndex(0);

  af::ascir_op::Load load0("load0");
  load0.attr.sched.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  load0.x = data0.y;
  *load0.y.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  load0.y.dtype = ge::DT_FLOAT;
  *load0.y.strides = {c * h * w, h * w, w, af::ops::One};
  *load0.y.repeats = {n, c, h, w};

  af::ascir_op::Relu relu("relu");
  graph.AddNode(relu);
  relu.x = load0.y;
  relu.attr.sched.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  relu.y.dtype = ge::DT_FLOAT;
  *relu.y.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  *relu.y.repeats = {n, c, h, w};
  *relu.y.strides = {c * h * w, h * w, w, af::ops::One};
  relu.attr.api.compute_type = af::ComputeType::kComputeElewise;

  af::ascir_op::Store store_op("store");
  store_op.attr.sched.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  store_op.x = relu.y;
  *store_op.y.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  store_op.y.dtype = ge::DT_FLOAT;
  *store_op.y.strides = {c * h * w, h * w, w, af::ops::One};
  *store_op.y.repeats = {n, c, h, w};

  af::ascir_op::Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = ge::DT_FLOAT;
  output_op.ir_attr.SetIndex(0);
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  auto x1Local = graph.FindNode("data0");
  x1Local->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  x1Local->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareUB;
  x1Local->outputs[0].attr.mem.position = af::Position::kPositionVecIn;
}

static void CreateMatmulAbsInput(af::AscGraph &graph, const af::Axis &z0, const af::Axis &z1, af::ascir_op::Abs &abs) {
  const auto &s0 = z0.size;
  const auto &s1 = z1.size;
  af::ascir_op::Data data0("data0", graph);
  data0.attr.sched.axis = {z0.id, z1.id};
  data0.y.dtype = ge::DT_FLOAT;
  *data0.y.axis = {z0.id, z1.id};
  data0.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data0.y.strides = {s1, af::ops::One};
  *data0.y.repeats = {s0, s1};
  data0.ir_attr.SetIndex(0);

  af::ascir_op::Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id};
  load0.y.dtype = ge::DT_FLOAT;
  *load0.y.strides = {s1, af::ops::One};
  *load0.y.repeats = {s0, s1};

  graph.AddNode(abs);
  abs.x = load0.y;
  abs.attr.sched.axis = {z0.id, z1.id};
  abs.y.dtype = ge::DT_FLOAT;
  *abs.y.axis = {z0.id, z1.id};
  *abs.y.repeats = {s0, s1};
  *abs.y.strides = {s1, af::ops::One};
  abs.attr.api.compute_type = af::ComputeType::kComputeElewise;
}

static void CreateMatmulScalarAdd(af::AscGraph &graph, const af::Axis &z0, const af::Axis &z1, af::ascir_op::Abs &abs,
                                  af::ascir_op::Add &add_op) {
  const auto &s0 = z0.size;
  const auto &s1 = z1.size;
  af::ascir_op::Scalar scalar0("scalar0", graph);
  scalar0.attr.sched.axis = {z0.id, z1.id};
  scalar0.ir_attr.SetValue("0");
  scalar0.y.dtype = ge::DT_FLOAT;
  *scalar0.y.axis = {z0.id, z1.id};
  *scalar0.y.repeats = {af::ops::One, af::ops::One};
  *scalar0.y.strides = {af::ops::Zero, af::ops::Zero};

  af::ascir_op::Broadcast broadcast0("broadcast0");
  broadcast0.x = scalar0.y;
  broadcast0.attr.sched.axis = {z0.id, z1.id};
  *broadcast0.y.axis = {z0.id, z1.id};
  broadcast0.y.dtype = ge::DT_FLOAT;
  *broadcast0.y.repeats = {af::ops::One, s1};
  *broadcast0.y.strides = {af::ops::Zero, af::ops::One};

  af::ascir_op::Broadcast broadcast1("broadcast1");
  broadcast1.x = broadcast0.y;
  broadcast1.attr.sched.axis = {z0.id, z1.id};
  *broadcast1.y.axis = {z0.id, z1.id};
  broadcast1.y.dtype = ge::DT_FLOAT;
  *broadcast1.y.repeats = {s0, s1};
  *broadcast1.y.strides = {s1, af::ops::One};

  add_op.attr.sched.axis = {z0.id, z1.id};
  add_op.x1 = abs.y;
  add_op.x2 = broadcast1.y;
  add_op.y.dtype = ge::DT_FLOAT;
  *add_op.y.axis = {z0.id, z1.id};
  *add_op.y.repeats = {s0, s1};
  *add_op.y.strides = {s1, af::ops::One};
}

static void CreateMatmulBroadcastInput(af::AscGraph &graph, const af::Axis &z0, const af::Axis &z1,
                                       af::ascir_op::Broadcast &broadcast3) {
  const auto &s0 = z0.size;
  const auto &s1 = z1.size;
  af::ascir_op::Data data1("data1", graph);
  data1.y.dtype = ge::DT_FLOAT;
  data1.attr.sched.axis = {z0.id, z1.id};
  *data1.y.axis = {z0.id, z1.id};
  data1.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data1.y.repeats = {af::ops::One, af::ops::One};
  *data1.y.strides = {af::ops::Zero, af::ops::Zero};
  data1.ir_attr.SetIndex(1);

  af::ascir_op::Load load1("load1");
  load1.x = data1.y;
  load1.attr.sched.axis = {z0.id, z1.id};
  load1.y.dtype = ge::DT_FLOAT;
  *load1.y.axis = {z0.id, z1.id};
  *load1.y.strides = {af::ops::Zero, af::ops::Zero};
  *load1.y.repeats = {af::ops::One, af::ops::One};

  af::ascir_op::Broadcast broadcast2("broadcast2");
  broadcast2.x = load1.y;
  broadcast2.attr.sched.axis = {z0.id, z1.id};
  *broadcast2.y.axis = {z0.id, z1.id};
  broadcast2.y.dtype = ge::DT_FLOAT;
  *broadcast2.y.repeats = {af::ops::One, s1};
  *broadcast2.y.strides = {af::ops::Zero, af::ops::One};

  broadcast3.x = broadcast2.y;
  broadcast3.attr.sched.axis = {z0.id, z1.id};
  *broadcast3.y.axis = {z0.id, z1.id};
  broadcast3.y.dtype = ge::DT_FLOAT;
  *broadcast3.y.repeats = {s0, s1};
  *broadcast3.y.strides = {s1, af::ops::One};
}

static void CreateMatmulElemwiseGraph(af::AscGraph &graph, bool dynamic) {
  auto s0 = dynamic ? graph.CreateSizeVar("s0") : graph.CreateSizeVar(64);
  auto s1 = dynamic ? graph.CreateSizeVar("s1") : graph.CreateSizeVar(64);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  af::ascir_op::Abs abs("abs");
  CreateMatmulAbsInput(graph, z0, z1, abs);
  af::ascir_op::Add add_op("add");
  CreateMatmulScalarAdd(graph, z0, z1, abs, add_op);
  af::ascir_op::Broadcast broadcast3("broadcast3");
  CreateMatmulBroadcastInput(graph, z0, z1, broadcast3);

  af::ascir_op::Mul mul("mul");
  mul.attr.sched.axis = {z0.id, z1.id};
  mul.x1 = add_op.y;
  mul.x2 = broadcast3.y;
  mul.y.dtype = ge::DT_FLOAT;
  *mul.y.axis = {z0.id, z1.id};
  *mul.y.repeats = {s0, s1};
  *mul.y.strides = {s1, af::ops::One};

  af::ascir_op::Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id};
  store_op.x = mul.y;
  *store_op.y.axis = {z0.id, z1.id};
  store_op.y.dtype = ge::DT_FLOAT;
  *store_op.y.strides = {s1, af::ops::One};
  *store_op.y.repeats = {s0, s1};

  af::ascir_op::Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = ge::DT_FLOAT;
  output_op.ir_attr.SetIndex(0);
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  auto x1Local = graph.FindNode("data0");
  x1Local->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  x1Local->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareUB;
  x1Local->outputs[0].attr.mem.position = af::Position::kPositionVecIn;
}

static void CreateElemwiseGraphWithMulDynamic(af::AscGraph &graph) {
  auto n = graph.CreateSizeVar("n");
  auto c = graph.CreateSizeVar("c");
  auto h = graph.CreateSizeVar("h");
  auto w = graph.CreateSizeVar("w");

  auto z_n = graph.CreateAxis("z_n", n);
  auto z_c = graph.CreateAxis("z_c", c);
  auto z_h = graph.CreateAxis("z_h", h);
  auto z_w = graph.CreateAxis("z_w", w);

  af::ascir_op::Data data0("data0", graph);
  data0.attr.sched.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  data0.y.dtype = ge::DT_FLOAT;
  *data0.y.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  data0.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data0.y.strides = {c * h * w, h * w, w, af::ops::One};
  *data0.y.repeats = {n, c, h, w};
  data0.ir_attr.SetIndex(0);

  af::ascir_op::Load load0("load0");
  load0.attr.sched.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  load0.x = data0.y;
  *load0.y.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  load0.y.dtype = ge::DT_FLOAT;
  *load0.y.strides = {c * h * w, h * w, w, af::ops::One};
  *load0.y.repeats = {n, c, h, w};

  af::ascir_op::Scalar scalar("scalar", graph);
  scalar.ir_attr.SetValue("2.0");
  scalar.y.dtype = ge::DT_FLOAT;
  *scalar.y.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  *scalar.y.repeats = {af::ops::One, af::ops::One, af::ops::One, af::ops::One};
  *scalar.y.strides = {af::ops::Zero, af::ops::Zero, af::ops::Zero, af::ops::Zero};

  af::ascir_op::Broadcast broadcast("broadcast");
  broadcast.x = scalar.y;
  broadcast.attr.sched.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  *broadcast.y.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  broadcast.y.dtype = ge::DT_FLOAT;
  *broadcast.y.repeats = {n, c, h, w};
  *broadcast.y.strides = {c * h * w, h * w, w, af::ops::One};

  af::ascir_op::Mul mul("mul");
  mul.attr.sched.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  mul.x1 = load0.y;
  mul.x2 = broadcast.y;
  mul.y.dtype = ge::DT_FLOAT;
  *mul.y.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  *mul.y.repeats = {n, c, h, w};
  *mul.y.strides = {c * h * w, h * w, w, af::ops::One};
  mul.attr.api.compute_type = af::ComputeType::kComputeElewise;

  af::ascir_op::Store store_op("store");
  store_op.attr.sched.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  store_op.x = mul.y;
  *store_op.y.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  store_op.y.dtype = ge::DT_FLOAT;
  *store_op.y.strides = {c * h * w, h * w, w, af::ops::One};
  *store_op.y.repeats = {n, c, h, w};

  af::ascir_op::Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = ge::DT_FLOAT;
  output_op.ir_attr.SetIndex(0);
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  auto x1Local = graph.FindNode("data0");
  x1Local->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  x1Local->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareUB;
  x1Local->outputs[0].attr.mem.position = af::Position::kPositionVecIn;
}

static void CreateElemwiseGraphWithAbsAndAddStatic(af::AscGraph &graph) {
  auto n = graph.CreateSizeVar(1);
  auto c = graph.CreateSizeVar(64);
  auto h = graph.CreateSizeVar(56);
  auto w = graph.CreateSizeVar(56);

  auto z_n = graph.CreateAxis("z_n", n);
  auto z_c = graph.CreateAxis("z_c", c);
  auto z_h = graph.CreateAxis("z_h", h);
  auto z_w = graph.CreateAxis("z_w", w);

  af::ascir_op::Data data0("data0", graph);
  data0.attr.sched.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  data0.y.dtype = ge::DT_FLOAT;
  *data0.y.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  data0.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data0.y.strides = {c * h * w, h * w, w, af::ops::One};
  *data0.y.repeats = {n, c, h, w};
  data0.ir_attr.SetIndex(0);

  af::ascir_op::Load load0("load0");
  load0.attr.sched.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  load0.x = data0.y;
  *load0.y.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  load0.y.dtype = ge::DT_FLOAT;
  *load0.y.strides = {c * h * w, h * w, w, af::ops::One};
  *load0.y.repeats = {n, c, h, w};

  af::ascir_op::Abs abs("abs");
  graph.AddNode(abs);
  abs.x = load0.y;
  abs.attr.sched.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  abs.y.dtype = ge::DT_FLOAT;
  *abs.y.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  *abs.y.repeats = {n, c, h, w};
  *abs.y.strides = {c * h * w, h * w, w, af::ops::One};
  abs.attr.api.compute_type = af::ComputeType::kComputeElewise;

  af::ascir_op::Scalar scalar0("scalar0", graph);
  scalar0.attr.sched.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  scalar0.ir_attr.SetValue("0.1");
  scalar0.y.dtype = ge::DT_FLOAT;
  *scalar0.y.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  *scalar0.y.repeats = {af::ops::One, af::ops::One, af::ops::One, af::ops::One};
  *scalar0.y.strides = {af::ops::Zero, af::ops::Zero, af::ops::Zero, af::ops::Zero};

  af::ascir_op::Broadcast broadcast0("broadcast0");
  broadcast0.x = scalar0.y;
  broadcast0.attr.sched.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  *broadcast0.y.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  broadcast0.y.dtype = ge::DT_FLOAT;
  *broadcast0.y.repeats = {n, c, h, w};
  *broadcast0.y.strides = {c * h * w, h * w, w, af::ops::One};

  af::ascir_op::Add add_op("add");
  add_op.attr.sched.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  add_op.x1 = abs.y;
  add_op.x2 = broadcast0.y;
  add_op.y.dtype = ge::DT_FLOAT;
  *add_op.y.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  *add_op.y.repeats = {n, c, h, w};
  *add_op.y.strides = {c * h * w, h * w, w, af::ops::One};

  af::ascir_op::Store store_op("store");
  store_op.attr.sched.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  store_op.x = add_op.y;
  *store_op.y.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  store_op.y.dtype = ge::DT_FLOAT;
  *store_op.y.strides = {c * h * w, h * w, w, af::ops::One};
  *store_op.y.repeats = {n, c, h, w};

  af::ascir_op::Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = ge::DT_FLOAT;
  output_op.ir_attr.SetIndex(0);
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  auto x1Local = graph.FindNode("data0");
  x1Local->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  x1Local->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareUB;
  x1Local->outputs[0].attr.mem.position = af::Position::kPositionVecIn;
}

static void CreateConv2DOffsetGraph(af::AscGraph &conv2d_offset_graph) {
  auto n_o = conv2d_offset_graph.CreateSizeVar(1);
  auto c_o = conv2d_offset_graph.CreateSizeVar(64);
  auto h_o = conv2d_offset_graph.CreateSizeVar(56);
  auto w_o = conv2d_offset_graph.CreateSizeVar(56);

  auto z_n_o = conv2d_offset_graph.CreateAxis("z_n", n_o);
  auto z_c_o = conv2d_offset_graph.CreateAxis("z_c", c_o);
  auto z_h_o = conv2d_offset_graph.CreateAxis("z_h", h_o);
  auto z_w_o = conv2d_offset_graph.CreateAxis("z_w", w_o);

  af::ascir_op::Data data0_o("data0", conv2d_offset_graph);
  data0_o.attr.sched.axis = {z_n_o.id, z_c_o.id, z_h_o.id, z_w_o.id};
  data0_o.y.dtype = ge::DT_FLOAT16;
  *data0_o.y.axis = {z_n_o.id, z_c_o.id, z_h_o.id, z_w_o.id};
  data0_o.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data0_o.y.strides = {c_o * h_o * w_o, h_o * w_o, w_o, af::ops::One};
  *data0_o.y.repeats = {n_o, c_o, h_o, w_o};
  data0_o.ir_attr.SetIndex(0);

  af::ascir_op::Load load0_o("load0");
  load0_o.attr.sched.axis = {z_n_o.id, z_c_o.id, z_h_o.id, z_w_o.id};
  load0_o.x = data0_o.y;
  *load0_o.y.axis = {z_n_o.id, z_c_o.id, z_h_o.id, z_w_o.id};
  load0_o.y.dtype = ge::DT_FLOAT16;
  *load0_o.y.strides = {c_o * h_o * w_o, h_o * w_o, w_o, af::ops::One};
  *load0_o.y.repeats = {n_o, c_o, h_o, w_o};

  af::ascir_op::Data data1_o("data1", conv2d_offset_graph);
  data1_o.y.dtype = ge::DT_FLOAT16;
  data1_o.attr.sched.axis = {z_n_o.id, z_c_o.id, z_h_o.id, z_w_o.id};
  *data1_o.y.axis = {z_n_o.id, z_c_o.id, z_h_o.id, z_w_o.id};
  data1_o.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data1_o.y.repeats = {af::ops::One, af::ops::One, af::ops::One, af::ops::One};
  *data1_o.y.strides = {af::ops::Zero, af::ops::Zero, af::ops::Zero, af::ops::Zero};
  data1_o.ir_attr.SetIndex(1);

  af::ascir_op::Load load1_o("load1");
  load1_o.x = data1_o.y;
  load1_o.attr.sched.axis = {z_n_o.id, z_c_o.id, z_h_o.id, z_w_o.id};
  load1_o.y.dtype = ge::DT_FLOAT16;
  *load1_o.y.axis = {z_n_o.id, z_c_o.id, z_h_o.id, z_w_o.id};
  *load1_o.y.strides = {af::ops::Zero, af::ops::Zero, af::ops::Zero, af::ops::Zero};
  *load1_o.y.repeats = {af::ops::One, af::ops::One, af::ops::One, af::ops::One};

  af::ascir_op::Data data2_o("data2", conv2d_offset_graph);
  data2_o.y.dtype = ge::DT_FLOAT16;
  data2_o.attr.sched.axis = {z_c_o.id};
  *data2_o.y.axis = {z_c_o.id};
  data2_o.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data2_o.y.repeats = {c_o};
  *data2_o.y.strides = {af::ops::One};
  data2_o.ir_attr.SetIndex(2);

  af::ascir_op::Load load2_o("load2");
  load2_o.x = data2_o.y;
  load2_o.attr.sched.axis = {z_c_o.id};
  load2_o.y.dtype = ge::DT_FLOAT16;
  *load2_o.y.axis = {z_c_o.id};
  *load2_o.y.strides = {af::ops::One};
  *load2_o.y.repeats = {c_o};

  af::ascir_op::Conv2DOffset conv2d_offset("conv2d_offset");
  conv2d_offset.attr.sched.axis = {z_n_o.id, z_c_o.id, z_h_o.id, z_w_o.id};
  conv2d_offset.x = load0_o.y;
  conv2d_offset.filter = load1_o.y;
  conv2d_offset.offset_w = load2_o.y;
  conv2d_offset.y.dtype = ge::DT_FLOAT;
  *conv2d_offset.y.axis = {z_n_o.id, z_c_o.id, z_h_o.id, z_w_o.id};
  *conv2d_offset.y.repeats = {n_o, c_o, h_o, w_o};
  *conv2d_offset.y.strides = {c_o * h_o * w_o, h_o * w_o, w_o, af::ops::One};
  conv2d_offset.attr.api.compute_type = af::ComputeType::kComputeCube;
  conv2d_offset.ir_attr.SetStrides({1, 1});
  conv2d_offset.ir_attr.SetPads({1, 1, 1, 1});
  conv2d_offset.ir_attr.SetDilations({1, 1});
  conv2d_offset.ir_attr.SetGroups(1);
  conv2d_offset.ir_attr.SetData_format("NCHW");
  conv2d_offset.ir_attr.SetOffset_x(0);
  conv2d_offset.ir_attr.SetEnable_hf32(false);

  af::ascir_op::Store store_o("store");
  store_o.attr.sched.axis = {z_n_o.id, z_c_o.id, z_h_o.id, z_w_o.id};
  store_o.x = conv2d_offset.y;
  *store_o.y.axis = {z_n_o.id, z_c_o.id, z_h_o.id, z_w_o.id};
  store_o.y.dtype = ge::DT_FLOAT;
  *store_o.y.strides = {c_o * h_o * w_o, h_o * w_o, w_o, af::ops::One};
  *store_o.y.repeats = {n_o, c_o, h_o, w_o};

  af::ascir_op::Output output_o("output");
  output_o.x = store_o.y;
  output_o.y.dtype = ge::DT_FLOAT;
  output_o.ir_attr.SetIndex(0);
  optimize::AscGraphInfoComplete::CompleteApiInfo(conv2d_offset_graph);
}

static void CreateConv2DGraphWithGroups(af::AscGraph &conv2d_graph) {
  auto n_g = conv2d_graph.CreateSizeVar(1);
  auto c_g = conv2d_graph.CreateSizeVar(64);
  auto h_g = conv2d_graph.CreateSizeVar(56);
  auto w_g = conv2d_graph.CreateSizeVar(56);

  auto z_n_g = conv2d_graph.CreateAxis("z_n", n_g);
  auto z_c_g = conv2d_graph.CreateAxis("z_c", c_g);
  auto z_h_g = conv2d_graph.CreateAxis("z_h", h_g);
  auto z_w_g = conv2d_graph.CreateAxis("z_w", w_g);

  af::ascir_op::Data data0_g("data0", conv2d_graph);
  data0_g.attr.sched.axis = {z_n_g.id, z_c_g.id, z_h_g.id, z_w_g.id};
  data0_g.y.dtype = ge::DT_FLOAT16;
  *data0_g.y.axis = {z_n_g.id, z_c_g.id, z_h_g.id, z_w_g.id};
  data0_g.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data0_g.y.strides = {c_g * h_g * w_g, h_g * w_g, w_g, af::ops::One};
  *data0_g.y.repeats = {n_g, c_g, h_g, w_g};
  data0_g.ir_attr.SetIndex(0);

  af::ascir_op::Load load0_g("load0");
  load0_g.attr.sched.axis = {z_n_g.id, z_c_g.id, z_h_g.id, z_w_g.id};
  load0_g.x = data0_g.y;
  *load0_g.y.axis = {z_n_g.id, z_c_g.id, z_h_g.id, z_w_g.id};
  load0_g.y.dtype = ge::DT_FLOAT16;
  *load0_g.y.strides = {c_g * h_g * w_g, h_g * w_g, w_g, af::ops::One};
  *load0_g.y.repeats = {n_g, c_g, h_g, w_g};

  af::ascir_op::Data data1_g("data1", conv2d_graph);
  data1_g.y.dtype = ge::DT_FLOAT16;
  data1_g.attr.sched.axis = {z_n_g.id, z_c_g.id, z_h_g.id, z_w_g.id};
  *data1_g.y.axis = {z_n_g.id, z_c_g.id, z_h_g.id, z_w_g.id};
  data1_g.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data1_g.y.repeats = {af::ops::One, af::ops::One, af::ops::One, af::ops::One};
  *data1_g.y.strides = {af::ops::Zero, af::ops::Zero, af::ops::Zero, af::ops::Zero};
  data1_g.ir_attr.SetIndex(1);

  af::ascir_op::Load load1_g("load1");
  load1_g.x = data1_g.y;
  load1_g.attr.sched.axis = {z_n_g.id, z_c_g.id, z_h_g.id, z_w_g.id};
  load1_g.y.dtype = ge::DT_FLOAT16;
  *load1_g.y.axis = {z_n_g.id, z_c_g.id, z_h_g.id, z_w_g.id};
  *load1_g.y.strides = {af::ops::Zero, af::ops::Zero, af::ops::Zero, af::ops::Zero};
  *load1_g.y.repeats = {af::ops::One, af::ops::One, af::ops::One, af::ops::One};

  af::ascir_op::Conv2D conv2d_g("conv2d");
  conv2d_g.attr.sched.axis = {z_n_g.id, z_c_g.id, z_h_g.id, z_w_g.id};
  conv2d_g.x = load0_g.y;
  conv2d_g.filter = load1_g.y;
  conv2d_g.y.dtype = ge::DT_FLOAT;
  *conv2d_g.y.axis = {z_n_g.id, z_c_g.id, z_h_g.id, z_w_g.id};
  *conv2d_g.y.repeats = {n_g, c_g, h_g, w_g};
  *conv2d_g.y.strides = {c_g * h_g * w_g, h_g * w_g, w_g, af::ops::One};
  conv2d_g.attr.api.compute_type = af::ComputeType::kComputeCube;
  conv2d_g.ir_attr.SetStrides({2, 2});
  conv2d_g.ir_attr.SetPads({1, 1, 1, 1});
  conv2d_g.ir_attr.SetDilations({1, 1});
  conv2d_g.ir_attr.SetGroups(4);
  conv2d_g.ir_attr.SetData_format("NCHW");
  conv2d_g.ir_attr.SetOffset_x(0);
  conv2d_g.ir_attr.SetEnable_hf32(false);

  af::ascir_op::Store store_g("store");
  store_g.attr.sched.axis = {z_n_g.id, z_c_g.id, z_h_g.id, z_w_g.id};
  store_g.x = conv2d_g.y;
  *store_g.y.axis = {z_n_g.id, z_c_g.id, z_h_g.id, z_w_g.id};
  store_g.y.dtype = ge::DT_FLOAT;
  *store_g.y.strides = {c_g * h_g * w_g, h_g * w_g, w_g, af::ops::One};
  *store_g.y.repeats = {n_g, c_g, h_g, w_g};

  af::ascir_op::Output output_g("output");
  output_g.x = store_g.y;
  output_g.y.dtype = ge::DT_FLOAT;
  output_g.ir_attr.SetIndex(0);
  optimize::AscGraphInfoComplete::CompleteApiInfo(conv2d_graph);
}

static void CreateConv2DGraphWithDilation(af::AscGraph &conv2d_graph) {
  auto n_d = conv2d_graph.CreateSizeVar(1);
  auto c_d = conv2d_graph.CreateSizeVar(64);
  auto h_d = conv2d_graph.CreateSizeVar(56);
  auto w_d = conv2d_graph.CreateSizeVar(56);

  auto z_n_d = conv2d_graph.CreateAxis("z_n", n_d);
  auto z_c_d = conv2d_graph.CreateAxis("z_c", c_d);
  auto z_h_d = conv2d_graph.CreateAxis("z_h", h_d);
  auto z_w_d = conv2d_graph.CreateAxis("z_w", w_d);

  af::ascir_op::Data data0_d("data0", conv2d_graph);
  data0_d.attr.sched.axis = {z_n_d.id, z_c_d.id, z_h_d.id, z_w_d.id};
  data0_d.y.dtype = ge::DT_FLOAT16;
  *data0_d.y.axis = {z_n_d.id, z_c_d.id, z_h_d.id, z_w_d.id};
  data0_d.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data0_d.y.strides = {c_d * h_d * w_d, h_d * w_d, w_d, af::ops::One};
  *data0_d.y.repeats = {n_d, c_d, h_d, w_d};
  data0_d.ir_attr.SetIndex(0);

  af::ascir_op::Load load0_d("load0");
  load0_d.attr.sched.axis = {z_n_d.id, z_c_d.id, z_h_d.id, z_w_d.id};
  load0_d.x = data0_d.y;
  *load0_d.y.axis = {z_n_d.id, z_c_d.id, z_h_d.id, z_w_d.id};
  load0_d.y.dtype = ge::DT_FLOAT16;
  *load0_d.y.strides = {c_d * h_d * w_d, h_d * w_d, w_d, af::ops::One};
  *load0_d.y.repeats = {n_d, c_d, h_d, w_d};

  af::ascir_op::Data data1_d("data1", conv2d_graph);
  data1_d.y.dtype = ge::DT_FLOAT16;
  data1_d.attr.sched.axis = {z_n_d.id, z_c_d.id, z_h_d.id, z_w_d.id};
  *data1_d.y.axis = {z_n_d.id, z_c_d.id, z_h_d.id, z_w_d.id};
  data1_d.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data1_d.y.repeats = {af::ops::One, af::ops::One, af::ops::One, af::ops::One};
  *data1_d.y.strides = {af::ops::Zero, af::ops::Zero, af::ops::Zero, af::ops::Zero};
  data1_d.ir_attr.SetIndex(1);

  af::ascir_op::Load load1_d("load1");
  load1_d.x = data1_d.y;
  load1_d.attr.sched.axis = {z_n_d.id, z_c_d.id, z_h_d.id, z_w_d.id};
  load1_d.y.dtype = ge::DT_FLOAT16;
  *load1_d.y.axis = {z_n_d.id, z_c_d.id, z_h_d.id, z_w_d.id};
  *load1_d.y.strides = {af::ops::Zero, af::ops::Zero, af::ops::Zero, af::ops::Zero};
  *load1_d.y.repeats = {af::ops::One, af::ops::One, af::ops::One, af::ops::One};

  af::ascir_op::Conv2D conv2d_d("conv2d");
  conv2d_d.attr.sched.axis = {z_n_d.id, z_c_d.id, z_h_d.id, z_w_d.id};
  conv2d_d.x = load0_d.y;
  conv2d_d.filter = load1_d.y;
  conv2d_d.y.dtype = ge::DT_FLOAT;
  *conv2d_d.y.axis = {z_n_d.id, z_c_d.id, z_h_d.id, z_w_d.id};
  *conv2d_d.y.repeats = {n_d, c_d, h_d, w_d};
  *conv2d_d.y.strides = {c_d * h_d * w_d, h_d * w_d, w_d, af::ops::One};
  conv2d_d.attr.api.compute_type = af::ComputeType::kComputeCube;
  conv2d_d.ir_attr.SetStrides({1, 1});
  conv2d_d.ir_attr.SetPads({2, 2, 2, 2});
  conv2d_d.ir_attr.SetDilations({2, 2});
  conv2d_d.ir_attr.SetGroups(1);
  conv2d_d.ir_attr.SetData_format("NCHW");
  conv2d_d.ir_attr.SetOffset_x(0);
  conv2d_d.ir_attr.SetEnable_hf32(false);

  af::ascir_op::Store store_d("store");
  store_d.attr.sched.axis = {z_n_d.id, z_c_d.id, z_h_d.id, z_w_d.id};
  store_d.x = conv2d_d.y;
  *store_d.y.axis = {z_n_d.id, z_c_d.id, z_h_d.id, z_w_d.id};
  store_d.y.dtype = ge::DT_FLOAT;
  *store_d.y.strides = {c_d * h_d * w_d, h_d * w_d, w_d, af::ops::One};
  *store_d.y.repeats = {n_d, c_d, h_d, w_d};

  af::ascir_op::Output output_d("output");
  output_d.x = store_d.y;
  output_d.y.dtype = ge::DT_FLOAT;
  output_d.ir_attr.SetIndex(0);
  optimize::AscGraphInfoComplete::CompleteApiInfo(conv2d_graph);
}

static void CreateBatchMatmulElemwiseDynamicGraph(af::AscGraph &graph) {
  auto batch = graph.CreateSizeVar("batch");
  auto m = graph.CreateSizeVar("m");
  auto n = graph.CreateSizeVar("n");

  auto z_batch = graph.CreateAxis("z_batch", batch);
  auto z_m = graph.CreateAxis("z_m", m);
  auto z_n = graph.CreateAxis("z_n", n);

  af::ascir_op::Data data0("data0", graph);
  data0.attr.sched.axis = {z_batch.id, z_m.id, z_n.id};
  data0.y.dtype = ge::DT_FLOAT;
  *data0.y.axis = {z_batch.id, z_m.id, z_n.id};
  data0.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data0.y.strides = {m * n, n, af::ops::One};
  *data0.y.repeats = {batch, m, n};
  data0.ir_attr.SetIndex(0);

  af::ascir_op::Load load0("load0");
  load0.attr.sched.axis = {z_batch.id, z_m.id, z_n.id};
  load0.x = data0.y;
  *load0.y.axis = {z_batch.id, z_m.id, z_n.id};
  load0.y.dtype = ge::DT_FLOAT;
  *load0.y.strides = {m * n, n, af::ops::One};
  *load0.y.repeats = {batch, m, n};

  af::ascir_op::Relu relu("relu");
  graph.AddNode(relu);
  relu.x = load0.y;
  relu.attr.sched.axis = {z_batch.id, z_m.id, z_n.id};
  relu.y.dtype = ge::DT_FLOAT;
  *relu.y.axis = {z_batch.id, z_m.id, z_n.id};
  *relu.y.repeats = {batch, m, n};
  *relu.y.strides = {m * n, n, af::ops::One};
  relu.attr.api.compute_type = af::ComputeType::kComputeElewise;

  af::ascir_op::Store store_op("store");
  store_op.attr.sched.axis = {z_batch.id, z_m.id, z_n.id};
  store_op.x = relu.y;
  *store_op.y.axis = {z_batch.id, z_m.id, z_n.id};
  store_op.y.dtype = ge::DT_FLOAT;
  *store_op.y.strides = {m * n, n, af::ops::One};
  *store_op.y.repeats = {batch, m, n};

  af::ascir_op::Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = ge::DT_FLOAT;
  output_op.ir_attr.SetIndex(0);
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  auto x1Local = graph.FindNode("data0");
  x1Local->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  x1Local->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareUB;
  x1Local->outputs[0].attr.mem.position = af::Position::kPositionVecIn;
}

// 创建 BatchMatMul 融合图的一路输入（Data+Load），并在 load 存活期间绑定到 matmul 的指定输入
// 注意：不可将 load.y 以返回值形式带出本函数，AscOpOutput 绑定的存储随局部 Load 析构而失效
static void CreateBatchMatmulOperand(af::AscGraph &graph, af::ascir_op::BatchMatMul &matmul, bool bind_x1,
                                     const char *data_name, const char *load_name, int64_t index,
                                     const std::vector<int64_t> &axes, const std::vector<af::Expression> &strides,
                                     const std::vector<af::Expression> &repeats) {
  af::ascir_op::Data data(data_name, graph);
  data.attr.sched.axis = axes;
  data.y.dtype = ge::DT_FLOAT16;
  *data.y.axis = axes;
  data.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data.y.strides = strides;
  *data.y.repeats = repeats;
  data.ir_attr.SetIndex(index);

  af::ascir_op::Load load(load_name);
  load.attr.sched.axis = axes;
  load.x = data.y;
  *load.y.axis = axes;
  load.y.dtype = ge::DT_FLOAT16;
  *load.y.strides = strides;
  *load.y.repeats = repeats;
  if (bind_x1) {
    matmul.x1 = load.y;
  } else {
    matmul.x2 = load.y;
  }
}

// 组装 BatchMatMul 节点及其两路输入，输出布局由后续 elementwise 节点复用
static void CreateBatchMatmulFusedPrefix(af::AscGraph &graph, af::ascir_op::BatchMatMul &matmul) {
  auto batch = graph.CreateSizeVar(2);
  auto m = graph.CreateSizeVar(32);
  auto n = graph.CreateSizeVar(32);
  auto k = graph.CreateSizeVar(32);
  auto z_batch = graph.CreateAxis("z_batch", batch);
  auto z_m = graph.CreateAxis("z_m", m);
  auto z_n = graph.CreateAxis("z_n", n);
  auto z_k = graph.CreateAxis("z_k", k);

  CreateBatchMatmulOperand(graph, matmul, true, "data0", "load0", 0, {z_batch.id, z_m.id, z_k.id},
                           {m * k, k, af::ops::One}, {batch, m, k});
  CreateBatchMatmulOperand(graph, matmul, false, "data1", "load1", 1, {z_batch.id, z_k.id, z_n.id},
                           {k * n, n, af::ops::One}, {batch, k, n});
  matmul.attr.sched.axis = {z_batch.id, z_m.id, z_n.id};
  matmul.y.dtype = ge::DT_FLOAT;
  *matmul.y.axis = {z_batch.id, z_m.id, z_n.id};
  *matmul.y.repeats = {batch, m, n};
  *matmul.y.strides = {m * n, n, af::ops::One};
  matmul.attr.api.compute_type = af::ComputeType::kComputeCube;
  matmul.ir_attr.SetAdj_x1(0);
  matmul.ir_attr.SetAdj_x2(0);
  matmul.ir_attr.SetHas_relu(0);
  matmul.ir_attr.SetEnable_hf32(0);
  matmul.ir_attr.SetOffset_x(0);
}

// BatchMatMul + elementwise 完整融合图：供 Optimizer 自动做 CV 调度（切图并插入 Workspace）
static void CreateBatchMatmulElemwiseFusedGraph(af::AscGraph &graph) {
  af::ascir_op::BatchMatMul batch_matmul("batch_matmul");
  CreateBatchMatmulFusedPrefix(graph, batch_matmul);

  af::ascir_op::Relu relu("relu");
  relu.attr.sched.axis = batch_matmul.attr.sched.axis;
  relu.x = batch_matmul.y;
  *relu.y.axis = *batch_matmul.y.axis;
  relu.y.dtype = ge::DT_FLOAT;
  *relu.y.repeats = *batch_matmul.y.repeats;
  *relu.y.strides = *batch_matmul.y.strides;
  relu.attr.api.compute_type = af::ComputeType::kComputeElewise;

  af::ascir_op::Store store_op("store");
  store_op.attr.sched.axis = batch_matmul.attr.sched.axis;
  store_op.x = relu.y;
  *store_op.y.axis = *batch_matmul.y.axis;
  store_op.y.dtype = ge::DT_FLOAT;
  *store_op.y.strides = *batch_matmul.y.strides;
  *store_op.y.repeats = *batch_matmul.y.repeats;

  af::ascir_op::Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = ge::DT_FLOAT;
  output_op.ir_attr.SetIndex(0);
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);
}

static void CreateFixpipBmmViewGraph(af::AscGraph &graph) {
  af::ascir_op::BatchMatMul matmul("batch_matmul");
  CreateBatchMatmulFusedPrefix(graph, matmul);
  af::ascir_op::Store store("store");
  store.x = matmul.y;
  store.attr.sched.axis = matmul.attr.sched.axis;
  *store.y.axis = *matmul.y.axis;
  *store.y.repeats = *matmul.y.repeats;
  *store.y.strides = *matmul.y.strides;
  store.y.dtype = ge::DT_FLOAT;
  af::ascir_op::Output output("output");
  output.x = store.y;
  output.y.dtype = ge::DT_FLOAT;
  output.ir_attr.SetIndex(0);
  for (const auto &name : {"data1", "load1"}) {
    graph.FindNode(name)->outputs[0].attr.strides = {af::Symbol(32), af::Symbol(64), af::Symbol(1)};
  }
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);
}

static void VerifyDynamicShapeTiling(const std::map<std::string, std::string> &res) {
  auto pos = res.at("tiling_def_and_tiling_const").find("extern \"C\" int64_t FindBestTilingKey");
  ASSERT_NE(pos, std::string::npos);
  auto dynamic_shape_pos =
      res.at("tiling_def_and_tiling_const").find("extern \"C\" bool AutofuseIsStaticShape() {\n  return false;");
  ASSERT_NE(dynamic_shape_pos, std::string::npos);
  auto tiling_func_pos = res.at("tiling_def_and_tiling_const")
                             .find("extern \"C\" ge::graphStatus TilingFunc(gert::TilingSymbolEvalContext *context)");
  ASSERT_NE(tiling_func_pos, std::string::npos);
  auto tiling_call_pos = res.at("tiling_def_and_tiling_const").find("AutofuseTilingWithConfig");
  ASSERT_NE(tiling_call_pos, std::string::npos);
  auto cache_key_pos =
      res.at("tiling_def_and_tiling_const").find("extern \"C\" ge::graphStatus GetSymbolTilingCacheKey");
  ASSERT_NE(cache_key_pos, std::string::npos);
  auto tiling_data_pos = res.at("tiling_def_and_tiling_const").find("AutofuseTilingData");
  ASSERT_NE(tiling_data_pos, std::string::npos);
}

static size_t CountOccurrences(const std::string &text, const std::string &pattern) {
  size_t count = 0U;
  for (size_t pos = text.find(pattern); pos != std::string::npos; pos = text.find(pattern, pos + pattern.size())) {
    ++count;
  }
  return count;
}

static void VerifyConv2dElemwiseTiling(const std::map<std::string, std::string> &res) {
  auto pos = res.at("tiling_def_and_tiling_const").find("extern \"C\" int64_t FindBestTilingKey");
  ASSERT_NE(pos, std::string::npos);
  auto static_shape_pos =
      res.at("tiling_def_and_tiling_const").find("extern \"C\" bool AutofuseIsStaticShape() {\n  return true;");
  ASSERT_NE(static_shape_pos, std::string::npos);
  auto tiling_func_pos = res.at("tiling_def_and_tiling_const").find("extern \"C\" ge::graphStatus TilingFunc");
  ASSERT_NE(tiling_func_pos, std::string::npos);
  auto tiling_parse_pos = res.at("tiling_def_and_tiling_const").find("extern \"C\" ge::graphStatus TilingParse");
  ASSERT_NE(tiling_parse_pos, std::string::npos);
  auto get_size_pos = res.at("tiling_def_and_tiling_const").find("extern \"C\" size_t GetTilingDataSize()");
  ASSERT_NE(get_size_pos, std::string::npos);
  const auto &source = res.at("tiling_def_and_tiling_const");
  EXPECT_EQ(
      CountOccurrences(source, "EnsureWorkspacePrefix(workspace_size, parse->workspace_prefix, CUBE_WORKSPACE_SIZE)"),
      2U);
  EXPECT_EQ(CountOccurrences(source, "CheckedWorkspaceAdd(workspace_size, CUBE_WORKSPACE_SIZE, workspace_size)"), 1U);
  auto tiling_data_pos = source.find("AutofuseTilingData");
  ASSERT_NE(tiling_data_pos, std::string::npos);
  auto block_dim_pos = source.find("set_block_dim");
  ASSERT_NE(block_dim_pos, std::string::npos);
}

static void VerifyConv2DBiasElemwiseTiling(const std::map<std::string, std::string> &res) {
  auto pos = res.at("tiling_def_and_tiling_const").find("extern \"C\" int64_t FindBestTilingKey");
  ASSERT_NE(pos, std::string::npos);
  auto static_shape_pos =
      res.at("tiling_def_and_tiling_const").find("extern \"C\" bool AutofuseIsStaticShape() {\n  return true;");
  ASSERT_NE(static_shape_pos, std::string::npos);
  auto tiling_func_pos = res.at("tiling_def_and_tiling_const").find("extern \"C\" ge::graphStatus TilingFunc");
  ASSERT_NE(tiling_func_pos, std::string::npos);
  auto get_size_pos = res.at("tiling_def_and_tiling_const").find("extern \"C\" size_t GetTilingDataSize()");
  ASSERT_NE(get_size_pos, std::string::npos);
  auto tiling_data_pos = res.at("tiling_def_and_tiling_const").find("AutofuseTilingData");
  ASSERT_NE(tiling_data_pos, std::string::npos);
  auto workspace_pos = res.at("tiling_def_and_tiling_const")
                           .find("EnsureWorkspacePrefix(workspace_size, parse->workspace_prefix, CUBE_WORKSPACE_SIZE)");
  ASSERT_NE(workspace_pos, std::string::npos);
}

static void VerifyConv2DOffsetTiling(const std::map<std::string, std::string> &res) {
  auto pos = res.at("tiling_def_and_tiling_const").find("extern \"C\" int64_t FindBestTilingKey");
  ASSERT_NE(pos, std::string::npos);
  auto static_shape_pos =
      res.at("tiling_def_and_tiling_const").find("extern \"C\" bool AutofuseIsStaticShape() {\n  return true;");
  ASSERT_NE(static_shape_pos, std::string::npos);
  auto tiling_func_pos = res.at("tiling_def_and_tiling_const").find("extern \"C\" ge::graphStatus TilingFunc");
  ASSERT_NE(tiling_func_pos, std::string::npos);
  auto get_size_pos = res.at("tiling_def_and_tiling_const").find("extern \"C\" size_t GetTilingDataSize()");
  ASSERT_NE(get_size_pos, std::string::npos);
  auto tiling_data_pos = res.at("tiling_def_and_tiling_const").find("AutofuseTilingData");
  ASSERT_NE(tiling_data_pos, std::string::npos);
}

}  // namespace

void CreateMatmulGraph(af::AscGraph &graph, bool is_dynamic);

class TestCodegenTiling : public testing::Test, public codegen::TilingLib {
 public:
  void SetUp() override {
    dlog_setlevel(ASCGEN_MODULE_NAME, DLOG_DEBUG, 0);
    ge::PlatformContext::GetInstance().Reset();
    ASSERT_EQ(
        att::soc_perf_test::SetSocPerfTestPlatform(att::soc_perf_test::kV35NpuArch, att::soc_perf_test::kSocEmpty),
        af::SUCCESS);
    ge::RuntimeStub::SetInstance(std::make_shared<ge::RuntimeStubV2Common>());
  }
  void TearDown() override {
    ge::PlatformContext::GetInstance().Reset();
    ge::RuntimeStub::Reset();
  }

  std::string GenerateMatmulTilingForSoc(const std::shared_ptr<ge::RuntimeStub> &stub, const std::string &platform) {
    ge::PlatformContext::GetInstance().SetPlatform(platform);
    ge::RuntimeStub::SetInstance(stub);

    af::AscGraph graph("matmul_elemwise_pro");
    CreateMatmulElemwiseGraph(graph, true);

    af::AscGraph mm_graph("mutmul");
    CreateMatmulGraph(mm_graph, true);
    optimize::Optimizer optimizer(optimize::OptimizerOptions{});
    ascir::FusedScheduledResult fused_schedule_result;
    EXPECT_EQ(optimizer.Optimize(graph, fused_schedule_result), 0);

    ascir::ScheduleGroup schedule_group;
    schedule_group.impl_graphs.push_back(mm_graph);
    fused_schedule_result.node_idx_to_scheduled_results[0][0].schedule_groups.push_back(schedule_group);
    fused_schedule_result.node_idx_to_scheduled_results[0][0].cube_type = ascir::CubeTemplateType::kUBFuse;

    std::map<std::string, std::string> shape_info{{"s0", "64"}, {"s1", "64"}};
    return Generate(fused_schedule_result, shape_info, "", "0").at("tiling_def_and_tiling_const");
  }
  void SetupLoadAttrs(af::AscNode &load, uint64_t z0_id, const af::Expression &z0_size) {
    auto &attr = load.outputs[0].attr;
    attr.axis = {static_cast<int64_t>(z0_id)};
    attr.vectorized_axis = {static_cast<int64_t>(z0_id)};
    attr.vectorized_strides = {af::ops::One};
    attr.repeats = {z0_size};
    attr.strides = {af::ops::One};
    attr.mem.position = af::Position::kPositionVecIn;
    attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
    attr.mem.tensor_id = 1;
    attr.que.id = 0;
    attr.mem.reuse_id = 0;
    attr.que.depth = 2;
    attr.que.buf_num = 2;
    attr.opt.merge_scope = af::kIdNone;
  }

  void SetupStoreAttrs(af::AscNode &store, uint64_t z0_id, const af::Expression &z0_size) {
    auto &attr = store.outputs[0].attr;
    attr.mem.alloc_type = af::AllocType::kAllocTypeGlobal;
    attr.mem.tensor_id = 2;
    attr.axis = {static_cast<int64_t>(z0_id)};
    attr.vectorized_axis = {static_cast<int64_t>(z0_id)};
    attr.vectorized_strides = {af::ops::One};
    attr.repeats = {z0_size};
    attr.strides = {af::ops::One};
  }

  ascir::FusedScheduledResult GenBasicFusedScheduleResult(const std::vector<af::Expression> &origin_vars = {},
                                                          const af::Expression &axis_size = af::ops::Zero) {
    af::AscGraph graph("test_graph");
    auto s0 = graph.CreateSizeVar("s0");
    auto z0 = graph.CreateAxis("z0", axis_size);

    af::ascir_op::Data x_op("x", graph);
    x_op.ir_attr.SetIndex(0);
    af::ascir_op::Load load_op("load");
    af::ascir_op::Store store_op("store");
    af::ascir_op::Output y_op("y");
    y_op.ir_attr.SetIndex(0);
    graph.AddNode(load_op);
    graph.AddNode(store_op);
    graph.AddNode(y_op);

    load_op.x = x_op.y;
    load_op.y.dtype = ge::DT_FLOAT16;
    store_op.x = load_op.y;
    y_op.x = store_op.y;

    auto x = graph.FindNode("x");
    auto load = graph.FindNode("load");
    auto store = graph.FindNode("store");
    auto y = graph.FindNode("y");

    x->outputs[0].attr.dtype = ge::DT_FLOAT16;
    load->outputs[0].attr.dtype = ge::DT_FLOAT16;
    store->outputs[0].attr.dtype = ge::DT_FLOAT16;
    y->outputs[0].attr.dtype = ge::DT_FLOAT16;
    x->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeGlobal;
    x->outputs[0].attr.mem.tensor_id = 0;
    x->attr.api.unit = af::ComputeUnit::kUnitNone;
    y->attr.api.unit = af::ComputeUnit::kUnitNone;

    SetupLoadAttrs(*load, z0.id, z0.size);
    SetupStoreAttrs(*store, z0.id, z0.size);

    ::ascir::ScheduledResult schedule_result;
    schedule_result.schedule_groups.resize(1);
    for (auto &schedule_group : schedule_result.schedule_groups) {
      schedule_group.impl_graphs.emplace_back(graph);
    }
    std::vector<ascir::ScheduledResult> schedule_results;
    schedule_results.push_back(schedule_result);
    schedule_results.push_back(schedule_result);

    ascir::FusedScheduledResult fused_schedule_result;
    fused_schedule_result.fused_graph_name = af::AscendString(graph.GetName().c_str());
    fused_schedule_result.input_nodes.push_back(x);
    fused_schedule_result.output_nodes.push_back(y);
    fused_schedule_result.node_idx_to_scheduled_results.push_back(schedule_results);
    fused_schedule_result.origin_vars = origin_vars;
    return fused_schedule_result;
  }

  // Single-plan variant of GenBasicFusedScheduleResult: the shared fixture
  // deliberately duplicates the same schedule_result into two plans, which is
  // fine for legacy codegen but produces two identically-named leaf tiling
  // fields (e.g. "s0") once each plan gets its own MLIR tiling-schema scope.
  // MLIR's ValidateSchema (mlir/bridge/AttSchemaAdapter/AttSchemaAdapter.cpp)
  // dedups field names globally rather than per-scope, so it rejects that as
  // a duplicate — even though BuildTilingFieldSchema's own (path, name)
  // dedup considers it valid. Keep exactly one plan here so MLIR-path tests
  // exercise dynamic candidate selection without tripping that mismatch.
  // AFIRPipelineSync (invoked from ConvertAFIRToAscendCPass) only supports
  // MTE2->Vector, Vector->MTE3 and Vector->Vector pipeline transitions; a
  // direct Load->Store (MTE2->MTE3) edge is intentionally rejected. Insert a
  // self-add compute node between load and store so the fixture exercises a
  // supported MTE2->Vector->MTE3 chain, mirroring the golden
  // afir-plan-candidate-pipeline.mlir reference's load -> add -> store shape.
  void SetupAddAttrs(af::AscNode &add, uint64_t z0_id, const af::Expression &z0_size) {
    auto &attr = add.outputs[0].attr;
    attr.dtype = ge::DT_FLOAT16;
    attr.axis = {static_cast<int64_t>(z0_id)};
    attr.vectorized_axis = {static_cast<int64_t>(z0_id)};
    attr.vectorized_strides = {af::ops::One};
    attr.repeats = {z0_size};
    attr.strides = {af::ops::One};
    attr.mem.position = af::Position::kPositionVecIn;
    attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
    attr.mem.tensor_id = 4;
    attr.mem.reuse_id = 0;
    attr.que.id = 1;
    attr.que.depth = 2;
    attr.que.buf_num = 2;
    add.attr.sched.axis = {static_cast<int64_t>(z0_id)};
    add.attr.sched.loop_axis = z0_id;
  }

  ascir::FusedScheduledResult GenSingleDynamicPlanFusedScheduleResult(
      const std::vector<af::Expression> &origin_vars = {}, const af::Expression &axis_size = af::ops::Zero) {
    af::AscGraph graph("test_graph");
    graph.SetTilingKey(10);
    auto s0 = graph.CreateSizeVar("s0");
    auto z0 = graph.CreateAxis("z0", axis_size);

    af::ascir_op::Data x_op("x", graph);
    x_op.ir_attr.SetIndex(0);
    af::ascir_op::Load load_op("load");
    af::ascir_op::Add add_op("add");
    af::ascir_op::Store store_op("store");
    af::ascir_op::Output y_op("y");
    y_op.ir_attr.SetIndex(0);
    graph.AddNode(load_op);
    graph.AddNode(add_op);
    graph.AddNode(store_op);
    graph.AddNode(y_op);

    load_op.x = x_op.y;
    load_op.y.dtype = ge::DT_FLOAT16;
    add_op.x1 = load_op.y;
    add_op.x2 = load_op.y;
    add_op.y.dtype = ge::DT_FLOAT16;
    store_op.x = add_op.y;
    y_op.x = store_op.y;

    auto x = graph.FindNode("x");
    auto load = graph.FindNode("load");
    auto add = graph.FindNode("add");
    auto store = graph.FindNode("store");
    auto y = graph.FindNode("y");

    x->outputs[0].attr.dtype = ge::DT_FLOAT16;
    load->outputs[0].attr.dtype = ge::DT_FLOAT16;
    add->outputs[0].attr.dtype = ge::DT_FLOAT16;
    store->outputs[0].attr.dtype = ge::DT_FLOAT16;
    y->outputs[0].attr.dtype = ge::DT_FLOAT16;
    x->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeGlobal;
    x->outputs[0].attr.mem.tensor_id = 0;
    x->attr.api.unit = af::ComputeUnit::kUnitNone;
    y->attr.api.unit = af::ComputeUnit::kUnitNone;
    // afir.load's operand indexing map is derived from the graph input node's
    // own AscTensorAttr (mirrors the y/"Output" case below for afir.store),
    // not from load's own output attr. Leaving these unset degrades the
    // operand view rank to 0, which fails DataMovement's buildTransferPlan
    // (rank-mismatched indexing maps), surfacing as "afir.load has no
    // supported Ascend implementation". Mirror SetupLoadAttrs' values since x
    // and load describe the same logical buffer.
    x->outputs[0].attr.axis = {static_cast<int64_t>(z0.id)};
    x->outputs[0].attr.vectorized_axis = {static_cast<int64_t>(z0.id)};
    x->outputs[0].attr.vectorized_strides = {af::ops::One};
    x->outputs[0].attr.repeats = {z0.size};
    x->outputs[0].attr.strides = {af::ops::One};
    // Legacy codegen tolerates an unset (kIdNone) tensor_id on the graph output,
    // but MLIR's ScheduleToAfir::ValidateScheduleBinding requires tensor_id >= 0
    // for every tensor it binds, so this fixture needs one explicitly assigned.
    y->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeGlobal;
    y->outputs[0].attr.mem.tensor_id = 3;
    // afir.store's destination memref view type is derived from the graph
    // output node's own AscTensorAttr (see ScheduleToAfir.cpp's AppendNodeIo
    // for nodeInfo.type == "Output"), not from the store node's output attr.
    // Leaving these unset degrades the view rank to 0, which trips
    // afir.store's InvalidIndexingMaps check ("destination map result rank
    // must match destination view rank"). Mirror SetupStoreAttrs' values
    // since y and store describe the same logical buffer.
    y->outputs[0].attr.axis = {static_cast<int64_t>(z0.id)};
    y->outputs[0].attr.vectorized_axis = {static_cast<int64_t>(z0.id)};
    y->outputs[0].attr.vectorized_strides = {af::ops::One};
    y->outputs[0].attr.repeats = {z0.size};
    y->outputs[0].attr.strides = {af::ops::One};

    SetupLoadAttrs(*load, z0.id, z0.size);
    SetupAddAttrs(*add, z0.id, z0.size);
    SetupStoreAttrs(*store, z0.id, z0.size);
    // AFIRLoopGenerate requires afir.sched_axis + afir.loop_axis together on
    // every templated node (AFIRLoopGenerate.cpp's getScheduledLoopAxes), which
    // ScheduleToAfir derives from node->attr.sched.{axis,loop_axis} -- distinct
    // from the per-output axis/repeats/strides SetupLoadAttrs/SetupStoreAttrs set.
    load->attr.sched.axis = {static_cast<int64_t>(z0.id)};
    load->attr.sched.loop_axis = z0.id;
    store->attr.sched.axis = {static_cast<int64_t>(z0.id)};
    store->attr.sched.loop_axis = z0.id;

    ::ascir::ScheduledResult schedule_result;
    schedule_result.schedule_groups.resize(1);
    for (auto &schedule_group : schedule_result.schedule_groups) {
      schedule_group.impl_graphs.emplace_back(graph);
    }
    std::vector<ascir::ScheduledResult> schedule_results;
    schedule_results.push_back(schedule_result);

    ascir::FusedScheduledResult fused_schedule_result;
    fused_schedule_result.fused_graph_name = af::AscendString(graph.GetName().c_str());
    fused_schedule_result.input_nodes.push_back(x);
    fused_schedule_result.output_nodes.push_back(y);
    fused_schedule_result.node_idx_to_scheduled_results.push_back(schedule_results);
    fused_schedule_result.origin_vars = origin_vars;
    return fused_schedule_result;
  }

  std::map<std::string, std::string> GenTilingCode(const std::vector<af::Expression> &origin_vars = {},
                                                   const std::map<std::string, std::string> &shape_info = {}) {
    auto fused_schedule_result = GenBasicFusedScheduleResult(origin_vars);
    return this->Generate(fused_schedule_result, shape_info, "", "0");
  }

  std::map<std::string, std::string> GenTilingCodeForInductor(const std::vector<af::Expression> &origin_vars = {}) {
    auto fused_schedule_result = GenBasicFusedScheduleResult(origin_vars);
    return this->GenerateForInductor(fused_schedule_result);
  }

  ascir::FusedScheduledResult GenTilingKeyCountResult(const std::vector<std::vector<size_t>> &result_impl_counts,
                                                      const af::Expression &axis_size = af::ops::Zero) {
    auto fused_schedule_result = GenBasicFusedScheduleResult({}, axis_size);
    const auto graph = fused_schedule_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[0];
    std::vector<ascir::ScheduledResult> scheduled_results;
    for (const auto &impl_counts : result_impl_counts) {
      ascir::ScheduledResult scheduled_result;
      for (const auto impl_count : impl_counts) {
        ascir::ScheduleGroup schedule_group;
        schedule_group.impl_graphs.assign(impl_count, graph);
        scheduled_result.schedule_groups.emplace_back(std::move(schedule_group));
      }
      scheduled_results.emplace_back(std::move(scheduled_result));
    }
    fused_schedule_result.node_idx_to_scheduled_results = {std::move(scheduled_results)};
    return fused_schedule_result;
  }

 protected:
  TestCodegenTiling() : codegen::TilingLib("test", "test") {}
};

namespace {
size_t CountSubstring(const std::string &text, const std::string &pattern) {
  size_t count = 0U;
  size_t pos = text.find(pattern);
  while (pos != std::string::npos) {
    ++count;
    pos = text.find(pattern, pos + pattern.size());
  }
  return count;
}

void CreateGraphWithSameNamePads(af::AscGraph &graph, bool second_pad_diff_shape) {
  auto s0 = graph.CreateSizeVar(8);
  auto s1 = graph.CreateSizeVar(3);
  auto z0 = graph.CreateAxis("z0", s0);
  af::ascir_op::Data data("data", graph);
  data.y.dtype = ge::DT_FLOAT;
  data.attr.api.type = af::ApiType::kAPITypeBuffer;
  for (size_t i = 0UL; i < 2UL; ++i) {
    af::ascir_op::Pad pad("pad");
    graph.AddNode(pad);
    pad.x = data.y;
    pad.y.dtype = ge::DT_FLOAT;
    *pad.y.axis = {z0.id};
    *pad.y.repeats = {(i == 1UL && second_pad_diff_shape) ? s1 : s0};
  }
}
}  // namespace

TEST_F(TestCodegenTiling, AddApiTilingDataSkipsSameIdentityAndFailsOnConflict) {
  {
    // 同名同属性的两个 Pad：同身份等价重复，字段只发一份，跳过成功
    af::AscGraph graph("same_identity_pads");
    CreateGraphWithSameNamePads(graph, false);
    codegen::TilingData tiling_data("Autofuse", "TilingData");
    std::stringstream ss;
    EXPECT_EQ(tiling_data.AddApiTilingData(graph, ss, 0U), af::SUCCESS);
    EXPECT_EQ(CountSubstring(ss.str(), "pad_tilingData_0"), 1U);
  }
  {
    // 同名但 shape 不同的两个 Pad：值指纹不同，异身份撞名显性失败
    af::AscGraph graph("conflict_identity_pads");
    CreateGraphWithSameNamePads(graph, true);
    codegen::TilingData tiling_data("Autofuse", "TilingData");
    std::stringstream ss;
    EXPECT_NE(tiling_data.AddApiTilingData(graph, ss, 0U), af::SUCCESS);
  }
}

TEST_F(TestCodegenTiling, GenReprApiTilingFieldsSkipsSameIdentityAndFailsOnConflict) {
  {
    af::AscGraph graph("repr_same_identity_pads");
    CreateGraphWithSameNamePads(graph, false);
    std::stringstream ss;
    EXPECT_EQ(GenReprApiTilingFields(ss, graph, 0U, "tiling_data.", true), af::SUCCESS);
    EXPECT_EQ(CountSubstring(ss.str(), ".pad_tilingData_0 = {"), 1U);
  }
  {
    af::AscGraph graph("repr_conflict_identity_pads");
    CreateGraphWithSameNamePads(graph, true);
    std::stringstream ss;
    EXPECT_NE(GenReprApiTilingFields(ss, graph, 0U, "tiling_data.", true), af::SUCCESS);
  }
}

TEST_F(TestCodegenTiling, CvRuntimeShapeMetadataGetsInitializedWithoutAnExtraSolverAxis) {
  ascir::FusedScheduledResult result;
  ascir::ScheduleGroup group;
  group.impl_graphs.emplace_back("vector");
  group.runtime_shape_vars = {af::Symbol("cube_k")};
  ascir::ScheduledResult scheduled;
  scheduled.schedule_groups = {group};
  result.node_idx_to_scheduled_results = {{scheduled}};
  std::stringstream code;
  TilingSetShapeDim(code, "cube_k", result, "tiling->");
  EXPECT_EQ(code.str(), "  tiling->set_cube_k(cube_k);\n");
  EXPECT_TRUE(result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[0].GetAllAxis().empty());
  code.str("");
  TilingSetShapeDim(code, "unused", result, "tiling->");
  EXPECT_TRUE(code.str().empty());
}

TEST_F(TestCodegenTiling, DynamicShapeCacheKeyGuardsCapacityAndPreservesSymbolOrder) {
  const auto result = this->GenTilingCode({af::Symbol("s0"), af::Symbol("s1")}, {{"s0", "32"}, {"s1", "64"}});
  const auto &source = result.at("tiling_def_and_tiling_const");

  const auto cache_fn = source.find("extern \"C\" ge::graphStatus GetSymbolTilingCacheKey");
  ASSERT_NE(cache_fn, std::string::npos);
  const auto cache_end = source.find("extern \"C\" ge::graphStatus DfxInputSymbolInfo", cache_fn);
  ASSERT_NE(cache_end, std::string::npos);
  const auto cache_body = source.substr(cache_fn, cache_end - cache_fn);

  const auto capacity_guard = cache_body.find("symbol_src_vec->GetCapacity() < 2");
  const auto first_symbol = cache_body.find("MutableData()[0] = s0");
  const auto second_symbol = cache_body.find("MutableData()[1] = s1");
  const auto set_size = cache_body.find("symbol_src_vec->SetSize(2)");
  ASSERT_NE(capacity_guard, std::string::npos);
  ASSERT_NE(first_symbol, std::string::npos);
  ASSERT_NE(second_symbol, std::string::npos);
  ASSERT_NE(set_size, std::string::npos);
  EXPECT_LT(capacity_guard, first_symbol);
  EXPECT_LT(first_symbol, second_symbol);
  EXPECT_LT(second_symbol, set_size);
}
TEST_F(TestCodegenTiling, GenerateForInductorValidatesSocTargetBeforeTilingCodegen) {
  const ScopedSocPlatformState platform_state_guard;
  ge::PlatformContext::GetInstance().SetPlatform("UnknownArch");
  codegen::Codegen codegen(codegen::CodegenOptions{});
  codegen.tiling_lib_.codegen_func_ = SuccessSocCodegenFunc;
  const auto fused_schedule_result = this->GenBasicFusedScheduleResult({}, af::Symbol(64));

  codegen::CodegenResult result;
  g_soc_codegen_func_called = false;
  EXPECT_NE(codegen.GenerateForInductor(fused_schedule_result, result), af::SUCCESS);
  EXPECT_FALSE(g_soc_codegen_func_called);
  EXPECT_TRUE(result.tiling_data.empty());
  EXPECT_TRUE(result.tiling.empty());
  EXPECT_TRUE(result.kernel.empty());

  ge::PlatformInfo platform_info;
  platform_info.soc_ver = "5102";
  platform_info.aiv_num = 1;
  platform_info.ub_size = 262144;
  ASSERT_EQ(ge::PlatformContext::GetInstance().SetPlatformTarget(platform_info, "SOC_EMPTY"), af::SUCCESS);
  result = codegen::CodegenResult{};
  g_soc_codegen_func_called = false;
  EXPECT_EQ(codegen.GenerateForInductor(fused_schedule_result, result), af::SUCCESS);
  EXPECT_TRUE(g_soc_codegen_func_called);
}

TEST_F(TestCodegenTiling, GenerateTilingAcceptsV2ArchitecturesUnknownSocAndLegacyTarget) {
  const ScopedSocPlatformState platform_state_guard;
  codegen::Codegen codegen(codegen::CodegenOptions{});
  codegen.tiling_lib_.codegen_func_ = SuccessSocCodegenFunc;
  const auto schedule_result = this->GenBasicFusedScheduleResult({}, af::Symbol(64));
  for (const std::string &npu_arch : {"3510", "5102", "9201", "9202"}) {
    for (const std::string &soc : {std::string("SOC_UNREGISTERED"), std::string()}) {
      ASSERT_EQ(att::soc_perf_test::SetSocPerfTestPlatform(npu_arch, soc), af::SUCCESS);
      if (soc.empty()) {
        ge::PlatformContext::GetInstance().SetPlatform(npu_arch);
      }
      std::map<std::string, std::string> tiling_files;
      g_soc_codegen_func_called = false;
      EXPECT_EQ(codegen.GenerateTiling(schedule_result, {}, "", "0", tiling_files), af::SUCCESS);
      EXPECT_TRUE(g_soc_codegen_func_called);
    }
  }
}

TEST_F(TestCodegenTiling, TilingSourceExceptionDiscardsPartialArtifactAndSkipsPgoRetry) {
  const ScopedAutofusePgoFlag pgo_flag(true);
  const auto schedule_result = this->GenBasicFusedScheduleResult({}, af::Symbol(64));
  codegen::Codegen codegen(codegen::CodegenOptions{});
  static unsigned emission_attempts;
  static bool report_status;
  codegen.tiling_lib_.codegen_func_ = [](const std::string &, const ascir::FusedScheduledResult &,
                                         std::map<std::string, std::string> &options,
                                         std::map<std::string, std::string> &files, bool) -> bool {
    ++emission_attempts;
    files.emplace(codegen::kTilingHeadIdentify, "partial header");
    if (report_status) {
      options[att::kInternalTilingArtifactError] = "injected tiling source failure";
      return false;
    }
    throw codegen::TilingArtifactError("injected tiling source failure");
  };

  for (bool use_status : {false, true}) {
    report_status = use_status;
    emission_attempts = 0U;
    codegen::CodegenResult result;
    result.kernel = "previous kernel";
    result.tiling = "previous tiling";
    result.tiling_data = "previous tiling data";
    EXPECT_EQ(codegen.GenerateForInductor(schedule_result, result), af::FAILED);
    EXPECT_EQ(emission_attempts, 1U);
    EXPECT_EQ(result.kernel, "previous kernel");
    EXPECT_EQ(result.tiling, "previous tiling");
    EXPECT_EQ(result.tiling_data, "previous tiling data");

    const auto files = codegen.GenerateTilingForInductor(schedule_result);
    ASSERT_EQ(files.size(), 1U);
    EXPECT_EQ(files.at(codegen::kTilingDefAndConstIdentify), ascgen_utils::INVALID_TILING);
    EXPECT_EQ(emission_attempts, 2U);
  }
}

TEST_F(TestCodegenTiling, OrdinaryInductorPgoFailureStillRetriesWithoutPgo) {
  const ScopedAutofusePgoFlag pgo_flag(true);
  const auto schedule_result = this->GenBasicFusedScheduleResult({}, af::Symbol(64));
  codegen::Codegen codegen(codegen::CodegenOptions{});
  static std::vector<std::string> pgo_options;
  pgo_options.clear();
  codegen.tiling_lib_.codegen_func_ = [](const std::string &, const ascir::FusedScheduledResult &,
                                         std::map<std::string, std::string> &options,
                                         std::map<std::string, std::string> &, bool) -> bool {
    pgo_options.push_back(options.at(att::kInternalEnableAutofusePgo));
    return pgo_options.size() > 1U;
  };
  codegen::CodegenResult result;
  ASSERT_EQ(codegen.GenerateForInductor(schedule_result, result), af::SUCCESS);
  EXPECT_EQ(pgo_options, (std::vector<std::string>{"true", "false"}));
  EXPECT_FALSE(result.kernel.empty());
  EXPECT_FALSE(result.tiling.empty());
}

TEST_F(TestCodegenTiling, FrontendDynamicShapeMissingInfoIsRejected) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol(10)});
  fused_schedule_result.frontend_shape_vars = {af::Symbol("ks0")};
  fused_schedule_result.frontend_shape_vars_collected = true;
  fused_schedule_result.node_idx_to_scheduled_results[0][0].cube_type = ascir::CubeTemplateType::kUBFuse;

  const auto result = this->Generate(fused_schedule_result, {}, "", "0");
  ASSERT_TRUE(result.find(codegen::kTilingDefAndConstIdentify) != result.end());
  EXPECT_EQ(result.at(codegen::kTilingDefAndConstIdentify), ascgen_utils::INVALID_TILING);
}

TEST_F(TestCodegenTiling, CubeTilingCopiesIntoTilingDataAddress) {
  std::stringstream code;
  this->GenerateTilingCallCode(code, false);
  EXPECT_NE(code.str().find("std::memset(&tiling_data->matmul_tiling_data,"), std::string::npos);
  EXPECT_NE(code.str().find("std::memcpy(&tiling_data->matmul_tiling_data,"), std::string::npos);
}

class RuntimeStubWithFullSocName : public ge::RuntimeStubV2Common {
 public:
  const char *aclrtGetSocName() override {
    return "Ascend910_9591";
  }
};

class RuntimeStubWithNullSocName : public ge::RuntimeStubV2Common {
 public:
  const char *aclrtGetSocName() override {
    return nullptr;
  }
};

TEST_F(TestCodegenTiling, NoWorkspaceTest) {
  ascir::ImplGraph graph0("test_graph0");
  graph0.CreateSizeVar("s0");
  graph0.CreateSizeVar("s1");

  std::vector<ascir::ImplGraph> impl_graphs;
  impl_graphs.push_back(graph0);

  std::vector<ascir::ScheduledResult> schedule_results;
  ascir::ScheduledResult schedule_result;
  ascir::ScheduleGroup schedule_group;
  schedule_group.impl_graphs = impl_graphs;
  schedule_result.schedule_groups.push_back(schedule_group);
  schedule_results.push_back(schedule_result);
  ascir::FusedScheduledResult fused_schedule_result;
  fused_schedule_result.node_idx_to_scheduled_results.push_back(schedule_results);

  const auto code = this->GenGetWorkspaceSizeFunc("AutofuseTilingData", fused_schedule_result);
  EXPECT_NE(code.find("bool GetWorkspaceSize(const AutofuseTilingData &t, uint64_t &workspace_size) {"),
            std::string::npos);
  EXPECT_NE(code.find("if (!CheckedWorkspaceAdd(ws_size, 0, ws_size))"), std::string::npos);
  EXPECT_NE(code.find("if (!CheckedWorkspaceAlign(ws_size, 512U, ws_size))"), std::string::npos);
  EXPECT_NE(code.find("return true;"), std::string::npos);
}

TEST_F(TestCodegenTiling, GetWorkspaceSizeUsesUint64AndCheckedHelpers) {
  ascir::ImplGraph graph0("test_graph0");
  ascir::ScheduledResult schedule_result;
  ascir::ScheduleGroup schedule_group;
  schedule_group.impl_graphs.push_back(graph0);
  schedule_result.schedule_groups.push_back(schedule_group);
  ascir::FusedScheduledResult fused_schedule_result;
  fused_schedule_result.node_idx_to_scheduled_results.push_back({schedule_result});

  const auto code = this->GenGetWorkspaceSizeFunc("AutofuseTilingData", fused_schedule_result);

  EXPECT_NE(code.find("bool GetWorkspaceSize(const AutofuseTilingData &t, uint64_t &workspace_size) {"),
            std::string::npos);
  EXPECT_NE(code.find("uint64_t ws_size = 0;"), std::string::npos);
  EXPECT_NE(code.find("inline bool CheckedWorkspaceAdd("), std::string::npos);
  EXPECT_NE(code.find("inline bool CheckedWorkspaceAlign("), std::string::npos);
  EXPECT_NE(code.find("if (!CheckedWorkspaceAlign(ws_size, 512U, ws_size)) {"), std::string::npos);
  EXPECT_NE(code.find("workspace_size = ws_size;"), std::string::npos);
  EXPECT_EQ(code.find("uint32_t GetWorkspaceSize("), std::string::npos);
  EXPECT_EQ(code.find("uint32_t ws_size"), std::string::npos);
}

TEST_F(TestCodegenTiling, DirectTilingAbiUsesUint64WorkspaceSize) {
  ascir::ImplGraph graph0("test_graph0");
  ascir::ScheduledResult schedule_result;
  ascir::ScheduleGroup schedule_group;
  schedule_group.impl_graphs.push_back(graph0);
  schedule_result.schedule_groups.push_back(schedule_group);
  ascir::FusedScheduledResult fused_schedule_result;
  fused_schedule_result.node_idx_to_scheduled_results.push_back({schedule_result});

  const auto inductor_code = this->GenTilingFuncForInductor(fused_schedule_result, fused_schedule_result,
                                                            "AutofuseTiling", "AutofuseTilingData");
  const auto direct_code = this->GenTilingFunc({}, fused_schedule_result, "AutofuseTiling", "AutofuseTilingData", "48");

  EXPECT_NE(inductor_code.find("uint64_t* workspaceSize"), std::string::npos);
  EXPECT_EQ(inductor_code.find("uint32_t* workspaceSize"), std::string::npos);
  EXPECT_NE(direct_code.find("uint64_t* workspaceSize"), std::string::npos);
  EXPECT_EQ(direct_code.find("uint32_t* workspaceSize"), std::string::npos);
}

TEST_F(TestCodegenTiling, CubeCommonTilingAbiUsesUint64WorkspaceSize) {
  const auto cube_code = this->GenCVTilingFunc();
  const auto common_code = this->GenTilingDataBlockDimAndWss();

  EXPECT_NE(cube_code.find("uint64_t workspace_size;"), std::string::npos);
  EXPECT_NE(common_code.find("uint64_t* workspace_size"), std::string::npos);
  EXPECT_EQ(cube_code.find("uint32_t workspace_size;"), std::string::npos);
  EXPECT_EQ(common_code.find("uint32_t* workspace_size"), std::string::npos);
}

namespace {
constexpr char kGeStaticCvCommonSolver[] = R"(
#include <cstdint>
#include <string>
struct ResLimit { uint32_t aiv_num; uint32_t ub_size; };
struct AutofuseTilingData { uint32_t blocks; uint64_t user_workspace; } TilingDataValue;
constexpr int32_t basen_basem_align = 256;
constexpr int32_t basen_align = 32;
constexpr int32_t cube_output_type_size = 4;
int32_t alignment = 0;
void set_g_basen_basem_align(int32_t value) { alignment = value; }
bool fail_first_case = false;
bool fail_fallback = false;
int solver_calls = 0;
int AutofuseTilingWithConfig(char *, AutofuseTilingData *data, uint64_t *workspace, uint32_t *blocks,
                            ResLimit *limit, int32_t case_id = -1) {
  ++solver_calls;
  const bool large_ub = limit->ub_size == 385024U - 256U;
  if (case_id == 0 && (fail_first_case || alignment != basen_basem_align)) { return -1; }
  if (case_id == 1 && (fail_fallback || alignment != basen_align ||
      limit->ub_size != 385024U - 256U - basen_basem_align * cube_output_type_size)) { return -1; }
  *blocks = case_id == 1 ? 4U : large_ub ? (case_id == -1 ? 1U : 8U) : 20U;
  data->blocks = *blocks;
  data->user_workspace = 512U * *blocks;
  *workspace = data->user_workspace + 16ULL * 1024 * 1024;
  return 0;
}
bool GetWorkspaceSize(const AutofuseTilingData &data, uint64_t &workspace) {
  workspace = data.user_workspace;
  return true;
}
)";
}  // namespace

TEST_F(TestCodegenTiling, GeStaticCvCommonQueryMatchesConstTiling) {
  const std::string checks = R"(
  return std::to_string(TilingDataValue.blocks);
}
int main() {
  uint64_t workspace = 0;
  uint32_t blocks = 0;
  const auto check = [&](uint32_t ub_size, uint32_t expected) {
    const auto embedded_blocks = ConstBlocks(nullptr, 68, ub_size);
    return GenTilingDataValueBlockDimAndWss(nullptr, 68, ub_size, &workspace, &blocks) == 0 &&
           blocks == expected && std::to_string(blocks) == embedded_blocks && workspace == 512U * blocks;
  };
  if (!check(385024U, 8U) || !check(253952U, 20U)) { return 1; }
  fail_first_case = true;
  if (!check(385024U, 4U)) { return 2; }
  fail_fallback = true;
  if (!ConstBlocks(nullptr, 68, 385024U).empty() ||
      GenTilingDataValueBlockDimAndWss(nullptr, 68, 385024U, &workspace, &blocks) != -1) { return 3; }
  solver_calls = 0;
  if (GenTilingDataValueBlockDimAndWss(nullptr, 68, 256U, &workspace, &blocks) != -1 ||
      solver_calls != 0) { return 4; }
  if (GenTilingDataValueBlockDimAndWss(nullptr, 68, 1024U, &workspace, &blocks) != -1 ||
      solver_calls != 1) { return 5; }
  return 0;
}
)";
  const std::string const_entry = R"(
std::string ConstBlocks(char *config_file, int aiv_num, int ub_size) {
  uint64_t workspace_size;
  uint32_t block_dim;
)";
  const auto const_body = codegen::TilingData("Autofuse").GenCVConstTilingData("TilingDataValue", false);
  EXPECT_TRUE(CompileAndRunCode(kGeStaticCvCommonSolver + codegen::TilingData::GenCvStaticTilingSelector() +
                                this->GenTilingDataBlockDimAndWss(true, false, true) + const_entry + const_body +
                                checks));
}

TEST_F(TestCodegenTiling, CvGeStaticBroadcastSelectorChecksRemainingUb) {
  const std::string fixture = R"(
#include <cstdint>
struct ResLimit { int aiv_num; uint64_t ub_size; };
struct AutofuseTilingData {} TilingDataValue;
constexpr int basen_basem_align = 256;
constexpr int basen_align = 64;
constexpr int cube_output_type_size = 2;
// Model the solver minimum for an FP32 full-M tile.
constexpr int kMinVectorBytes = 128 * 16 * sizeof(float);
int solver_calls = 0;
int AutofuseTilingWithConfig(char *, AutofuseTilingData *, uint64_t *, uint32_t *,
                             ResLimit *limit, uint32_t) {
  ++solver_calls;
  return limit->ub_size < kMinVectorBytes ? -1 : 0;
}

)";
  const std::string check = R"(
int main() {
  constexpr int reserve = 256 + basen_basem_align * cube_output_type_size;
  if (GenCVFusionTilingKey(nullptr, 32, reserve) != -1 || solver_calls != 0) {
    return 1;
  }
  if (GenCVFusionTilingKey(nullptr, 32, reserve + kMinVectorBytes - 1) != -1 || solver_calls != 2) {
    return 2;
  }
  return GenCVFusionTilingKey(nullptr, 32, reserve + kMinVectorBytes) == 0 && solver_calls == 3 ? 0 : 3;
}
)";
  EXPECT_TRUE(CompileAndRunCode(fixture + this->GenCVTilingFunc({true, false}) + check));
}

namespace {
std::string GenCvFullNSelectionFixture(int cube_elements) {
  return std::string(R"(
#include <algorithm>
#include <climits>
#include <cstdint>
struct ResLimit { int aiv_num; uint64_t ub_size; };
struct AutofuseTilingData { uint32_t width = 0; } TilingDataValue;
constexpr int basen_basem_align = )") +
         std::to_string(cube_elements) + R"(;
constexpr int basen_align = 32;
constexpr int cube_output_type_size = 2;
constexpr uint32_t full_width = basen_basem_align == 4096 ? 5568U : 96U;
bool reject_larger_budget = false;
uint64_t final_budget = 0;
int32_t get_g_basen_basem_align();
uint32_t GetCvUbStageSize(const AutofuseTilingData &data, uint32_t) { return data.width; }
int AutofuseTilingWithConfig(char *, AutofuseTilingData *data, uint64_t *workspace, uint32_t *block,
                             ResLimit *limit, uint32_t) {
  if (reject_larger_budget && limit->ub_size > 1024U) { return -1; }
  const auto alignment = static_cast<uint64_t>(get_g_basen_basem_align());
  const uint32_t preferred = basen_basem_align != 4096 && alignment == 32U ? 32U : full_width;
  data->width = std::min(uint64_t{preferred}, (limit->ub_size / 4U / alignment) * alignment);
  *workspace = limit->ub_size + 1U;
  *block = 32U;
  final_budget = limit->ub_size;
  return data->width == 0U ? -1 : 0;
}
)";
}
}  // namespace

TEST_F(TestCodegenTiling, CvGeFullNSelectionPreservesCapacityAndFallback) {
  for (const int cube_elements : {4096, 1024, 64}) {
    SCOPED_TRACE(cube_elements);
    const auto fixture = GenCvFullNSelectionFixture(cube_elements);
    const std::string check = R"(
int main() {
  constexpr int reserve = 256 + basen_basem_align * cube_output_type_size;
  const auto check = [&](uint32_t available, uint32_t expected_rows, uint32_t expected_width) {
    AutofuseTilingData data;
    uint64_t workspace = 0;
    uint32_t block = 0, rows = 0;
    bool non_db = false;
    if (SelectCvBroadcastTiling(nullptr, 32, reserve + available, data, workspace, block, non_db, rows) != 0) {
      return false;
    }
    return rows == expected_rows && data.width == expected_width &&
           workspace == final_budget + 1U && block == 32U && non_db;
  };
  if (basen_basem_align == 4096) {
    if (!check(65536, 2, full_width)) { return 1; }
    if (!check(8192, 64, 32) || final_budget != 128U) { return 2; }
    if (!check(64U * full_width * 4U, 64, full_width)) { return 3; }
    reject_larger_budget = true;
    return check(65536, 64, 256) && final_budget == 1024U ? 0 : 4;
  }
  const uint32_t capacity = basen_basem_align == 1024 ? 16U : 1U;
  const uint32_t exact_budget = capacity * full_width * 4U;
  if (!check(exact_budget, capacity, full_width) || final_budget != full_width * 4U) { return 5; }
  if (capacity > 1U && (!check(exact_budget - 1U, capacity / 2U, full_width) ||
                       final_budget != (exact_budget - 1U) / (capacity / 2U))) { return 6; }
  return 0;
}
)";
    EXPECT_TRUE(CompileAndRunCode(
        fixture + this->GenCVTilingFunc({true}, true, true, cube_elements == 4096 ? 5555 : 65) + check));
  }
}

TEST_F(TestCodegenTiling, CubeCommonWorkspaceOffsetExcludesSystemReserve) {
  const std::string stubs = R"(
#include <cstdint>
#include <initializer_list>
#define OP_LOGI(...)
struct ResLimit { uint32_t aiv_num; uint32_t ub_size; };
struct TilingData { uint64_t user_workspace; } TilingDataValue;
int tiling_status = 0;
bool workspace_valid = true;
int AutofuseTilingWithConfig(char *, TilingData *tiling, uint64_t *workspace,
                            uint32_t *block_dim, ResLimit *limit) {
  *workspace = tiling->user_workspace + 16ULL * 1024 * 1024;
  *block_dim = limit->aiv_num;
  return tiling_status;
}
bool GetWorkspaceSize(const TilingData &tiling, uint64_t &workspace) {
  workspace = tiling.user_workspace;
  return workspace_valid;
}
)";
  const std::string main = R"(
int main() {
  uint64_t workspace = 0;
  uint32_t block_dim = 0;
  for (uint64_t user_workspace : {0ULL, 33024ULL, 0x120000000ULL}) {
    TilingDataValue.user_workspace = user_workspace;
    if (GenTilingDataValueBlockDimAndWss(nullptr, 56, 256 * 1024, &workspace, &block_dim) != 0 ||
        workspace != user_workspace || block_dim != 56) {
      return 1;
    }
  }
  tiling_status = -1;
  if (GenTilingDataValueBlockDimAndWss(nullptr, 56, 256 * 1024, &workspace, &block_dim) != -1) {
    return 2;
  }
  tiling_status = 0;
  workspace_valid = false;
  return GenTilingDataValueBlockDimAndWss(nullptr, 56, 256 * 1024, &workspace, &block_dim) == -1 ? 0 : 3;
}
)";
  EXPECT_TRUE(CompileAndRunCode(stubs + this->GenTilingDataBlockDimAndWss(true) + main));
}

TEST_F(TestCodegenTiling, InductorCubeTilingCacheUsesInt64ForDynamicShapeVars) {
  std::stringstream read_ss;
  this->GenCallCubeTilingCacheRead(read_ss, {"s0", "s1"});
  const std::string read_code = read_ss.str();
  EXPECT_NE(read_code.find("static int64_t g_cube_tiling_cache_s0 = 0;"), std::string::npos);
  EXPECT_NE(read_code.find("static int64_t g_cube_tiling_cache_s1 = 0;"), std::string::npos);
  EXPECT_EQ(read_code.find("static uint32_t g_cube_tiling_cache_s0"), std::string::npos);
  EXPECT_NE(read_code.find("g_cube_tiling_cache_s0 == s0"), std::string::npos);

  std::stringstream write_ss;
  this->GenCallCubeTilingCacheWrite(write_ss, {"s0", "s1"});
  const std::string write_code = write_ss.str();
  EXPECT_NE(write_code.find("g_cube_tiling_cache_s0 = s0;"), std::string::npos);
  EXPECT_NE(write_code.find("g_cube_tiling_cache_s1 = s1;"), std::string::npos);
}

TEST_F(TestCodegenTiling, OperatorCacheKeyUsesInt64ForDynamicShape) {
  ge::CodePrinter code_printer;
  ASSERT_EQ(att::cache::OperatorLevelCacheGen::GenOperatorCacheTypes(code_printer), af::SUCCESS);
  const std::string generated = code_printer.GetOutputStr();
  EXPECT_NE(generated.find("std::array<int64_t, kInputShapeSize> input_shapes;"), std::string::npos);
  EXPECT_EQ(generated.find("std::array<uint32_t, kInputShapeSize> input_shapes;"), std::string::npos);
}

namespace {
constexpr char kInductorAivOnlyLaunchStubs[] = R"(
#include <algorithm>
#include <cstdint>
#define OP_LOGE(...) ((void)0)
struct VectorTiling {
  uint32_t key;
  uint32_t get_tiling_key() const { return key; }
  void set_tiling_key(uint32_t value) { key = value; }
  uint32_t blocks;
  uint32_t get_block_dim() const { return blocks; }
};
struct Tiling {
  VectorTiling tiling_data;
  struct {
    uint32_t fusion_mode, ub_mode, mix_mode, cv_aic_num, cv_aiv_num;
    uint64_t cv_vec_wss;
  } cv_tiling_data;
};
bool GetWorkspaceSize(const VectorTiling &t, uint64_t &size) {
  size = t.get_tiling_key() == 5U ? 4096U : 0U;
  return true;
}
bool CheckedWorkspaceAdd(uint64_t a, uint64_t b, uint64_t &sum) { sum = a + b; return true; }
)";
}  // namespace

TEST_F(TestCodegenTiling, InductorAivOnlyLaunchCoversNativeAndEpilogueBlocks) {
  af::AscGraph graph("batch_matmul_relu");
  CreateBatchMatmulElemwiseFusedGraph(graph);
  ascir::ScheduleGroup group;
  group.impl_graphs.push_back(graph);
  ascir::ScheduledResult result;
  result.cube_type = ascir::CubeTemplateType::kCommon;
  result.schedule_groups.push_back(group);
  ascir::FusedScheduledResult fused;
  fused.node_idx_to_scheduled_results.push_back({result});
  const auto body = this->GenCubeFusionTilingBodyInductor(fused, fused, "");
  const auto begin = body.find("const bool is_cv_safety_aiv_only");
  ASSERT_NE(begin, std::string::npos);
  const auto end = body.find("return 0;", begin);
  ASSERT_NE(end, std::string::npos);
  const auto call_cube_tiling = this->GenCallCubeTilingForInductor(fused, {}, codegen::PgoShapeStringStream{});
  // Include the native classifiers and core ratio used by the fallback body.
  const auto helpers_begin = call_cube_tiling.find("static inline constexpr bool is_cv_safety_aiv_only_mode");
  const auto helpers_end = call_cube_tiling.find("// Global variable", helpers_begin);
  ASSERT_NE(helpers_begin, std::string::npos);
  ASSERT_NE(helpers_end, std::string::npos);
  const auto helpers = call_cube_tiling.substr(helpers_begin, helpers_end - helpers_begin);
  const std::string signature = R"(
int GetLaunchBlocks(int64_t cube_tiling_key, uint32_t cube_block_dim, Tiling *tiling, uint32_t *blockDim) {
  int64_t ws_size = 0;
  uint64_t workspace = 0;
  uint64_t *workspaceSize = &workspace;
)";
  const std::string main = R"(
}
int main() {
  struct Case { int64_t key; uint32_t native_blocks, vector_blocks, launch_blocks, mix_mode; };
  const Case cases[] = {{513, 56, 4, 56, 2}, {513, 4, 56, 56, 2}, {513, 56, 56, 56, 2},
                        {4097, 28, 56, 28, 1}, {4097, 56, 4, 56, 1}};
  for (const auto &test : cases) {
    Tiling tiling{};
    tiling.tiling_data.blocks = test.vector_blocks;
    uint32_t blocks = 0;
    if (GetLaunchBlocks(test.key, test.native_blocks, &tiling, &blocks) != 0 ||
        blocks != test.launch_blocks || tiling.cv_tiling_data.cv_aiv_num != test.vector_blocks ||
        tiling.cv_tiling_data.mix_mode != test.mix_mode) {
      return 1;
    }
  }
  return 0;
}
)";
  EXPECT_TRUE(CompileAndRunCode(kInductorAivOnlyLaunchStubs + helpers + signature +
                                body.substr(begin, end + 9U - begin) + main));
}

TEST_F(TestCodegenTiling, PrepareMatMulAttrsShouldUseDefaultOpImplModeForMatMulV3) {
  codegen::MatMulCubeInfo cube_info;
  cube_info.is_batch = false;
  cube_info.enable_hf32 = 0;

  std::vector<codegen::AttrInfo> attrs;
  PrepareMatMulAttrs(cube_info, attrs);

  ASSERT_GT(attrs.size(), 3U);
  EXPECT_EQ(attrs[3].name, "opImplMode");
  EXPECT_EQ(attrs[3].dtype, "int");
  EXPECT_EQ(attrs[3].value_int, 0);
}

TEST_F(TestCodegenTiling, PrepareMatMulAttrsPreservesOffsetX) {
  for (const bool is_batch : {false, true}) {
    for (const int64_t offset_x : {0L, 17L, 128L}) {
      codegen::MatMulCubeInfo cube_info;
      cube_info.is_batch = is_batch;
      cube_info.offset_x = offset_x;
      std::vector<codegen::AttrInfo> attrs;
      PrepareMatMulAttrs(cube_info, attrs);
      const auto attr = std::find_if(attrs.begin(), attrs.end(),
                                     [](const codegen::AttrInfo &item) { return item.name == "offset_x"; });
      ASSERT_NE(attr, attrs.end());
      EXPECT_EQ(attr->value_int, offset_x);
    }
  }
}

TEST_F(TestCodegenTiling, SingleGroupWorkspaceSymbolTest) {
  ascir::ImplGraph graph0("test_graph0");
  auto s0 = graph0.CreateSizeVar("s0");
  auto s1 = graph0.CreateSizeVar("s1");

  auto z0 = graph0.CreateAxis("z0", s0);
  auto z1 = graph0.CreateAxis("z1", s1);

  af::ascir_op::Workspace workspace("workspace");
  graph0.AddNode(workspace);
  workspace.y.dtype = ge::DT_FLOAT16;

  af::ascir_op::Load load("load");
  graph0.AddNode(load);
  load.x = workspace.y;
  load.attr.sched.axis = {z0.id, z1.id};
  *load.y.axis = {z0.id, z1.id};
  *load.y.repeats = {s0, s1};
  *load.y.strides = {s1, af::ops::One};

  auto load_node = graph0.FindNode("load");
  auto workspace_node = graph0.FindNode("workspace");

  workspace_node->outputs[0].attr.dtype = ge::DT_FLOAT16;
  workspace_node->outputs[0].attr.mem.tensor_id = 0;

  load_node->outputs[0].attr.dtype = ge::DT_FLOAT16;
  load_node->outputs[0].attr.mem.tensor_id = 1;

  std::vector<ascir::ImplGraph> impl_graphs;
  impl_graphs.push_back(graph0);

  std::vector<ascir::ScheduledResult> schedule_results;
  ascir::ScheduledResult schedule_result;
  ascir::ScheduleGroup schedule_group;
  schedule_group.impl_graphs = impl_graphs;
  schedule_result.schedule_groups.push_back(schedule_group);
  schedule_results.push_back(schedule_result);

  ascir::FusedScheduledResult fused_schedule_result;
  fused_schedule_result.workspace_nodes.push_back(workspace_node);
  fused_schedule_result.node_idx_to_scheduled_results.push_back(schedule_results);
  const auto code = this->GenGetWorkspaceSizeFunc("AutofuseTilingData", fused_schedule_result);
  EXPECT_NE(code.find("uint64_t ws_size = 0;"), std::string::npos);
  EXPECT_NE(code.find("const uint64_t workspace_size_symbol_0 = static_cast<uint64_t>(t.s0);"), std::string::npos);
  EXPECT_NE(code.find("const uint64_t workspace_size_symbol_1 = static_cast<uint64_t>(t.s1);"), std::string::npos);
  EXPECT_NE(code.find("Max(0, (2 * Max(Max(1, workspace_size_symbol_1), (workspace_size_symbol_0 * "
                      "workspace_size_symbol_1))))"),
            std::string::npos);
  EXPECT_NE(code.find("if (!CheckedWorkspaceAlign(ws_size, 512U, ws_size))"), std::string::npos);
}

static void VerifyCvWorkspaceSize(const std::string &cv) {
  const std::string fixture = R"(
#include <cstdint>
#define OP_LOGE(...) ((void)0)
namespace optiling {}
struct AutofuseTilingData { uint32_t tiling_key; };
)";
  const std::string check = R"(
int main() {
  uint64_t size = UINT64_MAX;
  if (!GetWorkspaceSize({0}, size) || size != 0) { return 1; }
  return GetWorkspaceSize({1}, size) && size == 1024 ? 0 : 2;
}
)";
  EXPECT_TRUE(CompileAndRunCode(fixture + cv + check));
}

TEST_F(TestCodegenTiling, SingleGroupWorkspaceValueTest) {
  ascir::ImplGraph graph0("test_graph0");
  auto s0 = graph0.CreateSizeVar(150);
  auto s1 = graph0.CreateSizeVar(2);

  auto z0 = graph0.CreateAxis("z0", s0);
  auto z1 = graph0.CreateAxis("z1", s1);

  af::ascir_op::Workspace workspace("workspace");
  graph0.AddNode(workspace);
  workspace.y.dtype = ge::DT_FLOAT16;

  af::ascir_op::Load load("load");
  graph0.AddNode(load);
  load.x = workspace.y;
  load.attr.sched.axis = {z0.id, z1.id};
  *load.y.axis = {z0.id, z1.id};
  *load.y.repeats = {s0, s1};
  *load.y.strides = {s1, af::ops::One};

  auto load_node = graph0.FindNode("load");
  auto workspace_node = graph0.FindNode("workspace");

  workspace_node->outputs[0].attr.dtype = ge::DT_FLOAT16;
  workspace_node->outputs[0].attr.mem.tensor_id = 0;

  load_node->outputs[0].attr.dtype = ge::DT_FLOAT16;
  load_node->outputs[0].attr.mem.tensor_id = 1;

  std::vector<ascir::ImplGraph> impl_graphs;
  impl_graphs.push_back(graph0);

  std::vector<ascir::ScheduledResult> schedule_results;
  ascir::ScheduledResult schedule_result;
  ascir::ScheduleGroup schedule_group;
  schedule_group.impl_graphs = impl_graphs;
  schedule_result.schedule_groups.push_back(schedule_group);
  schedule_results.push_back(schedule_result);

  ascir::FusedScheduledResult fused_schedule_result;
  fused_schedule_result.workspace_nodes.push_back(workspace_node);
  fused_schedule_result.node_idx_to_scheduled_results.push_back(schedule_results);
  const auto code = this->GenGetWorkspaceSizeFunc("AutofuseTilingData", fused_schedule_result);
  EXPECT_NE(code.find("uint64_t ws_size = 0;"), std::string::npos);
  EXPECT_NE(code.find("if (!CheckedWorkspaceAdd(ws_size, 640, ws_size))"), std::string::npos);
  EXPECT_NE(code.find("if (!CheckedWorkspaceAlign(ws_size, 512U, ws_size))"), std::string::npos);

  // The same link is a LocalTensor for UB and a real GM tensor for the appended Common candidate.
  auto &scheduled = fused_schedule_result.node_idx_to_scheduled_results.front().front();
  scheduled.cube_type = ascir::CubeTemplateType::kUBFuse;
  const auto ub_count = this->GetCvUbBufferPolicies(fused_schedule_result).size();
  ASSERT_EQ(ub_count, 1U);
  scheduled.schedule_groups.front().impl_graphs.push_back(graph0);
  const auto cv = this->GenGetWorkspaceSizeFunc("AutofuseTilingData", fused_schedule_result, ub_count);
  VerifyCvWorkspaceSize(cv);
}

TEST_F(TestCodegenTiling, TfTilingWithConfigShouldUseParsedUbSizeDirectly) {
  af::AscGraph graph("relu_graph");
  CreateElemwiseGraphWithRelu(graph);
  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  ascir::FusedScheduledResult fused_schedule_result;
  EXPECT_EQ(optimizer.Optimize(graph, fused_schedule_result), 0);
  const std::map<std::string, std::string> shape_info;
  auto res = this->Generate(fused_schedule_result, shape_info, "", "0");
  ASSERT_TRUE(res.find(codegen::kTilingDefAndConstIdentify) != res.end());
  const auto &tiling_impl = res.at(codegen::kTilingDefAndConstIdentify);

  EXPECT_NE(tiling_impl.find("(*tiling_parse_data)->ub_size = ub_size;"), std::string::npos);
  EXPECT_NE(tiling_impl.find("limit.ub_size = (uint32_t)parse->ub_size;"), std::string::npos);
  EXPECT_NE(tiling_impl.find("tiling->set_ub_size(limit->ub_size);"), std::string::npos);
  EXPECT_EQ(tiling_impl.find("tiling->set_ub_size(limit->ub_size - 256);"), std::string::npos);
}

TEST_F(TestCodegenTiling, TilingParseShouldReserveUbExceptAscend910And910B) {
  af::AscGraph graph("relu_graph");
  CreateElemwiseGraphWithRelu(graph);
  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  ascir::FusedScheduledResult fused_schedule_result;
  EXPECT_EQ(optimizer.Optimize(graph, fused_schedule_result), 0);
  const std::map<std::string, std::string> shape_info;
  auto res = this->Generate(fused_schedule_result, shape_info, "", "0");
  ASSERT_TRUE(res.find(codegen::kTilingDefAndConstIdentify) != res.end());
  const auto &tiling_impl = res.at(codegen::kTilingDefAndConstIdentify);

  EXPECT_NE(tiling_impl.find("ascendc_platform.GetSocVersion() != platform_ascendc::SocVersion::ASCEND910"),
            std::string::npos);
  EXPECT_NE(tiling_impl.find("ascendc_platform.GetSocVersion() != platform_ascendc::SocVersion::ASCEND910B"),
            std::string::npos);
  EXPECT_EQ(tiling_impl.find("ascendc_platform.GetSocVersion() == platform_ascendc::SocVersion::ASCEND950 && "
                             "ub_size % 1024 == 0"),
            std::string::npos);
  EXPECT_EQ(tiling_impl.find("api_workspace_size"), std::string::npos);
  EXPECT_EQ(tiling_impl.find("GetLibApiWorkSpaceSize"), std::string::npos);
  EXPECT_EQ(tiling_impl.find("EnsureWorkspacePrefix"), std::string::npos);
  EXPECT_NE(tiling_impl.find("*context->GetWorkspaceSizes(1) = workspace_size;"), std::string::npos);
}

TEST_F(TestCodegenTiling, GetWorkspaceSizeGuardsDynamicDenominator) {
  ascir::ImplGraph graph0("test_graph0");
  auto a1t_size = graph0.CreateSizeVar("a1t_size");
  auto z0 = graph0.CreateAxis("z0", af::ops::One);

  af::ascir_op::Workspace workspace("workspace");
  graph0.AddNode(workspace);
  workspace.y.dtype = ge::DT_FLOAT16;

  af::ascir_op::Load load("load");
  graph0.AddNode(load);
  load.x = workspace.y;
  load.attr.sched.axis = {z0.id};
  *load.y.axis = {z0.id};
  *load.y.repeats = {af::sym::Ceiling(af::Symbol(512) / a1t_size)};
  *load.y.strides = {af::ops::One};

  auto load_node = graph0.FindNode("load");
  auto workspace_node = graph0.FindNode("workspace");
  workspace_node->outputs[0].attr.dtype = ge::DT_FLOAT16;
  workspace_node->outputs[0].attr.mem.tensor_id = 0;
  load_node->outputs[0].attr.dtype = ge::DT_FLOAT16;
  load_node->outputs[0].attr.mem.tensor_id = 1;

  ascir::ScheduledResult schedule_result;
  ascir::ScheduleGroup schedule_group;
  schedule_group.impl_graphs.push_back(graph0);
  schedule_result.schedule_groups.push_back(schedule_group);

  ascir::FusedScheduledResult fused_schedule_result;
  fused_schedule_result.workspace_nodes.push_back(workspace_node);
  fused_schedule_result.node_idx_to_scheduled_results.push_back({schedule_result});

  const auto code = this->GenGetWorkspaceSizeFunc("AutofuseTilingData", fused_schedule_result);
  EXPECT_NE(code.find("const uint64_t workspace_size_symbol_0 = static_cast<uint64_t>(t.a1t_size);"),
            std::string::npos);
  EXPECT_NE(code.find("if (workspace_size_symbol_0 <= 0) {"), std::string::npos);
  EXPECT_NE(code.find("return false;"), std::string::npos);
  EXPECT_LT(code.find("if (workspace_size_symbol_0 <= 0) {"), code.find("CheckedWorkspaceAdd(ws_size"));
}

TEST_F(TestCodegenTiling, MultiGroupWorkspaceSymbolTest) {
  ascir::ImplGraph graph0("test_graph0");
  auto s0 = graph0.CreateSizeVar("s0");
  auto s1 = graph0.CreateSizeVar("s1");

  auto z0 = graph0.CreateAxis("z0", s0);
  auto z1 = graph0.CreateAxis("z1", s1);

  af::ascir_op::Workspace workspace("workspace");
  graph0.AddNode(workspace);
  workspace.y.dtype = ge::DT_FLOAT16;

  af::ascir_op::Load load("load");
  graph0.AddNode(load);
  load.x = workspace.y;
  load.attr.sched.axis = {z0.id, z1.id};
  *load.y.axis = {z0.id, z1.id};
  *load.y.repeats = {s0, s1};
  *load.y.strides = {s1, af::ops::One};

  auto load_node = graph0.FindNode("load");
  auto workspace_node = graph0.FindNode("workspace");

  workspace_node->outputs[0].attr.dtype = ge::DT_FLOAT16;
  workspace_node->outputs[0].attr.mem.tensor_id = 0;

  load_node->outputs[0].attr.dtype = ge::DT_FLOAT16;
  load_node->outputs[0].attr.mem.tensor_id = 2;

  ascir::ImplGraph graph1("test_graph1");
  s0 = graph1.CreateSizeVar("s0");
  s1 = graph1.CreateSizeVar("s1");

  z0 = graph1.CreateAxis("z0", s0);
  z1 = graph1.CreateAxis("z1", s1);

  af::ascir_op::Workspace workspace1("workspace1");
  graph1.AddNode(workspace1);
  workspace1.y.dtype = ge::DT_FLOAT16;

  af::ascir_op::Load load1("load1");
  graph1.AddNode(load1);
  load1.x = workspace1.y;
  load1.attr.sched.axis = {z0.id, z1.id};
  *load1.y.axis = {z0.id, z1.id};
  *load1.y.repeats = {s0, s1};
  *load1.y.strides = {s1, af::ops::One};

  auto load1_node = graph1.FindNode("load1");
  auto workspace1_node = graph1.FindNode("workspace1");

  workspace1_node->outputs[0].attr.dtype = ge::DT_FLOAT16;
  workspace1_node->outputs[0].attr.mem.tensor_id = 1;

  load1_node->outputs[0].attr.dtype = ge::DT_FLOAT16;
  load1_node->outputs[0].attr.mem.tensor_id = 3;

  std::vector<ascir::ScheduledResult> schedule_results;
  ascir::ScheduledResult schedule_result;
  ascir::ScheduleGroup sch_groups0;
  ascir::ScheduleGroup sch_groups1;
  sch_groups0.impl_graphs = {graph0};
  sch_groups1.impl_graphs = {graph1};
  schedule_result.schedule_groups.push_back(sch_groups0);
  schedule_result.schedule_groups.push_back(sch_groups1);
  schedule_results.push_back(schedule_result);

  ascir::FusedScheduledResult fused_schedule_result;
  fused_schedule_result.workspace_nodes.push_back(workspace_node);
  fused_schedule_result.workspace_nodes.push_back(workspace1_node);
  fused_schedule_result.node_idx_to_scheduled_results.push_back(schedule_results);
  const auto code = this->GenGetWorkspaceSizeFunc("AutofuseTilingData", fused_schedule_result);
  EXPECT_NE(code.find("uint64_t ws_size = 0;"), std::string::npos);
  EXPECT_NE(code.find("const uint64_t workspace_size_symbol_0 = static_cast<uint64_t>("
                      "t.graph0_result0_g0_tiling_data.s0);"),
            std::string::npos);
  EXPECT_NE(code.find("Max(0, (2 * Max(Max(1, workspace_size_symbol_1), (workspace_size_symbol_0 * "
                      "workspace_size_symbol_1))))"),
            std::string::npos);
  EXPECT_NE(code.find("const uint64_t workspace_size_symbol_0 = static_cast<uint64_t>("
                      "t.graph0_result0_g1_tiling_data.s0);"),
            std::string::npos);
  EXPECT_NE(code.find("if (!CheckedWorkspaceAlign(ws_size, 512U, ws_size))"), std::string::npos);
}

TEST_F(TestCodegenTiling, MultiGroupWorkspaceValueTest) {
  ascir::ImplGraph graph0("test_graph0");
  auto s0 = graph0.CreateSizeVar(16);
  auto s1 = graph0.CreateSizeVar(32);

  auto z0 = graph0.CreateAxis("z0", s0);
  auto z1 = graph0.CreateAxis("z1", s1);

  af::ascir_op::Workspace workspace("workspace");
  graph0.AddNode(workspace);
  workspace.y.dtype = ge::DT_FLOAT16;

  af::ascir_op::Load load("load");
  graph0.AddNode(load);
  load.x = workspace.y;
  load.attr.sched.axis = {z0.id, z1.id};
  *load.y.axis = {z0.id, z1.id};
  *load.y.repeats = {s0, s1};
  *load.y.strides = {s1, af::ops::One};

  auto load_node = graph0.FindNode("load");
  auto workspace_node = graph0.FindNode("workspace");

  workspace_node->outputs[0].attr.dtype = ge::DT_FLOAT16;
  workspace_node->outputs[0].attr.mem.tensor_id = 0;

  load_node->outputs[0].attr.dtype = ge::DT_FLOAT16;
  load_node->outputs[0].attr.mem.tensor_id = 2;

  ascir::ImplGraph graph1("test_graph1");
  s0 = graph1.CreateSizeVar(5);
  s1 = graph1.CreateSizeVar(100);

  z0 = graph1.CreateAxis("z0", s0);
  z1 = graph1.CreateAxis("z1", s1);

  af::ascir_op::Workspace workspace1("workspace1");
  graph1.AddNode(workspace1);
  workspace1.y.dtype = ge::DT_FLOAT16;

  af::ascir_op::Load load1("load1");
  graph1.AddNode(load1);
  load1.x = workspace1.y;
  load1.attr.sched.axis = {z0.id, z1.id};
  *load1.y.axis = {z0.id, z1.id};
  *load1.y.repeats = {s0, s1};
  *load1.y.strides = {s1, af::ops::One};

  auto load1_node = graph1.FindNode("load1");
  auto workspace1_node = graph1.FindNode("workspace1");

  workspace1_node->outputs[0].attr.dtype = ge::DT_FLOAT16;
  workspace1_node->outputs[0].attr.mem.tensor_id = 1;

  load1_node->outputs[0].attr.dtype = ge::DT_FLOAT16;
  load1_node->outputs[0].attr.mem.tensor_id = 3;

  std::vector<ascir::ScheduledResult> schedule_results;
  ascir::ScheduledResult schedule_result;
  ascir::ScheduleGroup sch_groups0;
  ascir::ScheduleGroup sch_groups1;
  sch_groups0.impl_graphs = {graph0};
  sch_groups1.impl_graphs = {graph1};
  schedule_result.schedule_groups.push_back(sch_groups0);
  schedule_result.schedule_groups.push_back(sch_groups1);
  schedule_results.push_back(schedule_result);

  ascir::FusedScheduledResult fused_schedule_result;
  fused_schedule_result.workspace_nodes.push_back(workspace_node);
  fused_schedule_result.workspace_nodes.push_back(workspace1_node);
  fused_schedule_result.node_idx_to_scheduled_results.push_back(schedule_results);
  const auto code = this->GenGetWorkspaceSizeFunc("AutofuseTilingData", fused_schedule_result);
  EXPECT_NE(code.find("uint64_t ws_size = 0;"), std::string::npos);
  EXPECT_NE(code.find("if (!CheckedWorkspaceAdd(ws_size, 1024, ws_size))"), std::string::npos);
  EXPECT_NE(code.find("if (!CheckedWorkspaceAdd(ws_size, 1024, ws_size))"), std::string::npos);
  EXPECT_NE(code.find("if (!CheckedWorkspaceAlign(ws_size, 512U, ws_size))"), std::string::npos);
}

TEST_F(TestCodegenTiling, EmptyTensorKernel) {
  af::AscGraph graph("test_graph");
  auto s0 = graph.CreateSizeVar("s0");
  auto z0 = graph.CreateAxis("z0", af::ops::Zero);

  af::ascir_op::Data x_op("x", graph);
  x_op.ir_attr.SetIndex(0);
  af::ascir_op::Load load_op("load");
  af::ascir_op::Store store_op("store");
  af::ascir_op::Output y_op("y");
  y_op.ir_attr.SetIndex(0);
  graph.AddNode(load_op);
  graph.AddNode(store_op);
  graph.AddNode(y_op);

  load_op.x = x_op.y;
  load_op.y.dtype = ge::DT_FLOAT16;
  store_op.x = load_op.y;
  y_op.x = store_op.y;

  auto x = graph.FindNode("x");
  auto load = graph.FindNode("load");
  auto store = graph.FindNode("store");
  auto y = graph.FindNode("y");

  x->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeGlobal;
  x->outputs[0].attr.mem.tensor_id = 0;
  x->attr.api.unit = af::ComputeUnit::kUnitNone;
  y->attr.api.unit = af::ComputeUnit::kUnitNone;

  load->outputs[0].attr.axis = {z0.id};
  load->outputs[0].attr.vectorized_axis = {z0.id};
  load->outputs[0].attr.vectorized_strides = {af::ops::One};
  load->outputs[0].attr.repeats = {z0.size};
  load->outputs[0].attr.strides = {af::ops::One};
  load->outputs[0].attr.mem.position = af::Position::kPositionVecIn;
  load->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  load->outputs[0].attr.mem.tensor_id = 1;
  load->outputs[0].attr.que.id = 0;
  load->outputs[0].attr.mem.reuse_id = 0;
  load->outputs[0].attr.que.depth = 2;
  load->outputs[0].attr.que.buf_num = 2;
  load->outputs[0].attr.opt.merge_scope = af::kIdNone;

  store->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeGlobal;
  store->outputs[0].attr.mem.tensor_id = 2;
  store->outputs[0].attr.axis = {z0.id};
  store->outputs[0].attr.vectorized_axis = {z0.id};
  store->outputs[0].attr.vectorized_strides = {af::ops::One};
  store->outputs[0].attr.repeats = {z0.size};
  store->outputs[0].attr.strides = {af::ops::One};

  ::ascir::ScheduledResult schedule_result;
  schedule_result.schedule_groups.resize(1);
  for (auto &schedule_group : schedule_result.schedule_groups) {
    schedule_group.impl_graphs.emplace_back(graph);
  }
  std::vector<ascir::ScheduledResult> schedule_results;
  schedule_results.push_back(schedule_result);
  schedule_results.push_back(schedule_result);

  ascir::FusedScheduledResult fused_schedule_result;
  fused_schedule_result.fused_graph_name = af::AscendString(graph.GetName().c_str());
  fused_schedule_result.input_nodes.push_back(x);
  fused_schedule_result.output_nodes.push_back(y);
  fused_schedule_result.node_idx_to_scheduled_results.push_back(schedule_results);
  const std::map<std::string, std::string> shape_info;
  auto res = this->Generate(fused_schedule_result, shape_info, "", "0");
  std::string tiling_func_declare{"TilingFunc(gert::TilingSymbolEvalContext *context)\n{\n"};
  auto pos = res["tiling_def_and_tiling_const"].find(tiling_func_declare) + tiling_func_declare.size();
  std::string expect_str{
      "  context->SetBlockDim(1);\n  *context->GetWorkspaceSizes(1) = 0;\n  return ge::GRAPH_SUCCESS;\n"};
  std::string tiling_func_content = res["tiling_def_and_tiling_const"].substr(pos, expect_str.size());
  EXPECT_EQ(expect_str, tiling_func_content);
}

TEST_F(TestCodegenTiling, EmptyTensorInductorModeledPerfShouldNotReferenceAttTiling) {
  auto tiling_files = this->GenTilingCodeForInductor();
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  const size_t perf_func_pos = tiling_impl.find("static double EvaluateModeledPerf");
  ASSERT_NE(perf_func_pos, std::string::npos);
  const size_t topn_func_pos = tiling_impl.find("extern \"C\" int64_t GenerateTopnSolutions", perf_func_pos);
  ASSERT_NE(topn_func_pos, std::string::npos);
  const std::string perf_func = tiling_impl.substr(perf_func_pos, topn_func_pos - perf_func_pos);

  EXPECT_NE(perf_func.find("return DBL_MAX;"), std::string::npos);
  EXPECT_EQ(perf_func.find("optiling::GetPerf"), std::string::npos);
  EXPECT_EQ(perf_func.find("AscGraph"), std::string::npos);

  EXPECT_EQ(tiling_impl.find("TemplateSemanticInfo"), std::string::npos);
  EXPECT_EQ(tiling_impl.find("GetTemplateSemanticInfos"), std::string::npos);
  EXPECT_EQ(tiling_impl.find("GetTilingCore(default_tiling, -1)"), std::string::npos);
  EXPECT_EQ(tiling_impl.find("EmitFinalTilingByCase"), std::string::npos);
  EXPECT_EQ(tiling_impl.find("ShouldEmitFinalTiling()"), std::string::npos);
}

TEST_F(TestCodegenTiling, TestGenDfxInputSymbolInfo) {
  std::map<std::string, std::string> shape_info;
  shape_info["s0"] = R"([&]() -> int64_t {
    const auto *tensor = context->GetInputTensor(0);
    if (tensor == nullptr) {
      return -1;
    }
    return tensor->GetOriginShape().GetDim(0);
  }())";
  shape_info["s1"] = R"([&]() -> int64_t {
    const auto *tensor = context->GetInputTensor(0);
    if (tensor == nullptr) {
      return -1;
    }
    return tensor->GetOriginShape().GetDim(1);
  }())";
  shape_info["s2"] = R"([&]() -> int64_t {
    const auto *tensor = context->GetInputTensor(1);
    if (tensor == nullptr) {
      return -1;
    }
    return tensor->GetOriginShape().GetDim(0);
  }())";

  ascir::FusedScheduledResult fused_schedule_result;
  std::vector<af::Expression> origin_vars{af::Symbol("s0"), af::Symbol("s1"), af::Symbol("s2")};
  fused_schedule_result.origin_vars = origin_vars;
  auto gen_func = this->GenDfxInputSymbolInfo(fused_schedule_result, shape_info);
  auto expect_func =
      R"(extern "C" ge::graphStatus DfxInputSymbolInfo(gert::TilingSymbolEvalContext *context, char *out_symbol_info, size_t size)
{
  if (out_symbol_info == nullptr || size == 0) {
    return ge::GRAPH_SUCCESS;
  }
  std::string symbol_info;
  auto s0 = [&]() -> int64_t {
    const auto *tensor = context->GetInputTensor(0);
    if (tensor == nullptr) {
      return -1;
    }
    return tensor->GetOriginShape().GetDim(0);
  }();
  symbol_info += ("s0: " + std::to_string(s0));

  auto s1 = [&]() -> int64_t {
    const auto *tensor = context->GetInputTensor(0);
    if (tensor == nullptr) {
      return -1;
    }
    return tensor->GetOriginShape().GetDim(1);
  }();
  symbol_info += (", s1: " + std::to_string(s1));

  auto s2 = [&]() -> int64_t {
    const auto *tensor = context->GetInputTensor(1);
    if (tensor == nullptr) {
      return -1;
    }
    return tensor->GetOriginShape().GetDim(0);
  }();
  symbol_info += (", s2: " + std::to_string(s2));


  if (symbol_info.empty()) {
    out_symbol_info[0] = '\0';
    return ge::GRAPH_SUCCESS;
  }
  symbol_info += ".";
  if (strncpy_s(out_symbol_info, size, symbol_info.c_str(), std::min(symbol_info.size(), size - 1)) != 0) {
    return ge::GRAPH_FAILED;
  }
  return ge::GRAPH_SUCCESS;
}
)";
  EXPECT_EQ(gen_func, expect_func);
}

/*
 * Codegen FindBestTilingKey测试
 * 1、单graph，单result单group
 * 2、多graph，仅在inductor场景下有，本轮暂不支持
 * 3、单graph，多result组合场景
 *    result1：单group，单graph
 *    result2：单group，多graph
 *    result3：多group场景组合
 *             group1：单graph
 *             group2：多graph
 * 4、enable_group_parallel场景， 不支持生成
 */

TEST_F(TestCodegenTiling, TestGenFindBestTilingKeyFuncFor1Group) {
  af::AscGraph graph1("graph1");
  af::ascir_op::Workspace workspace("workspace");
  graph1.AddNode(workspace);

  af::AscGraph graph2("graph2");
  af::AscGraph graph3("graph3");

  ascir::ScheduleGroup schedule_group;
  schedule_group.impl_graphs.push_back(graph1);
  schedule_group.impl_graphs.push_back(graph2);
  schedule_group.impl_graphs.push_back(graph3);

  ascir::ScheduledResult schedule_result;
  schedule_result.schedule_groups.push_back(schedule_group);

  ascir::FusedScheduledResult fused_schedule_result;
  std::vector<ascir::ScheduledResult> graph0_results = {schedule_result};
  fused_schedule_result.node_idx_to_scheduled_results.emplace_back(std::move(graph0_results));

  const std::map<std::string, std::string> shape_info;
  auto res = this->Generate(fused_schedule_result, shape_info, "", "0");

  std::string expect = R"(extern "C" int64_t FindBestTilingKey(AutofuseTilingData &t)
{
  if (t.tiling_key == 0) {
    return 0;
  } else if (t.tiling_key == 1) {
    return 1;
  } else if (t.tiling_key == 2) {
    return 2;
  }
  return -1;
}
)";
  auto pos = res["tiling_def_and_tiling_const"].find("extern \"C\" int64_t FindBestTilingKey(AutofuseTilingData &t)");
  auto func = res["tiling_def_and_tiling_const"].substr(pos, expect.size());
  ASSERT_EQ(func, expect);
}

constexpr char kExpectedMultiResultFindBestTilingKey[] = R"(extern "C" int64_t FindBestTilingKey(AutofuseTilingData &t)
{
  if (t.graph0_tiling_key == 0) {
    int64_t local_tiling_key = 0;
    if (t.graph0_result0_g0_tiling_data.tiling_key >= 1) {
      return -1;
    }
    local_tiling_key = local_tiling_key * 1 + t.graph0_result0_g0_tiling_data.tiling_key;
    return 0 + local_tiling_key;
  }  else if (t.graph0_tiling_key == 1) {
    int64_t local_tiling_key = 0;
    if (t.graph0_result1_g0_tiling_data.tiling_key >= 2) {
      return -1;
    }
    local_tiling_key = local_tiling_key * 2 + t.graph0_result1_g0_tiling_data.tiling_key;
    return 1 + local_tiling_key;
  }  else if (t.graph0_tiling_key == 2) {
    int64_t local_tiling_key = 0;
    if (t.graph0_result2_g0_tiling_data.tiling_key >= 1) {
      return -1;
    }
    local_tiling_key = local_tiling_key * 1 + t.graph0_result2_g0_tiling_data.tiling_key;
    if (t.graph0_result2_g1_tiling_data.tiling_key >= 2) {
      return -1;
    }
    local_tiling_key = local_tiling_key * 2 + t.graph0_result2_g1_tiling_data.tiling_key;
    return 3 + local_tiling_key;
  }
  return -1;
}
)";

TEST_F(TestCodegenTiling, TestGenFindBestTilingKeyFuncForMultiResult) {
  af::AscGraph graph1("graph1");
  af::AscGraph graph2("graph2");

  ascir::ScheduleGroup schedule_group1;
  schedule_group1.impl_graphs.push_back(graph1);

  ascir::ScheduleGroup schedule_group2;
  schedule_group2.impl_graphs.push_back(graph1);
  schedule_group2.impl_graphs.push_back(graph2);

  // 单group，单graph
  ascir::ScheduledResult schedule_result1;
  schedule_result1.schedule_groups.push_back(schedule_group1);

  // 单group，多graph
  ascir::ScheduledResult schedule_result2;
  schedule_result2.schedule_groups.push_back(schedule_group2);

  // 多group
  // group1单graph
  // group2多graph
  ascir::ScheduledResult schedule_result3;
  schedule_result3.schedule_groups.push_back(schedule_group1);
  schedule_result3.schedule_groups.push_back(schedule_group2);

  ascir::FusedScheduledResult fused_schedule_result;
  std::vector<ascir::ScheduledResult> graph0_results = {schedule_result1, schedule_result2, schedule_result3};
  fused_schedule_result.node_idx_to_scheduled_results.emplace_back(std::move(graph0_results));

  const std::map<std::string, std::string> shape_info;
  auto res = this->Generate(fused_schedule_result, shape_info, "", "0");

  const std::string expect = kExpectedMultiResultFindBestTilingKey;
  auto pos = res["tiling_def_and_tiling_const"].find("extern \"C\" int64_t FindBestTilingKey(AutofuseTilingData &t)");
  auto func = res["tiling_def_and_tiling_const"].substr(pos, expect.size());
  ASSERT_EQ(func, expect);
}

TEST_F(TestCodegenTiling, TestGenFindBestTilingKeyFuncForManyGroupsShouldBeLinear) {
  af::AscGraph graph1("graph1");
  af::AscGraph graph2("graph2");
  af::AscGraph graph3("graph3");
  ascir::ScheduleGroup schedule_group;
  schedule_group.impl_graphs = {graph1, graph2, graph3};

  ascir::ScheduledResult schedule_result;
  for (size_t i = 0; i < 8U; ++i) {
    schedule_result.schedule_groups.push_back(schedule_group);
  }
  ascir::FusedScheduledResult fused_schedule_result;
  fused_schedule_result.node_idx_to_scheduled_results = {{schedule_result}};

  const std::map<std::string, std::string> shape_info;
  const auto res = this->Generate(fused_schedule_result, shape_info, "", "0");
  const auto &source = res.at("tiling_def_and_tiling_const");
  const auto begin = source.find("extern \"C\" int64_t FindBestTilingKey(AutofuseTilingData &t)");
  const std::string end_marker = "\n  return -1;\n}\n";
  ASSERT_NE(begin, std::string::npos);
  const auto end = source.find(end_marker, begin);
  ASSERT_NE(end, std::string::npos);
  const auto func = source.substr(begin, end + end_marker.size() - begin);

  EXPECT_LT(func.size(), 4096U);
  EXPECT_NE(func.find("int64_t local_tiling_key = 0;"), std::string::npos);
  EXPECT_NE(func.find("if (t.graph0_result0_g0_tiling_data.tiling_key >= 3)"), std::string::npos);
  EXPECT_NE(func.find("local_tiling_key = local_tiling_key * 3 + t.graph0_result0_g0_tiling_data.tiling_key;"),
            std::string::npos);
  EXPECT_NE(func.find("local_tiling_key = local_tiling_key * 3 + t.graph0_result0_g7_tiling_data.tiling_key;"),
            std::string::npos);
  EXPECT_NE(func.find("return 0 + local_tiling_key;"), std::string::npos);
  EXPECT_NE(this->GenGetTilingKeyCount(fused_schedule_result).find("return 6561;"), std::string::npos);
}

TEST_F(TestCodegenTiling, LargeTilingKeyShouldLogComponentKeysOnHost) {
  const auto count_logs = [](const std::string &source) {
    const std::string marker = "AllKernel Lookup end: tilingKey=";
    size_t count = 0U;
    size_t pos = 0U;
    while ((pos = source.find(marker, pos)) != std::string::npos) {
      ++count;
      pos += marker.size();
    }
    return count;
  };

  const auto multi = GenTilingKeyCountResult({{10U, 10U, 10U, 10U}}, af::Symbol(1));
  ASSERT_FALSE(ascgen_utils::IsTilingKeyCountWithinLimit(multi));
  const auto multi_files = this->Generate(multi, {}, "", "0");
  const auto &multi_source = multi_files.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_EQ(count_logs(multi_source), 1U);
  EXPECT_NE(multi_source.find("result=0, group_impls=[g0_%u, g1_%u, g2_%u, g3_%u]"), std::string::npos);
  EXPECT_NE(multi_source.find("tiling_data->graph0_result0_g0_tiling_data.tiling_key"), std::string::npos);
  EXPECT_NE(multi_source.find("tiling_data->graph0_result0_g3_tiling_data.tiling_key"), std::string::npos);

  const auto single = GenTilingKeyCountResult({{600U}}, af::Symbol(1));
  ASSERT_FALSE(ascgen_utils::IsTilingKeyCountWithinLimit(single));
  const auto single_files = this->Generate(single, {}, "", "0");
  const auto &single_source = single_files.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_EQ(count_logs(single_source), 1U);
  EXPECT_NE(single_source.find("result=0, group_impls=[g0_%u]"), std::string::npos);
  EXPECT_NE(single_source.find("tiling_data->tiling_key"), std::string::npos);

  const auto small = GenTilingKeyCountResult({{3U}}, af::Symbol(1));
  ASSERT_TRUE(ascgen_utils::IsTilingKeyCountWithinLimit(small));
  const auto small_files = this->Generate(small, {}, "", "0");
  const auto &small_source = small_files.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_EQ(count_logs(small_source), 0U);
}

TEST_F(TestCodegenTiling, LargeTilingKeyDynamicShouldUseDefaultLaunchTilingKey) {
  const auto count_logs = [](const std::string &source) {
    const std::string marker = "AllKernel Lookup end: tilingKey=";
    size_t count = 0U;
    size_t pos = 0U;
    while ((pos = source.find(marker, pos)) != std::string::npos) {
      ++count;
      pos += marker.size();
    }
    return count;
  };

  auto multi = GenTilingKeyCountResult({{10U, 10U, 10U, 10U}}, af::Symbol(1));
  multi.origin_vars = {af::Symbol("dyn0")};
  ASSERT_FALSE(ascgen_utils::IsTilingKeyCountWithinLimit(multi));
  ASSERT_FALSE(ascgen_utils::IsFrontendStaticSchedResult(multi));

  const auto files = this->Generate(multi, {}, "", "0");
  const auto &source = files.at(codegen::kTilingDefAndConstIdentify);
  // 动态超限时设备侧回落parse分发，二进制仅注册默认key 0，host不得下发真实key
  EXPECT_EQ(source.find("context->SetTilingKey(static_cast<uint64_t>(tiling_key))"), std::string::npos);
  EXPECT_NE(source.find("context->SetTilingKey(0U)"), std::string::npos);
  EXPECT_EQ(count_logs(source), 1U);
}

TEST_F(TestCodegenTiling, WithinLimitDynamicShouldUseComputedLaunchTilingKey) {
  auto small = GenTilingKeyCountResult({{3U}}, af::Symbol(1));
  small.origin_vars = {af::Symbol("dyn0")};
  ASSERT_TRUE(ascgen_utils::IsTilingKeyCountWithinLimit(small));
  ASSERT_FALSE(ascgen_utils::IsFrontendStaticSchedResult(small));

  const auto files = this->Generate(small, {}, "", "0");
  const auto &source = files.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_NE(source.find("context->SetTilingKey(static_cast<uint64_t>(tiling_key))"), std::string::npos);
  EXPECT_EQ(source.find("context->SetTilingKey(0U)"), std::string::npos);
}

TEST_F(TestCodegenTiling, StaticOverLimitShouldUseComputedLaunchTilingKey) {
  const auto multi = GenTilingKeyCountResult({{10U, 10U, 10U, 10U}}, af::Symbol(1));
  ASSERT_FALSE(ascgen_utils::IsTilingKeyCountWithinLimit(multi));
  ASSERT_TRUE(ascgen_utils::IsFrontendStaticSchedResult(multi));

  const auto files = this->Generate(multi, {}, "", "0");
  const auto &source = files.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_NE(source.find("context->SetTilingKey(static_cast<uint64_t>(tiling_key))"), std::string::npos);
  EXPECT_EQ(source.find("context->SetTilingKey(0U)"), std::string::npos);
}

TEST_F(TestCodegenTiling, LargeTilingKeyComponentLogShouldSkipEmptyGroupResult) {
  const auto count_logs = [](const std::string &source) {
    const std::string marker = "AllKernel Lookup end: tilingKey=";
    size_t count = 0U;
    size_t pos = 0U;
    while ((pos = source.find(marker, pos)) != std::string::npos) {
      ++count;
      pos += marker.size();
    }
    return count;
  };

  const auto middle_empty = GenTilingKeyCountResult({{20U, 20U}, {0U}, {20U, 20U}}, af::Symbol(1));
  ASSERT_FALSE(ascgen_utils::IsTilingKeyCountWithinLimit(middle_empty));
  const auto middle_files = this->Generate(middle_empty, {}, "", "0");
  const auto &middle_source = middle_files.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_EQ(count_logs(middle_source), 2U);
  EXPECT_NE(middle_source.find("  if (tiling_data->graph0_tiling_key == 0)"), std::string::npos);
  EXPECT_NE(middle_source.find("  else if (tiling_data->graph0_tiling_key == 2)"), std::string::npos);
  EXPECT_EQ(middle_source.find("tiling_data->graph0_tiling_key == 1"), std::string::npos);
  EXPECT_NE(middle_source.find("result=2, group_impls=[g0_%u, g1_%u]"), std::string::npos);
  EXPECT_EQ(middle_source.find("result=1, group_impls"), std::string::npos);

  const auto first_empty = GenTilingKeyCountResult({{0U}, {30U, 30U}}, af::Symbol(1));
  ASSERT_FALSE(ascgen_utils::IsTilingKeyCountWithinLimit(first_empty));
  const auto first_files = this->Generate(first_empty, {}, "", "0");
  const auto &first_source = first_files.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_EQ(count_logs(first_source), 1U);
  EXPECT_NE(first_source.find("  if (tiling_data->graph0_tiling_key == 1)"), std::string::npos);
  EXPECT_EQ(first_source.find("  else if (tiling_data->graph0_tiling_key == 1)"), std::string::npos);
  EXPECT_NE(first_source.find("result=1, group_impls=[g0_%u, g1_%u]"), std::string::npos);
}

TEST_F(TestCodegenTiling, PgoTilingKeyCountShouldRespectLimitAndEmptyGroup) {
  enable_autofuse_pgo_ = true;

  EXPECT_FALSE(ShouldFallbackPgo(GenTilingKeyCountResult({{10U, 10U, 10U, 10U}})));
  EXPECT_TRUE(ShouldFallbackPgo(GenTilingKeyCountResult({{10U, 10U, 10U, 11U}})));
  EXPECT_TRUE(ShouldFallbackPgo(GenTilingKeyCountResult({{10U, 10U, 10U, 10U}, {1U}})));
  EXPECT_FALSE(ShouldFallbackPgo(GenTilingKeyCountResult({{11U, 10U, 10U, 10U, 0U}})));
  EXPECT_TRUE(ShouldFallbackPgo(GenTilingKeyCountResult({{10U, 10U, 10U, 10U}, {}})));
  const auto empty_group = GenTilingKeyCountResult({{0U, 1U}});
  EXPECT_EQ(GenFindBestTilingKeyFunc(empty_group, "AutofuseTilingData").find("local_tiling_key"), std::string::npos);
}

TEST_F(TestCodegenTiling, PgoTilingKeyCountOverflowShouldFallbackTfAndPgoRunner) {
  enable_autofuse_pgo_ = true;
  const auto fused_schedule_result = GenTilingKeyCountResult({{10U, 10U, 10U, 11U}});
  const auto files = Generate(fused_schedule_result, {}, "/tmp", "10");
  const auto &entry = files.at(codegen::kTilingDefAndConstIdentify);

  EXPECT_EQ(entry.find("#include \"autofuse_tiling_func_pgo.h\""), std::string::npos);
  EXPECT_NE(entry.find("extern \"C\" int64_t FindBestTilingKey"), std::string::npos);
  const auto pgo_source = GenerateForPgo(fused_schedule_result, "/tmp");
  EXPECT_EQ(pgo_source, "int main() { return 1; }\n");
  EXPECT_EQ(pgo_source.find("PGOGetProfiling"), std::string::npos);
}

TEST_F(TestCodegenTiling, PgoTilingKeyCountOverflowShouldFallbackInductor) {
  ScopedAutofusePgoFlag pgo_flag(true);
  auto fused_schedule_result = GenTilingKeyCountResult({{10U, 10U, 10U, 11U}});
  codegen::Codegen codegen(codegen::CodegenOptions{});
  codegen::CodegenResult result;

  ASSERT_EQ(codegen.GenerateForInductor(fused_schedule_result, result), af::SUCCESS);
  EXPECT_EQ(result.tiling.find("AUTOFUSE_SPLIT_FILE_BEGIN: PgoRunner"), std::string::npos);
  EXPECT_NE(result.tiling.find("Topn selector helpers: default-first"), std::string::npos);
}

TEST_F(TestCodegenTiling, PgoTilingKeyCountShouldRespectInt64Capacity) {
  const auto representable = GenTilingKeyCountResult({std::vector<size_t>(63U, 2U)});
  auto unrepresentable = representable;
  unrepresentable.node_idx_to_scheduled_results[0][0].schedule_groups.push_back(
      representable.node_idx_to_scheduled_results[0][0].schedule_groups[0]);

  const auto representable_func = GenFindBestTilingKeyFunc(representable, "AutofuseTilingData");
  const auto unrepresentable_func = GenFindBestTilingKeyFunc(unrepresentable, "AutofuseTilingData");
  EXPECT_NE(representable_func.find("graph0_result0_g62_tiling_data.tiling_key"), std::string::npos);
  EXPECT_NE(GenGetTilingKeyCount(representable).find("return 9223372036854775808ULL;"), std::string::npos);
  EXPECT_NE(GenGetTilingKeyCount(unrepresentable).find("return 18446744073709551615ULL;"), std::string::npos);
  EXPECT_EQ(unrepresentable_func, R"(extern "C" int64_t FindBestTilingKey(AutofuseTilingData &t)
{
  return -1;
}
)");
}

TEST_F(TestCodegenTiling, TestGenFindBestTilingKeyFuncForEnableParallel) {
  af::AscGraph graph1("graph1");
  af::AscGraph graph2("graph2");

  ascir::ScheduleGroup schedule_group1;
  schedule_group1.impl_graphs.push_back(graph1);

  ascir::ScheduleGroup schedule_group2;
  schedule_group2.impl_graphs.push_back(graph1);
  schedule_group2.impl_graphs.push_back(graph2);

  // 单group，单graph
  ascir::ScheduledResult schedule_result1;
  schedule_result1.schedule_groups.push_back(schedule_group1);

  // 单group，多graph
  ascir::ScheduledResult schedule_result2;
  schedule_result2.schedule_groups.push_back(schedule_group2);

  // 多group
  // group1单graph
  // group2多graph
  ascir::ScheduledResult schedule_result3;
  schedule_result3.enable_group_parallel = true;
  schedule_result3.schedule_groups.push_back(schedule_group1);
  schedule_result3.schedule_groups.push_back(schedule_group2);

  ascir::FusedScheduledResult fused_schedule_result;
  std::vector<ascir::ScheduledResult> graph0_results = {schedule_result1, schedule_result2, schedule_result3};
  fused_schedule_result.node_idx_to_scheduled_results.emplace_back(std::move(graph0_results));

  const std::map<std::string, std::string> shape_info;
  auto res = this->Generate(fused_schedule_result, shape_info, "", "0");

  auto pos = res["tiling_def_and_tiling_const"].find("extern \"C\" int64_t FindBestTilingKey(AutofuseTilingData &t)");
  ASSERT_EQ(pos, std::string::npos);
}

TEST_F(TestCodegenTiling, TestGenExternTilingFunc) {
  ge::PlatformContext::GetInstance().Reset();
  auto stub_v2 = std::make_shared<ge::RuntimeStubV2Common>();
  ge::RuntimeStub::SetInstance(stub_v2);
  af::AscGraph graph1("graph1");
  af::AscGraph graph2("graph2");

  ascir::ScheduleGroup schedule_group1;
  schedule_group1.impl_graphs.push_back(graph1);

  ascir::ScheduleGroup schedule_group2;
  schedule_group2.impl_graphs.push_back(graph1);
  schedule_group2.impl_graphs.push_back(graph2);

  // 单group，单graph
  ascir::ScheduledResult schedule_result1;
  schedule_result1.schedule_groups.push_back(schedule_group1);

  // 单group，多graph
  ascir::ScheduledResult schedule_result2;
  schedule_result2.schedule_groups.push_back(schedule_group2);

  // 多group
  // group1单graph
  // group2多graph
  ascir::ScheduledResult schedule_result3;
  schedule_result3.enable_group_parallel = true;
  schedule_result3.schedule_groups.push_back(schedule_group1);
  schedule_result3.schedule_groups.push_back(schedule_group2);

  ascir::FusedScheduledResult fused_schedule_result;
  std::vector<ascir::ScheduledResult> graph0_results = {schedule_result1, schedule_result2, schedule_result3};
  fused_schedule_result.node_idx_to_scheduled_results.emplace_back(std::move(graph0_results));

  const std::map<std::string, std::string> shape_info;
  auto res = this->Generate(fused_schedule_result, shape_info, "", "0");

  EXPECT_EQ(res.at("tiling_def_and_tiling_const").find("CUBE_WORKSPACE_SIZE"), std::string::npos);

  auto pos = res["tiling_def_and_tiling_const"].find("extern \"C\" int64_t FindBestTilingKey(AutofuseTilingData &t)");
  ASSERT_EQ(pos, std::string::npos);
  ge::RuntimeStub::Reset();
  ge::PlatformContext::GetInstance().Reset();
}

TEST_F(TestCodegenTiling, TestPGOSearchTensorMallocDef) {
  af::AscGraph graph("test_graph");
  auto s0 = graph.CreateSizeVar("s0");
  auto z0 = graph.CreateAxis("z0", af::ops::One);

  af::ascir_op::Data x_op("x", graph);
  x_op.ir_attr.SetIndex(0);
  af::ascir_op::Load load_op("load");
  af::ascir_op::Store store_op("store");
  af::ascir_op::Output y_op("y");
  y_op.ir_attr.SetIndex(0);
  graph.AddNode(load_op);
  graph.AddNode(store_op);
  graph.AddNode(y_op);

  load_op.x = x_op.y;
  load_op.y.dtype = ge::DT_FLOAT16;
  store_op.x = load_op.y;
  y_op.x = store_op.y;

  auto x = graph.FindNode("x");
  auto load = graph.FindNode("load");
  auto store = graph.FindNode("store");
  auto y = graph.FindNode("y");

  x->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeGlobal;
  x->outputs[0].attr.mem.tensor_id = 0;
  x->attr.api.unit = af::ComputeUnit::kUnitNone;
  y->attr.api.unit = af::ComputeUnit::kUnitNone;

  load->outputs[0].attr.axis = {z0.id};
  load->outputs[0].attr.vectorized_axis = {z0.id};
  load->outputs[0].attr.vectorized_strides = {af::ops::One};
  load->outputs[0].attr.repeats = {z0.size};
  load->outputs[0].attr.strides = {af::ops::One};
  load->outputs[0].attr.mem.position = af::Position::kPositionVecIn;
  load->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  load->outputs[0].attr.mem.tensor_id = 1;
  load->outputs[0].attr.que.id = 0;
  load->outputs[0].attr.mem.reuse_id = 0;
  load->outputs[0].attr.que.depth = 2;
  load->outputs[0].attr.que.buf_num = 2;
  load->outputs[0].attr.opt.merge_scope = af::kIdNone;

  store->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeGlobal;
  store->outputs[0].attr.mem.tensor_id = 2;
  store->outputs[0].attr.axis = {z0.id};
  store->outputs[0].attr.vectorized_axis = {z0.id};
  store->outputs[0].attr.vectorized_strides = {af::ops::One};
  store->outputs[0].attr.repeats = {z0.size};
  store->outputs[0].attr.strides = {af::ops::One};

  y->inputs[0].attr.repeats = {z0.size};
  y->inputs[0].attr.strides = {af::ops::One};
  y->inputs[0].attr.dtype = ge::DT_FLOAT16;

  ::ascir::ScheduledResult schedule_result;
  schedule_result.schedule_groups.resize(1);
  for (auto &schedule_group : schedule_result.schedule_groups) {
    schedule_group.impl_graphs.emplace_back(graph);
  }
  std::vector<ascir::ScheduledResult> schedule_results;
  schedule_results.push_back(schedule_result);
  schedule_results.push_back(schedule_result);

  ascir::FusedScheduledResult fused_schedule_result;
  fused_schedule_result.fused_graph_name = af::AscendString(graph.GetName().c_str());
  fused_schedule_result.input_nodes.push_back(x);
  fused_schedule_result.output_nodes.push_back(y);
  fused_schedule_result.node_idx_to_scheduled_results.push_back(schedule_results);

  std::string mallocdef = this->PGOSearchTensorMallocDef(fused_schedule_result);
  const std::string expect = R"(  size_t input0_size = 2;
  ret = aclrtMalloc(&input0, input0_size, ACL_MEM_MALLOC_HUGE_FIRST);
  if (ret != ACL_SUCCESS) {
    DLOGE("aclrtMalloc input0 failed. ERROR: %d", ret);
    return FAILED;
  }
  size_t output0_size = 2;
  ret = aclrtMalloc(&output0, output0_size, ACL_MEM_MALLOC_HUGE_FIRST);
  if (ret != ACL_SUCCESS) {
    DLOGE("aclrtMalloc output0 failed. ERROR: %d", ret);
    return FAILED;
  }
)";
  ASSERT_EQ(mallocdef, expect);
}

TEST_F(TestCodegenTiling, TestPGOSearchTensorMallocDefUsesLargestCandidateOutput) {
  af::AscGraph small_graph("small_graph");
  af::ascir_op::Store small_store_op("small_store");
  small_store_op.ir_attr.SetOffset(af::ops::Zero);
  af::ascir_op::Output small_output_op("small_output");
  small_output_op.ir_attr.SetIndex(0);
  small_graph.AddNode(small_store_op);
  small_graph.AddNode(small_output_op);
  small_output_op.x = small_store_op.y;
  auto small_output = small_graph.FindNode("small_output");
  small_output->inputs[0].attr.repeats = {af::ops::One};
  small_output->inputs[0].attr.strides = {af::ops::One};
  small_output->inputs[0].attr.dtype = ge::DT_FLOAT16;

  af::AscGraph large_graph("large_graph");
  af::ascir_op::Store large_store_op("large_store");
  large_store_op.ir_attr.SetOffset(af::Expression::Parse("12288"));
  af::ascir_op::Output large_output_op("large_output");
  large_output_op.ir_attr.SetIndex(0);
  large_graph.AddNode(large_store_op);
  large_graph.AddNode(large_output_op);
  large_output_op.x = large_store_op.y;
  auto large_output = large_graph.FindNode("large_output");
  large_output->inputs[0].attr.repeats = {af::Expression::Parse("4096")};
  large_output->inputs[0].attr.strides = {af::ops::One};
  large_output->inputs[0].attr.dtype = ge::DT_FLOAT16;

  ascir::ScheduledResult schedule_result;
  schedule_result.schedule_groups.resize(1);
  schedule_result.schedule_groups[0].impl_graphs = {small_graph, large_graph};

  ascir::FusedScheduledResult fused_schedule_result;
  fused_schedule_result.output_nodes.push_back(small_output);
  fused_schedule_result.node_idx_to_scheduled_results.push_back({schedule_result});

  const std::string malloc_def = this->PGOSearchTensorMallocDef(fused_schedule_result);
  EXPECT_NE(malloc_def.find("  size_t output0_size = 2;\n"), std::string::npos);
  EXPECT_NE(malloc_def.find("  output0_size = std::max(output0_size, static_cast<size_t>(32768));\n"),
            std::string::npos);
}

TEST_F(TestCodegenTiling, TestPGOSearchTensorMallocDefUsesLargestCandidateInput) {
  af::AscGraph small_graph("small_graph");
  af::ascir_op::Data small_input_op("small_input", small_graph);
  small_input_op.ir_attr.SetIndex(0);
  af::ascir_op::Load small_load_op("small_load");
  small_load_op.ir_attr.SetOffset(af::ops::Zero);
  small_graph.AddNode(small_load_op);
  small_load_op.x = small_input_op.y;
  auto small_input = small_graph.FindNode("small_input");
  auto small_load = small_graph.FindNode("small_load");
  small_load->outputs[0].attr.repeats = {af::ops::One};
  small_load->outputs[0].attr.strides = {af::ops::One};
  small_load->outputs[0].attr.dtype = ge::DT_FLOAT16;

  af::AscGraph large_graph("large_graph");
  af::ascir_op::Data large_input_op("large_input", large_graph);
  large_input_op.ir_attr.SetIndex(0);
  af::ascir_op::Load large_load_op("large_load");
  large_load_op.ir_attr.SetOffset(af::Expression::Parse("12288"));
  large_graph.AddNode(large_load_op);
  large_load_op.x = large_input_op.y;
  auto large_load = large_graph.FindNode("large_load");
  large_load->outputs[0].attr.repeats = {af::Expression::Parse("4096")};
  large_load->outputs[0].attr.strides = {af::ops::One};
  large_load->outputs[0].attr.dtype = ge::DT_FLOAT16;

  ascir::ScheduledResult schedule_result;
  schedule_result.schedule_groups.resize(1);
  schedule_result.schedule_groups[0].impl_graphs = {small_graph, large_graph};

  ascir::FusedScheduledResult fused_schedule_result;
  fused_schedule_result.input_nodes.push_back(small_input);
  fused_schedule_result.node_idx_to_scheduled_results.push_back({schedule_result});

  const std::string malloc_def = this->PGOSearchTensorMallocDef(fused_schedule_result);
  EXPECT_NE(malloc_def.find("  size_t input0_size = 2;\n"), std::string::npos);
  EXPECT_NE(malloc_def.find("  input0_size = std::max(input0_size, static_cast<size_t>(32768));\n"), std::string::npos);
}

TEST_F(TestCodegenTiling, TestPGOSearchTensorMallocDefRejectsSymbolicCandidateSize) {
  af::AscGraph fallback_graph("fallback_graph");
  af::ascir_op::Store fallback_store_op("fallback_store");
  af::ascir_op::Output fallback_output_op("fallback_output");
  fallback_output_op.ir_attr.SetIndex(0);
  fallback_graph.AddNode(fallback_store_op);
  fallback_graph.AddNode(fallback_output_op);
  fallback_output_op.x = fallback_store_op.y;
  auto fallback_output = fallback_graph.FindNode("fallback_output");
  fallback_output->inputs[0].attr.repeats = {af::Expression::Parse("1024")};
  fallback_output->inputs[0].attr.strides = {af::ops::One};
  fallback_output->inputs[0].attr.dtype = ge::DT_FLOAT16;

  af::AscGraph graph("symbolic_graph");
  af::ascir_op::Store store_op("store");
  store_op.ir_attr.SetOffset(af::Expression::Parse("A_org_size"));
  af::ascir_op::Output output_op("output");
  output_op.ir_attr.SetIndex(0);
  graph.AddNode(store_op);
  graph.AddNode(output_op);
  output_op.x = store_op.y;
  auto output = graph.FindNode("output");
  output->inputs[0].attr.repeats = {af::Expression::Parse("A_org_size")};
  output->inputs[0].attr.strides = {af::ops::One};
  output->inputs[0].attr.dtype = ge::DT_FLOAT16;

  ascir::ScheduledResult schedule_result;
  schedule_result.schedule_groups.resize(1);
  schedule_result.schedule_groups[0].impl_graphs = {graph};
  ascir::FusedScheduledResult fused_schedule_result;
  fused_schedule_result.output_nodes.push_back(fallback_output);
  fused_schedule_result.node_idx_to_scheduled_results.push_back({schedule_result});

  const std::string malloc_def = this->PGOSearchTensorMallocDef(fused_schedule_result);
  EXPECT_NE(malloc_def.find("Invalid or symbolic PGO output0 memory size"), std::string::npos);
  EXPECT_NE(malloc_def.find("return FAILED;"), std::string::npos);
  EXPECT_EQ(malloc_def.find("A_org_size"), std::string::npos);
}

TEST_F(TestCodegenTiling, TestPGOSearchTensorMallocDefResolvesReducePhase2OutputSize) {
  af::AscGraph fallback_graph("fallback_graph");
  af::ascir_op::Store fallback_store_op("fallback_store");
  af::ascir_op::Output fallback_output_op("fallback_output");
  fallback_output_op.ir_attr.SetIndex(0);
  fallback_graph.AddNode(fallback_store_op);
  fallback_graph.AddNode(fallback_output_op);
  fallback_output_op.x = fallback_store_op.y;
  auto fallback_output = fallback_graph.FindNode("fallback_output");
  fallback_output->inputs[0].attr.repeats = {af::Expression::Parse("24")};
  fallback_output->inputs[0].attr.strides = {af::ops::One};
  fallback_output->inputs[0].attr.dtype = ge::DT_FLOAT16;

  af::AscGraph phase1_graph("phase1_graph");
  af::AscGraph phase2_graph("phase2_graph");
  const auto a_org_size = phase2_graph.CreateSizeVar("A_org_size");
  af::ascir_op::Store phase2_store_op("phase2_store");
  phase2_store_op.ir_attr.SetOffset(af::ops::Zero);
  af::ascir_op::Output phase2_output_op("phase2_output");
  phase2_output_op.ir_attr.SetIndex(0);
  phase2_graph.AddNode(phase2_store_op);
  phase2_graph.AddNode(phase2_output_op);
  phase2_output_op.x = phase2_store_op.y;
  auto phase2_output = phase2_graph.FindNode("phase2_output");
  phase2_output->inputs[0].attr.repeats = {af::ops::One, a_org_size};
  phase2_output->inputs[0].attr.strides = {af::ops::Zero, af::ops::One};
  phase2_output->inputs[0].attr.dtype = ge::DT_FLOAT16;

  ascir::ScheduledResult schedule_result;
  schedule_result.schedule_groups.resize(2);
  schedule_result.schedule_groups[0].impl_graphs = {phase1_graph};
  schedule_result.schedule_groups[1].impl_graphs = {phase2_graph};
  schedule_result.var_relations[1][0]["A_org_size"] = af::Expression::Parse("24");
  ascir::FusedScheduledResult fused_schedule_result;
  fused_schedule_result.output_nodes.push_back(fallback_output);
  fused_schedule_result.node_idx_to_scheduled_results.push_back({schedule_result});

  const std::string malloc_def = this->PGOSearchTensorMallocDef(fused_schedule_result);
  EXPECT_NE(malloc_def.find("size_t output0_size = 48;"), std::string::npos);
  EXPECT_EQ(malloc_def.find("Invalid or symbolic PGO output0 memory size"), std::string::npos);
}

TEST_F(TestCodegenTiling, TestCalculateTensorMemorySizeStrWithNoRepeatsOrStrides) {
  af::AscGraph graph("test_graph");
  auto s0 = graph.CreateSizeVar("s0");
  auto z0 = graph.CreateAxis("z0", af::ops::One);

  af::ascir_op::Data x_op("x", graph);
  x_op.ir_attr.SetIndex(0);

  auto x = graph.FindNode("x");

  x->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeGlobal;
  x->outputs[0].attr.mem.tensor_id = 0;
  x->attr.api.unit = af::ComputeUnit::kUnitNone;
  x->outputs[0].attr.repeats = {};
  x->outputs[0].attr.strides = {};

  std::string memory_size = this->CalculateTensorMemorySizeStr(x->outputs[0]);
  const std::string expect = "0";
  ASSERT_EQ(memory_size, expect);
}

TEST_F(TestCodegenTiling, TestCalculateTensorMemorySizeStrWithZeroFirstStride) {
  af::AscGraph graph("test_graph");
  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  af::ascir_op::Data x_op("x", graph);
  x_op.ir_attr.SetIndex(0);

  auto x = graph.FindNode("x");

  x->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeGlobal;
  x->outputs[0].attr.mem.tensor_id = 0;
  x->attr.api.unit = af::ComputeUnit::kUnitNone;
  x->outputs[0].attr.dtype = ge::DT_FLOAT16;
  x->outputs[0].attr.axis = {z0.id, z1.id};
  x->outputs[0].attr.repeats = {s0, s1};
  x->outputs[0].attr.strides = {af::ops::Zero, af::ops::One};

  std::string memory_size = this->CalculateTensorMemorySizeStr(x->outputs[0]);
  const std::string expect = std::string(af::sym::Mul(s1, af::Expression::Parse("2")).Simplify().Str().get());
  ASSERT_EQ(memory_size, expect);
}

TEST_F(TestCodegenTiling, TestCalculateTensorMemorySizeStrWithBfloat16) {
  af::AscGraph graph("test_graph");
  auto s0 = graph.CreateSizeVar("s0");
  auto z0 = graph.CreateAxis("z0", s0);

  af::ascir_op::Data x_op("x", graph);
  x_op.ir_attr.SetIndex(0);

  auto x = graph.FindNode("x");

  x->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeGlobal;
  x->outputs[0].attr.mem.tensor_id = 0;
  x->attr.api.unit = af::ComputeUnit::kUnitNone;
  x->outputs[0].attr.dtype = ge::DT_BF16;
  x->outputs[0].attr.axis = {z0.id};
  x->outputs[0].attr.repeats = {s0};
  x->outputs[0].attr.strides = {af::ops::One};

  std::string memory_size = this->CalculateTensorMemorySizeStr(x->outputs[0]);
  const std::string expect = std::string(af::sym::Mul(s0, af::Expression::Parse("2")).Simplify().Str().get());
  ASSERT_EQ(memory_size, expect);
}

TEST_F(TestCodegenTiling, TestCalculateTensorMemorySizeStrWithOnlyZeroStride) {
  af::AscGraph graph("test_graph");
  auto s0 = graph.CreateSizeVar("s0");
  auto z0 = graph.CreateAxis("z0", s0);

  af::ascir_op::Data x_op("x", graph);
  x_op.ir_attr.SetIndex(0);

  auto x = graph.FindNode("x");

  x->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeGlobal;
  x->outputs[0].attr.mem.tensor_id = 0;
  x->attr.api.unit = af::ComputeUnit::kUnitNone;
  x->outputs[0].attr.dtype = ge::DT_FLOAT16;
  x->outputs[0].attr.axis = {z0.id};
  x->outputs[0].attr.repeats = {s0};
  x->outputs[0].attr.strides = {af::ops::Zero};

  std::string memory_size = this->CalculateTensorMemorySizeStr(x->outputs[0]);
  const std::string expect = std::string(af::sym::Mul(af::ops::One, af::Expression::Parse("2")).Simplify().Str().get());
  ASSERT_EQ(memory_size, expect);
}

TEST_F(TestCodegenTiling, TestCalculateTensorMemorySizeStrWithNonContiguousStrides) {
  af::AscGraph graph("test_graph");
  af::ascir_op::Data x_op("x", graph);
  auto x = graph.FindNode("x");

  x->outputs[0].attr.dtype = ge::DT_FLOAT16;
  x->outputs[0].attr.repeats = {af::Expression::Parse("1024"), af::Expression::Parse("2")};
  x->outputs[0].attr.strides = {af::Expression::Parse("1"), af::Expression::Parse("1024")};

  EXPECT_EQ(this->CalculateTensorMemorySizeStr(x->outputs[0]), "4096");
}

TEST_F(TestCodegenTiling, TestCalculateTensorMemorySizeStrRejectsRankMismatch) {
  af::AscGraph graph("test_graph");
  af::ascir_op::Data x_op("x", graph);
  auto x = graph.FindNode("x");

  x->outputs[0].attr.dtype = ge::DT_FLOAT16;
  x->outputs[0].attr.repeats = {af::Expression::Parse("16"), af::Expression::Parse("8")};
  x->outputs[0].attr.strides = {af::Expression::Parse("8")};

  EXPECT_EQ(this->CalculateTensorMemorySizeStr(x->outputs[0]), "0");
}

TEST_F(TestCodegenTiling, TestCalculateTensorMemorySizeStrRejectsNegativeStrideAndOffset) {
  af::AscGraph graph("test_graph");
  af::ascir_op::Data x_op("x", graph);
  auto x = graph.FindNode("x");

  x->outputs[0].attr.dtype = ge::DT_FLOAT16;
  x->outputs[0].attr.repeats = {af::Expression::Parse("16")};
  x->outputs[0].attr.strides = {af::Expression::Parse("-1")};
  EXPECT_EQ(this->CalculateTensorMemorySizeStr(x->outputs[0]), "0");

  x->outputs[0].attr.strides = {af::ops::One};
  EXPECT_EQ(this->CalculateTensorMemorySizeStr(x->outputs[0], af::Expression::Parse("-1")), "0");
}

TEST_F(TestCodegenTiling, TestCalculateTensorMemorySizeStrRejectsOverflow) {
  af::AscGraph graph("test_graph");
  af::ascir_op::Data x_op("x", graph);
  auto x = graph.FindNode("x");

  x->outputs[0].attr.dtype = ge::DT_FLOAT16;
  x->outputs[0].attr.repeats = {af::Expression::Parse("9223372036854775807")};
  x->outputs[0].attr.strides = {af::ops::One};

  EXPECT_EQ(this->CalculateTensorMemorySizeStr(x->outputs[0]), "0");
}

// 创建 BatchMatMul+Store+Output 尾链, 通过 AscOpOutput 引用连接避免 Load 按值传递
void CreateMatmulTailChain(af::AscGraph &graph, const af::AscOpOutput &x1, const af::AscOpOutput &x2,
                           const af::Axis &z0, const af::Axis &z1, const af::Expression &s0, const af::Expression &s1,
                           ge::DataType dtype, bool adj_x1, bool enable_hf32) {
  af::ascir_op::BatchMatMul matmul("matmul");
  matmul.attr.sched.axis = {z0.id, z1.id};
  matmul.x1 = x1;
  matmul.x2 = x2;
  matmul.y.dtype = dtype;
  *matmul.y.axis = {z0.id, z1.id};
  *matmul.y.repeats = {s0, s1};
  *matmul.y.strides = {s1, af::ops::One};
  matmul.attr.api.compute_type = af::ComputeType::kComputeCube;
  matmul.ir_attr.SetAdj_x1(adj_x1 ? 1 : 0);
  matmul.ir_attr.SetAdj_x2(0);
  matmul.ir_attr.SetHas_relu(0);
  matmul.ir_attr.SetEnable_hf32(enable_hf32 ? 1 : 0);
  matmul.ir_attr.SetOffset_x(0);

  af::ascir_op::Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id};
  store_op.x = matmul.y;
  *store_op.y.axis = {z0.id, z1.id};
  store_op.y.dtype = dtype;
  *store_op.y.strides = {s1, af::ops::One};
  *store_op.y.repeats = {s0, s1};
  store_op.ir_attr.SetOffset(af::ops::One);

  af::ascir_op::Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = dtype;
  output_op.ir_attr.SetIndex(0);
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);
}

// 构造 matmul graph, 可自定义 K 值/动态/enable_hf32/transpose/dtype
// adj_x1=true: input0 shape=[K, M], K 在 shape[-2]
// adj_x1=false: input0 shape=[M, K], K 在 shape[-1]
void CreateMatmulGraphForFp32LargeK(af::AscGraph &graph, int64_t k_value, bool is_dynamic, bool enable_hf32,
                                    bool adj_x1, ge::DataType dtype = ge::DT_FLOAT) {
  af::Expression k_expr = is_dynamic ? graph.CreateSizeVar("k_var") : graph.CreateSizeVar(k_value);
  af::Expression m_expr = graph.CreateSizeVar(1);
  af::Expression s0 = adj_x1 ? k_expr : m_expr;  // K 在 shape[0] (transpose) 或 M
  af::Expression s1 = adj_x1 ? m_expr : k_expr;  // M 或 K 在 shape[1] (非transpose)
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  // input0: Data -> Load
  af::ascir_op::Data data0("data0", graph);
  data0.attr.sched.axis = {z0.id, z1.id};
  data0.y.dtype = dtype;
  *data0.y.axis = {z0.id, z1.id};
  data0.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data0.y.strides = {s1, af::ops::One};
  *data0.y.repeats = {s0, s1};
  data0.ir_attr.SetIndex(0);
  af::ascir_op::Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id};
  load0.y.dtype = dtype;
  *load0.y.strides = {s1, af::ops::One};
  *load0.y.repeats = {s0, s1};

  // input1: Data -> Load
  af::ascir_op::Data data1("data1", graph);
  data1.y.dtype = dtype;
  data1.attr.sched.axis = {z0.id, z1.id};
  *data1.y.axis = {z0.id, z1.id};
  data1.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data1.y.strides = {af::ops::Zero, af::ops::Zero};
  *data1.y.repeats = {af::ops::One, af::ops::One};
  data1.ir_attr.SetIndex(1);
  af::ascir_op::Load load1("load1");
  load1.x = data1.y;
  load1.attr.sched.axis = {z0.id, z1.id};
  load1.y.dtype = dtype;
  *load1.y.axis = {z0.id, z1.id};
  *load1.y.strides = {af::ops::Zero, af::ops::Zero};
  *load1.y.repeats = {af::ops::One, af::ops::One};

  CreateMatmulTailChain(graph, load0.y, load1.y, z0, z1, s0, s1, dtype, adj_x1, enable_hf32);
}

// 从 graph 提取 MatMulCubeInfo
#define EXTRACT_CUBE_INFO(graph)                           \
  ([this, &graph]() -> codegen::MatMulCubeInfo {           \
    codegen::MatMulCubeInfo info;                          \
    this->ExtractMatMulCubeInfoFromImplGraph(graph, info); \
    return info;                                           \
  }())

// ==================== GenFp32LargeKCondition 测试 ====================
TEST_F(TestCodegenTiling, GenFp32LargeKConditionShouldReturnFalseWhenTypeSizeNotFp32) {
  af::AscGraph graph("fp16_matmul");
  CreateMatmulGraphForFp32LargeK(graph, 4096, false, false, true, ge::DT_FLOAT16);
  auto cube_info = EXTRACT_CUBE_INFO(graph);
  EXPECT_EQ(this->GenFp32LargeKCondition(cube_info), "false");
}

TEST_F(TestCodegenTiling, GenFp32LargeKConditionShouldReturnFalseWhenEnableHf32) {
  af::AscGraph graph("hf32_matmul");
  CreateMatmulGraphForFp32LargeK(graph, 4096, false, true, true, ge::DT_FLOAT);
  auto cube_info = EXTRACT_CUBE_INFO(graph);
  EXPECT_EQ(this->GenFp32LargeKCondition(cube_info), "false");
}

TEST_F(TestCodegenTiling, GenFp32LargeKConditionShouldReturnFalseWhenStaticKLe2048) {
  af::AscGraph graph("small_k_matmul");
  CreateMatmulGraphForFp32LargeK(graph, 1024, false, false, true, ge::DT_FLOAT);
  auto cube_info = EXTRACT_CUBE_INFO(graph);
  EXPECT_EQ(this->GenFp32LargeKCondition(cube_info), "false");
}

TEST_F(TestCodegenTiling, GenFp32LargeKConditionShouldReturnTrueWhenStaticKGT2048) {
  af::AscGraph graph("large_k_matmul");
  CreateMatmulGraphForFp32LargeK(graph, 4096, false, false, true, ge::DT_FLOAT);
  auto cube_info = EXTRACT_CUBE_INFO(graph);
  EXPECT_EQ(this->GenFp32LargeKCondition(cube_info), "true");
}

TEST_F(TestCodegenTiling, GenFp32LargeKConditionShouldReturnRuntimeExprWhenDynamicK) {
  af::AscGraph graph("dynamic_k_matmul");
  CreateMatmulGraphForFp32LargeK(graph, 0, true, false, true, ge::DT_FLOAT);
  auto cube_info = EXTRACT_CUBE_INFO(graph);
  EXPECT_EQ(this->GenFp32LargeKCondition(cube_info), "(static_cast<int64_t>(k_var) >= 2048)");
}

TEST_F(TestCodegenTiling, GenFp32LargeKConditionShouldReturnTrueWhenNoTransposeStaticKGT2048) {
  af::AscGraph graph("no_transpose_large_k_matmul");
  CreateMatmulGraphForFp32LargeK(graph, 4096, false, false, false, ge::DT_FLOAT);
  auto cube_info = EXTRACT_CUBE_INFO(graph);
  EXPECT_EQ(this->GenFp32LargeKCondition(cube_info), "true");
}

TEST_F(TestCodegenTiling, GenFp32LargeKConditionShouldReturnFalseWhenMatmulNodeIsNull) {
  codegen::MatMulCubeInfo cube_info;
  cube_info.type_size = 4U;
  cube_info.enable_hf32 = 0;
  EXPECT_EQ(this->GenFp32LargeKCondition(cube_info), "false");
}

void CreateMatmulGraph(af::AscGraph &graph, bool is_dynamic = false) {
  af::Expression s0;
  af::Expression s1;
  if (is_dynamic) {
    s0 = graph.CreateSizeVar("s0");
    s1 = graph.CreateSizeVar("s1");
  } else {
    s0 = graph.CreateSizeVar(31);
    s1 = graph.CreateSizeVar(1);
  }
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  af::ascir_op::Data data0("data0", graph);
  data0.attr.sched.axis = {z0.id, z1.id};
  data0.y.dtype = ge::DT_FLOAT16;
  *data0.y.axis = {z0.id, z1.id};
  data0.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data0.y.strides = {s1, af::ops::One};
  *data0.y.repeats = {s0, s1};
  data0.ir_attr.SetIndex(0);

  af::ascir_op::Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id};
  load0.y.dtype = ge::DT_FLOAT16;
  *load0.y.strides = {s1, af::ops::One};
  *load0.y.repeats = {s0, s1};

  af::ascir_op::Data data1("data1", graph);
  data1.y.dtype = ge::DT_FLOAT16;
  data1.attr.sched.axis = {z0.id, z1.id};
  *data1.y.axis = {z0.id, z1.id};
  data1.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data1.y.repeats = {af::ops::One, af::ops::One};
  *data1.y.strides = {af::ops::Zero, af::ops::Zero};
  data1.ir_attr.SetIndex(1);

  af::ascir_op::Load load1("load1");
  load1.x = data1.y;
  load1.attr.sched.axis = {z0.id, z1.id};
  load1.y.dtype = ge::DT_FLOAT16;
  *load1.y.axis = {z0.id, z1.id};
  *load1.y.strides = {af::ops::Zero, af::ops::Zero};
  *load1.y.repeats = {af::ops::One, af::ops::One};

  af::ascir_op::BatchMatMul matmul("matmul");
  matmul.attr.sched.axis = {z0.id, z1.id};
  matmul.x1 = load0.y;
  matmul.x2 = load1.y;
  matmul.y.dtype = ge::DT_FLOAT;
  *matmul.y.axis = {z0.id, z1.id};
  *matmul.y.repeats = {s0, s1};
  *matmul.y.strides = {s1, af::ops::One};
  matmul.attr.api.compute_type = af::ComputeType::kComputeCube;
  matmul.ir_attr.SetAdj_x1(1);
  matmul.ir_attr.SetAdj_x2(0);
  matmul.ir_attr.SetHas_relu(1);
  matmul.ir_attr.SetEnable_hf32(1);
  matmul.ir_attr.SetOffset_x(6);

  af::ascir_op::Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id};
  store_op.x = matmul.y;
  *store_op.y.axis = {z0.id, z1.id};
  store_op.y.dtype = ge::DT_FLOAT;
  *store_op.y.strides = {s1, af::ops::One};
  *store_op.y.repeats = {s0, s1};
  store_op.ir_attr.SetOffset(af::ops::One);

  af::ascir_op::Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = ge::DT_FLOAT;
  output_op.ir_attr.SetIndex(0);
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);
}

TEST_F(TestCodegenTiling, TestMatmulElemwiseFuse) {
  af::AscGraph graph("matmul_elemwise_pro");

  CreateMatmulElemwiseGraph(graph, false);

  af::AscGraph mm_graph("mutmul");
  CreateMatmulGraph(mm_graph);
  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  ascir::FusedScheduledResult fused_schedule_result;
  ASSERT_EQ(optimizer.Optimize(graph, fused_schedule_result), af::SUCCESS);
  bool has_score_func = false;
  for (const auto &scheduled_result : fused_schedule_result.node_idx_to_scheduled_results.at(0)) {
    for (const auto &schedule_group : scheduled_result.schedule_groups) {
      std::set<std::string> graph_names;
      for (const auto &impl_graph : schedule_group.impl_graphs) {
        graph_names.insert(impl_graph.GetName());
      }
      for (const auto &entry : schedule_group.graph_name_to_score_funcs) {
        EXPECT_EQ(graph_names.count(entry.first), 1U);
        has_score_func = true;
      }
    }
  }
  EXPECT_TRUE(has_score_func);

  ascir::ScheduleGroup schedule_group2;
  schedule_group2.impl_graphs.push_back(mm_graph);
  fused_schedule_result.node_idx_to_scheduled_results[0][0].schedule_groups.push_back(schedule_group2);
  fused_schedule_result.node_idx_to_scheduled_results[0][0].cube_type = ascir::CubeTemplateType::kUBFuse;
  const std::map<std::string, std::string> shape_info;
  auto res = this->Generate(fused_schedule_result, shape_info, "", "0");

  const auto &source = res.at("tiling_def_and_tiling_const");
  const auto vector_entry = source.find("extern \"C\" ge::graphStatus TilingFuncVec");
  const auto cube_workspace = source.find("CUBE_WORKSPACE_SIZE");
  ASSERT_NE(vector_entry, std::string::npos);
  ASSERT_NE(cube_workspace, std::string::npos);
  EXPECT_LT(cube_workspace, vector_entry);
  EXPECT_EQ(source.find("CheckedWorkspaceAdd(workspace_size, CUBE_WORKSPACE_SIZE", vector_entry), std::string::npos);
  EXPECT_EQ(
      CountOccurrences(source, "EnsureWorkspacePrefix(workspace_size, parse->workspace_prefix, CUBE_WORKSPACE_SIZE)"),
      2U);
  EXPECT_EQ(CountOccurrences(source, "CUBE_WORKSPACE_SIZE, workspace_size"), 1U);
  EXPECT_EQ(source.find("16 * 1024 * 1024"), std::string::npos);

  std::fstream tiling_func("Mutmul_fuse_tiling_func.cpp", std::ios::out);
  EXPECT_EQ(res.at(codegen::kTilingDefAndConstIdentify).find("api_workspace_size"), std::string::npos);
  EXPECT_NE(res.at(codegen::kTilingDefAndConstIdentify).find("GetLibApiWorkSpaceSize"), std::string::npos);
  tiling_func << res["tiling_def_and_tiling_const"];

  auto pos = res["tiling_def_and_tiling_const"].find("extern \"C\" int64_t FindBestTilingKey");
  ASSERT_NE(pos, std::string::npos);
}

// ==================== Conv2DOffset 融合测试 ====================

TEST_F(TestCodegenTiling, TestConv2DOffsetFuse) {
  af::AscGraph graph("conv2d_offset_elemwise_pro");
  CreateElemwiseGraphWithRelu(graph);

  af::AscGraph conv2d_offset_graph("conv2d_offset");
  CreateConv2DOffsetGraph(conv2d_offset_graph);

  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  ascir::FusedScheduledResult fused_schedule_result;
  EXPECT_EQ(optimizer.Optimize(graph, fused_schedule_result), 0);

  ascir::ScheduleGroup schedule_group2;
  schedule_group2.impl_graphs.push_back(conv2d_offset_graph);
  fused_schedule_result.node_idx_to_scheduled_results[0][0].schedule_groups.push_back(schedule_group2);
  fused_schedule_result.node_idx_to_scheduled_results[0][0].cube_type = ascir::CubeTemplateType::kUBFuse;

  const std::map<std::string, std::string> shape_info;
  auto res = this->Generate(fused_schedule_result, shape_info, "", "0");

  std::fstream tiling_func("Conv2d_offset_fuse_tiling_func.cpp", std::ios::out);
  tiling_func << res["tiling_def_and_tiling_const"];

  VerifyConv2DOffsetTiling(res);
}

// ==================== Conv2DOffsetBias 融合测试 ====================

TEST_F(TestCodegenTiling, TestConv2DOffsetBiasFuse) {
  af::AscGraph graph("conv2d_offset_bias_elemwise_pro");
  CreateElemwiseGraphWithRelu(graph);

  af::AscGraph conv2d_offset_bias_graph("conv2d_offset_bias");
  CreateConv2DOffsetBiasGraph(conv2d_offset_bias_graph);

  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  ascir::FusedScheduledResult fused_schedule_result;
  EXPECT_EQ(optimizer.Optimize(graph, fused_schedule_result), 0);

  ascir::ScheduleGroup schedule_group2;
  schedule_group2.impl_graphs.push_back(conv2d_offset_bias_graph);
  fused_schedule_result.node_idx_to_scheduled_results[0][0].schedule_groups.push_back(schedule_group2);
  fused_schedule_result.node_idx_to_scheduled_results[0][0].cube_type = ascir::CubeTemplateType::kUBFuse;

  const std::map<std::string, std::string> shape_info;
  auto res = this->Generate(fused_schedule_result, shape_info, "", "0");

  std::fstream tiling_func("Conv2d_offset_bias_fuse_tiling_func.cpp", std::ios::out);
  tiling_func << res["tiling_def_and_tiling_const"];

  VerifyTilingCodeBasic(res);
}

namespace {
static ascir::FusedScheduledResult GenMultiGroupFusedScheduleResult() {
  af::AscGraph graph1("graph1");
  af::AscGraph graph2("graph2");

  ascir::ScheduleGroup schedule_group1;
  schedule_group1.impl_graphs.push_back(graph1);

  ascir::ScheduleGroup schedule_group2;
  schedule_group2.impl_graphs.push_back(graph1);
  schedule_group2.impl_graphs.push_back(graph2);

  ascir::ScheduledResult schedule_result;
  schedule_result.schedule_groups.push_back(schedule_group1);
  schedule_result.schedule_groups.push_back(schedule_group2);

  ascir::FusedScheduledResult fused_schedule_result;
  std::vector<ascir::ScheduledResult> graph0_results = {schedule_result};
  fused_schedule_result.node_idx_to_scheduled_results.emplace_back(std::move(graph0_results));
  return fused_schedule_result;
}

static ascir::ImplGraph GenGraphWithSizeVar(const std::string &graph_name, const std::string &var_name) {
  ascir::ImplGraph graph(graph_name.c_str());
  auto size = graph.CreateSizeVar(var_name.c_str());
  (void)graph.CreateAxis("z0", size);
  return graph;
}

static ascir::ScheduleGroup GenScheduleGroupWithInterleavedApiTilingField() {
  constexpr int64_t kSecondDimSize = 32;
  constexpr int64_t kThirdDimSize = 128;
  ascir::ImplGraph graph0("graph0");
  auto s0 = graph0.CreateSizeVar("s0");
  auto fixed_s1 = graph0.CreateSizeVar(kSecondDimSize);
  auto fixed_s2 = graph0.CreateSizeVar(kThirdDimSize);
  auto z0 = graph0.CreateAxis("z0", s0);
  auto z1 = graph0.CreateAxis("z1", fixed_s1);
  auto z2 = graph0.CreateAxis("z2", fixed_s2);

  af::ascir_op::Data data("data", graph0);
  data.y.dtype = ge::DT_FLOAT;
  *data.y.axis = {z0.id, z1.id, z2.id};
  *data.y.repeats = {s0, fixed_s1, fixed_s2};
  *data.y.strides = {fixed_s1 * fixed_s2, fixed_s2, af::ops::One};

  af::ascir_op::Load load("load");
  graph0.AddNode(load);
  load.x = data.y;
  load.y.dtype = ge::DT_FLOAT;
  *load.y.axis = {z0.id, z1.id, z2.id};
  *load.y.repeats = {s0, fixed_s1, fixed_s2};
  *load.y.strides = {fixed_s1 * fixed_s2, fixed_s2, af::ops::One};
  *load.y.vectorized_axis = {z0.id, z1.id, z2.id};
  *load.y.vectorized_strides = {fixed_s1 * fixed_s2, fixed_s2, af::ops::One};

  af::ascir_op::Transpose transpose("Transpose");
  graph0.AddNode(transpose);
  transpose.x = load.y;
  transpose.y.dtype = ge::DT_FLOAT;
  *transpose.y.axis = {z0.id, z2.id, z1.id};
  *transpose.y.repeats = {s0, fixed_s2, fixed_s1};
  *transpose.y.strides = {fixed_s1 * fixed_s2, fixed_s1, af::ops::One};
  *transpose.y.vectorized_axis = {z0.id, z2.id, z1.id};
  *transpose.y.vectorized_strides = {fixed_s1 * fixed_s2, fixed_s1, af::ops::One};
  graph0.FindNode("Transpose")->outputs[0].attr.que.id = 0;

  ascir::ImplGraph graph1("graph1");
  auto s1 = graph1.CreateSizeVar("s1");
  (void)graph1.CreateAxis("z1", s1);

  ascir::ScheduleGroup schedule_group;
  schedule_group.impl_graphs = {graph0, graph1};
  return schedule_group;
}

static ascir::FusedScheduledResult GenSingleGroupFusedScheduleResultWithApiTilingField() {
  ascir::ScheduledResult scheduled_result;
  scheduled_result.schedule_groups.push_back(GenScheduleGroupWithInterleavedApiTilingField());

  ascir::FusedScheduledResult fused_schedule_result;
  fused_schedule_result.node_idx_to_scheduled_results.push_back({scheduled_result});
  return fused_schedule_result;
}

static ascir::FusedScheduledResult GenMultiGroupFusedScheduleResultWithApiTilingField() {
  ascir::ScheduledResult scheduled_result;
  scheduled_result.schedule_groups.push_back(GenScheduleGroupWithInterleavedApiTilingField());
  scheduled_result.schedule_groups.emplace_back();

  ascir::FusedScheduledResult fused_schedule_result;
  fused_schedule_result.node_idx_to_scheduled_results.push_back({scheduled_result});
  return fused_schedule_result;
}

static ascir::FusedScheduledResult GenMultiGroupFusedScheduleResultWithSizeVar(const std::string &var_name) {
  ascir::ScheduleGroup schedule_group1;
  schedule_group1.impl_graphs.push_back(GenGraphWithSizeVar("graph1", var_name));

  ascir::ScheduleGroup schedule_group2;
  schedule_group2.impl_graphs.push_back(GenGraphWithSizeVar("graph2", var_name));

  ascir::ScheduledResult schedule_result;
  schedule_result.schedule_groups.push_back(schedule_group1);
  schedule_result.schedule_groups.push_back(schedule_group2);

  ascir::FusedScheduledResult fused_schedule_result;
  fused_schedule_result.origin_vars.push_back(af::Symbol(var_name.c_str()));
  fused_schedule_result.node_idx_to_scheduled_results.push_back({schedule_result});
  return fused_schedule_result;
}
}  // namespace

TEST_F(TestCodegenTiling, GenerateForInductorGetTilingDataReprShouldContainStableFields) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")});
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_NE(tiling_impl.find("GetTilingDataRepr returns a valid C++ designated initializer string"), std::string::npos);
  EXPECT_NE(tiling_impl.find("emit_field(\"block_dim\", tiling_data->get_block_dim()"), std::string::npos);
  EXPECT_EQ(tiling_impl.find("emit_field(\"corenum\", tiling_data->get_corenum()"), std::string::npos);
  EXPECT_NE(tiling_impl.find("emit_field(\"ub_size\", tiling_data->get_ub_size()"), std::string::npos);
  EXPECT_EQ(tiling_impl.find("emit_field(\"hbm_size\", tiling_data->get_hbm_size()"), std::string::npos);
  EXPECT_TRUE(tiling_impl.find("emit_field(\"tiling_key\"") != std::string::npos ||
              tiling_impl.find("emit_field(\"graph0_tiling_key\"") != std::string::npos);
}

TEST_F(TestCodegenTiling, GenerateForInductorGetTilingDataReprShouldKeepWorkspaceBeforeSymbols) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol("s1"), af::Symbol("s0")});
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  size_t tiling_key_pos = tiling_impl.find("emit_field(\"tiling_key\"");
  if (tiling_key_pos == std::string::npos) {
    tiling_key_pos = tiling_impl.find("emit_field(\"graph0_tiling_key\"");
  }
  const auto s0_pos = tiling_impl.find("emit_field(\"s0\"");
  const auto s1_pos = tiling_impl.find("emit_field(\"s1\"");
  ASSERT_NE(tiling_key_pos, std::string::npos);
  if (s0_pos != std::string::npos) {
    EXPECT_LT(tiling_key_pos, s0_pos);
  }
  if (s1_pos != std::string::npos) {
    EXPECT_LT(tiling_key_pos, s1_pos);
  }
}

TEST_F(TestCodegenTiling, GenerateForInductorGetTilingDataReprShouldUseGraphLevelTilingKeysForMultiGroup) {
  auto fused_schedule_result = GenMultiGroupFusedScheduleResult();
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_NE(tiling_impl.find("emit_field(\"graph0_tiling_key\""), std::string::npos);
  EXPECT_EQ(tiling_impl.find("emit_field(\"tiling_key\""), std::string::npos);
}

TEST_F(TestCodegenTiling, GenerateForInductorGetTilingDataReprShouldKeepZeroValuedStableFields) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol("s0")});
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_NE(tiling_impl.find("emit_field(\"block_dim\", tiling_data->get_block_dim()"), std::string::npos);
  EXPECT_EQ(tiling_impl.find("emit_field(\"corenum\", tiling_data->get_corenum()"), std::string::npos);
  EXPECT_NE(tiling_impl.find("emit_field(\"ub_size\", tiling_data->get_ub_size()"), std::string::npos);
  EXPECT_EQ(tiling_impl.find("emit_field(\"hbm_size\", tiling_data->get_hbm_size()"), std::string::npos);
  EXPECT_EQ(tiling_impl.find("if (tiling_data->get_block_dim() != 0)"), std::string::npos);
  EXPECT_EQ(tiling_impl.find("if (tiling_data->get_corenum() != 0)"), std::string::npos);
  EXPECT_EQ(tiling_impl.find("if (tiling_data->get_ub_size() != 0)"), std::string::npos);
  EXPECT_EQ(tiling_impl.find("if (tiling_data->get_hbm_size() != 0)"), std::string::npos);
}

TEST_F(TestCodegenTiling, GetTilingDataReprShouldKeepSingleGroupApiTilingFieldInDeclarationOrder) {
  ge::PlatformContext::GetInstance().SetPlatform("2201");
  const auto fused_schedule_result = GenSingleGroupFusedScheduleResultWithApiTilingField();
  const auto repr = this->GenGetTilingDataReprFuncForInductor(fused_schedule_result, "AutofuseTilingData");

  const auto s0_pos = repr.find("emit_field(\"s0\"");
  const auto api_tiling_pos = repr.find(".Transpose_tilingData_0 = {");
  const auto s1_pos = repr.find("emit_field(\"s1\"");
  const auto q0_pos = repr.find("emit_field(\"q0_size\"");
  ASSERT_NE(s0_pos, std::string::npos);
  ASSERT_NE(api_tiling_pos, std::string::npos);
  ASSERT_NE(s1_pos, std::string::npos);
  ASSERT_NE(q0_pos, std::string::npos);
  EXPECT_LT(s0_pos, api_tiling_pos);
  EXPECT_LT(api_tiling_pos, s1_pos);
  EXPECT_LT(s1_pos, q0_pos);
}

TEST_F(TestCodegenTiling, GetTilingDataReprShouldKeepMultiGroupApiTilingFieldInDeclarationOrder) {
  ge::PlatformContext::GetInstance().SetPlatform("2201");
  const auto fused_schedule_result = GenMultiGroupFusedScheduleResultWithApiTilingField();
  const auto repr = this->GenGetTilingDataReprFuncForInductor(fused_schedule_result, "AutofuseTilingData");

  const auto s0_pos = repr.find("emit_sub(\"s0\"");
  const auto api_tiling_pos = repr.find(".Transpose_tilingData_0 = {");
  const auto s1_pos = repr.find("emit_sub(\"s1\"");
  const auto q0_pos = repr.find("emit_sub(\"q0_size\"");
  ASSERT_NE(s0_pos, std::string::npos);
  ASSERT_NE(api_tiling_pos, std::string::npos);
  ASSERT_NE(s1_pos, std::string::npos);
  ASSERT_NE(q0_pos, std::string::npos);
  EXPECT_LT(s0_pos, api_tiling_pos);
  EXPECT_LT(api_tiling_pos, s1_pos);
  EXPECT_LT(s1_pos, q0_pos);
}

TEST_F(TestCodegenTiling, GenerateForInductorShouldContainTopnMainOutputAbi) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")});
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_NE(tiling_impl.find("extern \"C\" int64_t GenerateTopnSolutions("), std::string::npos);
  EXPECT_NE(tiling_impl.find("GetTilingDataRepr("), std::string::npos);
}

// 分段缓存开启时，AscGraph{N}::GetTiling的segment尾参是TU内部实现细节：SegmentCacheContext定义在
// state头，不得泄漏进api头声明，否则只包含api头的TU（Inductor entry TU、外部调用方）编译报
// unknown type name；api头按公共3参签名声明GetTiling
TEST_F(TestCodegenTiling, SegmentCacheKeepsApiHeaderFreeOfSegmentCacheContext) {
  codegen_func_ = att::GenTilingImplAutoFuseV3;
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")}, af::Symbol(1));
  setenv("AUTOFUSE_DFX_FLAGS", "--att_accuracy_level=0", 1);
  att::AutoFuseConfig::MutableAttStrategyConfig().Reset();
  ASSERT_EQ(att::AutoFuseConfig::MutableAttStrategyConfig().Init(), af::SUCCESS);
  auto res = this->GenerateForInductor(fused_schedule_result);
  unsetenv("AUTOFUSE_DFX_FLAGS");
  att::AutoFuseConfig::MutableAttStrategyConfig().Reset();
  ASSERT_TRUE(res.find(codegen::kTilingApiHeaderIdentify) != res.end());
  const auto &api_header = res.at(codegen::kTilingApiHeaderIdentify);
  EXPECT_EQ(api_header.find("SegmentCacheContext"), std::string::npos);
  EXPECT_NE(api_header.find("bool GetTiling("), std::string::npos);
}

TEST_F(TestCodegenTiling, GenerateForInductorShouldUseGetTilingDataReprAsTilingDataValidationAid) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")});
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_NE(tiling_impl.find("GetTilingDataRepr("), std::string::npos);
}

// FinalTilingContext metadata is not available at the repr helper boundary.  Keep
// candidate diagnostics there-free until the final entry supplies the complete
// graph/result/group identity and pipe estimate.
TEST_F(TestCodegenTiling, FinalTilingEntriesDoNotEmitRuntimeSourceForCandidateRepr) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")}, af::Symbol(1));
  codegen_func_ = att::GenTilingImplAutoFuseV3;
  const auto inductor_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(inductor_files.find(codegen::kTilingDefAndConstIdentify) != inductor_files.end());
  const auto &inductor_source = inductor_files.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_NE(inductor_source.find("extern \"C\" int64_t GenerateTopnSolutions("), std::string::npos);
  EXPECT_NE(inductor_source.find("GetTilingDataRepr(&raw_candidate.tiling_data)"), std::string::npos);
  EXPECT_EQ(inductor_source.find("source=runtime"), std::string::npos);

  const auto tensorflow_files = this->Generate(fused_schedule_result, {}, "", "0");
  ASSERT_TRUE(tensorflow_files.find(codegen::kTilingDefAndConstIdentify) != tensorflow_files.end());
  const auto &tensorflow_source = tensorflow_files.at(codegen::kTilingDefAndConstIdentify);
  bool has_tensorflow_tiling_call = false;
  for (const auto &[name, source] : tensorflow_files) {
    (void)name;
    const size_t tensorflow_entry = source.find("extern \"C\" ge::graphStatus TilingFunc");
    if (tensorflow_entry == std::string::npos) {
      continue;
    }
    const size_t tensorflow_tiling_call = source.find("AutofuseTilingWithConfig", tensorflow_entry);
    has_tensorflow_tiling_call = has_tensorflow_tiling_call || tensorflow_tiling_call != std::string::npos;
    if (tensorflow_tiling_call != std::string::npos) {
      EXPECT_LT(tensorflow_entry, tensorflow_tiling_call);
    }
  }
  EXPECT_TRUE(has_tensorflow_tiling_call);
  EXPECT_EQ(tensorflow_source.find("source=runtime"), std::string::npos);
}

TEST_F(TestCodegenTiling, FinalTilingUsesSharedLogHeaderAndSelectionProducer) {
  const auto fused_schedule_result =
      this->GenBasicFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")}, af::Symbol(1));
  codegen_func_ = att::GenTilingImplAutoFuseV3;
  const auto tensorflow_files = this->Generate(fused_schedule_result, {}, "", "0");
  ASSERT_NE(tensorflow_files.find(codegen::kTilingLogHeaderIdentify), tensorflow_files.end());
  const auto &log_header = tensorflow_files.at(codegen::kTilingLogHeaderIdentify);
  EXPECT_NE(log_header.find("struct FinalTilingContext"), std::string::npos);
  EXPECT_NE(log_header.find("bool ShouldEmitFinalTiling() noexcept"), std::string::npos);
  EXPECT_NE(log_header.find("FormatFinalTilingRecord"), std::string::npos);
  EXPECT_NE(log_header.find("FinalTilingChecksum"), std::string::npos);
  EXPECT_NE(log_header.find("int32_t score;"), std::string::npos);
  EXPECT_NE(log_header.find("std::to_string(context.score)"), std::string::npos);

  bool has_tensorflow_selection_producer = false;
  for (const auto &[name, source] : tensorflow_files) {
    (void)name;
    has_tensorflow_selection_producer =
        has_tensorflow_selection_producer || source.find("ShouldEmitFinalTiling()") != std::string::npos;
    has_tensorflow_selection_producer =
        has_tensorflow_selection_producer ||
        source.find("EmitFinalTilingLines(FormatFinalTilingRecord") != std::string::npos;
  }
  EXPECT_TRUE(has_tensorflow_selection_producer);
  bool has_pipe_estimate = false;
  bool has_summary_producer = false;
  for (const auto &[name, source] : tensorflow_files) {
    (void)name;
    has_pipe_estimate =
        has_pipe_estimate ||
        source.find("CollectPipeEstimates(tiling_data, final_context.pipe_estimates)") != std::string::npos;
    has_summary_producer =
        has_summary_producer || source.find("EmitFinalTilingSummary(final_summary)") != std::string::npos;
  }
  EXPECT_TRUE(has_pipe_estimate);
  bool has_score = false;
  for (const auto &[name, source] : tensorflow_files) {
    (void)name;
    has_score = has_score || source.find("final_context.score = final_case_impl->CalcScore") != std::string::npos;
  }
  EXPECT_TRUE(has_score);
  EXPECT_TRUE(has_summary_producer);

  const auto inductor_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_NE(inductor_files.find(codegen::kTilingLogHeaderIdentify), inductor_files.end());
  EXPECT_NE(inductor_files.at(codegen::kTilingLogHeaderIdentify).find("ShouldEmitFinalTiling()"), std::string::npos);
  bool has_inductor_repr_call = false;
  for (const auto &[name, source] : inductor_files) {
    (void)name;
    has_inductor_repr_call = has_inductor_repr_call || source.find("GetTilingDataRepr") != std::string::npos;
  }
  EXPECT_TRUE(has_inductor_repr_call);
}

TEST_F(TestCodegenTiling, FinalTilingContextInitializerKeepsSemanticNameOrder) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")}, af::Symbol(1));
  codegen_func_ = att::GenTilingImplAutoFuseV3;
  const auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  std::string all_tiling_code;
  for (const auto &tiling_file : tiling_files) {
    all_tiling_code += tiling_file.second;
  }
  EXPECT_NE(all_tiling_code.find("final_context.template_name = final_case_impl->GetTemplateName();"),
            std::string::npos);
  EXPECT_NE(all_tiling_code.find("final_context.semantic_name = final_case_impl->GetSemanticName();"),
            std::string::npos);
  EXPECT_NE(all_tiling_code.find("final_context.semantic_names = {final_context.semantic_name};"), std::string::npos);
  EXPECT_NE(all_tiling_code.find("EmitTemplateSemanticRecord(final_context, ambiguous_sub_case);"), std::string::npos);
}

TEST_F(TestCodegenTiling, FinalTilingSelectionUsesCallPrivateSlotSnapshots) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")}, af::Symbol(1));
  codegen_func_ = att::GenTilingImplAutoFuseV3;
  const auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  std::string all_tiling_code;
  for (const auto &tiling_file : tiling_files) {
    all_tiling_code += tiling_file.second;
  }
  EXPECT_EQ(all_tiling_code.find("g_final_selected_sub_case_tag"), std::string::npos);
  EXPECT_NE(all_tiling_code.find("FinalTilingObservationCallGuard"), std::string::npos);
  EXPECT_NE(all_tiling_code.find("FinalTilingObservationSlotGuard"), std::string::npos);
  EXPECT_NE(all_tiling_code.find("CommitCurrentFinalTilingSelection"), std::string::npos);
  EXPECT_NE(all_tiling_code.find("GetFinalTilingSubCaseId"), std::string::npos);
}

TEST_F(TestCodegenTiling, InductorMultiGroupFinalTilingUsesFullRepresentation) {
  codegen_func_ = att::GenTilingImplAutoFuseV3;
  // A zero-size axis marks the fixture as an empty-tensor scene, which falls back to the stub
  // tiling path without ATT codegen, so use a non-zero axis to exercise the ATT generator.
  const auto tiling_files = this->GenerateForInductor(this->GenTilingKeyCountResult({{1, 1}}, af::Symbol(1)));
  ASSERT_NE(tiling_files.find(codegen::kTilingDefAndConstIdentify), tiling_files.end());
  EXPECT_NE(tiling_files.at(codegen::kTilingDefAndConstIdentify).find("optiling::GetTiling(*tiling, -1, nullptr)"),
            std::string::npos);
  bool has_full_repr = false;
  bool has_key_only_repr = false;
  bool has_both_group_emitters = false;
  for (const auto &[name, source] : tiling_files) {
    (void)name;
    has_full_repr =
        has_full_repr || source.find("final_repr_kind = final_tiling_repr.empty() ? \"unavailable\" : \"full_json\"") !=
                             std::string::npos;
    has_key_only_repr = has_key_only_repr || source.find("final_repr_kind = \"key_only\"") != std::string::npos;
    const auto core_call = source.find("const bool ret = GetTilingCore(tiling_data, tiling_case_id, perf);");
    const auto wrapper_end = source.find("\n}", core_call);
    const auto group0 = source.find("AscGraph0ScheduleResult0G0::EmitFinalTilingByCase(", core_call);
    const auto group1 = source.find("AscGraph0ScheduleResult0G1::EmitFinalTilingByCase(", core_call);
    has_both_group_emitters =
        has_both_group_emitters || (wrapper_end != std::string::npos && group0 != std::string::npos &&
                                    group1 != std::string::npos && group0 < wrapper_end && group1 < wrapper_end);
  }
  EXPECT_TRUE(has_full_repr);
  EXPECT_FALSE(has_key_only_repr);
  EXPECT_TRUE(has_both_group_emitters);
}

TEST_F(TestCodegenTiling, FinalTilingKeepsCoreSelectionFreeOfObservabilityWork) {
  const auto fused_schedule_result =
      this->GenBasicFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")}, af::Symbol(1));
  codegen_func_ = att::GenTilingImplAutoFuseV3;
  const auto tensorflow_files = this->Generate(fused_schedule_result, {}, "", "0");
  const auto core_file = std::find_if(tensorflow_files.cbegin(), tensorflow_files.cend(), [](const auto &file) {
    return file.second.find("bool GetTilingCore(") != std::string::npos;
  });
  ASSERT_NE(core_file, tensorflow_files.cend());
  const auto wrapper_file = std::find_if(tensorflow_files.cbegin(), tensorflow_files.cend(), [](const auto &file) {
    return file.second.find("bool GetTiling(") != std::string::npos &&
           file.second.find("ShouldEmitFinalTiling") != std::string::npos &&
           file.second.find("if (!final_summary.groups.empty())") != std::string::npos;
  });
  ASSERT_NE(wrapper_file, tensorflow_files.cend());
  const size_t core_begin = core_file->second.find("bool GetTilingCore(");
  ASSERT_NE(core_begin, std::string::npos);
  const size_t core_end = core_file->second.find("\nbool GetTiling(", core_begin + 1U);
  const std::string core_source = core_file->second.substr(core_begin, core_end - core_begin);
  EXPECT_EQ(core_source.find("ShouldEmitFinalTiling"), std::string::npos);
  EXPECT_EQ(core_source.find("EmitFinalTiling"), std::string::npos);
  EXPECT_EQ(core_source.find("FinalTilingSummary"), std::string::npos);

  const std::string &wrapper_source = wrapper_file->second;
  EXPECT_NE(wrapper_source.find("ShouldEmitFinalTiling"), std::string::npos);
  EXPECT_NE(wrapper_source.find("EmitFinalTilingSummary"), std::string::npos);
  EXPECT_NE(wrapper_source.find("FinalTilingObservationCallGuard"), std::string::npos);
  const size_t reset_pos = wrapper_source.find("FinalTilingObservationCallGuard final_tiling_observation_guard");
  const size_t core_call_pos = wrapper_source.find("const bool ret = GetTilingCore(");
  ASSERT_NE(reset_pos, std::string::npos);
  ASSERT_NE(core_call_pos, std::string::npos);
  EXPECT_LT(reset_pos, core_call_pos);
  EXPECT_NE(core_file->second.find("bool GetTilingCore("), std::string::npos);
  EXPECT_NE(wrapper_source.find("if (!final_summary.groups.empty())"), std::string::npos);
  EXPECT_NE(core_file->second.find("void EmitFinalTilingByCase("), std::string::npos);
}

TEST_F(TestCodegenTiling, SingleGroupFinalTilingEmitsRuntimeObservation) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")}, af::Symbol(1));
  fused_schedule_result.node_idx_to_scheduled_results[0].resize(1);
  codegen_func_ = att::GenTilingImplAutoFuseV3;
  const auto tensorflow_files = this->Generate(fused_schedule_result, {}, "", "0");

  bool has_observe_begin = false;
  bool has_observe_reset = false;
  bool has_runtime_emitter_call = false;
  for (const auto &[name, source] : tensorflow_files) {
    (void)name;
    has_observe_begin = has_observe_begin ||
                        source.find("const bool emit_final_tiling = ShouldEmitFinalTiling();") != std::string::npos;
    has_observe_reset =
        has_observe_reset ||
        source.find("FinalTilingObservationCallGuard final_tiling_observation_guard") != std::string::npos;
    has_runtime_emitter_call =
        has_runtime_emitter_call ||
        source.find("EmitFinalTilingByCase(tiling_data, tiling_data.get_block_dim(), \"runtime\"") != std::string::npos;
  }
  EXPECT_TRUE(has_observe_begin);
  EXPECT_TRUE(has_observe_reset);
  EXPECT_TRUE(has_runtime_emitter_call);

  const auto inductor_files = this->GenerateForInductor(fused_schedule_result);
  const auto &entry = inductor_files.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_NE(entry.find("optiling::EmitFinalTilingByCase("), std::string::npos);
}

TEST_F(TestCodegenTiling, FinalTilingUsesSelectedCaseAndStructuredPipeInterface) {
  const auto fused_schedule_result =
      this->GenBasicFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")}, af::Symbol(1));
  codegen_func_ = att::GenTilingImplAutoFuseV3;
  const auto tensorflow_files = this->Generate(fused_schedule_result, {}, "", "0");
  bool has_selected_case_factory = false;
  bool has_selection_case_factory = false;
  bool has_selected_sub_case_state = false;
  bool has_selected_sub_case_reset = false;
  bool has_structured_pipe_interface = false;
  bool has_axes_pipe_estimate = false;
  bool has_raw_case_pointer_pipe_call = false;
  for (const auto &[name, source] : tensorflow_files) {
    (void)name;
    has_selected_case_factory =
        has_selected_case_factory ||
        source.find("GetSelectedTilingImplPtr(static_cast<uint32_t>(final_case_id), corenum") != std::string::npos;
    has_selection_case_factory =
        has_selection_case_factory ||
        source.find("GetSelectedTilingImplPtr(static_cast<uint32_t>(snapshot.case_id), tiling_data.get_block_dim()") !=
            std::string::npos;
    has_selected_sub_case_state =
        has_selected_sub_case_state || source.find("CommitCurrentFinalTilingSelection(") != std::string::npos;
    has_selected_sub_case_reset =
        has_selected_sub_case_reset || source.find("ResetCurrentFinalTilingSelection()") != std::string::npos;
    has_structured_pipe_interface =
        has_structured_pipe_interface || source.find("CollectPipeEstimates(tiling_data") != std::string::npos;
    has_axes_pipe_estimate =
        has_axes_pipe_estimate ||
        source.find("GetTilingDataPerfStatic(PipeType::AIV_MTE2, tiling_data)") != std::string::npos;
    has_raw_case_pointer_pipe_call =
        has_raw_case_pointer_pipe_call || source.find("final_case_impl->GetAIV_") != std::string::npos;
  }
  EXPECT_TRUE(has_selected_case_factory);
  EXPECT_TRUE(has_selection_case_factory);
  EXPECT_TRUE(has_selected_sub_case_state);
  EXPECT_TRUE(has_selected_sub_case_reset);
  EXPECT_TRUE(has_structured_pipe_interface);
  EXPECT_TRUE(has_axes_pipe_estimate);
  EXPECT_FALSE(has_raw_case_pointer_pipe_call);
}

TEST_F(TestCodegenTiling, SplitHeaderGenerateForInductorShouldEmitHeaderKeysAndCppIncludes) {
  enable_autofuse_pgo_ = false;
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")});
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);

  EXPECT_NE(tiling_files.find("TilingHead"), tiling_files.end());
  EXPECT_NE(tiling_files.find("TilingStateHeader"), tiling_files.end());
  EXPECT_NE(tiling_files.find("TilingLogHeader"), tiling_files.end());
  EXPECT_NE(tiling_files.find("TilingPgoHeader"), tiling_files.end());
  EXPECT_NE(tiling_files.find("TilingSolverHeader"), tiling_files.end());
  EXPECT_NE(tiling_files.find("TilingApiHeader"), tiling_files.end());
  EXPECT_EQ(tiling_files.find("TilingBaseHeader"), tiling_files.end());
  EXPECT_EQ(tiling_files.find("TilingEntryHeader"), tiling_files.end());
  EXPECT_EQ(tiling_files.find("TilingTailHeader"), tiling_files.end());

  const auto &state_header = tiling_files.at("TilingStateHeader");
  const auto &solver_header = tiling_files.at("TilingSolverHeader");
  const auto &api_header = tiling_files.at("TilingApiHeader");
  EXPECT_EQ(state_header.find("#include \"autofuse_tiling_func_"), std::string::npos);
  EXPECT_EQ(solver_header.find("#include \"autofuse_tiling_func_"), std::string::npos);
  EXPECT_EQ(api_header.find("get_g_basen_basem_align"), std::string::npos);
  EXPECT_EQ(api_header.find("set_g_basen_basem_align"), std::string::npos);

  ASSERT_NE(tiling_files.find(codegen::kTilingDefAndConstIdentify), tiling_files.end());
  const auto &entry = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_NE(entry.find("#include \"autofuse_tiling_data.h\""), std::string::npos);
  EXPECT_NE(entry.find("#include \"autofuse_tiling_func_log.h\""), std::string::npos);
  EXPECT_NE(entry.find("#include \"autofuse_tiling_func_pgo.h\""), std::string::npos);
  EXPECT_NE(entry.find("#include \"autofuse_tiling_func_api.h\""), std::string::npos);
  EXPECT_EQ(entry.find("#include \"autofuse_tiling_func_solver.h\""), std::string::npos);
  EXPECT_EQ(entry.find("#include \"autofuse_tiling_func_common.h\""), std::string::npos);
  EXPECT_EQ(entry.find("#include \"exe_graph/runtime/tiling_context.h\""), std::string::npos);
  EXPECT_EQ(entry.find("exe_graph/runtime/infer_shape_context.h"), std::string::npos);
  EXPECT_EQ(entry.find("acl/acl.h"), std::string::npos);
  EXPECT_NE(entry.find("#include \"autofuse_tiling_func_api.h\"\n\nusing namespace optiling;"), std::string::npos);
  EXPECT_EQ(entry.find("IsEqual(kept.modeled_perf"), std::string::npos);
  ExpectSystemHeaders(entry,
                      {"algorithm", "cfloat", "cmath", "cstddef", "cstdint", "map", "ostream", "sstream", "string",
                       "unordered_map", "utility", "vector"},
                      {"array", "cstdlib", "fstream", "functional", "memory", "securec.h", "unordered_set"});

  const auto solver_iter = tiling_files.find("solver_func");
  if (solver_iter != tiling_files.end()) {
    const auto &solver = solver_iter->second;
    EXPECT_NE(solver.find("#include \"autofuse_tiling_func_log.h\""), std::string::npos);
    EXPECT_NE(solver.find("#include \"autofuse_tiling_func_solver.h\""), std::string::npos);
    EXPECT_EQ(solver.find("#include \"autofuse_tiling_func_common.h\""), std::string::npos);
  }
}

TEST_F(TestCodegenTiling, SplitHeaderInductorFixpipShouldNotReferencePgoHeader) {
  enable_autofuse_pgo_ = false;
  codegen_func_ = att::GenTilingImplAutoFuseV3;
  for (const bool is_dynamic : {false, true}) {
    SCOPED_TRACE(is_dynamic);
    af::AscGraph graph("fixpip_matmul");
    CreateMatmulGraph(graph, is_dynamic);
    ascir::ScheduledResult scheduled_result;
    scheduled_result.cube_type = ascir::CubeTemplateType::kFixpip;
    scheduled_result.schedule_groups.resize(1U);
    scheduled_result.schedule_groups[0].impl_graphs.push_back(graph);
    ascir::FusedScheduledResult fused_schedule_result;
    fused_schedule_result.fused_graph_name = af::AscendString(graph.GetName().c_str());
    fused_schedule_result.input_nodes = {graph.FindNode("data0"), graph.FindNode("data1")};
    fused_schedule_result.output_nodes = {graph.FindNode("output")};
    fused_schedule_result.node_idx_to_scheduled_results = {{scheduled_result}};
    ASSERT_TRUE(ascgen_utils::IsJustCubeFixpip(fused_schedule_result));

    const auto tiling_files = this->GenerateForInductor(fused_schedule_result);
    EXPECT_EQ(tiling_files.count(codegen::kTilingPgoHeaderIdentify), 0U);
    ASSERT_NE(tiling_files.find(codegen::kTilingDefAndConstIdentify), tiling_files.end());
    const auto &entry = tiling_files.at(codegen::kTilingDefAndConstIdentify);
    EXPECT_NE(entry.find("extern \"C\" int64_t AutofuseTiling("), std::string::npos);
    EXPECT_NE(entry.find("CallCubeTiling("), std::string::npos);
    EXPECT_EQ(entry.find("optiling::GetTiling("), std::string::npos);
    EXPECT_NE(entry.find("tiling->cv_tiling_data.fusion_mode = 1;"), std::string::npos);
    EXPECT_NE(entry.find("*blockDim = cube_block_dim;"), std::string::npos);
    EXPECT_NE(entry.find("*workspaceSize = static_cast<uint64_t>(ws_size);"), std::string::npos);
    const auto tiling_data = codegen::TilingData("Autofuse").Generate(fused_schedule_result, true);
    EXPECT_NE(tiling_data.find("struct CVAutofuseTilingData {"), std::string::npos);
    EXPECT_NE(tiling_data.find("matmul_tiling_data[MATMUL_TILING_DATA_STORAGE_SIZE]"), std::string::npos);
    for (const auto &[key, source] : tiling_files) {
      EXPECT_EQ(source.find(codegen::kTilingPgoHeaderInclude), std::string::npos) << key;
      EXPECT_EQ(source.find("optiling::EmitFinalTilingByCase("), std::string::npos) << key;
      EXPECT_EQ(source.find("optiling::GetTilingCore("), std::string::npos) << key;
    }
  }
}

TEST_F(TestCodegenTiling, CubeCallBindsOperandEdgesInsteadOfAllBoundaryInputs) {
  af::AscGraph graph("cube_operand_binding");
  CreateMatmulGraph(graph, false);
  graph.FindNode("data0")->outputs[0].attr.mem.tensor_id = 11;
  graph.FindNode("data1")->outputs[0].attr.mem.tensor_id = 22;
  codegen::Kernel kernel("cube_operand_binding");
  kernel.tpipe.is_inductor = true;
  kernel.tpipe.cv_fusion_type = ascir::CubeTemplateType::kFixpip;
  kernel.inputs.emplace_back(codegen::GM_ADDR("unused"));
  kernel.inputs.emplace_back(codegen::GM_ADDR("rhs"));
  kernel.inputs.emplace_back(codegen::GM_ADDR("lhs"));
  kernel.input_tensors = {99, 22, 11};
  kernel.outputs.emplace_back(codegen::GM_ADDR("result"));
  auto call = kernel.GenCubeTilingFuncCall(graph);
  EXPECT_NE(call.find(">(lhs, rhs, nullptr, nullptr, result, "), std::string::npos);
  EXPECT_EQ(call.find("unused"), std::string::npos);

  // Both native slots remain present when the operands share one GM tensor.
  graph.FindNode("data1")->outputs[0].attr.mem.tensor_id = 11;
  call = kernel.GenCubeTilingFuncCall(graph);
  EXPECT_NE(call.find(">(lhs, lhs, nullptr, nullptr, result, "), std::string::npos);
}

TEST_F(TestCodegenTiling, InductorFixpipShouldUseNativeCubeWithoutVectorCallbacks) {
  for (const bool is_dynamic : {false, true}) {
    SCOPED_TRACE(is_dynamic);
    af::AscGraph graph("fixpip_native");
    CreateMatmulGraph(graph, is_dynamic);
    optimize::Optimizer optimizer(optimize::OptimizerOptions{});
    ascir::FusedScheduledResult fused;
    ASSERT_EQ(optimizer.Optimize(graph, fused), af::SUCCESS);
    ASSERT_TRUE(ascgen_utils::IsJustCubeFixpip(fused));
    codegen::Codegen generator(codegen::CodegenOptions{});
    codegen::CodegenResult result;
    ASSERT_EQ(generator.GenerateForInductor(fused, result), af::SUCCESS);
    EXPECT_NE(result.tiling_data.find("struct CVAutofuseTilingData {"), std::string::npos);
    EXPECT_NE(result.kernel.find("const CVTilingT &tilingGM"), std::string::npos);
    EXPECT_EQ(result.kernel.find("mat_mul_v3_fusion"), std::string::npos);
    EXPECT_EQ(result.kernel.find("CV_FUSION_ADDR"), std::string::npos);
    EXPECT_EQ(result.kernel.find("class TensorCVBlockMmad"), std::string::npos);
    EXPECT_NE(result.kernel.find("#define ASCENDC_TPL_KERNEL"), std::string::npos);
  }
}

TEST_F(TestCodegenTiling, InductorFixpipBmmViewMaterializesBeforeNativeCall) {
  af::AscGraph graph("fixpip_bmm_view");
  CreateFixpipBmmViewGraph(graph);
  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  ascir::FusedScheduledResult fused;
  ASSERT_EQ(optimizer.Optimize(graph, fused), af::SUCCESS);
  ASSERT_TRUE(ascgen_utils::IsJustCubeFixpip(fused));
  ASSERT_NE(codegen::FindBmmInputView(fused), nullptr);
  EXPECT_EQ(codegen::GetKernelTaskType(fused), ascgen_utils::kKernelTaskTypeAICOnly);
  EXPECT_EQ(codegen::GetKernelTaskType(fused, true), ascgen_utils::kKernelTaskTypeMixAICOneTwo);
  std::stringstream budget_helpers;
  codegen::AppendCvCoreLimitHelperDefs(budget_helpers, fused, true);
  EXPECT_NE(budget_helpers.str().find("aiv_limit / kCvTaskRatio"), std::string::npos);
  codegen::Codegen generator(codegen::CodegenOptions{});
  codegen::CodegenResult result;
  ASSERT_EQ(generator.GenerateForInductor(fused, result), af::SUCCESS);
  const auto declaration = result.kernel.find("GM_ADDR cv_bmm_input = ");
  const auto materialize = result.kernel.find("CvMaterializeBmmInput<", declaration);
  const auto native_call = result.kernel.find("batch_mat_mul_v3<", materialize);
  ASSERT_NE(declaration, std::string::npos);
  ASSERT_NE(materialize, std::string::npos);
  ASSERT_NE(native_call, std::string::npos);
  EXPECT_LT(declaration, materialize);
  EXPECT_LT(materialize, native_call);
  EXPECT_NE(result.kernel.find("if constexpr (MIX_MODE == 0) {"), std::string::npos);
  EXPECT_NE(result.kernel.find("KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2)"), std::string::npos);
  const auto &entry = result.tiling;
  const auto reset = entry.find("tiling->cv_tiling_data = {};");
  const auto call = entry.find("if (!CallCubeTiling(", reset);
  ASSERT_NE(reset, std::string::npos);
  ASSERT_NE(call, std::string::npos);
  EXPECT_LT(reset, call);
  EXPECT_EQ(entry.find("tiling->cv_tiling_data = {};", call), std::string::npos);

  for (const auto *arch : {"9201", "9202"}) {
    ASSERT_EQ(att::soc_perf_test::SetSocPerfTestPlatform(arch, att::soc_perf_test::kSocEmpty), af::SUCCESS);
    for (const bool launch_decouple : {false, true}) {
      SCOPED_TRACE(arch);
      SCOPED_TRACE(launch_decouple);
      codegen::CodegenResult single_aiv_result;
      ASSERT_EQ(generator.GenerateForInductor(fused, single_aiv_result, launch_decouple), af::SUCCESS);
      EXPECT_NE(single_aiv_result.kernel.find("KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1)"), std::string::npos);
      EXPECT_EQ(single_aiv_result.kernel.find("KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2)"), std::string::npos);
      EXPECT_NE(single_aiv_result.kernel.find("CvMaterializeBmmInput<"), std::string::npos);
      EXPECT_NE(single_aiv_result.tiling.find("constexpr uint32_t kCvTaskRatio = 1U;"), std::string::npos);
    }
  }
}

TEST_F(TestCodegenTiling, SplitHeaderApiTilingSourceShouldIncludeApiHeaders) {
  ge::PlatformContext::GetInstance().SetPlatform("2201");
  codegen_func_ = att::GenTilingImplAutoFuseV3;
  auto fused_schedule_result = GenSingleGroupFusedScheduleResultWithApiTilingField();
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);

  bool found_api_source = false;
  for (const auto &[key, source] : tiling_files) {
    if (key == "TilingHead" || source.find("GetConfusionTranspose") == std::string::npos) {
      continue;
    }
    found_api_source = true;
    EXPECT_NE(source.find("#include \"graph/tensor.h\""), std::string::npos);
    EXPECT_NE(source.find("#ifndef AUTOFUSE_CONFUSION_TRANSPOSE_TILING_DEFS"), std::string::npos);
    EXPECT_NE(source.find("const uint32_t ONE_BLK_SIZE = 32;"), std::string::npos);
    EXPECT_NE(source.find("const uint32_t BLOCK_CUBE = 16;"), std::string::npos);
  }
  EXPECT_TRUE(found_api_source);
}

TEST_F(TestCodegenTiling, SplitHeaderGenerateForTfShouldGuardRuntimeHeadersForCceKtTest) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")}, af::Symbol(1));
  const std::map<std::string, std::string> shape_info;
  auto tiling_files = this->Generate(fused_schedule_result, shape_info, ".", "10");

  ASSERT_NE(tiling_files.find(codegen::kTilingDefAndConstIdentify), tiling_files.end());
  const auto &entry = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  const std::string guarded_headers =
      "#ifndef __CCE_KT_TEST__\n"
      "#include \"exe_graph/runtime/tiling_context.h\"\n"
      "#include \"tiling/platform/platform_ascendc.h\"\n"
      "#endif\n";
  EXPECT_NE(entry.find(guarded_headers), std::string::npos);
  EXPECT_EQ(entry.find("#include \"platform_ascendc.h\""), std::string::npos);

  const auto tiling_call = entry.find("auto ret = AutofuseTilingWithConfig");
  const auto failure_check = entry.find("if (ret != 0) {", tiling_call);
  const auto set_block_dim = entry.find("context->SetBlockDim(block_dim);", tiling_call);
  ASSERT_NE(tiling_call, std::string::npos);
  ASSERT_NE(failure_check, std::string::npos);
  ASSERT_NE(set_block_dim, std::string::npos);
  EXPECT_LT(failure_check, set_block_dim);
}

TEST_F(TestCodegenTiling, SplitHeaderGenerateForPgoShouldIncludeDirectEntryDependencies) {
  enable_autofuse_pgo_ = true;
  codegen_func_ = att::GenTilingImplAutoFuseV3;
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")}, af::Symbol(1));
  const std::map<std::string, std::string> shape_info;
  auto tiling_files = this->Generate(fused_schedule_result, shape_info, ".", "10");

  ASSERT_NE(tiling_files.find(codegen::kTilingDefAndConstIdentify), tiling_files.end());
  const auto &entry = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_NE(entry.find("#include <fstream>"), std::string::npos);
  EXPECT_NE(entry.find("#include <securec.h>"), std::string::npos);
  EXPECT_NE(entry.find("#include <unordered_set>"), std::string::npos);
  EXPECT_NE(entry.find("#include \"exe_graph/runtime/tiling_context.h\""), std::string::npos);
  EXPECT_NE(entry.find("#include \"autofuse_tiling_func_pgo.h\""), std::string::npos);
  EXPECT_NE(entry.find("#include \"autofuse_tiling_func_solver.h\""), std::string::npos);

  bool found_pgo_core_budget_check = false;
  bool found_pgo_config_validation = false;
  bool found_pgo_tiling_isolation = false;
  bool found_pgo_final_tiling = false;
  for (const auto &[name, source] : tiling_files) {
    (void)name;
    if (source.find("Loaded PGO block_dim %u is outside core budget [1, %u]") != std::string::npos) {
      found_pgo_core_budget_check = true;
    }
    if (source.find("for (size_t index = 0; index < expect_num; ++index)") != std::string::npos &&
        source.find("Invalid PGO tiling data length.") != std::string::npos &&
        source.find("memcpy_s(&tiling_data, sizeof(tiling_data), tiling_i32.data(), sizeof(tiling_data)) != EOK") !=
            std::string::npos) {
      found_pgo_config_validation = true;
    }
    if (source.find("auto pgo_tiling = *tiling;") != std::string::npos &&
        source.find("PGOGetTilingKey(config_file, pgo_tiling)") != std::string::npos &&
        source.find("*tiling = pgo_tiling;") != std::string::npos) {
      found_pgo_tiling_isolation = true;
    }
    found_pgo_final_tiling = found_pgo_final_tiling ||
                             source.find("EmitFinalTilingByCase(*tiling") != std::string::npos ||
                             source.find("EmitFinalTilingForPgo(*tiling") != std::string::npos;
  }
  EXPECT_TRUE(found_pgo_core_budget_check);
  EXPECT_TRUE(found_pgo_config_validation);
  EXPECT_TRUE(found_pgo_tiling_isolation);
  EXPECT_TRUE(found_pgo_final_tiling);
}

TEST_F(TestCodegenTiling, SplitHeaderGenerateForInductorPgoShouldIncludeDirectEntryDependencies) {
  enable_autofuse_pgo_ = true;
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol(64), af::Symbol(128)});
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);

  ASSERT_NE(tiling_files.find(codegen::kTilingDefAndConstIdentify), tiling_files.end());
  const auto &entry = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_NE(entry.find("optiling::IsEqual"), std::string::npos);
  EXPECT_NE(entry.find("#include <fstream>"), std::string::npos);
  EXPECT_NE(entry.find("#include <unordered_set>"), std::string::npos);
  EXPECT_NE(entry.find("#include <securec.h>"), std::string::npos);
  EXPECT_NE(entry.find("#include \"autofuse_tiling_func_solver.h\""), std::string::npos);
}

TEST_F(TestCodegenTiling, SplitHeaderFallbackShouldEmitUsableApiAndPgoHeaders) {
  codegen_func_ = nullptr;
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")});
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);

  ASSERT_NE(tiling_files.find(codegen::kTilingApiHeaderIdentify), tiling_files.end());
  ASSERT_NE(tiling_files.find(codegen::kTilingPgoHeaderIdentify), tiling_files.end());
  const auto &api_header = tiling_files.at(codegen::kTilingApiHeaderIdentify);
  const auto &pgo_header = tiling_files.at(codegen::kTilingPgoHeaderIdentify);
  EXPECT_NE(api_header.find("inline bool GetTiling("), std::string::npos);
  EXPECT_NE(api_header.find("inline bool PGOSearchTilingKey("), std::string::npos);
  EXPECT_NE(api_header.find("inline bool PGOByCoreNumSearchTilingKey("), std::string::npos);
  EXPECT_NE(api_header.find("struct FinalTilingGroupSelection;"), std::string::npos);
  EXPECT_NE(pgo_header.find("class PgoConfig"), std::string::npos);
  EXPECT_NE(pgo_header.find("struct SearchConfig"), std::string::npos);
  EXPECT_EQ(api_header.find("#include \"autofuse_tiling_func_"), std::string::npos);
  EXPECT_EQ(pgo_header.find("#include \"autofuse_tiling_func_"), std::string::npos);
}

TEST_F(TestCodegenTiling, GenerateForInductorTopnAbiShouldNotEmitOutputConfigsMetadataLogic) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")});
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_EQ(tiling_impl.find("std::map<std::string, std::string> solution_config;"), std::string::npos);
  EXPECT_EQ(tiling_impl.find("configs.push_back(solution_config);"), std::string::npos);
  EXPECT_EQ(tiling_impl.find("solution_config[\"canonical_repr\"]"), std::string::npos);
  EXPECT_EQ(tiling_impl.find("solution_config[\"topn_status\"]"), std::string::npos);
}

TEST_F(TestCodegenTiling, GenerateForInductorNonCubeShouldNotDuplicateImplGraphs) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")});
  ASSERT_FALSE(ascgen_utils::IsCubeFusedScheduled(fused_schedule_result));

  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);

  auto func_pos = tiling_impl.find("extern \"C\" uint64_t GetTilingKeyCount()");
  ASSERT_NE(func_pos, std::string::npos);
  auto func_end_pos = tiling_impl.find("}\n", func_pos);
  ASSERT_NE(func_end_pos, std::string::npos);
  auto return_two_pos = tiling_impl.find("  return 2;", func_pos);
  auto return_four_pos = tiling_impl.find("  return 4;", func_pos);

  EXPECT_LT(return_two_pos, func_end_pos);
  EXPECT_TRUE(return_four_pos == std::string::npos || return_four_pos > func_end_pos);
}

TEST_F(TestCodegenTiling, GenerateForInductorCvFusionShouldEmitCvTilingAndCubeWrapper) {
  auto graph = ascir::ShareGraph::LoadMatmulElewiseBrcFusedGraph();
  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  ascir::FusedScheduledResult fused_schedule_result;
  ASSERT_EQ(optimizer.Optimize(graph, fused_schedule_result), 0);
  ASSERT_TRUE(ascgen_utils::IsCubeFusedScheduled(fused_schedule_result));

  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  ASSERT_TRUE(tiling_files.find(codegen::kTilingApiHeaderIdentify) != tiling_files.end());
  ASSERT_TRUE(tiling_files.find(codegen::kTilingHeadIdentify) != tiling_files.end());
  ASSERT_TRUE(tiling_files.find(codegen::kCubeKernelTilingWrapperHpp) != tiling_files.end());
  ASSERT_TRUE(tiling_files.find(codegen::kCubeKernelTilingWrapperCpp) != tiling_files.end());
  EXPECT_TRUE(tiling_files.find("TilingDataLog") == tiling_files.end());

  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  const auto &api_header = tiling_files.at(codegen::kTilingApiHeaderIdentify);
  EXPECT_NE(api_header.find("int32_t get_g_basen_basem_align();"), std::string::npos);
  EXPECT_NE(api_header.find("void set_g_basen_basem_align(int32_t value);"), std::string::npos);
  const std::string base_align_defs = R"(
static int32_t g_basen_basem_align = 0;

int32_t get_g_basen_basem_align() {
  return g_basen_basem_align;
}

void set_g_basen_basem_align(int32_t value) {
  g_basen_basem_align = value;
}
)";
  const auto base_align_defs_pos = tiling_impl.find(base_align_defs);
  ASSERT_NE(base_align_defs_pos, std::string::npos);
  EXPECT_EQ(tiling_impl.find(base_align_defs, base_align_defs_pos + base_align_defs.size()), std::string::npos);
  EXPECT_NE(tiling_impl.find("CVAutofuseTilingData"), std::string::npos);
  EXPECT_NE(tiling_impl.find("CVTilingData"), std::string::npos);
  EXPECT_NE(tiling_impl.find("CallCubeTiling"), std::string::npos);
  EXPECT_NE(tiling_impl.find("AutofuseTiling("), std::string::npos);
  EXPECT_NE(tiling_impl.find("GenConstTilingData"), std::string::npos);
  EXPECT_NE(tiling_impl.find("autofuse_has_bias"), std::string::npos);
  EXPECT_NE(tiling_impl.find("autofuse_has_offset_w"), std::string::npos);
  EXPECT_EQ(tiling_impl.find("GenerateTopnSolutions"), std::string::npos);
  EXPECT_EQ(tiling_impl.find("GetModeledPerfForTesting"), std::string::npos);
  EXPECT_EQ(tiling_impl.find("AscirCompileAndLaunch"), std::string::npos);
  EXPECT_EQ(tiling_impl.find("GenAscirTilingAndLaunchFunc"), std::string::npos);
  EXPECT_EQ(tiling_impl.find("#include \"exe_graph/runtime/tiling_context.h\""), std::string::npos);
  EXPECT_EQ(tiling_impl.find("#include \"autofuse_cube_tiling_data.h\""), std::string::npos);
  EXPECT_NE(tiling_impl.find("#include \"cube_kernel_tiling_wrapper.h\""), std::string::npos);
  ExpectSystemHeaders(
      tiling_impl,
      {"algorithm", "cfloat", "cstddef", "cstdint", "cstring", "iomanip", "ostream", "sstream", "string", "vector"},
      {"array", "cmath", "cstdlib", "functional", "map", "memory", "unordered_map", "utility"});
}

TEST_F(TestCodegenTiling, CubeWrapperShouldPreserveTilingDataBytes) {
  const auto &wrapper_hpp = kCubeKernelTilingWrapperHppValue;
  const auto &wrapper_cpp = kCubeKernelTilingWrapperCppValue;
  const auto matmul_tiling_header_pos = wrapper_hpp.find("#include \"arch35/mat_mul_tiling_data.h\"");
  const auto autofuse_namespace_pos = wrapper_hpp.find("namespace autofuse {");
  EXPECT_NE(wrapper_hpp.find("std::vector<uint8_t> tiling_data;"), std::string::npos);
  ASSERT_NE(matmul_tiling_header_pos, std::string::npos);
  ASSERT_NE(autofuse_namespace_pos, std::string::npos);
  EXPECT_LT(matmul_tiling_header_pos, autofuse_namespace_pos);
  EXPECT_NE(wrapper_cpp.find("result.tiling_data.assign"), std::string::npos);
  EXPECT_NE(wrapper_cpp.find("raw_tiling_data->GetDataSize()"), std::string::npos);
  EXPECT_NE(wrapper_cpp.find("static std::mutex limits_mutex"), std::string::npos);
  EXPECT_NE(wrapper_cpp.find("cached_valid && cached_device_id == device_id"), std::string::npos);
  EXPECT_NE(wrapper_cpp.find("GetRuntimePlatformInfosByDevice(device_id, platform_info, true)"), std::string::npos);
  EXPECT_NE(wrapper_cpp.find("if (aic_num == 0U || aiv_num == 0U)"), std::string::npos);
  EXPECT_NE(wrapper_cpp.find("cached_aiv_num = aiv_num"), std::string::npos);
}

TEST_F(TestCodegenTiling, CubeWrapperShouldSupportBiasAndOffsetInputs) {
  const auto &wrapper_cpp = kCubeKernelTilingWrapperCppValue;
  EXPECT_NE(wrapper_cpp.find("MakeMatMulInputInstanceNum(request.matmul_attrs.has_bias"), std::string::npos);
  EXPECT_NE(wrapper_cpp.find("key.input2_shape = GetRuntimeShape(request.inputs[2]);"), std::string::npos);
  EXPECT_NE(wrapper_cpp.find("key.input3_shape = GetRuntimeShape(request.inputs[3]);"), std::string::npos);
  EXPECT_NE(wrapper_cpp.find("key.input_num = request.inputs.size();"), std::string::npos);
  EXPECT_NE(wrapper_cpp.find("inputs->size() >= 2 && inputs->size() <= 4"), std::string::npos);
  EXPECT_NE(wrapper_cpp.find("has_bias = AttrAsBool(attr);"), std::string::npos);
  EXPECT_NE(wrapper_cpp.find("has_offset_w = AttrAsBool(attr);"), std::string::npos);
  EXPECT_NE(wrapper_cpp.find("if (attrs.has_offset_w && input_index < inputs.size())"), std::string::npos);
  EXPECT_NE(wrapper_cpp.find("BuildMatMulInputSlots(request.inputs, request.matmul_attrs)"), std::string::npos);
  EXPECT_NE(wrapper_cpp.find("if (input == nullptr)"), std::string::npos);
  EXPECT_NE(wrapper_cpp.find("input2_dtype = inputs[2U].dtype;"), std::string::npos);
  EXPECT_NE(wrapper_cpp.find("input3_format = inputs[3U].format;"), std::string::npos);
  EXPECT_NE(wrapper_cpp.find("input_tensors_storage.reserve(input_slots.size());"), std::string::npos);
  EXPECT_NE(wrapper_cpp.find("for (const auto *input : input_slots)"), std::string::npos);
  EXPECT_NE(wrapper_cpp.find("DtypeToGeDataType(input.dtype) == ge::DT_UNDEFINED"), std::string::npos);
  EXPECT_NE(wrapper_cpp.find("ge::Format input_format = FormatToGeFormat(input->format);"), std::string::npos);
  EXPECT_NE(wrapper_cpp.find("size_t input_desc_index = 2U;"), std::string::npos);
  EXPECT_NE(wrapper_cpp.find("if (input_slots[2U] != nullptr)"), std::string::npos);
  EXPECT_NE(wrapper_cpp.find("if (input_slots[3U] != nullptr)"), std::string::npos);
  EXPECT_EQ(wrapper_cpp.find(".InputTensorDesc(2, input_slots[2U]"), std::string::npos);
  EXPECT_EQ(wrapper_cpp.find(".InputTensorDesc(3,"), std::string::npos);
}

TEST_F(TestCodegenTiling, MultiGroupInductorShouldContainTopnMainOutputAbi) {
  auto fused_schedule_result = GenMultiGroupFusedScheduleResult();
  auto res = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(res.find(codegen::kTilingDefAndConstIdentify) != res.end());
  const auto &tiling_impl = res.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_NE(tiling_impl.find("extern \"C\" int64_t GenerateTopnSolutions("), std::string::npos);
  EXPECT_NE(tiling_impl.find("const std::vector<std::map<std::string, std::string>> &input_configs"),
            std::string::npos);
  EXPECT_NE(tiling_impl.find("std::vector<AutofuseTilingData> &tiling_datas"), std::string::npos);
  EXPECT_NE(tiling_impl.find("std::vector<int64_t> &workspaces"), std::string::npos);
  EXPECT_NE(tiling_impl.find("std::vector<int64_t> &block_dims"), std::string::npos);
}

TEST_F(TestCodegenTiling, MultiGroupTopnShouldSetShapeDimOnGroupTilingData) {
  auto fused_schedule_result = GenMultiGroupFusedScheduleResultWithSizeVar("ks0");
  auto res = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(res.find(codegen::kTilingDefAndConstIdentify) != res.end());
  const auto &tiling_impl = res.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_EQ(tiling_impl.find("search_tiling.set_ks0("), std::string::npos);
  EXPECT_NE(tiling_impl.find("search_tiling.graph0_result0_g0_tiling_data.set_ks0(ks0);"), std::string::npos);
  EXPECT_NE(tiling_impl.find("search_tiling.graph0_result0_g1_tiling_data.set_ks0(ks0);"), std::string::npos);
}

TEST_F(TestCodegenTiling, MultiGroupInductorShouldContainReprAbi) {
  auto fused_schedule_result = GenMultiGroupFusedScheduleResult();
  auto res = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(res.find(codegen::kTilingDefAndConstIdentify) != res.end());
  const auto &tiling_impl = res.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_NE(tiling_impl.find("std::string GetTilingDataRepr(const AutofuseTilingData *tiling_data)"),
            std::string::npos);
}

TEST_F(TestCodegenTiling, TestMatmulElemwiseDynamicShapeFuse) {
  af::AscGraph graph("matmul_elemwise_pro");
  CreateMatmulElemwiseGraph(graph, true);

  af::AscGraph mm_graph("mutmul");
  CreateMatmulGraph(mm_graph, true);
  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  ascir::FusedScheduledResult fused_schedule_result;
  EXPECT_EQ(optimizer.Optimize(graph, fused_schedule_result), 0);

  ascir::ScheduleGroup schedule_group2;
  schedule_group2.impl_graphs.push_back(mm_graph);
  fused_schedule_result.node_idx_to_scheduled_results[0][0].schedule_groups.push_back(schedule_group2);
  fused_schedule_result.node_idx_to_scheduled_results[0][0].cube_type = ascir::CubeTemplateType::kUBFuse;

  std::map<std::string, std::string> shape_info;
  shape_info["s0"] = "64";
  shape_info["s1"] = "64";
  auto res = this->Generate(fused_schedule_result, shape_info, "", "0");

  const auto &source = res.at("tiling_def_and_tiling_const");
  EXPECT_EQ(source.find("CUBE_WORKSPACE_SIZE"), std::string::npos);
  EXPECT_EQ(source.find("api_workspace_size"), std::string::npos);
  EXPECT_NE(source.find("GetLibApiWorkSpaceSize"), std::string::npos);
  EXPECT_EQ(source.find("workspace_with_api_size"), std::string::npos);
  EXPECT_EQ(CountOccurrences(source, "*context->GetWorkspaceSizes(1) = workspace_size;"), 1U);

  std::fstream tiling_func("Mutmul_fuse_tiling_func.cpp", std::ios::out);
  tiling_func << source;

  auto pos = source.find("TilingResult result = wrapper.DoMatMulTiling(");
  ASSERT_NE(pos, std::string::npos);
  EXPECT_NE(source.find("std::memcpy(&tiling_data->matmul_tiling_data"), std::string::npos);
}

TEST_F(TestCodegenTiling, CvCommonOnlyAttInputExcludesCubeGroups) {
  af::AscGraph graph("cv_common_only");
  ascir::ShareGraph::CreateMatmulOutputBroadcastGraph(graph, ascir::CvBroadcastShapeMode::kStatic);
  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  ascir::FusedScheduledResult fused;
  ASSERT_EQ(optimizer.Optimize(graph, fused), af::SUCCESS);
  for (auto &results : fused.node_idx_to_scheduled_results) {
    results.erase(std::remove_if(results.begin(), results.end(),
                                 [](const ascir::ScheduledResult &result) {
                                   return result.cube_type != ascir::CubeTemplateType::kCommon;
                                 }),
                  results.end());
  }
  ASSERT_TRUE(ascgen_utils::IsCubeCommonFusedScheduled(fused));
  ASSERT_FALSE(ascgen_utils::IsCubeUBFusedScheduled(fused));
  const auto original = fused;
  ASSERT_EQ(ascgen_utils::ProcessCubeFusionResultDynamic(fused), af::SUCCESS);
  const auto host_body = this->GenCubeFusionTilingBodyInductor(original, fused, "");
  EXPECT_NE(host_body.find("for (size_t i = 0U;"), std::string::npos);
  EXPECT_NE(host_body.find("cv_tiling_data.fusion_mode = 1;"), std::string::npos);
  EXPECT_EQ(host_body.find("is_cv_ub_supported_key("), std::string::npos);
  for (const auto &results : fused.node_idx_to_scheduled_results) {
    for (const auto &result : results) {
      ASSERT_EQ(result.schedule_groups.size(), 1UL);
      for (const auto &impl : result.schedule_groups[0].impl_graphs) {
        ASSERT_FALSE(ascgen_utils::IsCubeType(impl));
        auto tuning_space = std::make_shared<att::TuningSpace>();
        att::AscendGraphParser parser(tuning_space);
        EXPECT_EQ(parser.GraphParser(impl), af::SUCCESS) << impl.GetName();
      }
    }
  }
  // The conversion must not remove the kernel-side Cube group from the source.
  ASSERT_EQ(original.node_idx_to_scheduled_results[0][0].schedule_groups.size(), 2UL);
  codegen::Codegen generator(codegen::CodegenOptions{});
  codegen::CodegenResult generated;
  ASSERT_EQ(generator.GenerateForInductor(original, generated), af::SUCCESS);
  EXPECT_FALSE(generated.kernel.empty());
  EXPECT_FALSE(generated.tiling.empty());
  EXPECT_EQ(generated.tiling.find("GetCvUbStageSize("), std::string::npos);
  EXPECT_NE(generated.kernel.find("class AutoFusionVector;"), std::string::npos);
  EXPECT_NE(generated.kernel.find("class AutoFusionVectorDB;"), std::string::npos);
}

static void CreateBmmOutputWidthGraph(af::AscGraph &graph, bool dynamic, bool broadcast_m = false,
                                      bool broadcast_n = true) {
  ascir::ShareGraph::CreateMatmulOutputBroadcastGraph(
      graph, dynamic ? ascir::CvBroadcastShapeMode::kDynamicN : ascir::CvBroadcastShapeMode::kStatic, broadcast_m,
      broadcast_n);
  const auto matmul = graph.FindNode("matmul");
  auto matmul_attr = matmul->attr.ir_attr->DownCastTo<af::ascir_op::MatMul::AscMatMulIrAttrDef>();
  int64_t transpose_a = 0, transpose_b = 0;
  ASSERT_EQ(matmul_attr->GetTranspose_x1(transpose_a), af::SUCCESS);
  ASSERT_EQ(matmul_attr->GetTranspose_x2(transpose_b), af::SUCCESS);
  matmul->GetOpDesc()->SetType(af::ascir_op::BatchMatMul::Type);
  auto bmm_attr = matmul->attr.ir_attr->DownCastTo<af::ascir_op::BatchMatMul::AscBatchMatMulIrAttrDef>();
  ASSERT_EQ(bmm_attr->SetAdj_x1(transpose_a), af::SUCCESS);
  ASSERT_EQ(bmm_attr->SetAdj_x2(transpose_b), af::SUCCESS);
  const auto batch = graph.CreateAxis("batch", af::Symbol(2));
  for (const auto &node : graph.GetAllNodes()) {
    node->attr.sched.axis.insert(node->attr.sched.axis.begin(), batch.id);
    for (auto &output : node->outputs()) {
      auto &tensor = output->attr;
      af::Expression stride = af::ops::One;
      for (const auto &repeat : tensor.repeats) {
        stride = stride * repeat;
      }
      tensor.axis.insert(tensor.axis.begin(), batch.id);
      tensor.repeats.insert(tensor.repeats.begin(), batch.size);
      tensor.strides.insert(tensor.strides.begin(), stride);
    }
  }
  ASSERT_EQ(optimize::AscGraphInfoComplete::CompleteApiInfo(graph), af::SUCCESS);
}

TEST_F(TestCodegenTiling, StaticBmmNmBroadcastOptsIntoPairedAivColumns) {
  for (const bool broadcast_m : {false, true}) {
    for (const bool broadcast_n : {false, true}) {
      if (!broadcast_m && !broadcast_n) {
        continue;
      }
      SCOPED_TRACE(::testing::Message() << "broadcast_m=" << broadcast_m << ", broadcast_n=" << broadcast_n);
      af::AscGraph graph("bmm_static_column_distribution");
      ASSERT_NO_FATAL_FAILURE(CreateBmmOutputWidthGraph(graph, false, broadcast_m, broadcast_n));
      optimize::Optimizer optimizer(optimize::OptimizerOptions{});
      ascir::FusedScheduledResult fused;
      ASSERT_EQ(optimizer.Optimize(graph, fused), af::SUCCESS);
      codegen::CodegenResult generated;
      codegen::Codegen generator(codegen::CodegenOptions{});
      ASSERT_EQ(generator.GenerateForInductor(fused, generated), af::SUCCESS);
      EXPECT_EQ(generated.kernel.find("kSplitNmColumns = true") != std::string::npos, broadcast_m && broadcast_n);
      if (broadcast_m && broadcast_n) {
        EXPECT_NE(generated.kernel.find("column_begin = second ? split_column : 0"), std::string::npos);
        EXPECT_NE(generated.kernel.find("source_batch * vector_batch_stride + column_begin + column"),
                  std::string::npos);
        EXPECT_NE(generated.kernel.find("vector_offset, cv_m_size, width"), std::string::npos);
      }
    }
  }
}

TEST_F(TestCodegenTiling, BmmRuntimeFullNRetryPreservesCapacityAndOriginalCandidate) {
  for (bool use_att : {false, true}) {
    SCOPED_TRACE(use_att);
    codegen_func_ = use_att ? att::GenTilingImplAutoFuseV3 : nullptr;
    for (bool dynamic : {false, true}) {
      SCOPED_TRACE(dynamic);
      af::AscGraph graph("bmm_full_n_retry");
      ASSERT_NO_FATAL_FAILURE(CreateBmmOutputWidthGraph(graph, dynamic));
      optimize::Optimizer optimizer(optimize::OptimizerOptions{});
      ascir::FusedScheduledResult fused;
      ASSERT_EQ(optimizer.Optimize(graph, fused), af::SUCCESS);
      ASSERT_TRUE(ascgen_utils::HasOnlyBmmNBroadcast(fused));
      const auto files = this->GenerateForInductor(fused);
      const auto &host = files.at(codegen::kTilingDefAndConstIdentify);
      EXPECT_NE(host.find(" || (key == 258)"), std::string::npos);
      EXPECT_NE(host.find("native->baseM) * native->iterBatchL0 + 1U"), std::string::npos);
      const auto launch = codegen::Kernel::GenKernelFuncCallForInductor(fused);
      EXPECT_NE(launch.find("_DISPATCH_BATCH_MATMUL(2, 0, 0, 0, 1, BatchMatMulV3IterBatchBasicTilingData)"),
                std::string::npos);
      EXPECT_NE(launch.find(" || (key == 258)"), std::string::npos);
      EXPECT_NE(launch.find("(key & ~0xF0LL) != 258 || mix_or_ub == 0"), std::string::npos);
      EXPECT_NE(host.find("(cube_tiling_key & ~0xF0LL) == 258 && !non_db"), std::string::npos);
      EXPECT_NE(host.find("wrapper.DoMatMulTiling(compile_info, inputs, outputs, attrs, true)"), std::string::npos);
      EXPECT_NE(
          host.find(std::string("optiling::") + (use_att ? "GetTilingCore" : "GetTiling") + "(candidate, ub_case)"),
          std::string::npos);
      EXPECT_NE(host.find("const int64_t cv_full_n = " + std::string(dynamic ? "n" : "256") + ";"), std::string::npos);
      EXPECT_NE(host.find("tiling->cube_m_stage_size = cv_selected_rows;"), std::string::npos);
      if (dynamic) {
        const auto ge_files = this->Generate(fused, {{"n", "65"}}, "", "0");
        EXPECT_NE(
            ge_files.at(codegen::kTilingDefAndConstIdentify).find("tiling->cube_m_stage_size = cv_selected_rows;"),
            std::string::npos);
      }
    }
  }
}

TEST_F(TestCodegenTiling, CvNBroadcastThreeAxisGraphGeneratesKernelAndTiling) {
  for (const auto mode : {ascir::CvBroadcastShapeMode::kStatic, ascir::CvBroadcastShapeMode::kDynamicN,
                          ascir::CvBroadcastShapeMode::kDynamic}) {
    SCOPED_TRACE(static_cast<int>(mode));
    af::AscGraph graph("cv_output_broadcast_three_axes");
    ascir::ShareGraph::CreateMatmulOutputBroadcastGraph(graph, mode);
    optimize::Optimizer optimizer(optimize::OptimizerOptions{});
    ascir::FusedScheduledResult fused;
    ASSERT_EQ(optimizer.Optimize(graph, fused), af::SUCCESS);
    ASSERT_TRUE(ascgen_utils::IsCubeUBFusedScheduled(fused));
    ASSERT_TRUE(ascir::HasCvBroadcast(fused));
    codegen::Codegen generator(codegen::CodegenOptions{});
    codegen::CodegenResult generated;
    ASSERT_EQ(generator.GenerateForInductor(fused, generated), af::SUCCESS);
    EXPECT_FALSE(generated.kernel.empty());
    EXPECT_FALSE(generated.tiling.empty());
    EXPECT_FALSE(generated.tiling_data.empty());
    const auto helper = generated.tiling.find("static inline uint32_t GetCvUbStageSize(");
    const auto selection = generated.tiling.find("uint32_t cv_width = GetCvUbStageSize(");
    ASSERT_NE(helper, std::string::npos);
    ASSERT_NE(selection, std::string::npos);
    EXPECT_LT(helper, selection);
    EXPECT_EQ(generated.tiling.find("static inline uint32_t GetCvUbStageSize(", helper + 1UL), std::string::npos);
    EXPECT_NE(generated.kernel.find("stageOffset + row * curAlignN"), std::string::npos);
    EXPECT_NE(generated.kernel.find("class AutoFusionVector;"), std::string::npos);
    EXPECT_NE(generated.kernel.find("class AutoFusionVectorDB;"), std::string::npos);
    EXPECT_NE(generated.kernel.find("using CvUbTilingT = CVAutofuseTilingDataT<MATMUL_TILING>"), std::string::npos);
    EXPECT_NE(generated.kernel.find("reinterpret_cast<const CvUbTilingT *>(&tiling_data->extern_tiling_data)"),
              std::string::npos);
    if (mode == ascir::CvBroadcastShapeMode::kStatic) {
      codegen::CodegenResult ge_generated;
      ASSERT_EQ(generator.Generate(fused, ge_generated), af::SUCCESS);
      EXPECT_NE(ge_generated.kernel.find("CV_UB_CASE_ID == 0"), std::string::npos);
      EXPECT_NE(ge_generated.kernel.find("CV_UB_CASE_ID == 1"), std::string::npos);
      EXPECT_NE(ge_generated.kernel.find("row += cv_m_size"), std::string::npos);
      EXPECT_NE(ge_generated.kernel.find("stage_size_type * KernelUtils::BlkAlign<uint8_t>(params.cv_n_tile)"),
                std::string::npos);
      EXPECT_NE(ge_generated.tiling.find("#define CV_UB_CASE_ID "), std::string::npos);
      EXPECT_NE(ge_generated.tiling.find("SelectCvBroadcastTiling"), std::string::npos);
      EXPECT_NE(ge_generated.tiling.find("(ub_size - 256 - cube_reserve) / row_capacity"), std::string::npos);
      const auto ge_helper = ge_generated.tiling.find("static inline uint32_t GetCvUbStageSize(");
      const auto ge_selection = ge_generated.tiling.find("GetCvUbStageSize(data, selected_case)");
      ASSERT_NE(ge_helper, std::string::npos);
      ASSERT_NE(ge_selection, std::string::npos);
      EXPECT_LT(ge_helper, ge_selection);
    }
  }
}

TEST_F(TestCodegenTiling, CvStaticMAndMNFullLoadGenerateKernelAndTiling) {
  for (const bool broadcast_n : {false, true}) {
    for (const bool chain : {false, true}) {
      if (chain && !broadcast_n) {
        continue;
      }
      SCOPED_TRACE(::testing::Message() << "broadcast_n=" << broadcast_n << ", chain=" << chain);
      af::AscGraph graph("cv_full_m_broadcast");
      ascir::ShareGraph::CreateMatmulOutputBroadcastGraph(graph, ascir::CvBroadcastShapeMode::kStatic, true,
                                                          broadcast_n, chain);
      optimize::Optimizer optimizer(optimize::OptimizerOptions{});
      ascir::FusedScheduledResult fused;
      ASSERT_EQ(optimizer.Optimize(graph, fused), af::SUCCESS);
      ASSERT_TRUE(ascgen_utils::IsCubeUBFusedScheduled(fused));
      ASSERT_TRUE(ascir::HasCvBroadcast(fused));
      codegen::Codegen generator(codegen::CodegenOptions{});
      codegen::CodegenResult generated;
      ASSERT_EQ(generator.GenerateForInductor(fused, generated), af::SUCCESS);
      EXPECT_FALSE(generated.tiling.empty());
      const auto helper = generated.tiling.find("static inline uint32_t GetCvUbStageSize(");
      ASSERT_NE(helper, std::string::npos);
      const auto selection = generated.tiling.find("if (GetCvUbStageSize(");
      ASSERT_NE(selection, std::string::npos);
      EXPECT_LT(helper, selection);
      EXPECT_EQ(generated.tiling.find("static inline uint32_t GetCvUbStageSize(", helper + 1UL), std::string::npos);
      EXPECT_NE(generated.kernel.find("column_begin"), std::string::npos);
      EXPECT_NE(generated.kernel.find("vector_offset, cv_m_size, width"), std::string::npos);
      const auto column_count = broadcast_n ? "column_count = !replicateScalar ? cv_n_size : "
                                              "(second ? cv_n_size - split_column : split_column)"
                                            : "column_count = curAivN";
      EXPECT_NE(generated.kernel.find(column_count), std::string::npos);
      EXPECT_NE(generated.tiling.find("static_cast<uint64_t>(128) *"), std::string::npos);
      codegen::CodegenResult ge_generated;
      ASSERT_EQ(generator.Generate(fused, ge_generated), af::SUCCESS);
      EXPECT_NE(ge_generated.tiling.find("SelectCvBroadcastTiling"), std::string::npos);
      EXPECT_NE(ge_generated.kernel.find("vector_offset, cv_m_size, width"), std::string::npos);
      EXPECT_NE(ge_generated.kernel.find(column_count), std::string::npos);
      const bool inductor_splits_nm_columns = generated.kernel.find("kSplitNmColumns = true") != std::string::npos;
      EXPECT_EQ(inductor_splits_nm_columns, broadcast_n);
      const bool ge_splits_nm_columns = ge_generated.kernel.find("kSplitNmColumns = true") != std::string::npos;
      EXPECT_EQ(ge_splits_nm_columns, broadcast_n);
      for (const auto *kernel : {&generated.kernel, &ge_generated.kernel}) {
        EXPECT_NE(kernel->find("KernelUtils::Min(cv_n_tile, column_count - column)"), std::string::npos);
        EXPECT_NE(kernel->find("column_begin + column"), std::string::npos);
        if (broadcast_n) {
          EXPECT_NE(kernel->find("column_begin = second ? split_column : 0"), std::string::npos);
        } else {
          EXPECT_NE(kernel->find("column_begin = offset % shapeN"), std::string::npos);
        }
      }
    }
  }
}

TEST_F(TestCodegenTiling, CvMAndMNBroadcastWithDynamicShapeKeepsCommonOnly) {
  for (const auto mode : {ascir::CvBroadcastShapeMode::kDynamicN, ascir::CvBroadcastShapeMode::kDynamic}) {
    for (const bool broadcast_n : {false, true}) {
      SCOPED_TRACE(::testing::Message() << "mode=" << static_cast<int>(mode) << ", broadcast_n=" << broadcast_n);
      af::AscGraph graph("cv_dynamic_m_broadcast");
      ascir::ShareGraph::CreateMatmulOutputBroadcastGraph(graph, mode, true, broadcast_n);
      optimize::Optimizer optimizer(optimize::OptimizerOptions{});
      ascir::FusedScheduledResult fused;
      ASSERT_EQ(optimizer.Optimize(graph, fused), af::SUCCESS);
      EXPECT_FALSE(ascgen_utils::IsCubeUBFusedScheduled(fused));
      EXPECT_TRUE(ascgen_utils::IsCubeCommonFusedScheduled(fused));
    }
  }
}

TEST_F(TestCodegenTiling, CvNBroadcastWithPaddedSideInputKeepsCommonOnly) {
  af::AscGraph graph("cv_n_broadcast_padded_side_input");
  ascir::ShareGraph::CreateMatmulOutputBroadcastGraph(graph, ascir::CvBroadcastShapeMode::kStatic);
  for (const auto *name : {"data2", "load2"}) {
    const auto node = graph.FindNode(name);
    ASSERT_NE(node, nullptr);
    node->outputs[0].attr.strides = {af::Symbol(257), af::ops::One};
  }
  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  ascir::FusedScheduledResult fused;
  ASSERT_EQ(optimizer.Optimize(graph, fused), af::SUCCESS);
  EXPECT_FALSE(ascgen_utils::IsCubeUBFusedScheduled(fused));
  EXPECT_TRUE(ascgen_utils::IsCubeCommonFusedScheduled(fused));
}

TEST_F(TestCodegenTiling, CvStaticMOutputWithDynamicKDoesNotGenerateUbCandidate) {
  af::AscGraph graph("cv_m_broadcast_dynamic_k");
  ascir::ShareGraph::CreateMatmulOutputBroadcastGraph(graph, ascir::CvBroadcastShapeMode::kStatic, true, false);
  const auto dynamic_k = graph.CreateSizeVar("dynamic_k");
  for (auto &axis : graph.GetAllAxis()) {
    if (axis->name == "k") {
      axis->size = dynamic_k;
    }
  }
  for (const auto &name : {"data", "load", "data1", "load1"}) {
    auto node = graph.FindNode(name);
    ASSERT_NE(node, nullptr);
    node->outputs[0].attr.repeats[(std::string(name) == "data" || std::string(name) == "load") ? 1 : 0] = dynamic_k;
  }
  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  ascir::FusedScheduledResult fused;
  ASSERT_EQ(optimizer.Optimize(graph, fused), af::SUCCESS);
  EXPECT_FALSE(ascgen_utils::IsCubeUBFusedScheduled(fused));
  EXPECT_TRUE(ascgen_utils::IsCubeCommonFusedScheduled(fused));
}

TEST_F(TestCodegenTiling, CvUbFragmentPaddingIsOptInAndPreservesConvAndSourceGraphs) {
  for (const bool is_conv : {false, true}) {
    for (const bool allow_fragment_padding : {false, true}) {
      af::AscGraph vector("vector");
      vector.CreateAxis("zt", af::Symbol("tile"));
      vector.GetAllAxis()[0]->type = af::Axis::kAxisTypeTileInner;
      ascir::ScheduledResult result;
      result.cube_type = ascir::CubeTemplateType::kUBFuse;
      ascir::ScheduleGroup vector_group;
      vector_group.impl_graphs.push_back(vector);
      result.schedule_groups.push_back(vector_group);
      if (is_conv) {
        af::AscGraph cube("conv");
        af::ascir_op::Conv2D conv("conv");
        cube.AddNode(conv);
        conv.attr.api.compute_type = af::ComputeType::kComputeCube;
        ascir::ScheduleGroup cube_group;
        cube_group.impl_graphs.push_back(cube);
        result.schedule_groups.push_back(cube_group);
      }
      ascir::FusedScheduledResult fused;
      fused.node_idx_to_scheduled_results = {{result}};
      ASSERT_EQ(ascgen_utils::CreateCVFusionResult(fused, allow_fragment_padding), af::SUCCESS);
      const auto axis = fused.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[0].GetAllAxis()[0];
      EXPECT_EQ(axis->allow_oversize_axis, allow_fragment_padding && !is_conv);
      EXPECT_FALSE(vector.GetAllAxis()[0]->allow_oversize_axis);
    }
  }
}

TEST_F(TestCodegenTiling, NBroadCastConsumerAlignmentIsIndependentOfTheCubeFragment) {
  af::AscGraph graph("n_broadcast_att_view");
  const auto axis = graph.CreateAxis("nt", af::Symbol("nt"));
  graph.GetAllAxis()[0]->type = af::Axis::kAxisTypeTileInner;
  const auto original_align = graph.GetAllAxis()[0]->align;
  af::ascir_op::Data data("data", graph);
  ASSERT_EQ(ascir::SetCvBroadcastShape(graph.FindNode("data"), {af::Symbol(128), af::Symbol(256)}, axis.id),
            af::SUCCESS);
  ascir::ScheduleGroup group;
  group.impl_graphs.push_back(graph);
  ascir::ScheduledResult result;
  result.cube_type = ascir::CubeTemplateType::kUBFuse;
  result.schedule_groups.push_back(group);
  ascir::FusedScheduledResult fused;
  fused.node_idx_to_scheduled_results = {{result}};
  ASSERT_EQ(ascgen_utils::CreateCVFusionResult(fused, true), af::SUCCESS);
  const auto clone = fused.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[0];
  EXPECT_EQ(clone.GetAllAxis()[0]->align, af::Symbol(1));
  EXPECT_FALSE(clone.GetAllAxis()[0]->allow_oversize_axis);
  EXPECT_EQ(graph.GetAllAxis()[0]->align, original_align);
}

TEST_F(TestCodegenTiling, CvStageSizeResolvesConstantAndSymbolicCandidates) {
  af::AscGraph scalar("scalar");
  const auto one = scalar.CreateSizeVar(int64_t{1});
  auto scalar_axis = scalar.CreateAxis("a0a1t", one);
  scalar.FindAxis(scalar_axis.id)->type = af::Axis::kAxisTypeTileInner;
  af::AscGraph dynamic("dynamic");
  auto dynamic_axis = dynamic.CreateAxis("renamed_axis", dynamic.CreateSizeVar("vector_width"));
  dynamic.FindAxis(dynamic_axis.id)->type = af::Axis::kAxisTypeTileInner;
  af::AscGraph m_broadcast("m_broadcast");
  auto broadcast_axis = m_broadcast.CreateAxis("nt", m_broadcast.CreateSizeVar(int64_t{7}));
  m_broadcast.FindAxis(broadcast_axis.id)->type = af::Axis::kAxisTypeTileInner;
  af::ascir_op::Data input("input", m_broadcast);
  ASSERT_EQ(ascir::SetCvBroadcastShape(m_broadcast.FindNode("input"), {af::Symbol(3), af::Symbol(7)}, broadcast_axis.id,
                                       {af::Symbol(1), af::Symbol(7)}),
            af::SUCCESS);
  ascir::ScheduleGroup group;
  group.impl_graphs = {scalar, dynamic, m_broadcast};
  ascir::ScheduledResult result;
  result.schedule_groups = {group};
  result.cube_type = ascir::CubeTemplateType::kUBFuse;
  ascir::FusedScheduledResult fields;
  fields.node_idx_to_scheduled_results = {{result}};
  auto header = codegen::TilingData("Autofuse").Generate(fields);
  const std::string sdk_include = "#include \"kernel_tiling/kernel_tiling.h\"\n";
  ASSERT_NE(header.find(sdk_include), std::string::npos);
  header.erase(header.find(sdk_include), sdk_include.size());
  ascir::FusedScheduledResult fused;
  fused.node_idx_to_scheduled_results = {{result}};
  std::stringstream helper;
  AppendCvUbStageSizeSelection(fused, fields, helper);
  EXPECT_NE(header.find("#define GET_CV_STAGE_SIZE"), std::string::npos);
  EXPECT_EQ(header.find("a0a1t_size"), std::string::npos);
  EXPECT_EQ(helper.str().find("get_a0a1t_size"), std::string::npos);
  EXPECT_TRUE(CompileAndRunCode(header + helper.str() + R"(
int main() {
  AutofuseTilingData data{};
  data.set_vector_width(64U);
  return GetCvUbStageSize(data, 0U) == 1U && GetCvUbStageSize(data, 1U) == 64U &&
         GetCvUbStageSize(data, 2U) == 21U && GetCvUbStageSize(data, 3U) == 0U ? 0 : 1;
}
)"));
}

TEST_F(TestCodegenTiling, CvCommonStageAccessorIsEmittedByTilingDataGeneration) {
  af::AscGraph graph("common_constant_stage");
  const auto axis = graph.CreateAxis("constant_stage", graph.CreateSizeVar(int64_t{1}));
  graph.FindAxis(axis.id)->type = af::Axis::kAxisTypeTileInner;
  ascir::ScheduleGroup group;
  group.impl_graphs = {graph};
  ascir::ScheduledResult result;
  result.cube_type = ascir::CubeTemplateType::kCommon;
  result.schedule_groups = {group};
  ascir::FusedScheduledResult fused;
  fused.node_idx_to_scheduled_results = {{result}};
  auto header = codegen::TilingData("Autofuse").Generate(fused);
  const std::string sdk_include = "#include \"kernel_tiling/kernel_tiling.h\"\n";
  ASSERT_NE(header.find(sdk_include), std::string::npos);
  header.erase(header.find(sdk_include), sdk_include.size());
  ASSERT_NE(header.find("#define GET_CV_STAGE_SIZE"), std::string::npos);
  EXPECT_TRUE(CompileAndRunCode(header + R"(
int main() {
  AutofuseTilingData data{};
  return GET_CV_STAGE_SIZE(data) == 1U ? 0 : 1;
}
)"));
}

TEST_F(TestCodegenTiling, CvStageAccessorCompilesWithoutConstantFields) {
  af::AscGraph graph("stage_accessor");
  auto scalar = graph.CreateAxis("a0a1t", graph.CreateSizeVar(int64_t{1}));
  graph.FindAxis(scalar.id)->type = af::Axis::kAxisTypeTileInner;
  auto dynamic = graph.CreateAxis("renamed", graph.CreateSizeVar("vector_width"));
  graph.FindAxis(dynamic.id)->type = af::Axis::kAxisTypeTileInner;
  for (const bool first_inner : {true, false}) {
    std::stringstream accessor;
    codegen::AppendCvStageSizeAccessor(graph, first_inner, accessor);
    const auto source = accessor.str() + R"(
#include <cstdint>
struct Data {uint32_t vector_width = 32U;};
struct Wrapper {Data tiling_data; uint32_t stage_size_name;};
int main() {
  const Data device_data{};
  Wrapper host{};
  host.stage_size_name = GET_CV_STAGE_SIZE(host.tiling_data);
  return host.stage_size_name == GET_CV_STAGE_SIZE(device_data) && host.stage_size_name == )" +
                        (first_inner ? "1U" : "32U") + " ? 0 : 1; }\n";
    EXPECT_TRUE(CompileAndRunCode(source));
  }
}

namespace {
void CreateMultiCandidateCvStageGraph(ascir::FusedScheduledResult &fused, af::AscGraph &original) {
  af::AscGraph graph("matmul_multi_candidates");
  CreateMatmulElemwiseGraph(graph, true);
  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  ASSERT_EQ(optimizer.Optimize(graph, fused), af::SUCCESS);
  auto &ub = fused.node_idx_to_scheduled_results[0][0];
  original = ub.schedule_groups[0].impl_graphs[0];
  ub.schedule_groups[0].impl_graphs.clear();
  // Candidate identities and buffer policies come from the optimizer order, not their numeric position.
  size_t candidate = 0U;
  for (const auto &name : {"y0_non_db", "nddma_non_db", "y0_db", "nddma_db"}) {
    af::AscGraph impl(name);
    ASSERT_TRUE(impl.CopyFrom(original));
    for (const auto &axis : impl.GetAllAxis()) {
      if (axis->type == af::Axis::kAxisTypeTileInner) {
        axis->name = "cv_stage_" + std::to_string(candidate % 2U);
      }
    }
    ++candidate;
    ub.schedule_groups[0].impl_graphs.push_back(impl);
  }
  af::AscGraph cube("matmul");
  CreateMatmulGraph(cube, true);
  ascir::ScheduleGroup cube_group;
  cube_group.impl_graphs.push_back(cube);
  ub.schedule_groups.push_back(cube_group);
  ub.cube_type = ascir::CubeTemplateType::kUBFuse;
  auto common = ub;
  common.cube_type = ascir::CubeTemplateType::kCommon;
  fused.node_idx_to_scheduled_results[0].push_back(common);
}

void CheckCvCommonWorkspaceBeforeKeyRebase(const std::string &host) {
  const auto begin = host.find("uint64_t vec_wss = 0U;");
  ASSERT_NE(begin, std::string::npos);
  const auto end = host.find("*blockDim = is_cv_safety_aiv_only", begin);
  ASSERT_NE(end, std::string::npos);
  // Four UB cases precede Common. Only ATT key 5 (device key 1) needs a workspace.
  const std::string fixture = R"(
int main() {
  Tiling data{};
  auto *tiling = &data;
  tiling->tiling_data.set_tiling_key(5U);
)";
  const std::string check = R"(
  return vec_wss == 4096U && tiling->tiling_data.get_tiling_key() == 1U ? 0 : 1;
}
)";
  EXPECT_TRUE(CompileAndRunCode(kInductorAivOnlyLaunchStubs + fixture + host.substr(begin, end - begin) + check));
}

void CheckCvUbStageSizeSelection(const std::string &host, const std::string &stage_field) {
  const auto helper = host.find("static inline uint32_t GetCvUbStageSize(");
  ASSERT_NE(helper, std::string::npos);
  const auto helper_end = host.find("\n}\n", helper);
  ASSERT_NE(helper_end, std::string::npos);
  const std::string tiling_data =
      "#include <cstdint>\nstruct AutofuseTilingData { uint32_t " + stage_field + " = 64U; };\n";
  const std::string check_stage_sizes = R"(
int main() {
  const AutofuseTilingData data{};
  return GetCvUbStageSize(data, 0U) == 64U && GetCvUbStageSize(data, 1U) == 64U &&
                 GetCvUbStageSize(data, 2U) == 64U && GetCvUbStageSize(data, 3U) == 64U &&
                 GetCvUbStageSize(data, 4U) == 0U
             ? 0
             : 1;
}
)";
  EXPECT_TRUE(CompileAndRunCode(tiling_data + host.substr(helper, helper_end + 3U - helper) + check_stage_sizes));
}
}  // namespace

TEST_F(TestCodegenTiling, GeDynamicCvPreservesAllUbCandidatesAndCommonBoundary) {
  ascir::FusedScheduledResult fused;
  af::AscGraph original("cv_stage_original");
  CreateMultiCandidateCvStageGraph(fused, original);
  ASSERT_FALSE(original.GetAllAxis().empty());

  const auto files = this->Generate(fused, {{"s0", "64"}, {"s1", "64"}}, "", "0");
  const auto &host = files.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_NE(host.find("const bool non_db_cases[] = {true, true, false, false}"), std::string::npos);
  EXPECT_NE(host.find("ub_case < 4U"), std::string::npos);
  EXPECT_NE(host.find("for (size_t i = 4U; i < 8; i++)"), std::string::npos);
  CheckCvCommonWorkspaceBeforeKeyRebase(host);
  EXPECT_NE(host.find("ub_mode = (non_db ? 0U : 1U)"), std::string::npos);
  EXPECT_NE(host.find("GetCvUbStageSize(tiling->tiling_data, ub_case)"), std::string::npos);
  std::string stage_field;
  for (const auto &axis : original.GetAllAxis()) {
    if (axis->type == af::Axis::kAxisTypeTileInner) {
      stage_field = axis->size.Str().get();
    }
  }
  EXPECT_NE(host.find("case 1U: return data." + stage_field + ";"), std::string::npos);
  EXPECT_NE(host.find("case 2U: return data." + stage_field + ";"), std::string::npos);

  // The n-broadcast Inductor path must preserve this same candidate/key/DB
  // mapping instead of assuming that cases 0 and 1 are the two buffer modes.
  for (auto &impl : fused.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs) {
    auto nodes = impl.GetAllNodes();
    auto first = nodes.begin();
    ASSERT_TRUE(first != nodes.end());
    ASSERT_EQ(ascir::SetCvBroadcastShape(*first, {af::Symbol(64), af::Symbol(64)}, impl.GetAllAxis().back()->id),
              af::SUCCESS);
  }
  const auto inductor_files = this->GenerateForInductor(fused);
  const auto &inductor_host = inductor_files.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_NE(inductor_host.find("const bool non_db_cases[] = {true, true, false, false}"), std::string::npos);
  EXPECT_NE(inductor_host.find("ub_case < 4U"), std::string::npos);
  CheckCvCommonWorkspaceBeforeKeyRebase(inductor_host);
  EXPECT_NE(inductor_host.find("GetCvUbStageSize(tiling->tiling_data, ub_case)"), std::string::npos);
  CheckCvUbStageSizeSelection(inductor_host, stage_field);

  const auto budget_guard = inductor_host.find("if (cv_cube_reserve + 256U >= limit->ub_size) {continue;}");
  const auto budget = inductor_host.find("set_ub_size((limit->ub_size - 256U - cv_cube_reserve) / cv_row_capacity)");
  const auto selection = inductor_host.find("(tiling->tiling_data, ub_case)) {continue;}", budget);
  ASSERT_NE(budget_guard, std::string::npos);
  ASSERT_NE(budget, std::string::npos);
  ASSERT_NE(selection, std::string::npos);
  EXPECT_LT(budget_guard, budget);
  EXPECT_LT(budget, selection);
  EXPECT_NE(inductor_host.find("cv_width % 32U != 0U || cv_width > INT32_MAX / cv_row_capacity", selection),
            std::string::npos);
  EXPECT_NE(inductor_host.find("stage_size_name = cv_width * tiling->cube_m_stage_size", selection), std::string::npos);
}

TEST_F(TestCodegenTiling, CubeTilingUsesAclrtSocName) {
  const auto tiling_code = GenerateMatmulTilingForSoc(std::make_shared<RuntimeStubWithFullSocName>(), "3510");
  EXPECT_EQ(tiling_code.find("uint64_t api_workspace_size;"), std::string::npos);
  EXPECT_EQ(tiling_code.find("GetLibApiWorkSpaceSize()"), std::string::npos);
  EXPECT_EQ(tiling_code.find("EnsureWorkspacePrefix"), std::string::npos);

  EXPECT_NE(tiling_code.find("compile_info.soc_version = \"Ascend910_9591\";"), std::string::npos);
}

TEST_F(TestCodegenTiling, CubeTilingFallsBackToPlatformNpuArchWhenAclrtSocNameIsNull) {
  const auto tiling_code = GenerateMatmulTilingForSoc(std::make_shared<RuntimeStubWithNullSocName>(), "3510");

  EXPECT_NE(tiling_code.find("compile_info.soc_version = \"3510\";"), std::string::npos);
}

// ==================== Conv2D 相关辅助函数 ====================

void CreateConv2dGraph(af::AscGraph &graph, bool is_dynamic = false) {
  af::Expression n, c, h, w;
  if (is_dynamic) {
    n = graph.CreateSizeVar("n");
    c = graph.CreateSizeVar("c");
    h = graph.CreateSizeVar("h");
    w = graph.CreateSizeVar("w");
  } else {
    n = graph.CreateSizeVar(1);
    c = graph.CreateSizeVar(64);
    h = graph.CreateSizeVar(56);
    w = graph.CreateSizeVar(56);
  }

  auto z_n = graph.CreateAxis("z_n", n);
  auto z_c = graph.CreateAxis("z_c", c);
  auto z_h = graph.CreateAxis("z_h", h);
  auto z_w = graph.CreateAxis("z_w", w);

  af::ascir_op::Data data0("data0", graph);
  data0.attr.sched.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  data0.y.dtype = ge::DT_FLOAT16;
  *data0.y.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  data0.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data0.y.strides = {c * h * w, h * w, w, af::ops::One};
  *data0.y.repeats = {n, c, h, w};
  data0.ir_attr.SetIndex(0);

  af::ascir_op::Load load0("load0");
  load0.attr.sched.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  load0.x = data0.y;
  *load0.y.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  load0.y.dtype = ge::DT_FLOAT16;
  *load0.y.strides = {c * h * w, h * w, w, af::ops::One};
  *load0.y.repeats = {n, c, h, w};

  af::ascir_op::Data data1("data1", graph);
  data1.y.dtype = ge::DT_FLOAT16;
  data1.attr.sched.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  *data1.y.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  data1.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data1.y.repeats = {af::ops::One, af::ops::One, af::ops::One, af::ops::One};
  *data1.y.strides = {af::ops::Zero, af::ops::Zero, af::ops::Zero, af::ops::Zero};
  data1.ir_attr.SetIndex(1);

  af::ascir_op::Load load1("load1");
  load1.x = data1.y;
  load1.attr.sched.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  load1.y.dtype = ge::DT_FLOAT16;
  *load1.y.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  *load1.y.strides = {af::ops::Zero, af::ops::Zero, af::ops::Zero, af::ops::Zero};
  *load1.y.repeats = {af::ops::One, af::ops::One, af::ops::One, af::ops::One};

  af::ascir_op::Conv2D conv2d("conv2d");
  conv2d.attr.sched.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  conv2d.x = load0.y;
  conv2d.filter = load1.y;
  conv2d.y.dtype = ge::DT_FLOAT;
  *conv2d.y.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  *conv2d.y.repeats = {n, c, h, w};
  *conv2d.y.strides = {c * h * w, h * w, w, af::ops::One};
  conv2d.attr.api.compute_type = af::ComputeType::kComputeCube;
  conv2d.ir_attr.SetStrides({1, 1});
  conv2d.ir_attr.SetPads({1, 1, 1, 1});
  conv2d.ir_attr.SetDilations({1, 1});
  conv2d.ir_attr.SetGroups(1);
  conv2d.ir_attr.SetData_format("NCHW");
  conv2d.ir_attr.SetOffset_x(0);
  conv2d.ir_attr.SetEnable_hf32(false);

  af::ascir_op::Store store_op("store");
  store_op.attr.sched.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  store_op.x = conv2d.y;
  *store_op.y.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  store_op.y.dtype = ge::DT_FLOAT;
  *store_op.y.strides = {c * h * w, h * w, w, af::ops::One};
  *store_op.y.repeats = {n, c, h, w};

  af::ascir_op::Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = ge::DT_FLOAT;
  output_op.ir_attr.SetIndex(0);
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);
}

// ==================== Conv2D + Elemwise 融合测试用例 ====================

TEST_F(TestCodegenTiling, TestConv2dElemwiseFuse) {
  af::AscGraph graph("conv2d_elemwise_pro");
  CreateElemwiseGraphWithAbsAndAddStatic(graph);

  af::AscGraph conv2d_graph("conv2d");
  CreateConv2dGraph(conv2d_graph, false);
  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  ascir::FusedScheduledResult fused_schedule_result;
  EXPECT_EQ(optimizer.Optimize(graph, fused_schedule_result), 0);

  ascir::ScheduleGroup schedule_group2;
  schedule_group2.impl_graphs.push_back(conv2d_graph);
  fused_schedule_result.node_idx_to_scheduled_results[0][0].schedule_groups.push_back(schedule_group2);
  fused_schedule_result.node_idx_to_scheduled_results[0][0].cube_type = ascir::CubeTemplateType::kUBFuse;

  const std::map<std::string, std::string> shape_info;
  auto res = this->Generate(fused_schedule_result, shape_info, "", "0");
  const auto &source = res.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_EQ(source.find("api_workspace_size"), std::string::npos);
  EXPECT_NE(source.find("GetLibApiWorkSpaceSize"), std::string::npos);

  EXPECT_NE(source.find("CUBE_WORKSPACE_SIZE"), std::string::npos);

  std::fstream tiling_func("Conv2d_fuse_tiling_func.cpp", std::ios::out);
  tiling_func << res["tiling_def_and_tiling_const"];

  VerifyConv2dElemwiseTiling(res);
}

// ==================== Conv2D + Elemwise 动态 Shape 融合测试用例 ====================

TEST_F(TestCodegenTiling, TestConv2dElemwiseDynamicShapeFuse) {
  af::AscGraph graph("conv2d_elemwise_dynamic_pro");
  CreateElemwiseGraphWithReluDynamic(graph);

  af::AscGraph conv2d_graph("conv2d_dynamic");
  CreateConv2dGraph(conv2d_graph, true);
  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  ascir::FusedScheduledResult fused_schedule_result;
  EXPECT_EQ(optimizer.Optimize(graph, fused_schedule_result), 0);

  ascir::ScheduleGroup schedule_group2;
  schedule_group2.impl_graphs.push_back(conv2d_graph);
  fused_schedule_result.node_idx_to_scheduled_results[0][0].schedule_groups.push_back(schedule_group2);
  fused_schedule_result.node_idx_to_scheduled_results[0][0].cube_type = ascir::CubeTemplateType::kUBFuse;

  std::map<std::string, std::string> shape_info;
  shape_info["n"] = "1";
  shape_info["c"] = "64";
  shape_info["h"] = "56";
  shape_info["w"] = "56";
  auto res = this->Generate(fused_schedule_result, shape_info, "", "0");

  const auto &source = res.at("tiling_def_and_tiling_const");
  // Dynamic Conv accounts for the native payload before deciding whether a prefix is needed.
  EXPECT_EQ(CountOccurrences(source, "if (!EnsureWorkspacePrefix(workspace_size, parse->workspace_prefix, 0U)"), 1U);
  EXPECT_EQ(source.find("workspace_with_api_size"), std::string::npos);
  EXPECT_EQ(source.find("api_workspace_size"), std::string::npos);

  std::fstream tiling_func("Conv2d_dynamic_fuse_tiling_func.cpp", std::ios::out);
  tiling_func << source;

  VerifyDynamicShapeTiling(res);

  auto n_val_pos = res["tiling_def_and_tiling_const"].find("auto n = 1;");
  ASSERT_NE(n_val_pos, std::string::npos);

  auto c_val_pos = res["tiling_def_and_tiling_const"].find("auto c = 64;");
  ASSERT_NE(c_val_pos, std::string::npos);

  auto h_val_pos = res["tiling_def_and_tiling_const"].find("auto h = 56;");
  ASSERT_NE(h_val_pos, std::string::npos);

  auto w_val_pos = res["tiling_def_and_tiling_const"].find("auto w = 56;");
  ASSERT_NE(w_val_pos, std::string::npos);

  auto dfx_pos = res["tiling_def_and_tiling_const"].find("extern \"C\" ge::graphStatus DfxInputSymbolInfo");
  ASSERT_NE(dfx_pos, std::string::npos);
}

// ==================== Conv2DBias 辅助函数 ====================

void CreateConv2dBiasGraph(af::AscGraph &graph, bool is_dynamic = false) {
  af::Expression n, c, h, w;
  if (is_dynamic) {
    n = graph.CreateSizeVar("n");
    c = graph.CreateSizeVar("c");
    h = graph.CreateSizeVar("h");
    w = graph.CreateSizeVar("w");
  } else {
    n = graph.CreateSizeVar(1);
    c = graph.CreateSizeVar(64);
    h = graph.CreateSizeVar(56);
    w = graph.CreateSizeVar(56);
  }

  auto z_n = graph.CreateAxis("z_n", n);
  auto z_c = graph.CreateAxis("z_c", c);
  auto z_h = graph.CreateAxis("z_h", h);
  auto z_w = graph.CreateAxis("z_w", w);

  af::ascir_op::Data data0("data0", graph);
  data0.attr.sched.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  data0.y.dtype = ge::DT_FLOAT16;
  *data0.y.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  data0.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data0.y.strides = {c * h * w, h * w, w, af::ops::One};
  *data0.y.repeats = {n, c, h, w};
  data0.ir_attr.SetIndex(0);

  af::ascir_op::Load load0("load0");
  load0.attr.sched.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  load0.x = data0.y;
  *load0.y.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  load0.y.dtype = ge::DT_FLOAT16;
  *load0.y.strides = {c * h * w, h * w, w, af::ops::One};
  *load0.y.repeats = {n, c, h, w};

  af::ascir_op::Data data1("data1", graph);
  data1.y.dtype = ge::DT_FLOAT16;
  data1.attr.sched.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  *data1.y.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  data1.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data1.y.repeats = {af::ops::One, af::ops::One, af::ops::One, af::ops::One};
  *data1.y.strides = {af::ops::Zero, af::ops::Zero, af::ops::Zero, af::ops::Zero};
  data1.ir_attr.SetIndex(1);

  af::ascir_op::Load load1("load1");
  load1.x = data1.y;
  load1.attr.sched.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  load1.y.dtype = ge::DT_FLOAT16;
  *load1.y.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  *load1.y.strides = {af::ops::Zero, af::ops::Zero, af::ops::Zero, af::ops::Zero};
  *load1.y.repeats = {af::ops::One, af::ops::One, af::ops::One, af::ops::One};

  af::ascir_op::Data data2("data2", graph);
  data2.y.dtype = ge::DT_FLOAT;
  data2.attr.sched.axis = {z_c.id};
  *data2.y.axis = {z_c.id};
  data2.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data2.y.repeats = {c};
  *data2.y.strides = {af::ops::One};
  data2.ir_attr.SetIndex(2);

  af::ascir_op::Load load2("load2");
  load2.x = data2.y;
  load2.attr.sched.axis = {z_c.id};
  load2.y.dtype = ge::DT_FLOAT;
  *load2.y.axis = {z_c.id};
  *load2.y.strides = {af::ops::One};
  *load2.y.repeats = {c};

  af::ascir_op::Conv2DBias conv2d_bias("conv2d_bias");
  conv2d_bias.attr.sched.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  conv2d_bias.x = load0.y;
  conv2d_bias.filter = load1.y;
  conv2d_bias.bias = load2.y;
  conv2d_bias.y.dtype = ge::DT_FLOAT;
  *conv2d_bias.y.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  *conv2d_bias.y.repeats = {n, c, h, w};
  *conv2d_bias.y.strides = {c * h * w, h * w, w, af::ops::One};
  conv2d_bias.attr.api.compute_type = af::ComputeType::kComputeCube;
  conv2d_bias.ir_attr.SetStrides({1, 1});
  conv2d_bias.ir_attr.SetPads({1, 1, 1, 1});
  conv2d_bias.ir_attr.SetDilations({1, 1});
  conv2d_bias.ir_attr.SetGroups(1);
  conv2d_bias.ir_attr.SetData_format("NCHW");
  conv2d_bias.ir_attr.SetOffset_x(0);
  conv2d_bias.ir_attr.SetEnable_hf32(false);

  af::ascir_op::Store store_op("store");
  store_op.attr.sched.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  store_op.x = conv2d_bias.y;
  *store_op.y.axis = {z_n.id, z_c.id, z_h.id, z_w.id};
  store_op.y.dtype = ge::DT_FLOAT;
  *store_op.y.strides = {c * h * w, h * w, w, af::ops::One};
  *store_op.y.repeats = {n, c, h, w};

  af::ascir_op::Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = ge::DT_FLOAT;
  output_op.ir_attr.SetIndex(0);
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);
}

// ==================== Conv2DBias + Elemwise 静态 Shape 融合测试 ====================

TEST_F(TestCodegenTiling, TestConv2dBiasElemwiseFuse) {
  af::AscGraph graph("conv2d_bias_elemwise_pro");
  CreateElemwiseGraphWithRelu(graph);

  af::AscGraph conv2d_bias_graph("conv2d_bias");
  CreateConv2dBiasGraph(conv2d_bias_graph, false);
  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  ascir::FusedScheduledResult fused_schedule_result;
  EXPECT_EQ(optimizer.Optimize(graph, fused_schedule_result), 0);

  ascir::ScheduleGroup schedule_group2;
  schedule_group2.impl_graphs.push_back(conv2d_bias_graph);
  fused_schedule_result.node_idx_to_scheduled_results[0][0].schedule_groups.push_back(schedule_group2);
  fused_schedule_result.node_idx_to_scheduled_results[0][0].cube_type = ascir::CubeTemplateType::kUBFuse;

  const std::map<std::string, std::string> shape_info;
  auto res = this->Generate(fused_schedule_result, shape_info, "", "0");

  std::fstream tiling_func("Conv2d_bias_fuse_tiling_func.cpp", std::ios::out);
  tiling_func << res["tiling_def_and_tiling_const"];

  VerifyConv2DBiasElemwiseTiling(res);
}

// ==================== Conv2DBias + Elemwise 动态 Shape 融合测试 ====================

TEST_F(TestCodegenTiling, TestConv2dBiasElemwiseDynamicShapeFuse) {
  af::AscGraph graph("conv2d_bias_elemwise_dynamic_pro");
  CreateElemwiseGraphWithMulDynamic(graph);

  af::AscGraph conv2d_bias_graph("conv2d_bias_dynamic");
  CreateConv2dBiasGraph(conv2d_bias_graph, true);
  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  ascir::FusedScheduledResult fused_schedule_result;
  EXPECT_EQ(optimizer.Optimize(graph, fused_schedule_result), 0);

  ascir::ScheduleGroup schedule_group2;
  schedule_group2.impl_graphs.push_back(conv2d_bias_graph);
  fused_schedule_result.node_idx_to_scheduled_results[0][0].schedule_groups.push_back(schedule_group2);
  fused_schedule_result.node_idx_to_scheduled_results[0][0].cube_type = ascir::CubeTemplateType::kUBFuse;

  std::map<std::string, std::string> shape_info;
  shape_info["n"] = "1";
  shape_info["c"] = "64";
  shape_info["h"] = "56";
  shape_info["w"] = "56";
  auto res = this->Generate(fused_schedule_result, shape_info, "", "0");

  std::fstream tiling_func("Conv2d_bias_dynamic_fuse_tiling_func.cpp", std::ios::out);
  tiling_func << res["tiling_def_and_tiling_const"];

  VerifyDynamicShapeTiling(res);

  auto n_val_pos = res["tiling_def_and_tiling_const"].find("auto n = 1;");
  ASSERT_NE(n_val_pos, std::string::npos);

  auto c_val_pos = res["tiling_def_and_tiling_const"].find("auto c = 64;");
  ASSERT_NE(c_val_pos, std::string::npos);

  auto h_val_pos = res["tiling_def_and_tiling_const"].find("auto h = 56;");
  ASSERT_NE(h_val_pos, std::string::npos);

  auto w_val_pos = res["tiling_def_and_tiling_const"].find("auto w = 56;");
  ASSERT_NE(w_val_pos, std::string::npos);
}

// ==================== BatchMatmul Dynamic Shape 融合测试 ====================

void CreateBatchMatmulDynamicGraph(af::AscGraph &graph) {
  auto batch = graph.CreateSizeVar("batch");
  auto m = graph.CreateSizeVar("m");
  auto n = graph.CreateSizeVar("n");
  auto k = graph.CreateSizeVar("k");

  auto z_batch = graph.CreateAxis("z_batch", batch);
  auto z_m = graph.CreateAxis("z_m", m);
  auto z_n = graph.CreateAxis("z_n", n);
  auto z_k = graph.CreateAxis("z_k", k);

  af::ascir_op::Data data0("data0", graph);
  data0.attr.sched.axis = {z_batch.id, z_m.id, z_k.id};
  data0.y.dtype = ge::DT_FLOAT16;
  *data0.y.axis = {z_batch.id, z_m.id, z_k.id};
  data0.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data0.y.strides = {m * k, k, af::ops::One};
  *data0.y.repeats = {batch, m, k};
  data0.ir_attr.SetIndex(0);

  af::ascir_op::Load load0("load0");
  load0.attr.sched.axis = {z_batch.id, z_m.id, z_k.id};
  load0.x = data0.y;
  *load0.y.axis = {z_batch.id, z_m.id, z_k.id};
  load0.y.dtype = ge::DT_FLOAT16;
  *load0.y.strides = {m * k, k, af::ops::One};
  *load0.y.repeats = {batch, m, k};

  af::ascir_op::Data data1("data1", graph);
  data1.y.dtype = ge::DT_FLOAT16;
  data1.attr.sched.axis = {z_batch.id, z_k.id, z_n.id};
  *data1.y.axis = {z_batch.id, z_k.id, z_n.id};
  data1.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data1.y.repeats = {batch, k, n};
  *data1.y.strides = {k * n, n, af::ops::One};
  data1.ir_attr.SetIndex(1);

  af::ascir_op::Load load1("load1");
  load1.x = data1.y;
  load1.attr.sched.axis = {z_batch.id, z_k.id, z_n.id};
  load1.y.dtype = ge::DT_FLOAT16;
  *load1.y.axis = {z_batch.id, z_k.id, z_n.id};
  *load1.y.strides = {k * n, n, af::ops::One};
  *load1.y.repeats = {batch, k, n};

  af::ascir_op::BatchMatMul batch_matmul("batch_matmul");
  batch_matmul.attr.sched.axis = {z_batch.id, z_m.id, z_n.id};
  batch_matmul.x1 = load0.y;
  batch_matmul.x2 = load1.y;
  batch_matmul.y.dtype = ge::DT_FLOAT;
  *batch_matmul.y.axis = {z_batch.id, z_m.id, z_n.id};
  *batch_matmul.y.repeats = {batch, m, n};
  *batch_matmul.y.strides = {m * n, n, af::ops::One};
  batch_matmul.attr.api.compute_type = af::ComputeType::kComputeCube;
  batch_matmul.ir_attr.SetAdj_x1(0);
  batch_matmul.ir_attr.SetAdj_x2(0);
  batch_matmul.ir_attr.SetHas_relu(1);
  batch_matmul.ir_attr.SetEnable_hf32(true);
  batch_matmul.ir_attr.SetOffset_x(6);

  af::ascir_op::Store store_op("store");
  store_op.attr.sched.axis = {z_batch.id, z_m.id, z_n.id};
  store_op.x = batch_matmul.y;
  *store_op.y.axis = {z_batch.id, z_m.id, z_n.id};
  store_op.y.dtype = ge::DT_FLOAT;
  *store_op.y.strides = {m * n, n, af::ops::One};
  *store_op.y.repeats = {batch, m, n};

  af::ascir_op::Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = ge::DT_FLOAT;
  output_op.ir_attr.SetIndex(0);
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);
}

TEST_F(TestCodegenTiling, TestBatchMatmulDynamicShapeFuse) {
  af::AscGraph graph("batch_matmul_dynamic_pro");
  CreateBatchMatmulElemwiseDynamicGraph(graph);

  af::AscGraph mm_graph("batch_matmul_dynamic");
  CreateBatchMatmulDynamicGraph(mm_graph);
  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  ascir::FusedScheduledResult fused_schedule_result;
  EXPECT_EQ(optimizer.Optimize(graph, fused_schedule_result), 0);

  ascir::ScheduleGroup schedule_group2;
  schedule_group2.impl_graphs.push_back(mm_graph);
  fused_schedule_result.node_idx_to_scheduled_results[0][0].schedule_groups.push_back(schedule_group2);
  fused_schedule_result.node_idx_to_scheduled_results[0][0].cube_type = ascir::CubeTemplateType::kUBFuse;

  std::map<std::string, std::string> shape_info;
  shape_info["batch"] = "16";
  shape_info["m"] = "64";
  shape_info["n"] = "64";
  shape_info["k"] = "64";
  auto res = this->Generate(fused_schedule_result, shape_info, "", "0");

  EXPECT_EQ(res.at("tiling_def_and_tiling_const").find("CUBE_WORKSPACE_SIZE"), std::string::npos);

  std::fstream tiling_func("Batch_matmul_dynamic_fuse_tiling_func.cpp", std::ios::out);
  tiling_func << res["tiling_def_and_tiling_const"];

  auto pos = res["tiling_def_and_tiling_const"].find("TilingResult result = wrapper.DoMatMulTiling(");
  ASSERT_NE(pos, std::string::npos);

  auto dynamic_pos = res["tiling_def_and_tiling_const"].find("AutofuseIsStaticShape() {\n  return false;");
  ASSERT_NE(dynamic_pos, std::string::npos);
  EXPECT_NE(res["tiling_def_and_tiling_const"].find("auto ret = ge::GRAPH_SUCCESS;"), std::string::npos);
  EXPECT_NE(res["tiling_def_and_tiling_const"].find("GetTilingDataSize()\n{\n  return sizeof(CVAutofuseTilingData);"),
            std::string::npos);

  auto mixed_shape_result = fused_schedule_result;
  mixed_shape_result.origin_vars = {af::Symbol(1)};
  mixed_shape_result.frontend_shape_vars = {af::Symbol("batch"), af::Symbol("m"), af::Symbol("n"), af::Symbol("k")};
  mixed_shape_result.frontend_shape_vars_collected = true;
  const auto mixed_shape_res = this->Generate(mixed_shape_result, shape_info, "", "0");
  const auto mixed_dynamic_pos =
      mixed_shape_res.at("tiling_def_and_tiling_const").find("AutofuseIsStaticShape() {\n  return false;");
  ASSERT_NE(mixed_dynamic_pos, std::string::npos);
  const auto &mixed_tiling = mixed_shape_res.at("tiling_def_and_tiling_const");
  EXPECT_NE(mixed_tiling.find("CallCubeTiling"), std::string::npos);
  // 动态 shape 形参必须与 AutofuseTiling 一致使用 int64_t
  EXPECT_NE(mixed_tiling.find("CallCubeTiling(int64_t "), std::string::npos);
  EXPECT_EQ(mixed_tiling.find("CallCubeTiling(uint32_t "), std::string::npos);

  auto common_result = fused_schedule_result;
  common_result.node_idx_to_scheduled_results[0][0].cube_type = ascir::CubeTemplateType::kCommon;
  const auto common_res = this->Generate(common_result, shape_info, "", "0");
  const auto &common_source = common_res.at("tiling_def_and_tiling_const");
  EXPECT_NE(common_source.find("auto ret = ge::GRAPH_SUCCESS;"), std::string::npos);
  EXPECT_EQ(common_source.find("tiling_data->cube_ub_stage_size"), std::string::npos);
  EXPECT_EQ(common_source.find("tiling_data->tiling_data.STAGE_SIZE_NAME"), std::string::npos);
  EXPECT_NE(common_source.find("tiling_data->cv_tiling_data.fusion_mode = 1;"), std::string::npos);
  EXPECT_NE(common_source.find("const bool aiv_only = is_cv_safety_aiv_only_mode(cube_tiling_key);"),
            std::string::npos);
  EXPECT_NE(common_source.find("launch_block_dim = aiv_only ? std::max(cube_block_dim, block_dim)"), std::string::npos);
  EXPECT_NE(common_source.find("mix_mode = is_cv_safety_fusion_mode(cube_tiling_key)"), std::string::npos);
  EXPECT_NE(common_source.find("cv_aic_num = is_cv_safety_blockidx_scheduled_mode(cube_tiling_key)"),
            std::string::npos);
  EXPECT_EQ(common_source.find("GetCvUbStageSize("), std::string::npos);

  auto workspace_common_result = common_result;
  af::AscGraph workspace_graph("dynamic_cv_workspace");
  af::ascir_op::Workspace workspace("workspace");
  workspace_graph.AddNode(workspace);
  ascir::ScheduleGroup workspace_group;
  workspace_group.impl_graphs.push_back(workspace_graph);
  workspace_common_result.node_idx_to_scheduled_results[0][0].schedule_groups.insert(
      workspace_common_result.node_idx_to_scheduled_results[0][0].schedule_groups.begin(), workspace_group);
  const auto workspace_res = this->Generate(workspace_common_result, shape_info, "", "0");
  EXPECT_NE(workspace_res.at("tiling_def_and_tiling_const").find("context->SetScheduleMode(1);"), std::string::npos);

  const std::map<std::string, std::string> missing_shape_info;
  const auto missing_shape_res = this->Generate(fused_schedule_result, missing_shape_info, "", "0");
  ASSERT_TRUE(missing_shape_res.find(codegen::kTilingDefAndConstIdentify) != missing_shape_res.end());
  EXPECT_EQ(missing_shape_res.at(codegen::kTilingDefAndConstIdentify), ascgen_utils::INVALID_TILING);
}

TEST_F(TestCodegenTiling, DynamicCvSplitAndCombinedTemplatesPassOnlyVectorGraphsToAtt) {
  af::AscGraph vector_graph("dynamic_cv_vector");
  CreateBatchMatmulElemwiseDynamicGraph(vector_graph);
  af::AscGraph cube_graph("dynamic_cv_cube");
  CreateBatchMatmulDynamicGraph(cube_graph);
  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  ascir::FusedScheduledResult fused_result;
  ASSERT_EQ(optimizer.Optimize(vector_graph, fused_result), af::SUCCESS);
  ASSERT_EQ(fused_result.node_idx_to_scheduled_results.size(), 1U);
  ASSERT_EQ(fused_result.node_idx_to_scheduled_results[0].size(), 1U);
  auto &ub_result = fused_result.node_idx_to_scheduled_results[0][0];
  ascir::ScheduleGroup cube_group;
  cube_group.impl_graphs.push_back(cube_graph);
  ub_result.schedule_groups.push_back(cube_group);
  ub_result.cube_type = ascir::CubeTemplateType::kUBFuse;
  auto common_result = ub_result;
  common_result.cube_type = ascir::CubeTemplateType::kCommon;
  const std::map<std::string, std::string> shape_info{{"batch", "16"}, {"m", "64"}, {"n", "64"}, {"k", "64"}};
  codegen_func_ = VectorOnlyCvCodegenFunc;

  for (const bool use_common : {false, true}) {
    auto split_result = fused_result;
    if (use_common) {
      split_result.node_idx_to_scheduled_results[0][0] = common_result;
    }
    g_soc_codegen_func_called = false;
    const auto generated = Generate(split_result, shape_info, "", "0");
    EXPECT_TRUE(g_soc_codegen_func_called);
    EXPECT_NE(generated.at(codegen::kTilingDefAndConstIdentify), ascgen_utils::INVALID_TILING);
  }

  fused_result.node_idx_to_scheduled_results[0].push_back(common_result);
  g_soc_codegen_func_called = false;
  const auto generated = Generate(fused_result, shape_info, "", "0");
  EXPECT_TRUE(g_soc_codegen_func_called);
  EXPECT_NE(generated.at(codegen::kTilingDefAndConstIdentify), ascgen_utils::INVALID_TILING);
}

// ==================== Conv2D with Groups 测试 ====================

TEST_F(TestCodegenTiling, TestConv2dWithGroups) {
  af::AscGraph graph("conv2d_groups_pro");
  CreateElemwiseGraphWithRelu(graph);

  af::AscGraph conv2d_graph("conv2d_groups");
  CreateConv2DGraphWithGroups(conv2d_graph);
  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  ascir::FusedScheduledResult fused_schedule_result;
  EXPECT_EQ(optimizer.Optimize(graph, fused_schedule_result), 0);

  ascir::ScheduleGroup schedule_group2;
  schedule_group2.impl_graphs.push_back(conv2d_graph);
  fused_schedule_result.node_idx_to_scheduled_results[0][0].schedule_groups.push_back(schedule_group2);
  fused_schedule_result.node_idx_to_scheduled_results[0][0].cube_type = ascir::CubeTemplateType::kUBFuse;

  const std::map<std::string, std::string> shape_info;
  auto res = this->Generate(fused_schedule_result, shape_info, "", "0");

  std::fstream tiling_func("Conv2d_groups_tiling_func.cpp", std::ios::out);
  tiling_func << res["tiling_def_and_tiling_const"];

  VerifyTilingCodeBasic(res);
}

// ==================== Conv2D with Dilation 测试 ====================

TEST_F(TestCodegenTiling, TestConv2dWithDilation) {
  af::AscGraph graph("conv2d_dilation_pro");
  CreateElemwiseGraphWithRelu(graph);

  af::AscGraph conv2d_graph("conv2d_dilation");
  CreateConv2DGraphWithDilation(conv2d_graph);
  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  ascir::FusedScheduledResult fused_schedule_result;
  EXPECT_EQ(optimizer.Optimize(graph, fused_schedule_result), 0);

  ascir::ScheduleGroup schedule_group2;
  schedule_group2.impl_graphs.push_back(conv2d_graph);
  fused_schedule_result.node_idx_to_scheduled_results[0][0].schedule_groups.push_back(schedule_group2);
  fused_schedule_result.node_idx_to_scheduled_results[0][0].cube_type = ascir::CubeTemplateType::kUBFuse;

  const std::map<std::string, std::string> shape_info;
  auto res = this->Generate(fused_schedule_result, shape_info, "", "0");

  std::fstream tiling_func("Conv2d_dilation_tiling_func.cpp", std::ios::out);
  tiling_func << res["tiling_def_and_tiling_const"];

  VerifyTilingCodeBasic(res);
}
// --- Task 1: spec 协议最小字段集红灯测试 ---

TEST_F(TestCodegenTiling, ProtocolHeaderShouldContainMinimalRequestResponse) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")});
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_NE(tiling_impl.find("struct GetTilingRequest"), std::string::npos);
  EXPECT_NE(tiling_impl.find("struct CandidateSolution"), std::string::npos);
  EXPECT_NE(tiling_impl.find("struct GetTilingResponse"), std::string::npos);
}

TEST_F(TestCodegenTiling, ProtocolRequestShouldContainMinimalFields) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")});
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_NE(tiling_impl.find("const std::vector<std::map<std::string, std::string>> *input_configs = nullptr;"),
            std::string::npos);
  EXPECT_NE(tiling_impl.find("ResLimit *res_limit = nullptr;"), std::string::npos);
  EXPECT_NE(tiling_impl.find("int64_t topn = 1;"), std::string::npos);
}

TEST_F(TestCodegenTiling, ResLimitShouldUseOnlyPositiveOverrides) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")});
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_NE(tiling_impl.find("inline ResLimit GetResLimit(const ResLimit *res_limit)"), std::string::npos);
  EXPECT_NE(tiling_impl.find("if (res_limit->valid_num > 0U)"), std::string::npos);
  EXPECT_NE(tiling_impl.find("if (res_limit->aiv_num > 0U)"), std::string::npos);
  EXPECT_NE(tiling_impl.find("if (res_limit->aic_num > 0U)"), std::string::npos);
  EXPECT_NE(tiling_impl.find("if (res_limit->ub_size > 0U)"), std::string::npos);
  EXPECT_NE(tiling_impl.find("if (res_limit->resv[i] > 0U)"), std::string::npos);
  EXPECT_NE(tiling_impl.find("const ResLimit effective_res_limit = GetResLimit(res_limit);"), std::string::npos);
  EXPECT_EQ(tiling_impl.find("res_limit == nullptr || res_limit->aiv_num == 0"), std::string::npos);
}

TEST_F(TestCodegenTiling, CandidateSolutionShouldContainOnlyMinimalFields) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")});
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_NE(tiling_impl.find("double modeled_perf = 0.0;"), std::string::npos);
  EXPECT_NE(tiling_impl.find("bool is_default = false;"), std::string::npos);
  EXPECT_NE(tiling_impl.find("std::string canonical_repr;"), std::string::npos);
  EXPECT_EQ(tiling_impl.find("candidate.workspace ="), std::string::npos);
  EXPECT_EQ(tiling_impl.find("candidate.block_dim ="), std::string::npos);
}

TEST_F(TestCodegenTiling, ProtocolShouldNotContainBannedFields) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")});
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_EQ(tiling_impl.find("schedule_result_key"), std::string::npos);
  EXPECT_EQ(tiling_impl.find("group_case_ids"), std::string::npos);
}

TEST_F(TestCodegenTiling, GetTilingShouldEnterMainSearchNotForKey) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")});
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_NE(tiling_impl.find(
                "int64_t GetTopnCandidateSolutions(const GetTilingRequest &request, GetTilingResponse &response)"),
            std::string::npos);
  // symbol_values 是 int64_t，TopN 搜索路径不得再截断成 uint32_t
  EXPECT_NE(tiling_impl.find("const int64_t s0 = request.symbol_values[0];"), std::string::npos);
  EXPECT_EQ(tiling_impl.find("static_cast<uint32_t>(request.symbol_values"), std::string::npos);
  // GetTiling must enter ATT main search skeleton via PGOSearchTilingKey (which internally calls
  // SearchAllTilingbyCaseId / ExecutePGOSolver). In codegen UT (no ATT callback), verify PGOSearchTilingKey
  // is used. In integrated environments (solver_func key present), also verify the internal functions.
  EXPECT_NE(tiling_impl.find("optiling::PGOSearchTilingKey("), std::string::npos);
  const std::string kSolverFunc = "solver_func";
  if (tiling_files.find(kSolverFunc) != tiling_files.end()) {
    std::string all_tiling_code = tiling_impl + tiling_files.at(kSolverFunc);
    EXPECT_NE(all_tiling_code.find("SearchAllTilingbyCaseId("), std::string::npos);
    EXPECT_NE(all_tiling_code.find("ExecutePGOSolver("), std::string::npos);
  }
  EXPECT_EQ(tiling_impl.find("for (int64_t key = 0; key < GetTilingKeyCount(); ++key)"), std::string::npos);
  EXPECT_EQ(tiling_impl.find("if (AutofuseTiling(&default_tiling_data"), std::string::npos);
}

TEST_F(TestCodegenTiling, NoEarlyStopByTopnOrDefault) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")});
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_EQ(tiling_impl.find("if (request.topn == 1) { return"), std::string::npos);
  EXPECT_EQ(tiling_impl.find("response.candidate_solutions.resize(topn)"), std::string::npos);
  EXPECT_EQ(tiling_impl.find("partial_sort"), std::string::npos);
  EXPECT_EQ(tiling_impl.find("current_candidate_num >= request.topn"), std::string::npos);
  EXPECT_EQ(tiling_impl.find("if (found_default) break"), std::string::npos);
}

TEST_F(TestCodegenTiling, GenerateForPgoShouldUseTensorArgsForProfilingSignatures) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")});
  fused_schedule_result.input_nodes.push_back(fused_schedule_result.input_nodes.front());
  fused_schedule_result.input_nodes.push_back(fused_schedule_result.input_nodes.front());
  fused_schedule_result.output_nodes.push_back(fused_schedule_result.output_nodes.front());
  auto tiling_code = this->GenerateForPgo(fused_schedule_result, "/tmp");

  EXPECT_NE(tiling_code.find("struct PgoTensorArgs"), std::string::npos);
  EXPECT_NE(tiling_code.find("PgoTensorArgs *tensor_args"), std::string::npos);
  EXPECT_EQ(tiling_code.find("void* input1,"), std::string::npos);
  EXPECT_EQ(tiling_code.find("void* input2,"), std::string::npos);
  EXPECT_EQ(tiling_code.find("void* output1,"), std::string::npos);
  EXPECT_NE(tiling_code.find("int WrapperOnlyLaunch(uint64_t workspace_size, AutofuseTilingData *tiling_data)"),
            std::string::npos);
  EXPECT_NE(tiling_code.find("int ProfilingBatchProcess(uint64_t workspace_size, "
                             "std::vector<AutofuseTilingDataPerf>::iterator begin"),
            std::string::npos);
  EXPECT_NE(tiling_code.find("DLOGE(\"malloc workspace failed, size: %\" PRIu64 \", ERROR: %d\""), std::string::npos);
  EXPECT_NE(tiling_code.find("if (workspace_size > SIZE_MAX)"), std::string::npos);
  codegen::PgoShapeStringStream pgo_shape_dim;
  const auto pgo_tiling_code =
      this->GenPgoAutofuseTiling(fused_schedule_result, pgo_shape_dim, "AutofuseTilingData", false);
  EXPECT_EQ(pgo_tiling_code.find("16ULL * 1024ULL * 1024ULL"), std::string::npos);
  EXPECT_EQ(tiling_code.find("WrapperOnlyLaunch(PgoTensorArgs *tensor_args"), std::string::npos);
  EXPECT_EQ(tiling_code.find("ProfilingBatchProcess(PgoTensorArgs *tensor_args"), std::string::npos);
  EXPECT_NE(tiling_code.find("uint64_t input1;"), std::string::npos);
  EXPECT_NE(tiling_code.find("uint64_t output1;"), std::string::npos);
  EXPECT_NE(tiling_code.find("uint64_t tiling_addr;"), std::string::npos);
  EXPECT_NE(tiling_code.find("g_kernel_name + \"_\""), std::string::npos);
  EXPECT_EQ(tiling_code.find("AutofuseTilingData tiling_data;"), std::string::npos);
}

TEST_F(TestCodegenTiling, GeMatmulSsbufMatchesStaticAndDynamicWorkspaceEntries) {
  const codegen::Codegen generator(codegen::CodegenOptions{});
  for (const bool is_batch : {false, true}) {
    for (const bool dynamic : {false, true}) {
      SCOPED_TRACE(testing::Message() << "batch=" << is_batch << ", dynamic=" << dynamic);
      ge::PlatformContext::GetInstance().SetPlatform("3510");
      auto graph = is_batch ? ascir::ShareGraph::LoadBatchMatmulElewiseBrcFusedGraph(dynamic)
                            : ascir::ShareGraph::LoadMatmulElewiseBrcFusedGraph(dynamic);
      optimize::Optimizer optimizer(optimize::OptimizerOptions{});
      ascir::FusedScheduledResult fused;
      ASSERT_EQ(optimizer.Optimize(graph, fused), af::SUCCESS);
      ASSERT_TRUE(ascgen_utils::IsCubeFusedScheduled(fused));
      std::string device;
      ASSERT_EQ(generator.GenerateKernel(fused, device), af::SUCCESS);
      const auto ssbuf = device.find("#define ENABLE_CV_COMM_VIA_SSBUF 1");
      ASSERT_NE(ssbuf, std::string::npos);
      EXPECT_LT(ssbuf, device.find("#include"));
      EXPECT_NE(device.find("#define AF_MATMUL_CV_SSBUF 1"), std::string::npos);
      EXPECT_EQ(device.find("workspace = GetSysWorkSpacePtr();"), std::string::npos);
      const auto host = GenExternTilingFunc(fused, fused, {}, "AutofuseTilingData", "", "0");
      EXPECT_EQ(host.find("workspace_prefix"), std::string::npos);
      EXPECT_EQ(host.find("GetLibApiWorkSpaceSize"), std::string::npos);
      EXPECT_EQ(host.find("EnsureWorkspacePrefix"), std::string::npos);
      if (dynamic) {
        EXPECT_NE(host.find("static_cast<uint64_t>(ws_size)"), std::string::npos);
      } else {
        const auto vec = host.find("ge::graphStatus TilingFuncVec(");
        ASSERT_NE(vec, std::string::npos);
        EXPECT_LT(host.find("CheckedWorkspaceAdd(workspace_size, CUBE_WORKSPACE_SIZE"), vec);
        EXPECT_EQ(host.find("CUBE_WORKSPACE_SIZE", vec), std::string::npos);
      }
      std::string inductor;
      ASSERT_EQ(generator.GenerateKernel(fused, inductor, true), af::SUCCESS);
      EXPECT_EQ(inductor.find("#define ENABLE_CV_COMM_VIA_SSBUF"), std::string::npos);
      for (const auto *arch : {"5102", "9201", "9202"}) {
        SCOPED_TRACE(arch);
        ge::PlatformContext::GetInstance().SetPlatform(arch);
        const auto other_host = GenExternTilingFunc(fused, fused, {}, "AutofuseTilingData", "", "0");
        EXPECT_NE(other_host.find("EnsureWorkspacePrefix"), std::string::npos);
        const auto other = codegen::Kernel::IncludeAndDefines(fused, codegen::GetKernelTaskType(fused), false, false);
        EXPECT_EQ(other.find("#define ENABLE_CV_COMM_VIA_SSBUF"), std::string::npos);
      }
    }
  }
}

TEST_F(TestCodegenTiling, SsbufBmmPreservesTheCubeOffsetWhenTheStubIgnoresItsArgument) {
  auto &registry = codegen::AscendCApiRegistry::GetInstance();
  const auto &headers = registry.GetFileContent("batch_matmul_include_headers.h");
  const auto begin = headers.find("__aicore__ inline GM_ADDR GetBmmUserWorkspace");
  ASSERT_NE(begin, std::string::npos);
  const auto end = headers.find("\n}", begin);
  ASSERT_NE(end, std::string::npos);
  const auto helper = headers.substr(begin, end + 2U - begin);
  EXPECT_EQ(CountOccurrences(registry.GetFileContent("batch_matmul.h"), "GetBmmUserWorkspace(workspaceGM)"), 1U);
  EXPECT_EQ(CountOccurrences(registry.GetFileContent("batch_matmul_dynamic.h"), "GetBmmUserWorkspace(workspaceGM)"),
            3U);
  const std::string stub = R"(
#define __aicore__
using GM_ADDR = unsigned char *;
unsigned char buffer[8192];
namespace AscendC {
GM_ADDR GetUserWorkspace(GM_ADDR) { return buffer; }
}
)";
  ASSERT_TRUE(CompileAndRunCode(stub + "\n#define AF_MATMUL_CV_SSBUF 1\n" + helper +
                                "\nint main() { return GetBmmUserWorkspace(buffer + 4096) != buffer + 4096; }"));
  ASSERT_TRUE(
      CompileAndRunCode(stub + helper + "\nint main() { return GetBmmUserWorkspace(buffer + 4096) != buffer; }"));
}

TEST_F(TestCodegenTiling, V35GeVvUsesAllocationBaseAndUserBytesForBothPgoCallbacks) {
  ASSERT_EQ(
      att::soc_perf_test::SetSocPerfTestPlatform(att::soc_perf_test::kV35AltNpuArch, att::soc_perf_test::kSocEmpty),
      af::SUCCESS);
  af::AscGraph graph("relu_graph");
  CreateElemwiseGraphWithRelu(graph);
  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  ascir::FusedScheduledResult fused;
  ASSERT_EQ(optimizer.Optimize(graph, fused), af::SUCCESS);
  const codegen::Codegen codegen(codegen::CodegenOptions{});
  std::string kernel;
  ASSERT_EQ(codegen.GenerateKernel(fused, kernel), af::SUCCESS);
  EXPECT_EQ(CountOccurrences(kernel, "workspace = GetSysWorkSpacePtr();"), 1U);
  EXPECT_NE(kernel.find("#if defined(AUTO_FUSE_DEVICE) && !defined(ASCENDC_CPU_DEBUG)"), std::string::npos);
  std::string inductor;
  ASSERT_EQ(codegen.GenerateKernel(fused, inductor, true), af::SUCCESS);
  EXPECT_EQ(inductor.find("GetSysWorkSpacePtr()"), std::string::npos);

  const auto host = GenExternTilingFunc(fused, fused, {}, "AutofuseTilingData", "", "0");
  EXPECT_EQ(host.find("workspace_prefix"), std::string::npos);
  EXPECT_EQ(host.find("GetLibApiWorkSpaceSize"), std::string::npos);
  EXPECT_NE(host.find("*context->GetWorkspaceSizes(1) = workspace_size;"), std::string::npos);
  const auto pgo = GenerateForPgo(fused, "/tmp");
  EXPECT_EQ(pgo.find("PreparePgoWorkspace"), std::string::npos);
  EXPECT_EQ(pgo.find("GetLibApiWorkSpaceSize"), std::string::npos);
  EXPECT_EQ(CountOccurrences(pgo, "aclrtMalloc(&g_workspace, workspace_size,"), 2U);
  EXPECT_EQ(CountOccurrences(pgo, "if (workspace_size > 0)"), 2U);
}

constexpr char kLegacyWorkspaceChecks[] = R"(
int main() {
  uint64_t size = 0;
  if (!PreparePgoWorkspace(size) || size != 0) { return 1; }
  constexpr uint64_t user = (1ULL << 32) + 123;
  size = user;
  if (PreparePgoWorkspace(size)) { return 2; }
  platform_ascendc::PlatformAscendCManager platform{16U << 20};
  platform_ascendc::PlatformAscendCManager::instance = &platform;
  if (!PreparePgoWorkspace(size) || size != user + platform.prefix) { return 3; }
  platform.prefix = UINT32_MAX;
  if (PreparePgoWorkspace(size)) { return 4; }
  platform.prefix = 4096;
  size = UINT64_MAX;
  if (PreparePgoWorkspace(size)) { return 5; }
  size = 0;
  if (!EnsureWorkspacePrefix(size, UINT32_MAX, 0U) || size != 0U) { return 6; }
  // Native workspace is payload even if it is smaller than the prefix (e.g. a 7 MiB Split-K buffer).
  constexpr uint64_t cube = 7U << 20;
  constexpr uint32_t prefix = 16U << 20;
  if (!EnsureWorkspacePrefix(size, prefix, cube) || size != prefix) { return 7; }
  size = user;
  if (!EnsureWorkspacePrefix(size, prefix, cube) || size != user + prefix) { return 8; }
  size = user + cube;
  if (!EnsureWorkspacePrefix(size, prefix, 0U) || size != user + prefix + cube) { return 9; }
  size = UINT64_MAX - prefix;
  if (EnsureWorkspacePrefix(size, prefix, cube)) { return 10; }
  size = user;
  if (!EnsureWorkspacePrefix(size, 4096U, 0U) || size != user + 4096U) { return 11; }
  return 0;
}
)";

static void VerifyLegacyPgoWorkspace(const std::string &source) {
  const auto begin = source.find("inline bool EnsureWorkspacePrefix(");
  ASSERT_NE(begin, std::string::npos);
  const auto prepare = source.find("inline bool PreparePgoWorkspace(", begin);
  ASSERT_NE(prepare, std::string::npos);
  const auto end = source.find("\n}\n", prepare);
  ASSERT_NE(end, std::string::npos);
  const std::string platform = R"(
#include <cstdint>
namespace platform_ascendc {
struct PlatformAscendCManager {
  static inline PlatformAscendCManager *instance = nullptr;
  static PlatformAscendCManager *GetInstance() { return instance; }
  uint32_t GetLibApiWorkSpaceSize() const { return prefix; }
  uint32_t prefix;
};
}
)";
  EXPECT_TRUE(CompileAndRunCode(platform + source.substr(begin, end + 3U - begin) + kLegacyWorkspaceChecks));
}

TEST_F(TestCodegenTiling, LegacyGeVvKeepsWorkspacePrefixAtAllocation) {
  ge::PlatformContext::GetInstance().SetPlatform("2201");
  auto fused = this->GenBasicFusedScheduleResult({}, af::Symbol(64));
  const auto host = GenExternTilingFunc(fused, fused, {}, "AutofuseTilingData", "", "0");
  EXPECT_NE(host.find("workspace_prefix = ascendc_platform.GetLibApiWorkSpaceSize()"), std::string::npos);
  EXPECT_NE(host.find("if (!EnsureWorkspacePrefix(workspace_size, parse->workspace_prefix, 0U)"), std::string::npos);
  const auto source = GenerateForPgo(fused, "/tmp");
  EXPECT_EQ(CountOccurrences(source, "if (!PreparePgoWorkspace(workspace_size))"), 2U);
  EXPECT_EQ(GenInductorPgoRunner(fused).find("PreparePgoWorkspace"), std::string::npos);
  VerifyLegacyPgoWorkspace(source);
}

TEST_F(TestCodegenTiling, TfAndInductorPgoShouldSortAclDurationsConsistently) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol(64), af::Symbol(128)});

  const auto tf_source = GenerateForPgo(fused_schedule_result, "/tmp");
  const auto inductor_source = GenInductorPgoRunner(fused_schedule_result);

  // Duration ranking moved into libaihac_codegen (pgo_task_record.cpp); the
  // generated sources only delegate measurement to the collector ABI.
  EXPECT_EQ(tf_source.find("std::greater<int>()"), std::string::npos);
  EXPECT_EQ(tf_source.find("std::greater<double>()"), std::string::npos);
  EXPECT_EQ(inductor_source.find("std::greater<int>()"), std::string::npos);
  EXPECT_EQ(inductor_source.find("std::greater<double>()"), std::string::npos);
  EXPECT_NE(tf_source.find("AutofusePgoCollectorGetCandidateDurationNs"), std::string::npos);
  EXPECT_NE(inductor_source.find("AutofusePgoCollectorGetCandidateDurationNs"), std::string::npos);
  EXPECT_EQ(tf_source.find("mspti"), std::string::npos);
  EXPECT_EQ(inductor_source.find("mspti"), std::string::npos);
}

TEST_F(TestCodegenTiling, PgoProfilingSourceShouldKeepLifecycleOrder) {
  std::stringstream ss;
  this->GenPgoAclProfiling(ss, false);
  const auto source = ss.str();
  const auto begin = source.find("int PgoBeginCandidate(void *collector)");
  const auto init = source.find("int InitAclPgoEvents()");
  const auto destroy = source.find("void DestroyAclPgoEvents()");
  const auto measure = source.find("int MeasureAclPgoLaunch(");
  const auto loop = source.find("for (uint64_t launch_count = 0U;");
  ASSERT_NE(begin, std::string::npos);
  ASSERT_NE(init, std::string::npos);
  ASSERT_NE(destroy, std::string::npos);
  ASSERT_NE(measure, std::string::npos);
  ASSERT_NE(loop, std::string::npos);
  EXPECT_LT(begin, init);
  EXPECT_LT(init, destroy);
  EXPECT_LT(destroy, measure);
  EXPECT_LT(measure, loop);
}

TEST_F(TestCodegenTiling, PgoAutofuseTilingSplitShouldPreserveGeneratedShape) {
  enable_autofuse_pgo_ = true;
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol(64), af::Symbol(128)});
  codegen::PgoShapeStringStream pgo_shape_dim;
  const auto source = this->GenPgoAutofuseTiling(fused_schedule_result, pgo_shape_dim, "AutofuseTilingData", false);
  EXPECT_NE(source.find("extern \"C\" int64_t AutofuseTilingWithConfig"), std::string::npos);
  EXPECT_NE(source.find("  auto pgo_tiling = *tiling;"), std::string::npos);
  EXPECT_NE(source.find("  return 0;"), std::string::npos);
}

TEST_F(TestCodegenTiling, TfPgoGeneratedSourceContractShouldRemainStable) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol(64), af::Symbol(128)});
  fused_schedule_result.node_idx_to_scheduled_results[0].resize(1);

  const auto source = GenerateForPgo(fused_schedule_result, "/tmp/autofuse_pgo_source_contract");

  EXPECT_GT(source.size(), 0U);
  EXPECT_NE(source.find("PGOGetProfilingBatch"), std::string::npos);
  EXPECT_NE(source.find("const char *pgo_dir"), std::string::npos);
  EXPECT_NE(source.find("PgoTilingSearch"), std::string::npos);
  EXPECT_NE(source.find("static_pgo("), std::string::npos);
  EXPECT_NE(source.find("AutofusePgoCollectorBegin(collector, PGO_GRAPH_NAME)"), std::string::npos);
  EXPECT_NE(source.find("int PgoBeginCandidate(void *collector)"), std::string::npos);
  EXPECT_NE(source.find("const int begin_status = PgoBeginCandidate(g_pgo_collector);"), std::string::npos);
  EXPECT_NE(source.find("#define DLOGE(fmt, ...) DLOGW(fmt, ##__VA_ARGS__)"), std::string::npos);
  EXPECT_EQ(source.find("int PgoBeginCandidate(void *collector, AutofuseTilingData *tiling_data, "
                        "uint32_t workspace_size)"),
            std::string::npos);
  EXPECT_NE(source.find("DLOGE(\"InitAclPgoEvents failed, status: %d\", status)"), std::string::npos);
  EXPECT_EQ(source.find("get_tiling_data_repr_fn(tiling_data)"), std::string::npos);
  EXPECT_EQ(source.find("kInductorPgoRunnerAbi"), std::string::npos);
  EXPECT_EQ(source.find("kPgoTopnMagic"), std::string::npos);
}

TEST_F(TestCodegenTiling, InductorPgoRunnerGeneratedSourceContractShouldRemainStable) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol(64), af::Symbol(128)});
  fused_schedule_result.node_idx_to_scheduled_results[0].resize(1);

  const auto source = GenInductorPgoRunner(fused_schedule_result);

  EXPECT_GT(source.size(), 0U);
  EXPECT_NE(source.find("PGOGetProfilingBatch"), std::string::npos);
  EXPECT_EQ(source.find("kInductorPgoRunnerAbi"), std::string::npos);
  EXPECT_NE(source.find("GenerateMeasuredTopnSolutions"), std::string::npos);
  EXPECT_NE(source.find("int PgoBeginCandidate(void *collector, AutofuseTilingData *tiling_data, "
                        "uint64_t workspace_size)"),
            std::string::npos);
  EXPECT_NE(source.find("const int begin_status = PgoBeginCandidate(g_pgo_collector, tiling_data, workspace_size);"),
            std::string::npos);
  EXPECT_NE(source.find("get_tiling_data_repr_fn(tiling_data)"), std::string::npos);
  EXPECT_EQ(source.find("__attribute__((weak))"), std::string::npos);
  EXPECT_NE(source.find("kPgoTopnMagic"), std::string::npos);
  EXPECT_EQ(source.find("const char *pgo_dir"), std::string::npos);
  EXPECT_EQ(source.find("static_pgo("), std::string::npos);
}

TEST_F(TestCodegenTiling, PgoConfigShouldKeepCurrentTensorArgs) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")});
  auto pgo_config_code = this->PGOProfilingCallbackDef(fused_schedule_result, "AutofuseTilingData");

  EXPECT_NE(pgo_config_code.find("PgoTensorArgs *tensor_args = nullptr;"), std::string::npos);
}

TEST_F(TestCodegenTiling, ExecutePGOSolverShouldUseTensorArgsInsteadOfExpandedInputs) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")});
  fused_schedule_result.input_nodes.push_back(fused_schedule_result.input_nodes.front());
  fused_schedule_result.input_nodes.push_back(fused_schedule_result.input_nodes.front());
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);

  std::string all_tiling_code;
  for (const auto &tiling_file : tiling_files) {
    all_tiling_code += tiling_file.second;
  }
  EXPECT_NE(all_tiling_code.find("PgoTensorArgs *tensor_args"), std::string::npos);
  EXPECT_EQ(all_tiling_code.find("void* input1,"), std::string::npos);
  EXPECT_EQ(all_tiling_code.find("void* input2,"), std::string::npos);
  if (all_tiling_code.find("ExecutePGOSolver(") != std::string::npos) {
    EXPECT_EQ(all_tiling_code.find("(void)input1"), std::string::npos);
  }
}

TEST_F(TestCodegenTiling, TopnSearchTilingKeyShouldPassSingleTensorArgs) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")});
  fused_schedule_result.input_nodes.push_back(fused_schedule_result.input_nodes.front());
  fused_schedule_result.input_nodes.push_back(fused_schedule_result.input_nodes.front());
  fused_schedule_result.output_nodes.push_back(fused_schedule_result.output_nodes.front());
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);

  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_NE(tiling_impl.find("PGOSearchTilingKey(raw_candidates, cur_search_tiling, -1, &cur_search_tiling, "
                             "nullptr, nullptr, 0, best_perf"),
            std::string::npos);
  EXPECT_EQ(tiling_impl.find("PGOSearchTilingKey(raw_candidates, cur_search_tiling, -1, &cur_search_tiling, "
                             "nullptr, nullptr, nullptr,"),
            std::string::npos);
}

// Task 5: multi-group must carry workspace_map / block_dim_vec

TEST_F(TestCodegenTiling, MultiGroupDoesNotCarryWorkspaceMap) {
  auto fused_schedule_result = GenMultiGroupFusedScheduleResult();
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  // Multi-group GetTiling does not declare workspace_map (single-group only)
  EXPECT_EQ(tiling_impl.find("std::unordered_map<int64_t, uint64_t> workspace_map"), std::string::npos);
}

// Task 6: Bridge layer — raw-candidate to CandidateSolution mapping

TEST_F(TestCodegenTiling, BridgeMapsModeledPerfFromFinalComparablePerf) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")});
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_NE(tiling_impl.find("double final_modeled_perf ="), std::string::npos);
  EXPECT_NE(tiling_impl.find("solution.modeled_perf = final_modeled_perf;"), std::string::npos);
}

TEST_F(TestCodegenTiling, BridgePreservesSingleGroupComparablePerfSemantics) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")});
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_NE(tiling_impl.find("CandidateSolution solution;"), std::string::npos);
  EXPECT_NE(tiling_impl.find("solution.modeled_perf = final_modeled_perf;"), std::string::npos);
  EXPECT_NE(tiling_impl.find("std::isfinite(final_modeled_perf)"), std::string::npos);
}

TEST_F(TestCodegenTiling, BridgeAlwaysPreservesDefaultCandidateBeforeTopnSearch) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")});
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  const auto default_tiling_pos = tiling_impl.find("if (GetTiling(default_tiling, -1))");
  const auto config_path_pos =
      tiling_impl.find("const bool internal_no_config_path = (request.input_configs == nullptr);");
  const auto search_loop_pos = tiling_impl.find("for (const auto *cfg : config_ptrs)");
  ASSERT_NE(default_tiling_pos, std::string::npos);
  ASSERT_NE(config_path_pos, std::string::npos);
  ASSERT_NE(search_loop_pos, std::string::npos);
  EXPECT_LT(default_tiling_pos, config_path_pos);
  EXPECT_LT(default_tiling_pos, search_loop_pos);
  EXPECT_NE(tiling_impl.find("default_repr = GetTilingDataRepr(&default_tiling)"), std::string::npos);
  EXPECT_NE(tiling_impl.find("solution.is_default = !default_repr.empty() && "
                             "(solution.canonical_repr == default_repr);"),
            std::string::npos);
  EXPECT_NE(tiling_impl.find("if (solution.is_default) { found_default_candidate = true; }"), std::string::npos);
}

TEST_F(TestCodegenTiling, BridgeDoesNotWriteWorkspaceOrBlockDim) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")});
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  // Bridge layer must not write workspace into protocol object
  EXPECT_EQ(tiling_impl.find("solution.workspace ="), std::string::npos);
  EXPECT_EQ(tiling_impl.find("solution.block_dim ="), std::string::npos);
}

// Task 7: Selector + ABI backfill

TEST_F(TestCodegenTiling, WrapperUsesSelectorForTopn) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")});
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  // Wrapper must call SelectTopnCandidateSolutions
  EXPECT_NE(tiling_impl.find("SelectTopnCandidateSolutions(response.candidate_solutions, topn)"), std::string::npos);
}

TEST_F(TestCodegenTiling, WrapperBackfillsWorkspaceAndBlockDim) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")});
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  // Workspace must be dynamically computed from tiling_data
  EXPECT_NE(tiling_impl.find("GetWorkspaceSize(sol.tiling_data, workspace_size)"), std::string::npos);
  // Block dim must be dynamically extracted from tiling_data
  EXPECT_NE(tiling_impl.find("sol.tiling_data.get_block_dim()"), std::string::npos);
}

TEST_F(TestCodegenTiling, TopnFiltersZeroBlockDimCandidates) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")});
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_NE(tiling_impl.find("if (raw_candidate.tiling_data.get_block_dim() == 0U) { continue; }"), std::string::npos);
}

TEST_F(TestCodegenTiling, TopnSkipsZeroBlockDimDefaultCandidate) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")});
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  const std::string default_guard =
      "if (!default_repr.empty() && !found_default_candidate && default_tiling.get_block_dim() != 0U) {";
  EXPECT_NE(tiling_impl.find(default_guard), std::string::npos);
  // The measured (PGO runtime callback) path emits the default candidate separately and must apply the same filter.
  std::stringstream measured_ss;
  this->GenTopnAppendMeasuredDefault(measured_ss, false);
  EXPECT_NE(measured_ss.str().find("if (!default_repr.empty() && !found_default_candidate && "
                                   "default_tiling.get_block_dim() != 0U) {"),
            std::string::npos);
}

TEST_F(TestCodegenTiling, HostAbiRejectsZeroBlockDimExport) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")});
  const auto inductor_code = this->GenTilingFuncForInductor(fused_schedule_result, fused_schedule_result,
                                                            "AutofuseTiling", "AutofuseTilingData");
  const auto direct_code = this->GenTilingFunc({}, fused_schedule_result, "AutofuseTiling", "AutofuseTilingData", "48");
  const std::string guard =
      "if (*blockDim == 0U) {\n    OP_LOGE(OP_NAME, \"AutofuseTiling selected zero block_dim.\");\n"
      "    return -1;\n  }";
  EXPECT_NE(inductor_code.find(guard), std::string::npos);
  EXPECT_NE(direct_code.find(guard), std::string::npos);
  EXPECT_LT(inductor_code.find("*blockDim = tiling->get_block_dim();"), inductor_code.find(guard));
  EXPECT_LT(direct_code.find("*blockDim = tiling->get_block_dim();"), direct_code.find(guard));
}

namespace {
const std::string kGeCvVectorTilingScopeFixture = R"(
#include <cstdint>
#define OP_LOGE(name, fmt, ...) ((void)0)
#define OP_NAME "Autofuse"
int32_t runtime_alignment = 0;
void set_g_basen_basem_align(int32_t value) { runtime_alignment = value; }
struct AutofuseTilingData {
  uint32_t block_dim = 0U;
  void set_block_dim(uint32_t value) { block_dim = value; }
  void set_ub_size(uint32_t) {}
  uint32_t get_block_dim() const { return block_dim; }
};
namespace optiling {
bool GetTiling(AutofuseTilingData &, int32_t, double *) { return runtime_alignment > 0; }
}
bool GetWorkspaceSize(const AutofuseTilingData &, uint64_t &size) { size = 8U; return true; }
bool CheckedWorkspaceAdd(uint64_t lhs, uint64_t rhs, uint64_t &sum) { sum = lhs + rhs; return true; }
)";
}  // namespace

TEST_F(TestCodegenTiling, GeCvVectorTilingCompilesAndPreservesCallerAlignment) {
  for (const auto cube_type : {ascir::CubeTemplateType::kUBFuse, ascir::CubeTemplateType::kCommon}) {
    auto fused = this->GenBasicFusedScheduleResult();
    fused.node_idx_to_scheduled_results[0][0].cube_type = cube_type;
    const auto code = this->GenTilingFunc({}, fused, "AutofuseTiling", "AutofuseTilingData", "56");
    const auto begin = code.find("extern \"C\" int64_t AutofuseTiling(");
    ASSERT_NE(begin, std::string::npos);
    const auto end = code.find("\n}\n", begin);
    ASSERT_NE(end, std::string::npos);
    const auto function = code.substr(begin, end + 3U - begin);
    const std::string main = R"(
int main() {
  AutofuseTilingData tiling;
  uint64_t workspace = 0U;
  uint32_t blocks = 0U;
  for (const int32_t alignment : {1, 32, 4096}) {
    runtime_alignment = alignment;
    if (AutofuseTiling(&tiling, &workspace, &blocks, 56U, 262144U) != 0 ||
        runtime_alignment != alignment || blocks != 56U || workspace != 8U) { return 1; }
  }
  return 0;
}
)";
    EXPECT_TRUE(CompileAndRunCode("#include <initializer_list>\n" + kGeCvVectorTilingScopeFixture + function + main));
  }
}

TEST_F(TestCodegenTiling, HostAbiExecutesZeroBlockDimFailFast) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")});
  const auto inductor_code = this->GenTilingFuncForInductor(fused_schedule_result, fused_schedule_result,
                                                            "AutofuseTiling", "AutofuseTilingData");
  const auto begin = inductor_code.find("extern \"C\" int64_t AutofuseTiling(");
  ASSERT_NE(begin, std::string::npos);
  const auto end = inductor_code.find("\n}\n", begin);
  ASSERT_NE(end, std::string::npos);
  const auto tiling_func = inductor_code.substr(begin, end + 3U - begin);

  const std::string stubs = R"(
#include <cstdint>
#define OP_LOGE(name, fmt, ...) ((void)0)
#define OP_NAME "Autofuse"
struct AutofuseTilingData {
  uint32_t block_dim = 0U;
  uint32_t ub_size = 0U;
  uint32_t get_block_dim() const { return block_dim; }
  void set_block_dim(uint32_t value) { block_dim = value; }
  void set_ub_size(uint32_t value) { ub_size = value; }
};
struct ResLimit { uint32_t valid_num; uint32_t aiv_num; uint32_t aic_num; uint32_t ub_size; uint32_t resv[10]; };
inline ResLimit GetResLimit(const ResLimit *) { return ResLimit{1U, 48U, 0U, 256U * 1024U, {}}; }
namespace optiling {
uint32_t g_tiling_block_dim = 0U;
bool GetTiling(AutofuseTilingData &tiling, int32_t, double *) {
  tiling.set_block_dim(g_tiling_block_dim);
  return true;
}
}
bool GetWorkspaceSize(const AutofuseTilingData &, uint64_t &size) { size = 0U; return true; }
)";
  const std::string main = R"(
int main() {
  AutofuseTilingData tiling{};
  uint64_t workspace = 0U;
  uint32_t block_dim = 0U;
  if (AutofuseTiling(0, 0, &tiling, &workspace, &block_dim, nullptr) != -1 || block_dim != 0U) {
    return 1;
  }
  optiling::g_tiling_block_dim = 2U;
  if (AutofuseTiling(0, 0, &tiling, &workspace, &block_dim, nullptr) != 0 || block_dim != 2U) {
    return 2;
  }
  return 0;
}
)";
  EXPECT_TRUE(CompileAndRunCode(stubs + tiling_func + main));
}

TEST_F(TestCodegenTiling, TopnWrapperPrintsCompleteFinalTilingDataInChunks) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")});
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);

  EXPECT_NE(tiling_impl.find("GenerateTopnSolutions enter: topn=%ld, input_configs.size=%zu operator=%s"),
            std::string::npos);
  EXPECT_NE(tiling_impl.find("output[%zu]: modeled_perf=%.6f cycles is_default=%d block_dim=%ld"), std::string::npos);
  EXPECT_NE(tiling_impl.find("output[%zu] repr[%zu..%zu]: %.*s"), std::string::npos);
  EXPECT_EQ(tiling_impl.find("block_dim=%ld repr=%s"), std::string::npos);
}

TEST_F(TestCodegenTiling, TemplateSemanticTopnCapturesCandidateIdentity) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")}, af::ops::One);
  fused_schedule_result.node_idx_to_scheduled_results[0][0].semantic_name = "Pointwise/Test";
  this->codegen_func_ = att::GenTilingImplAutoFuseV3;
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  ASSERT_TRUE(tiling_files.find(codegen::kTilingApiHeaderIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  const auto &api_header = tiling_files.at(codegen::kTilingApiHeaderIdentify);

  EXPECT_NE(tiling_impl.find("std::vector<FinalTilingSelectionSnapshot> final_tiling_selections{};"),
            std::string::npos);
  EXPECT_NE(api_header.find("struct TemplateSemanticInfo;"), std::string::npos);
  EXPECT_NE(tiling_impl.find("std::move(raw_candidate.final_tiling_selections)"), std::string::npos);
  EXPECT_NE(tiling_impl.find("RestoreFinalTilingSelectionSnapshots(solution.final_tiling_selections)"),
            std::string::npos);
  std::string all_tiling_code;
  for (const auto &tiling_file : tiling_files) {
    all_tiling_code += tiling_file.second;
  }
  EXPECT_NE(all_tiling_code.find("const char *GetSemanticName() const override { return \"Pointwise/Test\"; }"),
            std::string::npos);
  EXPECT_NE(tiling_impl.find("record.tiling_key = info.tiling_key;"), std::string::npos);
  EXPECT_NE(tiling_impl.find("if (ShouldEmitFinalTiling()) {"), std::string::npos);
  EXPECT_NE(tiling_impl.find("EmitTemplateSemanticRecord(record);"), std::string::npos);
}

TEST_F(TestCodegenTiling, TemplateSemanticInductorSingleGroupEmitsAttReturn) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")}, af::Symbol(1));
  fused_schedule_result.node_idx_to_scheduled_results[0].resize(1);
  this->codegen_func_ = att::GenTilingImplAutoFuseV3;
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  std::string all_tiling_code;
  for (const auto &tiling_file : tiling_files) {
    all_tiling_code += tiling_file.second;
  }

  EXPECT_NE(tiling_impl.find("optiling::GetTiling(*tiling, -1, nullptr)"), std::string::npos);
  EXPECT_EQ(tiling_impl.find("optiling::EmitFinalTilingByCase(*tiling, tiling->get_block_dim(), \"runtime\""),
            std::string::npos);
  EXPECT_NE(all_tiling_code.find("return GetTilingWithObservation(tiling_data, tiling_case_id, perf, true);"),
            std::string::npos);
  EXPECT_NE(
      all_tiling_code.find("if (ret && emit_runtime_tiling && !cache_hit && IsFinalTilingObservationEnabled()) {"),
      std::string::npos);
  EXPECT_NE(
      all_tiling_code.find("double *perf) {\n  return GetTilingWithObservation(tiling_data, tiling_case_id, perf);\n}"),
      std::string::npos);
  EXPECT_NE(all_tiling_code.find("record.tiling_key = context.tiling_key;"), std::string::npos);
  EXPECT_NE(all_tiling_code.find("HasAmbiguousFinalTilingCase(final_tiling_key, nullptr)"), std::string::npos);
  EXPECT_NE(all_tiling_code.find("ApplySemanticFallback();"), std::string::npos);
}

TEST_F(TestCodegenTiling, TemplateSemanticTopnAggregatesMultiGroupInfos) {
  auto fused_schedule_result = this->GenTilingKeyCountResult({{1, 1}}, af::Symbol(1));
  this->codegen_func_ = att::GenTilingImplAutoFuseV3;
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);

  EXPECT_NE(tiling_impl.find("std::vector<TemplateSemanticInfo> "
                             "GetTemplateSemanticInfos(AutofuseTilingData &tiling_data)"),
            std::string::npos);
  EXPECT_NE(tiling_impl.find("if (tiling_data.get_graph0_tiling_key() == 0U) {"), std::string::npos);
  EXPECT_NE(tiling_impl.find("optiling::AscGraph0ScheduleResult0G0::GetTemplateSemanticInfos("
                             "tiling_data.graph0_result0_g0_tiling_data)"),
            std::string::npos);
  EXPECT_NE(tiling_impl.find("optiling::AscGraph0ScheduleResult0G1::GetTemplateSemanticInfos("
                             "tiling_data.graph0_result0_g1_tiling_data)"),
            std::string::npos);
  EXPECT_NE(tiling_impl.find("optiling::AscGraph0ScheduleResult0G0::EmitFinalTilingByCase("
                             "tiling_data.graph0_result0_g0_tiling_data, "
                             "tiling_data.graph0_result0_g0_tiling_data.get_block_dim(), \"topn\", \"topn\", "
                             "0U, -1, topn_output);"),
            std::string::npos);
  EXPECT_NE(tiling_impl.find("optiling::AscGraph0ScheduleResult0G1::EmitFinalTilingByCase("
                             "tiling_data.graph0_result0_g1_tiling_data, "
                             "tiling_data.graph0_result0_g1_tiling_data.get_block_dim(), \"topn\", \"topn\", "
                             "1U, -1, topn_output);"),
            std::string::npos);
  std::string all_tiling_code;
  for (const auto &tiling_file : tiling_files) {
    all_tiling_code += tiling_file.second;
  }
  EXPECT_EQ(all_tiling_code.find("tiling_data.graph0_result0_g0_tiling_data.get_tiling_key()"), std::string::npos);
  EXPECT_EQ(all_tiling_code.find("tiling_data.graph0_result0_g1_tiling_data.get_tiling_key()"), std::string::npos);
}

TEST_F(TestCodegenTiling, TemplateSemanticTopnLogsOnlyAfterSuccessfulSwap) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")}, af::ops::One);
  this->codegen_func_ = att::GenTilingImplAutoFuseV3;
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);

  const auto tiling_swap_pos = tiling_impl.find("tiling_datas.swap(export_tilings);");
  const auto workspace_swap_pos = tiling_impl.find("workspaces.swap(export_workspaces);");
  const auto block_dim_swap_pos = tiling_impl.find("block_dims.swap(export_block_dims);");
  const auto semantic_log_pos = tiling_impl.find("EmitTemplateSemanticRecord(record);");
  ASSERT_NE(tiling_swap_pos, std::string::npos);
  ASSERT_NE(workspace_swap_pos, std::string::npos);
  ASSERT_NE(block_dim_swap_pos, std::string::npos);
  ASSERT_NE(semantic_log_pos, std::string::npos);
  const auto topn_entry_pos = tiling_impl.find("extern \"C\" int64_t GenerateTopnSolutions");
  ASSERT_NE(topn_entry_pos, std::string::npos);
  const auto topn_success_return_pos = tiling_impl.find("return 0;", topn_entry_pos);
  ASSERT_NE(topn_success_return_pos, std::string::npos);
  const auto topn_entry_body = tiling_impl.substr(topn_entry_pos, topn_success_return_pos - topn_entry_pos);
  EXPECT_EQ(topn_entry_body.find("return;"), std::string::npos);
  EXPECT_NE(topn_entry_body.find("if (ShouldEmitFinalTiling()) {"), std::string::npos);
  EXPECT_LT(tiling_swap_pos, semantic_log_pos);
  EXPECT_LT(workspace_swap_pos, semantic_log_pos);
  const auto detail_log_pos =
      tiling_impl.find("const auto semantic_infos = optiling::GetTemplateSemanticInfos(", topn_entry_pos);
  ASSERT_NE(detail_log_pos, std::string::npos);
  EXPECT_LT(block_dim_swap_pos, detail_log_pos);
  EXPECT_LT(detail_log_pos, semantic_log_pos);
  std::string all_tiling_code;
  for (const auto &tiling_file : tiling_files) {
    all_tiling_code += tiling_file.second;
  }
  EXPECT_NE(all_tiling_code.find("record.stage = \"topn_output\";"), std::string::npos);
  EXPECT_NE(all_tiling_code.find("unavailable_record.name_status = \"unavailable\";"), std::string::npos);
  EXPECT_NE(all_tiling_code.find("std::vector<std::string> semantic_names = info.semantic_names;"), std::string::npos);
  EXPECT_NE(all_tiling_code.find("semantic_names.size() > 1U ? \"ambiguous\""), std::string::npos);
}

TEST_F(TestCodegenTiling, TemplateSemanticLogUsesBoundedFormatterAndEscapeHelper) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")}, af::ops::One);
  this->codegen_func_ = att::GenTilingImplAutoFuseV3;
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  std::string all_tiling_code;
  for (const auto &tiling_file : tiling_files) {
    all_tiling_code += tiling_file.second;
  }

  EXPECT_NE(all_tiling_code.find("FormatTemplateSemanticRecord"), std::string::npos);
  EXPECT_NE(all_tiling_code.find("kTemplateSemanticLineBudget = 700U"), std::string::npos);
  EXPECT_NE(all_tiling_code.find("FinalTilingShellQuote(semantic_name)"), std::string::npos);
  EXPECT_NE(all_tiling_code.find("ParseTemplateSemanticName"), std::string::npos);
  EXPECT_EQ(all_tiling_code.find("IsTemplateSemanticRole"), std::string::npos);
  EXPECT_NE(all_tiling_code.find("FinalTilingJsonQuote(group.semantic_name)"), std::string::npos);
  EXPECT_NE(all_tiling_code.find("semantic_name\\\":\""), std::string::npos);
  EXPECT_NE(all_tiling_code.find("semantic_name="), std::string::npos);
  EXPECT_NE(all_tiling_code.find("semantic_schema=1"), std::string::npos);
  EXPECT_NE(all_tiling_code.find("family="), std::string::npos);
  EXPECT_NE(all_tiling_code.find("strategy="), std::string::npos);
  EXPECT_NE(all_tiling_code.find("role="), std::string::npos);
  EXPECT_NE(all_tiling_code.find("api_features="), std::string::npos);
  EXPECT_NE(all_tiling_code.find("transforms="), std::string::npos);
  EXPECT_NE(all_tiling_code.find("semantic_index="), std::string::npos);
  EXPECT_NE(all_tiling_code.find("semantic_name_count="), std::string::npos);
  EXPECT_NE(all_tiling_code.find("TemplateSemanticDetailLines"), std::string::npos);
  EXPECT_NE(all_tiling_code.find("TemplateSemanticFieldSummary"), std::string::npos);
  EXPECT_NE(all_tiling_code.find("TemplateSemanticLineSummary"), std::string::npos);
  EXPECT_NE(all_tiling_code.find("line.size() > kTemplateSemanticLineBudget"), std::string::npos);
  EXPECT_EQ(all_tiling_code.find("TemplateSemanticShellQuote"), std::string::npos);
}

TEST_F(TestCodegenTiling, TemplateSemanticFormatterBoundsEveryGeneratedLine) {
  const std::string helpers = att::final_tiling::GenFinalTilingLogHelpers(false);
  std::string source = R"(
#define CheckCachedLogLevel(level) true
#define ATT_FINAL_TILING_LOGI(op, fmt, ...) (void)0
#define OP_NAME "test"
)";
  source += helpers;
  source += R"(
int main() {
  const auto bounded = [](const std::vector<std::string> &lines) {
    for (const auto &line : lines) {
      if (line.size() > 700U) { return false; }
    }
    return true;
  };
  TemplateSemanticRecord core;
  core.stage = "topn_output";
  core.has_output = true;
  core.has_group = true;
  core.semantic_name.assign(800U, 'x');
  if (!bounded(FormatTemplateSemanticRecord(core))) { return 1; }

  TemplateSemanticRecord detail = core;
  detail.semantic_name = "Pointwise/Test";
  detail.has_identity = true;
  detail.template_name.assign(800U, 'x');
  const auto lines = FormatTemplateSemanticRecord(detail);
  bool has_template_summary = false;
  for (const auto &line : lines) {
    if (line.find("template_hash=") != std::string::npos) { has_template_summary = true; }
  }
  return bounded(lines) && has_template_summary ? 0 : 1;
}
)";
  ASSERT_TRUE(CompileAndRunCode(source));
}

TEST_F(TestCodegenTiling, TemplateSemanticFormatterReadsCanonicalFields) {
  std::string source = R"(
#define CheckCachedLogLevel(level) true
#define ATT_FINAL_TILING_LOGI(op, fmt, ...) (void)0
#define OP_NAME "test"
)";
  source += att::final_tiling::GenFinalTilingLogHelpers(false);
  source += R"(
int main() {
  const std::string name = "Reduce/Common@Norm#AR|NoReuseSrc+NDDMA.Cast";
  const auto fields = ParseTemplateSemanticName(name);
  if (fields.family != "Reduce" || fields.strategy != "Common" || fields.role != "Norm" ||
      fields.api_features != std::vector<std::string>{"AR", "NoReuseSrc"} ||
      fields.transforms != std::vector<std::string>{"NDDMA.Cast"}) { return 1; }
  const auto parent = ParseTemplateSemanticName("Reduce/Common@Norm");
  if (parent.strategy != "Common" || parent.role != "Norm" || !parent.api_features.empty()) { return 3; }
  const auto api_only = ParseTemplateSemanticName("Reduce/Common#AR|ReuseSrc");
  if (api_only.strategy != "Common" || !api_only.role.empty() || api_only.api_features.size() != 2U) { return 4; }
  const auto family = ParseTemplateSemanticName("Reduce");
  if (family.family != "Reduce" || !family.strategy.empty()) { return 5; }
  FinalTilingGroupSelection group{};
  group.semantic_name = name;
  const std::string summary = FinalTilingGroupsJson({group});
  return summary.find("\"semantic_name\":\"" + name + "\"") != std::string::npos ? 0 : 6;
}
)";
  ASSERT_TRUE(CompileAndRunCode(source));
}

TEST_F(TestCodegenTiling, CachedTemplateSemanticFallbackExecutesKeyMapping) {
  att::TilingModelInfo models(3);
  for (size_t index = 0; index < models.size(); ++index) {
    models[index].tiling_case_id = index == 0 ? 0U : 1U;
    models[index].sub_case_tag = std::to_string(index);
    models[index].semantic_name =
        index == 0 ? "Pointwise/Common" : (index == 1 ? "Reduce/Common@Norm#AR" : "Reduce/Common@Norm#RA");
  }
  att::TilingCodeGenConfig config;
  config.tiling_data_type_name = "TestTilingData";
  att::HighPerfTilingCodeGenImpl generator("test", config, models, {}, false);
  ASSERT_EQ(generator.GenTemplateSemanticInfos(), af::SUCCESS);
  const std::string mapping = generator.tiling_func_.GetOutputStr();
  generator.GenFinalTilingSemanticFallback();
  std::string source = R"(
#include <string>
#include <vector>
std::vector<std::string> emitted_lines;
#define CheckCachedLogLevel(level) true
#define ATT_FINAL_TILING_LOGI(op, fmt, value) emitted_lines.emplace_back(value)
#define OP_NAME "test"
)" + att::final_tiling::GenFinalTilingLogHelpers(false) +
                       R"(
struct TestTilingData { uint32_t key; uint32_t get_tiling_key() { return key; } };
int32_t GetFinalTilingCaseId(uint32_t key) { return key < 2U ? key : -1; }
)" + mapping + R"(
int main() {
  const char *source = "runtime", *selection_mode = "default";
  const uint32_t group_id = 0U;
  const bool ambiguous_sub_case = false;
  for (uint32_t key : {0U, 1U, 99U}) {
    TestTilingData tiling_data{key};
    FinalTilingContext final_context{};
    final_context.tiling_key = key;
)" + generator.tiling_func_.GetOutputStr().substr(mapping.size()) +
                       R"(
    emitted_lines.clear();
    ApplySemanticFallback();
    EmitTemplateSemanticRecord(final_context, key == 1U);
    if (emitted_lines.empty()) { return 1; }
    const std::string &line = emitted_lines.front();
    const std::string name = key == 0U ? "Pointwise/Common" : (key == 1U ? "Reduce/Common@Norm" : "Unknown");
    const std::string status = key == 0U ? "" : (key == 1U ? "ambiguous" : "unavailable");
    if (line.find("semantic_name=\"" + name + "\"") == std::string::npos ||
        (!status.empty() && line.find("name_status=" + status) == std::string::npos)) { return 2; }
  }
  return 0;
}
)";
  ASSERT_TRUE(CompileAndRunCode(source));
}

TEST_F(TestCodegenTiling, ReuseFinalTilingLogsCurrentIdentityForSelectedAndCachedCases) {
  att::TilingModelInfo models(3);
  att::ReuseScheduleGroupInfo primary, current;
  primary.tiling_keys = {0U, 1U, 1U};
  current.tiling_keys = {7U, 8U, 8U};
  for (size_t index = 0UL; index < models.size(); ++index) {
    models[index].schedule_group_ident = {2UL, 3UL, 4UL};
    models[index].reuse_schedule_group = std::make_shared<att::ReuseScheduleGroup>();
    models[index].tiling_case_id = current.tiling_keys[index];
    models[index].sub_case_tag = std::to_string(index);
    models[index].semantic_name =
        index == 0UL ? "Pointwise/Common" : (index == 1UL ? "Reduce/Common@Norm#AR" : "Reduce/Common@Norm#RA");
  }
  att::TilingCodeGenConfig config;
  config.tiling_data_type_name = "Data";
  att::HighPerfTilingCodeGenImpl generator("test", config, models, {}, false);
  std::map<att::ScheduleGroupIdent, att::ReuseScheduleGroupInfo> infos{{{2UL, 3UL, 4UL}, current}};
  ASSERT_EQ(generator.GenTemplateSemanticInfos(), af::SUCCESS);
  ASSERT_EQ(generator.GenReuseGroupTilingWrapperFinalEmitter("Cur", "Primary", primary, infos.cbegin()), af::SUCCESS);
  std::string source = R"(
#include <string>
#include <vector>
std::vector<std::string> emitted_lines;
bool log_enabled = true;
#define CheckCachedLogLevel(level) log_enabled
#define ATT_FINAL_TILING_LOGI(op, fmt, value) emitted_lines.emplace_back(value)
#define OP_NAME "test"
)" + att::final_tiling::GenFinalTilingLogHelpers(false) +
                       R"(
struct Data { uint32_t key; uint32_t get_tiling_key() const { return key; } void set_tiling_key(uint32_t v) { key = v; } };
using CurTilingData = Data;
using PrimaryTilingData = Data;
template<class TI, class TO> TO &RefToRef(TI &v) { return reinterpret_cast<TO &>(v); }
namespace Primary {
bool exact = true; bool fail_context = false;
int calls = 0;
void FillContext(Data &data, int32_t id, FinalTilingContext &context) {
  ++calls; if (fail_context) { throw std::bad_alloc(); }
  if (id >= 0 && id != static_cast<int32_t>(data.key)) { std::abort(); }
  context.case_id = id; context.tiling_key = data.key; context.score = 17;
  context.sub_case_tag = data.key == 0U ? "primary_tag" : "1";
  context.template_name = "graph0_result0_g0_0";
  context.semantic_name = data.key == 0U ? "Pointwise/Common" : "Reduce/Common@Norm#AR";
  context.semantic_names = {context.semantic_name};
}
bool GetFinalTilingContextFromSnapshot(Data &data, uint32_t, int32_t id,
                                       const FinalTilingSelectionSnapshot &snapshot, FinalTilingContext &context) {
  if (!snapshot.valid || snapshot.graph != 0U || snapshot.result != 0U || snapshot.group != 0U ||
      snapshot.tiling_key != data.key) { return false; }
  FillContext(data, id, context);
  return exact;
}
bool GetFinalTilingSelectionFromSnapshot(Data &data, const FinalTilingSelectionSnapshot &snapshot,
                                         FinalTilingGroupSelection &selection) {
  selection.case_id = snapshot.case_id;
  selection.tiling_key = data.key;
  selection.score = 17;
  selection.sub_case_tag = data.key == 0U ? "primary_tag" : "1";
  selection.template_name = "graph0_result0_g0_0";
  selection.semantic_name = data.key == 0U ? "Pointwise/Common" : "Reduce/Common@Norm#AR";
  return exact;
}
}
)" + generator.tiling_func_.GetOutputStr() +
                       R"(
int main() {
  log_enabled = false;
  Data disabled{7U};
  EmitFinalTilingByCase(disabled, 32U, "runtime", "default", 4U, 7, -1);
  if (Primary::calls != 0 || !emitted_lines.empty()) { return 3; }
  log_enabled = true;
  FinalTilingObservationContext observation;
  FinalTilingObservationCallGuard observation_guard(observation, true, 1U);
  FinalTilingObservationSlotGuard observation_slot_guard(0U);
  for (bool exact : {true, false}) {
    Primary::exact = exact;
    for (uint32_t key : {7U, 8U}) {
      Data data{key}; emitted_lines.clear();
      CommitCurrentFinalTilingSelection(
          {true, 2U, 3U, 4U, key, static_cast<int32_t>(key), key == 7U ? 0 : 1});
      EmitFinalTilingByCase(data, 32U, "runtime", "default", 4U, static_cast<int32_t>(key), -1);
      const std::string name = key == 7U ? "Pointwise/Common" :
          (exact ? "Reduce/Common@Norm#AR" : "Reduce/Common@Norm");
      const std::string templ = key == 7U ? "graph2_result3_g4_07" :
          (exact ? "graph2_result3_g4_18" : "");
      std::string logs;
      for (const auto &line : emitted_lines) { logs += line + "\n"; }
      if (data.key != key || logs.find("semantic_name=\"" + name + "\"") == std::string::npos ||
          logs.find("detail graph=2 result=3 tiling_key=" + std::to_string(key) + " template=\"" + templ + "\"") ==
              std::string::npos) { return 1; }
      if (exact && logs.find("score=17") == std::string::npos) { return 4; }
      if (!exact && key == 8U && logs.find("name_status=ambiguous") == std::string::npos) { return 2; }
    }
  }
  Primary::fail_context = true;
  CommitCurrentFinalTilingSelection({true, 2U, 3U, 4U, 7U, 7, 0});
  Data unchanged{7U};
  try { EmitFinalTilingByCase(unchanged, 32U, "runtime", "default", 4U, 7, -1); } catch (...) { return 5; }
  return unchanged.key == 7U && !observation.enabled ? 0 : 6;
}
)";
  ASSERT_TRUE(CompileAndRunCode(source));
}

TEST_F(TestCodegenTiling, TemplateSemanticMetadataIsCanonicalBeforeLogging) {
  att::TilingModelInfo models(3);
  const std::vector<std::string> names = {"Reduce/Common/Norm/AR/NoReuseSrc+NDDMA.Cast", "Concat/UB/Extend/Copy",
                                          "Reduce/Common@Norm#RA"};
  for (size_t index = 0UL; index < models.size(); ++index) {
    models[index].tiling_case_id = index;
    models[index].semantic_name = ascgen_utils::NormalizeTemplateSemanticName(names[index]);
  }
  att::TilingCodeGenConfig config;
  config.tiling_data_type_name = "Data";
  att::HighPerfTilingCodeGenImpl generator("test", config, models, {}, true);
  ASSERT_EQ(generator.GenTemplateSemanticInfos(), af::SUCCESS);
  std::string source = R"(
#define CheckCachedLogLevel(level) true
#define ATT_FINAL_TILING_LOGI(op, fmt, value) (void)0
#define OP_NAME "test"
)" + att::final_tiling::GenFinalTilingLogHelpers(false) +
                       R"(
struct Data { uint32_t key; uint32_t get_tiling_key() const { return key; } };
)" + generator.tiling_func_.GetOutputStr() +
                       R"(
int main() {
  const std::vector<std::string> expected = {"Reduce/Common@Norm#AR|NoReuseSrc+NDDMA.Cast",
                                           "Concat/UB#Extend|Copy", "Reduce/Common@Norm#RA"};
  for (uint32_t key = 0U; key < expected.size(); ++key) {
    Data data{key}; const auto infos = GetTemplateSemanticInfos(data);
    if (infos.size() != 1U || infos[0].semantic_name != expected[key]) { return 1; }
  }
  return 0;
}
)";
  ASSERT_TRUE(CompileAndRunCode(source));
}

class UpdateWorkspaceProbe : public att::HighPerfTilingCodeGenImpl {
 public:
  using att::HighPerfTilingCodeGenImpl::GenUpdateWorkspace;
  using att::HighPerfTilingCodeGenImpl::HighPerfTilingCodeGenImpl;
  void SetWorkspaceIds(const att::TensorIdSet &ids) {
    workspace_tensor_id_set_ = ids;
  }
};

TEST_F(TestCodegenTiling, UpdateWorkspaceEmitsAllAscGraphWorkspaceIds) {
  att::TilingModelInfo models(1);
  att::TilingCodeGenConfig config;
  config.tiling_data_type_name = "Data";
  UpdateWorkspaceProbe generator("test", config, models, {}, false);
  generator.SetWorkspaceIds({{0, {{0, {1, 2}}, {1, {22}}}}});
  generator.tiling_func_.Reset();
  generator.GenUpdateWorkspace(0);
  const auto code = generator.tiling_func_.GetOutputStr();
  EXPECT_NE(code.find("tiling_data.set_workspace22(it22->second);"), std::string::npos);
}

namespace {
att::TilingModelInfo MakeWorkspaceReuseModels() {
  att::TilingModelInfo models(2);
  models[0].schedule_group_ident = {2UL, 3UL, 4UL};
  models[0].tiling_case_id = 7U;
  models[0].workspace_size_map[16] = af::Expression::Parse("z0t_size");
  models[1].schedule_group_ident = {2UL, 3UL, 4UL};
  models[1].tiling_case_id = 7U;
  models[1].workspace_size_map[17] = af::Expression::Parse("z0t_size");
  return models;
}
}  // namespace

TEST_F(TestCodegenTiling, ReuseGroupRegistersOwnWorkspaceIds) {
  auto models = MakeWorkspaceReuseModels();
  att::TilingCodeGenConfig config{};
  config.tiling_data_type_name = "Data";
  att::HighPerfTilingCodeGenImpl generator("test", config, models, {}, false);
  generator.with_reuse_info_ = true;
  generator.SetFinalTilingObservationMetadata(1UL, 2UL, {{"", 0}});
  att::ReuseScheduleGroupInfo primary;
  primary.tiling_keys = {0U};
  att::ReuseScheduleGroupInfo current;
  current.tiling_keys = {7U};
  std::map<att::ScheduleGroupIdent, att::ReuseScheduleGroupInfo> infos{{{2UL, 3UL, 4UL}, current}};
  ASSERT_EQ(generator.GenReuseGroupTilingWrapperGetTiling("Cur", "Primary", primary, infos.cbegin()), af::SUCCESS);
  std::string source = R"(
#include <unordered_map>
#define CheckCachedLogLevel(level) true
#define ATT_FINAL_TILING_LOGI(op, fmt, value) (void)0
#define OP_LOGE(...) (void)0
#define OP_NAME "test"
)" + att::final_tiling::GenFinalTilingLogHelpers(false) +
                       R"(
template<class T> T Max(T lhs, T rhs) { return lhs > rhs ? lhs : rhs; }
struct Data { uint32_t key{7}; uint32_t z0t_size{1};
  uint32_t get_tiling_key() const { return key; }
  void set_tiling_key(uint32_t value) { key = value; }
  uint32_t get_z0t_size() const { return z0t_size; } };
using CurTilingData = Data;
using PrimaryTilingData = Data;
// 多组场景组级 GetTiling 恒带 GroupLevelCache* 形参（与复用数据解耦）；
// 本测试只校验 workspace id 注册，cache 不参与，前置声明补齐即可编译。
struct GroupLevelCache;
template<class TI, class TO> TO &RefToRef(TI &value) { return value; }
struct GroupLevelCache {};
namespace Primary {
using GroupLevelCache = ::GroupLevelCache;
// 生成器对多组场景的组级 GetTiling 恒带 GroupLevelCache* 形参（与复用数据解耦），
// wrapper 转发时透传 cache；本测试只校验 workspace id 注册，cache 直通 nullptr。
bool GetTiling(Data &data, std::unordered_map<int64_t, uint64_t> &, int32_t, GroupLevelCache *) {
  if (data.get_tiling_key() != 0U) { return false; }
  FinalTilingObservationSlotGuard guard(0U);
  CommitCurrentFinalTilingSelection({true, 0U, 0U, 0U, 0U, 0, 1}); return true;
}
}
)" + generator.tiling_func_.GetOutputStr() +
                       R"(
int main() {
  FinalTilingObservationContext context;
  FinalTilingObservationCallGuard guard(context, true, 2U);
  Data data; std::unordered_map<int64_t, uint64_t> workspace;
  if (!GetTiling(data, workspace, -1, nullptr)) { return 1; }
  return data.get_tiling_key() == 7U && workspace.count(16) == 1U && workspace.count(17) == 1U ? 0 : 2;
}
)";
  ASSERT_TRUE(CompileAndRunCode(source));
}

TEST_F(TestCodegenTiling, ReuseObservationStoresLogicalGroupIdentity) {
  att::TilingModelInfo models(1);
  models[0].schedule_group_ident = {2UL, 3UL, 4UL};
  att::TilingCodeGenConfig config;
  config.tiling_data_type_name = "Data";
  att::HighPerfTilingCodeGenImpl generator("test", config, models, {}, false);
  generator.SetFinalTilingObservationMetadata(1UL, 2UL, {{"", 0}});
  att::ReuseScheduleGroupInfo primary;
  primary.tiling_keys = {0U};
  std::map<att::ScheduleGroupIdent, att::ReuseScheduleGroupInfo> infos{{{2UL, 3UL, 4UL}, primary}};
  ASSERT_EQ(generator.GenReuseGroupTilingWrapperGetTiling("Cur", "Primary", primary, infos.cbegin()), af::SUCCESS);
  std::string source = R"(
#include <unordered_map>
#define CheckCachedLogLevel(level) true
#define ATT_FINAL_TILING_LOGI(op, fmt, value) (void)0
#define OP_LOGE(...) (void)0
#define OP_NAME "test"
)" + att::final_tiling::GenFinalTilingLogHelpers(false) +
                       R"(
struct Data { uint32_t key{0}; uint32_t get_tiling_key() const { return key; }
  void set_tiling_key(uint32_t value) { key = value; } };
using CurTilingData = Data;
using PrimaryTilingData = Data;
template<class TI, class TO> TO &RefToRef(TI &value) { return value; }
// 与GenReuseGroupTilingWrapperGetTiling生成的wrapper签名对齐：cache形参恒生成（与复用数据解耦），
// 类型为head单份生成于外层命名空间，wrapper签名用非限定名
using GroupLevelCache = int;
namespace Primary {
bool GetTiling(Data &, std::unordered_map<int64_t, uint64_t> &, int32_t, GroupLevelCache* cache = nullptr) {
  (void)cache;
  FinalTilingObservationSlotGuard guard(0U);
  CommitCurrentFinalTilingSelection({true, 0U, 0U, 0U, 0U, 0, 1}); return true;
}
}
)" + generator.tiling_func_.GetOutputStr() +
                       R"(
int main() {
  FinalTilingObservationContext context;
  FinalTilingObservationCallGuard guard(context, true, 2U);
  Data data; std::unordered_map<int64_t, uint64_t> workspace;
  // wrapper定义的cache形参无默认值（与生成形态一致），调用显式传nullptr占位
  if (!GetTiling(data, workspace, -1, nullptr)) { return 1; }
  const auto &snapshot = context.selections[1];
  return snapshot.valid && snapshot.graph == 2U && snapshot.result == 3U && snapshot.group == 4U ? 0 : 2;
}
)";
  ASSERT_TRUE(CompileAndRunCode(source));
}

TEST_F(TestCodegenTiling, PgoObservationCapturesCurrentCaseInsteadOfDefault) {
  att::TilingModelInfo models(1);
  models[0].tiling_case_id = 7U;
  att::TilingCodeGenConfig config;
  config.tiling_data_type_name = "Data";
  att::HighPerfTilingCodeGenImpl generator("test", config, models, {}, true);
  generator.GenInductorExecutePGOSolver(models[0]);
  std::string source = R"(
#include <unordered_map>
#define CheckCachedLogLevel(level) true
#define ATT_FINAL_TILING_LOGI(op, fmt, value) (void)0
#define OP_NAME "test"
)" + att::final_tiling::GenFinalTilingLogHelpers(false) +
                       R"(
struct Data { uint32_t key{0}; uint32_t get_tiling_key() const { return key; } };
using AutofuseTilingData = Data;
struct AutofuseTilingDataPerf { Data tiling_data; double best_perf;
  std::vector<FinalTilingSelectionSnapshot> final_tiling_selections; };
struct SearchConfig {};
struct Base { virtual bool ExecutePGOSolver(Data &, std::vector<AutofuseTilingDataPerf> &, Data *, void *,
  std::unordered_map<int64_t, uint64_t> &, std::vector<uint32_t *>, const SearchConfig *) = 0; };
struct Case : Base {
  const SearchConfig *pending_search_cfg_{nullptr};
  bool GetTiling(Data &data, double &) { data.key = 7U; return true; }
  double GetPerf(Data &) { return 1.0; }
)" + generator.tiling_func_.GetOutputStr() +
                       R"(
};
int main() {
  FinalTilingObservationContext context;
  FinalTilingObservationCallGuard guard(context, true, 2U);
  { FinalTilingObservationSlotGuard slot(0U);
    CommitCurrentFinalTilingSelection({true, 0U, 0U, 0U, 14U, 14, 0}); }
  Data data; std::vector<AutofuseTilingDataPerf> candidates;
  std::unordered_map<int64_t, uint64_t> workspace;
  Case impl;
  if (!impl.ExecutePGOSolver(data, candidates, nullptr, nullptr, workspace)) { return 1; }
  const auto &snapshots = candidates[0].final_tiling_selections;
  if (snapshots[0].tiling_key != 7U || snapshots[1].valid || context.selections[0].tiling_key != 14U) { return 2; }
  RestoreFinalTilingSelectionSnapshots(snapshots);
  return context.selections[0].tiling_key == 7U && !context.selections[1].valid ? 0 : 3;
}
)";
  ASSERT_TRUE(CompileAndRunCode(source));
}

TEST_F(TestCodegenTiling, TemplateSemanticTopnDedupKeepsWinningObservationWithoutCopy) {
  for (bool measured : {false, true}) {
    std::stringstream helpers;
    if (measured) {
      GenDeduplicateMeasuredCandidateSolutions(helpers);
    } else {
      GenDeduplicateCandidateSolutions(helpers);
    }
    std::string source = R"(
#include <cmath>
#include <map>
#include <unordered_map>
#define OP_LOGI(...) (void)0
#define OP_LOGW(...) (void)0
#define CheckCachedLogLevel(level) true
#define ATT_FINAL_TILING_LOGI(op, fmt, value) (void)0
#define OP_NAME "test"
)" + att::final_tiling::GenFinalTilingLogHelpers(false) +
                         R"(
struct Data {}; struct ResLimit {};
)" + GenCandidateSolutionProtocolForInductor("Data", true) +
                         helpers.str() + "constexpr bool kMeasured = " + (measured ? "true;" : "false;") + R"(
int main() {
  std::vector<CandidateSolution> solutions(3U);
  for (size_t index = 0UL; index < solutions.size(); ++index) {
    auto &solution = solutions[index];
    solution.canonical_repr = index < 2UL ? "same" : "other";
    solution.modeled_perf = kMeasured ? 3.0 - index : 3.0;
    solution.is_default = !kMeasured && index == 1UL;
    solution.final_tiling_selections.resize(1U);
    solution.final_tiling_selections[0].case_id = static_cast<int32_t>(index);
  }
  const auto *kept_snapshot = solutions[1].final_tiling_selections.data();
  DeduplicateCandidateSolutions(solutions);
  return solutions.size() == 2U && solutions[0].final_tiling_selections.data() == kept_snapshot &&
      solutions[0].final_tiling_selections[0].case_id == 1 ? 0 : 1;
}
)";
    ASSERT_TRUE(CompileAndRunCode(source));
  }
}

TEST_F(TestCodegenTiling, FinalTilingObservationAllocationFailuresPreserveSolverAndReentry) {
  std::string source = R"(
#include <cstdlib>
#include <new>
bool fail_allocation = false;
void *operator new(std::size_t size) {
  if (fail_allocation) { fail_allocation = false; throw std::bad_alloc(); }
  if (auto *value = std::malloc(size)) { return value; }
  throw std::bad_alloc();
}
void operator delete(void *value) noexcept { std::free(value); }
void operator delete(void *value, std::size_t) noexcept { std::free(value); }
#define CheckCachedLogLevel(level) true
#define ATT_FINAL_TILING_LOGI(op, fmt, value) (void)0
#define OP_NAME "test"
)" + att::final_tiling::GenFinalTilingLogHelpers(false) +
                       R"(
int main() {
  FinalTilingObservationContext outer;
  FinalTilingObservationCallGuard outer_guard(outer, true, 1U);
  FinalTilingObservationSlotGuard outer_slot(0U);
  CommitCurrentFinalTilingSelection({true, 0U, 0U, 0U, 7U, 7, 0});
  for (size_t count : {1UL, 64UL, 4096UL}) {
    FinalTilingObservationContext inner;
    fail_allocation = true;
    try {
      FinalTilingObservationCallGuard inner_guard(inner, true, count);
      if (inner.enabled || IsFinalTilingObservationEnabled()) { return 1; }
    } catch (...) { return 2; }
    if (!IsFinalTilingObservationEnabled() || outer.selections[0].tiling_key != 7U) { return 3; }
    for (bool capture : {false, true}) {
      FinalTilingObservationContext trial;
      FinalTilingObservationCallGuard trial_guard(trial, true, count);
      fail_allocation = true;
      const auto snapshots = capture ? CaptureFinalTilingSelectionSnapshot(0U, {}) : GetFinalTilingSelectionSnapshots();
      if (!snapshots.empty() || trial.enabled) { return 4; }
    }
  }
  return outer.selections[0].tiling_key == 7U ? 0 : 5;
}
)";
  ASSERT_TRUE(CompileAndRunCode(source));
}

TEST_F(TestCodegenTiling, TopnObservationVisitsOnlySelectedResultWithPerGroupFallback) {
  auto fused = GenBasicFusedScheduleResult({}, af::ops::One);
  const auto result = fused.node_idx_to_scheduled_results[0][0];
  fused.node_idx_to_scheduled_results[0].assign(2U, result);
  codegen_func_ = att::GenTilingImplAutoFuseV3;
  std::stringstream topn_logs;
  GenTopnTemplateSemanticLogs(topn_logs, true, 2U);
  std::string source = R"(
#include <string>
#include <vector>
std::vector<std::string> captured;
#define OP_LOGW(...) (void)0
#define CheckCachedLogLevel(level) true
#define ATT_FINAL_TILING_LOGI(op, fmt, value) captured.emplace_back(value)
#define OP_NAME "test"
)" + att::final_tiling::GenFinalTilingLogHelpers(false) +
                       R"(
int fallback_calls = 0; bool fail_names = false;
struct Data {
  uint32_t get_tiling_key() const { return 0U; }
  uint32_t get_block_dim() const { return 12U; }
};
struct AutofuseTilingData { Data graph0_result0_g0_tiling_data, graph0_result1_g0_tiling_data;
  uint32_t get_graph0_tiling_key() const { return 1U; } };
template<uint32_t Result> std::vector<TemplateSemanticInfo> Fallback(Data &) {
  ++fallback_calls; if (fail_names) { throw std::bad_alloc(); }
  TemplateSemanticInfo info; info.result = Result; info.semantic_name = "fallback"; return {info}; }
bool Selected(Data &, const FinalTilingSelectionSnapshot &snapshot, FinalTilingGroupSelection &selection) {
  selection.semantic_name = "selected"; return snapshot.valid; }
namespace optiling {
namespace AscGraph0ScheduleResult0G0 {
  void EmitFinalTilingByCase(Data &, uint32_t, const char *, const char *, uint32_t, int32_t, int64_t) {
    std::abort();
  }
  auto GetTemplateSemanticInfos(Data &data) { return Fallback<0>(data); }
  auto GetFinalTilingSelectionFromSnapshot(Data &d, const FinalTilingSelectionSnapshot &s,
    FinalTilingGroupSelection &v) { return Selected(d, s, v); } }
namespace AscGraph0ScheduleResult1G0 {
  void EmitFinalTilingByCase(Data &, uint32_t cores, const char *source, const char *mode, uint32_t group,
                            int32_t, int64_t output_index) {
    if (cores != 12U) { std::abort(); }
    FinalTilingContext context{};
    context.schema = 1;
    context.source = source;
    context.selection_mode = mode;
    context.op = OP_NAME;
    context.result = 1;
    context.group = group;
    context.repr_kind = "full_json";
    context.tiling_repr = output_index == 0 ? "{\"tile\":8}" : std::string(1600U, 'x');
    FinalTilingSelectionSnapshot snapshot;
    if (GetFinalTilingSelectionSnapshot(1U, snapshot)) {
      context.pipe_estimates = {{"V", 12.0, true}};
    }
    EmitFinalTilingRecord(context, output_index);
  }
  auto GetTemplateSemanticInfos(Data &data) { return Fallback<1>(data); }
  auto GetFinalTilingSelectionFromSnapshot(Data &d, const FinalTilingSelectionSnapshot &s,
    FinalTilingGroupSelection &v) { return Selected(d, s, v); } }
}
)" + GenTemplateSemanticInfosForInductor(fused) +
                       R"(
struct Candidate {
  AutofuseTilingData tiling_data;
  std::vector<FinalTilingSelectionSnapshot> final_tiling_selections;
};
struct Response { std::vector<Candidate> candidate_solutions; };
void LogCandidates(Response &response) {
)" + topn_logs.str() +
                       R"(
}
int main() {
  AutofuseTilingData data;
  std::vector<FinalTilingSelectionSnapshot> snapshots(2U);
  snapshots[1] = {true, 0U, 1U, 0U, 0U, 0, 0};
  FinalTilingObservationContext context;
  {
    FinalTilingObservationCallGuard disabled(context, false, 2U);
    for (size_t count = 0UL; count < 4096UL; ++count) {
      if (!optiling::GetTemplateSemanticInfos(data, snapshots).empty() || fallback_calls != 0) { return 3; }
    }
  }
  FinalTilingObservationCallGuard enabled(context, true, 2U);
  auto infos = optiling::GetTemplateSemanticInfos(data, snapshots);
  if (infos.size() != 1U || infos[0].result != 1U || infos[0].semantic_name != "selected") { return 1; }
  Response response{{{data, snapshots}, {data, {}}}};
  LogCandidates(response);
  std::string logs;
  for (const auto &line : captured) { logs += line + "\n"; }
  if (logs.find("[ATT][TOPN_TILING] stage=topn_output output[0]") == std::string::npos ||
      logs.find("pipe_estimates=\"{\\\"V\\\":12.000000}\"") == std::string::npos ||
      logs.find("[ATT][TOPN_TILING_BEGIN] stage=topn_output output[1]") == std::string::npos ||
      logs.find("pipe_estimates=null") == std::string::npos ||
      logs.find("[ATT][TOPN_TILING_CHUNK]") == std::string::npos ||
      logs.find("[ATT][TOPN_TILING_END]") == std::string::npos ||
      logs.find("[ATT][FINAL_TILING") != std::string::npos || !context.enabled) { return 6; }
  snapshots[1].valid = false;
  infos = optiling::GetTemplateSemanticInfos(data, snapshots);
  if (infos.size() != 1U || infos[0].result != 1U || infos[0].semantic_name != "fallback") { return 2; }
  fail_names = true;
  if (!optiling::GetTemplateSemanticInfos(data, snapshots).empty() || context.enabled) { return 4; }
  const auto calls = fallback_calls;
  return optiling::GetTemplateSemanticInfos(data, snapshots).empty() && fallback_calls == calls ? 0 : 5;
}
)";
  ASSERT_TRUE(CompileAndRunCode(source));
}

// Task 2: Config truth table — request construction & config semantics

TEST_F(TestCodegenTiling, TopnWrapperMapsEmptyConfigsToInternalNoConfigPath) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")});
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_NE(tiling_impl.find("if (input_configs.empty()) {"), std::string::npos);
  EXPECT_NE(tiling_impl.find("request.input_configs = nullptr;"), std::string::npos);
  EXPECT_NE(tiling_impl.find("request.input_configs = &input_configs;"), std::string::npos);
  EXPECT_EQ(tiling_impl.find("normalized_configs"), std::string::npos);
}

TEST_F(TestCodegenTiling, TopnWrapperConstructsRequestAndInvokesGetTiling) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")});
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  // Wrapper should construct request/response objects and invoke GetTiling with them.
  EXPECT_NE(tiling_impl.find("GetTilingRequest request;"), std::string::npos);
  EXPECT_NE(tiling_impl.find("GetTilingResponse response;"), std::string::npos);
  EXPECT_NE(tiling_impl.find("GetTopnCandidateSolutions(request, response)"), std::string::npos);
}

TEST_F(TestCodegenTiling, GetTilingOriginalConfigDetectionIncludesInternalPath) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")});
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_NE(tiling_impl.find("const bool internal_no_config_path = (request.input_configs == nullptr);"),
            std::string::npos);
  EXPECT_NE(tiling_impl.find("const bool explicit_no_config_path = request.input_configs != nullptr && "),
            std::string::npos);
  EXPECT_NE(tiling_impl.find("const bool original_config_path = internal_no_config_path || explicit_no_config_path;"),
            std::string::npos);
  EXPECT_EQ(tiling_impl.find("is_default_config_request"), std::string::npos);
}

TEST_F(TestCodegenTiling, GetTilingIteratesConfigsInOrder) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")});
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  // Multi-config must iterate in input order
  EXPECT_NE(tiling_impl.find("for (const auto *cfg : config_ptrs)"), std::string::npos);
  // Each config feeds PGOSearchTilingKey within the loop
  EXPECT_NE(tiling_impl.find("PGOSearchTilingKey("), std::string::npos);
}

TEST_F(TestCodegenTiling, GetTilingInternalPathOnlyForNullptr) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")});
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  // nullptr comparison exists in GetTiling for internal path detection
  EXPECT_NE(tiling_impl.find("request.input_configs == nullptr"), std::string::npos);
  // Internal path keeps search_cfg nullptr so each Result/TilingCase uses its original generated config.
  EXPECT_NE(tiling_impl.find("internal_no_config_path"), std::string::npos);
  EXPECT_NE(tiling_impl.find("config_ptrs.push_back(nullptr)"), std::string::npos);
  EXPECT_EQ(tiling_impl.find("configs.push_back(SearchConfig())"), std::string::npos);
  const auto search_call_pos =
      tiling_impl.find("PGOSearchTilingKey(raw_candidates, cur_search_tiling, -1, &cur_search_tiling, ");
  ASSERT_NE(search_call_pos, std::string::npos);
  const auto search_call_end = tiling_impl.find(");", search_call_pos);
  ASSERT_NE(search_call_end, std::string::npos);
  EXPECT_NE(tiling_impl.substr(search_call_pos, search_call_end - search_call_pos).find("cfg"), std::string::npos);
}

TEST_F(TestCodegenTiling, ExplicitConfigsPassSearchConfigPointerToTopnSearch) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")});
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_NE(tiling_impl.find("for (const auto &cfg : configs) { config_ptrs.push_back(&cfg); }"), std::string::npos);
  EXPECT_NE(tiling_impl.find("cfg->ub_threshold"), std::string::npos);
  const auto search_call_pos =
      tiling_impl.find("PGOSearchTilingKey(raw_candidates, cur_search_tiling, -1, &cur_search_tiling, ");
  ASSERT_NE(search_call_pos, std::string::npos);
  const auto search_call_end = tiling_impl.find(");", search_call_pos);
  ASSERT_NE(search_call_end, std::string::npos);
  EXPECT_NE(tiling_impl.substr(search_call_pos, search_call_end - search_call_pos).find("cfg"), std::string::npos);
}

TEST_F(TestCodegenTiling, ParseSearchConfigsParsesExplicitConfigsOnly) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")});
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_EQ(tiling_impl.find("if (raws.empty()) {"), std::string::npos);
  EXPECT_EQ(tiling_impl.find("return {SearchConfig()};"), std::string::npos);
}

TEST_F(TestCodegenTiling, ParseSearchConfigShouldNormalizeZeroUbThreshold) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")});
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_NE(tiling_impl.find("constexpr double kMinUbThreshold = 0.001;"), std::string::npos);
  EXPECT_NE(tiling_impl.find("if (std::fabs(out.ub_threshold) < 1e-8) { out.ub_threshold = kMinUbThreshold; }"),
            std::string::npos);
}

TEST_F(TestCodegenTiling, TopnCandidatesKeepDefaultFirst) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")});
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_NE(tiling_impl.find("Topn selector helpers: default-first"), std::string::npos);
  EXPECT_NE(tiling_impl.find("if (lhs.is_default != rhs.is_default) { return lhs.is_default; }"), std::string::npos);
  EXPECT_EQ(tiling_impl.find("solution.is_default = false;"), std::string::npos);
}

TEST_F(TestCodegenTiling, AppendsDefaultCandidateWhenPgoMissesDefault) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")});
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_NE(tiling_impl.find("bool found_default_candidate = false;"), std::string::npos);
  EXPECT_NE(tiling_impl.find("if (!default_repr.empty() && !found_default_candidate) {"), std::string::npos);
  EXPECT_NE(tiling_impl.find("default_solution.tiling_data = default_tiling;"), std::string::npos);
  EXPECT_NE(tiling_impl.find("default_solution.is_default = true;"), std::string::npos);
  EXPECT_NE(tiling_impl.find("if (!default_repr.empty() && !found_default_candidate) {\n"
                             "    if (response.error_message.empty()) {"),
            std::string::npos);
  EXPECT_NE(tiling_impl.find("default topn candidate not found"), std::string::npos);
  EXPECT_EQ(tiling_impl.find("response.error_message = \"GetTiling failed for default topn config\""),
            std::string::npos);
}

// Task 1 Step 2: multi-group semantic annotations — must match TF PGO real implementation

// Verify multi-group generates graph-level tiling keys and perf aggregation via UpdateCurPerfAndBlockByGroup
TEST_F(TestCodegenTiling, MultiGroupUsesGraphLevelTilingKeysAndPerfAggregation) {
  auto fused_schedule_result = GenMultiGroupFusedScheduleResult();
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  // Multi-group must generate PGOSearchTilingKey with best_perf pointer (not ref)
  EXPECT_NE(tiling_impl.find("PGOSearchTilingKey"), std::string::npos);
  // Must have config iteration for SearchConfig
  EXPECT_NE(tiling_impl.find("for (const auto *cfg : config_ptrs)"), std::string::npos);
  // Multi-group repr must use graph-level tiling keys
  EXPECT_NE(tiling_impl.find("graph0_tiling_key"), std::string::npos);
  // Multi-group perf aggregation must use UpdateCurPerfAndBlockByGroup
  EXPECT_NE(tiling_impl.find("UpdateCurPerfAndBlockByGroup"), std::string::npos);
}

TEST_F(TestCodegenTiling, MultiGroupMustNotUseBasicPGOSearchTilingKeyOverload) {
  auto fused_schedule_result = GenMultiGroupFusedScheduleResult();
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  // Must not generate basic PGOSearchTilingKey that takes AutofuseTilingData & directly
  EXPECT_EQ(tiling_impl.find("PGOSearchTilingKey(raw_candidates, AutofuseTilingData &"), std::string::npos);
  // Must not generate basic PGOSearchTilingKey with search_tiling output at -1 case id
  EXPECT_EQ(tiling_impl.find("PGOSearchTilingKey(raw_candidates, search_tiling, -1, &search_tiling"),
            std::string::npos);
}

TEST_F(TestCodegenTiling, CodegenGenerateForInductorShouldEmitSplitMarkers) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")});
  codegen::Codegen codegen(codegen::CodegenOptions{});
  codegen::CodegenResult result;

  ASSERT_EQ(codegen.GenerateForInductor(fused_schedule_result, result), af::SUCCESS);

  EXPECT_EQ(result.tiling.find("// AUTOFUSE_SPLIT_FILE_BEGIN: TilingHead"), std::string::npos);
  EXPECT_EQ(result.tiling.find("// AUTOFUSE_SPLIT_FILE_END: TilingHead"), std::string::npos);
  EXPECT_NE(result.tiling.find("// AUTOFUSE_SPLIT_FILE_BEGIN: TilingStateHeader"), std::string::npos);
  EXPECT_NE(result.tiling.find("// AUTOFUSE_SPLIT_FILE_BEGIN: TilingLogHeader"), std::string::npos);
  EXPECT_NE(result.tiling.find("// AUTOFUSE_SPLIT_FILE_BEGIN: TilingPgoHeader"), std::string::npos);
  EXPECT_NE(result.tiling.find("// AUTOFUSE_SPLIT_FILE_BEGIN: TilingSolverHeader"), std::string::npos);
  EXPECT_NE(result.tiling.find("// AUTOFUSE_SPLIT_FILE_BEGIN: TilingApiHeader"), std::string::npos);
  EXPECT_EQ(result.tiling.find("// AUTOFUSE_SPLIT_FILE_BEGIN: TilingBaseHeader"), std::string::npos);
  EXPECT_EQ(result.tiling.find("// AUTOFUSE_SPLIT_FILE_BEGIN: TilingEntryHeader"), std::string::npos);
  EXPECT_EQ(result.tiling.find("// AUTOFUSE_SPLIT_FILE_BEGIN: TilingTailHeader"), std::string::npos);
  EXPECT_NE(result.tiling.find("#include \"autofuse_tiling_func_api.h\""), std::string::npos);
  const auto get_marker_content = [&result](const std::string &key) {
    const std::string begin = "// AUTOFUSE_SPLIT_FILE_BEGIN: " + key;
    const std::string end = "// AUTOFUSE_SPLIT_FILE_END: " + key;
    const size_t begin_pos = result.tiling.find(begin);
    EXPECT_NE(begin_pos, std::string::npos);
    const size_t content_pos = result.tiling.find('\n', begin_pos);
    EXPECT_NE(content_pos, std::string::npos);
    const size_t end_pos = result.tiling.find(end, content_pos);
    EXPECT_NE(end_pos, std::string::npos);
    return result.tiling.substr(content_pos + 1U, end_pos - content_pos - 1U);
  };
  const std::string state_header = get_marker_content("TilingStateHeader");
  const std::string solver_header = get_marker_content("TilingSolverHeader");
  const std::string api_header = get_marker_content("TilingApiHeader");
  EXPECT_EQ(state_header.find("#include \"autofuse_tiling_func_"), std::string::npos);
  EXPECT_EQ(solver_header.find("#include \"autofuse_tiling_func_"), std::string::npos);
  EXPECT_EQ(api_header.find("#include \"autofuse_tiling_func_"), std::string::npos);
  EXPECT_NE(result.tiling.find("// AUTOFUSE_SPLIT_FILE_BEGIN: tiling_def_and_tiling_const"), std::string::npos);
  EXPECT_NE(result.tiling.find("extern \"C\" int64_t AutofuseTiling"), std::string::npos);
  EXPECT_NE(result.tiling.find("extern \"C\" int64_t GenerateTopnSolutions"), std::string::npos);
  EXPECT_NE(result.tiling.find("GetTilingDataRepr("), std::string::npos);
}

TEST_F(TestCodegenTiling, InductorEntryUsingSolverHelpersShouldIncludeSolverHeader) {
  auto graph = ascir::ShareGraph::TailBrcTailReduceFusedGraph(3);
  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  ascir::FusedScheduledResult fused_schedule_result;

  ASSERT_EQ(optimizer.Optimize(graph, fused_schedule_result), af::SUCCESS);
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_NE(tiling_files.find(codegen::kTilingDefAndConstIdentify), tiling_files.end());
  const auto &entry = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  ASSERT_NE(entry.find("Max("), std::string::npos);
  ASSERT_NE(entry.find("Ceiling("), std::string::npos);
  EXPECT_NE(entry.find("#include \"autofuse_tiling_func_solver.h\""), std::string::npos);
}

TEST_F(TestCodegenTiling, GenerateForInductorPgoFalseShouldKeepModeledTopn) {
  ScopedAutofusePgoFlag pgo_flag(false);
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")});
  codegen::Codegen codegen(codegen::CodegenOptions{});
  codegen::CodegenResult result;

  ASSERT_EQ(codegen.GenerateForInductor(fused_schedule_result, result), af::SUCCESS);

  EXPECT_EQ(result.tiling.find("AUTOFUSE_SPLIT_FILE_BEGIN: PgoRunner"), std::string::npos);
  EXPECT_EQ(result.tiling.find("AUTOFUSE_SPLIT_FILE_BEGIN: PgoDeviceSource"), std::string::npos);
  EXPECT_EQ(result.tiling.find("GenerateMeasuredTopnSolutions"), std::string::npos);
  EXPECT_NE(result.tiling.find("Topn selector helpers: default-first"), std::string::npos);
  EXPECT_NE(result.tiling.find("EvaluateModeledPerf(raw_candidate.tiling_data)"), std::string::npos);
  EXPECT_NE(result.tiling.find("ParseSearchConfigs("), std::string::npos);
  const size_t modeled_search = result.tiling.find("static int64_t GetTopnCandidateSolutions");
  const size_t modeled_entry = result.tiling.find("extern \"C\" int64_t GenerateTopnSolutions", modeled_search);
  ASSERT_NE(modeled_search, std::string::npos);
  ASSERT_NE(modeled_entry, std::string::npos);
  const std::string modeled_body = result.tiling.substr(modeled_search, modeled_entry - modeled_search);
  EXPECT_NE(modeled_body.find("const uint32_t available_aiv_num = std::min(limit->aiv_num, g_no_limit_res.aiv_num)"),
            std::string::npos);
  EXPECT_EQ(modeled_body.find("PGOByCoreNumSearchTilingKey"), std::string::npos);
}

TEST_F(TestCodegenTiling, DisabledInductorPgoShouldOverrideAttPgoEnvironment) {
  ScopedAutofusePgoFlag pgo_flag(true);
  codegen_func_ = att::GenTilingImplAutoFuseV3;
  DisableInductorPgo();
  auto fused_schedule_result = GenSingleGroupFusedScheduleResultWithApiTilingField();

  const auto tiling_files = this->GenerateForInductor(fused_schedule_result);

  for (const auto &[key, source] : tiling_files) {
    EXPECT_EQ(source.find("PGOProfileReuseGroup"), std::string::npos) << key;
    EXPECT_EQ(source.find("PGOByCoreNumSearchTilingKey"), std::string::npos) << key;
  }
  EXPECT_EQ(tiling_files.find(codegen::kPgoRunnerIdentify), tiling_files.end());
}

void AssertSchemeAContract(const codegen::CodegenResult &result) {
  const std::string runner = GetSplitContent(result.tiling, "PgoRunner");
  const std::string device_source = GetSplitContent(result.tiling, "PgoDeviceSource");
  ASSERT_FALSE(runner.empty());
  ASSERT_FALSE(device_source.empty());
  EXPECT_EQ(runner.find("kInductorPgoRunnerAbi"), std::string::npos);
  EXPECT_EQ(device_source.find("AUTOFUSE_PGO_DEVICE_SOURCE_ABI"), std::string::npos);
  EXPECT_NE(device_source.find(result.kernel), std::string::npos);
  EXPECT_NE(result.tiling.find("extern \"C\" int64_t GenerateMeasuredTopnSolutions("), std::string::npos);
  EXPECT_NE(result.tiling.find("if (callback_ret == kPgoProfileUnsupported)"), std::string::npos);
  EXPECT_NE(result.tiling.find("return callback_ret;"), std::string::npos);
  EXPECT_EQ(result.tiling.find("kInductorPgoProxyAbi"), std::string::npos);
  EXPECT_NE(result.tiling.find("return RunInductorPgoProxy(input_configs, topn, tiling_datas, workspaces, block_dims,"),
            std::string::npos);
  EXPECT_EQ(result.tiling.find("FallbackToInductorPgoDefaultSolution"), std::string::npos);
  EXPECT_NE(result.tiling.find("FallbackToInductorModeledTopn"), std::string::npos);
  EXPECT_NE(result.tiling.find("PGOByCoreNumSearchTilingKey(measured_tiling_datas"), std::string::npos);
  EXPECT_EQ(result.tiling.find("GetBuiltinTfPgoConfigs()"), std::string::npos);
}

void AssertSchemeAFallback(const std::string &tiling) {
  EXPECT_NE(tiling.find("if (!ResolveInductorPgoArtifacts(artifacts)) {\n"
                        "    return FallbackToInductorModeledTopn(input_configs, topn,"),
            std::string::npos);
  EXPECT_NE(tiling.find("if (!parsed) {\n"
                        "    OP_LOGW(OP_NAME, \"Inductor PGO runner or result parsing failed, "
                        "runner_ret=%d\", runner_ret);\n"
                        "    return FallbackToInductorModeledTopn(input_configs, topn,"),
            std::string::npos);
  EXPECT_NE(tiling.find("mkdtemp(result_dir_template)"), std::string::npos);
  EXPECT_NE(tiling.find("path = std::string(result_dir_template) + \"/result.bin\""), std::string::npos);
  EXPECT_NE(tiling.find("rmdir(PgoParentPath(path).c_str())"), std::string::npos);
  EXPECT_EQ(tiling.find("mkstemp(result_template)"), std::string::npos);
  EXPECT_NE(tiling.find("raw_candidate.best_perf"), std::string::npos);
  EXPECT_NE(tiling.find("PgoConfig::Instance().tensor_args"), std::string::npos);
  EXPECT_NE(tiling.find("PgoConfig::Instance().stream"), std::string::npos);
  EXPECT_NE(tiling.find("kept.modeled_perf > solution.modeled_perf"), std::string::npos);
  EXPECT_NE(tiling.find("single_callback(PgoConfig::Instance().tensor_args"), std::string::npos);
}

void AssertSchemeASelectors(const std::string &tiling) {
  const size_t measured_search = tiling.find("static int64_t GetTopnCandidateSolutions");
  const size_t proxy_start = tiling.find("#include <spawn.h>", measured_search);
  ASSERT_NE(measured_search, std::string::npos);
  ASSERT_NE(proxy_start, std::string::npos);
  const std::string measured_body = tiling.substr(measured_search, proxy_start - measured_search);
  EXPECT_EQ(measured_body.find("ParseSearchConfigs("), std::string::npos);
  EXPECT_EQ(measured_body.find("EvaluateModeledPerf(raw_candidate.tiling_data)"), std::string::npos);
  EXPECT_EQ(measured_body.find("if (lhs.is_default != rhs.is_default)"), std::string::npos);
  const size_t fallback_start = tiling.rfind("namespace inductor_pgo_fallback {");
  const size_t fallback_end = tiling.find("}  // namespace inductor_pgo_fallback", fallback_start);
  ASSERT_NE(fallback_start, std::string::npos);
  ASSERT_NE(fallback_end, std::string::npos);
  const std::string fallback_body = tiling.substr(fallback_start, fallback_end - fallback_start);
  EXPECT_NE(fallback_body.find("ParseSearchConfigs("), std::string::npos);
  EXPECT_NE(fallback_body.find("EvaluateModeledPerf(raw_candidate.tiling_data)"), std::string::npos);
  EXPECT_NE(fallback_body.find("if (lhs.is_default != rhs.is_default)"), std::string::npos);
  const auto append_default_pos =
      tiling.find("response.candidate_solutions.push_back({default_tiling, default_perf, true, default_repr})");
  const auto select_topn_pos = tiling.find("SelectTopnCandidateSolutions(response.candidate_solutions, topn)");
  const auto export_measured_pos = tiling.find("measured_candidates->push_back(");
  const auto truncate_pos = tiling.find("solutions.resize(static_cast<size_t>(topn))", export_measured_pos);
  ASSERT_NE(append_default_pos, std::string::npos);
  ASSERT_NE(select_topn_pos, std::string::npos);
  ASSERT_NE(export_measured_pos, std::string::npos);
  ASSERT_NE(truncate_pos, std::string::npos);
  EXPECT_LT(append_default_pos, select_topn_pos);
  EXPECT_LT(export_measured_pos, truncate_pos);
}

TEST_F(TestCodegenTiling, GenerateForInductorPgoTrueShouldEmitSchemeAContract) {
  ScopedAutofusePgoFlag pgo_flag(true);
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol(64), af::Symbol(128)});
  fused_schedule_result.node_idx_to_scheduled_results[0].resize(1);
  codegen::Codegen codegen(codegen::CodegenOptions{});
  codegen::CodegenResult result;

  ASSERT_EQ(codegen.GenerateForInductor(fused_schedule_result, result), af::SUCCESS);

  AssertSchemeAContract(result);
  AssertSchemeAFallback(result.tiling);
  AssertSchemeASelectors(result.tiling);
  const size_t first_unused_callback = result.tiling.find("  (void)prof_callback;\n  (void)prof_batch_callback;");
  ASSERT_NE(first_unused_callback, std::string::npos);
  EXPECT_NE(result.tiling.find("  (void)prof_callback;\n  (void)prof_batch_callback;", first_unused_callback + 1U),
            std::string::npos);
}

TEST_F(TestCodegenTiling, GenerateForInductorPgoTopnShouldPreserveDefaultCandidateWhenTopnGreaterThanOne) {
  ScopedAutofusePgoFlag pgo_flag(true);
  // A zero-size axis marks the fixture as an empty-tensor scene, which falls back to the stub tiling path
  // without ATT codegen, so use a non-zero axis to exercise the ATT generator.
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol(64), af::Symbol(128)}, af::Symbol(1));
  fused_schedule_result.node_idx_to_scheduled_results[0].resize(1);
  codegen::Codegen codegen(codegen::CodegenOptions{});
  codegen::CodegenResult result;

  ASSERT_EQ(codegen.GenerateForInductor(fused_schedule_result, result), af::SUCCESS);

  EXPECT_NE(result.tiling.find("if (topn > 1 && solutions.size() > 1U)"), std::string::npos);
  EXPECT_NE(result.tiling.find("const auto default_solution = std::find_if(solutions.begin(), solutions.end()"),
            std::string::npos);
  EXPECT_NE(result.tiling.find("std::rotate(solutions.begin() + 1, default_solution, default_solution + 1);"),
            std::string::npos);
  EXPECT_EQ(result.tiling.find("TORCHINDUCTOR_NPU_EXT_AUTOTUNE_TOPN"), std::string::npos);
  EXPECT_NE(result.tiling.find("GetTilingCore(default_tiling, -1)"), std::string::npos);
  EXPECT_NE(result.tiling.find("bool GetTilingCore(AutofuseTilingData &tiling_data, int32_t tiling_case_id, "
                               "double *perf) {"),
            std::string::npos);
  EXPECT_NE(result.tiling.find("EmitFinalTilingByCase(*tiling, tiling->get_block_dim(), \"pgo\", \"pgo\""),
            std::string::npos);
  EXPECT_EQ(result.tiling.find("EmitFinalTiling(*tiling, tiling->get_block_dim(), \"runtime\", \"default\""),
            std::string::npos);
}

TEST_F(TestCodegenTiling, GenerateForInductorWithoutAttKeepsStubTilingEntry) {
  ScopedAutofusePgoFlag pgo_flag(false);
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol(64), af::Symbol(128)});
  const auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_NE(tiling_files.find(codegen::kTilingDefAndConstIdentify), tiling_files.end());
  const auto &source = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_NE(source.find("if (GetTiling(default_tiling, -1))"), std::string::npos);
  EXPECT_EQ(source.find("GetTilingCore(default_tiling, -1)"), std::string::npos);
}

TEST_F(TestCodegenTiling, GenerateForInductorPgoShouldExcludeCandidatesNotFasterThanDefault) {
  ScopedAutofusePgoFlag pgo_flag(true);
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol(64), af::Symbol(128)});
  fused_schedule_result.node_idx_to_scheduled_results[0].resize(1);
  codegen::Codegen codegen(codegen::CodegenOptions{});
  codegen::CodegenResult result;

  ASSERT_EQ(codegen.GenerateForInductor(fused_schedule_result, result), af::SUCCESS);

  const auto deduplicate_pos = result.tiling.find("DeduplicateCandidateSolutions(solutions);");
  const auto filter_pos = result.tiling.find("FilterMeasuredCandidatesByDefault(solutions);");
  const auto export_pos = result.tiling.find("measured_candidates->push_back(");
  const auto truncate_pos = result.tiling.find("solutions.resize(static_cast<size_t>(topn))", export_pos);
  ASSERT_NE(deduplicate_pos, std::string::npos);
  ASSERT_NE(export_pos, std::string::npos);
  ASSERT_NE(filter_pos, std::string::npos);
  ASSERT_NE(truncate_pos, std::string::npos);
  EXPECT_LT(deduplicate_pos, filter_pos);
  EXPECT_LT(filter_pos, export_pos);
  EXPECT_LT(export_pos, truncate_pos);
  EXPECT_NE(result.tiling.find("!solution.is_default && !(solution.modeled_perf < default_perf)"), std::string::npos);
}

TEST_F(TestCodegenTiling, GenerateForInductorPgoFailureShouldFallbackToModeledTopn) {
  ScopedAutofusePgoFlag pgo_flag(true);
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol(64), af::Symbol(128)});
  fused_schedule_result.node_idx_to_scheduled_results[0].resize(1);
  codegen::Codegen codegen(codegen::CodegenOptions{});
  codegen::CodegenResult result;

  ASSERT_EQ(codegen.GenerateForInductor(fused_schedule_result, result), af::SUCCESS);

  EXPECT_NE(result.tiling.find("namespace inductor_pgo_fallback"), std::string::npos);
  EXPECT_NE(result.tiling.find("static int64_t GenerateModeledFallbackTopnSolutions"), std::string::npos);
  EXPECT_EQ(result.tiling.find("extern \"C\" int64_t GenerateModeledFallbackTopnSolutions"), std::string::npos);
  EXPECT_NE(result.tiling.find("ResLimit modeled_limit = limit"), std::string::npos);
  EXPECT_EQ(result.tiling.find("const_cast<ResLimit *>(&limit)"), std::string::npos);
  EXPECT_NE(result.tiling.find("FallbackToInductorModeledTopn(input_configs, topn"), std::string::npos);
  EXPECT_NE(result.tiling.find("SelectTopnCandidateSolutions(response.candidate_solutions, topn)"), std::string::npos);
}

TEST_F(TestCodegenTiling, GenerateForInductorPgoShouldValidateSidecarsOncePerProxy) {
  ScopedAutofusePgoFlag pgo_flag(true);
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol(64), af::Symbol(128)});
  fused_schedule_result.node_idx_to_scheduled_results[0].resize(1);
  codegen::Codegen codegen(codegen::CodegenOptions{});
  codegen::CodegenResult result;

  ASSERT_EQ(codegen.GenerateForInductor(fused_schedule_result, result), af::SUCCESS);

  EXPECT_NE(result.tiling.find("#include <mutex>"), std::string::npos);
  EXPECT_NE(result.tiling.find("std::call_once(validation_once"), std::string::npos);
  EXPECT_NE(result.tiling.find("ResolveInductorPgoArtifactsUncached"), std::string::npos);
}

TEST_F(TestCodegenTiling, GenerateForInductorPgoTrueShouldReuseTfAllCoreSearch) {
  ScopedAutofusePgoFlag pgo_flag(true);
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol(64), af::Symbol(128)});
  fused_schedule_result.node_idx_to_scheduled_results[0].resize(1);
  codegen::Codegen codegen(codegen::CodegenOptions{});
  codegen::CodegenResult result;

  ASSERT_EQ(codegen.GenerateForInductor(fused_schedule_result, result), af::SUCCESS);

  const size_t measured_search = result.tiling.find("static int64_t GetTopnCandidateSolutions");
  const size_t measured_entry =
      result.tiling.find("extern \"C\" int64_t GenerateMeasuredTopnSolutions", measured_search);
  ASSERT_NE(measured_search, std::string::npos);
  ASSERT_NE(measured_entry, std::string::npos);
  const std::string measured_body = result.tiling.substr(measured_search, measured_entry - measured_search);
  EXPECT_NE(measured_body.find("const uint32_t available_aiv_num = std::min(limit->aiv_num, g_no_limit_res.aiv_num)"),
            std::string::npos);
  EXPECT_NE(measured_body.find("const uint32_t measured_aiv_num = available_aiv_num"), std::string::npos);
  EXPECT_NE(measured_body.find("optiling::PGOByCoreNumSearchTilingKey(measured_tiling_datas, &cur_search_tiling, "
                               "measured_aiv_num)"),
            std::string::npos);
  EXPECT_NE(measured_body.find("PgoConfig::Instance().pgo_threshold_index"), std::string::npos);
  EXPECT_NE(measured_body.find("PgoConfig::Instance().batch_callback"), std::string::npos);
  EXPECT_EQ(measured_body.find("aiv_num exceeds platform limit"), std::string::npos);
  EXPECT_EQ(measured_body.find("helper_ret = optiling::PGOSearchTilingKey("), std::string::npos);
}

TEST_F(TestCodegenTiling, GenerateForPgoShouldEmitSharedMeasuredCandidateNormalization) {
  ScopedAutofusePgoFlag pgo_flag(true);
  codegen::TilingLib tiling_lib("", "");
  const auto tf_fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")});
  const auto tf_files =
      tiling_lib.Generate(tf_fused_schedule_result, {{"s0", "1"}, {"s1", "64"}}, "/tmp/autofuse_pgo_stage2", "0");
  const auto &tf_source = tf_files.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_EQ(tf_source.find("struct PgoMeasuredSearchRequest"), std::string::npos);
  EXPECT_EQ(tf_source.find("struct PgoMeasuredSearchResult"), std::string::npos);
  EXPECT_NE(tf_source.find("NormalizePgoMeasuredCandidates"), std::string::npos);
  EXPECT_NE(tf_source.find("std::vector<AutofuseTilingDataPerf> tiling_data_list;"), std::string::npos);
  EXPECT_NE(tf_source.find("NormalizePgoMeasuredCandidates(std::move(tiling_data_list))"), std::string::npos);
  EXPECT_EQ(tf_source.find("NormalizePgoMeasuredCandidates(std::move(tiling_data_perf_list))"), std::string::npos);

  const auto inductor_fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol(64), af::Symbol(128)});
  const auto inductor_files = tiling_lib.GenerateForInductor(inductor_fused_schedule_result);
  const auto &inductor_source = inductor_files.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_EQ(inductor_source.find("struct PgoMeasuredSearchRequest"), std::string::npos);
  EXPECT_EQ(inductor_source.find("struct PgoMeasuredSearchResult"), std::string::npos);
  EXPECT_NE(inductor_source.find("NormalizePgoMeasuredCandidates"), std::string::npos);
  EXPECT_NE(inductor_source.find("NormalizePgoMeasuredCandidates(std::move("), std::string::npos);
}

TEST_F(TestCodegenTiling, GenerateForInductorWithoutPgoShouldNotEmitSharedMeasuredSearchModel) {
  ScopedAutofusePgoFlag pgo_flag(false);
  codegen::TilingLib tiling_lib("", "");
  const auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol(64), af::Symbol(128)});
  const auto files = tiling_lib.GenerateForInductor(fused_schedule_result);
  const auto &source = files.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_EQ(source.find("struct PgoMeasuredSearchRequest"), std::string::npos);
  EXPECT_EQ(source.find("NormalizePgoMeasuredCandidates"), std::string::npos);
}

void AssertDlopenRunnerLoading(const std::string &runner) {
  EXPECT_NE(runner.find("int main(int argc, char *argv[])"), std::string::npos);
  EXPECT_NE(runner.find("\"GenerateMeasuredTopnSolutions\""), std::string::npos);
  EXPECT_NE(runner.find("RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE"), std::string::npos);
  EXPECT_NE(runner.find("std::atomic<uint32_t> g_pgo_active_calls"), std::string::npos);
  EXPECT_NE(runner.find("std::atomic<bool> g_pgo_closing"), std::string::npos);
  EXPECT_NE(runner.find("class PgoDsoCallGuard"), std::string::npos);
  EXPECT_NE(runner.find("g_pgo_closing.store(true"), std::string::npos);
  EXPECT_NE(runner.find("g_pgo_dso_cv.wait"), std::string::npos);
  EXPECT_NE(runner.find("dlsym(g_pgo_tiling_handle, name)"), std::string::npos);
  EXPECT_NE(runner.find("LoadInductorPgoSymbol(generate_measured_topn_solutions_fn, "
                        "\"GenerateMeasuredTopnSolutions\")"),
            std::string::npos);
  EXPECT_NE(runner.find("LoadInductorPgoSymbol(set_topn_pgo_context_fn, \"SetTopnPgoContext\")"), std::string::npos);
  EXPECT_NE(runner.find("LoadInductorPgoSymbol(clear_topn_pgo_context_fn, \"ClearTopnPgoContext\")"),
            std::string::npos);
  EXPECT_NE(runner.find("LoadInductorPgoSymbol(get_tiling_data_repr_fn, \"GetTilingDataRepr\")"), std::string::npos);
  EXPECT_NE(runner.find("set_topn_pgo_context_fn(&g_pgo_tensor_args, g_stream"), std::string::npos);
  EXPECT_NE(runner.find("aclrtBinaryLoadFromFile(g_kernel_o_file.c_str()"), std::string::npos);
  EXPECT_NE(runner.find("aclrtBinaryUnLoad"), std::string::npos);
}

void AssertCommonPgoLoaderLifetime(const std::string &source) {
  EXPECT_NE(source.find("RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE"), std::string::npos);
  EXPECT_NE(source.find("std::atomic<uint32_t> active_calls"), std::string::npos);
  EXPECT_NE(source.find("std::atomic<bool> closing"), std::string::npos);
  EXPECT_NE(source.find("class PgoDsoCallGuard"), std::string::npos);
  EXPECT_NE(source.find("closing.store(true"), std::string::npos);
  EXPECT_NE(source.find("dso_cv.wait"), std::string::npos);
  EXPECT_NE(source.find("if (!kPgoDlopenNodelete)"), std::string::npos);
  const auto close_pos = source.find("if (!kPgoDlopenNodelete) { dlclose(handle); }");
  const auto wait_pos = source.find("dso_cv.wait");
  ASSERT_NE(close_pos, std::string::npos);
  ASSERT_NE(wait_pos, std::string::npos);
  EXPECT_LT(wait_pos, close_pos);
  EXPECT_NE(source.find("PgoDsoCallGuard dso_guard;"), std::string::npos);
}

TEST_F(TestCodegenTiling, GenerateForPgoShouldProtectDsoLifetime) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol(64), af::Symbol(128)});
  AssertCommonPgoLoaderLifetime(GenerateForPgo(fused_schedule_result, "/tmp"));
}

namespace {
constexpr char kPgoSearchStubs[] = R"(
#include <algorithm>
#include <cassert>
#include <cfloat>
#include <cstdint>
#include <fstream>
#include <utility>
#include <vector>
#define OP_LOGE(...)
#define OP_LOGW(...)
#define OP_LOGI(...)
#define OP_LOGD(...)

struct AutofuseTilingData {
  uint32_t block_dim;
  uint64_t workspace;
  uint32_t get_block_dim() const { return block_dim; }
  void set_block_dim(uint32_t value) { block_dim = value; }
};
struct AutofuseTilingDataPerf {
  AutofuseTilingData tiling_data;
  double best_perf{DBL_MAX};
};
struct PgoTensorArgs {};
using ProfilingCallback = long (*)(PgoTensorArgs *, void *, uint64_t, AutofuseTilingData *, double *);
using ProfilingBatchCallback = long (*)(PgoTensorArgs *, void *, uint64_t, std::vector<AutofuseTilingDataPerf> *);
struct ResLimit { uint32_t aiv_num{24}; uint64_t ub_size{4096}; };
struct PgoConfig {
  static PgoConfig &Instance() { static PgoConfig config; return config; }
  int pgo_algorithm{0};
  bool need_change_solver_run{false};
  int pgo_threshold_index{0};
  int pgo_threshold_list_size{1};
  ProfilingCallback single_callback{nullptr};
  ProfilingBatchCallback batch_callback{nullptr};
};
ResLimit GetResLimit(const ResLimit *) { return {}; }
bool GetWorkspaceSize(const AutofuseTilingData &tiling, uint64_t &workspace) {
  workspace = tiling.workspace;
  return true;
}
bool CheckedWorkspaceAdd(uint64_t lhs, uint64_t rhs, uint64_t &out) {
  return !__builtin_add_overflow(lhs, rhs, &out);
}
int AutofuseTiling(AutofuseTilingData *, uint64_t *, uint32_t *, uint32_t, uint64_t) { return -1; }
AutofuseTilingDataPerf saved_winner{};
void PgoSaveTilingKey(const AutofuseTilingData &tiling, double perf, std::ofstream &) {
  saved_winner = {tiling, perf};
}
void SavePGOSearchTilingData(char *, std::vector<AutofuseTilingDataPerf> &) {}
std::vector<AutofuseTilingDataPerf> NormalizePgoMeasuredCandidates(std::vector<AutofuseTilingDataPerf> raw) {
  return raw;
}
namespace optiling {
bool IsEqual(double lhs, double rhs) { return lhs == rhs; }
bool PGOSearchTilingKey(std::vector<AutofuseTilingDataPerf> &candidates, AutofuseTilingData &, int32_t,
                       AutofuseTilingData *, PgoTensorArgs *, void *, uint64_t workspace, double &best_perf) {
  assert(workspace == 0);
  best_perf = 3.0;
  candidates = {{{10, 2048}, 3.0}, {{7, 512}, 3.0}};
  return true;
}
bool PGOByCoreNumSearchTilingKey(std::vector<AutofuseTilingDataPerf> &candidates, AutofuseTilingData *, uint32_t) {
  candidates = {{{10, 2048}, DBL_MAX}, {{7, 512}, DBL_MAX}};
  return true;
}
}
)";

constexpr char kPgoSearchChecks[] = R"(
int main() {
  auto &config = PgoConfig::Instance();
  config.batch_callback = +[](PgoTensorArgs *, void *stream, uint64_t workspace,
                              std::vector<AutofuseTilingDataPerf> *profiles) -> long {
    auto &state = *static_cast<std::pair<bool, int> *>(stream);
    ++state.second;
    assert(workspace == 2048);
    if (state.first) {
      profiles->at(0).best_perf = 5.0;
      profiles->at(1).best_perf = 3.0;
    }
    return 0;
  };

  char config_path[] = "/dev/null";
  AutofuseTilingData tiling{24, 0};
  uint64_t workspace = 123;
  uint32_t block_dim = 99;
  assert(PgoTilingSearchPGO(nullptr, config_path, &tiling, &workspace, &block_dim) == 0);
  assert(tiling.get_block_dim() == 7 && block_dim == 7);
  assert(workspace == 512);
  assert(saved_winner.tiling_data.get_block_dim() == 7 && saved_winner.tiling_data.workspace == 512);
  assert(saved_winner.best_perf == 3.0);

  config.pgo_algorithm = 1;
  std::pair<bool, int> state{false, 0};
  config.pgo_threshold_list_size = 0;
  saved_winner = {};
  assert(PgoTilingSearchByCoreNum(nullptr, config_path, &tiling, &workspace, &block_dim,
                                   nullptr, nullptr, &state) == -1);
  assert(state.second == 0 && saved_winner.tiling_data.get_block_dim() == 0);
  config.pgo_threshold_list_size = 1;
  assert(PgoTilingSearchByCoreNum(nullptr, config_path, &tiling, &workspace, &block_dim,
                                   nullptr, nullptr, &state) == -1);
  assert(state.second == 1 && saved_winner.tiling_data.get_block_dim() == 0);

  state.first = true;
  assert(PgoTilingSearchByCoreNum(nullptr, config_path, &tiling, &workspace, &block_dim,
                                   nullptr, nullptr, &state) == 0);
  assert(state.second == 2 && tiling.get_block_dim() == 7 && block_dim == 7);
  assert(workspace == 512);
  assert(saved_winner.tiling_data.get_block_dim() == 7 && saved_winner.tiling_data.workspace == 512);
  assert(saved_winner.best_perf == 3.0);
}
)";
}  // namespace

TEST_F(TestCodegenTiling, PgoSearchPublishesWinnerResourcesOnlyWithValidMeasurement) {
  auto schedule = GenMultiGroupFusedScheduleResult();
  codegen::PgoShapeStringStream shape;
  const auto type = "AutofuseTilingData";
  ASSERT_TRUE(CompileAndRunCode(std::string(kPgoSearchStubs) + GenSavePGOConfigTilingDataFunc() +
                                GenPgoTilingSearchByCoreNum(schedule, shape, type, false, "0") +
                                GenPgoTilingSearchPGO(schedule, shape, type, false, "0") + kPgoSearchChecks));
}

TEST_F(TestCodegenTiling, GenerateForPgoShouldLoadFindBestTilingKeyOnlyWhenSupported) {
  auto supported_result = this->GenBasicFusedScheduleResult({af::Symbol(64), af::Symbol(128)});
  auto unsupported_result = supported_result;
  unsupported_result.node_idx_to_scheduled_results[0][0].enable_group_parallel = true;

  const auto supported_source = GenerateForPgo(supported_result, "/tmp");
  EXPECT_NE(supported_source.find("GetFunc(\"FindBestTilingKey\")"), std::string::npos);
  EXPECT_NE(supported_source.find("find_best_tiling_key_fn(*tiling_data)"), std::string::npos);

  const auto unsupported_source = GenerateForPgo(unsupported_result, "/tmp");
  EXPECT_EQ(unsupported_source.find("GetFunc(\"FindBestTilingKey\")"), std::string::npos);
  EXPECT_EQ(unsupported_source.find("find_best_tiling_key_fn(*tiling_data)"), std::string::npos);
  EXPECT_NE(unsupported_source.find("GetFunc(\"GetTilingKeyCount\")"), std::string::npos);
}

void AssertDlopenRunnerProfiling(const std::string &runner) {
  EXPECT_NE(runner.find("PGOGetProfilingBatch"), std::string::npos);
  EXPECT_EQ(runner.find("mspti.h"), std::string::npos);
  EXPECT_EQ(runner.find("msptiActivity"), std::string::npos);
  EXPECT_EQ(runner.find("msptiSubscriberHandle"), std::string::npos);
  // Timing no longer uses ACL events; the collector owns measurement via
  // profapi/STARS, so no event creation is generated.
  EXPECT_EQ(runner.find("aclrtCreateEvent"), std::string::npos);
  EXPECT_NE(runner.find("AutofusePgoCollectorBeginCandidate"), std::string::npos);
  EXPECT_NE(runner.find("get_tiling_data_repr_fn(tiling_data)"), std::string::npos);
  EXPECT_NE(runner.find("AutofusePgoCollectorFinalizeBatch"), std::string::npos);
  EXPECT_NE(runner.find("AutofusePgoCollectorGetCandidateDurationNs"), std::string::npos);
  EXPECT_EQ(runner.find("AutofusePgoCollectorGetDurationNs"), std::string::npos);
  EXPECT_EQ(runner.find("aclrtRecordEvent"), std::string::npos);
  EXPECT_EQ(runner.find("aclrtEventGetTimestamp"), std::string::npos);
  EXPECT_NE(runner.find("aclrtSynchronizeStream"), std::string::npos);
  EXPECT_NE(runner.find("kPgoMeasureLoop = 20U"), std::string::npos);
  const auto retry_definition = runner.find("kPgoRetryCount = 5");
  const auto retry_loop = runner.find("for (int i = 0; i < kPgoRetryCount; i++)");
  ASSERT_NE(retry_definition, std::string::npos);
  ASSERT_NE(retry_loop, std::string::npos);
  EXPECT_LT(retry_definition, retry_loop);
  EXPECT_NE(runner.find("kPgoBatchGroupSize = 1000U"), std::string::npos);
  EXPECT_NE(runner.find("DestroyAclPgoEvents"), std::string::npos);
  EXPECT_NE(runner.find("AutofusePgoCollectorRecordLaunch"), std::string::npos);
  EXPECT_NE(runner.find("AutofusePgoCollectorFinalizeBatch"), std::string::npos);
  EXPECT_NE(runner.find("AutofusePgoCollectorGetCandidateDurationNs"), std::string::npos);
  EXPECT_NE(runner.find("kPgoProfileUnsupported = -13"), std::string::npos);
  const auto unsupported_warning = runner.find("PGO profiling unsupported on this device; fallback to non-PGO path");
  const auto unsupported_branch = runner.find("if (init_status == kPgoProfileUnsupported)");
  ASSERT_NE(unsupported_warning, std::string::npos);
  ASSERT_NE(unsupported_branch, std::string::npos);
  EXPECT_LT(unsupported_branch, unsupported_warning);
  EXPECT_NE(runner.find("result = kPgoProfileUnsupported;"), std::string::npos);
  EXPECT_NE(runner.find("DLOGE(\"InitAclPgoEvents failed, status: %d\", status)"), std::string::npos);
  EXPECT_NE(runner.find("DLOGE(\"PgoBeginCandidate failed, status: %d\", begin_status)"), std::string::npos);
  EXPECT_NE(runner.find("DLOGE(\"AutofusePgoCollectorRecordLaunch failed, status: %d\", record_status)"),
            std::string::npos);
  EXPECT_NE(runner.find("DLOGE(\"WrapperOnlyLaunch failed, ERROR: %d\", launch_status)"), std::string::npos);
  EXPECT_NE(runner.find("DLOGE(\"AutofusePgoCollectorEnd failed, status: %d\", end_status)"), std::string::npos);
  EXPECT_NE(runner.find("DLOGE(\"AutofusePgoCollectorFinalizeBatch failed, status: %d\", finalize_status)"),
            std::string::npos);
  EXPECT_EQ(runner.find("AutofusePgoCollectorGetDurationNs"), std::string::npos);
  const auto batch_loop = runner.find("while (it != profiles->end())");
  const auto batch_init = runner.find("auto init_status = InitAclPgoEvents();");
  const auto batch_process = runner.find("result = ProfilingBatchProcess(workspace_size, it, end_it);");
  const auto batch_finalize = runner.find("AutofusePgoCollectorFinalizeBatch(g_pgo_collector)");
  ASSERT_NE(batch_loop, std::string::npos);
  ASSERT_NE(batch_init, std::string::npos);
  ASSERT_NE(batch_process, std::string::npos);
  ASSERT_NE(batch_finalize, std::string::npos);
  EXPECT_LT(batch_loop, batch_init);
  EXPECT_LT(batch_init, batch_process);
  // GenPgoBatchProcess (which contains the first FinalizeBatch call) is emitted
  // before GenPgoGetProfilingBatch, so finalize text precedes the batch loop.
  EXPECT_GT(batch_process, batch_finalize);
  EXPECT_EQ(runner.find("aclrtEventElapsedTime"), std::string::npos);
  EXPECT_EQ(runner.find("kPgoMinMeasureRepeats"), std::string::npos);
  EXPECT_NE(runner.find("for (uint64_t launch_count = 0U; launch_count < kPgoMeasureLoop; ++launch_count)"),
            std::string::npos);
  EXPECT_EQ(runner.find("static_cast<double>(launch_count)"), std::string::npos);
}

void AssertDlopenRunnerProtocol(const std::string &runner) {
  EXPECT_NE(runner.find("AUTOFUSE_PGO_TOPN_V2"), std::string::npos);
  EXPECT_NE(runner.find("constexpr size_t kPgoTopnMagicSize = 20U"), std::string::npos);
  EXPECT_NE(runner.find("constexpr uint32_t kPgoTopnProtocolVersion = 2U"), std::string::npos);
  EXPECT_NE(runner.find("sizeof(AutofuseTilingData)"), std::string::npos);
  EXPECT_NE(runner.find("std::is_trivially_copyable<AutofuseTilingData>::value"), std::string::npos);
  EXPECT_NE(runner.find("uint64_t workspace, int64_t block_dim"), std::string::npos);
  EXPECT_NE(runner.find("workspace > static_cast<uint64_t>(INT64_MAX)"), std::string::npos);
  EXPECT_NE(runner.find("WritePgoValue(out, workspace)"), std::string::npos);
  EXPECT_NE(runner.find("WritePgoValue(out, tiling_hash)"), std::string::npos);
  EXPECT_NE(runner.find("void PgoSaveTilingKey(const AutofuseTilingData &tiling_data, double best_perf"),
            std::string::npos);
  EXPECT_NE(runner.find("int WritePgoSearchResult(const InductorPgoRunnerArgs &args"), std::string::npos);
  EXPECT_NE(runner.find("std::string(PGO_GRAPH_NAME) + \"_search.txt\""), std::string::npos);
  EXPECT_NE(runner.find("std::vector<AutofuseTilingDataPerf> measured_candidates"), std::string::npos);
  EXPECT_NE(runner.find("measured_candidates) == 0"), std::string::npos);
  EXPECT_EQ(runner.find("GetWorkspaceSize(candidate.tiling_data)"), std::string::npos);
  EXPECT_NE(runner.find("using InductorPgoProfilingCallback = long int (*)("), std::string::npos);
  EXPECT_NE(runner.find("using InductorPgoProfilingBatchCallback = long int (*)("), std::string::npos);
  const auto write_topn_pos = runner.find("WritePgoTopnResult(args.result_file");
  const auto write_search_pos = runner.find("WritePgoSearchResult(args, measured_candidates)");
  ASSERT_NE(write_topn_pos, std::string::npos);
  ASSERT_NE(write_search_pos, std::string::npos);
  EXPECT_LT(write_topn_pos, write_search_pos);
  const auto run_end_pos = runner.find("\n}\n\nint main", write_search_pos);
  ASSERT_NE(run_end_pos, std::string::npos);
  const auto write_search_body = runner.substr(write_search_pos, run_end_pos - write_search_pos);
  EXPECT_NE(write_search_body.find("DLOGW(\"Write PGO search result failed\")"), std::string::npos);
  EXPECT_EQ(write_search_body.find("return FAILED"), std::string::npos);
}

void AssertDlopenRunnerLaunch(const std::string &runner, const std::string &kernel_name) {
  EXPECT_NE(runner.find("struct ResLimit {"), std::string::npos);
  EXPECT_NE(runner.find("constexpr char kInductorPgoKernelName[] = \"" + kernel_name + "\";"), std::string::npos);
  EXPECT_NE(runner.find("aclrtBinaryGetFunction(g_pgo_bin_handle, kInductorPgoKernelName"), std::string::npos);
  EXPECT_NE(runner.find("AutofuseTilingData tiling_data;"), std::string::npos);
  EXPECT_NE(runner.find("g_launch_params.aiv_args.tiling_data = tiling_data;"), std::string::npos);
  EXPECT_NE(runner.find("const auto update_status = UpdateLaunchParam(it->tiling_data);"), std::string::npos);
  EXPECT_NE(runner.find("const auto update_status = UpdateLaunchParam(*tiling_data);"), std::string::npos);
  EXPECT_NE(runner.find("WrapperOnlyLaunch(uint64_t workspace_size, AutofuseTilingData *tiling_data) {\n"
                        "  (void)workspace_size;"),
            std::string::npos);
  EXPECT_NE(runner.find("PGOGetProfilingBatch(PgoTensorArgs *tensor_args, void* stream, uint64_t workspace_size, "
                        "std::vector<AutofuseTilingDataPerf> *profiles) {\n"
                        "  (void)tensor_args;\n  (void)stream;"),
            std::string::npos);
  EXPECT_NE(runner.find("PGOGetProfiling(PgoTensorArgs *tensor_args, void *stream, uint64_t workspace_size, "
                        "AutofuseTilingData *tiling_data, double *outCostTime) {\n"
                        "  (void)tensor_args;\n  (void)stream;"),
            std::string::npos);
  EXPECT_NE(runner.find("tiling_key < 0 || static_cast<uint64_t>(tiling_key) >= tiling_key_count"), std::string::npos);
  EXPECT_NE(runner.find("clear_topn_pgo_context_fn()"), std::string::npos);
  EXPECT_NE(runner.find("g_workspace = nullptr"), std::string::npos);
  EXPECT_EQ(runner.find("g_kernel_name + \"_\""), std::string::npos);
  EXPECT_EQ(runner.find("g_launch_params.aiv_args.tiling_addr"), std::string::npos);
  EXPECT_EQ(runner.find("g_tiling_device_addr"), std::string::npos);
  EXPECT_NE(runner.find("args.tiling_file = argv[5]"), std::string::npos);
  EXPECT_NE(runner.find("args.kernel_file = argv[6]"), std::string::npos);
  EXPECT_NE(runner.find("args.result_file = argv[7]"), std::string::npos);
  EXPECT_EQ(runner.find("static_pgo("), std::string::npos);
}

TEST_F(TestCodegenTiling, GenerateForInductorPgoTrueShouldGenerateDlopenRunner) {
  ScopedAutofusePgoFlag pgo_flag(true);
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol(64), af::Symbol(128)});
  fused_schedule_result.node_idx_to_scheduled_results[0].resize(1);
  codegen::Codegen codegen(codegen::CodegenOptions{});
  codegen::CodegenResult result;

  ASSERT_EQ(codegen.GenerateForInductor(fused_schedule_result, result), af::SUCCESS);
  const std::string runner = GetSplitContent(result.tiling, "PgoRunner");
  const std::string kernel_name =
      ascgen_utils::CamelToLowerSneak(ascgen_utils::GenValidName(fused_schedule_result.fused_graph_name.GetString()));

  ASSERT_FALSE(runner.empty());
  AssertDlopenRunnerLoading(runner);
  AssertDlopenRunnerProfiling(runner);
  AssertDlopenRunnerProtocol(runner);
  AssertDlopenRunnerLaunch(runner, kernel_name);
  EXPECT_NE(result.tiling.find("extern \"C\" int64_t FindBestTilingKey"), std::string::npos);
}

TEST_F(TestCodegenTiling, GenerateForInductorPgoTopnShouldGuardUint64WorkspaceExport) {
  ScopedAutofusePgoFlag pgo_flag(true);
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol(64), af::Symbol(128)});
  fused_schedule_result.node_idx_to_scheduled_results[0].resize(1);
  codegen::Codegen codegen(codegen::CodegenOptions{});
  codegen::CodegenResult result;

  ASSERT_EQ(codegen.GenerateForInductor(fused_schedule_result, result), af::SUCCESS);

  EXPECT_NE(result.tiling.find("uint64_t workspace_size = 0U;"), std::string::npos);
  EXPECT_NE(result.tiling.find("if (!GetWorkspaceSize(candidate.tiling_data, candidate_workspace_size))"),
            std::string::npos);
  EXPECT_NE(result.tiling.find("uint64_t default_workspace = 0U;"), std::string::npos);
  EXPECT_NE(result.tiling.find("if (!GetWorkspaceSize(default_tiling, default_workspace))"), std::string::npos);
  EXPECT_NE(result.tiling.find("std::vector<int64_t> export_workspaces;"), std::string::npos);
  EXPECT_NE(result.tiling.find("workspace_size > static_cast<uint64_t>(INT64_MAX)"), std::string::npos);
  EXPECT_NE(result.tiling.find("workspaces.swap(export_workspaces);"), std::string::npos);
  EXPECT_EQ(result.tiling.find("    workspaces.push_back("), std::string::npos);
  EXPECT_EQ(result.tiling.find("static_cast<int64_t>(GetWorkspaceSize(sol.tiling_data))"), std::string::npos);
}

TEST_F(TestCodegenTiling, GenerateForInductorPgoTrueShouldGenerateValidatedSpawnProxy) {
  ScopedAutofusePgoFlag pgo_flag(true);
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol(64), af::Symbol(128)});
  fused_schedule_result.node_idx_to_scheduled_results[0].resize(1);
  codegen::Codegen codegen(codegen::CodegenOptions{});
  codegen::CodegenResult result;

  ASSERT_EQ(codegen.GenerateForInductor(fused_schedule_result, result), af::SUCCESS);

  EXPECT_NE(result.tiling.find("AUTOFUSE_PGO_GENERATION"), std::string::npos);
  EXPECT_NE(result.tiling.find("bundle_schema_version"), std::string::npos);
  EXPECT_NE(result.tiling.find("result_protocol_version"), std::string::npos);
  EXPECT_NE(result.tiling.find("profiling_backend"), std::string::npos);
  EXPECT_NE(result.tiling.find("requires_mspti"), std::string::npos);
  EXPECT_NE(result.tiling.find("profiling_backend == \"mspti_equivalent\""), std::string::npos);
  EXPECT_NE(result.tiling.find("kPgoCacheRootName"), std::string::npos);
  EXPECT_EQ(result.tiling.find("runner_abi"), std::string::npos);
  EXPECT_EQ(result.tiling.find("proxy_abi"), std::string::npos);
  EXPECT_EQ(result.tiling.find("device_source_abi"), std::string::npos);
  EXPECT_NE(result.tiling.find("aicore_binary_elf_v1"), std::string::npos);
  EXPECT_NE(result.tiling.find("ValidateInductorPgoManifest"), std::string::npos);
  EXPECT_NE(result.tiling.find("ComputeFileSha256"), std::string::npos);
  EXPECT_EQ(result.tiling.find("libcrypto.so"), std::string::npos);
  EXPECT_NE(result.tiling.find("dladdr(reinterpret_cast<const void *>(&ResolveInductorPgoArtifactsUncached)"),
            std::string::npos);
  EXPECT_NE(result.tiling.find("artifacts.tiling_so = artifacts.generation_dir + \"/\" + base"), std::string::npos);
  EXPECT_EQ(result.tiling.find("artifacts.tiling_so = real_path"), std::string::npos);
  EXPECT_NE(result.tiling.find("aclrtGetDevice(&device_id)"), std::string::npos);
  EXPECT_NE(result.tiling.find("posix_spawn(&pid"), std::string::npos);
  EXPECT_NE(result.tiling.find("waitpid(pid, &status, WNOHANG)"), std::string::npos);
  EXPECT_NE(result.tiling.find("kill(pid, SIGKILL)"), std::string::npos);
  EXPECT_NE(result.tiling.find("artifacts.ld_preload"), std::string::npos);
  EXPECT_NE(result.tiling.find("BuildInductorPgoRunnerEnv"), std::string::npos);
  EXPECT_NE(result.tiling.find("\"LD_PRELOAD=\" + ld_preload"), std::string::npos);
  EXPECT_NE(result.tiling.find("envp.data()"), std::string::npos);
  EXPECT_NE(result.tiling.find("AUTOFUSE_PGO_RUNNER_TIMEOUT_SECONDS"), std::string::npos);
  EXPECT_NE(result.tiling.find("constexpr int64_t kMaxPgoTopn = 1024"), std::string::npos);
  EXPECT_NE(result.tiling.find("ParseInductorPgoResult"), std::string::npos);
  EXPECT_NE(result.tiling.find("GetTilingDataRepr(&tiling_data) != repr"), std::string::npos);
  EXPECT_EQ(result.tiling.find("AUTOFUSE_PGO_TOPN_V1"), std::string::npos);
  EXPECT_NE(result.tiling.find("AUTOFUSE_PGO_TOPN_V2"), std::string::npos);
  EXPECT_NE(result.tiling.find("uint64_t workspace = 0;"), std::string::npos);
  EXPECT_NE(result.tiling.find("workspace > static_cast<uint64_t>(INT64_MAX)"), std::string::npos);
  EXPECT_NE(result.tiling.find("std::vector<uint64_t> parsed_workspaces;"), std::string::npos);
  const auto version_check_pos = result.tiling.find("version != kPgoTopnProtocolVersion");
  const auto record_loop_pos = result.tiling.find("for (uint32_t i = 0; i < count; ++i)");
  ASSERT_NE(version_check_pos, std::string::npos);
  ASSERT_NE(record_loop_pos, std::string::npos);
  EXPECT_LT(version_check_pos, record_loop_pos);
  const size_t measured_search = result.tiling.find("static int64_t GetTopnCandidateSolutions");
  const size_t proxy_start = result.tiling.find("#include <spawn.h>", measured_search);
  ASSERT_NE(measured_search, std::string::npos);
  ASSERT_NE(proxy_start, std::string::npos);
  EXPECT_EQ(result.tiling.substr(measured_search, proxy_start - measured_search)
                .find("EvaluateModeledPerf(raw_candidate.tiling_data)"),
            std::string::npos);
}

TEST_F(TestCodegenTiling, GeneratedInductorPgoFileSha256MatchesKnownDigests) {
  std::stringstream helpers;
  this->GenInductorPgoProxyFileHelpers(helpers);
  this->GenInductorPgoProxySha256(helpers);
  const std::string source = R"(
#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
constexpr size_t kMaxPgoArtifactSize = 1024U * 1024U;
)" + helpers.str() + R"(
int main(int, char **argv) {
  const std::string path = std::string(argv[0]) + ".input";
  std::vector<uint8_t> input(kMaxPgoArtifactSize);
  for (size_t i = 0; i < input.size(); ++i) {
    input[i] = static_cast<uint8_t>(i);
  }
  // Expected values from hashlib.sha256(bytes(i % 256 for i in range(size))).hexdigest().
  const struct {
    size_t size;
    const char *digest;
  } cases[] = {
      {0, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"},
      {55, "463eb28e72f82e0a96c0a4cc53690c571281131f672aa229e0d45ae59b598b59"},
      {56, "da2ae4d6b36748f2a318f23e7ab1dfdf45acdc9d049bd80e59de82a60895f562"},
      {63, "29af2686fd53374a36b0846694cc342177e428d1647515f078784d69cdb9e488"},
      {64, "fdeab9acf3710362bd2658cdc9a29e8f9c757fcf9811603a8c447cd1d9151108"},
      {65, "4bfd2c8b6f1eec7a2afeb48b934ee4b2694182027e6d0fc075074f2fabb31781"},
      {1024U * 1024U, "fbbab289f7f94b25736c58be46a994c441fd02552cc6022352e3d86d2fab7c83"},
  };
  for (const auto &test_case : cases) {
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char *>(input.data()), test_case.size);
    file.close();
    if (!file) {
      std::cerr << "Failed to write SHA-256 input of size " << test_case.size << '\n';
      return 1;
    }
    std::string actual;
    if (!ComputeFileSha256(path, actual) || actual != test_case.digest) {
      std::cerr << "SHA-256 mismatch for " << test_case.size << " bytes: expected " << test_case.digest
                << ", got " << actual << '\n';
      return 1;
    }
  }
  return 0;
}
)";
  ASSERT_TRUE(CompileAndRunCode(source));
}

TEST_F(TestCodegenTiling, GenerateForInductorPgoTrueShouldExportPrivateContextAbi) {
  ScopedAutofusePgoFlag pgo_flag(true);
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol(64), af::Symbol(128)});
  fused_schedule_result.node_idx_to_scheduled_results[0].resize(1);
  codegen::Codegen codegen(codegen::CodegenOptions{});
  codegen::CodegenResult result;

  ASSERT_EQ(codegen.GenerateForInductor(fused_schedule_result, result), af::SUCCESS);

  EXPECT_NE(result.tiling.find("extern \"C\" int64_t SetTopnPgoContext("), std::string::npos);
  EXPECT_NE(result.tiling.find("extern \"C\" void ClearTopnPgoContext()"), std::string::npos);
  EXPECT_NE(result.tiling.find("PgoConfig::Instance().single_callback = single_callback"), std::string::npos);
  EXPECT_NE(result.tiling.find("PgoConfig::Instance().batch_callback = batch_callback"), std::string::npos);
}

TEST_F(TestCodegenTiling, GenerateForInductorPgoTrueShouldKeepDynamicShapeWithoutPgo) {
  ScopedAutofusePgoFlag pgo_flag(true);
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol("s0")}, af::Symbol("s0"));
  ASSERT_FALSE(ascgen_utils::IsStaticSchedResult(fused_schedule_result));
  codegen::Codegen codegen(codegen::CodegenOptions{});
  codegen::Codegen non_pgo_codegen(codegen);
  non_pgo_codegen.tiling_lib_.DisableInductorPgo();

  for (const bool launch_decouple : {false, true}) {
    SCOPED_TRACE(launch_decouple);
    codegen::CodegenResult result;
    ASSERT_EQ(codegen.GenerateForInductor(fused_schedule_result, result, launch_decouple), af::SUCCESS);
    EXPECT_TRUE(GetSplitContent(result.tiling, "PgoRunner").empty());
    EXPECT_TRUE(GetSplitContent(result.tiling, "PgoDeviceSource").empty());
    EXPECT_NE(result.tiling.find("GenerateTopnSolutions"), std::string::npos);
    EXPECT_EQ(result.tiling.find("SetTopnPgoContext"), std::string::npos);
    codegen::CodegenResult non_pgo_result;
    ASSERT_EQ(non_pgo_codegen.GenerateForInductor(fused_schedule_result, non_pgo_result, launch_decouple), af::SUCCESS);
    EXPECT_EQ(result.tiling_data, non_pgo_result.tiling_data);
    EXPECT_EQ(result.tiling, non_pgo_result.tiling);
    EXPECT_EQ(result.kernel, non_pgo_result.kernel);
    EXPECT_TRUE(codegen.tiling_lib_.IsInductorPgoEnabled());
  }
}

TEST_F(TestCodegenTiling, GenerateTilingForInductorDynamicShouldPreservePgoForFollowingStaticOnSameObject) {
  ScopedAutofusePgoFlag pgo_flag(true);
  auto dynamic_result = this->GenBasicFusedScheduleResult({af::Symbol("s0")}, af::Symbol("s0"));
  auto static_result = this->GenBasicFusedScheduleResult({af::Symbol(64), af::Symbol(128)});
  static_result.node_idx_to_scheduled_results[0].resize(1);
  codegen::Codegen codegen(codegen::CodegenOptions{});
  const auto original_codegen_func = codegen.tiling_lib_.codegen_func_;

  for (size_t iteration = 0U; iteration < 2U; ++iteration) {
    SCOPED_TRACE(iteration);
    codegen.tiling_lib_.codegen_func_ = [](const std::string &op_name,
                                           const ascir::FusedScheduledResult &scheduled_result,
                                           std::map<std::string, std::string> &options,
                                           std::map<std::string, std::string> &files, bool is_inductor_scene) {
      EXPECT_TRUE(is_inductor_scene);
      EXPECT_EQ(options[att::kInternalEnableAutofusePgo], "false");
      return att::GenTilingImplAutoFuseV3(op_name, scheduled_result, options, files, is_inductor_scene);
    };
    std::map<std::string, std::string> files;
    ASSERT_EQ(codegen.GenerateTilingForInductor(dynamic_result, files), af::SUCCESS);
    EXPECT_EQ(files.count(codegen::kPgoRunnerIdentify), 0U);
    EXPECT_TRUE(codegen.tiling_lib_.IsInductorPgoEnabled());

    codegen.tiling_lib_.codegen_func_ = original_codegen_func;
    codegen::CodegenResult static_code;
    ASSERT_EQ(codegen.GenerateForInductor(static_result, static_code), af::SUCCESS);
    AssertSchemeAContract(static_code);
    EXPECT_TRUE(codegen.tiling_lib_.IsInductorPgoEnabled());
    EXPECT_STREQ(std::getenv("AUTOFUSE_FLAGS"), "--autofuse_enable_pgo=true");
  }
}

TEST_F(TestCodegenTiling, GenerateForInductorPgoTrueShouldAcceptStaticMultiGroup) {
  ScopedAutofusePgoFlag pgo_flag(true);
  auto graph = ascir::ShareGraph::TailBrcTailReduceFusedGraph(3);
  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  ascir::FusedScheduledResult fused_schedule_result;
  ASSERT_EQ(optimizer.Optimize(graph, fused_schedule_result), af::SUCCESS);
  codegen::Codegen codegen(codegen::CodegenOptions{});
  codegen::CodegenResult result;

  ASSERT_FALSE(ascgen_utils::IsSingleGroup(fused_schedule_result));
  ASSERT_TRUE(ascgen_utils::IsStaticSchedResult(fused_schedule_result));
  ASSERT_TRUE(ascgen_utils::CanUseTilingKey(fused_schedule_result));
  ASSERT_EQ(codegen.GenerateForInductor(fused_schedule_result, result), af::SUCCESS);
  EXPECT_FALSE(GetSplitContent(result.tiling, "PgoRunner").empty());
  EXPECT_FALSE(GetSplitContent(result.tiling, "PgoDeviceSource").empty());
  EXPECT_NE(result.tiling.find("graph0_tiling_key"), std::string::npos);
}

TEST_F(TestCodegenTiling, GenerateForInductorPgoTrueShouldAcceptReduceRCore) {
  ScopedAutofusePgoFlag pgo_flag(true);
  auto graph = ascir::ShareGraph::TailBrcTailReduceFusedGraph(3);
  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  ascir::FusedScheduledResult fused_schedule_result;
  ASSERT_EQ(optimizer.Optimize(graph, fused_schedule_result), af::SUCCESS);
  ASSERT_TRUE(ascgen_utils::IsStaticSchedResult(fused_schedule_result));
  ASSERT_FALSE(fused_schedule_result.workspace_nodes.empty());
  ASSERT_TRUE(ascgen_utils::CanUseTilingKey(fused_schedule_result));

  codegen::Codegen codegen(codegen::CodegenOptions{});
  codegen::CodegenResult result;
  ASSERT_EQ(codegen.GenerateForInductor(fused_schedule_result, result), af::SUCCESS);
  EXPECT_FALSE(GetSplitContent(result.tiling, "PgoRunner").empty());
  EXPECT_FALSE(GetSplitContent(result.tiling, "PgoDeviceSource").empty());
  EXPECT_NE(result.kernel.find("SyncAll();"), std::string::npos);
}

TEST_F(TestCodegenTiling, GenerateForInductorPgoTrueShouldAcceptGroupParallelWithoutTilingKeyMapping) {
  ScopedAutofusePgoFlag pgo_flag(true);
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol(64), af::Symbol(128)});
  fused_schedule_result.node_idx_to_scheduled_results[0].resize(1);
  fused_schedule_result.node_idx_to_scheduled_results[0][0].enable_group_parallel = true;
  codegen::Codegen codegen(codegen::CodegenOptions{});
  codegen::CodegenResult result;

  ASSERT_FALSE(ascgen_utils::CanUseTilingKey(fused_schedule_result));
  ASSERT_EQ(codegen.GenerateForInductor(fused_schedule_result, result), af::SUCCESS);
  EXPECT_NE(result.tiling.find("AUTOFUSE_SPLIT_FILE_BEGIN: PgoRunner"), std::string::npos);
  EXPECT_NE(result.tiling.find("AUTOFUSE_SPLIT_FILE_BEGIN: PgoDeviceSource"), std::string::npos);
  EXPECT_NE(result.tiling.find("typedef int64_t (*FindBestTilingKeyType)"), std::string::npos);
  EXPECT_NE(result.tiling.find("std::fill(func_handles.begin(), func_handles.end(), func_handle)"), std::string::npos);
}

TEST_F(TestCodegenTiling, GenerateForInductorPgoTrueShouldKeepCvFusionWithoutPgo) {
  ScopedAutofusePgoFlag pgo_flag(true);
  auto graph = ascir::ShareGraph::LoadMatmulElewiseBrcFusedGraph();
  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  ascir::FusedScheduledResult fused_schedule_result;
  ASSERT_EQ(optimizer.Optimize(graph, fused_schedule_result), af::SUCCESS);
  ASSERT_TRUE(ascgen_utils::IsCubeFusedScheduled(fused_schedule_result));
  codegen::Codegen codegen(codegen::CodegenOptions{});
  codegen::CodegenResult result;

  ASSERT_EQ(codegen.GenerateForInductor(fused_schedule_result, result), af::SUCCESS);
  EXPECT_NE(result.tiling_data.find("CVAutofuseTilingData"), std::string::npos);
  EXPECT_NE(result.tiling.find("CallCubeTiling"), std::string::npos);
  EXPECT_NE(result.kernel.find("AutofuseLaunch"), std::string::npos);
  EXPECT_EQ(result.tiling.find("AUTOFUSE_SPLIT_FILE_BEGIN: PgoRunner"), std::string::npos);
  EXPECT_EQ(result.tiling.find("AUTOFUSE_SPLIT_FILE_BEGIN: PgoDeviceSource"), std::string::npos);
  EXPECT_EQ(result.tiling.find("GenerateTopnSolutions"), std::string::npos);

  codegen::Codegen non_pgo_codegen(codegen);
  non_pgo_codegen.tiling_lib_.DisableInductorPgo();
  codegen::CodegenResult non_pgo_result;
  ASSERT_EQ(non_pgo_codegen.GenerateForInductor(fused_schedule_result, non_pgo_result), af::SUCCESS);
  EXPECT_EQ(result.tiling_data, non_pgo_result.tiling_data);
  EXPECT_EQ(result.tiling, non_pgo_result.tiling);
  EXPECT_EQ(result.kernel, non_pgo_result.kernel);
}

TEST_F(TestCodegenTiling, GenerateForInductorCvShouldPreservePgoForFollowingVvOnSameObject) {
  ScopedAutofusePgoFlag pgo_flag(true);
  auto graph = ascir::ShareGraph::LoadMatmulElewiseBrcFusedGraph();
  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  ascir::FusedScheduledResult cv_result;
  ASSERT_EQ(optimizer.Optimize(graph, cv_result), af::SUCCESS);
  ASSERT_TRUE(ascgen_utils::IsCubeFusedScheduled(cv_result));
  auto vv_result = this->GenBasicFusedScheduleResult({af::Symbol(64), af::Symbol(128)});
  vv_result.node_idx_to_scheduled_results[0].resize(1);
  codegen::Codegen codegen(codegen::CodegenOptions{});

  for (size_t iteration = 0U; iteration < 2U; ++iteration) {
    SCOPED_TRACE(iteration);
    codegen::CodegenResult cv_code;
    ASSERT_EQ(codegen.GenerateForInductor(cv_result, cv_code), af::SUCCESS);
    EXPECT_NE(cv_code.tiling.find("CallCubeTiling"), std::string::npos);
    EXPECT_TRUE(GetSplitContent(cv_code.tiling, "PgoRunner").empty());
    EXPECT_TRUE(codegen.tiling_lib_.IsInductorPgoEnabled());

    codegen::CodegenResult vv_code;
    ASSERT_EQ(codegen.GenerateForInductor(vv_result, vv_code), af::SUCCESS);
    AssertSchemeAContract(vv_code);
    EXPECT_TRUE(codegen.tiling_lib_.IsInductorPgoEnabled());
    EXPECT_STREQ(std::getenv("AUTOFUSE_FLAGS"), "--autofuse_enable_pgo=true");
  }
}

TEST_F(TestCodegenTiling, GenerateTilingForInductorCvShouldOverrideAttPgoWithoutChangingOriginalObject) {
  ScopedAutofusePgoFlag pgo_flag(true);
  auto graph = ascir::ShareGraph::LoadMatmulElewiseBrcFusedGraph();
  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  ascir::FusedScheduledResult fused_schedule_result;
  ASSERT_EQ(optimizer.Optimize(graph, fused_schedule_result), af::SUCCESS);
  ASSERT_TRUE(ascgen_utils::IsCubeFusedScheduled(fused_schedule_result));
  codegen::Codegen codegen(codegen::CodegenOptions{});
  const auto original_codegen_func = codegen.tiling_lib_.codegen_func_;
  codegen.tiling_lib_.codegen_func_ = [](const std::string &op_name,
                                         const ascir::FusedScheduledResult &scheduled_result,
                                         std::map<std::string, std::string> &options,
                                         std::map<std::string, std::string> &files, bool is_inductor_scene) {
    EXPECT_TRUE(is_inductor_scene);
    EXPECT_EQ(options[att::kInternalEnableAutofusePgo], "false");
    return att::GenTilingImplAutoFuseV3(op_name, scheduled_result, options, files, is_inductor_scene);
  };
  std::map<std::string, std::string> files;
  ASSERT_EQ(codegen.GenerateTilingForInductor(fused_schedule_result, files), af::SUCCESS);
  EXPECT_NE(files.at(codegen::kTilingDefAndConstIdentify).find("CallCubeTiling"), std::string::npos);
  EXPECT_EQ(files.count(codegen::kPgoRunnerIdentify), 0U);
  EXPECT_TRUE(codegen.tiling_lib_.IsInductorPgoEnabled());

  codegen.tiling_lib_.codegen_func_ = original_codegen_func;
  auto vv_result = this->GenBasicFusedScheduleResult({af::Symbol(64), af::Symbol(128)});
  vv_result.node_idx_to_scheduled_results[0].resize(1);
  ASSERT_EQ(codegen.GenerateTilingForInductor(vv_result, files), af::SUCCESS);
  EXPECT_EQ(files.count(codegen::kPgoRunnerIdentify), 1U);
  EXPECT_FALSE(files.at(codegen::kPgoRunnerIdentify).empty());
}

TEST_F(TestCodegenTiling, IsTilingKeyCountWithinLimitShouldAcceptCountWithinLimit) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult();
  fused_schedule_result.node_idx_to_scheduled_results[0].resize(1);
  const auto impl_graph = fused_schedule_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[0];
  auto &schedule_groups = fused_schedule_result.node_idx_to_scheduled_results[0][0].schedule_groups;
  schedule_groups.resize(2);
  for (auto &schedule_group : schedule_groups) {
    schedule_group.impl_graphs.assign(10U, impl_graph);
  }

  uint64_t tiling_key_count = 0U;
  EXPECT_TRUE(ascgen_utils::TryCalcTilingKeyCount(fused_schedule_result, 1000U, tiling_key_count));
  EXPECT_EQ(tiling_key_count, 100U);
  EXPECT_TRUE(ascgen_utils::IsTilingKeyCountWithinLimit(fused_schedule_result));
  EXPECT_TRUE(ascgen_utils::CanUseTilingKey(fused_schedule_result));
}

TEST_F(TestCodegenTiling, IsTilingKeyCountWithinLimitShouldRejectCountOverLimit) {
  // 2组x30选择=900个key，超过护栏固定上限512，护栏应触发设备侧回落
  auto fused_schedule_result = this->GenBasicFusedScheduleResult();
  fused_schedule_result.node_idx_to_scheduled_results[0].resize(1);
  const auto impl_graph = fused_schedule_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[0];
  auto &schedule_groups = fused_schedule_result.node_idx_to_scheduled_results[0][0].schedule_groups;
  schedule_groups.resize(2);
  for (auto &schedule_group : schedule_groups) {
    schedule_group.impl_graphs.assign(30U, impl_graph);
  }

  uint64_t tiling_key_count = 99U;
  EXPECT_FALSE(ascgen_utils::TryCalcTilingKeyCount(fused_schedule_result, 512U, tiling_key_count));
  EXPECT_EQ(tiling_key_count, 0U);
  EXPECT_FALSE(ascgen_utils::IsTilingKeyCountWithinLimit(fused_schedule_result));
  // 护栏只作用于设备侧路由, CanUseTilingKey语义不变(host侧计数/PGO路径保持真实值)
  EXPECT_TRUE(ascgen_utils::CanUseTilingKey(fused_schedule_result));
}

TEST_F(TestCodegenTiling, IsTilingKeyCountWithinLimitShouldExemptCubeFusion) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult();
  fused_schedule_result.node_idx_to_scheduled_results[0].resize(1);
  const auto impl_graph = fused_schedule_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[0];
  auto &schedule_groups = fused_schedule_result.node_idx_to_scheduled_results[0][0].schedule_groups;
  schedule_groups.resize(2);
  for (auto &schedule_group : schedule_groups) {
    schedule_group.impl_graphs.assign(30U, impl_graph);
  }
  fused_schedule_result.node_idx_to_scheduled_results[0][0].cube_type = ascir::CubeTemplateType::kFixpip;

  ASSERT_TRUE(ascgen_utils::IsCubeFusedScheduled(fused_schedule_result));
  EXPECT_TRUE(ascgen_utils::IsTilingKeyCountWithinLimit(fused_schedule_result));
}

TEST_F(TestCodegenTiling, TryCalcTilingKeyCountShouldSumPerResultProduct) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult();
  const auto impl_graph = fused_schedule_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[0];
  auto &schedule_results = fused_schedule_result.node_idx_to_scheduled_results[0];
  schedule_results.resize(2);
  auto &plan0_groups = schedule_results[0].schedule_groups;
  plan0_groups.resize(3);
  for (auto &[idx, impl_num] : std::vector<std::pair<size_t, size_t>>{{0U, 2U}, {1U, 3U}, {2U, 4U}}) {
    plan0_groups[idx].impl_graphs.assign(impl_num, impl_graph);
  }
  auto &plan1_groups = schedule_results[1].schedule_groups;
  plan1_groups.resize(1);
  plan1_groups[0].impl_graphs.assign(10U, impl_graph);

  uint64_t tiling_key_count = 0U;
  EXPECT_TRUE(ascgen_utils::TryCalcTilingKeyCount(fused_schedule_result, 34U, tiling_key_count));
  EXPECT_EQ(tiling_key_count, 34U);
  tiling_key_count = 0U;
  EXPECT_FALSE(ascgen_utils::TryCalcTilingKeyCount(fused_schedule_result, 33U, tiling_key_count));
}

TEST_F(TestCodegenTiling, GenTilingKeyKernelTypeStaticShouldRespectCountLimit) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult();
  fused_schedule_result.node_idx_to_scheduled_results[0].resize(1);
  const auto impl_graph = fused_schedule_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[0];
  auto &schedule_groups = fused_schedule_result.node_idx_to_scheduled_results[0][0].schedule_groups;
  schedule_groups.resize(2);
  for (auto &schedule_group : schedule_groups) {
    schedule_group.impl_graphs.assign(10U, impl_graph);
  }

  // 限内(10x10=100)：静态场景仍发射TilingKey静态查询函数，kernel_type_map正常枚举
  const auto within_limit = this->Generate(fused_schedule_result, {}, "", "0");
  const auto &within_limit_source = within_limit.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_NE(within_limit_source.find("GetTilingKeyForStatic"), std::string::npos);
  EXPECT_NE(within_limit_source.find("GetTilingKeyKernelTypeForStatic"), std::string::npos);
  EXPECT_NE(within_limit_source.find("kernel_type_map"), std::string::npos);

  // 超限(30x30=900>512)：∏查表kernel_type_map替换为线性紧凑推导（按组bool数组+OR谓词），
  // 两个静态查询函数仍发射——编译期宿主静态化流程经ctypes取其返回值写op json，
  // 缺失会使GE运行时TilingForOneNode按tilingKey更新mix attr时查表失败
  for (auto &schedule_group : schedule_groups) {
    schedule_group.impl_graphs.assign(30U, impl_graph);
  }
  EXPECT_FALSE(ascgen_utils::IsTilingKeyCountWithinLimit(fused_schedule_result));
  const auto over_limit = this->Generate(fused_schedule_result, {}, "", "0");
  const auto &over_limit_source = over_limit.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_NE(over_limit_source.find("GetTilingKeyForStatic"), std::string::npos);
  EXPECT_NE(over_limit_source.find("GetTilingKeyKernelTypeForStatic"), std::string::npos);
  EXPECT_EQ(over_limit_source.find("kernel_type_map"), std::string::npos);
  EXPECT_NE(over_limit_source.find("has_workspace_node"), std::string::npos);
  EXPECT_NE(over_limit_source.find("ws_graph0_result0_g0"), std::string::npos);
  EXPECT_NE(over_limit_source.find("ws_graph0_result0_g1"), std::string::npos);
}

TEST_F(TestCodegenTiling, SingleGroupEvaluateModeledPerfShouldUsePublicGetPerf) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")}, af::ops::One);
  fused_schedule_result.node_idx_to_scheduled_results[0].resize(1);
  ASSERT_TRUE(ascgen_utils::IsSingleGroup(fused_schedule_result));
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);

  const size_t perf_func_pos = tiling_impl.find("static double EvaluateModeledPerf");
  ASSERT_NE(perf_func_pos, std::string::npos);
  const size_t topn_func_pos = tiling_impl.find("extern \"C\" int64_t GenerateTopnSolutions", perf_func_pos);
  ASSERT_NE(topn_func_pos, std::string::npos);
  const std::string perf_func = tiling_impl.substr(perf_func_pos, topn_func_pos - perf_func_pos);
  EXPECT_NE(perf_func.find("return optiling::GetPerf(tmp);"), std::string::npos);
  EXPECT_EQ(perf_func.find("TilingCaseImplPtr impl = GetTilingImplPtr"), std::string::npos);
  EXPECT_EQ(tiling_impl.find("GetModeledPerfForTesting"), std::string::npos);
}

TEST_F(TestCodegenTiling, CodegenGenerateForInductorCvFusionShouldKeepCubeWrapperHeaderInTilingHead) {
  auto graph = ascir::ShareGraph::LoadMatmulElewiseBrcFusedGraph();
  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  ascir::FusedScheduledResult fused_schedule_result;
  ASSERT_EQ(optimizer.Optimize(graph, fused_schedule_result), 0);
  ASSERT_TRUE(ascgen_utils::IsCubeFusedScheduled(fused_schedule_result));
  codegen::Codegen codegen(codegen::CodegenOptions{});
  codegen::CodegenResult result;

  ASSERT_EQ(codegen.GenerateForInductor(fused_schedule_result, result), af::SUCCESS);

  EXPECT_NE(result.tiling.find("// AUTOFUSE_SPLIT_FILE_BEGIN: ACubeKernelTilingWrapperHpp"), std::string::npos);
  EXPECT_NE(result.tiling.find("class CubeKernelTilingWrapper"), std::string::npos);
  EXPECT_EQ(result.tiling.find("// AUTOFUSE_SPLIT_FILE_BEGIN: TilingDataLog"), std::string::npos);
  EXPECT_NE(result.tiling.find("// AUTOFUSE_SPLIT_FILE_BEGIN: BCubeKernelTilingWrapperCpp"), std::string::npos);
  const size_t wrapper_cpp_pos = result.tiling.find("// AUTOFUSE_SPLIT_FILE_BEGIN: BCubeKernelTilingWrapperCpp");
  ASSERT_NE(wrapper_cpp_pos, std::string::npos);
  const size_t wrapper_cpp_end_pos = result.tiling.find("// AUTOFUSE_SPLIT_FILE_END: BCubeKernelTilingWrapperCpp");
  ASSERT_NE(wrapper_cpp_end_pos, std::string::npos);
  const std::string wrapper_cpp = result.tiling.substr(wrapper_cpp_pos, wrapper_cpp_end_pos - wrapper_cpp_pos);
  EXPECT_NE(wrapper_cpp.find("#include \"cube_kernel_tiling_wrapper.h\""), std::string::npos);
  EXPECT_NE(wrapper_cpp.find("#include \"autofuse_tiling_func_log.h\""), std::string::npos);
}

TEST_F(TestCodegenTiling, CodegenGenerateForInductorBatchMatmulShouldEmitBatchDispatch) {
  af::AscGraph graph("batch_matmul_inductor_fuse");
  CreateBatchMatmulElemwiseFusedGraph(graph);
  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  ascir::FusedScheduledResult fused_schedule_result;
  ASSERT_EQ(optimizer.Optimize(graph, fused_schedule_result), af::SUCCESS);
  ASSERT_TRUE(ascgen_utils::IsCubeFusedScheduled(fused_schedule_result));

  codegen::Codegen codegen(codegen::CodegenOptions{});
  codegen::CodegenResult result;
  ASSERT_EQ(codegen.GenerateForInductor(fused_schedule_result, result), af::SUCCESS);

  EXPECT_NE(result.kernel.find("int8_t BATCH_API_LEVEL = (tiling_key >> 0) & 0xF;"), std::string::npos);
  EXPECT_NE(result.kernel.find("int8_t BATCH_ITER_MODEL = (tiling_key >> 8) & 0xF;"), std::string::npos);
  EXPECT_NE(result.kernel.find("int8_t BMODEL = (tiling_key >> 12) & 0xF;"), std::string::npos);
  EXPECT_NE(result.kernel.find("int8_t BATCH_FULL_LOAD = (tiling_key >> 16) & 0xF;"), std::string::npos);
  EXPECT_NE(result.kernel.find("int8_t BATCH_L0C2OUT_MODEL = (tiling_key >> 20) & 0xF;"), std::string::npos);
  EXPECT_NE(result.kernel.find("_DISPATCH_BATCH_MATMUL"), std::string::npos);
  EXPECT_NE(result.kernel.find("BatchMatMulV3TilingData"), std::string::npos);
  EXPECT_EQ(result.kernel.find("int8_t API_LEVEL = (tiling_key >> 0) & 0xF;"), std::string::npos);
}

namespace {
void SetScheduledMatmulOffset(ascir::FusedScheduledResult &fused, int64_t offset) {
  for (auto &results : fused.node_idx_to_scheduled_results) {
    for (auto &result : results) {
      for (auto &group : result.schedule_groups) {
        for (auto &graph : group.impl_graphs) {
          for (const auto &node : graph.GetAllNodes()) {
            if (node->GetType() == af::ascir_op::MatMul::Type) {
              auto attr = node->attr.ir_attr->DownCastTo<af::ascir_op::MatMul::AscMatMulIrAttrDef>();
              ASSERT_NE(attr, nullptr);
              ASSERT_EQ(attr->SetOffset_x(offset), af::SUCCESS);
            } else if (node->GetType() == af::ascir_op::BatchMatMul::Type) {
              auto attr = node->attr.ir_attr->DownCastTo<af::ascir_op::BatchMatMul::AscBatchMatMulIrAttrDef>();
              ASSERT_NE(attr, nullptr);
              ASSERT_EQ(attr->SetOffset_x(offset), af::SUCCESS);
            }
          }
        }
      }
    }
  }
}

void SetScheduledMatmulHasRelu(const std::vector<ascir::ScheduleGroup> &groups) {
  for (const auto &group : groups) {
    for (const auto &impl : group.impl_graphs) {
      for (const auto &node : impl.GetAllNodes()) {
        if (node->GetType() == af::ascir_op::MatMul::Type) {
          auto attr = node->attr.ir_attr->DownCastTo<af::ascir_op::MatMul::AscMatMulIrAttrDef>();
          ASSERT_NE(attr, nullptr);
          ASSERT_EQ(attr->SetHas_relu(1), af::SUCCESS);
        } else if (node->GetType() == af::ascir_op::BatchMatMul::Type) {
          auto attr = node->attr.ir_attr->DownCastTo<af::ascir_op::BatchMatMul::AscBatchMatMulIrAttrDef>();
          ASSERT_NE(attr, nullptr);
          ASSERT_EQ(attr->SetHas_relu(1), af::SUCCESS);
        }
      }
    }
  }
}

void SetScheduledMatmulFixpipeMarker(std::vector<ascir::ScheduleGroup> &groups) {
  for (auto &group : groups) {
    for (auto &impl : group.impl_graphs) {
      for (const auto &node : impl.GetAllNodes()) {
        if (node->GetType() == af::ascir_op::MatMul::Type) {
          ASSERT_TRUE(af::AttrUtils::SetBool(node->GetOpDesc(), af::pre_process::kInductorFixpipeReluAttr, true));
        }
      }
    }
  }
}
}  // namespace

TEST_F(TestCodegenTiling, InductorMatmulDispatchShouldPruneOnlyUnreachableBasicStrategies) {
  for (const bool is_dynamic : {false, true}) {
    SCOPED_TRACE(is_dynamic);
    auto graph = ascir::ShareGraph::LoadMatmulElewiseBrcFusedGraph(is_dynamic);
    optimize::Optimizer optimizer(optimize::OptimizerOptions{});
    ascir::FusedScheduledResult fused;
    ASSERT_EQ(optimizer.Optimize(graph, fused), af::SUCCESS);
    const auto launch = codegen::Kernel::GenKernelFuncCallForInductor(fused);
    ASSERT_FALSE(launch.empty());

    // ASWT retains Basic-only-platform and non-full-load Slice/Fixpipe fallbacks.
    // K=0/ToMul/ToFmaMul return Basic keys independently of offset_x.
    const std::vector<std::string> retained = {
        "0, 0, 0, MatMulV3BasicTilingData",    "0, 1, 0, MatMulV3BasicTilingData",
        "0, 2, 0, MatMulV3BasicTilingData",    "0, 0, 1, MatMulV3BasicTilingData",
        "0, 0, 2, MatMulV3BasicTilingData",    "2, 0, 0, MatMulV3KEqZeroBasicTilingData",
        "3, 0, 0, MatMulToMulBasicTilingData", "4, 0, 0, MatMulFmaTilingData"};
    for (const auto &strategy : retained) {
      EXPECT_NE(launch.find("_DISPATCH_MATMUL(1, " + strategy + ");"), std::string::npos) << strategy;
    }
    const std::vector<std::string> tensor_only = {"5, 0, 0", "6, 0, 0", "1, 0, 0", "1, 0, 2",
                                                  "7, 0, 0", "7, 0, 2", "0, 2, 1", "0, 2, 2"};
    for (const auto &strategy : tensor_only) {
      EXPECT_EQ(launch.find("_DISPATCH_MATMUL(1, " + strategy + ","), std::string::npos) << strategy;
      EXPECT_NE(launch.find("_DISPATCH_MATMUL(2, " + strategy + ","), std::string::npos) << strategy;
    }

    SetScheduledMatmulOffset(fused, 0x80);
    const auto basic_launch = codegen::Kernel::GenKernelFuncCallForInductor(fused);
    for (const auto &strategy : tensor_only) {
      EXPECT_NE(basic_launch.find("_DISPATCH_MATMUL(1, " + strategy + ","), std::string::npos) << strategy;
    }
  }
}

namespace {
void ExpectFixpipeSemanticRecord(const codegen::CodegenResult &marked, const codegen::FixpipeReluCube &selected_cube) {
  const auto semantic_marker = marked.tiling.find("record.template_name = \"Fixpipe\"");
  ASSERT_NE(semantic_marker, std::string::npos);
  const auto record_begin = marked.tiling.rfind("    if (ShouldEmitFinalTiling()) {", semantic_marker);
  const auto warning = marked.tiling.find("} catch (...) {}", semantic_marker);
  ASSERT_NE(record_begin, std::string::npos);
  ASSERT_NE(warning, std::string::npos);
  const auto record_end = marked.tiling.find("    }\n", warning);
  ASSERT_NE(record_end, std::string::npos);
  const auto record_code = marked.tiling.substr(record_begin, record_end + 6U - record_begin);
  const std::string fixture = R"(
#include <cstdint>
#include <string>
struct TemplateSemanticRecord {
  std::string stage, template_name, semantic_name, name_status;
  bool has_group = false, has_identity = false;
  uint32_t graph = 0, result = 0, group = 0, tiling_key = 0;
};
TemplateSemanticRecord observed;
bool emitted = false;
bool ShouldEmitFinalTiling() { return true; }
void WarnFinalTilingObservation(const char *) {}
void EmitTemplateSemanticRecord(const TemplateSemanticRecord &record) { observed = record; emitted = true; }
int main() {
  uint64_t cube_tiling_key = 17;
)" + record_code + R"(
  return !(emitted && observed.stage == "cube_tiling" && observed.template_name == "Fixpipe" &&
           observed.semantic_name == "MatMul/Fixpipe#Relu" && observed.name_status == "exact" &&
           observed.has_group && observed.has_identity && observed.tiling_key == 17U && observed.graph == )" +
                              std::to_string(selected_cube.graph_index) +
                              "U && observed.result == " + std::to_string(selected_cube.result_index) +
                              "U && observed.group == " + std::to_string(selected_cube.group_index) + "U);\n}\n";
  EXPECT_TRUE(CompileAndRunCode(fixture)) << fixture;
}
// 动态 rtLaunch 形态的 2 参图函数声明（模板头 + 函数修饰符）。
const std::string kRtLaunchGraphFuncDecl =
    "template <int8_t A_TRANS, int8_t B_TRANS>\n__aicore__ inline __attribute__((always_inline)) void ";

// 静态（legacy）形态：tiling 侧带原生 Fixpipe 选择，入口为 AIC-only 的 _cube 入口，图内为 constexpr 分支。
void ExpectFixpipeStaticForm(const codegen::CodegenResult &marked, const ascir::FusedScheduledResult &fused,
                             const codegen::FixpipeReluCube &selected_cube) {
  EXPECT_NE(marked.tiling.find("return " + codegen::GenCvFixpipeReluKeyExpr(fused) + "; }(result.tiling_key)"),
            std::string::npos);
  EXPECT_NE(marked.tiling.find("if (!native_aic_only && !is_cv_safety_aiv_only_mode(result.tiling_key))"),
            std::string::npos);
  EXPECT_NE(marked.tiling.find("if (is_cv_fixpipe_relu_key(cube_tiling_key))"), std::string::npos);
  EXPECT_NE(marked.tiling.find("cv_tiling_data.fusion_mode = 2;"), std::string::npos);
  EXPECT_NE(marked.tiling.find("HasCvAicOnlyEntry"), std::string::npos);
  const auto entries = codegen::Kernel::GenCvDispatchEntryForInductor(fused, codegen::GetKernelTaskType(fused), false);
  EXPECT_NE(entries.find("_cube("), std::string::npos);
  EXPECT_NE(entries.find("KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY)"), std::string::npos);
  EXPECT_NE(marked.kernel.find("KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);"), std::string::npos);
  EXPECT_NE(marked.kernel.find("if constexpr (FUSION_MODE == 2)"), std::string::npos);
  EXPECT_NE(marked.kernel.find("if constexpr (MIX_MODE == 2)"), std::string::npos);
  EXPECT_NE(marked.kernel.find("_DISPATCH_MATMUL(2, 1, 0, 0, MatMulV3BasicTilingData);"), std::string::npos);
  ASSERT_NO_FATAL_FAILURE(ExpectFixpipeSemanticRecord(marked, selected_cube));
}

// 动态 rtLaunch 形态：fixpipe 分支内为模式链 + 启动函数调用，_cube 入口为 4 臂转置直调。
void ExpectFixpipeRtLaunchForm(const codegen::CodegenResult &rt_marked, const ascir::FusedScheduledResult &fused) {
  EXPECT_NE(rt_marked.tiling.find("cv_tiling_data.fusion_mode = 2;"), std::string::npos);
  EXPECT_NE(rt_marked.kernel.find("if (t.cv_tiling_data.fusion_mode == 2)"), std::string::npos);
  EXPECT_NE(rt_marked.kernel.find("mat_mul_v3<CVAutofuseTilingData"), std::string::npos);
  EXPECT_NE(rt_marked.kernel.find("_cube("), std::string::npos);
  // 模式下沉（动态 rtLaunch）：fixpipe 原生 cube 调用的模式位是运行时局部量，须经模式链
  // 取得 constexpr 遮蔽后才能作模板实参；分支内只调用 noinline 启动函数，cube 调用文本
  // 位于图函数之前的启动函数体内。
  const auto fixpipe_branch = rt_marked.kernel.find("if (t.cv_tiling_data.fusion_mode == 2) {");
  ASSERT_NE(fixpipe_branch, std::string::npos);
  const auto fixpipe_mode_chain = rt_marked.kernel.find("if constexpr (CV_MM_DISPATCH_SUPPORTED(", fixpipe_branch);
  const auto fixpipe_launch_call = rt_marked.kernel.find("_cv_launch_", fixpipe_branch);
  ASSERT_NE(fixpipe_mode_chain, std::string::npos);
  ASSERT_NE(fixpipe_launch_call, std::string::npos);
  EXPECT_LT(fixpipe_branch, fixpipe_mode_chain);
  EXPECT_LT(fixpipe_mode_chain, fixpipe_launch_call);
  const auto graph_func = rt_marked.kernel.find(kRtLaunchGraphFuncDecl);
  ASSERT_NE(graph_func, std::string::npos);
  const auto graph_func_end = rt_marked.kernel.find("extern \"C\" __global__", graph_func);
  ASSERT_NE(graph_func_end, std::string::npos);
  EXPECT_LT(rt_marked.kernel.find("mat_mul_v3<CVAutofuseTilingData"), graph_func);
  EXPECT_GT(rt_marked.kernel.find("mat_mul_v3<CVAutofuseTilingData", graph_func), graph_func_end);
  // 动态形态的 _cube 入口与通用入口同构：只解码转置位做 4 臂直调，不发射分派表。
  const auto entries = codegen::Kernel::GenCvDispatchEntryForInductor(fused, codegen::GetKernelTaskType(fused), false);
  const auto cube_entry = entries.find("_cube(");
  ASSERT_NE(cube_entry, std::string::npos);
  EXPECT_NE(entries.find("cv_entry_tiling_key", cube_entry), std::string::npos);
  EXPECT_EQ(entries.find("_DISPATCH_MATMUL", cube_entry), std::string::npos);
}
}  // namespace

TEST_F(TestCodegenTiling, InductorFixpipeMarkerEmitsCubeOnlyAndKeepsVectorFallback) {
  auto graph = ascir::ShareGraph::LoadMatmulElewiseBrcFusedGraph(true);
  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  ascir::FusedScheduledResult fused;
  ASSERT_EQ(optimizer.Optimize(graph, fused), af::SUCCESS);
  ASSERT_TRUE(ascgen_utils::IsCubeCommonFusedScheduled(fused));
  ASSERT_EQ(fused.output_nodes.size(), 1U);
  ASSERT_EQ(fused.node_idx_to_scheduled_results.size(), 1U);
  const codegen::Codegen codegen(codegen::CodegenOptions{});

  codegen::CodegenResult unmarked;
  ASSERT_EQ(codegen.GenerateForInductor(fused, unmarked), af::SUCCESS);
  EXPECT_EQ(unmarked.tiling.find("is_cv_fixpipe_relu_key"), std::string::npos);
  EXPECT_NE(unmarked.tiling.find("return false; }(result.tiling_key)"), std::string::npos);

  // Emulate the marker in the scheduled Common graph to test the codegen contract.
  for (auto &result : fused.node_idx_to_scheduled_results.front()) {
    if (result.cube_type != ascir::CubeTemplateType::kCommon) {
      continue;
    }
    ASSERT_NO_FATAL_FAILURE(SetScheduledMatmulFixpipeMarker(result.schedule_groups));
  }
  const auto selected_cube = codegen::FindInductorFixpipeReluCube(fused);
  ASSERT_NE(selected_cube.impl, nullptr);

  codegen::CodegenResult marked;
  ASSERT_EQ(codegen.GenerateForInductor(fused, marked), af::SUCCESS);
  ExpectFixpipeStaticForm(marked, fused, selected_cube);
  codegen::CodegenResult rt_marked;
  ASSERT_EQ(codegen.GenerateForInductor(fused, rt_marked, true), af::SUCCESS);
  ExpectFixpipeRtLaunchForm(rt_marked, fused);
}

TEST_F(TestCodegenTiling, GeDynamicFixpipeKeepsTheSameNativeKeyOnHostAndDevice) {
  for (const bool is_batch : {false, true}) {
    SCOPED_TRACE(is_batch);
    auto graph = is_batch ? ascir::ShareGraph::LoadBatchMatmulElewiseBrcFusedGraph(true)
                          : ascir::ShareGraph::LoadMatmulElewiseBrcFusedGraph(true);
    optimize::Optimizer optimizer(optimize::OptimizerOptions{});
    ascir::FusedScheduledResult fused;
    ASSERT_EQ(optimizer.Optimize(graph, fused), af::SUCCESS);
    const auto &groups = fused.node_idx_to_scheduled_results.front();
    for (const auto &result : groups) {
      if (result.cube_type != ascir::CubeTemplateType::kCommon) {
        continue;
      }
      SetScheduledMatmulHasRelu(result.schedule_groups);
    }
    ASSERT_NE(codegen::FindFixpipeReluCube(fused, false).impl, nullptr);
    const std::string host = GenCubeFusionTilingBody(fused, fused, "");
    std::string device;
    const codegen::Codegen codegen(codegen::CodegenOptions{});
    ASSERT_EQ(codegen.GenerateKernel(fused, device), af::SUCCESS);
    EXPECT_NE(host.find(codegen::kCvFixpipeReluKeyExpr), std::string::npos);
    EXPECT_NE(host.find("if (ws_size < 0) { return ge::GRAPH_FAILED; }"), std::string::npos);
    EXPECT_EQ(device.find("workspace = GetSysWorkSpacePtr();"), std::string::npos);
    const auto fixpipe_workspace = host.find("workspace_size = static_cast<uint64_t>(ws_size);");
    ASSERT_NE(fixpipe_workspace, std::string::npos);
    EXPECT_LT(host.find("EnsureWorkspacePrefix(workspace_size, parse->workspace_prefix, 0U)", fixpipe_workspace),
              host.find("return ge::GRAPH_SUCCESS;", fixpipe_workspace));
    ge::PlatformContext::GetInstance().SetPlatform("3510");
    const auto ssbuf_host = GenCubeFusionTilingBody(fused, fused, "");
    EXPECT_NE(ssbuf_host.find("workspace_size = static_cast<uint64_t>(ws_size);"), std::string::npos);
    EXPECT_EQ(ssbuf_host.find("EnsureWorkspacePrefix"), std::string::npos);
    ge::PlatformContext::GetInstance().SetPlatform(att::soc_perf_test::kV35NpuArch);
    EXPECT_EQ(host.find("parse->api_workspace_size"), std::string::npos);
    EXPECT_NE(host.find("context->SetTilingKey(static_cast<uint64_t>(cube_tiling_key));"), std::string::npos);
    EXPECT_NE(device.find(codegen::kCvFixpipeReluKeyExpr), std::string::npos);
    EXPECT_NE(device.find("if constexpr (const int64_t key = cv_cube_tiling_key;"), std::string::npos);
    for (const auto key : {257, 258, 769}) {
      const auto expr = "(key & ~0x50LL) == " + std::to_string(key);
      EXPECT_EQ(host.find(expr) != std::string::npos, is_batch);
      EXPECT_EQ(device.find(expr) != std::string::npos, is_batch);
    }
  }
}

TEST_F(TestCodegenTiling, InductorBatchMatmulDispatchShouldKeepReachableBasicFallbacks) {
  for (const bool is_dynamic : {false, true}) {
    SCOPED_TRACE(is_dynamic);
    auto graph = ascir::ShareGraph::LoadBatchMatmulElewiseBrcFusedGraph(is_dynamic);
    optimize::Optimizer optimizer(optimize::OptimizerOptions{});
    ascir::FusedScheduledResult fused;
    ASSERT_EQ(optimizer.Optimize(graph, fused), af::SUCCESS);
    ASSERT_FALSE(ascir::HasCvBroadcast(fused));
    const auto host = this->GenerateForInductor(fused).at(codegen::kTilingDefAndConstIdentify);
    EXPECT_EQ(host.find(" || (key == 258)"), std::string::npos);
    EXPECT_EQ(host.find("native->iterBatchL0"), std::string::npos);
    EXPECT_NE(host.find("wrapper.DoMatMulTiling(compile_info, inputs, outputs, attrs, true)"), std::string::npos);
    const auto launch = codegen::Kernel::GenKernelFuncCallForInductor(fused);
    ASSERT_FALSE(launch.empty());

    const std::vector<std::string> retained = {
        "0, 0, 0, 0, BatchMatMulV3BasicTilingData",          "0, 1, 0, 0, BatchMatMulV3BasicTilingData",
        "0, 2, 0, 0, BatchMatMulV3BasicTilingData",          "0, 0, 0, 1, BatchMatMulV3IterBatchBasicTilingData",
        "0, 0, 2, 1, BatchMatMulV3IterBatchBasicTilingData", "0, 0, 0, 3, BatchMatMulV3MergeBatchBasicTilingData",
        "0, 0, 0, 2, BatchMatMulToMulBasicTilingData",       "2, 0, 0, 0, MatMulV3KEqZeroBasicTilingData"};
    for (const auto &strategy : retained) {
      EXPECT_NE(launch.find("_DISPATCH_BATCH_MATMUL(1, " + strategy + ");"), std::string::npos) << strategy;
    }
    for (const auto &strategy : {"1, 0, 0, 0", "1, 0, 2, 0"}) {
      EXPECT_EQ(launch.find(std::string("_DISPATCH_BATCH_MATMUL(1, ") + strategy + ","), std::string::npos);
      EXPECT_NE(launch.find(std::string("_DISPATCH_BATCH_MATMUL(2, ") + strategy + ","), std::string::npos);
    }

    SetScheduledMatmulOffset(fused, 0x80);
    const auto basic_launch = codegen::Kernel::GenKernelFuncCallForInductor(fused);
    EXPECT_NE(basic_launch.find("_DISPATCH_BATCH_MATMUL(1, 1, 0, 0, 0,"), std::string::npos);
    EXPECT_NE(basic_launch.find("_DISPATCH_BATCH_MATMUL(1, 1, 0, 2, 0,"), std::string::npos);
  }
}

TEST_F(TestCodegenTiling, InductorRtLaunchAivUnitGatesUnreachableSafetyModes) {
  ScopedAutofusePgoFlag pgo_flag(false);
  auto graph = ascir::ShareGraph::LoadMatmulElewiseBrcFusedGraph(true);
  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  ascir::FusedScheduledResult fused;
  ASSERT_EQ(optimizer.Optimize(graph, fused), af::SUCCESS);

  // rtLaunch：AIV 单元死路径守卫到位（前端契约仅 mix_mode==2 选 aiv handle）
  codegen::Codegen rt(codegen::CodegenOptions{});
  codegen::CodegenResult rt_result;
  ASSERT_EQ(rt.GenerateForInductor(fused, rt_result, true), af::SUCCESS);
  const std::string &kernel = rt_result.kernel;
  // CV 回调类（含向量 epilogue 上下文）门控：AIV 单元不解析，前向声明兜底。
  EXPECT_NE(kernel.find("#ifndef AF_AIV_UNIT\nclass AutoFusionVectorDB {"), std::string::npos);
  EXPECT_NE(kernel.find("#else\nclass AutoFusionVectorDB;"), std::string::npos);
  // safety mix 链交叉门控：AIV 形态只保留 mix==2 的 kCommon 体，mix==1/0 不可达裁掉。
  EXPECT_NE(kernel.find("#ifndef AF_AIV_UNIT\n      if (cv_tiling_data.mix_mode == 1) {"), std::string::npos);
  EXPECT_NE(kernel.find("#ifndef AF_AIV_UNIT\n        else {"), std::string::npos);
  // kCommon 体仍被主单元守卫（既有 AF_MIX_UNIT 门控不回退）。
  size_t mix2_pos = kernel.find("if (cv_tiling_data.mix_mode == 2) {");
  ASSERT_NE(mix2_pos, std::string::npos);
  EXPECT_NE(kernel.find("#ifndef AF_MIX_UNIT", mix2_pos), std::string::npos);

  // legacy（launch_decouple=false）：不发射 AF_AIV_UNIT 守卫，源零变化。
  codegen::Codegen legacy(codegen::CodegenOptions{});
  codegen::CodegenResult legacy_result;
  ASSERT_EQ(legacy.GenerateForInductor(fused, legacy_result, false), af::SUCCESS);
  EXPECT_EQ(legacy_result.kernel.find("AF_AIV_UNIT"), std::string::npos);
}

TEST_F(TestCodegenTiling, TmpProbeDumpBmmSunk) {
  auto graph = ascir::ShareGraph::LoadBatchMatmulElewiseBrcFusedGraph(true);
  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  ascir::FusedScheduledResult fused;
  ASSERT_EQ(optimizer.Optimize(graph, fused), af::SUCCESS);
  codegen::Codegen rt(codegen::CodegenOptions{});
  codegen::CodegenResult result;
  ASSERT_EQ(rt.GenerateForInductor(fused, result, true), af::SUCCESS);
  std::ofstream("/tmp/opencode/bmm_sunk_kernel.cpp") << result.kernel;
  std::cout << "[DUMP] kernel=" << result.kernel.size() << "B" << std::endl;
  SUCCEED();
}

TEST_F(TestCodegenTiling, InductorRtLaunchEntrySunkFormKeepsPlatformGating) {
  auto graph = ascir::ShareGraph::LoadMatmulElewiseBrcFusedGraph(true);
  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  ascir::FusedScheduledResult fused;
  ASSERT_EQ(optimizer.Optimize(graph, fused), af::SUCCESS);
  const auto entry = codegen::Kernel::GenCvDispatchEntryForInductor(fused, "KERNEL_TYPE_MIX_AIC_1_2", false);
  ASSERT_FALSE(entry.empty());

  // 模式下沉：入口只解码转置位，4 臂 if constexpr(CV_TRANSPOSE_SUPPORTED) 直调
  // 2 参图函数（每图 1 实例）；分派表/noinline 包装/分派宏全部不再发射。
  for (const auto &at_bt : {"(0, 0)", "(0, 1)", "(1, 0)", "(1, 1)"}) {
    EXPECT_NE(entry.find(std::string("if constexpr (CV_TRANSPOSE_SUPPORTED") + at_bt + ")"), std::string::npos)
        << at_bt;
  }
  EXPECT_NE(entry.find("<0, 0>("), std::string::npos);
  EXPECT_EQ(entry.find("_DISPATCH_MATMUL"), std::string::npos);
  EXPECT_EQ(entry.find("_dyn_launch"), std::string::npos);

  // 静态形态：7 参 constexpr 直调不变。
  auto static_graph = ascir::ShareGraph::LoadMatmulElewiseBrcFusedGraph(false);
  ascir::FusedScheduledResult static_fused;
  ASSERT_EQ(optimizer.Optimize(static_graph, static_fused), af::SUCCESS);
  const auto static_entry =
      codegen::Kernel::GenCvDispatchEntryForInductor(static_fused, "KERNEL_TYPE_MIX_AIC_1_2", false);
  EXPECT_NE(static_entry.find("#ifdef INDUCTOR_CONST_TILING_DATA"), std::string::npos);
}

namespace {
// 模式链平台守卫文本：BMM 比 MM 多一个迭代模式实参（末位 0）。
std::string DispatchGuard(bool is_batch, const std::string &args) {
  return is_batch ? "CV_BMM_DISPATCH_SUPPORTED(" + args + ", 0)" : "CV_MM_DISPATCH_SUPPORTED(" + args + ")";
}

// 模式下沉形态的 kernel 结构：图函数 2 参模板、模式位核内运行时解码、模式链平台守卫与语境守卫。
void ExpectSunkModeChainStructure(const std::string &kernel, bool is_batch) {
  // 图函数下沉为 2 参（A_TRANS/B_TRANS），模式位核内运行时解码。
  EXPECT_NE(kernel.find("template <int8_t A_TRANS, int8_t B_TRANS>"), std::string::npos);
  EXPECT_NE(kernel.find("int8_t API_LEVEL = static_cast<int8_t>((cv_mode_tiling_key >> 0) & 0xF);"), std::string::npos);

  // 模式链：分支条件用解码局部量，平台守卫与发射门控与分派表同口径。
  EXPECT_NE(kernel.find("if constexpr (" + DispatchGuard(is_batch, "1, 0, 0, 0") + ")"), std::string::npos);
  EXPECT_NE(kernel.find("constexpr int8_t API_LEVEL = 1;"), std::string::npos);
  EXPECT_NE(
      kernel.find("if (API_LEVEL == 1 && BATCH_MODEL == 0 && MODEL == 0 && FULL_LOAD == 0 && L0C2OUT_MODEL == 0)"),
      std::string::npos);

  // Tensor-only 模式 api_level=1 不发射（门控见 IsCvTensorOnlyMode），api_level=2 保留。
  EXPECT_EQ(kernel.find(DispatchGuard(is_batch, "1, 1, 0, 0")), std::string::npos);
  EXPECT_EQ(kernel.find(DispatchGuard(is_batch, "1, 5, 0, 0")), std::string::npos);
  EXPECT_NE(kernel.find(DispatchGuard(is_batch, "2, 1, 0, 0")), std::string::npos);

  // 语境裁剪：分支 key 为 constexpr，按 fusion 语境裁剪不可达体（与 legacy
  // is_cv_dispatch_supported 逐发射点守卫同语义）。设备 helper 已随模式下沉发射。
  EXPECT_NE(kernel.find("constexpr int64_t cv_branch_key ="), std::string::npos);
  EXPECT_NE(kernel.find("if constexpr (is_cv_ub_supported_key(cv_branch_key)) {"), std::string::npos);
  EXPECT_NE(kernel.find("if constexpr (is_cv_safety_fusion_mode(cv_branch_key) == 0) {"), std::string::npos);
  EXPECT_NE(kernel.find("if constexpr (is_cv_safety_fusion_mode(cv_branch_key) == 1) {"), std::string::npos);
  EXPECT_NE(kernel.find("if constexpr (is_cv_safety_fusion_mode(cv_branch_key) == 2) {"), std::string::npos);

  if (is_batch) {
    // BroadcastBatch（ITER=kBroadcastBatchModel=5）模式链保留 api_level=2 分支。
    EXPECT_NE(kernel.find("CV_BMM_DISPATCH_SUPPORTED(2, 0, 0, 0, 5)"), std::string::npos);
    EXPECT_EQ(kernel.find("MAT_MUL_EMU_BF16X9"), std::string::npos);
    return;
  }
  // BF16x9 仿真模式不在常规分派表内，与入口分派同口径补入模式链（仅 MM，受平台宏守卫）。
  EXPECT_NE(kernel.find("#ifdef MAT_MUL_EMU_BF16X9"), std::string::npos);
  EXPECT_NE(kernel.find("MODEL == MAT_MUL_EMU_BF16X9 && FULL_LOAD == MAT_MUL_NO_FULL_LOAD && "
                        "L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {"),
            std::string::npos);
  EXPECT_NE(kernel.find("CV_MM_DISPATCH_SUPPORTED(MAT_MUL_TENSOR_LEVEL, MAT_MUL_EMU_BF16X9, "
                        "MAT_MUL_NO_FULL_LOAD, MAT_MUL_ON_THE_FLY)"),
            std::string::npos);
}

// 模式链启动函数声明（7 个模式位模板参数 + 实参转发包）、形参与转发实参列表。
const std::string kCvLaunchDecl =
    "template <int8_t API_LEVEL, int8_t A_TRANS, int8_t B_TRANS, int8_t BATCH_MODEL, int8_t MODEL, int8_t FULL_LOAD, "
    "int8_t L0C2OUT_MODEL, typename... Args>\n__aicore__ __attribute__((noinline)) void ";
const std::string kCvLaunchParams = "(Args &&...args) {\n";
const std::string kCvLaunchForward = "(static_cast<Args &&>(args)...);\n";
const std::string kCvLaunchTemplateArgs =
    "<API_LEVEL, A_TRANS, B_TRANS, BATCH_MODEL, MODEL, FULL_LOAD, L0C2OUT_MODEL>(";

// 定位动态 rtLaunch 形态的 2 参图函数。
void ExpectRtLaunchGraphFunction(const std::string &kernel, size_t &graph_func) {
  graph_func = kernel.find(kRtLaunchGraphFuncDecl);
  ASSERT_NE(graph_func, std::string::npos);
}

// cube 调用文本全部位于图函数之前的 noinline 启动函数体内，图函数体内不再直接调用（生成文本
// 可含多个编译单元，启动函数定义位于各自单元的图函数之前）。启动函数带宏守卫去重，实参经
// 转发引用包透传，cube 调用文本原样在函数体内。
void ExpectCubeCallsOutlinedIntoLaunchFunctions(const std::string &kernel, size_t graph_func, bool is_batch) {
  const std::string cube_api = is_batch ? "batch_mat_mul_v3" : "mat_mul_v3";
  const auto graph_func_end = kernel.find("extern \"C\" __global__", graph_func);
  ASSERT_NE(graph_func_end, std::string::npos);
  ASSERT_NE(kernel.find(cube_api + "<"), std::string::npos);
  EXPECT_LT(kernel.find(cube_api + "<"), graph_func);
  EXPECT_GT(kernel.find(cube_api + "<", graph_func), graph_func_end);

  size_t launch_count = 0U;
  size_t launch = kernel.find(kCvLaunchDecl);
  while (launch != std::string::npos) {
    const size_t name_begin = launch + kCvLaunchDecl.size();
    const size_t name_end = kernel.find('(', name_begin);
    ASSERT_NE(name_end, std::string::npos);
    const std::string launch_name = kernel.substr(name_begin, name_end - name_begin);
    EXPECT_NE(launch_name.find("_cv_launch_"), std::string::npos);
    const std::string guard = "#ifndef " + launch_name + "_defined\n#define " + launch_name + "_defined\n";
    ASSERT_GE(launch, guard.size());
    EXPECT_EQ(kernel.compare(launch - guard.size(), guard.size(), guard), 0);
    EXPECT_EQ(kernel.compare(name_end, kCvLaunchParams.size(), kCvLaunchParams), 0);
    const size_t forward = kernel.find(kCvLaunchForward, name_end);
    ASSERT_NE(forward, std::string::npos);
    ASSERT_GE(forward, 1U);
    EXPECT_EQ(kernel[forward - 1U], '>');  // 调用头止于 '>'，实参列表即转发包
    EXPECT_LT(kernel.find(cube_api, name_end), forward);
    launch_count++;
    launch = kernel.find(kCvLaunchDecl, launch + 1U);
  }
  ASSERT_GT(launch_count, 0U);
}

// 模式链分支：constexpr 同名遮蔽之后，以 7 个模式位为模板实参调用启动函数。
void ExpectModeChainBranchesCallLaunchFunctions(const std::string &kernel, size_t graph_func, bool is_batch) {
  const std::string branch_head = "if constexpr (" + DispatchGuard(is_batch, "1, 0, 0, 0") + ") {\n";
  size_t branch = kernel.find(branch_head, graph_func);
  ASSERT_NE(branch, std::string::npos);
  while (branch != std::string::npos) {
    const size_t shadow_end = kernel.find("constexpr int64_t cv_branch_key =", branch);
    ASSERT_NE(shadow_end, std::string::npos);
    const size_t launch_call = kernel.find("_cv_launch_", shadow_end);
    ASSERT_NE(launch_call, std::string::npos);
    EXPECT_EQ(kernel.compare(kernel.find('<', launch_call), kCvLaunchTemplateArgs.size(), kCvLaunchTemplateArgs), 0);
    branch = kernel.find(branch_head, branch + branch_head.size());
  }
}

// 静态形态保持 _dyn_launch 包装直调图函数，legacy 不发射启动函数。
void ExpectStaticAndLegacyLaunchForms(const codegen::Codegen &codegen, optimize::Optimizer &optimizer,
                                      const ascir::FusedScheduledResult &fused, bool is_batch) {
  codegen::CodegenResult legacy;
  ASSERT_EQ(codegen.GenerateForInductor(fused, legacy, false), af::SUCCESS);
  EXPECT_EQ(legacy.kernel.find("_cv_launch_"), std::string::npos);
  auto static_graph = is_batch ? ascir::ShareGraph::LoadBatchMatmulElewiseBrcFusedGraph(false)
                               : ascir::ShareGraph::LoadMatmulElewiseBrcFusedGraph(false);
  ascir::FusedScheduledResult static_fused;
  ASSERT_EQ(optimizer.Optimize(static_graph, static_fused), af::SUCCESS);
  codegen::CodegenResult static_result;
  ASSERT_EQ(codegen.GenerateForInductor(static_fused, static_result, true), af::SUCCESS);
  EXPECT_EQ(static_result.kernel.find("_cv_launch_"), std::string::npos);
  EXPECT_NE(static_result.kernel.find("_dyn_launch<"), std::string::npos);
}
}  // namespace
TEST_F(TestCodegenTiling, InductorRtLaunchSunkModeChainKeepsPlatformGating) {
  for (const bool is_batch : {false, true}) {
    SCOPED_TRACE(is_batch);
    auto graph = is_batch ? ascir::ShareGraph::LoadBatchMatmulElewiseBrcFusedGraph(true)
                          : ascir::ShareGraph::LoadMatmulElewiseBrcFusedGraph(true);
    optimize::Optimizer optimizer(optimize::OptimizerOptions{});
    ascir::FusedScheduledResult fused;
    ASSERT_EQ(optimizer.Optimize(graph, fused), af::SUCCESS);
    codegen::Codegen codegen(codegen::CodegenOptions{});
    codegen::CodegenResult result;
    ASSERT_EQ(codegen.GenerateForInductor(fused, result, true), af::SUCCESS);
    ExpectSunkModeChainStructure(result.kernel, is_batch);

    // Basic-only 平台（offset_x=avoid）恢复 api_level=1 的 Tensor-only 模式发射。
    SetScheduledMatmulOffset(fused, 0x80);
    codegen::CodegenResult basic_result;
    ASSERT_EQ(codegen.GenerateForInductor(fused, basic_result, true), af::SUCCESS);
    EXPECT_NE(basic_result.kernel.find(DispatchGuard(is_batch, "1, 1, 0, 0")), std::string::npos);
  }
}

TEST_F(TestCodegenTiling, InductorRtLaunchSunkModeChainOutlinesCubeCallsIntoNoinlineLaunch) {
  for (const bool is_batch : {false, true}) {
    SCOPED_TRACE(is_batch);
    auto graph = is_batch ? ascir::ShareGraph::LoadBatchMatmulElewiseBrcFusedGraph(true)
                          : ascir::ShareGraph::LoadMatmulElewiseBrcFusedGraph(true);
    optimize::Optimizer optimizer(optimize::OptimizerOptions{});
    ascir::FusedScheduledResult fused;
    ASSERT_EQ(optimizer.Optimize(graph, fused), af::SUCCESS);
    codegen::Codegen codegen(codegen::CodegenOptions{});
    codegen::CodegenResult result;
    ASSERT_EQ(codegen.GenerateForInductor(fused, result, true), af::SUCCESS);
    const std::string &kernel = result.kernel;
    size_t graph_func = 0U;
    ASSERT_NO_FATAL_FAILURE(ExpectRtLaunchGraphFunction(kernel, graph_func));
    ASSERT_NO_FATAL_FAILURE(ExpectCubeCallsOutlinedIntoLaunchFunctions(kernel, graph_func, is_batch));
    ASSERT_NO_FATAL_FAILURE(ExpectModeChainBranchesCallLaunchFunctions(kernel, graph_func, is_batch));
    ASSERT_NO_FATAL_FAILURE(ExpectStaticAndLegacyLaunchForms(codegen, optimizer, fused, is_batch));
  }
}

TEST_F(TestCodegenTiling, InductorRtLaunchDispatchShouldPruneTensorOnlyBasicModes) {
  // 动态形态入口已坍缩为转置 4 臂直调（见 InductorRtLaunchEntrySunkFormKeepsPlatformGating），
  // 分派表仅静态形态发射。
  for (const bool is_dynamic : {false}) {
    SCOPED_TRACE(is_dynamic);
    auto graph = ascir::ShareGraph::LoadMatmulElewiseBrcFusedGraph(is_dynamic);
    optimize::Optimizer optimizer(optimize::OptimizerOptions{});
    ascir::FusedScheduledResult fused;
    ASSERT_EQ(optimizer.Optimize(graph, fused), af::SUCCESS);
    const auto entry = codegen::Kernel::GenCvDispatchEntryForInductor(fused, "KERNEL_TYPE_MIX_AIC_1_2", false);
    ASSERT_FALSE(entry.empty());

    // 平台/转置 constexpr 守卫存在（守卫宏由 tiling 头提供）。
    EXPECT_NE(entry.find("if constexpr (!CV_MM_DISPATCH_SUPPORTED(API, MD, FL, LO))"), std::string::npos);
    for (const auto &at_bt : {"(0, 0)", "(0, 1)", "(1, 0)", "(1, 1)"}) {
      EXPECT_NE(entry.find(std::string("if constexpr (!CV_TRANSPOSE_SUPPORTED") + at_bt + ")"), std::string::npos)
          << at_bt;
    }
    for (const auto &arm : {"A_TRANS == 0 && B_TRANS == 0", "A_TRANS == 0 && B_TRANS == 1",
                            "A_TRANS == 1 && B_TRANS == 0", "A_TRANS == 1 && B_TRANS == 1"}) {
      EXPECT_NE(entry.find(arm), std::string::npos) << arm;
    }

    // Tensor-only 模式 api_level=1 不发射（门控见 IsCvTensorOnlyMode），api_level=2 保留。
    const std::vector<std::string> tensor_only = {"5, 0, 0", "6, 0, 0", "1, 0, 0", "1, 0, 2",
                                                  "7, 0, 0", "7, 0, 2", "0, 2, 1", "0, 2, 2"};
    for (const auto &strategy : tensor_only) {
      EXPECT_EQ(entry.find("_DISPATCH_MATMUL(1, " + strategy + ","), std::string::npos) << strategy;
      EXPECT_NE(entry.find("_DISPATCH_MATMUL(2, " + strategy + ","), std::string::npos) << strategy;
    }

    // Basic 平台可达模式保留 api_level=1 发射（实例化由平台守卫设备编译期裁剪）；
    // K=0/ToMul/ToFmaMul 与 offset_x 无关，仅 api_level=1 存在。
    const std::vector<std::string> retained = {
        "0, 0, 0, MatMulV3BasicTilingData",    "0, 1, 0, MatMulV3BasicTilingData",
        "0, 2, 0, MatMulV3BasicTilingData",    "0, 0, 1, MatMulV3BasicTilingData",
        "0, 0, 2, MatMulV3BasicTilingData",    "2, 0, 0, MatMulV3KEqZeroBasicTilingData",
        "3, 0, 0, MatMulToMulBasicTilingData", "4, 0, 0, MatMulFmaTilingData"};
    for (const auto &strategy : retained) {
      EXPECT_NE(entry.find("_DISPATCH_MATMUL(1, " + strategy + ");"), std::string::npos) << strategy;
    }
    EXPECT_NE(entry.find("_DISPATCH_MATMUL(2, 0, 0, 0, MatMulV3BasicTilingData);"), std::string::npos);

    // Basic-only 平台（offset_x=avoid）恢复 api_level=1 的 Tensor-only 模式发射。
    SetScheduledMatmulOffset(fused, 0x80);
    const auto basic_entry = codegen::Kernel::GenCvDispatchEntryForInductor(fused, "KERNEL_TYPE_MIX_AIC_1_2", false);
    for (const auto &strategy : tensor_only) {
      EXPECT_NE(basic_entry.find("_DISPATCH_MATMUL(1, " + strategy + ","), std::string::npos) << strategy;
    }
  }
}

TEST_F(TestCodegenTiling, InductorRtLaunchBatchDispatchShouldPruneTensorOnlyBasicModes) {
  // 动态形态入口已坍缩为转置 4 臂直调（见 InductorRtLaunchEntrySunkFormKeepsPlatformGating），
  // 分派表仅静态形态发射。
  for (const bool is_dynamic : {false}) {
    SCOPED_TRACE(is_dynamic);
    auto graph = ascir::ShareGraph::LoadBatchMatmulElewiseBrcFusedGraph(is_dynamic);
    optimize::Optimizer optimizer(optimize::OptimizerOptions{});
    ascir::FusedScheduledResult fused;
    ASSERT_EQ(optimizer.Optimize(graph, fused), af::SUCCESS);
    const auto entry = codegen::Kernel::GenCvDispatchEntryForInductor(fused, "KERNEL_TYPE_MIX_AIC_1_2", false);
    ASSERT_FALSE(entry.empty());

    EXPECT_NE(entry.find("if constexpr (!CV_BMM_DISPATCH_SUPPORTED(API, BMODEL, FL, LO, ITER))"), std::string::npos);
    EXPECT_NE(entry.find("if constexpr (!CV_TRANSPOSE_SUPPORTED(1, 1))"), std::string::npos);
    EXPECT_NE(entry.find("BATCH_A_TRANS == 1 && BATCH_B_TRANS == 1"), std::string::npos);

    // Stream-K 仅 api_level=2 发射（Basic-only 平台经 offset_x=avoid 恢复）。
    for (const auto &strategy : {"1, 0, 0, 0", "1, 0, 2, 0"}) {
      EXPECT_EQ(entry.find(std::string("_DISPATCH_BATCH_MATMUL(1, ") + strategy + ","), std::string::npos);
      EXPECT_NE(entry.find(std::string("_DISPATCH_BATCH_MATMUL(2, ") + strategy + ","), std::string::npos);
    }

    const std::vector<std::string> retained = {
        "0, 0, 0, 0, BatchMatMulV3BasicTilingData",          "0, 1, 0, 0, BatchMatMulV3BasicTilingData",
        "0, 2, 0, 0, BatchMatMulV3BasicTilingData",          "0, 0, 0, 1, BatchMatMulV3IterBatchBasicTilingData",
        "0, 0, 2, 1, BatchMatMulV3IterBatchBasicTilingData", "0, 0, 0, 3, BatchMatMulV3MergeBatchBasicTilingData",
        "0, 0, 0, 2, BatchMatMulToMulBasicTilingData",       "2, 0, 0, 0, MatMulV3KEqZeroBasicTilingData"};
    for (const auto &strategy : retained) {
      EXPECT_NE(entry.find("_DISPATCH_BATCH_MATMUL(1, " + strategy + ");"), std::string::npos) << strategy;
    }
    // HIGH_LEVEL（api_level=0）与 Tensor 基本模式保留。
    EXPECT_NE(entry.find("_DISPATCH_BATCH_MATMUL(0, 0, 0, 0, 0, BatchMatMulV3TilingData);"), std::string::npos);
    EXPECT_NE(entry.find("_DISPATCH_BATCH_MATMUL(2, 0, 0, 0, 0, BatchMatMulV3BasicTilingData);"), std::string::npos);
    // BroadcastBatch（ITER=kBroadcastBatchModel=5）有原生 Common 实现，与 legacy
    // AutofuseLaunch 同口径发射 api_level=2 分支，缺失时该 key 落兜底静默空跑。
    EXPECT_NE(entry.find("_DISPATCH_BATCH_MATMUL(2, 0, 0, 0, 5, CvBatchBroadcastTiling);"), std::string::npos);

    SetScheduledMatmulOffset(fused, 0x80);
    const auto basic_entry = codegen::Kernel::GenCvDispatchEntryForInductor(fused, "KERNEL_TYPE_MIX_AIC_1_2", false);
    EXPECT_NE(basic_entry.find("_DISPATCH_BATCH_MATMUL(1, 1, 0, 0, 0,"), std::string::npos);
    EXPECT_NE(basic_entry.find("_DISPATCH_BATCH_MATMUL(1, 1, 0, 2, 0,"), std::string::npos);
  }
}

TEST_F(TestCodegenTiling, BroadcastBatchSelectsNativePayloadForOldAndNewHeaders) {
  const std::string selector = codegen::kCvBatchBroadcastTilingDef;
  const auto start = selector.find("struct BatchMatMulV3BroadcastBasicTilingData;");
  ASSERT_NE(start, std::string::npos);
  const auto end = selector.find("#endif", start);
  ASSERT_NE(end, std::string::npos);
  for (const bool has_basic : {false, true}) {
    SCOPED_TRACE(has_basic);
    std::string source = "struct BatchMatMulV3TilingData {};\n";
    if (has_basic) {
      source += "struct BatchMatMulV3BroadcastBasicTilingData {};\n";
    }
    source += selector.substr(start, end - start);
    source += has_basic ? "void BatchMatMulBroadcastKernel(const BatchMatMulV3BroadcastBasicTilingData &) {}\n"
                        : "void BatchMatMulBroadcastKernel(const BatchMatMulV3TilingData &) {}\n";
    source += "int main() { BatchMatMulBroadcastKernel(CvBatchBroadcastTiling{}); }";
    ASSERT_TRUE(CompileAndRunCode(source));
  }
}

TEST_F(TestCodegenTiling, BroadcastBatchUsesCommonPayloadAndRejectsUbDispatch) {
  for (const bool is_dynamic : {false, true}) {
    SCOPED_TRACE(is_dynamic);
    auto graph = ascir::ShareGraph::LoadBatchMatmulElewiseBrcFusedGraph(is_dynamic);
    optimize::Optimizer optimizer(optimize::OptimizerOptions{});
    ascir::FusedScheduledResult fused;
    ASSERT_EQ(optimizer.Optimize(graph, fused), af::SUCCESS);
    const auto launch = codegen::Kernel::GenKernelFuncCallForInductor(fused);
    EXPECT_NE(launch.find("_DISPATCH_BATCH_MATMUL(2, 0, 0, 0, 5, CvBatchBroadcastTiling)"), std::string::npos);
    EXPECT_NE(launch.find(
                  "if constexpr (!is_cv_dispatch_supported(CV_DISPATCH_KEY(API, AT, BT, ITER, BMODEL, FL, LO), 0, 0))"),
              std::string::npos);
    EXPECT_NE(
        launch.find(
            "if constexpr (!is_cv_dispatch_supported(CV_DISPATCH_KEY(API, AT, BT, ITER, BMODEL, FL, LO), MODE, MIX))"),
        std::string::npos);
    EXPECT_NE(launch.find("_LAUNCH_BATCH_MATMUL_SAFETY(MATMUL_TILING, API, 0, 0, ITER, BMODEL, FL, LO, 1, 0)"),
              std::string::npos);
  }
}

TEST_F(TestCodegenTiling, BroadcastBatchSchedulerUsesActualLaunchCoresForAllTransposes) {
  for (const bool is_batch : {false, true}) {
    std::stringstream helpers;
    codegen::AppendCvSafetyMixModeHelperDefs(helpers, is_batch);
    const std::string source = "#include <cstdint>\n#include <initializer_list>\n" + helpers.str() + R"(
int main() {
  for (const int64_t key : {1282, 1298, 1346, 1362}) {
    if (is_cv_safety_blockidx_scheduled_mode(key) != )" +
                               (is_batch ? "true" : "false") + R"() { return 1; }
    if (is_cv_safety_mix_mode(key) || is_cv_safety_aiv_only_mode(key)) { return 2; }
  }
  if (is_cv_safety_blockidx_scheduled_mode(0) || is_cv_safety_blockidx_scheduled_mode(1) ||
      is_cv_safety_blockidx_scheduled_mode(2)) { return 3; }
  return 0;
})";
    ASSERT_TRUE(CompileAndRunCode(source));
  }
}

TEST_F(TestCodegenTiling, MatmulFmaCommonUsesAivOnlyForEachTranspose) {
  std::stringstream helpers;
  codegen::AppendCvSafetyMixModeHelperDefs(helpers, false);
  const std::string source = "#include <cstdint>\n" + helpers.str() + R"(
int main() {
  for (const int64_t key : {16385, 16401, 16449, 16465}) {
    if (is_cv_safety_fusion_mode(key) != 2) { return 1; }
  }
  return is_cv_safety_fusion_mode(1) == 2;
})";
  ASSERT_TRUE(CompileAndRunCode("#include <initializer_list>\n" + source));
}

TEST_F(TestCodegenTiling, StreamKIdleCubeStillNotifiesPairedVectors) {
  for (const bool is_batch : {false, true}) {
    for (const bool is_device : {false, true}) {
      std::stringstream helpers;
      codegen::AppendCvSafetyMixModeHelperDefs(helpers, is_batch, is_device);
      const std::string source =
          "#include <cstdint>\n#include <initializer_list>\n#define __aicore__\n" + helpers.str() + R"(
int main() {
  for (const int64_t base : {4097, 4098, 2101249, 2101250, 28673, 28674, 2125825, 2125826}) {
    for (const int64_t trans : {0, 16, 64, 80}) {
      const int64_t key = base + trans;
      if (is_cv_safety_fusion_mode(key) != 1) { continue; }
      for (const uint32_t used : {1U, 4U, 27U}) {
        for (const uint32_t extra : {0U, 1U, 5U}) {
          const uint32_t launch = used + extra;
          const uint32_t admitted = is_cv_safety_blockidx_scheduled_mode(key) ? launch : used;
          uint32_t computes = 0;
          uint32_t notifications = 0;
          for (uint32_t block = 0; block < launch; ++block) {
            if (block >= admitted) { continue; }
            // Native Stream-K notifies paired AIVs even when this AIC has no MM task.
            if (block < used) { ++computes; }
            ++notifications;
          }
          if (computes != used || notifications != launch) { return 1; }
        }
      }
    }
  }
  for (const int64_t key : {0, 1, 2, 8193, 12289, 16449, 2097153, 2097154}) {
    if (is_cv_safety_blockidx_scheduled_mode(key)) { return 2; }
  }
  return 0;
})";
      ASSERT_TRUE(CompileAndRunCode(source));
    }
  }
}

TEST_F(TestCodegenTiling, InductorCvDispatchUsesCompileTimePlatformAndShapeSelection) {
  for (const bool is_batch : {false, true}) {
    for (const bool is_dynamic : {false, true}) {
      SCOPED_TRACE(is_batch);
      SCOPED_TRACE(is_dynamic);
      auto graph = is_batch ? ascir::ShareGraph::LoadBatchMatmulElewiseBrcFusedGraph(is_dynamic)
                            : ascir::ShareGraph::LoadMatmulElewiseBrcFusedGraph(is_dynamic);
      optimize::Optimizer optimizer(optimize::OptimizerOptions{});
      ascir::FusedScheduledResult fused;
      ASSERT_EQ(optimizer.Optimize(graph, fused), af::SUCCESS);
      codegen::Codegen codegen(codegen::CodegenOptions{});
      codegen::CodegenResult result;
      ASSERT_EQ(codegen.GenerateForInductor(fused, result), af::SUCCESS);
      EXPECT_NE(result.tiling_data.find("defined(__FIXED_POINT_ONLY_CUBE_TO_L0C__)"), std::string::npos);
      EXPECT_NE(result.tiling_data.find("#define CV_AVOID_TENSOR_API 0"), std::string::npos);
      EXPECT_NE(result.kernel.find("#define CV_DISPATCH_IF if constexpr"), std::string::npos);
      EXPECT_NE(result.kernel.find("#define CV_DISPATCH_IF if\n"), std::string::npos);
      EXPECT_NE(result.kernel.find("if constexpr (MIX_MODE == 1)"), std::string::npos);
      EXPECT_NE(result.kernel.find("if constexpr (MIX_MODE == 2)"), std::string::npos);
      EXPECT_NE(result.kernel.find(is_batch ? "!CV_BMM_DISPATCH_SUPPORTED" : "!CV_MM_DISPATCH_SUPPORTED"),
                std::string::npos);
    }
  }
}

TEST_F(TestCodegenTiling, CvHostAdmissionCanRejectUnreachableDeviceModesAtCompileTime) {
  for (const bool is_batch : {false, true}) {
    for (const bool fp32_output : {false, true}) {
      std::stringstream helpers;
      codegen::AppendCvSafetyMixModeHelperDefs(helpers, is_batch);
      codegen::AppendCvUbSupportedKeyHelperDef(
          helpers, is_batch ? "false" : (fp32_output ? "sizeof(float) == 4" : "sizeof(uint16_t) == 4"));
      std::string source = "#include <cstdint>\n#include <initializer_list>\n" + helpers.str() + R"(
static_assert(is_cv_ub_supported_key(1), "Basic UB");
static_assert(is_cv_ub_supported_key(2), "Tensor UB");
static_assert(is_cv_ub_supported_key(0x20001), "Basic B-full-load UB");
static_assert(!is_cv_ub_supported_key(257), "IterBatch uses Common");
static_assert(!is_cv_ub_supported_key(1282), "BroadcastBatch uses Common");
static_assert(!is_cv_ub_supported_key(2097409), "IterBatch Fixpipe uses Common");
static_assert(!is_cv_ub_supported_key(8193), "K=0 uses Common");
static_assert(is_cv_safety_fusion_mode(1) == 0, "ordinary Common");
static_assert(is_cv_safety_fusion_mode(8193) == 2, "AIV-only Common");
int main() {
  for (const int64_t trans : {0, 16, 64, 80}) {
    if (!is_cv_ub_supported_key(1 + trans) || !is_cv_ub_supported_key(2 + trans)) { return 1; }
    if (is_cv_ub_supported_key(257 + trans) || is_cv_ub_supported_key(1282 + trans)) { return 2; }
    if (is_cv_safety_fusion_mode(1282 + trans) != 0) { return 3; }
  }
)";
      if (is_batch) {
        source += "static_assert(is_cv_safety_fusion_mode(2097409) == 1, \"IterBatch MIX\");\n";
        source += "static_assert(is_cv_safety_fusion_mode(513) == 2, \"ToMul AIV\");\n";
      } else {
        source += "static_assert(is_cv_safety_fusion_mode(2097154) == 1, \"Tensor Fixpipe MIX\");\n";
      }
      source += std::string("static_assert(is_cv_ub_supported_key(0x20002) == ") +
                ((!is_batch && fp32_output) ? "true" : "false") + ", \"dtype-aware Tensor B-full-load\");\n";
      source += "return 0;\n}\n";
      ASSERT_TRUE(CompileAndRunCode(source));
    }
  }
}

TEST_F(TestCodegenTiling, GeCvDynamicKernelSpecializesOnlyHostReachableModes) {
  for (const bool is_batch : {false, true}) {
    for (const bool is_dynamic : {false, true}) {
      SCOPED_TRACE(is_batch);
      SCOPED_TRACE(is_dynamic);
      auto graph = is_batch ? ascir::ShareGraph::LoadBatchMatmulElewiseBrcFusedGraph(is_dynamic)
                            : ascir::ShareGraph::LoadMatmulElewiseBrcFusedGraph(is_dynamic);
      optimize::Optimizer optimizer(optimize::OptimizerOptions{});
      ascir::FusedScheduledResult fused;
      ASSERT_EQ(optimizer.Optimize(graph, fused), af::SUCCESS);
      codegen::Codegen codegen(codegen::CodegenOptions{});
      std::string kernel;
      ASSERT_EQ(codegen.GenerateKernel(fused, kernel), af::SUCCESS);
      if (is_dynamic) {
        EXPECT_NE(kernel.find("#define CV_TENSOR_API_SUPPORTED"), std::string::npos);
        EXPECT_NE(kernel.find("#define CV_AVOID_TENSOR_API 0"), std::string::npos);
        EXPECT_NE(kernel.find("static inline __aicore__ constexpr bool is_cv_ub_supported_key"), std::string::npos);
        EXPECT_NE(kernel.find("constexpr int MIX_MODE = is_cv_safety_fusion_mode(cv_cube_tiling_key)"),
                  std::string::npos);
        EXPECT_NE(kernel.find("if constexpr (is_cv_ub_supported_key(cv_cube_tiling_key))"), std::string::npos);
        EXPECT_NE(kernel.find("if constexpr (MIX_MODE == 1)"), std::string::npos);
      } else {
        EXPECT_EQ(kernel.find("#define CV_TENSOR_API_SUPPORTED"), std::string::npos);
        EXPECT_EQ(kernel.find("constexpr int MIX_MODE ="), std::string::npos);
        EXPECT_EQ(kernel.find("if constexpr (is_cv_ub_supported_key(cv_cube_tiling_key))"), std::string::npos);
      }
    }
  }
}

TEST_F(TestCodegenTiling, CvUbAdmissionUsesCubeOutputByteSize) {
  std::stringstream source;
  source << "#include <cstdint>\n";
  for (const std::string output_type : {"float", "int32_t", "uint32_t", "uint16_t"}) {
    source << "namespace output_" << output_type << " {\n";
    codegen::AppendCvUbSupportedKeyHelperDef(source, "sizeof(" + output_type + ") == sizeof(float)");
    source << "static_assert(is_cv_ub_supported_key(0x20002) == (sizeof(" << output_type
           << ") == sizeof(float)), \"match host output-size rule\");\n}\n";
  }
  source << "int main() { return 0; }\n";
  ASSERT_TRUE(CompileAndRunCode(source.str()));
}

TEST_F(TestCodegenTiling, CvTransposePruningKeepsCanonicalZerosAndLegacyPlatforms) {
  for (const bool tensor_supported : {false, true}) {
    for (const bool avoid_tensor_api : {false, true}) {
      for (const bool a_trans : {false, true}) {
        for (const bool b_trans : {false, true}) {
          SCOPED_TRACE(::testing::Message() << "tensor_supported=" << tensor_supported << ", avoid_tensor_api="
                                            << avoid_tensor_api << ", a_trans=" << a_trans << ", b_trans=" << b_trans);
          std::stringstream source;
          source << "#define MAT_MUL_NO_TRANS 0\n#define MAT_MUL_TRANS 1\n"
                 << "#define __FIXED_POINT_ONLY_CUBE_TO_L0C__ " << (tensor_supported ? 0 : 1) << "\n";
          ascgen_utils::MatMulAttr attr;
          attr.offset_x = avoid_tensor_api ? ascgen_utils::kAvoidTensorApiOffset : 0;
          attr.transpose_x1 = a_trans;
          attr.transpose_x2 = b_trans;
          std::stringstream mm_defs;
          codegen::AppendCvPlatformSelectionDefs(mm_defs, {}, attr);
          std::swap(attr.transpose_x1, attr.adj_x1);
          std::swap(attr.transpose_x2, attr.adj_x2);
          attr.is_batch = true;
          std::stringstream bmm_defs;
          codegen::AppendCvPlatformSelectionDefs(bmm_defs, {}, attr);
          EXPECT_EQ(mm_defs.str(), bmm_defs.str());
          source << mm_defs.str();
          const bool full_registration = !tensor_supported || avoid_tensor_api;
          source << "static_assert(CV_USE_TENSOR_API == " << !full_registration
                 << ", \"native tensor API selection\");\n"
                 << "static_assert(CV_TRANSPOSE_SUPPORTED(0, 0), \"native normalization remains reachable\");\n"
                 << "static_assert(CV_TRANSPOSE_SUPPORTED(1, 0) == " << (full_registration || a_trans)
                 << ", \"A transpose admission\");\n"
                 << "static_assert(CV_TRANSPOSE_SUPPORTED(0, 1) == " << (full_registration || b_trans)
                 << ", \"B transpose admission\");\n"
                 << "constexpr int a_choices[] = {CV_A_TRANS_CHOICES};\n"
                 << "constexpr int b_choices[] = {CV_B_TRANS_CHOICES};\n"
                 << "static_assert(sizeof(a_choices) / sizeof(int) == " << ((full_registration || a_trans) ? 2 : 1)
                 << ", \"A registration matches dispatcher\");\n"
                 << "static_assert(sizeof(b_choices) / sizeof(int) == " << ((full_registration || b_trans) ? 2 : 1)
                 << ", \"B registration matches dispatcher\");\n"
                 << "int main() { return 0; }\n";
          ASSERT_TRUE(CompileAndRunCode(source.str()));
        }
      }
    }
  }
}

TEST_F(TestCodegenTiling, CvTensorApiDynamicRegistrationsMatchInductor) {
  for (const auto *header : {"mat_mul_tiling_key_dynamic.h", "batch_mat_mul_v3_tiling_key_dynamic.h"}) {
    const auto &api = codegen::AscendCApiRegistry::GetInstance().GetFileContent(header);
    const auto begin = api.find("ASCENDC_TPL_SEL(");
    ASSERT_NE(begin, std::string::npos) << header;
    const auto registrations = api.substr(begin);
    for (const auto *mode : {"CV_UB_FUSION", "CV_SAFETY_FUSION"}) {
      std::stringstream source;
      codegen::AppendCvPlatformSelectionDefs(source, {}, {});
      // Compare the expanded selections, including kernel types and tiling structures.
      source << "#include <string_view>\n#define " << mode << "\n"
             << "#define STRINGIFY_SELECTION(...) #__VA_ARGS__\n"
             << "#define ASCENDC_TPL_SEL(...) STRINGIFY_SELECTION(__VA_ARGS__)\n"
             << "constexpr std::string_view ge = " << registrations << "\n"
             << "#define INDUCTOR_CV_FUSION\n"
             << "constexpr std::string_view inductor = " << registrations << "\n"
             << "static_assert(!ge.empty() && ge == inductor);\n"
             << "int main() { return 0; }\n";
      EXPECT_TRUE(CompileAndRunCode(source.str())) << header << " " << mode;
    }
  }
}

TEST_F(TestCodegenTiling, CubeCommonWorkspaceOffsetExcludesSystemReserveOnlyForMatmul) {
  const std::string stub = R"(
#include <cstdint>
#include <initializer_list>
#define OP_LOGI(...)
struct ResLimit { uint32_t aiv_num; uint32_t ub_size; };
struct TilingData { uint64_t user_workspace; } TilingDataValue;
int tiling_status = 0;
bool workspace_valid = true;
int workspace_queries = 0;
int AutofuseTilingWithConfig(char *, TilingData *tiling, uint64_t *workspace,
                            uint32_t *block_dim, ResLimit *limit) {
  *workspace = tiling->user_workspace + 16ULL * 1024 * 1024;
  *block_dim = limit->aiv_num;
  return tiling_status;
}
bool GetWorkspaceSize(const TilingData &tiling, uint64_t &workspace) {
  ++workspace_queries;
  workspace = tiling.user_workspace;
  return workspace_valid;
}
)";
  auto conv = this->GenTilingDataBlockDimAndWss();
  const std::string name = "GenTilingDataValueBlockDimAndWss";
  const auto pos = conv.find(name);
  ASSERT_NE(pos, std::string::npos);
  conv.replace(pos, name.size(), "QueryConvWorkspace");
  const std::string main = R"(
int main() {
  uint64_t workspace = 0;
  uint32_t block_dim = 0;
  for (uint64_t user_workspace : {0ULL, 33024ULL, 0x120000000ULL}) {
    TilingDataValue.user_workspace = user_workspace;
    workspace_queries = 0;
    if (QueryConvWorkspace(nullptr, 56, 256 * 1024, &workspace, &block_dim) != 0 ||
        workspace != user_workspace + 16ULL * 1024 * 1024 || workspace_queries != 0) { return 1; }
    if (GenTilingDataValueBlockDimAndWss(nullptr, 56, 256 * 1024, &workspace, &block_dim) != 0 ||
        workspace != user_workspace || block_dim != 56 || workspace_queries != 1) { return 2; }
  }
  tiling_status = -1;
  if (GenTilingDataValueBlockDimAndWss(nullptr, 56, 256 * 1024, &workspace, &block_dim) != -1) { return 3; }
  tiling_status = 0;
  workspace_valid = false;
  return GenTilingDataValueBlockDimAndWss(nullptr, 56, 256 * 1024, &workspace, &block_dim) == -1 ? 0 : 4;
}
)";
  auto pattern = (std::filesystem::temp_directory_path() / "cv_workspace_XXXXXX").string();
  const auto directory = mkdtemp(pattern.data());
  ASSERT_NE(directory, nullptr);
  const std::string source = std::string(directory) + "/workspace.cpp";
  const std::string binary = std::string(directory) + "/workspace";
  std::ofstream(source) << stub << conv << this->GenTilingDataBlockDimAndWss(true) << main;
  const auto compiler = fork();
  ASSERT_GE(compiler, 0);
  if (compiler == 0) {
    execlp("g++", "g++", "-std=c++17", source.c_str(), "-o", binary.c_str(), nullptr);
    _exit(127);
  }
  int status = 0;
  ASSERT_EQ(waitpid(compiler, &status, 0), compiler);
  ASSERT_TRUE(WIFEXITED(status));
  ASSERT_EQ(WEXITSTATUS(status), 0);
  const auto runner = fork();
  ASSERT_GE(runner, 0);
  if (runner == 0) {
    execl(binary.c_str(), binary.c_str(), nullptr);
    _exit(127);
  }
  ASSERT_EQ(waitpid(runner, &status, 0), runner);
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0);
  std::filesystem::remove_all(directory);
}

TEST_F(TestCodegenTiling, CodegenGenerateForInductorCvFusionShouldFallbackToSafetyWhenUbCasesFail) {
  auto graph = ascir::ShareGraph::LoadMatmulElewiseBrcFusedGraph();
  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  ascir::FusedScheduledResult fused_schedule_result;
  ASSERT_EQ(optimizer.Optimize(graph, fused_schedule_result), af::SUCCESS);
  ASSERT_TRUE(ascgen_utils::IsCubeFusedScheduled(fused_schedule_result));
  codegen::Codegen codegen(codegen::CodegenOptions{});
  codegen::CodegenResult result;

  ASSERT_EQ(codegen.GenerateForInductor(fused_schedule_result, result), af::SUCCESS);

  // FP32 B-full-load can use the Tensor CV epilogue; failed UB cases still fall back to Common.
  EXPECT_NE(result.tiling.find("key == 0x20002"), std::string::npos);
  EXPECT_EQ(result.tiling.find("if (!optiling::GetTiling(tiling->tiling_data, 1)) {\n      return -1;"),
            std::string::npos);
  const std::string tiling_entry =
      result.tiling.find("if (!optiling::GetTilingCore(tiling->tiling_data, 1)) {") != std::string::npos
          ? "GetTilingCore"
          : "GetTiling";
  const size_t ub_case1_fail_pos = result.tiling.find("if (!optiling::" + tiling_entry + "(tiling->tiling_data, 1)) {");
  ASSERT_NE(ub_case1_fail_pos, std::string::npos);
  const size_t ub_case1_else_pos = result.tiling.find("    } else {", ub_case1_fail_pos);
  ASSERT_NE(ub_case1_else_pos, std::string::npos);
  const std::string ub_case1_fail_body = result.tiling.substr(ub_case1_fail_pos, ub_case1_else_pos - ub_case1_fail_pos);
  EXPECT_NE(ub_case1_fail_body.find("set_g_basen_basem_align(1);"), std::string::npos);
  EXPECT_NE(ub_case1_fail_body.find("for (size_t i = 2U;"), std::string::npos);
  EXPECT_NE(ub_case1_fail_body.find("tiling->cv_tiling_data.fusion_mode = 1;"), std::string::npos);
  EXPECT_NE(ub_case1_fail_body.find("tiling->cv_tiling_data.ub_mode = 0;"), std::string::npos);
  EXPECT_NE(ub_case1_fail_body.find("return 0;"), std::string::npos);
}

TEST_F(TestCodegenTiling, CodegenGenerateForInductorCvFusionLaunchDecoupleControlsKernelForm) {
  auto graph = ascir::ShareGraph::LoadMatmulElewiseBrcFusedGraph();
  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  ascir::FusedScheduledResult fused_schedule_result;
  ASSERT_EQ(optimizer.Optimize(graph, fused_schedule_result), af::SUCCESS);
  ASSERT_TRUE(ascgen_utils::IsCubeFusedScheduled(fused_schedule_result));
  codegen::Codegen codegen(codegen::CodegenOptions{});

  // 缺省（launch_decouple=false）：legacy 形态——<<< 启动点在，无分派入口/AIV split
  // 标记/死分支裁剪宏标记/GetDynamicUbSize 导出（与老前端 codegen() 入口生成物一致）。
  codegen::CodegenResult result;
  ASSERT_EQ(codegen.GenerateForInductor(fused_schedule_result, result), af::SUCCESS);
  EXPECT_NE(result.kernel.find("<<<"), std::string::npos);
  EXPECT_EQ(result.kernel.find("#ifndef AF_AIV_UNIT"), std::string::npos);
  EXPECT_EQ(result.kernel.find("_op_kernel_aiv.cpp"), std::string::npos);
  EXPECT_EQ(result.tiling.find("GetDynamicUbSize"), std::string::npos);

  // launch_decouple=true：rtLaunch 形态——<<< 退出，extern "C" 分派入口 + AIV split
  // 标记 + 裁剪宏标记 + GetDynamicUbSize 导出（codegen_bin 入口契约）。
  codegen::CodegenResult rt_result;
  ASSERT_EQ(codegen.GenerateForInductor(fused_schedule_result, rt_result, true), af::SUCCESS);
  EXPECT_EQ(rt_result.kernel.find("<<<"), std::string::npos);
  EXPECT_NE(rt_result.kernel.find("#ifndef AF_AIV_UNIT"), std::string::npos);
  EXPECT_NE(rt_result.kernel.find("_op_kernel_aiv.cpp"), std::string::npos);
  EXPECT_NE(rt_result.kernel.find("extern \"C\" __global__ __aicore__ void"), std::string::npos);
  EXPECT_NE(rt_result.tiling.find("GetDynamicUbSize"), std::string::npos);

  // mode 运行时化（GenCubeTilingFuncCall/InitCVFusionAddr/GenCubeCommonTiling 的 flag 形参）：
  // legacy 为 constexpr 模板形态 + TILING_DATA_T 类型实参；rtLaunch 为运行时 if 读 tiling
  // 字段 + CVAutofuseTilingData 统一类型实参。
  EXPECT_NE(result.kernel.find("if constexpr (UB_MODE == 0)"), std::string::npos);
  EXPECT_EQ(result.kernel.find("if (t.cv_tiling_data.ub_mode == 0)"), std::string::npos);
  EXPECT_NE(result.kernel.find("mat_mul_v3_fusion<TILING_DATA_T"), std::string::npos);
  EXPECT_EQ(result.kernel.find("mat_mul_v3_fusion<CVAutofuseTilingData"), std::string::npos);

  EXPECT_NE(rt_result.kernel.find("if (t.cv_tiling_data.ub_mode == 0)"), std::string::npos);
  EXPECT_EQ(rt_result.kernel.find("if constexpr (UB_MODE == 0)"), std::string::npos);
  EXPECT_NE(rt_result.kernel.find("mat_mul_v3_fusion<CVAutofuseTilingData"), std::string::npos);
  EXPECT_EQ(rt_result.kernel.find("mat_mul_v3_fusion<TILING_DATA_T"), std::string::npos);

  // 强回归守卫：rtLaunch（7 参模板）作用域内不存在 TILING_DATA_T 这个名字——任何
  // 残留发射点（如 kCommon 兜底组 cube 调用的静态形态 mat_mul_v3<TILING_DATA_T）都会
  // 在真机编译期报 use of undeclared identifier 'TILING_DATA_T'。宏名
  // INDUCTOR_TILING_DATA 不含该子串（DATA 后无 _T），断言无误伤。
  EXPECT_EQ(rt_result.kernel.find("TILING_DATA_T"), std::string::npos);
  // kCommon 兜底组（CV 必有）的 cube 调用同样统一 CVAutofuseTilingData 类型实参。
  EXPECT_NE(rt_result.kernel.find("mat_mul_v3<CVAutofuseTilingData"), std::string::npos);

  // 模板参数运行时化：legacy 11 参（TILING_DATA_T + FUSION_MODE/UB_MODE/MIX_MODE），
  // rtLaunch 7 参（mode 三元组与类型参数全部退出）。
  EXPECT_NE(result.kernel.find("typename TILING_DATA_T"), std::string::npos);
  EXPECT_NE(result.kernel.find("int8_t FUSION_MODE"), std::string::npos);
  EXPECT_NE(result.kernel.find("int8_t UB_MODE"), std::string::npos);
  EXPECT_NE(result.kernel.find("int8_t MIX_MODE"), std::string::npos);
  EXPECT_EQ(rt_result.kernel.find("typename TILING_DATA_T"), std::string::npos);
  EXPECT_EQ(rt_result.kernel.find("int8_t FUSION_MODE"), std::string::npos);
  EXPECT_EQ(rt_result.kernel.find("int8_t UB_MODE"), std::string::npos);
  EXPECT_EQ(rt_result.kernel.find("int8_t MIX_MODE"), std::string::npos);
  EXPECT_EQ(rt_result.kernel.find("if constexpr (MIX_MODE"), std::string::npos);
  EXPECT_NE(rt_result.kernel.find("if (cv_tiling_data.mix_mode == 1)"), std::string::npos);
}

// PGO 开启时 CV 融合图必须保持 rtLaunch 形态，禁止任何静默降级 legacy：tiling 侧对
// CV 图局部关闭 PGO（不产 PgoRunner/PgoDeviceSource/实测 TopN），PgoDeviceSource 只在
// 静态非 CV 图产生、与 rtLaunch 的 AIV split marker 作用域不相交，PGO 开启与否不得
// 影响 launch_decouple 传参。重新引入降级守卫会使本用例挂载。
TEST_F(TestCodegenTiling, CodegenGenerateForInductorPgoKeepsCvFusionRtLaunchForm) {
  ScopedAutofusePgoFlag pgo_flag(true);
  auto graph = ascir::ShareGraph::LoadMatmulElewiseBrcFusedGraph();
  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  ascir::FusedScheduledResult fused_schedule_result;
  ASSERT_EQ(optimizer.Optimize(graph, fused_schedule_result), af::SUCCESS);
  ASSERT_TRUE(ascgen_utils::IsCubeFusedScheduled(fused_schedule_result));
  codegen::Codegen codegen(codegen::CodegenOptions{});

  codegen::CodegenResult rt_result;
  ASSERT_EQ(codegen.GenerateForInductor(fused_schedule_result, rt_result, true), af::SUCCESS);

  // rtLaunch 形态契约保持：<<< 退出，extern "C" 分派入口 + AIV split 标记 + 裁剪宏标记。
  EXPECT_EQ(rt_result.kernel.find("<<<"), std::string::npos);
  EXPECT_NE(rt_result.kernel.find("#ifndef AF_AIV_UNIT"), std::string::npos);
  EXPECT_NE(rt_result.kernel.find("_op_kernel_aiv.cpp"), std::string::npos);
  EXPECT_NE(rt_result.kernel.find("extern \"C\" __global__ __aicore__ void"), std::string::npos);
  EXPECT_NE(rt_result.tiling.find("GetDynamicUbSize"), std::string::npos);

  // CV 图不产 PGO 实测链工件：无 PgoRunner/PgoDeviceSource/实测 TopN 入口。
  EXPECT_EQ(rt_result.tiling.find("AUTOFUSE_SPLIT_FILE_BEGIN: PgoRunner"), std::string::npos);
  EXPECT_EQ(rt_result.tiling.find("AUTOFUSE_SPLIT_FILE_BEGIN: PgoDeviceSource"), std::string::npos);
  EXPECT_EQ(rt_result.tiling.find("GenerateMeasuredTopnSolutions"), std::string::npos);
}

TEST_F(TestCodegenTiling, CodegenGenerateShouldNotEmitSplitMarkers) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")});
  codegen::Codegen codegen(codegen::CodegenOptions{});
  codegen::CodegenResult result;

  ASSERT_EQ(codegen.Generate(fused_schedule_result, result), af::SUCCESS);

  EXPECT_EQ(result.tiling.find("AUTOFUSE_SPLIT_FILE_BEGIN"), std::string::npos);
  EXPECT_EQ(result.tiling.find("AUTOFUSE_SPLIT_FILE_END"), std::string::npos);
  EXPECT_EQ(result.tiling.find("#include \"autofuse_tiling_func_base.h\""), std::string::npos);
  EXPECT_EQ(result.tiling.find("#include \"autofuse_tiling_func_solver.h\""), std::string::npos);
}

TEST_F(TestCodegenTiling, TilingLibGenerateForInductorShouldNotEmitSplitMarkers) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")});
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);

  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  for (const auto &[key, content] : tiling_files) {
    EXPECT_EQ(content.find("AUTOFUSE_SPLIT_FILE_BEGIN"), std::string::npos) << key;
    EXPECT_EQ(content.find("AUTOFUSE_SPLIT_FILE_END"), std::string::npos) << key;
  }
}

TEST_F(TestCodegenTiling, TransposeApiCallGetTransposeTypeInvalid) {
  af::AscGraph graph("test_graph");
  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");
  auto s2 = graph.CreateSizeVar("s2");
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);

  af::ascir_op::Data x("x", graph);
  af::ascir_op::Data y("y", graph);
  auto node0 = graph.FindNode("x");
  auto node1 = graph.FindNode("y");
  af::AscTensor input_tensor = node0->outputs[0];
  af::AscTensor out_tensor = node1->outputs[0];

  input_tensor.attr.vectorized_axis = {z0.id, z1.id, z2.id};
  out_tensor.attr.vectorized_axis = {z0.id, z1.id, z2.id};

  std::string dtype_name;
  codegen::Tensor::DtypeName(input_tensor.attr.dtype, dtype_name);
  codegen::Tensor input(input_tensor, dtype_name);
  codegen::Tensor output(out_tensor, dtype_name);

  codegen::TransposeApiCall call("Transpose");
  AutoFuseTransposeType transpose_type;
  call.CodeGenGetTransposeType(input, output, transpose_type);
  EXPECT_EQ(transpose_type, AutoFuseTransposeType::TRANSPOSE_INVALID);
}

TEST_F(TestCodegenTiling, CacheExecutionHostOnlyAndDeviceHostUseTheSameBroadcastGraph) {
  af::AscGraph graph("cache_execution_broadcast");
  CreateMatmulElemwiseGraph(graph, true);
  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  ascir::FusedScheduledResult scheduled;
  ASSERT_EQ(optimizer.Optimize(graph, scheduled), af::SUCCESS);
  codegen::Codegen codegen(codegen::CodegenOptions{});

  // A standalone host entry remains supported, with no inferred cache record.
  std::map<std::string, std::string> host_only;
  ASSERT_EQ(codegen.GenerateTiling(scheduled, {}, "", "0", host_only), af::SUCCESS);
  ASSERT_FALSE(host_only.empty());
  for (const auto &results : scheduled.node_idx_to_scheduled_results) {
    for (const auto &result : results) {
      for (const auto &group : result.schedule_groups) {
        for (const auto &impl : group.impl_graphs) {
          auto space = std::make_shared<att::TuningSpace>();
          att::AscendGraphParser parser(space);
          ASSERT_EQ(parser.GraphParser(impl), af::SUCCESS);
          att::ExeTimePassManager manager(space);
          for (const auto &node : space->node_infos) {
            EXPECT_TRUE(node.cache_executions.empty());
            att::Expr base = af::Symbol(1U);
            for (const auto *axis : node.loop_axes) {
              base = base * axis->repeat;
            }
            EXPECT_EQ(manager.UpdateNodeExeTime(node, base).GetTernaryOpStr(), att::Str(base));
          }
        }
      }
    }
  }

  // The same graph instance now goes through actual API/kernel generation, then
  // the actual parser and execution-count pass. Do not inject cache metadata.
  std::string kernel;
  ASSERT_EQ(codegen.GenerateKernel(scheduled, kernel), af::SUCCESS);
  size_t guarded = 0U;
  size_t unguarded = 0U;
  for (const auto &results : scheduled.node_idx_to_scheduled_results) {
    for (const auto &result : results) {
      for (const auto &group : result.schedule_groups) {
        for (const auto &impl : group.impl_graphs) {
          auto space = std::make_shared<att::TuningSpace>();
          att::AscendGraphParser parser(space);
          ASSERT_EQ(parser.GraphParser(impl), af::SUCCESS);
          att::ExeTimePassManager manager(space);
          for (const auto &node : space->node_infos) {
            if (node.cache_executions.empty()) {
              continue;
            }
            const auto mode = node.cache_executions.front().mode;
            if (mode == ascir_param::CacheExecutionMode::kUnknown) {
              continue;
            }
            const auto params = ascir_param::GetAscirNodeParams(node.node_ptr);
            ASSERT_NE(params, nullptr);
            EXPECT_EQ(mode, params->cache_executions.front().mode);
            att::Expr base = af::Symbol(1U);
            for (const auto *axis : node.loop_axes) {
              base = base * axis->repeat;
            }
            const auto actual = manager.UpdateNodeExeTime(node, base).GetTernaryOpStr();
            if (mode == ascir_param::CacheExecutionMode::kNoGuard) {
              ++unguarded;
              EXPECT_EQ(actual, att::Str(base));
            } else if (mode == ascir_param::CacheExecutionMode::kFusedBroadcast) {
              ++guarded;
            } else if (mode == ascir_param::CacheExecutionMode::kOriginBroadcast) {
              ++guarded;
              // Origin guard re-executes only on the first iteration of its loop.
              const auto &loop_extent = node.cache_executions.front().guard.loop_extent;
              ASSERT_TRUE(loop_extent.IsValid());
              EXPECT_EQ(actual, att::Str((base / loop_extent).Simplify()));
            }
          }
        }
      }
    }
  }
  EXPECT_GT(guarded, 0U);
  EXPECT_GT(unguarded, 0U);
  EXPECT_NE(kernel.find("if (enable_cache_fused_brc_axis)"), std::string::npos);
  std::map<std::string, std::string> host_after_device;
  EXPECT_EQ(codegen.GenerateTiling(scheduled, {}, "", "0", host_after_device), af::SUCCESS);
}

namespace {
ascir::FusedScheduledResult MakeCacheExecutionBrcSchedule(af::AscGraph &graph, int reduce) {
  if (reduce) {
    if (reduce == 2) {
      att::BrcBufBeforeAutoFuse2(graph);
    } else {
      att::BrcBufBeforeAutoFuse1(graph);
    }
    optimize::AscGraphInfoComplete::CompleteApiInfo(graph);
    att::BrcBufAfterScheduler1(graph);
    att::BrcBufAfterQueBufAlloc1(graph);
    graph.FindNode("sum")->attr.tmp_buffers = {{{af::Symbol(8192), -1}, af::MemAttr(), 5},
                                               {{af::Symbol(8192), 0}, af::MemAttr(), 6}};
  } else {
    att::BrcBufBeforeAutoFuse3(graph);
    optimize::AscGraphInfoComplete::CompleteApiInfo(graph);
    att::BrcBufAfterScheduler3(graph);
    att::BrcBufAfterQueBufAlloc3(graph);
  }
  dynamic_cast<af::ascir_op::Data::AscDataIrAttrDef &>(*graph.FindNode("input_data")->attr.ir_attr).SetIndex(0);
  dynamic_cast<af::ascir_op::Output::AscOutputIrAttrDef &>(*graph.FindNode("output_data")->attr.ir_attr).SetIndex(0);
  int64_t tensor_id = 0;
  for (const auto &node : graph.GetAllNodes()) {
    for (auto &output : node->outputs()) {
      output->attr.mem.tensor_id = tensor_id;
      output->attr.mem.reuse_id = tensor_id++;
      output->attr.opt.ref_tensor = af::kIdNone;
    }
  }
  att::GraphConstructUtils::UpdateGraphVectorizedStride(graph);
  ascir::FusedScheduledResult scheduled;
  scheduled.fused_graph_name = af::AscendString(graph.GetName().c_str());
  scheduled.input_nodes.push_back(graph.FindNode("input_data"));
  scheduled.output_nodes.push_back(graph.FindNode("output_data"));
  ascir::ScheduledResult result;
  result.schedule_groups.resize(1);
  result.schedule_groups[0].impl_graphs.emplace_back(graph);
  scheduled.node_idx_to_scheduled_results.push_back({result});
  return scheduled;
}
}  // namespace

TEST_F(TestCodegenTiling, CacheExecutionCountsActualDoubleTilePeriod) {
  af::AscGraph graph("cache_execution_double_tile");
  const auto scheduled = MakeCacheExecutionBrcSchedule(graph, true);
  codegen::Codegen codegen(codegen::CodegenOptions{});
  std::string kernel;
  ASSERT_EQ(codegen.GenerateKernel(scheduled, kernel), af::SUCCESS);
  auto space = std::make_shared<att::TuningSpace>();
  att::AscendGraphParser parser(space);
  ASSERT_EQ(parser.GraphParser(graph), af::SUCCESS);
  att::ExeTimePassManager manager(space);
  bool checked = false;
  size_t unguarded = 0U;
  for (const auto &node : space->node_infos) {
    att::Expr base = af::Symbol(1U);
    for (const auto *axis : node.loop_axes) {
      base = base * axis->repeat;
    }
    const auto actual = manager.UpdateNodeExeTime(node, base).GetTernaryOpStr();
    if (node.name == "cast0") {
      EXPECT_EQ(node.cache_executions.front().mode, ascir_param::CacheExecutionMode::kReduceDoubleTile);
      // R refreshes at i==0 and at every emitted period. In particular it can
      // execute more than once when z1T has more iterations than z2T.
      for (const auto z1 : {64, 96}) {
        auto evaluated = manager.UpdateNodeExeTime(node, base);
        evaluated.Replace({{af::Symbol("Z0"), af::Symbol(1)},
                           {af::Symbol("Z1"), af::Symbol(z1)},
                           {af::Symbol("Z2"), af::Symbol(64)},
                           {af::Symbol("z1t_size"), af::Symbol(16)},
                           {af::Symbol("z2t_size"), af::Symbol(16)},
                           {af::Symbol("z0z2Tb_size"), af::Symbol(2)}});
        const auto branch = evaluated.DeepCopyIfCase();
        ASSERT_TRUE(branch->IsLeaf());
        int64_t calls = 0;
        ASSERT_TRUE(branch->GetExpr().Simplify().GetConstValue(calls));
        int64_t expected = 0;
        for (int64_t i = 0; i < z1 / 16; ++i) {
          expected += (i == 0 || i % 4 == 0) ? 2 : 0;
        }
        EXPECT_EQ(calls, expected);
      }
      checked = true;
    } else if (!node.cache_executions.empty() &&
               node.cache_executions.front().mode == ascir_param::CacheExecutionMode::kNoGuard) {
      EXPECT_EQ(actual, att::Str(base)) << node.name;
      ++unguarded;
    }
  }
  EXPECT_TRUE(checked);
  EXPECT_GT(unguarded, 0U);
  EXPECT_NE(kernel.find("if (dis_enable_cache_"), std::string::npos);
}

TEST_F(TestCodegenTiling, CacheExecutionBroadcastChainFollowsOwnGuard) {
  for (const auto condition :
       {af::ExecuteCondition::kNoCache, af::ExecuteCondition::kCacheBlockSplitOriginBroadcastAxis}) {
    SCOPED_TRACE(static_cast<uint32_t>(condition));
    af::AscGraph graph("cache_execution_broadcast_chain");
    const auto scheduled = MakeCacheExecutionBrcSchedule(graph, false);
    graph.FindNode("cast0")->attr.sched.exec_condition = condition;
    codegen::Codegen codegen(codegen::CodegenOptions{});
    std::string kernel;
    ASSERT_EQ(codegen.GenerateKernel(scheduled, kernel), af::SUCCESS);
    auto space = std::make_shared<att::TuningSpace>();
    att::AscendGraphParser parser(space);
    ASSERT_EQ(parser.GraphParser(graph), af::SUCCESS);
    att::ExeTimePassManager manager(space);
    bool checked = false;
    for (const auto &node : space->node_infos) {
      if (node.name != "cast0") {
        continue;
      }
      att::Expr base = af::Symbol(1U);
      for (const auto *axis : node.loop_axes) {
        base = base * axis->repeat;
      }
      const auto actual = manager.UpdateNodeExeTime(node, base).GetTernaryOpStr();
      if (condition == af::ExecuteCondition::kNoCache) {
        EXPECT_EQ(node.cache_executions.front().mode, ascir_param::CacheExecutionMode::kNoGuard);
        EXPECT_EQ(actual, att::Str(base));
        EXPECT_EQ(kernel.find("if (enable_cache_origin_brc_axis)"), std::string::npos);
      } else {
        EXPECT_EQ(node.cache_executions.front().mode, ascir_param::CacheExecutionMode::kOriginBroadcast);
        EXPECT_EQ(actual, "z0z2Tb_size");
        EXPECT_NE(kernel.find("if (enable_cache_origin_brc_axis)"), std::string::npos);
      }
      checked = true;
    }
    EXPECT_TRUE(checked);
  }
}

TEST_F(TestCodegenTiling, CacheExecutionCvUbModelUsesFullCallCount) {
  const auto graph = ascir::ShareGraph::LoadMatmulElewiseBrcFusedGraph();
  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  ascir::FusedScheduledResult scheduled;
  ASSERT_EQ(optimizer.Optimize(graph, scheduled), af::SUCCESS);
  ASSERT_TRUE(ascgen_utils::IsCubeFusedScheduled(scheduled));
  ASSERT_EQ(ascgen_utils::FilterCVFusionUBResult(scheduled), af::SUCCESS);
  codegen::Codegen codegen(codegen::CodegenOptions{});
  std::string kernel;
  ASSERT_EQ(codegen.GenerateKernel(scheduled, kernel), af::SUCCESS);
  // Match the static CV host entry: ATT models the vector result produced by
  // the common CV conversion, rather than raw Cube-stage placeholder Loads.
  ASSERT_EQ(ascgen_utils::CreateCVFusionResult(scheduled), af::SUCCESS);
  att::FusedParsedScheduleResult models;
  ASSERT_EQ(att::GetModelInfoMap(scheduled, {}, models), af::SUCCESS);
  size_t checked = 0U;
  size_t recorded = 0U;
  for (size_t asc_id = 0U; asc_id < scheduled.node_idx_to_scheduled_results.size(); ++asc_id) {
    const auto &results = scheduled.node_idx_to_scheduled_results[asc_id];
    for (size_t result_id = 0U; result_id < results.size(); ++result_id) {
      ASSERT_EQ(results[result_id].cube_type, ascir::CubeTemplateType::kUBFuse);
      for (size_t group_id = 0U; group_id < results[result_id].schedule_groups.size(); ++group_id) {
        const auto &graphs = results[result_id].schedule_groups[group_id].impl_graphs;
        const auto &group_models = models.at(asc_id).at(result_id).groups_tiling_model_info.at(group_id);
        ASSERT_EQ(graphs.size(), group_models.size());
        for (size_t impl_id = 0U; impl_id < graphs.size(); ++impl_id) {
          auto space = std::make_shared<att::TuningSpace>();
          att::AscendGraphParser parser(space);
          ASSERT_EQ(parser.GraphParser(graphs[impl_id]), af::SUCCESS);
          const auto &counts = group_models[impl_id].ternary_op_map;
          for (const auto &node : space->node_infos) {
            const auto key = af::Symbol((att::SanitizeNodeName(node.name) + "_exe_time").c_str());
            const auto count = counts.find(key);
            if (count == counts.end()) {
              continue;
            }
            att::Expr base = af::Symbol(1U);
            for (const auto *axis : node.loop_axes) {
              base = base * axis->repeat;
            }
            EXPECT_EQ(count->second.GetTernaryOpStr(), att::Str(base)) << node.name;
            EXPECT_TRUE(node.cache_executions.empty() ||
                        node.cache_executions.front().mode != ascir_param::CacheExecutionMode::kReduceDoubleTile);
            if (!node.cache_executions.empty() &&
                node.cache_executions.front().mode == ascir_param::CacheExecutionMode::kNoGuard) {
              ++recorded;
            }
            ++checked;
          }
        }
      }
    }
  }
  EXPECT_GT(checked, 0U);
  EXPECT_GT(recorded, 0U);
  EXPECT_EQ(kernel.find("if (enable_cache_origin_brc_axis)"), std::string::npos);
  EXPECT_EQ(kernel.find("if (enable_cache_fused_brc_axis)"), std::string::npos);
}

TEST_F(TestCodegenTiling, CacheExecutionDoubleTileUsesEmittedControlCondition) {
  af::AscGraph graph("double_tile_control");
  const auto scheduled = MakeCacheExecutionBrcSchedule(graph, 2);
  const std::vector<std::pair<af::Expression, af::Expression>> values = {
      {af::Symbol("Z0"), af::Symbol(1)},        {af::Symbol("Z1"), af::Symbol(64)},
      {af::Symbol("Z2"), af::Symbol(64)},       {af::Symbol("z1t_size"), af::Symbol(16)},
      {af::Symbol("z2t_size"), af::Symbol(16)}, {af::Symbol("z0z2Tb_size"), af::Symbol(1)}};
  codegen::Codegen codegen(codegen::CodegenOptions{});
  std::string kernel;
  ASSERT_EQ(codegen.GenerateKernel(scheduled, kernel), af::SUCCESS);
  EXPECT_NE(kernel.find("if (dis_enable_cache_a || control_dis_enable_cache_a)"), std::string::npos);
  auto space = std::make_shared<att::TuningSpace>();
  att::AscendGraphParser parser(space);
  ASSERT_EQ(parser.GraphParser(graph), af::SUCCESS);
  att::ExeTimePassManager manager(space);
  bool checked = false;
  for (const auto &node : space->node_infos) {
    if (node.name == "cast0") {
      // The emitted control condition is true for all four z1T iterations.
      att::Expr base = af::Symbol(1U);
      for (const auto *axis : node.loop_axes) {
        base = base * axis->repeat;
      }
      auto count = manager.UpdateNodeExeTime(node, base);
      count.Replace(values);
      auto branch = count.DeepCopyIfCase();
      while (!branch->IsLeaf()) {
        int64_t left = 0, right = 0;
        ASSERT_TRUE(branch->GetCondLeft().Simplify().GetConstValue(left));
        double real_right = 0.0;
        if (!branch->GetCondRight().Simplify().GetConstValue(right)) {
          ASSERT_TRUE(branch->GetCondRight().Simplify().GetConstValue(real_right));
          right = static_cast<int64_t>(real_right);
        }
        ASSERT_EQ(branch->GetCondType(), att::CondType::K_EQ);
        branch = left == right ? branch->GetChoiceA() : branch->GetChoiceB();
      }
      int64_t actual = 0;
      ASSERT_TRUE(branch->GetExpr().Simplify().GetConstValue(actual));
      EXPECT_EQ(actual, 4);
      checked = true;
    }
  }
  EXPECT_TRUE(checked);
}

TEST_F(TestCodegenTiling, CodegenViaMlirDisabledOrCubeFusionFallsBackToLegacyByteIdentical) {
  auto graph = ascir::ShareGraph::LoadMatmulElewiseBrcFusedGraph();
  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  ascir::FusedScheduledResult fused_schedule_result;
  ASSERT_EQ(optimizer.Optimize(graph, fused_schedule_result), 0);
  ASSERT_TRUE(ascgen_utils::IsCubeFusedScheduled(fused_schedule_result));

  codegen::Codegen legacy_codegen(codegen::CodegenOptions{});
  codegen::CodegenResult legacy_result;
  ASSERT_EQ(legacy_codegen.GenerateForInductor(fused_schedule_result, legacy_result), af::SUCCESS);

  ScopedMlirCodegenEnv scoped_mlir_env;
  codegen::CodegenOptions mlir_options;
  mlir_options.soc_version = "Ascend910B1";
  codegen::Codegen mlir_codegen(mlir_options);
  codegen::CodegenResult mlir_result;
  ASSERT_EQ(mlir_codegen.GenerateForInductor(fused_schedule_result, mlir_result), af::SUCCESS);

  EXPECT_EQ(mlir_result.kernel, legacy_result.kernel);
  EXPECT_EQ(mlir_result.tiling, legacy_result.tiling);
  EXPECT_EQ(mlir_result.tiling_data, legacy_result.tiling_data);
  // proto/infer_shape are written by neither path, so comparing them proves nothing.
}

TEST_F(TestCodegenTiling, CodegenViaMlirConfigUnsetFallsBackToLegacyByteIdentical) {
  // The MLIR codegen config deliberately remains unset here: even a non-Cube,
  // MLIR-eligible plan must fall back to the legacy path byte-for-byte when
  // the configuration is none, since ReadMlirCodegenOptions gates CodegenViaMlir.
  auto fused_schedule_result =
      this->GenSingleDynamicPlanFusedScheduleResult({af::Symbol("s0"), af::Symbol("s1")}, af::ops::One);
  ASSERT_FALSE(ascgen_utils::IsCubeFusedScheduled(fused_schedule_result));

  codegen::CodegenOptions options;
  options.soc_version = "Ascend910B1";
  codegen::Codegen codegen_off(options);
  codegen::CodegenResult result_off;
  ASSERT_EQ(codegen_off.GenerateForInductor(fused_schedule_result, result_off), af::SUCCESS);

  codegen::Codegen legacy_codegen(codegen::CodegenOptions{});
  codegen::CodegenResult legacy_result;
  ASSERT_EQ(legacy_codegen.GenerateForInductor(fused_schedule_result, legacy_result), af::SUCCESS);

  EXPECT_EQ(result_off.kernel, legacy_result.kernel);
  EXPECT_EQ(result_off.tiling, legacy_result.tiling);
  EXPECT_EQ(result_off.tiling_data, legacy_result.tiling_data);
  // proto/infer_shape are written by neither path, so comparing them proves nothing.
}

TEST_F(TestCodegenTiling, CodegenViaMlirTensorFlowSceneCubeFusionFallsBackToLegacyByteIdentical) {
  // Design doc 9.2 row 5: Codegen::Generate() (the TensorFlow-scene call site)
  // must apply the same Cube-fused guard as the Inductor scene, even with the
  // switch enabled, and stay byte-identical to the legacy path.
  auto graph = ascir::ShareGraph::LoadMatmulElewiseBrcFusedGraph();
  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  ascir::FusedScheduledResult fused_schedule_result;
  ASSERT_EQ(optimizer.Optimize(graph, fused_schedule_result), 0);
  ASSERT_TRUE(ascgen_utils::IsCubeFusedScheduled(fused_schedule_result));

  std::map<std::string, std::string> shape_info;
  codegen::Codegen legacy_codegen(codegen::CodegenOptions{});
  codegen::CodegenResult legacy_result;
  ASSERT_EQ(legacy_codegen.Generate(shape_info, fused_schedule_result, legacy_result), af::SUCCESS);

  ScopedMlirCodegenEnv scoped_mlir_env;
  codegen::CodegenOptions mlir_options;
  mlir_options.soc_version = "Ascend910B1";
  codegen::Codegen mlir_codegen(mlir_options);
  codegen::CodegenResult mlir_result;
  ASSERT_EQ(mlir_codegen.Generate(shape_info, fused_schedule_result, mlir_result), af::SUCCESS);

  EXPECT_EQ(mlir_result.kernel, legacy_result.kernel);
  EXPECT_EQ(mlir_result.tiling, legacy_result.tiling);
  EXPECT_EQ(mlir_result.tiling_data, legacy_result.tiling_data);
  // proto/infer_shape are written by neither path, so comparing them proves nothing.
}

TEST_F(TestCodegenTiling, StaticBmmInputViewPreservesNativeStrides) {
  af::AscGraph graph("static_bmm_input_view");
  CreateBatchMatmulElemwiseFusedGraph(graph);
  auto b = graph.FindNode("load1");
  auto cube = graph.FindNode("batch_matmul");
  ASSERT_NE(b, nullptr);
  ASSERT_NE(cube, nullptr);
  EXPECT_EQ(codegen::GetBmmInputView(cube), nullptr);
  b->outputs[0].attr.strides = {af::Symbol(32), af::Symbol(64), af::Symbol(1)};
  EXPECT_EQ(codegen::GetBmmInputView(cube), b);

  codegen::TilingLib tiling_lib("", "");
  std::vector<codegen::TensorInfo> inputs;
  ASSERT_EQ(tiling_lib.ExtractInputsFromMatMulNode(cube, inputs), af::SUCCESS);
  ASSERT_EQ(inputs.size(), 2U);
  EXPECT_TRUE(inputs[0].strides.empty());
  ASSERT_EQ(inputs[1].strides.size(), 3U);
  EXPECT_EQ(inputs[1].strides[1], af::Symbol(64));
}

TEST_F(TestCodegenTiling, StaticBmmInputViewNormalizesUnitNStride) {
  af::AscGraph graph("static_bmm_unit_n_view");
  CreateBatchMatmulElemwiseFusedGraph(graph);
  auto b = graph.FindNode("load1");
  auto cube = graph.FindNode("batch_matmul");
  ASSERT_NE(b, nullptr);
  ASSERT_NE(cube, nullptr);
  auto &attr = b->outputs[0].attr;
  attr.repeats[2] = af::sym::kSymbolOne;
  attr.strides = {af::Symbol(1), af::Symbol(2), af::Symbol(0)};
  ASSERT_EQ(codegen::GetBmmInputView(cube), b);

  codegen::TilingLib tiling_lib("", "");
  std::vector<codegen::TensorInfo> inputs;
  ASSERT_EQ(tiling_lib.ExtractInputsFromMatMulNode(cube, inputs), af::SUCCESS);
  ASSERT_EQ(inputs.size(), 2U);
  ASSERT_EQ(inputs[1].strides.size(), 3U);
  EXPECT_EQ(inputs[1].strides.back(), af::sym::kSymbolOne);
  EXPECT_EQ(attr.strides.back(), af::Symbol(0));
  attr.repeats[2] = af::Symbol(0);
  EXPECT_EQ(codegen::GetBmmInputView(cube), nullptr);
  attr.repeats[2] = af::sym::kSymbolOne;
  attr.repeats[1] = af::sym::kSymbolOne;
  EXPECT_EQ(codegen::GetBmmInputView(cube), nullptr);
  attr.repeats[1] = af::Symbol(64);
  attr.repeats[0] = af::sym::kSymbolOne;
  EXPECT_EQ(codegen::GetBmmInputView(cube), nullptr);
}

TEST_F(TestCodegenTiling, StaticBmmInputViewRejectsSymbolicAndOtherLayouts) {
  af::AscGraph graph("unsupported_bmm_input_view");
  CreateBatchMatmulElemwiseFusedGraph(graph);
  auto b = graph.FindNode("load1");
  auto cube = graph.FindNode("batch_matmul");
  ASSERT_NE(b, nullptr);
  b->outputs[0].attr.strides = {af::Symbol(32), af::Symbol(64), af::Symbol(1)};
  b->outputs[0].attr.repeats[0] = graph.CreateSizeVar("batch");
  EXPECT_EQ(codegen::GetBmmInputView(cube), nullptr);
  b->outputs[0].attr.repeats[0] = af::Symbol(2);
  for (const int64_t inner_stride : {0, 2, -1}) {
    b->outputs[0].attr.strides[2] = af::Symbol(inner_stride);
    EXPECT_EQ(codegen::GetBmmInputView(cube), nullptr);
  }
  EXPECT_EQ(codegen::GetBmmInputView(nullptr), nullptr);
  EXPECT_EQ(codegen::GetBmmInputView(b), nullptr);
}

TEST_F(TestCodegenTiling, StaticBmmInputViewIsRestrictedToInductor) {
  af::AscGraph graph("static_bmm_input_view_frontend");
  CreateBatchMatmulElemwiseFusedGraph(graph);
  auto b = graph.FindNode("load1");
  ASSERT_NE(b, nullptr);
  b->outputs[0].attr.strides = {af::Symbol(32), af::Symbol(64), af::Symbol(1)};
  ascir::ScheduleGroup group;
  group.impl_graphs.push_back(graph);
  ascir::ScheduledResult scheduled;
  scheduled.cube_type = ascir::CubeTemplateType::kCommon;
  scheduled.schedule_groups.push_back(group);
  ascir::FusedScheduledResult fused;
  fused.node_idx_to_scheduled_results.push_back({scheduled});
  ASSERT_EQ(codegen::FindBmmInputView(fused), b);

  const auto tf_tiling = ProcessCubeKernelTilingFromFusedResult(fused);
  const auto inductor_tiling = GenCallCubeTilingForInductor(fused, {}, codegen::PgoShapeStringStream{});
  ASSERT_FALSE(tf_tiling.empty());
  ASSERT_FALSE(inductor_tiling.empty());
  EXPECT_EQ(tf_tiling.find(".strides ="), std::string::npos);
  EXPECT_NE(inductor_tiling.find(".strides ="), std::string::npos);
  EXPECT_EQ(codegen::Kernel::GetIncludeApiHeaderFiles(fused).find("CvMaterializeBmmInput"), std::string::npos);
  EXPECT_NE(codegen::Kernel::GetIncludeApiHeaderFiles(fused, true).find("CvMaterializeBmmInput"), std::string::npos);
  EXPECT_EQ(b->outputs[0].attr.strides[1], af::Symbol(64));
}

namespace {
void ExpectBmmInputPackSemanticRecord(const codegen::TilingLib &tiling_lib, ascir::FusedScheduledResult &fused) {
  const auto body = tiling_lib.GenCubeFusionTilingBodyInductor(fused, fused, "");
  EXPECT_NE(body.find("input_record.graph = 0U"), std::string::npos);
  EXPECT_NE(body.find("input_record.result = 0U"), std::string::npos);
  EXPECT_NE(body.find("input_record.group = 0U"), std::string::npos);
  EXPECT_NE(body.find("input_record.tiling_key = static_cast<uint32_t>(cube_tiling_key)"), std::string::npos);
  EXPECT_NE(body.find("RegisterGather"), std::string::npos);
  EXPECT_LT(body.find("ShouldEmitFinalTiling()"), body.find("TemplateSemanticRecord input_record"));
  // Run the native Cube tiling observation generated for this very input-pack plan.
  const auto record_begin = body.find("  if (ShouldEmitFinalTiling() && tiling->cv_tiling_data.materialize_b");
  ASSERT_NE(record_begin, std::string::npos);
  const auto record_end = body.find("  }\n", body.find("} catch (...) {}", record_begin));
  ASSERT_NE(record_end, std::string::npos);
  const auto record_code = body.substr(record_begin, record_end + 4U - record_begin);
  const std::string record_fixture = R"(
#include <cstdint>
#include <string>
struct TemplateSemanticRecord {
  std::string stage, template_name, semantic_name, name_status;
  bool has_group = false, has_identity = false;
  uint32_t graph = 0, result = 0, group = 0, tiling_key = 0;
};
TemplateSemanticRecord observed;
bool emitted = false;
bool ShouldEmitFinalTiling() { return true; }
void WarnFinalTilingObservation(const char *) {}
void EmitTemplateSemanticRecord(const TemplateSemanticRecord &record) { observed = record; emitted = true; }
int main() {
  struct { struct { bool materialize_b = true; } cv_tiling_data; } data;
  auto *tiling = &data;
  uint64_t cube_tiling_key = 17;
)" + record_code + R"(
  return !(emitted && observed.stage == "cube_tiling" && observed.template_name == "CvMaterializeBmmInput" &&
           observed.semantic_name == "Transpose/Load@RegisterGather" && observed.name_status == "exact" &&
           observed.has_group && observed.has_identity && observed.graph == 0U && observed.result == 0U &&
           observed.group == 0U && observed.tiling_key == 17U);
}
)";
  EXPECT_TRUE(CompileAndRunCode(record_fixture)) << record_fixture;
  fused.node_idx_to_scheduled_results.insert(fused.node_idx_to_scheduled_results.begin(),
                                             std::vector<ascir::ScheduledResult>{});
  EXPECT_NE(tiling_lib.GenCubeFusionTilingBodyInductor(fused, fused, "").find("input_record.graph = 1U"),
            std::string::npos);
}
}  // namespace

TEST_F(TestCodegenTiling, StaticBmmInputViewUnitNPackKeepsLoadIdentityAndSemanticApi) {
  af::AscGraph graph("static_bmm_pack");
  CreateBatchMatmulElemwiseFusedGraph(graph);
  auto b = graph.FindNode("load1");
  ASSERT_NE(b, nullptr);
  b->outputs[0].attr.repeats[2] = af::sym::kSymbolOne;
  b->outputs[0].attr.strides = {af::Symbol(1), af::Symbol(2), af::Symbol(0)};
  ascir::ScheduleGroup group;
  group.impl_graphs.push_back(graph);
  ascir::ScheduledResult scheduled;
  scheduled.cube_type = ascir::CubeTemplateType::kCommon;
  scheduled.schedule_groups.push_back(group);
  ascir::FusedScheduledResult fused;
  fused.node_idx_to_scheduled_results.push_back({scheduled});
  ASSERT_TRUE(codegen::IsRegisterBmmInputPackSupported());
  const auto code = codegen::Kernel::GetIncludeApiHeaderFiles(fused, true);
  EXPECT_NE(code.find("#define CV_BMM_INPUT_REGISTER_PACK 1"), std::string::npos);
  const auto api = codegen::CodegenApiParam::TryGetNodeApiParam(b);
  ASSERT_NE(api, nullptr);
  EXPECT_EQ(api->api_name, "CvMaterializeBmmInput");
  EXPECT_EQ(api->semantic_feature, ascgen_utils::template_semantic::kRegisterGather);
  EXPECT_EQ(b->outputs[0].attr.strides.back(), af::Symbol(0));
  EXPECT_EQ(codegen::CodegenApiParam::TryGetNodeApiParam(graph.FindNode("load")), nullptr);
  ASSERT_NO_FATAL_FAILURE(ExpectBmmInputPackSemanticRecord(*this, fused));

  // Larger batches retain the same RegisterGather API and use bounded groups in its prologue.
  b->outputs[0].attr.repeats[0] = af::Symbol(64);
  b->outputs[0].attr.strides = {af::Symbol(1), af::Symbol(64), af::Symbol(0)};
  EXPECT_TRUE(codegen::CanPackBmmInput(b));
  b->outputs[0].attr.repeats[0] = af::Symbol(65);
  b->outputs[0].attr.strides[1] = af::Symbol(65);
  EXPECT_TRUE(codegen::CanPackBmmInput(b));
  EXPECT_NE(codegen::Kernel::GetIncludeApiHeaderFiles(fused, true).find("#define CV_BMM_INPUT_REGISTER_PACK 1"),
            std::string::npos);
  const auto grouped_api = codegen::CodegenApiParam::TryGetNodeApiParam(b);
  ASSERT_NE(grouped_api, nullptr);
  EXPECT_EQ(grouped_api->semantic_feature, ascgen_utils::template_semantic::kRegisterGather);
  EXPECT_NE(GenCubeFusionTilingBodyInductor(fused, fused, "").find("TemplateSemanticRecord input_record"),
            std::string::npos);

  // A later non-unit candidate clears its own observation, without mutating a shared prior record.
  b->outputs[0].attr.repeats[0] = af::Symbol(2);
  b->outputs[0].attr.repeats[2] = af::Symbol(2);
  b->outputs[0].attr.strides = {af::Symbol(2), af::Symbol(4), af::Symbol(1)};
  (void)codegen::Kernel::GetIncludeApiHeaderFiles(fused, true);
  EXPECT_EQ(codegen::CodegenApiParam::TryGetNodeApiParam(b), nullptr);
  EXPECT_EQ(api->semantic_feature, ascgen_utils::template_semantic::kRegisterGather);
}

TEST_F(TestCodegenTiling, StaticBmmInputViewUnitNReshapeMatchesNativeMetadataOnly) {
  const auto &wrapper = kCubeKernelTilingWrapperCppValue;
  const auto begin = wrapper.find("void NormalizeMaterializedUnitNBmmInput(");
  ASSERT_NE(begin, std::string::npos);
  const auto end = wrapper.find("\n}\n", begin);
  ASSERT_NE(end, std::string::npos);
  const std::string declarations = R"(
#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>
struct TensorInfo { std::vector<int64_t> shape, ori_shape; };
struct AttrInfo { std::string name; bool value_bool; };
struct MatMulAttrs { bool transpose_x2 = false; };
MatMulAttrs ReadMatMulAttrs(const std::vector<AttrInfo> &attrs, bool) {
  for (const auto &attr : attrs) { if (attr.name == "adj_x2") { return {attr.value_bool}; } }
  return {};
}
)";
  const std::string checks = R"(
int main() {
  TensorInfo b{{17, 4097, 1}, {17, 4097, 1}};
  const TensorInfo original = b;
  std::vector<AttrInfo> attrs{{"adj_x2", false}};
  NormalizeMaterializedUnitNBmmInput(b, attrs);
  if (b.shape != std::vector<int64_t>({17, 1, 4097}) || b.ori_shape != b.shape || !attrs[0].value_bool) { return 1; }
  NormalizeMaterializedUnitNBmmInput(b, attrs);
  if (b.shape != std::vector<int64_t>({17, 1, 4097})) { return 2; }
  b = original;
  NormalizeMaterializedUnitNBmmInput(b, attrs);
  if (b.shape != original.shape) { return 3; }
  attrs.clear();
  NormalizeMaterializedUnitNBmmInput(b, attrs);
  if (b.shape != original.shape) { return 4; }
  b = {{17, 4097, 32}, {17, 4097, 32}};
  attrs = {{"adj_x2", false}};
  NormalizeMaterializedUnitNBmmInput(b, attrs);
  if (b.shape.back() != 32 || attrs[0].value_bool) { return 5; }
  return 0;
}
)";
  EXPECT_TRUE(CompileAndRunCode(declarations + wrapper.substr(begin, end + 3U - begin) + checks));
}

namespace {
std::string GenDenseBmmPrefixDeclarations() {
  return R"(
#include <cstdint>
#include <string>
#include <vector>
struct TensorInfo { std::vector<int64_t> shape, ori_shape, strides; std::string format = "ND", name = "input", dtype = "float16"; };
struct AttrInfo { std::string name; bool value_bool; };
struct MatMulAttrs { bool transpose_x1 = false, transpose_x2 = false; };
MatMulAttrs ReadMatMulAttrs(const std::vector<AttrInfo> &attrs, bool) {
  MatMulAttrs result;
  for (const auto &attr : attrs) {
    if (attr.name == "adj_x1") { result.transpose_x1 = attr.value_bool; }
    if (attr.name == "adj_x2") { result.transpose_x2 = attr.value_bool; }
  }
  return result;
}
)";
}

std::string GenDenseBmmPrefixCheckHelpers() {
  return R"(
std::vector<TensorInfo> MakeInputs(std::vector<int64_t> prefix, bool ta = false, bool tb = false) {
  auto a = prefix, b = prefix;
  a.push_back(ta ? 33 : 17); a.push_back(ta ? 17 : 33);
  b.push_back(tb ? 1 : 33); b.push_back(tb ? 33 : 1);
  return {{a, a, {}, "ND", "a", "float16"}, {b, b, {}, "ND", "b", "float16"}};
}
std::vector<TensorInfo> MakeOutput(std::vector<int64_t> prefix) {
  prefix.push_back(17); prefix.push_back(1);
  return {{prefix, prefix, {}, "ND", "c", "float16"}};
}
bool RejectUnchanged(std::vector<TensorInfo> inputs, std::vector<TensorInfo> outputs) {
  auto original_in = inputs, original_out = outputs;
  if (NormalizeDenseBmmBatchPrefix(inputs, outputs, {})) { return false; }
  for (size_t i = 0; i < inputs.size(); ++i) {
    if (inputs[i].shape != original_in[i].shape || inputs[i].ori_shape != original_in[i].ori_shape) { return false; }
  }
  return outputs[0].shape == original_out[0].shape && outputs[0].ori_shape == original_out[0].ori_shape;
}
)";
}
}  // namespace

TEST_F(TestCodegenTiling, HighRankDenseBmmPrefixNormalizationChecksShapeAndLayout) {
  const auto &wrapper = kCubeKernelTilingWrapperCppValue;
  const auto begin = wrapper.find("static inline bool NormalizeDenseBmmBatchPrefix(");
  ASSERT_NE(begin, std::string::npos);
  const auto end = wrapper.find("\n}\n", begin);
  ASSERT_NE(end, std::string::npos);
  const auto declarations = GenDenseBmmPrefixDeclarations();
  const std::string checks = GenDenseBmmPrefixCheckHelpers() + R"(int main() {
  for (auto prefix : {std::vector<int64_t>{2}, std::vector<int64_t>{2,1,3,1},
                      std::vector<int64_t>{2,1,3,1,5,7}}) {
    int64_t batch = 1;
    for (auto d : prefix) { batch *= d; }
    for (bool ta : {false, true}) { for (bool tb : {false, true}) {
      auto inputs = MakeInputs(prefix, ta, tb), outputs = MakeOutput(prefix);
      if (!NormalizeDenseBmmBatchPrefix(inputs, outputs, {{"adj_x1",ta},{"adj_x2",tb}})) { return 1; }
      if (inputs[0].shape != std::vector<int64_t>({batch,ta ? 33 : 17,ta ? 17 : 33}) ||
          inputs[1].shape != std::vector<int64_t>({batch,tb ? 1 : 33,tb ? 33 : 1}) ||
          outputs[0].shape != std::vector<int64_t>({batch,17,1}) || inputs[0].ori_shape != inputs[0].shape ||
          inputs[0].name != "a" || inputs[0].dtype != "float16") { return 2; }
    }}
  }
  if (!RejectUnchanged(MakeInputs({}), MakeOutput({}))) { return 3; }
  const std::vector<int64_t> prefix{2,1,3,1,5};
  for (int mutation = 0; mutation < 3; ++mutation) {
    auto inputs = MakeInputs(prefix), outputs = MakeOutput(prefix);
    if (mutation == 0) { inputs[1].shape[0] = 1; inputs[1].ori_shape = inputs[1].shape; }
    if (mutation == 1) { inputs[0].strides = {1}; }
    if (mutation == 2) {
      inputs = MakeInputs({INT64_MAX, 2}); outputs = MakeOutput({INT64_MAX, 2});
    }
    if (!RejectUnchanged(inputs, outputs)) { return 10 + mutation; }
  }
  return 0;
}
)";
  EXPECT_TRUE(CompileAndRunCode(declarations + wrapper.substr(begin, end + 3U - begin) + checks));
}

TEST_F(TestCodegenTiling, DynamicBmmInputViewPreservesSymbolicStrides) {
  af::AscGraph graph("dynamic_bmm_input_view");
  CreateBatchMatmulElemwiseFusedGraph(graph);
  const auto b = graph.FindNode("load1");
  const auto cube = graph.FindNode("batch_matmul");
  ASSERT_NE(b, nullptr);
  ASSERT_NE(cube, nullptr);
  const auto batch = graph.CreateSizeVar("batch");
  const auto k = graph.CreateSizeVar("k");
  const auto n = graph.CreateSizeVar("n");
  b->outputs[0].attr.repeats = {batch, k, n};
  b->outputs[0].attr.strides = {n, batch * n, af::sym::kSymbolOne};
  ASSERT_EQ(codegen::GetBmmInputView(cube), b);
  std::vector<codegen::TensorInfo> inputs;
  ASSERT_EQ(ExtractInputsFromMatMulNode(cube, inputs), af::SUCCESS);
  ASSERT_EQ(inputs.size(), 2U);
  EXPECT_EQ(inputs[1].strides[1], batch * n);
  ascir::ScheduleGroup group;
  group.impl_graphs.push_back(graph);
  ascir::ScheduledResult scheduled;
  scheduled.cube_type = ascir::CubeTemplateType::kCommon;
  scheduled.schedule_groups.push_back(group);
  ascir::FusedScheduledResult fused;
  fused.origin_vars = {batch, k, n};
  fused.node_idx_to_scheduled_results.push_back({scheduled});
  ASSERT_EQ(codegen::FindBmmInputView(fused), b);
  std::stringstream defs;
  codegen::AppendCvPlatformSelectionDefs(defs, fused, {});
  defs << "static_assert(CV_TRANSPOSE_SUPPORTED(0, 1), \"unit-N view may transpose B\");\n"
       << "static_assert(!CV_TRANSPOSE_SUPPORTED(1, 0), \"A remains dense\");\n"
       << "int main() { return 0; }\n";
  EXPECT_TRUE(CompileAndRunCode(defs.str()));
  const auto declare = codegen::Kernel::KernelFuncDeclare("dynamic_view", fused, false, true, false);
  EXPECT_NE(declare.find("CVTilingData cv_input_plan"), std::string::npos);
  const auto runtime_declare = codegen::Kernel::KernelFuncDeclare("dynamic_view", fused, false, true, false, true);
  EXPECT_NE(runtime_declare.find("const CVAutofuseTilingData &t"), std::string::npos);
  EXPECT_EQ(runtime_declare.find("CVTilingData cv_input_plan"), std::string::npos);
  const auto code = codegen::Kernel::GetIncludeApiHeaderFiles(fused, true);
  EXPECT_NE(code.find("uint64_t batch = StaticBatch"), std::string::npos);
  EXPECT_NE(code.find("copy bounded row fragments"), std::string::npos);
  EXPECT_TRUE(codegen::CanPackBmmInput(b));
  const auto api = codegen::CodegenApiParam::TryGetNodeApiParam(b);
  ASSERT_NE(api, nullptr);
  EXPECT_EQ(api->semantic_feature, ascgen_utils::template_semantic::kAdaptive);
  b->outputs[0].attr.strides[1] = k * n;
  EXPECT_EQ(codegen::GetBmmInputView(cube), nullptr);
}

TEST_F(TestCodegenTiling, GeneratedRunnerRejectsInvalidArgumentsWithActionableLogs) {
  std::stringstream helpers;
  GenInductorPgoArgValidators(helpers);
  GenInductorPgoArgParser(helpers);
  const std::string source = R"(
#include <algorithm>
#include <cassert>
#include <cerrno>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <string>
#include <vector>
#include <unistd.h>
constexpr int SUCCESS = 0;
constexpr int FAILED = 1;
constexpr int64_t kMaxPgoTopn = 1024;
std::string diagnostic;
#define DLOGE(...) do { char message[2048]; std::snprintf(message, sizeof(message), __VA_ARGS__); diagnostic = message; } while (false)
struct InductorPgoRunnerArgs {
  int32_t device_id = 0;
  uint32_t aiv_num = 0;
  uint32_t ub_size = 0;
  int64_t topn = 0;
  std::string kernel_name, tiling_file, kernel_file, result_file;
};
)" + helpers.str() + R"(
int main() {
  const std::vector<std::string> valid = {"runner", "0", "1", "257", "kernel", "/proc/self/exe", "/proc/self/exe", "result", "1"};
  auto parse = [](std::vector<std::string> values) {
    std::vector<char *> argv;
    for (auto &value : values) { argv.push_back(value.data()); }
    InductorPgoRunnerArgs args;
    diagnostic.clear();
    return ParseInductorPgoRunnerArgs(static_cast<int>(argv.size()), argv.data(), args);
  };
  assert(parse(valid) == SUCCESS);
  const struct { size_t index; const char *value; const char *name; } cases[] = {
    {1, "-1", "device_id"}, {1, "2147483648", "device_id"}, {1, "abc", "device_id"},
    {2, "0", "aiv_num"}, {2, "4294967296", "aiv_num"},
    {3, "256", "ub_size"}, {3, "4294967296", "ub_size"},
    {8, "0", "topn"}, {8, "1025", "topn"}, {8, "1x", "topn"}
  };
  for (const auto &test : cases) {
    auto values = valid;
    values[test.index] = test.value;
    assert(parse(values) == FAILED);
    assert(diagnostic.find(std::string(test.name) + "=" + test.value) != std::string::npos);
    assert(diagnostic.find("expected integer in [") != std::string::npos);
  }
  const char *names[] = {"kernel_name", "tiling_file", "kernel_file", "result_file"};
  for (size_t i = 4; i <= 7; ++i) {
    auto values = valid;
    values[i] = "";
    assert(parse(values) == FAILED);
    assert(diagnostic.find(names[i - 4]) != std::string::npos);
  }
  return 0;
}
)";
  ASSERT_TRUE(CompileAndRunCode(source));
}

TEST_F(TestCodegenTiling, GeneratedManifestLogsMissingOrMalformedField) {
  std::stringstream helpers;
  GenInductorPgoProxyFileHelpers(helpers);
  std::stringstream manifest;
  GenInductorPgoProxyManifest(manifest);
  const auto json_start = helpers.str().find("bool GetJsonString(");
  const auto validation_end = manifest.str().find("bool ResolveInductorPgoArtifactsUncached(");
  ASSERT_NE(json_start, std::string::npos);
  ASSERT_NE(validation_end, std::string::npos);
  const std::string source = R"(
#include <cassert>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <string>
#include <vector>
std::string diagnostic;
std::string manifest_json;
#define OP_NAME "test"
#define OP_LOGE(name, ...) do { char message[2048]; std::snprintf(message, sizeof(message), __VA_ARGS__); diagnostic = message; } while (false)
constexpr uint32_t kPgoBundleSchemaVersion = 1;
constexpr uint32_t kPgoTopnProtocolVersion = 2;
constexpr size_t kMaxPgoManifestSize = 4096;
const char *kPgoGeneration = "generation";
const char *kPgoCacheRootName = "cache";
struct InductorPgoArtifacts { std::string manifest = "test_manifest.json", tiling_so, runner, kernel, ld_preload; };
bool ReadPgoFile(const std::string &, size_t, std::vector<uint8_t> &bytes) {
  bytes.assign(manifest_json.begin(), manifest_json.end());
  return true;
}
bool ValidateArtifactHash(const std::string &, const std::string &, const std::string &) { return true; }
)" + helpers.str().substr(json_start) +
                             manifest.str().substr(0, validation_end) + R"(
int main() {
  const std::vector<std::string> names = {"bundle_schema_version", "cache_root", "generation", "result_protocol_version", "profiling_backend", "requires_mspti", "ld_preload"};
  const std::vector<std::string> fields = {"\"bundle_schema_version\":1", "\"cache_root\":\"cache\"", "\"generation\":\"generation\"", "\"result_protocol_version\":2", "\"profiling_backend\":\"mspti_equivalent\"", "\"requires_mspti\":false", "\"ld_preload\":\"\""};
  for (size_t count = 0; count <= fields.size(); ++count) {
    manifest_json = "{";
    for (size_t i = 0; i < count; ++i) { manifest_json += (i == 0 ? "" : ",") + fields[i]; }
    manifest_json += "}";
    InductorPgoArtifacts artifacts;
    diagnostic.clear();
    if (count == fields.size()) { assert(ValidateInductorPgoManifest(artifacts)); }
    else {
      assert(!ValidateInductorPgoManifest(artifacts));
      assert(diagnostic.find(names[count]) != std::string::npos);
      assert(diagnostic.find("<missing>") != std::string::npos);
      assert(diagnostic.find("test_manifest.json") != std::string::npos);
      assert(diagnostic.find("expected") != std::string::npos);
    }
  }
  manifest_json = "{\"bundle_schema_version\":\"invalid\"}";
  InductorPgoArtifacts artifacts;
  assert(!ValidateInductorPgoManifest(artifacts));
  assert(diagnostic.find("invalid") != std::string::npos);
  assert(diagnostic.find("unsigned 32-bit integer") != std::string::npos);
  return 0;
}
)";
  ASSERT_TRUE(CompileAndRunCode(source));
}

TEST_F(TestCodegenTiling, GeneratedTensorArgumentDiagnosticsHandleNullAndInvalidCounts) {
  const auto fused = GenBasicFusedScheduleResult({af::Symbol(64), af::Symbol(128)});
  std::stringstream generated;
  GenPgoLaunchParamsInit(fused, generated, false);
  const std::string validation_end = "    return FAILED;\n  }\n";
  const auto end = generated.str().find(validation_end);
  ASSERT_NE(end, std::string::npos);
  const std::string source = R"LOG(
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <string>
using aclError = int;
constexpr int ACL_SUCCESS = 0;
constexpr int FAILED = 1;
std::string diagnostic;
#define DLOGE(...) do { char message[2048]; std::snprintf(message, sizeof(message), __VA_ARGS__); diagnostic = message; } while (false)
struct PgoTensorArgs { void **inputs; uint32_t input_num; void **outputs; uint32_t output_num; };
)LOG" + generated.str().substr(0, end + validation_end.size()) +
                             R"LOG(
  return ACL_SUCCESS;
}
int main() {
  assert(LaunchParamsInit(nullptr) == FAILED);
  assert(diagnostic.find("input_num=0") != std::string::npos);
  void *tensors[1] = {nullptr};
  PgoTensorArgs args = {tensors, 1, tensors, 1};
  assert(LaunchParamsInit(&args) == ACL_SUCCESS);
  args.input_num = 0;
  assert(LaunchParamsInit(&args) == FAILED);
  assert(diagnostic.find("input_num=0 (expected >= 1)") != std::string::npos);
  args.input_num = 1;
  args.output_num = 0;
  assert(LaunchParamsInit(&args) == FAILED);
  assert(diagnostic.find("output_num=0 (expected >= 1)") != std::string::npos);
  args.output_num = 1;
  args.inputs = nullptr;
  assert(LaunchParamsInit(&args) == FAILED);
  return 0;
}
)LOG";
  ASSERT_TRUE(CompileAndRunCode(source));
}

TEST_F(TestCodegenTiling, CvCoreLimitRatioMatchesTheGeneratedKernelType) {
  af::AscGraph graph("conv_core_limit_ratio");
  CreateConv2DGraphWithGroups(graph);
  ascir::ScheduleGroup group;
  group.impl_graphs.push_back(graph);
  ascir::ScheduledResult result;
  result.cube_type = ascir::CubeTemplateType::kUBFuse;
  result.schedule_groups.push_back(group);
  ascir::FusedScheduledResult fused;
  fused.node_idx_to_scheduled_results = {{result}};

  for (const auto &target : std::vector<std::pair<std::string, uint32_t>>{{"3510", 2U}, {"5102", 1U}}) {
    ge::PlatformContext::GetInstance().SetPlatform(target.first);
    std::stringstream source;
    codegen::AppendCvCoreLimitHelperDefs(source, fused);
    EXPECT_NE(source.str().find("constexpr uint32_t kCvTaskRatio = " + std::to_string(target.second) + "U;"),
              std::string::npos);
    EXPECT_EQ(codegen::GetKernelTaskType(fused), "KERNEL_TYPE_MIX_AIC_1_" + std::to_string(target.second));
    EXPECT_FALSE(codegen::UseGeMatmulSsbuf(fused));
    const auto cv_host = GenExternTilingFunc(fused, fused, {}, "AutofuseTilingData", "", "0");
    EXPECT_NE(cv_host.find("EnsureWorkspacePrefix"), std::string::npos);
    const std::string check = R"(
int main() {
  uint32_t c = 8, v = 1;
  return NormalizeCvCoreLimit(c, v, 8, 1) == (kCvTaskRatio == 1U) ? 0 : 1;
}
)";
    const std::string prefix = "#include <algorithm>\n#include <cstdint>\n#define OP_LOGE(...) ((void)0)\n";
    EXPECT_TRUE(CompileAndRunCode(prefix + source.str() + check));
  }
  fused.node_idx_to_scheduled_results[0][0].cube_type = ascir::CubeTemplateType::kFixpip;
  std::stringstream cube_only;
  codegen::AppendCvCoreLimitHelperDefs(cube_only, fused);
  EXPECT_EQ(codegen::GetKernelTaskType(fused), "KERNEL_TYPE_AIC_ONLY");
  EXPECT_EQ(cube_only.str().find("aiv_limit / kCvTaskRatio"), std::string::npos);
  const std::string prefix =
      "#include <algorithm>\n#include <cstdint>\n#define CV_COMPILED_AIC_LIMIT 8U\n"
      "#define CV_COMPILED_AIV_LIMIT 0U\n";
  const std::string check = R"(
int main() {
  uint32_t c = 32, v = 0, ratio = 0;
  if (!GetCvCoreLimits(&c, &v, &ratio) || c != 8 || v != 0) { return 1; }
  c = 4;
  if (!GetCvCoreLimits(&c, &v, &ratio) || c != 4 || v != 0) { return 2; }
  return 0;
}
)";
  EXPECT_TRUE(CompileAndRunCode(prefix + cube_only.str() + check));
}

TEST_F(TestCodegenTiling, Native960CvEmitsTargetUbBudgetForGeAndPgo) {
  ScopedSocPlatformState restore_platform;
  auto graph = ascir::ShareGraph::LoadMatmulElewiseBrcFusedGraph(true);
  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  ascir::FusedScheduledResult fused;
  ASSERT_EQ(optimizer.Optimize(graph, fused), af::SUCCESS);
  ASSERT_TRUE(ascgen_utils::IsCubeFusedScheduled(fused));
  ASSERT_FALSE(ascgen_utils::IsJustCubeFixpip(fused));

  auto &platform = ge::PlatformContext::GetInstance();
  for (const auto *arch : {"9201", "9202"}) {
    platform.SetPlatformInfo({arch, 64, 384 * 1024, 0});
    const auto host = GenCubeFusionTilingBody(fused, fused, "");
    EXPECT_NE(host.find("context->SetLocalMemorySize(352256);"), std::string::npos) << arch;
    const auto pgo = GenerateForPgo(fused, "");
    EXPECT_NE(pgo.find("local_memory_size_attr.value.dynUBufSize = 352256;"), std::string::npos) << arch;
  }
}

TEST_F(TestCodegenTiling, Native960MatmulUsesOneAivAndExcludesTwoAivUbTemplates) {
  ascir::ScheduledResult result;
  result.cube_type = ascir::CubeTemplateType::kUBFuse;
  ascir::FusedScheduledResult fused;
  fused.node_idx_to_scheduled_results = {{result}};

  for (const auto *arch : {"9201", "9202"}) {
    ge::PlatformContext::GetInstance().SetPlatform(arch);
    EXPECT_EQ(codegen::GetKernelTaskType(fused), "KERNEL_TYPE_MIX_AIC_1_1");
    std::stringstream source;
    codegen::AppendCvCoreLimitHelperDefs(source, fused);
    EXPECT_NE(source.str().find("constexpr uint32_t kCvTaskRatio = 1U;"), std::string::npos);
    std::stringstream keys;
    codegen::AppendCvUbSupportedKeyHelperDef(keys, "true", false, true);
    keys << R"(
int main() {
  static_assert(is_cv_ub_supported_key(1));
  static_assert(is_cv_ub_supported_key(2));
  static_assert(!is_cv_ub_supported_key(0x20001));
  static_assert(!is_cv_ub_supported_key(0x20002));
  static_assert(!is_cv_ub_supported_key(258));
  return 0;
}
)";
    ASSERT_TRUE(CompileAndRunCode("#include <cstdint>\n" + keys.str()));
  }
  ge::PlatformContext::GetInstance().SetPlatform("3510");
  EXPECT_EQ(codegen::GetKernelTaskType(fused), "KERNEL_TYPE_MIX_AIC_1_2");
}

TEST_F(TestCodegenTiling, InductorCvTilingPassesCoreLimitsBeforeAssigningWorkAndKeysTheCache) {
  af::AscGraph graph("bmm_core_limit");
  CreateBatchMatmulElemwiseFusedGraph(graph);
  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  ascir::FusedScheduledResult fused;
  ASSERT_EQ(optimizer.Optimize(graph, fused), af::SUCCESS);
  ASSERT_TRUE(ascgen_utils::IsCubeFusedScheduled(fused));
  codegen::Codegen generator(codegen::CodegenOptions{});
  codegen::CodegenResult result;
  ASSERT_EQ(generator.GenerateForInductor(fused, result), af::SUCCESS);
  const auto &source = result.tiling;
  EXPECT_LT(source.find("std::lock_guard<std::mutex> lock(cube_tiling_mutex)"),
            source.find("const uint32_t requested_aic = cv_aic_num"));
  EXPECT_NE(source.find("limit->aic_num, limit->aiv_num, ws_size"), std::string::npos);
  EXPECT_NE(source.find("compile_info.aicore_num = cv_aic_num;"), std::string::npos);
  EXPECT_NE(source.find("compile_info.aiv_num = cv_aiv_num;"), std::string::npos);
  EXPECT_NE(source.find("cached_requested_aic == requested_aic"), std::string::npos);
  EXPECT_NE(source.find("cached_requested_aiv == requested_aiv"), std::string::npos);
  EXPECT_NE(source.find("cv_aic_num = cached_effective_aic"), std::string::npos);
  EXPECT_NE(source.find("cv_aiv_num = cached_effective_aiv"), std::string::npos);
  EXPECT_EQ(source.find("cube_block_dim * 2 < vec_block_dim"), std::string::npos);
  EXPECT_NE(source.find("GenConstTilingDataWithCoreLimits(char* config_file, int aic_num"), std::string::npos);
  EXPECT_NE(source.find("limit.aic_num = aic_num;"), std::string::npos);
  EXPECT_NE(source.find("&workspace_size, &block_dim, &limit)"), std::string::npos);
  EXPECT_NE(source.find("return GenConstTilingDataWithCoreLimits(config_file, 0, aiv_num, ub_size);"),
            std::string::npos);
}

TEST_F(TestCodegenTiling, NativeIterBatchUbReserveAccountsForEveryBatchFrame) {
  std::stringstream reserve;
  codegen::AppendCvIterBatchUbStageSize(reserve, "tiling", "return -1");
  const std::string fixture = R"(
#include <cstdint>
#include <climits>
#include <cstring>
struct BatchMatMulV3IterBatchBasicTilingData { uint32_t baseM; uint32_t iterBatchL0; };
struct CVAutofuseTilingData { alignas(8) uint8_t matmul_tiling_data[8]; };
template <uint32_t kCvTaskRatio>
int64_t Stage(CVAutofuseTilingData *tiling, int64_t cube_tiling_key, int32_t basen_align) {
  int32_t basen_basem_align = 9 * basen_align;
)";
  const std::string check = R"(
  return basen_basem_align;
}
int main() {
  CVAutofuseTilingData tiling{};
  BatchMatMulV3IterBatchBasicTilingData native{16, 3};
  std::memcpy(tiling.matmul_tiling_data, &native, sizeof(native));
  if (Stage<2U>(&tiling, 258, 32) != 49 * 32 || Stage<2U>(&tiling, 274, 32) != 49 * 32) { return 1; }
  if (Stage<2U>(&tiling, 2, 32) != 9 * 32) { return 2; }
  if (Stage<1U>(&tiling, 258, 32) != 9 * 32 || Stage<1U>(&tiling, 274, 32) != 9 * 32) { return 5; }
  native.iterBatchL0 = 0;
  std::memcpy(tiling.matmul_tiling_data, &native, sizeof(native));
  if (Stage<2U>(&tiling, 258, 32) != -1) { return 3; }
  native = {UINT32_MAX, UINT32_MAX};
  std::memcpy(tiling.matmul_tiling_data, &native, sizeof(native));
  if (Stage<2U>(&tiling, 258, 32) != -1) { return 4; }
  return 0;
}
)";
  EXPECT_TRUE(CompileAndRunCode(fixture + reserve.str() + check));
}

TEST_F(TestCodegenTiling, NativeIterBatchStaticSelectorKeepsNonDbVectorCandidate) {
  const std::string fixture = R"(
#include <cstdint>
#define CV_NATIVE_ITERBATCH_FUSION 1
struct ResLimit { int aiv_num; uint64_t ub_size; };
struct AutofuseTilingData {} TilingDataValue;
constexpr int basen_basem_align = 256;
constexpr int basen_align = 64;
constexpr int cube_output_type_size = 2;
int solver_calls = 0;
int selected_case = -1;
int AutofuseTilingWithConfig(char *, AutofuseTilingData *, uint64_t *, uint32_t *, ResLimit *, uint32_t index) {
  ++solver_calls;
  selected_case = index;
  return 0;
}
)";
  const std::string check = R"(
int main() {
  return GenCVFusionTilingKey(nullptr, 32, 65536) == 0 && solver_calls == 1 && selected_case == 1 ? 0 : 1;
}
)";
  EXPECT_TRUE(CompileAndRunCode(fixture + this->GenCVTilingFunc({false, true}) + check));
}

TEST_F(TestCodegenTiling, NativeIterBatchNonDbFusionEntryInvokesItsCvKernel) {
  const auto &api = codegen::AscendCApiRegistry::GetInstance().GetFileContent("batch_matmul_dynamic.h");
  const auto fusion_begin = api.find("void batch_mat_mul_v3_fusion(");
  const auto db_begin = api.find("void batch_mat_mul_v3_fusion_db(");
  ASSERT_NE(fusion_begin, std::string::npos);
  ASSERT_NE(db_begin, std::string::npos);
  ASSERT_LT(fusion_begin, db_begin);
  const auto fusion = api.substr(fusion_begin, db_begin - fusion_begin);
  const auto call = fusion.find("BatchMatMulIterBatchCVKernel<");
  ASSERT_NE(call, std::string::npos);  // A dispatch branch alone must not yield an empty fusion kernel.
  EXPECT_EQ(api.substr(0, fusion_begin).find("BatchMatMulIterBatchCVKernel<"), std::string::npos);
  EXPECT_EQ(api.substr(db_begin).find("BatchMatMulIterBatchCVKernel<"), std::string::npos);
  const auto branch_begin = fusion.rfind("} else if constexpr", call);
  const auto branch_end = fusion.find(";", call);
  ASSERT_NE(branch_begin, std::string::npos);
  ASSERT_NE(branch_end, std::string::npos);
  const auto branch = fusion.substr(branch_begin, branch_end + 1 - branch_begin);
  const std::string fixture = R"(
#include <cstdint>
constexpr int BATCH_API_LEVEL = 2, BMODEL = 0, BATCH_FULL_LOAD = 0, BATCH_L0C2OUT_MODEL = 0, BATCH_ITER_MODEL = 1;
constexpr int MAT_MUL_TENSOR_LEVEL = 2, MAT_MUL_BASIC = 0, MAT_MUL_NO_FULL_LOAD = 0;
constexpr int MAT_MUL_ON_THE_FLY = 0, MAT_MUL_ITER_BATCH_SINGLE_BIAS = 1;
using DTYPE_X1 = int; using DTYPE_X2 = int; using DTYPE_Y = int; using DTYPE_BIAS = int;
struct layoutA {}; struct layoutB {}; struct layoutC {};
struct BatchMatMulV3IterBatchBasicTilingData {};
struct FusionOp { struct Params {}; };
#define GET_TILING_DATA_WITH_STRUCT(Type, name, address) Type name{}
bool called = false;
namespace MatmulV3Advanced {
constexpr bool kTensorCVSplitAcrossAivs = kExpectIterBatchKernel;
}
namespace BatchMatMulV3Advanced {
template<class A, class B, class C, class Bias, class LA, class LB, class LC, class Fusion>
void BatchMatMulIterBatchCVKernel(void *, void *, void *, void *, const BatchMatMulV3IterBatchBasicTilingData &,
                                  typename Fusion::Params *) { called = true; }
}
int main() {
  void *aGM = nullptr, *bGM = nullptr, *biasGM = nullptr, *cGM = nullptr;
  FusionOp::Params p;
  FusionOp::Params *param = &p;
  if constexpr (false) {
)";
  const std::string check = "\n}\nreturn called == kExpectIterBatchKernel ? 0 : 1;\n}\n";
  for (const bool split_across_aivs : {false, true}) {
    const std::string config =
        std::string("constexpr bool kExpectIterBatchKernel = ") + (split_across_aivs ? "true;\n" : "false;\n");
    EXPECT_TRUE(CompileAndRunCode(config + fixture + branch + check)) << split_across_aivs;
  }
}

namespace {
constexpr char kSingleMBlockKDeclarations[] = R"(#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>
#include <cassert>
#include <iostream>
namespace ge {enum {DT_FLOAT, DT_FLOAT16, FORMAT_ND, FORMAT_NZ};}
namespace fe {enum class LocalMemType {L2,L1}; struct PlatFormInfos {uint64_t l2=134217728,l1=524288;};}
enum class L2CacheMode:uint32_t {L2_CACHE_DEFAULT=0,A_L2_CACHE_DISABLE=1,B_L2_CACHE_DISABLE=2,ALL_L2_CACHE_DISABLE=3};
struct MatMulV3BasicTilingData {
  uint32_t m=128,n=6144,k=12920,mL1=128,nL1=192,mTailCnt=1,mBaseTailSplitCnt=1;
  uint32_t baseM=128,baseN=192,baseK=32,kL1=128,nTailCnt=1,nBaseTailSplitCnt=1,rowStride=1,innerBatch=1;
  uint8_t l1BufferNum=2,l0cDB=2,mmadParam=1;
  L2CacheMode l2CacheDisable=L2CacheMode::L2_CACHE_DEFAULT;
};
struct MatMulAttrs {bool enable_hf32=true,transpose_x1=false,transpose_x2=true;};
struct TensorInfo {std::vector<int64_t> strides;};
struct TilingRequest {
  bool is_batch=false;int data_type=ge::DT_FLOAT,format=ge::FORMAT_ND;MatMulAttrs matmul_attrs;
  std::vector<TensorInfo> inputs=std::vector<TensorInfo>(2);
};
struct TilingResult {int64_t tiling_key=0x42;std::vector<uint8_t> tiling_data;};
template<class T>bool CopyExactTilingData(const TilingResult &r,size_t len,T &v){if(len!=sizeof(T))return false;std::memcpy(&v,r.tiling_data.data(),len);return true;}
uint64_t GetLocalMemSize(fe::PlatFormInfos &p,fe::LocalMemType type,const char *,const char *){return type==fe::LocalMemType::L2?p.l2:p.l1;}
)";

constexpr char kSingleMBlockKCapacityChecks[] = R"(
int main() {
  constexpr uint64_t kKiB=1024;
  // Two FP32 stages, each holding A[128,K], B[192,K] and a 192-element Bias.
  constexpr uint64_t kL1ForK160=((128+192)*160+192)*sizeof(float)*2;
  const uint64_t capacities[]={0,256*kKiB,kL1ForK160-1,kL1ForK160,512*kKiB,768*kKiB};
  const uint32_t expected[]={128,128,128,160,192,288};
  for (size_t i=0; i<6; ++i) {
    TilingRequest q;fe::PlatFormInfos p;MatMulV3BasicTilingData t;
    p.l1=capacities[i];t.nL1=t.baseN=192;t.baseM=128;
    auto wanted=t;wanted.kL1=expected[i];
    GrowSingleMBlockK(q,p,t);
    if (std::memcmp(&t,&wanted,sizeof(t))!=0) return i+1;
    GrowSingleMBlockK(q,p,t);
    if (std::memcmp(&t,&wanted,sizeof(t))!=0) return i+101;
  }
  return 0;
}
)";

constexpr char kSingleMBlockKLayoutChecks[] = R"(
enum class LayoutCase {
  kNative,kSingleL1Buffer,kSingleL0CBuffer,kHf32Disabled,kDifferentBaseM,kDifferentBaseN,
  kZeroBaseK,kZeroL1K,kUnalignedL1K,kSplitNTail,kSplitNBaseTail,kStridedRows,kInnerBatch,
  kPaddedA,kStridedB,kInvalidStrideRank,kInsufficientL1,kShortK,kUnchangedRounds,
  kExplicitContiguous,kNativeDenseMetadata,kNativeFullTransfers,kBothFullTransfers,kCount
};
int main() {
  // floor((512KiB/2 - 192*4) / ((128+192)*4) / 32)*32 = 192.
  constexpr uint32_t kExpectedKL1=192;
  for (int index=0; index<static_cast<int>(LayoutCase::kCount); ++index) {
    const auto scenario=static_cast<LayoutCase>(index);
    TilingRequest q;fe::PlatFormInfos p;MatMulV3BasicTilingData t;
    t.nL1=t.baseN=192;t.baseM=128;
    switch (scenario) {
      case LayoutCase::kSingleL1Buffer:t.l1BufferNum=1;break;
      case LayoutCase::kSingleL0CBuffer:t.l0cDB=1;break;
      case LayoutCase::kHf32Disabled:t.mmadParam=0;break;
      case LayoutCase::kDifferentBaseM:t.baseM=64;break;
      case LayoutCase::kDifferentBaseN:t.baseN=96;break;
      case LayoutCase::kZeroBaseK:t.baseK=0;break;
      case LayoutCase::kZeroL1K:t.kL1=0;break;
      case LayoutCase::kUnalignedL1K:t.kL1=127;break;
      case LayoutCase::kSplitNTail:t.nTailCnt=2;break;
      case LayoutCase::kSplitNBaseTail:t.nBaseTailSplitCnt=2;break;
      case LayoutCase::kStridedRows:t.rowStride=2;break;
      case LayoutCase::kInnerBatch:t.innerBatch=2;break;
      case LayoutCase::kPaddedA:q.inputs[0].strides={12921,1};break;
      case LayoutCase::kStridedB:q.inputs[1].strides={12920,2};break;
      case LayoutCase::kInvalidStrideRank:q.inputs[1].strides={1};break;
      case LayoutCase::kInsufficientL1:p.l1=1535;break;
      case LayoutCase::kShortK:t.k=64;break;
      case LayoutCase::kUnchangedRounds:t.k=193;t.kL1=192;break;
      case LayoutCase::kExplicitContiguous:q.inputs[0].strides=q.inputs[1].strides={12920,1};break;
      case LayoutCase::kNativeDenseMetadata:t.rowStride=t.k;t.innerBatch=0;break;
      case LayoutCase::kNativeFullTransfers:t.k=12928;break;
      case LayoutCase::kBothFullTransfers:t.k=12288;break;
      default:break;
    }
    auto expected=t;
    if (scenario==LayoutCase::kNative || scenario==LayoutCase::kExplicitContiguous ||
        scenario==LayoutCase::kNativeDenseMetadata) expected.kL1=kExpectedKL1;
    GrowSingleMBlockK(q,p,t);
    if (std::memcmp(&t,&expected,sizeof(t))!=0) return index+1;
  }
  return 0;
}
)";
}  // namespace

TEST_F(TestCodegenTiling, SingleMBlockKUsesPlatformL1Capacity) {
  const auto &wrapper = kCubeKernelTilingWrapperCppValue;
  const auto begin = wrapper.find("bool CanGrowSingleMBlockK(");
  ASSERT_NE(begin, std::string::npos);
  const auto end = wrapper.find("\nvoid OptimizeSingleMBlockTiling(", begin);
  ASSERT_NE(end, std::string::npos);
  EXPECT_TRUE(CompileAndRunCode(kSingleMBlockKDeclarations + wrapper.substr(begin, end - begin) +
                                kSingleMBlockKCapacityChecks));
}

TEST_F(TestCodegenTiling, SingleMBlockKPreservesNativeBufferLayoutAndAccumulation) {
  const auto &wrapper = kCubeKernelTilingWrapperCppValue;
  const auto begin = wrapper.find("bool CanGrowSingleMBlockK(");
  ASSERT_NE(begin, std::string::npos);
  const auto end = wrapper.find("\nvoid OptimizeSingleMBlockTiling(", begin);
  ASSERT_NE(end, std::string::npos);
  EXPECT_TRUE(
      CompileAndRunCode(kSingleMBlockKDeclarations + wrapper.substr(begin, end - begin) + kSingleMBlockKLayoutChecks));
}

namespace {
constexpr char kSingleMBlockTilingAdmissionChecks[] = R"(
enum class AdmissionCase {
  kNative,kBmm,kFp16,kNz,kHf32Off,kATransposed,kBNotTransposed,kOtherKey,kMultipleMBlocks,
  kSplitMTail,kSplitMBaseTail,kSingleNBlock,kSmallB,kUnknownL2,kZeroM,kZeroK,kALargerThanL2,
  kAL2Disabled,kBL2Disabled,kAllL2Disabled,kMalformedTiling,kZeroML1,kShortK,
  kBJustBelowL2,kBExactlyL2,kBJustAboveL2,kAExactlyL2,kAJustAboveL2,kOverflowK,
  kBasicKey,kMOne,kMLessThanBlock,kUnknownL1,kFullyTransferredK,kAL2DisabledFullK,
  kBL2DisabledFullK,kAllL2DisabledFullK,kPaddedInput,kSingleL1Buffer,kCount
};
int main() {
  for (int index=0; index<static_cast<int>(AdmissionCase::kCount); ++index) {
    const auto scenario=static_cast<AdmissionCase>(index);
    TilingRequest q;fe::PlatFormInfos p;MatMulV3BasicTilingData t;TilingResult r;
    bool grow=false,cache=false;
    switch (scenario) {
      case AdmissionCase::kNative:grow=cache=true;break;
      case AdmissionCase::kBmm:q.is_batch=true;break;
      case AdmissionCase::kFp16:q.data_type=ge::DT_FLOAT16;break;
      case AdmissionCase::kNz:q.format=ge::FORMAT_NZ;break;
      case AdmissionCase::kHf32Off:q.matmul_attrs.enable_hf32=false;break;
      case AdmissionCase::kATransposed:q.matmul_attrs.transpose_x1=true;break;
      case AdmissionCase::kBNotTransposed:q.matmul_attrs.transpose_x2=false;break;
      case AdmissionCase::kOtherKey:r.tiling_key=0x7042;break;
      case AdmissionCase::kMultipleMBlocks:t.m=t.mL1+1;break;
      case AdmissionCase::kSplitMTail:t.mTailCnt=2;break;
      case AdmissionCase::kSplitMBaseTail:t.mBaseTailSplitCnt=2;break;
      case AdmissionCase::kSingleNBlock:t.n=t.nL1;break;
      case AdmissionCase::kSmallB:t.n=2048;break;
      case AdmissionCase::kUnknownL2:p.l2=0;break;
      case AdmissionCase::kZeroM:t.m=0;break;
      case AdmissionCase::kZeroK:t.k=0;break;
      case AdmissionCase::kALargerThanL2:t.m=t.mL1=4096;break;
      case AdmissionCase::kAL2Disabled:t.l2CacheDisable=L2CacheMode::A_L2_CACHE_DISABLE;grow=cache=true;break;
      case AdmissionCase::kBL2Disabled:t.l2CacheDisable=L2CacheMode::B_L2_CACHE_DISABLE;grow=cache=true;break;
      case AdmissionCase::kAllL2Disabled:t.l2CacheDisable=L2CacheMode::ALL_L2_CACHE_DISABLE;grow=cache=true;break;
      case AdmissionCase::kZeroML1:t.mL1=0;break;
      case AdmissionCase::kShortK:t.k=128;break;
      case AdmissionCase::kBJustBelowL2:t.k=8192;t.n=4095;break;
      case AdmissionCase::kBExactlyL2:t.k=8192;t.n=4096;break;
      case AdmissionCase::kBJustAboveL2:t.k=8192;t.n=4097;cache=true;break;
      case AdmissionCase::kAExactlyL2:t.m=t.mL1=4096;t.n=8192;t.k=8192;cache=true;break;
      case AdmissionCase::kAJustAboveL2:t.m=t.mL1=4097;t.n=8192;t.k=8192;break;
      case AdmissionCase::kOverflowK:t.k=UINT32_MAX;break;
      case AdmissionCase::kBasicKey:r.tiling_key=1;break;
      case AdmissionCase::kMOne:t.m=1;grow=cache=true;break;
      case AdmissionCase::kMLessThanBlock:t.m=127;grow=cache=true;break;
      case AdmissionCase::kUnknownL1:p.l1=0;cache=true;break;
      case AdmissionCase::kFullyTransferredK:t.k=12928;cache=true;break;
      case AdmissionCase::kAL2DisabledFullK:t.k=12928;t.l2CacheDisable=L2CacheMode::A_L2_CACHE_DISABLE;cache=true;break;
      case AdmissionCase::kBL2DisabledFullK:t.k=12928;t.l2CacheDisable=L2CacheMode::B_L2_CACHE_DISABLE;cache=true;break;
      case AdmissionCase::kAllL2DisabledFullK:t.k=12928;t.l2CacheDisable=L2CacheMode::ALL_L2_CACHE_DISABLE;cache=true;break;
      case AdmissionCase::kPaddedInput:q.inputs[0].strides={12921,1};cache=true;break;
      case AdmissionCase::kSingleL1Buffer:t.l1BufferNum=1;cache=true;break;
      default:break;
    }
    r.tiling_data.resize(sizeof(t));std::memcpy(r.tiling_data.data(),&t,sizeof(t));
    if (scenario==AdmissionCase::kMalformedTiling) r.tiling_data.pop_back();
    auto expected=r;
    if (grow) t.kL1=192;
    if (cache && t.l2CacheDisable==L2CacheMode::L2_CACHE_DEFAULT) {
      t.l2CacheDisable=L2CacheMode::B_L2_CACHE_DISABLE;
    } else if (cache && t.l2CacheDisable==L2CacheMode::A_L2_CACHE_DISABLE) {
      t.l2CacheDisable=L2CacheMode::ALL_L2_CACHE_DISABLE;
    }
    if (grow || cache) std::memcpy(expected.tiling_data.data(),&t,sizeof(t));
    OptimizeSingleMBlockTiling(q,p,r);
    if (r.tiling_data!=expected.tiling_data || r.tiling_key!=expected.tiling_key) return index+1;
    OptimizeSingleMBlockTiling(q,p,r);
    if (r.tiling_data!=expected.tiling_data) return index+101;
  }
  return 0;
}
)";
}  // namespace

TEST_F(TestCodegenTiling, SingleMBlockTilingAppliesCachePolicyAndPreservesOtherTemplates) {
  const auto &wrapper = kCubeKernelTilingWrapperCppValue;
  const auto begin = wrapper.find("bool CanGrowSingleMBlockK(");
  ASSERT_NE(begin, std::string::npos);
  const auto end = wrapper.find("\nvoid AlignStreamKSlice(", begin);
  ASSERT_NE(end, std::string::npos);
  EXPECT_TRUE(CompileAndRunCode(kSingleMBlockKDeclarations + wrapper.substr(begin, end - begin) +
                                kSingleMBlockTilingAdmissionChecks));
}

TEST_F(TestCodegenTiling, GeDynamicMmNBroadcastKeepsVectorWidthAndRowBudgetConsistent) {
  for (const auto mode : {ascir::CvBroadcastShapeMode::kDynamicN, ascir::CvBroadcastShapeMode::kDynamic}) {
    SCOPED_TRACE(static_cast<int>(mode));
    af::AscGraph graph("ge_dynamic_mm_n_broadcast");
    ascir::ShareGraph::CreateMatmulOutputBroadcastGraph(graph, mode);
    optimize::Optimizer optimizer(optimize::OptimizerOptions{});
    ascir::FusedScheduledResult fused;
    ASSERT_EQ(optimizer.Optimize(graph, fused), af::SUCCESS);
    ASSERT_TRUE(ascgen_utils::IsCubeUBFusedScheduled(fused));
    ASSERT_TRUE(ascgen_utils::UseCvNRowBatch(fused));
    ASSERT_FALSE(ascgen_utils::HasOnlyBmmNBroadcast(fused));
    codegen::Codegen generator(codegen::CodegenOptions{});
    codegen::CodegenResult generated;
    const std::map<std::string, std::string> shape_info{{"m", "4640"}, {"n", "5555"}, {"k", "128"}};
    ASSERT_EQ(generator.Generate(shape_info, fused, generated), af::SUCCESS);
    EXPECT_NE(generated.tiling.find("uint32_t cv_selected_rows = cv_row_capacity;"), std::string::npos);
    EXPECT_NE(generated.tiling.find("tiling->cube_m_stage_size = cv_selected_rows;"), std::string::npos);
    // Queue storage and callback traversal must use the same rows x N-width contract.
    EXPECT_NE(generated.tiling.find("uint32_t cv_width = GetCvUbStageSize("), std::string::npos);
    EXPECT_NE(generated.tiling.find("tiling->stage_size_name = cv_width * tiling->cube_m_stage_size;"),
              std::string::npos);
    EXPECT_NE(generated.kernel.find("row += cv_m_size"), std::string::npos);
    EXPECT_NE(generated.kernel.find("cv_m_size = KernelUtils::Max(int64_t{1}, stage_size_type);"), std::string::npos);
    EXPECT_NE(generated.kernel.find("stage_size_type = static_cast<int64_t>(params.cube_m_stage_size);"),
              std::string::npos);
    EXPECT_EQ(generated.kernel.find("row += 1)"), std::string::npos);
  }
}

namespace {
std::string CreateFullNRetryCompileFixture() {
  return R"(
#include <algorithm>
#include <cstdint>
#include <climits>
static int32_t alignment = 32;
static bool reject_retry = false;
static uint32_t calls = 0;
void set_g_basen_basem_align(int32_t value) { alignment = value; }
struct Data {
  uint32_t width = 608;
  uint32_t budget = 2551;
  uint32_t marker = 7;
  void set_ub_size(uint32_t value) { budget = value; }
};
struct Tiling { Data tiling_data; };
uint32_t GetCvUbStageSize(const Data &data, uint32_t) { return data.width; }
namespace optiling {
bool GetTiling(Data &data, uint32_t) {
  ++calls;
  data.marker = 99;
  if (reject_retry || static_cast<uint64_t>(alignment) * 4U > data.budget) { return false; }
  data.width = static_cast<uint32_t>(alignment);
  return true;
}
}

)";
}
}  // namespace

TEST_F(TestCodegenTiling, GeDynamicMmFullNRetryKeepsRowBudgetAndOriginalCandidate) {
  af::AscGraph graph("ge_dynamic_mm_full_n_retry");
  ascir::ShareGraph::CreateMatmulOutputBroadcastGraph(graph, ascir::CvBroadcastShapeMode::kDynamicN);
  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  ascir::FusedScheduledResult fused;
  ASSERT_EQ(optimizer.Optimize(graph, fused), af::SUCCESS);
  const auto files = this->Generate(fused, {{"n", "5555"}}, "", "0");
  const auto &host = files.at(codegen::kTilingDefAndConstIdentify);
  const auto start = host.find("      uint32_t cv_width = GetCvUbStageSize(");
  ASSERT_NE(start, std::string::npos);
  const auto end = host.find("      tiling->stage_size_name = cv_width;", start);
  ASSERT_NE(end, std::string::npos);
  const auto selection = host.substr(start, end - start);
  const std::string fixture = CreateFullNRetryCompileFixture() + R"(
int main() {
  for (int scenario = 0; scenario < 6; ++scenario) {
    Tiling data;
    auto tiling = &data;
    const uint64_t cv_cube_reserve = 6208;
    struct Limit { uint32_t ub_size = 254000; } resource;
    auto limit = &resource;
    const uint32_t cv_row_capacity = 97;
    const int64_t n = scenario == 2 ? 0 : (scenario == 4 ? 257 : (scenario == 5 ? INT64_MAX : 5555));
    if (scenario == 3) { data.tiling_data.width = 17; }
    reject_retry = scenario == 1;
    calls = 0;
    bool selected = false;
    for (uint32_t ub_case = 0; ub_case < 1; ++ub_case) {
)";
  const std::string check = R"(
      selected = true;
      if (scenario == 0) {
        if (cv_selected_rows != 6 || cv_width != 5568 || data.tiling_data.marker != 99 ||
            static_cast<uint64_t>(cv_selected_rows) * cv_width * 4U > limit->ub_size - 256U - cv_cube_reserve) {
          return 1;
        }
      } else if (cv_selected_rows != cv_row_capacity || cv_width != 608 ||
                 data.tiling_data.width != 608 || data.tiling_data.budget != 2551 || data.tiling_data.marker != 7) {
        return 2;
      }
    }
    if (alignment != 32 || selected != (scenario != 3) ||
        (scenario >= 2 && calls != 0)) { return 3; }
  }
  return 0;
}
)";
  EXPECT_TRUE(CompileAndRunCode(fixture + selection + check));
}

TEST_F(TestCodegenTiling, EmuBf16x9CommonParticipatesInAllMixedLaunchBlocks) {
  std::stringstream ss;
  codegen::AppendCvSafetyMixModeHelperDefs(ss, false, false);
  codegen::AppendCvUbSupportedKeyHelperDef(ss, "false", false);
  const std::string main = R"(
#include <cstdint>
int main() {
  for (int64_t key : {0x8002LL, 0x8012LL, 0x8042LL, 0x8052LL}) {
    if (is_cv_safety_fusion_mode(key) != 1 || !is_cv_safety_blockidx_scheduled_mode(key) ||
        is_cv_safety_aiv_only_mode(key) || is_cv_ub_supported_key(key)) {
      return 1;
    }
  }
  return is_cv_safety_mix_mode(2) || !is_cv_ub_supported_key(2) ? 2 : 0;
}
)";
  EXPECT_TRUE(CompileAndRunCode("#include <cstdint>\n#include <initializer_list>\n" + ss.str() + main));
}

TEST_F(TestCodegenTiling, CvAivOnlyKeyDependsOnMatMulType) {
  EXPECT_TRUE(codegen::IsCvSafetyAivOnlyKey(0x4001, false));
  EXPECT_FALSE(codegen::IsCvSafetyAivOnlyKey(0x4001, true));
  EXPECT_TRUE(codegen::IsCvSafetyAivOnlyKey(513, true));
  EXPECT_FALSE(codegen::IsCvSafetyAivOnlyKey(2, false));
}

TEST_F(TestCodegenTiling, CvNativeBudgetUsesActualExecutionMode) {
  af::AscGraph graph("native_mode_budget");
  CreateBatchMatmulElemwiseFusedGraph(graph);
  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  ascir::FusedScheduledResult fused;
  ASSERT_EQ(optimizer.Optimize(graph, fused), af::SUCCESS);
  std::stringstream helpers;
  codegen::AppendCvCoreLimitHelperDefs(helpers, fused);
  const std::string prefix = R"(
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
char diagnostic[256] = {};
#define OP_LOGE(name, ...) std::snprintf(diagnostic, sizeof(diagnostic), __VA_ARGS__)
)";
  const std::string check = R"(
int main() {
  uint32_t c = 1, v = 64;
  if (!NormalizeCvCoreLimit(c, v, 32, 64) || c != 1 || v != 64) { return 1; }
  c = 32; v = 1;
  if (!NormalizeCvCoreLimit(c, v, 32, 64) || c != 32 || v != 1) { return 2; }
  c = 5; v = 7;
  if (!NormalizeCvCoreLimit(c, v, 32, 64, true) || c != 3 || v != 6) { return 3; }
  c = 1; v = 1;
  if (diagnostic[0] != 0) { return 4; }
  if (NormalizeCvCoreLimit(c, v, 32, 64, true) || std::strstr(diagnostic, "MIX_1_2") == nullptr) { return 5; }
  if (NormalizeCvCoreLimit(c, v, 0, 2) || std::strstr(diagnostic, "Cube=0") == nullptr ||
      std::strstr(diagnostic, "MIX") != nullptr) { return 6; }
  if (NormalizeCvCoreLimit(c, v, 8, 0) || std::strstr(diagnostic, "Vector=0") == nullptr ||
      std::strstr(diagnostic, "MIX") != nullptr) { return 7; }
  return 0;
}
)";
  EXPECT_TRUE(CompileAndRunCode(prefix + helpers.str() + check));
  std::stringstream native_helpers;
  codegen::AppendCvSafetyMixModeHelperDefs(native_helpers, false);
  const std::string static_limits =
      "#define CUBE_TILING_KEY 16385\n#define CV_COMPILED_AIC_LIMIT 1U\n#define CV_COMPILED_AIV_LIMIT 1U\n";
  const std::string check_static_limits = R"(
int main() {
  uint32_t c = 40, v = 80, ratio = 0;
  if (!GetCvCoreLimits(&c, &v, &ratio) || c != 1 || v != 1 || ratio != 2) { return 1; }
  if (GetCvCoreLimits(nullptr, &v, &ratio)) { return 2; }
  return 0;
}
)";
  EXPECT_TRUE(CompileAndRunCode(prefix + static_limits + native_helpers.str() + helpers.str() + check_static_limits));
}

namespace {
namespace semantic_fixture {
inline af::AscGraph CreateNativeLayerNormReduceGraph(const std::string &name, int64_t tail_size) {
  using namespace af::ascir_op;
  af::AscGraph graph(name.c_str());
  auto s0 = graph.CreateSizeVar("s0");
  const af::Expression tail = af::Symbol(tail_size);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", tail);

  Data x_op("x", graph);
  x_op.y.dtype = ge::DT_FLOAT;
  x_op.ir_attr.SetIndex(0);

  Load load_op("load");
  load_op.x = x_op.y;
  load_op.attr.sched.axis = {z0.id, z1.id};
  *load_op.y.axis = {z0.id, z1.id};
  *load_op.y.repeats = {s0, tail};
  *load_op.y.strides = {tail, af::ops::One};
  load_op.y.dtype = ge::DT_FLOAT;

  Sum sum_op("sum");
  sum_op.ir_attr.SetNative_layernorm_reduce(true);
  sum_op.x = load_op.y;
  sum_op.attr.sched.axis = {z0.id, z1.id};
  *sum_op.y.axis = {z0.id, z1.id};
  *sum_op.y.repeats = {s0, af::ops::One};
  *sum_op.y.strides = {af::ops::One, af::ops::Zero};
  sum_op.y.dtype = ge::DT_FLOAT;

  Store store_op("store");
  store_op.x = sum_op.y;
  store_op.attr.sched.axis = {z0.id, z1.id};
  *store_op.y.axis = {z0.id, z1.id};
  *store_op.y.repeats = {s0, af::ops::One};
  *store_op.y.strides = {af::ops::One, af::ops::Zero};
  store_op.y.dtype = ge::DT_FLOAT;

  Output y_op("y");
  y_op.x = store_op.y;
  y_op.y.dtype = ge::DT_FLOAT;
  y_op.ir_attr.SetIndex(0);
  return graph;
}

struct SplitGraph {
  static void CreateSplitAscGraph(af::AscGraph &graph, const std::vector<std::string> &dim_sizes,
                                  af::DataType dtype = af::DT_INT32) {
    af::ascir_op::Data x0("split_data0", graph);
    x0.ir_attr.SetIndex(0);
    x0.y.dtype = dtype;

    af::ascir_op::Load load_0("load0");
    load_0.x = x0.y;
    load_0.y.dtype = dtype;

    af::ascir_op::Split split("split");
    split.InstanceOutputy(2U);  // 需要先指定输出个数
    split.x = load_0.y;

    split.y[0].dtype = dtype;
    split.y[1].dtype = dtype;

    af::ascir_op::Store x_out("store");
    x_out.x = split.y[0];
    x_out.y.dtype = dtype;

    af::ascir_op::Store x_out2("store1");
    x_out2.x = split.y[1];
    x_out2.y.dtype = dtype;

    af::ascir_op::Output y("output");
    y.x = x_out.y;
    y.ir_attr.SetIndex(0);
    y.y.dtype = dtype;

    af::ascir_op::Output y2("output1");
    y2.x = x_out2.y;
    y2.ir_attr.SetIndex(1);
    y2.y.dtype = dtype;

    ConstructVVAscGraphAxisInfo(graph, dim_sizes);
    auto split_node = graph.FindNode("split");
    auto size = split_node->attr.sched.axis.size();
    auto repeats = split_node->outputs()[0]->attr.repeats;
    repeats[size - 1] = repeats[size - 1] + repeats[size - 1];
    auto strides = split_node->outputs()[0]->attr.strides;
    for (int i = dim_sizes.size() - 2; i >= 0; i--) {
      strides[i] = af::sym::Mul(repeats[i + 1], strides[i + 1]);
    }
    auto repeat_string = af::ToString(repeats).c_str();

    auto store_node = graph.FindNode("load0");
    store_node->outputs()[0]->attr.strides = strides;
    store_node->outputs()[0]->attr.repeats = repeats;

    auto data_node = graph.FindNode("split_data0");
    data_node->outputs()[0]->attr.strides = strides;
    data_node->outputs()[0]->attr.repeats = repeats;
  }

  static void ConstructVVAscGraphAxisInfo(af::AscGraph &graph, const std::vector<std::string> &dim_sizes) {
    std::vector<int64_t> axis;
    std::vector<af::Expression> repeats;
    std::vector<af::Expression> strides;
    auto ONE = af::Symbol(1);

    // 构造符号、轴信息
    for (size_t i = 0; i < dim_sizes.size(); i++) {
      af::Expression sym_s;
      if (dim_sizes[i][0] == 's') {
        sym_s = graph.CreateSizeVar(dim_sizes[i]);
      } else {
        sym_s = af::Symbol(std::atoi(dim_sizes[i].c_str()));
      }
      std::string sym_str = "s" + std::to_string(i);
      std::string axis_str = "z" + std::to_string(i);
      auto aixs_z = graph.CreateAxis(axis_str.c_str(), sym_s);
      axis.push_back(aixs_z.id);
      repeats.push_back(sym_s);
      strides.push_back(ONE);
    }
    // 计算每个轴的stride
    for (int32_t i = static_cast<int32_t>(dim_sizes.size()) - 2; i >= 0; i--) {
      strides[i] = af::sym::Mul(repeats[i + 1], strides[i + 1]);
    }
    // 将原始轴信息设置到图中所有节点上
    for (auto node : graph.GetAllNodes()) {
      node->attr.sched.axis = axis;
      auto name_string = node->GetNamePtr();
      auto node_output_size = node->outputs().size();
      for (auto output_attr : node->outputs()) {
        output_attr->attr.axis = axis;
        output_attr->attr.repeats = repeats;
        output_attr->attr.strides = strides;
      }
    }
  }
};
template <typename Op>
void SetLoadToNddmaLayout(Op &op, const std::vector<int64_t> &axes, const std::vector<af::Expression> &repeats,
                          const std::vector<af::Expression> &strides) {
  op.attr.sched.axis = axes;
  *op.y.axis = axes;
  op.y.dtype = af::DT_FLOAT;
  *op.y.repeats = repeats;
  *op.y.strides = strides;
}

inline af::AscGraph CreateLoadToNddmaGraph() {
  using namespace af::ascir_op;
  using namespace af::ops;
  af::AscGraph graph("gen_transpose_load");

  auto s0 = graph.CreateSizeVar(129);
  auto s1 = graph.CreateSizeVar(32);
  auto s2 = graph.CreateSizeVar(32);
  auto s3 = graph.CreateSizeVar(68);

  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);
  auto z3 = graph.CreateAxis("z3", s3);

  const std::vector<int64_t> axes{z0.id, z1.id, z2.id, z3.id};
  Data data0("data0", graph);
  data0.y.dtype = af::DT_FLOAT;
  data0.ir_attr.SetIndex(0);

  Data data1("data1", graph);
  data1.y.dtype = af::DT_FLOAT;
  data1.ir_attr.SetIndex(1);

  Load load0("load0");
  load0.x = data0.y;
  SetLoadToNddmaLayout(load0, axes, {s0, s1, s2, s3}, {s1 * s2 * s3, s2 * s3, s3, One});

  Load load1("load1");
  load1.x = data1.y;
  SetLoadToNddmaLayout(load1, axes, {s0, s1, s2, One}, {s1 * s2, s2, One, Zero});

  Broadcast broadcast1("broadcast1");
  broadcast1.x = load1.y;
  SetLoadToNddmaLayout(broadcast1, axes, {s0, s1, s2, s3}, {s1 * s2 * s3, s2 * s3, s3, One});

  Mul mul0("mul0");
  mul0.x1 = load0.y;
  mul0.x2 = broadcast1.y;
  SetLoadToNddmaLayout(mul0, axes, {s0, s1, s2, s3}, {s1 * s2 * s3, s2 * s3, s3, One});

  Sum sum0("sum0");
  sum0.x = mul0.y;
  SetLoadToNddmaLayout(sum0, axes, {s0, One, One, s3}, {s3, Zero, Zero, One});

  Store store_op("store");
  store_op.x = sum0.y;
  SetLoadToNddmaLayout(store_op, axes, {s0, One, One, s3}, {s3, Zero, Zero, One});

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT;
  output_op.ir_attr.SetIndex(8);

  return graph;
}

}  // namespace semantic_fixture
}  // namespace

namespace {
// Execute the same ATT lookup generated from the complete, real model group.  An empty
// name_status is the schema's exact-name representation; unavailable and ambiguous are explicit.
void ExpectAttSemanticLookup(const att::TilingModelInfo &models, uint32_t key, const std::string &name,
                             uint32_t graph_id, uint32_t result_id, uint32_t group_id) {
  att::TilingCodeGenConfig config;
  config.tiling_data_type_name = "Data";
  att::HighPerfTilingCodeGenImpl generator("test", config, models, {}, true);
  ASSERT_EQ(generator.GenTemplateSemanticInfos(), af::SUCCESS);
  const std::string source =
      R"(
#define CheckCachedLogLevel(level) true
#define ATT_FINAL_TILING_LOGI(op, fmt, value) (void)0
#define OP_NAME "test"
)" + att::final_tiling::GenFinalTilingLogHelpers(false) +
      R"(
struct Data { uint32_t key; uint32_t get_tiling_key() const { return key; } };
)" + generator.tiling_func_.GetOutputStr() +
      "\nint main() {\n  Data data{" + std::to_string(key) +
      "U}; const auto infos = GetTemplateSemanticInfos(data);\n" +
      "  if (infos.size() != 1U || infos[0].semantic_name != \"" + name +
      "\" || !infos[0].name_status.empty()) { return 1; }\n" + "  if (infos[0].graph != " + std::to_string(graph_id) +
      "U || infos[0].result != " + std::to_string(result_id) + "U || infos[0].group != " + std::to_string(group_id) +
      "U || infos[0].tiling_key != " + std::to_string(key) + "U) { return 2; }\n  return 0;\n}\n";
  ASSERT_TRUE(CompileAndRunCode(source));
}

void ExpectCandidateApi(const ascir::FusedScheduledResult &schedule, const att::FusedParsedScheduleResult &models,
                        const std::string &kernel, size_t result, size_t group, size_t candidate,
                        const std::string &node_name, const std::string &api_name, const std::string &feature,
                        const std::string &semantic_name) {
  const auto &impls = schedule.node_idx_to_scheduled_results.at(0).at(result).schedule_groups.at(group).impl_graphs;
  ASSERT_LT(candidate, impls.size());
  const auto &impl = impls[candidate];
  const auto node = impl.FindNode(node_name.c_str());
  ASSERT_NE(node, nullptr);
  const auto api = codegen::CodegenApiParam::TryGetNodeApiParam(node);
  ASSERT_NE(api, nullptr);
  EXPECT_EQ(api->api_name, api_name);
  EXPECT_EQ(api->semantic_feature, feature);
  EXPECT_NE(kernel.find(api_name), std::string::npos);
  const auto &group_models = models.at(0).at(result).groups_tiling_model_info.at(group);
  ASSERT_LT(candidate, group_models.size());
  const auto &model = group_models[candidate];
  EXPECT_EQ(model.graph_name, impl.GetName());
  EXPECT_EQ(model.semantic_name, semantic_name);
  ExpectAttSemanticLookup(group_models, model.tiling_case_id, semantic_name, 0U, result, group);
}

void ExpectRandSemanticCandidate(const af::ComputeGraphPtr &input, const std::string &node_name,
                                 const std::string &emitted_api, const std::string &feature,
                                 const std::string &semantic_name) {
  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  ascir::FusedScheduledResult schedule;
  ASSERT_EQ(optimizer.Optimize(input, schedule), af::SUCCESS);
  codegen::Codegen codegen(codegen::CodegenOptions{});
  std::string kernel;
  ASSERT_EQ(codegen.GenerateKernel(schedule, kernel, true), af::SUCCESS);
  att::FusedParsedScheduleResult models;
  ASSERT_EQ(att::GetModelInfoMap(schedule, {}, models), af::SUCCESS);
  const auto &impls = schedule.node_idx_to_scheduled_results.at(0).at(0).schedule_groups.at(0).impl_graphs;
  ASSERT_FALSE(impls.empty());
  const auto node = impls[0].FindNode(node_name.c_str());
  ASSERT_NE(node, nullptr);
  const auto api = codegen::CodegenApiParam::TryGetNodeApiParam(node);
  ASSERT_NE(api, nullptr);
  EXPECT_EQ(api->semantic_feature, feature);
  EXPECT_NE(kernel.find(emitted_api + "("), std::string::npos);
  const auto &group_models = models.at(0).at(0).groups_tiling_model_info.at(0);
  ASSERT_FALSE(group_models.empty());
  const auto &model = group_models[0];
  EXPECT_EQ(model.semantic_name, semantic_name);
  ExpectAttSemanticLookup(group_models, model.tiling_case_id, semantic_name, 0U, 0U, 0U);
}
}  // namespace

TEST_F(TestCodegenTiling, SemanticE2eReduceBroadcastAndNddma) {
  const auto input = ascir::ShareGraph::TailBrcTailReduceFusedGraph(3);
  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  ascir::FusedScheduledResult schedule;
  ASSERT_EQ(optimizer.Optimize(input, schedule), af::SUCCESS);
  codegen::Codegen codegen(codegen::CodegenOptions{});
  std::string kernel;
  ASSERT_EQ(codegen.GenerateKernel(schedule, kernel, true), af::SUCCESS);
  att::FusedParsedScheduleResult models;
  ASSERT_EQ(att::GetModelInfoMap(schedule, {}, models), af::SUCCESS);
  const std::string common = "Reduce/Common#Broadcast.Tail|AR|NoReuseSrc|MultiRound|ReuseSrc";
  ExpectCandidateApi(schedule, models, kernel, 0U, 0U, 0U, "max", "ReduceMaxExtend", "AR/NoReuseSrc/MultiRound",
                     common);
  ExpectCandidateApi(schedule, models, kernel, 0U, 0U, 0U, "brc0", "BroadcastExtend", "Broadcast.Tail", common);
  ExpectCandidateApi(schedule, models, kernel, 1U, 1U, 1U, "tail_brc_tail_reduce_test_0_r_multicore_phase_2_graph_load",
                     "DataCopyNddma", "", "Reduce/RCore@Phase2#RA|ReuseSrc|MultiRound+NDDMA.Slice");
}

TEST_F(TestCodegenTiling, SemanticE2eTransposeAndNddma) {
  const auto input = ascir::ShareGraph::SubTransposeAbsFusedGraph(3, {1, 0, 2});
  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  ascir::FusedScheduledResult schedule;
  ASSERT_EQ(optimizer.Optimize(input, schedule), af::SUCCESS);
  codegen::Codegen codegen(codegen::CodegenOptions{});
  std::string kernel;
  ASSERT_EQ(codegen.GenerateKernel(schedule, kernel, true), af::SUCCESS);
  att::FusedParsedScheduleResult models;
  ASSERT_EQ(att::GetModelInfoMap(schedule, {}, models), af::SUCCESS);
  ExpectCandidateApi(schedule, models, kernel, 0U, 0U, 0U, "transpose", "TransposeExtend", "Inner3/Total3",
                     "Transpose/UB@Reorder#Inner3|Total3");
  ExpectCandidateApi(schedule, models, kernel, 0U, 0U, 1U, "load1", "DataCopyNddma", "",
                     "Transpose/UB@Reorder+NDDMA.Transpose");
}

TEST_F(TestCodegenTiling, SemanticE2eConcatImplementations) {
  af::AscGraph graph("concat_semantic");
  ascir::ShareGraph::ConcatAscGraph(graph, {"2", "32"}, false);
  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  ascir::FusedScheduledResult schedule;
  ASSERT_EQ(optimizer.Optimize(graph, schedule), af::SUCCESS);
  codegen::Codegen codegen(codegen::CodegenOptions{});
  std::string kernel;
  ASSERT_EQ(codegen.GenerateKernel(schedule, kernel, true), af::SUCCESS);
  att::FusedParsedScheduleResult models;
  ASSERT_EQ(att::GetModelInfoMap(schedule, {}, models), af::SUCCESS);
  ExpectCandidateApi(schedule, models, kernel, 0U, 0U, 0U, "concat", "Concat", "UB/AllAligned", "Concat/UB#AllAligned");
  const auto &rewritten = schedule.node_idx_to_scheduled_results.at(0).at(1).schedule_groups.at(0).impl_graphs.at(0);
  EXPECT_EQ(rewritten.FindNode("concat"), nullptr);
  ExpectCandidateApi(schedule, models, kernel, 1U, 0U, 0U, "store", "DataCopyPadExtend", "", "Concat/GM#OffsetStore");
}

TEST_F(TestCodegenTiling, SemanticE2eIndirectLoadImplementations) {
  ASSERT_EQ(
      att::soc_perf_test::SetSocPerfTestPlatform(att::soc_perf_test::kV35AltNpuArch, att::soc_perf_test::kSocEmpty),
      af::SUCCESS);
  const auto input = ascir::ShareGraph::IndirectLoadStoreFusedGraph(
      2, 1, af::DT_FLOAT16, af::DT_INT32, ascir::IndirectLoadInputPreType::kRelu, true,
      ascir::IndirectLoadOutputPostType::kDefault, {}, {});
  optimize::Optimizer optimizer(optimize::OptimizerOptions{.graph_type = optimize::GraphType::kFusedAscBackend});
  ascir::FusedScheduledResult schedule;
  ASSERT_EQ(optimizer.Optimize(input, schedule), af::SUCCESS);
  codegen::Codegen codegen(codegen::CodegenOptions{});
  std::string kernel;
  ASSERT_EQ(codegen.GenerateKernel(schedule, kernel, true), af::SUCCESS);
  att::FusedParsedScheduleResult models;
  ASSERT_EQ(att::GetModelInfoMap(schedule, {}, models), af::SUCCESS);
  ExpectCandidateApi(schedule, models, kernel, 0U, 0U, 0U, "indirect_load", "IndirectLoad", "SIMD/RegisterGather",
                     "IndirectLoad/SIMD@RegisterGather");
  ExpectCandidateApi(schedule, models, kernel, 1U, 0U, 0U, "indirect_load", "IndirectLoad", "SIMD/GatherAPI",
                     "IndirectLoad/SIMD@GatherAPI");
  ExpectCandidateApi(schedule, models, kernel, 3U, 2U, 0U, "indirect_load", "IndirectLoad", "SK", "IndirectLoad/SK");
}

TEST_F(TestCodegenTiling, IndirectLoadModelGenerationComposesWithReduceGroups) {
  ASSERT_EQ(
      att::soc_perf_test::SetSocPerfTestPlatform(att::soc_perf_test::kV35AltNpuArch, att::soc_perf_test::kSocEmpty),
      af::SUCCESS);
  const auto input = ascir::ShareGraph::IndirectLoadStoreFusedGraph(
      2, 1, af::DT_FLOAT, af::DT_INT32, ascir::IndirectLoadInputPreType::kNone, false,
      ascir::IndirectLoadOutputPostType::kDirectStore, {401, 513}, {401, 137}, false, true);
  optimize::Optimizer optimizer(optimize::OptimizerOptions{.graph_type = optimize::GraphType::kFusedAscBackend});
  ascir::FusedScheduledResult schedule;
  ASSERT_EQ(optimizer.Optimize(input, schedule), af::SUCCESS);
  codegen::Codegen codegen(codegen::CodegenOptions{});
  std::string kernel;
  ASSERT_EQ(codegen.GenerateKernel(schedule, kernel, true), af::SUCCESS);
  att::FusedParsedScheduleResult standalone;
  ASSERT_EQ(att::GetModelInfoMap(schedule, {}, standalone), af::SUCCESS);

  // Model generation must price each node regardless of unrelated groups in the result (!3411).
  af::AscGraph reduce("independent_sum");
  ASSERT_EQ(att::GraphConstructUtils::BuildConcatGroupAscendGraphS0S1ReduceMultiTiling(reduce), af::SUCCESS);
  att::GraphConstructUtils::UpdateGraphVectorizedStride(reduce);
  for (auto &result : schedule.node_idx_to_scheduled_results.front()) {
    ascir::ScheduleGroup group;
    group.impl_graphs.push_back(reduce);
    result.schedule_groups.push_back(group);
  }
  att::FusedParsedScheduleResult combined;
  ASSERT_EQ(att::GetModelInfoMap(schedule, {}, combined), af::SUCCESS);
  size_t modeled_gathers = 0U;
  for (const auto &result : standalone.at(0)) {
    const auto &with_reduce = combined.at(0).at(result.first).groups_tiling_model_info;
    const auto &original = result.second.groups_tiling_model_info;
    for (const auto &group : original) {
      for (size_t i = 0; i < group.second.size(); ++i) {
        const auto &before = group.second[i];
        const auto &after = with_reduce.at(group.first)[i];
        EXPECT_EQ(after.objects, before.objects);
        EXPECT_EQ(after.supports_model_tuning, before.supports_model_tuning);
        if (before.has_indirect_load && before.supports_model_tuning) {
          ++modeled_gathers;
          EXPECT_FALSE(after.perf_breakdowns.empty());
        }
      }
    }
    const auto &reduce_model = with_reduce.rbegin()->second.front();
    EXPECT_FALSE(reduce_model.has_indirect_load);
    EXPECT_FALSE(reduce_model.objects.empty());
  }
  EXPECT_GT(modeled_gathers, 0U);
}

TEST_F(TestCodegenTiling, SemanticE2eBroadcastInlineV1) {
  ge::PlatformContext::GetInstance().SetPlatform("2201");
  const auto input = ascir::ShareGraph::BrcInlineFusedGraph(2);
  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  ascir::FusedScheduledResult schedule;
  ASSERT_EQ(optimizer.Optimize(input, schedule), af::SUCCESS);
  codegen::Codegen codegen(codegen::CodegenOptions{});
  std::string kernel;
  ASSERT_EQ(codegen.GenerateKernel(schedule, kernel, true), af::SUCCESS);
  att::FusedParsedScheduleResult models;
  ASSERT_EQ(att::GetModelInfoMap(schedule, {}, models), af::SUCCESS);
  const auto &impl = schedule.node_idx_to_scheduled_results.at(0).at(0).schedule_groups.at(0).impl_graphs.at(1);
  EXPECT_EQ(impl.FindNode("broadcast1"), nullptr);
  ExpectCandidateApi(schedule, models, kernel, 0U, 0U, 1U, "mul0", "Mul", "", "Broadcast/Inline");
}

TEST_F(TestCodegenTiling, SemanticE2eOrdered64AndFallback) {
  ge::PlatformContext::GetInstance().SetPlatform("2201");
  for (const bool ordered : {true, false}) {
    SCOPED_TRACE(ordered);
    auto graph = semantic_fixture::CreateNativeLayerNormReduceGraph("semantic_ordered", 70);
    const auto sum = graph.FindNode("sum");
    ASSERT_NE(sum, nullptr);
    auto *attr = sum->attr.ir_attr->DownCastTo<af::ascir_op::Sum::AscSumIrAttrDef>();
    ASSERT_NE(attr, nullptr);
    ASSERT_EQ(attr->SetNative_layernorm_reduce(ordered), af::GRAPH_SUCCESS);
    optimize::Optimizer optimizer(optimize::OptimizerOptions{});
    ascir::FusedScheduledResult schedule;
    ASSERT_EQ(optimizer.Optimize(graph, schedule), af::SUCCESS);
    codegen::Codegen codegen(codegen::CodegenOptions{});
    std::string kernel;
    ASSERT_EQ(codegen.GenerateKernel(schedule, kernel, true), af::SUCCESS);
    att::FusedParsedScheduleResult models;
    ASSERT_EQ(att::GetModelInfoMap(schedule, {}, models), af::SUCCESS);
    if (ordered) {
      ExpectCandidateApi(schedule, models, kernel, 0U, 0U, 0U, "sum", "ReduceSumOrdered64", "Ordered64",
                         "Reduce/AllLoad#Ordered64|AR|ReuseSrc");
    } else {
      ExpectCandidateApi(schedule, models, kernel, 0U, 0U, 0U, "sum", "ReduceSum", "",
                         "Reduce/Common#AR|ReuseSrc|MultiRound");
    }
  }
}

TEST_F(TestCodegenTiling, SemanticE2eSplitImplementations) {
  af::AscGraph graph("split_semantic");
  semantic_fixture::SplitGraph::CreateSplitAscGraph(graph, {"s0", "32"}, af::DT_INT8);
  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  ascir::FusedScheduledResult schedule;
  ASSERT_EQ(optimizer.Optimize(graph, schedule), af::SUCCESS);
  codegen::Codegen codegen(codegen::CodegenOptions{});
  std::string kernel;
  ASSERT_EQ(codegen.GenerateKernel(schedule, kernel, true), af::SUCCESS);
  EXPECT_NE(kernel.find("SplitAllAligned"), std::string::npos);
  att::FusedParsedScheduleResult models;
  ASSERT_EQ(att::GetModelInfoMap(schedule, {}, models), af::SUCCESS);
  ExpectCandidateApi(schedule, models, kernel, 0U, 0U, 0U, "split", "Split", "UB/AllAligned", "Split/UB#AllAligned");
  const auto &rewritten = schedule.node_idx_to_scheduled_results.at(0).at(1).schedule_groups.at(0).impl_graphs.at(0);
  EXPECT_EQ(rewritten.FindNode("split"), nullptr);
  ExpectCandidateApi(schedule, models, kernel, 1U, 0U, 0U, "load0_0", "DataCopyPadExtend", "", "Split/GM#OffsetLoad");
}

TEST_F(TestCodegenTiling, SemanticE2eLoadToNddma) {
  auto graph = semantic_fixture::CreateLoadToNddmaGraph();
  const auto output = graph.FindNode("output");
  ASSERT_NE(output, nullptr);
  auto *attr = output->attr.ir_attr->DownCastTo<af::ascir_op::Output::AscOutputIrAttrDef>();
  ASSERT_NE(attr, nullptr);
  ASSERT_EQ(attr->SetIndex(0), af::GRAPH_SUCCESS);
  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  ascir::FusedScheduledResult schedule;
  ASSERT_EQ(optimizer.Optimize(graph, schedule), af::SUCCESS);
  codegen::Codegen codegen(codegen::CodegenOptions{});
  std::string kernel;
  ASSERT_EQ(codegen.GenerateKernel(schedule, kernel, true), af::SUCCESS);
  att::FusedParsedScheduleResult models;
  ASSERT_EQ(att::GetModelInfoMap(schedule, {}, models), af::SUCCESS);
  const auto &impl = schedule.node_idx_to_scheduled_results.at(0).at(0).schedule_groups.at(0).impl_graphs.at(2);
  ASSERT_NE(impl.FindNode("load1"), nullptr);
  EXPECT_EQ(impl.FindNode("load1")->GetType(), "Nddma");
  EXPECT_EQ(impl.FindNode("broadcast1"), nullptr);
  ASSERT_NE(impl.FindNode("load0"), nullptr);
  EXPECT_EQ(impl.FindNode("load0")->GetType(), "Load");
  ExpectCandidateApi(schedule, models, kernel, 0U, 0U, 2U, "load1", "DataCopyNddma", "",
                     "Reduce/Common#RA|ReuseSrc|MultiRound|BinaryAccum+NDDMA.Broadcast");
}

namespace {
void ExpectOutputReuseSemanticMapping(const att::TilingModelInfo &group_models, uint32_t key) {
  att::TilingCodeGenConfig config;
  config.tiling_data_type_name = "Data";
  att::HighPerfTilingCodeGenImpl generator("test", config, group_models, {}, false);
  ASSERT_EQ(generator.GenReuseGroupTilingWrapperTemplateIdentity("info", true), af::SUCCESS);
  const std::string fixture = R"(
#define CheckCachedLogLevel(level) true
#define ATT_FINAL_TILING_LOGI(op, fmt, value) (void)0
#define OP_NAME "test"
)" + att::final_tiling::GenFinalTilingLogHelpers(false) +
                              R"(
struct Data { uint32_t key; uint32_t get_tiling_key() const { return key; } };
void MapIdentity(Data &tiling_data, TemplateSemanticInfo &info) {
)" + generator.tiling_func_.GetOutputStr() +
                              R"(
}
int main() {
  TemplateSemanticInfo info{};
  info.semantic_name = "stale";
  info.semantic_names = {info.semantic_name};
  Data known{)" + std::to_string(key) +
                              R"(U};
  MapIdentity(known, info);
  if (info.semantic_name != "Pointwise/Common" || !info.name_status.empty()) { return 1; }
  Data missing{UINT32_MAX};
  MapIdentity(missing, info);
  if (!info.semantic_name.empty() || !info.semantic_names.empty() || info.name_status != "unavailable") { return 2; }
  return 0;
}
)";
  EXPECT_TRUE(CompileAndRunCode(fixture));
}

void AddDirectMatmulOutput(af::AscGraph &graph) {
  af::ascir_op::Store direct_store("direct_store");
  af::ascir_op::Output direct_output("direct_output");
  graph.AddNode(direct_store);
  graph.AddNode(direct_output);
  ASSERT_EQ(direct_output.ir_attr.SetIndex(1), af::GRAPH_SUCCESS);
  ASSERT_EQ(af::GraphUtils::AddEdge(graph.FindNode("matmul")->GetOutDataAnchor(0),
                                    graph.FindNode("direct_store")->GetInDataAnchor(0)),
            af::GRAPH_SUCCESS);
  ASSERT_EQ(af::GraphUtils::AddEdge(graph.FindNode("direct_store")->GetOutDataAnchor(0),
                                    graph.FindNode("direct_output")->GetInDataAnchor(0)),
            af::GRAPH_SUCCESS);
  for (const auto *name : {"direct_store", "direct_output"}) {
    const auto node = graph.FindNode(name);
    node->attr.sched.axis = graph.FindNode("matmul")->attr.sched.axis;
    node->outputs[0].attr = graph.FindNode("matmul")->outputs[0].attr;
  }
}
}  // namespace

TEST_F(TestCodegenTiling, SemanticE2eOutputReuseAndMapping) {
  af::AscGraph graph("cv_output_reuse_semantic");
  ascir::ShareGraph::CreateMatmulOutputBroadcastGraph(graph, ascir::CvBroadcastShapeMode::kStatic, false, false);
  ASSERT_NO_FATAL_FAILURE(AddDirectMatmulOutput(graph));
  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  ascir::FusedScheduledResult schedule;
  ASSERT_EQ(optimizer.Optimize(graph, schedule), af::SUCCESS);
  const auto &common = schedule.node_idx_to_scheduled_results.at(0).at(1);
  const auto plan = codegen::CommonOutputReusePlan::Create(schedule, common, false);
  ASSERT_NE(plan, nullptr);
  EXPECT_EQ(plan->output_name, "direct_output");
  EXPECT_FALSE(plan->uses_legacy_vector_output);
  ASSERT_EQ(plan->copy_stores.size(), 1U);
  const auto &copy = *plan->copy_stores.begin();
  const ascir::ImplGraph *source = nullptr;
  for (const auto &group : common.schedule_groups) {
    for (const auto &impl : group.impl_graphs) {
      if (impl.GetName() == copy.first) {
        source = &impl;
      }
    }
  }
  ASSERT_NE(source, nullptr);
  ASSERT_NE(source->FindNode(copy.second.c_str()), nullptr);
  ascir::ImplGraph direct("output_reuse_direct");
  ASSERT_EQ(plan->CreateDirectOutputGraph(*source, direct), af::SUCCESS);
  EXPECT_EQ(direct.FindNode(copy.second.c_str()), nullptr);
  EXPECT_EQ(ascgen_utils::NormalizeTemplateSemanticName(ascgen_utils::GetTemplateSemanticName(direct)),
            "Pointwise/Common+OutputReuse");

  codegen::Codegen codegen(codegen::CodegenOptions{});
  codegen::CodegenResult generated;
  ASSERT_EQ(codegen.GenerateForInductor(schedule, generated), af::SUCCESS);
  EXPECT_NE(generated.kernel.find("cv_reuse_common_output"), std::string::npos);
  EXPECT_NE(generated.kernel.find("_OutputReuse"), std::string::npos);
  auto elemwise = schedule;
  ASSERT_EQ(ascgen_utils::ProcessCubeFusionResultDynamic(elemwise), af::SUCCESS);
  att::FusedParsedScheduleResult models;
  ASSERT_EQ(att::GetModelInfoMap(elemwise, {}, models), af::SUCCESS);
  const auto &group_models = models.at(0).at(0).groups_tiling_model_info.at(0);
  ASSERT_FALSE(group_models.empty());
  ASSERT_NE(group_models[0].reuse_schedule_group, nullptr);
  EXPECT_EQ(group_models[0].semantic_name, "Pointwise/Common");
  const auto key = group_models[0].tiling_case_id;
  ExpectAttSemanticLookup(group_models, key, "Pointwise/Common", 0U, 0U, 0U);

  ASSERT_NO_FATAL_FAILURE(ExpectOutputReuseSemanticMapping(group_models, key));
}

TEST_F(TestCodegenTiling, SemanticE2eRandImplementations) {
  ExpectRandSemanticCandidate(ascir::ShareGraph::RandSeedStoreFusedGraph(2, af::DT_FLOAT), "rand",
                              "RandSeedOffsetDense", ascgen_utils::template_semantic::kSimd, "Pointwise/Common#SIMD");
  ExpectRandSemanticCandidate(ascir::ShareGraph::RandSeedStoreStridedOffsetFusedGraph(1, af::DT_FLOAT), "rand",
                              "RandSeedOffset", ascgen_utils::template_semantic::kAdaptive,
                              "Pointwise/Common@Adaptive");
  ExpectRandSemanticCandidate(ascir::ShareGraph::RandTensorSeedStoreFusedGraph(2, af::DT_FLOAT), "rand",
                              "RandSeedOffset", ascgen_utils::template_semantic::kSimt, "Pointwise/Common#SIMT");
  ExpectRandSemanticCandidate(ascir::ShareGraph::RandnSeedStoreFusedGraph(1, af::DT_FLOAT), "randn",
                              "RandnSeedOffsetDense", ascgen_utils::template_semantic::kSimd, "Pointwise/Common#SIMD");
}
