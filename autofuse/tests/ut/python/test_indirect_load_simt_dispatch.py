# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Execute production dispatch control flow with launch/MTE observation stubs.

These host-only tests check dispatch and index handling, not device performance.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
HEADER = ROOT / "autofuse/v35/ascendc/api_regbase/indirect_load_simt.h"


def _definition(source, name):
    end = source.index(name + "(")
    start = source.rfind("template <", 0, end)
    opening = source.index("{", end)
    depth = 1
    end = opening + 1
    while depth:
        depth += (source[end] == "{") - (source[end] == "}")
        end += 1
    return source[start:end]


def _bound_trait(source):
    start = source.index("template <typename...>\nusing IndirectLoadVoidT")
    end = source.index("template <bool NegativeSupport = true>", start)
    return source[start:end]


def _index_helpers(source):
    return "\n".join(
        [
            _definition(source, "IndirectLoadSimtNormalizeNegativeIndex"),
            _bound_trait(source),
            _definition(source, "IndirectLoadSimtCheckBound"),
            _definition(source, "IndirectLoadSimtResolveIndex"),
        ]
    )


def test_dispatch_thread_tiers_and_mte_priority(tmp_path):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ is required")
    source = HEADER.read_text()
    driver = tmp_path / "dispatch.cpp"
    driver.write_text(
        r"""
#include <cstdint>
#include <cstdio>
#define __aicore__
#define __gm__
static uint32_t launched;
static uint32_t mte_calls;
static bool mte_handles;
struct Body { struct OutputTargets {}; };
template <typename OffsetT, bool Embedding> struct Policy {
  using OffsetType = OffsetT;
  static constexpr bool kEmbedding = Embedding;
};
template <uint32_t Threads, typename X, typename FusedBody, typename Context, typename AddressPolicy,
          bool NegativeSupport>
void LaunchIndirectLoadSimt(X *, typename FusedBody::OutputTargets, Context, uint32_t,
                           typename AddressPolicy::OffsetType, AddressPolicy) {
  launched = Threads;
}
template <typename X, typename FusedBody, typename Context, typename AddressPolicy, bool NegativeSupport, uint64_t>
bool TryIndirectLoadSimtEmbeddingRows(X *, typename FusedBody::OutputTargets, Context, uint32_t,
                                     typename AddressPolicy::OffsetType, AddressPolicy) { return false; }
template <typename X, typename FusedBody, typename Context, typename AddressPolicy, bool NegativeSupport>
bool TryIndirectLoadSimtEmbeddingMte(X *, typename FusedBody::OutputTargets, Context, uint32_t,
                                    typename AddressPolicy::OffsetType, AddressPolicy) {
  ++mte_calls;
  return mte_handles;
}
"""
        + _bound_trait(source)
        + _definition(source, "IndirectLoadUse2048Threads")
        + "\n"
        + _definition(source, "DispatchIndirectLoadSimt")
        + r"""
template <typename OffsetT, bool Embedding> int Check() {
  const uint32_t sizes[] = {1, 2, 31, 32, 33, 64, 127, 128, 129, 256, 257, 512,
                            513, 1024, 1025, 2048, 2049};
  for (auto n : sizes) {
    const uint32_t expected = n <= 32 ? 32 : n <= 128 ? 128 : n <= 256 ? 256 :
                              n <= 512 ? 512 : n <= 1024 || sizeof(OffsetT) == 8 ? 1024 : 2048;
    launched = mte_calls = 0;
    mte_handles = false;
    DispatchIndirectLoadSimt<float, Body>(nullptr, {}, 0, n, OffsetT(17), Policy<OffsetT, Embedding>{});
    if (launched != expected || mte_calls != uint32_t(Embedding)) {
      printf("FAIL size=%u width=%zu embedding=%d launched=%u expected=%u\n",
             n, sizeof(OffsetT), Embedding, launched, expected);
      return 1;
    }
    if constexpr (Embedding) {
      launched = mte_calls = 0;
      mte_handles = true;
      DispatchIndirectLoadSimt<float, Body>(nullptr, {}, 0, n, OffsetT(17), Policy<OffsetT, Embedding>{});
      if (launched != 0 || mte_calls != 1) return 2;
    }
  }
  return 0;
}
struct Checked { static constexpr bool kNeedCheckBound = true; };
int main() {
  launched = mte_calls = 0;
  mte_handles = true;
  DispatchIndirectLoadSimt<float, Body>(nullptr, {}, Checked{}, 64, 0, Policy<uint32_t, true>{});
  if (launched != 128 || mte_calls != 0) return 3;
  int result = Check<uint32_t, false>() | Check<uint64_t, false>() |
               Check<uint32_t, true>() | Check<uint64_t, true>();
  if (!result) puts("PASS: 68 dispatch cases + 34 MTE priority cases");
  return result;
}
"""
    )
    binary = tmp_path / "dispatch"
    compiled = subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            str(driver),
            "-o",
            str(binary),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr
    result = subprocess.run([str(binary)], check=False, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "PASS: 68 dispatch cases + 34 MTE priority cases" in result.stdout


def test_embedding_rows_launch_guards(tmp_path):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ is required")
    source = HEADER.read_text()
    driver = tmp_path / "rows.cpp"
    driver.write_text(
        r"""
#include <cstdint>
#include <type_traits>
#include <initializer_list>
#define __aicore__
#define __gm__
static int launches;
static unsigned threads;
struct half {};
struct bfloat16_t {};
namespace Simt {
struct Dim3 { explicit Dim3(unsigned n) { threads=n; } };
template <auto Fn, typename... Args> void VF_CALL(Args...) { ++launches; }
}
template <uint32_t, typename, typename, typename, typename, bool>
void IndirectLoadSimtEmbeddingRowsKernel() {}
template <typename, typename, typename, typename, bool>
void IndirectLoadSimtRuntimeRowsKernel() {}
struct Body {
  static constexpr unsigned kGmOutputCount=1, kUbOutputCount=0;
  struct OutputTargets {};
};
struct Policy {
  using OffsetType=uint32_t;
  static constexpr bool kEmbedding=true;
  uint32_t shape[6]={64,512,512,1,1,0};
  uint32_t input_axis_stride=512;
};
"""
        + _definition(source, "IndirectLoadSimtRowThreads")
        + _definition(source, "LaunchIndirectLoadSimtEmbeddingRows")
        + _definition(source, "SupportsIndirectLoadRuntimeRows")
        + _definition(source, "IsIndirectLoadSimtEmbeddingLayoutValid")
        + _definition(source, "TryDynamicIndirectLoadSimtEmbeddingRows")
        + _definition(source, "TryIndirectLoadSimtEmbeddingRows")
        + r"""
template <typename X, uint64_t Width>
bool launch(Policy p) {
  return TryIndirectLoadSimtEmbeddingRows<X,Body,int,Policy,true,Width>(nullptr,{},0,64*p.shape[1],0,p);
}
int main() {
 Policy p;
 auto run=[&](uint32_t size,uint32_t offset) {
  return TryIndirectLoadSimtEmbeddingRows<float,Body>(nullptr,{},0,size,offset,p);
 };
 if(!run(32768,0)||launches!=1) return 1;
 if(!run(65536,512)||launches!=2) return 2;
 if(run(32767,0)||run(32769,0)||run(32768,1)) return 3;
 p.shape[1]=257;if(run(32768,0))return 4;p.shape[1]=512;
 p.shape[3]=2;if(run(32768,0))return 5;p.shape[3]=1;
 p.shape[4]=2;if(run(32768,0))return 6;p.shape[4]=1;
 p.input_axis_stride=513;if(run(32768,0))return 7;
 if(TryIndirectLoadSimtEmbeddingRows<double,Body>(nullptr,{},0,16384,0,p))return 8;
 for (uint32_t width : {128U, 256U, 512U, 1024U}) {
  p.shape[1]=width; p.input_axis_stride=width;
  if(!run(64*width,width))return 9;
 }
 p.shape[1]=p.input_axis_stride=160;
 if(!launch<float,160>(p)||threads!=2048)return 10;
 if(!launch<half,160>(p)||threads!=1152)return 11;
 if(!launch<bfloat16_t,160>(p)||threads!=1152)return 12;
  if(launch<float,128>(p)||launch<int,160>(p))return 13;
  for (uint32_t width : {160U, 192U, 224U, 256U}) {
    p.shape[1]=p.input_axis_stride=width;
    if(!launch<float,0>(p)||threads!=2048)return 17;
    if(!launch<half,0>(p)||threads!=1152)return 18;
    if(!launch<bfloat16_t,0>(p)||threads!=1152)return 19;
    if(run(63*width,0)||run(64*width,1)||run(64*width+1,0))return 20;
  }
  for (uint32_t width : {0U, 96U, 159U, 161U, 257U, 320U}) {
    p.shape[1]=p.input_axis_stride=width;
    if(launch<float,0>(p)||launch<half,0>(p)||launch<bfloat16_t,0>(p))return 21;
  }
 p.shape[1]=p.input_axis_stride=106;
 if(launch<float,106>(p))return 14;
 p.shape[1]=p.input_axis_stride=288;
 if(launch<float,288>(p))return 15;
  return launches==21?0:16;
}
"""
    )
    binary = tmp_path / "rows"
    subprocess.run([compiler, "-std=c++17", str(driver), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)


@pytest.mark.parametrize(
    "payload", [96, 128, 160, 192, 224, 256, 320, 384, 512, 640, 1024]
)
def test_embedding_rows_kernel_coordinates(tmp_path, payload):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ is required")
    source = HEADER.read_text()
    driver = tmp_path / "coordinates.cpp"
    driver_source = (
        r"""
#include <cstdint>
#include <vector>
#include <cassert>
#define __simt_vf__
#define __aicore__
#define __simt_callee__
#define __gm__
#define LAUNCH_BOUND(x)
struct { uint32_t x; } threadIdx, blockDim;
struct Policy { using OffsetType=uint32_t; };
struct Context { const int64_t *indices; };
struct Body {
 struct OutputTargets { float *output; };
 static int64_t Index(uint32_t oi,uint32_t row,Context c) {
  assert(oi==row*ROW_WIDTH); return c.indices[row];
 }
 static float Outputs(float v,uint32_t oi,uint32_t index,uint32_t axis,uint32_t prefix,Context) {
  assert(index==axis && axis==prefix);
  uint32_t col=oi-prefix*ROW_WIDTH; assert(col<ROW_WIDTH);
  return v+float(col);
 }
 static void Store(OutputTargets t,uint32_t oi,uint32_t local,Context,float v) {
  assert(oi-local==ROW_WIDTH);t.output[oi]=v;
 }
};
"""
        + "namespace Internal {\n"
        + _index_helpers(source)
        + "\n}  // namespace Internal\n"
        + _definition(source, "IndirectLoadSimtRowThreads")
        + _definition(source, "CopyIndirectLoadSimtColumn")
        + _definition(source, "CopyIndirectLoadSimtRow")
        + _definition(source, "IndirectLoadSimtEmbeddingRowsKernel")
        + _definition(source, "IndirectLoadSimtRuntimeRowsKernel")
        + r"""
int main() {
 std::vector<float> input(100*ROW_WIDTH),output(100*ROW_WIDTH);
 std::vector<int64_t> indices(100);
 for(unsigned r=0;r<100;++r)indices[r]=99-r;
 for(unsigned i=0;i<input.size();++i)input[i]=float(i);
 for(unsigned threads : {1152U,2048U}) {
  output.assign(input.size(),-1);
  blockDim.x=threads;
  for(threadIdx.x=0;threadIdx.x<threads;++threadIdx.x)
   IndirectLoadSimtEmbeddingRowsKernel<ROW_WIDTH,float,Body,Context,Policy>(
     input.data(),{output.data()},{indices.data()},97*ROW_WIDTH,ROW_WIDTH);
  if (ROW_WIDTH >= 160 && ROW_WIDTH <= 256) {
    for(unsigned r=1;r<98;++r)for(unsigned col=0;col<ROW_WIDTH;++col)
      assert(output[r*ROW_WIDTH+col]==input[indices[r]*ROW_WIDTH+col]+float(col));
    output.assign(input.size(),-1);
    for(threadIdx.x=0;threadIdx.x<threads;++threadIdx.x)
      IndirectLoadSimtRuntimeRowsKernel<float,Body,Context,Policy,false>(
          input.data(),{output.data()},{indices.data()},ROW_WIDTH,ROW_WIDTH,1,98);
  }
  for(unsigned r=1;r<98;++r)for(unsigned col=0;col<ROW_WIDTH;++col)
   assert(output[r*ROW_WIDTH+col]==input[indices[r]*ROW_WIDTH+col]+float(col));
  assert(output[0]==-1 && output[98*ROW_WIDTH]==-1);
 }
}
"""
    )
    driver.write_text(f"constexpr unsigned ROW_WIDTH = {payload};\n" + driver_source)
    binary = tmp_path / "coordinates"
    subprocess.run([compiler, "-std=c++17", str(driver), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)


@pytest.mark.parametrize("payload", [128, 160, 256, 320, 512, 640, 1024])
def test_embedding_rows_kernel_negative_index(tmp_path, payload):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ is required")
    source = HEADER.read_text()
    driver = tmp_path / "negative.cpp"
    driver_source = (
        r"""
#include <cstdint>
#include <vector>
#include <cassert>
#define __simt_vf__
#define __aicore__
#define __simt_callee__
#define __gm__
#define LAUNCH_BOUND(x)
struct { uint32_t x; } threadIdx, blockDim;
struct Policy { using OffsetType=uint32_t; };
struct Context { const int64_t *indices; int64_t input_axis_size; };
struct Body {
 struct OutputTargets { float *output; };
 static int64_t Index(uint32_t oi,uint32_t row,Context c) {
  assert(oi==row*ROW_WIDTH); return c.indices[row];
 }
 static float Outputs(float v,uint32_t oi,uint32_t index,uint32_t axis,uint32_t prefix,Context) {
  assert(index==axis && axis==prefix);
  uint32_t col=oi-prefix*ROW_WIDTH; assert(col<ROW_WIDTH);
  return v+float(col);
 }
 static void Store(OutputTargets t,uint32_t oi,uint32_t local,Context,float v) {
  assert(oi-local==ROW_WIDTH);t.output[oi]=v;
 }
};
"""
        + "namespace Internal {\n"
        + _index_helpers(source)
        + "\n}  // namespace Internal\n"
        + _definition(source, "IndirectLoadSimtRowThreads")
        + _definition(source, "CopyIndirectLoadSimtColumn")
        + _definition(source, "CopyIndirectLoadSimtRow")
        + _definition(source, "IndirectLoadSimtEmbeddingRowsKernel")
        + _definition(source, "IndirectLoadSimtRuntimeRowsKernel")
        + r"""
int main() {
 std::vector<float> input(40*ROW_WIDTH),output(40*ROW_WIDTH,-1);
 std::vector<int64_t> indices(40);
 // negative_index_support=true: indices span -dim..-1, wrap must restore r.
 for(unsigned r=0;r<40;++r)indices[r]=int64_t(r)-40;
 for(unsigned i=0;i<input.size();++i)input[i]=float(i);
 blockDim.x=2048;
 Context ctx{indices.data(),40};
 for(threadIdx.x=0;threadIdx.x<2048;++threadIdx.x)
  IndirectLoadSimtEmbeddingRowsKernel<ROW_WIDTH,float,Body,Context,Policy,true>(
    input.data(),{output.data()},ctx,32*ROW_WIDTH,ROW_WIDTH);
 if (ROW_WIDTH >= 160 && ROW_WIDTH <= 256) {
   for(unsigned r=1;r<33;++r)for(unsigned col=0;col<ROW_WIDTH;++col)
     assert(output[r*ROW_WIDTH+col]==input[r*ROW_WIDTH+col]+float(col));
   output.assign(input.size(),-1);
   for(threadIdx.x=0;threadIdx.x<2048;++threadIdx.x)
     IndirectLoadSimtRuntimeRowsKernel<float,Body,Context,Policy,true>(
         input.data(),{output.data()},ctx,ROW_WIDTH,ROW_WIDTH,1,33);
 }
 for(unsigned r=1;r<33;++r)for(unsigned col=0;col<ROW_WIDTH;++col)
  assert(output[r*ROW_WIDTH+col]==input[r*ROW_WIDTH+col]+float(col));
 assert(output[0]==-1 && output[33*ROW_WIDTH]==-1);
}
"""
    )
    driver.write_text(f"constexpr unsigned ROW_WIDTH = {payload};\n" + driver_source)
    binary = tmp_path / "negative"
    subprocess.run([compiler, "-std=c++17", str(driver), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)


def test_embedding_rows_kernel_illegal_index_does_not_crash(tmp_path):
    # 非法越界索引（-dim-1）契约：仅要求不崩溃，不做结果断言（回绕结果属未定义行为，
    # 不上升为语义承诺）。kernel 只处理行 1..32，indices[0]=-41 不会被读取，
    # 行 1..32 回绕到 r-1 均在界内，进程正常退出即通过。
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ is required")
    source = HEADER.read_text()
    driver = tmp_path / "illegal.cpp"
    driver_source = (
        r"""
#include <cstdint>
#include <vector>
#include <cstdio>
#include <cassert>
#define __simt_vf__
#define __aicore__
#define __simt_callee__
#define __gm__
#define LAUNCH_BOUND(x)
struct { uint32_t x; } threadIdx, blockDim;
struct Policy { using OffsetType=uint32_t; };
struct Context { const int64_t *indices; int64_t input_axis_size; };
struct Body {
 struct OutputTargets { float *output; };
 static int64_t Index(uint32_t oi,uint32_t row,Context c) {
  assert(oi==row*512); return c.indices[row];
 }
 static float Outputs(float v,uint32_t oi,uint32_t index,uint32_t axis,uint32_t prefix,Context) {
  uint32_t col=oi-prefix*512; return v+float(col);
 }
 static void Store(OutputTargets t,uint32_t oi,uint32_t local,Context,float v) {
  t.output[oi]=v;
 }
};
"""
        + "namespace Internal {\n"
        + _index_helpers(source)
        + "\n}  // namespace Internal\n"
        + _definition(source, "IndirectLoadSimtRowThreads")
        + _definition(source, "CopyIndirectLoadSimtColumn")
        + _definition(source, "CopyIndirectLoadSimtRow")
        + _definition(source, "IndirectLoadSimtEmbeddingRowsKernel")
        + _definition(source, "IndirectLoadSimtRuntimeRowsKernel")
        + r"""
int main() {
 std::vector<float> input(40*512),output(40*512,-1);
 std::vector<int64_t> indices(40);
 for(unsigned r=0;r<40;++r)indices[r]=int64_t(r)-41;  // -dim-1 .. -2: illegal range
 for(unsigned i=0;i<input.size();++i)input[i]=float(i);
 blockDim.x=2048;
 Context ctx{indices.data(),40};
 for(threadIdx.x=0;threadIdx.x<2048;++threadIdx.x)
  IndirectLoadSimtEmbeddingRowsKernel<512,float,Body,Context,Policy,true>(
    input.data(),{output.data()},ctx,32*512,512);
 std::printf("illegal indices processed without crash\n");
 return 0;
}
"""
    )
    driver.write_text(driver_source)
    binary = tmp_path / "illegal"
    subprocess.run([compiler, "-std=c++17", str(driver), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)


def test_checked_kernels_skip_invalid_access(tmp_path):
    # The assertion stub returns. Null input/output pointers catch any access after an error.
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ is required")
    source = HEADER.read_text()
    driver = tmp_path / "illegal.cpp"
    driver_source = (
        r"""
#include <cstdint>
#include <cassert>
#include <initializer_list>
#include <type_traits>
#include <cstring>
#define __simt_vf__
#define __aicore__
#define __simt_callee__
#define __gm__
#define __ubuf__
#define LAUNCH_BOUND(x)
#define ascendc_assert(condition, fmt, idx, size) report(condition, fmt, idx, size)
static int errors;
static int64_t last_index, last_size;
void report(bool ok, const char *fmt, long long index, long long size) {
  assert(!ok && std::strstr(fmt, "Gather index out of bounds"));
  ++errors; last_index = index; last_size = size;
}
struct { uint32_t x; } threadIdx{0}, blockDim{2048};
struct float4 { float v[4]; };
template<bool UsesAxis> struct Policy {
  using OffsetType = uint32_t;
  static constexpr bool kUsesInputAxis = UsesAxis;
  uint32_t input_axis_stride = 1;
  struct Address { uint32_t index_offset, input_base, coord_axis, axis_prefix; };
  Address GetAddress(uint32_t) const { return {}; }
};
struct Context {
  static constexpr bool kNeedCheckBound = true;
  int64_t raw;
  uint64_t input_axis_size;
};
struct Body {
  using OutputTargets = float *;
  using OutputPack = float;
  static int64_t Index(uint32_t, uint32_t, Context c) { return c.raw; }
  static float Outputs(float v, uint32_t, uint32_t, uint32_t, uint32_t, Context) { return v; }
  static void Store(float *t, uint32_t, uint32_t, Context, float v) { *t = v; }
};
"""
        + "namespace Internal {\n"
        + _index_helpers(source)
        + "\n}  // namespace Internal\n"
        + _definition(source, "IndirectLoadSimtRowThreads")
        + _definition(source, "CopyIndirectLoadSimtColumn")
        + _definition(source, "CopyIndirectLoadSimtRow")
        + _definition(source, "IndirectLoadSimtEmbeddingRowsKernel")
        + _definition(source, "IndirectLoadSimtRuntimeRowsKernel")
        + _definition(source, "IndirectLoadSimtKernel")
        + _definition(source, "IndirectLoadSimtCacheFillKernel")
        + _definition(source, "IndirectLoadSimtEmbeddingBagRowsKernel")
        + r"""
int main() {
  for (Context c : {Context{-5,4}, {4,4}, {4294967297LL,4}, {INT64_MIN,4}, {INT64_MAX,4}, {0,0}}) {
    errors = 0;
    IndirectLoadSimtKernel<32,float,Body,Context,Policy<true>,true>(nullptr,nullptr,c,1,0,{});
    IndirectLoadSimtKernel<32,float,Body,Context,Policy<false>,true>(nullptr,nullptr,c,1,0,{});
    IndirectLoadSimtCacheFillKernel<32,1,float,Body,Context,Policy<true>,true>(nullptr,nullptr,c,{});
    IndirectLoadSimtEmbeddingRowsKernel<512,float,Body,Context,Policy<true>,true>(nullptr,nullptr,c,512,0);
    IndirectLoadSimtRuntimeRowsKernel<float,Body,Context,Policy<true>,true>(nullptr,nullptr,c,0,192,0,1);
    IndirectLoadSimtEmbeddingBagRowsKernel<float,Body,Context,true>(nullptr,nullptr,c,0,1,1,4);
    assert(errors == 6 && last_index == c.raw && last_size == static_cast<int64_t>(c.input_axis_size));
  }
  errors = 0;
  float x[] = {1,2,3,4}, out = 0;
  for (int i : {-4,-1,0,3}) {
    IndirectLoadSimtKernel<32,float,Body,Context,Policy<true>,true>(x,&out,{i,4},1,0,{});
    assert(out == x[i < 0 ? i + 4 : i]);
  }
  assert(errors == 0);
}
"""
    )
    driver.write_text(driver_source)
    binary = tmp_path / "illegal"
    subprocess.run([compiler, "-std=c++17", str(driver), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)
