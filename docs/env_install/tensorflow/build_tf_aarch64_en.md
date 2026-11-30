# TF Source Code Compilation on aarch64

This document describes the complete procedure for compiling TensorFlow and the TF Adapter from source code on aarch64, covering both TF 1.15.0 and TF 2.6.5.

> **NOTE**: `/mnt/workspace` in the following text is the mount directory of the Huawei Cloud development environment. Replace it based on the actual environment.

## Version Differences

Before compilation, confirm the target TF version. The key differences between the two versions are as follows:

| Item | TF 1.15.0 | TF 2.6.5 |
|------|-----------|----------|
| Python | 3.7.11 | 3.9.25 |
| numpy | 1.18.5 | 1.23.5 |
| h5py | 2.8.0 | 3.1.0 |
| TF source code | v1.15.0 | v2.6.5 |
| bazel | 0.26.1 | 3.7.2 |
| NPU plugin | npu_bridge | npu_device |
| TF Adapter source code path | `tfadapter/` | `tf_adapter_2.x/` |
| TF Adapter source code modification | Three modifications required | No modification required |

Unless otherwise specified, the steps below are the same for both versions. Where the two versions differ, they are marked with **TF 1.15** and **TF 2.6.5** respectively.

---

## 1. Create the Compilation Directory

```bash
cd /mnt/workspace
mkdir -p tf_build
cd tf_build
```

---

## 2. Download and Extract the hdf5 System Library

```bash
wget https://support.hdfgroup.org/ftp/HDF5/releases/hdf5-1.10/hdf5-1.10.5/src/hdf5-1.10.5.tar.gz
tar -zxvf hdf5-1.10.5.tar.gz
```

---

## 3. Compile hdf5

```bash
cd hdf5-1.10.5/
./configure --prefix=/usr/local/hdf5
sudo make -j16 && sudo make install
```

---

## 4. Configure Environment Variables

```bash
export HDF5_DIR=/usr/local/hdf5
export CPATH=/usr/local/hdf5/include:$CPATH
export LIBRARY_PATH=/usr/local/hdf5/lib:$LIBRARY_PATH
export LD_LIBRARY_PATH=/usr/local/hdf5/lib:$LD_LIBRARY_PATH
```

---

## 5. Install the hdf5 Python Library and Its Dependency Packages

> This triggers local compilation of h5py, which depends on the hdf5 system library.

```bash
pip3 install Cython==0.29.14
pip3 install wheel
# TF 1.15
pip3 install numpy==1.18.5 --no-build-isolation
pip3 install h5py==2.8.0 --no-deps
# TF 2.6.5
pip3 install numpy==1.23.5 --no-build-isolation
pip3 install h5py==3.1.0 --no-deps
```

> Select the numpy and h5py versions matching the target TF version. Do not install both.

---

## 6. Download and Extract the TF Source Code

```bash
cd /mnt/workspace/tf_build
# TF 1.15
wget https://github.com/tensorflow/tensorflow/archive/refs/tags/v1.15.0.tar.gz
tar -zxvf v1.15.0.tar.gz
# TF 2.6.5
wget https://github.com/tensorflow/tensorflow/archive/refs/tags/v2.6.5.tar.gz
tar -zxvf v2.6.5.tar.gz
```

> Steps 7 to 11 below modify the TensorFlow source code by referring to the "Install TensorFlow" section in [Install the Open-Source Framework TensorFlow 1.15 - TensorFlow Community Edition 9.0.0 - Ascend Community](https://www.hiascend.com/document/detail/zh/TensorFlowCommunity/900/migration/tfmigr1/tfmigr1_000001.html).
>
> **Both versions require the nsync modification in steps 7 to 10**: TF 1.15 and TF 2.6.5 both depend on nsync-1.22.0. On aarch64 with a newer glibc, this version has a `gettid` declaration conflict and must be modified. The difference lies in the file path modified in step 10:
> - TF 1.15: `tensorflow-1.15.0/tensorflow/workspace.bzl`
> - TF 2.6.5: `tensorflow-2.6.5/tensorflow/workspace2.bzl`

---

## 7. Download and Extract nsync

```bash
wget https://storage.googleapis.com/mirror.tensorflow.org/github.com/google/nsync/archive/1.22.0.tar.gz
tar -xf 1.22.0.tar.gz -C /mnt/workspace/tf_build/
```

---

## 8. Modify the nsync Code

File location: `/mnt/workspace/tf_build/nsync-1.22.0/platform/c++11/atomic.h`

Before modification:

```cpp
#include "nsync_cpp.h"
#include "nsync_atomic.h"

NSYNC_CPP_START_

static INLINE int atm_cas_nomb_u32_ (nsync_atomic_uint32_ *p, uint32_t o, uint32_t n) {
    return (std::atomic_compare_exchange_strong_explicit (NSYNC_ATOMIC_UINT32_PTR_ (p), &o, n,
                         std::memory_order_relaxed, std::memory_order_relaxed));
}
static INLINE int atm_cas_acq_u32_ (nsync_atomic_uint32_ *p, uint32_t o, uint32_t n) {
    return (std::atomic_compare_exchange_strong_explicit (NSYNC_ATOMIC_UINT32_PTR_ (p), &o, n,
                         std::memory_order_acquire, std::memory_order_relaxed));
}
static INLINE int atm_cas_rel_u32_ (nsync_atomic_uint32_ *p, uint32_t o, uint32_t n) {
    return (std::atomic_compare_exchange_strong_explicit (NSYNC_ATOMIC_UINT32_PTR_ (p), &o, n,
                         std::memory_order_release, std::memory_order_relaxed));
}
static INLINE int atm_cas_relacq_u32_ (nsync_atomic_uint32_ *p, uint32_t o, uint32_t n) {
    return (std::atomic_compare_exchange_strong_explicit (NSYNC_ATOMIC_UINT32_PTR_ (p), &o, n,
                         std::memory_order_acq_rel, std::memory_order_relaxed));
}
```

After modification (add the `ATM_CB_()` memory barrier call in each `atm_cas_*` function):

```cpp
#include "nsync_cpp.h"
#include "nsync_atomic.h"

NSYNC_CPP_START_

#define ATM_CB_() __sync_synchronize()

static INLINE int atm_cas_nomb_u32_ (nsync_atomic_uint32_ *p, uint32_t o, uint32_t n) {
    int result = (std::atomic_compare_exchange_strong_explicit (NSYNC_ATOMIC_UINT32_PTR_ (p), &o, n, std::memory_order_relaxed, std::memory_order_relaxed));
    ATM_CB_();
    return result;
}
static INLINE int atm_cas_acq_u32_ (nsync_atomic_uint32_ *p, uint32_t o, uint32_t n) {
    int result = (std::atomic_compare_exchange_strong_explicit (NSYNC_ATOMIC_UINT32_PTR_ (p), &o, n, std::memory_order_acquire, std::memory_order_relaxed));
    ATM_CB_();
    return result;
}
static INLINE int atm_cas_rel_u32_ (nsync_atomic_uint32_ *p, uint32_t o, uint32_t n) {
    int result = (std::atomic_compare_exchange_strong_explicit (NSYNC_ATOMIC_UINT32_PTR_ (p), &o, n, std::memory_order_release, std::memory_order_relaxed));
    ATM_CB_();
    return result;
}
static INLINE int atm_cas_relacq_u32_ (nsync_atomic_uint32_ *p, uint32_t o, uint32_t n) {
    int result = (std::atomic_compare_exchange_strong_explicit (NSYNC_ATOMIC_UINT32_PTR_ (p), &o, n, std::memory_order_acq_rel, std::memory_order_relaxed));
    ATM_CB_();
    return result;
}
```

---

## 9. Repackage and Obtain the sha256 Value

```bash
tar -czf /mnt/workspace/tf_build/1.22.0.tar.gz -C /mnt/workspace/tf_build/ nsync-1.22.0
sha256sum /mnt/workspace/tf_build/1.22.0.tar.gz
```

The output is a combination of digits and letters, for example:

```
c0423d005fb9bd21e73df809e2a2a4d6a1da0beaf036305d3285fcaff5a4dcf3
```

---

## 10. Modify Parameters in workspace.bzl (TF 1.15) / workspace2.bzl (TF 2.6.5)

File locations:
- TF 1.15: `/mnt/workspace/tf_build/tensorflow-1.15.0/tensorflow/workspace.bzl`
- TF 2.6.5: `/mnt/workspace/tf_build/tensorflow-2.6.5/tensorflow/workspace2.bzl`

Before modification:

```python
tf_http_archive(
    name = "nsync",
    sha256 = "caf32e6b3d478b78cff6c2ba009c3400f8251f646804bcb65465666a9cea93c4",
    strip_prefix = "nsync-1.22.0",
    system_build_file = clean_dep("//third_party/systemlibs:nsync.BUILD"),
    urls = [
        "https://storage.googleapis.com/mirror.tensorflow.org/github.com/google/nsync/archive/1.22.0.tar.gz",
        "https://github.com/google/nsync/archive/1.22.0.tar.gz",
    ],
)
```

After modification (change the `sha256` value to the value obtained in the previous step and add a `file:` line pointing to the local archive):

```python
tf_http_archive(
    name = "nsync",
    sha256 = "c0423d005fb9bd21e73df809e2a2a4d6a1da0beaf036305d3285fcaff5a4dcf3",
    strip_prefix = "nsync-1.22.0",
    system_build_file = clean_dep("//third_party/systemlibs:nsync.BUILD"),
    urls = [
        "https://storage.googleapis.com/mirror.tensorflow.org/github.com/google/nsync/archive/1.22.0.tar.gz",
        "file:/mnt/workspace/tf_build/1.22.0.tar.gz",
        "https://github.com/google/nsync/archive/1.22.0.tar.gz",
    ],
)
```

---

## 11. Install TF Compilation Dependencies

```bash
pip3 install protobuf==3.19.0
pip3 install -U keras_preprocessing==1.1.2 --no-deps
```

---

## 12. Install and Compile bazel

### 12.1 Install openjdk Required by bazel

```bash
sudo apt install -y openjdk-11-jdk
cd /mnt/workspace/tf_build
# TF 1.15 requires bazel 0.26.1
wget https://temp-a7fd.obs.cn-north-4.myhuaweicloud.com/tmp/bazel-0.26.1-dist.zip
unzip bazel-0.26.1-dist.zip -d bazel-0.26.1
# TF 2.6.5 requires bazel 3.7.2
wget https://github.com/bazelbuild/bazel/releases/download/3.7.2/bazel-3.7.2-dist.zip
unzip bazel-3.7.2-dist.zip -d bazel-3.7.2
```

### 12.2 Modify the bazel Source Code (bazel 0.26.1 for TF 1.15)

File: `/mnt/workspace/tf_build/bazel-0.26.1/third_party/grpc/src/core/lib/gpr/log_linux.cc`

Rename `gettid` to `grpc_gettid` to avoid the declaration conflict with `gettid` in glibc:

```cpp
// Before modification
static long gettid(void) { return syscall(__NR_gettid); }
// After modification
static long grpc_gettid(void) { return syscall(__NR_gettid); }
```

In addition:

```cpp
// Before modification
if (tid == 0) tid = gettid();
// After modification
if (tid == 0) tid = grpc_gettid();
```

### 12.3 Compile bazel

```bash
export JAVA_HOME=/usr/lib/jvm/java-11-openjdk-arm64/
# TF 1.15
cd /mnt/workspace/tf_build/bazel-0.26.1
env EXTRA_BAZEL_ARGS="--host_javabase=@local_jdk//:jdk" ./compile.sh
# TF 2.6.5
cd /mnt/workspace/tf_build/bazel-3.7.2
env EXTRA_BAZEL_ARGS="--host_javabase=@local_jdk//:jdk" ./compile.sh
```

After the build succeeds, the console log prints the location of the Bazel build artifacts. Add this path to the system environment variables:

```bash
# TF 1.15
export PATH=/mnt/workspace/tf_build/bazel-0.26.1/output/bazel:$PATH
# TF 2.6.5
export PATH=/mnt/workspace/tf_build/bazel-3.7.2/output/bazel:$PATH
```

> **Step 12.2 is not required for TF 2.6.5**: The bazel 3.7.2 source tree does not contain `third_party/grpc/src/core/lib/gpr/log_linux.cc`, so compiling bazel itself does not trigger the `gettid` conflict.

---

## 13. Configure and Build TF

### 13.1 Enter the Source Code Directory

```bash
# TF 1.15
cd /mnt/workspace/tf_build/tensorflow-1.15.0
# TF 2.6.5
cd /mnt/workspace/tf_build/tensorflow-2.6.5
```

### 13.2 Configure Compilation Options

> NOTE: Enter `n` for all additional feature options and `y` for the other confirmation items.

```bash
./configure
```

The interactive configuration is as follows for reference:

```text

Found possible Python library paths:
/mnt/workspace/venv/test_tf1/lib/python3.7/site-packages
/home/developer/Ascend/cann-9.1.0/python/site-packages
/home/developer/Ascend/cann-9.1.0/opp/built-in/op_impl/ai_core/tbe
Please input the desired Python library path to use.  Default is [/mnt/workspace/venv/test_tf1/lib/python3.7/site-packages]

Do you wish to build TensorFlow with XLA JIT support? [Y/n]: n
No XLA JIT support will be enabled for TensorFlow.

Do you wish to build TensorFlow with OpenCL SYCL support? [y/N]: n
No OpenCL SYCL support will be enabled for TensorFlow.

Do you wish to build TensorFlow with ROCm support? [y/N]: n
No ROCm support will be enabled for TensorFlow.

Do you wish to build TensorFlow with CUDA support? [y/N]: n
No CUDA support will be enabled for TensorFlow.

Do you wish to download a fresh release of clang? (Experimental) [y/N]: n
Clang will not be downloaded.

Do you wish to build TensorFlow with MPI support? [y/N]: n
No MPI support will be enabled for TensorFlow.

Please specify optimization flags to use during compilation when bazel option "--config=opt" is specified [Default is -march=native -Wno-sign-compare]:

Would you like to interactively configure ./WORKSPACE for Android builds? [y/N]: n
Not configuring the WORKSPACE for Android builds.

Configuration finished
```

### 13.3 Run the Build

> The build process downloads a large number of third-party packages, and download failures may occur. Retry the build command repeatedly until the build succeeds. If possible, configure a proxy in the environment.

```bash
# TF 1.15
bazel build --cxxopt="-D_GLIBCXX_USE_CXX11_ABI=0" //tensorflow/tools/pip_package:build_pip_package
# TF 2.6.5
bazel build --cxxopt="-D_GLIBCXX_USE_CXX11_ABI=0" //tensorflow/tools/pip_package:build_pip_package
```

### 13.4 Handle Build Errors (TF 1.15 Only)

During the TF 1.15 build, bazel downloads the grpc dependency, where the `gettid` function in `log_linux.cc` conflicts with the declaration in the newer glibc. Modify it in the same way as described in [step 12.2](#122-modify-the-bazel-source-code-bazel-0261-for-tf-115). The path of the error file is `bazel-tensorflow-1.15.0/external/grpc/src/core/lib/gpr/log_linux.cc` (this directory appears after the build).

> **TF 2.6.5 does not encounter this error**: The grpc it depends on has renamed `gettid` to `sys_gettid`, which no longer conflicts with the newer glibc.

Error example:

```text
ERROR: external/grpc/BUILD:507:1: C++ compilation of rule '@grpc//:gpr_base' failed (Exit 1)

external/grpc/src/core/lib/gpr/log_linux.cc:43:13: error: ambiguating new declaration of 'long int gettid()'
   43 | static long gettid(void) { return syscall(__NR_gettid); }
      |             ^~~~~~
/usr/include/aarch64-linux-gnu/bits/unistd_ext.h:34:16: note: old declaration '__pid_t gettid()'
   34 | extern __pid_t gettid (void) __THROW;
      |                ^~~~~~

Target //tensorflow/tools/pip_package:build_pip_package failed to build
Use --verbose_failures to see the command lines of failed build steps.
```

### 13.5 Generate and Install the pip Package

```bash
./bazel-bin/tensorflow/tools/pip_package/build_pip_package /tmp/tensorflow_pkg
# TF 1.15
pip3 install /tmp/tensorflow_pkg/tensorflow-1.15.0-cp37-cp37m-linux_aarch64.whl
# TF 2.6.5
pip3 install /tmp/tensorflow_pkg/tensorflow-2.6.5-cp39-cp39-linux_aarch64.whl
```

---

## 14. Compile and Install the TF Adapter

> Do not use the precompiled packages in the tfa repository, which have the `_ZN10tensorflow11GraphCyclesC1Ev` symbol incompatibility problem. Modify the tfa source code accordingly to ensure that compilation succeeds.
>
> **TF 1.15 (npu_bridge)**: Modify three places in the tfa source code (`tfadapter/`) and then compile. For details, see 14.1 to 14.4.
> **TF 2.6.5 (npu_device)**: Use the standalone `tf_adapter_2.x/` build system in the tfa source code. No source code modification is required. For details, see 14.6.

### 14.1 Download the tfa Source Code

```bash
cd /mnt/workspace/tf_build
git clone https://gitcode.com/cann/tensorflow.git
```

### 14.2 Install tfa Compilation Dependencies

```bash
sudo apt install swig
```

### 14.3 Modify the tfa Source Code (TF 1.15 Only)

There are three modifications in total.

**First modification**: Line 85 of `tfadapter/build.sh` in the tfa source code repository.

Before modification:

```bash
CMAKE_ARGS="-DENABLE_OPENSRC=True -DCMAKE_INSTALL_PREFIX=${RELEASE_PATH}"
```

After modification (`FETCHCONTENT_SOURCE_DIR_TENSORFLOW` points to the path of the TF 1.15 source code repository compiled earlier):

```bash
CMAKE_ARGS="-DENABLE_OPENSRC=True -DCMAKE_INSTALL_PREFIX=${RELEASE_PATH} -DFETCHCONTENT_SOURCE_DIR_TENSORFLOW=/mnt/workspace/tf_build/tensorflow-1.15.0"
```

**Second modification**: Add the following three definitions starting from line 81 of `CMakeLists.txt`:

```cmake
set(TF_GRAPHCYCLES_SOURCE
    ${tensorflow_SOURCE_DIR}/tensorflow/compiler/jit/graphcycles/graphcycles.cc
)
list(APPEND SOURCES
    ${TF_GRAPHCYCLES_SOURCE}
)
set_source_files_properties(
    ${TF_GRAPHCYCLES_SOURCE}
    PROPERTIES
    COMPILE_FLAGS "-Wno-error=sign-compare -Wno-sign-compare"
)
```

**Third modification**: In `tfadapter/kernels/geop_npu.cc`, comment out the declaration and call of the `FunctionalizeControlFlow` function at lines 75 and 1830. (This function actually references the definition in the tf library, but the tf library of version 1.15 does not contain this function, which causes a link error.)

Comment out the declaration:

```cpp
namespace tensorflow {
#ifdef TF_VERSION_TF2
Status FunctionalizeControlFlow(Graph *graph, FunctionLibraryDefinition *library, const NodeFilter &node_filter = {},
                                bool include_functions = false);
#else
//Status FunctionalizeControlFlow(Graph *graph, FunctionLibraryDefinition *library);  commented out
#endif
namespace {
const std::string ATTR_NAME_CONST_INPUT_NAME = "_const_input";
const std::string kAutoRecompute = "auto";
const std::string kTotalStep = "TOTAL_STEP";
```

Comment out the call:

```cpp
  // In dynamic scenarios, update dynamic axes to -1 to avoid frequently triggering compilation
  if ((jit_compile_ != "1") || (compile_dynamic_mode_ == "1") ||
      (jit_compile_ == "1" && shape_generalization_mode_ != "STRICT")) {
    ADP_LOG(INFO) << "[GEOP] UpdateInputsShapeDesc start.";
    UpdateInputsShapeDesc(graph);
  }

  graph.ToGraphDef(&graph_def);
  std::string enable_force_v2_control;
  (void)ReadStringFromEnvVar("ENABLE_FORCE_V2_CONTROL", "", &enable_force_v2_control);
  if (enable_force_v2_control == "1") {
    // Status status = FunctionalizeControlFlow(&graph, &flib_def);  commented out
    // if (status != Status::OK()) {
    //   LOG(WARNING) << "[GEOP] Failed functionalize control flow: " << status.error_message();
    //   return Status::OK();
    // }
    // graph.ToGraphDef(&graph_def);
  }
  return Status::OK();
}
```

### 14.4 Compile and Install (TF 1.15)

```bash
cd /mnt/workspace/tf_build/tensorflow
bash tfadapter/build.sh -c
pip3 install build/tfadapter/dist/python/dist/npu_bridge-1.15.0-py3-none-manylinux2014_aarch64.whl --upgrade
```

### 14.5 Install Other Dependency Packages

```bash
# TF 1.15
pip3 install "numpy==1.18.5" pandas decorator sympy scipy attrs psutil protobuf==3.19.0
# TF 2.6.5
pip3 install "numpy==1.23.5" pandas decorator sympy scipy attrs psutil protobuf==3.19.0
```

> The numpy version must be locked here (install numpy using `numpy==<version>` in the same command as the other packages). Otherwise, pandas/scipy upgrades numpy to 2.x, breaking the ABI compatibility of the h5py installed in step 5. Use protobuf 3.19.0 consistently, the same as in step 11.

### 14.6 Compile and Install npu_device (TF 2.6.5)

TF 2.6.5 uses the standalone `tf_adapter_2.x/` build system in the tfa source code. No source code modification is required. Compile and install directly:

```bash
cd /mnt/workspace/tf_build/tensorflow
bash tf_adapter_2.x/build.sh -c -j8
pip3 install build/dist/python/dist/npu_device-2.6.5-py3-none-manylinux2014_aarch64.whl --upgrade --no-deps
```
