# TensorFlow Environment Build and Deployment

## Prerequisites

Direct installation of TensorFlow and the TF Adapter (the route other than source code compilation) does not depend on the CANN package. The CANN package is required only when a test case runs. Complete the prerequisite preparations as follows:

1. Install the toolkit and ops packages correctly and configure environment variables (required for running test cases) by referring to [Quick Installation](../../en/quick_install.md) or [Install CANN - Ascend Community](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/910beta3/softwareinst/instg/instg_0000.html).
2. Set up the TensorFlow environment by following the steps below.

> **NOTE**: `/mnt/workspace` in the following text is the mount directory of the Huawei Cloud development environment. Replace it based on the actual environment.

---

## 1. Create a Virtual Environment

Both the x86_64 and aarch64 architectures use pyenv to install the specified Python version and create a virtual environment. The steps are the same.

### 1. Install pyenv

```bash
cd /mnt/workspace
git clone https://github.com/pyenv/pyenv.git

# Temporarily set the following environment variables (adding them to the system PATH is recommended)
export PYENV_ROOT="/mnt/workspace/pyenv"
export PATH="$PYENV_ROOT/bin:$PATH"
```

### 2. Install the Specified Python Version

Select the Python version based on the required TF version:

- TF 1.15.0 → Python 3.7
- TF 2.6.5 → Python 3.9

```bash
# Install python3.7 (download from the specified China mirror)
PYTHON_BUILD_MIRROR_URL="https://mirrors.huaweicloud.com/python" \
PYTHON_BUILD_MIRROR_URL_SKIP_CHECKSUM=1 \
pyenv install 3.7.11

# Or install python3.9
PYTHON_BUILD_MIRROR_URL="https://mirrors.huaweicloud.com/python" \
PYTHON_BUILD_MIRROR_URL_SKIP_CHECKSUM=1 \
pyenv install 3.9.25
```

### 3. Create and Activate a Virtual Environment

```bash
# Create a virtual environment (TF 1.15)
/mnt/workspace/pyenv/versions/3.7.11/bin/python3.7 -m venv /mnt/workspace/venv/test_tf1

# Or create a virtual environment (TF 2.6.5)
/mnt/workspace/pyenv/versions/3.9.25/bin/python3.9 -m venv /mnt/workspace/venv/test_tf2

# Activate the virtual environment
source /mnt/workspace/venv/test_tf1/bin/activate   # TF 1.15
# Or
source /mnt/workspace/venv/test_tf2/bin/activate   # TF 2.6.5

# Upgrade pip
pip install --upgrade pip
```

> **NOTE**: All subsequent commands run in the activated virtual environment by default. Do not exit this environment.

---

## 2. Install TensorFlow

### x86_64 Architecture

On x86_64, both TF 1.15 and TF 2.6.5 have official precompiled wheel packages, which can be installed directly using pip.

```bash
# TF 1.15
pip3 install tensorflow==1.15.0
export CUDA_VISIBLE_DEVICES=-1

# Or TF 2.6.5
pip3 install tensorflow==2.6.5
export CUDA_VISIBLE_DEVICES=-1
```

### aarch64 Architecture

On aarch64, TensorFlow has no official precompiled wheel packages and must be compiled from source code. For the complete compilation procedure of TF 1.15.0 and TF 2.6.5 (including the nsync modification, bazel compilation, and TF Adapter compilation), refer to [TF Source Code Compilation on aarch64](build_tf_aarch64_en.md). That document describes the differences between the two versions (such as Python, numpy, h5py, bazel, and TF Adapter paths) separately.

---

## 3. Install the Framework Plugin Package

### x86_64 Architecture

```bash
# TF 1.15 (npu_bridge)
wget https://gitcode.com/cann/tensorflow/releases/download/tfa_v0.0.48_9.0.0/npu_bridge-1.15.0-py3-none-manylinux2014_x86_64.whl
pip3 install npu_bridge-1.15.0-py3-none-manylinux2014_x86_64.whl --force-reinstall

# Or TF 2.6.5 (npu_device)
wget https://gitcode.com/cann/tensorflow/releases/download/tfa_v0.0.48_9.0.0/npu_device-2.6.5-py3-none-manylinux2014_x86_64.whl
pip3 install npu_device-2.6.5-py3-none-manylinux2014_x86_64.whl --force-reinstall
```

### aarch64 Architecture

TF 1.15 (npu_bridge): Modify three places in the tfa source code (`tf_adapter/`) and then compile. For details, refer to the "Compile and Install the TF Adapter" section in [TF Source Code Compilation on aarch64](build_tf_aarch64_en.md).

TF 2.6.5 (npu_device): Use the standalone `tf_adapter_2.x/` build system in the tfa source code. No source code modification is required.

```bash
git clone https://gitcode.com/cann/tensorflow.git
cd tensorflow/tf_adapter_2.x && bash build.sh -c -j8
pip3 install build/dist/python/dist/npu_device-2.6.5-py3-none-manylinux2014_aarch64.whl --upgrade --no-deps
```

---

## 4. Install Other Dependencies

```bash
# TF 1.15
pip3 install "numpy==1.18.5" pandas decorator sympy scipy attrs psutil protobuf==3.19.0
# TF 2.6.5
pip3 install "numpy==1.23.5" pandas decorator sympy scipy attrs psutil protobuf==3.19.0
```

> numpy must be installed in the same command as the other packages to lock the version. Otherwise, pandas/scipy upgrades numpy to 2.x, breaking the ABI compatibility of h5py.

---

## 5. One-Step Configuration Script (x86_64 Only)

On x86_64, you can use the one-step configuration script to automatically complete the preceding steps (installing TF, the NPU Adapter, and dependencies online):

```bash
bash scripts/env_install/tensorflow/setup_tf_env.sh
```

After the script completes, activate the environment:

```bash
source scripts/env_install/env/activate_tf1.sh    # TF 1.15
# Or
source scripts/env_install/env/activate_tf2.sh    # TF 2.6.5
```

> **This script does not apply to aarch64**: On aarch64, compile TF manually by following [TF Source Code Compilation on aarch64](build_tf_aarch64_en.md).
