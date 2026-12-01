# Autofuse MLIR Development Guide

English | [简体中文](./README.md)

| Document | Path |
| ------------- | ----------- |
| Overall architecture | [docs/README_en.md](docs/README_en.md) |
| AscendC API | [api/ascendc/README_en.md](api/ascendc/README_en.md) |

## Description

First run the lightweight check to confirm that the LLVM dependency path resolution logic itself works:

```bash
bash autofuse/mlir/scripts/check_llvm_dependency_resolution.sh
```

Real build and execution have two solutions. Choose either one.

## Solution One: Docker (recommended for macOS/Windows)

### Step1: Pull the prebuilt LLVM image

```bash
bash autofuse/mlir/docker/pull_dev_image.sh
bash autofuse/mlir/docker/validate_llvm_image.sh autofuse-mlir-dev:arm64   # For AArch64. Use :amd64 for x86-64
```

### Step2: Install the CANN Toolkit package (prepared as a Docker Volume)

| CANN package version | Download path |
| ------------- | ----------- |
| Development version | [Latest daily development version](https://ascend.devcloud.huaweicloud.com/artifactory/cann-run-mirror/software/master) |
| Commercial version | [CANN official download center](https://www.hiascend.com/cann/download) |

```bash
bash autofuse/mlir/docker/prepare_cann_volume.sh --toolkit-url <cann-toolkit-run-url-or-local-file-path>
# The default Docker Volume name is cann-volume
docker volume inspect cann-volume
```

`enter_dev_container.sh` mounts the volume into the container, automatically sources `set_env.sh`, and sets
variables such as `LLVM_BUILD_DIR`/`LLVM_DIR`/`MLIR_DIR`/`ASCEND_HOME_PATH`. No manual export is required.

### Step3: Enter the container and build and run cases

```bash
# Build the run package (MLIR integration disabled)
bash autofuse/mlir/scripts/enter_dev_container.sh -- bash build.sh --pkg -j 8

# Build the run package (MLIR integration enabled)
bash autofuse/mlir/scripts/enter_dev_container.sh -- bash build.sh --pkg --enable-mlir -j 8

# Run all Autofuse UTs
bash autofuse/mlir/scripts/enter_dev_container.sh -- bash build.sh -u --module=autofuse_framework -c -j 8

# Run all MLIR UTs, STs, lit tests, and CPU E2E
bash autofuse/mlir/scripts/enter_dev_container.sh -- bash scripts/test/run_autofuse_test.sh -m mlir -j 8

# Run only MLIR UTs and lit tests
bash autofuse/mlir/scripts/enter_dev_container.sh -- bash scripts/test/run_autofuse_test.sh -u -m mlir -j 8

# Run only MLIR STs and CPU E2E
bash autofuse/mlir/scripts/enter_dev_container.sh -- bash scripts/test/run_autofuse_test.sh -s -m mlir -j 8
```

### Step4: Configure Docker in CLion

[CLion Docker Toolchain configuration guide](docs/guides/clion_docker_toolchain_en.md).

## Solution Two: Local build (local/remote Linux)

### Step1: Build LLVM/MLIR
>
> It is recommended to use the following script to clone and build LLVM/MLIR (you can modify the specific build options and parameters in the script as needed). Otherwise, incompatible API forms may occur

By default, it downloads and builds `LLVM/MLIR 21.1.8` and installs it to `/opt/llvm`.

```bash
# Specify the LLVM source directory first. For a CANNLab development environment, the following is recommended:
LLVM_SOURCE_DIR=/mnt/workspace/gitCode/llvm-project
# Otherwise, define it for your own environment:
LLVM_SOURCE_DIR="${HOME}/llvm-project"

# LLVM installation path, which can be modified as needed
AF_LLVM_INSTALL_PREFIX=/opt/llvm

# Build and install LLVM to AF_LLVM_INSTALL_PREFIX
bash autofuse/mlir/scripts/build_llvm.sh "${LLVM_SOURCE_DIR}"
```

### Step2: Install the CANN Toolkit package (see Step2 of Solution One for the download path)

```bash
chmod +x Ascend-cann-toolkit_<version>_linux-<arch>.run

# Use the default ${HOME}/Ascend path (recommended)
./Ascend-cann-toolkit_<version>_linux-<arch>.run -q --install

# Manually specify the installation path
./Ascend-cann-toolkit_<version>_linux-<arch>.run -q --install --install-path=<install_path>
```

### Step3: Build and run the Autofuse test cases (UT, ST, and E2E CPU)

```bash
export LLVM_BUILD_DIR=/opt/llvm
export LLVM_DIR=/opt/llvm/lib/cmake/llvm
export MLIR_DIR=/opt/llvm/lib/cmake/mlir
source ${HOME}/Ascend/ascend-toolkit/set_env.sh

# Build the run package (MLIR enabled)
bash build.sh --pkg --enable-mlir -j 8

# Run all MLIR cases, including ut/st/lit/e2e_cpu
bash scripts/test/run_autofuse_test.sh -m mlir -j 8

# Run only MLIR UTs and lit tests
bash scripts/test/run_autofuse_test.sh -u -m mlir -j 8

# Run only MLIR STs and CPU E2E
bash scripts/test/run_autofuse_test.sh -s -m mlir -j 8
```

### Step4: Run the Autofuse E2E NPU cases
>
> Usually uses the real NPU environment provided by CANNLab

1. Install the TensorFlow or PyTorch/Inductor environment first

```shell
# The current E2E NPU cases support only Inductor. The environment installation command is as follows
# Installation directory: /mnt/workspace/env/venv/torch210_daily/bin/activate
bash scripts/env_install/pytorch/setup_torch_npu_daily.sh
```

1. Run the cases

```shell
source /mnt/workspace/env/venv/torch210_daily/bin/activate
python autofuse/mlir/test/e2e/npu/load_add_store.py
```

## MLIR Codegen Runtime Configuration

MLIR Codegen is controlled at runtime through `--mlir_codegen_config` in the existing `AUTOFUSE_DFX_FLAGS`:

- `none`: Default value. MLIR Codegen is not enabled, and the legacy path is used directly.
- `mlir`: Uses MLIR only. Both failures and not-yet-supported cases return a failure without fallback. Tests and verification use this configuration.
- `fallback`: Prefers MLIR and falls back to legacy when MLIR fails or is not yet supported.
- Invalid values return a failure directly and do not silently fall back to legacy.

```bash
export AUTOFUSE_DFX_FLAGS="--mlir_codegen_config=mlir;--codegen_compile_debug=true;--debug_dir=/tmp/af_debug;"
```

This configuration is independent of `--codegen_compile_debug` and takes effect without enabling Dump.
If `ENABLE_AUTOFUSE_MLIR=OFF` at build time, the legacy path is used even when the runtime configuration is `mlir` or `fallback`.
