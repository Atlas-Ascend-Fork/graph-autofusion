#!/bin/bash
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

set -euo pipefail
shopt -s nullglob

if [[ $# -lt 2 || $# -gt 3 || $1 != --npu-arch=* || ! ${3:-0} =~ ^[0-9]+$ ]]; then
    echo "Usage: bash $0 --npu-arch=<dav-2201|dav-3510> /path/to/libmodel_specialization.so [device_id]" >&2
    exit 2
fi

npu_arch=${1#--npu-arch=}
case "$npu_arch" in
    dav-2201) soc_series=ascend910b ;;
    dav-3510) soc_series=Ascend950 ;;
    *)
        echo "[ModelSpec] Unsupported NPU architecture: $npu_arch" >&2
        exit 2
        ;;
esac
shift

# PreSmoke checks the success marker after collecting logs from both components.
if [[ ! -f "$1" ]]; then
    echo "[ModelSpec] Model specialization library is missing: $1" >&2
    exit 0
fi

model_library=$(realpath "$1") || exit 0
model_lib_dir=$(dirname "$model_library")
if [[ ! -x "$model_lib_dir/aclrtc_compile_worker" ]]; then
    echo "[ModelSpec] aclrtc_compile_worker is missing or not executable: $model_lib_dir" >&2
    exit 0
fi

examples_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
device_id=${2:-0}
work_root="$PWD/build_out/model-specialization"
mkdir -p "$work_root" || exit 0
work_dir=$(mktemp -d "$work_root/model-spec.XXXXXX") || exit 0
opp_dir="$work_dir/opp"
opp_vendor="$opp_dir/vendors/customize"

prepare_custom_op() {
    local packages
    mkdir -p "$opp_dir" || return
    cmake -S "$examples_dir/custom_op" -B "$work_dir/operator" -DASCEND_SOC_SERIES="$soc_series" || return
    cmake --build "$work_dir/operator" --target binary package -j 8 || return
    packages=("$work_dir"/operator/custom_opp_*.run)
    if [[ ${#packages[@]} -ne 1 ]]; then
        echo "[ModelSpec] Expected one custom OPP package, found ${#packages[@]} in $work_dir/operator" >&2
        return 1
    fi
    bash "${packages[0]}" --quiet --install-path="$opp_dir" || return

    export ASCEND_CUSTOM_OPP_PATH="$opp_vendor"
    export LD_LIBRARY_PATH="$model_lib_dir:$opp_vendor/op_api/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export ASCEND_GLOBAL_LOG_LEVEL=1
    export ASCEND_SLOG_PRINT_TO_STDOUT=1
}

run_example() {
    local name=$1
    local build_dir="$work_dir/$name"
    local run_log="$build_dir/run.log"
    local error_log="$build_dir/stderr.log"

    echo "[ModelSpec] Running $name, log: $run_log"
    cmake -S "$examples_dir/$name" -B "$build_dir" \
        -DMODEL_SPECIALIZATION_LIBRARY="$model_library" -DOPP_VENDOR_PATH="$opp_vendor" || return
    cmake --build "$build_dir" -j 8 || return
    # Keep sample errors separate from the CANN logs printed to stdout.
    (cd "$build_dir" && ./demo "$device_id") > "$run_log" 2> "$error_log" || {
        local status=$?
        echo "[ModelSpec][ERROR] $name failed (exit code $status)" >&2
        if [[ -s "$error_log" ]]; then
            grep -E '^\[ERROR\]' "$run_log" >&2 || true
            cat "$error_log" >&2 || true
        else
            tail -n 60 "$run_log" >&2 || true
        fi
        return "$status"
    }
}

check_specialization() {
    local name=$1 specialized_count=$2
    local run_log="$work_dir/$name/run.log"

    if ! grep -F 'RI task update finished' "$run_log" |
        grep -Fw "count=$specialized_count" > /dev/null; then
        printf "[ModelSpec] %s: missing log entry 'RI task update finished' with 'count=%s' in %s\n" \
            "$name" "$specialized_count" "$run_log" >&2
        return 1
    fi
}

echo "[ModelSpec] arch=$npu_arch soc_series=$soc_series library=$model_library device=$device_id work_dir=$work_dir"
prepare_custom_op || exit 0

failed=0
for example in 'example01_optimize:2' 'example02_optimize_by_flag:1'; do
    IFS=: read -r name specialized_count <<< "$example"
    run_example "$name" && check_specialization "$name" "$specialized_count" || failed=1
done

if [[ $failed -eq 0 ]]; then
    echo "[ModelSpec] Run all examples success"
fi
exit 0
