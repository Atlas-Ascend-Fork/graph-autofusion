# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import os
from pathlib import Path
import shlex
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[4]


def run_shell_main(script, setup, tmp_path):
    """Exercise shell orchestration with build tools and test executors stubbed."""
    text = script.read_text()
    assert text.rstrip().endswith('main "$@"')
    definitions = text.rsplit('\nmain "$@"', 1)[0]
    build_path = tmp_path / "build"
    program = r"""
cmake() {
  printf 'TRACE cmake %s\n' "$*"
  [[ "$PWD" == "$BUILD_PATH" || "$*" == *"$BUILD_PATH"* ]] || return 92
  return "${MOCK_CMAKE_STATUS:-0}"
}
make() {
  printf 'TRACE make %s\n' "$*"
  [[ -d "$BUILD_PATH" ]] || return 91
  return "${MOCK_MAKE_STATUS:-0}"
}
ctest() { printf 'TRACE ctest %s\n' "$*"; }
g++() { printf 'TRACE compiler %s\n' "$*"; }
env() { :; }
find() { printf 'TRACE find\n' >&2; }
cp() { printf 'TRACE cp %s\n' "$*"; }
"""
    program += definitions
    program += f"""
BUILD_PATH={shlex.quote(str(build_path))}
AUTOFUSE_BUILD_PATH="${{BUILD_PATH}}/autofuse"
OUTPUT_PATH={shlex.quote(str(tmp_path / "output"))}
METADEF_LIB_PATH="${{OUTPUT_PATH}}/metadef/lib"
THREAD_NUM=8
{setup}
main
"""
    return subprocess.run(
        ["bash", "-c", program, str(script)],
        cwd=tmp_path,
        env={**os.environ, "ASCEND_HOME_PATH": str(tmp_path / "cann")},
        text=True,
        capture_output=True,
        check=False,
        timeout=20,
    )


@pytest.mark.parametrize(
    "package,actions,product_required",
    [
        ("off", ["autofuse_framework:all_ut"], False),
        ("off", ["autofuse_ascendc_api:all_ut"], False),
        ("off", ["autofuse_e2e:all_st"], False),
        ("off", ["autofuse_framework:all_ut", "autofuse_e2e:all_st"], False),
        ("on", ["autofuse_framework:all_ut"], True),
        ("off", ["superkernel:py_ut"], True),
        ("off", ["superkernel:py_ut", "autofuse_framework:all_ut"], True),
        ("off", ["multistream:py_ut"], True),
    ],
)
@pytest.mark.parametrize("autofuse_enabled", ["on", "off"])
def test_product_build_is_only_skipped_for_test_owned_autofuse_targets(
    tmp_path, package, actions, product_required, autofuse_enabled
):
    action_words = " ".join(shlex.quote(action) for action in actions)
    setup = f"""
checkopts() {{
  ENABLE_AUTOFUSE={autofuse_enabled}
  ENABLE_BUILD_PACKAGE={package}
  EXEC_ACTIONS=({action_words})
  CHANGED_FILES=
}}
clean_coverage_artifacts() {{ :; }}
autofuse_module_test_suite() {{ printf 'TRACE handler %s:%s\\n' "$1" "$2"; }}
superkernel_py_ut() {{ printf 'TRACE handler %s:%s\\n' "$1" "$2"; }}
multistream_py_ut() {{ printf 'TRACE handler %s:%s\\n' "$1" "$2"; }}
build_package() {{ printf 'TRACE package\\n'; }}
"""
    result = run_shell_main(ROOT / "build.sh", setup, tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert ("TRACE cmake --build" in result.stdout) == (
        product_required and autofuse_enabled == "on"
    )
    assert ("TRACE package" in result.stdout) == (package == "on")
    for action in actions:
        assert f"TRACE handler {action}" in result.stdout


@pytest.mark.parametrize(
    "affinity,quota,expected",
    [
        (96, "1600000 100000", 16),
        (96, "3200000 100000", 32),
        (8, "1600000 100000", 8),
        (96, "max 100000", 96),
        (96, "-1 100000", 96),
        (96, "50000 100000", 1),
        (96, "150000 100000", 2),
        (96, "9223372036854775807 100000", 96),
        (96, "", 96),
        (96, "100000 0", 96),
        (96, "invalid 100000", 96),
    ],
)
def test_default_parallelism_respects_affinity_and_container_quota(
    tmp_path, affinity, quota, expected
):
    setup = f"""
nproc() {{ printf '%s\\n' {affinity}; }}
get_cgroup_cpu_quota() {{ printf '%s\\n' {shlex.quote(quota)}; }}
main() {{ printf 'TRACE cpu=%s\\n' "$(get_available_cpu_count)"; }}
"""
    result = run_shell_main(ROOT / "build.sh", setup, tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"TRACE cpu={expected}\n" in result.stdout


def test_cpu_discovery_ignores_openmp_without_changing_runtime_settings(tmp_path):
    setup = r"""
OMP_NUM_THREADS=1
OMP_THREAD_LIMIT=2
nproc() {
  [[ ! -v OMP_NUM_THREADS && ! -v OMP_THREAD_LIMIT ]] || return 93
  printf '96\n'
}
get_cgroup_cpu_quota() { printf '1600000 100000\n'; }
main() {
  printf 'TRACE cpu=%s\n' "$(get_available_cpu_count)"
  printf 'TRACE omp=%s:%s\n' "$OMP_NUM_THREADS" "$OMP_THREAD_LIMIT"
}
"""
    result = run_shell_main(ROOT / "build.sh", setup, tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "TRACE cpu=16\n" in result.stdout
    assert "TRACE omp=1:2\n" in result.stdout


def test_cpu_discovery_failure_does_not_produce_unbounded_parallelism(tmp_path):
    setup = "nproc() { return 94; }\nmain() { get_available_cpu_count; }\n"
    result = run_shell_main(ROOT / "build.sh", setup, tmp_path)
    assert result.returncode != 0


@pytest.mark.parametrize(
    "arguments,expected",
    [
        ("--pkg", "off"),
        ("--pkg --build-type Debug", "on"),
        ("--pkg --build-type Release", "off"),
        ("--pkg --build-type Release --enable-mlir", "on"),
    ],
)
def test_mlir_default_follows_build_type(tmp_path, arguments, expected):
    setup = f"""
normalize_test_selection() {{ :; }}
main() {{
  checkopts {arguments}
  printf 'TRACE mlir=%s build_type=%s\n' "$ENABLE_AUTOFUSE_MLIR" "$BUILD_TYPE"
}}
"""
    result = run_shell_main(ROOT / "build.sh", setup, tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"TRACE mlir={expected} " in result.stdout


@pytest.mark.parametrize(
    "arguments,enabled,ut,st",
    [
        ("", False, "off", "off"),
        ("-m mlir", True, "on", "on"),
        ("-u -m mlir", True, "on", "off"),
        ("-s -m mlir", True, "off", "on"),
    ],
)
def test_mlir_tests_follow_module_selection(tmp_path, arguments, enabled, ut, st):
    setup = f"""
BUILD_TYPE=Debug
main() {{
  checkopts {arguments}
  if mlir_tests_requested; then
    mlir_tests=on
  else
    mlir_tests=off
  fi
  printf 'TRACE mlir_tests=%s ut=%s st=%s args=%s\n' "$mlir_tests" "$ENABLE_UT" "$ENABLE_ST" "$AUTOFUSE_NON_MLIR_CMAKE_ARGS"
}}
"""
    result = run_shell_main(ROOT / "scripts/test/run_autofuse_test.sh", setup, tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    expected_state = "on" if enabled else "off"
    assert f"TRACE mlir_tests={expected_state} ut={ut} st={st}" in result.stdout
    assert (
        "-D ENABLE_AUTOFUSE_MLIR=OFF -D ENABLE_AUTOFUSE_MLIR_TESTS=OFF" in result.stdout
    )


def autofuse_setup(module, ut, st):
    return f"""
checkopts() {{
  MODEL_NAME={module}
  ENABLE_UT={ut}
  ENABLE_ST={st}
  ENABLE_COV=on
  RUN_V35_TESTS=on
  ASCEND_INSTALL_PATH={shlex.quote(str(ROOT))}
}}
build_ascgen-dev() {{ printf 'TRACE pyautofuse dependency build\\n'; mkdir -p "$BUILD_PATH"; }}
get_coverage() {{ printf 'TRACE coverage\\n'; }}
"""


def test_numeric_api_ut_does_not_build_codegen_or_pyautofuse(tmp_path):
    result = run_shell_main(
        ROOT / "scripts/test/run_autofuse_test.sh",
        autofuse_setup("ascendc_api", "on", "off") + "BUILD_TYPE=Debug\n",
        tmp_path,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "build").is_dir()
    trace = [line for line in result.stdout.splitlines() if line.startswith("TRACE ")]
    make_calls = [line for line in trace if line.startswith("TRACE make ")]
    assert make_calls == ["TRACE make -j8 test_ascendc_api test_ascendc_api_v35"]
    configure = next(line for line in trace if line.startswith("TRACE cmake "))
    assert "-D BUILD_AUTOFUSE=ON" in configure
    assert "-D ENABLE_CPP_UTEST=OFF" in configure
    assert "-D ENABLE_CPP_STEST=OFF" in configure
    assert "-D CMAKE_BUILD_TYPE=Debug" in configure
    assert "TRACE pyautofuse dependency build" not in trace
    assert "TRACE find" not in result.stderr
    ctest_calls = [line for line in trace if line.startswith("TRACE ctest ")]
    assert len(ctest_calls) == 2
    assert "/tests/ut/ascendc" in ctest_calls[0]
    assert "/tests/v35/ut/ascendc" in ctest_calls[1]
    assert all("/tests/ut/e2e" not in call for call in ctest_calls)
    assert "TRACE coverage" in trace
    assert "[autofuse resources][exit]" in result.stdout


def test_autofuse_handler_preserves_requested_build_type(tmp_path):
    setup = r"""
BUILD_TYPE=Debug
bash() { printf 'TRACE child BUILD_TYPE=%s args=%s\n' "$BUILD_TYPE" "$*"; }
main() { autofuse_module_test_suite autofuse_framework all_ut; }
"""
    result = run_shell_main(ROOT / "build.sh", setup, tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "TRACE child BUILD_TYPE=Debug" in result.stdout
    assert "-u -m framework -j 8" in result.stdout


@pytest.mark.parametrize(
    "module,ut,st",
    [
        ("ascendc_api", "off", "on"),
        ("ascendc_api", "on", "on"),
        ("framework", "on", "off"),
    ],
)
def test_other_suites_keep_their_pyautofuse_dependencies(tmp_path, module, ut, st):
    setup = autofuse_setup(module, ut, st)
    setup += r"""
build_ut() { printf 'TRACE ut suite\n'; }
build_st() { printf 'TRACE st suite\n'; }
"""
    result = run_shell_main(ROOT / "scripts/test/run_autofuse_test.sh", setup, tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "TRACE pyautofuse dependency build" in result.stdout
    assert "TRACE coverage" in result.stdout


def test_broadcast_codegen_cases_remain_in_e2e_suite(tmp_path):
    setup = autofuse_setup("e2e", "off", "on")
    setup += "codegen_e2e_st() { printf 'TRACE codegen e2e st\\n'; }\n"
    result = run_shell_main(ROOT / "scripts/test/run_autofuse_test.sh", setup, tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "TRACE pyautofuse dependency build" in result.stdout
    assert "TRACE codegen e2e st" in result.stdout
    make_calls = [
        line for line in result.stdout.splitlines() if line.startswith("TRACE make ")
    ]
    assert len(make_calls) == 1
    assert (
        "test_load_broadcast_store_codegen test_load_broadcast_multi_axis_store_codegen"
        in make_calls[0]
    )
    assert "/tests/ut/e2e" in result.stdout
    assert "TRACE coverage" in result.stdout


def test_e2e_st_runs_att_program_before_coverage(tmp_path):
    setup = autofuse_setup("e2e", "off", "on")
    setup += r"""
build_ascgen-dev() { mkdir -p "$AUTOFUSE_BUILD_PATH/tests"; }
run_mlir_targets() { :; }
"""
    result = run_shell_main(ROOT / "scripts/test/run_autofuse_test.sh", setup, tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    trace = result.stdout.splitlines()
    program_build = next(
        i
        for i, line in enumerate(trace)
        if line.startswith("TRACE make -j8 att_program_st ")
    )
    codegen_st = next(
        i
        for i, line in enumerate(trace)
        if line.startswith("TRACE ctest ")
        and "-L st -L codegen_e2e_st_test1 " in line
        and "-R ^(att_program_st|" in line
    )
    assert program_build < codegen_st < trace.index("TRACE coverage")


def test_all_ut_still_runs_broadcast_codegen_cases(tmp_path):
    setup = autofuse_setup("all", "on", "off")
    for helper in (
        "build_ut_att",
        "build_ut_optimize",
        "build_ut_common",
        "build_test",
        "build_test_ascendc_api_test",
        "py_module_ut",
    ):
        setup += f"{helper}() {{ printf 'TRACE {helper}\\n'; }}\n"
    result = run_shell_main(ROOT / "scripts/test/run_autofuse_test.sh", setup, tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "TRACE pyautofuse dependency build" in result.stdout
    make_calls = [
        line for line in result.stdout.splitlines() if line.startswith("TRACE make ")
    ]
    assert len(make_calls) == 1
    assert (
        "test_load_broadcast_store_codegen test_load_broadcast_multi_axis_store_codegen"
        in make_calls[0]
    )
    assert "/tests/ut/e2e" in result.stdout
    assert "TRACE coverage" in result.stdout


def test_build_failure_is_not_hidden_by_resource_logging(tmp_path):
    setup = autofuse_setup("ascendc_api", "on", "off") + "MOCK_MAKE_STATUS=17\n"
    result = run_shell_main(ROOT / "scripts/test/run_autofuse_test.sh", setup, tmp_path)
    assert result.returncode != 0
    assert "TRACE make -j8 test_ascendc_api test_ascendc_api_v35" in result.stdout
    assert "TRACE ctest " not in result.stdout
    assert "TRACE coverage" not in result.stdout
    assert "[autofuse resources][exit]" in result.stdout


def test_configuration_failure_does_not_build_stale_targets(tmp_path):
    setup = autofuse_setup("ascendc_api", "on", "off") + "MOCK_CMAKE_STATUS=19\n"
    result = run_shell_main(ROOT / "scripts/test/run_autofuse_test.sh", setup, tmp_path)
    assert result.returncode != 0
    assert (tmp_path / "build").is_dir()
    assert "TRACE cmake " in result.stdout
    assert "TRACE make " not in result.stdout
    assert "TRACE ctest " not in result.stdout
    assert "[autofuse resources][exit]" in result.stdout


def test_make_targets_parallel_resolves_makefile2_all_targets(tmp_path):
    build_dir = tmp_path / "build"
    makefile2 = build_dir / "CMakeFiles" / "Makefile2"
    makefile2.parent.mkdir(parents=True)
    makefile2.write_text(
        "t1_codegen: sub/t1/CMakeFiles/t1_codegen.dir/rule\n"
        "t2_codegen: sub/t2/CMakeFiles/t2_codegen.dir/rule\n"
    )
    setup = """
main() {
  cd "$BUILD_PATH"
  make_targets_parallel "" t1_codegen t2_codegen
}
"""
    result = run_shell_main(ROOT / "scripts/test/run_autofuse_test.sh", setup, tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    make_calls = [
        line for line in result.stdout.splitlines() if line.startswith("TRACE make ")
    ]
    assert make_calls == [
        "TRACE make cmake_check_build_system",
        (
            "TRACE make -f CMakeFiles/Makefile2 -j8 "
            "sub/t1/CMakeFiles/t1_codegen.dir/all "
            "sub/t2/CMakeFiles/t2_codegen.dir/all"
        ),
    ]


def test_make_targets_parallel_falls_back_when_target_missing_in_makefile2(tmp_path):
    build_dir = tmp_path / "build"
    makefile2 = build_dir / "CMakeFiles" / "Makefile2"
    makefile2.parent.mkdir(parents=True)
    makefile2.write_text("t1_codegen: sub/t1/CMakeFiles/t1_codegen.dir/rule\n")
    setup = """
main() {
  make_targets_parallel "$BUILD_PATH" t1_codegen missing_target
}
"""
    result = run_shell_main(ROOT / "scripts/test/run_autofuse_test.sh", setup, tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    make_calls = [
        line for line in result.stdout.splitlines() if line.startswith("TRACE make ")
    ]
    assert make_calls == [
        f"TRACE make -C {build_dir} cmake_check_build_system",
        f"TRACE make -C {build_dir} -j8 t1_codegen missing_target",
    ]


def test_make_targets_parallel_keeps_single_target_direct(tmp_path):
    build_dir = tmp_path / "build"
    makefile2 = build_dir / "CMakeFiles" / "Makefile2"
    makefile2.parent.mkdir(parents=True)
    makefile2.write_text("t1_codegen: sub/t1/CMakeFiles/t1_codegen.dir/rule\n")
    setup = """
main() {
  cd "$BUILD_PATH"
  make_targets_parallel "" t1_codegen
}
"""
    result = run_shell_main(ROOT / "scripts/test/run_autofuse_test.sh", setup, tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    make_calls = [
        line for line in result.stdout.splitlines() if line.startswith("TRACE make ")
    ]
    assert make_calls == ["TRACE make -j8 t1_codegen"]


def test_framework_ut_builds_once_and_runs_all_suites_in_parallel(tmp_path):
    setup = autofuse_setup("framework", "on", "off")
    setup += r"""
ldd() { printf 'TRACE ldd %s\n' "$*"; }
run_py_module_test() { printf 'TRACE pytest %s\n' "$1"; }
"""
    result = run_shell_main(ROOT / "scripts/test/run_autofuse_test.sh", setup, tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    make_calls = [
        line for line in result.stdout.splitlines() if line.startswith("TRACE make ")
    ]
    assert make_calls == [
        "TRACE make -j8 att_ut optimize_ut test_common test_main pyautofuse"
    ]
    assert "===== [UT framework] att_ut (rc=0) =====" in result.stdout
    assert "===== [UT framework] optimize_ut (rc=0) =====" in result.stdout
    assert "===== [UT framework] test_common (rc=0) =====" in result.stdout
    assert "===== [UT framework] test_main (rc=0) =====" in result.stdout
    assert "===== [UT framework] py_module_ut (rc=0) =====" in result.stdout
    assert "TRACE pytest " in result.stdout
    assert "TRACE coverage" in result.stdout


def test_framework_ut_propagates_parallel_suite_failure(tmp_path):
    setup = autofuse_setup("framework", "on", "off")
    setup += r"""
ldd() { printf 'TRACE ldd %s\n' "$*"; }
run_py_module_test() { printf 'TRACE pytest fail\n'; return 23; }
"""
    result = run_shell_main(ROOT / "scripts/test/run_autofuse_test.sh", setup, tmp_path)
    assert result.returncode != 0
    assert "===== [UT framework] py_module_ut (rc=23) =====" in result.stdout
    assert "TRACE coverage" not in result.stdout


def test_framework_st_builds_once_and_runs_all_suites_in_parallel(tmp_path):
    setup = autofuse_setup("framework", "off", "on")
    setup += r"""
run_py_module_test() { printf 'TRACE pytest %s\n' "$1"; }
"""
    result = run_shell_main(ROOT / "scripts/test/run_autofuse_test.sh", setup, tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    make_calls = [
        line for line in result.stdout.splitlines() if line.startswith("TRACE make ")
    ]
    assert make_calls == ["TRACE make -j8 att_st test_common_st optimize_st pyautofuse"]
    assert "===== [ST framework] att_st (rc=0) =====" in result.stdout
    assert "===== [ST framework] test_common_st (rc=0) =====" in result.stdout
    assert "===== [ST framework] optimize_st (rc=0) =====" in result.stdout
    assert "===== [ST framework] py_module_st (rc=0) =====" in result.stdout
    assert "TRACE coverage" in result.stdout
