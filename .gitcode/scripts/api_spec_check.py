#!/usr/bin/env python3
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
"""图&框架领域 API 补充规范 机检脚本.

依据《图&框架领域 API 补充规范》对 PR 新增/修改的对外 API 头文件做增量检查. 规范明确"仅对新增 API 生效,
既有对外接口若已与要求不符暂不追溯调整", 因此本脚本只看 PR 新增的行与新增的文件, 不追溯存量代码.

可机检条款(括号内为默认级别, 可通过 --severity 或 .gitcode/api_spec_check.json 调整为 block/warn/off):
  1.2 命名空间      (阻断) 新增的顶层 namespace 必须是 ge(编译阶段)或 gert(执行阶段);
                             新增到存量遗留命名空间(domi/fe 等)的只告警.
  1.4 [[nodiscard]] (阻断) 新增的返回错误码(graphStatus/Status)的函数声明必须标注 [[nodiscard]].
  2.1 所有权        (阻断) 对外头文件新增代码不得使用 new / delete / std::auto_ptr;
                    (告警) 新增函数返回裸指针(可选含引用)且注释未说明所有权/生命周期.
  2.2 线程安全      (告警) 新增的非 const 成员函数、自由函数及类, 其注释需声明线程安全性与并发模型
                             (规范约定 const 成员函数默认支持并发调用, 豁免).
  4.1 头文件依赖    (阻断) 修改/新增的对外头文件必须自包含(可单独编译通过): 基线通过而修改后不通过才阻断,
                             基线本身已不自包含的只告警, 因缺少三方/生成头文件无法验证的跳过.
  6.2 导出符号      (告警) 新增的类/结构体定义需带可见性宏(如 GE_FUNC_DEV_VISIBILITY / ACL_FUNC_VISIBILITY).

只能人工评审、本脚本不覆盖的条款: 1.1 代码风格(由 precommit/codecheck 覆盖)、1.3 必选参数数量、
  1.4 const 成员函数、2.1 入参所有权、3.1 报错前置、3.2 编译期错误质量、5.1 MRE/TFS、6.1 CMake 包.

输入: get-pr 插件产出的 update_file_detail.txt(git diff -U0 -w --no-renames) 与 pr_filelist_mod.txt
  (--name-status); 两者都拿不到时回退为在仓库内执行 git diff origin/<目标分支>...HEAD.

用法:
  python3 api_spec_check.py --repo-root . [--repo-name ge] [--diff-file update_file_detail.txt]
      [--mod-file pr_filelist_mod.txt] [--target-branch master] [--all]
      [--config .gitcode/api_spec_check.json] [--severity 2.2-thread-doc=block]
      [--json ApiSpecCheck_<PR号>.json]
退出码: 0 通过(允许有告警) / 1 存在阻断项 / 2 脚本自身或输入错误.
"""

import argparse
import bisect
import json
import logging
import os
import re
import shutil
import subprocess
import sys
from collections import OrderedDict, namedtuple
from concurrent.futures import ThreadPoolExecutor

LOG_PREFIX = "[api_spec_check]"
logging.basicConfig(
    level=logging.INFO,
    format=LOG_PREFIX + " %(levelname)s: %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("api_spec_check")

HEADER_EXTS = (".h", ".hpp", ".hh", ".hxx")
EXIT_PASS, EXIT_BLOCK, EXIT_ERROR = 0, 1, 2
LEVELS = ("block", "warn", "off")

# 条款 -> 默认级别
DEFAULT_SEVERITY = OrderedDict(
    [
        ("1.2-namespace-new", "block"),
        ("1.2-namespace-legacy", "warn"),
        ("1.4-nodiscard", "block"),
        ("2.1-raw-new-delete", "block"),
        ("2.1-auto-ptr", "block"),
        ("2.1-ownership-doc", "warn"),
        ("2.2-thread-doc", "warn"),
        ("4.1-self-contained", "block"),
        ("4.1-self-contained-legacy", "warn"),
        ("6.2-visibility", "warn"),
    ]
)

RULE_TITLES = {
    "1.2-namespace-new": "1.2 命名空间",
    "1.2-namespace-legacy": "1.2 命名空间(存量遗留)",
    "1.4-nodiscard": "1.4 [[nodiscard]]",
    "2.1-raw-new-delete": "2.1 所有权(裸 new/delete)",
    "2.1-auto-ptr": "2.1 所有权(auto_ptr)",
    "2.1-ownership-doc": "2.1 所有权(裸指针/引用返回值文档)",
    "2.2-thread-doc": "2.2 线程安全说明",
    "4.1-self-contained": "4.1 头文件自包含",
    "4.1-self-contained-legacy": "4.1 头文件自包含(存量遗留)",
    "6.2-visibility": "6.2 导出符号可见性",
}

MANUAL_REVIEW_ITEMS = (
    "人工评审项(未机检): 1.1 代码风格  1.3 必选参数数量  1.4 const 成员函数  2.1 入参所有权  "
    "3.1 报错前置  3.2 编译期错误质量  5.1 MRE/TFS  6.1 CMake 包"
)

WARN_HINT = (
    "(告警不阻断合入, 请确认是否符合规范; 误报可在该行加注释 api-spec-ignore %s)"
)
NODISCARD_MESSAGE = "函数 '%s' 返回错误码 '%s' 但未标注 [[nodiscard]]; 规范 1.4 要求返回值承载错误码的函数显式标注, 避免调用方忽略"
THREAD_MESSAGE = "函数 '%s' 的注释未声明线程安全性与并发模型(可重入/线程安全/非线程安全); 规范 2.2 要求在文档中说明"
CLASS_THREAD_MESSAGE = (
    "新增类 '%s' 的注释未声明线程安全性与并发模型; 规范 2.2 要求 API 在文档中说明"
)
OWNERSHIP_MESSAGE = "函数 '%s' 返回%s, 注释未说明所有权/生命周期; 规范 2.1 要求引用与裸指针返回值在 API 文档中说明所有权语义"
VISIBILITY_MESSAGE = "新增类 '%s' 未带可见性宏(如 GE_FUNC_DEV_VISIBILITY / ACL_FUNC_VISIBILITY); 规范 6.2 建议仅显式导出对外 API"
RAW_MESSAGE = (
    "对外头文件新增代码使用了 '%s'; 规范 2.1 要求通过智能指针等机制明确所有权, "
    "请改用 std::unique_ptr / std::shared_ptr"
)
NS_NEW_MESSAGE = "新增顶层命名空间 '%s' 不符合规范 1.2: 编译阶段统一使用 ge, 执行阶段统一使用 gert(编译/执行共用则用 gert)"
NS_LEGACY_MESSAGE = "新增代码落在存量遗留命名空间 '%s' 中; 规范 1.2 要求编译阶段用 ge、执行阶段用 gert, 新增 API 不应再扩展该命名空间"
SC_NEW_MESSAGE = "头文件不自包含, 单独编译失败: %s  → 规范 4.1 要求头文件直接包含自身用到的依赖, 请补齐 #include"
SC_LEGACY_MESSAGE = "头文件不自包含(基线同样不自包含, 存量问题): %s"
SC_OTHER_MESSAGE = (
    "头文件单独编译失败(非名称查找类错误, 请人工确认是否缺少直接依赖): %s"
)
SC_BASE_UNKNOWN_MESSAGE = "头文件单独编译失败且基线版本不可读(无法确认是否为存量问题, 请检查目标分支是否已拉取): %s"

# 各仓预设: 对外 API 头文件根目录、允许的命名空间、错误码返回类型、自包含检查所需的 include 目录
PRESETS = {
    "ge": {
        "api_include_dirs": ["inc", "pkg_inc"],
        "exclude_patterns": ["third_party", "/stub/"],
        "allowed_namespaces": ["ge", "gert"],
        "error_return_types": ["graphStatus", "Status"],
        "self_contained": {
            "enabled": True,
            # ge 仓内 metadef 源码位于 graph_metadef/, 其对外头文件在 graph_metadef/inc
            "include_dirs": [
                "inc",
                "inc/external",
                "inc/graph_metadef",
                "inc/graph_metadef/external",
                "inc/framework",
                "inc/common",
                "inc/parser",
                "pkg_inc",
                "graph_metadef/inc",
                "graph_metadef/inc/external",
                "graph_metadef/pkg_inc",
            ],
        },
    },
    "metadef": {
        "api_include_dirs": ["inc", "pkg_inc"],
        "exclude_patterns": ["third_party", "/stub/"],
        "allowed_namespaces": ["ge", "gert"],
        "error_return_types": ["graphStatus", "Status"],
        "self_contained": {
            "enabled": True,
            "include_dirs": [
                "inc",
                "inc/external",
                "inc/graph",
                "inc/common",
                "inc/base",
                "inc/register",
                "pkg_inc",
            ],
        },
    },
    "graph-autofusion": {
        "api_include_dirs": ["super_kernel/include", "model_specialization/include"],
        "exclude_patterns": ["third_party"],
        "allowed_namespaces": ["ge", "gert", "af"],
        "error_return_types": ["aclError", "graphStatus", "Status"],
        # 对外头文件是 extern "C" 的 C 兼容头, [[nodiscard]] 在 C23 之前不合法, 故只告警
        # (建议用兼容宏: #if defined(__cplusplus) && __cplusplus >= 201703L ... [[nodiscard]] ... #endif)
        "severity": {"1.4-nodiscard": "warn"},
        "self_contained": {
            "enabled": True,
            "include_dirs": ["super_kernel/include", "model_specialization/include"],
        },
    },
}
DEFAULT_PRESET = {
    "api_include_dirs": ["inc"],
    "exclude_patterns": ["third_party"],
    "allowed_namespaces": ["ge", "gert"],
    "error_return_types": ["graphStatus", "Status"],
    "self_contained": {"enabled": True, "include_dirs": ["inc"]},
}

# 缺失时视为"三方/生成头文件, 无法验证"的 include 前缀; 其余缺失路径视为仓库内引用错误(按不自包含阻断)
EXTERNAL_MISSING_PREFIXES = {
    "ge": [
        "graph/",
        "external/",
        "exe_graph/",
        "register/",
        "base/",
        "common/",
        "acl/",
        "google/",
        "nlohmann/",
        "securec",
        "cuda",
        "openssl",
        "proto/",
        "metadef/",
    ],
    "metadef": ["acl/", "google/", "nlohmann/", "securec", "cuda", "openssl", "proto/"],
    "graph-autofusion": [
        "acl/",
        "google/",
        "nlohmann/",
        "securec",
        "cuda",
        "openssl",
        "ge/",
        "graph/",
        "register/",
    ],
}
SELF_CONTAINED_DEFAULTS = {
    "enabled": True,
    "include_dirs": [],
    "cxx": None,  # None 表示自动探测 clang++ / g++
    "std": "-std=c++17",
    "extra_flags": [],
    "timeout": 90,
    "max_workers": 8,
}

Finding = namedtuple("Finding", "rule level path line message evidence")
FileChange = namedtuple("FileChange", "path status added")
Chunk = namedtuple("Chunk", "text start_line end_line term start end")
RunInfo = namedtuple("RunInfo", "findings api_changes src json_path total_changes")

SUPPRESS_RE = re.compile(r"api-spec-ignore((?:\s+[\d.]+)*)")
NAMESPACE_RE = re.compile(
    r"^\s*(?:inline\s+)?namespace\s+([A-Za-z_]\w*)(?:::[A-Za-z_]\w*)*\s*(?:\{|$)"
)
NAMESPACE_ALIAS_RE = re.compile(r"^\s*namespace\s+[A-Za-z_]\w*\s*=")
EXTERN_C_RE = re.compile(r'extern\s*"[^"]*"\s*\{')
ACCESS_LABEL_RE = re.compile(r"^\s*(?:(?:public|private|protected)\s*:\s*)+")
OPERATOR_NAME = (
    r"operator\s*(?:\[\]|&&|\|\||<<|>>|<=|>=|==|!=|->|\(\)|~|[+\-*/%^&|!<>=]+)"
)
NODISCARD_RE = re.compile(
    r"\[\[\s*(?:gnu\s*::\s*)?nodiscard|\b[A-Z_]*NODISCARD[A-Z_]*\b"
)
NEW_EXPR_RE = re.compile(r"\bnew\s+(?:[A-Za-z_]\w*::)*[A-Za-z_]\w*")
DELETE_EXPR_RE = re.compile(r"\bdelete\b\s*(?:\[\s*\]\s*)?(?=[A-Za-z_(])")
AUTO_PTR_RE = re.compile(r"\bauto_ptr\b")
RAW_RULES = (
    ("2.1-raw-new-delete", NEW_EXPR_RE),
    ("2.1-raw-new-delete", DELETE_EXPR_RE),
    ("2.1-auto-ptr", AUTO_PTR_RE),
)
CLASS_DEF_RE = re.compile(
    r"^\s*(?:template\s*<[^{};]*>\s*)?(?:class|struct)\s+(?:alignas\s*\([^)]*\)\s*)?"
    r"(?:[A-Z_][A-Z0-9_]*\s+)*([A-Za-z_]\w*)"
)
MEMBER_FUNC_RE = re.compile(
    r"\)\s*(?:const\s*)?(?:noexcept\s*)?(?:override\b|final\b)?\s*(?:=\s*(?:0|default|delete)\s*)?[;{]"
)
VISIBILITY_RE = re.compile(
    r"\w*VISIBILITY\w*|__attribute__\s*\(\s*\(\s*visibility|\b[A-Z_]*EXPORT[A-Z_]*\b|__declspec\s*\(\s*dllexport"
)
COMMENT_LINE_RE = re.compile(r"^\s*(?://|/\*|\*)")
MACRO_LINE_RE = re.compile(
    r"^\s*(?:(?:[A-Z][A-Z0-9_]*|\[\[[^\]]*\]\]|__attribute__\s*\(\([^)]*\)\)|template\s*<[^{};]*>)\s*)+$"
)
THREAD_DOC_RE = re.compile(
    r"线程|并发|重入|thread|re-?entrant|concurren", re.IGNORECASE
)
OWNERSHIP_DOC_RE = re.compile(
    r"所有权|生命周期|借用|归调用方|调用方负责|调用方释放|由调用方|ownership|lifetime|owner|caller",
    re.IGNORECASE,
)
MISSING_FILE_RE = re.compile(
    r"fatal error:\s*(?:[^:\n]+:\s*)?(?:'[^'\n]*'\s*)?(?:No such file or directory|file not found)"
)
NAME_LOOKUP_RE = re.compile(
    r"does not name a type|was not declared|is not a member of|has not been declared|incomplete type|"
    r"undeclared identifier|no member named|expected (?:type-specifier|unqualified-id|declarator|primary-expression|"
    r"';'|['\"]|namespace name)|is not a class|is not a template|invalid use of|use of undeclared|"
    r"has no member|is not declared|cannot be resolved|unknown type name"
)
DIFF_HEADER_RE = re.compile(r'^diff --git (?:"?a/(.*?)"?) (?:"?b/(.*?)"?)$')
HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")


def detect_repo_name(args):
    name = args.repo_name or os.environ.get("repo_name") or ""
    if name not in PRESETS:
        guess = os.path.basename(os.path.abspath(args.repo_root))
        name = guess if guess in PRESETS else name
    return name


def base_config(repo_name):
    preset = PRESETS.get(repo_name, DEFAULT_PRESET)
    return {
        "repo_name": repo_name or "<unknown>",
        "api_include_dirs": list(preset["api_include_dirs"]),
        "exclude_patterns": list(preset["exclude_patterns"]),
        "allowed_namespaces": list(preset["allowed_namespaces"]),
        "error_return_types": list(preset["error_return_types"]),
        "self_contained": dict(
            SELF_CONTAINED_DEFAULTS, **preset.get("self_contained", {})
        ),
        "external_missing_prefixes": list(EXTERNAL_MISSING_PREFIXES.get(repo_name, [])),
        "ownership_doc": "pointers_only",  # pointers_only | pointers_and_references | off
        "thread_doc_classes": True,
        "visibility_check": True,
        "severity": dict(DEFAULT_SEVERITY, **preset.get("severity", {})),
    }


def apply_config_file(cfg, config_path):
    with open(config_path, "r", encoding="utf-8") as f:
        user_cfg = json.load(f)
    for key, value in user_cfg.items():
        if key == "self_contained":
            cfg["self_contained"].update(value)
        elif key == "severity":
            cfg["severity"].update(value)
        elif key in cfg:
            cfg[key] = value
        else:
            logger.warning("配置项 %s 未知, 已忽略 (%s)", key, config_path)
    logger.info("已加载配置文件: %s", config_path)


def apply_severity_overrides(cfg, items):
    for item in items or []:
        rule, _, level = item.partition("=")
        if rule not in cfg["severity"] or level not in LEVELS:
            raise ValueError(
                "--severity 格式应为 规则ID=block|warn|off, 实际: %s" % item
            )
        cfg["severity"][rule] = level


def load_config(args):
    cfg = base_config(detect_repo_name(args))
    cfg["base_dir"] = getattr(args, "base_dir", None)
    config_path = args.config or os.path.join(
        args.repo_root, ".gitcode", "api_spec_check.json"
    )
    if os.path.isfile(config_path):
        apply_config_file(cfg, config_path)
    apply_severity_overrides(cfg, args.severity)
    return cfg


def severity_of(cfg, rule_id):
    return cfg["severity"].get(rule_id, "warn")


def finding(rule_id, level, loc, message, evidence=""):
    path, line = loc
    return Finding(rule_id, level, path, line, message, evidence.strip()[:200])


class Context(object):
    """一次检查的共享状态: 配置、存量命名空间、规则正则与结果集合."""

    def __init__(self, cfg, legacy):
        self.cfg = cfg
        self.legacy = legacy
        self.findings = []
        self.regexes = build_decl_regexes(cfg["error_return_types"])

    def level(self, rule_id):
        return severity_of(self.cfg, rule_id)

    def enabled(self, rule_id):
        return self.level(rule_id) != "off"

    def add(self, rule_id, loc, message, evidence=""):
        rule_level = self.level(rule_id)
        self.findings.append(finding(rule_id, rule_level, loc, message, evidence))


def _open_diff_file(changes, line):
    m = DIFF_HEADER_RE.match(line)
    if not m:
        return None
    path = (m.group(2) or m.group(1) or "").strip()
    return changes.setdefault(path, {"status": "M", "added": set()})


def _consume_diff_line(cur, line, in_hunk, new_ln):
    if line.startswith("new file mode"):
        cur["status"] = "A"
    elif line.startswith("deleted file mode"):
        cur["status"] = "D"
    elif not in_hunk:
        return new_ln  # index / --- / +++ 等文件头
    elif line.startswith("+"):
        cur["added"].add(new_ln)
        new_ln += 1
    elif line.startswith(" "):
        new_ln += 1
    return new_ln


def parse_unified_diff(text):
    """解析 git diff -U0 输出, 返回 {路径: {"status": A/M/D, "added": 新文件中被新增的行号集合}}."""
    changes = OrderedDict()
    cur = None
    in_hunk = False
    new_ln = 0
    for line in text.split("\n"):
        if line.startswith("diff --git "):
            in_hunk = False
            cur = _open_diff_file(changes, line)
        elif cur is not None:
            if line.startswith("@@ "):
                in_hunk, new_ln = True, _hunk_new_start(line)
            else:
                new_ln = _consume_diff_line(cur, line, in_hunk, new_ln)
    return changes


def _hunk_new_start(line):
    m = HUNK_RE.match(line)
    return int(m.group(1)) if m else 0


def parse_name_status(text):
    """解析 git diff --name-status 输出, 返回 {路径: A/M/D}."""
    result = {}
    for line in text.split("\n"):
        parts = line.split("\t")
        if len(parts) >= 2 and parts[0][:1] in ("A", "M", "D"):
            result[parts[-1].strip().strip('"')] = parts[0][:1]
    return result


def read_text(path):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def run_git(repo_root, git_args):
    cmd = ["git", "-C", repo_root, "-c", "core.quotePath=false"] + git_args
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=120,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        logger.warning("git %s 执行失败: %r", " ".join(git_args[:2]), exc)
        return None
    if proc.returncode != 0:
        logger.info(
            "git %s 不可用(rc=%d): %s",
            " ".join(git_args[:2]),
            proc.returncode,
            proc.stderr.decode("utf-8", "replace").strip()[:200],
        )
        return None
    return proc.stdout.decode("utf-8", "replace")


def read_diff_text(args):
    """读取 get-pr 产出的差异文件; 空文件视为基础设施异常(不能当作"无改动"放行)."""
    if not args.diff_file or not os.path.isfile(args.diff_file):
        if args.diff_file and not args.all:
            logger.info("未找到 %s", args.diff_file)
        return None, None
    text = read_text(args.diff_file)
    if not text.strip():
        logger.warning(
            "%s 为空文件(checkout 可能回落到默认分支), 忽略该文件", args.diff_file
        )
        return None, None
    return text, os.path.basename(args.diff_file)


def read_status_map(args):
    if not args.mod_file or not os.path.isfile(args.mod_file):
        if args.mod_file and not args.all:
            logger.info("未找到 %s", args.mod_file)
        return {}
    return parse_name_status(read_text(args.mod_file))


def merge_status_map(changes, mod_map):
    for path, status in mod_map.items():
        if path not in changes:
            changes[path] = {"status": status, "added": set()}
        else:
            changes[path]["status"] = status
    return changes


def fallback_git_diff(args, mod_map):
    """回退: 在仓库内直接 diff 目标分支, 返回 (changes, 来源) 或 (None, None)."""
    target = args.target_branch or os.environ.get("TARGET_BRANCH") or ""
    candidates = ["origin/" + target, target] if target else []
    for base in candidates:
        out = run_git(
            args.repo_root, ["diff", "-U0", "-w", "--no-renames", base + "...HEAD"]
        )
        if out is None:
            continue
        if not out.strip():
            return None, "empty"  # 真实差异为空(如纯空白改动), 不是取数失败
        changes = merge_status_map(parse_unified_diff(out), mod_map)
        return changes, "git diff %s...HEAD" % base
    return None, None


def _resolve_without_diff(args, mod_map, changes):
    """差异文件缺失或为空: 用仓库内 git diff 取逐行数据; 只有 git diff 确认为空(纯空白改动)才退化为仅文件状态."""
    fallback, fallback_src = fallback_git_diff(args, mod_map)
    if fallback:
        return fallback, fallback_src
    if fallback_src == "empty":
        return changes, (_status_only_source() if changes else None)
    if changes:
        raise RuntimeError(
            "差异文件为空且无法通过 git diff origin/<目标分支>...HEAD 取得逐行差异, 拒绝在缺少逐行差异的情况下检查"
        )
    return changes, None


def _status_only_source():
    logger.warning(
        "仅有文件状态清单、没有逐行差异, 1.2/1.4/2.1/2.2 逐行规则本次无法执行, 仅执行 4.1"
    )
    return "pr_filelist_mod.txt(仅文件状态, 无逐行差异)"


def collect_changes(args):
    """返回 (changes, 来源描述). 没有任何变更来源时抛 RuntimeError(exit 2), 不允许静默通过."""
    diff_text, src = read_diff_text(args)
    mod_map = read_status_map(args)
    changes = merge_status_map(
        parse_unified_diff(diff_text) if diff_text is not None else OrderedDict(),
        mod_map,
    )
    if diff_text is None and not args.all:
        changes, src = _resolve_without_diff(args, mod_map, changes)
    if src is None and not changes and not args.all:
        raise RuntimeError(
            "无法获得 PR 变更差异: 请确认 update_file_detail.txt / pr_filelist_mod.txt 已下载, "
            "或指定 --target-branch 以便在仓库内执行 git diff"
        )
    return changes, src


def is_api_header(cfg, path):
    if not path.lower().endswith(HEADER_EXTS):
        return False
    norm = path.replace("\\", "/")
    if any(pattern in norm for pattern in cfg["exclude_patterns"]):
        return False
    return any(
        norm == d or norm.startswith(d.rstrip("/") + "/")
        for d in cfg["api_include_dirs"]
    )


def to_file_changes(changes, cfg):
    """把变更字典转成 FileChange, 只保留新增/修改的对外头文件."""
    result = OrderedDict()
    for path, change in changes.items():
        if is_api_header(cfg, path) and change["status"] != "D":
            result[path] = FileChange(path, change["status"], change["added"])
    return result


def _headers_in_dir(dirpath, names, repo_root, cfg):
    for name in names:
        rel = os.path.relpath(os.path.join(dirpath, name), repo_root).replace(
            os.sep, "/"
        )
        if is_api_header(cfg, rel):
            yield rel


def iter_api_headers(repo_root, cfg):
    for root_dir in cfg["api_include_dirs"]:
        base = os.path.join(repo_root, root_dir)
        if not os.path.isdir(base):
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = [d for d in dirnames if d != ".git"]
            yield from _headers_in_dir(dirpath, filenames, repo_root, cfg)


def scan_all_headers(repo_root, cfg):
    result = OrderedDict()
    for rel in iter_api_headers(repo_root, cfg):
        result[rel] = FileChange(rel, "A", set())
    return result


ScanState = namedtuple("ScanState", "stack depth last_delim line_no")


class SourceView(object):
    def __init__(self, text):
        self.raw = text
        self.lines = text.split("\n")
        self.stripped = strip_comments_and_strings(text)
        self.line_starts = [0] + [m.end() for m in re.finditer(r"\n", text)]
        self.extern_open = set(m.end() - 1 for m in EXTERN_C_RE.finditer(self.stripped))
        self.line_depth, self.line_in_body, self.line_in_class = (
            self._compute_line_info()
        )
        self.chunks = list(self._iter_chunks())

    def line_of(self, offset):
        return bisect.bisect_right(self.line_starts, offset)

    def raw_line(self, line_no):
        return self.lines[line_no - 1] if 0 < line_no <= len(self.lines) else ""

    def _compute_line_info(self):
        s = self.stripped
        n_lines = len(self.lines)
        depth, in_body, in_class = [0] * n_lines, [False] * n_lines, [False] * n_lines
        state = ScanState([], 0, -1, 1)
        for idx, ch in enumerate(s):
            if ch == "\n":
                state = ScanState(
                    state.stack, state.depth, state.last_delim, state.line_no + 1
                )
                depth[state.line_no - 1] = state.depth
                in_body[state.line_no - 1] = "body" in state.stack
                in_class[state.line_no - 1] = "class" in state.stack
            elif ch in "{};":
                state = self._handle_delim(idx, ch, state)
        return depth, in_body, in_class

    def _handle_delim(self, idx, ch, state):
        if ch == ";":
            return ScanState(state.stack, state.depth, idx, state.line_no)
        if ch == "}":
            kind = state.stack.pop() if state.stack else "other"
            new_depth = (
                state.depth - 1 if kind != "extern" and state.depth > 0 else state.depth
            )
            return ScanState(state.stack, new_depth, idx, state.line_no)
        start = state.last_delim + 1
        kind = self._brace_kind(self.stripped[start:idx], idx in self.extern_open)
        stack = state.stack + [kind]
        return ScanState(stack, state.depth + (kind != "extern"), idx, state.line_no)

    @staticmethod
    def _brace_kind(segment, is_extern):
        if is_extern:
            return "extern"
        if _is_body_opener(segment):
            return "body"
        if TYPE_KEYWORD_RE.match(segment):
            return "class"
        return "other"  # namespace / 初始化列表 / 控制流等

    def _iter_chunks(self):
        s = self.stripped
        start = 0
        for m in re.finditer(r"[;{}]", s):
            idx = m.start()
            text = s[start:idx]
            if text.strip():
                first = start + (len(text) - len(text.lstrip()))
                # start 保留块的原始起点(含行首空白), 正则偏移均相对 text 计算
                yield Chunk(
                    text, self.line_of(first), self.line_of(idx), m.group(), start, idx
                )
            start = idx + 1


TYPE_KEYWORD_RE = re.compile(
    r"^\s*(?:template\s*<[^{};]*>\s*)?(?:struct|class|enum|union)\b"
)
TRAILING_QUALIFIER_RE = re.compile(
    r"(?:\s*(?:const|noexcept|override|final|throw\s*\([^)]*\)))+\s*$"
)


NAMESPACE_HEAD_RE = re.compile(r"^\s*(?:inline\s+)?namespace\b")


def _last_code_line(text):
    """段的最后一个非空行(花括号所在行)."""
    lines = [line for line in text.split("\n") if line.strip()]
    return lines[-1] if lines else text


def _has_initializer(text):
    """参数表之外出现 = (初始化 / lambda 赋值) 的段不是函数定义头."""
    head = re.sub(r"^\s*template\s*<[^{};]*>", "", text, count=1)
    depth = 0
    for idx, ch in enumerate(head):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == "=" and depth == 0:
            prev = head[idx - 1] if idx else ""
            nxt = head[idx + 1] if idx + 1 < len(head) else ""
            if prev not in ("=", "!", "<", ">") and nxt != "=":
                return True
    return False


def _is_body_opener(segment):
    text = segment.strip()
    if not text or "(" not in text or ")" not in text:
        return False
    if _has_initializer(text):
        return False
    head = _last_code_line(
        text
    ).strip()  # 花括号所在行的内容(段首可能带有 do{}while 宏尾等无关文本)
    head = TRAILING_QUALIFIER_RE.sub("", head)
    if head.endswith(")"):
        return True  # 以参数表结尾的是函数定义头(含 template <class T> / 返回 struct 的写法)
    return not (TYPE_KEYWORD_RE.match(head) or NAMESPACE_HEAD_RE.match(head))


def _block_comment_end(text, i, n):
    """块注释结束位置; 未闭合时取文件尾(与 C 语言未闭合注释吞掉后续内容的语义一致)."""
    close = text.find("*/", i + 2)
    return n if close == -1 else close + 2


def _blank_range(out, text, begin, end, n):
    """把 [begin, end) 范围的内容抹成空格(保留换行), 返回新的下标."""
    end = n if end < 0 or end > n or end < begin else end
    for k in range(begin, end):
        if text[k] != "\n":
            out[k] = " "
    return max(end, begin)


def _blank_raw_string(out, text, i, raw_re):
    m = raw_re.match(text, i)
    if not m:
        return i + 1
    end_marker = ")" + m.group(1) + '"'
    j = text.find(end_marker, m.end())
    j = len(text) if j == -1 else j
    for k in range(m.end(), j):
        if text[k] != "\n":
            out[k] = " "
    return min(j + len(end_marker), len(text))


def _blank_quoted(out, text, i, quote):
    j = i + 1
    n = len(text)
    while j < n and text[j] != quote and text[j] != "\n":
        j += 2 if text[j] == "\\" else 1
    for k in range(i + 1, min(j, n)):
        out[k] = " "
    return min(j + 1, n)


def strip_comments_and_strings(text):
    """把注释与字符串/字符字面量内容替换为空格(保留换行与引号), 使位置与原文一一对应."""
    out = list(text)
    n = len(text)
    i = 0
    raw_re = re.compile(r'R"([^()\\ \t\n]*)\(')
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            i = _blank_range(out, text, i, text.find("\n", i), n)
        elif ch == "/" and nxt == "*":
            i = _blank_range(out, text, i, _block_comment_end(text, i, n), n)
        elif (
            ch == "R"
            and nxt == '"'
            and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_"))
        ):
            i = _blank_raw_string(out, text, i, raw_re)
        elif ch in ('"', "'"):
            i = _blank_quoted(out, text, i, ch)
        else:
            i += 1
    return "".join(out)


def is_suppressed(sv, line_no, rule_id):
    for ln in range(max(1, line_no - 1), min(len(sv.lines), line_no + 1) + 1):
        m = SUPPRESS_RE.search(sv.raw_line(ln))
        if m and (not m.group(1) or rule_id.split("-")[0] in m.group(1).split()):
            return True
    return False


def doc_comment_above(sv, line_no):
    """收集声明上方紧邻的注释文本(允许中间夹可见性宏/属性/template 行)."""
    collected = []
    ln = line_no - 1
    while ln >= 1:
        raw = sv.raw_line(ln)
        if not raw.strip():
            break
        if not (COMMENT_LINE_RE.match(raw) or MACRO_LINE_RE.match(raw)):
            break
        collected.append(raw)
        ln -= 1
    return "\n".join(reversed(collected))


class FuncDecl(object):
    __slots__ = (
        "name",
        "line",
        "chunk",
        "returns_error",
        "is_const",
        "return_text",
        "ptr",
        "ref",
    )

    def __init__(self, name, line, chunk):
        self.name = name
        self.line = line
        self.chunk = chunk
        self.returns_error = False
        self.is_const = False
        self.return_text = ""
        self.ptr = False
        self.ref = False


def build_decl_regexes(error_types):
    ret_alt = "|".join(re.escape(t) for t in error_types)
    func_re = re.compile(
        r"(?<![\w:])(?P<ret>(?:[A-Za-z_]\w*::)*(?:" + ret_alt + r"))(?![\w])"
        r"\s*(?:(?:const|volatile)\s+)?(?P<ptr>[&*]\s*)?"
        r"(?P<name>"
        + OPERATOR_NAME
        + r"|(?:[A-Za-z_]\w*::)*[A-Za-z_~]\w*)\s*(?:<[^<>{};()]*>)?\s*\("
    )
    trailing_re = re.compile(r"->\s*(?P<ret>(?:[A-Za-z_]\w*::)*(?:" + ret_alt + r"))\b")
    # pre 只允许说明符/属性/template 片段; 备选项之间不能有重叠(如同时含 "::" 与 ":"), 否则长块上会指数回溯
    any_ptr_ret_re = re.compile(
        r"^(?P<pre>(?:\s|\w|<|>|,|\[|\]|\(|\)|\*|&|:|\"|=)*?)"
        r"(?P<ret>(?:[A-Za-z_]\w*::)*[A-Za-z_]\w*(?:<[^<>{};()]*>)?(?:\s+const)?)\s*(?P<ptr>[&*])\s*"
        r"(?:const\s+|volatile\s+)?(?P<name>(?:[A-Za-z_]\w*::)*[A-Za-z_~]\w*)\s*(?:<[^<>{};()]*>)?\s*\("
    )
    generic_re = re.compile(
        r"^\s*(?:(?:static|inline|virtual|explicit|constexpr|consteval|constinit|friend|extern|typename)\s+"
        r"|[A-Z_][A-Z0-9_]*\s+|template\s*<[^{};()]*>\s*)*"
        r"(?P<ret>(?:const\s+)?(?:[A-Za-z_]\w*::)*[A-Za-z_]\w*(?:<[^<>{};()]*>)?)\s*(?P<ptr>[&*]\s*)?"
        r"(?P<name>(?:[A-Za-z_]\w*::)*[A-Za-z_]\w*)\s*(?:<[^<>{};()]*>)?\((?P<params>[^()]*)\)\s*"
        r"(?:(?:const|noexcept|override|final)\s*)*(?:=\s*(?:0|default|delete)\s*)?$"
    )
    return func_re, trailing_re, any_ptr_ret_re, generic_re


NON_FUNC_HEAD_RE = re.compile(
    r"^\s*(?:using|typedef|friend\s+class|friend\s+struct|static_assert|return|throw)\b"
)
NON_FUNC_RET = {
    "return",
    "throw",
    "delete",
    "sizeof",
    "alignof",
    "decltype",
    "typeid",
    "noexcept",
    "new",
    "co_await",
    "co_return",
    "if",
    "for",
    "while",
    "switch",
    "assert",
    "defined",
    "__attribute__",
    "operator",
}
BUILTIN_TYPE_RE = re.compile(
    r"^(?:unsigned|signed|long|short|int|char|bool|float|double|void|auto|size_t|\w+_t|[A-Z]\w*)$"
)
LITERAL_RE = re.compile(r"^(?:\d[\w.]*|true|false|nullptr|\"[^\"]*\"|'[^']*')$")


def _looks_like_params(params):
    """参数表启发式: 排除 Foo bar(x); 这类变量初始化(单个普通标识符/字面量), 其余按函数参数处理."""
    text = params.strip()
    if not text or text == "...":
        return True
    if "," in text or "=" in text or "*" in text or "&" in text or "<" in text:
        return True
    if LITERAL_RE.match(text):
        return False
    return (
        BUILTIN_TYPE_RE.match(text) is not None
        or text != text.lower()
        or len(text) > 1
        and "_" in text
    )


def _finish_decl(decl, text):
    tail_start = text.rfind(")") + 1
    tail = text[tail_start:] if tail_start > 0 else ""
    decl.is_const = re.search(r"\bconst\b", tail) is not None


def _blank_match(match):
    """把匹配到的文本替换为等长空格, 保持后续偏移与原文一致."""
    return " " * len(match.group(0))


def blank_preprocessor_lines(text):
    """把以 # 开头的预处理行(含反斜杠续行)抹成等长空格, 保持偏移与行数不变."""
    lines = text.split("\n")
    continuation = False
    for idx, line in enumerate(lines):
        is_directive = continuation or line.lstrip().startswith("#")
        if is_directive:
            lines[idx] = " " * len(line)
        continuation = is_directive and line.rstrip().endswith("\\")
    return "\n".join(lines)


def strip_access_labels(text):
    """把块首的 public:/private:/protected: 访问标签抹成等长空格(不改变长度, 行号偏移保持一致)."""
    return ACCESS_LABEL_RE.sub(_blank_match, text, count=1)


def decl_start_line(sv, chunk):
    """声明块真正开始的行: 跳过行首空白与 public:/private: 访问标签(注释已被抹成空白)."""
    text = strip_access_labels(chunk.text)
    return sv.line_of(chunk.start + (len(text) - len(text.lstrip())))


def class_body_text(sv, chunk):
    """返回 class/struct 定义体(花括号内)的去注释文本, 用于判断是否含成员函数."""
    s = sv.stripped
    depth = 0
    body_start = chunk.end + 1
    for idx in range(chunk.end, len(s)):
        ch = s[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return s[body_start:idx]
    return s[body_start:]


def chunk_touched(chunk, added_lines):
    return any(ln in added_lines for ln in range(chunk.start_line, chunk.end_line + 1))


def _error_return_decl(sv, chunk, text, regexes):
    m = regexes[0].search(text)
    if not m:
        return None
    decl = FuncDecl(
        m.group("name").strip(), sv.line_of(chunk.start + m.start("name")), chunk
    )
    decl.returns_error = True
    decl.ptr = bool(m.group("ptr")) and "*" in m.group("ptr")
    decl.ref = bool(m.group("ptr")) and "&" in m.group("ptr")
    decl.return_text = m.group("ret")
    _finish_decl(decl, text)
    return decl


def _trailing_return_decl(sv, chunk, text, regexes):
    t = regexes[1].search(text)
    if not t or "(" not in text or ")" not in text:
        return None
    name_re = (
        r"(?P<name>"
        + OPERATOR_NAME
        + r"|(?:[A-Za-z_]\w*::)*[A-Za-z_~]\w*)\s*(?:<[^<>{};()]*>)?\s*\("
    )
    name_m = re.search(name_re, text[: t.start()])
    offset = chunk.start + (name_m.start("name") if name_m else t.start("ret"))
    decl = FuncDecl(
        name_m.group("name").strip() if name_m else "<anonymous>",
        sv.line_of(offset),
        chunk,
    )
    decl.returns_error = True
    decl.return_text = t.group("ret")
    _finish_decl(decl, text)
    return decl


MAX_DECL_CHUNK_CHARS = (
    1200  # 函数声明头不可能很长; 超长的块(如初始化列表)不做裸指针返回值识别
)


def _pointer_return_decl(sv, chunk, text, regexes):
    if "(" not in text or ")" not in text or len(text.strip()) > MAX_DECL_CHUNK_CHARS:
        return None
    if re.search(
        r"\b(?:using|typedef|static_assert|friend\s+class|friend\s+struct)\b", text
    ):
        return None
    p = regexes[2].match(text)
    if not p or re.match(r"^\s*(?:return|if|for|while|switch|case)\b", text):
        return None
    decl = FuncDecl(p.group("name"), sv.line_of(chunk.start + p.start("name")), chunk)
    decl.ptr = "*" in p.group("ptr")
    decl.ref = "&" in p.group("ptr")
    decl.return_text = p.group("ret") + p.group("ptr")
    _finish_decl(decl, text)
    return decl


def _decl_in_chunk(sv, chunk, regexes):
    if sv.line_in_body[chunk.start_line - 1]:
        return None
    text = blank_preprocessor_lines(strip_access_labels(chunk.text))
    if not text.strip():
        return None
    decl = _error_return_decl(sv, chunk, text, regexes)
    if decl is None:
        decl = _trailing_return_decl(sv, chunk, text, regexes)
    if decl is None:
        decl = _pointer_return_decl(sv, chunk, text, regexes)
    if decl is None:
        decl = _generic_decl(sv, chunk, text, regexes)
    return decl


def _generic_decl(sv, chunk, text, regexes):
    """普通返回类型的函数声明(用于 2.2 线程安全说明), 用参数表启发式排除变量初始化."""
    if NON_FUNC_HEAD_RE.match(text):
        return None
    m = regexes[3].match(text)
    if (
        not m
        or m.group("ret").split("::")[-1] in NON_FUNC_RET
        or m.group("name").split("::")[-1] in NON_FUNC_RET
    ):
        return None
    if not _looks_like_params(m.group("params")):
        return None
    decl = FuncDecl(m.group("name"), sv.line_of(chunk.start + m.start("name")), chunk)
    ptr = m.group("ptr") or ""
    decl.ptr = "*" in ptr
    decl.ref = "&" in ptr
    decl.return_text = m.group("ret")
    _finish_decl(decl, text)
    return decl


def find_func_decls(sv, regexes):
    """在源码视图中找出函数声明/定义(不含函数体内部、预处理行), 返回 FuncDecl 列表."""
    decls = (_decl_in_chunk(sv, chunk, regexes) for chunk in sv.chunks)
    return [decl for decl in decls if decl is not None]


def _legacy_names_in_file(repo_root, rel, change):
    if change is not None and change.status == "A":
        return set()
    sv = SourceView(read_text(os.path.join(repo_root, rel)))
    legacy = set()
    for ln, line in enumerate(sv.stripped.split("\n"), start=1):
        m = NAMESPACE_RE.match(line)
        if (
            m
            and sv.line_depth[ln - 1] == 0
            and not (change is not None and ln in change.added)
        ):
            legacy.add(m.group(1))
    return legacy


def compute_legacy_namespaces(repo_root, cfg, api_changes):
    """扫描全部对外头文件(排除本次 PR 新增的行/文件), 得到存量顶层命名空间集合."""
    legacy = set()
    for rel in iter_api_headers(repo_root, cfg):
        try:
            legacy |= _legacy_names_in_file(repo_root, rel, api_changes.get(rel))
        except OSError:
            continue
    return legacy


def _namespace_hit(sv, line, ln):
    m = NAMESPACE_RE.match(line)
    if not m or NAMESPACE_ALIAS_RE.match(line) or sv.line_depth[ln - 1] != 0:
        return None
    return m.group(1)


def scan_lines(fc, total):
    """新增文件整文件扫描; 修改文件只扫新增行(与声明类规则的口径一致)."""
    if fc.status == "A":
        return range(1, total + 1)
    return sorted(fc.added)


def check_namespace_rule(ctx, sv, fc):
    if not ctx.enabled("1.2-namespace-new") and not ctx.enabled("1.2-namespace-legacy"):
        return
    lines = sv.stripped.split("\n")
    for ln in scan_lines(fc, len(lines)):
        if ln > len(lines):
            continue
        name = _namespace_hit(sv, lines[ln - 1], ln)
        if name is None or name in ctx.cfg["allowed_namespaces"]:
            continue
        rule_id = "1.2-namespace-legacy" if name in ctx.legacy else "1.2-namespace-new"
        message = NS_LEGACY_MESSAGE if name in ctx.legacy else NS_NEW_MESSAGE
        if ctx.enabled(rule_id) and not is_suppressed(sv, ln, rule_id):
            ctx.add(rule_id, (fc.path, ln), message % name, sv.raw_line(ln))


def _raw_hits(line):
    hits = []
    for rule_id, regex in RAW_RULES:
        for m in regex.finditer(line):
            if rule_id == "2.1-raw-new-delete" and line[: m.start()].rstrip().endswith(
                "operator"
            ):
                continue
            hits.append(
                (rule_id, "new" if m.group(0).startswith("new") else m.group(0).strip())
            )
    return hits


def check_raw_new_delete(ctx, sv, fc):
    if all(not ctx.enabled(rule_id) for rule_id, _ in RAW_RULES):
        return
    lines = sv.stripped.split("\n")
    for ln in scan_lines(fc, len(lines)):
        if ln > len(lines):
            continue
        for rule_id, hit in _raw_hits(lines[ln - 1]):
            if ctx.enabled(rule_id) and not is_suppressed(sv, ln, rule_id):
                ctx.add(rule_id, (fc.path, ln), RAW_MESSAGE % hit, sv.raw_line(ln))
                break


def _doc_line(sv, chunk):
    return doc_comment_above(sv, decl_start_line(sv, chunk))


def _last_doc_line(doc):
    return doc.split("\n")[-1] if doc else ""


def _check_nodiscard(ctx, sv, loc, decl):
    if not decl.returns_error or not ctx.enabled("1.4-nodiscard"):
        return
    if NODISCARD_RE.search(decl.chunk.text) or is_suppressed(
        sv, decl.line, "1.4-nodiscard"
    ):
        return
    ctx.add(
        "1.4-nodiscard",
        loc,
        NODISCARD_MESSAGE % (decl.name, decl.return_text),
        sv.raw_line(decl.line),
    )


def _check_thread_doc(ctx, sv, loc, decl):
    if (
        decl.is_const
        or not ctx.enabled("2.2-thread-doc")
        or is_suppressed(sv, decl.line, "2.2-thread-doc")
    ):
        return
    doc = _doc_line(sv, decl.chunk)
    if not THREAD_DOC_RE.search(doc):
        ctx.add("2.2-thread-doc", loc, THREAD_MESSAGE % decl.name, _last_doc_line(doc))


def _check_ownership_doc(ctx, sv, loc, decl):
    mode = ctx.cfg["ownership_doc"]
    if mode == "off" or not ctx.enabled("2.1-ownership-doc"):
        return
    if not (decl.ptr or (mode == "pointers_and_references" and decl.ref)):
        return
    if is_suppressed(sv, decl.line, "2.1-ownership-doc"):
        return
    doc = _doc_line(sv, decl.chunk)
    if not OWNERSHIP_DOC_RE.search(doc):
        kind = "裸指针" if decl.ptr else "引用"
        ctx.add(
            "2.1-ownership-doc",
            loc,
            OWNERSHIP_MESSAGE % (decl.name, kind),
            _last_doc_line(doc),
        )


def _check_one_decl(ctx, sv, path, decl):
    loc = (path, decl.line)
    _check_nodiscard(ctx, sv, loc, decl)
    _check_thread_doc(ctx, sv, loc, decl)
    _check_ownership_doc(ctx, sv, loc, decl)


def _check_visibility(ctx, sv, loc, chunk, cls):
    if not ctx.cfg["visibility_check"] or not ctx.enabled("6.2-visibility"):
        return
    if VISIBILITY_RE.search(chunk.text) or is_suppressed(sv, loc[1], "6.2-visibility"):
        return
    ctx.add("6.2-visibility", loc, VISIBILITY_MESSAGE % cls, sv.raw_line(loc[1]))


def _check_class_thread_doc(ctx, sv, loc, cls):
    if not ctx.cfg["thread_doc_classes"] or not ctx.enabled("2.2-thread-doc"):
        return
    doc = doc_comment_above(sv, loc[1])
    if not THREAD_DOC_RE.search(doc) and not is_suppressed(
        sv, loc[1], "2.2-thread-doc"
    ):
        ctx.add("2.2-thread-doc", loc, CLASS_THREAD_MESSAGE % cls, _last_doc_line(doc))


def _class_in_chunk(sv, chunk):
    """块若是一个顶层(非嵌套) class/struct 定义, 返回类名, 否则 None."""
    if (
        chunk.term != "{"
        or sv.line_in_body[chunk.start_line - 1]
        or sv.line_in_class[chunk.start_line - 1]
    ):
        return None
    text = blank_preprocessor_lines(strip_access_labels(chunk.text)).lstrip()
    m = CLASS_DEF_RE.match(text)
    return m.group(1) if m else None


def _check_class_rules(ctx, sv, fc):
    full = fc.status == "A"
    for chunk in sv.chunks:
        if not full and not chunk_touched(chunk, fc.added):
            continue
        cls = _class_in_chunk(sv, chunk)
        if cls is None or not MEMBER_FUNC_RE.search(class_body_text(sv, chunk)):
            continue
        loc = (fc.path, chunk.start_line)
        _check_visibility(ctx, sv, loc, chunk, cls)
        _check_class_thread_doc(ctx, sv, loc, cls)


def check_decl_rules(ctx, sv, fc):
    full = fc.status == "A"
    seen = set()
    for decl in find_func_decls(sv, ctx.regexes):
        key = (decl.name, decl.chunk.start_line)
        if (full or chunk_touched(decl.chunk, fc.added)) and key not in seen:
            seen.add(key)
            _check_one_decl(ctx, sv, fc.path, decl)
    _check_class_rules(ctx, sv, fc)


def check_file(ctx, fc, repo_root):
    full_path = os.path.join(repo_root, fc.path)
    if not os.path.isfile(full_path):
        logger.warning("文件不存在(可能已删除): %s", fc.path)
        return
    sv = SourceView(read_text(full_path))
    check_namespace_rule(ctx, sv, fc)
    check_raw_new_delete(ctx, sv, fc)
    check_decl_rules(ctx, sv, fc)


def run_text_rules(repo_root, cfg, api_changes):
    ctx = Context(cfg, set())
    if ctx.enabled("1.2-namespace-new") or ctx.enabled("1.2-namespace-legacy"):
        ctx.legacy = compute_legacy_namespaces(repo_root, cfg, api_changes)
        logger.info("存量顶层命名空间: %s", ", ".join(sorted(ctx.legacy)) or "(无)")
    for fc in api_changes.values():
        check_file(ctx, fc, repo_root)
    return ctx.findings


def detect_compiler(cxx):
    if cxx:
        return cxx if shutil.which(cxx) else None
    for cand in ("clang++", "g++"):
        if shutil.which(cand):
            return cand
    return None


def compile_header(cxx, sc_cfg, repo_root, path):
    cmd = [cxx, sc_cfg["std"], "-fsyntax-only", "-x", "c++"] + list(
        sc_cfg["extra_flags"]
    )
    cmd += ["-I" + d for d in sc_cfg["include_dirs"]]
    cmd.append(path)
    try:
        proc = subprocess.run(
            cmd,
            cwd=repo_root,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=sc_cfg["timeout"],
            check=False,
        )
    except subprocess.TimeoutExpired:
        return "timeout", ""
    except OSError as exc:
        return "error", str(exc)
    if proc.returncode == 0:
        return "ok", ""
    return "fail", proc.stderr.decode("utf-8", "replace")


def first_error_line(err):
    return next(
        (ln.strip() for ln in err.split("\n") if "error:" in ln),
        err.strip().split("\n")[0],
    )


def _missing_name(message):
    """从 fatal error 行中取出缺失的头文件名(兼容 gcc 与 clang 两种格式)."""
    text = message.split("fatal error:", 1)[-1].strip()
    text = re.sub(r"^\S+:\d+:\d+:\s*", "", text)  # 去掉 "文件:行:列:" 位置前缀
    text = re.split(
        r":\s*(?:No such file|file not found)|\s+file not found", text, maxsplit=1
    )[0]
    return text.strip().strip("'\"")


def _classify_missing(message, external_prefixes):
    """缺失的三方/生成头文件无法验证 → 跳过; 其余缺失路径视为仓库内引用了不存在的文件."""
    missing = _missing_name(message)
    is_external = missing.endswith(".pb.h") or any(
        missing.startswith(p) for p in external_prefixes
    )
    if is_external:
        return "unverifiable", "缺少三方/生成头文件(无法验证): %s" % missing
    return "lookup", "引用了不存在的头文件(非三方依赖): %s" % missing


def classify_compile_result(status, err, external_prefixes=()):
    """返回 (分类, 摘要): ok / unverifiable(缺依赖或工具异常, 跳过) / lookup(名称查找类/引用错误) / other(其他编译错误)."""
    if status == "ok":
        return "ok", ""
    if status == "timeout":
        return "unverifiable", "编译超时"
    if status == "error":
        return "unverifiable", err
    missing = MISSING_FILE_RE.search(err)
    if missing:
        return _classify_missing(missing.group(0), external_prefixes)
    if NAME_LOOKUP_RE.search(err):
        return "lookup", first_error_line(err)
    return "other", first_error_line(err)


def _compile_base(cxx, sc_cfg, repo_root, base_ref, path):
    """编译基线版本(写到同目录的临时文件, 保证相对 include 一致), 返回分类结果."""
    content = read_base_content(repo_root, base_ref, path, sc_cfg.get("base_dir"))
    if content is None:
        return "unknown"
    target = os.path.join(repo_root, path)
    tmp = os.path.join(
        os.path.dirname(target), ".__api_spec_base__" + os.path.basename(path)
    )
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(content)
        result = compile_header(cxx, sc_cfg, repo_root, tmp)
        return classify_compile_result(*result, sc_cfg.get("external_prefixes", ()))[0]
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _sc_work(job, env):
    """线程池工作函数: 编译新版本; 修改的文件再编译基线版本以区分回归与存量问题."""
    path, status = job
    cxx, sc_cfg, repo_root, base_ref = env
    status_new, err = compile_header(
        cxx, sc_cfg, repo_root, os.path.join(repo_root, path)
    )
    new_kind, new_msg = classify_compile_result(
        status_new, err, sc_cfg.get("external_prefixes", ())
    )
    base_kind = "unknown"
    if status == "M" and new_kind != "ok":
        base_kind = _compile_base(cxx, sc_cfg, repo_root, base_ref, path)
    return path, status, new_kind, new_msg, base_kind


def _report_sc_result(cfg, findings, result):
    path, status, new_kind, new_msg, base_kind = result
    if new_kind == "ok":
        logger.info("4.1 自包含通过: %s", path)
        return
    if new_kind == "unverifiable":
        logger.info("4.1 无法验证(跳过): %s  %s", path, new_msg)
        return
    rule_id, forced_level, message = _sc_verdict(status, new_kind, base_kind)
    level = forced_level or severity_of(cfg, rule_id)
    if level != "off":
        findings.append(finding(rule_id, level, (path, 1), message % new_msg))


def _sc_verdict(status, new_kind, base_kind):
    """返回 (规则ID, 强制级别或 None, 消息模板): 基线通过而修改后失败即为回归, 不区分错误类别."""
    if status == "A":
        message = SC_OTHER_MESSAGE if new_kind == "other" else SC_NEW_MESSAGE
        return (
            "4.1-self-contained",
            None,
            message,
        )  # 新增头文件任何可验证的编译失败均阻断(缺依赖已在上游跳过)
    if base_kind == "ok":
        return "4.1-self-contained", None, SC_NEW_MESSAGE
    if base_kind == "unknown":
        return "4.1-self-contained", None, SC_BASE_UNKNOWN_MESSAGE
    return "4.1-self-contained-legacy", None, SC_LEGACY_MESSAGE


def _sc_jobs(repo_root, api_changes):
    for path, change in api_changes.items():
        if change.status != "D" and os.path.isfile(os.path.join(repo_root, path)):
            yield (path, change.status)


def check_self_contained(repo_root, cfg, api_changes, base_ref, findings):
    sc_cfg = cfg["self_contained"]
    if not sc_cfg.get("enabled"):
        return
    cxx = detect_compiler(sc_cfg.get("cxx"))
    if not cxx:
        logger.warning(
            "未找到 clang++/g++, 4.1 头文件自包含检查跳过(可在含编译器的镜像中启用)"
        )
        return
    sc_cfg["include_dirs"] = sc_cfg.get("include_dirs") or cfg["api_include_dirs"]
    sc_cfg["external_prefixes"] = cfg.get("external_missing_prefixes", [])
    sc_cfg["base_dir"] = cfg.get("base_dir")
    jobs = [jc for jc in _sc_jobs(repo_root, api_changes)]
    if not jobs:
        return
    env = (cxx, sc_cfg, repo_root, base_ref)
    workers = max(1, int(sc_cfg.get("max_workers", 8)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda job: _sc_work(job, env), jobs))
    for result in results:
        _report_sc_result(cfg, findings, result)


def _print_finding(f):
    log = logger.error if f.level == "block" else logger.warning
    log(
        "[%s] %s  %s:%d  %s",
        f.level.upper(),
        RULE_TITLES.get(f.rule, f.rule),
        f.path,
        f.line,
        f.message,
    )
    if f.evidence:
        log("        >> %s", f.evidence)
    if f.level == "warn":
        log("        " + WARN_HINT, f.rule.split("-")[0])


def _log_change_summary(info, cfg):
    api = list(info.api_changes.values())
    added = sum(1 for c in api if c.status == "A")
    modified = sum(1 for c in api if c.status == "M")
    logger.info(
        "仓库=%s  对外API头文件根目录=%s",
        cfg["repo_name"],
        ",".join(cfg["api_include_dirs"]),
    )
    logger.info("变更来源=%s", info.src)
    logger.info(
        "PR 改动文件 %d 个, 其中对外 API 头文件 %d 个(新增 %d, 修改 %d, 删除 %d)",
        info.total_changes,
        len(api),
        added,
        modified,
        len(api) - added - modified,
    )


def print_summary(info, cfg):
    blocks = sum(1 for f in info.findings if f.level == "block")
    warns = sum(1 for f in info.findings if f.level == "warn")
    _log_change_summary(info, cfg)
    for f in sorted(info.findings, key=lambda x: (x.path, x.line, x.rule)):
        _print_finding(f)
    logger.info("汇总: 阻断 %d 项, 告警 %d 项", blocks, warns)
    if info.api_changes:
        logger.info("%s", MANUAL_REVIEW_ITEMS)
    if blocks:
        logger.info("结果: FAILED(存在阻断项, 见上方 [BLOCK] 条目)")
    else:
        logger.info("结果: PASSED")


def write_json(info, cfg):
    if not info.json_path:
        return
    blocks = sum(1 for f in info.findings if f.level == "block")
    data = {
        "repo": cfg["repo_name"],
        "result": "FAILED" if blocks else "PASSED",
        "block_count": blocks,
        "warn_count": sum(1 for f in info.findings if f.level == "warn"),
        "api_files": sorted(info.api_changes.keys()),
        "findings": [f._asdict() for f in info.findings],
        "severity": cfg["severity"],
    }
    try:
        with open(info.json_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        logger.info("已输出 JSON 报告: %s", info.json_path)
    except OSError as exc:
        logger.warning("JSON 报告写入失败: %r", exc)


def report(info, cfg):
    print_summary(info, cfg)
    write_json(info, cfg)


def parse_args():
    parser = argparse.ArgumentParser(description="图&框架领域 API 补充规范 机检")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument(
        "--repo-name",
        default=None,
        help="ge / metadef / graph-autofusion, 默认取环境变量 repo_name",
    )
    parser.add_argument("--diff-file", default="update_file_detail.txt")
    parser.add_argument("--mod-file", default="pr_filelist_mod.txt")
    parser.add_argument(
        "--target-branch", default=None, help="默认取环境变量 TARGET_BRANCH"
    )
    parser.add_argument(
        "--base-ref",
        default=None,
        help="4.1 对比基线的 git 引用, 默认 origin/<目标分支>",
    )
    parser.add_argument(
        "--base-dir",
        default=None,
        help="4.1 对比基线目录(单独检出的目标分支), 优先于 --base-ref",
    )
    parser.add_argument(
        "--all", action="store_true", help="全量扫描对外头文件(基线报告), 忽略 diff"
    )
    parser.add_argument(
        "--config",
        default=None,
        help="JSON 配置, 默认 .gitcode/api_spec_check.json(存在才加载)",
    )
    parser.add_argument(
        "--severity", action="append", help="覆盖规则级别, 如 2.2-thread-doc=block"
    )
    parser.add_argument("--json", default=None, help="JSON 报告输出路径")
    parser.add_argument(
        "--skip-self-contained", action="store_true", help="跳过 4.1 编译检查"
    )
    return parser.parse_args()


def resolve_base_ref(args):
    target = args.target_branch or os.environ.get("TARGET_BRANCH") or "master"
    return args.base_ref or "origin/" + target


def read_base_content(repo_root, base_ref, path, base_dir=None):
    """读取基线版本文件: 优先从单独检出的目标分支目录读取, 否则用 git show."""
    if base_dir:
        base_path = os.path.join(base_dir, path)
        return read_text(base_path) if os.path.isfile(base_path) else None
    return run_git(repo_root, ["show", "%s:%s" % (base_ref, path)])


def run_self_contained(args, cfg, api_changes, findings):
    if args.skip_self_contained or args.all:
        reason = "--all 全量模式" if args.all else "--skip-self-contained"
        logger.info("4.1 头文件自包含编译检查未执行(%s)", reason)
        return
    check_self_contained(
        args.repo_root, cfg, api_changes, resolve_base_ref(args), findings
    )


def run(args):
    cfg = load_config(args)
    changes, src = collect_changes(args)
    api_changes = to_file_changes(changes, cfg)
    if args.all:
        api_changes, src = scan_all_headers(args.repo_root, cfg), "--all 全量扫描"
    logger.info("变更来源: %s", src)
    if not api_changes:
        logger.info(
            "本次变更未涉及对外 API 头文件(%s), 无需检查. %s",
            ",".join(cfg["api_include_dirs"]),
            MANUAL_REVIEW_ITEMS,
        )
        return EXIT_PASS
    findings = run_text_rules(args.repo_root, cfg, api_changes)
    run_self_contained(args, cfg, api_changes, findings)
    report(RunInfo(findings, api_changes, src, args.json, len(changes)), cfg)
    return EXIT_BLOCK if any(f.level == "block" for f in findings) else EXIT_PASS


def main():
    args = parse_args()
    try:
        return run(args)
    except RuntimeError as exc:
        logger.error("%s", exc)
        return EXIT_ERROR
    except Exception as exc:  # noqa: BLE001 fail-close 兜底
        logger.error("检查过程异常: %r", exc, exc_info=True)
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
