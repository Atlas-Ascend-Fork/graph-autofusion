# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Fit the multi-axis and DataCopy terms on the axes and segments experiments."""

from collections import defaultdict
import numpy as np

from fit_curve import fit
from case_io import batch_rows
from width_report import SELECTED, unaligned_segments


def measure(row, formulas):
    width = int(row["dtype"][-2:])
    n = int(row["n"])
    branch = row["actual_branch"]
    family = {
        "vreg": "vreg",
        "short_full": "short",
        "short_gm": "short",
        "copy_single": "copy",
        "copy_multi": "copy",
        "default": "simt",
        "copy_fallback": "simt",
    }[branch]
    row.update(
        width=width,
        family=family,
        packed=n * width // 64,
        byte_count=n * width // 8,
        full=int(branch == "short_full"),
        preload=int(row["param_bytes"]) if branch == "short_full" else 0,
        unaligned=unaligned_segments(
            int(row["stride"]), int(row["offset"]), int(row["copy_count"]), width
        ),
    )
    keys = {
        "short": ["width", "case_number"],
        "copy": ["width"],
        "vreg": ["width", "index_bits"],
        "simt": ["width", "index_bits", "case_number"],
    }[family]
    group = " ".join(str(row[k]) for k in keys)
    intercept, *terms = formulas[family, group].split()
    base = float(intercept)
    for term in terms:
        weight, field = term.split("*")
        base += float(weight) * float(row[field])
    y = float(row["measured_cycles"])
    if not np.isfinite(y) or y <= 0:
        raise ValueError(row["case_id"])
    row.update(group=group, baseline=base)


def analyze(names, formulas):
    formulas = {
        (r["family"], r["group"]): r["formula"]
        for r in formulas
        if r["keys"] == SELECTED[r["family"]]
    }
    copies = defaultdict(list)
    shorts = defaultdict(list)
    templates = defaultdict(list)
    for name in names:
        for r in batch_rows([name]):
            measure(r, formulas)
            if r["family"] == "copy":
                copies[r["width"]].append(r)
            elif r["experiment"] == "axes":
                if r["family"] == "short":
                    cols = ("group", "axes", "index_bits", "full")
                    key = " ".join(str(r[k]) for k in cols)
                    shorts[key].append(r)
                else:
                    templates[r["family"], r["group"], r["axes"]].append(r)
    coeff = []
    for width, items in sorted(copies.items()):
        x = np.array([[1.0, r["byte_count"], r["unaligned"]] for r in items])
        y = np.array([float(r["measured_cycles"]) for r in items])
        w, r2 = fit(x, y)
        coeff.append(
            dict(
                family="copy_adjusted",
                group=width,
                weights=" ".join(map(str, w)),
                target_r2=r2,
            )
        )
    # ShortVector lines differ by index width and by full preload, so each pair gets its own correction.
    for group, items in sorted(shorts.items()):
        x = np.array([[1.0, r["packed"]] for r in items])
        y = np.array([float(r["measured_cycles"]) for r in items])
        w, r2 = fit(x, y - np.array([r["baseline"] for r in items]))
        coeff.append(
            dict(
                family="short_both",
                group=group,
                weights=" ".join(map(str, w)),
                target_r2=r2,
            )
        )
    for (family, group, axes), items in sorted(templates.items()):
        work = np.array(
            [r["packed"] if family == "short" else int(r["n"]) for r in items]
        )
        x = np.array([[1.0, v] for v in work])
        y = np.array([float(r["measured_cycles"]) for r in items])
        w, r2 = fit(x, y - np.array([r["baseline"] for r in items]))
        coeff.append(
            dict(
                family=family + "_template",
                group=group + " " + axes,
                weights=" ".join(map(str, w)),
                target_r2=r2,
            )
        )
    return coeff
