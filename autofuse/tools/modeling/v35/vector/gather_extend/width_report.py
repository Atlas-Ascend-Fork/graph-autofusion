# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Fit the base formula of each path on the width experiment."""

from collections import defaultdict
import numpy as np

from fit_curve import fit
from case_io import ARGS, TYPES, batch_rows

SELECTED = {
    "vreg": "width index_bits",
    "copy": "width",
    "short": "width case_number",
    "simt": "width index_bits case_number",
}
TERMS = {
    "vreg": "param_bytes vf_repeat chunk_count",
    "copy": "byte_count copy_count unaligned",
    "short": "packed full preload",
    "simt": "n",
}


def unaligned_segments(stride, offset, segments, width):
    # DataCopySimdSimt tests the destination UB address at each segment start.
    total = 0
    for i in range(1, segments):
        total += ((i * stride - offset % stride) * width) % 256 != 0
    return total


def analyze(run):
    pairs = defaultdict(dict)
    groups = defaultdict(list)
    for row in batch_rows([run]):
        b = row["expected_branch"]
        y = float(row["measured_cycles"])
        if (
            row["status"] != "PASS"
            or row["actual_branch"] != b
            or not np.isfinite(y)
            or y <= 0
        ):
            raise ValueError(row["case_id"])
        dtype = row["dtype"]
        bits = row["index_bits"]
        key = tuple(row[k] for k in ARGS if k != "index_bits")
        pairs[key][dtype, bits] = row
        family = {
            "copy_single": "copy",
            "copy_multi": "copy",
            "copy_fallback": "simt",
            "default": "simt",
            "short_full": "short",
            "short_gm": "short",
            "vreg": "vreg",
        }[b]
        width = int(dtype[-2:])
        n = int(row["n"])
        row.update(
            family=family,
            width=width,
            byte_count=n * width // 8,
            packed=n * width // 64,
            full=int(b == "short_full"),
            preload=int(row["param_bytes"]) if b == "short_full" else 0,
            unaligned=unaligned_segments(
                int(row["stride"]), int(row["offset"]), int(row["copy_count"]), width
            ),
        )
        groups[family].append(row)

    differences = defaultdict(list)
    for tile in pairs.values():
        if len(tile) != 2 * len(TYPES):
            raise ValueError("incomplete pair")
        for (dtype, bits), r in tile.items():
            base = {16: "fp16", 32: "fp32", 64: "int64"}[r["width"]]
            for kind, ref in [
                ("dtype", tile[base, bits]),
                ("index", tile[dtype, "32"]),
            ]:
                if r is ref:
                    continue
                if r["actual_branch"] != ref["actual_branch"]:
                    raise ValueError("path changed in pair")
                diff = 100 * (
                    float(r["measured_cycles"]) / float(ref["measured_cycles"]) - 1
                )
                for tag in ("all", r["family"], r["family"] + "/" + str(r["width"])):
                    differences[kind, tag].append(diff)

    count = sum(len(t) for t in pairs.values())
    lines = [
        "# GatherExtend width experiment",
        "",
        f"{len(pairs)} tiles, {count} samples. "
        "Sequential indices, single axis, median T1/T2/T4, incremental target (T4-T1)/3.",
        "",
        "Baseline: fp16 or fp32 for dtype, int32 for indices. Positive means slower.",
        "",
        "|Pair|Group|Pairs|Signed median %|Absolute median %|Absolute P95 %|",
        "|---|---|---|---|---|---|",
    ]
    for (kind, tag), values in sorted(differences.items()):
        absolute = np.abs(values)
        lines.append(
            f"|{kind}|{tag}|{len(values)}|{np.median(values):.2f}|{np.median(absolute):.2f}|"
            f"{np.percentile(absolute, 95):.2f}|"
        )
    lines.extend(
        [
            "",
            f"Formulas are fitted on the {run} experiment and include an intercept.",
            "",
            "|Family|Groups|Features|Samples|MAPE %|P95 %|Max %|",
            "|---|---|---|---|---|---|---|",
        ]
    )
    formulas = []
    for family, data in groups.items():
        keys, terms = SELECTED[family], TERMS[family]
        fits = defaultdict(list)
        for r in sorted(data, key=lambda r: r["case_id"]):
            fits[tuple(str(r[k]) for k in keys.split())].append(r)
        errors = []
        for group, items in sorted(fits.items()):
            y = np.array([float(r["measured_cycles"]) for r in items])
            # Single-segment groups have constant copy_count and alignment.
            cols = [k for k in terms.split() if len({r[k] for r in items}) > 1]
            x = np.array([[1.0] + [float(r[k]) for k in cols] for r in items])
            w, r2 = fit(x, y)
            err = 100 * abs(x @ w / y - 1)
            errors.extend(err)
            formulas.append(
                dict(
                    family=family,
                    keys=keys,
                    group=" ".join(group),
                    terms=terms,
                    formula=f"{w[0]:.9g}"
                    + "".join(f" {v:+.9g}*{k}" for k, v in zip(cols, w[1:])),
                    fit_r2=r2,
                )
            )
        lines.append(
            f"|{family}|{keys}|{terms}|{len(errors)}|{np.mean(errors):.2f}|"
            f"{np.percentile(errors, 95):.2f}|{max(errors):.2f}|"
        )
    return formulas, lines
