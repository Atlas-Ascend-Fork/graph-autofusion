# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Share one line between templates whose predictions stay within 5% of each other."""

import numpy as np

from width_report import SELECTED


def compress(table):
    # Compare the final lines in units of N, excluding the common full-load byte term.
    centers = []
    mapping = {}
    for key, line in sorted(table.items()):
        endpoints = np.polyval(line[::-1], [512, 16384])
        if min(endpoints) <= 0:
            raise ValueError(key)
        for i, (family, center) in enumerate(centers):
            if (
                family == key[0]
                and np.max(
                    np.abs(np.polyval(center[::-1], [512, 16384]) / endpoints - 1)
                )
                <= 0.05
            ):
                break
        else:
            i = len(centers)
            centers.append((key[0], line))
        mapping[key] = i
    return centers, mapping


def shared_lines(formulas, delta):
    formulas = {
        (r["family"], r["group"]): r["formula"]
        for r in formulas
        if r["keys"] == SELECTED[r["family"]]
    }
    table = {}
    for d in delta:
        if d["family"] not in ("short_both", "simt_template"):
            continue
        short = d["family"] == "short_both"
        dims = list(map(int, d["group"].split()))
        if short:
            width, case, _, _, full = dims
            intercept, *rest = formulas["short", f"{width} {case}"].split()
        else:
            width, bits, case, _ = dims
            intercept, *rest = formulas["simt", f"{width} {bits} {case}"].split()
        factors = {item.split("*")[1]: float(item.split("*")[0]) for item in rest}
        a, b = np.fromstring(d["weights"], sep=" ")
        line = float(intercept) + a + (full * factors.get("full", 0) if short else 0)
        slope = width / 64 * (b + factors["packed"]) if short else b + factors["n"]
        table[d["family"], d["group"]] = (line, slope)
    centers, mapping = compress(table)
    return [
        dict(
            family=family,
            selector=group,
            center=mapping[family, group],
            intercept=centers[mapping[family, group]][1][0],
            slope=centers[mapping[family, group]][1][1],
        )
        for family, group in sorted(table)
    ]
