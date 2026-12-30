#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Calibrate the fixed-address GatherExtend model and replay archived increments."""

import argparse
from itertools import product
from collections import defaultdict

import numpy as np

from fit_curve import fit
from case_io import (
    AUTOFUSE,
    AXIS_BATCHES,
    RESULTS,
    ROOT,
    WIDTH_BATCHES,
    load_cases,
    write_csv,
)
from width_report import unaligned_segments, analyze as width_stage
from axis_report import analyze as axis_stage
from static_report import shared_lines as static_stage

HEADER = AUTOFUSE / "v35/att/api_perf_register/gather_coefficients.h"
LICENSE = [
    "/**",
    " * Copyright (c) 2026 Huawei Technologies Co., Ltd.",
    " * This program is free software, you can redistribute it and/or modify it under the terms and conditions of",
    ' * CANN Open Software License Agreement Version 2.0 (the "License").',
    " * Please refer to the License for details. You may not use this file except in compliance with the License.",
    ' * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,',
    " * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.",
    " * See LICENSE in the root of the software repository for the full text of the License.",
    " */",
]
PREDICTED = "family selector predicted_cycles abs_error_pct measured_route predicted_route att_vec att_mte2".split()


def records():
    for r in load_cases(RESULTS):
        # Skip rotating addresses and samples without a validated branch.
        if (
            r.get("mode") == "3"
            or r["status"] != "PASS"
            or r["expected_branch"] != r["actual_branch"]
            or not float(r["measured_cycles"]) > 0
        ):
            continue
        yield dict(r, new=r["batch"].startswith("fixed_"))


def selector(r):
    w = (16, 32, 64).index(int(r.get("dtype", "fp32")[-2:]))
    i = int(r["index_bits"] == "64")
    k = int(r["case_number"]) - 1
    neg = int(r.get("mode") in ("1", "2"))
    b = r["expected_branch"]
    if b == "vreg":
        return "Vreg", (2 * w + i) * 2 + neg
    if b in ("copy_multi", "copy_single"):
        return "Copy", w
    if b.startswith("short"):
        return "Short", ((w * 2 + k // 2) * 2 + i) * 2 + int(b == "short_full")
    return "Simt", (w * 2 + i) * 4 + k


def stages():
    width, _ = width_stage(*WIDTH_BATCHES)
    delta = axis_stage(AXIS_BATCHES, width)
    return delta, static_stage(width, delta)


def calibrate(rows, stage_output):
    delta, shared = stage_output
    groups = defaultdict(list)
    for r in rows:
        if r["new"]:
            groups[selector(r)].append(r)
    tables = {
        "Vreg": [None] * 12,
        "Copy": [None] * 3,
        "Short": [None] * 16,
        "Simt": [None] * 24,
        "Line": [None] * 151,
        "ShortMap": [None] * 128,
        "SimtMap": [None] * 192,
    }
    for r in delta:
        if r["family"] == "copy_adjusted":
            tables["Copy"][(16, 32, 64).index(int(r["group"]))] = list(
                map(float, r["weights"].split())
            )
    for r in shared:
        center = int(r["center"])
        tables["Line"][center] = [float(r["intercept"]), float(r["slope"])]
        dims = list(map(int, r["selector"].split()))
        w = (16, 32, 64).index(dims[0])
        if r["family"] == "short_both":
            _, case, axes, bits, full = dims
            idx = ((w * 2 + case // 2 - 1) * 2 + bits // 32 - 1) * 2 + full
            name = "Short"
        else:
            _, bits, case, axes = dims
            idx = (w * 2 + bits // 32 - 1) * 4 + case - 1
            name = "Simt"
        tables[name + "Map"][idx * 8 + axes - 1] = center
    for (family, idx), group in sorted(groups.items()):
        y = np.array([float(r["measured_cycles"]) for r in group])
        if family == "Vreg":
            x = np.array(
                [
                    [
                        1.0,
                        int(r["param_bytes"]),
                        int(r["vf_repeat"]),
                        int(r["chunk_count"]),
                    ]
                    for r in group
                ]
            )
            tables[family][idx] = list(fit(x, y)[0])
            continue
        # Anchor the small-tile correction to zero at 512. Preload counts bytes, not elements.
        n = np.array([int(r["n"]) for r in group])
        b, m = tables["Line"][tables[family + "Map"][idx * 8]]
        x = np.array([1 - n / 512.0]).T
        if family == "Short" and idx % 2:
            p = np.array([int(r["param_bytes"]) for r in group])
            x = np.column_stack((x, p))
        residual = y - b - m * n
        weights, _ = fit(x, residual)
        # Constrain the left slope m - correction / 512 and preload cost to be nonnegative.
        correction = min(weights[0], 512 * m)
        preload = 0.0
        if len(weights) > 1:
            preload = max(0.0, p @ (residual - correction * x[:, 0]) / (p @ p))
            if preload == 0.0:
                correction = min(512 * m, x[:, 0] @ residual / (x[:, 0] @ x[:, 0]))
        tables[family][idx] = [correction, preload]
    if any(None in t for t in tables.values()):
        raise ValueError("missing calibration")
    calibrate_pipes(rows, tables)
    return tables


def active_fit(x, y):
    # Exact nonnegative least squares over at most four terms, without scipy.
    best = np.zeros(x.shape[1])
    for mask in product((False, True), repeat=len(best)):
        if not any(mask):
            continue
        w = np.zeros_like(best)
        w[list(mask)] = np.linalg.lstsq(x[:, list(mask)], y, rcond=None)[0]
        if min(w) >= 0 and np.linalg.norm(x @ w - y) < np.linalg.norm(x @ best - y):
            best = w
    return best.tolist()


def pipe_features(r):
    family, idx = selector(r)
    if family == "Vreg":
        chunks = int(r["chunk_count"])
        return [1, int(r["vf_repeat"]), chunks], [
            1,
            int(r["param_bytes"]),
            int(r["n"]),
            chunks,
        ]
    if family == "Copy":
        u = unaligned_segments(
            int(r["stride"]), int(r["offset"]), int(r["copy_count"]), 16 << idx
        )
        return [int(u > 0), u], [1, int(r["n"]) * (2 << idx), u]
    return [1, int(r["n"])], [1, int(r["param_bytes"])]


def active_group(r):
    family, idx = selector(r)
    if family == "Simt" or (
        family == "Short" and (not idx % 2 or int(r.get("axes", 1)) != 1)
    ):
        return None
    return family, idx if family != "Short" else idx // 2


def calibrate_pipes(rows, tables):
    groups = defaultdict(list)
    for r in rows:
        r["activity"] = (float(r["vec_cycles"]), float(r["mte2_cycles"]))
        if not np.isfinite(r["activity"]).all():
            raise ValueError(r["case_id"])
        key = active_group(r)
        if key is not None:
            groups[key].append(r)
    for name, count in [("Vreg", 12), ("Copy", 3), ("Short", 8)]:
        tables[name + "Active"] = []
        for i in range(count):
            data = groups[name, i]
            x, z = map(np.asarray, zip(*(pipe_features(r) for r in data)))
            v, m = np.maximum(0, np.array([r["activity"] for r in data])).T
            tables[name + "Active"].append(active_fit(x, v) + active_fit(z, m))


def route(v, m):
    return "vec" if v >= 2 * m else "mte2" if m >= 2 * v else "mixed"


def pipe_estimate(tables, r, total):
    key = active_group(r)
    if key is None:
        return total, 0.0
    family, idx = key
    x, z = pipe_features(r)
    weights = tables[family + "Active"][idx]
    n = len(x)
    return x @ np.array(weights[:n]), z @ np.array(weights[n:])


def predict(tables, row):
    family, idx = selector(row)
    n, p, axes = int(row["n"]), int(row["param_bytes"]), int(row.get("axes", 1))
    w = tables[family][idx]
    if family == "Vreg":
        return (
            w[0]
            + w[1] * p
            + w[2] * int(row["vf_repeat"])
            + w[3] * int(row["chunk_count"])
        )
    if family == "Copy":
        width = 16 << idx
        u = unaligned_segments(
            int(row["stride"]), int(row["offset"]), int(row["copy_count"]), width
        )
        return w[0] + w[1] * (n * width // 8) + w[2] * u
    b, m = tables["Line"][tables[family + "Map"][8 * idx + axes - 1]]
    return b + m * n + w[1] * p + (w[0] * max(0.0, 1 - n / 512.0) if axes == 1 else 0.0)


def header(tables):
    text = [
        *LICENSE,
        "",
        "// A5 GatherExtend calibration. See att/modeling/v35/vector/gather_extend/report.md.",
        "#pragma once",
        "#include <cstdint>",
        "",
        "namespace att {",
        "namespace gather_model {",
    ]
    for name, values in tables.items():
        if name.endswith("Map"):
            text.append(f"constexpr uint8_t k{name}[] = {{")
            for i in range(0, len(values), 16):
                end = i + 16
                text.append("  " + ", ".join(map(str, values[i:end])) + ",")
        else:
            text.append(f"constexpr double k{name}[][{len(values[0])}] = {{")
            for line in values:
                text.append("  {" + ", ".join(f"{v:.12g}" for v in line) + "},")
        text.append("};")
    return "\n".join(text + ["}  // namespace gather_model", "}  // namespace att", ""])


def scenario_formulas(tables, row):
    family, idx = selector(row)
    axes = int(row.get("axes", 1))
    w = tables[family][idx]
    line = ""

    def formula(weights, names):
        terms = [f"{v:+.12g}*{name}" for v, name in zip(weights, names) if v]
        return " ".join(terms).lstrip("+") or "0"

    if family == "Vreg":
        total = formula(w, "1PRC")
        vec, mte = "1RC", "1PNC"
    elif family == "Copy":
        total = formula(w, "1BU")
        vec, mte = "HU", "1BU"
    else:
        line = tables[family + "Map"][idx * 8 + axes - 1]
        total = formula([*tables["Line"][line], w[0] if axes == 1 else 0, w[1]], "1NSP")
        vec, mte = "1N", "1P"
    key = active_group(row)
    if key is None:
        return line, total, "T", "0"
    a = tables[family + "Active"][key[1]]
    k = len(vec)
    return line, total, formula(a[:k], vec), formula(a[k:], mte)


def replay(rows, tables):
    buckets = defaultdict(list)
    routing = defaultdict(list)
    scenarios = defaultdict(list)
    for r in rows:
        y = float(r["measured_cycles"])
        pred = predict(tables, r)
        if not np.isfinite(pred) or pred <= 0:
            raise ValueError(r["case_id"])
        family, idx = selector(r)
        v, m = pipe_estimate(tables, r, pred)
        mode = route(v, m)
        measured = np.maximum(0, r["activity"])
        target = route(*measured)
        routing[family].append((target, mode, measured, (v, m)))
        vec = pred if mode == "vec" else 0 if mode == "mte2" else v
        mte = pred if mode == "mte2" else 0 if mode == "vec" else m
        error = 100 * abs(pred / y - 1)
        key = (
            r["actual_branch"],
            r.get("dtype", "fp32")[-2:],
            r["index_bits"],
            r["case_number"],
            int(r.get("axes", 1)),
            int(r.get("mode") in ("1", "2")),
        )
        scenarios[key].append((r, error))
        buckets["all"].append(error)
        buckets["path " + r["actual_branch"]].append(error)
        buckets[family].append(error)
        buckets[r["batch"]].append(error)
        r.update(
            family=family,
            selector=idx,
            predicted_cycles=pred,
            abs_error_pct=error,
            measured_route=target,
            predicted_route=mode,
            att_vec=vec,
            att_mte2=mte,
        )
    lines = [
        "# GatherExtend fixed-address replay",
        "",
        "Ascend950DT_9582, CANN 9.3.0. Cycles = (T4-T1)/3 including PIPE_ALL.",
        "Every sample contributed to its coefficients, so the errors below describe the fit rather than "
        "prediction on new tiles.",
        "Dispatch uses the validated branch and the exact offset of each tile.",
        "",
        "|Set|Rows|MAPE %|P95 %|Max %|",
        "|---|---|---|---|---|",
    ]
    for label, values in sorted(buckets.items()):
        lines.append(
            f"|{label}|{len(values)}|{np.mean(values):.2f}|{np.percentile(values, 95):.2f}|{max(values):.2f}|"
        )
    lines.extend(
        [
            "",
            "## Pipe routing",
            "",
            "Agreement of the routed pipe with the measured dominant pipe on the fitted samples.",
            "WAPE uses the measured mixed samples only.",
            "Total-cycle errors above are pre-routing. ATT takes a maximum after accumulating each pipe.",
            "",
            "|Family|Rows|Agree %|Measured mixed|Predicted mixed|Vector WAPE %|MTE2 WAPE %|",
            "|---|---|---|---|---|---|---|",
        ]
    )
    for family, points in sorted(routing.items()):
        mixed = [(a, b) for t, _, a, b in points if t == "mixed"]
        errors = ["-", "-"]
        if mixed:
            a, b = map(np.asarray, zip(*mixed))
            errors = [f"{x:.2f}" for x in 100 * abs(a - b).sum(axis=0) / a.sum(axis=0)]
        correct = np.mean([t == p for t, p, *_ in points])
        lines.append(
            f"|{family}|{len(points)}|{100 * correct:.2f}|{len(mixed)}|"
            f"{sum(p == 'mixed' for _, p, *_ in points)}|{errors[0]}|{errors[1]}|"
        )
    details = []
    for key, samples in sorted(scenarios.items()):
        rows_in_group, errors = zip(*samples)
        line, total, vec, mte = scenario_formulas(tables, rows_in_group[0])
        branch, width, bits, case, axes, negative = key
        details.append(
            dict(
                branch=branch,
                params_bits=width,
                index_bits=bits,
                case_number=case,
                axes=axes,
                negative=negative,
                line=line,
                total=total,
                vector=vec,
                mte2=mte,
                samples=len(samples),
                mape_pct=round(np.mean(errors), 3),
                p95_pct=round(np.percentile(errors, 95), 3),
                max_pct=round(max(errors), 3),
            )
        )
    write_csv(ROOT / "scenarios.csv", details)
    print("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--generate", action="store_true")
    opts = parser.parse_args()
    rows = list(records())
    tables = calibrate(rows, stages())
    replay(rows, tables)
    predicted = {r["case_id"]: r for r in rows}
    results = load_cases(RESULTS)
    for r in results:
        r.update({k: predicted.get(r["case_id"], {}).get(k, "") for k in PREDICTED})
    write_csv(RESULTS, results)
    if opts.generate:
        HEADER.write_text(header(tables))
