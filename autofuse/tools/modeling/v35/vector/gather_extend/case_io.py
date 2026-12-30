# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""Case validation and archive paths shared by the GatherExtend modeling tools."""

import csv
import os
from pathlib import Path


AUTOFUSE = (Path(__file__).resolve().parent / "../../../../..").resolve()
ARCHIVE = Path(
    os.environ.get("GATHER_ARCHIVE", AUTOFUSE / "att/modeling/v35/vector/gather_extend")
).resolve()
ROOT = ARCHIVE / "results"
CASES = ARCHIVE / "cases.csv"
RESULTS = ROOT / "results.csv"
# One row per tile; the batch column names the experiment a tile belongs to.
# Tiles of the width experiment give the base formulas, tiles of the axes and segments experiments the
# multi-axis and DataCopy terms, and tiles of the fixed-address experiments the small-tile and pipe terms.
BATCHES = [
    "cases",
    "width",
    "axes_0",
    "axes_1",
    "segments_0",
    "edges_0",
    "small",
    "fixed_vreg_0",
    "fixed_small_0",
    "fixed_small_1",
]
WIDTH_BATCHES = ("width",)
AXIS_BATCHES = ["axes_0", "axes_1", "segments_0"]

ARGS = "case_number index_bits outer dim stride index_count n offset tmp_bytes pattern".split()
PATHS = "unknown vreg copy_single copy_multi copy_fallback short_full short_gm default".split()
TYPES = ("fp32", "fp16", "bf16", "int16", "uint16", "int32", "uint32", "int64")


def validate_tile(
    k,
    bits,
    outer,
    dim,
    stride,
    count,
    n,
    offset,
    tmp,
    pattern,
    dtype,
    axes,
    gap,
    radix,
    mode,
):
    if dtype not in TYPES or axes not in range(1, 9) or mode not in range(5):
        raise ValueError("unsupported template")
    if (axes > 1 or mode in (1, 2)) and dtype not in ("fp16", "fp32", "int64"):
        raise ValueError("unsupported dtype for layout or negative indices")
    if axes > 1 and mode in (1, 2):
        raise ValueError("negative indices require a single axis")
    if radix not in range(2, 6) or (axes == 1 and (radix != 2 or gap)):
        raise ValueError("invalid outer extent")
    rows = 1 if axes == 1 else radix << (axes - 2)
    if (
        n % rows
        or not 0 <= gap <= 65536
        or offset < 0
        or offset + n + (rows - 1) * gap > outer * count * stride
    ):
        raise ValueError("invalid view")
    size = int(dtype[-2:]) // 8
    pack = 8 // size
    lanes = 128 if size == 2 else 64
    p = outer * dim * stride
    if not (
        1 <= min(outer, dim, stride, count, n)
        and max(outer, dim, stride, count, n) <= 65536
        and p <= 2**24
        and pattern in range(3)
        and k == 1 + 2 * (outer > 1) + (stride > 1)
        and bits in (32, 64)
        and 0 < tmp <= 212992 - (n * size + 31) // 32 * 32
        and tmp % 32 == 0
    ):
        raise ValueError("invalid shape, type or workspace")
    room = tmp - (p * size + 31) // 32 * 32 - (63 if bits == 64 else 0)
    capacity = max(0, room // (12 if bits == 64 else 4) // lanes * lanes)
    chunks = copies = 0
    if axes == 1 and k == 1 and p <= 30000 and tmp > 8192 and capacity:
        branch = "vreg"
        chunks = (n + capacity - 1) // capacity
    elif axes == 1 and n > 2048 and stride >= 2048:
        first, last = offset // stride, (offset + n - 1) // stride
        if first // count != last // count:
            branch = "copy_fallback"
        else:
            copies = last - first + 1
            branch = "copy_single" if copies == 1 else "copy_multi"
    elif (
        pack > 1
        and stride < 2048
        and dim > 1
        and stride % pack == (n // rows) % pack == 0
    ):
        full = p <= 20000 and tmp > 8192 and count >= 750
        if offset % pack or gap % pack or (full and p * size > tmp):
            raise ValueError("unsafe packed access")
        branch = "short_full" if full else "short_gm"
    else:
        branch = "default"
    width = 2048 * pack if branch.startswith("short") else 2048
    return dict(
        expected_branch=branch,
        param_bytes=p * size,
        chunk_count=chunks,
        copy_count=copies,
        vf_repeat=(n + lanes - 1) // lanes if chunks else 0,
        rounds=(n + width - 1) // width if not (copies or chunks) else 0,
    )


def load_cases(path):
    path = Path(path)
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if (
        not rows
        or any(not r.get("case_id") for r in rows)
        or len({r["case_id"] for r in rows}) != len(rows)
    ):
        raise ValueError(f"{path}: empty or duplicate case_id")
    seen = set()
    for line, row in enumerate(rows, 2):
        try:
            args = tuple(int(row[key]) for key in ARGS) + (
                row.get("dtype", "fp32"),
                int(row.get("axes", 1)),
                int(row.get("gap", 0)),
                int(row.get("radix", 2)),
                int(row.get("mode", 0)),
            )
            metadata = validate_tile(*args)
            key = (row.get("batch", ""), args)
            if (
                key in seen
                or row["loop_count"] != "1"
                or any(row[k] != str(v) for k, v in metadata.items())
            ):
                raise ValueError("duplicate tile or inconsistent metadata")
            seen.add(key)
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"{path}:{line}: {exc}") from exc
    return rows


def batch_rows(names):
    names = set(names)
    return [r for r in load_cases(RESULTS) if r["batch"] in names]


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
