#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Fit the v35 transpose and direct-copy DMA models from local measurements."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def payload(sample):
    elements = math.prod(int(dim) for dim in sample["dims"].split("x"))
    return elements * int(sample["dtype_size"]) / 1024


def cycles_per_api(sample):
    return sample["cycles_per_api"]


def row_count(sample):
    return int(sample["dims"].split("x", 1)[0])


def series(label, samples, x_for, y_for, degrees):
    train = [sample for sample in samples if sample["role"] == "train"]
    if not train:
        raise ValueError(f"{label}: no training samples")
    if any(y_for(sample) <= 0 for sample in samples):
        raise ValueError(f"{label}: measured cycles must be positive")
    x = np.array([x_for(sample) for sample in train])
    y = np.array([y_for(sample) for sample in train])
    design = np.column_stack([x**degree for degree in degrees])
    coefficients = np.linalg.lstsq(design, y, rcond=None)[0]
    predictions = []
    for sample in samples:
        measured = y_for(sample)
        fitted = sum(
            coefficient * x_for(sample) ** degree
            for coefficient, degree in zip(coefficients, degrees)
        )
        predictions.append(
            {
                "factor": sample["factor_id"],
                "role": sample["role"],
                "measured": measured,
                "fitted": fitted,
                "error_pct": (fitted / measured - 1) * 100,
            }
        )
    return {
        "model": label,
        "degrees": degrees,
        "coefficients": coefficients.tolist(),
        "points": predictions,
    }


def plot(models, output):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(8, 7), layout="constrained")
    colors = {
        "train": "#2f6b9c",
        "holdout": "#ab5133",
        "frozen_holdout": "#7f4e97",
        "known": "#407554",
    }
    for model, ax in zip(models, axes.flat):
        for role, color in colors.items():
            points = [row for row in model["points"] if row["role"] == role]
            if points:
                ax.scatter(
                    [row["measured"] for row in points],
                    [row["fitted"] for row in points],
                    label=role.replace("_", " "),
                    color=color,
                    s=30,
                )
        limit = max(ax.get_xlim()[1], ax.get_ylim()[1])
        ax.plot((0, limit), (0, limit), "--", color="#b3b3b3", linewidth=1)
        ax.set(xlabel="Measured cycles", ylabel="Fitted cycles", title=model["model"])
        ax.legend(fontsize=7)
    fig.savefig(output, dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nddma", type=Path)
    parser.add_argument("lanes", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()

    padded = list(
        filter(lambda sample: sample["experiment"] == "padded_batch", read(args.nddma))
    )
    models = [
        series("Batched padded NDDMA", padded, payload, cycles_per_api, [0, 1, 2]),
        series(
            "Aligned lane-swap NDDMA", read(args.lanes), payload, cycles_per_api, [0, 1]
        ),
    ]
    args.output.write_text(json.dumps(models, indent=2) + "\n")
    if args.plot:
        plot(models, args.plot)


if __name__ == "__main__":
    main()
