# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""Validate or reproduce one v35 DMA model recipe without changing product code."""

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

from model_io import collect_dma, read_rows

TOOL = Path(__file__).resolve().parent
ROOT = TOOL.parents[4]
RECIPES = ROOT / "autofuse/att/modeling/v35/common/transpose_copy/model_recipes.json"
ROLE_HOLDOUT = {"holdout", "frozen_holdout"}
ROLES = ROLE_HOLDOUT | {"train", "control", "known"}
FEATURES = ("payload_kib", "rows", "cores")


def load_recipe(scenario):
    recipe = json.loads(RECIPES.read_text())[scenario]
    for key in ("source", "design", "cases"):
        path = ROOT / recipe[key]
        if not path.is_file():
            raise ValueError(f"Missing {key}: {path}")
    source = (ROOT / recipe["source"]).read_text()
    if not re.search(rf"\b{re.escape(recipe['symbol'])}\s*\(", source):
        raise ValueError(f"Missing model symbol: {recipe['symbol']}")
    return recipe


def validate_cases(path, api, rank=None):
    expected_rank = rank if rank is not None else (3 if api == "NDDMA" else 2)
    rows = read_rows(path)
    ids = set()
    split = {"train": set(), "holdout": set()}
    for row in rows:
        factor = row.get("factor_id", "")
        role = row.get("role")
        if not factor or factor in ids or role not in ROLES:
            raise ValueError(
                f"Missing or duplicate factor ID or invalid role: {factor}, {role}"
            )
        ids.add(factor)
        if row["api"] != api or (row["dtype"], row["dtype_size"]) != ("float32", "4"):
            raise ValueError(f"{factor}: expected FP32 {api}")
        dims, gm, ub = (
            tuple(int(n) for n in row[key].split("x"))
            for key in ("dims", "gm_or_input_strides", "ub_or_output_strides")
        )
        if (
            len(dims) != expected_rank
            or len(gm) != len(dims)
            or len(ub) != len(dims)
            or min(dims) <= 0
            or min(gm + ub) < 0
            or not 1 <= int(row["block_dim"]) <= 64
        ):
            raise ValueError(f"{factor}: invalid descriptor")
        identity = (dims, gm, ub, int(row["block_dim"]))
        if role == "train":
            split["train"].add(identity)
        elif role in ROLE_HOLDOUT:
            split["holdout"].add(identity)
    if not all(split.values()) or split["train"] & split["holdout"]:
        raise ValueError("Need non-overlapping training and holdout descriptors")
    return rows


def sha256(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def collect(args, recipe, cases, output):
    build = args.build_dir.resolve()
    binary = build / "att_dma_load_nddma"
    if (
        not binary.is_file()
        or shutil.which("msprof") is None
        or not os.getenv("ASCEND_HOME_PATH")
    ):
        raise ValueError("Load CANN with msprof and build att_dma_load_nddma first")
    raw = output / "measure"
    measured = output / "samples.json"
    collect_dma(
        "nddma_full_store",
        build,
        cases,
        recipe["protocol"],
        args.device_lock.resolve(),
        raw,
    )
    command = [
        sys.executable,
        str(TOOL / "summarize_nddma.py"),
        str(cases),
        str(raw),
        str(measured),
    ]
    subprocess.run(command, check=True)
    return measured, binary


def read_samples(path, rows):
    by_id = {row["factor_id"]: row for row in rows}
    samples = json.loads(path.read_text())
    if len(samples) != len(rows) or {s["factor_id"] for s in samples} != by_id.keys():
        raise ValueError("Sample factor IDs do not match case inventory")
    for sample in samples:
        case = by_id[sample["factor_id"]]
        for key, value in case.items():
            if str(sample.get(key, "")) != value:
                raise ValueError(
                    f"{sample['factor_id']}: sample field {key} does not match the descriptor"
                )
    return samples


def fit(recipe, samples, degrees, feature):
    import numpy as np

    from fit_transpose_copy import cycles_per_api, payload, row_count, series

    features = {
        "payload_kib": payload,
        "rows": row_count,
        "cores": lambda s: int(s["block_dim"]),
    }
    responses = {
        "mte2_slope": cycles_per_api,
    }
    reports = []
    for spec in recipe["fits"]:
        x_name = feature or spec["x"]
        x_for, y_for = features[x_name], responses[spec["y"]]
        terms = degrees if degrees is not None else spec["degrees"]
        training = [sample for sample in samples if sample["role"] == "train"]
        design = np.array([[x_for(sample) ** n for n in terms] for sample in training])
        if np.linalg.matrix_rank(design) != len(terms):
            raise ValueError(
                f"{spec['name']}: training features cannot identify all formula terms"
            )
        if any(not math.isfinite(y_for(s)) or y_for(s) <= 0 for s in samples):
            raise ValueError(f"{spec['name']}: need finite positive cycle measurements")
        result = series(spec["name"], samples, x_for, y_for, terms)
        errors = []
        for point in result["points"]:
            if point["role"] in ROLE_HOLDOUT:
                errors.append(abs(point["error_pct"]))
        expression = " + ".join(
            f"({value:.10g})*x**{degree}"
            for degree, value in zip(terms, result["coefficients"])
        )
        reports.append(
            {
                **result,
                "x": x_name,
                "y": spec["y"],
                "formula": expression,
                "holdout_count": len(errors),
                "holdout_mape_pct": statistics.mean(errors),
                "holdout_max_error_pct": max(errors),
            }
        )
    return reports


def revision():
    run = subprocess.run(
        ["git", "rev-parse", "--verify", "HEAD"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    return run.stdout.strip() if run.returncode == 0 else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", choices=tuple(json.loads(RECIPES.read_text())))
    parser.add_argument("--cases", type=Path, help="replace the default synthetic CSV")
    parser.add_argument(
        "--output", type=Path, help="new directory for local evidence and formula"
    )
    parser.add_argument(
        "--degrees",
        type=int,
        nargs="+",
        help="explicit polynomial terms for this experiment",
    )
    parser.add_argument(
        "--feature",
        choices=FEATURES,
        help="override the independent variable for this experiment",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--check", action="store_true", help="validate source, design and cases only"
    )
    source.add_argument(
        "--build-dir",
        type=Path,
        help="run precision and profiling with this collector build",
    )
    source.add_argument(
        "--samples", type=Path, help="fit previously summarized local samples"
    )
    parser.add_argument(
        "--device-lock", type=Path, help="shared file lock for hardware collection"
    )
    args = parser.parse_args()
    if not args.check and not args.output:
        parser.error("--output is required when collecting or fitting")
    if args.build_dir and not args.device_lock:
        parser.error("--device-lock is required when collecting")
    if args.degrees is not None and (
        len(set(args.degrees)) != len(args.degrees)
        or min(args.degrees) < 0
        or max(args.degrees) > 3
    ):
        parser.error("--degrees requires distinct terms between 0 and 3")

    recipe = load_recipe(args.scenario)
    cases = args.cases.resolve() if args.cases else ROOT / recipe["cases"]
    rows = validate_cases(cases, recipe["api"], recipe.get("rank"))
    if args.check:
        print(
            f"{args.scenario}: {recipe['symbol']} → {recipe['design']} → {len(rows)} cases"
        )
        return

    output = args.output.resolve()
    output.mkdir(parents=True)
    frozen_cases = output / "cases.csv"
    shutil.copy2(cases, frozen_cases)
    if args.build_dir:
        samples_path, binary = collect(args, recipe, frozen_cases, output)
    else:
        samples_path, binary = args.samples.resolve(), None
    reports = fit(recipe, read_samples(samples_path, rows), args.degrees, args.feature)
    metadata = {
        "scenario": args.scenario,
        "measurement_mode": "device_collection" if binary else "offline_samples",
        "recipe": recipe,
        "source_git_head": revision(),
        "runner_sha256": sha256(Path(__file__)),
        "fitter_sha256": sha256(TOOL / "fit_transpose_copy.py"),
        "source_sha256": sha256(ROOT / recipe["source"]),
        "design_sha256": sha256(ROOT / recipe["design"]),
        "cases_sha256": sha256(frozen_cases),
        "samples_sha256": sha256(samples_path),
        "python": sys.version.split()[0],
    }
    if binary:
        cann_home = Path(os.environ["ASCEND_HOME_PATH"]).resolve()
        versions = {
            component: path.read_text().strip()
            for component in ("runtime", "msprof")
            if (path := cann_home / "share/info" / component / "version.info").is_file()
        }
        verify_log = output / "measure/verify.log"
        with verify_log.open() as stream:
            device_info = next(
                (line.strip() for line in stream if line.startswith("ENV soc=")), None
            )
        metadata.update(
            collector_sha256=sha256(binary),
            cann_home=str(cann_home),
            cann_versions=versions,
            device_info=device_info,
            device_visibility=os.getenv("ASCEND_RT_VISIBLE_DEVICES"),
            msprof=shutil.which("msprof"),
            collector_script_sha256=sha256(TOOL / "collect.sh"),
            summarizer_sha256=sha256(TOOL / "summarize_nddma.py"),
        )
    (output / "report.json").write_text(
        json.dumps({"provenance": metadata, "fits": reports}, indent=2) + "\n"
    )
    for result in reports:
        print(
            f"{result['model']}: y={result['formula']}; x={result['x']}; holdout MAPE={result['holdout_mape_pct']:.2f}%"
        )


if __name__ == "__main__":
    main()
