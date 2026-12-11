# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""Verify archived Rand/Randn model predictions against the ATT formula."""

import argparse
import csv
from pathlib import Path


HEAD_COST = 20
VECTOR_LANES = 64
OUTPUTS_PER_COUNTER = {"Rand": 4, "Randn": 2}
STORE_THROUGHPUT = {"float32": 1, "uint32": 1, "int32": 1}
STORE_THROUGHPUT_DEFAULT = 5


def predict(api, dtype, elems):
    if api not in OUTPUTS_PER_COUNTER:
        raise ValueError(f"unknown api {api}")
    if elems <= 0:
        raise ValueError("elems must be positive")
    counters = -(-elems // OUTPUTS_PER_COUNTER[api])
    groups = -(-counters // VECTOR_LANES)
    store = STORE_THROUGHPUT.get(dtype, STORE_THROUGHPUT_DEFAULT)
    if api == "Rand":
        return HEAD_COST + 8 + (84 + store) * groups
    return HEAD_COST + 15 + (122 + store) * groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cases", type=Path, default=Path(__file__).resolve().parent / "cases.csv"
    )
    args = parser.parse_args()
    failures = 0
    with args.cases.open(newline="") as stream:
        for row in csv.DictReader(stream):
            expected = int(row["model_cycles"])
            actual = predict(row["api"], row["dtype"], int(row["elems"]))
            status = "PASS" if actual == expected else "FAIL"
            failures += status == "FAIL"
            print(
                f"{status},{row['api']},{row['dtype']},{row['elems']},{actual},{expected}"
            )
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
