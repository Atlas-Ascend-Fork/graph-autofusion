# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""Shared runner for API-local ATT modeling experiments."""

import argparse
from graphlib import CycleError, TopologicalSorter
from importlib import import_module
import json
from pathlib import Path
import shlex
import subprocess


def discover(package, directory):
    return {
        path.stem: import_module(f"{package}.experiments.{path.stem}")
        for path in sorted((directory / "experiments").glob("*.py"))
        if not path.name.startswith("_")
    }


def execution_order(experiments, names):
    dependencies = dict(
        (name, getattr(module, "REQUIRES", ())) for name, module in experiments.items()
    )
    for name, required in dependencies.items():
        missing = set(required).difference(experiments)
        if missing:
            raise ValueError(
                f"{name}: unknown dependencies {', '.join(sorted(missing))}"
            )
    order = tuple(TopologicalSorter(dependencies).static_order())
    selected = set(names or experiments)
    for name in reversed(order):
        if name in selected:
            selected.update(dependencies[name])
    return [name for name in order if name in selected]


def run_commands(commands, output):
    if output is None:
        for command in commands:
            subprocess.run(command, check=True)
        return
    output.mkdir()
    with (output / "run.log").open("w") as log:
        for command in commands:
            print(shlex.join(command), file=log, flush=True)
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)


def run_experiments(experiments, order, args):
    results = {}
    for name in order:
        module = experiments[name]
        output = args.output / name if args.output else None
        result = {}
        blocked = [
            dependency
            for dependency in getattr(module, "REQUIRES", ())
            if results[dependency]["status"] in ("failed", "blocked")
        ]
        if blocked:
            result.update(status="blocked", dependencies=blocked)
        else:
            try:
                commands = module.commands(args, output)
                if args.dry_run:
                    for command in commands:
                        print(f"[{name}] {shlex.join(command)}", flush=True)
                    result["status"] = "planned"
                else:
                    run_commands(commands, output if args.mode != "check" else None)
                    result["status"] = "passed"
            except (OSError, ValueError, subprocess.CalledProcessError) as error:
                result.update(status="failed", error=str(error))
        if output and not args.dry_run:
            log = output / "run.log"
            result["output"] = str(output)
            if log.is_file():
                result["log"] = str(log)
        results[name] = result
        print(f"{name}: {result['status']}", flush=True)
        if "error" in result:
            print(result["error"], flush=True)
    return results


def main(entry):
    directory = Path(entry).resolve().parent
    package = ".".join(directory.relative_to(Path(__file__).resolve().parent).parts)
    experiments = discover(package, directory)
    parser = argparse.ArgumentParser(
        description=f"Batch ATT modeling for {directory.name}"
    )
    parser.add_argument(
        "experiments", nargs="*", help="experiment names (default: all)"
    )
    parser.add_argument(
        "--list", action="store_true", help="list available experiments"
    )
    parser.add_argument(
        "--mode",
        choices=("check", "measure", "fit"),
        default="check",
        help="check inputs, collect and fit on device, or fit archived measurements",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="print commands without running"
    )
    parser.add_argument("--output", type=Path, help="new run directory")
    parser.add_argument(
        "--samples-dir", type=Path, help="offline inputs by experiment name"
    )
    parser.add_argument(
        "--build-dir", type=Path, help="prebuilt collector where required"
    )
    parser.add_argument(
        "--device-lock", type=Path, help="shared lock file for device collection"
    )
    args = parser.parse_args()
    if args.list:
        for name, module in experiments.items():
            print(f"{name}: {module.__doc__}")
        return 0
    unknown = set(args.experiments).difference(experiments)
    if unknown:
        parser.error(f"unknown experiments: {', '.join(sorted(unknown))}")
    for field in ("output", "samples_dir", "build_dir", "device_lock"):
        path = getattr(args, field)
        if path:
            setattr(args, field, path.resolve())
    if args.mode != "check" and not args.output:
        parser.error("--output is required for measure and fit")
    if args.mode == "measure" and not args.device_lock:
        parser.error("--device-lock is required for measure")
    if args.mode == "fit" and not args.samples_dir:
        parser.error("--samples-dir is required for fit")
    try:
        order = execution_order(experiments, args.experiments)
        if args.output and not args.dry_run:
            args.output.mkdir(parents=True)
    except (CycleError, OSError, ValueError) as error:
        parser.error(str(error))
    results = run_experiments(experiments, order, args)
    if args.output and not args.dry_run:
        (args.output / "summary.json").write_text(
            json.dumps({"mode": args.mode, "experiments": results}, indent=2) + "\n"
        )
    return int(
        any(result["status"] in ("failed", "blocked") for result in results.values())
    )
