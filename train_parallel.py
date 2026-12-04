"""Train independent seed/model trajectories in parallel; rerun to resume."""
from __future__ import annotations

import argparse
from functools import partial
import json
from multiprocessing import get_context
import os
from pathlib import Path
import sys

# Use this checkout when launching directly, including in spawned workers.
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

_WORKER_DEVICE = "cpu"


def initialize_worker(devices, counter):
    """Assign a fixed device to each spawned process, including replacements."""
    global _WORKER_DEVICE
    with counter.get_lock():
        _WORKER_DEVICE = devices[counter.value % len(devices)]
        counter.value += 1
    print(f"Worker {os.getpid()} using {_WORKER_DEVICE}", flush=True)


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Must be a positive integer")
    return number


def train_trajectory(spec, *, config, root, stop_after_updates):
    from lnn_study.training import train_one

    try:
        result = train_one(spec, config, root, stop_after_updates=stop_after_updates, device=_WORKER_DEVICE)
        return {**result, "device": _WORKER_DEVICE}
    except Exception as exc:
        return {"run_id": spec["run_id"], "status": "failed",
                "exception": type(exc).__name__, "message": str(exc), "device": _WORKER_DEVICE}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--workers", type=positive_int, default=4,
                        help="Concurrent training processes (default: 4)")
    parser.add_argument("--devices", nargs="+", default=["cpu"], metavar="DEVICE",
                        help="Worker devices, e.g. cpu or cuda:0 cuda:1 (default: cpu)")
    parser.add_argument("--run-dir", type=Path, help="Override the config output directory")
    parser.add_argument("--limit", type=positive_int, help="Train only the first N trajectories")
    parser.add_argument("--stop-after-updates", type=positive_int,
                        help="Checkpoint and interrupt each trajectory after N PPO updates")
    args = parser.parse_args(argv)

    from lnn_study.config import load_config, make_manifest
    from lnn_study.io import write_json
    from lnn_study.training import resolve_device

    try:
        devices = [str(resolve_device(d)) for d in args.devices]
    except ValueError as exc:
        parser.error(str(exc))
    if len(set(devices)) != len(devices):
        parser.error("Devices must be unique")
    if args.workers < len(devices):
        parser.error("Use at least one worker per requested device")

    config = load_config(args.config)
    manifest = make_manifest(config)
    specs = manifest["runs"][:args.limit]
    root = args.run_dir or Path(config["output"])
    workers = min(args.workers, len(specs))
    manifest["execution"] = {"launcher": "train_parallel.py", "workers": workers,
                             "devices": devices,
                             "workers_per_device": {d: sum(devices[i % len(devices)] == d for i in range(workers))
                                                    for d in devices},
                             "start_method": "spawn", "selected_trajectories": len(specs)}
    # Shared metadata is written once by the parent. Workers own separate runs.
    write_json(root / "manifest.json", manifest)
    write_json(root / "manifests" / (manifest["config_hash"] + ".json"), manifest)
    write_json(root / "resolved_config.json", config)

    print(f"Training {len(specs)} trajectories with {workers} workers on {', '.join(devices)} in {root}", flush=True)
    train = partial(train_trajectory, config=config, root=root,
                    stop_after_updates=args.stop_after_updates)
    failures = 0
    try:
        # Spawn avoids inheriting the parent's numerical-library thread pools.
        # Pool terminates workers on interruption; existing checkpoints resume.
        context = get_context("spawn")
        counter = context.Value("i", 0)
        with context.Pool(processes=workers, initializer=initialize_worker, initargs=(devices, counter)) as pool:
            for i, result in enumerate(pool.imap_unordered(train, specs, chunksize=1), 1):
                failures += result["status"] == "failed"
                print(f"[{i}/{len(specs)}] {json.dumps(result)}", flush=True)
    except KeyboardInterrupt:
        print("Interrupted. Rerun the same command to resume saved checkpoints.", flush=True)
        return 130
    print(json.dumps({"finished": len(specs), "failed": failures, "workers": workers}), flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
