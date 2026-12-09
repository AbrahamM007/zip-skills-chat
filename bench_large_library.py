#!/usr/bin/env python3
"""Measure ZIP64 lookup and real LoRA swaps with a disk-sized skill catalog."""

import argparse
import json
import os
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from adapter_zip import chat_prompt, swap_and_generate, worker_session


PROBES = {
    "near-start": ("routing", "My password reset email points to an expired page.", "SLATE"),
    "near-middle": ("priority", "Every storefront currently returns an error and nobody can order.", "EMBER"),
    "near-end": ("routing", "Please reroute my parcel to a locker.", "MANGO"),
}


def build(args):
    with ZipFile(args.source) as source:
        payloads = {
            name: source.read(f"{name}.gguf")
            for name in ("routing", "priority")
        }
        manifest = json.loads(source.read("manifest.json"))
        manifest["skills"]["routing"]["adapter"] = "near-end.gguf"
        manifest["skills"]["priority"]["adapter"] = "near-middle.gguf"
    replica = payloads["routing"]
    base_bytes = args.model.stat().st_size
    if args.budget_gb == 0:
        replicas = 0
    else:
        allowance = args.budget_gb * 10**9 - base_bytes - args.reserve_mb * 10**6
        # Allow for compressed probes, per-entry ZIP64 metadata, and the manifest.
        reserve = sum(len(payloads[skill]) for skill, _, _ in PROBES.values()) + 16_384
        replicas = (allowance - reserve) // (len(replica) + 192)
        if replicas < 0:
            raise ValueError("The model and probe adapters exceed the requested budget.")

    def add_probe(archive, name):
        skill, _, _ = PROBES[name]
        archive.writestr(f"{name}.gguf", payloads[skill], ZIP_DEFLATED, compresslevel=6)

    with args.archive.open("xb") as stream:
        with ZipFile(stream, "w") as archive:
            archive.writestr("manifest.json", json.dumps(manifest))
            add_probe(archive, "near-start")
            for index in range(replicas):
                if index == replicas // 2:
                    add_probe(archive, "near-middle")
                archive.writestr(f"replicas/skill-{index:06d}.gguf", replica, ZIP_STORED)
            if replicas == 0:
                add_probe(archive, "near-middle")
            add_probe(archive, "near-end")
        stream.flush()
        os.fsync(stream.fileno())

    size = args.archive.stat()
    with ZipFile(args.archive) as archive:
        offsets = {name: archive.getinfo(f"{name}.gguf").header_offset for name in PROBES}
        assert len(archive.infolist()) == replicas + len(PROBES) + 1
        assert all(archive.read(f"{name}.gguf") == payloads[skill]
                   for name, (skill, _, _) in PROBES.items())
    if args.budget_gb and size.st_size + base_bytes + args.reserve_mb * 10**6 > args.budget_gb * 10**9:
        raise RuntimeError("Generated fixture exceeded the storage budget.")
    print(json.dumps({
        "event": "fixture", "budget_gb": args.budget_gb, "base_bytes": base_bytes,
        "archive_bytes": size.st_size, "archive_allocated_bytes": size.st_blocks * 512,
        "reserved_runtime_bytes": args.reserve_mb * 10**6,
        "replicas": replicas, "adapter_entries": replicas + len(PROBES), "probe_offsets": offsets,
    }), flush=True)


def bench(args):
    probes = tuple(PROBES)
    for trial in range(args.trials):
        for path in (args.model, args.archive):
            with path.open("rb") as stream:
                os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        with worker_session(args) as (worker, archive, buffer, header):
            manifest = json.loads(archive.read("manifest.json"))
            print(json.dumps(header | {"event": "worker", "trial": trial + 1}), flush=True)
            first, second, third = probes[trial % len(probes):] + probes[:trial % len(probes)]
            active = None
            for target in (first, first, second, third, third, first):
                skill, request, expected = PROBES[target]
                system = manifest["skills"][skill]["system"]
                row = swap_and_generate(
                    worker, archive, buffer, active, target, chat_prompt(system, request), args.log,
                )
                print(json.dumps(row | {
                    "event": "response", "trial": trial + 1, "worker_pid": worker.pid,
                    "expected": expected, "correct": row["response"] == expected,
                }), flush=True)
                if row["response"] != expected:
                    raise RuntimeError(f"Unexpected output from {target} in trial {trial + 1}.")
                active = target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    builder = commands.add_parser("build")
    for name in ("source", "model", "archive"):
        builder.add_argument(name, type=Path)
    builder.add_argument("--budget-gb", type=int, choices=(0, 10, 15), required=True)
    builder.add_argument("--reserve-mb", type=int, default=0)
    runner = commands.add_parser("bench")
    for name in ("worker", "model", "libs", "archive"):
        runner.add_argument(name, type=Path)
    runner.add_argument("--threads", type=int, default=2)
    runner.add_argument("--trials", type=int, default=3)
    runner.add_argument("--log", type=Path, default=Path("large-library-worker.log"))
    args = parser.parse_args()
    if args.command == "build":
        if args.reserve_mb < 0:
            parser.error("--reserve-mb must be nonnegative.")
        build(args)
    else:
        if min(args.threads, args.trials) < 1:
            parser.error("Threads and trials must be positive.")
        bench(args)
