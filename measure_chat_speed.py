#!/usr/bin/env python3
"""Measure local chat latency, decode speed, and ZIP skill switches on Linux."""

import argparse
import json
import os
import platform
import statistics
import subprocess
import tempfile
from pathlib import Path


PROMPTS = (
    "Write a friendly note of about 75 words inviting neighbors to a Saturday picnic at the park. "
    "Mention blankets, water, a rain plan, and newcomers.",
    "Which support queue handles this ticket: My password reset email points to an expired page.",
    "What if the account verification email still hasn't arrived?",
    "What priority should this get: Every storefront currently returns an error and nobody can order.",
)


def machine_details():
    cpu = Path("/proc/cpuinfo").read_text().splitlines()
    model = next((line.partition(":")[2].strip() for line in cpu if line.startswith("model name")), None)
    memory = Path("/proc/meminfo").read_text().splitlines()
    total_kib = next(int(line.split()[1]) for line in memory if line.startswith("MemTotal:"))
    return {
        "architecture": platform.machine(),
        "kernel": platform.release(),
        "cpu_model": model,
        "available_logical_cpus": len(os.sched_getaffinity(0)),
        "memory_mib": round(total_kib / 1024, 1),
    }


def once(args, workdir, number):
    result = subprocess.run(
        [str(args.launcher.resolve()), str(args.model.resolve()), "--json", "--threads", str(args.threads),
         "--history", str(workdir / f"trial-{number}-history.json"),
         "--log", str(workdir / f"trial-{number}-worker.log")],
        input="\n".join((*PROMPTS, "/quit", "")), text=True, capture_output=True, timeout=args.timeout,
    )
    if result.returncode:
        log = workdir / f"trial-{number}-worker.log"
        tail = log.read_text(errors="replace").splitlines()[-8:] if log.exists() else []
        raise RuntimeError("\n".join([result.stderr.strip(), *tail]).strip()
                           or f"Chat exited with status {result.returncode}.")
    events = [json.loads(line) for line in result.stdout.splitlines() if line]
    replies = [event for event in events if event["event"] == "response"]
    if not events or events[0]["event"] != "ready" or len(replies) != len(PROMPTS):
        raise RuntimeError("The chat process did not return all benchmark replies.")
    return {
        "trial": number, "base_startup_ms": events[0]["base_startup_ms"],
        "archive_bytes": events[0]["archive_bytes"], "responses": replies,
        "skill_check_passed": [row["response"] for row in replies[1:]] == ["SLATE", "SLATE", "EMBER"]
        and replies[2]["operation"] == "keep" and replies[2]["archive_payload_bytes"] == 0,
    }


def run(args):
    with tempfile.TemporaryDirectory(prefix="zip-chat-speed-") as workdir:
        trials = []
        for number in range(1, args.trials + 1):
            print(f"Running trial {number}/{args.trials}...", flush=True)
            trials.append(once(args, Path(workdir), number))
    chat = [trial["responses"][0] for trial in trials]
    measured = [row for row in chat if row["tokens"] >= 32 and row["decode_tokens_per_s"] is not None]
    speed = round(statistics.median(row["decode_tokens_per_s"] for row in measured), 2) if measured else None
    first = [row["visible_first_token_ms"] for row in chat if row["visible_first_token_ms"] is not None]
    first_ms = round(statistics.median(first), 2) if first else None
    summary = {
        "median_process_base_startup_ms": round(statistics.median(t["base_startup_ms"] for t in trials), 2),
        "median_chat_first_visible_token_ms": first_ms,
        "median_chat_decode_tokens_per_s": speed,
        "decode_trials_with_at_least_32_tokens": len(measured),
        "skill_checks_passed": sum(t["skill_check_passed"] for t in trials),
        "chat_speed_target_met": (
            first_ms <= 2000 and speed >= 5 and len(measured) == len(trials) and len(first) == len(trials)
        ) if first_ms is not None and speed is not None else None,
    }
    report = {
        "machine": machine_details(), "threads": args.threads,
        "model_bytes": args.model.stat().st_size, "summary": summary, "trials": trials,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if first_ms is not None:
        print(f"Median time to first text  {first_ms / 1000:.2f} s")
    if speed is not None:
        print(f"Median generation speed   {speed:.2f} tokens/s")
    else:
        print("No reply reached 32 tokens, so sustained speed is unmeasured.")
    print(f"Results saved to {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--launcher", type=Path, default=Path(__file__).resolve().with_name("run.sh"))
    parser.add_argument("--output", type=Path, default=Path("pc-chat-speed.json"))
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=600, help="Maximum seconds per trial")
    options = parser.parse_args()
    if platform.system() != "Linux":
        parser.error("This benchmark uses the Linux starter kit.")
    if min(options.trials, options.threads, options.timeout) < 1:
        parser.error("Threads, trials, and timeout must be positive.")
    try:
        run(options)
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
        parser.exit(1, f"Benchmark could not finish: {error}\n")
