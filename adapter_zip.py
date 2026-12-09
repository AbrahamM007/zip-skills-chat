#!/usr/bin/env python3
"""Pack two LoRA adapters and benchmark hot-swapping them in one Linux process."""

import argparse
import json
import os
import shutil
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


SKILLS = {
    "ffmpeg": (
        "FFmpeg",
        "Extract the audio from talk.mp4 as talk.mp3, with no video.",
        ("ffmpeg ", "-i talk.mp4", "-vn", "talk.mp3"),
    ),
    "imagemagick": (
        "ImageMagick",
        "Resize photo.jpg to 200 pixels wide, preserve its aspect ratio, and save as small.jpg.",
        ("magick ", "photo.jpg", "-resize 200x", "small.jpg"),
    ),
}


def pack(args):
    with ZipFile(args.archive, "x", ZIP_DEFLATED, compresslevel=6) as archive:
        for skill, source in zip(SKILLS, (args.ffmpeg, args.imagemagick), strict=True):
            archive.write(source, f"{skill}.gguf")


def chat_prompt(system, request):
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{request}<|im_end|>\n<|im_start|>assistant\n"
    )


def read_line(worker, log_path):
    line = worker.stdout.readline()
    if not line:
        raise RuntimeError(f"Adapter worker exited early. See {log_path}")
    return line.rstrip("\n").split("\t")


def swap_and_generate(worker, archive, buffer, active, target, prompt, log_path, on_piece=None):
    unzip_ms = 0.0
    read_bytes = 0
    operation = "keep" if target == active else "off"
    if target is not None and target != active:
        operation = "load"
        started = time.monotonic()
        buffer.seek(0)
        buffer.truncate(0)
        entry = archive.getinfo(f"{target}.gguf")
        with archive.open(entry) as source:
            shutil.copyfileobj(source, buffer)
        buffer.flush()
        read_bytes = entry.compress_size
        unzip_ms = (time.monotonic() - started) * 1000
    worker.stdin.write(f"{operation}\n{prompt.encode().hex()}\n")
    worker.stdin.flush()
    frame = read_line(worker, log_path)
    while frame[0] == "piece":
        if on_piece:
            on_piece(bytes.fromhex(frame[1]))
        frame = read_line(worker, log_path)
    adapter_ms, first_ms, total_ms, count, response = frame
    if read_bytes:
        buffer.truncate(0)
    text = bytes.fromhex(response).decode(errors="replace").strip()
    return {
        "adapter": target,
        "operation": "baseline" if target is None else operation,
        "archive_payload_bytes": read_bytes,
        "unzip_ms": round(unzip_ms, 3),
        "attach_ms": float(adapter_ms),
        "first_token_ms_with_switch": round(unzip_ms + float(adapter_ms) + float(first_ms), 3),
        "generation_ms": float(total_ms),
        "tokens": int(count),
        "response": text,
    }


@contextmanager
def worker_session(args):
    fd = os.memfd_create("lora-adapter")
    started = time.monotonic()
    with os.fdopen(fd, "w+b") as buffer, ZipFile(args.archive) as archive, args.log.open("wb") as log:
        archive_index_open_ms = (time.monotonic() - started) * 1000
        worker = subprocess.Popen(
            [
                args.worker.resolve(), args.model.resolve(), args.libs.resolve(), str(fd),
                str(args.threads), *getattr(args, "worker_flags", ()),
            ],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, pass_fds=(fd,),
        )
        try:
            status, pid, startup = read_line(worker, args.log)
            if status != "ready" or int(pid) != worker.pid:
                raise RuntimeError("Worker did not finish loading the base model")
            header = {
                "worker_pid": worker.pid, "base_startup_ms": float(startup),
                "model_bytes": args.model.stat().st_size, "archive_bytes": args.archive.stat().st_size,
                "archive_index_open_ms": round(archive_index_open_ms, 3),
            }
            yield worker, archive, buffer, header
        finally:
            worker.stdin.close()
            try:
                worker.wait(timeout=10)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait()
            worker.stdout.close()
        if worker.returncode:
            raise RuntimeError(f"Worker exited with status {worker.returncode}. See {args.log}")


def benchmark(args):
    with worker_session(args) as (worker, archive, buffer, header):
        print(json.dumps(header), flush=True)
        active = None
        cases = (
            ("ffmpeg", None), ("imagemagick", None),
            ("ffmpeg", "ffmpeg"), ("ffmpeg", "ffmpeg"),
            ("imagemagick", "imagemagick"), ("imagemagick", "imagemagick"),
            ("ffmpeg", "ffmpeg"),
        )
        for skill, target in cases:
            tool, request, expected = SKILLS[skill]
            instruction = (
                f"You are an {tool} command translator. Read the user's natural-language request and "
                f"reply with ONLY the exact {tool} CLI command(s) that fulfill it. Use a single line when "
                "one command is enough. Do not wrap commands in markdown, quotes, or explanation."
            )
            prompt = chat_prompt(instruction, request)
            row = swap_and_generate(worker, archive, buffer, active, target, prompt, args.log)
            text = row["response"]
            matches = text.startswith(expected[0]) and all(part in text for part in expected[1:])
            print(json.dumps(row | {
                "prompt": skill, "worker_pid": worker.pid, "matches_expected_parts": matches,
            }), flush=True)
            active = target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pack_parser = commands.add_parser("pack", help="Create ZIP with one entry per adapter")
    for name in ("archive", "ffmpeg", "imagemagick"):
        pack_parser.add_argument(name, type=Path)
    bench_parser = commands.add_parser("bench", help="Load, reuse, and swap adapters from a ZIP")
    for name in ("worker", "model", "libs", "archive"):
        bench_parser.add_argument(name, type=Path)
    bench_parser.add_argument("--threads", type=int, default=2)
    bench_parser.add_argument("--log", type=Path, default=Path("adapter-worker.log"))
    args = parser.parse_args()
    if args.command == "pack":
        pack(args)
    else:
        if args.threads < 1:
            parser.error("--threads must be positive")
        benchmark(args)


if __name__ == "__main__":
    main()
