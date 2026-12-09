#!/usr/bin/env python3
"""Compare llama-server startup and streamed inference on three GGUF layouts."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen
from zipfile import ZipFile

from model_archive import BLOCK, WEIGHTS


PROMPT = "Once upon a time, a small robot found a library. Continue the story."
MODES = ("plain", "zip", "indexed")


@contextmanager
def process(command, logfile):
    with logfile.open("wb") as log, subprocess.Popen(
        command, stdout=log, stderr=subprocess.STDOUT
    ) as child:
        try:
            yield child
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()


def wait_for(check, child, logfile, timeout=180):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if child.poll() is not None:
            raise RuntimeError(f"Process exited with status {child.returncode}. See {logfile}")
        if check():
            return
        time.sleep(0.025)
    raise TimeoutError(f"Timed out waiting for process. See {logfile}")


def healthy(url):
    try:
        with urlopen(f"{url}/health", timeout=1) as response:
            return json.load(response).get("status") == "ok"
    except (URLError, TimeoutError):
        return False


def rss_kib(child):
    status = Path(f"/proc/{child.pid}/status").read_text()
    return next(int(line.split()[1]) for line in status.splitlines() if line.startswith("VmHWM:"))


def generate(url, tokens):
    body = json.dumps({
        "prompt": PROMPT, "n_predict": tokens, "temperature": 0,
        "stream": True, "cache_prompt": False, "ignore_eos": True,
    }).encode()
    request = Request(f"{url}/completion", body, {"Content-Type": "application/json"})
    first = timings = None
    generated = hashlib.sha256()
    started = time.monotonic()
    with urlopen(request, timeout=180) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                break
            event = json.loads(payload)
            if event.get("content"):
                if first is None:
                    first = time.monotonic()
                generated.update(event["content"].encode())
            if event.get("timings"):
                timings = event["timings"]
    if first is None or timings is None:
        raise RuntimeError("The completion stream did not report content and final timings.")
    return started, first, timings, generated.hexdigest()


def run_case(args, mode, trial, stage):
    source = {
        "plain": args.inputs / WEIGHTS,
        "zip": args.inputs / "single.zip",
        "indexed": args.inputs / "indexed.zip",
    }[mode]
    with source.open("rb") as stream:
        os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    url = f"http://127.0.0.1:{args.port}"
    server_log = args.logs / f"{trial}-{mode}-server.log"
    mount_log = args.logs / f"{trial}-{mode}-mount.log"
    filesystem = None
    with ExitStack() as stack:
        started = time.monotonic()
        model = source
        if mode == "zip":
            model = stage / WEIGHTS
            with ZipFile(source) as archive, archive.open(WEIGHTS) as member, model.open("wb") as output:
                shutil.copyfileobj(member, output, BLOCK)
        elif mode == "indexed":
            model = stage / WEIGHTS
            mount_script = Path(__file__).with_name("mount_gguf.py")
            filesystem = stack.enter_context(process(
                [sys.executable, str(mount_script), str(source), str(stage),
                 "--cache-chunks", str(args.cache_chunks)], mount_log,
            ))
            stack.callback(
                subprocess.run, ["fusermount3", "-u", str(stage)],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            wait_for(model.is_file, filesystem, mount_log, timeout=20)
        server_start = time.monotonic()
        server = stack.enter_context(process([
            str(args.server), "--model", str(model), "--host", "127.0.0.1",
            "--port", str(args.port), "--ctx-size", str(args.ctx_size), "--parallel", "1",
            "--threads", str(args.threads), "--n-gpu-layers", "0", "--no-warmup",
            *args.load_flags,
        ], server_log))
        wait_for(lambda: healthy(url), server, server_log)
        request, first, timings, text_sha = generate(url, args.tokens)
        return {
            "layout": mode,
            "trial": trial,
            "preparation_s": round(server_start - started, 3),
            "server_to_request_s": round(request - server_start, 3),
            "request_to_first_text_s": round(first - request, 3),
            "launch_to_first_text_s": round(first - started, 3),
            "generated_tokens": timings["predicted_n"],
            "generated_text_sha256": text_sha,
            "decode_tokens_per_s": round(timings["predicted_per_second"], 2),
            "server_peak_rss_mib": round(rss_kib(server) / 1024, 1),
            "mount_peak_rss_mib": round(rss_kib(filesystem) / 1024, 1) if filesystem else None,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server", type=lambda value: Path(value).resolve())
    parser.add_argument("inputs", type=lambda value: Path(value).resolve())
    parser.add_argument("--logs", type=Path, default=Path("inference-logs"))
    parser.add_argument("--port", type=int, default=19876)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--ctx-size", type=int, default=1024)
    parser.add_argument("--layouts", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--cache-chunks", type=int, default=16)
    parser.add_argument("--no-repack", action="store_true", help="Disable CPU weight repacking")
    args = parser.parse_args()
    if min(args.threads, args.trials, args.tokens, args.ctx_size) < 1:
        parser.error("Threads, trials, tokens, and context size must be positive.")
    if not 0 <= args.cache_chunks <= 256:
        parser.error("--cache-chunks must be between 0 and 256.")
    help_text = subprocess.check_output([str(args.server), "--help"], stderr=subprocess.STDOUT)
    args.load_flags = ["--load-mode", "mmap"] if b"--load-mode" in help_text else ["--mmap"]
    if args.no_repack:
        args.load_flags.append("--no-repack")
    args.logs.mkdir(parents=True, exist_ok=True)
    for trial in range(args.trials):
        rotation = trial % len(args.layouts)
        for mode in args.layouts[rotation:] + args.layouts[:rotation]:
            with tempfile.TemporaryDirectory(dir=args.inputs.parent, prefix="gguf-inference-") as stage:
                print(json.dumps(run_case(args, mode, trial + 1, Path(stage))), flush=True)


if __name__ == "__main__":
    main()
