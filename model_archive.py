#!/usr/bin/env python3
"""Package and benchmark GGUF files with Python 3.14+."""

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
import time
from bisect import bisect_right
from itertools import accumulate
from pathlib import Path
from zipfile import BadZipFile, ZIP_DEFLATED, ZIP_ZSTANDARD, ZipFile


MIB = 1024 * 1024
BLOCK = 4 * MIB
WEIGHTS = "model.gguf"


def pack(source, archive, chunk_size=None):
    with source.open("rb") as model, archive.open("xb") as output:
        if chunk_size is None:
            with ZipFile(output, "w", ZIP_DEFLATED, compresslevel=6) as bundle:
                with bundle.open(WEIGHTS, "w", force_zip64=True) as member:
                    shutil.copyfileobj(model, member, BLOCK)
            return

        with ZipFile(output, "w", ZIP_ZSTANDARD, compresslevel=3) as bundle:
            for number, block in enumerate(iter(lambda: model.read(chunk_size), b"")):
                bundle.writestr(f"chunks/{number:08}.bin", block)


class ChunkIndex:
    def __init__(self, archive):
        self.archive = archive
        self.entries = sorted(archive.infolist(), key=lambda entry: entry.filename)
        if not self.entries or any(
            entry.filename != f"chunks/{number:08}.bin" or entry.file_size == 0
            for number, entry in enumerate(self.entries)
        ):
            raise ValueError("Expected a nonempty archive of numbered model chunks.")
        self.ends = list(accumulate(entry.file_size for entry in self.entries))

    def ranges(self, offset, length):
        if offset < 0 or length < 0 or offset + length > self.ends[-1]:
            raise ValueError("Requested range is outside the model.")
        if not length:
            return
        stop = offset + length
        first_chunk = bisect_right(self.ends, offset)
        last_chunk = bisect_right(self.ends, stop - 1)
        for number in range(first_chunk, last_chunk + 1):
            start = self.ends[number - 1] if number else 0
            read_start = max(offset, start)
            read_end = min(stop, self.ends[number])
            yield number, read_start - start, read_end - start

    def read(self, offset, length):
        for number, start, end in self.ranges(offset, length):
            with self.archive.open(self.entries[number]) as member:
                member.seek(start)
                yield member.read(end - start)

    def blocks(self):
        for entry in self.entries:
            with self.archive.open(entry) as member:
                yield from iter(lambda: member.read(BLOCK), b"")


def digest(blocks):
    checksum = hashlib.sha256()
    for block in blocks:
        checksum.update(block)
    return checksum.hexdigest()


def measure(action):
    start = time.perf_counter()
    value = action()
    return value, round(time.perf_counter() - start, 6)


def file_digest(path):
    with path.open("rb") as stream:
        return digest(iter(lambda: stream.read(BLOCK), b""))


def range_digest(path, mode, offset, length):
    with path.open("rb") as stream:
        if mode == "plain":
            stream.seek(offset)
            return digest([stream.read(length)])
        with ZipFile(stream) as archive:
            if mode == "indexed":
                return digest(ChunkIndex(archive).read(offset, length))
            with archive.open(WEIGHTS) as member:
                member.seek(offset)
                return digest([member.read(length)])


def archive_digest(path, mode):
    with ZipFile(path) as archive:
        if mode == "indexed":
            return digest(ChunkIndex(archive).blocks())
        with archive.open(WEIGHTS) as member:
            return digest(iter(lambda: member.read(BLOCK), b""))


def benchmark(model, scratch, chunk_size):
    size = model.stat().st_size
    length = min(MIB, size)
    offsets = {"start": 0, "middle": (size - length) // 2, "end": size - length}
    baseline, baseline_seconds = measure(lambda: file_digest(model))
    expected_ranges = {
        label: measure(lambda: range_digest(model, "plain", offset, length))
        for label, offset in offsets.items()
    }
    results = {
        "model_bytes": size,
        "model_sha256": baseline,
        "chunk_bytes": chunk_size,
        "probe_bytes": length,
        "plain": {
            "bytes": size,
            "full_read_and_verify_seconds": baseline_seconds,
            "range_read_and_verify_seconds": {
                label: seconds for label, (_, seconds) in expected_ranges.items()
            },
        },
    }

    with tempfile.TemporaryDirectory(dir=scratch, prefix="gguf-bench-") as directory:
        for mode, chunk in (("zip", None), ("indexed", chunk_size)):
            archive = Path(directory) / f"{mode}.zip"
            _, pack_seconds = measure(lambda: pack(model, archive, chunk))
            full_digest, full_seconds = measure(lambda: archive_digest(archive, mode))
            if full_digest != baseline:
                raise ValueError(f"{mode}: model SHA-256 mismatch.")
            probes = {}
            for label, offset in offsets.items():
                probe_digest, seconds = measure(lambda: range_digest(archive, mode, offset, length))
                if probe_digest != expected_ranges[label][0]:
                    raise ValueError(f"{mode}: {label} probe SHA-256 mismatch.")
                probes[label] = seconds
            results[mode] = {
                "bytes": archive.stat().st_size,
                "pack_seconds": pack_seconds,
                "full_read_and_verify_seconds": full_seconds,
                "range_read_and_verify_seconds": probes,
            }
            archive.unlink()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    benchmark_parser = commands.add_parser("bench", help="Compare plain, ZIP, and chunked ZIP")
    benchmark_parser.add_argument("model", type=Path)
    benchmark_parser.add_argument("--scratch", type=Path, default=Path.cwd())
    pack_parser = commands.add_parser("pack", help="Create an indexed ZIP with Zstandard chunks")
    pack_parser.add_argument("model", type=Path)
    pack_parser.add_argument("archive", type=Path)
    for command in (benchmark_parser, pack_parser):
        command.add_argument("--chunk-mib", type=int, default=4)
    read_parser = commands.add_parser("read", help="Write a byte range from an indexed ZIP to stdout")
    read_parser.add_argument("archive", type=Path)
    read_parser.add_argument("offset", type=int)
    read_parser.add_argument("length", type=int)
    args = parser.parse_args()

    try:
        if args.command == "read":
            with ZipFile(args.archive) as archive:
                for block in ChunkIndex(archive).read(args.offset, args.length):
                    sys.stdout.buffer.write(block)
            return
        with args.model.open("rb") as model:
            if model.read(4) != b"GGUF":
                parser.error("Model must have a GGUF header.")
        if not 1 <= args.chunk_mib <= 64:
            parser.error("--chunk-mib must be between 1 and 64.")
        chunk_size = args.chunk_mib * MIB
        if args.command == "pack":
            pack(args.model, args.archive, chunk_size)
        else:
            print(json.dumps(benchmark(args.model, args.scratch, chunk_size), indent=2))
    except (BadZipFile, OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
