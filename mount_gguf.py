#!/usr/bin/env python3
"""Expose an indexed GGUF archive as a read-only, mmap-capable Linux file."""

import argparse
import errno
import functools
import os
import stat
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import pyfuse3
import trio

from model_archive import WEIGHTS, ChunkIndex


MODEL_INODE = pyfuse3.ROOT_INODE + 1
NAME = WEIGHTS.encode()


class ModelFS(pyfuse3.Operations):
    def __init__(self, archive, cache_chunks):
        super().__init__()
        self.index = ChunkIndex(archive)
        self.size = self.index.ends[-1]
        self.chunk = functools.lru_cache(maxsize=cache_chunks)(
            lambda number: archive.read(self.index.entries[number])
        )

    async def getattr(self, inode, ctx=None):
        attr = pyfuse3.EntryAttributes()
        attr.st_ino = inode
        attr.st_uid = os.getuid()
        attr.st_gid = os.getgid()
        attr.st_blksize = 4096
        attr.entry_timeout = attr.attr_timeout = 60
        if inode == pyfuse3.ROOT_INODE:
            attr.st_mode = stat.S_IFDIR | 0o555
            attr.st_nlink = 2
        elif inode == MODEL_INODE:
            attr.st_mode = stat.S_IFREG | 0o444
            attr.st_nlink = 1
            attr.st_size = self.size
            attr.st_blocks = (self.size + 511) // 512
        else:
            raise pyfuse3.FUSEError(errno.ENOENT)
        return attr

    async def lookup(self, parent_inode, name, ctx=None):
        if parent_inode != pyfuse3.ROOT_INODE:
            raise pyfuse3.FUSEError(errno.ENOTDIR)
        if name == NAME:
            return await self.getattr(MODEL_INODE)
        if name in (b".", b".."):
            return await self.getattr(pyfuse3.ROOT_INODE)
        raise pyfuse3.FUSEError(errno.ENOENT)

    async def opendir(self, inode, ctx):
        if inode != pyfuse3.ROOT_INODE:
            raise pyfuse3.FUSEError(errno.ENOTDIR)
        return inode

    async def readdir(self, fh, start_id, token):
        if start_id == 0:
            pyfuse3.readdir_reply(token, NAME, await self.getattr(MODEL_INODE), 1)

    async def open(self, inode, flags, ctx):
        if inode != MODEL_INODE:
            raise pyfuse3.FUSEError(errno.ENOENT)
        if flags & (os.O_ACCMODE | os.O_TRUNC):
            raise pyfuse3.FUSEError(errno.EROFS)
        return pyfuse3.FileInfo(fh=inode, keep_cache=True)

    async def read(self, fh, offset, length):
        length = min(length, max(0, self.size - offset))
        if not length:
            return b""
        try:
            return b"".join(
                self.chunk(number)[start:end]
                for number, start, end in self.index.ranges(offset, length)
            )
        except (BadZipFile, OSError, ValueError) as exc:
            raise pyfuse3.FUSEError(errno.EIO) from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("mountpoint", type=Path)
    parser.add_argument("--cache-chunks", type=int, default=16)
    args = parser.parse_args()
    if not 0 <= args.cache_chunks <= 256:
        parser.error("--cache-chunks must be between 0 and 256.")
    with ZipFile(args.archive) as archive:
        filesystem = ModelFS(archive, args.cache_chunks)
        options = set(pyfuse3.default_options) | {"fsname=gguf-zip", "ro", "default_permissions"}
        pyfuse3.init(filesystem, str(args.mountpoint), options)
        try:
            trio.run(pyfuse3.main)
        finally:
            pyfuse3.close(unmount=True)


if __name__ == "__main__":
    main()
