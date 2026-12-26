"""The check of a local copy of GiftEvalPretrain (README.md, "A local copy of GiftEvalPretrain") against the package index
and against the Hub, for the second stage of cf#513.

  1. Each file of the index is in the folder, and it holds each record batch that the index reads.
  2. Each file has the size of the Hub at the revision of the index.
  3. With --sha256: the sha256 of each file is the sha256 of the Hub (the LFS metadata).
    python3 check_local_copy.py <folder> <gift_pretrain_index.json.gz> [--sha256] [--workers 12]
v2 (cf#513, 2026-12-23, cf-513bj with a slow disk): --first <file of top folder names>: the sha256 of the files of these folders
first (the plain HTTP part of the copy), with the line "3a." for them, then the other files. A progress line each 200 files.
    python3 check_local_copy_v2.py <folder> <index> --sha256 [--workers 3] [--first <file>]
It prints no file name of a file that passes. Exit code 0 when each check passes, else 1. HF_TOKEN comes from the
environment.
"""
import argparse
import gzip
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

from huggingface_hub import HfApi

REPO = "Salesforce/GiftEvalPretrain"


def needed(index):
    """{path: the last byte that the index reads, exclusive}."""
    end = {}
    for source in index["sources"].values():
        for f, offset, size, *_ in source["batches"]:
            path = source["files"][f][0]
            end[path] = max(end.get(path, 0), offset + size)
    return end


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder")
    p.add_argument("index")
    p.add_argument("--sha256", action="store_true")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--first", default="")
    a = p.parse_args()
    with gzip.open(a.index, "rt") as f:
        index = json.load(f)
    need = needed(index)
    size = {n: os.path.getsize(os.path.join(a.folder, n)) for n in need if os.path.isfile(os.path.join(a.folder, n))}
    missing = sorted(set(need) - set(size))
    short = sorted(n for n in size if size[n] < need[n])
    print(f"index: revision {index['revision']}, {len(index['sources'])} sources, {len(need)} files, "
          f"{sum(len(s['batches']) for s in index['sources'].values())} record batches")
    print(f"1. files of the index in the folder: {len(size)} of {len(need)} ({sum(size.values()) / 1e9:.1f} GB). "
          f"Missing: {missing[:5] or 'none'}. Shorter than the index needs: {short[:5] or 'none'}")
    hub = {f.path: f for f in HfApi().list_repo_tree(REPO, repo_type="dataset", revision=index["revision"], recursive=True)
           if hasattr(f, "size")}
    other = sorted(n for n in size if n not in hub or hub[n].size != size[n])
    print(f"2. files with the size of the Hub: {len(size) - len(other)} of {len(size)}. Other: {other[:5] or 'none'}")
    bad = []
    if a.sha256:
        first = set(open(a.first).read().split()) if a.first else set()
        names = sorted(n for n in size if n.split("/")[0] in first) + sorted(n for n in size if n.split("/")[0] not in first)
        n_first, start, done = sum(1 for n in size if n.split("/")[0] in first), time.time(), 0
        with ProcessPoolExecutor(a.workers) as pool:
            for n, h in zip(names, pool.map(sha256, [os.path.join(a.folder, n) for n in names])):
                if hub[n].lfs is None or h != hub[n].lfs.sha256:
                    bad.append(n)
                done += 1
                if done == n_first:
                    print(f"3a. files of the --first folders with the sha256 of the Hub: {n_first - len(bad)} of {n_first}. "
                          f"Other: {bad[:5] or 'none'}. {(time.time() - start) / 60:.1f} min", flush=True)
                if done % 200 == 0:
                    print(f"progress: {done} of {len(names)} files, {len(bad)} other, {(time.time() - start) / 60:.1f} min", flush=True)
        took = time.time() - start
        print(f"3. files with the sha256 of the Hub: {len(names) - len(bad)} of {len(names)}. Other: {bad[:5] or 'none'}. "
              f"{took / 60:.1f} min, {sum(size.values()) / took / 1e6:.0f} MB/s with {a.workers} workers")
    ok = not (missing or short or other or bad)
    print("local copy: " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
