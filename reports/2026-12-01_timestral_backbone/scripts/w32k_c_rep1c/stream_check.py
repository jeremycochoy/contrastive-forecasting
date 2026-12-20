"""cf#513, 2026-12-20: check 4 of run_w32k_c_rep1c_elisa_brief.md, on elisa. The stream of train.py with no --data-root reads
GiftEvalPretrain from the Hub by HTTP byte range (data.fetch), at the revision of the package index (index["revision"], the
argument of open_pools). This tool prints that revision, the URL that data.fetch builds for one file of the index (no token in
it), then times one range read of 16 MB and 8 parallel range reads of 16 MB with data.fetch (the trainer reads 16 MB chunks).
    HF_TOKEN=... python3 stream_check.py <code folder>
"""
import gzip
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, sys.argv[1])
import data  # noqa: E402
from huggingface_hub import hf_hub_url  # noqa: E402

index = json.load(gzip.open(data.INDEX))
rev = index["revision"]
print(f"index {os.path.basename(data.INDEX)}: revision {rev}")
print(f"the revision of the local copy of run C (cf-513an, copy_gift_cf-513an.log, check_local_copy PASS): 6830b624de7ed2b3d3e5b85bb6959d81dcc5d874")
print("same revision: " + ("PASS" if rev == "6830b624de7ed2b3d3e5b85bb6959d81dcc5d874" else "FAIL"))
files = sorted({(f[0], f[1]) for s in index["sources"].values() for f in s["files"] if len(f) > 1 and isinstance(f[1], int)},
               key=lambda f: -f[1])
path = files[0][0]
print(f"the URL of data.fetch for {path}: {hf_hub_url(data.HF_REPO, path, repo_type='dataset', revision=rev)}")
print(f"Hub token in the environment: {'yes' if os.environ.get('HF_TOKEN') else 'no'}")
MB = 16 * 2 ** 20
t = time.time()
one = data.fetch(path, 0, MB, rev, None)
dt = time.time() - t
print(f"one range read of 16 MB: {len(one) / dt / 1e6:.1f} MB/s ({dt:.1f} s)")
t = time.time()
with ThreadPoolExecutor(8) as ex:
    got = list(ex.map(lambda i: len(data.fetch(path, (i + 1) * MB, (i + 2) * MB, rev, None)), range(8)))
dt = time.time() - t
print(f"8 parallel range reads of 16 MB: {sum(got) / 1e6:.0f} MB in {dt:.1f} s = {sum(got) / dt / 1e6:.1f} MB/s")
