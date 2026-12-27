"""The data of each training step: the real rows of GiftEvalPretrain, the synthetic rows, the
crossfade rows.

A step batch is x [B, window, C] float32, with the frequency id and the seasonality id of each row
([B] int64). A row holds C channels: C windows of the stream (the labels are those of the first
window), or C synthetic series. The rows of a step come from one of 3 mixes, in this order:

- "timestral" (the default, the mix of the Timestral trainings): the real rows, the forked ARMA
  rows, the composite rows, then the crossfade rows. Each crossfade row blends 2 rows of the
  other kinds of its step.
- "paper" (the data of the paper runs, dark green): the real rows, the forked ARMA rows, then
  the crossfade triplets (A, B, C) of the real rows.
- "real": the real rows only.

When the synthetic rows fill the batch, a step has 0 real rows: the stream does not start, and the
run reads nothing from the Hub.

The real rows are windows of Salesforce/GiftEvalPretrain, 1,024 values by default. The stream reads the
record batches of the dataset by HTTP byte range and keeps a bounded part of them in memory. Its
draws copy the pretraining sampler of Moirai 1.0 (uni2ts):

1. The stream draws a family of sources in proportion to its uni2ts slots, ceil(rows * weight).
   Each source is a family. The ERA5 years are one family, and so are the CMIP6 years.
2. It draws a row uniformly (ERA5, CMIP6) or in proportion to the length of the row.
3. For each field (the target, the covariates) of D variates, n ~ U{1 .. min(D, 128 D / D_all)}
   different variates give one window each. All the windows of a row start at the same value.

NaN marks each value of a row that is not observed: the left padding of a series shorter than the
window, and each missing value (a value that is not finite). These are the rules of Timestral
(#518). The rules before #518 (`legacy_rows`) put zeros on the left and the forward fill in place
of the later missing values. `batches` gives the rows of the rules of its `missing` argument.

The same arguments give the same batches. The stream seed is [seed, position], and position is
the count of real windows that the run read before (0 at a new run). Thus a resumed run reads new
rows. The synthetic rows of "timestral" use the seed [seed + 10,000, position]. A run with 0 real
rows reads no window: its position is the count of the synthetic rows that it made before, thus a
resumed run also makes new rows. The synthetic rows of "paper" use the seed seed + 10,000, also
after a resume.
"""
import bisect
import collections
import ctypes
import functools
import gzip
import json
import math
import os
import queue
import struct
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import parse_qs, urlparse

import numpy as np
import pyarrow as pa
import torch
from gluonts.time_feature import get_seasonality
from huggingface_hub import hf_hub_url
from huggingface_hub.utils import build_hf_headers, get_session
from pandas.tseries.frequencies import to_offset
from scipy.signal import lfilter, lfiltic

WINDOW = 1024  # the values of a row, the default of --window

# ----------------------------------------------------------------------------- the vocabulary

# The frequency vocabulary v2. It keeps the 10 classes of v1 at their ids, and adds the other
# frequencies of GiftEvalPretrain and of the 97 GIFT-Eval configurations. Id 0 is "unknown".
FREQ_NAMES = ["unknown", "10s", "1min", "5min", "10min", "15min", "30min", "1h", "1d", "1w",
              "4s", "6h", "1M", "1Q", "1Y"]
# The seasonality ids: 0 for no period (a period of 1 value or less), 1 to 8 for a period up to
# 4, 8, 16 ... 512 values, and 9 for a longer period.
SEASONALITY_BOUNDS = (4, 8, 16, 32, 64, 128, 256, 512)
N_SEASONALITIES = 10
OFFSET_UNITS = {"Second": "s", "Minute": "min", "Hour": "h", "Day": "d", "Week": "w",
                "MonthEnd": "M", "MonthBegin": "M", "QuarterEnd": "Q", "QuarterBegin": "Q",
                "YearEnd": "Y", "YearBegin": "Y"}


def freq_labels(freq):
    """(frequency id, seasonality id) of a pandas frequency string, for example "5T", "H",
    "W-SUN" or "A-DEC". The seasonality is the GluonTS seasonality of the frequency."""
    with warnings.catch_warnings():  # pandas deprecates "H", "T" and "A-DEC"
        warnings.simplefilter("ignore")
        offset = to_offset(str(freq))
        period = get_seasonality(freq)
    unit = OFFSET_UNITS.get(type(offset).__name__)
    name = f"{offset.n}{unit}" if unit else None
    freq_id = FREQ_NAMES.index(name) if name in FREQ_NAMES else 0
    return freq_id, 0 if period <= 1 else 1 + bisect.bisect_left(SEASONALITY_BOUNDS, period)


# ----------------------------------------------------------------------------- the stream

HF_REPO = "Salesforce/GiftEvalPretrain"
# The byte offsets of each record batch of the dataset, at one revision of the dataset. The tool
# scripts/build_gift_pretrain_index.py of the old code made the file (commit 6784692c).
INDEX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gift_pretrain_index.json.gz")
FIELDS = ("target", "past_feat_dynamic_real")  # each variate of the 2 fields is a series
MAX_DIM = 128  # uni2ts SampleDimension(max_dim=128)
FAMILY_PREFIXES = ("era5_", "cmip6_")
RESIDENT_BYTES = 96 * 2 ** 20  # the stream reads a smaller family one time and keeps it
CHUNK_BYTES = 16 * 2 ** 20  # it reads a larger family in runs of rows (chunks) of this size
POOL_BYTES = 48 * 2 ** 20  # and keeps approximately this quantity of chunks
BLOCK_USE = 0.25  # a kept chunk serves this share of the windows of its values
HEADER_BYTES = 64 * 1024  # the first read of a record batch header
SHUFFLE_WINDOWS = 4096
FETCH_TRIES = 20  # 19 waits of 1, 2, 4 ... up to 300 s: a Hub outage of 1 hour costs no run
FETCH_WAIT_CAP = 300.0
LOAD_RETRIES = 3  # the stream reads a failed chunk or file again, up to this count
CDN_MARGIN = 300.0  # the reads use a signed CDN address until 5 minutes before it expires
CDN_ADDRESSES = {}  # (path, revision): (address, headers, the end of its use), for all the threads
CDN_LOCKS = {}  # (path, revision): the lock of the address of the file


def log(message):
    print(f"[data] {message}", flush=True)


def hub_address(path, revision):
    """One read of 1 byte from the Hub address of a file: (the address of the range reads, their
    headers, the end of its use). The Hub sends a file to a signed CDN address that expires after
    1 hour. The reads use it until CDN_MARGIN before it expires. A file that the Hub sends itself
    keeps the Hub address and the token."""
    hub = hf_hub_url(HF_REPO, path, repo_type="dataset", revision=revision)
    headers = build_hf_headers()  # the token of HF_TOKEN, else of `huggingface-cli login`
    r = get_session().get(hub, headers={**headers, "Range": "bytes=0-0"}, timeout=120)
    r.raise_for_status()
    expires = parse_qs(urlparse(r.url).query).get("Expires")
    return (r.url, {}, float(expires[0]) - CDN_MARGIN) if expires else (hub, headers, math.inf)


def read_address(path, revision):
    """The kept address of a file (hub_address), or a new one when it is near its end. The Hub
    counts each request to its own address (3,000 in 5 minutes with no token), and it does not
    count the reads of a CDN address. The lock of the file lets one thread ask the Hub, and the
    other threads that read the file then use the same address."""
    key = (path, revision)
    with CDN_LOCKS.setdefault(key, threading.Lock()):
        kept = CDN_ADDRESSES.get(key)
        if kept is None or time.time() >= kept[2]:
            kept = CDN_ADDRESSES[key] = hub_address(path, revision)
    return kept


def forget_address(path, revision, used):
    """A read of the address `used` failed: forget it, but not a newer address of another thread."""
    key = (path, revision)
    with CDN_LOCKS.setdefault(key, threading.Lock()):
        if CDN_ADDRESSES.get(key) is used:
            del CDN_ADDRESSES[key]


def fetch(path, start, end, revision, root):
    """The bytes [start, end) of a file of the dataset: from the folder `root`, or from the Hub by
    an HTTP range request to the address of read_address. A failed request forgets that address,
    and starts again after 1, 2, 4 ... up to 300 s."""
    if root is not None:
        with open(os.path.join(root, path), "rb") as f:
            f.seek(start)
            return f.read(end - start)
    for attempt in range(FETCH_TRIES):
        kept = None
        try:
            kept = read_address(path, revision)
            r = get_session().get(kept[0], headers={**kept[1], "Range": f"bytes={start}-{end - 1}"}, timeout=120)
            r.raise_for_status()
            if r.status_code == 206 and len(r.content) == end - start:
                return r.content
            error = RuntimeError(f"HTTP {r.status_code}, {len(r.content)} bytes")
        except Exception as e:  # a network error, or an expired address: read the same range again
            error = e
        if kept is not None:
            forget_address(path, revision, kept)
        log(f"range read {path} [{start}, {end}) failed, try {attempt + 1}/{FETCH_TRIES}: "
            f"{str(error)[:300]}")
        if attempt + 1 < FETCH_TRIES:
            time.sleep(min(FETCH_WAIT_CAP, 2.0 ** attempt))
    raise error


def with_retries(future, again, what):
    """The result of `future`. When the load fails, `again()` starts it again (a new future)."""
    for attempt in range(LOAD_RETRIES + 1):
        try:
            return future.result()
        except Exception as e:
            if attempt == LOAD_RETRIES:
                raise
            log(f"{what} failed, retry {attempt + 1}/{LOAD_RETRIES}: {str(e)[:300]}")
            future = again()


def load_index(path=None):
    with gzip.open(path or INDEX, "rt") as f:
        return json.load(f)


def families(index):
    """The families of sources, in name order. A family has the uni2ts draw slots of its sources,
    and a reference for each of its record batches (in source order)."""
    members = collections.defaultdict(list)
    for name in sorted(index["sources"]):
        family = next((p[:-1] for p in FAMILY_PREFIXES if name.startswith(p)), name)
        members[family].append(name)
    out = []
    for _, names in sorted(members.items()):
        sources = [index["sources"][n] for n in names]
        refs = [{"path": s["files"][b[0]][0], "schema_bytes": s["files"][b[0]][1],
                 "offset": b[1], "bytes": b[2], "rows": b[3]}
                for s in sources for b in s["batches"]]
        first = sources[0]
        out.append({"freq": first["freq"], "uniform": first["uniform"],
                    "dims": (first["target_dim"], first["cov_dim"]),
                    "slots": sum(math.ceil(s["rows"] * s["weight"]) for s in sources),
                    "refs": refs, "bytes": sum(r["bytes"] for r in refs)})
    return out


class Block:
    """The rows of a record batch, or of a run of its rows. For each field: (values, starts,
    ends), and variate j of row r is values[starts[r, j]:ends[r, j]]."""

    def __init__(self, fields, uniform):
        self.fields = fields
        _, starts, ends = fields[0]
        lengths = (ends[:, 0] - starts[:, 0]).astype(np.float64)
        self.rows = len(lengths)
        self.cdf = None if uniform else np.cumsum(lengths)
        self.weight = float(self.rows if uniform else self.cdf[-1])

    def pick_row(self, rng):
        """A row: uniform, or in proportion to its length."""
        if self.cdf is None:
            return int(rng.integers(self.rows))
        u = rng.random() * self.cdf[-1]
        return min(int(np.searchsorted(self.cdf, u, side="right")), self.rows - 1)


def field_arrays(column):
    """(values, starts, ends) of a list<float> column, or of a fixed_size_list<list<float>>[D]
    column (D variates in each row)."""
    inner, d = column, 1
    if pa.types.is_fixed_size_list(column.type):
        inner, d = column.values, column.type.list_size
    offsets = inner.offsets.to_numpy()  # they index inner.values: an IPC array has no slice
    values = inner.values.to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
    return (values, offsets[:-1].reshape(-1, d).astype(np.int64),
            offsets[1:].reshape(-1, d).astype(np.int64))


# A chunk is a part of a record batch. pyarrow cannot read a part of a record batch, so the 3
# functions below read the layout of a record batch from its header and from the schema.

def record_batch_header(meta):
    """(nodes, buffers) of the header of a RecordBatch message, a flatbuffer (format/Message.fbs
    of Arrow). A node is (length, null count). A buffer is (offset in the body, length)."""
    def fields(table):  # the offsets of the fields of a table, from its vtable
        vtable = table - struct.unpack_from("<i", meta, table)[0]
        n = (struct.unpack_from("<H", meta, vtable)[0] - 4) // 2
        return struct.unpack_from(f"<{n}H", meta, vtable + 4)

    def target(table, i):  # the table or the vector that field i of a table points to
        at = table + fields(table)[i]
        return at + struct.unpack_from("<I", meta, at)[0]

    def pairs(vector):  # a vector of structs of 2 int64
        n = struct.unpack_from("<I", meta, vector)[0]
        return [struct.unpack_from("<qq", meta, vector + 4 + 16 * i) for i in range(n)]

    batch = target(struct.unpack_from("<I", meta, 0)[0], 2)  # Message.header
    return pairs(target(batch, 1)), pairs(target(batch, 2))  # RecordBatch.nodes, .buffers


def type_layout(t):
    """(nodes, buffers) of an Arrow type in a record batch, depth first."""
    if pa.types.is_fixed_size_list(t):
        n, b = type_layout(t.value_type)
        return 1 + n, 1 + b
    if pa.types.is_list(t) or pa.types.is_large_list(t):
        n, b = type_layout(t.value_type)
        return 1 + n, 2 + b
    if pa.types.is_string(t) or pa.types.is_binary(t):
        return 1, 3
    return 1, 2


def float_columns(schema):
    """For each float field: (variates per row, node of the floats, buffer of the row offsets,
    buffer of the validity bits of the floats). The float values come after their validity bits."""
    starts, node, buf = {}, 0, 0
    for field in schema:
        starts[field.name] = node, buf
        n, b = type_layout(field.type)
        node, buf = node + n, buf + b
    out = []
    for name in FIELDS:
        if name in starts:
            node, buf = starts[name]
            t = schema.field(name).type
            out.append((t.list_size, node + 2, buf + 2, buf + 3) if pa.types.is_fixed_size_list(t)
                       else (1, node + 1, buf + 1, buf + 2))
    return out


class Loader:
    """Reads the record batches of the index, from the Hub or from a local copy at `root`: the
    whole files of a small family, and runs of rows of one record batch of a large family. It
    keeps the float columns of each schema and each record batch header that it read."""

    def __init__(self, revision, root):
        self.revision, self.root = revision, root
        self.columns, self.headers = {}, {}

    def read(self, path, start, end):
        return fetch(path, start, end, self.revision, self.root)

    def whole_file(self, refs, uniform):
        """A Block for each record batch of one file, from one read."""
        end = max(r["offset"] + r["bytes"] for r in refs)
        stream = pa.ipc.open_stream(self.read(refs[0]["path"], 0, end))
        return [Block([field_arrays(batch.column(n)) for n in FIELDS if n in batch.schema.names],
                      uniform) for batch in stream]

    def float_columns(self, ref):
        path = ref["path"]
        if path not in self.columns:
            schema = self.read(path, 0, ref["schema_bytes"])
            self.columns[path] = float_columns(pa.ipc.read_schema(pa.py_buffer(schema)))
        return self.columns[path]

    def header(self, ref):
        """(nodes, buffers, offset of the body) of one record batch, read one time. A message is
        a marker 0xFFFFFFFF, the length of its header, its header, then its body."""
        key = ref["path"], ref["offset"]
        if key not in self.headers:
            at = ref["offset"]
            head = self.read(ref["path"], at, at + min(ref["bytes"], HEADER_BYTES))
            size = 8 + struct.unpack_from("<i", head, 4)[0]
            if size > len(head):
                head = self.read(ref["path"], at, at + size)
            self.headers[key] = (*record_batch_header(head[8:size]), at + size)
        return self.headers[key]

    def chunk(self, ref, uniform):
        """A Block of the rows [rows_from, rows_to) of one record batch, without the rest of the
        batch. Each float field takes 2 reads (the row offsets, the values), and a third read
        (the validity bits) when the field has nulls."""
        nodes, buffers, body = self.header(ref)
        path, fields = ref["path"], []
        for d, node, offsets_buf, valid_buf in self.float_columns(ref):
            at = body + buffers[offsets_buf][0]
            offsets = np.frombuffer(self.read(path, at + 4 * ref["rows_from"] * d,
                                              at + 4 * ref["rows_to"] * d + 4), "<i4")
            offsets = offsets.astype(np.int64)
            v0, v1 = int(offsets[0]), int(offsets[-1])
            values = np.zeros(0, "<f4")
            if v1 > v0:
                at = body + buffers[valid_buf + 1][0]
                values = np.frombuffer(self.read(path, at + 4 * v0, at + 4 * v1), "<f4")
            if nodes[node][1] > 0 and v1 > v0:  # a null value becomes NaN
                at = body + buffers[valid_buf][0]
                raw = self.read(path, at + v0 // 8, at + (v0 + len(values) + 7) // 8)
                bits = np.unpackbits(np.frombuffer(raw, np.uint8), bitorder="little")
                values = values.copy()
                values[~bits[v0 % 8:v0 % 8 + len(values)].astype(bool)] = np.nan
            fields.append((values, (offsets[:-1] - v0).reshape(-1, d),
                           (offsets[1:] - v0).reshape(-1, d)))
        return Block(fields, uniform)


class ResidentPool:
    """Each record batch of a small family, read one time. A draw picks a record batch in
    proportion to its rows (a uniform family) or to its values."""

    def __init__(self, jobs):
        self.jobs, self.blocks = jobs, None  # a (future, again) pair for each file

    def pick(self, rng):
        if self.blocks is None:  # at the first draw, so that all the families read together
            self.blocks = [b for future, again in self.jobs
                           for b in with_retries(future, again, "a source file")]
            self.cdf = np.cumsum([b.weight for b in self.blocks])
        u = rng.random() * self.cdf[-1]
        i = int(np.searchsorted(self.cdf, u, side="right"))
        return self.blocks[min(i, len(self.blocks) - 1)], None

    def charge(self, slot, n):
        pass


class StreamingPool:
    """Some chunks of a large family. A draw picks a kept chunk uniformly. A chunk serves
    BLOCK_USE of the windows of its values, then the next chunk replaces it. The pool draws the
    next chunks uniformly with its own generator, and the threads read them before the pool needs
    them. Thus the draws do not change with the speed of the network."""

    def __init__(self, refs, load, executor, rng, slots, window=WINDOW):
        self.refs, self.load, self.executor, self.rng, self.window = refs, load, executor, rng, window
        self.pending = collections.deque(self.submit() for _ in range(slots + 1))
        self.n_slots, self.slots = slots, None

    def submit(self):
        return self.executor.submit(self.load, self.refs[int(self.rng.integers(len(self.refs)))])

    def take(self):
        block = with_retries(self.pending.popleft(), self.submit, "a chunk")
        values = sum(len(v) for v, _, _ in block.fields)
        return [block, max(1, int(round(BLOCK_USE * values / self.window)))]

    def pick(self, rng):
        if self.slots is None:
            self.slots = [self.take() for _ in range(self.n_slots)]
        i = int(rng.integers(len(self.slots)))
        if self.slots[i][1] <= 0:
            self.pending.append(self.submit())
            self.slots[i] = self.take()
        return self.slots[i][0], i

    def charge(self, slot, n):
        self.slots[slot][1] -= n


def chunk_refs(refs):
    """The record batches cut into runs of rows of about CHUNK_BYTES. The cut comes from the
    index only, so the pool can draw each run uniformly."""
    out = []
    for ref in refs:
        n = max(1, min(ref["rows"], round(ref["bytes"] / CHUNK_BYTES)))
        edges = np.linspace(0, ref["rows"], n + 1).round().astype(int)
        out += [dict(ref, rows_from=int(a), rows_to=int(b))
                for a, b in zip(edges[:-1], edges[1:]) if b > a]
    return out


def open_pools(fams, revision, root, rng, window=WINDOW):
    """A pool for each family. The threads start to read all the pools at once. A chunk serves BLOCK_USE of the
    windows of `window` values that its values hold."""
    loader, executor = Loader(revision, root), ThreadPoolExecutor(8)
    pools = []
    for family in fams:
        uniform = family["uniform"]
        if family["bytes"] <= RESIDENT_BYTES:
            files = collections.defaultdict(list)
            for ref in family["refs"]:
                files[ref["path"]].append(ref)
            jobs = []
            for _, refs in sorted(files.items()):
                again = functools.partial(executor.submit, loader.whole_file, refs, uniform)
                jobs.append((again(), again))
            pools.append(ResidentPool(jobs))
        else:
            refs = chunk_refs(family["refs"])
            slots = max(1, int(POOL_BYTES * len(refs) // family["bytes"]))
            own = np.random.default_rng(rng.integers(2 ** 62))
            load = functools.partial(loader.chunk, uniform=uniform)
            pools.append(StreamingPool(refs, load, executor, own, slots, window))
    return pools


def cut_window(series, start, window=WINDOW):
    """series[start:start + window], with NaN on the left to `window` values. Each value that is not
    finite also becomes NaN: it is not observed (timestral-reproduction gift_pretrain.py, cut_window,
    with no forward fill). None when the piece has no observed value."""
    piece = series[start:start + window]
    observed = np.isfinite(piece)
    if not observed.any():
        return None
    out = np.full(window, np.nan, dtype=np.float32)
    out[window - len(piece):] = np.where(observed, piece, np.nan)
    return out


def legacy_rows(x):
    """The rows x [B, T, C] in the layout of the rules before #518: 0 in place of each NaN before the
    first observed value of a series, and the forward fill in place of each later NaN."""
    seen = x.isfinite()
    t = torch.arange(x.shape[1], device=x.device).view(1, -1, 1)
    last = torch.where(seen, t, 0).cummax(dim=1).values   # the last observed value up to each value
    return torch.where(seen.cummax(dim=1).values, x.gather(1, last), 0.0)


def variate_cap(d, dims):
    """The most variates that a draw takes of a field of d variates (uni2ts SampleDimension)."""
    return max(1, min(d, MAX_DIM * d // sum(dims)))


def draw_group(rng, block, dims, window=WINDOW):
    """(window, field) pairs of `window` values of one draw: a row, a start, then the variates of each field
    (uni2ts SampleDimension: n ~ U{1 .. cap}, cap = min(D, 128 * D // the sum of the dims)). Field 0 is the
    target, field 1 the past covariates."""
    row = block.pick_row(rng)
    _, starts, ends = block.fields[0]
    start = int(rng.integers(0, max(int(ends[row, 0] - starts[row, 0]) - window, 0) + 1))
    out = []
    for field, d in enumerate(dims):
        if d == 0:
            continue
        values, starts, ends = block.fields[field]
        for j in rng.choice(d, size=int(rng.integers(1, variate_cap(d, dims) + 1)), replace=False):
            piece = cut_window(values[starts[row, j]:ends[row, j]], start, window)
            if piece is not None:
                out.append((piece, field))
    return out


def draw_windows(rng, block, dims, window=WINDOW):
    """The windows of `window` values of one draw (draw_group), with no field."""
    return [piece for piece, _ in draw_group(rng, block, dims, window)]


def draws(fams, pools, rng, window=WINDOW):
    """(the (window, field) pairs of a draw, family index), in the order of the draws, without end. A draw with
    no window gives nothing."""
    slots = np.array([f["slots"] for f in fams], dtype=np.float64)
    cdf = np.cumsum(slots / slots.sum())
    while True:
        k = min(int(np.searchsorted(cdf, rng.random(), side="right")), len(fams) - 1)
        block, slot = pools[k].pick(rng)
        got = draw_group(rng, block, fams[k]["dims"], window)
        # A draw without a window costs 1 window, so that a chunk of empty rows does not stay.
        pools[k].charge(slot, max(1, len(got)))
        if got:
            yield got, k


def windows(fams, pools, rng, window=WINDOW):
    """(window, family index) pairs, in the order of the draws, without end."""
    for got, k in draws(fams, pools, rng, window):
        yield from ((w, k) for w, _ in got)


def real_batches(batch_size, seed, index=None, root=None, channels=1, window=WINDOW):
    """Batches of real rows without end: x [B, window, C] float32 (C consecutive windows a row), and
    the frequency ids and the seasonality ids of the family of the first window of each row. A
    shuffle buffer of 4,096 windows spreads the variates of one draw and the rows of one record
    batch over many batches."""
    index = load_index(index)
    fams = families(index)
    labels = np.array([freq_labels(f["freq"]) for f in fams], dtype=np.int64)
    draws, shuffle = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(2))
    return_large_buffers()
    items = windows(fams, open_pools(fams, index["revision"], root, draws, window), draws, window)
    buf = [next(items) for _ in range(SHUFFLE_WINDOWS)]
    while True:
        batch = []
        for _ in range(batch_size * channels):
            i = int(shuffle.integers(SHUFFLE_WINDOWS))
            batch.append(buf[i])
            buf[i] = next(items)
        family = [k for _, k in batch[::channels]]
        x = np.stack([w for w, _ in batch]).reshape(batch_size, channels, window)
        yield (torch.from_numpy(np.ascontiguousarray(x.transpose(0, 2, 1))),
               torch.from_numpy(labels[family, 0]), torch.from_numpy(labels[family, 1]))


# ----------------------------------------------------------------------------- the draws of --covariates

# The role of each row of a draw (the roles of timestral model.py): a window of the target, or of a past covariate
# (`past_feat_dynamic_real`). GiftEvalPretrain has no known-future covariate.
ROLE_TARGET, ROLE_PAST_COV = 0, 1
FIELD_ROLES = (ROLE_TARGET, ROLE_PAST_COV)   # the roles of the fields, in the order of FIELDS
WAIT_LIMIT = 64   # a step puts aside this count of draws or less (pack_groups), then padding rows fill it


def pack_groups(groups, rows, size=len):
    """Lists of whole groups with `rows` rows or less in all, from the iterator `groups` (timestral-reproduction
    data.py). size(group): the rows of a group. A group that does not fit in the free rows of a list waits, and the
    next list takes the waiting groups first, in their order. A list stops when it has `rows` rows, or when
    WAIT_LIMIT groups wait from it."""
    waiting = collections.deque()
    while True:
        batch, free, later = [], rows, []
        while free and len(later) < WAIT_LIMIT:
            group = waiting.popleft() if waiting else next(groups)
            if size(group) <= free:
                batch.append(group)
                free -= size(group)
            else:
                later.append(group)
        waiting.extendleft(reversed(later))
        yield batch


def collate_draws(groups, rows, window, labels):
    """(x [rows, window, 1], frequency ids, seasonality ids, series ids, roles) of a list of draws, each (the
    (window, field) pairs, family index). The rows of a draw are one series, with the labels of its family. Padding
    rows fill the free rows: NaN only, the labels 0, the role ROLE_TARGET, and each a series of its own with a
    negative id (-1, -2 ...). A padding row has no observed value, thus no loss reads it."""
    pieces = [(w, field, k) for got, k in groups for w, field in got]
    padding = rows - len(pieces)
    x = np.full((rows, window, 1), np.nan, dtype=np.float32)
    if pieces:
        x[:len(pieces), :, 0] = np.stack([w for w, _, _ in pieces])
    family = np.array([k for _, _, k in pieces], dtype=np.int64)
    freq, seasonality = (np.concatenate([labels[family, i], np.zeros(padding, dtype=np.int64)]) for i in (0, 1))
    sizes = torch.tensor([len(got) for got, _ in groups], dtype=torch.int64)
    group_ids = torch.cat([torch.arange(len(groups)).repeat_interleave(sizes), -1 - torch.arange(padding)])
    roles = torch.tensor([FIELD_ROLES[field] for _, field, _ in pieces] + [ROLE_TARGET] * padding, dtype=torch.int64)
    return torch.from_numpy(x), torch.from_numpy(freq), torch.from_numpy(seasonality), group_ids, roles


def largest_draw(fams):
    """The most rows that one draw of the families can give."""
    return max(sum(variate_cap(d, f["dims"]) for d in f["dims"] if d) for f in fams)


def real_draw_batches(batch_size, seed, index=None, root=None, window=WINDOW):
    """The batches of real rows of --covariates without end: collate_draws of whole draws. A shuffle buffer of
    4,096 draws mixes the draws, not the windows (timestral-reproduction GroupStream). A step holds exactly
    `batch_size` rows: whole draws (pack_groups), then padding rows."""
    index = load_index(index)
    fams = families(index)
    largest = largest_draw(fams)
    if largest > batch_size:
        raise ValueError(f"a draw of the index can give {largest} rows, more than the {batch_size} real rows of a "
                         "step: --covariates needs more real rows")
    return draw_stream(batch_size, seed, index, fams, root, window)


def draw_stream(batch_size, seed, index, fams, root, window):
    """The generator of real_draw_batches, after its checks."""
    labels = np.array([freq_labels(f["freq"]) for f in fams], dtype=np.int64)
    rngs, shuffle = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(2))
    return_large_buffers()
    items = draws(fams, open_pools(fams, index["revision"], root, rngs, window), rngs, window)
    size = SHUFFLE_WINDOWS
    buf = [next(items) for _ in range(size)]

    def shuffled():
        while True:
            i = int(shuffle.integers(size))
            yield buf[i]
            buf[i] = next(items)
    for groups in pack_groups(shuffled(), batch_size, size=lambda group: len(group[0])):
        yield collate_draws(groups, batch_size, window, labels)


def role_counts(group_ids, roles):
    """{"target", "past_covariate", "padding"}: the rows of each kind of a batch of real rows (collate_draws)."""
    padding = int((group_ids < 0).sum())
    covariate = int((roles == ROLE_PAST_COV).sum())
    return {"target": len(roles) - covariate - padding, "past_covariate": covariate, "padding": padding}


def return_large_buffers():
    """Keep each buffer above 1 MB on mmap (M_MMAP_THRESHOLD of glibc). Without it, the chunk
    buffers of the threads fragment the heaps, and the memory grew by approximately 1 MB/s."""
    try:
        ctypes.CDLL("libc.so.6").mallopt(-3, 1 << 20)
    except (OSError, AttributeError):  # not glibc
        pass


# ----------------------------------------------------------------------------- the synthetic rows

# The period range (in values) of the seasonality wave of a composite row, for each seasonality
# id. The period of id 0 is longer than a window of 1,024 values: no full cycle shows. The ranges do
# not change with the window, as in timestral-reproduction: a window of 4,096 values shows 1 to 4
# cycles of id 0.
SEASONALITY_PERIODS = [(1024.0, 4096.0), (2.0, 4.0), (5.0, 8.0), (9.0, 16.0), (17.0, 32.0),
                       (33.0, 64.0), (65.0, 128.0), (129.0, 256.0), (257.0, 512.0),
                       (513.0, 1024.0)]
# The standard deviation of the slopes of a trend of TREND_WINDOW values (piecewise_trend).
TREND_SLOPE, TREND_WINDOW = 0.003, 1024


def composite_rows(n, rng, channels=1, window=WINDOW):
    """n composite rows (TimesFM style) with their labels: x [n, window, C] float32, frequency ids,
    seasonality ids. A series adds a piecewise linear trend to some parts (an ARMA series, 2 free
    waves, a wave of the period of the seasonality of its row). Then an exponential envelope
    (p = 0.3) and a log-uniform scale in [0.1, 1000] change the series. The seasonality id is 0
    when the row has no seasonality wave."""
    seasonality = rng.integers(0, N_SEASONALITIES, size=n).astype(np.int64)
    freq = rng.integers(1, 10, size=n).astype(np.int64)  # the 9 known ids of vocabulary v1
    tied = rng.random(size=n) < 0.5
    out = np.empty((n * channels, window))  # the channels of a row share its seasonality
    for i in range(n * channels):
        out[i] = composite_row(rng, int(seasonality[i // channels]), bool(tied[i // channels]), window)
    envelope = rng.random(size=n * channels) < 0.3
    gain = np.exp(rng.uniform(np.log(0.1), np.log(10.0), size=n * channels))
    t = np.arange(window, dtype=np.float64).reshape(1, window)
    rise = np.exp((np.log(gain) / (window - 1)).reshape(-1, 1) * t)
    out = np.where(envelope.reshape(-1, 1), out * rise, out)
    out = out * np.exp(rng.uniform(np.log(0.1), np.log(1000.0), size=n * channels)).reshape(-1, 1)
    x = out.astype(np.float32).reshape(n, channels, window).transpose(0, 2, 1)
    seasonality = np.where(tied, seasonality, 0).astype(np.int64)
    return (torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(freq),
            torch.from_numpy(seasonality))


def composite_row(rng, seasonality, tied, window=WINDOW):
    """One composite row of `window` values (float64). Each of the ARMA series and the 2 free waves is on with
    p = 0.5, and the seasonality wave is on when `tied`. When all are off, one of the ARMA series
    and the free waves comes on. The trend multiplies the parts (p = 0.5) or adds to them."""
    arma_on = rng.random() < 0.5
    free_on = [rng.random() < 0.5, rng.random() < 0.5]
    if not (arma_on or any(free_on) or tied):
        choice = int(rng.integers(0, 3))
        if choice == 0:
            arma_on = True
        else:
            free_on[choice - 1] = True
    parts = []
    if arma_on:
        y = arma_from_roots(rng, window)
        if rng.random() < 0.5:
            y = np.cumsum(y)
        std = float(y.std())
        if std > 1e-12:  # a log-uniform standard deviation in [0.5, 3]
            y = y * (float(np.exp(rng.uniform(np.log(0.5), np.log(3.0)))) / std)
        parts.append((y, float(rng.uniform(0.0, 1.0))))
    for on in free_on:
        if on:
            parts.append((wave(rng, 4.0, 512.0, window), float(rng.uniform(0.0, 1.0))))
    if tied:
        parts.append((wave(rng, *SEASONALITY_PERIODS[seasonality], window), float(rng.uniform(0.0, 1.0))))
    mix = np.zeros(window)
    for part, weight in parts:
        mix += part * weight
    trend = piecewise_trend(rng, window)
    if rng.random() < 0.5 and not np.allclose(mix, 0.0):
        return mix * trend
    return mix + float(rng.uniform(0.0, 1.0)) * trend


def piecewise_trend(rng, window=WINDOW):
    """A piecewise linear trend of `window` values: 3 to 8 slopes, N(0, s), s = 0.003 * 1,024 /
    `window`. The trend is the sum of its slopes, thus this s gives the trend of a window of 1,024
    values at each window (timestral-reproduction, composite_slope_std)."""
    n = rng.integers(3, 9)
    breaks = np.sort(rng.integers(0, window, size=n - 1))
    slopes = rng.standard_normal(n) * (TREND_SLOPE * TREND_WINDOW / window)
    return np.cumsum(slopes[np.searchsorted(breaks, np.arange(window), side="right")])


def wave(rng, low, high, window=WINDOW):
    """A sine, square or sawtooth wave of amplitude 1. Its period (in values) is log-uniform in
    [low, high], and its phase is uniform. A square or a sawtooth wave changes sign with p = 0.5."""
    period = float(np.exp(rng.uniform(np.log(low), np.log(high))))
    phase = rng.uniform(0.0, 1.0)
    kind = int(rng.integers(0, 3))
    u = np.arange(window, dtype=np.float64) / period + phase
    if kind == 0:
        return np.sin(2.0 * np.pi * u)
    y = np.sign(np.sin(2.0 * np.pi * u)) if kind == 1 else 2.0 * np.mod(u, 1.0) - 1.0
    return -y if rng.random() < 0.5 else y


def arma_from_roots(rng, window=WINDOW):
    """An ARMA(p, q) series of `window` values, p and q in 1..8. The roots of its 2 polynomials are
    uniform in the unit disk and divided by 1.1, so the series is stable and invertible. A series
    with a non-finite value starts again (4 tries), then white noise replaces it."""
    for _ in range(4):
        p, q = rng.integers(1, 9), rng.integers(1, 9)
        ar, ma = root_polynomial(rng, p), root_polynomial(rng, q)
        y = lfilter(ma, ar, rng.standard_normal(window))
        if np.isfinite(y).all():
            return y
    return rng.standard_normal(window)


def root_polynomial(rng, n):
    """The polynomial of n roots: pairs of conjugate complex roots, and 1 real root when n is
    odd. The complex roots are uniform in the unit disk."""
    def pair(m):
        roots = np.sqrt(rng.uniform(0, 1, m)) * np.exp(1j * rng.uniform(0, 2 * np.pi, m))
        return [roots, np.conj(roots)]

    if n % 2 == 0:
        roots = np.concatenate(pair(n // 2))
    else:
        roots = rng.uniform(-1, 1, 1)
        if n > 1:
            roots = np.concatenate([roots, *pair((n - 1) // 2)])
    return np.real(np.poly(roots / 1.1))


def forked_arma_rows(n, rng, channels=1, window=WINDOW):
    """n forked ARIMA rows, x [n, window, C] float32. In each channel, the rows 2k and 2k + 1 have
    the same values up to a fork in [window / 4, 3 window / 4] ([256, 768] at 1,024 values). Then
    they continue the same ARMA state, each with new noise and with coefficients changed by
    N(0, 0.05). A cumulative sum makes them ARIMA (d = 1)."""
    x = np.zeros((n, window, channels), dtype=np.float32)
    for c in range(channels):
        for k in range((n + 1) // 2):
            a, b = forked_pair(rng, int(rng.integers(window // 4, 3 * window // 4 + 1)), window)
            x[2 * k, :, c] = a
            if 2 * k + 1 < n:
                x[2 * k + 1, :, c] = b
    return torch.cumsum(torch.from_numpy(x), dim=1)


def forked_pair(rng, fork, window=WINDOW):
    """2 ARMA(p, q) series of `window` values (p and q in 1..8) that share their first `fork` values."""
    p, q = int(rng.integers(1, 9)), int(rng.integers(1, 9))
    ar, ma = stable(rng.standard_normal(p)), stable(rng.standard_normal(q))
    noise = rng.standard_normal(200 + fork)  # 200 values of burn-in
    past = lfilter(np.r_[1.0, ma], np.r_[1.0, -ar], noise)[200:]
    noise, order = noise[200:], max(p, q)
    out = []
    for _ in range(2):
        a = np.r_[1.0, -stable(ar + rng.normal(0.0, 0.05, size=ar.shape))]
        b = np.r_[1.0, stable(ma + rng.normal(0.0, 0.05, size=ma.shape))]
        e = rng.standard_normal(window - fork)
        # The state of the changed filter comes from the shared past, most recent value first.
        state = lfiltic(b, a, past[::-1][:order], noise[::-1][:order])
        out.append(np.concatenate([past, lfilter(b, a, e, zi=state)[0]]).astype(np.float32))
    return out


def stable(coefficients):
    """The coefficients, divided to an L1 norm of 0.95 when it is larger."""
    s = np.abs(coefficients).sum()
    return coefficients * (0.95 / s) if s > 0.95 else coefficients


# ----------------------------------------------------------------------------- the crossfade

def padding(row):
    """For each channel of a [window, C] row, the count of the values before its first observed value. NaN
    marks a value that is not observed."""
    seen = row.isfinite()
    return torch.where(seen.any(dim=0), seen.float().argmax(dim=0), len(row)).tolist()


def zscore(row):
    """A [window, C] row with the observed values of each channel z-scored over the observed values. A
    value that is not observed stays NaN. Observed values that are all equal stay the same
    (timestral-reproduction synthetic_crossfade.py, _zscore_real)."""
    out = torch.full_like(row, math.nan)
    for c, z in enumerate(padding(row)):
        real = row[z:, c:c + 1]
        seen = real[real.isfinite()]
        if len(seen) and bool((seen != seen[0]).any()):
            mean, std = moments(real)
            out[z:, c:c + 1] = (real - mean) / std.clamp_min(1e-6)
        else:
            out[z:, c:c + 1] = real
    return out


def moments(values):
    """(mean, standard deviation), each [1, 1], of the observed values of [n, 1] values. With no NaN, the
    reductions of the code before #518: thus a row with no missing value gets the same bits."""
    if bool(values.isfinite().all()):
        return values.mean(dim=0, keepdim=True), values.std(dim=0, unbiased=False, keepdim=True)
    seen = values[values.isfinite()]
    return seen.mean().view(1, 1), seen.std(unbiased=False).view(1, 1)


def two_rows(rng, n):
    """2 different rows of n, uniform."""
    a, b = int(rng.integers(0, n)), int(rng.integers(0, n - 1))
    return a, b + (b >= a)


def blend(a, b, rng):
    """(1 - s) a + s b of 2 rows of T values. The crossfade s goes from 0 to 1 around a midpoint
    m ~ U(0, T), over a width that is log-uniform in [T / 128, T] ([8, 1024] at 1,024 values). All
    the channels share s. A value of the blend is NaN when it is NaN in a or in b: the blend is
    observed where the 2 rows are observed (timestral-reproduction synthetic_crossfade.py,
    triplet_observed)."""
    T = a.shape[0]
    m = float(rng.uniform(0.0, T))
    w = float(np.exp(rng.uniform(np.log(T / 128.0), np.log(T))))
    low = min(max(m - w / 2.0, 0.0), float(T))
    high = min(max(m + w / 2.0, 0.0), float(T))
    s = (np.arange(T, dtype=np.float32) - low) / max(high - low, 1e-6)
    s = torch.from_numpy(np.clip(s, 0.0, 1.0).astype(np.float32)).unsqueeze(-1)
    return (1.0 - s) * a + s * b


def crossfade_rows(rows, n, rng):
    """n rows, each a blend of 2 different rows of `rows`, z-scored."""
    out = rows.new_zeros((n, *rows.shape[1:]))
    for k in range(n):
        ia, ib = two_rows(rng, len(rows))
        out[k] = blend(zscore(rows[ia]), zscore(rows[ib]), rng)
    return out


def triplet_rows(real, n, rng):
    """n triplets (A, B, C): 2 different real rows A and B, z-scored, then C, their blend."""
    out = real.new_zeros((3 * n, *real.shape[1:]))
    for k in range(n):
        ia, ib = two_rows(rng, len(real))
        a, b = zscore(real[ia]), zscore(real[ib])
        out[3 * k], out[3 * k + 1], out[3 * k + 2] = a, b, blend(a, b, rng)
    return out


def blends(make, rows, n, rng, missing):
    """make(rows, n, rng): crossfade_rows or triplet_rows. ``missing`` "zeros" (the rules before #518):
    the zeros before the first nonzero value of each channel are the padding. make reads them as NaN,
    and each NaN of its rows becomes 0."""
    if missing == "timestral":
        return make(rows, n, rng)
    nonzero = rows != 0
    first = torch.where(nonzero.any(dim=1, keepdim=True), nonzero.float().argmax(dim=1, keepdim=True), rows.shape[1])
    t = torch.arange(rows.shape[1]).view(1, -1, 1)
    return make(rows.masked_fill(t < first, math.nan), n, rng).nan_to_num(0.0)


# ----------------------------------------------------------------------------- the batches

def step_rows(batch_size, mix, arma_ratio, composite_ratio, crossfade_ratio, triplets):
    """The rows of one step by kind: real, arma, composite, cross, triplet. The batch size counts
    each row, and the real rows are the rest, 0 or more. With 0, the step has synthetic rows only
    (batches). A mix reads only its own arguments:

    - timestral: the forked ARMA rows come in pairs (the even count nearest to batch_size *
      arma_ratio), then round(batch_size * ratio) composite rows and crossfade rows.
    - paper: the 3 rows of each triplet come out of the batch first, then the forked ARMA rows
      are round(rest * arma_ratio).
    - real: real rows only.
    """
    arma = composite = cross = triplet = 0
    if mix == "timestral":
        arma = 2 * round(batch_size * arma_ratio / 2)
        composite = round(batch_size * composite_ratio)
        cross = round(batch_size * crossfade_ratio)
    elif mix == "paper":
        triplet = 3 * triplets
        arma = round((batch_size - triplet) * arma_ratio)
    elif mix != "real":
        raise ValueError(f"mix {mix!r}: give timestral, paper or real")
    real = batch_size - arma - composite - cross - triplet
    parents = real + arma + composite if cross else real
    if min(arma, composite, cross, triplet, real) < 0 or batch_size < 1 or (cross or triplet) and parents < 2:
        raise ValueError(f"batch size {batch_size}: {real} real rows after {arma} forked ARMA, "
                         f"{composite} composite, {cross} crossfade and {triplet} triplet rows. "
                         f"A step needs 1 row or more, its synthetic rows must fit in it, and a blend "
                         f"needs 2 rows.")
    return {"real": real, "arma": arma, "composite": composite, "cross": cross, "triplet": triplet}


def no_real_rows(channels=1, window=WINDOW):
    """Batches of 0 real rows without end, in place of the stream of a step with no real row
    (timestral-reproduction no_stream_rows). The run reads no data."""
    x, ids = torch.zeros(0, window, channels), torch.zeros(0, dtype=torch.int64)
    while True:
        yield x, ids, ids


def batches(batch_size, mix, arma_ratio, composite_ratio, crossfade_ratio, triplets, seed,
            position=0, index=None, root=None, channels=1, window=WINDOW, covariates=False, missing="zeros"):
    """The step batches without end: (x [B, window, C] float32, frequency ids [B] int64,
    seasonality ids [B] int64). A thread makes the real rows, and a second thread makes the
    batches. They start at this call, before the trainer asks for a batch. A step with 0 real
    rows starts no stream and reads nothing from the Hub.

    mix: "timestral", "paper" or "real" (step_rows gives the arguments of each mix). position:
    the count of real windows that the run read before (real rows * C at each step). With 0 real
    rows, the count of synthetic rows that the run made before (train.py seed_position). index,
    root: a local copy of the dataset. channels: C, the windows of a row. window: the values of
    a row. covariates (--covariates, C = 1): the real rows are whole draws (real_draw_batches),
    and a batch also has the series id and the role of each row ([B] int64 each). The other
    rows are targets, each a series of its own. missing: the rules of the rows. "timestral": NaN
    marks each value that is not observed. "zeros": the rows of the rules before #518
    (legacy_rows), the same bits as that code."""
    rows = step_rows(batch_size, mix, arma_ratio, composite_ratio, crossfade_ratio, triplets)
    if covariates:
        real = prefetch(real_draw_batches(rows["real"], [seed, position], index, root, window), 8)
    elif rows["real"]:
        real = prefetch(real_batches(rows["real"], [seed, position], index, root, channels, window), 8)
    else:
        real = no_real_rows(channels, window)
    if missing == "zeros":
        real = ((legacy_rows(r[0]), *r[1:]) for r in real)
    if mix == "timestral":
        rng = np.random.default_rng([seed + 10_000, position])
        return prefetch((with_series(timestral_step(r[:3], rows, rng, missing), r[3:]) for r in real), 2)
    rng = np.random.default_rng(seed + 10_000)
    return prefetch((with_series(paper_step(r[:3], rows, rng, missing), r[3:]) for r in real), 2)


def with_series(step, series):
    """The batch `step`, then the series ids and the roles of its rows. ``series``: (series ids, roles) of the
    real rows, which come first, or () with no --covariates. Each later row is a target, and a series of its own."""
    if not series:
        return step
    group_ids, roles = series
    added = len(step[0]) - len(group_ids)
    new_ids = max(int(group_ids.max()), -1) + 1 + torch.arange(added)
    return (*step, torch.cat([group_ids, new_ids]), torch.cat([roles, torch.full((added,), ROLE_TARGET)]))


def timestral_step(real, rows, rng, missing="zeros"):
    """The real rows, the forked ARMA rows, the composite rows, then the crossfade rows that blend
    2 rows of the 3 other kinds. The forked ARMA rows and the crossfade rows have the id 0.
    ``missing``: the rules of the rows (blends)."""
    x, freq, seasonality = real
    arma = forked_arma_rows(rows["arma"], rng, x.shape[2], x.shape[1])
    composite, composite_freq, composite_seasonality = composite_rows(rows["composite"], rng,
                                                                      x.shape[2], x.shape[1])
    parents = torch.cat([x, arma, composite])
    no_arma, no_cross = (torch.zeros(rows[k], dtype=torch.int64) for k in ("arma", "cross"))
    return (torch.cat([parents, blends(crossfade_rows, parents, rows["cross"], rng, missing)]),
            torch.cat([freq, no_arma, composite_freq, no_cross]),
            torch.cat([seasonality, no_arma, composite_seasonality, no_cross]))


def paper_step(real, rows, rng, missing="zeros"):
    """The real rows, the forked ARMA rows, then the triplets of the real rows. The forked ARMA
    rows and the triplet rows have the id 0. ``missing``: the rules of the rows (blends)."""
    x, freq, seasonality = real
    arma = forked_arma_rows(rows["arma"], rng, x.shape[2], x.shape[1])
    none = torch.zeros(rows["arma"] + rows["triplet"], dtype=torch.int64)
    return (torch.cat([x, arma, blends(triplet_rows, x, rows["triplet"] // 3, rng, missing)]),
            torch.cat([freq, none]), torch.cat([seasonality, none]))


def prefetch(items, depth):
    """The items of the iterator `items`, which a thread makes ahead (`depth` at most). The
    thread starts now. An error of the thread comes out at the next item."""
    out, stop = queue.Queue(depth), threading.Event()

    def put(item):  # False when the consumer stopped
        while not stop.is_set():
            try:
                out.put(item, timeout=0.05)
                return True
            except queue.Full:
                pass
        return False

    def produce():
        try:
            for item in items:
                if not put(item):
                    return
        except Exception as e:
            put(e)

    thread = threading.Thread(target=produce, daemon=True)
    thread.start()

    def consume():
        try:
            while True:
                item = out.get()
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:  # the consumer stopped: free the thread, so that Python can stop cleanly
            stop.set()
            thread.join(timeout=5.0)

    return consume()
