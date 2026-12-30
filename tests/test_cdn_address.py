"""The Hub stream reads each file from its signed CDN address (data.read_address). The Hub counts each request to its own
address: 3,000 in 5 minutes with no token, 10 a second, and the stream of a run at window 32,768 makes about 58 range
reads a second. One read of 1 byte of the Hub address gives the CDN address, and the range reads use it until 5 minutes
before it expires. The reads give the same bytes as a local copy. The threads of the stream that read one file make
one Hub request together. A fake session serves a file of random bytes."""
import sys
import threading
import time
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import data  # noqa: E402

PATH, REVISION = "SOURCE/data-00000-of-00001.arrow", "0123abcd"


class Reply:
    def __init__(self, url, status, content):
        self.url, self.status_code, self.content = url, status, content

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class FakeHub:
    """The Hub address of a file sends a read to a CDN address that expires `life` seconds later (none with life
    None). The CDN gives the bytes of the range, or 403 when the address expired. calls: (host, headers) of each
    read."""

    def __init__(self, payload, life=3600.0):
        self.payload, self.life, self.calls, self.refuse, self.delay = payload, life, [], 0, 0.0

    def get(self, url, headers, timeout):
        self.calls.append((urlparse(url).netloc, dict(headers)))
        start, end = (int(v) for v in headers["Range"].removeprefix("bytes=").split("-"))
        if "huggingface.co" in urlparse(url).netloc:
            threading.Event().wait(self.delay)
        if "huggingface.co" in urlparse(url).netloc and self.life is not None:
            url = f"https://cdn.example/{len(self.calls)}?Expires={time.time() + self.life:.0f}&Signature=s"
        if "cdn.example" in url and (self.refuse or time.time() > float(parse_qs(urlparse(url).query)["Expires"][0])):
            self.refuse = max(0, self.refuse - 1)
            return Reply(url, 403, b"")
        return Reply(url, 206, self.payload[start:end + 1])

    def hosts(self):
        return [host for host, _ in self.calls]


@pytest.fixture
def hub(monkeypatch):
    payload = np.random.default_rng(0).integers(0, 256, 1 << 16, dtype=np.uint8).tobytes()
    fake = FakeHub(payload)
    monkeypatch.setattr(data, "get_session", lambda: fake)
    monkeypatch.setattr(data, "CDN_ADDRESSES", {})
    monkeypatch.setattr(data, "CDN_LOCKS", {})
    monkeypatch.setattr(data.time, "sleep", lambda seconds: None)
    return fake


def test_one_hub_request_serves_the_reads_until_the_address_expires(hub):
    ranges = [(0, 100), (5000, 9000), (60000, 65536)]
    assert [data.fetch(PATH, a, b, REVISION, None) for a, b in ranges] == [hub.payload[a:b] for a, b in ranges]
    assert hub.hosts() == ["huggingface.co"] + ["cdn.example"] * 3


def test_the_reads_give_the_bytes_of_a_local_copy(hub, tmp_path):
    (tmp_path / PATH).parent.mkdir(parents=True)
    (tmp_path / PATH).write_bytes(hub.payload)
    for a, b in [(0, 1), (17, 4113), (1 << 15, 1 << 16)]:
        assert data.fetch(PATH, a, b, REVISION, None) == data.fetch(PATH, a, b, REVISION, str(tmp_path))


def test_an_address_near_its_end_is_asked_again(hub):
    hub.life = data.CDN_MARGIN - 60.0
    data.fetch(PATH, 0, 10, REVISION, None)
    data.fetch(PATH, 10, 20, REVISION, None)
    assert hub.hosts() == ["huggingface.co", "cdn.example"] * 2


def test_a_refused_read_forgets_the_address_and_reads_again(hub):
    data.fetch(PATH, 0, 10, REVISION, None)
    hub.refuse = 1
    assert data.fetch(PATH, 100, 200, REVISION, None) == hub.payload[100:200]
    assert hub.hosts() == ["huggingface.co", "cdn.example", "cdn.example", "huggingface.co", "cdn.example"]


def test_a_file_with_no_cdn_address_keeps_the_hub_address_and_its_headers(hub, monkeypatch):
    monkeypatch.setattr(data, "build_hf_headers", lambda: {"authorization": "Bearer token"})
    hub.life = None
    assert data.fetch(PATH, 3, 30, REVISION, None) == hub.payload[3:30]
    assert data.fetch(PATH, 30, 60, REVISION, None) == hub.payload[30:60]
    assert hub.hosts() == ["huggingface.co"] * 3
    assert all(headers.get("authorization") == "Bearer token" for _, headers in hub.calls)


def test_the_cdn_reads_send_no_token(hub, monkeypatch):
    monkeypatch.setattr(data, "build_hf_headers", lambda: {"authorization": "Bearer token"})
    data.fetch(PATH, 0, 10, REVISION, None)
    (hub_host, hub_headers), (cdn_host, cdn_headers) = hub.calls
    assert (hub_host, cdn_host) == ("huggingface.co", "cdn.example")
    assert hub_headers["authorization"] == "Bearer token" and "authorization" not in cdn_headers


def test_the_threads_that_read_one_file_make_one_hub_request(hub):
    hub.delay = 0.2
    ranges = [(i * 1000, i * 1000 + 500) for i in range(8)]
    got = [None] * len(ranges)

    def read(i):
        got[i] = data.fetch(PATH, *ranges[i], REVISION, None)

    threads = [threading.Thread(target=read, args=(i,)) for i in range(len(ranges))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert got == [hub.payload[a:b] for a, b in ranges]
    assert hub.hosts().count("huggingface.co") == 1 and hub.hosts().count("cdn.example") == len(ranges)


def test_a_failed_read_does_not_forget_a_newer_address(hub):
    older = data.read_address(PATH, REVISION)
    data.CDN_ADDRESSES[(PATH, REVISION)] = newer = ("https://cdn.example/newer", {}, time.time() + 3000)
    data.forget_address(PATH, REVISION, older)
    assert data.read_address(PATH, REVISION) is newer
    data.forget_address(PATH, REVISION, newer)
    assert (PATH, REVISION) not in data.CDN_ADDRESSES
