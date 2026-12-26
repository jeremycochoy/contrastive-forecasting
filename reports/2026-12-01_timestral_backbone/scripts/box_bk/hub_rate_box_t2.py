"""The box side of hub_rate.sh (cf#513): 4 range reads of <MB> MB in each file of <url>... at the same time (curl),
spread over each file. It prints: the bytes that curl received, the bytes of the network interfaces, the seconds,
"token" or "anonymous", and the bytes of the reads (a file below <MB> MB gives a shorter read). The token of /root/.cf513_hf_token goes to curl through a root-only header file, which it
removes at the end.
    python3 hub_rate_box.py <MB> <url> <url> <url> <url>
"""
import glob
import os
import subprocess
import sys
import time

TOKEN = "/root/.cf513_hf_token2"   # cf-513bm: the token of the trainer (token 2) only


def rx():
    return sum(int(open(f).read()) for f in glob.glob("/sys/class/net/*/statistics/rx_bytes") if "/lo/" not in f)


def size(url):
    """The bytes of the file: the last content-length of the redirects."""
    head = subprocess.run(["curl", "-s", "-I", "-L", "-m", "60", url], capture_output=True, text=True).stdout
    return int([line.split(":")[1] for line in head.lower().splitlines() if line.startswith("content-length:")][-1])


def main():
    mb, urls = int(sys.argv[1]) << 20, sys.argv[2:]
    header = TOKEN + ".hdr"
    auth = []
    if os.path.exists(TOKEN):
        fd = os.open(header, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as h, open(TOKEN) as t:
            h.write("Authorization: Bearer " + t.read().strip() + "\n")
        auth = ["-H", "@" + header]
    try:
        cmds, expected = [], 0
        for url in urls:
            n = size(url)
            for i in range(4):
                start = max(0, min(i * n // 4, n - mb))
                expected += min(mb, n - start)
                cmds.append(["curl", "-s", "-L", "-m", "300", *auth, "-r", f"{start}-{start + mb - 1}",
                             "-o", "/dev/null", "-w", "%{size_download}", url])
        a, s = rx(), time.time()
        procs = [subprocess.Popen(c, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) for c in cmds]
        got = sum(int(p.communicate()[0].decode() or 0) for p in procs)
        b, e = rx(), time.time()
    finally:
        if auth:
            os.remove(header)
    print(got, b - a, f"{e - s:.2f}", "token" if auth else "anonymous", expected)


if __name__ == "__main__":
    main()
