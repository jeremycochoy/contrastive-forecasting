"""cf#528: the TCP peers on other hosts of some processes (the box has no ss, lsof or netstat). It maps the socket inodes of
/proc/<pid>/fd to /proc/net/tcp and /proc/net/tcp6, and prints "<pid>:<peer>,<peer>" or "<pid>:none" for each PID (the
loopback peers and the listening sockets are left out).
    python3 net_peers.py <pid> [<pid> ...]
"""
import ipaddress
import os
import socket
import struct
import sys


def table(path, v6):
    out = {}
    try:
        lines = open(path).read().splitlines()[1:]
    except OSError:
        return out
    for line in lines:
        f = line.split()
        rem, state, inode = f[2], f[3], f[9]
        if state == "0A":   # LISTEN
            continue
        addr, port = rem.split(":")
        if v6:
            raw = bytes.fromhex(addr)
            ip = ipaddress.IPv6Address(b"".join(struct.pack("<I", struct.unpack(">I", raw[i:i + 4])[0]) for i in range(0, 16, 4)))
            ip = ip.ipv4_mapped or ip
        else:
            ip = ipaddress.IPv4Address(socket.inet_ntoa(struct.pack("<I", int(addr, 16))))
        if ip.is_loopback or ip.is_unspecified:
            continue
        out[inode] = f"{ip}:{int(port, 16)}"
    return out


def main(pids):
    peers = {**table("/proc/net/tcp", False), **table("/proc/net/tcp6", True)}
    res = []
    for pid in pids:
        found = []
        try:
            for fd in os.listdir(f"/proc/{pid}/fd"):
                try:
                    link = os.readlink(f"/proc/{pid}/fd/{fd}")
                except OSError:
                    continue
                if link.startswith("socket:[") and link[8:-1] in peers:
                    found.append(peers[link[8:-1]])
        except OSError:
            res.append(f"{pid}:gone")
            continue
        res.append(f"{pid}:{','.join(sorted(set(found))) or 'none'}")
    print(" ".join(res))


if __name__ == "__main__":
    main(sys.argv[1:])
