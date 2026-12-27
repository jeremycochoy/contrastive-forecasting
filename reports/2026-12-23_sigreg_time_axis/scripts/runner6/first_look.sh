#!/bin/bash
# cf#528 (runner5, unchanged in runner6): the first look at a new box (the GPUs, the disk, the CPU, the RAM) and the read speed of the disk,
# before the copy (run_brief_lalign1.md: "test its read speed before the copy"). As the first looks of cf-528f and cf-528g.
#   ssh ... 'bash -s' < first_look.sh
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader | paste -sd' '
df -h / /workspace 2>/dev/null | sort -u
nproc; cat /sys/fs/cgroup/cpu.max 2>/dev/null
free -g | grep Mem
lscpu | grep "Model name"
lsblk -d -n -o NAME,MODEL,SIZE | grep -v loop
cat /sys/fs/cgroup/io.weight 2>/dev/null | head -1; grep some /sys/fs/cgroup/io.pressure 2>/dev/null
mkdir -p /workspace && cd /workspace
dd if=/dev/zero of=/workspace/dd_test bs=1M count=4096 conv=fdatasync 2>&1 | tail -1
sync; echo 3 > /proc/sys/vm/drop_caches 2>/dev/null
dd if=/workspace/dd_test of=/dev/null bs=1M iflag=direct 2>&1 | tail -1
python3 - <<'PY'
import os, random, time
fd = os.open("/workspace/dd_test", os.O_RDONLY | os.O_DIRECT)
size = os.fstat(fd).st_size; bs = 65536
import mmap
buf = mmap.mmap(-1, bs)
n, t = 0, time.time()
while time.time() - t < 10:
    os.preadv(fd, [buf], random.randrange(0, size // bs) * bs); n += 1
dt = time.time() - t
print(f"random 64 KB reads, O_DIRECT, queue depth 1: {n / dt:.0f} IO/s, {n * bs / dt / 1e6:.0f} MB/s")
PY
rm -f /workspace/dd_test
