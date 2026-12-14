"""Run vastrun-provision with a disk of N GB in place of the 60 GB of vastrun-kit (the wrapper of rnd#693).

    <python of vastrun-kit> provision_disk.py <disk GB> <offer id> --label <label> --image <image>
The provision reads `vastrun_kit.config.DISK_GB` at the call. This script sets it, then runs the command line of
vastrun-provision unchanged.
"""
import sys

import vastrun_kit.config as config

config.DISK_GB = int(sys.argv.pop(1))
from vastrun_kit.cli.provision import app  # noqa: E402

sys.exit(app())
