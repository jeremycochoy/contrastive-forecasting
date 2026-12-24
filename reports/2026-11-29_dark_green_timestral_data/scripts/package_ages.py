"""The age of each pinned version that setup_base_box.sh installs on the box (the package age rule:
7 days or more), from the upload dates of PyPI.

A version that PyPI does not have cannot come from pip: the image of the box holds it (the conda
packages). The script prints the youngest versions and ends with exit code 1 when a version is
less than 7 days old.

Usage: python3 package_ages.py [--file <requirements file>]
"""
import argparse
import datetime
import json
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

FILE = "/home/jupyter/cf_runs/rescore_normalised/extra_box/requirements_extra_b.txt"
LIMIT = 7


def upload_date(pin):
    """The date of the last upload of a pinned version, or None when PyPI does not have it."""
    name, version = pin.split("==")
    request = urllib.request.Request(f"https://pypi.org/pypi/{name}/{version}/json",
                                     headers={"User-Agent": "package-age-check"})
    try:
        with urllib.request.urlopen(request, timeout=60) as answer:
            files = json.load(answer)["urls"]
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return None
        raise
    return max(datetime.date.fromisoformat(f["upload_time"][:10]) for f in files)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--file", default=FILE)
    a = p.parse_args(argv)
    with open(a.file) as f:
        pins = [line.strip() for line in f if line.strip() and not line.startswith("#")]
    with ThreadPoolExecutor(8) as pool:
        dates = dict(zip(pins, pool.map(upload_date, pins)))
    today = datetime.date.today()
    known = sorted((d, pin) for pin, d in dates.items() if d is not None)
    print(f"{a.file}: {len(pins)} pinned versions on {today}, {len(known)} of them on PyPI")
    print("not on PyPI (the image holds them): " + ", ".join(p for p, d in dates.items() if d is None))
    for d, pin in known[:-6:-1]:
        print(f"  {pin}: {d}, {(today - d).days} days")
    young = [pin for d, pin in known if (today - d).days < LIMIT]
    print(f"versions of less than {LIMIT} days: {young or 'none'}")
    return 1 if young else 0


if __name__ == "__main__":
    sys.exit(main())
