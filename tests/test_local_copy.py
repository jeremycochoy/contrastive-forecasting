"""The download of a local copy of GiftEvalPretrain (#520). README.md gives the `hf download` command, in the
high-performance mode of Xet with 8 workers. The byte offsets of the package index are correct for one revision of
the dataset only. Thus the command must download that revision. Its `--exclude` patterns must keep each file of the
index."""
import re
import shlex
import sys
from pathlib import Path

from huggingface_hub.utils import filter_repo_objects

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import data  # noqa: E402


def download_commands():
    """The words of each `hf download` command in the bash blocks of README.md. A backslash at the end of a line
    continues the command on the next line."""
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    lines = "\n".join(re.findall(r"```bash\n(.*?)```", text, re.S)).replace("\\\n", " ").splitlines()
    return [shlex.split(line) for line in lines if "hf download" in line]


def test_the_xet_download_reads_the_revision_of_the_index():
    commands = download_commands()
    assert len(commands) == 1, commands
    words = commands[0]
    flags = dict(zip(words, words[1:]))
    index = data.load_index()
    assert words[words.index("download") + 1] == data.HF_REPO
    assert (flags["--repo-type"], flags["--revision"]) == ("dataset", index["revision"])
    assert "HF_XET_HIGH_PERFORMANCE=1" in words and "--local-dir" in flags
    # 8 is also the default of hf download 1.10.1. The flag keeps 8 workers if a later version changes the default.
    assert flags.get("--max-workers") == "8"
    # hf download uses this function to apply the patterns of --exclude.
    excludes = [pattern for flag, pattern in zip(words, words[1:]) if flag == "--exclude"]
    paths = [file[0] for source in index["sources"].values() for file in source["files"]]
    assert list(filter_repo_objects(paths, ignore_patterns=excludes)) == paths
