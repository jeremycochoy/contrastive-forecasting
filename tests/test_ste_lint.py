"""Tests for the Semicolon rule of the ASD-STE100 checker in .vale/, and for the files that it checks."""
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

VALE_CONFIG = Path(__file__).resolve().parents[1] / ".vale" / ".vale.ini"
LINT_SCRIPT = VALE_CONFIG.with_name("ste-lint.sh")
SEMICOLON_CHECK = "ASD-STE100.Semicolon"

# Each text holds one semicolon that rule 8.1 does not permit.
FORBIDDEN = [
    "A word; the next word.",
    "A word;the next word.",
    "A note (see note 12); the next note.",
    "A shape [B, T]; the next shape.",
    "A set {a}; the next set.",
    "A value ``x``; the next value.",
    "A letter τ; the next letter.",
    "A **bold**; the next word.",
    "A line that stops after the mark (see note 12);",
]

# Each text names the mark itself, so it gives no alert.
NAMES_OF_THE_MARK = [
    "The semicolon (;) is not permitted.",
    'The mark ";" is not permitted.',
    "The mark ';' is not permitted.",
]


# One paragraph for each text: text i is on line 2 * i + 1.
MARKDOWN = "\n\n".join(FORBIDDEN + NAMES_OF_THE_MARK) + "\n"
# One comment line for each text: text i is on line i + 1, after "# ".
PYTHON = "".join(f"# {line}\n" for line in FORBIDDEN + NAMES_OF_THE_MARK)


def semicolon_alerts(texts):
    """{suffix: the (line, column) of each Semicolon alert} of one run of Vale on the texts {suffix: text}, one file
    for each text."""
    with tempfile.TemporaryDirectory() as tmp:
        paths = {suffix: Path(tmp) / f"fixture{suffix}" for suffix in texts}
        for suffix, text in texts.items():
            paths[suffix].write_text(text, encoding="utf-8")
        result = subprocess.run(
            ["vale", "--config", str(VALE_CONFIG), "--output", "JSON", *map(str, paths.values())],
            capture_output=True, text=True)
    by_file = json.loads(result.stdout)
    return {suffix: sorted((a["Line"], a["Span"][0]) for a in by_file.get(str(path), [])
                           if a["Check"] == SEMICOLON_CHECK) for suffix, path in paths.items()}


@unittest.skipUnless(shutil.which("vale"), "vale is not installed")
class TestSemicolonRule(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.alerts = semicolon_alerts({".md": MARKDOWN, ".py": PYTHON})

    # One alert for each forbidden semicolon, at the column of the mark.
    def test_markdown_alerts_each_forbidden_semicolon(self):
        expected = [(2 * i + 1, t.index(";") + 1) for i, t in enumerate(FORBIDDEN)]
        self.assertEqual(self.alerts[".md"], expected)

    def test_python_comment_alerts_each_forbidden_semicolon(self):
        expected = [(i + 1, t.index(";") + 3) for i, t in enumerate(FORBIDDEN)]
        self.assertEqual(self.alerts[".py"], expected)


def changed_list(repo, names):
    """The files that `ste-lint.sh --changed HEAD~1 --list` gives in a new git repository `repo` with one commit that
    adds the files `names` (paths relative to `repo`)."""
    def git(*args):
        subprocess.run(["git", "-C", str(repo), "-c", "user.name=test", "-c", "user.email=test@example.com", "-c",
                        "core.hooksPath=/dev/null", *args], check=True, capture_output=True)
    git("init", "-q")
    git("commit", "-q", "--allow-empty", "-m", "base")
    for name in names:
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text("# A comment.\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-q", "-m", "files")
    result = subprocess.run([str(LINT_SCRIPT), "--changed", "HEAD~1", "--list"], cwd=repo, capture_output=True,
                            text=True, check=True)
    return result.stdout.split()


@unittest.skipUnless(shutil.which("vale"), "vale is not installed")
class TestChangedFiles(unittest.TestCase):

    # The list of the changed files (git diff) is larger than 2 pipe buffers of 64 KiB: the check of each file must
    # not stop the write of that list. 40 text files in 14 folders of 243 characters give a list of 148 KB. The lint
    # checks only the 3 Python files, with one grep for each file: the first file of the list, a long path and the
    # last file (#534).
    def test_each_changed_file_is_in_the_list(self):
        folder = "/".join(f"{level:02d}_{'d' * 240}" for level in range(14))
        checked = ["00.py", f"{folder}/m.py", "zz.py"]
        other = [f"{folder}/data_{index:02d}_{'x' * 200}.txt" for index in range(40)]
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(sorted(changed_list(Path(tmp), checked + other)), checked)


if __name__ == "__main__":
    unittest.main()
