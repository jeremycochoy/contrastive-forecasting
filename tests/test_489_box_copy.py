"""#489: the S3 copies of the run and of its cooldown, with the options that #489 adds to
s3_box_copy.py of #482: another card, the optimizer file of the 125k save, all the saves, and
the save that a cooldown starts from. The box and the S3 are in memory, as in
tests/test_482_box_copy.py. With no option, the tool does what it did for #482 (its tests).
"""
import pytest

from tests.test_482_box_copy import RUN, MemoryBox, MemoryS3, bc, save

CARD = "cf-489"
PREFIX = f"manual/cf_runs/{CARD}/{RUN}/ckpt"
BOX_DIR = f"/box/{RUN}/ckpt"
STOPS = (10, 25, 50, 125, 150)
COOLDOWN = RUN + "_cd125to1em6"
INIT_DIR = f"/box/{COOLDOWN}/init"


# ── The files to copy ────────────────────────────────────────────────────────

def test_the_optimizer_file_of_a_kept_step_goes_to_s3_too():
    names = save(10) + save(125) + save(150)
    assert bc.to_copy(RUN, names, STOPS, keep=(125,)) == [
        f"{RUN}_10k.pth", f"{RUN}_125k.pth", f"{RUN}_150k.pth",
        f"{RUN}_125k_optimizer.pth", f"{RUN}_150k_optimizer.pth"]


def test_every_gives_the_other_backbones_after_the_stops():
    names = save(0) + save(5) + save(10) + save(15)
    assert bc.to_copy(RUN, names, STOPS, every=True) == [
        f"{RUN}_10k.pth", f"{RUN}_10k_optimizer.pth",
        f"{RUN}_0k.pth", f"{RUN}_5k.pth", f"{RUN}_15k.pth"]


def test_every_gives_the_saves_before_the_first_stop():
    assert bc.to_copy(RUN, save(0) + save(5), STOPS, every=True) == [
        f"{RUN}_0k.pth", f"{RUN}_5k.pth"]


def test_every_gives_one_backbone_of_a_step_the_last_start():
    names = save(5) + save(5, start=2) + save(10)
    assert bc.to_copy(RUN, names, STOPS, every=True) == [
        f"{RUN}_10k.pth", f"{RUN}_10k_optimizer.pth", f"{RUN}_r2_5k.pth"]


# ── The polls of the puller ──────────────────────────────────────────────────

def poll(box, s3, tmp_path, **options):
    lines = []
    bc.copy_poll(box, s3, RUN, STOPS, "/box", tmp_path / "record.tsv", lines.append,
                 card=CARD, **options)
    return lines


def put_saves(box, *steps):
    box.files.update({f"{BOX_DIR}/{n}": n.encode() * 50 for k in steps for n in save(k)})


def test_the_optimizer_file_of_125k_stays_at_the_next_stop(tmp_path):
    s3 = MemoryS3()
    box = MemoryBox(s3, {})
    for step in (50, 125, 150):
        put_saves(box, step)
        poll(box, s3, tmp_path, keep=(125,))
    assert sorted(s3.objects) == sorted(f"{PREFIX}/{n}" for n in [
        f"{RUN}_50k.pth", *save(125), *save(150)])


def new_box_with(tmp_path, held, *steps):
    """A new box that holds only the saves at ``steps``, and an S3 with the
    files ``held`` of the old box. The record of the copies is empty."""
    s3 = MemoryS3({f"{PREFIX}/{name}": name.encode() * 50 for name in held})
    box = MemoryBox(s3, {})
    put_saves(box, *steps)
    return box, s3


def test_a_new_box_keeps_the_optimizer_file_of_125k_in_s3(tmp_path):
    """After a resume, the folder of the new box holds only the newest pair:
    the list of the files to keep comes from the names in S3."""
    held = [f"{RUN}_100k.pth", *save(125), *save(150)]
    box, s3 = new_box_with(tmp_path, held, 150)
    poll(box, s3, tmp_path, keep=(125,))
    assert sorted(s3.objects) == sorted(f"{PREFIX}/{name}" for name in held)


def test_a_new_box_that_goes_on_to_166k_keeps_the_optimizer_file_of_125k(tmp_path):
    held = [*save(125), *save(150)]
    box, s3 = new_box_with(tmp_path, held, 150)
    poll(box, s3, tmp_path, keep=(125,))
    box.files.update({f"{BOX_DIR}/{n}": n.encode() * 50 for n in save(166, start=2)})
    bc.copy_poll(box, s3, RUN, (*STOPS, 166), "/box", tmp_path / "record.tsv",
                 lambda line: None, card=CARD, keep=(125,))
    assert sorted(s3.objects) == sorted(f"{PREFIX}/{name}" for name in [
        *save(125), f"{RUN}_150k.pth", *save(166, start=2)])


def test_a_new_box_keeps_the_optimizer_file_of_each_start_at_125k(tmp_path):
    """Also of a start whose backbone is not in S3."""
    held = [*save(125), save(125, start=2)[1], *save(150), save(100)[1]]
    box, s3 = new_box_with(tmp_path, held, 150)
    poll(box, s3, tmp_path, keep=(125,))
    assert sorted(s3.objects) == sorted(f"{PREFIX}/{name}" for name in [
        *save(125), save(125, start=2)[1], *save(150)])


def test_with_no_kept_step_only_the_newest_optimizer_file_stays(tmp_path):
    s3 = MemoryS3()
    box = MemoryBox(s3, {})
    for step in (125, 150):
        put_saves(box, step)
        poll(box, s3, tmp_path)
    assert sorted(s3.objects) == sorted(f"{PREFIX}/{n}" for n in [
        f"{RUN}_125k.pth", *save(150)])


def test_each_save_goes_to_s3_with_every(tmp_path):
    s3 = MemoryS3()
    box = MemoryBox(s3, {})
    put_saves(box, 0, 5, 10, 15)
    poll(box, s3, tmp_path, every=True)
    assert sorted(s3.objects) == sorted(f"{PREFIX}/{n}" for n in [
        f"{RUN}_0k.pth", f"{RUN}_5k.pth", *save(10), f"{RUN}_15k.pth"])


def test_the_tool_deletes_nothing_of_another_card_prefix():
    for prefix in ("manual/cf_runs/cf-489", "manual/other/cf-489/x/ckpt"):
        with pytest.raises(ValueError):
            bc.drop_older_optimizers(MemoryS3(), prefix, "x")


def test_the_seed_of_a_new_box_reads_the_card():
    s3 = MemoryS3({f"{PREFIX}/{n}": n.encode() * 9 for n in save(125) + save(150)})
    box = MemoryBox(s3, {f"/box/setup_done_{RUN}": f"run {RUN} code x".encode()})
    assert bc.seed(box, s3, RUN, "/box", print, card=CARD) == f"{RUN}_150k"


# ── The save that a cooldown starts from ─────────────────────────────────────

class CooldownBox(MemoryBox):
    """A box with a successful setup of the cooldown run."""

    def __init__(self, s3, files=None, run=COOLDOWN):
        super().__init__(s3, dict(files or {}))
        self.setup = f"run {run}"

    def run(self, command, stdin=""):
        if command.startswith("cut"):
            return self.out(self.setup if f"setup_done_{COOLDOWN}" in command else "")
        return super().run(command, stdin)


def s3_with(*saves):
    return MemoryS3({f"{PREFIX}/{n}": n.encode() * 9 for names in saves for n in names})


def init(box, s3, lines=None):
    return bc.init(box, s3, RUN, COOLDOWN, 125, "/box", (lines or []).append, card=CARD)


def test_the_init_puts_the_pair_of_125k_under_the_name_of_the_run_script():
    s3 = s3_with(save(100), save(125, start=2), save(150))
    box = CooldownBox(s3)
    init(box, s3)
    assert {p for p in box.files if p.startswith(INIT_DIR)} == {
        f"{INIT_DIR}/{n}" for n in save(125)}
    for new, old in zip(save(125), save(125, start=2)):
        assert box.files[f"{INIT_DIR}/{new}"] == old.encode() * 9
    assert all("secret" not in command for command in box.commands)


def test_the_init_takes_the_last_start_at_125k():
    s3 = s3_with(save(125), save(125, start=2))
    box = CooldownBox(s3)
    init(box, s3)
    assert box.files[f"{INIT_DIR}/{RUN}_125k.pth"] == save(125, start=2)[0].encode() * 9


def test_the_init_needs_the_optimizer_file_of_125k():
    s3 = s3_with([save(125)[0]], save(150))
    with pytest.raises(SystemExit, match="no pair"):
        init(CooldownBox(s3), s3)


def test_the_init_refuses_a_box_with_no_setup_of_the_cooldown():
    s3 = s3_with(save(125))
    with pytest.raises(SystemExit, match="setup_box.sh"):
        init(CooldownBox(s3, run=RUN), s3)


def test_the_init_refuses_a_box_that_holds_the_save():
    s3 = s3_with(save(125))
    with pytest.raises(SystemExit, match="holds a .pth"):
        init(CooldownBox(s3, {f"{INIT_DIR}/{RUN}_125k.pth": b"x"}), s3)


def test_a_failed_download_leaves_no_file_of_the_pair():
    s3 = s3_with(save(125))
    box = CooldownBox(s3)
    box.whole = lambda path: "_optimizer" not in path
    with pytest.raises(SystemExit, match="not the bytes"):
        init(box, s3)
    assert not [p for p in box.files if p.startswith(INIT_DIR)]


# ── The command line ─────────────────────────────────────────────────────────

def test_the_command_line_gives_the_options_to_the_copy(monkeypatch, tmp_path):
    got = {}
    monkeypatch.setattr(bc, "copy_poll", lambda *a, **k: got.update(k))
    monkeypatch.setitem(__import__("sys").modules, "boto3",
                        type("boto3", (), {"client": staticmethod(lambda *a, **k: None)}))
    bc.main(["copy", RUN, "root@box", "22", "--record", str(tmp_path / "r.tsv"),
             "--card", CARD, "--keep-optimizer", "125", "--every-save"])
    assert got == {"card": CARD, "keep": {125}, "every": True}
    got.clear()
    bc.main(["copy", RUN, "root@box", "22", "--record", str(tmp_path / "r.tsv")])
    assert got == {"card": "cf-482", "keep": set(), "every": False}
