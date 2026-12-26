"""cf#513: GM-MASE and GM-CRPS by training step, at the contexts 32,768, 8,192 and 1,024, for each horizon term (all,
short, medium, long), one figure for each metric. Our runs and the Timestral baselines. The curves of [E+Lrep] and of
the contrastive reference are the means of their seeds (2 and 3 seeds), at the stops that every seed holds.
A run with no score yet keeps its legend entry. Run it again to
update: python3 plot_scores_by_horizon.py
The script reads files outside the repository:
- the branch origin/feature/contrastive-forecasting-513-sigrege01 of the clone /home/jupyter/contrastive-forecasting,
  else the worktree /home/jupyter/cf_runs/cf-513/orch_wt (LOCAL)
- the score files that the runners of the rented machines copy to /home/jupyter/cf_runs/cf-513/<run>/results_box/
- the Timestral score folders in /home/jupyter/rnd_runs/timestral-reproduction-25/score_runs_box (BOX)"""
import csv
import io
import subprocess
import re
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

CLONE = "/home/jupyter/contrastive-forecasting"
BRANCH = "origin/feature/contrastive-forecasting-513-sigrege01"
RESULTS = "reports/2026-12-01_timestral_backbone/results"
LOCAL = Path("/home/jupyter/cf_runs/cf-513/orch_wt") / RESULTS
BOX = Path("/home/jupyter/rnd_runs/timestral-reproduction-25/score_runs_box")
OUT = Path(__file__).with_name("scores_by_horizon.png")   # _mase.png, _crps.png, .csv
TERMS = ("all", "short", "medium", "long")
CONTEXTS = ((32768, "ts"), (8192, "ts_c8192"), (1024, "ts_c1024"))   # (context, our decode)

# The references of the 2 ablations, shared by the other figure scripts.
REF_L = "timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"   # [E+Lrep]
REF_C = "timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"    # contrastive + sphere
C1_RUN = "timestral_w32768_d256h8_tau25_cw20_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
# The seeds of the 2 references. A tuple of runs in place of a run name draws the mean of the seeds.
REF_L_SEEDS = (REF_L, REF_L + "_ab00_seed2")
REF_C_SEEDS = (REF_C, REF_C + "_abC0_seed2", REF_C + "_abC0_seed3")

# (code name, label, run, hue, line, marker). Ours: the scores.csv of the report on the branch.
OURS = [
    ("[C]", "ours · 6 + 6 layers · width 256 · 8 heads of 32 · patch 16 · conv3 · L_align, no L_rep",
     "timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k", "#8d0765", "-", "*"),
    ("[C+Lrep]", "ours · as [C] + L_rep 1, no trivial positive",
     "timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k", "#f781bf", "-", "o"),
    ("[R32]", "ours · 8 + 8 layers · width 192 · 8 heads of 24 · patch 16 · conv3 · L_align + L_rep 1, no trivial positive",
     "timestral_w32768_d192h8_l8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k", "#ccb501", "-", "p"),
    ("[E]", "ours · [C] + latent sphere (h and f on the sphere, e and the query tokens free)",
     "timestral_w32768_d256h8_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k", "#5d089b", "-", "h"),
    ("[E+Lrep]", "ours · [E] + L_rep 1, no trivial positive · mean of 2 seeds",
     REF_L_SEEDS, "#f329f3", "-", "d"),
    ("[F]", "ours · [E] at width 512 (8 heads of 64), muP based on [E]",
     "timestral_w32768_d512h8_align_cov_rep0_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z80k", "#5d089b", "--", "^"),
    ("[F+Lrep]", "ours · [E+Lrep] at width 512 (8 heads of 64), muP based on [E]",
     "timestral_w32768_d512h8_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z80k", "#f329f3", "--", "v"),
    ("[S64]", "ours · as [E] at 3 + 3 layers · width 64 · 4 heads of 16",
     "timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k", "#3b4cc0", "-", "s"),
    ("[SC64]", "ours · the contrastive loss with the sphere at 3 + 3 layers · width 64 · 4 heads of 16",
     "timestral_w32768_d64h4_l3_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k", "#3b4cc0", "--", "v"),
    ("[SC128b]", "ours · the contrastive loss with the sphere at 3 + 3 layers · width 128 · 4 heads of 32",
     "timestral_w32768_d128h4_l3_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k", "#e66101", "--", "^"),
    ("[S128]", "ours · as [E] at 3 + 3 layers · width 128 · 8 heads of 16",
     "timestral_w32768_d128h8_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k", "#e66101", "-", "D"),
    ("[S64+Lrep]", "ours · [S64] + L_rep 1, no trivial positive",
     "timestral_w32768_d64h4_l3_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k", "#f329f3", "-", "d"),
    ("[S64-muP-1.45M]", "ours · [S64] at width 128 (4 heads of 32), muP based on [S64]",
     "timestral_w32768_d128h4_l3_align_cov_rep0_sphere_mups64_p16_scratch_emaramp_b64_fb64_d2z80k", "#008856", "-",
     "^"),
]
# Timestral: the summary.csv of each score folder <name>-step<k>[-ctx<context>]
TIMESTRAL = [
    ("Timestral 32k conv3", "window 32,768 · 8 layers · width 192 · 8 heads of 24 · patch 32 · conv3",
     "moirai_cov8h_d2z_32k_conv3", "#008856", "-", "v"),
    ("Timestral 32k", "window 32,768 · 8 layers · width 192 · 8 heads of 24 · patch 32 · no conv",
     "moirai_cov8h_d2z_32k", "#17becf", "-", "^"),
    ("Timestral 8k conv3", "window 8,192 · 8 layers · width 192 · 8 heads of 24 · patch 32 · conv3",
     "moirai_cov8h_d2z_conv3", "#9467bd", "-", "v"),
    ("Timestral 8k", "window 8,192 · 8 layers · width 192 · 8 heads of 24 · patch 32 · no conv",
     "moirai_cov8h_d2z", "#654522", "-", "<"),
    ("Timestral w256 6L", "window 32,768 · 6 layers · width 256 · 8 heads of 32 · patch 32 · conv3",
     "moirai_cov8h_d2z_32k_conv3_flip_w256_6l", "#A1CAF1", "-", "P"),
    ("Timestral w256 12L", "window 32,768 · 12 layers · width 256 · 8 heads of 32 · patch 32 · conv3",
     "moirai_cov8h_d2z_32k_conv3_flip_w256_12l", "#d62728", "-", "X"),
]


def branch_csv(run):
    """The rows of results/<run>/scores.csv on the branch, else in the local worktree, else none."""
    p = subprocess.run(["git", "-C", CLONE, "show", f"{BRANCH}:{RESULTS}/{run}/scores.csv"],
                       capture_output=True, text=True)
    if p.returncode == 0:
        return list(csv.DictReader(io.StringIO(p.stdout)))
    local = LOCAL / run / "scores.csv"
    return list(csv.DictReader(open(local))) if local.exists() else []


BOXRES = Path("/home/jupyter/cf_runs/cf-513")


def box_points(run, decode, term, metric):
    """[(step k, value)] from the score files that the box runners copy to elisa:
    $CF/<run>/results_box/score_<run>_<k>k_<decode>_<sha>.txt (the lines GM-MASE (97 configs): v and
    short (55 configs): GM-MASE v, GM-CRPS v)."""
    pts = {}
    for f in sorted((BOXRES / run / "results_box").glob(f"score_{run}_*k_*.txt")):
        rest = f.name[len(f"score_{run}_"):]                  # [r<n>_]<k>k_<decode>_<sha>.txt
        rest = re.sub(r"^r\d+_", "", rest)                     # r2_: a resumed run
        k, _, after = rest.partition("k_")
        if not k.isdigit() or after.rsplit("_", 1)[0] != decode:
            continue
        for line in open(f):
            if term == "all" and line.startswith(f"GM-{metric.upper()} (97 configs):"):
                pts[int(k)] = float(line.split(":")[1])
            elif line.startswith(f"{term} ("):
                part = line.split(f"GM-{metric.upper()} ")[1]
                pts[int(k)] = float(part.split(",")[0])
    return sorted(pts.items())


def ours_points(run, decode, term, metric):
    """[(step k, value)] of one run, decode, term (all: gm_<metric>, else <term>_gm_<metric>): the scores.csv
    of the branch, completed by the score files of the boxes for the stops it does not hold yet."""
    col = f"gm_{metric}" if term == "all" else f"{term}_gm_{metric}"
    rows = {int(r["stop_k"]): float(r[col]) for r in branch_csv(run) if r["decode"] == decode and r.get(col)}
    for k, v in box_points(run, decode, term, metric):
        rows.setdefault(k, v)
    return sorted(rows.items())


def mean_points(runs, decode, term, metric):
    """[(step k, mean of the seed runs)] at each stop that every seed holds."""
    per = [dict(ours_points(r, decode, term, metric)) for r in runs]
    stops = sorted(set.intersection(*(set(p) for p in per)))
    return [(k, sum(p[k] for p in per) / len(per)) for k in stops]


def pts_of(run, decode, term, metric):
    """The points of one run name, or the seed mean of a tuple of runs."""
    if isinstance(run, tuple):
        return mean_points(run, decode, term, metric)
    return ours_points(run, decode, term, metric)


def timestral_points(name, context, term, metric):
    pts = []
    for k in range(10, 81, 10):
        folder = BOX / (f"{name}-step{k * 1000}" + ("" if context == 8192 else f"-ctx{context}"))
        if (folder / "summary.csv").exists():
            row = next((r for r in csv.DictReader(open(folder / "summary.csv")) if r["term"] == term), None)
            if row:
                pts.append((k, float(row[f"gm_relative_{metric}"])))
    return pts


def series():
    """(code, label, hue, line, marker, points[(context, term, metric)])."""
    out = []
    for code, label, run, hue, line, marker in OURS:
        pts = {(c, t, m): pts_of(run, d, t, m) for c, d in CONTEXTS for t in TERMS for m in ("mase", "crps")}
        out.append((code, label, hue, line, marker, pts))
    for code, label, name, hue, line, marker in TIMESTRAL:
        pts = {(c, t, m): timestral_points(name, c, t, m) for c, _ in CONTEXTS for t in TERMS for m in ("mase", "crps")}
        out.append((code, label, hue, line, marker, pts))
    return out


def status(pts):
    stops = sorted({k for v in pts.values() for k, _ in v})
    return "no score yet" if not stops else "stops " + ", ".join(str(k) for k in stops) + "k"


def draw(runs, metric, table):
    """One figure: rows = horizon terms, columns = contexts."""
    fig, axes = plt.subplots(len(TERMS), len(CONTEXTS), figsize=(20, 19), sharex=True)
    for i, term in enumerate(TERMS):
        for j, (ctx, _) in enumerate(CONTEXTS):
            ax = axes[i, j]
            for code, label, hue, line, marker, pts in runs:
                p = pts[(ctx, term, metric)]
                if p:
                    ax.plot(*zip(*p), color=hue, ls=line, marker=marker, lw=2, ms=7,
                            mfc="white" if code.startswith("Timestral") else hue, mew=1.6)
                    table += [(code, ctx, term, metric, k, v) for k, v in p]
            ax.grid(color="#e7e7e7")
            ax.spines[["top", "right"]].set_visible(False)
            if i == 0:
                ax.set_title(f"context {ctx:,} values", fontsize=12)
            if j == 0:
                ax.set_ylabel(f"GM-{metric.upper()}, {term} horizons\n(lower is better)", fontsize=11)
            if i == len(TERMS) - 1:
                ax.set_xlabel("training step (thousands)")
            ax.set_xticks(range(10, 81, 10))
    handles = [Line2D([], [], color=h, ls=l, marker=mk, lw=2, ms=7, mew=1.6,
                      mfc="white" if c.startswith("Timestral") else h) for c, _, h, l, mk, _ in runs]
    labels = [f"{code} {label} — {status(pts)}" for code, label, _, _, _, pts in runs]
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.005), ncol=2, frameon=False, fontsize=9)
    fig.suptitle(f"GM-{metric.upper()} by step at the contexts 32,768, 8,192 and 1,024, by horizon term · "
                 "window 32,768 · ours: backbone + D2Z 15k head, Timestral decode", fontsize=12)
    fig.tight_layout(rect=(0, 0.13, 1, 0.97))
    out = OUT.with_name(f"{OUT.stem}_{metric}.png")
    fig.savefig(out, dpi=90)
    print(out)


def main():
    runs = series()
    table = []
    for metric in ("mase", "crps"):
        draw(runs, metric, table)
    draw_focus(runs)
    draw_contrastive(runs)
    draw_scaling(runs)
    draw_small(runs)
    with open(OUT.with_suffix(".csv"), "w", newline="") as f:
        csv.writer(f).writerows([("run", "context", "term", "metric", "stop_k", "value")] + table)
    for code, _, _, _, _, pts in runs:
        print(f"{code}: {status(pts)}")


FOCUS = ("[C]", "[C+Lrep]", "[E]", "[E+Lrep]", "Timestral w256 6L", "Timestral w256 12L")


def draw_focus(runs):
    """The base-model choice: the 4 candidates and the 2 Timestral runs of the same width."""
    draw_all_horizons([r for r in runs if r[0] in FOCUS], "scores_base_model.png",
                      "the base model: [C], [C+Lrep], [E] (= [C] + sphere), [E+Lrep], and Timestral at width 256")


def draw_scaling(runs):
    """[F] and [F+Lrep] (width 512, muP based on [E]) against [E] and [E+Lrep] (width 256): same hue for the same
    losses, a dashed line at width 512."""
    draw_all_horizons([r for r in runs if r[0] in ("[E]", "[E+Lrep]", "[F]", "[F+Lrep]")], "scores_scaling_F.png",
                      "[F] and [F+Lrep] (dashed, width 512, 8 attention heads of 64, muP based on [E]) "
                      "against [E] and [E+Lrep]")


def draw_small(runs):
    """The small models at 3 + 3 layers: L_align (solid) against the contrastive loss (dashed), same hue per width."""
    draw_all_horizons([r for r in runs if r[0] in ("[S64]", "[S64+Lrep]", "[S64-muP-1.45M]", "[SC64]", "[S128]",
                                                   "[SC128b]")], "scores_small_models.png",
                      "small models (3 + 3 layers): L_align [S64], [S64+Lrep], [S128] and [S64-muP-1.45M] (solid) "
                      "against the contrastive loss [SC64], [SC128b] (dashed)")


# The contrastive loss with the sphere, on the backbone of [E]: the reference and 2 of its ablations
# (code, label, run, hue, line, marker).
CONTRASTIVE = [
    ("contrastive reference", "ours · [E] with the contrastive loss, with the representation positive · mean of 3 seeds",
     REF_C_SEEDS, "#0072b2", "-", "^"),
    ("matched negatives, no representation positive", "ours · the contrastive reference with matched negatives and no representation positive",
     "timestral_w32768_d256h8_tau25_cw20_matched_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k", "#e69f00", "-",
     "v"),
    ("no representation positive", "ours · the contrastive reference with no representation positive (row C1)",
     "timestral_w32768_d256h8_tau25_cw20_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k", "#009e73", "-", "s"),
]
BASES = ("[C]", "[C+Lrep]", "[E]", "[E+Lrep]")


def draw_contrastive(runs):
    """The contrastive reference and 2 of its ablations against the 4 runs with L_align: [C], [C+Lrep], [E], [E+Lrep]."""
    extra = [(code, label, hue, line, marker,
              {(c, "all", m): pts_of(run, d, "all", m) for c, d in CONTEXTS for m in ("mase", "crps")})
             for code, label, run, hue, line, marker in CONTRASTIVE]
    draw_all_horizons([r for r in runs if r[0] in BASES] + extra, "scores_contrastive_sphere.png",
                      "the contrastive reference and 2 of its ablations (the contrastive loss, with the sphere) "
                      "against [C], [C+Lrep], [E] and [E+Lrep] (L_align)")


def step_ticks(runs):
    """The step ticks: 10k to 80k, and 130k only when a run of the figure has a point after 80k."""
    late = any(k > 80 for *_, pts in runs for points in pts.values() for k, _ in points)
    return [*range(10, 81, 10)] + ([130] if late else [])


def draw_all_horizons(runs, name, title):
    """One figure of all horizons: rows = GM-MASE and GM-CRPS, columns = contexts."""
    ticks = step_ticks(runs)
    fig, axes = plt.subplots(2, len(CONTEXTS), figsize=(18, 9.5), sharex=True)
    for i, metric in enumerate(("mase", "crps")):
        for j, (ctx, _) in enumerate(CONTEXTS):
            ax = axes[i, j]
            for code, label, hue, line, marker, pts in runs:
                p = pts[(ctx, "all", metric)]
                if p:
                    ax.plot(*zip(*p), color=hue, ls=line, marker=marker, lw=2.4, ms=9, mew=1.6,
                            mfc="white" if code.startswith("Timestral") else hue)
            ax.grid(color="#e7e7e7")
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_xticks(ticks)
            if i == 0:
                ax.set_title(f"context {ctx:,} values", fontsize=12)
            if j == 0:
                ax.set_ylabel(f"GM-{metric.upper()}, all horizons\n(lower is better)", fontsize=11)
            if i == 1:
                ax.set_xlabel("training step (thousands)")
    handles = [Line2D([], [], color=h, ls=l, marker=mk, lw=2.4, ms=9, mew=1.6,
                      mfc="white" if c.startswith("Timestral") else h) for c, _, h, l, mk, _ in runs]
    labels = [f"{code} {label} — {status(pts)}" for code, label, _, _, _, pts in runs]
    # One column when a label is too wide for two columns, so that no label is cut.
    ncol = 1 if max(len(t) for t in labels) > 95 else 2
    rows = -(-len(labels) // ncol)
    fig.legend(handles, labels, loc="lower center", ncol=ncol, frameon=False, fontsize=9.5)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=(0, 0.035 + 0.026 * rows, 1, 0.96))
    out = OUT.with_name(name)
    fig.savefig(out, dpi=90)
    print(out)


if __name__ == "__main__":
    main()
