"""cf#513: the markdown tables of the ablation report. The 2 ablation tables at 80k with their reference
(the mean of the 2 seeds, plus or minus half their gap), the same tables at the contexts 8,192 and 1,024,
and the table of all the runs. Each value is the geometric mean (GM), over the 97 GIFT-Eval configurations,
of the ratio to the seasonal naive, from eval/<stop>k/<decode>_<sha>/gift_eval_results/all_results.csv of
the run. The script checks each value against the score file of the box and stops on a difference.
    python3 build_tables.py
"""
import csv
import math
import re
from pathlib import Path

CF = Path("/home/jupyter/cf_runs/cf-513")
NAIVE = Path(__file__).resolve().parents[3] / "paper/data/gift_eval/seasonal_naive.csv"
COLUMNS = {"mase": "eval_metrics/MASE[0.5]", "crps": "eval_metrics/mean_weighted_sum_quantile_loss"}
DECODES = {32768: "ts", 8192: "ts_c8192", 1024: "ts_c1024"}

REF_L = "timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
REF_C = "timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
GRU = REF_L + "_ab06_gru"
NO_SPHERE_L = "timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k"
NO_REP_L = "timestral_w32768_d256h8_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
NOREP_C = "timestral_w32768_d256h8_tau25_cw20_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
MATCHED_C = "timestral_w32768_d256h8_tau25_cw20_matched_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"


def read_rows(path):
    """The metric rows of a results CSV, one for each GIFT-Eval configuration."""
    with open(path) as f:
        return {row["dataset"]: row for row in csv.DictReader(f)}


NAIVE_ROWS = read_rows(NAIVE)

# (part, our recipe, replaced by, run) of the L_align table. The reference: [E+Lrep], seeds 1 and 2.
L_TABLE = [
    ("Data", "Forked ARMA series", "No forked ARMA series", REF_L + "_ab01_noarma"),
    ("Data", "Crossfade series", "No crossfade series", REF_L + "_ab02_nocrossfade"),
    ("Data", "Mixup, p = 0.3", "No mixup", REF_L + "_ab03_nomixup"),
    ("Input", "Timestral normalisation", "EWMA normalisation", REF_L + "_ab04_ewma"),
    ("Input", "Timestral patch embedding", "GRU patch embedding", GRU),
    ("Model", "Latent sphere after each stage", "No sphere ([C+Lrep])", NO_SPHERE_L),
    ("Model", "Depthwise causal convolution", "No convolution", REF_L + "_ab08_noconv"),
    ("Model", "No DropKey", "DropKey, p = 0.1", REF_L + "_ab09_dropkey01"),
    ("Model", "No dropout", "Dropout, p = 0.1, in the blocks", REF_L + "_ab10_dropout01"),
    ("Loss", "EMA teacher", "Student targets", REF_L + "_ab11_noema"),
    ("Loss", "SIGReg on e", "No SIGReg on e", REF_L + "_ab12_nosigrege"),
    ("Loss", "SIGReg on h", "No SIGReg on h", REF_L + "_ab13_nosigregh"),
    ("Loss", "L_rep", "No L_rep ([E])", NO_REP_L),
    ("Loss", "EMA teacher and L_rep", "Student targets and no L_rep", REF_L + "_ab16_noema_norep"),
    ("Loss", "SIGReg on e and on h", "No SIGReg at all", REF_L + "_ab17_nosigreg"),
    ("Loss", "EMA ramp 0.99995 to 1", "Constant momentum 0.99995", REF_L + "_ab18_emaconst"),
]
# The contrastive table. The reference: the contrastive loss with the sphere, seeds 1 and 2.
C_TABLE = [
    ("Model", "Latent sphere after each stage", "No sphere", REF_C + "_abC4_nosphere"),
    ("Loss", "Representation positive", "No representation positive", NOREP_C),
    ("Loss", "Default negatives, representation positive", "Matched negatives, no representation positive", MATCHED_C),
    ("Loss", "EMA teacher", "Student targets", REF_C + "_abC5_noema"),
    ("Loss", "SIGReg on e and on h", "No SIGReg at all", REF_C + "_abC6_nosigreg"),
    ("Loss", "EMA ramp 0.99995 to 1", "Constant momentum 0.99995", REF_C + "_abC7_emaconst"),
]


def eval_csv(run, stop, context, eval_dir=None):
    """The results CSV of one run, stop and context, or None. eval_dir: the folder of an extra head."""
    base = CF / run / eval_dir if eval_dir else CF / run / "eval" / f"{stop}k"
    hits = [p for p in sorted(base.glob(f"{DECODES[context]}_*/gift_eval_results/all_results.csv"))
            if context != 32768 or not p.parts[-3].startswith(("ts_c8192", "ts_c1024"))]
    return hits[-1] if hits else None


def gm(path, metric):
    """The GM, over the 97 configurations, of the ratio to the seasonal naive. None while a score runs."""
    rows = read_rows(path)
    if set(rows) != set(NAIVE_ROWS):
        return None
    logs = [math.log(float(rows[c][COLUMNS[metric]]) / float(NAIVE_ROWS[c][COLUMNS[metric]])) for c in rows]
    return math.exp(sum(logs) / len(logs))


def score_file_value(run, stop, context, metric, variant=""):
    """The GM line of the score file that the box wrote, or None."""
    want = (f"{variant}_" if variant else "") + DECODES[context]
    for f in sorted((CF / run / "results_box").glob(f"score_{run}_*.txt")):
        rest = re.sub(r"^r\d+_", "", f.name[len(f"score_{run}_"):-len(".txt")])
        stem, _, after = rest.partition("k_")
        if stem != str(stop) or after.rsplit("_", 1)[0] != want:
            continue
        for line in open(f):
            if line.startswith(f"GM-{metric.upper()} (97 configs):"):
                return float(line.split(":")[1])
    return None


def value(run, stop, context, metric, eval_dir=None, variant=""):
    """One recomputed table value. It must equal the score file within its 4 decimals."""
    path = eval_csv(run, stop, context, eval_dir)
    v = gm(path, metric) if path else None
    s = score_file_value(run, stop, context, metric, variant)
    if v is None or s is None:
        return None
    assert abs(v - s) < 6e-5, (run, stop, context, metric, v, s)
    return v


def reference(ref, seed2, stop, context, metric):
    """(mean of the 2 seeds, their gap) at one stop and context."""
    a, b = value(ref, stop, context, metric), value(seed2, stop, context, metric)
    return (a + b) / 2, abs(a - b)


def cells(run, stop, context, refs, mark=""):
    """The 2 metric cells of one ablation row. Bold, at the context 32,768 only: above the reference mean
    by more than the full seed gap. At the context 1,024 the 2 L_align seeds give the same GM-CRPS, so
    2 seeds do not measure the noise outside the context 32,768."""
    out = []
    for metric in ("mase", "crps"):
        v = value(run, stop, context, metric)
        mean, gap = refs[(stop, context, metric)]
        bold = context == 32768 and v > mean + gap
        out.append(f"**{v:.4f}**{mark}" if bold else f"{v:.4f}{mark}")
    return out


def ablation_table(rows, ref, seed2, ref_label, contexts):
    """One markdown ablation table at 80k. The GRU row uses its 40k scores (its 80k scores come later)."""
    refs = {(s, c, m): reference(ref, seed2, s, c, m) for s in (40, 80) for c in contexts for m in ("mase", "crps")}
    metric_names = [f"GM-MASE {c:,}" for c in contexts]
    head = [x for c, n in zip(contexts, metric_names) for x in (n, n.replace("MASE", "CRPS"))]
    lines = ["| Part | Our recipe | Replaced by | " + " | ".join(head) + " |",
             "|---|---|---|" + "---|" * len(head)]
    ref_cells = [f"{refs[(80, c, m)][0]:.4f} ± {refs[(80, c, m)][1] / 2:.4f}" for c in contexts for m in ("mase", "crps")]
    lines.append(f"| | Reference: {ref_label} | | " + " | ".join(ref_cells) + " |")
    for part, ours, replaced, run in rows:
        stop, mark = (40, "\\*") if run == GRU else (80, "")
        row = [c for ctx in contexts for c in cells(run, stop, ctx, refs, mark)]
        lines.append(f"| {part} | {ours} | {replaced} | " + " | ".join(row) + " |")
    return "\n".join(lines)


def sha_of(run):
    """The code commit of the run, from its score files, or '' before the first score."""
    files = sorted((CF / run / "results_box").glob(f"score_{run}_*.txt"))
    return files[0].stem.rsplit("_", 1)[1] if files else ""


# (name in brackets, run, what it is, steps) of the table of all the runs, then (pending (run, stop) -> text).
ALL_RUNS = [
    ("[C]", "timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k",
     "L_align, no L_rep, no sphere. 6 + 6 layers, width 256, 8 attention heads of 32, patch 16, conv3", "80,000"),
    ("[C+Lrep]", NO_SPHERE_L, "[C] + L_rep (weight 1, no trivial positive)", "80,000"),
    ("[E]", NO_REP_L, "[C] + the latent sphere", "80,000"),
    ("[E+Lrep]", REF_L, "[E] + L_rep. The reference of the L_align ablation, seed 1", "80,000"),
    ("[E+Lrep] seed 2", REF_L + "_ab00_seed2", "[E+Lrep] with seed 2", "80,000"),
    ("[F]", "timestral_w32768_d512h8_align_cov_rep0_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z80k",
     "[E] at width 512 (8 attention heads of 64), muP based on [E]", "80,000"),
    ("[F+Lrep]", "timestral_w32768_d512h8_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z80k",
     "[E+Lrep] at width 512 (8 attention heads of 64), muP based on [E]", "80,000"),
    ("[L9]", "timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z130k",
     "[E+Lrep] at 9 + 9 layers, muP depth based on [E]", "130,000"),
    ("[S64]", "timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k",
     "[E] at 3 + 3 layers, width 64, 4 attention heads of 16", "80,000"),
    ("[S128]", "timestral_w32768_d128h8_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k",
     "[E] at 3 + 3 layers, width 128, 8 attention heads of 16", "80,000"),
    ("[SC64]", "timestral_w32768_d64h4_l3_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k",
     "the contrastive loss with the sphere at 3 + 3 layers, width 64, 4 attention heads of 16", "80,000"),
    ("[SC128b]", "timestral_w32768_d128h4_l3_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k",
     "the contrastive loss with the sphere at 3 + 3 layers, width 128, 4 attention heads of 32", "80,000"),
    ("No forked ARMA series", REF_L + "_ab01_noarma", "[E+Lrep] with no forked ARMA series", "80,000"),
    ("No crossfade series", REF_L + "_ab02_nocrossfade", "[E+Lrep] with no crossfade series", "80,000"),
    ("No mixup", REF_L + "_ab03_nomixup", "[E+Lrep] with no mixup", "80,000"),
    ("EWMA normalisation", REF_L + "_ab04_ewma", "[E+Lrep] with EWMA normalisation", "80,000"),
    ("GRU patch embedding", GRU, "[E+Lrep] with the GRU patch embedding (with the missing-value flags)", "80,000"),
    ("No convolution", REF_L + "_ab08_noconv", "[E+Lrep] with no convolution", "80,000"),
    ("DropKey, p = 0.1", REF_L + "_ab09_dropkey01", "[E+Lrep] with DropKey 0.1", "80,000"),
    ("Dropout, p = 0.1, in the blocks", REF_L + "_ab10_dropout01", "[E+Lrep] with dropout 0.1 in the blocks", "80,000"),
    ("Student targets", REF_L + "_ab11_noema", "[E+Lrep] with student targets (no EMA teacher)", "80,000"),
    ("No SIGReg on e", REF_L + "_ab12_nosigrege", "[E+Lrep] with no SIGReg on e", "80,000"),
    ("No SIGReg on h", REF_L + "_ab13_nosigregh", "[E+Lrep] with no SIGReg on h", "80,000"),
    ("Student targets and no L_rep", REF_L + "_ab16_noema_norep", "[E+Lrep] with no EMA teacher and no L_rep", "80,000"),
    ("No SIGReg at all", REF_L + "_ab17_nosigreg", "[E+Lrep] with no SIGReg at all", "80,000"),
    ("Constant momentum 0.99995", REF_L + "_ab18_emaconst", "[E+Lrep] with the constant EMA momentum 0.99995", "80,000"),
    ("Contrastive", REF_C,
     "the contrastive loss with the sphere on the backbone of [E] (weight 20, tau 2.5). The reference of the "
     "contrastive ablation, seed 1", "80,000"),
    ("Contrastive seed 2", REF_C + "_abC0_seed2", "the contrastive reference with seed 2", "80,000"),
    ("Contrastive seed 3", REF_C + "_abC0_seed3", "the contrastive reference with seed 3", "80,000"),
    ("No representation positive", NOREP_C, "the contrastive reference with no representation positive", "80,000"),
    ("Matched negatives, no representation positive", MATCHED_C,
     "the contrastive reference with matched negatives and no representation positive", "80,000"),
    ("No sphere", REF_C + "_abC4_nosphere", "the contrastive reference with no sphere", "80,000"),
    ("Student targets", REF_C + "_abC5_noema", "the contrastive reference with student targets (no EMA teacher)", "80,000"),
    ("No SIGReg at all", REF_C + "_abC6_nosigreg", "the contrastive reference with no SIGReg at all", "80,000"),
    ("Constant momentum 0.99995", REF_C + "_abC7_emaconst",
     "the contrastive reference with the constant EMA momentum 0.99995", "80,000"),
]
HEAD_ROWS = [("resblock 30k head", "eval_resblock30k", "resblock30k",
              "the resblock head of 30,000 steps on [E+Lrep] at 80k", "head 30,000"),
             ("linear 15k head", "eval_linear15k", "linear15k",
              "the linear head of 15,000 steps on [E+Lrep] at 80k", "head 15,000")]
# The times: the queue plan of the runner (orchestrator/STATE.md, 17:07 to 18:17 UTC on 2026-12-23).
L9 = "timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z130k"
F_LREP = "timestral_w32768_d512h8_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z80k"
PENDING = {(GRU, 80): "about 00:30 UTC 2026-12-24",
           (REF_C + "_abC0_seed3", 10): "about 07:00 UTC 2026-12-24",
           (REF_C + "_abC0_seed3", 20): "about 09:30 UTC 2026-12-24",
           (REF_C + "_abC0_seed3", 40): "about 11:30 UTC 2026-12-24",
           (REF_C + "_abC0_seed3", 80): "about 04:30 UTC 2026-12-24",
           (L9, 20): "about 20:00 UTC 2026-12-23", (L9, 40): "about 22:10 UTC 2026-12-23",
           (L9, 80): "about 00:25 UTC 2026-12-24", (L9, 130): "about 02:45 UTC 2026-12-24",
           (F_LREP, 20): "about 19:30 UTC 2026-12-23", (F_LREP, 40): "about 03:00 UTC 2026-12-24"}
STOPS = (10, 20, 40, 60, 80, 130)


def run_cell(run, stop):
    """'GM-MASE / GM-CRPS' at one stop (context 32,768), the time a pending score comes, or 'not planned'."""
    m, c = value(run, stop, 32768, "mase"), value(run, stop, 32768, "crps")
    if m is not None:
        return f"{m:.4f} / {c:.4f}"
    return PENDING.get((run, stop), "not planned")


def all_runs_table():
    lines = ["| Run | What it is | Code | Steps | " + " | ".join(f"{k}k" for k in STOPS) + " |",
             "|---|---|---|---|" + "---|" * len(STOPS)]
    for name, run, what, steps in ALL_RUNS:
        row = [run_cell(run, k) for k in STOPS]
        lines.append(f"| {name} `{run}` | {what} | {sha_of(run) or 'f2c21236'} | {steps} | " + " | ".join(row) + " |")
    for name, eval_dir, variant, what, steps in HEAD_ROWS:
        m = value(REF_L, 80, 32768, "mase", eval_dir, variant)
        c = value(REF_L, 80, 32768, "crps", eval_dir, variant)
        row = ["not planned"] * 4 + [f"{m:.4f} / {c:.4f}", "not planned"]
        lines.append(f"| {name} `{REF_L}_80k_{variant}` | {what} | f2c21236 | {steps} | " + " | ".join(row) + " |")
    return "\n".join(lines)


def main():
    seed2_l, seed2_c = REF_L + "_ab00_seed2", REF_C + "_abC0_seed2"
    print("## L_align, context 32,768\n")
    print(ablation_table(L_TABLE, REF_L, seed2_l, "[E+Lrep], seeds 1 and 2", (32768,)))
    print("\n## L_align, contexts 8,192 and 1,024\n")
    print(ablation_table(L_TABLE, REF_L, seed2_l, "[E+Lrep], seeds 1 and 2", (8192, 1024)))
    print("\n## Contrastive, context 32,768\n")
    print(ablation_table(C_TABLE, REF_C, seed2_c, "the contrastive loss with the sphere, seeds 1 and 2", (32768,)))
    print("\n## Contrastive, contexts 8,192 and 1,024\n")
    print(ablation_table(C_TABLE, REF_C, seed2_c, "the contrastive loss with the sphere, seeds 1 and 2", (8192, 1024)))
    print("\n## All runs\n")
    print(all_runs_table())


if __name__ == "__main__":
    main()
