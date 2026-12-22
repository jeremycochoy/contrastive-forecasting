"""Training-loss records of the cf runs with the Timestral backbone (cf #513)."""
import functools
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

RUN_ROOT = Path('/home/jupyter/cf_runs/cf-513')
CF_CLONE = Path('/home/jupyter/contrastive-forecasting')
REPORT_BRANCH = 'origin/feature/contrastive-forecasting-513-sigrege01'
DETAILS_PATH = 'reports/2026-12-01_timestral_backbone/details.json'

# Runs outside details.json: a run stopped early on an order of the user, and the elisa run with L_rep 1 (its
# scores: folder_runs.py).
EXTRA_RUNS = {
    'timestral_w32768_d192h8_align_cov_rep0_scratch_b256_emafixed_stopped': '--batch-size 256',
    'elisa_train/timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k': '--batch-size 64',
}
# A second stage starts from a save of another run: its samples add to the samples of that save.
SECOND_STAGES = {
    'timestral_w8192_align_rep1c_cov_d2z80k': ('timestral_w8192_align_rep1c_synth', 80_000),
    'timestral_w8192_align_cov_rep0_d2z80k': ('timestral_w8192_align_rep1c_synth', 80_000),
    'timestral_w32768_d192h8_align_cov_rep0_phase2_d2z80k': ('timestral_w8192_d192h8_align_cov_rep0_scratch_d2z80k', 80_000),
}


@functools.lru_cache(maxsize=1)
def load_details():
    """details.json of the #513 report, read from the report branch."""
    text = subprocess.run(['git', '-C', str(CF_CLONE), 'show', f'{REPORT_BRANCH}:{DETAILS_PATH}'],
                          capture_output=True, text=True, check=True).stdout
    return json.loads(text)


def load_run_commands():
    """Map each run folder to its training command (details.json, plus the extra runs)."""
    commands = {name: run['command'] for name, run in load_details()['runs'].items()}
    return {**commands, **EXTRA_RUNS}


def batch_size(command):
    match = re.search(r'--batch-size (\d+)', command)
    return int(match.group(1)) if match else 256


def read_segment(path):
    """One losses CSV; the live run can end with a partial line."""
    frame = pd.read_csv(path, on_bad_lines='skip')
    return frame.apply(pd.to_numeric, errors='coerce').dropna(subset=['step'])


def stitch_segments(run_folder):
    """Join the CSVs of the starts of a run: a resume replaces the rows from its first step on."""
    paths = sorted((run_folder / 'checkpoints').glob('*_losses.csv'))
    segments = [s for s in (read_segment(p) for p in paths if p.stat().st_size > 0) if len(s)]
    segments.sort(key=lambda s: s['step'].iloc[0])
    kept = [s[s['step'] < nxt['step'].iloc[0]] for s, nxt in zip(segments, segments[1:])]
    return pd.concat(kept + segments[-1:], ignore_index=True)


def main_loss(frame, kind):
    """The contrastive term l_joint or the L_align term. The first runs log one column per
    distance (l_align_d0 to l_align_d3), and the term is their mean, as in the total loss."""
    column = 'l_joint' if kind == 'contrastive' else 'l_align'
    if column in frame:
        return frame[column].to_numpy()
    return frame.filter(regex=rf'^{column}_d\d+$').mean(axis=1).to_numpy()


def run_record(name, command):
    """Steps, samples and main loss term of one run."""
    frame = stitch_segments(RUN_ROOT / name)
    kind = 'contrastive' if frame.filter(regex=r'^l_joint').shape[1] else 'align'
    parent, parent_step = SECOND_STAGES.get(name, (None, 0))
    offset = parent_step * batch_size(load_run_commands()[parent]) if parent else 0
    samples = offset + frame['step'].to_numpy() * batch_size(command)
    loss = main_loss(frame, kind)
    minimum = contrastive_minimum(name, command, frame) if kind == 'contrastive' else np.zeros(len(frame))
    tau = contrastive_tau(command) if kind == 'contrastive' else None
    return {'name': Path(name).name, 'folder': name, 'kind': kind, 'samples': samples, 'loss': loss,
            'minimum': minimum, 'tau': tau,
            'last_step': int(frame['step'].iloc[-1]), 'batch': batch_size(command)}


def all_runs():
    return [run_record(name, command) for name, command in load_run_commands().items()]


def log_binned(samples, values, bins_per_decade=25):
    """Mean of each log-spaced bin of samples, for a readable log-log line."""
    edges = 10 ** np.arange(np.floor(np.log10(samples.min())),
                            np.log10(samples.max()) + 1 / bins_per_decade, 1 / bins_per_decade)
    bin_index = np.digitize(samples, edges)
    groups = pd.DataFrame({'bin': bin_index, 'x': samples, 'y': values}).groupby('bin')
    means = groups.mean()
    return means['x'].to_numpy(), means['y'].to_numpy()


def full_context_scores(name):
    """The GIFT-Eval scores of the head at each stop, at the full window of the run.
    The decode is the Timestral decode when the run has it, else B4."""
    rows = load_details()['runs'].get(name, {}).get('scores', {}).get('rows', [])
    decode = 'ts' if any(r['decode'] == 'ts' for r in rows) else 'b4'
    frame = pd.DataFrame([r for r in rows if r['decode'] == decode])
    if frame.empty:
        return frame
    frame = frame[['stop_k', 'gm_mase', 'gm_crps']].astype(float).assign(decode=decode)
    return frame.sort_values('stop_k').reset_index(drop=True)


def score_record(name, command, kind):
    """Samples, total steps and scores at each stop of one run."""
    scores = full_context_scores(name)
    if scores.empty:
        return None
    parent, parent_step = SECOND_STAGES.get(name, (None, 0))
    offset = parent_step * batch_size(load_run_commands()[parent]) if parent else 0
    steps = scores['stop_k'].to_numpy() * 1000
    return {'name': name, 'kind': kind, 'decode': scores['decode'].iloc[0],
            'samples': offset + steps * batch_size(command), 'steps': parent_step + steps,
            'gm_mase': scores['gm_mase'].to_numpy(), 'gm_crps': scores['gm_crps'].to_numpy()}


def all_scores():
    kinds = {run['name']: run['kind'] for run in all_runs()}
    records = [score_record(name, command, kinds[Path(name).name])
               for name, command in load_run_commands().items()]
    return [r for r in records if r is not None]


# The minimum of the contrastive loss that a model can reach: each positive pair at cosine 1, and the
# negatives at cosine 0 on average. The negatives are the keys of the other tokens of the batch: their
# mean cosine to an anchor is at least -1/(K-1), about 0 (cf #513 orchestrator, 2026-12-21). The trainer
# logs it as l_floor = log(1 + K e^(-1/tau) / P). A run with no l_floor gets it from the K / P of a run
# with the same data and pairs.
FLOOR_REFERENCE = 'timestral_w4096_tau25_cw20'  # window 4,096, batch 256, default negatives, representation pair
PROBE_ROOT = Path('/home/jupyter/cf_runs/timestral_curves/floor_probe')
# The window-1,024 run with blocks of 1 to 8 patches gets l_floor from a short CPU run at its settings. The run
# timestral_query_tau03 has no floor: its code logged 4 fractions, one per distance, each with its own K, and
# its loss ends 1.0 below the floor of the CPU run. It stays out of the floor panel.
PROBE_RUNS = {'timestral_dhf8_tau03': 'w1024_fb8'}
NO_FLOOR = {'timestral_query_tau03'}


def contrastive_tau(command):
    match = re.search(r'--tau ([\d.]+)', command)
    return float(match.group(1)) if match else 0.3


def floor_at(ratio, tau):
    """log(1 + K e^(-1/tau) / P) for the ratio K / P of each step."""
    return np.log1p(ratio * np.exp(-1 / tau))


def first_resume_step(run_folder):
    """The first step of the second start of a run (its first resume), or infinity."""
    paths = [p for p in (run_folder / 'checkpoints').glob('*_losses.csv') if p.stat().st_size > 0]
    starts = sorted(read_segment(p)['step'].iloc[0] for p in paths)
    return starts[1] if len(starts) > 1 else np.inf


def mixup_mean_ratio(floor_frame, tau):
    """K / P for each mixup flag: the mean over the steps with that flag. A mixup step has a smaller K."""
    return {flag: float(np.expm1(group['l_floor']).mean()) * np.exp(1 / tau)
            for flag, group in floor_frame.groupby('mixup_applied')}


def derived_ratio(name, frame):
    """K / P at each step of a run that logs no l_floor. At window 4,096: the weight-20 run (tau 2.5), whose
    batches match at each step until the first resume of either run, then the mean of the same mixup flag.
    At window 1,024: the mean of the same mixup flag in a short CPU run of the trainer."""
    flags = frame['mixup_applied'].to_numpy()
    if name in PROBE_RUNS:
        probe = read_segment(PROBE_ROOT / PROBE_RUNS[name] / f'{PROBE_RUNS[name]}_losses.csv')
        return np.vectorize(mixup_mean_ratio(probe, 0.3).get)(flags)
    reference = stitch_segments(RUN_ROOT / FLOOR_REFERENCE)
    steps = frame['step'].to_numpy()
    exact = np.expm1(reference.set_index('step')['l_floor'].reindex(steps).to_numpy()) * np.exp(1 / 2.5)
    by_flag = np.vectorize(mixup_mean_ratio(reference, 2.5).get)(flags)
    aligned_until = min(first_resume_step(RUN_ROOT / name), first_resume_step(RUN_ROOT / FLOOR_REFERENCE))
    return np.where(steps < aligned_until, exact, by_flag)


def contrastive_minimum(name, command, frame):
    """l_floor at each step of a run: the logged value, else the floor of the same batch in a reference."""
    if 'l_floor' in frame:
        return frame['l_floor'].to_numpy()
    if name in NO_FLOOR:
        return np.full(len(frame), np.nan)
    return floor_at(derived_ratio(name, frame), contrastive_tau(command))
