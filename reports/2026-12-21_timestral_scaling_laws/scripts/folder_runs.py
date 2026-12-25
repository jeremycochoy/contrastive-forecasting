"""The scored runs: the runs of details.json, and the runs that details.json does not have yet (cf #513, from
2026-12-21): the 5 runs of LABELS, then each other run folder of RUN_ROOT with a score at the full window. The scores
of the second group come from the score files of each run folder (results_box): the Timestral decode at the full
window, on all 97 GIFT-Eval configurations. The newest file of a stop wins. A run of details.json with the name of a
folder run gives way to the folder run, which has the newest stops."""
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from timestral_configs import first_command, run_settings, train_logs
from timestral_runs import RUN_ROOT, all_scores, load_run_commands, run_record, stitch_segments

LABELS = {  # run folder: its label. All: L_align with covariates, batch 64, window 32,768, D2Z over 80,000 steps
    'timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k':
        'the width-64 run with 3 + 3 layers and the latent sphere',
    'timestral_w32768_d128h8_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k':
        'the width-128 run with 3 + 3 layers and the latent sphere',
    'timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k':
        'the width-256 run with L_rep 1 and forecast blocks of up to 1,024 values',
    'timestral_w32768_d256h8_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k':
        'the width-256 run with the latent sphere',
    'timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k':
        'the width-256 run with the latent sphere and L_rep 1',
}
# Runs that train now: the loss plot draws them before their first score
TRAINING = ['timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_depthmup_p16_scratch_emaramp_b64_fb64_d2z130k']
ALL_CONFIGS = '97'
SCORE_LINE = re.compile(r'^(GM-MASE|GM-CRPS) \((\d+) configs\): ([\d.]+)$', re.M)
FULL_WINDOW_FILE = re.compile(r'(?:r\d+_)?(\d+)k_ts_[0-9a-f]+\.txt')  # a file of a shorter context has _c<context>
NAME_WORDS = [(r'd(\d+)h\d+', 'width {}'), (r'l(\d+)', '{0} + {0} layers'), (r'align', 'L_align'),
              (r'tau(\d)(\d)', 'contrastive loss, tau {}.{}'), (r'cw(\d+)', 'weight {}'), (r'matched', 'matched negatives'),
              (r'norep', 'no representation pair'), (r'rep1c', 'L_rep 1'), (r'rep0', 'no L_rep'),
              (r'sphere', 'latent sphere'), (r'mupe', 'muP'), (r'depthmup', 'Depth-muP')]


def stop_scores(folder):
    """{stop in thousands of steps: (GM-MASE, GM-CRPS)} of the Timestral decode at the full window."""
    prefix, stops = f'score_{folder.name}_', {}
    for path in sorted((folder / 'results_box').glob(prefix + '*.txt'), key=lambda p: p.stat().st_mtime):
        match, text = FULL_WINDOW_FILE.fullmatch(path.name[len(prefix):]), path.read_text()
        values = {metric: float(v) for metric, configs, v in SCORE_LINE.findall(text) if configs == ALL_CONFIGS}
        if match and 'context full' in text and len(values) == 2:
            stops[int(match.group(1))] = (values['GM-MASE'], values['GM-CRPS'])
    return stops


def folder_names():
    """The runs of LABELS, then the other run folders that details.json does not have, with a score at the full
    window or in TRAINING."""
    known = {Path(name).name for name in load_run_commands()} | set(LABELS)
    found = [p.name for p in sorted(RUN_ROOT.glob('timestral_*')) if p.is_dir() and p.name not in known
             and (p.name in TRAINING or stop_scores(p))]
    return list(LABELS) + found


def run_label(name):
    """The label of LABELS, else the parts of the run name in words, for example 'width 256, L_align, L_rep 1, latent
    sphere, ablation row 01 (noarma)'."""
    if name in LABELS:
        return LABELS[name]
    base, _, ablation = name.partition('_ab')
    words = [text.format(*m.groups()) for part in base.split('_') for pattern, text in NAME_WORDS
             if (m := re.fullmatch(pattern, part))]
    if ablation:
        row, _, change = ablation.partition('_')
        words.append(f'ablation row {row} ({change})')
    return ', '.join(words)


def folder_loss_runs():
    """The loss records (timestral_runs.run_record) of the folder runs whose losses details.json does not have."""
    known = {Path(name).name for name in load_run_commands()}
    return [run_record(name, ' '.join(first_command(train_logs(RUN_ROOT / name))[1]))
            for name in folder_names() if name not in known]


def folder_scores():
    """The score records of the folder runs, in the form of timestral_runs.score_record, with the parameters, the
    resolved settings and the last step of the losses. A run with no score yet is left out."""
    names = folder_names()
    settings, records = run_settings(names), []
    for name in names:
        setting, stops = settings[name], stop_scores(RUN_ROOT / name)
        if not stops:
            continue
        steps = 1000 * np.array(sorted(stops))
        mase, crps = (np.array([stops[s // 1000][i] for s in steps]) for i in (0, 1))
        records.append({'name': name, 'kind': setting['args']['loss'], 'decode': 'ts', 'samples':
                        steps * setting['args']['batch_size'], 'steps': steps, 'gm_mase': mase, 'gm_crps': crps,
                        'parameters': setting['parameters'], 'setting': setting,
                        'last_step': int(stitch_segments(RUN_ROOT / name)['step'].iloc[-1])})
    return records


def scored_runs():
    """The runs of details.json and the folder runs, each run once."""
    folders = folder_scores()
    names = {r['name'] for r in folders}
    return [r for r in all_scores() if r['name'] not in names] + folders
