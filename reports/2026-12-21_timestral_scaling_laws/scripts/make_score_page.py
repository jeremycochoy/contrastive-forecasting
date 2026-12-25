"""An HTML page of figure 2 (head score against samples, log-log): hover a point to see the settings
of its run and the scores of its stop. One self-contained file: Plotly inline, data inline."""
import html
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import plotly
import plotly.graph_objects as go
from matplotlib import cm, colors
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).parent))
from timestral_configs import run_settings
from timestral_runs import SECOND_STAGES, all_runs, all_scores, load_details

OUT = Path('/home/jupyter/cf_runs/timestral_curves/score_vs_samples.html')
STEP_RANGE = (np.log10(1e4), np.log10(1.7e5))
STEP_TICKS = [1e4, 2e4, 4e4, 8e4, 1.66e5]
VIRIDIS = [cm.viridis(v) for v in np.linspace(0.12, 0.92, 11)]
COLORSCALE = [[i / 10, colors.to_hex(c)] for i, c in enumerate(VIRIDIS)]
METRICS = {'gm_mase': ('GM-MASE (lower is better)', (0.755, 1.10), [0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1]),
           'gm_crps': ('GM-CRPS (lower is better)', (0.53, 0.79), [0.55, 0.6, 0.65, 0.7, 0.75])}
NAMES = {'align': 'L_align', 'contrastive': 'contrastive loss'}
# The behaviour of the code before a flag existed: the later default of that flag (details.json of the report).
OLD_CODE_DEFAULTS = dict(window=1024, patch=16, ema_schedule='ramp', rep_positive='pair', contrastive_weight=4.0,
                         representation_pair='true', forecast_negatives='forecasts-rows', covariates=False)
SCHEDULES = {'constant': 'then constant', 'linear': 'then a linear decay to 0 at the last step (D2Z)',
             'cosine': 'then a cosine decay to 0'}


def step_color(steps):
    value = (np.log10(steps) - STEP_RANGE[0]) / (STEP_RANGE[1] - STEP_RANGE[0])
    return colors.to_hex(cm.viridis(0.12 + 0.8 * float(np.clip(value, 0, 1))))


def teacher_text(args):
    if args.get('ema_tau') == 0:
        return 'none (the teacher copies the student)'
    if args.get('ema_schedule') == 'constant':
        return f"EMA fixed at {args['ema_tau']:g}"
    return f"EMA ramp from {args['ema_tau']:g} to 1 at the last step"


def loss_rows(args):
    if args['loss'] == 'contrastive':
        rows = [('contrastive weight', f"{args['contrastive_weight']:g}"), ('temperature tau', f"{args['tau']:g}"),
                ('representation pair', 'yes' if args.get('representation_pair', 'true') == 'true' else 'no'),
                ('negatives of the forecast', 'matched' if args.get('forecast_negatives') == 'matched'
                 else 'next forecasts and other rows')]
    else:
        rep = args.get('rep_weight') or 0
        rows = [('L_align weight', f"{4 * args['align_weight']:g} (4 x {args['align_weight']:g})"),
                ('L_rep weight', f'{rep:g}' + (', positive pair removed' if args.get('rep_positive') == 'constant'
                                               and rep else '')),
                ('L_rep temperature', f"{args['tau']:g}")]
    return [('loss', NAMES[args['loss']]), *rows, ('SIGReg weight on e / on h', f"{args['sigreg_e']:g} / {args['sigreg_h']:g}"),
            ('DropKey', f"{args['dropkey']:g}" if args.get('dropkey') else 'none'), ('teacher', teacher_text(args))]


def block_text(args, label):
    if args.get('forecast_block') is None:  # the first code with query tokens: blocks of 1 to 4 patches
        return '1 to 4 patches' if 'horizons 1 to 4' in label else 'not recorded'
    patch = args.get('patch') or 16
    return f"1 to {args['forecast_block']} patches (up to {args['forecast_block'] * patch:,} values)"


def mup_text(args):
    """The muP of a run: its base model, then the depth factor of each stack deeper than the base. mup_rule 'mup' is
    Depth-muP; the code before mup_rule multiplies each residual branch by base / L."""
    if args.get('completep'):
        return f"CompleteP from width {args['mup_base_width']}, base depth {args['mup_base_layers']} layers"
    if not args.get('mup'):
        return 'no'
    base = args['mup_base_layers']
    text = f"width rules from width {args['mup_base_width']}, base depth {base} layers"
    deeper = sorted({n for n in (args['encoder_layers'], args['forecaster_layers']) if n != base})
    if not deeper:
        return text + ': no depth factor'
    if args.get('mup_rule') == 'mup':
        factors = ', '.join(f'sqrt({base}/{n}) = {math.sqrt(base / n):.2f}' for n in deeper)
        return text + f'; Depth-muP: each residual branch and its learning rate x {factors}'
    factors = ', '.join(f'{base}/{n} = {base / n:.2f}' for n in deeper)
    return text + f'; each residual branch x {factors}, no depth factor of the learning rate'


def architecture_rows(args, setting, label):
    patch = args.get('patch') or 16
    return [('width (latent size)', f"{args['width']}"),
            ('heads', f"{args['heads']} (head size {args['width'] // args['heads']})"),
            ('encoder + forecaster layers', f"{args['encoder_layers']} + {args['forecaster_layers']}"),
            ('patch', f'{patch} values'), ('window', f"{args['window']:,} values ({args['window'] // patch} patches)"),
            ('forecast blocks', block_text(args, label)), ('muP', mup_text(args)),
            ('parameters', f"{setting['parameters']:,}")]


def schedule_rows(args, name, last_step, labels):
    rows = [('batch size', f"{args['batch_size']} rows"), ('steps planned', f"{args['steps']:,}"),
            ('steps trained', f'{last_step:,}'),
            ('learning rate', f"{args['lr']:g}, warmup {args['warmup']:,} steps, {SCHEDULES[args['schedule']]}")]
    if name in SECOND_STAGES:
        parent, step = SECOND_STAGES[name]
        rows.append(('starts from', f'step {step:,} of: {labels[parent]}'))
    return rows + [('seed', f"{args['seed']}")]


def data_rows(args, setting):
    rows_text = setting['rows'].replace(' + 0 triplet', '').replace(' + 0 forked ARMA', '')
    return [('rows of a step', rows_text), ('covariates', 'yes' if args.get('covariates') else 'no'),
            ('mixup probability', f"{args['mixup_p']:g}")]


def report_teacher(name):
    """The teacher of a run in the words of the report, without its flag in parentheses."""
    text = load_details()['runs'].get(name, {}).get('ema', '')  # empty for a run outside the report
    return re.sub(r'\s*\(`[^)]*\)', '', text.split(':')[0]).strip()


def run_entry(run, setting, last_step, labels):
    args = {**OLD_CODE_DEFAULTS, **{k: v for k, v in setting['args'].items() if v is not None}}
    setting = {**setting, 'args': args}
    label = labels.get(run['name'], run['name']).split(': ')[0]  # the name part of the report label
    loss = [(k, report_teacher(run['name']) or v) if k == 'teacher' else (k, v) for k, v in loss_rows(args)]
    sections = [('Loss', loss), ('Architecture', architecture_rows(args, setting, label)),
                ('Schedule', schedule_rows(args, run['name'], last_step, labels)), ('Data', data_rows(args, setting))]
    points = [{'steps': int(s), 'samples': int(x), 'gm_mase': float(m), 'gm_crps': float(c)}
              for s, x, m, c in zip(run['steps'], run['samples'], run['gm_mase'], run['gm_crps'])]
    return {'name': run['name'], 'label': label, 'kind': run['kind'], 'code': setting['code'],
            'decode': 'Timestral decode' if run['decode'] == 'ts' else 'B4 decode (latent rollout)',
            'offset': SECOND_STAGES.get(run['name'], (None, 0))[1], 'points': points,
            'sections': [{'title': t, 'rows': r} for t, r in sections]}


def segment_traces(entry, metric, row):
    """One line trace per segment between 2 stops, in the color of the steps of the segment."""
    points = entry['points']
    traces = []
    for a, b in zip(points, points[1:]):
        traces.append((go.Scatter(x=[a['samples'], b['samples']], y=[a[metric], b[metric]], mode='lines',
                                  line=dict(color=step_color(np.sqrt(a['steps'] * b['steps'])), width=1.6),
                                  hoverinfo='skip', showlegend=False), row))
    return traces


def marker_trace(entries, metric, row, kind, show_scale):
    """All the stops of one loss in one panel. customdata: [run index, point index]."""
    picked = [(i, j, p) for i, e in enumerate(entries) if e['kind'] == kind for j, p in enumerate(e['points'])]
    colorbar = dict(title=dict(text='optimizer steps at the stop', side='right'), len=1.0, y=0.5, thickness=14,
                    tickvals=list(np.log10(STEP_TICKS)), ticktext=[f'{t / 1000:.0f}k' for t in STEP_TICKS])
    marker = dict(symbol='circle' if kind == 'align' else 'triangle-up', size=9 if kind == 'align' else 10,
                  color=[np.log10(p['steps']) for _, _, p in picked], colorscale=COLORSCALE,
                  cmin=STEP_RANGE[0], cmax=STEP_RANGE[1], line=dict(color='#333333', width=0.6),
                  showscale=show_scale, colorbar=colorbar if show_scale else None)
    return go.Scatter(x=[p['samples'] for _, _, p in picked], y=[p[metric] for _, _, p in picked],
                      customdata=[[i, j] for i, j, _ in picked], mode='markers', marker=marker,
                      name=NAMES[kind], hoverinfo='none', showlegend=row == 1, legendgroup=kind)


def highlight_trace(row):
    return go.Scatter(x=[], y=[], mode='lines+markers', line=dict(color='#111111', width=3),
                      marker=dict(size=13, color='rgba(0,0,0,0)', line=dict(color='#111111', width=2)),
                      hoverinfo='skip', showlegend=False)


def off_axis_note(entries, metric, top):
    lines = [f"Above the axis: {e['label']} ({min(p[metric] for p in e['points']):.2f} to "
             f"{max(p[metric] for p in e['points']):.2f}). Double-click the panel to see all points."
             for e in entries if e['points'] and min(p[metric] for p in e['points']) > top]
    return '<br>'.join(lines)


def build_figure(entries):
    figure = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.07)
    for row, metric in enumerate(METRICS, start=1):
        for entry in entries:
            for trace, r in segment_traces(entry, metric, row):
                figure.add_trace(trace, row=r, col=1)
        for kind in ('align', 'contrastive'):
            figure.add_trace(marker_trace(entries, metric, row, kind, row == 1 and kind == 'align'), row=row, col=1)
    for row in (1, 2):
        figure.add_trace(highlight_trace(row), row=row, col=1)
    style_figure(figure, entries)
    return figure


def y_limits(entries, metric):
    """The frame of a panel: the top of METRICS, and a bottom a little under the lowest stop."""
    _, (bottom, top), _ = METRICS[metric]
    return min(bottom, min(p[metric] for e in entries for p in e['points']) / 1.01), top


def style_figure(figure, entries):
    samples = [p['samples'] for e in entries for p in e['points']]
    for row, (metric, (label, limits, ticks)) in enumerate(METRICS.items(), start=1):
        figure.update_yaxes(type='log', range=list(np.log10(y_limits(entries, metric))), tickvals=ticks,
                            title_text=label,
                            gridcolor='#ececec', row=row, col=1)
        figure.update_xaxes(type='log', range=[np.log10(min(samples) / 1.25), np.log10(max(samples) * 1.25)],
                            gridcolor='#ececec', showticklabels=True, row=row, col=1)
        figure.add_annotation(text=off_axis_note(entries, metric, limits[1]), xref=f'x{row if row > 1 else ""} domain',
                              yref=f'y{row if row > 1 else ""} domain', x=0.01, y=0.99, showarrow=False,
                              xanchor='left', yanchor='top', font=dict(size=11, color='#555555'), align='left')
    figure.update_xaxes(title_text='training samples (steps x batch size)', row=2, col=1)
    figure.update_layout(height=1050, template='plotly_white', hovermode='closest', hoverdistance=18,
                         margin=dict(l=70, r=40, t=30, b=60), font=dict(family='system-ui, sans-serif', size=12),
                         legend=dict(x=0.2, y=0.93, bgcolor='rgba(255,255,255,0.8)', title_text='loss'))


PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Head score of the Timestral-backbone runs</title>
<style>
body { font-family: system-ui, sans-serif; margin: 18px 24px; color: #1f1f1f; background: #fff; }
h1 { font-size: 19px; margin: 0 0 4px; } p.sub { color: #555; margin: 0 0 10px; font-size: 13px; }
#tip { position: fixed; z-index: 10; width: 560px; background: #fff; border: 1px solid #cfcfcf; border-radius: 8px;
       box-shadow: 0 6px 24px rgba(0,0,0,.18); padding: 10px 12px; font-size: 12px; pointer-events: none; }
#tip .label { font-weight: 600; font-size: 13px; margin-bottom: 2px; }
#tip .name { font-family: ui-monospace, monospace; font-size: 10.5px; color: #666; margin-bottom: 8px; word-break: break-all; }
#tip .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 6px 14px; }
#tip h3 { font-size: 11px; text-transform: uppercase; letter-spacing: .04em; color: #888; margin: 4px 0 2px; }
#tip table, #runs { border-collapse: collapse; width: 100%; }
#tip td { padding: 1.5px 0; vertical-align: top; } #tip td.k { color: #666; padding-right: 8px; width: 44%; }
#tip .stop td.v { font-weight: 600; }
#runs { margin-top: 18px; font-size: 12px; } #runs th, #runs td { padding: 4px 6px; border-bottom: 1px solid #eee; text-align: left; }
#runs th { cursor: pointer; background: #fafafa; position: sticky; top: 0; } #runs tr:hover td { background: #f3f7ff; }
#runs td.num { text-align: right; font-variant-numeric: tabular-nums; }
</style></head><body>
<h1>Head score of the Timestral-backbone runs (cf #513)</h1>
<p class="sub">GIFT-Eval GM-MASE and GM-CRPS at each stop, against the training samples, log-log. Hover a point for the
settings of its run. Drag to zoom, double-click to zoom out. Color: the optimizer steps at the stop. Circle: L_align.
Triangle: contrastive loss. The table under the plots lists each run; hover a row to mark its run in the plots.</p>
<div id="plot"></div><div id="tip" hidden></div>
<table id="runs"><thead><tr>__HEAD__</tr></thead><tbody>__ROWS__</tbody></table>
<script>__PLOTLY__</script>
<script>
const RUNS = __RUNS__;
const FIG = __FIGURE__;
const plot = document.getElementById('plot'), tip = document.getElementById('tip');
const fmt = (v, d) => Number(v).toLocaleString('en-US', {maximumFractionDigits: d});
function rowsHtml(rows) { return rows.map(([k, v]) => `<tr><td class="k">${k}</td><td class="v">${v}</td></tr>`).join(''); }
function section(title, rows, cls) { return `<div class="${cls || ''}"><h3>${title}</h3><table>${rowsHtml(rows)}</table></div>`; }
function stopRows(run, p) {
  const own = run.offset ? `step ${fmt(p.steps - run.offset)} of this run, ${fmt(p.steps)} in all` : `step ${fmt(p.steps)}`;
  return [['stop', own], ['samples seen', fmt(p.samples)], ['GM-MASE', p.gm_mase.toFixed(4)],
          ['GM-CRPS', p.gm_crps.toFixed(4)], ['score', run.decode + ', full window']];
}
function tipHtml(run, p) {
  const s = Object.fromEntries(run.sections.map(x => [x.title, x.rows]));
  return `<div class="label">${run.label}</div><div class="name">${run.name} &middot; code ${run.code}</div>
    <div class="grid"><div>${section('This stop', stopRows(run, p), 'stop')}${section('Loss', s.Loss)}</div>
    <div>${section('Architecture', s.Architecture)}${section('Schedule', s.Schedule)}${section('Data', s.Data)}</div></div>`;
}
function place(ev) {
  const pad = 16, w = tip.offsetWidth, h = tip.offsetHeight;
  let x = ev.clientX + pad, y = ev.clientY - h / 2;
  if (x + w > window.innerWidth - 8) x = ev.clientX - w - pad;
  tip.style.left = Math.max(8, x) + 'px';
  tip.style.top = Math.min(Math.max(8, y), window.innerHeight - h - 8) + 'px';
}
const HL = [FIG.data.length - 2, FIG.data.length - 1];
function highlight(i) {
  const pts = i === null ? [] : RUNS[i].points;
  Plotly.restyle(plot, {x: [pts.map(p => p.samples), pts.map(p => p.samples)],
                        y: [pts.map(p => p.gm_mase), pts.map(p => p.gm_crps)]}, HL);
}
Plotly.newPlot(plot, FIG.data, FIG.layout, {displaylogo: false, responsive: true}).then(() => {
  plot.on('plotly_hover', ev => {
    const pt = ev.points.find(q => Array.isArray(q.customdata));
    if (!pt) return;
    const [i, j] = pt.customdata;
    tip.innerHTML = tipHtml(RUNS[i], RUNS[i].points[j]); tip.hidden = false; place(ev.event); highlight(i);
  });
  plot.on('plotly_unhover', () => { tip.hidden = true; highlight(null); });
});
document.querySelectorAll('#runs tbody tr').forEach(tr => {
  tr.addEventListener('mouseenter', () => highlight(Number(tr.dataset.run)));
  tr.addEventListener('mouseleave', () => highlight(null));
});
document.querySelectorAll('#runs th').forEach((th, col) => th.addEventListener('click', () => {
  const body = document.querySelector('#runs tbody'), rows = [...body.rows];
  const up = th.dataset.dir !== 'up'; th.dataset.dir = up ? 'up' : 'down';
  const key = r => { const t = r.cells[col].dataset.sort ?? r.cells[col].textContent; return isNaN(t) ? t : Number(t); };
  rows.sort((a, b) => (key(a) > key(b) ? 1 : key(a) < key(b) ? -1 : 0) * (up ? 1 : -1)).forEach(r => body.appendChild(r));
}));
</script></body></html>
"""
TABLE_COLUMNS = ['run', 'loss', 'window', 'batch', 'width', 'layers', 'patch', 'parameters', 'steps trained',
                 'best GM-MASE', 'at samples', 'best GM-CRPS']


def table_row(index, entry, setting, last_step):
    args = {**OLD_CODE_DEFAULTS, **{k: v for k, v in setting['args'].items() if v is not None}}
    points = entry['points']
    best_mase = min(points, key=lambda p: p['gm_mase'])
    cells = [(entry['label'], None), (NAMES[entry['kind']], None), (f"{args['window']:,}", args['window']),
             (args['batch_size'], args['batch_size']), (args['width'], args['width']),
             (f"{args['encoder_layers']} + {args['forecaster_layers']}", args['encoder_layers']),
             (args.get('patch') or 16, args.get('patch') or 16), (f"{setting['parameters']:,}", setting['parameters']),
             (f'{last_step:,}', last_step), (f"{best_mase['gm_mase']:.4f}", best_mase['gm_mase']),
             (f"{best_mase['samples']:,}", best_mase['samples']),
             (f"{min(p['gm_crps'] for p in points):.4f}", min(p['gm_crps'] for p in points))]
    tds = ''.join(f'<td{"" if key is None else f" class=num data-sort={key}"}>{html.escape(str(text))}</td>'
                  for text, key in cells)
    return f'<tr data-run="{index}">{tds}</tr>'


def main():
    scores = all_scores()
    settings = run_settings([r['name'] for r in scores])
    last_steps = {r['name']: r['last_step'] for r in all_runs()}
    labels = {name: run['label'] for name, run in load_details()['runs'].items()}
    entries = [run_entry(r, settings[r['name']], last_steps[r['name']], labels) for r in scores]
    figure = build_figure(entries)
    order = sorted(range(len(entries)), key=lambda i: min(p['gm_mase'] for p in entries[i]['points']))
    rows = ''.join(table_row(i, entries[i], settings[entries[i]['name']], last_steps[entries[i]['name']]) for i in order)
    page = (PAGE.replace('__HEAD__', ''.join(f'<th>{c}</th>' for c in TABLE_COLUMNS)).replace('__ROWS__', rows)
            .replace('__RUNS__', json.dumps(entries)).replace('__FIGURE__', figure.to_json())
            .replace('__PLOTLY__', plotly.offline.get_plotlyjs()))
    OUT.write_text(page)
    print(OUT, f'{OUT.stat().st_size / 1e6:.1f} MB')


if __name__ == '__main__':
    main()
