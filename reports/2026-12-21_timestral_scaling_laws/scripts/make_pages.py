"""One interactive page with the 3 plots of the Timestral-backbone runs (cf #513): the training loss, the head
score against the samples, the head score against the model size. Hover a curve or a point to see the settings
of its run. One self-contained file: Plotly inline, data inline."""
import json
import sys
from pathlib import Path

import numpy as np
import plotly
import plotly.graph_objects as go
from matplotlib import cm, colors
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).parent))
import make_score_page as score_page
import plot_timestral_loss as loss_plot
import plot_timestral_size as size_plot
import shifted_axis
from folder_runs import folder_loss_runs, folder_names, folder_scores, run_label
from timestral_configs import run_settings
from timestral_runs import all_runs, all_scores, load_details, log_binned

OUT = Path('/home/jupyter/cf_runs/timestral_curves/timestral_plots.html')
DIVERGING = [[0, '#1f5fbf'], [0.5, '#9a9a9a'], [1, '#d7301f']]
PLASMA = [[i / 10, colors.to_hex(cm.plasma(0.09 * i))] for i in range(11)]
NO_SCORE = '#c8c8c8'
EXTRA_LABELS = {  # runs that are not in details.json
    'timestral_w32768_d192h8_align_cov_rep0_scratch_b256_emafixed_stopped':
        'the run at window 32,768 and batch 256, stopped early on an order of the user (no score)',
}
SIZE_METRICS = size_plot.METRICS


def score_color(best_mase):
    if best_mase is None:
        return NO_SCORE
    return colors.to_hex(loss_plot.SCORE_COLORS(loss_plot.SCORE_NORM(best_mase)))


def blank_score(name, kind):
    empty = np.array([])
    return {'name': name, 'kind': kind, 'decode': 'b4', 'steps': empty, 'samples': empty,
            'gm_mase': empty, 'gm_crps': empty}


def loss_curve(run):
    """The binned curve of figure 1: the contrastive loss minus l_floor, or L_align. None with no floor."""
    values = run['loss'] - run['minimum']
    if np.isnan(values).all():
        return None
    x, y = log_binned(run['samples'], values)
    return {'panel': 0 if run['kind'] == 'contrastive' else 1, 'x': x.tolist(), 'y': y.tolist()}


def scored_entry(score, setting, last_step, labels, curve=None, tau=None):
    """The entry of a run for the page: its card, its stops, its best GM-MASE and its loss curve (or None)."""
    entry = score_page.run_entry(score, setting, last_step, labels)
    best = int(np.argmin(score['gm_mase'])) if len(score['gm_mase']) else None
    entry.update(curve=curve, tau=tau, color=score_color(None if best is None else float(score['gm_mase'][best])),
                 best=None if best is None else {'gm_mase': float(score['gm_mase'][best]),
                                                 'samples': int(score['samples'][best])},
                 parameters=setting['parameters'])
    return entry


def build_entries():
    """The runs of figure 1, then the folder runs that figure 1 does not have (folder_runs.py)."""
    runs, folder_runs = all_runs() + folder_loss_runs(), folder_scores()
    scores = {r['name']: r for r in all_scores() + folder_runs}  # a folder run replaces its details.json version
    folders = {r['name']: r['folder'] for r in runs}
    settings = run_settings([folders[r['name']] for r in runs])
    labels = {**{n: run['label'] for n, run in load_details()['runs'].items()}, **EXTRA_LABELS,
              **{n: run_label(n) for n in folder_names()}}
    entries, extras = [], []
    for run in runs:
        setting = settings[folders[run['name']]]
        score = scores.get(run['name'], blank_score(run['name'], run['kind']))
        entries.append(scored_entry(score, setting, run['last_step'], labels, loss_curve(run), run['tau']))
        extras.append((setting, run['last_step']))
    for score in (r for r in folder_runs if r['name'] not in folders):
        entries.append(scored_entry(score, score['setting'], score['last_step'], labels))
        extras.append((score['setting'], score['last_step']))
    return entries, extras


def labelled_points(entries):
    """The black labels of figure 1, as in the PNG: (panel, point, text, label position, alignment)."""
    good = [e for e in entries if e['curve'] and e['curve']['panel'] == 0 and e['best']
            and e['best']['gm_mase'] <= loss_plot.RED_HALF]
    lowest = sorted(good, key=lambda e: e['curve']['y'][-1])[:3]
    best_point = lambda e: loss_plot.point_on_curve((np.array(e['curve']['x']), np.array(e['curve']['y'])),
                                                    e['best']['samples'])
    labels = []
    for rank, e in enumerate(sorted(lowest, key=lambda e: -best_point(e)[1])):
        text = f"{loss_plot.contrastive_name(e['name'])} (best GM-MASE {e['best']['gm_mase']:.3f})"
        labels.append((0, best_point(e), text, (1.2e2, 0.034 * 0.84 ** rank), 'left'))
    curves = {e['name']: (np.array(e['curve']['x']), np.array(e['curve']['y'])) for e in entries
              if e['curve'] and e['curve']['panel'] == 1}
    best = {e['name']: e['best']['gm_mase'] for e in entries if e['best']}
    best_points = {e['name']: best_point(e) for e in entries if e['best'] and e['name'] in curves}
    return labels + [(1, *label) for label in loss_plot.align_labels(curves, best, best_points)]


def log_axis(figure, row, axis, limits, ticks, title=None, **extra):
    update = figure.update_yaxes if axis == 'y' else figure.update_xaxes
    update(type='log', range=list(np.log10(limits)), tickvals=ticks, ticktext=[f'{t:g}' for t in ticks],
           gridcolor='#ececec', title_text=title, row=row, col=1, **extra)


def ref(row):
    return ('x', 'y') if row == 1 else (f'x{row}', f'y{row}')


def curve_traces(entries):
    """The curves of figure 1: no score first, then the worst to the best run, so that the best is on top."""
    order = sorted((i for i, e in enumerate(entries) if e['curve']),
                   key=lambda i: (entries[i]['best'] is not None, -(entries[i]['best'] or {'gm_mase': 0})['gm_mase']))
    for i in order:
        e, c = entries[i], entries[i]['curve']
        yield c['panel'] + 1, go.Scatter(x=c['x'], y=c['y'], mode='lines', line=dict(color=e['color'], width=2),
                                         customdata=[[i, k] for k in range(len(c['x']))], hoverinfo='none',
                                         showlegend=False)
        if e['tau'] == 2.5:
            yield c['panel'] + 1, go.Scatter(x=c['x'], y=c['y'], mode='lines', hoverinfo='skip', showlegend=False,
                                             line=dict(color='black', width=1, dash='dot'))


def best_marker_traces(entries):
    for panel in (0, 1):
        picked = [e for e in entries if e['curve'] and e['best'] and e['curve']['panel'] == panel]
        points = [loss_plot.point_on_curve((np.array(e['curve']['x']), np.array(e['curve']['y'])),
                                           e['best']['samples']) for e in picked]
        yield panel + 1, go.Scatter(x=[p[0] for p in points], y=[p[1] for p in points], mode='markers',
                                    marker=dict(symbol='diamond', size=8, color='black', line=dict(color='white', width=1)),
                                    hoverinfo='skip', showlegend=False)


def legend_traces():
    line = lambda color, dash='solid': dict(color=color, width=2, dash=dash)
    yield go.Scatter(x=[None], y=[None], mode='lines', line=line('#9a9a9a'), name='tau 0.3 (contrastive)')
    yield go.Scatter(x=[None], y=[None], mode='lines', line=line('black', 'dot'), name='tau 2.5: black dots on the curve')
    yield go.Scatter(x=[None], y=[None], mode='markers', name='stop with the best GM-MASE of the run',
                     marker=dict(symbol='diamond', size=8, color='black'))
    yield go.Scatter(x=[None], y=[None], mode='lines', line=line(NO_SCORE), name='no score yet')
    yield go.Scatter(x=[None], y=[None], mode='markers', hoverinfo='skip', showlegend=False,
                     marker=dict(color=[0.8], colorscale=DIVERGING, cmin=loss_plot.SCORE_NORM.vmin,
                                 cmax=loss_plot.SCORE_NORM.vmax, showscale=True,
                                 colorbar=dict(title=dict(text='best GM-MASE of the run (lower is better)',
                                                          side='right'), thickness=14)))


def label_annotations(figure, entries):
    for panel, (px, py), text, (tx, ty), alignment in labelled_points(entries):
        xref, yref = ref(panel + 1)
        figure.add_annotation(x=np.log10(px), y=np.log10(py), ax=np.log10(tx), ay=np.log10(ty), xref=xref, yref=yref,
                              axref=xref, ayref=yref, text=text, showarrow=True, arrowhead=0, arrowwidth=0.8,
                              xanchor=alignment, font=dict(size=11, color='black'), bgcolor='rgba(255,255,255,0.9)')
    note, (nx, ny) = loss_plot.EARLY_GROUP_NOTE
    figure.add_annotation(x=np.log10(nx), y=np.log10(ny), xref='x2', yref='y2', text=note.replace('\n', '<br>'),
                          showarrow=False, xanchor='left', yanchor='bottom', align='left', font=dict(size=11))


def loss_figure(entries):
    figure = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                           subplot_titles=('contrastive loss minus l_floor', 'L_align'))
    for row, trace in [*curve_traces(entries), *best_marker_traces(entries)]:
        figure.add_trace(trace, row=row, col=1)
    for trace in legend_traces():
        figure.add_trace(trace, row=1, col=1)
    for row in (1, 2):
        figure.add_trace(score_page.highlight_trace(row), row=row, col=1)
    figure.update_traces(selector=dict(mode='lines+markers'), mode='lines')  # a curve turns into a thick black line
    label_annotations(figure, entries)
    log_axis(figure, 1, 'y', (0.019, 3), [0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 1, 2], 'contrastive loss minus l_floor')
    log_axis(figure, 2, 'y', (0.38, 2.3), [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1, 1.5, 2], 'training loss (L_align term)')
    for row in (1, 2):
        figure.update_xaxes(type='log', range=[np.log10(40), np.log10(8e7)], gridcolor='#ececec',
                            showticklabels=True, row=row, col=1)
    figure.update_xaxes(title_text='training samples (steps x batch size)', row=2, col=1)
    figure.update_layout(height=1150, template='plotly_white', hovermode='closest', hoverdistance=12,
                         margin=dict(l=70, r=40, t=40, b=60), font=dict(family='system-ui, sans-serif', size=12),
                         legend=dict(x=0.62, y=0.99, bgcolor='rgba(255,255,255,0.85)'))
    return figure


def samples_figure(entries):
    """Figure 2, from the code of the first page, with the envelope of each loss against the samples."""
    figure = score_page.build_figure([e if e['points'] else {**e, 'points': []} for e in entries])
    runs, data = score_runs(entries), list(figure.data)
    lines = [trace for row, metric in enumerate(('gm_mase', 'gm_crps'), start=1)
             for trace in envelope_traces(runs, metric, lambda r: r['samples'], 'D', row, view='samples')]
    figure = go.Figure(data=data[:-2] + lines + data[-2:], layout=figure.layout)  # the highlight traces stay last
    figure.update_layout(height=1050)
    shift_axes(figure, entries, runs)
    return figure


def shift_axes(figure, entries, runs):
    """The y axes of the samples tab, spaced as log(score - E) (shifted_axis.py)."""
    import envelope
    plateaus = {}
    for row, (metric, (label, (bottom, top), _)) in enumerate(score_page.METRICS.items(), start=1):
        laws = [*group_laws(runs, metric, lambda r: r['samples'], 'D').values(),
                *envelope.joint_laws(runs, metric).values()]
        name = axis_name('y', row)
        plateau = plateaus[name] = shifted_axis.axis_plateau(laws)
        lowest = min(p[metric] for e in entries for p in e['points'])
        axis = shifted_axis.plotly_axis(plateau, shifted_axis.frame(lowest, plateau, bottom, top, 0.03))
        title = dict(text=f'{label}<br>{shifted_axis.spacing_text(plateau)}')
        figure.update_layout({'yaxis' + name[1:]: dict(**axis, title=title)})
    shifted_axis.shift_traces(figure, plateaus)
    figure.layout.meta = {'shift': list(plateaus.values())}


def envelope_traces(runs, metric, x_of_run, x_name, row, col=None, view=None):
    """For each loss (envelope.py): the law of this plot with its hover text, the joint law of the loss in this
    plot (view 'samples' or 'compute', dashed), and the record stops that the fits target."""
    import envelope
    axes = dict(xaxis=axis_name('x', row, col), yaxis=axis_name('y', row, col))
    for group, (_, _, color) in envelope.GROUPS.items():
        (x, y), floor = envelope.fit_points(runs, group, x_of_run, metric)
        law = envelope.plot_law(x, y, floor, x_name)
        span = np.geomspace(x.min() / 1.3, x.max() * 1.3, 60)
        text = envelope.plot_law_hover(group, metric.upper().replace('_', '-'), law)
        yield go.Scatter(x=span, y=envelope.plot_law_value(law, span), mode='lines', line=dict(color=color, width=3),
                         name=text, hovertemplate=text + '<extra></extra>', showlegend=False, **axes)
        if view:
            yield law_trace(runs, metric, group, view, span, axes)
        yield go.Scatter(x=law['records'][0], y=law['records'][1], mode='markers', hoverinfo='skip', showlegend=False,
                         marker=dict(symbol='x', size=10, color='black'), **axes)


def law_trace(runs, metric, group, view, span, axes):
    """The joint law of a loss in the samples plot (L_align: along the compute-optimal line; contrastive loss: its
    one size) or in the compute plot (its lowest value at each C = 6 N D), dashed, with its hover text."""
    import envelope
    import scaling_law
    law = envelope.joint_laws(runs, metric)[group]
    if view == 'samples':
        span = scaling_law.samples_span(law)
    else:
        span = scaling_law.compute_span(law, span)
    values = scaling_law.samples_curve(law, span) if view == 'samples' else scaling_law.compute_curve(law, span)
    text = envelope.law_hover(group, metric.upper().replace('_', '-'), law, view)
    return go.Scatter(x=span, y=values, mode='lines', line=dict(color=envelope.GROUPS[group][2], width=2.5, dash='dash'),
                      hovertemplate=text + '<extra></extra>', showlegend=False, **axes)


def axis_name(letter, row, col=None):
    """The axis of a subplot: rows of one column (col None), or a grid of 2 columns."""
    index = row if col is None else (row - 1) * 2 + col
    return letter if index == 1 else f'{letter}{index}'


def size_positions(entries):
    """x of each scored run: its parameter count, spread a little within its size group (figure 3)."""
    runs = [{'name': e['name'], 'kind': e['kind'], 'parameters': e['parameters']} for e in entries if e['points']]
    return size_plot.sideways_positions(runs)


def size_marker_trace(entries, metric, kind, sample_range, show_scale):
    picked = [(i, j, p) for i, e in enumerate(entries) if e['kind'] == kind and e.get('size_x')
              for j, p in enumerate(e['points'])]
    ticks = [1e6, 2e6, 5e6, 1e7, 2e7, 4e7]
    marker = dict(symbol='circle' if kind == 'align' else 'triangle-up', size=9 if kind == 'align' else 10,
                  color=[np.log10(p['samples']) for _, _, p in picked], colorscale=PLASMA, cmin=sample_range[0],
                  cmax=sample_range[1], line=dict(color='#333333', width=0.6), showscale=show_scale,
                  colorbar=dict(title=dict(text='training samples seen at the stop', side='right'), thickness=14,
                                tickvals=list(np.log10(ticks)), ticktext=['1M', '2M', '5M', '10M', '20M', '40M'])
                  if show_scale else None)
    return go.Scatter(x=[entries[i]['size_x'] for i, _, _ in picked], y=[p[metric] for _, _, p in picked],
                      customdata=[[i, j] for i, j, _ in picked], mode='markers', marker=marker,
                      name=score_page.NAMES[kind], hoverinfo='none', showlegend=metric == 'gm_mase', legendgroup=kind)


def size_axes(figure, entries, axis_plateau):
    sizes = sorted({float(f"{e['parameters']:.2g}") for e in entries if e.get('size_x')})
    centers = [float(np.mean([e['parameters'] for e in entries if e.get('size_x')
                              and float(f"{e['parameters']:.2g}") == s])) for s in sizes]
    grid = [m * 10 ** e for e in (5, 6, 7) for m in range(1, 10)]
    minor = dict(tickvals=[g for g in grid if size_plot.X_LIMITS[0] <= g <= size_plot.X_LIMITS[1]], showgrid=True,
                 griddash='dash', gridcolor='#d6d6d6')
    for row, (metric, (label, limits, _)) in enumerate(SIZE_METRICS.items(), start=1):
        values = [p[metric] for e in entries for p in e['points']]
        plateau = axis_plateau[metric]
        figure.update_yaxes(**shifted_axis.plotly_axis(plateau, size_plot.y_range(values, metric, plateau)),
                            title_text=f"{label.split(' ')[0]}<br>{shifted_axis.spacing_text(plateau)}",
                            gridcolor='#ececec', row=row, col=1)
        figure.update_xaxes(type='log', range=list(np.log10(size_plot.X_LIMITS)), tickvals=centers,
                            ticktext=size_plot.tick_texts(centers, '<br>'), minor=minor, showticklabels=True,
                            gridcolor='#ececec', row=row, col=1)
        figure.add_annotation(text=f'{sum(v > limits[1] for v in values)} of {len(values)} stops are above the '
                                   f'frame. Double-click to zoom out.', xref=f'{ref(row)[0]} domain',
                              yref=f'{ref(row)[1]} domain', x=0.01, y=0.02, showarrow=False, xanchor='left',
                              yanchor='bottom', font=dict(size=11, color='#555555'))
    figure.update_xaxes(title_text='model size (parameters, log scale)', row=2, col=1)


def score_runs(entries):
    """The runs with a score, in the form of the PNG scripts: parameters and numpy arrays of the scores."""
    return [{'name': e['name'], 'kind': e['kind'], 'parameters': e['parameters'], **{m: np.array([p[m] for p in e['points']])
             for m in ('gm_mase', 'gm_crps', 'samples')}} for e in entries if e['points']]


def size_envelope_traces(figure, entries, metric, row, plateau):
    """The envelope of figure 3 (without the 18.0M column) and the lowest stop of each column, at its size."""
    runs = score_runs(entries)
    slope, intercept = size_plot.envelope_fit(runs, metric, plateau)
    sizes = np.geomspace(*size_plot.envelope_range(runs), 40)
    minima = size_plot.column_minima(runs, metric, plateau)
    xref, yref = ref(row)
    figure.add_annotation(text=size_plot.envelope_label(metric, slope, plateau) + ' (solid; dashed: joint law; x: lowest stop of a column)',
                          xref=f'{xref} domain', yref=f'{yref} domain', x=1, y=1.0, xanchor='right', yanchor='bottom',
                          showarrow=False, font=dict(size=11))
    import envelope
    import scaling_law
    text = envelope.size_fit_text(metric.upper().replace('_', '-'), slope, size_plot.weights_text(runs))
    yield go.Scatter(x=sizes, y=plateau + np.exp(intercept) * sizes ** slope, mode='lines',
                     hovertemplate=text + '<extra></extra>', showlegend=False, line=dict(color=envelope.GROUPS['align'][2], width=3))
    laws, name = envelope.joint_laws(runs, metric), metric.upper().replace('_', '-')
    yield go.Scatter(x=sizes, y=scaling_law.size_curve(laws['align'], sizes), mode='lines',
                     hovertemplate=envelope.law_hover('align', name, laws['align'], 'size') + '<extra></extra>',
                     showlegend=False, line=dict(color=envelope.GROUPS['align'][2], width=2.5, dash='dash'))
    span = size_plot.contrastive_span(laws['contrastive'])
    yield go.Scatter(x=span, y=scaling_law.size_curve(laws['contrastive'], span), mode='lines', showlegend=False,
                     hovertemplate=envelope.law_hover('contrastive', name, laws['contrastive'], 'size') + '<extra></extra>',
                     line=dict(color=envelope.GROUPS['contrastive'][2], width=2.5, dash='dash'))
    yield go.Scatter(x=[m[0] for m in minima], y=[m[1] + plateau for m in minima], mode='markers', hoverinfo='skip',
                     showlegend=False, marker=dict(symbol='x', size=10, color='black'))


def size_figure(entries):
    """Figure 3: the score against the model size, with its envelope. The y axes: shifted_axis.py."""
    runs = score_runs(entries)
    plateau, axis_plateau = size_plot.plateaus(runs), size_plot.axis_plateaus(runs)
    figure = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08)
    samples = [p['samples'] for e in entries for p in e['points']]
    sample_range = (np.log10(min(samples)), np.log10(max(samples)))
    for row, metric in enumerate(SIZE_METRICS, start=1):
        for kind in ('align', 'contrastive'):
            figure.add_trace(size_marker_trace(entries, metric, kind, sample_range,
                                               row == 1 and kind == 'align'), row=row, col=1)
    for row, metric in enumerate(SIZE_METRICS, start=1):
        for trace in size_envelope_traces(figure, entries, metric, row, plateau[metric]):
            figure.add_trace(trace, row=row, col=1)
    for row in (1, 2):
        figure.add_trace(score_page.highlight_trace(row), row=row, col=1)
    figure.update_traces(selector=dict(mode='lines+markers'), mode='markers')
    size_axes(figure, entries, axis_plateau)
    shifted_axis.shift_traces(figure, {'y': axis_plateau['gm_mase'], 'y2': axis_plateau['gm_crps']})
    figure.layout.meta = {'shift': [axis_plateau['gm_mase'], axis_plateau['gm_crps']]}
    figure.update_layout(height=1000, template='plotly_white', hovermode='closest', hoverdistance=12,
                         margin=dict(l=70, r=40, t=30, b=60), font=dict(family='system-ui, sans-serif', size=12),
                         legend=dict(x=0.01, y=0.09, bgcolor='rgba(255,255,255,0.85)', title_text='loss'))
    return figure


def add_compute(entries, extras):
    """C = 6 N D at each stop, with D in samples and in float values (samples x window)."""
    for entry, (setting, _) in zip(entries, extras):
        samples = np.array([p['samples'] for p in entry['points']], float)
        window = setting['args'].get('window') or 1024
        entry['compute'] = {'samples': (6.0 * entry['parameters'] * samples).tolist(),
                            'values': (6.0 * entry['parameters'] * samples * window).tolist()}


def compute_traces(entries, measure, metric):
    """One line for each run, in the color of its fit group (envelope.py), pale for the 18.0M runs of each loss."""
    import envelope
    for i, e in enumerate(entries):
        if e['points']:
            group = envelope.group_of(e)
            color = envelope.GROUPS[group][1] if group else envelope.LEFT_OUT[e['kind']]
            yield go.Scatter(x=e['compute'][measure], y=[p[metric] for p in e['points']], mode='lines+markers',
                             customdata=[[i, j] for j in range(len(e['points']))], hoverinfo='none', showlegend=False,
                             line=dict(color=color, width=1.2), marker=dict(size=5, color=color),
                             opacity=0.85 if group else 0.6)


def compute_runs(entries):
    """score_runs with the compute of each stop, for the 2 measures of D."""
    by_name = {e['name']: e for e in entries}
    runs = score_runs(entries)
    for run in runs:
        for measure, values in by_name[run['name']]['compute'].items():
            run[f'compute_{measure}'] = np.array(values)
    return runs


def group_laws(runs, metric, x_of_run, x_name):
    """The law of this plot of each loss."""
    import envelope
    laws = {}
    for group in envelope.GROUPS:
        (x, y), floor = envelope.fit_points(runs, group, x_of_run, metric)
        laws[group] = envelope.plot_law(x, y, floor, x_name)
    return laws


def compute_figure(entries):
    import envelope
    import plot_timestral_compute as compute_plot
    runs = compute_runs(entries)
    cells = [(metric, measure) for metric in compute_plot.METRICS for measure in compute_plot.MEASURES]
    x_of = {m: (lambda r, m=m: r[f'compute_{m}']) for m in compute_plot.MEASURES}
    titles = [f"{compute_plot.METRICS[m][0]}, laws of this plot:<br>"
              + envelope.laws_title(group_laws(runs, m, x_of[d], compute_plot.X_NAMES[d])) for m, d in cells]
    figure = make_subplots(rows=2, cols=2, subplot_titles=titles, horizontal_spacing=0.08, vertical_spacing=0.14)
    figure.update_annotations(font_size=12)
    for k, (metric, measure) in enumerate(cells):
        row, col = k // 2 + 1, k % 2 + 1
        for trace in compute_traces(entries, measure, metric):
            figure.add_trace(trace, row=row, col=col)
        view = 'compute' if measure == 'samples' else None  # the joint law has D = samples
        for trace in envelope_traces(runs, metric, x_of[measure], compute_plot.X_NAMES[measure], row, col, view):
            figure.add_trace(trace)
    for k in range(4):
        figure.add_trace(go.Scatter(x=[], y=[], mode='lines+markers', hoverinfo='skip', showlegend=False,
                                    line=dict(color='#111111', width=3), marker=dict(size=9, color='#111111')),
                         row=k // 2 + 1, col=k % 2 + 1)
    plateaus = {axis_name('y', k // 2 + 1, k % 2 + 1): compute_plot.panel_plateau(
        runs, metric, measure, group_laws(runs, metric, x_of[measure], compute_plot.X_NAMES[measure]))
        for k, (metric, measure) in enumerate(cells)}
    style_compute(figure, cells, runs, plateaus)
    shifted_axis.shift_traces(figure, plateaus)
    figure.layout.meta = {'shift': list(plateaus.values())}
    return figure


def style_compute(figure, cells, runs, plateaus):
    import plot_timestral_compute as compute_plot
    for k, (metric, measure) in enumerate(cells):
        label, _ = compute_plot.METRICS[metric]
        row, col = k // 2 + 1, k % 2 + 1
        plateau = plateaus[axis_name('y', row, col)]
        figure.update_yaxes(**shifted_axis.plotly_axis(plateau, compute_plot.y_limits(runs, metric, plateau)),
                            title_text=f'{label}<br>{shifted_axis.spacing_text(plateau)}', row=row, col=col)
        figure.update_xaxes(type='log', title_text=f'compute C = 6 N D, {compute_plot.MEASURES[measure]}',
                            row=row, col=col)
    figure.update_layout(height=1000, template='plotly_white', hovermode='closest', hoverdistance=10,
                         margin=dict(l=70, r=40, t=70, b=60), font=dict(family='system-ui, sans-serif', size=12))


TABS = [('loss', '1. Training loss'), ('samples', '2. Score against samples'), ('size', '3. Score against model size'),
        ('compute', '4. Score against compute'), ('runs', 'Runs')]
SECTIONS = {
    'loss': 'Top: the contrastive loss minus l_floor, the lowest value that the model can reach. Bottom: L_align (its '
            'lowest value is 0). The color gives the best GM-MASE of the run. A diamond marks the stop with that score.',
    'samples': 'GIFT-Eval GM-MASE and GM-CRPS of the head at each stop. The color gives the optimizer steps at the '
               'stop. Circle: L_align. Triangle: contrastive loss. Two fits for each loss (dark blue: L_align, dark '
               'orange: contrastive loss). Solid: the law of this plot, E + K / D^s fitted on this plot alone. '
               'Dashed: the joint law of the loss, L(N, D) = E + A / N^alpha + B / D^beta. L_align: fitted on the '
               'size and compute plots only (this plot has no long run of a large model yet), drawn here along the '
               'compute-optimal line C = 6 N D. Contrastive loss: its one size. x: the record stops, which the law of '
               'this plot targets. Hover a line for its rule.',
    'compute': 'The same stops against the compute C = 6 N D. Left: D = samples (rows of the batches). Right: D = '
               'float values (samples x window). One thin line is one run: blue L_align, orange contrastive loss, '
               'pale: the 18.0M runs of each loss (old settings: no fit target, but every fit stays below them). '
               'Solid: the law of '
               'this plot for each loss, E + K / C^s fitted on this plot alone. Dashed, '
               'left only: the joint law of each loss (D = samples), its lowest value at each C. x: the record '
               'stops. Hover a line for its rule.',
    'size': 'The same stops against the parameters of the model, with the bottom '
            'of each column in the frame. The color gives the training samples seen at the stop. The runs of one size '
            'are spread a little sideways. Solid: the line of this plot (a column counts with a weight: the samples '
            'of its longest run over the most samples; hover the line). Dashed: the joint law of each loss, '
            'along its compute-optimal line (a law of one size: at that size). The data does not fix E of the laws: '
            'the page uses the largest E that fits about as well.',
}
PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Timestral-backbone runs (cf #513)</title>
<style>
body { font-family: system-ui, sans-serif; margin: 0 24px 18px; color: #1f1f1f; background: #fff; max-width: 1500px; }
h1 { font-size: 19px; margin: 14px 0 2px; } p.sub { color: #555; margin: 4px 0 8px; font-size: 13px; }
nav { position: sticky; top: 0; z-index: 5; background: #fff; padding: 10px 0 8px; border-bottom: 1px solid #e3e3e3;
      display: flex; flex-wrap: wrap; gap: 6px; }
nav button { font: inherit; font-size: 13px; padding: 6px 12px; border: 1px solid #d0d0d0; border-radius: 16px;
             background: #f7f7f7; color: #333; cursor: pointer; }
nav button.on { background: #1f1f1f; border-color: #1f1f1f; color: #fff; }
#tip { position: fixed; z-index: 10; width: 560px; background: #fff; border: 1px solid #cfcfcf; border-radius: 8px;
       box-shadow: 0 6px 24px rgba(0,0,0,.18); padding: 10px 12px; font-size: 12px; pointer-events: none; }
#tip .label { font-weight: 600; font-size: 13px; margin-bottom: 2px; }
#tip .name { font-family: ui-monospace, monospace; font-size: 10.5px; color: #666; margin-bottom: 8px; word-break: break-all; }
#tip .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 6px 14px; }
#tip h3 { font-size: 11px; text-transform: uppercase; letter-spacing: .04em; color: #888; margin: 4px 0 2px; }
#tip table, #runs { border-collapse: collapse; width: 100%; }
#tip td { padding: 1.5px 0; vertical-align: top; } #tip td.k { color: #666; padding-right: 8px; width: 44%; }
#tip .stop td.v { font-weight: 600; }
#runs { margin-top: 8px; font-size: 12px; } #runs th, #runs td { padding: 4px 6px; border-bottom: 1px solid #eee; text-align: left; }
#runs th { cursor: pointer; background: #fafafa; position: sticky; top: 52px; } #runs tr:hover td { background: #f3f7ff; }
#runs td.num { text-align: right; font-variant-numeric: tabular-nums; }
</style></head><body>
<h1>Timestral-backbone runs of cf #513</h1>
<nav>__TABS__</nav>
<p class="sub">Hover a curve or a point: a card gives the settings of its run, and the run turns black. Drag to zoom,
double-click to zoom out. In the tab Runs, hover a row to mark its run in the plots.</p>
__SECTIONS__
<section id="tab-runs" hidden><table id="runs"><thead><tr>__HEAD__</tr></thead><tbody>__ROWS__</tbody></table></section>
<div id="tip" hidden></div>
<script>__PLOTLY__</script>
<script>
const RUNS = __RUNS__;
const FIGS = __FIGS__;
const HL_COUNT = {loss: 2, samples: 2, size: 2, compute: 4};
const tip = document.getElementById('tip'), divs = {}, made = {};
const fmt = (v, d) => Number(v).toLocaleString('en-US', {maximumFractionDigits: d || 0});
function rowsHtml(rows) { return rows.map(([k, v]) => `<tr><td class="k">${k}</td><td class="v">${v}</td></tr>`).join(''); }
function section(title, rows, cls) { return `<div class="${cls || ''}"><h3>${title}</h3><table>${rowsHtml(rows)}</table></div>`; }
function stopRows(run, p) {
  const own = run.offset ? `step ${fmt(p.steps - run.offset)} of this run, ${fmt(p.steps)} in all` : `step ${fmt(p.steps)}`;
  return [['stop', own], ['samples seen', fmt(p.samples)], ['GM-MASE', p.gm_mase.toFixed(4)],
          ['GM-CRPS', p.gm_crps.toFixed(4)], ['score', run.decode + ', full window']];
}
function pointSection(mode, run, data) {
  const k = data[1];
  if (mode === 'loss') {
    const c = run.curve, best = run.best ? `${run.best.gm_mase.toFixed(4)} at ${fmt(run.best.samples)} samples` : 'no score yet';
    return section('This point', [['samples seen', fmt(c.x[k])], [c.panel === 0 ? 'loss minus l_floor' : 'L_align',
                   c.y[k].toFixed(4)], ['best GM-MASE', best]], 'stop');
  }
  return section('This stop', stopRows(run, run.points[k]), 'stop');
}
function tipHtml(mode, run, data) {
  const s = Object.fromEntries(run.sections.map(x => [x.title, x.rows]));
  return `<div class="label">${run.label}</div><div class="name">${run.name} &middot; code ${run.code}</div>
    <div class="grid"><div>${pointSection(mode, run, data)}${section('Loss', s.Loss)}</div>
    <div>${section('Architecture', s.Architecture)}${section('Schedule', s.Schedule)}${section('Data', s.Data)}</div></div>`;
}
function place(ev) {
  const pad = 16, w = tip.offsetWidth, h = tip.offsetHeight;
  let x = ev.clientX + pad, y = ev.clientY - h / 2;
  if (x + w > window.innerWidth - 8) x = ev.clientX - w - pad;
  tip.style.left = Math.max(8, x) + 'px';
  tip.style.top = Math.min(Math.max(8, y), window.innerHeight - h - 8) + 'px';
}
function hlData(mode, run) {
  const none = [[], []], pts = run.points, scores = m => pts.map(p => p[m]);
  if (mode === 'loss') return !run.curve ? [none, none] : run.curve.panel === 0 ? [[run.curve.x, run.curve.y], none] : [none, [run.curve.x, run.curve.y]];
  if (!pts.length) return Array(HL_COUNT[mode]).fill(none);
  if (mode === 'compute') { const c = run.compute;
    return [[c.samples, scores('gm_mase')], [c.values, scores('gm_mase')], [c.samples, scores('gm_crps')], [c.values, scores('gm_crps')]]; }
  if (mode === 'size') { const xs = pts.map(() => run.size_x);
    return [[xs, scores('gm_mase')], [xs, scores('gm_crps')]]; }
  const xs = pts.map(p => p.samples);
  return [[xs, scores('gm_mase')], [xs, scores('gm_crps')]];
}
function highlight(mode, i) {
  const div = divs[mode]; if (!made[mode]) return;
  const n = div.data.length, count = HL_COUNT[mode], shift = (FIGS[mode].layout.meta || {}).shift || [];
  const d = i === null ? Array(count).fill([[], []]) : hlData(mode, RUNS[i]);
  Plotly.restyle(div, {x: d.map(p => p[0]), y: d.map((p, c) => p[1].map(v => v - (shift[c] || 0)))},
                 [...Array(count).keys()].map(c => n - count + c));
}
function makePlot(mode) {
  const div = divs[mode] = document.getElementById('plot-' + mode);
  return Plotly.newPlot(div, FIGS[mode].data, FIGS[mode].layout, {displaylogo: false, responsive: true}).then(() => {
    made[mode] = true;
    div.on('plotly_hover', ev => {
      const pt = ev.points.find(q => Array.isArray(q.customdata));
      if (!pt) return;
      tip.innerHTML = tipHtml(mode, RUNS[pt.customdata[0]], pt.customdata); tip.hidden = false; place(ev.event);
      highlight(mode, pt.customdata[0]);
    });
    div.on('plotly_unhover', () => { tip.hidden = true; highlight(mode, null); });
  });
}
function show(tab) {
  document.querySelectorAll('nav button').forEach(b => b.classList.toggle('on', b.dataset.tab === tab));
  document.querySelectorAll('section').forEach(s => s.hidden = s.id !== 'tab-' + tab);
  if (FIGS[tab]) made[tab] ? Plotly.Plots.resize(divs[tab]) : makePlot(tab);
}
document.querySelectorAll('nav button').forEach(b => b.addEventListener('click', () => show(b.dataset.tab)));
show('loss');
document.querySelectorAll('#runs tbody tr').forEach(tr => {
  tr.addEventListener('mouseenter', () => Object.keys(FIGS).forEach(m => highlight(m, Number(tr.dataset.run))));
  tr.addEventListener('mouseleave', () => Object.keys(FIGS).forEach(m => highlight(m, null)));
});
document.querySelectorAll('#runs th').forEach((th, col) => th.addEventListener('click', () => {
  const body = document.querySelector('#runs tbody'), rows = [...body.rows];
  const up = th.dataset.dir !== 'up'; th.dataset.dir = up ? 'up' : 'down';
  const key = r => { const t = r.cells[col].dataset.sort ?? r.cells[col].textContent; return isNaN(t) ? t : Number(t); };
  rows.sort((a, b) => (key(a) > key(b) ? 1 : key(a) < key(b) ? -1 : 0) * (up ? 1 : -1)).forEach(r => body.appendChild(r));
}));
</script></body></html>
"""


def table_rows(entries, extras):
    scored = sorted((i for i, e in enumerate(entries) if e['points']), key=lambda i: entries[i]['best']['gm_mase'])
    return ''.join(score_page.table_row(i, entries[i], *extras[i]) for i in scored)


def sections_html():
    notes = {key: ' ' + shifted_axis.NOTE for key in ('samples', 'size', 'compute')}
    return ''.join(f'<section id="tab-{key}" hidden><p class="sub">{text}{notes.get(key, "")}</p>'
                   f'<div id="plot-{key}"></div></section>' for key, text in SECTIONS.items())


def main():
    entries, extras = build_entries()
    positions = size_positions(entries)
    for entry in entries:
        entry['size_x'] = positions.get(entry['name'])
    add_compute(entries, extras)
    figures = {'loss': loss_figure(entries), 'samples': samples_figure(entries), 'size': size_figure(entries),
               'compute': compute_figure(entries)}
    page = (PAGE.replace('__TABS__', ''.join(f'<button data-tab="{k}">{t}</button>' for k, t in TABS))
            .replace('__SECTIONS__', sections_html())
            .replace('__HEAD__', ''.join(f'<th>{c}</th>' for c in score_page.TABLE_COLUMNS))
            .replace('__ROWS__', table_rows(entries, extras)).replace('__RUNS__', json.dumps(entries))
            .replace('__FIGS__', '{' + ','.join(f'"{k}": {f.to_json()}' for k, f in figures.items()) + '}'))
    OUT.write_text(page.replace('__PLOTLY__', plotly.offline.get_plotlyjs()))
    print(OUT, f'{OUT.stat().st_size / 1e6:.1f} MB')


if __name__ == '__main__':
    main()
