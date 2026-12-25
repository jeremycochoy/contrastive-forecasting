"""The y axis of the score plots: spaced as log(score - E), numbered with the score itself.
E of a panel is the lowest plateau of the laws drawn in it. Each law E_law + K / x^s then stays straight (E_law = E)
or bends up, toward less gain at large x: a law never bends down on the axis."""
import numpy as np
from matplotlib.ticker import FixedLocator, NullLocator

NOTE = ('Y axis: the score, spaced as log(score - E). E of a panel: the lowest plateau of its laws. Thus a law is '
        'straight or bends toward less gain, never down.')
ROUND_STEPS = (0.1, 0.05, 0.02, 0.01, 0.005)  # the roundest tick values first
TICK_COUNT = 8  # the ticks of an axis, at about even heights


def axis_plateau(laws):
    """E of the axis of a panel: the lowest plateau of its laws."""
    return min(float(law['E']) for law in laws)


def position(values, plateau):
    """The height on the axis: log10(score - E)."""
    return np.log10(np.maximum(np.asarray(values, float) - plateau, 1e-12))


def frame(lowest, plateau, bottom, top, margin):
    """(low, high) of a panel, in score: the top, and a bottom under the lowest stop by margin (a fraction of the
    axis height), or the fixed bottom when it is lower."""
    high, low = position(top, plateau), position(lowest, plateau)
    under = min(position(bottom, plateau), low - margin * (high - low))
    return plateau + 10.0 ** under, top


def ticks(low, high, plateau):
    """Round score values within (low, high): TICK_COUNT heights at even steps of the axis, each with the roundest
    score near it (within half a step). A value closer than half a step to the tick before it is left out."""
    heights = np.linspace(position(low, plateau), position(high, plateau), TICK_COUNT)
    half = (heights[1] - heights[0]) / 2
    chosen = []
    for height in heights:
        near = (plateau + 10.0 ** (height - half), plateau + 10.0 ** (height + half))
        for step in ROUND_STEPS:
            grid = (round(float(v), 6) for v in np.arange(np.ceil(near[0] / step) * step, near[1], step))
            values = [v for v in grid if low <= v <= high]
            if values:
                best = min(values, key=lambda v: abs(position(v, plateau) - height))
                if not chosen or position(best, plateau) - position(chosen[-1], plateau) >= half:
                    chosen.append(best)
                break
    return chosen


def tick_text(value):
    return f'{value:g}'


def apply(axis, plateau, limits):
    """A matplotlib y axis spaced as log(score - plateau), with round score ticks."""
    axis.set_yscale('function', functions=(lambda y: position(y, plateau), lambda z: plateau + 10.0 ** z))
    axis.set_ylim(*limits)
    values = ticks(*limits, plateau)
    axis.yaxis.set_major_locator(FixedLocator(values))
    axis.yaxis.set_minor_locator(NullLocator())
    axis.set_yticklabels([tick_text(v) for v in values])


def spacing_text(plateau):
    """The end of a y label, for example 'log scale of the score - 0.630'."""
    return f'log scale of the score - {plateau:.3f}'


def plotly_axis(plateau, limits):
    """The settings of a plotly y axis that shows score - plateau on a log scale, with round score ticks."""
    values = ticks(*limits, plateau)
    return dict(type='log', range=list(np.log10(np.array(limits) - plateau)),
                tickvals=[v - plateau for v in values], ticktext=[tick_text(v) for v in values])


def shift_traces(figure, plateaus):
    """y minus the plateau of its axis, for each trace of a plotly figure. plateaus: {'y': E, 'y2': E, ...}."""
    for trace in figure.data:
        name = trace.yaxis or 'y'
        if name in plateaus and trace.y is not None and len(trace.y):
            trace.y = [v - plateaus[name] for v in trace.y]
