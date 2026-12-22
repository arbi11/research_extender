"""Draw the private Experiment 12 search and change map from measured FEMM calls."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np

BG = '#0d1929'
INK = '#f5f9fc'
SUB = '#bbcee1'
GRID = '#30465d'
PANEL = '#162b40'
DOT = '#99c5fa'
AQUA = '#58edc5'
GOLD = '#ffd379'
CORAL = '#ff8171'
IRON = '#658ab3'
TOL = 1e-5


def table(path):
    with path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    by_call = {int(r['call']): r for r in rows}
    if len(rows) != len(by_call):
        raise ValueError('Duplicate call index')
    return by_call


def mask(key):
    data = bytes.fromhex(key)
    bits = np.unpackbits(np.frombuffer(data, dtype='uint8'))
    if len(data) != 79 or bits[:630].sum() != 180 or bits[630:].any():
        raise ValueError('Invalid mask')
    return bits[:630].reshape(18, 35).astype(bool)


def measurements(work):
    pairs = table(work / 'paired.csv')
    choices = table(work / 'choices.csv')
    if set(pairs) != set(range(1, 201)):
        raise ValueError('Expected 200 measurements')
    calls = list(range(1, 197))
    if any(pairs[i]['key'] != choices[i]['key'] or int(choices[i]['group']) != (i-1)//49+1
           for i in calls):
        raise ValueError('Unmatched measurement or incorrect wave')
    if len({pairs[i]['key'] for i in calls + [197]}) != 197:
        raise ValueError('Duplicate design among the candidates and baseline')
    force = np.array([float(pairs[i]['force_N']) for i in range(1, 201)])
    if not np.all(np.isfinite(force) & (force > 0)):
        raise ValueError('Invalid force')
    best = int(force[:196].argmax()) + 1
    repeats = [i for i in (198, 199, 200) if pairs[i]['key'] == pairs[best]['key']]
    if not repeats or any(abs(force[i-1] - force[best-1]) > TOL for i in repeats):
        raise ValueError('Best candidate has no matching repeat within tolerance')
    return force[:196].reshape(4, 49), force[196], best, mask(pairs[197]['key']), mask(pairs[best]['key'])


def geometry(ax, before, after):
    # Display the design grid as stored. Column increases rightwards and row downwards.
    ax.set(xlim=(2, 33), ylim=(15, 0), aspect='equal')
    ax.set_axis_off()
    ax.add_patch(Rectangle((5, 0), 21, 15, facecolor=PANEL))
    for r in range(15):
        for c in range(5, 26):
            source, target = before[r, c], after[r, c]
            color = IRON if source and target else CORAL if source else AQUA if target else PANEL
            ax.add_patch(Rectangle((c, r), 1, 1, facecolor=color, edgecolor=BG, lw=.68))
            if source != target:
                ax.text(c+.5, r+.5, '−' if source else '+', ha='center', va='center',
                        color=BG, weight='bold', fontsize=12)
    for c in (2, 11):
        ax.add_patch(Rectangle((c, 0), 3, 9, facecolor='#9c6341', edgecolor=BG))
        ax.text(c+1.5, 4.5, 'Coil', rotation=90, ha='center', va='center', color=INK,
                fontsize=13, weight='bold')
    ax.add_patch(Rectangle((27, 0), 6, 15, facecolor='#3c526c'))
    ax.text(30, 7.5, 'Armature', rotation=90, ha='center', va='center',
            color=INK, fontsize=14, weight='bold')


def draw(work, out):
    waves, baseline, call, before, after = measurements(work)
    best = waves.max()
    delta = best - baseline
    changed = int(np.count_nonzero(before & ~after))
    title = ('A new record for the C-core' if delta > TOL else
             'The record stands after 196 trials' if delta < -TOL else
             'The best candidate ties the record')
    fig = plt.figure(figsize=(8.5, 13.2), dpi=175, facecolor=BG)

    def label(x, y, text, size, color=INK, bold=False, align='left'):
        fig.text(x, y, text, fontsize=size, family='DejaVu Sans', ha=align,
                 va='center', weight='bold' if bold else 'normal', color=color)

    def box(x, y, w, h, color):
        fig.add_artist(Rectangle((x, y), w, h, transform=fig.transFigure,
                                 facecolor=color, edgecolor='none', zorder=0))

    label(.05, .965, 'EXPERIMENT 12     /     625 AT     /     200 FEMM SOLVES', 12.6, SUB, True)
    label(.05, .917, title, 23.2, INK, True)
    box(.04, .796, .92, .083, PANEL)
    for x, name, value, color in [
        (.062, 'Prior record', f'{baseline:.5f} N', GOLD),
        (.371, 'Best candidate', f'{best:.5f} N', AQUA),
        (.687, 'Difference', f'{delta:+.5f} N'.replace('-', '−'), INK),
    ]:
        label(x, .856, name, 13.5, SUB, True)
        label(x, .821, value, 17.5, color, True)

    label(.05, .756, 'Measured force (N)', 18, INK, True)
    for x in (.674, .695, .716):
        box(x, .755, .014, .0018, GOLD)
    label(.95, .756, 'Prior record', 13, GOLD, True, 'right')
    label(.05, .723, 'Each wave tests 49 designs. Diamonds mark the strongest.', 13, SUB)
    left, width = .130, .823
    ax = fig.add_axes([left, .492, width, .203], facecolor=BG)
    low, high = min(baseline, waves.min()), max(baseline, best)
    spread = max(.0001, high - low)
    ax.set(xlim=(0, 4), ylim=(low-.065*spread, high+.085*spread))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    ax.set_xticks([])
    ax.tick_params(colors=SUB, labelsize=12, length=0, pad=6)
    ax.grid(axis='y', color=GRID, lw=.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    for i in (1, 2, 3):
        ax.axvline(i, color=GRID, lw=.85)
    ax.axhline(baseline, color=GOLD, lw=1.5, ls=(0, (4, 3)), zorder=3)
    for i, vals in enumerate(waves):
        # Horizontal position is selection order within each wave.
        xs = i + np.linspace(.08, .92, len(vals))
        j = vals.argmax()
        ax.scatter(xs, vals, color=DOT, edgecolor=BG, lw=.45, alpha=.9, s=28, zorder=4)
        ax.scatter(xs[j], vals[j], color=AQUA, marker='D', edgecolor=BG,
                   lw=1, s=100, zorder=5)
        x = left + width * (i+.5) / 4
        label(x, .468, f'Wave {i+1}', 12.4, SUB, True, 'center')
        label(x, .442, f'{vals[j]:.5f}', 13.3, AQUA, True, 'center')
    label(.05, .442, 'Best', 11.2, SUB, True)
    box(.05, .412, .90, .0012, GRID)
    label(.05, .381, f'How candidate {call} changed the core', 18, INK, True)
    for x, word, color in [(.05, 'Iron retained', IRON), (.393, f'{changed} removed', CORAL),
                            (.692, f'{changed} added', AQUA)]:
        box(x, .339, .022, .0142, color)
        label(x+.036, .346, word, 13.3, SUB, True)
    geometry(fig.add_axes([.05, .076, .9, .245]), before, after)
    label(.05, .049, 'Both layouts use 180 iron cells in the half model at 625 AT.', 12.5, SUB)
    label(.05, .024, 'The 200 solves include a record check and three repeat runs.', 12.5, SUB)
    fig.savefig(out, facecolor=BG)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    draw(args.work, args.out)
