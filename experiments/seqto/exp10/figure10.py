"""Plot the fixed 1 T decision rule from a completed 100-pair public ledger."""
import argparse
import csv
import math
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator, StrMethodFormatter


CUT = 1.0
TOL = 1e-5
BG = '#0D1929'
INK = '#F5F9FC'
SUBTLE = '#B4C9DA'
GRID = '#304458'
LOW = '#5DE6C3'
HIGH = '#FFAE75'


def values(path):
    with path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    if sorted(int(r['pair']) for r in rows) != list(range(1, 101)):
        raise ValueError('Expected one record per pair, numbered 1 to 100')
    points = []
    for r in rows:
        x = float(r['donor_T'])
        y = float(r['after_N']) - float(r['before_N'])
        if not (0 <= x <= 2 and math.isfinite(y) and y == float(r['delta_N'])):
            raise ValueError('Invalid source field or force change at pair ' + r['pair'])
        points.append((x, y))
    return points


def plot(path, target):
    points = values(path)
    xs, ys = zip(*points)
    always = mean(ys)
    selective = mean(y if x < CUT else 0.0 for x, y in points)
    advantage = mean(0.0 if x < CUT else -y for x, y in points)
    fig = plt.figure(figsize=(9, 11.4), dpi=155, facecolor=BG)

    def label(x, y, text, size, color=INK, bold=False, right=False):
        fig.text(x, y, text, fontsize=size, family='DejaVu Sans',
                 color=color, weight='bold' if bold else 'normal',
                 ha='right' if right else 'left', va='center')

    label(.055, .958, 'EXPERIMENT 10     /     625 AT     /     200 FEMM SOLVES', 13, SUBTLE, True)
    label(.055, .897, 'Should we move the iron cell?', 27, bold=True)
    label(.055, .841, 'Each dot is one pair. Above zero, the move increased force.', 15, SUBTLE)
    ax = fig.add_axes([.132, .461, .806, .325], facecolor=BG)
    left = max(0, min(.5, .1 * math.floor(10 * (min(xs) - .067))))
    right = max(1.5, .1 * math.ceil(10 * (max(xs) + .067)))
    high = max(max(ys), .05)
    low = min(min(ys), -.05)
    margin = .085 * (high - low)
    ax.set_xlim(left, right)
    ax.set_ylim(low - margin, high + margin)
    ax.axvspan(left, CUT, color=LOW, alpha=.045, lw=0)
    ax.axvspan(CUT, right, color=HIGH, alpha=.05, lw=0)
    ax.set_axisbelow(True)
    ax.grid(axis='y', color=GRID, lw=.7)
    ax.axvline(CUT, color=INK, lw=1.3, ls=(0, (4, 4)))
    ax.axhline(0, color=INK, lw=1.2)
    ax.scatter(xs, ys, s=65, c=[LOW if x < CUT else HIGH for x in xs],
               edgecolors=BG, linewidths=.75, zorder=4, alpha=.88)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
    ax.set_xticks([i / 5 for i in range(11) if left <= i / 5 <= right])
    ax.xaxis.set_major_formatter(StrMethodFormatter('{x:.1f}'))
    ax.tick_params(colors=SUBTLE, labelsize=13, length=0, pad=7)
    for x, tick in zip(ax.get_xticks(), ax.get_xticklabels()):
        if x == CUT:
            tick.set_color(INK)
            tick.set_weight('bold')
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel('Flux density in the source cell before the move (T)',
                  color=SUBTLE, fontsize=14, labelpad=10)
    ax.set_ylabel('Change in force (N)', color=SUBTLE, fontsize=14, labelpad=7)

    for j, (title, color) in enumerate([('Below 1 T', LOW), ('At least 1 T', HIGH)]):
        group = [y for x, y in points if (x >= CUT) == bool(j)]
        wins = sum(y > TOL for y in group)
        left = .055 + .455 * j
        fig.add_artist(Rectangle((left, .244), .435, .132, transform=fig.transFigure,
                                 facecolor=color, alpha=.083, edgecolor='none'))
        label(left+.02, .349, title, 15, color, True)
        detail = f'{wins} of {len(group)} improved' if group else 'No observations'
        label(left+.02, .309, detail, 17, INK, True)
        gain = f'Mean change   {mean(group):+.3f} N' if group else 'Mean unavailable'
        label(left+.02, .27, gain, 14, SUBTLE)

    label(.055, .206, 'MEAN CHANGE ACROSS ALL 100 STARTING DESIGNS', 13, SUBTLE, True)
    for y, title, value in [(.162, 'Always move', always),
                            (.119, 'Move only below 1 T', selective)]:
        label(.055, y, title, 16)
        label(.945, y, f'{value:+.3f} N', 16, INK, True, True)
    fig.add_artist(Rectangle((.055, .092), .89, .0015, transform=fig.transFigure,
                             facecolor=GRID, edgecolor='none'))
    label(.055, .054, 'Effect of using the cutoff', 16, INK, True)
    label(.945, .054, f'{advantage:+.3f} N', 18, INK, True, True)
    fig.savefig(target, facecolor=BG)
    plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pairs', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    a = p.parse_args()
    plot(a.pairs, a.out)
