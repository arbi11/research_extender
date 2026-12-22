"""Plot measured paired decisions and the full search peak for Experiment 13."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np

BG, PANEL, GRID = '#0c1929', '#162b40', '#31465d'
INK, SUB, LIGHT = '#f4f8fc', '#bfd0e2', '#90bde7'
MINT, RED, GOLD = '#55edc5', '#ff9382', '#ffd579'
COHORTS = ('local2', 'local3', 'family1', 'family2', 'family3', 'family4', 'family5')
COUNTS = (20, 20, 8, 8, 8, 8, 8)
LABELS = ('Local 2', 'Local 3', 'Family 1', 'Family 2', 'Family 3', 'Family 4', 'Family 5')
TOL = 1e-5


def table(path, index, n):
    with path.open(newline='') as f:
        rows = list(csv.DictReader(f))
    data = {int(r[index]): r for r in rows}
    if len(rows) != n or set(data) != set(range(1, n+1)):
        raise ValueError(f'Invalid {index} IDs in {path.name}')
    return data


def measure(work):
    pairs = table(work / 'paired.csv', 'call', 200)
    dec = table(work / 'decisions.csv', 'parent', 80)
    force = {i: float(r['force_N']) for i, r in pairs.items()}
    if not all(np.isfinite(x) and x > 0 for x in force.values()):
        raise ValueError('Invalid force')
    data = []
    for i in range(1, 81):
        r = dec[i]
        raw, gate, child = (int(r[k]) for k in ('raw_move', 'gated_move', 'child'))
        if not (raw in (0, 1) and gate in (0, 1) and gate <= raw and
                gate == int(raw and int(r['nonpositive']) == 0) and
                (81 <= child <= 196 if raw else child == 0)):
            raise ValueError(f'Invalid decision at {i}')
        if int(pairs[i]['group']) != 1 or (raw and int(pairs[child]['group']) != 2):
            raise ValueError(f'Parent or child from wrong stage at {i}')
        delta = force[child] - force[i] if raw else 0.
        data.append((COHORTS.index(r['cohort']), delta, delta if gate else 0., raw, gate))
    grp, raw, checked, moves, kept = np.array(sorted(data), dtype=float).T
    if tuple(np.bincount(grp.astype(int))) != COUNTS:
        raise ValueError('Wrong stratum sizes')
    winner = max(range(1, 197), key=force.get)
    if not any(abs(force[j] - force[winner]) <= TOL for j in (198, 199, 200)):
        raise ValueError('Peak lacks confirmation')
    return grp, raw, checked, moves > kept, winner, force[winner], force[197]


def signed(x, digits=3):
    if abs(x) < .5 * 10**-digits:
        return f'{0.:.{digits}f}'
    return f'{x:+.{digits}f}'.replace('-', '−')


def draw(work, out):
    grp, raw, checked, veto, call, peak, baseline = measure(work)
    diff = checked - raw
    good, bad = (diff > TOL).sum(), (diff < -TOL).sum()
    effect = diff.mean()
    accent = MINT if effect > TOL else RED if effect < -TOL else GOLD
    fig = plt.figure(figsize=(8.5, 14.4), dpi=180, facecolor=BG)

    def label(x, y, text, size=13, color=INK, bold=False, align='left'):
        fig.text(x, y, text, ha=align, va='center', color=color, fontsize=size,
                 family='DejaVu Sans', weight='bold' if bold else 'normal')

    def box(x, y, w, h, color):
        fig.add_artist(Rectangle((x, y), w, h, transform=fig.transFigure,
                                 facecolor=color, edgecolor='none', zorder=0))

    label(.05, .971, 'EXPERIMENT 13     /     625 AT     /     200 FEMM SOLVES', 12.5, SUB, True)
    label(.05, .928, 'Does the stability check help?', 24, INK, True)
    label(.05, .89, 'Mean force gain over staying at each of 80 starting designs', 13, SUB)
    box(.04, .786, .92, .08, PANEL)
    for x, title, val, color in [
        (.063, 'Original model', raw.mean(), LIGHT),
        (.372, 'With check', checked.mean(), INK),
        (.688, 'Difference', effect, accent),
    ]:
        label(x, .842, title, 13.3, SUB, True)
        label(x, .809, f'{signed(val, 4)} N', 17, color, True)

    label(.05, .751, 'Each start, paired by design', 18, INK, True)
    label(.05, .718, 'Dots show original gains. Diamonds mark rejected moves.', 12.5, SUB)
    for x, color, text in [(.05, LIGHT, f'{80-good-bad} unchanged'),
                           (.343, MINT, f'{good} loss{"es" if good != 1 else ""} avoided'),
                           (.675, RED, f'{bad} gain{"s" if bad != 1 else ""} missed')]:
        box(x, .677, .019, .011, color)
        label(x+.028, .682, text, 12.1, color, True)
    left, width = .14, .81
    ax = fig.add_axes([left, .508, width, .139], facecolor=BG)
    lo, hi = min(0., raw.min()), max(0., raw.max())
    margin = .12 * max(.1, hi-lo)
    ax.set(xlim=(-.85, 79.85), ylim=(lo-margin, hi+margin))
    ax.set_xticks([])
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
    ax.tick_params(colors=SUB, labelsize=11.6, length=0, pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis='y', color=GRID, lw=.8)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.axhline(0, color=SUB, lw=1, alpha=.8)
    for i in np.cumsum(COUNTS)[:-1]:
        ax.axvline(i-.5, color=GRID, lw=.9)
    xs = np.arange(80)
    ax.scatter(xs[~veto], raw[~veto], s=21, color=LIGHT, edgecolor=BG, lw=.45, zorder=3)
    for i in np.flatnonzero(veto):
        color = MINT if diff[i] > TOL else RED if diff[i] < -TOL else LIGHT
        ax.plot([i, i], [raw[i], checked[i]], color=color, lw=1.25)
        ax.scatter(i, raw[i], s=28, color=color, edgecolor=BG, lw=.5, zorder=4)
        ax.scatter(i, checked[i], s=22, marker='D', color=INK, edgecolor=BG, lw=.45, zorder=5)
    label(.05, .659, 'N', 11.2, SUB, True)
    for i, text in enumerate(['Local 2', 'Local 3', 'F1', 'F2', 'F3', 'F4', 'F5']):
        x = left + width * (xs[grp == i].mean()+.85) / 80.7
        label(x, .49, text, 11.4, SUB, True, 'center')

    label(.05, .45, 'Mean gain by starting group (N)', 17.7, INK, True)
    for x, title in [(.05, 'Group'), (.307, 'Starts'), (.526, 'Original'),
                     (.738, 'Checked'), (.947, 'Change')]:
        label(x, .416, title, 12.6, SUB, True, 'left' if x == .05 else 'right')
    for i, name in enumerate(LABELS):
        y = .385 - i*.029
        if i % 2 == 0:
            box(.04, y-.014, .92, .028, PANEL)
        sample = grp == i
        value = diff[sample].mean()
        color = MINT if value > TOL else RED if value < -TOL else SUB
        label(.05, y, name, 12.8, INK)
        for x, text, ink in [(.307, str(sample.sum()), SUB), (.526, signed(raw[sample].mean()), LIGHT),
                             (.738, signed(checked[sample].mean()), INK), (.947, signed(value), color)]:
            label(x, y, text, 12.7, ink, x == .947, 'right')
    label(.05, .174, 'Local 2 and 3 start two and three relocations from the record.', 12.1, SUB)
    box(.04, .036, .92, .116, PANEL)
    label(.062, .13, f'Peak across all 196 new designs   /   call {call}', 15, INK, True)
    for x, name, text, color in [
        (.062, 'Prior record', f'{baseline:.5f} N', GOLD),
        (.372, 'Best design', f'{peak:.5f} N', INK),
        (.688, 'Difference', f'{signed(peak-baseline, 5)} N',
         MINT if peak-baseline > TOL else RED if peak-baseline < -TOL else SUB),
    ]:
        label(x, .098, name, 12.8, SUB, True)
        label(x, .064, text, 15.5, color, True)
    label(.05, .017, 'The budget includes a record check and three repeat measurements.', 11.4, SUB)
    fig.savefig(out, facecolor=BG)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    draw(args.work, args.out)
