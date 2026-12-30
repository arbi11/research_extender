"""Draw the two fresh geometry comparisons as a private SVG from solver ledgers."""
import argparse
from pathlib import Path

from trial import IRON, NEW_SEED, load, tag


def compare(work, at):
    name = tag(2, at, NEW_SEED) + '.json'
    paid = load(work / 'first' / name)['paid']
    outcome = load(work / 'verify' / name)
    truth = outcome['forces']
    baseline = {key: row['N'] for key, row in paid.items()}
    baseline.update({key: truth[key] for key in outcome['selected']['ppo']})
    ordinary = max(baseline, key=baseline.get)
    proposal = max(outcome['selected']['direct'], key=truth.get)
    masks = [format(int(k, 16), '0632b') for k in (ordinary, proposal)]
    if any(len(s) != 632 or not s.endswith('00') or s.count('1') != IRON for s in masks):
        raise ValueError('Unexpected design encoding or incomplete mask')
    return baseline[ordinary], truth[proposal], *masks


def draw(work):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="682" '
           'viewBox="0 0 1024 682" font-family="DejaVu Sans, sans-serif">',
           '<title>Force and geometry changes on the fresh s2 stream</title>']
    gray, white, green, orange, air = '#a9bace', '#F3F8FC', '#30E3B1', '#FFA662', '#293B50'

    def rect(x, y, width, height, fill, r=0):
        svg.append(f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="{r}" fill="{fill}"/>')

    def label(x, y, msg, size=18, fill='#EFF4F7', weight=400):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'fill="{fill}">{msg}</text>')

    rect(0, 0, 1024, 682, '#101B29')
    label(43, 42, 'FEMM 5    /    C-CORE     •     FRESH S2 STREAM     /     200 EVALUATIONS', 16, gray, 700)
    label(42, 90, 'Where the best completion moved iron', 36, white, 700)
    for at, x in ((500, 44), (625, 542)):
        f, g, p, d = compare(work, at)
        delta = 100 * (g / f - 1)
        moved = sum(a == '1' and b == '0' for a, b in zip(p, d))
        label(x, 150, f'{at} AT', 25, white, 700)
        label(x + 150, 150, f'{moved} cell' + ('s' if moved != 1 else '') + ' moved', 19, gray)
        label(x + 329, 150, f'{delta:+.2f}%', 20, green if delta > 0 else orange, 700)
        label(x, 185, f'PPO {f:.3f} N   →   Proposal {g:.3f} N', 18, white)
        occupied = 0
        colors = {'00': air, '11': gray, '10': orange, '01': green}
        for i in range(15):
            for j in range(5, 26):
                if i < 9 and 11 <= j < 14:  # Fixed coil
                    continue
                pair = p[i * 35 + j] + d[i * 35 + j]
                occupied += pair != '00'
                rect(x + (j - 5) * 20, 209 + i * 20, 18, 18, colors[pair], 1)
        if occupied != IRON + moved:
            raise ValueError('Iron outside the design window')
        label(x, 545, 'Keep the proposal' if g > f else 'Keep the PPO design', 20, white, 700)
    for x, fill, msg in [(44, gray, 'Shared iron'), (258, orange, 'PPO only'),
                         (452, green, 'Proposal only'), (719, air, 'Air in both')]:
        rect(x, 579, 19, 19, fill, 1)
        label(x + 30, 595, msg, 17, white)
    label(44, 645, 'Each panel compares PPO with the strongest of five verified proposals. '
                   'The cutout is fixed.', 18, gray)
    svg.append('</svg>')
    return '\n'.join(svg)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    with args.out.open('x', encoding='utf-8') as f:
        f.write(draw(args.work))
