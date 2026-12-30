"""Build a private diagram of the 40 fresh choice slots per method from locked masks."""
import argparse
from collections import Counter
from pathlib import Path

from audit import audit, cells
from settings import NEW, load, name


def draw(work):
    audit(work, True)
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="690" '
           'viewBox="0 0 1060 690" font-family="DejaVu Sans, sans-serif">',
           '<title>Where 625 AT shortlists place iron across eight fresh streams</title>']

    def rect(x, y, w, h, color):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')

    def text(x, y, msg, size=19, color='#F2F6FC', weight=400):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'fill="{color}">{msg}</text>')

    colors = ['#27394E', '#FFA260', '#B9CADA']
    rect(0, 0, 1060, 690, '#0F1C2B')
    text(48, 42, 'C-CORE    /    625 AT     •     8 FRESH STREAMS     /     5 PICKS PER STREAM', 17, colors[2], 700)
    text(46, 95, 'Where the two shortlists varied the iron', 36, weight=700)
    for arm, title, x in [('direct', 'Top five by prediction', 48), ('diverse', 'Six-cell separation', 586)]:
        masks = [m for s in NEW for m in load(work / 'plans' / name(s))['picks'][arm]]
        counts = Counter(j for m in masks for j in cells(m))
        if len(masks) != 40 or sum(counts.values()) != 40 * 180:
            raise ValueError('Unexpected number of placements')
        text(x, 158, title, 24, weight=700)
        text(x, 192, f'{len(set(masks))} distinct designs in 40 picks', 19, colors[2])
        n = 0
        for i in range(15):
            for j in range(5, 26):
                if i < 9 and 11 <= j < 14:
                    continue
                count = counts[i*35+j]
                level = int(count > 0) + int(count == 40)
                n += level == 1
                rect(x+(j-5)*20, 219+i*20, 18, 18, colors[level])
        text(x, 554, f'{n} locations changed across picks', 21, colors[1], 700)
    for x, color, label in [(48, colors[2], 'Iron in all 40'), (320, colors[1], 'Iron in 1–39'), (609, colors[0], 'Air in all 40')]:
        rect(x, 590, 19, 19, color)
        text(x+30, 606, label, 18)
    text(48, 654, 'Every proposal uses 180 iron cells. The cutout is fixed. Colors show placement frequency.', 17, colors[2])
    svg.append('</svg>')
    return '\n'.join(svg)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    with args.out.open('x', encoding='utf-8') as f:
        f.write(draw(args.work))
