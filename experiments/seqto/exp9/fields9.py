"""Lossless FEMM 5 archive for the 200 matched-pair solutions.

Store the ordered mesh once. Each numbered .dat contains the exact decimal
nodal potentials and the remaining solution tail. No numbers are re-rounded.
The .fem files in paired/ supply the per-call material labels and headers.
"""
import argparse
import hashlib
import json
from pathlib import Path

CALLS = range(1, 201)
NODES = 56457
ELEMENTS = 112092
HEADER = b'[Solution]\n56457\n'
END_NODE = b'\t-1\t\n'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def models(work):
    shared = None
    for i in CALLS:
        folder = Path(work) / 'paired' / f'{i:03d}'
        row = json.loads((folder / 'result.json').read_text())
        model = (folder / 'design.fem').read_bytes()
        require(row['call'] == i and sha(model) == row['model'], f'Wrong .fem at {i}')
        header, token, _ = model.partition(b'[NumBlockLabels]')
        if shared is None:
            shared = header
        require(token and header == shared, f'Model header mismatch at {i}')
        yield i, folder, model, row['solution']


def pack(work, dest):
    """Save the common mesh and the per-call solution data in a fresh folder."""
    dest = Path(dest)
    dest.mkdir(parents=True)
    common = None
    for i, folder, model, expected in models(work):
        data = (folder / 'design.ans').read_bytes()
        require(sha(data) == expected, f'Original solution mismatch at {i}')
        prefix = model + HEADER
        require(data.startswith(prefix), f'Wrong solution header at {i}')
        *nodes, rest = data[len(prefix):].split(b'\n', NODES)
        require(len(nodes) == NODES, f'Node count mismatch at {i}')
        if common is None:
            # Include the element count and every triangle row in their original order.
            *triangles, tail = rest.split(b'\n', ELEMENTS + 1)
            require(len(triangles) == ELEMENTS + 1 and triangles[0] == b'112092',
                    'Triangle count mismatch')
            elements = rest[:len(rest)-len(tail)]
            (dest / 'elements.dat').write_bytes(elements)
        require(rest.startswith(elements), f'Triangle mismatch at {i}')
        coords, values = [], []
        for node in nodes:
            x, y, field, suffix = node.split(b'\t', 3)
            require(suffix == b'-1\t' and field, f'Unexpected node at {i}')
            coords.append(x + b'\t' + y + b'\t')
            values.append(field)
        if common is None:
            common = coords
            (dest / 'coordinates.dat').write_bytes(b'\n'.join(coords))
        require(coords == common, f'Node coordinates differ at {i}')
        (dest / f'{i:03d}.dat').write_bytes(b'\n'.join(values) + b'\n' + rest[len(elements):])


def solutions(work):
    """Yield (call number, exact .ans bytes), checking every solution digest."""
    src = Path(work) / 'fields'
    coords = (src / 'coordinates.dat').read_bytes().split(b'\n')
    elements = (src / 'elements.dat').read_bytes()
    require(len(coords) == NODES and elements.startswith(b'112092\n') and
            elements.count(b'\n') == ELEMENTS + 1, 'Malformed shared mesh')
    for i, _, model, expected in models(work):
        *values, tail = (src / f'{i:03d}.dat').read_bytes().split(b'\n', NODES)
        require(len(values) == NODES, f'Potential count mismatch at {i}')
        nodes = b''.join(xy + v + END_NODE for xy, v in zip(coords, values))
        data = b''.join((model, HEADER, nodes, elements, tail))
        require(sha(data) == expected, f'Restored solution mismatch at {i}')
        yield i, data


def restore(work, dest):
    dest = Path(dest)
    dest.mkdir(parents=True)
    for i, data in solutions(work):
        folder = dest / f'{i:03d}'
        folder.mkdir()
        source = Path(work) / 'paired' / folder.name / 'design.fem'
        (folder / 'design.fem').write_bytes(source.read_bytes())
        (folder / 'design.ans').write_bytes(data)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--pack', action='store_true')
    mode.add_argument('--restore', action='store_true')
    p.add_argument('--work', required=True, type=Path)
    p.add_argument('--dest', required=True, type=Path)
    a = p.parse_args()
    (pack if a.pack else restore)(a.work, a.dest)
    print('Verified', len(CALLS), 'solutions in', a.dest)
