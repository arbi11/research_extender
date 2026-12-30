"""Measure the actual mesh of the C-core's planar, static FEMM solution.

In the original geometry (seqTO_v2_env.py), the design window ends at
y = 26 mm and the group-5 armature occupies x = 0..15 and y = 27..33 mm.
Use the fixed strip 0 < x < 15 and 26 < y < 27 mm across the entire
armature face. This includes fringing regions where a design ends early.
Nodes on the strip perimeter are excluded. Elements count by centroid.
"""
from array import array
from hashlib import sha256
from math import isfinite
from pathlib import Path
from struct import Struct


def metrics(path):
    """Hash ordered coordinates and triangle indices, ignoring fields and materials.

    Counts are unsigned 64-bit big-endian, coordinates are binary64 big-endian,
    and zero-based vertex indices are unsigned 32-bit big-endian. Stream the
    triangles and retain only two doubles per node.
    """
    count, xy, vertices = Struct(">Q"), Struct(">dd"), Struct(">III")
    digest = sha256()
    xs, ys = array("d"), array("d")
    gap_nodes = gap_triangles = 0
    with Path(path).open("rb") as f:
        for line in f:
            if line.strip() == b"[Solution]":
                break
        else:
            raise ValueError("Missing FEMM solution")
        nodes = int(f.readline())
        if nodes < 3:
            raise ValueError("Empty FEMM mesh")
        digest.update(count.pack(nodes))
        for _ in range(nodes):
            sx, sy, _rest = f.readline().split(None, 2)
            x, y = float(sx), float(sy)
            if not (isfinite(x) and isfinite(y)):
                raise ValueError("Non-finite node")
            xs.append(x)
            ys.append(y)
            digest.update(xy.pack(x, y))
            if 0 < x < 15 and 26 < y < 27:
                gap_nodes += 1
        triangles = int(f.readline())
        if triangles <= 0:
            raise ValueError("Missing triangles")
        digest.update(count.pack(triangles))
        for _ in range(triangles):
            sa, sb, sc, _rest = f.readline().split(None, 3)
            a, b, c = int(sa), int(sb), int(sc)
            if not (0 <= a < nodes and 0 <= b < nodes and 0 <= c < nodes):
                raise ValueError("Unknown vertex index")
            if a == b or b == c or c == a:
                raise ValueError("Repeated vertex index")
            digest.update(vertices.pack(a, b, c))
            if (3 * 26 < ys[a] + ys[b] + ys[c] < 3 * 27 and
                    0 < xs[a] + xs[b] + xs[c] < 3 * 15):
                gap_triangles += 1
    if not gap_triangles:
        raise ValueError("No elements in the C-core gap")
    return dict(nodes=nodes, triangles=triangles, mesh_sha256=digest.hexdigest(),
                gap_nodes=gap_nodes, gap_triangles=gap_triangles)


if __name__ == "__main__":
    import json
    import sys

    for filename in sys.argv[1:]:
        print(json.dumps(metrics(filename), sort_keys=True))
