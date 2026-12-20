"""One-, two- and three-cell exchange neighborhoods, with legal controller paths.

Original legal layouts are unions of clipped 3x3 brushes. A single-cell brush
immediately after a hard action cannot change a mask because its landing cell
is already inside the preceding hard brush. Use this property for exact
necessary conditions on small changes. Generate additions by unions of newly
available brush footprints. Delete a connected boundary patch and discard a
target if any cell lacks an admissible covering brush. A separate constructive
search certifies a legal paint order. Search may miss legal targets.
"""
from functools import lru_cache


def bits(mask):
    while mask:
        bit = mask & -mask
        yield bit
        mask ^= bit


def neighbors(mask):
    # SeqTO design columns have guard columns in every row.
    return mask >> 1 | mask << 1 | mask >> 35 | mask << 35


@lru_cache(maxsize=1)
def grid():
    import numpy as np
    from ccore_femm import DESIGN_CELLS, mask_key
    from seqto_v3 import paint, start_layout, START_POS, apply_move
    start = int(mask_key(start_layout()),16)
    blank = np.zeros((18,35), dtype=np.int32)
    brushes, graph = {}, {}
    for pos in DESIGN_CELLS:
        r,c = pos
        cell = 1 << (631 - 35*r - c)
        mask = blank.copy()
        paint(mask, r, c, True)
        brushes[cell] = int(mask_key(mask),16)
        for soft in (False,True):
            adj = []
            for a in (4,7,5,6,0,3,1,2):
                m,dst,ok,_ = apply_move(blank,pos,0 if soft else 4,a)
                if ok:
                    adj.append((int(mask_key(m),16),(dst,a<4),str(a)))
            graph[pos,soft] = adj
    return start, (START_POS, False), brushes, graph


def _cutouts(base, size, start, domain):
    boundary = base & neighbors((domain | neighbors(domain)) & ~base)
    allowed = base & ~start
    patches = set(bits(boundary & allowed))
    for _ in range(1,size):
        patches = {p|z for p in patches for z in bits(allowed & neighbors(p) & ~p)}
    return sorted(patches)


def candidates(key, sizes=(1,2,3)):
    """Yield exact-size 180-cell possible neighbors, always require legal certification."""
    base = int(key,16)
    start,_,brushes,_ = grid()
    if base.bit_count()!=180 or start & ~base or base & ~sum(brushes):
        raise ValueError("Not a valid full-size SeqTO seed")
    cap = max(sizes)
    additions = {0}
    for m in sorted({v & ~base for v in brushes.values()}):
        if 0 < m.bit_count() <= cap:
            additions.update({p|m for p in additions if (p|m).bit_count()<=cap})
    for size in sizes:
        cuts = _cutouts(base,size,start,sum(brushes))
        loss = [(x, sum(set(bits_to_cover(x, brushes)))) for x in cuts]
        for more in sorted(a for a in additions if a.bit_count()==size):
            full = base | more
            legal = sum(c for c,m in brushes.items() if not (m & ~full))
            for cut,removed in loss:
                cover = legal & ~removed
                target = full & ~cut
                # Removed brushes only affect cells in their own footprints.
                if all(brushes[y]&cover for y in bits(target & spread(removed & legal,brushes))):
                    yield format(target, '0158x')


def bits_to_cover(mask, brushes):
    for bit in bits(mask):
        yield from bits(brushes[bit])


def spread(mask, brushes):
    out = 0
    for bit in bits(mask):
        out |= brushes[bit]
    return out


def witness(key, limit=75):
    """Paint target with legal moves. Return a complete action string or None."""
    filled,head,_,graph = grid()
    target=int(key,16)
    if target.bit_count()!=180 or filled & ~target:
        return None
    path=''
    while filled != target and len(path)<limit:
        frontier=[(head,'')]
        visited={head}
        chosen=None
        while frontier and not chosen:
            pending=[]
            high=0
            for src,prefix in frontier:
                for brush,dest,a in graph[src]:
                    if dest in visited or brush & ~target:
                        continue
                    visited.add(dest)
                    new = (brush & ~filled).bit_count()
                    if new>high:
                        chosen = (brush,dest,prefix+a)
                        high = new
                        if high==9:
                            break
                    elif not new:
                        pending.append((dest,prefix+a))
                if high==9:
                    break
            frontier=pending
        if chosen is None:
            return None
        brush,head,walk=chosen
        filled |= brush
        path += walk
    return path if filled==target and len(path)<=limit else None


def alternatives(key, sizes=(1,2,3)):
    for alt in candidates(key,sizes):
        path = witness(alt)
        if path is not None:
            yield alt,path
