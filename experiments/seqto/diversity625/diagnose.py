"""Post-hoc checks of the four replaced slots and reachability of the old record.

Run only after the primary assessment. This reads terminal labels for analysis.
It never calls a solver, fits a model or alters a plan.
"""
from statistics import fmean

from assessment import RECORD, TOL, render, signatures
from audit import audit, require
from measure import geometry, read_cache
from settings import HERE, NEW, configured, load, name


def routes(best, plan_data, paid):
    from plan import continuations
    from audit_paths import step
    from ccore_femm import mask_from_key, mask_key

    # A positive witness must occur BEFORE an actual retained candidate in
    # that parent's enumeration. Do not count expansions beyond this search.
    candidates = plan_data['candidates']
    lengths = []
    for anchor in plan_data['parents']:
        if int(anchor, 16) & ~int(best, 16):
            continue
        final = next((k for k in reversed(candidates) if candidates[k]['parent'] == anchor), None)
        if final is None:
            continue
        start = paid[anchor]
        witness = None
        for k, suffix in continuations(anchor, start):
            if k == best:
                witness = suffix
            if k == final:
                if witness:
                    state = mask_from_key(anchor), tuple(start['pos']), start['prev']
                    for action in witness:
                        state = step(state, action)
                    require(mask_key(state[0]) == best, 'Invalid path to earlier winner')
                    lengths.append(len(witness))
                break
    return lengths


def main():
    args = configured()
    w = args.work
    audit(w)
    require(signatures(w) == load(HERE / 'reference.json'), 'Changed plans')
    measured = {geometry(r): r['force_N'] for r in read_cache(w / 'ledger.jsonl')}
    old = {geometry(r): r['force_N'] for r in read_cache(w / 'initial.jsonl')}
    historic = set((args.src / 'historic.txt').read_text().splitlines())
    best = max(old, key=old.get)
    require(old[best] == RECORD and best in historic, 'Prior record mismatch')
    rows, proposals, shared, extras = [], set(), set(), []
    for s in NEW:
        paid = load(w / 'first' / name(s))['paid']
        incumbent = max(paid, key=lambda k: measured[k])
        p = load(w / 'plans' / name(s))
        pool = p['candidates']
        direct, spread = p['picks']['direct'], p['picks']['diverse']
        require(direct[0] == spread[0] and len(set(direct) & set(spread)) == 1,
                'Unexpected overlap')
        path_lengths = routes(best, p, paid) if best not in paid else []
        shared.add(direct[0])
        proposals.update(pool)
        extras += spread[1:]
        positions = sorted(pool, key=lambda k: (-pool[k]['score'], k))
        ranks = [positions.index(k)+1 for k in spread[1:]]
        rows.append(dict(stream=s, best_call=list(paid).index(incumbent)+1,
                         best_prefix_N=measured[incumbent], common_first_N=measured[direct[0]],
                         best_other_direct_N=max(measured[k] for k in direct[1:]),
                         best_other_diverse_N=max(measured[k] for k in spread[1:]),
                         diverse_slot2_rank=ranks[0], diverse_slot3_rank=ranks[1],
                         diverse_slot4_rank=ranks[2], diverse_slot5_rank=ranks[3],
                         record_in_prefix=int(best in paid), record_in_pool=int(best in pool),
                         record_routes=len(path_lengths) if best not in paid else '',
                         shortest_witness=min(path_lengths, default='')))
    seen = proposals & measured.keys()
    out = w / 'results'
    out.mkdir(exist_ok=True)
    (out / 'diagnostics.csv').write_text(render(rows))
    print('Distinct first choices, other diverse layouts, unique pool, measured overlap:',
          len(shared), len(set(extras)), len(proposals), len(seen))
    print('Mean best of the four replacement slots, direct and diverse:',
          fmean(r['best_other_direct_N'] for r in rows), fmean(r['best_other_diverse_N'] for r in rows))
    print('First choice beats both alternative sets:',
          sum(r['common_first_N'] > max(r['best_other_direct_N'], r['best_other_diverse_N']) + TOL
              for r in rows))


if __name__ == '__main__':
    main()
