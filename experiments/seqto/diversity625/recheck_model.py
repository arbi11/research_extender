"""Numerical portability check. Re-score the archived 625 AT cases without new solves."""
import copy
import multiprocessing as mp
import shutil

from choose import diverse
from settings import AT, DESIGNER, OLD, configured, load, name


if __name__ == '__main__':
    args = configured()
    import plan
    cfg = copy.copy(args)
    cfg.work = args.run / 'diagnostic'
    (cfg.work / 'plans').mkdir(parents=True)
    (cfg.work / 'first').mkdir()
    for s in OLD:
        shutil.copyfile(args.old / 'first' / name(s), cfg.work / 'first' / name(s))
    plan.settings = cfg
    plan.banned = set((cfg.src / 'historic.txt').read_text().splitlines())
    with mp.get_context('fork').Pool(min(len(OLD), args.workers)) as pool:
        pool.map(plan.plan_one, [(DESIGNER, AT, s) for s in OLD])
    for s in OLD:
        x, y = [load(root / 'plans' / name(s)) for root in (args.old, cfg.work)]
        a, b = x['candidates'], y['candidates']
        error = max(abs(a[k]['score'] - b[k]['score']) for k in a.keys() & b.keys())
        paths = (len(a) == len(b) and a.keys() == b.keys() and
                 all(a[k][f] == b[k][f] for k in a for f in ('parent', 'suffix', 'wave')))
        print(s, len(a), error, paths, x['picks'] == y['picks'], diverse(a) == diverse(b))
