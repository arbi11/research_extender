"""Use the unchanged two-wave model search. Add exactly one diversity treatment."""
import copy
from hashlib import sha256
import multiprocessing as mp
import shutil

from settings import AT, CASES, DESIGNER, K, NEW, OLD, configured, load, name, save


def diverse(candidates):
    ordered = sorted(candidates, key=lambda k: (-candidates[k]['score'], k))
    if len(ordered) < K:
        raise ValueError('Insufficient candidates')
    bits = {k: int(k, 16) for k in ordered}
    if any(v & 3 or v.bit_count() != 180 or len(k) != 158 for k, v in bits.items()):
        raise ValueError('Unexpected geometry encoding')
    selected, levels = [ordered[0]], []
    for _ in range(K - 1):
        for threshold in range(12, 0, -2):
            best = next((k for k in ordered if all(
                (bits[k] ^ bits[j]).bit_count() >= threshold for j in selected)), None)
            if best is not None:
                selected.append(best)
                levels.append(threshold)
                break
        else:
            raise ValueError('No valid unselected candidate')
    return selected, levels


def main():
    args = configured()
    import plan
    from audit_paths import audit_plan, audit_prefix
    from generate import check_file
    from trial import OLD as source_dir
    for path, digest in load(source_dir / 'secondary_checksums.json').items():
        if path.startswith('rebuilt/'):
            check_file(args.assets / path, digest)
    check_file(args.assets / 'exp2_what_if.py',
               load(source_dir / 'checksums.json')['assets']['exp2_what_if.py'])
    plan.banned = set((args.src / 'historic.txt').read_text().splitlines())
    if len(plan.banned) != 241835:
        raise ValueError('Historical exclusion set mismatch')
    # Model workers receive a separate directory with just prefixes and empty output.
    isolated = args.work / 'search'
    (isolated / 'plans').mkdir(parents=True)
    (isolated / 'first').mkdir()
    for seed in NEW:
        shutil.copyfile(args.work / 'first' / name(seed), isolated / 'first' / name(seed))
    plan.settings = copy.copy(args)
    plan.settings.work = isolated
    with mp.get_context('fork').Pool(args.workers) as pool:
        pool.map(plan.plan_one, [(DESIGNER, AT, s) for s in NEW])
    locks, total = {}, 0
    previous = load(args.old / 'locks.json')
    for seed in CASES:
        filename = name(seed)
        if seed in OLD:
            shutil.copyfile(args.old / 'first' / filename, args.work / 'first' / filename)
            path = args.old / 'plans' / filename
            if sha256(path.read_bytes()).hexdigest() != previous[path.stem]:
                raise ValueError('Prior plan changed')
            history = args.old / ('fresh' if seed == OLD[-1] else 'trial') / filename
        else:
            path = isolated / 'plans' / filename
            history = args.work / 'rollouts' / str(seed) / filename
        raw = load(path)
        paid = load(args.work / 'first' / filename)['paid']
        states = audit_prefix(load(history), paid)
        total += audit_plan((DESIGNER, AT, seed), paid, states, raw, plan.banned)
        raw['picks']['diverse'], raw['thresholds'] = diverse(raw['candidates'])
        final = args.work / 'plans' / filename
        save(final, raw)
        locks[final.stem] = sha256(final.read_bytes()).hexdigest()
        save(args.work / 'histories' / filename, load(history))
    save(args.work / 'locks.json', locks)
    print(f'Locked {len(locks)} plans after checking {total} legal paths.')


if __name__ == '__main__':
    main()
