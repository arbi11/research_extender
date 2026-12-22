"""Re-solve the nine greedy endpoints in empty caches as independent controls."""
import json
import tempfile
from pathlib import Path
from generate import evaluator, parser, setup, LEVELS, save


def main():
    args = parser().parse_args()
    setup(args)
    from ccore_femm import mask_from_key
    dest = args.work / 'validation.json'
    rows = []
    args.port += 30
    with tempfile.TemporaryDirectory(dir=args.work) as tmp:
        args.work = Path(tmp)
        for i in range(3):
            with (args.archive / f's{i}/plays.jsonl').open() as file:
                greedy = {int(r['at']): r for r in map(json.loads, file)
                          if r['play'] == 0 and r['contestant'] == 'A'}
            for at in LEVELS:
                solver = evaluator(args, i, at)
                ref = greedy[at]
                try:
                    force = solver(mask_from_key(ref['final_key']), at)[1]
                    if solver.n_solved != 1 or not abs(force - ref['final_force_N']) <= 0.001:
                        raise ValueError(f'Fresh greedy check failed for s{i} at {at}: {force}')
                finally:
                    solver.close()
                rows.append(dict(designer=f's{i}', at=at, archived_N=ref['final_force_N'],
                                 native_N=force, difference_N=force - ref['final_force_N']))
                print(rows[-1], flush=True)
    save(dest, rows)


if __name__ == '__main__':
    main()
