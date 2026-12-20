"""Recreate the first 200 ordinary requests in all 27 prior streams using cached fields."""
import copy
import shutil

from trial import ATS, K, PAID, arguments, cases, load, tag


def main():
    args = arguments()
    import generate
    from ccore_femm import FemmEvaluator

    def missing(*_):
        raise ValueError('Unseen layout during replay of a recorded PPO history')

    FemmEvaluator._run = missing  # No native solver fallback in this separate process.
    generate.K = generate.BUDGET
    cfg = copy.copy(args)
    cfg.work = args.work / 'replayed'
    cfg.work.mkdir()
    for i in range(3):
        for at in ATS:
            filename = f's{i}_{at}.jsonl'
            shutil.copyfile(args.trial / filename, cfg.work / filename)
    for case in cases('previous'):
        name = tag(*case) + '.json'
        generate.generate((cfg, *case))
        observed = load(cfg.work / name)
        original = load(args.trial / name)
        if (observed['native'] or len(observed['events']) != PAID + K
                or observed['events'] != original['events'][:PAID + K]):
            raise ValueError(f'PPO replay mismatch for {name}')
    print('Replayed 27 policies/streams, 5,400 requests. No new solver calls.')


if __name__ == '__main__':
    main()
