"""Secondary comparison on s2. Never calls FEMM or alters the main trial."""
import argparse
import json
import sys
import threading
from pathlib import Path
from statistics import median

import torch

from generate import check_file, LEVELS, STREAMS
from judge import RUNNER_SHA
from ranking import prefix
from report import render, require, compare


def main(args):
    sys.path[:0] = [str(args.book / 'C5/thesis_redo'), str(args.assets)]
    from ccore_femm import mask_key, mask_from_key
    check_file(args.assets / 'exp2_what_if.py', RUNNER_SHA)
    hashes = json.loads(Path(__file__).with_name('secondary_checksums.json').read_text())
    for name, digest in hashes.items():
        check_file(args.assets / name, digest)
    from exp2_what_if import Guesser
    torch.set_num_threads(1)
    names = ('frozen', 'rebuilt')
    models = {arm: Guesser(str(args.assets / path), torch, threading.Lock(), 18, 35,
                            mask_key, n_members=n)
              for arm, path, n in [('frozen', 'guesser', 5), ('rebuilt', 'rebuilt', 3)]}
    exposure = set((args.work / 'exposure.txt').read_text().splitlines())
    plans, predictions = {}, {}
    # Select on masks and excitation before loading force tables.
    for at in LEVELS:
        for stream in STREAMS:
            tag = f's2_{at}_{stream}'
            events = json.loads((args.work / (tag + '.json')).read_text())['events']
            ppo, sub, full = prefix(events, 200)
            masks = [mask_from_key(k) for k in full]
            top = {}
            for arm, model in models.items():
                scores = model.predict(masks, at)
                top[arm] = [full[i] for i in sorted(range(len(full)),
                                                   key=lambda i: (-scores[i], full[i]))[:5]]
                for key, value in zip(full, scores, strict=True):
                    predictions.setdefault((at, key), {})[arm] = float(value)
                require(len(sub) + len(top[arm]) == len(ppo), 'Unbalanced arm')
            plans[tag] = (at, stream, ppo, sub, full, top)

    rows, errors = [], {}
    for tag, (at, stream, ppo, sub, full, top) in plans.items():
        forces = json.loads((args.work / (tag + '_forces.json')).read_text())['force']
        original = json.loads((args.work / (tag + '_choices.json')).read_text())[-1]
        require(top['frozen'] == original['choices']['frozen'], 'Original picks changed')
        for key in full:
            truth = forces[key]
            errors[at, key] = {arm: 100 * abs(predictions[at, key][arm] / truth - 1) for arm in names}

        def best(keys):
            return max(forces[k] for k in keys)

        rows.append(dict(at=at, stream=stream, paid=len(ppo), candidates=len(full),
                         possible_overlap=len(exposure.intersection(full)),
                         rebuilt_top5_possible_overlap=len(exposure.intersection(top['rebuilt'])),
                         ppo_N=best(ppo), frozen_N=best(sub + top['frozen']),
                         spatial_N=best(sub + original['choices']['spatial']),
                         rebuilt_N=best(sub + top['rebuilt']), ceiling_N=best(sub + full)))
    accuracy = []
    for cohort in ('all', 'no_source_match'):
        subset = [v for (_, key), v in errors.items() if cohort == 'all' or key not in exposure]
        accuracy.append(dict(cohort=cohort, distinct_mask_at=len(subset),
                             **{a + '_medape_pct': median(d[a] for d in subset) for a in names}))
    (args.out / 'rebuilt.csv').write_text(render(rows))
    (args.out / 'rebuilt_errors.csv').write_text(render(accuracy))
    print(accuracy)
    for arm in ('frozen', 'spatial', 'rebuilt'):
        print(compare(rows, arm, 'ppo'))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('book', 'assets', 'work', 'out'):
        p.add_argument('--' + name, type=Path, required=True)
    main(p.parse_args())
