"""Synthetic scheduling smoke test. No external files, training or simulator."""
from itertools import product

from paired import best_value, evaluate, extend, freeze


JOBS = (20, 19, 7, 6, 5, 4, 3, 2, 1)


def schedules(prefix=''):
    yield prefix
    if len(prefix) < len(JOBS):
        for machine in 'AB':
            yield from schedules(prefix + machine)


def propose(prefix):
    # First valid path wins when several paid states lead to the same schedule.
    for parent, _ in sorted(prefix, key=lambda record: -len(record[0])):
        if 0 < len(parent) < len(JOBS):
            for actions in product('AB', repeat=len(JOBS) - len(parent)):
                yield parent, actions


def replay(parent, actions):
    key = parent + ''.join(actions)
    if len(key) != len(JOBS) or set(key) - set('AB'):
        raise ValueError('Expected one machine assignment per job')
    return key


def score(key, setup):
    loads = {'A': 0, 'B': 0}
    for i, machine in enumerate(key):
        loads[machine] += JOBS[i] + setup[machine]
    return 1 + 3 * sum(JOBS[:len(key)]) - max(loads.values())


def run():
    order = tuple(schedules())

    def next_new(history):
        return order[len(history)]

    def solve(key):
        return score(key, {'A': 1, 'B': 2})

    def predict(key):
        return score(key, {'A': 0, 'B': 0})

    prefix = extend((), 195, next_new, solve)
    plan = freeze(prefix, generate=propose, replay=replay, predict=predict,
                  excluded={'ABABABABA'}, seed=51)
    locked = plan.digest()  # In a study, archive plan.snapshot() and this hash first.
    return evaluate(plan, locked, next_new=next_new, solve=solve)


if __name__ == '__main__':
    for name, history in run().items():
        print(f'{name:8s}  paid={len(history)}  best={best_value(history):.0f}')
