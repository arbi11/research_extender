"""Equal-budget completion experiment for deterministic scalar objectives (maximize)."""
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import isfinite
from random import Random


def checked_key(key):
    if not isinstance(key, str):
        raise ValueError('Expected a canonical string key')
    return key


def finite(x):
    x = float(x)
    if not isfinite(x):
        raise ValueError('Nonfinite objective or estimate')
    return x


def extend(history, count, next_new, solve):
    """Ask an adaptive baseline for the next count distinct requests."""
    if count < 0:
        raise ValueError('Negative request count')
    seen = {key for key, _ in history}
    for _ in range(count):
        key = checked_key(next_new(history))
        if key in seen:
            raise ValueError('Baseline repeated a charged request')
        seen.add(key)
        history += ((key, finite(solve(key))),)
    return history


@dataclass(frozen=True)
class Candidate:
    key: str
    parent: str
    actions: tuple[str, ...]
    direct: float
    local: float


@dataclass(frozen=True)
class Plan:
    prefix: tuple[tuple[str, float], ...]
    budget: int
    k: int
    seed: int
    pool: tuple[Candidate, ...]
    choices: tuple[tuple[str, tuple[str, ...]], ...]

    def snapshot(self):
        return json.dumps(asdict(self), sort_keys=True, allow_nan=False, separators=(',', ':'))

    def digest(self):
        return sha256(self.snapshot().encode()).hexdigest()


def freeze(prefix, *, generate, replay, predict, excluded, seed, budget=200, k=5):
    """Build all shortlists from paid observations and pre-existing inputs only."""
    prefix = tuple((checked_key(key), finite(x)) for key, x in prefix)
    if not isinstance(seed, int):
        raise ValueError('Provide a fixed integer seed')
    paid = dict(prefix)
    if not 0 < k < budget or len(prefix) != budget - k or len(paid) != len(prefix):
        raise ValueError('Expected budget minus k distinct paid requests')
    blocked = set(excluded).union(paid)
    pool = {}
    for parent, suffix in generate(prefix):
        actions = tuple(suffix)
        if parent not in paid or not actions or not all(isinstance(a, str) for a in actions):
            raise ValueError('Invalid parent or continuation')
        key = checked_key(replay(parent, actions))
        if key in blocked or key in pool:
            continue
        score = finite(predict(key))
        local = finite(paid[parent] + score - finite(predict(parent)))
        pool[key] = Candidate(key, parent, actions, score, local)
    if len(pool) < k:
        raise ValueError('Too few legal, unexposed completions')

    def best(field):
        return tuple(sorted(pool, key=lambda key: (-getattr(pool[key], field), key))[:k])

    choices = (('direct', best('direct')), ('local', best('local')),
               ('random', tuple(Random(seed).sample(sorted(pool), k))))
    return Plan(prefix, budget, k, seed, tuple(pool.values()), choices)


def evaluate(plan, expected_digest, *, next_new, solve):
    """Return each charged history. The baseline sees only its own history."""
    if plan.digest() != expected_digest:
        raise ValueError('Changed plan')
    paid = dict(plan.prefix)
    pool = {c.key for c in plan.pool}
    if len(paid) != len(plan.prefix) or len(paid) + plan.k != plan.budget:
        raise ValueError('Invalid prefix')
    if tuple(name for name, _ in plan.choices) != ('direct', 'local', 'random'):
        raise ValueError('Missing or duplicated arm')
    for _, keys in plan.choices:
        if (len(keys) != plan.k or len(set(keys)) != plan.k
                or not set(keys) <= pool or set(keys).intersection(paid)):
            raise ValueError('Invalid shortlist')
    baseline = extend(plan.prefix, plan.k, next_new, solve)
    measured = dict(baseline)
    arms = {'baseline': baseline}
    for arm, keys in plan.choices:
        for key in keys:
            if key not in measured:
                measured[key] = finite(solve(key))
        arms[arm] = plan.prefix + tuple((key, measured[key]) for key in keys)
    return arms


def best_value(history):
    return max(value for _, value in history)
