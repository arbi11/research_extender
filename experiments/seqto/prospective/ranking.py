"""Cross-designer correction and equal-cost prefixes for the full-layout trial."""
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

# Also support running a driver in this directory as a standalone script.
if __package__ and "." in __package__:
    from .. import calibration
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import calibration


K = 5
IRON_CAP = 180


@dataclass
class Bundle:
    residual: ExtraTreesRegressor
    spatial: ExtraTreesRegressor
    train_masks: set[str]
    old_by_at: dict[int, set[str]]


def _features(keys, at, frozen):
    """Reproduce the feature order and 3-by-5 tiles in calibration.predict."""
    bits = np.stack([np.unpackbits(np.frombuffer(bytes.fromhex(k), dtype=np.uint8))
                     for k in keys])
    if bits.shape[1] != 632 or bits[:, 630:].any():
        raise ValueError("Expected canonical packed 18-by-35 iron masks")
    masks = bits[:, :630]
    blocks = masks.reshape(len(keys), 6, 3, 7, 5).mean((2, 4)).reshape(len(keys), 42)
    levels = np.broadcast_to(at, (len(keys),))
    basic = np.column_stack((levels, frozen, masks.sum(1), frozen / (levels / 1000.)**2))
    return basic, np.column_stack((basic, blocks))


def fit(train_root, designer):
    """Fit on the two other archived designers after the original mask purge."""
    if designer not in calibration.DESIGNERS:
        raise ValueError(f"Unknown designer {designer}")
    root = Path(train_root)
    archive, _ = calibration.load(root)
    train = archive.loc[archive.designer != designer]
    basic, spatial = _features(train["mask"], train["at"].to_numpy(), train.frozen.to_numpy())
    if not np.array_equal(basic[:, 2], train.iron.to_numpy()):
        raise ValueError("Archived iron counts disagree with the mask geometry")
    target = np.log(train.force / train.frozen).to_numpy()

    def forest(x):
        return ExtraTreesRegressor(
            n_estimators=128, min_samples_leaf=8, max_features=1.0,
            random_state=20261220, n_jobs=1,
        ).fit(x, target)

    # Overlap with the old case is measured before purging, at the same AT.
    record = json.loads((root / designer / f"results_exp2_{designer}.json").read_text())
    old_by_at = {
        int(float(at)): {row["key"] for row in case["charged_layouts"]}
        for at, case in record["contestants"]["A"].items()
    }
    train_masks = set(train["mask"])
    if any(train_masks.intersection(old) for old in old_by_at.values()):
        raise ValueError("Calibration training set includes held-out archive masks")
    return Bundle(forest(basic), forest(spatial), train_masks, old_by_at)


def rank(bundle, at, keys, frozen):
    """Choose up to five full layouts per arm without receiving new FEMM answers."""
    keys = list(keys)
    frozen = np.asarray(frozen, dtype=float)
    if len(set(keys)) != len(keys):
        raise ValueError("Expected distinct full layouts")
    if frozen.shape != (len(keys),) or not np.isfinite(frozen).all() or (frozen < 0).any():
        raise ValueError("Need one finite, nonnegative frozen prediction per layout")
    if not keys:
        return {arm: [] for arm in ("arrival", "frozen", "residual", "spatial")}
    basic, spatial = _features(keys, at, frozen)
    if (basic[:, 2] != IRON_CAP).any():
        raise ValueError("Only full layouts may be deferred")

    def top(scores):
        order = sorted(range(len(keys)), key=lambda i: (-scores[i], keys[i]))
        return [keys[i] for i in order[:K]]

    return {
        "arrival": keys[:K],
        "frozen": top(frozen),
        "residual": top(frozen * np.exp(bundle.residual.predict(basic))),
        "spatial": top(frozen * np.exp(bundle.spatial.predict(spatial))),
    }


def prefix(events, budget):
    """Return ordinary paid keys, deferred paid intermediates and full candidates.

    Events are distinct (mask key, iron count) pairs in first-request order.
    The deferred cost increases by zero or one per event. At exhaustion its
    actual cost is the largest budget both policies can spend on this stream.
    """
    if not isinstance(budget, (int, np.integer)) or budget < 0:
        raise ValueError("Budget must be a nonnegative integer")
    seen = set()
    ordered, sub, full = [], [], []
    spend = 0
    for key, iron in events:
        if spend == budget:
            break
        if key in seen or not 0 <= iron <= IRON_CAP:
            raise ValueError("Expected distinct requests with valid iron counts")
        seen.add(key)
        ordered.append(key)
        (full if iron == IRON_CAP else sub).append(key)
        spend = len(sub) + min(K, len(full))
    return ordered[:spend], sub, full
