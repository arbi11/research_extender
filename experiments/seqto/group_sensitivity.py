#!/usr/bin/env python3
"""Offline analysis of 15 matched SeqTO cases. Python 3.9+, standard library only.

Run python group_sensitivity.py to regenerate the CSVs in the current directory under
sensitivity/. The input is the recorded table values rounded to 0.001 N.
No new FEMM solves, model fitting, credentials, or network access are needed.

A is the PPO designer, B overrides PPO's top three using the learned surrogate,
and O overrides them using immediate FEMM force. The greedy endpoint is final
force for play 0. The budget endpoint is the best force within 450 charged
solves. The greedy endpoint does not hold compute fixed. The budget endpoint
does not hold play count fixed.

The selector chooses one existing controller for the WHOLE run, without
combining trajectories. It estimates transfer to another saved designer at the
same excitation. Its oracle rows use outcomes and are ceilings on this limited
selection problem only. They do not constrain the value of branch rollouts,
ensembles, extra runs or a new policy. All analyses are exploratory. Cases
share designers and excitations, so omissions are sensitivity checks and no
independent-trial inference is assumed.
"""

import csv
import statistics as st
from pathlib import Path

# README_exp2c.md, table 'Forces (N)' for greedy columns, O plays, A450, O450.
# README_exp2.md, table 'Best FEMM force found (N)' for B450. A450 matched
# between both tables. Columns below are rearranged into A, B, O order.
DATA = """designer AT A_greedy B_greedy O_greedy A_450 B_450 O_450 O_plays
s0 125 4.672 4.156 4.350 4.688 4.767 4.896 26
s0 250 18.922 13.802 17.817 18.952 17.899 17.860 62
s0 375 38.515 20.272 33.405 38.839 34.329 34.408 64
s0 500 52.238 48.470 48.470 56.758 54.021 53.953 61
s0 625 71.808 58.442 29.453 72.242 72.246 72.510 28
s1 125 4.777 4.201 4.289 4.898 4.737 4.725 28
s1 250 19.433 13.984 15.005 19.491 17.916 17.937 18
s1 375 36.496 19.715 21.939 37.096 36.557 36.726 33
s1 500 56.677 27.424 25.118 57.297 53.279 50.212 39
s1 625 67.260 31.525 28.130 71.754 70.985 68.944 18
s2 125 4.450 4.467 4.503 4.879 4.845 4.802 22
s2 250 17.629 16.726 16.475 18.923 17.867 17.831 17
s2 375 34.800 19.347 25.000 37.720 33.070 34.795 20
s2 500 53.848 28.985 28.985 56.463 53.854 53.071 16
s2 625 71.274 51.891 51.891 73.736 68.610 61.062 15"""
AT = (125, 250, 375, 500, 625)
DESIGNERS = ("s0", "s1", "s2")
ARMS = ("A", "B", "O")  # deterministic tie order
ENDPOINTS = ("greedy", "450")
CONTRASTS = (("B", "A"), ("O", "A"), ("O", "B"))
OUT = Path("sensitivity")


def input_data():
    header, *rows = DATA.splitlines()
    records = []
    for line in rows:
        r = dict(zip(header.split(), line.split()))
        assert len(r) == len(header.split()) == len(line.split())
        for k, v in r.items():
            if k != "designer":
                r[k] = int(v) if k in ("AT", "O_plays") else float(v)
        assert all(0 < r[f"{m}_greedy"] <= r[f"{m}_450"] for m in ARMS)
        records.append(r)
    assert len(records) == 15
    assert {(r["designer"], r["AT"]) for r in records} == {
        (d, a) for d in DESIGNERS for a in AT}
    return records


def write_csv(name, rows):
    def fmt(x):
        return round(x, 7) if isinstance(x, float) else x
    with (OUT / name).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows({k: fmt(x) for k, x in row.items()} for row in rows)


def delta(r, endpoint, left, right="A"):
    """Use PPO in the denominator for EVERY comparison, even O minus B."""
    return 100 * (r[f"{left}_{endpoint}"] - r[f"{right}_{endpoint}"]) / r[f"A_{endpoint}"]


def effect(records, endpoint, left, right):
    diffs = [delta(r, endpoint, left, right) for r in records]
    # Conservative rounding envelope for the case-weighted mean.
    # Each displayed force can be off by 0.0005 N if rounded to nearest.
    def limits(r):
        x = r[f"{left}_{endpoint}"] - r[f"{right}_{endpoint}"]
        a = r[f"A_{endpoint}"]
        values = [100 * (x + dx) / (a + da)
                  for dx in (-0.001, 0.001) for da in (-0.0005, 0.0005)]
        return min(values), max(values)
    bounds = [limits(r) for r in records]
    return dict(endpoint=endpoint, contrast=f"{left}-{right}", cases=len(records),
                wins=sum(x > 0 for x in diffs), losses=sum(x < 0 for x in diffs),
                ties=sum(x == 0 for x in diffs), mean_pct_of_PPO=st.mean(diffs),
                median_pct_of_PPO=st.median(diffs),
                lower_rounding_bound_pct=st.mean(x[0] for x in bounds),
                upper_rounding_bound_pct=st.mean(x[1] for x in bounds))


def omit(records):
    yield "none", "none", records
    for k, levels in (("designer", DESIGNERS), ("AT", AT)):
        for v in levels:
            yield k, v, [r for r in records if r[k] != v]


def select(records, endpoint):
    """Same-AT policy choice trained on two other designers for each fold."""
    rows = []
    for test in records:
        same = [r for r in records if r["AT"] == test["AT"]]
        train = [r for r in same if r["designer"] != test["designer"]]
        assert len(train) == 2
        scores = {a: st.mean(delta(r, endpoint, a) for r in train) for a in ARMS}
        chosen = max(ARMS, key=scores.get)
        by_at = max(ARMS, key=lambda a: st.mean(delta(r, endpoint, a) for r in same))
        oracle = max(ARMS, key=lambda a: delta(test, endpoint, a))
        rows.append(dict(endpoint=endpoint, held_out=test["designer"], AT=test["AT"],
                         train_B_gain_pct=scores["B"], train_O_gain_pct=scores["O"],
                         heldout_choice=chosen, heldout_gain_pct=delta(test, endpoint, chosen),
                         excitation_oracle=by_at, excitation_oracle_gain_pct=delta(test, endpoint, by_at),
                         case_oracle=oracle, case_oracle_gain_pct=delta(test, endpoint, oracle)))
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    records = input_data()
    write_csv("paired_cases.csv", records)
    effects, regions, selectors, summaries = [], [], [], []
    for endpoint in ENDPOINTS:
        for key, value, keep in omit(records):
            for left, right in CONTRASTS:
                effects.append(dict(omitted_factor=key, omitted_value=value,
                                    **effect(keep, endpoint, left, right)))
            # Descriptive, outcome-informed split. Do not promote to a rule.
            for label, available in [("125-375", [r for r in keep if r["AT"] <= 375]),
                                     ("500-625", [r for r in keep if r["AT"] >= 500])]:
                if key == "AT" and not (int(label.split("-")[0]) <= value <= int(label.split("-")[1])):
                    continue  # this excitation was outside the region to begin with
                regions.append(dict(AT_range=label, omitted_factor=key, omitted_value=value,
                                    **effect(available, endpoint, "O", "B")))
        for a in AT:
            subset = [r for r in records if r["AT"] == a]
            for left, right in CONTRASTS:
                regions.append(dict(AT_range=str(a), omitted_factor="none", omitted_value="none",
                                    **effect(subset, endpoint, left, right)))
        decisions = select(records, endpoint)
        selectors.extend(decisions)
        for label in ("heldout", "excitation_oracle", "case_oracle"):
            key = "heldout_choice" if label == "heldout" else label
            choices = [x[key] for x in decisions]
            gains = [x[label + "_gain_pct"] for x in decisions]
            summaries.append(dict(endpoint=endpoint, selection=label,
                                  chose_A=choices.count("A"), chose_B=choices.count("B"),
                                  chose_O=choices.count("O"), wins=sum(g > 0 for g in gains),
                                  losses=sum(g < 0 for g in gains), ties=sum(g == 0 for g in gains),
                                  mean_gain_pct=st.mean(gains), median_gain_pct=st.median(gains)))
    # Regression checks on the rounded tables. These six contrasts share cases.
    full = [x for x in effects if x["omitted_factor"] == "none"]
    assert [(x["wins"], x["losses"]) for x in full] == [
        (1, 14), (1, 14), (8, 4), (2, 13), (2, 13), (6, 9)]
    for idx, target in ((0, -28.30912), (1, -25.72092), (4, -5.62396)):
        assert full[idx]["lower_rounding_bound_pct"] <= target <= full[idx]["upper_rounding_bound_pct"]
    for row in summaries:
        assert row["chose_A"] + row["chose_B"] + row["chose_O"] == len(records)
        assert row["wins"] + row["losses"] + row["ties"] == len(records)
    write_csv("group_omissions.csv", effects)
    write_csv("excitation_sensitivity.csv", regions)
    write_csv("controller_choice.csv", selectors)
    write_csv("controller_summary.csv", summaries)
    for x in full:
        print(x["endpoint"], x["contrast"], round(x["mean_pct_of_PPO"], 3),
              "percentage points of PPO")
    for x in summaries:
        print(x["endpoint"], x["selection"], round(x["mean_gain_pct"], 3),
              "percentage points of PPO")
    print("Source tables: Experiments 2 and 2C (rounded to 0.001 N)")


if __name__ == "__main__":
    main()
