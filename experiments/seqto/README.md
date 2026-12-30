# SeqTO experiments on C-core actuator design

**[Experiment 14 · Does field direction help choose repairs?](exp14/README.md)** · Direction beat the matched scalar model by 1.0073 N per start. It won seven of eight disagreements on 28 designs. A simpler field ranking did better in a post hoc comparison. The best fresh design reached 73.35566 N, below the confirmed 73.79337 N record.

**[Experiment 13 · Prospective uncertainty test](exp13/README.md)** · On 80 new starts, the stability check avoided 17 losses but missed six improvements. Mean gain increased by only 0.0142 N per decision. The best of 196 new designs reached 73.56970 N at 625 AT. The record stays at 73.79337 N.

**[Experiment 12 · Searching from the 625 AT record](exp12/README.md)** · The best of 196 new layouts reached 73.52736 N. Four confirmation runs preserved the 73.79337 N record and verified the top three challengers. All 23 selected single moves with positive model scores lost force. A retrospective sensitivity check identified predictions that depended heavily on individual training layouts.

**[Experiment 11 · Learning the value of an edit](exp11/README.md)** · Across five held-out families, the field-plus-force distance gained 0.775 N compared with 0.770 N for the linear baseline. An exploratory signed model using local iron and the starting field gained 1.050 N. Archived transfer checks covered 625, 500 and 375 AT. Zero new FEMM solves.

**[Geometry and JEPA navigation](geometry/README.md)** · In an offline replay across 90 starts, transported JEPA directions gained 0.664 N per decision. A linear model of the two changed cells gained 0.840 N. The comparison used the same 200 measurements as Experiment 10.

**[Experiment 10 at 625 AT](exp10/README.md)** · The frozen 1 T cutoff gained 0.037 N over always relocating the cell on the enriched 100-pair sample. That advantage disappeared when family E was excluded. The 73.79337 N record stands.

**[Experiment 9 at 625 AT](exp9/README.md)** · The same iron relocation improved 91 of 100 new pairs, with a mean gain of 0.353 N. Nine designs lost force. The 200 FEMM calls used one matched mesh.

**[Experiment 8 at 625 AT](exp8/README.md)** · All five starting designs improved. Their mean pairwise separation fell from 11.6 to 6.5 relocations. The best new layout reached 73.38881 N in a 200-solve budget. The 73.79337 N record stands.

**[Experiment 7 at 625 AT](exp7/README.md)** · The 73.79337 N design stayed ahead on three meshes. None of 188 new one-cell swaps improved it. The field-assisted ranking placed the strongest tested design first in both groups.

**[625 AT local refinement](refine625/README.md)** · Moving one iron cell raised the measured record from 73.73560 to 73.79337 N (+0.07834%) at 200 charged layouts. Both empty-cache confirmations matched. This was one run from a known successful seed.

**[625 AT diversity test](diversity625/README.md)** · Eight fresh paired runs at 200 evaluations tried 21 distinct designs with geometric spacing versus six with ordinary ranking. Both kept the same first-ranked proposal and finished tied with PPO in every run. The best force remained 73.7356 N.

**[New C-core completions](completions/README.md)** · At 200 evaluations, using five calls for newly generated designs gained 0.321% over PPO on the held-out designer. Four wins and five ties fell one win short of the predeclared threshold. A fresh seed improved force by 1.369% at 500 AT and tied at the other two excitations. Keep PPO as the default.

**[Earlier FEMM 5 trial](prospective/README.md)** · Across 27 new paired runs at 200 evaluations, geometric correction beat the original surrogate 10 times with 17 ties. Against PPO it won 3, tied 16 and lost 8. Even perfect selection from the same candidates could have improved mean force by only 0.049%.

[Rerun the C-core experiment](completions/reproduction.md) · [Inspect the physics and model](completions/method.md) · [Apply the method elsewhere](completions/transfer/README.md)

## Original retrospective studies

**Keep PPO as the default designer.** Across 15 matched cases, always choosing the move with the greatest immediate FEMM force underperformed PPO in 14 greedy runs and 13 equal-budget comparisons. Better field representations helped some prediction tasks, but none established a better end-to-end policy.

This folder contains five retrospective studies dated 20 December 2026. They use three PPO designers, five excitation levels (125–625 ampere-turns) and archived FEMM 5 scores. The experiments trained 90 small neural networks on CPU and replayed saved decisions. They did not run new FEMM solves or train new PPO policies.

## Results

| Question | Finding | Evidence |
|---|---|---|
| Can a controller switch beat PPO? | Choosing from three whole-run strategies using two designers and evaluating on the third lost 0.34% on average at 450 solves. | [Controller selection](results/sensitivity/controller_summary.csv) |
| Does looking ahead help? | With two sampled endings per action, selecting by actual final force gained 0.18% of reference force. Using the surrogate's predicted final force lost 0.05%. Only 40 states in 13 cases qualified. | [Matched replay](results/branch/replay_summary.csv) |
| Can joint embedding predictive architectures (JEPA) help choose a move? | Predicting the embedding change beat copying the current embedding in 9 of 9 comparisons. On the 236 harder decisions, residual JEPA chose the strongest iron addition 84.05% of the time versus 84.79% for force alone. Mean force shortfall was 1.005% versus 0.983%. | [Transition models](results/transition/summary.csv) |
| Can the old surrogate be recalibrated? | Median force error on high-performing layouts fell from 11.74% to 2.63%. The mean shortfall of its single top pick increased from 1.69% to 2.10%. | [Calibration](results/calibration/summary.csv) |
| Does the field distribution help? | Predicting 42 averages of sorted field magnitudes reduced typical force error from 5.56% to 4.18% and improved equal-iron ordering from 72.89% to 78.39%. Results were mixed on the strongest layouts. | [Field summaries](results/field_probe/macro_means.csv) |

The 90 fits comprise two studies with five objectives, three held-out designers and three initializations per objective. The existing ensemble is a reference with a larger training history. The designs, near-identical pairs and resampled endings are correlated. Nominal sample counts overstate independent evidence.

### Why measure the final design?

At 500 AT, one recorded decision after 12 identical moves illustrates the problem. Adding nine cells increased immediate force from 21.98 N to 29.35 N. Under stochastic PPO continuation, the higher immediate force led to a lower mean final force.

| Choice | Immediate force | Recorded endings | Mean final force |
|---|---:|---:|---:|
| PPO choice | 21.98 N | 75 | 52.43 N |
| Highest immediate force | 29.35 N | 47 | 45.68 N |
| Third option | 21.98 N | 51 | 52.90 N |

These are averages over existing trajectories. The replay estimates the effect of a single choice on states the policy explored. It cannot establish the benefit of repeated interventions throughout a new episode.

## Run checks from this directory

With Python 3.12, the public check uses only the standard library. It regenerates five controller tables in a temporary directory, recomputes model aggregates from the seed rows and checks the shortlist and replay counts.

```bash
python verify.py
```

### Reproduce the five retrospective studies with the private archive

Extract the private replication package outside the checkout. Use its `inputs` folder, which contains the three designers' PPO trajectories, charged layouts, control decisions and cached field solves. No credentials or remote jobs are needed during the run. The package versions below match the original CPU experiments.

```bash
python -m pip install -r requirements.txt
python run_all.py --data-root /path/to/SeqTO_Replication/inputs
python verify.py --compare runs
```

The runner writes to the ignored `runs/` directory. Keep it private. The public snapshot under `results/` includes 19 CSV tables and two data checks. Three per-state tables, saved actions, input layouts, model weights and field maps are excluded. The full check compares the 19 tables and the two JSON checks, allowing for small numeric differences across machines.

## Methods and follow-up

- [Whole-run controller selection](group_sensitivity.py) uses 15 rounded case scores from the original runs. The greedy endpoint uses the first play. The budget endpoint uses the best force within 450 charged solver calls.
- [Action replay](results/branch/README.md) matches exact action histories before sampling separate decision and evaluation continuations.
- [JEPA protocol](protocol.md) and [transition details](results/transition/README.md) distinguish the initial comparison from follow-up analyses. These models require a measured current field and focus on iron additions.
- [Calibration](results/calibration/README.md) tests cross-designer corrections and candidate verification.
- [Field supervision](results/field_probe/README.md) compares spatial targets, sorted targets and shuffled controls.

**Follow-up completed.** The [new trial](prospective/README.md) compares PPO, the original surrogate and the geometry-corrected shortlist at equal total FEMM cost, including candidate generation. On the existing high-excitation pools, the geometry-aware top five included a design within 1% of the best in 8 of 9 cases, versus 4 of 9 for the original predictor. This was exploratory. A separate CNN test should compare the sorted-field loss with direct field prediction on the same fresh split.
