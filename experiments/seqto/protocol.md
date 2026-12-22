# SeqTO transition pilot

This protocol was written after inspecting archived data coverage and force ranges, before fitting transition models. It is an exploratory internal comparison, with no public preregistration.

* Use the three real-FEMM control runs, arm O. Join the control's new solves to the decision records by excitation and unique force rounded to ten decimals. Check monotone iron, cell count and 3 by 3 footprint. Deduplicate parent-child transitions. Do not infer unseen alternatives.
* Rotate the test designer and purge both parent and successor masks from training across all excitations. Use three fixed seeds, identical initialization, minibatches, and training duration. Compare force alone, prediction of the field change, joint embedding prediction with a stop-gradient moving average teacher, and a control with a shuffled target within excitation. Each design gets a single real parent state with field and force. Candidates specify known added cells. No successor physics is available to the prediction model at inference.
* Primary endpoint is the mean relative loss in immediate force compared with the strongest iron-adding alternative across recorded shortlists. Include complete sets of at least two distinct iron additions when the strongest and weakest differ by over 1% of the best. Deduplicate identical parent and candidate sets. Average over seeds then equally over designers. Secondary measures include exact top choice, agreement with the prior surrogate, latent prediction versus copying the parent embedding, and force error. A positive performance claim requires reduced primary loss on all three designers, plus a comparison with shuffled targets. This is a one-step dynamics test. Final design utility is a separate experiment.

## Exploratory follow-ups

The first EMA model predicted absolute successor embeddings less accurately than copying the parent. Added a residual variant after seeing that result. Keep the same architecture, splits and seeds, and regress the change of normalized target embeddings, added back to the parent embedding at evaluation. A scale of 4 gives changes near unit magnitude when the observed copy MSE is about 0.06. This is a follow-up on the same validation data. Also add a shuffled sorted-field negative control after seeing promising sorted-field results, using the same within-excitation permutation as the shuffled spatial arm.

## Reporting note

The saved tables compare each model and the prior surrogate against the same FEMM outcomes. They do not report pairwise agreement with the surrogate. For each encoder the copy comparison uses the corresponding moving-average teacher. See [the results](results/transition/summary.csv).
