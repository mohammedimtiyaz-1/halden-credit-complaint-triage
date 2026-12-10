# Halden Credit: Complaint Desk Triage

## Situation
Misrouted complaints delay customer responses and add work to Halden's re-route queue.
Eight desks are imbalanced: always choosing Credit reporting yields 60.43% sample accuracy.
On balanced eval-40, a constant desk scores only 12.5%; test composition matters.

## What I built
A narrative-only TF-IDF/logistic-regression router, a logged LLM routing workflow,
structured holding replies and an input-screen/output-allowlist security evaluation.

## Results
| Router (same personal eval-40) | Accuracy | Macro-F1 | Misroutes/1,000 |
|---|---:|---:|---:|
| Groq LLM | 72.5% | 0.753 | 275.0 |
| Classical baseline | 67.5% | 0.615 | 325.0 |
| Balanced classical | 72.5% | 0.706 | 275.0 |

Selected classical and LLM routers each imply 275 misroutes per 1,000 on this balanced
sample: no measured re-route-volume reduction from the LLM, with extra invalid-output handling.
The ordinary held-out classical baseline scores 86.35% accuracy/0.728 macro-F1;
its grouped-prefix counterpart scores 87.33%/0.712 on a changed test population.
Collection/reporting and card/account boundaries explain many errors; see the 15 reviewed cases.
On the later window, the selected model scores 84.05%/0.764 despite a changed desk mix
and longer narratives: no measured decline here. These are separate evaluations.
LLM invalid labels: 5. Holding replies valid: 39/40, including 5 disclosed classical fallbacks.

## What I would deploy
Recommend the balanced classical router for a human-supervised pilot. The decision rule favors the classical router unless the LLM improves macro-F1 by at least 0.05 without lower accuracy or invalid labels. That numerical change would reverse a classical recommendation; a loss of that advantage would reverse an LLM recommendation. Forty balanced cases are too few to approve production deployment without a larger representative evaluation.

## Risks
Six attacks succeeded 0/6 before and 0/6 after guardrails. Clean false blocks: 2/40, or 50 reviews per 1,000 on this small balanced sample; each false block adds manual triage and customer delay. Attack screens produced 5/6 invalid outputs and failed closed. This small test does not establish general robustness. No incremental security benefit was measured. The learner selected Moodle ID 4067 as the seed; programme confirmation is
still outstanding, so the personal-set identifier remains an explicit assumption.
Wrong routes hurt customers through delays and extra hand-offs. Masking,
overlapping products and opt-in selection limit generalisation; no fairness or
legal-outcome claim is supported. Model output never authorizes financial actions.

## What I would monitor
Weekly per-desk precision/recall, macro-F1 and accuracy with delayed labels, desk mix,
narrative lengths, re-route backlog, complaint age, invalid outputs, screen false blocks,
provider failures and call consumption. Investigate shifts before retraining; promote
only after locked evaluation and human review.
