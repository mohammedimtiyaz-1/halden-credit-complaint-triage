# Model card: selected classical router

**Status and use.** Educational TF-IDF/logistic-regression prototype for suggesting
one of eight complaint desks under human supervision. It makes routing suggestions,
not complaint-resolution or lending decisions. No production release is approved.

**Data and selection.** English narratives from the supplied 20,000-row scrubbed
CFPB pack; stratified 80/20 split, seed 42. Text preprocessing fits training data
only. Four controlled variants are compared on inner-validation macro-F1; balanced
class weights win. Product and desk columns are never inference features. Public
opt-in complaints, redaction and repeated templates limit generalisation.

**Metrics.** Selected held-out accuracy 83.20%, macro-F1 0.7367; unweighted baseline
86.35%, 0.7281; majority baseline 60.43%. On personal balanced eval-40, selected
scores 72.5%, 0.7060; Groq scores 72.5%, 0.7533 with five invalid outputs. This is a
small comparison, not a production estimate. The learner chose Moodle ID 4067 as
the seed; programme confirmation is outstanding. Neither evaluation set was tuned on.

**Failures and limits.** Reporting/collection overlap, cards/account ambiguity,
masked collateral types and short narratives cause misroutes. LLM reasoning can
exhaust its output budget without a label; invalid outputs require human review.
No demographic fairness claim is supported. Never use the router for credit
eligibility, pricing, adverse action, debt validation, legal advice, transfers,
complaint outcomes or unsupervised customer messages.

**Drift and monitoring.** On the 2,000-row later window, selected scores 84.05% and
0.7639. Credit reporting falls to 53.55%, Bank and transfers rises to 14.4%, and
median narrative length grows to 965 characters. No measured degradation appears;
input shift alone does not prove performance drift. Monitor weekly per-desk
precision/recall, delayed-label macro-F1, re-routes, queue age, desk mix, text length,
invalid outputs and screen false blocks. Investigate before retraining and validate
on locked representative data before promotion.
