# Error analysis: classical baseline

Evidence: `results/baseline/predictions.csv`, `results/error_cases.csv` and the
baseline confusion matrix. Desk pairs are ranked by total bidirectional mistakes.
Within each pair, the five lowest complaint IDs are reviewed; no hand-picking of
especially convincing examples. Labels are supplied CFPB product mappings, not
independently adjudicated ground truth. Masking sometimes removes decisive clues.

| Pair | Held-out misroutes | Likely cause after reading five cases |
|---|---:|---|
| Credit reporting / Debt collection | 198 | The same narrative can dispute a collection and its appearance on a report; collection/legal vocabulary and reporting references overlap, while the supplied product chooses one desk. |
| Cards / Credit reporting | 87 | Card lifecycle problems cause report disputes, and identity-theft complaints mention both fraudulent cards and credit freezes; bag-of-words features can focus on the product rather than the requested remedy. |
| Bank and transfers / Cards | 50 | Both describe accounts, fraud, payments, fees and cards; debit versus credit distinctions are absent or masked in several examples. |

## Fifteen case-specific observations

| Complaint ID | Supplied desk → prediction | Observation |
|---|---|---|
| 7487802 | Debt collection → Credit reporting | A carrier balance and attempted resolution are mentioned, but explicit collection activity is missing; short masked text offers weak product evidence. |
| 7491596 | Debt collection → Credit reporting | A rent-recovery account is disputed, but the narrative repeatedly asks for removal from credit reports, favoring reporting terms. |
| 7492379 | Credit reporting → Debt collection | It names a recovery firm and requests a signed contract to validate debt; the text reads like a collection dispute despite the supplied reporting label. |
| 7499276 | Debt collection → Credit reporting | Collection calls and failed validation appear alongside bureau contradictions and account reporting status. Both desks have plausible textual signals. |
| 7508383 | Credit reporting → Debt collection | A long debt-validation letter invokes both FDCPA and FCRA, asks for authority to collect, and demands collection cease. Collection vocabulary dominates the reporting context. |
| 7490794 | Cards → Credit reporting | Missing reward points and billing cycles imply a card, but the word credit card is not explicit; masked names and a short complaint weaken that signal. |
| 7509249 | Credit reporting → Cards | Repeated late marks are mixed with billing, fees and partial reimbursement, which could be learned as card servicing language. |
| 7515870 | Credit reporting → Cards | Fraudulent card openings are prominent, but the unresolved action is a credit freeze/report problem. Product mentions and remedy point to different desks. |
| 7533992 | Cards → Credit reporting | A paid-off card was supposedly closed, yet still appears open on a credit report; the report is evidence of the card closure dispute. |
| 7558281 | Credit reporting → Cards | A prequalification offer allegedly caused an unauthorized hard pull; the narrative omits a precise product and centers on the reporting inquiry. |
| 7497601 | Cards → Bank and transfers | Returned-check fees, autopay, account closures and bank references dominate; there is little explicit credit-card terminology. |
| 7521085 | Cards → Bank and transfers | Disputed transactions and a hacked card could describe debit or credit use; the narrative does not resolve that distinction. |
| 7543245 | Cards → Bank and transfers | A card-services fraud dispute includes overdraft and account contact changes, making bank-account vocabulary a strong competing signal. |
| 7545191 | Bank and transfers → Cards | The complaint explicitly refers to a debit/bank card used for an unauthorized payment, but card and charge words can point toward the Cards class. |
| 7551607 | Cards → Bank and transfers | Hardship, a compromised Apple-branded account and reopening/reapplying appear with generic bank-account language; masking obscures product identity. |

## Grouped re-split

The first split is stratified 80/20 with seed 42. Its baseline accuracy is 86.35%
and macro-F1 is 0.7281. Exact first-60-character grouping removes shared prefixes
between training and evaluation; accuracy becomes 87.33%, while macro-F1 falls
to 0.7117. The grouped split changes test membership and desk proportions as well
as template overlap. It is therefore incorrect to claim this experiment isolates
the causal size of leakage or that every metric must decrease.

There are 940 ordinary held-out rows whose prefixes occur in training. Those
repeated templates can make a random split optimistic about genuinely new
complaint styles, even when recurring templates are realistic production traffic.
Use both views, per-desk errors and future time-window monitoring when deciding.

## What this means for Halden

Wrong routes create an extra human transfer before the customer reaches the
appropriate desk. A second-stage human review is especially valuable for boundary
cases involving both the underlying product and its credit-report consequence.
Do not invent missing context or treat the supplied labels as infallible. Further
work could ask for product clarification, but the current measured baseline uses
only narratives, as required.
