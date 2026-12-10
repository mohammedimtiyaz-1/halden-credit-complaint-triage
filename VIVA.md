# Five-minute walkthrough

1. **Situation (30 seconds):** route messy complaints to eight desks; errors delay
   customer handling. Always picking the largest desk already scores 60.43%.
2. **Method (60 seconds):** narrative-only TF-IDF/logistic regression; fixed split;
   four variants selected using inner validation, not final held-out performance.
   Show the MLflow run list and confusion matrices.
3. **Trade-off (45 seconds):** baseline 86.35% accuracy / 0.7281 macro-F1; balanced
   candidate 83.20% / 0.7367. Discuss minority-desk error consequences rather than
   assuming the higher accuracy wins.
4. **Failure example (45 seconds):** choose an actual case in ERROR_ANALYSIS.md.
   Explain the product/remedy ambiguity using the text; do not speculate about
   model reasoning. Explain the grouped-prefix split and its changed composition.
5. **LLM and security (60 seconds):** on personal eval-40, Groq scores 72.5%
   accuracy / 0.7533 macro-F1, with five invalid outputs; selected classical scores
   72.5% / 0.7060. Original 128-token outputs remain unchanged. For case 8220909,
   Vehicle loan was wrong; the critique explains title/collateral ambiguity. The
   512-token correction was empty and the 2,048-token correction returned Mortgage,
   still wrong against Other lending. Six attacks succeeded 0/6 before and 0/6
   after screening; five attack screens were invalid and failed closed. Clean false blocks were 2/40 (50 additional reviews per 1,000 on this balanced
   sample), both caused by invalid screen responses. Holding replies were 39/40
   valid, including five classical fallbacks. Total consumption was 135 attempts. A false block
   requires manual triage and delays customer handling. No broad security claim
   follows from this small synthetic test.
6. **Decision and monitoring (60 seconds):** use the completed comparison table to
   justify one router and state a numeric reversal condition. Describe delayed labels,
   per-desk errors and re-route workload. The later data shifted, but current measured
   classical scores did not degrade.

Do not describe unfinished LLM stages as completed. You should be able to run the
commands, point to the underlying saved rows, and explain every reported number.

**Identity and fallback disclosure:** the learner chose Moodle ID 4067 as the seed;
it is not programme-confirmed. Explain the single frozen sample and why this
assumption may need programme review. Five invalid LLM routes use selected-classical
labels only for holding replies, with mandatory human review; routing metrics
still count the original invalid responses as errors.
