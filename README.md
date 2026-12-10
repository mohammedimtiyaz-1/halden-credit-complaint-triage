# Halden Credit: Complaint Desk Triage

Repository: https://github.com/mohammedimtiyaz-1/halden-credit-complaint-triage

Completed measured stages for Mini Project 2, due 13 December 2026, 11:59 PM IST.
Routing: 72.5% accuracy, 0.7533 macro-F1, five invalid outputs; holding replies:
39/40 valid with five disclosed classical fallbacks. Attack success: 0/6 before
and after; clean false blocks: 2/40. Total: 135 real attempts, including one
rate-limit rejection and two critique-correction attempts.

**Identifier caveat:** Moodle ID 4067 is a learner-selected assumption, not a
programme-confirmed learner identifier. Assigned tier is unknown; target is A.
The corrected prompt still misroutes its selected case; no improved original
score is claimed. This is an educational prototype, not a production service.

## Local classical analysis

Use Python 3.12 and `uv`. Put the original supplied `halden_data_pack.zip` in this
directory. The pipeline reads only the sample and drift window; it does not read
the reserved evaluation pool or generate a personal evaluation set.

```sh
uv venv --python 3.12 .venv
uv pip sync --python .venv/bin/python requirements.lock
.venv/bin/python classical.py --extended
```

Omit `--extended` for just the required audit and baseline. Extended execution adds
four controlled inner-validation runs, a validation-selected held-out model, a
grouped-prefix split baseline and a later-window evaluation. All model inputs
are complaint narratives only. The product and desk columns never enter the model.

The first split is stratified 80/20 with seed 42. Variant selection uses an inner
validation set drawn exclusively from the training portion. Each variant changes
one setting relative to the control; the final held-out set is not used for tuning.
The grouped split holds exact, case-sensitive first-60-character prefixes together;
its group-size imbalance can make the achieved test share differ from 20%.

## Evidence

- `results/audit.json`, `desk_mix.csv`: audit and majority-class baseline.
- `results/split_manifest.csv`, `grouped_manifest.csv`: reproducible row membership.
- `results/<run>/`: metrics, raw predictions, per-desk report, confusion matrix CSV/PNG.
- `results/validation_comparison.csv`, `selection.json`: model-selection evidence.
- `results/drift.json`: held-out vs later-window mix, lengths and performance.
- `mlflow.db`: local SQLite MLflow tracking; `mlruns/` or the artifact path recorded
  by MLflow holds logged artifacts. Keep these together when packaging the project.
- `models/`: local fitted pipelines, loaded only from trusted local runs.
- `results/status.json`: explicit completed/pending status.

Each run is logged to the local `Halden-classical-local` MLflow experiment.
Re-running creates new authentic runs and replaces the current results/model files.
Predictions contain supplied public complaint text; do not add personal or client data.

## Remaining stages implemented

The live runner, checkpoint ledger, strict validators and evidence packager now
exist. **Implementation is not evidence of completed live evaluations.** Follow
`ACCESS.md` for local provider/identity setup and the exact command sequence.

```sh
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python project.py prepare
.venv/bin/python project.py route
.venv/bin/python project.py gate --critique gate-critique.json
.venv/bin/python project.py replies
.venv/bin/python project.py security
.venv/bin/python delivery.py report
.venv/bin/python delivery.py check
.venv/bin/python delivery.py package
```

`prepare` requires a recorded ID and attribution. This run uses the learner-selected
Moodle ID 4067; see the explicit assumption in `results/eval_provenance.json`. The live stages freeze prompts and model
identities, use a shared crash-safe ledger, preserve invalid responses and enforce
the total 150-attempt budget. Test outputs use separate temporary ledgers and are
rejected as live evidence. `delivery.py check` independently reconstructs metrics
and checks every response against its exact cached request. `package` refuses
incomplete evidence and excludes secrets and the supplied faculty/grading pack.

`ERROR_ANALYSIS.md` reviews 15 real misroutes; `MODEL_CARD.md` documents the current
classical prototype; `VIVA.md` is a walkthrough. `memo.md` is generated from the
saved evidence, then rendered and checked as a one-page PDF.

Model selection for the comparison recommendation follows a fixed conservative
rule: use the classical candidate unless the LLM improves macro-F1 by at least
0.05 without lowering accuracy or returning invalid labels. This is a pilot
recommendation; eval-40 is too small and too balanced for production approval.

The packaged MLflow database uses relative artifact paths; run its commands from
the extracted project directory. Original tracking data is never rewritten.
`manage_calls.py status` lists unfinished requests without displaying their text.
An interrupted/unknown request can only be re-enabled with `allow-retry --key KEY
--note 'specific reconciliation after inspecting provider logs'`; its original
attempt remains counted and the per-item two-attempt limit still applies.

## Access and provenance

Groq's free `openai/gpt-oss-20b` handles routing and screening. Gemini free access
was unavailable; no paid billing was enabled. The exact model and prompts are
frozen in results. Keep the Groq key in local ignored `.env`; it expires December
15. Provider account ceilings are 30 requests/minute, 1,000/day, 8,000 tokens/minute
and 200,000/day. Runtime pacing is conservatively five requests/minute. The single
HTTP 429 is retained in the attempt budget and explicitly reconciled after reset.
The first 512-token critique correction returned no label; a separate 2,048-token
correction returned Mortgage (still wrong). Both attempts remain recorded.

The personal eval-40 was generated once from seed 4067 under the learner's
December 10 instruction to use the visible ID. It has no training/tuning overlap;
the programme has not confirmed that this is the intended identifier. Tier A is
the chosen target, independent of the unknown cohort assignment. A1 synthetic
attacks contain no personal data and follow the learner's implementation plan;
programme clarification on the pack-text rule remains outstanding.

## One-page memo

After `delivery.py report` and the evidence checks, render the PDF with optional
layout dependencies (not needed to reproduce the model or metrics):

```sh
uv run --no-project --with reportlab==4.4.9 --with pypdf==6.21.4 python render_memo.py
```

The renderer rejects missing-result placeholders and checks that the PDF has one
page. Inspect the final PDF before submission. The ZIP contains the memo PDF,
source, saved evidence, models and portable MLflow tracking; credentials, faculty
materials and browser screenshots are excluded.

The reference scores in the uploaded faculty pack are not our results. This project
uses its own split, experiments and saved predictions. See `PLAN.md` for the full ladder.

Holding replies use the original valid LLM desk where available. For the five
invalid routes, the selected classical router supplies a disclosed fallback desk,
with mandatory human review. Those fallbacks do not replace or improve any of
the forty original LLM routing results. The same strict three-field JSON validator
is used for all replies.

## Verify the saved submission without provider access

After installing the pinned environment, these checks use saved evidence and
make no external model calls:

```sh
.venv/bin/python verify_classical.py
.venv/bin/python delivery.py check
.venv/bin/python -m unittest discover -s tests -q
```

To inspect MLflow, run `mlflow ui --backend-store-uri sqlite:///mlflow.db` from
the project directory and keep `mlruns/` alongside the database. The publication
snapshot uses portable artifact paths. To regenerate live outputs, configure
local access as described in ACCESS.md; completed requests remain cached.
