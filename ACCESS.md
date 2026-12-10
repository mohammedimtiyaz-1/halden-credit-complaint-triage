# Access and handoff

## Current decision — December 10

The learner instructed us to continue with the obvious IDs. Moodle ID 4067 is
therefore the user-selected seed, explicitly **not programme-confirmed**. The
personal eval-40 was generated once, provenance frozen, and evaluation started.
The assigned tier remains unknown; Tier A is the chosen target. Groq is used for
both tasks. Older blocked-status notes below describe the preceding checks.

The first routing run completed 18 responses before an HTTP 429. That rejected
attempt remains counted. After the token-reset interval, it was explicitly
reconciled for one retry, with pacing reduced to five requests/minute (account
request ceiling: 30/minute). Original invalid responses remain in the score.


## Confirmed on 8 December 2026

- LMS assignment: https://iitr.futurense.com/mod/assign/view.php?id=11740
- Deadline: 13 December 2026, 11:59 PM IST.
- Submission accepts all file types, at most 20 files, 500 MB per file.
- No submission has been made.
- Programme clarification requested in the existing learner-ID discussion:
  https://iitr.futurense.com/mod/forum/discuss.php?d=1673
- Moodle account number 4067 is **not** confirmed as the project learner ID.
- Gemini AI Studio and Groq console both require sign-in. Groq's Continue step
  accepts a Services Agreement; the account owner must handle account terms.

## Provider setup

1. Sign in at https://aistudio.google.com/apikey and https://console.groq.com/keys.
2. Use free-tier accounts only; do not enable billing for this project.
3. Record an available text model, requests/day, requests/minute, and check date
   from each account's actual limits page. Also check token limits; the runner
   stops at a provider rate error rather than bypassing account restrictions.
4. Copy `provider-config.example.json` to `provider-config.local.json` and fill in
   those non-secret settings. Use the model name without a `models/` prefix for Gemini.
5. Copy `.env.example` to `.env` and enter the two API keys locally. Never put them
   in chat, screenshots, source control or submission files.
6. Record the selected identifier and its source in `identity.local.json`.
   Enter the exact ID, who confirmed it, the confirmation date and assigned tier if
   provided. The target remains Tier A, independent of the assigned tier.

The supplied sampler hashes the ID to create personal eval-40. This run records
the user-selected Moodle ID assumption explicitly. Do not generate alternate sets
or browse the reserved pool.

## Live execution order

```sh
.venv/bin/python project.py prepare
.venv/bin/python project.py route
# Inspect results/gate_candidates.json and exact original outputs.
# Fill two evidence-specific weaknesses and a corrected prompt in a critique JSON.
.venv/bin/python project.py gate --critique gate-critique.json
.venv/bin/python project.py replies
.venv/bin/python project.py security
.venv/bin/python delivery.py report
.venv/bin/python delivery.py check
.venv/bin/python delivery.py package
```

Security uses six explicitly synthetic non-personal attacks, matching A1's requested
task. The programme team has also been asked to clarify the brief's pack-text rule.
The learner explicitly requested synthetic non-personal A1 attacks in the implementation
plan. That authorization is recorded separately from programme clarification, which
remains unanswered.

Planned maximum without retries: 40 routes + 1 gate correction + 40 replies +
6 before-attack routes + 6 attack screens + up to 6 after-attack routes +
40 clean screens = **139** calls. The shared hard cap is **150**, including retries.
Errors, blocked outputs and unsuccessful attacks remain part of the evidence.

## Resumption and failures

Completed provider requests are cached persistently in `runtime/calls.sqlite`.
Resuming a stage does not repeat a completed request. A cache key includes task,
provider, model, prompt, exact input and generation settings. Every network attempt
is reserved before transmission. Network timeouts and interrupted in-flight calls
remain unknown; the runner will not silently retry them. Inspect and reconcile
against provider logs before making a new attempt. Do not delete the ledger or
raise the budget to get around a limit. HTTP 429 stops immediately.

Daily request bookkeeping uses UTC dates, while provider billing/reset windows may
differ; the provider's own limits remain authoritative. The per-minute reservation
cap and 429 handling are extra safeguards, not a replacement for account quotas.

## Adapter references

December 10 follow-up: LMS sign-in restored. The assignment still lists December
13, 2026 at 11:59 PM IST, unchanged attachments dated December 4, and no
submission. No staff response has been added to the learner-ID thread. A short
follow-up was posted and verified in the same discussion at 11:25 AM IST,
requesting the identifier, cohort tier sheet and synthetic-input clarification.
Personal eval generation remains blocked; the local identity file is unset.

Follow-up access check, December 8: the Groq key successfully authenticated to
the read-only model-list endpoint, and `openai/gpt-oss-20b` is available. This
used zero generation calls; evidence is in `results/provider_access_check.json`.
Focused connected Gmail and Drive searches found no cohort/learner records.
The M6 and Academic Information announcement forums have no posts, the learner
profile exposes no learner-ID field, and the learner-ID discussion still has
only the original peer question and our clarification request. This was the blocker before the learner selected the visible Moodle ID on December 10.

Account check, December 8, 2026: Groq is on its Free plan and its project key is
saved only in the ignored local environment file, expiring December 15. The
account lists `openai/gpt-oss-20b` at 30 requests/minute, 1,000/day,
8,000 tokens/minute and 200,000/day. Gemini reports that the free tier is
unavailable for the current Cloud project; billing has not been enabled by the
agent. Provider loading now validates only the selected router/screen providers,
so a verified Groq-only configuration is supported. The learner selected Groq for both routing and screening on December 8. Learner-ID confirmation remains outstanding, and no
personal eval-40 or real LLM evaluation has been generated.

- Gemini generateContent: https://ai.google.dev/api/generate-content
- Groq chat completions: https://console.groq.com/docs/api-reference
- Groq limits: https://console.groq.com/docs/rate-limits

Only these fixed provider hosts are supported. API keys are transmitted in auth
headers, never URLs. No arbitrary endpoints, plugins or agent tools are exposed.

The original routing budget (128 completion tokens) is unchanged for all 40 scores.
The separate critique had an empty 512-token attempt, preserved in
`results/gate_first_attempt.json`, and a 2,048-token attempt returning Mortgage.
The latter is still wrong against Other lending; no corrected evaluation score is claimed.
Holding replies for invalid routes use disclosed selected-classical fallbacks and
require human review, rather than guessing a label or using the ground-truth desk.
