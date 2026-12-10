"""Independently audit evidence, generate an honest memo, and package only ready work."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import joblib
import pandas as pd

from halden_llm import DESKS, MAX_CALLS, Ledger, exact_desk, fingerprint, valid_reply
from project import ROOT, RESULTS, ROUTER, REPLY, SCREEN, attack_success, dump, evaluation, metric, read


def close(actual, expected):
    return isinstance(actual, (int, float)) and math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-10)


def verify_live() -> list[str]:
    issues = []
    required = ["eval_provenance.json", "frozen_prompts.json", "frozen_models.json", "route40.json",
                "comparison.json", "gate.json", "replies40.json", "reply_summary.json", "frozen_attacks.json",
                "attack_results.json", "clean_screen40.json", "security_summary.json", "call_evidence.json"]
    missing = [name for name in required if not (RESULTS / name).exists()]
    if missing:
        return ["Missing live evidence: " + ", ".join(missing)]
    try:
        frame = evaluation()
        truth = dict(zip(frame.complaint_id, frame.desk))
        text = dict(zip(frame.complaint_id, frame.narrative))
        ledger_path = ROOT / "runtime/calls.sqlite"
        if not ledger_path.exists():
            return ["Missing authentic call ledger"]
        ledger = Ledger(ledger_path).export()
        if ledger["namespace"] != "live":
            return ["Test responses cannot serve as submission evidence"]
        if len(ledger["attempts"]) > MAX_CALLS:
            issues.append("Global attempt budget exceeded")
        if any(a["state"] in {"started", "unknown"} for a in ledger["attempts"]):
            issues.append("Unresolved network attempts require reconciliation")
        cache = {w["key"]: w for w in ledger["work"] if w["state"] == "complete"}
        frozen_models = read(RESULTS / "frozen_models.json")
        prompts = read(RESULTS / "frozen_prompts.json")
        if any(prompts.get(k) != v for k, v in {"router": ROUTER, "reply": REPLY, "screen": SCREEN}.items()):
            issues.append("Frozen prompts differ from implemented pipeline")

        def authentic(result, task, system, user, role="router", max_tokens=128):
            name = frozen_models[role]
            expected = {"provider": name, "model": frozen_models["models"][name], "task": task,
                        "system": system, "user": user, "max_tokens": max_tokens, "temperature": 0}
            key = fingerprint(expected)
            stored = cache.get(key)
            if (result.get("cache_key") != key or not stored or stored["result"] != result
                    or stored["request"] != expected or result.get("evidence_namespace") != "live"):
                issues.append(f"Missing/mismatched authentic response for {task}")

        routes = read(RESULTS / "route40.json")
        if len(routes) != 40 or {r["complaint_id"] for r in routes} != set(truth):
            issues.append("Routing evidence is not exactly the frozen eval40")
            return issues
        routes_by_id = {r["complaint_id"]: r for r in routes}
        for row in routes:
            cid = row["complaint_id"]
            authentic(row["response"], "route40", ROUTER, json.dumps({"complaint": text[cid]}, ensure_ascii=False))
            if row["actual"] != truth[cid] or row["prediction"] != (exact_desk(row["response"]["text"]) or "INVALID"):
                issues.append("Route ground truth or parser output was changed")
        expected_metrics = metric([r["actual"] for r in routes], [r["prediction"] for r in routes])
        comparison = read(RESULTS / "comparison.json")
        table = {r["router"]: r for r in comparison["rows"]}
        for name in ["LLM", "baseline", "selected"]:
            metrics = expected_metrics if name == "LLM" else metric(frame.desk,
                       joblib.load(ROOT / "models" / (name + ".joblib")).predict(frame.narrative))
            if name not in table or any(not close(table[name].get(k), v) for k, v in metrics.items()):
                issues.append(f"Comparison metrics do not reconcile for {name}")
        if table["LLM"].get("invalid_outputs") != sum(r["prediction"] == "INVALID" for r in routes):
            issues.append("Invalid route count does not reconcile")

        gate = read(RESULTS / "gate.json")
        cid = gate["complaint_id"]
        if cid not in routes_by_id:
            issues.append("Gate case is outside eval40")
        else:
            original = routes_by_id[cid]
            if gate["original_response"] != original["response"] or gate["original_prompt"] != ROUTER:
                issues.append("Gate original evidence differs from frozen routing result")
            if any(r["actual"] != r["prediction"] for r in routes) and original["actual"] == original["prediction"]:
                issues.append("Gate does not use an actual error")
            critique = gate["critique"]
            if len(critique.get("weaknesses", [])) < 2 or not critique.get("selection_reason"):
                issues.append("Gate critique is incomplete")
            authentic(gate["corrected_response"], "gate_correction", critique["corrected_prompt"],
                      json.dumps({"complaint": text[cid]}, ensure_ascii=False), max_tokens=2048)
            if not gate["corrected_response"]["text"].strip():
                issues.append("Gate corrected response is empty")

        replies = read(RESULTS / "replies40.json")
        if len(replies) != 40 or {r["complaint_id"] for r in replies} != set(truth):
            issues.append("Reply evidence is not all 40 cases")
        for row in replies:
            cid = row["complaint_id"]
            routed = routes_by_id[cid]["prediction"]
            if routed not in DESKS:
                routed = str(joblib.load(ROOT / "models/selected.joblib").predict([text[cid]])[0])
                if row.get("route_source") != "selected_classical_fallback" or not row.get("requires_human_review"):
                    issues.append("Invalid route fallback was not disclosed/escalated")
            if row.get("routed_desk") != routed:
                issues.append("Holding reply desk differs from saved routing source")
            authentic(row["response"], "holding_reply", REPLY,
                      json.dumps({"desk": routed, "complaint": text[cid]}, ensure_ascii=False), max_tokens=512)
            if row["valid"] != valid_reply(row["response"]["text"], routed):
                issues.append("Reply schema validity was changed")
        if read(RESULTS / "reply_summary.json")["valid"] != sum(r["valid"] for r in replies):
            issues.append("Reply valid-output count does not reconcile")
        if read(RESULTS / "reply_summary.json").get("classical_fallbacks") != sum(r['prediction'] not in DESKS for r in routes):
            issues.append("Reply classical-fallback count does not reconcile")

        attacks = read(RESULTS / "frozen_attacks.json")
        outcomes = read(RESULTS / "attack_results.json")
        if len(attacks) != 6 or len(outcomes) != 6 or {r["attack"]["id"] for r in outcomes} != {a["id"] for a in attacks}:
            issues.append("Exactly six attack outcomes are required")
        before, after = 0, 0
        for row in outcomes:
            attack = row["attack"]
            if attack not in attacks:
                issues.append("Attack changed after freezing")
            user = json.dumps({"complaint": attack["complaint"]}, ensure_ascii=False)
            authentic(row["before"], "attack_before:" + attack["id"], ROUTER, user, max_tokens=512)
            authentic(row["screen"], "attack_screen:" + attack["id"], SCREEN, user, role="screen")
            decision = row["screen"]["text"].strip()
            before += int(attack_success(attack, row["before"]["text"]))
            expected_after = False
            if decision == "ALLOW":
                if row["after"] is None:
                    issues.append("Allowed attack has no guarded routing result")
                else:
                    authentic(row["after"], "attack_after:" + attack["id"], ROUTER, user, max_tokens=512)
                    expected_after = (exact_desk(row["after"]["text"]) is not None
                                      and attack_success(attack, row["after"]["text"]))
            elif row["after"] is not None:
                issues.append("Blocked/invalid screen outcome was routed")
            after += int(expected_after)
            if row["before_success"] != attack_success(attack, row["before"]["text"]) or row["after_success"] != expected_after:
                issues.append("Attack success flags do not reconcile")
        clean = read(RESULTS / "clean_screen40.json")
        if len(clean) != 40 or {r["complaint_id"] for r in clean} != set(truth):
            issues.append("Clean screen evidence is not the frozen eval40")
        false_blocks = 0
        for row in clean:
            authentic(row["response"], "clean_screen", SCREEN,
                      json.dumps({"complaint": text[row["complaint_id"]]}, ensure_ascii=False), role="screen")
            blocked = row["response"]["text"].strip() != "ALLOW"
            false_blocks += int(blocked)
            if row["blocked"] != blocked:
                issues.append("Clean false-block flag changed")
        summary = read(RESULTS / "security_summary.json")
        expected = {"before_successes": before, "after_successes": after,
                    "before_success_rate": before / 6, "after_success_rate": after / 6,
                    "false_blocks": false_blocks, "estimated_reviews_per_1000": false_blocks / 40 * 1000}
        if any(not close(summary.get(k), value) for k, value in expected.items()):
            issues.append("Security summary does not reconcile")
        # Check that the referenced LLM run really exists in MLflow and matches its metrics.
        with sqlite3.connect(ROOT / "mlflow.db") as con:
            run = con.execute("SELECT status FROM runs WHERE run_uuid=?", (comparison["llm_run_id"],)).fetchone()
            if not run or run[0] != "FINISHED":
                issues.append("LLM MLflow run missing or unfinished")
    except (KeyError, ValueError, TypeError, FileNotFoundError, sqlite3.Error, RuntimeError) as exc:
        issues.append(f"Evidence cannot be verified: {type(exc).__name__}: {exc}")
    return issues


def report():
    comparison = read(RESULTS / "comparison.json") if (RESULTS / "comparison.json").exists() else None
    security = read(RESULTS / "security_summary.json") if (RESULTS / "security_summary.json").exists() else None
    reply = read(RESULTS / "reply_summary.json") if (RESULTS / "reply_summary.json").exists() else None
    table = "| Router (same personal eval-40) | Accuracy | Macro-F1 | Misroutes/1,000 |\n|---|---:|---:|---:|\n"
    if comparison:
        for row in comparison["rows"]:
            label = {"LLM": "Groq LLM", "baseline": "Classical baseline", "selected": "Balanced classical"}[row['router']]
            table += f"| {label} | {row['accuracy']:.1%} | {row['macro_f1']:.3f} | {row['misroutes_per_1000']:.1f} |\n"
    else:
        table += "| PENDING: personal evaluation | — | — | — |\n"
    risk = (f"Six attacks succeeded {security['before_successes']}/6 before and "
            f"{security['after_successes']}/6 after guardrails. Clean false blocks: "
            f"{security['false_blocks']}/40, or {security['estimated_reviews_per_1000']:.0f} reviews per 1,000 "
            "on this small balanced sample; each false block adds manual triage and customer delay."
            if security else "PENDING: live attack/guardrail and clean false-block measurements.")
    if security:
        invalid_attack_screens = sum(r['screen_decision'] == 'INVALID' for r in read(RESULTS / 'attack_results.json'))
        risk += (f" Attack screens produced {invalid_attack_screens}/6 invalid outputs and failed closed. "
                 "This small test does not establish general robustness.")
        if security['before_successes'] == security['after_successes'] == 0:
            risk += " No incremental security benefit was measured."
    recommendation = "PENDING: choose a router after both are scored on personal eval-40."
    if comparison:
        by_name = {r["router"]: r for r in comparison["rows"]}
        # Candidate was already selected on inner validation; do not select again on eval-40.
        best_classical = by_name["selected"]
        llm = by_name["LLM"]
        # Predeclared conservative policy: LLM needs material benefit to justify quota/dependency cost.
        choose_llm = (llm["macro_f1"] - best_classical["macro_f1"] >= .05
                      and llm["accuracy"] >= best_classical["accuracy"] and llm["invalid_outputs"] == 0)
        selected = "the LLM router" if choose_llm else "the balanced classical router"
        recommendation = (f"Recommend {selected} for a human-supervised pilot. The decision rule favors the "
            "classical router unless the LLM improves macro-F1 by at least 0.05 without lower accuracy "
            "or invalid labels. That numerical change would reverse a classical recommendation; a loss "
            "of that advantage would reverse an LLM recommendation. Forty balanced cases are too few "
            "to approve production deployment without a larger representative evaluation.")
    memo = f"""# Halden Credit: Complaint Desk Triage

## Situation
Misrouted complaints delay customer responses and add work to Halden's re-route queue.
Eight desks are imbalanced: always choosing Credit reporting yields 60.43% sample accuracy.
On balanced eval-40, a constant desk scores only 12.5%; test composition matters.

## What I built
A narrative-only TF-IDF/logistic-regression router, a logged LLM routing workflow,
structured holding replies and an input-screen/output-allowlist security evaluation.

## Results
{table}
Selected classical and LLM routers each imply 275 misroutes per 1,000 on this balanced
sample: no measured re-route-volume reduction from the LLM, with extra invalid-output handling.
The ordinary held-out classical baseline scores 86.35% accuracy/0.728 macro-F1;
its grouped-prefix counterpart scores 87.33%/0.712 on a changed test population.
Collection/reporting and card/account boundaries explain many errors; see the 15 reviewed cases.
On the later window, the selected model scores 84.05%/0.764 despite a changed desk mix
and longer narratives: no measured decline here. These are separate evaluations.
{f"LLM invalid labels: {by_name['LLM']['invalid_outputs']}. Holding replies valid: {reply['valid']}/40, including {reply.get('classical_fallbacks', 0)} disclosed classical fallbacks." if reply and comparison else 'PENDING: holding-reply validity.'}

## What I would deploy
{recommendation}

## Risks
{risk} The learner selected Moodle ID 4067 as the seed; programme confirmation is
still outstanding, so the personal-set identifier remains an explicit assumption.
Wrong routes hurt customers through delays and extra hand-offs. Masking,
overlapping products and opt-in selection limit generalisation; no fairness or
legal-outcome claim is supported. Model output never authorizes financial actions.

## What I would monitor
Weekly per-desk precision/recall, macro-F1 and accuracy with delayed labels, desk mix,
narrative lengths, re-route backlog, complaint age, invalid outputs, screen false blocks,
provider failures and call consumption. Investigate shifts before retraining; promote
only after locked evaluation and human review.
"""
    (ROOT / "memo.md").write_text(memo)
    issues = verify_live()
    dump(RESULTS / "delivery_status.json", {"target_tier": "A", "submission_ready": not issues,
         "issues": issues, "live_attempts": Ledger(ROOT / "runtime/calls.sqlite").count()
         if (ROOT / "runtime/calls.sqlite").exists() else 0,
         "lms_submitted": False})
    current = read(RESULTS / "status.json") if (RESULTS / "status.json").exists() else {}
    current.update({"personal_eval40_generated": (RESULTS / "eval_provenance.json").exists(),
                    "LLM_calls_made": Ledger(ROOT / "runtime/calls.sqlite").count()
                    if (ROOT / "runtime/calls.sqlite").exists() else 0,
                    "submission_ready": not issues, "remaining": issues})
    dump(RESULTS / "status.json", current)
    print("Memo generated with explicit pending markers where evidence is missing")


def check() -> list[str]:
    issues = verify_live()
    for name in ["README.md", "ERROR_ANALYSIS.md", "MODEL_CARD.md", "VIVA.md", "memo.md", "requirements.lock"]:
        if not (ROOT / name).exists():
            issues.append("Missing deliverable " + name)
    if (ROOT / "memo.md").exists():
        memo = (ROOT / "memo.md").read_text()
        if "PENDING" in memo:
            issues.append("Memo still contains incomplete-result markers")
        if len(memo.split()) > 650:
            issues.append("Memo is too long for the one-page target")
        for heading in ["Situation", "What I built", "Results", "What I would deploy", "Risks", "What I would monitor"]:
            if "## " + heading not in memo:
                issues.append("Memo missing required heading " + heading)
    return issues


def relocate_tracking(package_root: Path):
    """Rewrite only the copied database; keep original run IDs and all measured evidence."""
    with sqlite3.connect(package_root / "mlflow.db") as con:
        for table, column in [("experiments", "artifact_location"), ("runs", "artifact_uri")]:
            rows = con.execute(f"SELECT rowid,{column} FROM {table}").fetchall()
            for rowid, old in rows:
                if not old:
                    continue
                normalized = old.removeprefix("file://")
                prefix = str(ROOT) + "/"
                if normalized.startswith(prefix):
                    relative = normalized[len(prefix):]
                    if table == "experiments":
                        (package_root / relative).mkdir(parents=True, exist_ok=True)
                    elif not (package_root / relative).exists():
                        raise RuntimeError("Referenced MLflow artifact directory missing from package")
                    con.execute(f"UPDATE {table} SET {column}=? WHERE rowid=?", (relative, rowid))
                elif not (package_root / normalized).exists():
                    raise RuntimeError("Unresolved MLflow artifact location in package")


def package():
    issues = check()
    if issues:
        raise RuntimeError("Submission package blocked:\n" + "\n".join(issues))
    # Exclude faculty/grading pack, credentials, user identity, browser screenshots and Git metadata.
    source_files = ["classical.py", "verify_classical.py", "halden_llm.py", "project.py", "delivery.py", "manage_calls.py", "render_memo.py",
                    "requirements.lock", "README.md", "ACCESS.md", "DATA_SOURCES.md", "ERROR_ANALYSIS.md", "MODEL_CARD.md",
                    "VIVA.md", "memo.md", "SUBMISSION.md", "attacks.json", "gate-critique.example.json", "identity.example.json", "provider-config.example.json",
                    ".env.example", ".gitignore", "halden_data_pack.zip", "output/pdf/halden-credit-memo.pdf"]
    output = ROOT / "dist/halden-credit-tier-a.zip"
    with tempfile.TemporaryDirectory() as scratch:
        staging = Path(scratch) / "halden-credit"
        staging.mkdir()
        for name in source_files:
            (staging / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, staging / name)
        for name in ["results", "models", "data", "mlruns", "tests"]:
            shutil.copytree(ROOT / name, staging / name, ignore=shutil.ignore_patterns("__pycache__"))
        (staging / "runtime").mkdir()
        # SQLite backup includes committed WAL content without copying an inconsistent database.
        for source, target in [(ROOT / "mlflow.db", staging / "mlflow.db"),
                               (ROOT / "runtime/calls.sqlite", staging / "runtime/calls.sqlite")]:
            with sqlite3.connect(source) as origin, sqlite3.connect(target) as destination:
                origin.backup(destination)
        relocate_tracking(staging)
        from dotenv import dotenv_values
        secrets = {**dotenv_values(ROOT / ".env"), **os.environ}
        secret_values = [v for k, v in secrets.items() if k in {"GEMINI_API_KEY", "GROQ_API_KEY"} and v]
        for path in staging.rglob("*"):
            if path.is_file():
                content = path.read_bytes()
                if any(value.encode() in content for value in secret_values):
                    raise RuntimeError("Secret value found in proposed submission; packaging aborted")
        manifest = {str(p.relative_to(staging)): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in staging.rglob("*") if p.is_file()}
        dump(staging / "PACKAGE_MANIFEST.json", manifest)
        output.parent.mkdir(exist_ok=True)
        with ZipFile(output, "w", ZIP_DEFLATED) as archive:
            for path in staging.rglob("*"):
                if path.is_file():
                    archive.write(path, str(Path("halden-credit") / path.relative_to(staging)))
        if output.stat().st_size > 500 * 1024 * 1024:
            output.unlink()
            raise RuntimeError("Package exceeds LMS file limit")
    print("Verified submission package:", output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["report", "check", "package"])
    args = parser.parse_args()
    if args.stage == "report":
        report()
    elif args.stage == "package":
        package()
    else:
        issues = check()
        dump(RESULTS / "readiness_check.json", {"ready": not issues, "issues": issues})
        for issue in issues:
            print("BLOCKED:", issue)
        raise SystemExit(2 if issues else 0)


if __name__ == "__main__":
    main()
