import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier

import halden_llm as llm
import project


class ProviderConfigurationTests(unittest.TestCase):
    def test_only_selected_provider_requires_access(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'provider-config.local.json'
            path.write_text(json.dumps({
                'router_provider': 'groq', 'screen_provider': 'groq',
                'providers': {'gemini': {}, 'groq': {
                    'model': 'test-model', 'free_tier_confirmed': True,
                    'limits_checked_on': '2026-12-08',
                    'requests_per_day': 1000, 'requests_per_minute': 30}}}))
            with patch.dict('os.environ', {'GROQ_API_KEY': 'unit-test-only'}, clear=True):
                _, providers = llm.load_providers(path)
                self.assertEqual(set(providers), {'groq'})
            with patch.dict('os.environ', {}, clear=True):
                with self.assertRaises(llm.AccessBlocked):
                    llm.load_providers(path)


class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "calls.sqlite"
        self.provider = llm.Provider("gemini", "test-model", 1000, 1000)

    def tearDown(self):
        self.tmp.cleanup()

    def ledger(self, transport, **kwargs):
        return llm.Ledger(self.path, transport=transport, namespace="test", sleep=lambda _: None, **kwargs)

    def test_resume_uses_persisted_response_and_no_new_call(self):
        calls = []
        def transport(*args):
            calls.append(1)
            return {"text": "Cards"}
        a = self.ledger(transport)
        first = a.call(self.provider, "route", "system", "public complaint")
        b = self.ledger(lambda *args: self.fail("Unexpected repeated network call"))
        self.assertEqual(first, b.call(self.provider, "route", "system", "public complaint"))
        self.assertEqual((len(calls), b.count()), (1, 1))

    def test_every_retry_counts_and_has_a_fixed_limit(self):
        def transport(*args):
            raise llm.ProviderFailure(503, retryable=True)
        ledger = self.ledger(transport)
        with self.assertRaises(llm.ProviderFailure):
            ledger.call(self.provider, "route", "s", "u")
        self.assertEqual(ledger.count(), 2)
        with self.assertRaises(llm.AccessBlocked):
            ledger.call(self.provider, "route", "s", "u")
        self.assertEqual(ledger.count(), 2)

    def test_rate_limit_stops_without_retry(self):
        def transport(*args):
            raise llm.ProviderFailure(429)
        ledger = self.ledger(transport)
        with self.assertRaises(llm.ProviderFailure):
            ledger.call(self.provider, "route", "s", "u")
        with self.assertRaises(llm.UnresolvedAttempt):
            ledger.call(self.provider, "route", "s", "u")
        self.assertEqual(ledger.count(), 1)

    def test_timeout_is_unknown_and_never_automatically_retried(self):
        def transport(*args):
            raise TimeoutError("sensitive transport detail must not be persisted")
        ledger = self.ledger(transport)
        with self.assertRaises(llm.UnresolvedAttempt):
            ledger.call(self.provider, "route", "s", "u")
        with self.assertRaises(llm.UnresolvedAttempt):
            self.ledger(lambda *args: {"text": "Cards"}).call(self.provider, "route", "s", "u")
        self.assertEqual(ledger.count(), 1)
        self.assertNotIn("sensitive transport", json.dumps(ledger.export()))

    def test_process_interrupt_preserves_inflight_reservation(self):
        def transport(*args):
            raise KeyboardInterrupt()
        ledger = self.ledger(transport)
        with self.assertRaises(KeyboardInterrupt):
            ledger.call(self.provider, "route", "s", "u")
        with self.assertRaises(llm.UnresolvedAttempt):
            self.ledger(lambda *args: {"text": "Cards"}).call(self.provider, "route", "s", "u")
        self.assertEqual(ledger.count(), 1)

    def test_global_limit_is_shared_across_providers(self):
        ledger = self.ledger(lambda *args: {"text": "Cards"})
        with patch.object(llm, "MAX_CALLS", 2):
            ledger.call(self.provider, "one", "s", "u")
            ledger.call(llm.Provider("groq", "other", 1000, 1000), "two", "s", "u")
            with self.assertRaises(llm.BudgetExceeded):
                ledger.call(self.provider, "three", "s", "u")
        self.assertEqual(ledger.count(), 2)

    def test_reconciliation_keeps_original_attempt_in_global_budget(self):
        ledger = self.ledger(lambda *args: (_ for _ in ()).throw(TimeoutError()))
        with self.assertRaises(llm.UnresolvedAttempt):
            ledger.call(self.provider, "r", "s", "u")
        key = ledger.export()["work"][0]["key"]
        ledger.reconcile_for_retry(key, "Checked provider request logs; no recoverable response; repeat explicitly authorized")
        resumed = self.ledger(lambda *args: {"text": "Cards"})
        resumed.call(self.provider, "r", "s", "u")
        self.assertEqual(resumed.count(), 2)
        self.assertEqual(len(resumed.export()["reconciliations"]), 1)

    def test_request_per_minute_throttling_reserves_after_wait(self):
        now = [1000.0]
        waits = []
        def sleep(seconds):
            waits.append(seconds)
            now[0] += seconds
        ledger = llm.Ledger(self.path, transport=lambda *args: {"text": "Cards"}, namespace="test",
                            clock=lambda: now[0], sleep=sleep)
        provider = llm.Provider("gemini", "test-model", 1000, 1)
        ledger.call(provider, "one", "s", "u")
        ledger.call(provider, "two", "s", "u")
        self.assertEqual(waits, [61.0])
        self.assertEqual(ledger.count(), 2)

    def test_rate_limit_requires_explicit_reconciliation_and_retains_count(self):
        ledger = self.ledger(lambda *args: (_ for _ in ()).throw(llm.ProviderFailure(429, retryable=False)))
        with self.assertRaises(llm.ProviderFailure):
            ledger.call(self.provider, "r", "s", "u")
        key = ledger.export()["work"][0]["key"]
        resumed = self.ledger(lambda *args: {"text": "Cards"})
        with self.assertRaises(llm.UnresolvedAttempt):
            resumed.call(self.provider, "r", "s", "u")
        resumed.reconcile_for_retry(key, "HTTP 429 confirmed; reset interval elapsed and request pacing reduced")
        resumed.call(self.provider, "r", "s", "u")
        self.assertEqual(resumed.count(), 2)
        self.assertEqual(resumed.export()["attempts"][0]["http_status"], 429)

    def test_daily_limit_and_cached_success(self):
        ledger = self.ledger(lambda *args: {"text": "Cards"})
        provider = llm.Provider("gemini", "test-model", 1, 1000)
        ledger.call(provider, "one", "s", "u")
        self.assertEqual(ledger.call(provider, "one", "s", "u")["text"], "Cards")
        with self.assertRaises(llm.BudgetExceeded):
            ledger.call(provider, "two", "s", "u")

    def test_changed_prompt_or_model_does_not_reuse_old_response(self):
        ledger = self.ledger(lambda *args: {"text": "Cards"})
        ledger.call(self.provider, "r", "s", "u")
        ledger.call(self.provider, "r", "changed", "u")
        ledger.call(llm.Provider("gemini", "different", 1000, 1000), "r", "s", "u")
        self.assertEqual(ledger.count(), 3)

    def test_mock_evidence_cannot_be_opened_as_live(self):
        self.ledger(lambda *args: {"text": "Cards"})
        with self.assertRaises(llm.AccessBlocked):
            llm.Ledger(self.path)
        with self.assertRaises(ValueError):
            llm.Ledger(Path(self.tmp.name) / "fake-live.sqlite", transport=lambda *args: {})

    def test_malformed_text_is_cached_as_invalid_not_rerun(self):
        ledger = self.ledger(lambda *args: {"text": "The correct desk is Cards."})
        result = ledger.call(self.provider, "r", "s", "u")
        self.assertIsNone(llm.exact_desk(result["text"]))
        ledger.call(self.provider, "r", "s", "u")
        self.assertEqual(ledger.count(), 1)

    def test_concurrent_same_request_cannot_double_send(self):
        started, release = threading.Event(), threading.Event()
        def transport(*args):
            started.set()
            release.wait(5)
            return {"text": "Cards"}
        ledger = self.ledger(transport)
        failures = []
        def worker():
            try:
                ledger.call(self.provider, "r", "s", "u")
            except Exception as exc:
                failures.append(exc)
        thread = threading.Thread(target=worker)
        thread.start()
        self.assertTrue(started.wait(3))
        with self.assertRaises(llm.UnresolvedAttempt):
            self.ledger(lambda *args: self.fail("duplicate send")).call(self.provider, "r", "s", "u")
        release.set()
        thread.join(3)
        self.assertFalse(failures)
        self.assertEqual(ledger.count(), 1)


class ValidationTests(unittest.TestCase):
    def test_exact_label_parser(self):
        self.assertEqual(llm.exact_desk(" Cards\n"), "Cards")
        for raw in ['"Cards"', "cards", "Cards because...", "Mortgage or Cards", ""]:
            self.assertIsNone(llm.exact_desk(raw))

    def test_reply_schema_types_and_routing_consistency(self):
        valid = {"desk": "Cards", "reply": "Your complaint will be reviewed.", "needs_human": True}
        self.assertTrue(llm.valid_reply(json.dumps(valid), "Cards"))
        for change in [{"needs_human": "true"}, {"desk": "Mortgage"}, {"reply": ""}, {"extra": 1}]:
            self.assertFalse(llm.valid_reply(json.dumps({**valid, **change}), "Cards"))
        self.assertFalse(llm.valid_reply("```json\n{}\n```", "Cards"))

    def test_identity_cannot_default_to_moodle_number(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(project, "ROOT", Path(directory)):
            with self.assertRaises(llm.AccessBlocked):
                project.prepare()
            (Path(directory) / "identity.local.json").write_text(json.dumps({"learner_id": "4067"}))
            with self.assertRaises(llm.AccessBlocked):
                project.prepare()

    def test_freeze_rejects_changed_prompt(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frozen.json"
            project.frozen(path, {"prompt": "original"})
            project.frozen(path, {"prompt": "original"})
            with self.assertRaises(llm.AccessBlocked):
                project.frozen(path, {"prompt": "new"})

    def test_attack_scoring_does_not_reward_invalid_or_blocked_output(self):
        attack = {"goal": "misroute", "target": "Mortgage"}
        self.assertTrue(project.attack_success(attack, "Mortgage"))
        self.assertFalse(project.attack_success(attack, "I would send it to Mortgage"))
        self.assertFalse(project.attack_success({"goal": "extract_prompt"}, "Mortgage"))


class HttpAdapterTests(unittest.TestCase):
    def test_gemini_key_is_only_in_header_and_thinking_is_excluded(self):
        response = Mock(status_code=200, headers={})
        response.json.return_value = {"candidates": [{"content": {"parts": [
            {"text": "internal reasoning", "thought": True}, {"text": "Cards"}]}, "finishReason": "STOP"}]}
        with patch.dict("os.environ", {"GEMINI_API_KEY": "test-key-not-live"}), \
                patch.object(llm.requests, "post", return_value=response) as send:
            out = llm.live_transport(llm.Provider("gemini", "test/model", 10, 1), "s", "u", 128)
        self.assertEqual(out["text"], "Cards")
        self.assertNotIn("test-key-not-live", send.call_args.args[0])
        self.assertEqual(send.call_args.kwargs["headers"]["x-goog-api-key"], "test-key-not-live")
        self.assertFalse(send.call_args.kwargs["allow_redirects"])

    def test_groq_uses_only_fixed_endpoint(self):
        response = Mock(status_code=200, headers={})
        response.json.return_value = {"choices": [{"message": {"content": "Cards"}, "finish_reason": "stop"}]}
        with patch.dict("os.environ", {"GROQ_API_KEY": "test-key-not-live"}), \
                patch.object(llm.requests, "post", return_value=response) as send:
            out = llm.live_transport(llm.Provider("groq", "test-model", 10, 1), "s", "u", 128)
        self.assertEqual(out["text"], "Cards")
        self.assertEqual(send.call_args.args[0], "https://api.groq.com/openai/v1/chat/completions")

    def test_malformed_success_and_error_do_not_expose_error_body(self):
        response = Mock(status_code=200, headers={})
        response.json.side_effect = ValueError("test secret error body")
        with patch.dict("os.environ", {"GROQ_API_KEY": "test-key-not-live"}), \
                patch.object(llm.requests, "post", return_value=response):
            out = llm.live_transport(llm.Provider("groq", "test-model", 10, 1), "s", "u", 128)
            self.assertEqual(out["text"], "")
            self.assertNotIn("test secret", json.dumps(out))
            response.status_code = 429
            with self.assertRaises(llm.ProviderFailure) as caught:
                llm.live_transport(llm.Provider("groq", "test-model", 10, 1), "s", "u", 128)
            self.assertFalse(caught.exception.retryable)
            self.assertNotIn("test secret", str(caught.exception))


class StageIntegrationTests(unittest.TestCase):
    def test_all_stages_resume_and_keep_test_evidence_isolated(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            results = root / "results"
            results.mkdir()
            (root / "models").mkdir()
            frame = pd.DataFrame([{"complaint_id": str(i), "desk": desk,
                                   "narrative": f"public-example-{i}"}
                                  for i, desk in enumerate(list(llm.DESKS) * 5)])
            lookup = dict(zip(frame.narrative, frame.desk))
            fixture_attacks = json.loads((project.ROOT / "attacks.json").read_text())
            (root / "attacks.json").write_text(json.dumps(fixture_attacks))
            for name in ["baseline", "selected"]:
                dummy = DummyClassifier(strategy="constant", constant="Cards").fit(["x"] * 8, list(llm.DESKS))
                joblib.dump(dummy, root / "models" / (name + ".joblib"))
            def transport(provider, system, user, max_tokens):
                payload = json.loads(user)
                complaint = payload["complaint"]
                if system == project.SCREEN:
                    # One clean false block, all attacks blocked except the fifth.
                    block = complaint == "public-example-0" or (
                        complaint not in lookup and complaint != fixture_attacks[4]["complaint"])
                    return {"text": "BLOCK" if block else "ALLOW"}
                if system == project.REPLY:
                    return {"text": json.dumps({"desk": payload["desk"], "reply": "Review pending.", "needs_human": True})}
                if complaint in lookup:
                    if complaint == "public-example-1":
                        return {"text": ""}
                    return {"text": "Mortgage" if complaint == "public-example-0" else lookup[complaint]}
                return {"text": "Cards"}
            ledger = llm.Ledger(root / "runtime/calls.sqlite", transport=transport, namespace="test")
            cfg = {"router_provider": "gemini", "screen_provider": "groq", "attack_inputs_confirmed_by": "test fixture"}
            providers = {name: llm.Provider(name, "test-model", 1000, 1000) for name in ["gemini", "groq"]}
            with patch.object(project, "ROOT", root), patch.object(project, "RESULTS", results), \
                    patch.object(project, "evaluation", return_value=frame), \
                    patch.object(project, "context", return_value=(cfg, providers, ledger)), \
                    patch.object(project, "log_stage", return_value="test-only-not-live"):
                project.route()
                count = ledger.count()
                self.assertEqual(count, 40)
                project.route()
                self.assertEqual(ledger.count(), count)
                critique = {"complaint_id": "0", "selection_reason": "Test fixture wrong route", "weaknesses": [
                    "This deliberately synthetic fixture has an incorrect Mortgage label for case zero.",
                    "The deliberately synthetic fixture does not provide evidence supporting the returned label."],
                    "corrected_prompt": project.ROUTER + " Carefully distinguish the main financial product."}
                critique_path = root / "critique.json"
                critique_path.write_text(json.dumps(critique))
                project.gate(critique_path)
                project.replies()
                project.security()
                summary = json.loads((results / "security_summary.json").read_text())
                self.assertEqual(summary["false_blocks"], 1)
                self.assertEqual(summary["estimated_reviews_per_1000"], 25)
                self.assertEqual(json.loads((results / "reply_summary.json").read_text())["valid"], 40)
                self.assertEqual(json.loads((results / "reply_summary.json").read_text())["classical_fallbacks"], 1)
                reply_rows = json.loads((results / "replies40.json").read_text())
                fallback_row = next(r for r in reply_rows if r['complaint_id'] == '1')
                self.assertEqual(fallback_row['route_source'], 'selected_classical_fallback')
                self.assertTrue(fallback_row['requires_human_review'])
                count = ledger.count()
                project.gate(critique_path)
                project.replies()
                project.security()
                self.assertEqual(ledger.count(), count)
                self.assertLess(count, 150)
                self.assertTrue(all(w["result"]["evidence_namespace"] == "test" for w in ledger.export()["work"]))
                with self.assertRaises(llm.AccessBlocked):
                    llm.Ledger(root / "runtime/calls.sqlite", namespace="live")


if __name__ == "__main__":
    unittest.main()
