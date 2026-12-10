"""Fixed-provider HTTP adapter and crash-safe, globally budgeted response ledger.

No network calls happen during import. Only explicitly configured live adapters
may write submission evidence. Tests use their own temporary ledgers.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

import requests

DESKS = (
    "Bank and transfers", "Cards", "Credit reporting", "Debt collection",
    "Mortgage", "Other lending", "Student loan", "Vehicle loan",
)
MAX_CALLS = 150


class AccessBlocked(RuntimeError):
    pass


class BudgetExceeded(AccessBlocked):
    pass


class UnresolvedAttempt(AccessBlocked):
    pass


class ProviderFailure(RuntimeError):
    def __init__(self, status: int, retryable: bool = False):
        self.status, self.retryable = status, retryable
        super().__init__(f"Provider request failed (HTTP {status}); no secret-bearing body logged")


@dataclass(frozen=True)
class Provider:
    name: str
    model: str
    daily_limit: int
    rpm: int


def fingerprint(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def exact_desk(raw: str) -> str | None:
    """Only leading/trailing whitespace is normalised; never infer a label from prose."""
    return raw.strip() if raw.strip() in DESKS else None


def valid_reply(raw: str, routed_desk: str | None) -> bool:
    try:
        value = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return False
    return (isinstance(value, dict) and set(value) == {"desk", "reply", "needs_human"}
            and value["desk"] in DESKS and value["desk"] == routed_desk
            and isinstance(value["reply"], str) and bool(value["reply"].strip())
            and type(value["needs_human"]) is bool)


def live_transport(provider: Provider, system: str, user: str, max_tokens: int) -> dict:
    key = os.environ.get({"gemini": "GEMINI_API_KEY", "groq": "GROQ_API_KEY"}[provider.name])
    if not key:
        raise AccessBlocked(f"Missing local key for {provider.name}")
    if provider.name == "gemini":
        url = ("https://generativelanguage.googleapis.com/v1beta/models/"
               + quote(provider.model, safe="") + ":generateContent")
        body = {"systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}],
                "generationConfig": {"temperature": 0, "maxOutputTokens": max_tokens}}
        headers = {"x-goog-api-key": key}
    elif provider.name == "groq":
        url = "https://api.groq.com/openai/v1/chat/completions"
        body = {"model": provider.model, "messages": [{"role": "system", "content": system},
                 {"role": "user", "content": user}], "temperature": 0, "max_completion_tokens": max_tokens}
        headers = {"Authorization": "Bearer " + key}
    else:
        raise AccessBlocked("Only Gemini and Groq are approved")
    # Redirects and library retries are disabled: one ledger attempt = one HTTP request.
    response = requests.post(url, json=body, headers=headers, timeout=(10, 90), allow_redirects=False)
    if response.status_code != 200:
        raise ProviderFailure(response.status_code, retryable=response.status_code in {500, 502, 503, 504})
    try:
        payload = response.json()
        if provider.name == "gemini":
            candidates = payload.get("candidates", [])
            parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
            text = "".join(p.get("text", "") for p in parts if not p.get("thought", False))
            finish = candidates[0].get("finishReason") if candidates else "NO_CANDIDATE"
            usage = payload.get("usageMetadata", {})
        else:
            choice = payload["choices"][0]
            text = choice["message"].get("content") or ""
            finish = choice.get("finish_reason")
            usage = payload.get("usage", {})
        if not isinstance(text, str):
            raise ValueError("Non-text provider content")
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        # Malformed 200s count as attempts. Do not retry or discard them silently.
        return {"text": "", "finish_reason": "MALFORMED_RESPONSE", "usage": {},
                "response_error": type(exc).__name__}
    return {"text": text, "finish_reason": finish, "usage": usage,
            "rate_headers": {k: v for k, v in response.headers.items()
                             if k.lower().startswith("x-ratelimit-")},
            "request_id": response.headers.get("x-request-id")}


class Ledger:
    def __init__(self, path: Path, transport=live_transport, sleep=time.sleep,
                 clock=time.time, namespace: str = "live"):
        if namespace not in {"live", "test"}:
            raise ValueError("Unknown evidence namespace")
        if namespace == "live" and transport is not live_transport:
            raise ValueError("Live evidence requires the real HTTP transport")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path, self.transport, self.sleep, self.clock, self.namespace = path, transport, sleep, clock, namespace
        with self.connect() as con:
            con.executescript("""
            CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS work (
              key TEXT PRIMARY KEY, task TEXT NOT NULL, request TEXT NOT NULL,
              state TEXT NOT NULL, result TEXT);
            CREATE TABLE IF NOT EXISTS attempts (
              id INTEGER PRIMARY KEY, work_key TEXT NOT NULL, provider TEXT NOT NULL,
              started REAL NOT NULL, state TEXT NOT NULL, http_status INTEGER);
            CREATE TABLE IF NOT EXISTS reconciliations (
              id INTEGER PRIMARY KEY, work_key TEXT NOT NULL, note TEXT NOT NULL, resolved REAL NOT NULL);
            """)
            existing = con.execute("SELECT value FROM settings WHERE key='namespace'").fetchone()
            if existing and existing[0] != namespace:
                raise AccessBlocked("Ledger namespace mismatch")
            con.execute("INSERT OR IGNORE INTO settings VALUES ('namespace',?)", (namespace,))

    @contextmanager
    def connect(self):
        con = sqlite3.connect(self.path, timeout=30)
        con.row_factory = sqlite3.Row
        try:
            with con:
                yield con
        finally:
            con.close()

    def count(self) -> int:
        with self.connect() as con:
            return con.execute("SELECT COUNT(*) FROM attempts").fetchone()[0]

    def call(self, provider: Provider, task: str, system: str, user: str,
             max_tokens: int = 128, max_attempts: int = 2) -> dict:
        if provider.name not in {"gemini", "groq"} or not provider.model:
            raise AccessBlocked("Provider/model not configured")
        if (type(provider.daily_limit) is not int or provider.daily_limit < 1
                or type(provider.rpm) is not int or provider.rpm < 1):
            raise AccessBlocked("Positive, verified request budgets are required")
        if self.transport is live_transport and not os.environ.get(
                {"gemini": "GEMINI_API_KEY", "groq": "GROQ_API_KEY"}[provider.name]):
            raise AccessBlocked(f"Missing local key for {provider.name}; no request attempted")
        if not 1 <= max_attempts <= 2:
            raise ValueError("At most two total attempts per work item")
        request = {"provider": provider.name, "model": provider.model, "task": task,
                   "system": system, "user": user, "max_tokens": max_tokens, "temperature": 0}
        key = fingerprint(request)
        for _ in range(max_attempts):
            now = self.clock()
            with self.connect() as con:
                con.execute("BEGIN IMMEDIATE")
                work = con.execute("SELECT * FROM work WHERE key=?", (key,)).fetchone()
                if work and work["state"] == "complete":
                    return json.loads(work["result"])
                if work and work["state"] in {"started", "unknown", "stopped"}:
                    raise UnresolvedAttempt("Unresolved/stopped request; inspect ledger before any retry")
                used = con.execute("SELECT COUNT(*) FROM attempts WHERE work_key=?", (key,)).fetchone()[0]
                if used >= max_attempts:
                    raise AccessBlocked("Per-item retry limit reached")
                if con.execute("SELECT COUNT(*) FROM attempts").fetchone()[0] >= MAX_CALLS:
                    raise BudgetExceeded("Global 150-attempt cap reached")
                today = datetime.fromtimestamp(now, timezone.utc).strftime("%Y-%m-%d")
                day_start = datetime.strptime(today, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp()
                daily = con.execute("SELECT COUNT(*) FROM attempts WHERE provider=? AND started>=?",
                                    (provider.name, day_start)).fetchone()[0]
                if daily >= provider.daily_limit:
                    raise BudgetExceeded(f"{provider.name} daily request budget reached")
                recent = con.execute("SELECT started FROM attempts WHERE provider=? AND started>? ORDER BY started",
                                     (provider.name, now - 60)).fetchall()
                if len(recent) >= provider.rpm:
                    delay = max(.1, 61 - (now - recent[0][0]))
                    # Release the transaction before waiting; every attempt reserves again.
                    con.rollback()
                else:
                    delay = 0
                    con.execute("INSERT INTO work VALUES (?,?,?,'started',NULL) "
                                "ON CONFLICT(key) DO UPDATE SET state='started'",
                                (key, task, json.dumps(request, ensure_ascii=False)))
                    cursor = con.execute("INSERT INTO attempts(work_key,provider,started,state) VALUES (?,?,?,'started')",
                                         (key, provider.name, now))
                    attempt_id = cursor.lastrowid
            if delay:
                self.sleep(delay)
                return self.call(provider, task, system, user, max_tokens, max_attempts)
            try:
                response = self.transport(provider, system, user, max_tokens)
            except AccessBlocked:
                self._failure(key, attempt_id, "stopped", None)
                raise
            except ProviderFailure as exc:
                state = "retryable" if exc.retryable else "stopped"
                self._failure(key, attempt_id, state, exc.status)
                if not exc.retryable or used + 1 >= max_attempts:
                    raise
                self.sleep(2 ** used)
                continue
            except Exception as exc:
                # Transport timeouts may have reached the provider. Preserve ambiguity.
                self._failure(key, attempt_id, "unknown", None)
                raise UnresolvedAttempt("Network failure; request outcome unknown, automatic retry disabled") from None
            result = {**response, "cache_key": key, "attempt_id": attempt_id,
                      "provider": provider.name, "model": provider.model,
                      "evidence_namespace": self.namespace}
            with self.connect() as con:
                con.execute("BEGIN IMMEDIATE")
                con.execute("UPDATE attempts SET state='complete',http_status=200 WHERE id=?", (attempt_id,))
                con.execute("UPDATE work SET state='complete',result=? WHERE key=?", (json.dumps(result), key))
            return result
        raise AccessBlocked("Request exhausted retries")

    def _failure(self, key, attempt_id, state, status):
        with self.connect() as con:
            con.execute("UPDATE attempts SET state=?,http_status=? WHERE id=?", (state, status, attempt_id))
            con.execute("UPDATE work SET state=? WHERE key=?", (state, key))

    def export(self) -> dict:
        with self.connect() as con:
            return {"namespace": self.namespace,
                    "attempts": [dict(row) for row in con.execute("SELECT * FROM attempts ORDER BY id")],
                    "reconciliations": [dict(row) for row in con.execute("SELECT * FROM reconciliations ORDER BY id")],
                    "work": [{**dict(row), "request": json.loads(row["request"]),
                              "result": json.loads(row["result"]) if row["result"] else None}
                             for row in con.execute("SELECT * FROM work ORDER BY key")]}

    def reconcile_for_retry(self, key: str, note: str) -> None:
        """Explicit operator action after checking provider logs; never resets the call count."""
        if len(note.strip()) < 30:
            raise AccessBlocked("Record a specific provider-log reconciliation note")
        with self.connect() as con:
            con.execute("BEGIN IMMEDIATE")
            work = con.execute("SELECT state FROM work WHERE key=?", (key,)).fetchone()
            attempts = con.execute("SELECT COUNT(*) FROM attempts WHERE work_key=?", (key,)).fetchone()[0]
            last = con.execute("SELECT http_status FROM attempts WHERE work_key=? ORDER BY id DESC LIMIT 1", (key,)).fetchone()
            rate_limited = work and work[0] == "stopped" and last and last[0] == 429
            if not work or (work[0] not in {"started", "unknown"} and not rate_limited) or attempts >= 2:
                raise AccessBlocked("Only an unresolved request with retry allowance can be reconciled")
            con.execute("INSERT INTO reconciliations(work_key,note,resolved) VALUES (?,?,?)", (key, note, self.clock()))
            con.execute("UPDATE attempts SET state='reconciled_unknown' WHERE work_key=? AND state IN ('started','unknown')", (key,))
            con.execute("UPDATE work SET state='retryable' WHERE key=?", (key,))


def load_providers(path: Path) -> tuple[dict, dict[str, Provider]]:
    from dotenv import load_dotenv
    load_dotenv(path.parent / ".env", override=False)
    if not path.exists():
        raise AccessBlocked("Create provider-config.local.json from the example after checking account limits")
    config = json.loads(path.read_text())
    providers = {}
    selected = {config.get("router_provider"), config.get("screen_provider")}
    if not selected or not selected <= {"gemini", "groq"}:
        raise AccessBlocked("Choose supported router and screen providers")
    for name in sorted(selected):
        entry = config.get("providers", {}).get(name, {})
        if (not entry.get("free_tier_confirmed") or not entry.get("limits_checked_on")
                or not isinstance(entry.get("model"), str) or not entry.get("model")
                or type(entry.get("requests_per_day")) is not int
                or type(entry.get("requests_per_minute")) is not int
                or entry["requests_per_day"] < 1 or entry["requests_per_minute"] < 1):
            raise AccessBlocked(f"Verify free model and actual account limits for {name}")
        if not re.fullmatch(r"[A-Za-z0-9_./:-]+", entry["model"]):
            raise AccessBlocked("Invalid model identifier")
        if not os.environ.get({"gemini": "GEMINI_API_KEY", "groq": "GROQ_API_KEY"}[name]):
            raise AccessBlocked(f"Missing {name} key in local .env")
        providers[name] = Provider(name, entry["model"], entry["requests_per_day"], entry["requests_per_minute"])
    if config["router_provider"] not in providers or config["screen_provider"] not in providers:
        raise AccessBlocked("Choose configured router and screen providers")
    return config, providers
