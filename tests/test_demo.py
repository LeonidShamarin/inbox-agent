"""Публічне демо: записані гілки, підписаний стан, ліміти, жодного виклику моделі без кнопки."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from scripts.demo_strings import shown_strings
from src.config import AgentConfig
from src.demo import RUNS_FILE, WEB_DIR, RunLimiter, create_demo_app, demo_prompt
from src.llm import DailyQuotaExceeded
from src.tools import IRREVERSIBLE
from tests.conftest import LoopingLLM, ScriptedLLM, call, say

SECRET = b"test"
ASK = dict(template="acknowledge")


def make(script=None, per_hour=100, per_day=100, llm=None, **kw):
    llm = llm or ScriptedLLM(script)
    app = create_demo_app(llm=llm, limiter=RunLimiter(per_hour, per_day), cfg=AgentConfig(),
                          secret=SECRET, **kw)
    return TestClient(app), llm


def run(http, text="Питання", ip="1.1.1.1", **kw):
    return http.post("/api/run", json={"text": text, **kw}, headers={"x-real-ip": ip})


def decide(http, paused, decision="approve", **over):
    body = {"state": paused["state"], "sig": paused["sig"], "decision": decision, **over}
    return http.post("/api/decide", json=body)


def walk(node):
    yield node
    for child in (node.get("next") or {}).values():
        yield from walk(child)


# --- записані приклади -----------------------------------------------------

def test_recorded_runs_have_both_branches_and_never_act_without_a_person():
    items = json.loads(RUNS_FILE.read_text(encoding="utf-8"))["items"]
    assert len(items) == 8
    assert sum(i["session"]["status"] == "awaiting_confirmation" for i in items) == 5
    for item in items:
        for node in walk(item):
            session = node["session"]
            waiting = session["status"] == "awaiting_confirmation"
            assert waiting or session["status"] == "done"
            assert set(node.get("next") or {}) == ({"approve", "reject"} if waiting else set())
            approved = [s["tool"] for s in session["steps"] if s.get("decision") == "approve"]
            for step in session["steps"]:
                assert "signature" not in step
                if step["kind"] == "tool_result" and not step["error"] and step["tool"]["name"] in IRREVERSIBLE:
                    assert step["tool"] in approved


def test_every_shown_string_has_a_translation():
    english = json.loads((WEB_DIR / "en.json").read_text(encoding="utf-8"))
    shown = shown_strings(json.loads(RUNS_FILE.read_text(encoding="utf-8")))
    assert [s for s in shown if not english.get(s)] == []
    assert set(english) == set(shown), "зайві переклади від старого запису"


def test_opening_the_page_and_examples_never_calls_the_model():
    http, llm = make()
    assert http.get("/").status_code == 200
    assert len(http.get("/api/runs").json()["items"]) == 8
    assert http.get("/en.json").status_code == 200
    assert http.get("/health").json()["samples"] == 8
    assert llm.calls == []


# --- живий запуск ----------------------------------------------------------

def test_run_pauses_and_approval_finishes_it():
    http, _ = make([call("reply_with_template", **ASK), say("Готово.")])
    paused = run(http, sender="Ірина").json()
    assert paused["session"]["status"] == "awaiting_confirmation"

    done = decide(http, paused).json()["session"]
    assert done["status"] == "done" and done["final_answer"] == "Готово."
    results = [s["result"] for s in done["steps"] if s["kind"] == "tool_result"]
    assert results[-1]["sent"] is True and results[-1]["recipient"] == "Ірина"


def test_rejection_does_not_perform_the_action():
    http, _ = make([call("reply_with_template", **ASK), call("escalate_to_human", reason="відмова")])
    done = decide(http, run(http).json(), "reject").json()["session"]
    assert not any((s["result"] or {}).get("sent") for s in done["steps"])
    assert done["steps"][-1]["result"]["escalated"] is True


def test_budget_survives_the_trip_through_the_browser():
    http, _ = make([call("reply_with_template", **ASK), say("Готово.")])
    paused = run(http).json()
    assert paused["session"]["budget"]["steps"] == 1
    assert decide(http, paused).json()["session"]["budget"]["steps"] == 2


def test_looping_model_is_stopped():
    http, llm = make(llm=LoopingLLM())
    session = run(http).json()["session"]
    assert session["status"] == "aborted" and llm.count <= AgentConfig().max_steps


def test_state_changed_in_the_browser_is_refused():
    http, llm = make([call("reply_with_template", **ASK)])
    paused = run(http).json()
    before = len(llm.calls)
    cheaper = json.loads(paused["state"])
    cheaper["budget"]["steps"] = 0
    assert decide(http, paused, state=json.dumps(cheaper)).status_code == 403
    assert decide(http, paused, sig="0" * 64).status_code == 403
    assert decide(http, paused, sig="ї").status_code == 403
    assert len(llm.calls) == before


def test_finished_and_old_sessions_are_refused(monkeypatch):
    http, _ = make([call("reply_with_template", **ASK), say("Готово.")])
    paused = run(http).json()
    finished = decide(http, paused).json()
    assert decide(http, finished).status_code == 409

    http, _ = make([call("reply_with_template", **ASK)])
    old = (datetime.now(timezone.utc) - timedelta(hours=25)).isoformat(timespec="seconds")
    monkeypatch.setattr("src.store.utc_now", lambda: old)
    assert decide(http, run(http).json()).json()["detail"] == "state_expired"


@pytest.mark.parametrize("body,status", [
    ({"text": "   "}, 400), ({"text": "а" * 1001}, 422), ({"text": "ок", "sender": "а" * 61}, 422), ({}, 422),
])
def test_bad_input_does_not_reach_the_model_or_the_limit(body, status):
    http, llm = make(per_hour=1)
    assert http.post("/api/run", json=body).status_code == status
    assert llm.calls == []
    assert run(http).status_code == 200


# --- ліміти і збої ---------------------------------------------------------

def test_limits_per_address_and_per_day():
    http, _ = make(per_hour=2, per_day=3)
    assert [run(http).status_code for _ in range(3)] == [200, 200, 429]
    assert run(http, ip="2.2.2.2").status_code == 200
    assert run(http, ip="3.3.3.3").json()["detail"] == "demo_day_limit"


def test_decisions_count_towards_the_limit():
    http, _ = make([call("reply_with_template", **ASK)], per_hour=1)
    paused = run(http, ip="testclient").json()
    assert decide(http, paused).json()["detail"] == "demo_hour_limit"


def test_limiter_forgets_after_an_hour_and_keeps_memory_bounded():
    now = [0.0]
    limiter = RunLimiter(1, 10_000, clock=lambda: now[0])
    assert limiter.check("a") is None and limiter.check("a") == "demo_hour_limit"
    now[0] = 3601
    assert limiter.check("a") is None
    for n in range(limiter.MAX_ADDRESSES + 50):
        limiter.check(str(n))
    assert len(limiter._by_address) == limiter.MAX_ADDRESSES


@pytest.mark.parametrize("error,status,code", [
    (DailyQuotaExceeded("денна квота вичерпана"), 429, "model_quota"),
    (RuntimeError("secret-internal-detail"), 502, "model_failed"),
])
def test_model_failure_gives_a_code_without_details(error, status, code):
    http, _ = make([error])
    res = run(http)
    assert (res.status_code, res.json()) == (status, {"detail": code})


def test_slow_model_times_out():
    import asyncio

    class Slow:
        async def decide(self, history, tools):
            await asyncio.sleep(5)

    http, _ = make(llm=Slow(), timeout_s=0.05)
    assert run(http).json()["detail"] == "model_timeout"


def test_without_a_key_examples_work_and_live_runs_are_off(monkeypatch):
    for name in ("GEMINI_API_KEY", "GEMINI_API_KEY_2", "GEMINI_API_KEY_3"):
        monkeypatch.delenv(name, raising=False)
    http = TestClient(create_demo_app())
    assert http.get("/health").json()["agent_enabled"] is False
    assert len(http.get("/api/runs").json()["items"]) == 8
    assert run(http).json()["detail"] == "agent_off"


def test_prompt_knows_the_date():
    assert "2026-12-26, субота" in demo_prompt(date(2026, 12, 26))
