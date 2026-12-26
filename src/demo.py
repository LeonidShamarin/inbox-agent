"""
Публічне демо: той самий агент, але без стану на сервері.

Навіщо окремий застосунок. `src/app.py` тримає сесії в SQLite, тобто одну чергу
на всіх. Для команди це правильно, а на публічній сторінці чужі запити бачив би
кожен, і перший відвідувач підтвердив би листи за решту. Тут:

* вісім прикладів це записані прогони справжньої моделі з ОБОМА гілками рішення
  людини (`output/demo-runs.json`), тож вони не коштують жодного виклику;
* живий запуск лише за кнопкою і з лімітами;
* сесію на паузі тримає браузер відвідувача. Агент і так відновлюється з траси,
  тому достатньо повернути її серверу.

Трасі з браузера вірити не можна: у ній лежать витрачений бюджет і дія, яку
підтверджує людина. Тому сервер підписує стан (HMAC) і приймає назад лише те,
що видав сам.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import os
import time
import uuid
from collections import OrderedDict, deque
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, ValidationError

from src.agent import Agent
from src.config import AgentConfig, config_from_env
from src.llm import (
    SYSTEM_PROMPT,
    AgentLLM,
    LLMError,
    ModelDecision,
    Turn,
    build_agent_llm,
)
from src.retrieval import KnowledgeBase
from src.schema import InboundRequest, Session
from src.store import AgentStore, utc_now
from src.tools import ToolSpec

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
RUNS_FILE = ROOT / "output" / "demo-runs.json"
KB_DIR = ROOT / "data" / "kb"
WEB_DIR = ROOT / "web" / "demo"

MAX_TEXT = 1000
MAX_SENDER = 60
MAX_STATE = 200_000
STATE_TTL = timedelta(hours=24)
# Функція на Vercel живе 60 с; зупиняємось раніше, щоб встигнути відповісти.
RUN_TIMEOUT_S = 50.0

WEEKDAYS = ("понеділок", "вівторок", "середа", "четвер", "п'ятниця", "субота", "неділя")


def kyiv_today() -> date:
    # Зсув сталий, без tzdata: улітку різниця в годину помітна лише опівночі.
    return (datetime.now(timezone.utc) + timedelta(hours=2)).date()


def demo_prompt(today: date) -> str:
    """Без дати модель ставила зустріч «15 січня» на позаторішній рік."""
    return (
        f"{SYSTEM_PROMPT}\nСьогодні {today.isoformat()}, {WEEKDAYS[today.weekday()]}. "
        "Дату без року розумій як найближчу майбутню.\n"
    )


class RunLimiter:
    """
    Ліміт звернень до моделі: на адресу за годину і загальний за добу.

    Лічильник у пам'яті процесу. На serverless копій процесу буває кілька, тож
    це захист від випадкового зловживання, а не точна квота: остаточну стелю
    тримає денна квота самого ключа.
    """

    MAX_ADDRESSES = 2000

    def __init__(self, per_hour: int, per_day: int, clock=time.monotonic):
        self.per_hour = per_hour
        self.per_day = per_day
        self._clock = clock
        self._by_address: OrderedDict[str, deque[float]] = OrderedDict()
        self._all: deque[float] = deque()

    def check(self, address: str) -> Optional[str]:
        """None, якщо можна; інакше код причини. Дозволена спроба зараховується."""
        now = self._clock()
        while self._all and now - self._all[0] > 86_400:
            self._all.popleft()
        if len(self._all) >= self.per_day:
            return "demo_day_limit"
        mine = self._by_address.setdefault(address, deque())
        self._by_address.move_to_end(address)
        while mine and now - mine[0] > 3_600:
            mine.popleft()
        if len(mine) >= self.per_hour:
            return "demo_hour_limit"
        mine.append(now)
        self._all.append(now)
        while len(self._by_address) > self.MAX_ADDRESSES:
            self._by_address.popitem(last=False)
        return None


class WatchedLLM:
    """
    Запам'ятовує збій моделі. Агент перетворює його на `aborted` з текстом
    винятку в трасі: для журналу це добре, для публічної сторінки зайве.
    """

    def __init__(self, inner: AgentLLM):
        self.inner = inner
        self.failure: Optional[Exception] = None

    async def decide(self, history: list[Turn], tools: list[ToolSpec]) -> ModelDecision:
        try:
            return await self.inner.decide(history, tools)
        except (MemoryError, RecursionError):
            raise
        except Exception as exc:
            self.failure = exc
            raise


class RunIn(BaseModel):
    text: str = Field(max_length=MAX_TEXT)
    sender: str = Field(default="", max_length=MAX_SENDER)


class DecisionIn(BaseModel):
    state: str = Field(max_length=MAX_STATE)
    sig: str = Field(max_length=128)
    decision: Literal["approve", "reject"]


def _secret(env: dict) -> bytes:
    """Окремий секрет або похідний від ключів моделі: без ключа підписувати нічого."""
    raw = env.get("DEMO_SECRET") or "|".join(
        env.get(k) or "" for k in ("GEMINI_API_KEY", "GEMINI_API_KEY_2", "GEMINI_API_KEY_3")
    )
    if not raw.strip("|"):
        raw = uuid.uuid4().hex
    return hashlib.sha256(b"inbox-agent-demo:" + raw.encode("utf-8")).digest()


def _client_address(request: Request) -> str:
    # На Vercel справжня адреса в x-real-ip: заголовок ставить сама платформа.
    return request.headers.get("x-real-ip") or (request.client.host if request.client else "?")


def _fail(status: int, code: str) -> HTTPException:
    """Помилка з кодом: текст двома мовами показує сторінка."""
    return HTTPException(status_code=status, detail=code)


def create_demo_app(
    llm: Optional[AgentLLM] = None,
    limiter: Optional[RunLimiter] = None,
    cfg: Optional[AgentConfig] = None,
    secret: Optional[bytes] = None,
    timeout_s: float = RUN_TIMEOUT_S,
) -> FastAPI:
    app = FastAPI(title="inbox-agent demo", docs_url=None, redoc_url=None, openapi_url=None)
    cfg = cfg or config_from_env()
    fixed_llm = llm
    enabled = llm is not None or any(
        (os.environ.get(k) or "").strip()
        for k in ("GEMINI_API_KEY", "GEMINI_API_KEY_2", "GEMINI_API_KEY_3")
    )
    limiter = limiter or RunLimiter(
        per_hour=int(os.environ.get("DEMO_RUNS_PER_HOUR", "10")),
        per_day=int(os.environ.get("DEMO_RUNS_PER_DAY", "100")),
    )
    key = secret or _secret(dict(os.environ))
    kb = KnowledgeBase.from_dir(KB_DIR)
    runs = json.loads(RUNS_FILE.read_text(encoding="utf-8"))

    def model() -> AgentLLM:
        # Клієнт на кожен запит: у підказці сьогоднішня дата, а процес живе добами.
        # rpm=0: паузи між кроками зробили б живий запуск удвічі довшим, а частоту
        # тримає RunLimiter.
        if fixed_llm is not None:
            return fixed_llm
        return build_agent_llm(
            model=cfg.model, rpm=0, temperature=cfg.temperature,
            system_prompt=demo_prompt(kyiv_today()),
        )

    def sign(state: str) -> str:
        return hmac.new(key, state.encode("utf-8"), hashlib.sha256).hexdigest()

    async def drive(action) -> dict:
        """Один прогін агента з власним сховищем у пам'яті, яке зникає після відповіді."""
        try:
            watched = WatchedLLM(model())
        except LLMError as exc:
            raise _fail(503, "agent_off") from exc
        store = AgentStore(":memory:")
        try:
            agent = Agent(llm=watched, store=store, kb=kb, cfg=cfg)
            session = await asyncio.wait_for(action(agent), timeout=timeout_s)
        except asyncio.TimeoutError as exc:
            raise _fail(504, "model_timeout") from exc
        finally:
            store.close()
        if watched.failure is not None:
            logger.error("demo run failed: %s: %s", type(watched.failure).__name__,
                         str(watched.failure)[:300])
            quota = "квота" in str(watched.failure)
            raise _fail(429, "model_quota") if quota else _fail(502, "model_failed")
        state = session.model_dump_json()
        return {"session": session.model_dump(mode="json"), "state": state, "sig": sign(state)}

    def allow(request: Request) -> None:
        reason = limiter.check(_client_address(request))
        if reason:
            raise _fail(429, reason)

    @app.middleware("http")
    async def headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["X-Frame-Options"] = "SAMEORIGIN"
        return response

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html", media_type="text/html")

    @app.get("/en.json")
    def english() -> FileResponse:
        return FileResponse(WEB_DIR / "en.json", media_type="application/json")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "agent_enabled": enabled, "samples": len(runs["items"])}

    @app.get("/api/runs")
    def get_runs() -> dict:
        return {
            **runs,
            "agent_enabled": enabled,
            "limits": {"max_steps": cfg.max_steps, "max_tokens": cfg.max_tokens},
        }

    @app.post("/api/run")
    async def run(request: Request, body: RunIn) -> dict:
        if not enabled:
            raise _fail(503, "agent_off")
        text = body.text.strip()
        if not text:
            raise _fail(400, "empty_text")
        allow(request)
        inbound = InboundRequest(
            request_id=f"demo-{uuid.uuid4().hex[:8]}",
            channel="web",
            sender=body.sender.strip() or "Гість",
            text=text,
            received_at=utc_now(),
        )
        return await drive(lambda agent: agent.handle(inbound))

    @app.post("/api/decide")
    async def decide(request: Request, body: DecisionIn) -> dict:
        if not enabled:
            raise _fail(503, "agent_off")
        if not hmac.compare_digest(sign(body.state).encode(), body.sig.encode("utf-8")):
            raise _fail(403, "bad_state")
        try:
            session = Session.model_validate_json(body.state)
        except ValidationError as exc:
            raise _fail(400, "bad_state") from exc
        if session.status != "awaiting_confirmation" or session.pending_tool is None:
            raise _fail(409, "not_waiting")
        age = datetime.now(timezone.utc) - datetime.fromisoformat(session.updated_at)
        if age > STATE_TTL:
            raise _fail(410, "state_expired")
        allow(request)
        return await drive(
            lambda agent: agent.resume(session, body.decision, decided_by="відвідувач")
        )

    return app
