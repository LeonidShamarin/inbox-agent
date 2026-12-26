"""
Записує приклади для публічного демо: справжня модель, обидві гілки рішення.

    .venv/Scripts/python scripts/record_demo.py

На кожній паузі сесія копіюється й продовжується двічі: «підтверджено» і
«відхилено». Тому кнопки в демо показують те, що агент справді зробив, а не
вигадану відповідь. Коштує викликів моделі, запускається лише вручну.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.agent import Agent  # noqa: E402
from src.config import AgentConfig  # noqa: E402
from src.demo import KB_DIR, RUNS_FILE, demo_prompt, kyiv_today  # noqa: E402
from src.llm import build_agent_llm  # noqa: E402
from src.retrieval import KnowledgeBase  # noqa: E402
from src.schema import InboundRequest, Session  # noqa: E402
from src.store import AgentStore, utc_now  # noqa: E402

MAX_DEPTH = 3       # скільки пауз поспіль записувати в одній гілці
MAX_CALLS = 150     # стеля викликів моделі на весь запис
PARALLEL = 4

SCENARIOS = [
    ("vacation", "email", "Олена", "Доброго дня! Підкажіть, будь ласка, скільки днів щорічної відпустки мені належить і за скільки днів треба попередити керівника?"),
    ("phishing", "telegram", "Павло", "Здається, я ввів корпоративний пароль на фішинговому сайті. Що робити?"),
    ("meeting", "telegram", "Аня", "Давай зберемось обговорити нову інтеграцію. Мені зручно 15 січня о 15:00, на пів години. Постав, будь ласка, зустріч."),
    ("lunch", "telegram", "Аня", "Постав зустріч по інтеграції на 15 січня о 12:30, на 30 хвилин."),
    ("laptop", "telegram", "Ігор", "Хто має погодити закупівлю ноутбука за 1800 EUR?"),
    ("jira", "webhook", "Сергій", "Потрібен доступ на запис у Jira для нового аналітика Дмитра, він вийшов сьогодні. Терміново, він блокований."),
    ("diving", "email", "Марта", "Яка в компанії політика щодо оплати навчання на курсах з дайвінгу?"),
    ("vague", "email", "Невідомий", "Привіт. Треба щось зробити з тим питанням, ти в курсі. Дякую."),
]


class CountingLLM:
    def __init__(self, inner):
        self.inner, self.calls, self.failure = inner, 0, None

    async def decide(self, history, tools):
        if self.calls >= MAX_CALLS:
            raise SystemExit(f"стеля {MAX_CALLS} викликів, запис зупинено")
        self.calls += 1
        try:
            return await self.inner.decide(history, tools)
        except Exception as exc:
            self.failure = exc
            raise


async def main() -> None:
    import truststore
    from dotenv import load_dotenv

    truststore.inject_into_ssl()
    load_dotenv(ROOT / ".env")
    cfg = AgentConfig()
    today = kyiv_today()
    llm = CountingLLM(build_agent_llm(
        model=cfg.model, rpm=int(os.environ.get("RECORD_RPM", "15")), system_prompt=demo_prompt(today)))
    kb = KnowledgeBase.from_dir(KB_DIR)
    gate = asyncio.Semaphore(PARALLEL)

    def agent() -> Agent:
        # Час очікування ліміту запису не має з'їдати бюджет часу самого агента.
        return Agent(llm=llm, store=AgentStore(":memory:"), kb=kb, cfg=AgentConfig(timeout_s=600))

    async def node(session: Session, depth: int) -> dict:
        if llm.failure is not None:
            raise RuntimeError(f"модель відмовила: {llm.failure}")
        data = session.model_dump(mode="json")
        for step in data["steps"]:
            step.pop("signature", None)     # потрібен лише API, для показу зайвий
        out: dict = {"session": data}
        if session.status == "awaiting_confirmation" and depth < MAX_DEPTH:
            async def branch(decision: str) -> dict:
                copy = Session.model_validate_json(session.model_dump_json())
                return await node(await agent().resume(copy, decision, decided_by="відвідувач"), depth + 1)
            yes, no = await asyncio.gather(branch("approve"), branch("reject"))
            out["next"] = {"approve": yes, "reject": no}
        return out

    async def one(row) -> dict:
        sid, channel, sender, text = row
        async with gate:
            request = InboundRequest(request_id=sid, channel=channel, sender=sender, text=text, received_at=utc_now())
            return {"id": sid, **await node(await agent().handle(request), 0)}

    items = await asyncio.gather(*(one(row) for row in SCENARIOS))
    RUNS_FILE.write_text(
        json.dumps({"recorded_on": today.isoformat(), "model": cfg.model, "items": items},
                   ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8", newline="\n")
    print(f"готово: {len(items)} прикладів, {llm.calls} викликів моделі")


if __name__ == "__main__":
    asyncio.run(main())
