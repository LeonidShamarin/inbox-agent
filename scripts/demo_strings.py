"""Рядки записаних прикладів, які сторінка демо показує: їх має бути перекладено в web/demo/en.json."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CYRILLIC = re.compile("[а-яіїєґ]", re.I)
ARGS = ("query", "title", "assignee", "recipient", "to", "reason", "summary", "description")


def shown_strings(runs: dict) -> list[str]:
    out: dict[str, None] = {}

    def put(value) -> None:
        if isinstance(value, str) and CYRILLIC.search(value):
            out[value] = None

    def walk(node: dict) -> None:
        session = node["session"]
        put(session["request"]["sender"])
        put(session["request"]["text"])
        for step in session["steps"]:
            if step["kind"] == "final":
                put(step["note"])
            if step["kind"] == "tool_result" and step["error"] != "відхилено людиною":
                put(step["error"])
            args = (step["tool"] or {}).get("args", {})
            for key in ARGS:
                put(args.get(key))
            for person in args.get("participants") or []:
                put(person)
            result = step["result"] or {}
            put(result.get("body"))
            for hit in result.get("results") or []:
                put(hit["citation"])
        for child in (node.get("next") or {}).values():
            walk(child)

    for item in runs["items"]:
        walk(item)
    return list(out)


if __name__ == "__main__":
    runs = json.loads((ROOT / "output" / "demo-runs.json").read_text(encoding="utf-8"))
    path = ROOT / "web" / "demo" / "en.json"
    done = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for n, text in enumerate(s for s in shown_strings(runs) if s not in done):
        print(n, json.dumps(text, ensure_ascii=False))
