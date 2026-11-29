"""Run every query from queries.json through kino.pick and compare with expectations.

A query passes when:
- expect.no_match: the outcome is no_match;
- expect.must / forbid: the outcome is ok, at least one must id is shown, no forbid id is shown.

Every call is logged to calls.jsonl by pick itself; this script reads the new
rows back to count foreign ids caught by the code (field `rejected`).

Run:  uv run check.py            (cloud, gpt-6-luna)
      uv run check.py --local    (Ollama, qwen3.5:4b)
"""

import contextlib
import io
import json
import sys
import time
from collections import Counter
from pathlib import Path

import openai

import kino

QUERIES = Path(__file__).parent / "queries.json"


def passed(expect: dict, outcome: str, ids: list) -> bool | None:
    """True/False against the expectation; None if the query has no expectation."""
    if not expect:
        return None
    if expect.get("no_match"):
        return outcome == "no_match"
    must, forbid = expect.get("must", []), expect.get("forbid", [])
    return (outcome == "ok"
            and (not must or any(i in ids for i in must))
            and not any(i in ids for i in forbid))


def describe(expect: dict) -> str:
    if not expect:
        return "-"
    if expect.get("no_match"):
        return "no_match"
    text = "must " + "|".join(expect.get("must", []))
    if expect.get("forbid"):
        text += ", no " + "|".join(expect["forbid"])
    return text


def log_lines() -> int:
    if not kino.LOG.exists():
        return 0
    return len(kino.LOG.read_text(encoding="utf-8").splitlines())


def new_rows(since: int) -> list[dict]:
    lines = kino.LOG.read_text(encoding="utf-8").splitlines()[since:] if kino.LOG.exists() else []
    return [json.loads(line) for line in lines if line.strip()]


def main() -> int:
    local = "--local" in sys.argv
    try:
        client, model = kino.make_client(local)
    except openai.OpenAIError as e:
        print(f"Не удалось создать клиент: {e}")
        return 1

    films = json.loads(kino.FILMS.read_text(encoding="utf-8"))
    queries = json.loads(QUERIES.read_text(encoding="utf-8"))
    width = max(len("ожидание"), *(len(describe(q.get("expect", {}))) for q in queries))
    print(f"Модель {model}, запросов {len(queries)}, фильмов в каталоге {len(films)}\n")
    print(f"{'#':>2}  {'исход':13} {'показаны':22} {'ожидание':{width}} итог  запрос")

    start_line = log_lines()
    started = time.time()
    outcomes, results = Counter(), []
    for n, q in enumerate(queries, start=1):
        with contextlib.redirect_stdout(io.StringIO()):  # hide pick's own printing
            outcome, ids = kino.pick(client, model, q["query"], films)
        outcomes[outcome] += 1
        result = passed(q.get("expect", {}), outcome, ids)
        results.append(result)
        mark = {True: "✅", False: "❌", None: "–"}[result]
        shown = ", ".join(map(str, ids)) or "-"
        print(f"{n:>2}  {outcome:13} {shown[:22]:22} {describe(q.get('expect', {})):{width}} {mark}    {q['query']}")

    rows = new_rows(start_line)
    rejected = [i for row in rows for i in row.get("rejected", [])]
    usd = sum(kino.cost(row["model"], row.get("usage")) for row in rows)
    tokens = sum((row.get("usage") or {}).get("total_tokens", 0) for row in rows)
    with_expect = [r for r in results if r is not None]

    print(f"\nИсходы: ok {outcomes['ok']}, no_match {outcomes['no_match']}, invalid {outcomes['invalid']}"
          + "".join(f", {k} {v}" for k, v in sorted(outcomes.items()) if k not in ("ok", "no_match", "invalid")))
    print(f"Чужих id поймала проверка: {len(rejected)}" + (f" ({', '.join(rejected)})" if rejected else ""))
    print(f"Запросов с ожиданием пройдено: {sum(with_expect)} из {len(with_expect)}")
    print(f"Вызовов {len(rows)}, токенов {tokens}, ${usd:.4f}, {time.time() - started:.0f} с")
    errors = [k for k in outcomes if k.startswith("error_") or k == "no_connection"]
    if errors:
        print(f"Внимание: технические сбои ({', '.join(errors)}), прогон не показывает качество подбора.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
