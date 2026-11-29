"""Show calls.jsonl: recent calls, outcomes, tokens and price per model. Makes no API calls.

Run:  uv run show.py          (last 10 calls + summary)
      uv run show.py 30       (last 30 calls)
      uv run show.py all      (every call)
"""

import json
import sys
from collections import Counter, defaultdict

import kino


def tokens(row: dict, key: str) -> int:
    return (row.get("usage") or {}).get(key, 0) or 0


def main() -> int:
    if not kino.LOG.exists():
        print(f"Журнал {kino.LOG.name} пуст: ещё не было ни одного вызова.")
        return 0
    rows = [json.loads(line) for line in kino.LOG.read_text(encoding="utf-8").splitlines() if line.strip()]

    arg = sys.argv[1] if len(sys.argv) > 1 else "10"
    recent = rows if arg == "all" else rows[-int(arg):]
    print(f"{'время':19} {'модель':12} {'исход':13} {'вход':>6} {'выход':>6} {'сек':>6} {'$':>9}  запрос")
    for r in recent:
        query = (r.get("request") or {}).get("query", "") if isinstance(r.get("request"), dict) else ""
        print(f"{r.get('time', ''):19} {r['model'][:12]:12} {r['outcome'][:13]:13} "
              f"{tokens(r, 'prompt_tokens'):>6} {tokens(r, 'completion_tokens'):>6} "
              f"{r.get('seconds', 0):>6.1f} {kino.cost(r['model'], r.get('usage')):>9.5f}  {query[:40]}")

    print(f"\nИтог по журналу, вызовов: {len(rows)}")
    by_model = defaultdict(list)
    for r in rows:
        by_model[r["model"]].append(r)
    for model, items in by_model.items():
        outcomes = Counter(r["outcome"] for r in items)
        usd = sum(kino.cost(model, r.get("usage")) for r in items)  # recomputed with current PRICE
        prompt = sum(tokens(r, "prompt_tokens") for r in items)
        completion = sum(tokens(r, "completion_tokens") for r in items)
        cached = sum(((r.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
                     for r in items)
        seconds = sum(r.get("seconds", 0) for r in items) / len(items)
        priced = [r for r in items if r.get("usage")]
        per_call = usd / len(priced) if priced else 0
        print(f"\n{model}, вызовов: {len(items)}")
        print("  исходы: " + ", ".join(f"{k} {v}" for k, v in outcomes.most_common()))
        print(f"  токены: вход {prompt} (из кэша {cached}), выход {completion}")
        print(f"  цена: всего ${usd:.4f}, в среднем ${per_call:.5f} за вызов, "
              f"${per_call * 10_000:.2f} за 10 000 вызовов; в среднем {seconds:.1f} с")
    return 0


if __name__ == "__main__":
    sys.exit(main())
