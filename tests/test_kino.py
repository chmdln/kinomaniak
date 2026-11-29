"""Tests for kino.pick with a fake client: no API calls, no network.

Required by the handout: foreign id, repeat, no_match. The others mirror the
autograder's checks so problems show up locally first.
"""

import json
import os
import re
import subprocess
import sys
import typing
from pathlib import Path

import pytest

import kino
from conftest import (FAKE_MODEL, FakeClient, Refusal, answer, connection_error,
                      length_error, status_error)

QUERY = "фильм для теста"


def titles_in(out: str, films: list[dict]) -> list[str]:
    return [f["title"] for f in films if f["title"] in out]


# ---------- required by the handout ----------

def test_foreign_id_is_invalid(films, capsys, log_rows):
    client = FakeClient(answer("t-1", "x-999"))

    outcome, ids = kino.pick(client, FAKE_MODEL, QUERY, films)

    assert (outcome, ids) == ("invalid", [])
    assert titles_in(capsys.readouterr().out, films) == []  # the user sees no film at all
    [row] = log_rows()
    assert row["outcome"] == "invalid"
    assert row["rejected"] == ["x-999"]


def test_repeat_shown_once(films, capsys):
    client = FakeClient(answer("t-1", "t-1", "t-2"))

    outcome, ids = kino.pick(client, FAKE_MODEL, QUERY, films)

    assert (outcome, ids) == ("ok", ["t-1", "t-2"])
    assert capsys.readouterr().out.count("Тестовый фильм один") == 1


def test_no_match(films, capsys, log_rows):
    client = FakeClient(answer(status="no_match"))

    outcome, ids = kino.pick(client, FAKE_MODEL, QUERY, films)

    assert (outcome, ids) == ("no_match", [])
    assert titles_in(capsys.readouterr().out, films) == []
    assert log_rows()[0]["outcome"] == "no_match"


# ---------- other answer shapes ----------

def test_ok_prints_catalog_data(films, capsys, log_rows):
    client = FakeClient(answer("t-1", "t-2"))

    outcome, ids = kino.pick(client, FAKE_MODEL, QUERY, films)

    assert (outcome, ids) == ("ok", ["t-1", "t-2"])
    out = capsys.readouterr().out
    first = films[0]
    for value in (first["title"], str(first["year"]), str(first["minutes"]), first["description"], "почему t-1"):
        assert value in out
    [row] = log_rows()
    assert row["outcome"] == "ok"
    assert row["model"] == FAKE_MODEL


def test_no_match_ignores_picks(films, capsys):
    client = FakeClient(answer("t-1", status="no_match"))

    outcome, ids = kino.pick(client, FAKE_MODEL, QUERY, films)

    assert (outcome, ids) == ("no_match", [])
    assert titles_in(capsys.readouterr().out, films) == []


def test_more_than_three_cut(films):
    client = FakeClient(answer("t-1", "t-2", "t-3", "t-4"))

    outcome, ids = kino.pick(client, FAKE_MODEL, QUERY, films)

    assert (outcome, ids) == ("ok", ["t-1", "t-2", "t-3"])


def test_ok_without_picks_is_invalid(films, capsys):
    client = FakeClient(answer())  # status ok, but no films

    outcome, ids = kino.pick(client, FAKE_MODEL, QUERY, films)

    assert (outcome, ids) == ("invalid", [])
    assert titles_in(capsys.readouterr().out, films) == []


# ---------- failures: pick never crashes, shows nothing, logs one row ----------

@pytest.mark.parametrize("reply, expected", [
    (Refusal(), "refusal"),
    (length_error(), "length"),
    ('{"status": "ok", "picks": [', "invalid"),  # broken JSON -> pydantic.ValidationError
    (connection_error(), "no_connection"),
    (status_error(500), "error_500"),
    (status_error(429), "error_429"),
], ids=["refusal", "length", "validation_error", "no_connection", "error_500", "error_429"])
def test_failure_outcomes(reply, expected, films, capsys, log_rows):
    client = FakeClient(reply)

    outcome, ids = kino.pick(client, FAKE_MODEL, QUERY, films)

    assert (outcome, ids) == (expected, [])
    assert titles_in(capsys.readouterr().out, films) == []
    [row] = log_rows()
    assert row["outcome"] == expected
    assert row["model"] == FAKE_MODEL


# ---------- prompt, schema, log contents ----------

def test_prompt_has_tagged_catalog_and_query(films):
    client = FakeClient(answer("t-1"))

    kino.pick(client, FAKE_MODEL, QUERY, films)

    [call] = client.calls
    assert call["model"] == FAKE_MODEL
    prompt = "\n".join(str(m["content"]) for m in call["messages"])
    # The instructions also name the tags (rule 1, example), so the real catalog is the last block.
    catalog = re.findall(r"<каталог>(.*?)</каталог>", prompt, re.S)[-1]
    for film in films:
        assert json.dumps(film["title"], ensure_ascii=False) in catalog
    assert f"<запрос>{QUERY}</запрос>" in prompt
    assert "Интерстеллар" not in prompt  # pick() must not read films.json itself


def test_schema_fields(films):
    client = FakeClient(answer("t-1"))

    kino.pick(client, FAKE_MODEL, QUERY, films)

    schema = client.calls[0]["response_format"]
    assert {"status", "reason", "picks"} <= set(schema.model_fields)
    pick_item = typing.get_args(schema.model_fields["picks"].annotation)[0]
    assert {"film_id", "why"} <= set(pick_item.model_fields)


def test_log_request_is_query_and_ids(films, log_rows):
    kino.pick(FakeClient(answer("t-1")), FAKE_MODEL, QUERY, films)

    [row] = log_rows()
    assert row["request"]["query"] == QUERY
    assert row["request"]["catalog"] == [f["id"] for f in films]  # ids only, not the whole catalog
    assert row["usage"]["prompt_tokens"] == 1000


def test_local_qwen_without_reasoning(films):
    client = FakeClient(answer("t-1"))

    kino.pick(client, "qwen3.5:4b", QUERY, films)

    [call] = client.calls
    assert call["model"] == "qwen3.5:4b"
    assert call["reasoning_effort"] == "none"
    assert "max_tokens" in call  # Ollama ignores max_completion_tokens


def test_cost_uses_cached_price():
    usage = {"prompt_tokens": 10_000, "completion_tokens": 100,
             "prompt_tokens_details": {"cached_tokens": 8_000}}
    # 2 000 fresh × $0.10 + 8 000 cached × $0.01 + 100 out × $0.50, per 1M tokens
    assert kino.cost("gpt-6-luna", usage) == pytest.approx((2_000 * 0.10 + 8_000 * 0.01 + 100 * 0.50) / 1e6)
    assert kino.cost("qwen3.5:4b", usage) == 0
    assert kino.cost("gpt-6-luna", None) == 0


# ---------- module contract ----------

def test_import_prints_nothing():
    root = Path(__file__).parent.parent
    result = subprocess.run([sys.executable, "-c", "import kino"], cwd=root, env=os.environ.copy(),
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
