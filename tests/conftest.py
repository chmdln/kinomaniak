"""Shared test helpers: a fake OpenAI client, a tiny test catalog, an isolated log.

No test ever talks to the network:
- pick() receives FakeClient instead of OpenAI(); FakeClient only returns prepared answers;
- the no_network fixture points the SDK at a dead address with a fake key, so an
  accidental real client would fail with a connection error instead of spending money.
"""

import json
from types import SimpleNamespace

import httpx2  # HTTP library of the openai SDK (installed with it); used only to build fake errors
import openai
import pytest
from openai.types import CompletionUsage

FAKE_MODEL = "fake-model"  # check-like model name: the autograder ignores such rows in calls.jsonl
DEAD_URL = "http://127.0.0.1:9/v1"  # nothing listens on port 9
USAGE = CompletionUsage(prompt_tokens=1000, completion_tokens=50, total_tokens=1050)
REQUEST = httpx2.Request("POST", f"{DEAD_URL}/chat/completions")  # never sent


# ---------- fake answers ----------

class Refusal:
    """Answer type: the model refused (message.refusal is set, parsed is None)."""

    def __init__(self, text: str = "Я не могу помочь с этим запросом."):
        self.text = text


def answer(*ids: str, status: str = "ok", reason: str = "тестовая причина") -> dict:
    """Choice answer as a dict: answer("t-1", "t-2") or answer(status="no_match")."""
    return {"status": status, "reason": reason,
            "picks": [{"film_id": i, "why": f"почему {i}"} for i in ids]}


def fake_completion(parsed=None, refusal=None, finish_reason="stop", content=None):
    """Object shaped like the SDK's ParsedChatCompletion (only the fields pick() reads)."""
    message = SimpleNamespace(role="assistant", content=content, parsed=parsed, refusal=refusal)
    choice = SimpleNamespace(index=0, finish_reason=finish_reason, message=message)
    return SimpleNamespace(id="fake-completion", model=FAKE_MODEL, choices=[choice], usage=USAGE)


def connection_error() -> openai.APIConnectionError:
    return openai.APIConnectionError(request=REQUEST)


def status_error(code: int) -> openai.APIStatusError:
    cls = {429: openai.RateLimitError, 500: openai.InternalServerError}.get(code, openai.APIStatusError)
    return cls(f"fake error {code}", response=httpx2.Response(code, request=REQUEST), body=None)


def length_error() -> openai.LengthFinishReasonError:
    return openai.LengthFinishReasonError(completion=fake_completion(finish_reason="length"))


# ---------- fake client ----------

class FakeCompletions:
    def __init__(self, reply):
        self.reply = reply
        self.calls: list[dict] = []  # kwargs of every parse() call

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        reply = self.reply
        if isinstance(reply, BaseException):
            raise reply
        if isinstance(reply, Refusal):
            return fake_completion(refusal=reply.text)
        schema = kwargs["response_format"]
        if isinstance(reply, str):  # raw model text: broken JSON raises pydantic.ValidationError, as in the SDK
            return fake_completion(parsed=schema.model_validate_json(reply), content=reply)
        return fake_completion(parsed=schema.model_validate(reply), content=json.dumps(reply, ensure_ascii=False))


class FakeClient:
    """Stands in for OpenAI(): client.chat.completions.parse(...) returns `reply`.

    reply: dict (parsed with the schema pick() passed), str (raw JSON text),
    Refusal(), or an exception instance to raise.
    """

    def __init__(self, reply):
        self.chat = SimpleNamespace(completions=FakeCompletions(reply))

    @property
    def calls(self) -> list[dict]:
        return self.chat.completions.calls


# ---------- fixtures ----------

@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-fake-key")
    monkeypatch.setenv("OPENAI_BASE_URL", DEAD_URL)


@pytest.fixture(autouse=True)
def log_path(tmp_path, monkeypatch):
    """Every test writes to its own temporary calls.jsonl, never to the real one."""
    import kino
    path = tmp_path / "calls.jsonl"
    monkeypatch.setattr(kino, "LOG", path)
    return path


@pytest.fixture
def log_rows(log_path):
    def read() -> list[dict]:
        if not log_path.exists():
            return []
        return [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return read


@pytest.fixture
def films() -> list[dict]:
    """Made-up catalog, deliberately NOT films.json: pick() must use only what it is given."""
    return [
        {"id": "t-1", "title": "Тестовый фильм один", "year": 1999, "minutes": 101,
         "genres": ["драма"], "countries": ["Казахстан"], "languages": ["казахский"],
         "description": "Описание первого тестового фильма."},
        {"id": "t-2", "title": "Тестовый фильм два", "year": 2005, "minutes": 87,
         "genres": ["комедия"], "countries": ["США"], "languages": ["английский"],
         "description": "Описание второго тестового фильма."},
        {"id": "t-3", "title": "Тестовый фильм три", "year": 2015, "minutes": 75,
         "genres": ["мультфильм"], "countries": ["Япония"], "languages": ["японский"],
         "description": "Описание третьего тестового фильма."},
        {"id": "t-4", "title": "Тестовый фильм четыре", "year": 2021, "minutes": 142,
         "genres": ["боевик"], "countries": ["Франция"], "languages": ["французский"],
         "description": "Описание четвёртого тестового фильма."},
    ]
