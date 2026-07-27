import sys
from types import ModuleType, SimpleNamespace

import pytest

from querypilot.nl_interface import get_last_parser_used, parse_request, regex_parse


class FakeModels:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return SimpleNamespace(text=response)


def install_fake_gemini(monkeypatch, responses):
    models = FakeModels(responses)
    fake_genai = SimpleNamespace(
        Client=lambda api_key: SimpleNamespace(models=models),
    )
    fake_google = ModuleType("google")
    fake_google.genai = fake_genai
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    return models


def test_clean_json_parses(monkeypatch):
    models = install_fake_gemini(
        monkeypatch,
        [
            (
                '{"file_a":"customers.csv","file_b":"orders.csv",'
                '"join_column":"customer_id","memory_budget_mb":256,'
                '"optimize_for":"throughput"}'
            )
        ],
    )

    parsed = parse_request("join the customer and order files")

    assert parsed == {
        "file_a": "customers.csv",
        "file_b": "orders.csv",
        "join_column": "customer_id",
        "memory_budget_mb": 256.0,
        "optimize_for": "throughput",
    }
    assert len(models.calls) == 1
    assert models.calls[0]["model"] == "gemini-3.5-flash-lite"
    assert get_last_parser_used() == "gemini"


def test_json_fences_are_stripped(monkeypatch):
    install_fake_gemini(
        monkeypatch,
        [
            """
            ```json
            {
              "file_a": "a.csv",
              "file_b": "b.csv",
              "join_column": "id",
              "memory_budget_mb": 64,
              "optimize_for": "latency"
            }
            ```
            """
        ],
    )

    assert parse_request("join a.csv and b.csv on id")["join_column"] == "id"


def test_missing_optional_keys_receive_defaults(monkeypatch):
    install_fake_gemini(
        monkeypatch,
        ['{"file_a":"a.csv","file_b":"b.csv","join_column":"id"}'],
    )

    parsed = parse_request("join a.csv and b.csv on id")

    assert parsed["memory_budget_mb"] == 512.0
    assert parsed["optimize_for"] == "latency"


def test_garbage_after_retry_falls_back_to_regex(monkeypatch):
    models = install_fake_gemini(monkeypatch, ["not json", "still not json"])
    text = "join customers.csv and orders.csv on customer_id, 32 mb, batch"

    parsed = parse_request(text)

    assert len(models.calls) == 2
    assert parsed == regex_parse(text)


def test_regex_parse_extracts_requested_fields():
    parsed = regex_parse(
        "join customers.csv and orders.csv on customer_id, low memory, fast"
    )

    assert parsed == {
        "file_a": "customers.csv",
        "file_b": "orders.csv",
        "join_column": "customer_id",
        "memory_budget_mb": 128.0,
        "optimize_for": "latency",
    }


def test_parse_request_works_without_api_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    parsed = parse_request(
        "join events.csv and users.csv on user_id, 96 mb, throughput"
    )

    assert parsed == {
        "file_a": "events.csv",
        "file_b": "users.csv",
        "join_column": "user_id",
        "memory_budget_mb": 96.0,
        "optimize_for": "throughput",
    }
    assert get_last_parser_used() == "offline-regex"


def test_gemini_model_can_be_overridden(monkeypatch):
    models = install_fake_gemini(
        monkeypatch,
        ['{"file_a":"a.csv","file_b":"b.csv","join_column":"id"}'],
    )
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash-lite")

    parse_request("join a.csv and b.csv on id")

    assert models.calls[0]["model"] == "gemini-2.5-flash-lite"
