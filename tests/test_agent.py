import json

import pytest

from driftscope.agent import (AnthropicClient, LLMPlanner, RulePlanner, ScriptedClient, parse_json_object,
                              pattern_features, run_agent)
from driftscope.device import OPS, Bug, DeviceConfig
from driftscope.sweep import Setting, gate, localize, make_variants

BUGS = {"norm": 1, "softmax": 2, "kv_cache": 0, "rope": 3, "mask": 2}


def case(engine, floors, kind, comp="regression", vseed=7000):
    cfg = DeviceConfig(make_variants(1, vseed)[0], (Bug(kind, BUGS[kind]),) if kind else ())
    ev = engine.evaluate(cfg)
    g = gate(floors, comp, ev[comp], engine.n_layers)
    return cfg, g, localize(floors, comp, ev[comp], g, engine.n_layers)


@pytest.mark.parametrize("text,expected", [
    ('{"op": "norm", "reason": "x"}', {"op": "norm", "reason": "x"}),
    ('```json\n{"op": "mask"}\n```', {"op": "mask"}),
    ('Sure! Here you go: {"op": "rope", "reason": "len"} hope it helps', {"op": "rope", "reason": "len"}),
    ("no json at all", None), ("{broken json", None), ("[1, 2, 3]", None), (None, None), ("", None),
])
def test_parse_json_object(text, expected):
    assert parse_json_object(text) == expected


class WorstFirst:
    name = "worst-first"

    def __init__(self, truth):
        self.truth = truth

    def choose(self, state):
        rest = [o for o in state["remaining_ops"] if o != self.truth] or state["remaining_ops"]
        return {"op": rest[0], "reason": "adversarial", "source": "test"}


@pytest.mark.parametrize("kind", list(BUGS))
def test_agent_finds_op_and_layer_even_with_an_adversarial_planner(small_engine, small_floors, kind):
    cfg, g, loc = case(small_engine, small_floors, kind)
    for planner in (RulePlanner(), WorstFirst(kind)):
        r = run_agent(small_engine, small_floors, "regression", cfg, g, loc, planner)
        assert r.status == "confirmed"
        assert (r.cause_op, r.cause_layer) == (kind, BUGS[kind])
    worst = run_agent(small_engine, small_floors, "regression", cfg, g, loc, WorstFirst(kind))
    assert worst.n_stage1 == 5          # tried every wrong suspect first, then the right one
    assert sum(1 for rec in worst.records if rec.stage == 1 and rec.restored) == 1


def test_agent_reports_no_flag_for_a_clean_build(small_engine, small_floors):
    cfg, g, loc = case(small_engine, small_floors, None)
    r = run_agent(small_engine, small_floors, "regression", cfg, g, loc, RulePlanner())
    assert r.status == "no_flag" and r.records == [] and r.cause_op is None


def test_rule_planner_orders_by_failure_pattern(small_engine, small_floors):
    for kind, first in (("mask", "mask"), ("norm", "norm")):
        _, g, loc = case(small_engine, small_floors, kind)
        state = {"features": pattern_features(g), "localization": loc, "remaining_ops": list(OPS), "history": []}
        assert RulePlanner().choose(state)["op"] == first
    _, g, loc = case(small_engine, small_floors, "rope")
    state = {"features": pattern_features(g), "localization": loc, "remaining_ops": list(OPS), "history": []}
    assert RulePlanner().choose(state)["op"] == "rope"


def test_llm_planner_uses_a_valid_reply(small_engine, small_floors):
    cfg, g, loc = case(small_engine, small_floors, "mask")
    client = ScriptedClient([json.dumps({"op": "mask", "reason": "only batched"}), "The padding mask is the cause."])
    r = run_agent(small_engine, small_floors, "regression", cfg, g, loc, LLMPlanner(client), explain_client=client)
    assert r.cause_op == "mask" and r.n_stage1 == 1 and r.n_fallbacks == 0
    assert r.records[0].source == "llm"
    assert r.explanation == "The padding mask is the cause." and r.explanation_source == "llm"
    assert "failure_pattern" in client.calls[0][1]          # the model really was given the evidence


@pytest.mark.parametrize("bad", ["not json", '{"op": "does_not_exist"}', '{"nothing": 1}', RuntimeError("network down")])
def test_llm_planner_falls_back_to_rules_when_reply_is_unusable(small_engine, small_floors, bad):
    cfg, g, loc = case(small_engine, small_floors, "mask")
    planner = LLMPlanner(ScriptedClient([bad]))
    r = run_agent(small_engine, small_floors, "regression", cfg, g, loc, planner)
    assert r.status == "confirmed" and r.cause_op == "mask"
    assert r.n_fallbacks >= 1 and r.llm_errors
    assert "fallback" in r.records[0].source


def test_a_confident_but_wrong_llm_cannot_change_the_conclusion(small_engine, small_floors):
    cfg, g, loc = case(small_engine, small_floors, "mask")
    wrong_first = [json.dumps({"op": op, "reason": "I am certain"}) for op in ("norm", "softmax", "kv_cache", "rope", "mask")]
    client = ScriptedClient(wrong_first + ["It was definitely the norm layer."])
    r = run_agent(small_engine, small_floors, "regression", cfg, g, loc, LLMPlanner(client))
    assert (r.cause_op, r.cause_layer) == ("mask", 2)
    assert r.n_stage1 == 5


def test_explanation_failure_falls_back_to_template(small_engine, small_floors):
    cfg, g, loc = case(small_engine, small_floors, "mask")
    r = run_agent(small_engine, small_floors, "regression", cfg, g, loc, RulePlanner(),
                  explain_client=ScriptedClient([RuntimeError("rate limited")]))
    assert r.explanation_source == "template" and "padding mask" in r.explanation
    assert any("explain" in e for e in r.llm_errors)


def test_anthropic_client_requires_a_key(monkeypatch):
    pytest.importorskip("anthropic")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        AnthropicClient()


def test_anthropic_client_builds_a_valid_request_and_parses_the_reply():
    pytest.importorskip("anthropic")
    """Checks request shape and response parsing against the real SDK using a fake HTTP server.
    It does NOT prove the live service accepts the model name; run scripts/check_api.py for that."""
    try:                    # newer SDK releases use the package name httpx2
        import httpx2 as httpx
    except ImportError:
        import httpx

    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        seen["key"] = request.headers.get("x-api-key") or request.headers.get("authorization") or ""
        return httpx.Response(200, json={
            "id": "msg_test", "type": "message", "role": "assistant", "model": seen["body"]["model"],
            "content": [{"type": "text", "text": '{"op": "mask", "reason": "batched only"}'}],
            "stop_reason": "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": 5, "output_tokens": 5}})

    client = AnthropicClient(model="test-model", api_key="k-test", http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    reply = client.complete("system text", "user text")
    assert parse_json_object(reply) == {"op": "mask", "reason": "batched only"}
    assert seen["url"].endswith("/v1/messages") and "k-test" in seen["key"]
    body = seen["body"]
    assert body["model"] == "test-model" and body["system"] == "system text" and body["max_tokens"] == 500
    assert body["messages"] == [{"role": "user", "content": "user text"}]
