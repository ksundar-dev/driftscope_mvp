"""Root-cause agent.

When the gate flags a release candidate, the agent runs *ablation experiments*: it switches one
operation back to its correct implementation and re-runs the gate at the worst setting. An
operation is the cause only if that ablation brings the candidate back inside the noise floor.

The language model chooses *which experiment to try next* and writes the explanation. It can
never decide the answer: the conclusion is read from the experiment outcomes, so a wrong or
invented suggestion costs an extra experiment but cannot produce a false root cause.

If no API key is configured, or the model returns something unusable, a deterministic rule
planner takes over (and the report says so).
"""
import json
import os
import re
from dataclasses import dataclass, field

from .device import OP_DESCRIPTIONS, OPS, DeviceConfig
from .sweep import Engine, Floors, gate

COMP_TEXT = {"parity": "the float64 reference", "regression": "the last-known-good build"}

PLANNER_SYSTEM = (
    "You are a debugging agent for an AI accelerator software stack. A release candidate failed a "
    "numerical conformance gate. You can run ablation experiments: switch one operation back to its "
    "reference implementation (in all layers) and re-check the gate. Pick the next experiment. "
    'Reply with JSON only, no other text: {"op": "<one of remaining_ops>", "reason": "<one short sentence>"}. '
    "Choose the operation that best explains the evidence."
)

EXPLAIN_SYSTEM = (
    "You write short debugging summaries for hardware software engineers. Use ONLY the evidence in the "
    "JSON you are given. Do not add causes, numbers or claims that are not in it. Write 2 to 4 plain "
    "sentences, no headings, no lists."
)


# ----------------------------------------------------------------------------- LLM clients

class AnthropicClient:
    """Thin wrapper around the Anthropic Messages API. Needs `pip install anthropic`."""

    def __init__(self, model=None, api_key=None, max_tokens=500, http_client=None):
        import anthropic  # imported lazily so the rest of the package works without it
        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        self.client = (anthropic.Anthropic(api_key=key, http_client=http_client) if http_client is not None
                       else anthropic.Anthropic(api_key=key))
        self.model = model or os.environ.get("DRIFTSCOPE_MODEL", "claude-sonnet-5-5")
        self.max_tokens = max_tokens
        self.name = f"anthropic:{self.model}"

    def complete(self, system, user):
        msg = self.client.messages.create(
            model=self.model, max_tokens=self.max_tokens, system=system,
            messages=[{"role": "user", "content": user}])
        return "".join(getattr(b, "text", "") for b in msg.content if getattr(b, "type", "") == "text")


class ScriptedClient:
    """Returns canned replies in order. Used for tests and offline demos of the LLM path."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []
        self.name = "scripted"

    def complete(self, system, user):
        self.calls.append((system, user))
        if not self.replies:
            raise RuntimeError("no more scripted replies")
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def parse_json_object(text):
    """Extract the first JSON object from a model reply (tolerates code fences and prose)."""
    if not isinstance(text, str):
        return None
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except (json.JSONDecodeError, ValueError):
        return None
    return obj if isinstance(obj, dict) else None


# ----------------------------------------------------------------------------- evidence features

def pattern_features(gate_out):
    """Summarize which settings failed, in terms an engineer (or a model) can reason about."""
    flagged = [s for s, v in gate_out.items() if v["flagged"]]
    batches = sorted({s.B for s in gate_out})
    flag_by_batch = {b: sorted(s.T for s in flagged if s.B == b) for b in batches}
    all_by_batch = {b: sorted(s.T for s in gate_out if s.B == b) for b in batches}
    batch_only = bool(flagged) and not any(s.B == 1 for s in flagged) and any(s.B != 1 for s in flagged)
    length_dependent = any(0 < len(flag_by_batch[b]) < len(all_by_batch[b]) for b in batches)
    return {
        "n_flagged": len(flagged),
        "n_settings": len(gate_out),
        "flagged_settings": [{"T": s.T, "B": s.B, "times_over_floor": round(gate_out[s]["ratio_max"], 2)}
                             for s in sorted(flagged, key=lambda x: (x.B, x.T))],
        "flagged_seq_lengths_by_batch_size": {str(b): t for b, t in flag_by_batch.items()},
        "only_when_batched": batch_only,
        "depends_on_sequence_length": length_dependent and not batch_only,
        "flagged_everywhere": len(flagged) == len(gate_out),
    }


# ----------------------------------------------------------------------------- planners

class RulePlanner:
    """Deterministic fallback: order the suspects by simple rules over the failure pattern."""
    name = "rules"

    @staticmethod
    def order(features, localization):
        if features["only_when_batched"]:
            return ["mask", "softmax", "kv_cache", "rope", "norm"]
        if features["depends_on_sequence_length"]:
            onset = (localization or {}).get("onset_position")
            if onset is not None and onset > 0:
                return ["rope", "softmax", "kv_cache", "norm", "mask"]
            return ["softmax", "kv_cache", "rope", "norm", "mask"]
        return ["norm", "kv_cache", "softmax", "rope", "mask"]

    def choose(self, state):
        order = self.order(state["features"], state["localization"])
        for op in order:
            if op in state["remaining_ops"]:
                return {"op": op, "reason": "rule-based priority for this failure pattern", "source": "rules"}
        return None


class LLMPlanner:
    """Asks a language model which experiment to run next; falls back to rules when unusable."""

    def __init__(self, client):
        self.client = client
        self.name = f"llm({getattr(client, 'name', 'client')})"
        self.fallbacks = 0
        self.errors = []
        self._rules = RulePlanner()

    def choose(self, state):
        prompt = json.dumps({
            "failure_pattern": state["features"],
            "localization": state["localization"],
            "remaining_ops": state["remaining_ops"],
            "op_descriptions": {op: OP_DESCRIPTIONS[op] for op in state["remaining_ops"]},
            "experiments_so_far": state["history"],
        }, indent=2)
        try:
            reply = self.client.complete(PLANNER_SYSTEM, prompt)
            obj = parse_json_object(reply)
            if obj and obj.get("op") in state["remaining_ops"]:
                return {"op": obj["op"], "reason": str(obj.get("reason", ""))[:300], "source": "llm"}
            self.errors.append(f"unusable reply: {str(reply)[:120]!r}")
        except Exception as exc:  # network error, auth error, rate limit, ...
            self.errors.append(f"{type(exc).__name__}: {str(exc)[:160]}")
        self.fallbacks += 1
        choice = self._rules.choose(state)
        if choice:
            choice["source"] = "rules (llm fallback)"
        return choice


# ----------------------------------------------------------------------------- agent

@dataclass
class AblationRecord:
    stage: int            # 1 = which operation, 2 = which layer
    op: str
    layers: list
    ratio_before: float
    ratio_after: float
    restored: bool
    reason: str = ""
    source: str = ""


@dataclass
class AgentResult:
    status: str                    # "confirmed" | "inconclusive" | "no_flag"
    cause_op: str = None
    cause_layer: int = None
    records: list = field(default_factory=list)
    explanation: str = ""
    explanation_source: str = "template"
    planner: str = ""
    n_stage1: int = 0
    n_fallbacks: int = 0
    llm_errors: list = field(default_factory=list)


def _restored(engine: Engine, floors: Floors, comp, cfg: DeviceConfig, setting):
    res = engine.evaluate(cfg, settings=[setting], comparators=(comp,))
    g = gate(floors, comp, res[comp], engine.n_layers)[setting]
    return g["ratio_max"], g["ratio_max"] <= 1.0


def template_explanation(comp, features, loc, result):
    where = f"{loc['setting'].label()}"
    base = (f"The candidate deviates from {COMP_TEXT[comp]} beyond its noise floor at "
            f"{features['n_flagged']} of {features['n_settings']} settings; the worst is {where}, "
            f"{loc['ratio_max']:.1f} times over the floor, and the deviation first leaves the floor at layer {loc['first_layer']}.")
    if result.status == "confirmed":
        tried_no = [r.op for r in result.records if r.stage == 1 and not r.restored]
        neg = f" Switching {', '.join(OP_DESCRIPTIONS[o] for o in tried_no)} back to the reference did not help." if tried_no else ""
        return (base + f" Switching {OP_DESCRIPTIONS[result.cause_op]} back to the reference in layer "
                f"{result.cause_layer} (and earlier) restored conformance.{neg}")
    return base + " No single-operation ablation restored conformance, so the cause is not identified."


def run_agent(engine: Engine, floors: Floors, comp, cfg: DeviceConfig, gate_out, loc, planner,
              explain_client=None):
    """Identify the cause of a flagged release candidate by ablation. See module docstring."""
    if loc is None:
        return AgentResult(status="no_flag", planner=getattr(planner, "name", ""),
                           explanation="The candidate is within the noise floor at every setting.")
    n_layers = engine.n_layers
    setting = loc["setting"]
    features = pattern_features(gate_out)
    ratio_before = gate_out[setting]["ratio_max"]
    result = AgentResult(status="inconclusive", planner=getattr(planner, "name", ""))
    remaining = list(OPS)
    history = []

    # Stage 1: which operation? Switch it back in every layer.
    while remaining:
        state = {"features": features, "localization": {
                    "worst_setting": {"T": setting.T, "B": setting.B},
                    "first_layer_over_floor": loc["first_layer"],
                    "first_position_over_floor": loc["onset_position"]},
                 "remaining_ops": list(remaining), "history": list(history)}
        choice = planner.choose(state)
        if not choice or choice["op"] not in remaining:
            break
        op = choice["op"]
        remaining.remove(op)
        ratio_after, ok = _restored(engine, floors, comp,
                                    cfg.with_overrides({(op, l) for l in range(n_layers)}), setting)
        rec = AblationRecord(1, op, list(range(n_layers)), ratio_before, ratio_after, ok,
                             choice.get("reason", ""), choice.get("source", ""))
        result.records.append(rec)
        result.n_stage1 += 1
        history.append({"op": op, "restored_conformance": ok, "times_over_floor_after": round(ratio_after, 2)})
        if ok:
            result.cause_op = op
            break

    # Stage 2: which layer? Switch the op back in layers 0..l and find the smallest l that restores.
    if result.cause_op is not None:
        for l in range(n_layers):
            ratio_after, ok = _restored(engine, floors, comp,
                                        cfg.with_overrides({(result.cause_op, j) for j in range(l + 1)}), setting)
            result.records.append(AblationRecord(2, result.cause_op, list(range(l + 1)), ratio_before,
                                                 ratio_after, ok, "layer search", "rules"))
            if ok:
                result.cause_layer = l
                result.status = "confirmed"
                break

    result.n_fallbacks = getattr(planner, "fallbacks", 0)
    result.llm_errors = list(getattr(planner, "errors", []))

    # Explanation: the model may word it, but only from the evidence.
    result.explanation = template_explanation(comp, features, loc, result)
    if explain_client is not None:
        evidence = {
            "comparator": COMP_TEXT[comp],
            "failure_pattern": features,
            "first_layer_over_floor": loc["first_layer"],
            "first_position_over_floor": loc["onset_position"],
            "status": result.status,
            "confirmed_cause": (OP_DESCRIPTIONS[result.cause_op] if result.cause_op else None),
            "confirmed_layer": result.cause_layer,
            "experiments": [{"stage": r.stage, "operation": OP_DESCRIPTIONS[r.op], "layers_switched": r.layers,
                             "restored_conformance": r.restored, "times_over_floor_after": round(r.ratio_after, 2)}
                            for r in result.records],
        }
        try:
            text = explain_client.complete(EXPLAIN_SYSTEM, json.dumps(evidence, indent=2)).strip()
            if text:
                result.explanation = text
                result.explanation_source = "llm"
        except Exception as exc:
            result.llm_errors.append(f"explain: {type(exc).__name__}: {str(exc)[:160]}")
    return result


def make_planner(kind="rules", model=None):
    """kind: 'rules' (offline, deterministic) or 'anthropic' (needs ANTHROPIC_API_KEY)."""
    if kind == "rules":
        return RulePlanner(), None
    if kind == "anthropic":
        client = AnthropicClient(model=model)
        return LLMPlanner(client), client
    raise ValueError(f"unknown planner {kind!r}")
