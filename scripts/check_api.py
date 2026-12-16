"""Two-minute smoke test of the language-model path. Run this FIRST on your own machine.

    export ANTHROPIC_API_KEY=...        (and optionally DRIFTSCOPE_MODEL=<model name>)
    python scripts/check_api.py

It makes two tiny calls: one planner-style (JSON choice) and one explanation. If both print OK,
`--planner anthropic` will use the model. If not, the message tells you what to fix, and
DriftScope still works with the built-in rule planner (`--planner rules`).
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from driftscope.agent import (EXPLAIN_SYSTEM, PLANNER_SYSTEM, AnthropicClient, parse_json_object)  # noqa: E402


def main():
    try:
        client = AnthropicClient()
    except Exception as exc:
        print(f"FAIL: could not create client: {exc}")
        return 1
    print(f"Using model: {client.model}")
    state = '{"failure_pattern": {"only_when_batched": true}, "remaining_ops": ["norm", "mask"], "op_descriptions": {"norm": "RMSNorm", "mask": "padding mask"}, "experiments_so_far": []}'
    try:
        reply = client.complete(PLANNER_SYSTEM, state)
    except Exception as exc:
        print(f"FAIL: API call raised {type(exc).__name__}: {exc}")
        print("Check the key, the model name (set DRIFTSCOPE_MODEL), and your network.")
        return 1
    obj = parse_json_object(reply)
    if obj and obj.get("op") in ("norm", "mask"):
        print(f"OK planner reply parsed: {obj}")
    else:
        print(f"WARNING: planner reply was not usable JSON: {reply!r}. DriftScope will fall back to rules for those steps.")
    try:
        text = client.complete(EXPLAIN_SYSTEM, '{"status": "confirmed", "confirmed_cause": "attention padding mask", "confirmed_layer": 2}')
        print(f"OK explanation: {text.strip()[:200]}")
    except Exception as exc:
        print(f"FAIL: explanation call raised {type(exc).__name__}: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
