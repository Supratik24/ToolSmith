"""Critic: scores a passing tool; it is saved to the library only if every score is >= 3."""
from __future__ import annotations

import time

import config
from agent.events import emit
from agent.nodes.common import render, signature_of, spec_text
from agent.state import AgentState, CriticReply
from library.store import get_library
from llm.client import LLMError, get_client

CRITERIA = ("correctness", "generality", "safety", "clarity")


def run(state: AgentState) -> dict:
    spec = state.current_spec or {}
    name = spec["name"]
    description, tags, scores, note = spec.get("purpose", ""), [], {}, ""

    if state.use_critic:
        prompt = render("critic", spec=spec_text(spec), code=state.code, tests=state.tests,
                        test_summary=state.test_summary)
        try:
            review = get_client().complete_json("critic", prompt, CriticReply, temperature=0)
            scores = {k: review.scores.get(k, 0) for k in CRITERIA}
            low = [k for k, v in scores.items() if v < config.CRITIC_MIN_SCORE]
            rejected = bool(low) or review.decision == "reject"
            emit("critic", "review", f"scores {scores} -> {'reject' if rejected else 'save'}",
                 {"scores": scores, "decision": "reject" if rejected else "save"})
            if rejected:
                reason = (f"critic rejected it (low {', '.join(low)}: {scores})" if low
                          else f"critic rejected it (decision=reject, scores={scores})")
                emit("tool_failed", "review", f"'{name}' not saved: {reason}")
                return {"failed_tools": state.failed_tools + [{"name": name, "reason": reason}], "current_spec": None}
            description = review.one_line_description or description
            tags = review.tags
        except LLMError as e:
            reason = f"critic unavailable ({e}); refusing unreviewed save"
            emit("tool_failed", "review", f"'{name}' not saved: {reason}")
            return {"failed_tools": state.failed_tools + [{"name": name, "reason": reason}], "current_spec": None}
    else:
        note = "critic disabled"

    tool = get_library().save(
        name=name, description=description, signature=signature_of(state.code, name), code=state.code,
        tests=state.tests, tags=tags, scores=scores, build_attempts=state.attempts,
        build_seconds=round(time.time() - state.build_started, 2), uses_tools=spec.get("uses_tools", []),
        dependencies=state.dependencies, test_summary=state.test_summary + (f" ({note})" if note else ""), spec=spec)
    emit("tool_saved", "review", f"saved '{name}' as v{tool['version']} in the library",
         {"name": name, "version": tool["version"], "signature": tool["signature"]})
    return {"built_tools": state.built_tools + [name], "current_spec": None}
