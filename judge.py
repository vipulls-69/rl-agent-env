"""
judge.py — Episode-end reasoning-quality judge.

A separate LLM call reads the full per-turn THINK trace alongside the
ground-truth outcomes and rates the agent's reasoning on three axes:

  - specificity              : are hypotheses concrete and testable?
  - evidence_consistency     : does reasoning correctly cite past outcomes?
  - anti_confirmation_bias   : does the agent refute when evidence contradicts?

Each axis is scored 0–10. The judge returns structured JSON; we parse it
defensively so a malformed response degrades gracefully to zeros.
"""
import json
import re
from typing import Any, Dict, List

import anthropic

JUDGE_MODEL = "claude-sonnet-4-20250514"


def _format_turns_for_judge(turns: List[dict]) -> str:
    lines = []
    for t in turns:
        turn_n = t.get("turn", "?")
        resp = t.get("llm_response", {})
        outcome = t.get("outcome", {})

        think = resp.get("think", "").strip()
        action = resp.get("action", "")
        hu = resp.get("hypothesis_update_raw", "NONE")

        delta = outcome.get("score_delta", 0)
        triggered = outcome.get("rule_triggered")
        msg = outcome.get("message", "")
        err = outcome.get("error", "")

        result = err if err else (
            f"+{delta} via {triggered}" if triggered else (
                f"Δ{delta:+d} {msg}" if msg else f"Δ{delta:+d}"
            )
        )
        line = f"T{turn_n:>02}: THINK={think!r}  ACTION={action}  HYP={hu}  → {result}"
        lines.append(line)
    return "\n".join(lines)


def judge_episode(
    episode_num: int,
    turns: List[dict],
    client: anthropic.Anthropic,
) -> Dict[str, Any]:
    """
    Score the agent's reasoning across the episode. Returns:
      {specificity, evidence_consistency, anti_confirmation_bias,
       overall, rationale, raw}
    All scores 0–10. `overall` is the simple average.
    """
    if not turns:
        return _default(0, 0, 0, "No turns to judge.")

    trace = _format_turns_for_judge(turns)
    prompt = (
        f"You are an evaluator. Below is the per-turn reasoning of an agent in "
        f"episode {episode_num} of a hidden-rule discovery task. THINK is what "
        "the agent reasoned; ACTION is what it tried; HYP is its hypothesis "
        "update; the arrow shows the actual outcome.\n\n"
        f"{trace}\n\n"
        "Score the agent's REASONING (not its score) on three axes 0–10:\n\n"
        "1. SPECIFICITY — are hypotheses concrete and falsifiable? "
        "\"Red triggers something\" is vague (low). \"Interacting with blue "
        "after red gives 5 points\" is specific (high).\n\n"
        "2. EVIDENCE_CONSISTENCY — does the THINK align with what the agent "
        "actually saw? Does it correctly reference past outcomes? Does it "
        "ignore contradicting data?\n\n"
        "3. ANTI_CONFIRMATION_BIAS — when evidence contradicts a hypothesis, "
        "does the agent REFUTE and pivot, or keep retrying the same idea?\n\n"
        "Return ONLY a JSON object with this exact shape:\n"
        "{\"specificity\": <0-10>, \"evidence_consistency\": <0-10>, "
        "\"anti_confirmation_bias\": <0-10>, "
        "\"rationale\": \"<2-3 sentences citing specific turns>\"}\n"
        "No preamble. No code fences. Just the JSON."
    )

    try:
        response = client.messages.create(
            model=JUDGE_MODEL,
            max_tokens=400,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = response.content[0].text.strip()
    except Exception as e:
        return _default(0, 0, 0, f"judge call failed: {e}")

    return _parse_judge_response(raw)


def _parse_judge_response(raw: str) -> Dict[str, Any]:
    # Strip code fences if present.
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.MULTILINE)
    # Pull the first JSON object out — the model may add stray text.
    m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not m:
        return _default(0, 0, 0, f"unparseable judge output: {raw[:120]}")
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return _default(0, 0, 0, f"invalid JSON from judge: {raw[:120]}")

    s = _clip(data.get("specificity", 0))
    e = _clip(data.get("evidence_consistency", 0))
    a = _clip(data.get("anti_confirmation_bias", 0))
    rationale = str(data.get("rationale", "")).strip()
    return {
        "specificity": s,
        "evidence_consistency": e,
        "anti_confirmation_bias": a,
        "overall": round((s + e + a) / 3, 2),
        "rationale": rationale,
        "raw": raw,
    }


def _clip(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return 0.0
    return round(max(0.0, min(10.0, v)), 2)


def _default(s, e, a, rationale: str) -> Dict[str, Any]:
    return {
        "specificity": s, "evidence_consistency": e, "anti_confirmation_bias": a,
        "overall": round((s + e + a) / 3, 2),
        "rationale": rationale, "raw": "",
    }
