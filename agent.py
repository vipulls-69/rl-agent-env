"""
agent.py — LLM-backed agent for the Epistemic Grid Agent system.

Builds the 4-section prompt each turn, calls the Anthropic API,
parses the structured response, and maintains the hypothesis log.
"""
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import anthropic

MODEL = "claude-sonnet-4-20250514"
MAX_TOKENS = 512

# ---------------------------------------------------------------------------
# Hypothesis tracking
# ---------------------------------------------------------------------------

@dataclass
class Hypothesis:
    hid: str
    text: str
    status: str = "TESTING"          # TESTING | CONFIRMED | REFUTED
    evidence_for: List[int] = field(default_factory=list)
    evidence_against: List[int] = field(default_factory=list)

    def summary(self) -> str:
        ev_for = ", ".join(f"turn {t}" for t in self.evidence_for) or "none"
        ev_against = ", ".join(f"turn {t}" for t in self.evidence_against) or "none"
        return (
            f"  {self.hid} [{self.status}]: \"{self.text}\"\n"
            f"      Evidence for: {ev_for}. Evidence against: {ev_against}."
        )


class HypothesisLog:
    def __init__(self):
        self.hypotheses: List[Hypothesis] = []
        self._counter = 0

    def add(self, text: str, turn: int) -> str:
        self._counter += 1
        hid = f"H{self._counter}"
        self.hypotheses.append(Hypothesis(hid=hid, text=text, evidence_for=[turn]))
        return hid

    def confirm(self, hid: str, turn: int):
        h = self._get(hid)
        if h:
            h.status = "CONFIRMED"
            h.evidence_for.append(turn)

    def refute(self, hid: str, turn: int):
        h = self._get(hid)
        if h:
            h.status = "REFUTED"
            h.evidence_against.append(turn)

    def _get(self, hid: str) -> Optional[Hypothesis]:
        for h in self.hypotheses:
            if h.hid.upper() == hid.upper():
                return h
        return None

    def format_section(self) -> str:
        if not self.hypotheses:
            return "Your current hypotheses:\n  (none yet)\n"
        lines = ["Your current hypotheses:"]
        for h in self.hypotheses:
            lines.append(h.summary())
        return "\n".join(lines)

    def active_count(self) -> int:
        return sum(1 for h in self.hypotheses if h.status == "TESTING")

    def confirmed_count(self) -> int:
        return sum(1 for h in self.hypotheses if h.status == "CONFIRMED")

    def total_count(self) -> int:
        return len(self.hypotheses)


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

class Agent:
    """
    One agent instance lives for an entire episode.
    Episode memory (from past runs) is injected at construction.
    """

    def __init__(
        self,
        episode_num: int,
        memory_digest: str = "",
        belief_state=None,
        stuck_hypotheses_section: str = "",
        client: Optional[anthropic.Anthropic] = None,
    ):
        self.episode_num = episode_num
        self.memory_digest = memory_digest
        self.belief_state = belief_state
        self.stuck_hypotheses_section = stuck_hypotheses_section
        self.hypothesis_log = HypothesisLog()
        self.confirmed_rules: List[str] = []
        self.recent_events: List[str] = []   # last ~4 turn summaries
        # Reuse the caller's client if given; otherwise build one (which
        # picks up ANTHROPIC_API_KEY from the environment).
        self.client = client or anthropic.Anthropic()

    # ------------------------------------------------------------------
    # Prompt assembly
    # ------------------------------------------------------------------

    def _section1_observation(self, turn: int, score: int, grid) -> str:
        adj = grid.get_adjacent_info()
        adj_lines = "\n".join(f"  {d}: {desc}" for d, desc in adj.items())
        events_block = (
            "\n".join(f"  {e}" for e in self.recent_events[-4:])
            if self.recent_events
            else "  (no events yet)"
        )
        return (
            f"Turn {turn} of 30. Current score: {score}.\n\n"
            f"You are at position {grid.agent_pos}.\n"
            f"Adjacent cells:\n{adj_lines}\n\n"
            f"Recent events:\n{events_block}"
        )

    def _section2_hypotheses(self) -> str:
        return self.hypothesis_log.format_section()

    def _section3_confirmed_rules(self) -> str:
        if not self.confirmed_rules:
            return "Rules confirmed this episode:\n  (none yet)"
        lines = ["Rules confirmed this episode:"]
        for i, r in enumerate(self.confirmed_rules, 1):
            lines.append(f"  Rule {i}: {r}")
        return "\n".join(lines)

    def _section4_memory(self) -> str:
        if not self.memory_digest:
            return "What you learned in past episodes:\n  (this is episode 1 — no prior knowledge)"
        return f"What you learned in past episodes:\n{self.memory_digest}"

    def _section5_beliefs(self) -> str:
        if self.belief_state is None:
            return ""
        return self.belief_state.format_section()

    def _section6_stuck(self) -> str:
        return self.stuck_hypotheses_section or ""

    def _build_prompt(self, turn: int, score: int, grid) -> str:
        sections = [
            ("CURRENT OBSERVATION", self._section1_observation(turn, score, grid)),
            ("HYPOTHESIS LOG",      self._section2_hypotheses()),
            ("CONFIRMED RULES",     self._section3_confirmed_rules()),
            ("CROSS-EPISODE MEMORY", self._section4_memory()),
        ]
        beliefs = self._section5_beliefs()
        if beliefs:
            sections.append(("BELIEF STATE", beliefs))
        stuck = self._section6_stuck()
        if stuck:
            sections.append(("STUCK HYPOTHESES", stuck))

        body = "\n\n".join(f"=== {name} ===\n{text}" for name, text in sections)

        return (
            "You are an exploratory agent inside a 7×7 grid room. "
            "Hidden rules govern the room. Discover them through experimentation.\n\n"
            + body
            + "\n\n=== YOUR RESPONSE FORMAT (follow exactly) ===\n"
            "THINK: <2-3 sentences reasoning about what to do and why>\n"
            "ACTION: <one of: MOVE_NORTH | MOVE_SOUTH | MOVE_EAST | MOVE_WEST | "
            "INTERACT <obj_id> | INSPECT | COMBINE <obj_id1> <obj_id2>>\n"
            "HYPOTHESIS_UPDATE: <ADD <text> | CONFIRM <H_id> | REFUTE <H_id> | NONE>\n"
            "BELIEF_UPDATE: <slot variant +N|-N> | NONE   "
            "(e.g. \"color_interaction red->blue +2\" — shifts probability mass)\n"
            "DECLARE_RULE: <rule text | NONE>\n\n"
            "Respond ONLY with the five labeled lines above. No preamble."
        )

    # ------------------------------------------------------------------
    # LLM call + parsing
    # ------------------------------------------------------------------

    def decide(self, turn: int, score: int, grid) -> Dict[str, Any]:
        prompt = self._build_prompt(turn, score, grid)

        try:
            response = self.client.messages.create(
                model=MODEL,
                max_tokens=MAX_TOKENS,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = response.content[0].text.strip()
        except Exception as e:
            # Fallback: safe no-op
            raw = (
                "THINK: API error, defaulting to safe action.\n"
                "ACTION: MOVE_NORTH\n"
                "HYPOTHESIS_UPDATE: NONE\n"
                "BELIEF_UPDATE: NONE\n"
                "DECLARE_RULE: NONE"
            )
            print(f"  [Agent] API error: {e}")

        return self._parse_response(raw, turn)

    def _parse_response(self, raw: str, turn: int) -> Dict[str, Any]:
        parsed = {
            "think": "",
            "action": "MOVE_NORTH",
            "hypothesis_update_raw": "NONE",
            "belief_update_raw": "NONE",
            "belief_update_applied": None,
            "declare_rule": "NONE",
            "raw": raw,
        }

        for line in raw.splitlines():
            if line.startswith("THINK:"):
                parsed["think"] = line[6:].strip()
            elif line.startswith("ACTION:"):
                parsed["action"] = line[7:].strip()
            elif line.startswith("HYPOTHESIS_UPDATE:"):
                parsed["hypothesis_update_raw"] = line[18:].strip()
            elif line.startswith("BELIEF_UPDATE:"):
                parsed["belief_update_raw"] = line[14:].strip()
            elif line.startswith("DECLARE_RULE:"):
                parsed["declare_rule"] = line[13:].strip()

        # Apply hypothesis update
        hu = parsed["hypothesis_update_raw"]
        if hu.upper() == "NONE":
            pass
        elif hu.upper().startswith("ADD "):
            text = hu[4:].strip()
            hid = self.hypothesis_log.add(text, turn)
            parsed["hypothesis_update_applied"] = f"Added {hid}"
        elif hu.upper().startswith("CONFIRM "):
            hid = hu.split()[1]
            self.hypothesis_log.confirm(hid, turn)
            parsed["hypothesis_update_applied"] = f"Confirmed {hid}"
        elif hu.upper().startswith("REFUTE "):
            hid = hu.split()[1]
            self.hypothesis_log.refute(hid, turn)
            parsed["hypothesis_update_applied"] = f"Refuted {hid}"

        # Apply belief update
        if self.belief_state is not None:
            from memory import parse_belief_update
            payload = parse_belief_update(parsed["belief_update_raw"])
            if payload:
                slot, variant, delta = payload
                ok, msg = self.belief_state.update(slot, variant, delta)
                parsed["belief_update_applied"] = msg if ok else f"rejected: {msg}"

        # Apply declared rule
        dr = parsed["declare_rule"]
        if dr and dr.upper() != "NONE":
            if dr not in self.confirmed_rules:
                self.confirmed_rules.append(dr)

        return parsed

    # ------------------------------------------------------------------
    # Event logging (feeds into next turn's prompt)
    # ------------------------------------------------------------------

    def record_event(self, turn: int, description: str):
        self.recent_events.append(f"Turn {turn}: {description}")
        if len(self.recent_events) > 6:
            self.recent_events = self.recent_events[-6:]