"""
memory.py — Episode memory system.

Persistent across episodes:
  - Episode digests (≤200-token LLM summaries; last N injected into next episode)
  - HypothesisRegistry: dedups hypotheses across episodes, flags "stuck" ones
  - BeliefState: probability distribution over rule variants per slot

The digest prompt now weights the last 10 turns more heavily, since they
typically contain the most refined reasoning of the episode.
"""
import json
import os
import re
import string
from typing import Dict, List, Optional, Tuple

import anthropic

MODEL = "claude-sonnet-4-20250514"
MEMORY_DIR = "memory"
REGISTRY_PATH = os.path.join(MEMORY_DIR, "hypothesis_registry.json")
BELIEFS_PATH = os.path.join(MEMORY_DIR, "beliefs.json")

LATE_TURN_FOCUS = 10  # last N turns are emphasised in digest


# ---------------------------------------------------------------------------
# Episode digests
# ---------------------------------------------------------------------------

def generate_digest(episode_num: int, full_turn_log: str, client: anthropic.Anthropic) -> str:
    """
    Ask the LLM to summarize the episode into a ≤200-token digest.

    `full_turn_log` is expected to already be split into an EARLIER section
    and a LAST_N_TURNS section by `format_turn_log_for_digest`.
    """
    prompt = (
        f"You just completed episode {episode_num}. Here is the turn log:\n\n"
        f"{full_turn_log}\n\n"
        f"The LAST {LATE_TURN_FOCUS} TURNS section is most important — it reflects "
        "your most refined reasoning after gathering evidence. Weight it heavily "
        "and treat the EARLIER TURNS section as background context only.\n\n"
        "Write a concise summary (max 200 tokens) covering:\n"
        "1. Which rules you are now confident about (cite evidence from the LAST section)\n"
        "2. Which hypotheses still need testing — and which feel STUCK (vague, "
        "untested across multiple turns)\n"
        "3. What you would do differently in the first 10 turns next episode\n\n"
        "Be specific and actionable. No preamble — start with 'Episode N:'"
    )

    try:
        response = client.messages.create(
            model=MODEL,
            max_tokens=300,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text.strip()
    except Exception as e:
        return f"Episode {episode_num}: Digest generation failed ({e}). Continue testing all rule types."


def save_digest(episode_num: int, digest: str):
    os.makedirs(MEMORY_DIR, exist_ok=True)
    path = os.path.join(MEMORY_DIR, f"episode_{episode_num}.txt")
    with open(path, "w") as f:
        f.write(digest)
    return path


def load_recent_digests(current_episode: int, n: int = 3) -> str:
    digests = []
    for ep in range(max(1, current_episode - n), current_episode):
        path = os.path.join(MEMORY_DIR, f"episode_{ep}.txt")
        if os.path.exists(path):
            with open(path) as f:
                digests.append(f.read().strip())

    if not digests:
        return ""
    return "\n\n".join(digests)


def _format_turn_line(t: dict) -> str:
    ep = t.get("episode", "?")
    turn = t.get("turn", "?")
    resp = t.get("llm_response", {})
    outcome = t.get("outcome", {})
    declared_score = t.get("declared_rule_score")

    think = resp.get("think", "")
    action = resp.get("action", "")
    hu = resp.get("hypothesis_update_raw", "NONE")
    dr = resp.get("declare_rule", "NONE")

    msg = outcome.get("message", "")
    delta = outcome.get("score_delta", 0)
    triggered = outcome.get("rule_triggered")
    clue = outcome.get("clue")

    line = f"[E{ep} T{turn}] ACTION={action} | Δscore={delta:+d}"
    if triggered:
        line += f" | RULE={triggered}"
    if msg:
        line += f" | {msg}"
    if clue:
        line += f"\n  → CLUE: {clue}"
    if think:
        line += f"\n  THINK: {think}"
    if hu != "NONE":
        line += f"\n  HYP: {hu}"
    if dr and dr.upper() != "NONE":
        score_str = f" (vault match: {declared_score:.2f})" if declared_score is not None else ""
        line += f"\n  DECLARE: {dr}{score_str}"
    return line


def format_turn_log_for_digest(turns: List[dict]) -> str:
    """
    Flatten the turn list into a readable narrative, splitting it into an
    EARLIER section and a LAST_{LATE_TURN_FOCUS}_TURNS section so the digest
    prompt can weight late-turn reasoning more heavily.
    """
    if not turns:
        return ""

    if len(turns) <= LATE_TURN_FOCUS:
        late_only = "\n".join(_format_turn_line(t) for t in turns)
        return (
            f"=== LAST {LATE_TURN_FOCUS} TURNS (focus — most refined reasoning) ===\n"
            f"{late_only}"
        )

    early = turns[:-LATE_TURN_FOCUS]
    late = turns[-LATE_TURN_FOCUS:]
    early_text = "\n".join(_format_turn_line(t) for t in early)
    late_text = "\n".join(_format_turn_line(t) for t in late)
    return (
        "=== EARLIER TURNS (background) ===\n"
        f"{early_text}\n\n"
        f"=== LAST {LATE_TURN_FOCUS} TURNS (focus — most refined reasoning) ===\n"
        f"{late_text}"
    )


# ---------------------------------------------------------------------------
# HypothesisRegistry — cross-episode dedup + stuck-detection
# ---------------------------------------------------------------------------

_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "of", "to", "in", "on",
    "at", "and", "or", "if", "then", "after", "when", "with", "by", "for",
    "that", "this", "it", "be", "as", "from",
}

STUCK_THRESHOLD_EPISODES = 3   # appears in ≥3 episodes
STUCK_SIMILARITY = 0.55        # Jaccard threshold for "same hypothesis"


def _stem(token: str) -> str:
    """Crude stemmer — drops common suffixes so 'triangles'/'triangle' match."""
    for suf in ("ies", "ing", "ers", "es", "ed", "er", "s"):
        if len(token) > len(suf) + 2 and token.endswith(suf):
            return token[: -len(suf)]
    return token


def _normalize_text(text: str) -> List[str]:
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return [_stem(t) for t in text.split() if t and t not in _STOPWORDS]


def _jaccard(a_tokens: List[str], b_tokens: List[str]) -> float:
    if not a_tokens or not b_tokens:
        return 0.0
    a, b = set(a_tokens), set(b_tokens)
    return len(a & b) / len(a | b)


class HypothesisRegistry:
    """
    Tracks hypotheses across episodes. New hypotheses are matched against
    existing ones by token-set Jaccard similarity; on match we increment
    the entry's counters rather than creating a duplicate.

    A hypothesis is "stuck" if it has appeared in ≥ STUCK_THRESHOLD_EPISODES
    distinct episodes without ever being CONFIRMED.
    """

    def __init__(self, entries: Optional[List[dict]] = None):
        self.entries: List[dict] = entries or []

    @classmethod
    def load(cls) -> "HypothesisRegistry":
        if os.path.exists(REGISTRY_PATH):
            try:
                with open(REGISTRY_PATH) as f:
                    return cls(json.load(f).get("entries", []))
            except (json.JSONDecodeError, OSError):
                pass
        return cls()

    def save(self):
        os.makedirs(MEMORY_DIR, exist_ok=True)
        with open(REGISTRY_PATH, "w") as f:
            json.dump({"entries": self.entries}, f, indent=2)

    def observe(self, text: str, status: str, episode_num: int):
        """
        Record one hypothesis from an episode. Status is TESTING/CONFIRMED/REFUTED.
        Merges into an existing entry if Jaccard similarity ≥ STUCK_SIMILARITY.
        """
        text = text.strip()
        if not text:
            return
        new_tokens = _normalize_text(text)

        for entry in self.entries:
            if _jaccard(new_tokens, entry["tokens"]) >= STUCK_SIMILARITY:
                if episode_num not in entry["episodes"]:
                    entry["episodes"].append(episode_num)
                entry["count"] += 1
                if status == "CONFIRMED":
                    entry["ever_confirmed"] = True
                elif status == "REFUTED":
                    entry["ever_refuted"] = True
                entry["latest_text"] = text
                entry["latest_status"] = status
                return

        self.entries.append({
            "first_text": text,
            "latest_text": text,
            "tokens": new_tokens,
            "episodes": [episode_num],
            "count": 1,
            "ever_confirmed": status == "CONFIRMED",
            "ever_refuted": status == "REFUTED",
            "latest_status": status,
        })

    def stuck_hypotheses(self) -> List[dict]:
        """Entries seen in ≥ STUCK_THRESHOLD_EPISODES episodes, never confirmed."""
        return [
            e for e in self.entries
            if len(e["episodes"]) >= STUCK_THRESHOLD_EPISODES and not e["ever_confirmed"]
        ]

    def format_section(self) -> str:
        stuck = self.stuck_hypotheses()
        if not stuck:
            return "Stuck hypotheses (recurring but never confirmed):\n  (none — keep exploring)"
        lines = ["Stuck hypotheses (recurring but never confirmed — try a different angle or RETIRE):"]
        for e in stuck:
            eps = ", ".join(f"E{n}" for n in e["episodes"])
            lines.append(f"  ⚠ \"{e['latest_text']}\"  (seen in {eps}, {e['count']}× total)")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# BeliefState — probability distribution over rule variants per slot
# ---------------------------------------------------------------------------

COLORS = ["red", "blue", "green", "yellow"]
SHAPES = ["circle", "square", "triangle"]
DIRECTIONS = ["NORTH", "SOUTH", "EAST", "WEST"]


def _color_pair_variants() -> List[str]:
    """Ordered (color1, color2) pairs with color1 != color2."""
    return [f"{a}->{b}" for a in COLORS for b in COLORS if a != b]


def _shape_pair_variants() -> List[str]:
    """Unordered shape pairs."""
    pairs = []
    for i, a in enumerate(SHAPES):
        for b in SHAPES[i + 1:]:
            pairs.append(f"{a}+{b}")
    return pairs


def _threshold_bin_variants() -> List[str]:
    """Buckets covering the vault threshold range 25–40."""
    return ["25-28", "29-32", "33-36", "37-40"]


SLOT_VARIANTS: Dict[str, List[str]] = {
    "color_interaction": _color_pair_variants(),
    "sequence":          DIRECTIONS,
    "combination":       _shape_pair_variants(),
    "threshold":         _threshold_bin_variants(),
}

SLOT_LABEL = {
    "color_interaction": "color interaction (color1 → color2 yields bonus)",
    "sequence":          "sequence direction (3 consecutive moves opens door)",
    "combination":       "combinable shape pair",
    "threshold":         "points threshold to unlock bonus before turn 20",
}


class BeliefState:
    """
    Persistent belief over each rule slot's variants. Stored as evidence
    counts; rendered to the agent as Laplace-smoothed probabilities.

    Update protocol: agent emits BELIEF_UPDATE: <slot> <variant> <±N>.
    Counts can go negative — they shift the probability mass — but are
    clamped to ≥ -5 to avoid runaway negative evidence.
    """

    MIN_COUNT = -5
    MAX_COUNT = 20

    def __init__(self, evidence: Optional[Dict[str, Dict[str, int]]] = None):
        self.evidence: Dict[str, Dict[str, int]] = {}
        for slot, variants in SLOT_VARIANTS.items():
            self.evidence[slot] = {v: 0 for v in variants}
        if evidence:
            for slot, counts in evidence.items():
                if slot not in self.evidence:
                    continue
                for v, c in counts.items():
                    if v in self.evidence[slot]:
                        self.evidence[slot][v] = int(c)

    @classmethod
    def load(cls) -> "BeliefState":
        if os.path.exists(BELIEFS_PATH):
            try:
                with open(BELIEFS_PATH) as f:
                    return cls(json.load(f).get("evidence"))
            except (json.JSONDecodeError, OSError):
                pass
        return cls()

    def save(self):
        os.makedirs(MEMORY_DIR, exist_ok=True)
        with open(BELIEFS_PATH, "w") as f:
            json.dump({"evidence": self.evidence}, f, indent=2)

    def update(self, slot: str, variant: str, delta: int) -> Tuple[bool, str]:
        slot = slot.strip().lower()
        variant = variant.strip()
        if slot not in self.evidence:
            return False, f"unknown slot '{slot}'"
        if variant not in self.evidence[slot]:
            return False, f"unknown variant '{variant}' for slot '{slot}'"
        new = self.evidence[slot][variant] + delta
        new = max(self.MIN_COUNT, min(self.MAX_COUNT, new))
        self.evidence[slot][variant] = new
        return True, f"{slot}:{variant} → evidence={new}"

    def probabilities(self, slot: str) -> List[Tuple[str, float]]:
        counts = self.evidence[slot]
        n = len(counts)
        # Laplace-smooth on shifted counts so they're non-negative
        shifted = {v: c - self.MIN_COUNT + 1 for v, c in counts.items()}
        total = sum(shifted.values())
        return sorted(
            ((v, shifted[v] / total) for v in counts),
            key=lambda x: -x[1],
        )

    def format_section(self) -> str:
        lines = ["Belief state (probability distribution over rule variants):"]
        for slot in SLOT_VARIANTS:
            label = SLOT_LABEL[slot]
            top = self.probabilities(slot)[:4]
            line = f"  {slot} — {label}"
            lines.append(line)
            row = "    "
            row += "  ".join(f"{v} {p*100:4.1f}%" for v, p in top)
            lines.append(row)
        lines.append(
            "  (To shift a belief, use BELIEF_UPDATE: <slot> <variant> <+N|-N>. "
            "Slots: color_interaction, sequence, combination, threshold.)"
        )
        return "\n".join(lines)


# Parses "<slot> <variant> <+N|-N>" — single update per turn for now.
_BELIEF_UPDATE_RE = re.compile(
    r"^\s*([a-z_]+)\s+(\S+)\s+([+-]?\d+)\s*$",
    re.IGNORECASE,
)


def parse_belief_update(raw: str) -> Optional[Tuple[str, str, int]]:
    """Parse a BELIEF_UPDATE payload. Returns (slot, variant, delta) or None."""
    if not raw or raw.strip().upper() == "NONE":
        return None
    m = _BELIEF_UPDATE_RE.match(raw)
    if not m:
        return None
    slot, variant, delta = m.group(1), m.group(2), int(m.group(3))
    return slot, variant, delta
