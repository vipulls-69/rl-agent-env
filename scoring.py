"""
scoring.py — Three visible improvement metrics.

rule_accuracy          : avg vault-match score for declared rules (0→1)
hypothesis_efficiency  : confirmed / total hypotheses formed (0→1)
exploration_coverage   : fraction of rule types meaningfully probed (0→1)
"""
from typing import List, Tuple


RULE_TYPES = {"color_interaction", "sequence", "combination", "state", "threshold"}


def compute_rule_accuracy(declared_rule_scores: List[float]) -> float:
    """Average vault-match score across all declared rules in the episode."""
    if not declared_rule_scores:
        return 0.0
    return round(sum(declared_rule_scores) / len(declared_rule_scores), 3)


def compute_hypothesis_efficiency(confirmed: int, total: int) -> float:
    """Ratio of confirmed hypotheses to all hypotheses formed."""
    if total == 0:
        return 0.0
    return round(confirmed / total, 3)


def compute_exploration_coverage(turn_log: List[dict]) -> float:
    """
    Fraction of the 5 rule-type spaces the agent meaningfully probed.
    Probing is defined as:
      - color_interaction : at least 2 INTERACT actions in the episode
      - sequence          : at least 3 consecutive MOVE_<dir> attempts
      - combination       : at least 1 COMBINE action attempted
      - state             : at least 1 INSPECT action
      - threshold         : score reached ≥ 15 at some point (tried to push score)
    """
    probed = set()

    interact_count = 0
    move_streak: List[str] = []
    max_score_seen = 0
    running_score = 0

    for entry in turn_log:
        action = entry.get("llm_response", {}).get("action", "")
        outcome = entry.get("outcome", {})
        running_score += outcome.get("score_delta", 0)
        max_score_seen = max(max_score_seen, running_score)

        verb = action.split()[0].upper() if action else ""

        if verb == "INTERACT":
            interact_count += 1
            move_streak = []
        elif verb == "COMBINE":
            probed.add("combination")
            move_streak = []
        elif verb == "INSPECT":
            probed.add("state")
            move_streak = []
        elif verb.startswith("MOVE_"):
            direction = verb[5:]
            move_streak.append(direction)
            # Check for 3 consecutive same direction
            if len(move_streak) >= 3 and len(set(move_streak[-3:])) == 1:
                probed.add("sequence")
        else:
            move_streak = []

    if interact_count >= 2:
        probed.add("color_interaction")
    if max_score_seen >= 15:
        probed.add("threshold")

    return round(len(probed) / len(RULE_TYPES), 3)


def summarize_episode_metrics(
    episode_num: int,
    turns_taken: int,
    final_score: int,
    declared_rule_scores: List[float],
    hypothesis_confirmed: int,
    hypothesis_total: int,
    turn_log: List[dict],
) -> dict:
    return {
        "episode": episode_num,
        "turns_taken": turns_taken,
        "final_score": final_score,
        "rules_declared": len(declared_rule_scores),
        "rule_accuracy": compute_rule_accuracy(declared_rule_scores),
        "hypothesis_efficiency": compute_hypothesis_efficiency(hypothesis_confirmed, hypothesis_total),
        "exploration_coverage": compute_exploration_coverage(turn_log),
    }