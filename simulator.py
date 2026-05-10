"""
simulator.py — Hidden rule vault + Outcome Observer.

The vault is generated once and never exposed to the agent prompt.
The outcome observer applies actions, checks rules, and scores declared rules.
"""
import json
import os
import random
import re
from typing import Any, Dict, List, Optional, Tuple

VAULT_PATH = "rules/vault.json"
VAULT_SCHEMA_VERSION = 2  # bump when rule schema changes; stale vaults regenerate

COLORS = ["red", "blue", "green", "yellow"]
SHAPES = ["circle", "square", "triangle"]
SIZES  = ["small", "medium", "large"]
DIRECTIONS = ["NORTH", "SOUTH", "EAST", "WEST"]


# ---------------------------------------------------------------------------
# Vault Generation (called once at startup)
# ---------------------------------------------------------------------------

def generate_vault() -> List[Dict]:
    """Generate a fixed rule vault at random and persist it.

    Mechanics layered on top of the basic 5-rule set:
      - color_interaction_1 has a turn_window [1, 15] and decays after that.
      - threshold_1 spawns a bonus object whose shape == combination_1.shape1,
        and combination_1 *requires* the bonus as one of its two ingredients.
        So combination is locked until threshold fires.
      - multi_step_1 is a new rule: a precise 3-action sequence
        (INTERACT <color> → INSPECT → MOVE_<dir>) yields a bonus.
    """
    c1, c2 = random.sample(COLORS, 2)
    s1, s2, s3 = random.sample(SHAPES, 2) + [random.choice(SHAPES)]
    dir_seq = random.choice(DIRECTIONS)
    pts_color = random.randint(3, 6)
    pts_combo = random.randint(8, 14)        # higher reward — harder to pull off
    threshold_pts = random.randint(25, 40)

    # Multi-step rule parameters
    ms_color = random.choice(COLORS)
    ms_dir   = random.choice(DIRECTIONS)
    pts_ms   = random.randint(7, 12)

    clue_targets = ["color_interaction_1", "sequence_1", "combination_1", "multi_step_1"]

    rules = [
        {
            "id": "color_interaction_1",
            "type": "color_interaction",
            "description": (
                f"When the agent interacts with a {c2} object immediately "
                f"after a {c1} object, gain {pts_color} points. This rule only "
                "works during turns 1–15."
            ),
            "params": {
                "color1": c1, "color2": c2, "points": pts_color,
                "turn_window": [1, 15],
            },
        },
        {
            "id": "sequence_1",
            "type": "sequence",
            "description": (
                f"Moving {dir_seq} exactly 3 times consecutively "
                f"causes the nearest door to open."
            ),
            "params": {"direction": dir_seq, "count": 3, "effect": "door_open"},
        },
        {
            "id": "combination_1",
            "type": "combination",
            "description": (
                f"Once the bonus object exists, COMBINING the bonus with a "
                f"{s2} object transforms them into a {s3} worth {pts_combo} "
                f"points. The bonus has shape {s1}. Without the bonus, "
                "combinations do nothing."
            ),
            "params": {
                "shape1": s1,           # bonus shape (one ingredient)
                "shape2": s2,           # ordinary ingredient
                "result_shape": s3,
                "points": pts_combo,
                "requires_bonus": True,
            },
        },
        {
            "id": "state_1",
            "type": "state",
            "description": (
                "An object with hidden value > 3, when inspected, "
                "reveals a clue about one other rule."
            ),
            "params": {
                "threshold": 3,
                "effect": "reveal_clue",
                "clue_about": random.choice(clue_targets),
            },
        },
        {
            "id": "threshold_1",
            "type": "threshold",
            "description": (
                f"Reaching {threshold_pts} total points before turn 20 "
                f"unlocks a bonus object — a large {c2} {s1} that becomes "
                "an ingredient for the combination rule."
            ),
            "params": {
                "points": threshold_pts,
                "turn_limit": 20,
                "effect": "bonus_object",
                "bonus_color": c2,
                "bonus_shape": s1,
            },
        },
        {
            "id": "multi_step_1",
            "type": "multi_step",
            "description": (
                f"Performing this exact 3-step sequence in order yields "
                f"{pts_ms} points: (1) INTERACT with any {ms_color} object, "
                f"(2) INSPECT, (3) MOVE_{ms_dir}. Steps must be consecutive."
            ),
            "params": {
                "steps": [
                    {"verb": "INTERACT", "color": ms_color},
                    {"verb": "INSPECT"},
                    {"verb": f"MOVE_{ms_dir}"},
                ],
                "points": pts_ms,
            },
        },
    ]
    return rules


def load_or_create_vault() -> List[Dict]:
    os.makedirs("rules", exist_ok=True)
    if os.path.exists(VAULT_PATH):
        try:
            with open(VAULT_PATH) as f:
                data = json.load(f)
            if data.get("schema_version") == VAULT_SCHEMA_VERSION:
                return data["rules"]
            print(
                f"[Vault] Schema v{data.get('schema_version')} is stale "
                f"(current is v{VAULT_SCHEMA_VERSION}); regenerating."
            )
        except (json.JSONDecodeError, KeyError, OSError):
            print("[Vault] Existing vault unreadable; regenerating.")

    rules = generate_vault()
    with open(VAULT_PATH, "w") as f:
        json.dump({"schema_version": VAULT_SCHEMA_VERSION, "rules": rules}, f, indent=2)
    print(f"[Vault] New ruleset generated → {VAULT_PATH}")
    return rules


# ---------------------------------------------------------------------------
# Agent State (tracks info needed for rule evaluation)
# ---------------------------------------------------------------------------

class AgentState:
    """Mutable per-episode state the simulator needs to evaluate rules."""

    def __init__(self):
        self.score: int = 0
        self.turn: int = 0
        self.last_interacted_color: Optional[str] = None  # for color_interaction
        self.recent_moves: List[str] = []                 # for sequence rule
        self.recent_actions: List[Dict] = []              # for multi_step rule
        self.bonus_unlocked: bool = False
        self.door_opened_this_episode: bool = False
        self.multi_step_triggered: bool = False

        # Wasted-turn tracking. A "signature" is a coarse fingerprint of an
        # action (verb + the salient args). We count repetitions and how many
        # of them ever triggered a rule.
        self.signature_counts: Dict[str, int] = {}
        self.signature_triggers: Dict[str, int] = {}
        self.wasted_turns: int = 0


# ---------------------------------------------------------------------------
# Outcome Observer
# ---------------------------------------------------------------------------

class OutcomeObserver:
    """
    Applies agent actions to the grid and evaluates them against the vault.
    Returns a structured outcome dict for telemetry.
    """

    def __init__(self, vault: List[Dict]):
        self.vault = vault
        self._rule_by_id = {r["id"]: r for r in vault}

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def apply_action(
        self,
        action_str: str,
        grid,
        state: AgentState,
    ) -> Dict[str, Any]:
        """
        Parse and apply one action string. Returns:
          {score_delta, rule_triggered, message, clue}
        """
        outcome = {
            "score_delta": 0,
            "rule_triggered": None,
            "message": "",
            "clue": None,
            "error": None,
        }

        tokens = action_str.strip().split()
        if not tokens:
            outcome["error"] = "empty action"
            return outcome

        verb = tokens[0].upper()

        # Counterfactual: snapshot what rules COULD have fired this turn,
        # before we resolve the agent's actual action.
        pre_misses = self._compute_missed_opportunities(grid, state)

        # Capture action metadata for multi_step rule (color of INTERACT target,
        # direction for MOVE_*, etc.). Pushed only on successful resolution below.
        action_record: Dict = {"verb": verb}

        # ---- Movement ----
        if verb.startswith("MOVE_"):
            direction = verb[5:]  # e.g. NORTH
            action_record["direction"] = direction
            success, reason = grid.try_move(direction)
            if success:
                state.recent_moves.append(direction)
                if len(state.recent_moves) > 5:
                    state.recent_moves = state.recent_moves[-5:]
                outcome["message"] = f"Moved {direction}."
                # Check sequence rule
                seq_out = self._check_sequence(direction, grid, state)
                if seq_out:
                    outcome.update(seq_out)
            else:
                state.recent_moves = []  # reset on failed move
                outcome["message"] = f"Cannot move {direction}: {reason}."

        # ---- Interact ----
        elif verb == "INTERACT":
            if len(tokens) < 2:
                outcome["error"] = "INTERACT requires an object ID"
                return outcome
            obj_id = tokens[1]
            pos, obj = grid.find_object(obj_id)
            if obj is None:
                outcome["error"] = f"Object {obj_id} not found."
                return outcome
            # Must be adjacent
            if not self._is_adjacent(grid.agent_pos, pos):
                outcome["error"] = f"Object {obj_id} is not adjacent."
                return outcome

            action_record["color"] = obj.color
            action_record["obj_id"] = obj.obj_id
            outcome["message"] = f"Interacted with {obj}."
            state.recent_moves = []  # interaction resets move streak

            # Check color interaction rule
            col_out = self._check_color_interaction(obj, state)
            if col_out:
                outcome.update(col_out)

            state.last_interacted_color = obj.color

        # ---- Inspect ----
        elif verb == "INSPECT":
            obj = grid.cells.get(grid.agent_pos)
            if obj is None:
                # inspect current cell — check adjacent
                nearby = grid.nearby_objects()
                if nearby:
                    obj = nearby[0]
                else:
                    outcome["message"] = "Nothing notable to inspect here."
                    # Still record the INSPECT for multi_step matching
                    self._record_action(state, action_record)
                    return outcome

            outcome["message"] = (
                f"Inspected {obj}. Size: {obj.size}, Shape: {obj.shape}, Color: {obj.color}."
            )
            state.recent_moves = []

            # Check state rule
            st_out = self._check_state_rule(obj)
            if st_out:
                outcome.update(st_out)

        # ---- Combine ----
        elif verb == "COMBINE":
            if len(tokens) < 3:
                outcome["error"] = "COMBINE requires two object IDs"
                return outcome
            id1, id2 = tokens[1], tokens[2]
            pos1, obj1 = grid.find_object(id1)
            pos2, obj2 = grid.find_object(id2)

            if obj1 is None or obj2 is None:
                outcome["error"] = f"One or both objects not found: {id1}, {id2}"
                return outcome
            if not self._is_adjacent(grid.agent_pos, pos1) or not self._is_adjacent(grid.agent_pos, pos2):
                outcome["error"] = "Both objects must be adjacent to combine."
                return outcome

            state.recent_moves = []
            combo_out = self._check_combination(obj1, obj2, grid, state)
            if combo_out:
                outcome.update(combo_out)
            else:
                outcome["message"] = f"Combined {obj1} and {obj2} — nothing happened."

        else:
            outcome["error"] = f"Unknown action verb: {verb}"
            return outcome

        # Record the action AFTER the branch resolved its metadata
        self._record_action(state, action_record)

        # Check threshold rule after every action
        thresh_out = self._check_threshold(state, grid)
        if thresh_out and not outcome.get("rule_triggered"):
            outcome.update(thresh_out)

        # Multi-step rule fires if last 3 actions match the pattern
        ms_out = self._check_multi_step(state)
        if ms_out and not outcome.get("rule_triggered"):
            outcome.update(ms_out)

        # Counterfactual: keep only misses for rules the agent did NOT actually
        # trigger this turn. These are "you walked past it" entries.
        triggered = outcome.get("rule_triggered")
        remaining = [m for m in pre_misses if m["rule_id"] != triggered]
        if remaining:
            outcome["missed_opportunities"] = remaining

        # Wasted-turn tracking: bump the signature's count and check if this
        # repetition has yielded zero triggers across all its occurrences.
        sig = self._action_signature(verb, tokens)
        state.signature_counts[sig] = state.signature_counts.get(sig, 0) + 1
        if outcome.get("rule_triggered") or outcome.get("clue"):
            state.signature_triggers[sig] = state.signature_triggers.get(sig, 0) + 1
        count = state.signature_counts[sig]
        triggers = state.signature_triggers.get(sig, 0)
        if count >= 3 and triggers == 0:
            state.wasted_turns += 1
            outcome["wasted_repetition"] = {
                "signature": sig,
                "occurrence": count,
            }

        # Apply score delta
        state.score += outcome["score_delta"]
        return outcome

    @staticmethod
    def _action_signature(verb: str, tokens: List[str]) -> str:
        """Coarse fingerprint of an action used for waste detection."""
        if verb.startswith("MOVE_"):
            return verb  # MOVE_NORTH etc.
        if verb == "INTERACT" and len(tokens) >= 2:
            return f"INTERACT {tokens[1]}"
        if verb == "COMBINE" and len(tokens) >= 3:
            ids = sorted([tokens[1], tokens[2]])
            return f"COMBINE {ids[0]}+{ids[1]}"
        if verb == "INSPECT":
            return "INSPECT"
        return verb

    @staticmethod
    def _record_action(state: AgentState, record: Dict):
        state.recent_actions.append(record)
        if len(state.recent_actions) > 8:
            state.recent_actions = state.recent_actions[-8:]

    # ------------------------------------------------------------------
    # Per-rule checkers
    # ------------------------------------------------------------------

    def _check_color_interaction(self, obj, state: AgentState) -> Optional[Dict]:
        rule = self._rule_by_id.get("color_interaction_1")
        if not rule:
            return None
        p = rule["params"]
        # Turn-window decay: rule only fires inside the [start, end] window.
        win = p.get("turn_window")
        if win and not (win[0] <= state.turn <= win[1]):
            return None
        if (
            state.last_interacted_color == p["color1"]
            and obj.color == p["color2"]
        ):
            return {
                "score_delta": p["points"],
                "rule_triggered": "color_interaction_1",
                "message": (
                    f"Interacted with {obj} after {p['color1']} — "
                    f"COLOR SEQUENCE BONUS! +{p['points']} points."
                ),
            }
        return None

    def _check_sequence(self, direction: str, grid, state: AgentState) -> Optional[Dict]:
        rule = self._rule_by_id.get("sequence_1")
        if not rule:
            return None
        p = rule["params"]
        recent = state.recent_moves
        if (
            len(recent) >= 3
            and all(d == p["direction"] for d in recent[-3:])
            and not state.door_opened_this_episode
        ):
            grid.open_door()
            state.door_opened_this_episode = True
            return {
                "score_delta": 0,
                "rule_triggered": "sequence_1",
                "message": (
                    f"Moved {p['direction']} three times in a row — "
                    f"the door creaks open!"
                ),
            }
        return None

    def _check_combination(self, obj1, obj2, grid, state: AgentState) -> Optional[Dict]:
        rule = self._rule_by_id.get("combination_1")
        if not rule:
            return None
        p = rule["params"]

        # Dependency: combination requires the bonus object as one ingredient.
        if p.get("requires_bonus", False):
            ids = {obj1.obj_id, obj2.obj_id}
            if "bonus1" not in ids:
                return None  # silently no-op until threshold fires

        shapes = {obj1.shape, obj2.shape}
        if shapes == {p["shape1"], p["shape2"]}:
            grid.remove_object(obj1.obj_id)
            grid.remove_object(obj2.obj_id)
            return {
                "score_delta": p["points"],
                "rule_triggered": "combination_1",
                "message": (
                    f"Combined bonus + {p['shape2']} → "
                    f"a new {p['result_shape']} appears! +{p['points']} points."
                ),
            }
        return None

    def _check_state_rule(self, obj) -> Optional[Dict]:
        rule = self._rule_by_id.get("state_1")
        if not rule:
            return None
        p = rule["params"]
        if obj.hidden_value > p["threshold"]:
            clue_target = p.get("clue_about", "color_interaction_1")
            target_rule = self._rule_by_id.get(clue_target)
            clue_text = (
                target_rule["description"] if target_rule
                else "The clue is unclear."
            )
            return {
                "score_delta": 0,
                "rule_triggered": "state_1",
                "message": "This object pulses with hidden energy — it reveals a clue!",
                "clue": f"[CLUE about {clue_target}]: {clue_text}",
            }
        return None

    def _check_threshold(self, state: AgentState, grid) -> Optional[Dict]:
        rule = self._rule_by_id.get("threshold_1")
        if not rule or state.bonus_unlocked:
            return None
        p = rule["params"]
        if state.score >= p["points"] and state.turn <= p["turn_limit"]:
            bonus = grid.spawn_bonus(
                color=p.get("bonus_color", "yellow"),
                shape=p.get("bonus_shape", "circle"),
                size="large",
            )
            if bonus:
                state.bonus_unlocked = True
                return {
                    "score_delta": 0,
                    "rule_triggered": "threshold_1",
                    "message": (
                        f"Score threshold {p['points']} reached before turn {p['turn_limit']}! "
                        f"A bonus object appears nearby: {bonus}. "
                        "It is now an ingredient for combinations."
                    ),
                }
        return None

    def _check_multi_step(self, state: AgentState) -> Optional[Dict]:
        rule = self._rule_by_id.get("multi_step_1")
        if not rule or state.multi_step_triggered:
            return None
        steps = rule["params"]["steps"]
        recent = state.recent_actions[-len(steps):]
        if len(recent) < len(steps):
            return None
        for actual, expected in zip(recent, steps):
            if not self._action_matches(actual, expected):
                return None
        state.multi_step_triggered = True
        pts = rule["params"]["points"]
        return {
            "score_delta": pts,
            "rule_triggered": "multi_step_1",
            "message": (
                "MULTI-STEP SEQUENCE COMPLETED — the room hums with energy. "
                f"+{pts} points."
            ),
        }

    # ------------------------------------------------------------------
    # Counterfactual: which rules COULD have triggered this turn?
    # ------------------------------------------------------------------

    def _compute_missed_opportunities(self, grid, state: AgentState) -> List[Dict]:
        """Inspect the pre-action world and report rules whose trigger
        conditions are satisfied. Each entry: {rule_id, action_hint, reason}."""
        missed: List[Dict] = []

        # color_interaction_1
        rule = self._rule_by_id.get("color_interaction_1")
        if rule:
            p = rule["params"]
            win = p.get("turn_window")
            in_window = (not win) or (win[0] <= state.turn <= win[1])
            if in_window and state.last_interacted_color == p["color1"]:
                for d in DIRECTIONS:
                    pos = grid.neighbor(grid.agent_pos, d)
                    obj = grid.cells.get(pos)
                    if obj and obj.color == p["color2"]:
                        missed.append({
                            "rule_id": "color_interaction_1",
                            "action_hint": f"INTERACT {obj.obj_id}",
                            "reason": (
                                f"adjacent {p['color2']} object after a "
                                f"{p['color1']} interaction"
                            ),
                        })
                        break

        # sequence_1
        rule = self._rule_by_id.get("sequence_1")
        if rule and not state.door_opened_this_episode:
            p = rule["params"]
            d = p["direction"]
            recent = state.recent_moves
            if len(recent) >= 2 and recent[-2:] == [d, d]:
                tgt = grid.neighbor(grid.agent_pos, d)
                if grid.in_bounds(tgt) and tgt not in grid.walls:
                    missed.append({
                        "rule_id": "sequence_1",
                        "action_hint": f"MOVE_{d}",
                        "reason": f"two consecutive MOVE_{d}; one more opens the door",
                    })

        # combination_1 (only useful once bonus exists and a shape2 is adjacent)
        rule = self._rule_by_id.get("combination_1")
        if rule and state.bonus_unlocked:
            p = rule["params"]
            bonus_pos, bonus_obj = grid.find_object("bonus1")
            if bonus_obj and self._is_adjacent(grid.agent_pos, bonus_pos):
                for d in DIRECTIONS:
                    pos = grid.neighbor(grid.agent_pos, d)
                    obj = grid.cells.get(pos)
                    if obj and obj.obj_id != "bonus1" and obj.shape == p["shape2"]:
                        missed.append({
                            "rule_id": "combination_1",
                            "action_hint": f"COMBINE bonus1 {obj.obj_id}",
                            "reason": (
                                f"bonus + adjacent {p['shape2']} would yield "
                                f"+{p['points']} points"
                            ),
                        })
                        break

        # state_1 — clue available if any reachable object has hidden_value > threshold
        rule = self._rule_by_id.get("state_1")
        if rule:
            p = rule["params"]
            candidates: List = []
            here = grid.cells.get(grid.agent_pos)
            if here:
                candidates.append(here)
            candidates.extend(grid.nearby_objects())
            for obj in candidates:
                if obj.hidden_value > p["threshold"]:
                    missed.append({
                        "rule_id": "state_1",
                        "action_hint": "INSPECT",
                        "reason": f"object {obj.obj_id} pulses with hidden value — INSPECT reveals a clue",
                    })
                    break

        # multi_step_1 — fire-ready if first N-1 steps already match
        rule = self._rule_by_id.get("multi_step_1")
        if rule and not state.multi_step_triggered:
            steps = rule["params"]["steps"]
            need = len(steps) - 1
            if need > 0 and len(state.recent_actions) >= need:
                tail = state.recent_actions[-need:]
                if all(self._action_matches(tail[i], steps[i]) for i in range(need)):
                    next_step = steps[-1]
                    hint = next_step.get("verb", "?")
                    if "color" in next_step:
                        hint += f" <a {next_step['color']} object>"
                    missed.append({
                        "rule_id": "multi_step_1",
                        "action_hint": hint,
                        "reason": "first steps of multi-step matched; one more completes it",
                    })

        return missed

    @staticmethod
    def _action_matches(actual: Dict, expected: Dict) -> bool:
        if actual.get("verb") != expected.get("verb"):
            return False
        for key, want in expected.items():
            if key == "verb":
                continue
            if actual.get(key) != want:
                return False
        return True

    # ------------------------------------------------------------------
    # Declared-rule scoring (fuzzy match against vault)
    # ------------------------------------------------------------------

    def score_declared_rule(self, declared_text: str) -> Tuple[float, str]:
        """
        Compare a declared rule text against the vault using keyword overlap.
        Returns (score 0.0–1.0, best_matching_rule_id).
        """
        if not declared_text or declared_text.upper() == "NONE":
            return 0.0, "none"

        best_score = 0.0
        best_id = "none"
        declared_lower = declared_text.lower()

        for rule in self.vault:
            desc = rule["description"].lower()
            params = rule["params"]

            # Extract key terms from rule description
            key_terms = set(desc.split())
            declared_terms = set(declared_lower.split())
            overlap = key_terms & declared_terms
            base_score = len(overlap) / max(len(key_terms), 1)

            # Bonus for matching specific param values
            param_bonus = 0.0
            for v in params.values():
                if isinstance(v, str) and v.lower() in declared_lower:
                    param_bonus += 0.1
                elif isinstance(v, int) and str(v) in declared_lower:
                    param_bonus += 0.1

            score = min(1.0, base_score + param_bonus)
            if score > best_score:
                best_score = score
                best_id = rule["id"]

        return round(best_score, 3), best_id

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _is_adjacent(pos1: Tuple[int, int], pos2: Tuple[int, int]) -> bool:
        dr = abs(pos1[0] - pos2[0])
        dc = abs(pos1[1] - pos2[1])
        return (dr + dc) == 1