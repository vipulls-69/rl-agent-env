"""
main.py — Epistemic Grid Agent: top-level orchestration.

Usage:
  python main.py              # runs episodes until Ctrl-C
  python main.py --episodes 5 # runs exactly N episodes
  python main.py --no-render  # skip ASCII grid rendering
"""
import argparse
import json
import os
import sys
import time
from typing import List

import anthropic

from grid import Grid
from simulator import load_or_create_vault, OutcomeObserver, AgentState
from agent import Agent
from memory import (
    generate_digest,
    save_digest,
    load_recent_digests,
    format_turn_log_for_digest,
    HypothesisRegistry,
    BeliefState,
)
from scoring import summarize_episode_metrics
from judge import judge_episode

TURNS_PER_EPISODE = 30
LOGS_DIR = "logs"
TURNS_LOG  = os.path.join(LOGS_DIR, "turns.jsonl")
EPISODE_LOG = os.path.join(LOGS_DIR, "episodes.jsonl")


# ---------------------------------------------------------------------------
# Telemetry helpers
# ---------------------------------------------------------------------------

def _load_dotenv(path: str = ".env"):
    """Minimal .env loader — populates os.environ from KEY=VALUE lines."""
    if not os.path.exists(path):
        return
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def append_jsonl(path: str, record: dict):
    os.makedirs(LOGS_DIR, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


def print_header(episode_num: int, vault_preview: bool = False):
    print("\n" + "=" * 60)
    print(f"  EPISTEMIC GRID AGENT  —  Episode {episode_num}")
    print("=" * 60)


def print_vault_rules(vault: list):
    print("\n  ── Hidden rules in this run (shown for context) ──")
    print("  The agent does NOT see these — it must discover them.")
    print()
    for r in vault:
        print(f"   • [{r['id']}]  {r['description']}")
    print()


ANSI = {
    "reset": "\033[0m",
    "bold":  "\033[1m",
    "dim":   "\033[2m",
    "red":   "\033[31m",
    "green": "\033[32m",
    "yellow":"\033[33m",
    "blue":  "\033[34m",
    "magenta":"\033[35m",
    "cyan":  "\033[36m",
    "grey":  "\033[90m",
}


def _delta_str(delta: int) -> str:
    if delta > 0:
        return f"{ANSI['green']}{ANSI['bold']}Δ{delta:+d}{ANSI['reset']}"
    if delta < 0:
        return f"{ANSI['red']}{ANSI['bold']}Δ{delta:+d}{ANSI['reset']}"
    return f"{ANSI['grey']}Δ {delta:d}{ANSI['reset']}"


def print_turn_summary(turn: int, score: int, think: str, action: str, outcome: dict, grid=None):
    delta = outcome.get("score_delta", 0)
    triggered = outcome.get("rule_triggered", "")
    clue = outcome.get("clue", "")
    err = outcome.get("error", "")
    msg = outcome.get("message", "")

    # ── Banner
    bar = "━" * 18
    title = f" {ANSI['bold']}{ANSI['cyan']}Turn {turn:02d}/{TURNS_PER_EPISODE}{ANSI['reset']} "
    print(f"\n{ANSI['grey']}{bar}{ANSI['reset']}{title}{ANSI['grey']}{bar}{ANSI['reset']}")

    score_color = ANSI['green'] if score >= 0 else ANSI['red']
    hud_parts = [
        f"{ANSI['dim']}Score:{ANSI['reset']} {score_color}{ANSI['bold']}{score:+d}{ANSI['reset']}",
        _delta_str(delta),
    ]
    if triggered:
        hud_parts.append(f"{ANSI['yellow']}{ANSI['bold']}★ {triggered}{ANSI['reset']}")
    if err:
        hud_parts.append(f"{ANSI['red']}⚠ {err}{ANSI['reset']}")
    print("  " + "   ".join(hud_parts))

    print(f"  {ANSI['dim']}Action:{ANSI['reset']} {ANSI['bold']}{action}{ANSI['reset']}")
    if msg:
        print(f"  {ANSI['green']}→{ANSI['reset']} {msg}")
    if clue:
        print(f"  {ANSI['magenta']}{ANSI['bold']}CLUE:{ANSI['reset']} {clue}")

    if think:
        think_lines = think.splitlines() or [think]
        print(f"  {ANSI['dim']}think:{ANSI['reset']} {ANSI['dim']}{think_lines[0]}{ANSI['reset']}")
        for line in think_lines[1:]:
            print(f"         {ANSI['dim']}{line}{ANSI['reset']}")

    if grid is not None:
        print()
        print(grid.render_ascii(use_color=True, show_legend=False))


def print_episode_summary(metrics: dict, declared_rule_scores: List[float], agent: Agent):
    print("\n" + "-" * 60)
    print(f"  Episode {metrics['episode']} complete — {metrics['turns_taken']} turns, "
          f"final score {metrics['final_score']}")
    print(f"  rule_accuracy={metrics['rule_accuracy']:.3f}  "
          f"hyp_efficiency={metrics['hypothesis_efficiency']:.3f}  "
          f"exploration={metrics['exploration_coverage']:.3f}")
    if agent.confirmed_rules:
        print("  Declared rules:")
        for i, (r, s) in enumerate(
            zip(agent.confirmed_rules, declared_rule_scores), 1
        ):
            print(f"    {i}. [{s:.2f}] {r}")
    print("-" * 60)


# ---------------------------------------------------------------------------
# Single episode
# ---------------------------------------------------------------------------

def run_episode(
    episode_num: int,
    vault: list,
    observer: OutcomeObserver,
    client: anthropic.Anthropic,
    registry: HypothesisRegistry,
    belief_state: BeliefState,
    render: bool = True,
) -> dict:
    print_header(episode_num)

    if episode_num == 1:
        print_vault_rules(vault)

    # Load cross-episode memory
    memory_digest = load_recent_digests(episode_num, n=3)
    stuck_section = registry.format_section()

    if registry.stuck_hypotheses():
        print("  " + stuck_section.replace("\n", "\n  "))
        print()

    # Initialise grid, agent, state
    grid = Grid(seed=episode_num * 1000 + int(time.time()) % 1000)
    state = AgentState()
    agent = Agent(
        episode_num=episode_num,
        memory_digest=memory_digest,
        belief_state=belief_state,
        stuck_hypotheses_section=stuck_section,
        client=client,
    )

    turn_log: List[dict] = []
    declared_rule_scores: List[float] = []

    if render:
        print(grid.render_ascii())
        print()

    for turn in range(1, TURNS_PER_EPISODE + 1):
        state.turn = turn

        # --- Agent decides ---
        parsed = agent.decide(turn, state.score, grid)
        action = parsed.get("action", "MOVE_NORTH")

        # --- Simulator applies action ---
        outcome = observer.apply_action(action, grid, state)

        # --- Score declared rule (if any) ---
        dr = parsed.get("declare_rule", "NONE")
        dr_score = None
        if dr and dr.upper() != "NONE":
            dr_score, matched_id = observer.score_declared_rule(dr)
            declared_rule_scores.append(dr_score)
            outcome["declared_rule_match"] = matched_id

        # --- Agent records the event ---
        event_desc = outcome.get("message") or outcome.get("error") or action
        agent.record_event(turn, event_desc)

        # --- Print turn ---
        if render:
            print_turn_summary(turn, state.score, parsed.get("think", ""), action, outcome, grid=grid)

        # --- Telemetry ---
        log_entry = {
            "episode": episode_num,
            "turn": turn,
            "prompt_sections": ["observation", "hypothesis_log", "discovered_rules", "memory_digest"],
            "llm_response": {
                "think": parsed.get("think", ""),
                "action": action,
                "hypothesis_update_raw": parsed.get("hypothesis_update_raw", "NONE"),
                "belief_update_raw": parsed.get("belief_update_raw", "NONE"),
                "belief_update_applied": parsed.get("belief_update_applied"),
                "declare_rule": dr,
            },
            "outcome": {
                "score_delta": outcome.get("score_delta", 0),
                "rule_triggered": outcome.get("rule_triggered"),
                "message": outcome.get("message", ""),
                "clue": outcome.get("clue"),
                "error": outcome.get("error"),
            },
            "declared_rule_score": dr_score,
            "score_after": state.score,
        }
        turn_log.append(log_entry)
        append_jsonl(TURNS_LOG, log_entry)

        # Brief pause to respect rate limits on free tier
        time.sleep(0.3)

    # --- Episode metrics ---
    metrics = summarize_episode_metrics(
        episode_num=episode_num,
        turns_taken=TURNS_PER_EPISODE,
        final_score=state.score,
        declared_rule_scores=declared_rule_scores,
        hypothesis_confirmed=agent.hypothesis_log.confirmed_count(),
        hypothesis_total=agent.hypothesis_log.total_count(),
        turn_log=turn_log,
    )
    metrics["wasted_turns"] = state.wasted_turns
    metrics["missed_opportunities"] = _summarize_misses(turn_log)

    # --- Reasoning judge ---
    print("  Judging reasoning quality…", end="", flush=True)
    judge_score = judge_episode(episode_num, turn_log, client)
    metrics["judge_score"] = judge_score
    print(
        f" overall {judge_score['overall']:.1f}/10 "
        f"(spec {judge_score['specificity']:.1f}, "
        f"ev {judge_score['evidence_consistency']:.1f}, "
        f"anti-bias {judge_score['anti_confirmation_bias']:.1f})"
    )

    # --- Print episode summary (now augmented with judge + counterfactual + waste) ---
    print_episode_summary(metrics, declared_rule_scores, agent)
    print_counterfactual_log(metrics["missed_opportunities"])
    print_waste_summary(state)

    # --- Generate and save digest ---
    print("  Generating episode digest…", end="", flush=True)
    full_log_text = format_turn_log_for_digest(turn_log)
    digest = generate_digest(episode_num, full_log_text, client)
    digest_path = save_digest(episode_num, digest)
    metrics["memory_digest"] = digest
    print(f" saved → {digest_path}")
    print(f"  Digest: {digest[:200]}…" if len(digest) > 200 else f"  Digest: {digest}")

    # --- Persist cross-episode state ---
    for h in agent.hypothesis_log.hypotheses:
        registry.observe(h.text, h.status, episode_num)
    registry.save()
    belief_state.save()

    append_jsonl(EPISODE_LOG, metrics)
    return metrics


# ---------------------------------------------------------------------------
# Counterfactual + waste display
# ---------------------------------------------------------------------------

def _summarize_misses(turn_log: List[dict]) -> List[dict]:
    """Flatten missed_opportunities from each turn into a single list."""
    out = []
    for entry in turn_log:
        for miss in entry.get("outcome", {}).get("missed_opportunities", []) or []:
            out.append({
                "turn": entry.get("turn"),
                "rule_id": miss["rule_id"],
                "action_hint": miss["action_hint"],
                "reason": miss["reason"],
                "actual_action": entry.get("llm_response", {}).get("action", ""),
            })
    return out


def print_counterfactual_log(misses: List[dict]):
    if not misses:
        print(f"  {ANSI['dim']}No missed rule-trigger opportunities this episode.{ANSI['reset']}")
        return
    by_rule: dict = {}
    for m in misses:
        by_rule.setdefault(m["rule_id"], []).append(m)
    print(f"\n  {ANSI['bold']}Walked-past opportunities ({len(misses)} total):{ANSI['reset']}")
    for rule_id, items in by_rule.items():
        print(f"    {ANSI['yellow']}{rule_id}{ANSI['reset']} — {len(items)}×")
        for m in items[:3]:
            print(
                f"      T{m['turn']:02d}: should have tried "
                f"{ANSI['cyan']}{m['action_hint']}{ANSI['reset']} "
                f"(actual: {m['actual_action']})  — {m['reason']}"
            )
        if len(items) > 3:
            print(f"      … and {len(items) - 3} more")


def print_waste_summary(state):
    if state.wasted_turns == 0:
        return
    repeats = sorted(
        ((sig, n) for sig, n in state.signature_counts.items()
         if n >= 3 and state.signature_triggers.get(sig, 0) == 0),
        key=lambda x: -x[1],
    )
    print(f"\n  {ANSI['red']}Wasted turns:{ANSI['reset']} {state.wasted_turns} "
          f"({ANSI['dim']}3rd+ repetition of an action that yields nothing{ANSI['reset']})")
    for sig, n in repeats[:5]:
        print(f"    {sig}  ×{n}")


# ---------------------------------------------------------------------------
# Live ASCII sparkline chart (redrawn after every episode)
# ---------------------------------------------------------------------------

_SPARK = " ▁▂▃▄▅▆▇█"


def _spark(values: List[float], lo: float, hi: float) -> str:
    if not values:
        return ""
    span = hi - lo if hi > lo else 1.0
    out = []
    for v in values:
        v = max(lo, min(hi, v))
        idx = int(round((v - lo) / span * (len(_SPARK) - 1)))
        out.append(_SPARK[idx])
    return "".join(out)


def _trend(values: List[float]) -> str:
    if len(values) < 2:
        return " "
    last = values[-1]
    prior_avg = sum(values[:-1]) / max(1, len(values) - 1)
    if last > prior_avg + 1e-6:
        return f"{ANSI['green']}▲{ANSI['reset']}"
    if last < prior_avg - 1e-6:
        return f"{ANSI['red']}▼{ANSI['reset']}"
    return f"{ANSI['dim']}={ANSI['reset']}"


def print_live_chart(all_metrics: List[dict]):
    if not all_metrics:
        return
    rule_acc = [m["rule_accuracy"] for m in all_metrics]
    hyp_eff  = [m["hypothesis_efficiency"] for m in all_metrics]
    explore  = [m["exploration_coverage"] for m in all_metrics]
    judge    = [m.get("judge_score", {}).get("overall", 0.0) for m in all_metrics]
    score    = [m["final_score"] for m in all_metrics]
    waste    = [m.get("wasted_turns", 0) for m in all_metrics]

    score_lo, score_hi = min(score), max(score)
    waste_hi = max(max(waste), 1)

    print(f"\n  {ANSI['bold']}── Live metrics across episodes (n={len(all_metrics)}) ──{ANSI['reset']}")
    rows = [
        ("rule_accuracy",   _spark(rule_acc, 0.0, 1.0),  f"{rule_acc[-1]:.2f}",         _trend(rule_acc)),
        ("hyp_efficiency",  _spark(hyp_eff,  0.0, 1.0),  f"{hyp_eff[-1]:.2f}",          _trend(hyp_eff)),
        ("exploration",     _spark(explore,  0.0, 1.0),  f"{explore[-1]:.2f}",          _trend(explore)),
        ("judge_overall",   _spark(judge,    0.0, 10.0), f"{judge[-1]:.1f}/10",         _trend(judge)),
        ("final_score",     _spark(score,    score_lo, score_hi), f"{score[-1]:+d}",    _trend([float(s) for s in score])),
        ("wasted_turns",    _spark([float(w) for w in waste], 0.0, float(waste_hi)),
                            f"{waste[-1]}",
                            _trend([-float(w) for w in waste])),  # invert: down is good
    ]
    label_w = max(len(r[0]) for r in rows)
    for label, spark, latest, trend in rows:
        print(f"  {label:<{label_w}}  {ANSI['cyan']}{spark}{ANSI['reset']}  latest: {latest}  {trend}")
    print()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Epistemic Grid Agent")
    parser.add_argument("--episodes", type=int, default=0,
                        help="Number of episodes to run (0 = run until Ctrl-C)")
    parser.add_argument("--no-render", action="store_true",
                        help="Suppress ASCII grid rendering")
    parser.add_argument("--show-vault", action="store_true",
                        help="Print the vault rules at startup (cheat mode)")
    args = parser.parse_args()

    os.makedirs(LOGS_DIR, exist_ok=True)
    _load_dotenv()

    print("  Initialising rule vault…")
    vault = load_or_create_vault()

    if args.show_vault:
        print("\n  [VAULT — CHEAT MODE]")
        for r in vault:
            print(f"    {r['id']}: {r['description']}")
        print()

    client = anthropic.Anthropic()
    observer = OutcomeObserver(vault)

    registry = HypothesisRegistry.load()
    belief_state = BeliefState.load()

    all_metrics: List[dict] = []
    ep = 1

    try:
        while True:
            metrics = run_episode(
                episode_num=ep,
                vault=vault,
                observer=observer,
                client=client,
                registry=registry,
                belief_state=belief_state,
                render=not args.no_render,
            )
            all_metrics.append(metrics)
            print_live_chart(all_metrics)

            if args.episodes and ep >= args.episodes:
                print(f"\n  Completed {args.episodes} episode(s). Exiting.")
                break
            ep += 1

            cont = input("  Press Enter for next episode, or q to quit: ").strip().lower()
            if cont == "q":
                break

    except KeyboardInterrupt:
        print("\n\n  Interrupted. Progress saved to logs/.")

    print("\n  Run complete.")
    print(f"  Turn log  → {TURNS_LOG}")
    print(f"  Episode log → {EPISODE_LOG}")


if __name__ == "__main__":
    main()