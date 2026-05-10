# Epistemic Grid Agent

An LLM-driven agent that discovers hidden rules in a 7×7 grid environment through experimentation. The system measures whether the agent reasons rigorously — forming concrete hypotheses, testing them, and updating beliefs from evidence — rather than only whether it accumulates points. It is structured as a closed loop of agent, simulator, persistent memory, and an independent judge.

## The task

Each episode places the agent in a regenerated grid populated with objects that have three visible properties (color, shape, size) and one hidden integer value. A fixed rule vault — generated once and never shown to the agent — defines what actions yield points or trigger world changes. The agent has 30 turns to interact with the room, form hypotheses, and declare the rules it has discovered. Episodes share long-term memory but each episode's grid layout is fresh.

## Hidden rule vault

The vault contains six rule types. Their parameters are randomised at vault creation and persisted in `rules/vault.json` with a schema version; bumping the schema invalidates stale vaults so mechanics stay in sync with code.

- **color_interaction** — interacting with a `colorB` object immediately after a `colorA` object yields points. The rule has a turn-window (turns 1–15) and silently stops firing after that, forcing the agent to detect temporal decay.
- **sequence** — three consecutive moves in a specific direction open the door.
- **combination** — combining the bonus object with an object of a specific shape produces a new shape and high points. Combination is locked until the threshold rule has fired; without the bonus in the room, COMBINE silently does nothing. This is an explicit rule dependency the agent must discover.
- **state** — inspecting an object whose hidden value exceeds a threshold reveals a clue about another rule.
- **threshold** — reaching N points before turn 20 spawns the bonus object (which is also the combination ingredient).
- **multi_step** — an exact three-action sequence (INTERACT a specific colour, then INSPECT, then MOVE in a specific direction) yields points. Steps must be consecutive; the rule fires once per episode.

Object size is visible but referenced by no rule — it is a red herring that inflates the hypothesis space.

## Agent loop

Each turn the agent receives a structured prompt with up to six labelled sections:

1. **Current observation** — turn number, score, position, adjacent cells, recent events.
2. **Hypothesis log** — every hypothesis the agent has added this episode, with TESTING/CONFIRMED/REFUTED status and per-turn evidence lists.
3. **Confirmed rules** — rules the agent has explicitly declared this episode.
4. **Cross-episode memory** — concatenation of the last three episode digests.
5. **Belief state** — probability distributions over rule variants for four slots (color_interaction pair, sequence direction, combination shape pair, threshold bin), persisted across episodes.
6. **Stuck hypotheses** — hypotheses that have appeared in three or more episodes without ever being confirmed; the agent is asked to retire or rephrase them.

The agent must reply in five labelled lines: `THINK`, `ACTION`, `HYPOTHESIS_UPDATE` (ADD/CONFIRM/REFUTE/NONE), `BELIEF_UPDATE` (slot variant ±N, applied to the persistent counts), and `DECLARE_RULE`. Anything else is rejected by the parser.

## Simulator

The outcome observer parses the action, mutates the grid (movement, interaction, inspection, combination), and evaluates the rule vault. Before resolving the action it snapshots a list of **missed opportunities** — rules whose trigger conditions are satisfied at this turn — by enumerating per-rule preconditions against the pre-action world. After the action resolves, any miss whose rule was not actually triggered is attached to the outcome, producing a counterfactual log of what the agent walked past.

The simulator also maintains a coarse **action signature** (`MOVE_NORTH`, `INTERACT bs1`, `COMBINE bonus1+rs2`, `INSPECT`) and counts repetitions. Once a signature has been used three or more times without ever triggering a rule, every further occurrence increments a `wasted_turns` counter — a direct measure of how often the agent retries a pattern that has already produced nothing.

## Cross-episode learning

Three persistent stores live under `memory/`:

- **Episode digests** — at episode end an LLM summariser produces a ≤200-token digest. The turn log is split into an EARLIER section and a LAST 10 TURNS section, and the prompt explicitly weights the late section more heavily, since refined reasoning typically appears near the end. The last three digests are injected into the next episode's prompt.
- **Hypothesis registry** — every hypothesis text is normalised (stop-word removal plus a crude suffix stemmer) and matched against existing entries by token-set Jaccard similarity. Matching entries merge counts and episode lists rather than duplicating. A hypothesis seen in three or more distinct episodes without ever being confirmed is flagged as **stuck** and surfaced in the next episode's prompt.
- **Belief state** — four slots, each with a finite set of variants, store evidence counts that the agent updates by emitting `BELIEF_UPDATE` lines. Counts are clamped and Laplace-smoothed into a probability distribution before being shown back to the agent. The state survives across episodes, so beliefs accumulate evidence rather than restarting.

## Observability

After every episode the system computes:

- **Three improvement metrics** — rule accuracy (mean fuzzy match between declared rules and the vault), hypothesis efficiency (confirmed / total), exploration coverage (fraction of rule-type spaces meaningfully probed).
- **Judge score** — a separate LLM call reads the per-turn THINK/ACTION/outcome trace and rates reasoning quality on three axes 0–10: specificity (concrete and falsifiable hypotheses), evidence consistency (alignment with what was actually observed), and anti-confirmation-bias (does the agent refute and pivot when contradicted). The judge's response is parsed defensively and degrades to zeros on malformed output.
- **Counterfactual log** — the missed-opportunity entries attached during the episode, grouped by rule, showing the action the agent took versus the action that would have triggered the rule.
- **Wasted-turn count** — the integer from the simulator, plus a list of the worst-offending action signatures.

A live ASCII sparkline chart redraws after every episode, with one row each for rule accuracy, hypothesis efficiency, exploration, judge overall, final score, and wasted turns. Each row shows a sparkline, the latest value, and a trend arrow against the prior mean (the waste arrow is inverted so down is good).

## Setup and running

1. Create a virtual environment and install dependencies:

   ```
   python -m venv .venv
   .venv/bin/pip install -r requirments.txt
   ```

2. Add `ANTHROPIC_API_KEY=sk-...` to a `.env` file in the project root. The orchestrator loads it at startup; no key is hardcoded anywhere in source.

3. Run:

   ```
   .venv/bin/python main.py                  # episodes until Ctrl-C
   .venv/bin/python main.py --episodes 5     # exactly 5 episodes
   .venv/bin/python main.py --no-render      # suppress per-turn grid rendering
   .venv/bin/python main.py --show-vault     # print the vault rules (debug only)
   ```

The first episode prints the vault rules so a viewer can follow what the agent must discover; the agent never sees them.

## Tuning knobs

- `TURNS_PER_EPISODE` (`main.py`) — episode length.
- `VAULT_SCHEMA_VERSION` (`simulator.py`) — bump when changing the rule schema; existing vaults regenerate.
- `LATE_TURN_FOCUS` (`memory.py`) — how many trailing turns the digest prompt emphasises.
- `STUCK_THRESHOLD_EPISODES` and `STUCK_SIMILARITY` (`memory.py`) — how aggressively to flag recurring hypotheses.
- `SLOT_VARIANTS` (`memory.py`) — finite variant sets for the belief state. Add new slots here if new rule types need probabilistic tracking.

## Logs

Two append-only JSONL files live under `logs/`:

- `turns.jsonl` — one record per turn, with the full LLM response, the simulator outcome (including `missed_opportunities` and `wasted_repetition` flags), and the running score.
- `episodes.jsonl` — one record per episode, including the three improvement metrics, the judge subscores, the wasted-turn count, the counterfactual list, and the digest text.

These are the source of truth for any post-hoc analysis; nothing displayed in the terminal is lost.
