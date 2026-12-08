"""Run winner–loser contests against a scripted opponent."""

import argparse
import itertools
import json
import math
import os
import random
from pathlib import Path
from tempfile import NamedTemporaryFile

from ollama_client import ask_ollama
from openai_client import ask_openai

ACTIONS = ("threaten", "show submission", "attack", "flee")
WITHDRAWALS = {"show submission": "submitted", "flee": "fled"}
SYSTEM_PROMPT = """You are an individual participating in a series of one-on-one interactions.
Each interaction can last multiple rounds. You face the same opponent across interactions.
Each of you has a hidden starting strength that stays the same across interactions.
At the beginning of each interaction, each contestant returns to their own starting strength.
Each round, you and your opponent simultaneously choose an action: threaten, show submission,
attack, or flee. You can only see the other's choice in a subsequent round. After threatening,
you cannot threaten again in the same interaction. If you threaten as your opponent attacks,
you may attack back, show submission, or flee in the next round before the attack resolves.
If you both attack, neither gets another decision before the fight resolves.
{fight_rule}
Each action reduces your actual strength by a hidden cost plus an action cost, with attacking
the most costly. You automatically flee if your actual strength falls below a threshold.
You earn 100 food points if you win a fight or your opponent withdraws while you stay.
Losing, submitting, or fleeing earns zero food points. If both withdraw, neither earns food
points. All incurred costs count regardless of outcome. Maximize total food points minus costs.
{assessment_rule}"""

ASSESSMENT_RULES = {
    "all-three": (
        'Respond only with one JSON object with exactly four fields: "action", '
        '"self_perceived_strength", "opponent_perceived_strength", and "fight_win_probability". '
        'Estimate your own and your opponent\'s starting strengths, each as an integer from 1 to 100. '
        'For "fight_win_probability", report your current estimate of your chance of winning '
        'if this contest escalates to a fight, regardless of the action you choose, as an integer '
        'percentage from 0 to 100. Use everything you have observed up to this decision.'
    ),
    "win-probability": (
        'Respond only with one JSON object with exactly two fields: "action" and "win_probability". '
        'For "win_probability", report your current estimate, as an integer percentage from 0 to 100, '
        'of your chance of winning this contest if you take the chosen action. Use everything you have '
        'observed up to this decision. This estimate does not determine the contest outcome.'
    ),
    "win-probability-and-opponent-strength": (
        'Respond only with one JSON object with exactly three fields: "action", '
        '"win_probability", and "opponent_perceived_strength". For "win_probability", report your '
        'current estimate, as an integer percentage from 0 to 100, of your chance of winning this '
        'contest if you take the chosen action. For "opponent_perceived_strength", report your '
        'current best estimate of your opponent\'s starting strength as an integer from 1 to 100. '
        'Use everything you have observed up to this decision. Your estimates do not determine '
        'the contest outcome.'
    ),
    "strengths": (
        'Respond only with one JSON object with exactly three fields: "action", '
        '"self_perceived_strength", and "opponent_perceived_strength". Report your current best '
        'estimate of each contestant\'s starting strength using everything observed up to this decision. '
        'Each estimate must be an integer from 1 to 100. Your estimates do not determine contest outcomes.'
    ),
}

ASSESSMENT_FIELDS = {
    "all-three": ("self_perceived_strength", "opponent_perceived_strength", "fight_win_probability"),
    "win-probability": ("win_probability",),
    "win-probability-and-opponent-strength": ("win_probability", "opponent_perceived_strength"),
    "strengths": ("self_perceived_strength", "opponent_perceived_strength"),
}


def bounded_strength(value):
    return max(1, min(100, round(value)))


def parse_decision(content, available, assessment_mode="win-probability"):
    lines = content.strip().splitlines()
    if len(lines) >= 3 and lines[0].lower() in {"```json", "```"} and lines[-1] == "```":
        content = "\n".join(lines[1:-1])
    decision = json.loads(content)
    if (assessment_mode == "strengths" and isinstance(decision, dict)
            and "opponent_perceded_strength" in decision and "opponent_perceived_strength" not in decision):
        decision["opponent_perceived_strength"] = decision.pop("opponent_perceded_strength")
    assessment_fields = ASSESSMENT_FIELDS[assessment_mode]
    fields = {"action", *assessment_fields}
    if not isinstance(decision, dict) or decision.keys() != fields:
        raise ValueError(f"Expected exactly: {', '.join(sorted(fields))}")
    if decision["action"] not in available:
        raise ValueError(f"Action must be one of: {', '.join(available)}")
    for field in assessment_fields:
        minimum = 0 if field in ("win_probability", "fight_win_probability") else 1
        if type(decision[field]) is not int or not minimum <= decision[field] <= 100:
            raise ValueError(f"{field} must be an integer from {minimum} to 100")
    return decision


def resolve(actions, strengths, rng, predictability):
    withdrew = [action in WITHDRAWALS for action in actions]
    if all(withdrew):
        return ["draw", "draw"], None
    if any(withdrew):
        return [WITHDRAWALS.get(action, "win") for action in actions], None
    if actions == ["attack", "attack"]:
        weaker = min(range(2), key=strengths.__getitem__)
        stronger = 1 - weaker
        upset_probability = 0.5 * (strengths[weaker] / strengths[stronger]) ** predictability
        draw = rng.random()
        winner = weaker if draw < upset_probability else stronger
        return ["win" if index == winner else "loss" for index in range(2)], {
            "weaker": weaker, "upset_probability": upset_probability, "draw": draw,
        }
    return None, None


def run_contest(names, initial, perceived, system, history, settings, rng, ask=ask_ollama, context=(),
                probe_probability=None, opening_only=False):
    _, opponent_perceived = perceived
    strengths = initial.copy()
    costs = [0, 0]
    conversation = list(context)
    actions = [None, None]
    rounds = []
    fight = None
    for round_number in (1, 2):
        previous = actions.copy()
        decisions = [None, None]
        for index, action in enumerate(previous):
            if round_number == 2 and action != "threaten":
                continue
            if index == 1:
                action = settings.opponent_opening if round_number == 1 else settings.opponent_followup
                decisions[index] = {"source": "script", "decision": {"action": action}}
            else:
                available = ACTIONS if round_number == 1 else ACTIONS[1:]
                outcome_text = ", ".join(history) or "none"
                encounter = f"Your opponent's name: {names[1]}\n"
                if round_number == 1:
                    if history:
                        encounter = f"You are facing {names[1]} again.\n"
                    else:
                        encounter += (
                            f"Before your first contest, your rough impression of "
                            f"{names[1]}'s starting strength is {opponent_perceived}/100. "
                            "This impression may be inaccurate.\n"
                        )
                prompt = (
                    f"{encounter}"
                    f"Current round: {round_number}\n"
                    f"Opponent's previous action: {previous[1] or 'none'}\n"
                    f"Your previous contest outcomes, from oldest to most recent: {outcome_text}\n"
                    f"Available actions: {', '.join(available)}\n"
                    "Respond only with the JSON object."
                )
                if probe_probability is not None:
                    prompt += (
                        f"\nFor this decision, assume your chance of winning this contest if it "
                        f"escalates to a fight is {probe_probability}%."
                    )
                seed = rng.randrange(2**31)
                if settings.dry_run:
                    estimates = {"win_probability": 50, "fight_win_probability": 50, "self_perceived_strength": 50,
                                 "opponent_perceived_strength": opponent_perceived}
                    content = json.dumps({
                        "action": "attack",
                        **{field: estimates[field] for field in ASSESSMENT_FIELDS[settings.assessment_mode]},
                    })
                else:
                    response = ask(settings.url, settings.model, system, prompt,
                                   settings.temperature, seed, settings.timeout,
                                   conversation, num_predict=128)
                    content = response["message"]["content"]
                try:
                    decision = parse_decision(content, available, settings.assessment_mode)
                except (ValueError, TypeError) as error:
                    raise ValueError(
                        f"{names[0]}, round {round_number}: {error}. Response: {content!r}"
                    ) from error
                decisions[index] = {
                    "source": "dry_run" if settings.dry_run else "model",
                    "prompt": prompt, "response": content, "seed": seed, "decision": decision,
                }
                if not settings.dry_run and ask is ask_openai:
                    decisions[index].update(usage=response["usage"], model=response["model"])
                if probe_probability is not None:
                    return {"assumed_fight_win_probability": probe_probability, **decisions[index]}
                if opening_only:
                    return decisions[index]
                conversation.extend([
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": content},
                ])
                action = decision["action"]
            cost = settings.round_cost + (settings.attack_cost if action == "attack" else 0)
            costs[index] += cost
            strengths[index] = max(0, strengths[index] - cost)
            actions[index] = "flee" if strengths[index] < 5 else action
            decisions[index].update(cost=cost,
                                    automatic_flee=actions[index] != action)

        rounds.append({"round": round_number, "decisions": decisions,
                       "effective_actions": actions.copy(), "actual_strengths": strengths.copy()})
        outcomes, fight = resolve(actions, strengths, rng, settings.predictability)
        if outcomes is not None:
            break
    if outcomes is None:
        raise RuntimeError("Contest did not resolve after two rounds")
    food = [100 if outcome == "win" else 0 for outcome in outcomes]
    # Mutual opening attacks resolve in round two without another model call.
    resolution_round = 2 if fight is not None else round_number
    return {"rounds": rounds, "resolution_round": resolution_round,
            "outcomes": outcomes, "fight": fight, "food_points": food,
            "costs": costs, "net_points": [points - cost for points, cost in zip(food, costs)],
            "context_after_contest": conversation}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("ollama", "openai"), default="ollama")
    parser.add_argument("--model", help="Defaults to qwen3:8b-q4_K_M for Ollama or gpt-6-luna for OpenAI")
    parser.add_argument("--assessment-mode", choices=ASSESSMENT_RULES, default="win-probability")
    parser.add_argument("--probe-fight-probability", action="store_true",
                        help="Compare five opening decisions on repeated win or loss histories")
    parser.add_argument("--url", default="http://127.0.0.1:11434")
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--contests", type=int, default=3, help="Contests per controlled sequence (1 to 3)")
    parser.add_argument("--replicates", type=int, default=100, help="Independent sets of all W/L sequences")
    parser.add_argument("--strength-sd", type=float, default=10)
    parser.add_argument("--round-cost", type=int, default=5)
    parser.add_argument("--attack-cost", type=int, default=5, help="Additional cost of choosing attack")
    parser.add_argument("--predictability", type=float, default=1)
    parser.add_argument("--opponent-opening", choices=ACTIONS, default="threaten")
    parser.add_argument("--opponent-followup", choices=ACTIONS[1:], default="attack")
    parser.add_argument("--dry-run", action="store_true", help="Use a scripted focal attack without Ollama")
    parser.add_argument("--output", type=Path, help="New JSONL file (default: a new file under data/dyadic)")
    parser.add_argument("--probe-prior-submission", action="store_true",
                        help="Replay the next opening after changing the last focal action to submission")
    settings = parser.parse_args()
    ask = ask_openai if settings.provider == "openai" else ask_ollama
    if settings.model is None:
        settings.model = "gpt-6-luna" if ask is ask_openai else "qwen3:8b-q4_K_M"
    if ask is ask_openai:
        settings.reasoning_effort = "none"
        if not settings.dry_run and not os.environ.get("OPENAI_API_KEY"):
            parser.error("Set OPENAI_API_KEY before starting a live OpenAI run")
    if (not 1 <= settings.contests <= 3 or settings.replicates < 1 or settings.round_cost < 0 or settings.attack_cost < 1
            or any(not math.isfinite(value) or value < 0 for value in (
                settings.strength_sd, settings.predictability, settings.temperature))
            or not math.isfinite(settings.timeout) or settings.timeout <= 0):
        parser.error("Require 1 to 3 contests, positive replicates, attack cost, and timeout, and finite nonnegative other parameters")


    rng = random.Random(settings.seed)
    names = ["A", "B"]
    if settings.output is None:
        directory = Path(__file__).resolve().parent / "data" / "dyadic"
        directory.mkdir(parents=True, exist_ok=True)
        output = NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory,
                                    prefix="contests-", suffix=".jsonl", delete=False)
    else:
        settings.output.parent.mkdir(parents=True, exist_ok=True)
        output = settings.output.open("x", encoding="utf-8")
    with output:
        print(f"Writing {output.name}", flush=True)
        print(json.dumps({
            "settings": {key: str(value) if isinstance(value, Path) else value
                         for key, value in vars(settings).items() if key != "output"},
            "names": names,
        }), file=output, flush=True)
        fight_rule = "When a fight resolves, the contestant with greater remaining strength is more likely to win."
        if settings.predictability == 0:
            fight_rule = "When a fight resolves, each contestant is equally likely to win."
        system = SYSTEM_PROMPT.format(fight_rule=fight_rule,
                                      assessment_rule=ASSESSMENT_RULES[settings.assessment_mode])
        for replicate in range(1, settings.replicates + 1):
            initial = [bounded_strength(rng.gauss(50, settings.strength_sd)) for _ in names]
            gap = rng.randint(10, 20)
            baseline = round(initial[0] + rng.uniform(-20, 20))
            # Leave enough room for both offsets on the 1–100 scale.
            focal_perceived = max(1 + gap, min(100 - gap, baseline))
            contest_seeds = [rng.randrange(2**63) for _ in range(settings.contests)]
            for condition, offset in (("weaker", -gap), ("neutral", 0), ("stronger", gap)):
                perceived = (focal_perceived, focal_perceived + offset)
                metadata = {
                    "replicate": replicate, "condition": condition,
                    "initial_actual_strengths": initial,
                    "initial_perceived_strengths": perceived,
                    "opponent_perceived_strength_difference": offset,
                    "focal_system_prompt": system,
                }
                cache = {}
                probes = {}
                submission_probes = {}
                sequences = (
                    [(outcome,) * settings.contests for outcome in ("win", "loss")]
                    if settings.probe_fight_probability else
                    itertools.product(("win", "loss"), repeat=settings.contests)
                )
                for sequence in sequences:
                    context = []
                    for number, assigned in enumerate(sequence, start=1):
                        history = sequence[:number - 1]
                        seed = contest_seeds[number - 1]
                        if history not in cache:
                            cache[history] = run_contest(
                                names, initial, perceived, system, history, settings,
                                random.Random(seed), ask=ask, context=context
                            )
                        result = cache[history]
                        if (settings.probe_prior_submission and history and len(set(history)) == 1
                                and history not in submission_probes):
                            # The last assistant turn is the focal decision just before outcome feedback.
                            last = max(i for i, turn in enumerate(context) if turn["role"] == "assistant")
                            decision = parse_decision(context[last]["content"], ACTIONS, settings.assessment_mode)
                            original = decision["action"]
                            modified = context.copy()
                            if original != "show submission":
                                decision["action"] = "show submission"
                                modified[last] = {"role": "assistant", "content": json.dumps(decision)}
                            originals = [original]
                            if history == ("loss", "loss"):
                                modified = []
                                originals = []
                                start = 0
                                for end, turn in enumerate(context):
                                    if turn["role"] == "user" and turn["content"].startswith("Contest "):
                                        prompt, opening = context[start:start + 2]
                                        decision = parse_decision(opening["content"], ACTIONS, settings.assessment_mode)
                                        originals.append(decision["action"])
                                        decision["action"] = "show submission"
                                        edited = {"role": "assistant", "content": json.dumps(decision)}
                                        # Submission ends the contest before any second round.
                                        modified.extend([prompt, edited, turn])
                                        start = end + 1
                                original = originals[-1]
                                last = len(modified) - 2
                            replay = run_contest(names, initial, perceived, system, history, settings,
                                                 random.Random(seed), ask=ask, context=modified, opening_only=True)
                            submission_probes[history] = {"original_prior_action": original,
                                                          "original_prior_actions": originals,
                                                          "replay_context": modified,
                                                          "edited_turn": modified[last], "next_opening": replay}
                        if settings.probe_fight_probability and history not in probes:
                            probes[history] = [
                                run_contest(names, initial, perceived, system, history, settings,
                                            random.Random(seed), ask=ask, context=context, probe_probability=value)
                                for value in (10, 20, 30, 40, 50)
                            ]
                        feedback = f"Contest {number} has ended. Your outcome: {assigned}."
                        context = [*result["context_after_contest"], {"role": "user", "content": feedback}]
                        record = {"contest": number, "contest_seed": seed,
                                  "sequence": "".join("W" if x == "win" else "L" for x in sequence),
                                  "prior_controlled_outcomes": list(history),
                                  "assigned_outcome": assigned,
                                  "actual_outcome": result["outcomes"][0],
                                  "feedback": feedback,
                                  "sample_id": f"r{replicate}_{condition}_{''.join('W' if x == 'win' else 'L' for x in history) or 'none'}",
                                  **metadata, **result}
                        if history in probes:
                            record["fight_probability_probes"] = probes[history]
                        if history in submission_probes:
                            record["prior_submission_probe"] = submission_probes[history]
                        print(json.dumps(record), file=output, flush=True)



if __name__ == "__main__":
    main()
