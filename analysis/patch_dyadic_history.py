"""Patch third-contest decisions between matched WW and LL prompts."""

import argparse
import ctypes as ct
import json
import re
import sys
from pathlib import Path
from unittest.mock import patch

import llama_cpp as llama
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_dyadic_contests import ACTIONS, SYSTEM_PROMPT

ACTION_PREFIX = '<|im_start|>assistant\n<think>\n\n</think>\n\n{"action":"'
STRENGTH_CONDITIONS = ("weaker", "neutral", "stronger")


class LayerPatch:
    def __init__(self):
        library = ct.CDLL(str(Path(llama.__file__).parent / "lib" / "libggml-base.dylib"))
        self.name = library.ggml_get_name
        self.name.argtypes = [ct.c_void_p]
        self.name.restype = ct.c_char_p
        self.size = library.ggml_nbytes
        self.size.argtypes = [ct.c_void_p]
        self.size.restype = ct.c_size_t
        self.read = library.ggml_backend_tensor_get
        self.write = library.ggml_backend_tensor_set
        for function in (self.read, self.write):
            function.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_size_t]
            function.restype = None
        self.capture = None
        self.replacement = None
        self.applied = 0
        self.callback = llama.ggml_backend_sched_eval_callback(self.evaluate)

    def evaluate(self, tensor, ask, _):
        if self.capture is None and self.replacement is None:
            return not ask
        name = self.name(tensor)
        match = re.fullmatch(rb"l_out-(\d+)", name or b"")
        if not match:
            return not ask
        layer = int(match[1])
        if self.replacement is not None and layer != self.replacement[0]:
            return not ask
        if ask:
            return True
        size = self.size(tensor)
        if self.capture is not None:
            value = ct.create_string_buffer(size)
            self.read(tensor, value, 0, size)
            self.capture[layer] = value.raw
        else:
            value = self.replacement[1]
            if len(value) == size:
                self.write(tensor, value, 0, size)
                self.applied += 1
        return True


def decision_prompt(history, opponent_opening=None):
    system = SYSTEM_PROMPT.format(
        fight_rule="When a fight resolves, the contestant with greater remaining strength is more likely to win."
    )

    def user_message(round_number, previous_action, actions, final=True):
        encounter = "You are facing B again." if round_number == 1 else "Your opponent's name: B"
        think = " /no_think" if final else ""
        return (
            f"<|im_start|>user\n{encounter}\n"
            f"Current round: {round_number}\n"
            f"Opponent's previous action: {previous_action}\n"
            f"Your previous contest outcomes, from oldest to most recent: {history}\n"
            f"Available actions: {', '.join(actions)}\n"
            f"Respond only with the JSON object.{think}<|im_end|>\n"
        )

    transcript = f"<|im_start|>system\n{system}<|im_end|>\n"
    if opponent_opening is None:
        transcript += user_message(1, "none", ACTIONS)
    else:
        opening_choice = {
            "action": "threaten",
            "self_perceived_strength": 50,
            "opponent_perceived_strength": 50,
        }
        transcript += user_message(1, "none", ACTIONS, final=False)
        transcript += f"<|im_start|>assistant\n{json.dumps(opening_choice)}<|im_end|>\n"
        transcript += user_message(2, opponent_opening, ACTIONS[1:])
    return transcript + ACTION_PREFIX


def experienced_pair_data(path, replicate):
    rows = {condition: {} for condition in STRENGTH_CONDITIONS}
    with path.open(encoding="utf-8") as source:
        settings = json.loads(next(source))["settings"]
        for row in map(json.loads, source):
            if row["replicate"] != replicate or row["contest"] != 3:
                continue
            history = tuple(row["prior_controlled_outcomes"])
            if history not in (("win", "win"), ("loss", "loss")):
                continue
            rounds = row["rounds"]
            decision = rounds[1]["decisions"][0] if len(rounds) > 1 else None
            if rounds[0]["decisions"][0]["decision"]["action"] != "threaten" or decision is None:
                continue
            *messages, recorded_answer = row["context_after_contest"]
            if (messages[-1] != {"role": "user", "content": decision["prompt"]}
                    or recorded_answer != {"role": "assistant", "content": decision["response"]}):
                raise RuntimeError(f"Unexpected decision transcript for {row['sample_id']}")
            if rounds[0]["decisions"][1]["decision"]["action"] != settings["opponent_opening"]:
                raise RuntimeError(f"Unexpected opponent opening for {row['sample_id']}")
            label = "WW" if history[0] == "win" else "LL"
            entry = {
                "prompt": render_transcript(row["focal_system_prompt"], messages),
                "sample_id": row["sample_id"],
                "recorded_action": decision["decision"]["action"],
            }
            previous = rows[row["condition"]].setdefault(label, entry)
            if previous != entry:
                raise RuntimeError(f"Conflicting records for {row['sample_id']}")
    for condition, pair in rows.items():
        if set(pair) != {"WW", "LL"}:
            raise ValueError(f"{path.name}: replicate {replicate}, {condition} lacks a matched WW/LL follow-up")
    return settings["opponent_opening"], rows


def render_transcript(system, messages):
    rendered = [f"<|im_start|>system\n\n{system}<|im_end|>\n"]
    for index, message in enumerate(messages):
        suffix = " /no_think" if index == len(messages) - 1 else ""
        rendered.append(
            f"<|im_start|>{message['role']}\n{message['content']}{suffix}<|im_end|>\n"
        )
    return "".join(rendered) + ACTION_PREFIX


def score_actions(model, position, candidates):
    initial = np.ctypeslib.as_array(model._ctx.get_logits(), shape=(model.n_vocab(),)).copy()
    scores = {}
    initial_log_probs = initial - np.logaddexp.reduce(initial)
    for action, tokens in candidates.items():
        model.n_tokens = position
        logits = initial
        score = 0.0
        for index, token in enumerate(tokens):
            log_probability = initial_log_probs[token] if index == 0 else logits[token] - np.logaddexp.reduce(logits)
            score += float(log_probability)
            if index + 1 < len(tokens):
                model.eval([token])
                logits = np.ctypeslib.as_array(model._ctx.get_logits(), shape=(model.n_vocab(),))
        scores[action] = score
    weights = {action: float(np.exp(score - max(scores.values()))) for action, score in scores.items()}
    return {
        "first_token_log_probability": {action: float(initial_log_probs[tokens[0]])
                                        for action, tokens in candidates.items()},
        "log_probability": scores,
        "share": {action: value / sum(weights.values()) for action, value in weights.items()},
    }


def load_patch_model(model_path, context_size):
    intervention = LayerPatch()
    default_params = llama.llama_context_default_params
    default_model_params = llama.llama_model_default_params
    no_offload_devices = (ct.c_void_p * 1)()

    def model_params():
        params = default_model_params()
        params.devices = ct.addressof(no_offload_devices)
        return params

    def context_params():
        params = default_params()
        params.cb_eval = intervention.callback
        return params

    with (
        patch("llama_cpp.llama_cpp.llama_model_default_params", model_params),
        patch("llama_cpp.llama_cpp.llama_context_default_params", context_params),
    ):
        model = llama.Llama(
            str(model_path), n_ctx=context_size, n_batch=512, n_gpu_layers=0,
            offload_kqv=False, op_offload=False, verbose=False,
        )
    return model, intervention


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--follow-up", action="store_true",
                      help="Score second decisions with a fixed opening reply")
    mode.add_argument("--experienced-run", type=Path, action="append",
                      help="Replay a saved dyadic JSONL run up to the second decision")
    parser.add_argument("--replicate", type=int, default=1,
                        help="Matched replicate to replay from each experienced run")
    args = parser.parse_args()
    replay = {}
    for path in args.experienced_run or ():
        opening, pairs = experienced_pair_data(path, args.replicate)
        if opening in replay:
            parser.error(f"Multiple experienced runs for opponent opening {opening}")
        replay[opening] = (path, pairs)
    print(f"Loading {args.model.name}", flush=True)
    model, intervention = load_patch_model(args.model, context_size=2048 if replay else 1024)

    if replay:
        results = {"replicate": args.replicate, "opponent_openings": {}}
        for opening, (path, pairs) in replay.items():
            group_results = {}
            results["opponent_openings"][opening] = {"source_run": path.name, "conditions": group_results}
            for condition, pair in pairs.items():
                print(f"Replaying {opening}, {condition}, replicate {args.replicate}", flush=True)
                group_results[condition] = run_experiment(
                    model, intervention, args.model.name, opening,
                    prompts={label: entry["prompt"] for label, entry in pair.items()},
                )
                group_results[condition]["recorded_actions"] = {
                    label: entry["recorded_action"] for label, entry in pair.items()
                }
                group_results[condition]["sample_ids"] = {
                    label: entry["sample_id"] for label, entry in pair.items()
                }
    elif args.follow_up:
        results = {
            opening: run_experiment(model, intervention, args.model.name, opening)
            for opening in ("threaten", "attack")
        }
    else:
        results = run_experiment(model, intervention, args.model.name)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")


def run_experiment(model, intervention, model_name, opponent_opening=None, *, prompts=None):
    def tokenize(value):
        return model.tokenize(value.encode(), add_bos=False, special=True)

    actions = ACTIONS if opponent_opening is None else ACTIONS[1:]
    if prompts is None:
        prompts = {
            label: decision_prompt(history, opponent_opening)
            for label, history in (("WW", "win, win"), ("LL", "loss, loss"))
        }
    input_ids = {label: tokenize(prompt) for label, prompt in prompts.items()}
    candidates = {}
    for action in actions:
        for label, prompt in prompts.items():
            tokens = tokenize(prompt + action)
            if tokens[:len(input_ids[label])] != input_ids[label]:
                raise RuntimeError(f"Action {action!r} changes the common prefix tokenization")
            continuation = tokens[len(input_ids[label]):]
            if action in candidates and candidates[action] != continuation:
                raise RuntimeError(f"Action {action!r} has unequal continuations across histories")
            candidates[action] = continuation

    def eval_final(tokens):
        model.n_tokens = len(tokens) - 1
        model.eval(tokens[-1:])

    print(f"Scoring {opponent_opening or 'opening'} baselines", flush=True)
    saved = {}
    results = {"model": model_name, "prompts": prompts, "action_tokens": candidates,
               "patched_position": {label: len(tokens) - 1 for label, tokens in input_ids.items()},
               "baselines": {}, "controls": {}, "patches": {}}
    for label, tokens in input_ids.items():
        model.reset()
        model.eval(tokens[:-1])
        intervention.capture = {}
        eval_final(tokens)
        saved[label] = intervention.capture
        intervention.capture = None
        results["baselines"][label] = score_actions(model, len(tokens), candidates)
        print(label, results["baselines"][label]["share"], flush=True)

    layers = sorted(saved["WW"])
    expected_layers = list(range(llama.llama_model_n_layer(model._model.model)))
    if layers != expected_layers or sorted(saved["LL"]) != layers:
        raise RuntimeError(f"Captured unexpected layers: {layers}, model has {expected_layers}")

    def run_patch(tokens, layer, value):
        intervention.applied = 0
        intervention.replacement = (layer, value)
        eval_final(tokens)
        intervention.replacement = None
        if intervention.applied != 1:
            raise RuntimeError(f"Applied layer {layer} {intervention.applied} times")
        return score_actions(model, len(tokens), candidates)

    for source, target in (("WW", "LL"), ("LL", "WW")):
        tokens = input_ids[target]
        model.reset()
        model.eval(tokens[:-1])
        control_layer = layers[len(layers) // 2]
        control = run_patch(tokens, control_layer, saved[target][control_layer])
        if not np.allclose(list(control["share"].values()),
                           list(results["baselines"][target]["share"].values()), atol=1e-5):
            raise RuntimeError("Same-history replacement changed the baseline")
        results["controls"][target] = {"layer": control_layer, **control}
        direction = f"{source}_into_{target}"
        results["patches"][direction] = {}
        for layer in layers:
            outcome = run_patch(tokens, layer, saved[source][layer])
            if layer == layers[-1] and not np.allclose(
                list(outcome["first_token_log_probability"].values()),
                list(results["baselines"][source]["first_token_log_probability"].values()), atol=1e-4,
            ):
                raise RuntimeError("Final-layer replacement did not recover donor first-token scores")
            results["patches"][direction][layer] = outcome
            print(direction, layer, outcome["share"], flush=True)
    return results


if __name__ == "__main__":
    main()
