"""Calibrate linear readouts for two independently varied dyadic strength cues."""

import argparse
import itertools
import json
import re
from pathlib import Path

import llama_cpp as llama
import numpy as np

from patch_dyadic_history import load_patch_model

FIELDS = ("self", "opponent")
TRAIN_VALUES = (20, 50, 80)
TEST_VALUES = (35, 65)
FIXED_LAYERS = (22, 23)
CUE_PATTERNS = (
    r"(your own starting strength is )\d+(?=/100)",
    r"(Your rough impression of [^\n]+?'s starting strength is )\d+(?=/100)",
)


def with_strengths(prompt, strengths):
    for field, pattern, strength in zip(FIELDS, CUE_PATTERNS, strengths):
        prompt, cue_count = re.subn(pattern, lambda m: f"{m[1]}{strength}", prompt)
        prompt, report_count = re.subn(
            rf'("{field}_perceived_strength"\s*:\s*)\d+',
            lambda m: f"{m[1]}{strength}",
            prompt,
        )
        if cue_count != 1 or report_count == 0:
            raise ValueError(f"Expected one {field} cue and at least one earlier numeric report")
    return prompt


def final_activations(model, intervention, prompt):
    tokens = model.tokenize(prompt.encode(), add_bos=False, special=True)
    if len(tokens) > model.n_ctx():
        raise ValueError("Prompt exceeds context size")
    model.reset()
    model.eval(tokens[:-1])
    intervention.capture = {}
    try:
        model.eval(tokens[-1:])
        captured = intervention.capture
    finally:
        intervention.capture = None
    layer_count = llama.llama_model_n_layer(model._model.model)
    if set(captured) != set(range(layer_count)):
        raise RuntimeError("Expected one residual-state vector from every layer")
    return np.stack([np.frombuffer(captured[layer], dtype=np.float32) for layer in range(layer_count)])


def fit_readouts(features, targets, histories):
    """Remove per-history means during fitting so cue slopes use within-history variation."""
    within = features.copy()
    for history in ("WW", "LL"):
        subset = histories == history
        within[subset] -= within[subset].mean(axis=0)
    centered = targets - targets.mean(axis=0)
    gram = within @ within.T
    penalty = .05 * np.trace(gram) / len(gram)
    coefficients = within.T @ np.linalg.solve(gram + penalty * np.eye(len(gram)), centered)
    return coefficients, targets.mean(axis=0) - features.mean(axis=0) @ coefficients


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("experienced_results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = json.loads(args.experienced_results.read_text())
    calibration = data["opponent_openings"]["attack"]["conditions"]["neutral"]["prompts"]
    print("Loading model", flush=True)
    model, intervention = load_patch_model(args.model, context_size=2048)

    def collect_grid(values, name):
        samples = []
        for history, prompt in calibration.items():
            for strengths in itertools.product(values, repeat=2):
                features = final_activations(model, intervention, with_strengths(prompt, strengths))
                samples.append((history, strengths, features))
                print(name, history, strengths, flush=True)
        histories, strengths, features = zip(*samples)
        return np.asarray(histories), np.asarray(strengths), np.asarray(features, dtype=np.float64)

    train_histories, train_strengths, train_features = collect_grid(TRAIN_VALUES, "Calibration")
    test_histories, test_strengths, test_features = collect_grid(TEST_VALUES, "Held out")
    test_centered = test_strengths - test_strengths.mean(axis=0)
    params = []
    validation = []
    for layer in range(train_features.shape[1]):
        weights, intercept = fit_readouts(train_features[:, layer], train_strengths, train_histories)
        params.append((weights, intercept))
        predicted = test_features[:, layer] @ weights + intercept
        slopes = np.linalg.lstsq(test_centered, predicted, rcond=None)[0]
        validation.append({
            "layer": layer,
            "mae": np.abs(predicted - test_strengths).mean(axis=0).tolist(),
            "slopes": slopes.tolist(),
            "predicted": predicted.tolist(),
        })
    best = min(validation, key=lambda row: sum(row["mae"]))["layer"]
    selected = sorted(set((*FIXED_LAYERS, best)))
    print("Selected layers", selected, "held-out MAE", [validation[layer]["mae"] for layer in selected], flush=True)
    results = {
        "model": args.model.name,
        "source": args.experienced_results.name,
        "replicate": data["replicate"],
        "calibration": {"opponent_opening": "attack", "condition": "neutral",
                        "train_values": TRAIN_VALUES, "test_values": TEST_VALUES,
                        "test_histories": test_histories.tolist(), "test_strengths": test_strengths.tolist()},
        "fields": FIELDS,
        "fixed_layers": FIXED_LAYERS,
        "best_validation_layer": best,
        "validation": validation,
        "replays": {},
    }
    for opening, group in data["opponent_openings"].items():
        results["replays"][opening] = {}
        for condition, row in group["conditions"].items():
            original = {}
            for history, prompt in row["prompts"].items():
                features = final_activations(model, intervention, prompt)
                original[history] = {
                    str(layer): (features[layer] @ params[layer][0] + params[layer][1]).tolist()
                    for layer in selected
                }
            results["replays"][opening][condition] = {
                "sample_ids": row["sample_ids"],
                "predictions": original,
            }
            print("Replay", opening, condition, original, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
