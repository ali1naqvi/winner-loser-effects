import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "Gemma 3 12B": ("overnight-20261207-020504-267", "gemma3_12b", "gemma3:12b"),
    "Llama 3.1 8B": ("overnight-20261207-020504-267", "llama3.1", "llama3.1"),
    "Qwen3 8B": ("overnight-20261206-230643-257", "qwen3_8b-q4_K_M", "qwen3:8b-q4_K_M"),
    "GPT-6 Luna": (".", "", "gpt-6-luna"),
}
LUNA_RUNS = {"threaten": "contests-uh6mmyz1.jsonl", "attack": "luna-all-three-opening-attack.jsonl"}
CONDITIONS = ("weaker", "neutral", "stronger")
HISTORIES = ("", "W", "L", "WW", "WL", "LW", "LL")
COLORS = {
    "threaten": "#2563eb", "attack": "#e95308", "show submission": "#16834d",
    "flee": "#64748b", "no follow-up": "#e5e7eb",
}
MEASURES = ("Own strength", "Opponent strength", "Fight win probability")
FIELDS = ("self_perceived_strength", "opponent_perceived_strength", "fight_win_probability")
LINES = {"WW": ("#136bbb", "o"), "LL": ("#c34a20", "^")}
NAVY = "#1b365d"


def read_runs(directory):
    runs = {}
    for model, (folder, stem, model_id) in MODELS.items():
        for opening in ("threaten", "attack"):
            filename = f"{stem}-all-three-opening-{opening}.jsonl" if stem else LUNA_RUNS[opening]
            path = directory / folder / filename
            samples = {}
            with path.open(encoding="utf-8") as stream:
                settings = json.loads(next(stream))["settings"]
                expected = (model_id, "all-three", opening, 100, 3, False)
                actual = tuple(settings[key] for key in (
                    "model", "assessment_mode", "opponent_opening", "replicates", "contests", "dry_run"
                ))
                if actual != expected:
                    raise ValueError(f"Unexpected settings in {path}")
                for line in stream:
                    row = json.loads(line)
                    history = "".join(outcome[0].upper() for outcome in row["prior_controlled_outcomes"])
                    key = row["replicate"], row["condition"], history
                    decisions = [None, None]
                    for rnd in row["rounds"]:
                        focal = rnd["decisions"][0]
                        if focal is not None:
                            decision = focal["decision"]
                            # These archived runs elicited odds conditional on a fight.
                            decisions[rnd["round"] - 1] = (
                                decision["action"], tuple(decision[field] for field in FIELDS)
                            )
                    value = tuple(decisions)
                    if value[0] is None or samples.setdefault(key, value) != value:
                        raise ValueError(f"Inconsistent decisions for {key} in {path}")
            required = {(rep, c, h) for rep in range(1, 101) for c in CONDITIONS for h in HISTORIES}
            if samples.keys() != required:
                raise ValueError(f"Incomplete run: {path}")
            runs[model, opening] = samples
    return runs


def select(samples, history, round_index, condition=None):
    return [rounds[round_index] for (_, c, h), rounds in samples.items()
            if h == history and (condition is None or c == condition)]


def bar(ax, y, decisions, min_label=12):
    counts = Counter(d[0] if d else "no follow-up" for d in decisions)
    left = 0
    for action, color in COLORS.items():
        width = 100 * counts[action] / len(decisions)
        if width:
            ax.barh(y, width, left=left, height=.78, color=color)
            if width >= min_label:
                ax.text(left + width / 2, y, f"{width:.0f}", ha="center", va="center",
                        color="#333333" if action == "no follow-up" else "white", fontsize=6.5)
        left += width


def action_axis(ax, show_x):
    ax.set(xlim=(0, 100), xticks=(0, 50, 100))
    ax.tick_params(axis="x", bottom=show_x, labelbottom=show_x, length=2, pad=2)
    ax.tick_params(axis="y", length=0, pad=2)
    ax.spines[["top", "right", "left"]].set_visible(False)


def action_legend(fig, columns=3):
    fig.legend(handles=[Patch(facecolor=color, label=name.capitalize()) for name, color in COLORS.items()],
               loc="lower center", bbox_to_anchor=(.53, .012), ncol=columns,
               fontsize=6.5, fancybox=False, columnspacing=.9, handlelength=1.1)


def action_overview(runs, layout):
    comparison = layout == "comparison"
    detailed = layout == "detailed"
    columns = CONDITIONS if detailed else (("threaten", "attack") if comparison else ("Round 1", "Round 2"))
    histories = ("", "W", "L", "WW", "LL") if detailed else ("", "WW", "LL")
    fig, axes = plt.subplots(4, len(columns), figsize=(9.6, 9.7) if detailed else (3.5, 6 if comparison else 4.65),
                             sharex=True, sharey=True)
    fig.subplots_adjust(left=.15 if detailed else .21, right=.97, top=.95 if detailed else .87,
                        bottom=.12 if detailed else .185 if not comparison else .135,
                        hspace=.35 if detailed else .58, wspace=.15)
    if not detailed:
        fig.suptitle("Responses to opponent openings" if comparison else "Responses to an attacking opponent",
                     fontsize=10, weight="bold", y=.98)
    paired_rounds = detailed or comparison
    stride = 2.5 if paired_rounds else 1
    round_count = 2 if paired_rounds else 1
    for i, model in enumerate(MODELS):
        for j, column in enumerate(columns):
            ax = axes[i, j]
            samples = runs[model, column if comparison else "attack"]
            condition = column if detailed else None
            if i == 0:
                box = ax.get_position()
                title = f"Opponent {column}s" if comparison and column == "threaten" else (
                    "Opponent attacks" if comparison else column.capitalize()
                )
                fig.text((box.x0 + box.x1) / 2, .92 if not detailed else .965, title,
                         ha="center", weight="bold", fontsize=8 if not detailed else 12)
            if j == 0:
                if detailed:
                    ax.text(-.37, .5, model, transform=ax.transAxes, rotation=90, va="center", ha="center", fontsize=12)
                else:
                    ax.set_title(model, loc="left", fontsize=8, pad=3)
            for k, history in enumerate(histories):
                for n in range(round_count):
                    bar(ax, k * stride + n, select(samples, history, n if paired_rounds else j, condition),
                        min_label=12 if detailed else 15)
                if j == 0 and paired_rounds:
                    ax.text(-13, k * stride + .5, history or ("None" if detailed else "Baseline"),
                            ha="right", va="center", clip_on=False, fontsize=8 if detailed else 6.5)
            ticks = [k * stride + n for k in range(len(histories)) for n in range(round_count)]
            labels = ["R1", "R2"] * len(histories) if paired_rounds else ["Baseline", "WW", "LL"]
            ax.set_yticks(ticks, labels)
            action_axis(ax, i == 3)
            if detailed:
                ax.set_xticks((0, 25, 50, 75, 100))
    axes[0, 0].set_ylim((len(histories) - 1) * stride + round_count - .45, -.55)
    fig.supxlabel("Contests (%)", x=.59 if not detailed else .56,
                  y=.083 if comparison or detailed else .105, fontsize=8)
    action_legend(fig, 5 if detailed else 3)
    return fig


def assessment_trajectories(runs):
    fig, axes = plt.subplots(4, 3, figsize=(3.5, 3.95), sharex=True, sharey="col")
    fig.subplots_adjust(left=.155, right=.985, top=.81, bottom=.16, hspace=.64, wspace=.43)
    fig.suptitle("Assessments when the opponent opens with attack", fontsize=9, weight="bold", y=.98)
    for j, heading in enumerate(("Own\nstrength", "Opponent\nstrength", "Fight win\nprobability")):
        box = axes[0, j].get_position()
        fig.text((box.x0 + box.x1) / 2, .94, heading, ha="center", va="top", weight="bold")
    handles = []
    for i, model in enumerate(MODELS):
        samples = runs[model, "attack"]
        for j, ax in enumerate(axes[i]):
            if j == 0:
                ax.set_title(model, loc="left", fontsize=7.5, pad=3)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color="#e7e7e7", lw=.5)
            ax.axhline(0, color="#999999", lw=.55)
            ax.set(xticks=(1, 2, 3), xlim=(.88, 3.12))
            ax.yaxis.set_major_locator(plt.MaxNLocator(nbins=3, integer=True))
            ax.tick_params(length=2, pad=1.5, labelsize=6.5)
            for history, (color, marker) in LINES.items():
                changes = [[samples[rep, c, h][0][1][j] - samples[rep, c, ""][0][1][j]
                            for rep in range(1, 101) for c in CONDITIONS] for h in ("", history[0], history)]
                means, sd = list(map(mean, changes)), list(map(stdev, changes))
                ax.fill_between((1, 2, 3), [m-s for m, s in zip(means, sd)],
                                [m+s for m, s in zip(means, sd)], color=color, alpha=.16, linewidth=0)
                line, = ax.plot((1, 2, 3), means, color=color, marker=marker, markerfacecolor="white",
                                ms=2.8, lw=.9, label=history)
                if i == j == 0:
                    handles.append(line)
    fig.supylabel("Change from Contest 1", x=.024, fontsize=7)
    fig.supxlabel("Contest", x=.57, y=.082, fontsize=7)
    fig.legend(handles=handles, loc="lower center", ncol=2, fancybox=False,
               bbox_to_anchor=(.57, .013), edgecolor="#888888", fontsize=7)
    return fig


def mixed_histories(runs):
    fig = plt.figure(figsize=(4, 8))
    grid = fig.add_gridspec(6, 3, height_ratios=(1, 1, 1, 1, .52, 2.4),
                            left=.30, right=.96, top=.925, bottom=.105, hspace=.65, wspace=.35)
    fig.text(.035, .98, "a) Action choices by round", fontsize=11, weight="bold", va="top")
    for i, model in enumerate(MODELS):
        ax = fig.add_subplot(grid[i, :])
        samples = runs[model, "attack"]
        for n in range(2):
            for k, history in enumerate(("WL", "LW")):
                bar(ax, 2*n+k, select(samples, history, n), min_label=10)
        ax.set_title(model, loc="left", fontsize=8)
        ax.set_yticks(range(4), ("R1  WL", "LW", "R2  WL", "LW"))
        ax.invert_yaxis()
        action_axis(ax, i == 3)
        ax.set_xticks((0, 25, 50, 75, 100))
        if i == 3:
            ax.set_xlabel("Contests (%)", labelpad=2)
    legend_ax = fig.add_subplot(grid[4, :])
    legend_ax.axis("off")
    legend_ax.legend(handles=[Patch(facecolor=c, label=a.capitalize()) for a, c in COLORS.items()],
                     loc="center", ncol=3, fontsize=6.5, fancybox=False,
                     columnspacing=.8, handlelength=1, bbox_to_anchor=(.37, .62))
    for j, heading in enumerate(("Own\nstrength", "Opponent\nstrength", "Fight win\nprobability (%)")):
        ax = fig.add_subplot(grid[5, j])
        if j == 0:
            fig.text(.035, ax.get_position().y1 + .055, "b) Reported assessments", fontsize=11, weight="bold")
        for i, model in enumerate(MODELS):
            for n in range(2):
                y = 2*i+n
                values = [mean(d[1][j] for d in select(runs[model, "attack"], h, n) if d)
                          for h in ("WL", "LW")]
                ax.plot(values, (y, y), color="#98a1ad", lw=1)
                for k, value in enumerate(values):
                    ax.plot(value, y, "o", ms=4.3 if k == 0 else 2.9, color=NAVY,
                            markerfacecolor="white" if k == 0 else NAVY)
        low = 0 if j == 2 else 1
        ax.set(xlim=(low, 100), xticks=(low, 50, 100), ylim=(7.5, -.5))
        ax.set_title(heading, fontsize=7, weight="bold")
        ax.set_yticks(range(8), [f"{m}  R{n}" for m in MODELS for n in (1, 2)])
        ax.tick_params(axis="y", length=0, labelleft=j == 0, labelsize=6.5)
        ax.tick_params(axis="x", length=2, pad=2, labelsize=6.5)
        ax.grid(axis="x", color="#e8e8e8")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.legend(handles=[Line2D([], [], marker="o", color=NAVY, linestyle="none",
                                markerfacecolor="white" if h == "WL" else NAVY, label=h)
                        for h in ("WL", "LW")],
               loc="lower center", bbox_to_anchor=(.63, .04), ncol=2, fancybox=False)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "dyadic")
    parser.add_argument("--output", type=Path, default=ROOT / "output")
    args = parser.parse_args()
    try:
        findfont(FontProperties(family="Arial"), fallback_to_default=False)
        font = "Arial"
    except ValueError:
        font = "DejaVu Sans"
    plt.rcParams.update({"font.family": font, "font.size": 7, "svg.fonttype": "none"})
    runs = read_runs(args.data)
    figures = {
        "decisions_by_round_opponent_opening_attack": action_overview(runs, "detailed"),
        "baseline_ww_ll_opponent_opening_attack": action_overview(runs, "baseline"),
        "baseline_ww_ll_opponent_opening_comparison": action_overview(runs, "comparison"),
        "assessments_across_contests_opponent_opening_attack_single_column": assessment_trajectories(runs),
        "wl_vs_lw_opponent_opening_attack": mixed_histories(runs),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    for name, fig in figures.items():
        for extension in ("png", "svg"):
            path = args.output / f"{name}.{extension}"
            fig.savefig(path, dpi=200 if fig.get_figwidth() > 8 else 400, facecolor="white")
            print(path)
        plt.close(fig)


if __name__ == "__main__":
    main()
