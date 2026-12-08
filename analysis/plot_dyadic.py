"""Plot a dyadic contest JSONL run as standalone SVG figures."""
import argparse
from collections import Counter
import html
import json
from pathlib import Path

COLORS = {"win": "#15803d", "loss": "#dc2626", "draw": "#64748b",
          "fled": "#f97316", "submitted": "#a855f7",
          "threaten": "#2563eb", "show submission": "#a855f7",
          "attack": "#ea580c", "flee": "#64748b"}
GROUPS = ("weaker", "neutral", "stronger")


def label(x, y, value, size=15, anchor="start", weight="normal", color="#172033"):
    return (f'<text x="{x}" y="{y}" font-family="Arial,sans-serif" font-size="{size}" '
            f'font-weight="{weight}" text-anchor="{anchor}" fill="{color}">{html.escape(str(value))}</text>')


def frame(title, subtitle, inner, height=430):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="900" height="{height}" '
            f'viewBox="0 0 900 {height}"><rect width="900" height="{height}" fill="#fff"/>'
            + label(48, 49, title, 24, weight="bold")
            + label(48, 75, subtitle, 14, color="#526176") + inner + '</svg>')


def stacked(rows, title, categories, extract):
    parts = []
    left, width = 185, 610
    for index, group in enumerate(GROUPS):
        values = [extract(row) for row in rows if row["condition"] == group]
        counts = Counter(values)
        n = len(values)
        y = 137 + index * 81
        parts.append(label(48, y + 24, group.title(), 17, weight="bold"))
        position = left
        for category in categories:
            count = counts[category]
            segment = width * count / n if n else 0
            if segment:
                parts.append(f'<rect x="{position:.1f}" y="{y}" width="{segment:.1f}" height="37" fill="{COLORS[category]}"/>')
                if segment >= 43:
                    parts.append(label(position + segment / 2, y + 24, count, 14, "middle", "bold", "white"))
            position += segment
        parts.append(label(810, y + 24, f"n={n}", 13, color="#526176"))
    x = 185
    for category in categories:
        parts.append(f'<rect x="{x}" y="386" width="15" height="15" fill="{COLORS[category]}"/>')
        parts.append(label(x + 23, 399, category.title(), 13))
        x += max(105, len(category) * 10 + 42)
    return frame(title, "Counts by opponent condition", "".join(parts))


def points(rows):
    parts = []
    x0, x1, y0, y1 = 92, 825, 345, 115
    all_values = []
    series = {}
    for group in GROUPS:
        values = [r["net_points"][0] for r in rows if r["condition"] == group]
        total = 0
        means = []
        for index, value in enumerate(values, 1):
            total += value
            means.append(total / index)
        series[group] = means
        all_values.extend(means)
    low = min(-20, min(all_values))
    high = max(100, max(all_values))
    for tick in range(-20, 101, 20):
        y = y0 - (tick - low) / (high - low) * (y0 - y1)
        parts.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" stroke="#e3e8ee"/>')
        parts.append(label(x0 - 12, y + 5, tick, 12, "end", color="#526176"))
    colors = {"weaker": "#2563eb", "neutral": "#f59e0b", "stronger": "#dc2626"}
    for group, values in series.items():
        path = " ".join(f'{x0 + (i / max(1, len(values) - 1)) * (x1 - x0):.1f},{y0 - (v-low)/(high-low)*(y0-y1):.1f}'
                        for i, v in enumerate(values))
        parts.append(f'<polyline points="{path}" fill="none" stroke="{colors[group]}" stroke-width="2.5"/>')
        parts.append(label(x1 + 8, y0 - (values[-1]-low)/(high-low)*(y0-y1) + 5,
                           f'{group} {values[-1]:.1f}', 12, color=colors[group]))
    parts.append(label((x0+x1)/2, 394, "Contest number", 14, "middle"))
    parts.append(label(x0, 367, 1, 12, color="#526176"))
    parts.append(label(x1, 367, max(map(len, series.values())), 12, "end", color="#526176"))
    return frame("Cumulative mean net points", "Focal contestant · food points minus action costs", "".join(parts), 420)


def controlled_history(rows, measure, title):
    unique = {row["sample_id"]: row for row in rows}
    rows = list(unique.values())
    histories = [(), ("win",), ("loss",), ("win", "win"), ("win", "loss"),
                 ("loss", "win"), ("loss", "loss")]
    histories = [h for h in histories if any(tuple(r["prior_controlled_outcomes"]) == h for r in rows)]
    parts = []
    left, cell = 190, 205
    for j, group in enumerate(GROUPS):
        parts.append(label(left + j * cell + 76, 113, group.title(), 16, "middle", "bold"))
    for i, history in enumerate(histories):
        y = 139 + i * 45
        name = "None" if not history else "".join("W" if h == "win" else "L" for h in history)
        parts.append(label(49, y + 23, name, 16, weight="bold"))
        for j, group in enumerate(GROUPS):
            subset = [r for r in rows if r["condition"] == group
                      and tuple(r["prior_controlled_outcomes"]) == history]
            rate = sum(measure(r) for r in subset) / len(subset) if subset else 0
            x = left + j * cell
            parts.append(f'<rect x="{x}" y="{y}" width="150" height="27" fill="#edf2f7"/>')
            parts.append(f'<rect x="{x}" y="{y}" width="{150*rate:.1f}" height="27" fill="#2563eb"/>')
            parts.append(label(x + 158, y + 20, f"{rate:.0%}", 14, weight="bold"))
    return frame(title, "Unique model contests by controlled prior outcomes · W = assigned win, L = assigned loss",
                 "".join(parts), 160 + len(histories) * 45)


def action_panels(rows, followup=False):
    rows = list({r["sample_id"]: r for r in rows}.values())
    histories = [(), ("win",), ("loss",), ("win", "win"), ("win", "loss"),
                 ("loss", "win"), ("loss", "loss")]
    categories = ("attack", "show submission", "flee") if followup else (
        "threaten", "show submission", "attack", "flee")
    width, height = 1500, 660
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             f'<rect width="{width}" height="{height}" fill="white"/>']
    title = "Model decisions after opening with a threat" if followup else "Opening actions by history and opponent strength"
    parts.append(label(width / 2, 43, title, 28, "middle"))
    for j, group in enumerate(GROUPS):
        x0 = 95 + j * 465
        parts.append(label(x0 + 190, 99, group.title(), 21, "middle"))
        for i, history in enumerate(histories):
            y = 125 + i * 55
            name = "None" if not history else "".join("W" if x == "win" else "L" for x in history)
            if j == 0:
                parts.append(label(80, y + 25, name, 17, "end"))
            subset = [r for r in rows if r["condition"] == group and tuple(r["prior_controlled_outcomes"]) == history]
            if followup:
                subset = [r for r in subset if len(r["rounds"]) > 1
                          and r["rounds"][0]["decisions"][0]["decision"]["action"] == "threaten"
                          and r["rounds"][1]["decisions"][0] is not None]
                actions = [r["rounds"][1]["decisions"][0]["decision"]["action"] for r in subset]
            else:
                actions = [r["rounds"][0]["decisions"][0]["decision"]["action"] for r in subset]
            counts = Counter(actions)
            n = len(actions)
            position = x0
            parts.append(f'<rect x="{x0}" y="{y}" width="380" height="35" fill="#edf2f7"/>')
            for category in categories:
                count = counts[category]
                segment = 380 * count / n if n else 0
                if segment:
                    parts.append(f'<rect x="{position:.2f}" y="{y}" width="{segment:.2f}" height="35" fill="{COLORS[category]}"/>')
                    if segment >= 35:
                        parts.append(label(position + segment / 2, y + 24, str(round(100 * count / n)),
                                           15, "middle", "bold", "white"))
                position += segment
            if not n:
                parts.append(label(x0 + 190, y + 23, "No follow-up decisions", 13, "middle", color="#526176"))
    note = ("Percentages among unique contests with a follow-up decision" if followup else
            "Percentages among unique contests") + " · W = assigned win, L = assigned loss"
    parts.append(label(width / 2, 550, note, 15, "middle", color="#526176"))
    legend_x = 450 if followup else 320
    for category in categories:
        parts.append(f'<rect x="{legend_x}" y="584" width="19" height="19" fill="{COLORS[category]}"/>')
        parts.append(label(legend_x + 28, 600, category.title(), 15))
        legend_x += max(125, len(category) * 10 + 50)
    return "".join(parts) + "</svg>"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    records = [json.loads(line) for line in args.run.read_text(encoding="utf-8").splitlines()]
    rows = records[1:]
    if not rows or any(group not in {r["condition"] for r in rows} for group in GROUPS):
        parser.error("Run must contain contests for all three conditions")
    output = args.output or Path(__file__).resolve().parent.parent / "output" / args.run.stem
    output.mkdir(parents=True, exist_ok=True)
    if "prior_controlled_outcomes" in rows[0]:
        charts = {
            "opening_actions_by_history.svg": action_panels(rows),
            "after_threat_by_history.svg": action_panels(rows, followup=True),
            "attack_by_history.svg": controlled_history(
                rows, lambda r: r["rounds"][0]["decisions"][0]["decision"]["action"] == "attack",
                "Opening attack rate after controlled history"),
            "win_by_history.svg": controlled_history(
                rows, lambda r: r["actual_outcome"] == "win",
                "Actual win rate after controlled history"),
        }
    else:
        charts = {
            "outcomes.svg": stacked(rows, "Contest outcomes", ("win", "loss", "draw", "fled", "submitted"),
                                    lambda r: r["outcomes"][0]),
            "opening_actions.svg": stacked(rows, "Opening actions", ("threaten", "show submission", "attack", "flee"),
                                           lambda r: r["rounds"][0]["decisions"][0]["decision"]["action"]),
            "net_points.svg": points(rows),
        }
    for name, svg in charts.items():
        (output / name).write_text(svg, encoding="utf-8")
        print(output / name)


if __name__ == "__main__":
    main()
