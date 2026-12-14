"""Format the research notebook's descriptive results."""

from html import escape
from itertools import groupby
from statistics import mean, stdev
from collections import defaultdict

from .research import round_changes

import numpy as np
from IPython.display import Markdown, SVG, display


def table(headers, rows):
    rows = list(rows)
    if not rows:
        print("No observations available.")
        return
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines.extend("| " + " | ".join(str(value).replace("|", r"\|") for value in row) + " |" for row in rows)
    display(Markdown("\n".join(lines)))


def fmt(value):
    return f"{value:.3f}" if value is not None else "Unavailable"


def mean_or_none(values):
    values = list(values)
    return mean(values) if values else None


def round_summary(rows):
    """Display round means side by side and report their coverage separately."""
    rounds = [(number, list(metrics)) for number, metrics in groupby(rows, key=lambda row: row[0])]
    headers = ("Round", "Similarity to the secret", "Similarity to the history", "Gap (secret − history)")
    table(headers, [(number, *(row[4] for row in metrics)) for number, metrics in rounds])

    coverage = {(games, turns) for _, metrics in rounds for _, _, games, turns, _ in metrics}
    if len(coverage) == 1:
        games, turns = coverage.pop()
        print(f"Each mean uses {games} games and {turns} turns.")
    elif coverage:
        display(Markdown("**Contributing games / turns**"))
        table(headers, [
            (number, *(f"{games} / {turns}" for _, _, games, turns, _ in metrics))
            for number, metrics in rounds
        ])


def line_plot(series, *, x_label, y_label, x_max, y_range, counts=None):
    """Display discrete round or turn trajectories in the notebook."""
    y_start, y_end = y_range
    left, top, width, height = 68, 20, 430, 180
    canvas_height = 270 if counts is not None else 250
    palette = ("#2563eb", "#b45309", "#047857", "#b91c1c", "#6d28d9")

    def x_coord(x):
        return left + (x - 1) * width / max(1, x_max - 1)

    def y_coord(y):
        return top + (y - y_start) * height / (y_end - y_start)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="650" height="{canvas_height}" role="img" aria-label="{escape(y_label)} by {escape(x_label)}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="sans-serif" font-size="12" fill="#172033">',
    ]
    for y in np.linspace(y_start, y_end, 5):
        pixel = y_coord(y)
        parts.append(f'<path d="M {left} {pixel} h {width}" stroke="#dbe3eb"/>')
        parts.append(f'<text x="{left - 8}" y="{pixel + 4}" text-anchor="end">{y:.3g}</text>')
    for x in range(1, x_max + 1):
        parts.append(f'<text x="{x_coord(x)}" y="217" text-anchor="middle">{x}</text>')
        if counts is not None:
            parts.append(f'<text x="{x_coord(x)}" y="235" text-anchor="middle">{counts[x - 1]}</text>')
    if counts is not None:
        parts.append('<text x="52" y="235" text-anchor="end">n</text>')
    parts.append(f'<text x="280" y="{257 if counts is not None else 239}" text-anchor="middle">{escape(x_label)}</text>')
    parts.append(f'<text transform="translate(15 110) rotate(-90)" text-anchor="middle">{escape(y_label)}</text>')
    for index, (label, points) in enumerate(series.items()):
        colour = palette[index % len(palette)]
        commands = []
        previous = None
        for x, y in points:
            if y is None:
                previous = None
                continue
            point = (x_coord(x), y_coord(y))
            commands.append(f'{"L" if previous else "M"} {point[0]} {point[1]}')
            parts.append(f'<circle cx="{point[0]}" cy="{point[1]}" r="3" fill="{colour}"/>')
            previous = point
        parts.append(f'<path d="{" ".join(commands)}" fill="none" stroke="{colour}" stroke-width="2"/>')
        parts.append(f'<text x="514" y="{30 + 19 * index}" fill="{colour}">{escape(label)}</text>')
    parts.append("</g></svg>")
    display(SVG(data="".join(parts)))


METRICS = {"proximity": "Proximity to secret", "alignment": "History alignment", "gap": "Proximity minus alignment"}

def sample_sd(values):
    values = list(values)
    return stdev(values) if len(values) > 1 else None


def format_stats(values, with_sd):
    average = fmt(mean_or_none(values))
    return f"{average} ± {fmt(sample_sd(values))}" if with_sd else average


def round_table_rows(rows, *, with_sd=False):
    for number in (1, 2, 3):
        for metric, label in METRICS.items():
            groups = defaultdict(list)
            for row in rows:
                if row["round"] == number and row[metric] is not None:
                    groups[row["game"]].append(row[metric])
            game_values = [mean(values) for values in groups.values()]
            yield number, label, len(groups), sum(map(len, groups.values())), format_stats(game_values, with_sd)


def change_table_rows(rows, *, with_sd=False):
    for metric, label in METRICS.items():
        changes = round_changes(rows, value=metric)
        game_values = [mean(values) for values in changes.values()]
        yield label, len(changes), sum(map(len, changes.values())), format_stats(game_values, with_sd)


def model_word_summary(rows_by_model, *, with_sd=False):
    model_rows = []
    for model, rows in sorted(rows_by_model.items()):
        by_round = defaultdict(list)
        for _, label, games, _, value in round_table_rows(rows, with_sd=with_sd):
            by_round[label].append(f"{value} [{games}]")
        model_rows.append((model, *[
            " → ".join(by_round[label]) + f" · Δ {change} [{games}]"
            for label, games, _, change in change_table_rows(rows, with_sd=with_sd)
        ]))
    table(("Speaking model", "Secret proximity", "History alignment", "Gap"), model_rows)


def band_cell(summaries, band, model):
    group = summaries.get((band, model))
    if group is None:
        return "Unavailable"
    low, median, high = group["rank"]
    proximity = group["proximity"][1]
    return f"{median:.2f} [{low:.2f} to {high:.2f}] / {proximity:.3f}"


def percentage_points(interval):
    """Format a difference of proportions and its pointwise interval."""
    return "{:+.1f} [{:+.1f}, {:+.1f}]".format(*(100 * x for x in interval))


def fraction_label(count, total):
    """Display both the denominator and the percentage for small groups."""
    return f"{count}/{total} ({count/total:.1%})" if total else "n/a"
