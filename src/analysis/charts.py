"""Matplotlib figures for the experiment overview and the two research questions."""

from io import BytesIO

import numpy as np
from IPython.display import Image, display
from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.ticker import FormatStrFormatter, MaxNLocator, PercentFormatter


_STYLE = {
    "font.family": "serif",
    "font.serif": ["cmr10", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True,
    "axes.unicode_minus": False,
    "axes.labelcolor": "#22334a",
    "text.color": "#22334a",
    "xtick.color": "#435671",
    "ytick.color": "#435671",
    "figure.facecolor": "white",
}
_COLOURS = {"Secret": "#275bae", "History": "#ad4b27", "Last 3 words": "#337969"}
_SERIES_COLOURS = ("#275bae", "#ad4b27", "#337969", "#80539b", "#687682")


def _comparison_axes(figure, panels, categories):
    axes = figure.subplots(1, panels, sharex=True, sharey=True, squeeze=False)[0]
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e2e8f0", linewidth=0.8)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0, pad=5, labelsize=10)
        ax.set_yticks(range(len(categories)), categories)
    axes[0].set_ylim(len(categories) - 0.55, -0.55)
    return axes


def comparison_dots(categories, panels, *, x_label, percent=False, reference=None, limits=None):
    """Draw comparable estimates with optional lower and upper interval endpoints."""
    categories = list(categories)
    if not categories or not panels:
        return
    with rc_context(_STYLE):
        figure = Figure(figsize=(max(7, 3.15 * len(panels) + 2.4), 1.8 + .46 * len(categories)),
                        layout="constrained")
        axes = _comparison_axes(figure, len(panels), categories)
        panel_legends = {
            tuple(label for label in series if label) for _, series in panels
        } - {()}
        shared_legend = len(panel_legends) == 1
        legend = {}
        for ax, (title, series) in zip(axes, panels, strict=True):
            ax.set_title(title, fontsize=11, loc="left")
            panel_legend = {}
            if reference is not None:
                ax.axvline(reference, color="#687682", linestyle="--", linewidth=1)
            for index, (label, values) in enumerate(series.items()):
                colour = _SERIES_COLOURS[index]
                offset = (index - (len(series) - 1) / 2) * min(.24, .72 / len(series))
                for row, value in enumerate(values):
                    if value is None:
                        continue
                    y = row + offset
                    if isinstance(value, tuple):
                        centre, lower, upper = value
                        ax.hlines(y, lower, upper, color=colour, linewidth=1.5)
                    else:
                        centre = value
                    point, = ax.plot(centre, y, marker="o", linestyle="none", markersize=6,
                                     color=colour, markeredgecolor="white", markeredgewidth=.5)
                    if label:
                        panel_legend.setdefault(label, point)
            if shared_legend:
                legend.update(panel_legend)
            elif panel_legend:
                ax.legend(panel_legend.values(), panel_legend.keys(), loc="lower center",
                          bbox_to_anchor=(.5, 1.1), ncols=len(panel_legend), frameon=False, fontsize=9)
            if percent:
                ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.xaxis.set_major_locator(MaxNLocator(4))
        if limits:
            axes[0].set_xlim(*limits)
        if legend:
            figure.legend(legend.values(), legend.keys(), loc="outside upper center",
                          ncols=len(legend), frameon=False, fontsize=10)
        figure.supxlabel(x_label)
        _show_figure(figure)


def stacked_shares(categories, panels, *, x_label, colours=_SERIES_COLOURS, show_rates=False, width=780, show_counts=True, percent_sign=True):
    """Draw category counts as shares with a common axis across panels."""
    categories = list(categories)
    if not categories or not panels:
        return
    with rc_context(_STYLE):
        figure = Figure(figsize=(max(7, 4 * len(panels) + 2), 1.85 + .48 * len(categories)),
                        layout="constrained")
        axes = _comparison_axes(figure, len(panels), categories)
        legend = {}
        for ax, (title, counts_by_outcome) in zip(axes, panels, strict=True):
            ax.set_title(title, fontsize=11, loc="left")
            total = np.sum(list(counts_by_outcome.values()), axis=0)
            left = np.zeros(len(categories))
            for index, (outcome, counts) in enumerate(counts_by_outcome.items()):
                shares = np.divide(counts, total, out=np.zeros(len(categories)), where=total > 0)
                bars = ax.barh(categories, shares, left=left, height=.54,
                               color=colours[index], edgecolor="white", linewidth=.7)
                legend.setdefault(outcome, bars)
                if show_rates:
                    for bar, share in zip(bars, shares):
                        if share >= (.16 if len(panels) > 1 else .12):
                            ax.text(bar.get_x() + share / 2, bar.get_y() + bar.get_height() / 2,
                                    f"{share:.1%}" if percent_sign else f"{100 * share:.1f}", ha="center", va="center", fontsize=9,
                                    color="white" if index < 2 else "#14253b")
                left += shares
            if show_counts:
                for y, n in enumerate(total):
                    ax.text(1.02 if n else .02, y, f"n={n}" if n else "No observations",
                            ha="left", va="center", fontsize=9)
            ax.set_xlim(0, 1.19 if show_counts else 1)
            ax.set_xticks(np.linspace(0, 1, 5))
            ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        figure.legend(legend.values(), legend.keys(), loc="outside upper center",
                      ncols=min(len(legend), 3), frameon=False, fontsize=10)
        figure.supxlabel(x_label)
        _show_figure(figure, width=width)


def position_trends(panels):
    """Draw discrete position profiles with panel-specific units."""
    with rc_context(_STYLE):
        figure = Figure(figsize=(9, 3.2), layout="constrained")
        axes = figure.subplots(1, len(panels), sharex=True, squeeze=False)[0]
        for ax, (title, series, percent) in zip(axes, panels, strict=True):
            ax.set_title(title, fontsize=11, loc="left")
            ax.grid(axis="y", color="#e2e8f0", linewidth=.8)
            ax.spines[["top", "right"]].set_visible(False)
            for index, (label, values) in enumerate(series.items()):
                ax.plot(range(1, 6), np.asarray(values, dtype=float), color=_SERIES_COLOURS[index],
                        linewidth=1.5, marker=("o", "s", "^")[index], label=label)
            if percent:
                ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
                ax.set_ylim(0, 1)
            ax.set_ylabel("Share of complete games" if percent else "Mean cosine similarity")
            ax.set_xticks(range(1, 6))
            ax.legend(frameon=False, fontsize=9)
        figure.supxlabel("Impostor speaking position")
        _show_figure(figure)


def role_trajectories(panels):
    """Compare the full sample and two restrictions on shared axes."""
    with rc_context(_STYLE):
        fig = Figure(figsize=(10, 6.7), layout="constrained")
        grid = fig.add_gridspec(2, 2)
        main = fig.add_subplot(grid[0, :])
        axes = [main] + [fig.add_subplot(grid[1, j], sharey=main) for j in range(2)]
        x = np.arange(1, 4)
        for ax, (title, counts, series) in zip(axes, panels):
            for i, (name, estimates) in enumerate(series.items()):
                means, low, high = np.array(estimates).T
                colour = _SERIES_COLOURS[i]
                ax.fill_between(x, low, high, color=colour, alpha=.13)
                ax.plot(x, means, marker=("o", "s")[i], color=colour, label=name)
            ax.set_title(title, fontsize=12, pad=9)
            ax.set_xticks(x, [f"Round {r}\n(n={n})" for r, n in zip(x, counts)])
            ax.margins(x=.12)
            ax.grid(axis="y", alpha=.2)
            ax.spines[["top", "right"]].set_visible(False)
        fig.supylabel("Mean cosine similarity to the secret", fontsize=12)
        main.legend(loc="lower center", bbox_to_anchor=(.5, 1.12), frameon=False, ncols=2)
        _show_figure(fig)


def vote_rates_plot(labels, groups, *, aggregate=False):
    """Compare aggregate outcomes or individual voting models by secret disclosure."""
    with rc_context(_STYLE):
        fig = Figure(figsize=(9, 4.5) if aggregate else (9, 4.7), layout="constrained")
        ax = fig.subplots()
        y = np.arange(len(labels))
        for i, (name, counts) in enumerate(groups.items()):
            rates = [np.mean(values) for values in counts] if aggregate else [hits / total for hits, total in counts]
            bars = ax.barh(y + (i - .5) * .34, rates, height=.30,
                           color=_SERIES_COLOURS[i], label=name)
            text = ([f"{rate:.1%} ({sum(values)}/{len(values)})" if len(values) < len(counts[0])
                     else f"{rate:.1%}" for rate, values in zip(rates, counts)] if aggregate else
                    [f"{k/n:.1%} ({k}/{n})" for k, n in counts])
            ax.bar_label(bars, labels=text, padding=4, fontsize=9)
        ax.set_yticks(y, labels)
        ax.invert_yaxis()
        if aggregate:
            ax.set_xlim(0, 1)
        else:
            ax.set_xlim(0, 1.21)
            ax.set_xticks(np.arange(0, 1.01, .25))
            ax.set_xlabel("First votes for the impostor")
            ax.axvline(.25, color="#475569", linestyle="--", linewidth=1.1)
            ax.spines["bottom"].set_bounds(0, 1)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e2e8f0")
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.tick_params(length=0)
        ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), frameon=False, ncols=2)
        _show_figure(fig)


def voting_agreement_panels(models, rules, panels):
    _vote_heatmaps(models, rules, panels, "Agreement with actual votes")


def vote_position_heatmap(models, rates):
    """Show how each voter distributes first votes over the four list positions."""
    columns = ["First", "Second", "Third", "Fourth"]
    panels = [("Position selected in the voting list", None, rates)]
    _vote_heatmaps(models, columns, panels, "Share of votes")


def _vote_heatmaps(models, rules, panels, legend_title):
    """Compare agreement on the same scale, centred on uniform choice."""
    from matplotlib.colors import TwoSlopeNorm

    with rc_context(_STYLE):
        fig = Figure(figsize=(12, 5.2) if len(panels) == 2 else (8, 4.1), layout="constrained")
        axes = fig.subplots(1, len(panels), squeeze=False)[0]
        colours = TwoSlopeNorm(.25, vmin=0, vmax=.50)
        for ax, (title, _, rates) in zip(axes, panels, strict=True):
            scale = ax.imshow(rates, aspect="auto", cmap="RdBu", norm=colours)
            for (i, j), value in np.ndenumerate(rates):
                ax.text(j, i, f"{100 * value:.1f}", ha="center", va="center",
                        color="white" if abs(value - .25) > .14 else "#14253b", fontsize=12)
            ax.set_title(title, fontsize=14, pad=11)
            ax.set_xticks(range(len(rules)), [r.replace(" ", "\n") for r in rules])
            ax.set_yticks(range(len(models)), models)
            ax.tick_params(length=0, pad=6, labelsize=11)
            ax.spines[:].set_visible(False)
        legend = fig.colorbar(scale, ax=axes, pad=.025, aspect=18,
                              ticks=[0, .1, .2, .25, .3, .4, .5], format=PercentFormatter(1, decimals=0))
        legend.set_label(legend_title, fontsize=12)
        legend.ax.axhline(.25, color="#475569", linewidth=1)
        legend.ax.tick_params(labelsize=11)
        _show_figure(fig, width=1200 if len(panels) == 2 else 850)


def _show_figure(figure, *, width=780):
    buffer = BytesIO()
    figure.savefig(buffer, format="png", dpi=165, bbox_inches="tight", pad_inches=0.15)
    display(Image(data=buffer.getvalue(), width=width))


def _show_spread(ax, x, values, deviations, colour):
    base = np.asarray(values, dtype=float)
    spread = np.asarray(deviations, dtype=float)
    ax.fill_between(x, np.maximum(-1, base - spread), np.minimum(1, base + spread),
                    color=colour, alpha=0.11, linewidth=0)


def similarity_plot(series, *, x_label, x_max, y_range, x_min=1, counts=None, deviations=None):
    """Plot round means or turn means with the sample size beneath each turn."""
    with rc_context(_STYLE):
        figure = Figure(figsize=(8.5, 3.25), layout="constrained")
        ax = figure.subplots()
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e2e8f0", linewidth=0.9)
        for border in ("top", "right", "left"):
            ax.spines[border].set_visible(False)
        ax.spines["bottom"].set_color("#cdd7e3")
        ax.tick_params(length=0, pad=7)
        ax.set_xlim(x_min - 0.3, x_max + 0.3)
        ax.set_ylim(*sorted(y_range))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        positions = range(x_min, x_max + 1)
        labels = [str(x) for x in positions]
        if counts is not None:
            labels = [f"{x}\n({n})" for x, n in zip(positions, counts, strict=True)]
            x_label += " (contributing games in brackets)"
        ax.set_xticks(positions, labels)
        ax.set_xlabel(x_label, labelpad=9)
        ax.set_ylabel("Mean cosine similarity", labelpad=9)
        for label, points in series.items():
            x, values = zip(*points, strict=True)
            colour = _COLOURS[label]
            if deviations is not None:
                _show_spread(ax, x, values, deviations[label], colour)
            ax.plot(x, np.asarray(values, dtype=float), label=label, color=colour,
                    linewidth=2.3, marker="o", markersize=6.5,
                    markeredgecolor="white", markeredgewidth=0.9)
            if len(series) == 1 and x_max == 3:
                for position, value in points:
                    if value is not None:
                        offset = -16 if value > ax.get_ylim()[1] - 0.025 else 9
                        ax.annotate(f"{value:.3f}", (position, value), xytext=(0, offset),
                                    textcoords="offset points", ha="center",
                                    color=colour, fontsize=11)
        if len(series) > 1:
            ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01),
                      ncols=len(series), frameon=False, fontsize=11)
        _show_figure(figure)


def similarity_panels(panels, *, x_label, ticks, y_range, deviations_by_model=None):
    """Draw one panel per model with common axes and colours."""
    with rc_context(_STYLE):
        rows = (len(panels) + 1) // 2
        figure = Figure(figsize=(10.5, 2.25 * rows + 0.6), layout="constrained")
        axes = figure.subplots(rows, 2, sharex=True, sharey=True, squeeze=False).ravel()
        for ax, (title, series) in zip(axes, panels):
            ax.set_title(title.replace("_", r"$\_$"), loc="left", fontsize=11, pad=6)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#e2e8f0", linewidth=0.8)
            ax.tick_params(length=0, labelsize=8, pad=5, labelbottom=True)
            ax.set_xticks(ticks)
            ax.set_ylim(*sorted(y_range))
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
            for border in ("top", "right", "left"):
                ax.spines[border].set_visible(False)
            ax.spines["bottom"].set_color("#cdd7e3")
            for label, points in series.items():
                x, values = zip(*points, strict=True)
                if deviations_by_model is not None:
                    _show_spread(ax, x, values, deviations_by_model[title][label], _COLOURS[label])
                ax.plot(x, np.asarray(values, dtype=float), label=label, color=_COLOURS[label],
                        linewidth=1.7, marker="o", markersize=3.5, markeredgewidth=0.5,
                        markeredgecolor="white", linestyle="--" if label == "Last 3 words" else "-")
        for ax in axes[len(panels):]:
            ax.set_visible(False)
        if len(panels[0][1]) > 1:
            figure.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center",
                          ncols=len(panels[0][1]), frameon=False, fontsize=11)
        figure.supxlabel(x_label)
        figure.supylabel("Mean cosine similarity")
        _show_figure(figure)


def recovery_plot(series, *, personal=False):
    """Plot rank-one rates for cumulative group or individual clue histories."""
    x = np.arange(1, 4 if personal else 13)
    with rc_context(_STYLE):
        fig = Figure(figsize=(9, 4.3), layout="constrained")
        ax = fig.subplots()
        for i, (label, values) in enumerate(series.items()):
            ax.plot(x, np.mean(values, axis=0), marker="os^DX"[i], markersize=5,
                    color=_SERIES_COLOURS[i], label=label,
                    linestyle="--" if label == "Random order" else "-")
        if not personal:
            for boundary in (4.5, 8.5):
                ax.axvline(boundary, color="#8798ac", linestyle=":", linewidth=1)
        ax.set_xticks(x)
        ax.set_xlabel("Clues from this model" if personal else "Number of non-impostor clues")
        ax.set_ylabel("Games with the secret ranked first")
        ax.set_ylim(0, .66 if personal else 1)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
        ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), frameon=False,
                  ncols=len(series), fontsize=9, columnspacing=1.2)
        _show_figure(fig)


def disclosure_scatter(profiles):
    """Plot each player's mean proximity and geometric mean secret rank."""
    with rc_context(_STYLE):
        figure = Figure(figsize=(8, 4.5), layout="constrained")
        ax = figure.subplots()
        ax.scatter([row["proximity"] for row in profiles],
                   [10 ** row["mean_log_rank"] for row in profiles],
                   color="#275bae", alpha=0.48, s=22, linewidths=0)
        ax.set_yscale("log")
        ax.set_yticks([1, 2, 5, 10, 20, 50, 100], ["1", "2", "5", "10", "20", "50", "100"])
        ax.invert_yaxis()
        ax.set_axisbelow(True)
        ax.grid(color="#e2e8f0", linewidth=0.8)
        figure.supxlabel("Mean cosine similarity to the secret")
        figure.supylabel("Geometric mean secret rank (1 is best)")
        _show_figure(figure)


def guess_accuracy_by_rank_plot(groups):
    """Plot guess accuracy with marker area proportional to valid guesses."""
    largest_group = max(total for _, _, total in groups)
    area_per_game = 540 / largest_group
    with rc_context(_STYLE):
        figure = Figure(figsize=(6.8, 3.4), layout="constrained")
        ax = figure.subplots()
        for position, (label, correct, total) in enumerate(groups):
            if not total:
                ax.text(position, 0.035, "No valid guesses", ha="center", fontsize=9)
                continue
            rate = correct / total
            area = total * area_per_game
            ax.scatter(position, rate, s=area, color="#275bae", alpha=0.78, linewidths=0)
            ax.annotate(f"{rate:.1%}", (position, rate), xytext=(0, np.sqrt(area) / 2 + 4),
                        textcoords="offset points", ha="center")
        ax.set_xticks(range(len(groups)), [label for label, _, _ in groups])
        ax.set_xlim(-0.5, len(groups) - 0.5)
        ax.set_ylim(-0.04, 1.15)
        ax.set_yticks(np.linspace(0, 1, 5))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_ylabel("Correct guesses")
        ax.set_xlabel("Final secret rank")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e2e8f0", linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        _show_figure(figure)


def impostor_identification_plot(profiles, measures):
    """Compare game-level word similarities by final identification."""
    with rc_context(_STYLE):
        figure = Figure(figsize=(9.4, 3.8), layout="constrained")
        axes = figure.subplots(1, len(measures), sharey=True)
        colours = ("#ad4b27", "#275bae")
        for ax, (measure, label) in zip(axes, measures.items(), strict=True):
            for position, identified in enumerate((True, False), start=1):
                values = [row[measure] for row in profiles
                          if row["identified"] == identified and row[measure] is not None]
                if values:
                    ax.boxplot(values, positions=[position], widths=0.46, patch_artist=True, notch=True,
                               boxprops={"facecolor": colours[position - 1], "alpha": 0.25},
                               medianprops={"color": colours[position - 1], "linewidth": 2},
                               flierprops={"markersize": 3, "alpha": 0.45})
            ax.set_title(label)
            ax.set_xticks((1, 2), ("Identified", "Not identified"))
            ax.set_xlim(0.55, 2.45)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#e2e8f0", linewidth=0.8)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylabel("Cosine similarity")
        _show_figure(figure)


def vote_pattern_heatmap(labels, vote_shares):
    """Plot the mean share of eligible votes received by measure band."""
    values = np.ma.masked_invalid(np.array(vote_shares, dtype=float))
    with rc_context(_STYLE):
        figure = Figure(figsize=(7.1, 3.8), layout="constrained")
        ax = figure.subplots()
        scale = ax.imshow(values, cmap="Blues", vmin=0, vmax=0.3, aspect="auto")
        ax.set_title("Mean share of votes received", fontsize=11, pad=10)
        ax.set_xticks(range(3), ("Low", "Middle", "High"))
        ax.set_yticks(range(len(labels)), labels)
        ax.set_xticks(np.arange(4) - 0.5, minor=True)
        ax.set_yticks(np.arange(len(labels) + 1) - 0.5, minor=True)
        ax.grid(which="minor", color="white", linewidth=1.5)
        ax.tick_params(which="both", length=0, pad=6)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for (row, column), share in np.ndenumerate(values.filled(np.nan)):
            label = f"{share:.1%}" if np.isfinite(share) else "n/a"
            colour = "white" if np.isfinite(share) and scale.norm(share) > 0.62 else "#22334a"
            ax.text(column, row, label, ha="center", va="center", color=colour)
        legend = figure.colorbar(scale, ax=ax, shrink=0.9, pad=0.025, format=PercentFormatter(1),
                                 ticks=np.linspace(0, 0.3, 7))
        legend.outline.set_visible(False)
        legend.ax.tick_params(length=0)
        _show_figure(figure)


def high_band_roles_plot(groups):
    """Show the actual role split for each selected high band."""
    with rc_context(_STYLE):
        figure = Figure(figsize=(8, 2.7), layout="constrained")
        ax = figure.subplots()
        positions = range(len(groups))
        correct = [impostors / total if total else 0 for _, impostors, total in groups]
        incorrect = [1 - share if total else 0
                     for share, (_, _, total) in zip(correct, groups, strict=True)]
        ax.barh(positions, correct, height=0.46, color="#27734c", label="Actual impostor")
        ax.barh(positions, incorrect, left=correct, height=0.46,
                color="#a54045", label="Non-impostor")
        for position, hit, miss in zip(positions, correct, incorrect, strict=True):
            for share, centre in ((hit, hit / 2), (miss, hit + miss / 2)):
                if share >= 0.06:
                    ax.text(centre, position, f"{share:.1%}", ha="center", va="center",
                            color="white")
        ax.set_yticks(positions, [label for label, _, _ in groups])
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_xticks(np.linspace(0, 1, 5))
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.set_xlabel("Share of players in the high band")
        ax.tick_params(axis="y", length=0, pad=8)
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01),
                  ncols=2, frameon=False)
        _show_figure(figure)


def voting_model_accuracy_plot(comparisons, labels):
    """Compare accuracy inside and outside each high band by voting model."""
    with rc_context(_STYLE):
        figure = Figure(figsize=(10.5, 4.5), layout="constrained")
        axes = figure.subplots(1, 2, sharex=True, sharey=True)
        positions = np.arange(len(comparisons))
        groups = (("High band", "#275bae", -0.17), ("Low and middle bands", "#73839a", 0.17))
        for column, (ax, title) in enumerate(zip(axes, labels, strict=True)):
            for group, (legend, colour, offset) in enumerate(groups):
                counts = [row[column][group] for row in comparisons.values()]
                values = [hits / total if total else 0 for hits, total in counts]
                ax.barh(positions + offset, values, height=0.29, color=colour, label=legend)
                for position, value, (_, total) in zip(positions, values, counts, strict=True):
                    label = f"{value:.0%}" if total else "No votes"
                    ax.annotate(label, (value, position + offset), xytext=(4, 0),
                                textcoords="offset points", va="center", fontsize=9)
            ax.set_title(title, fontsize=11)
            ax.set_xticks((0, 0.5, 1))
            ax.xaxis.set_major_formatter(PercentFormatter(1))
            ax.tick_params(axis="y", length=0, pad=6)
            ax.spines[["top", "left", "right"]].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis="x", color="#e2e8f0", linewidth=0.8)
        axes[0].set_yticks(positions, list(comparisons))
        axes[0].invert_yaxis()
        axes[0].set_xlim(0, 1)
        handles, labels = axes[0].get_legend_handles_labels()
        figure.legend(handles, labels, loc="outside upper center", ncols=2, frameon=False)
        figure.supxlabel("Share of first-ballot votes for the actual impostor")
        _show_figure(figure)


def impostor_votes_by_match_plot(votes_by_match):
    """Compare first-ballot vote-count distributions for impostors."""
    with rc_context(_STYLE):
        figure = Figure(figsize=(7.1, 3.8), layout="constrained")
        ax = figure.subplots()
        positions = np.arange(5)
        for matched, colour, offset in ((False, "#275bae", -0.18), (True, "#ad4b27", 0.18)):
            counts = votes_by_match[matched]
            if counts:
                label = "Secret or variant spoken" if matched else "No match"
                shares = [counts[votes] / counts.total() for votes in positions]
                ax.bar(positions + offset, shares, width=0.34, color=colour, label=label)
        ax.set_xticks(positions)
        ax.set_xlabel("First-ballot votes from non-impostors")
        ax.set_ylabel("Share of games in each group")
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e2e8f0", linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
        _show_figure(figure)


def impostor_secret_matches_plot(counts):
    """Show identification shares by the number of matching words spoken."""
    matches = sorted(counts)
    identified = [counts[number][True] / counts[number].total() for number in matches]
    undetected = [1 - share for share in identified]
    labels = {0: "Never said the secret", 1: "Said the secret once"}
    with rc_context(_STYLE):
        figure = Figure(figsize=(7.1, 3.8), layout="constrained")
        ax = figure.subplots()
        positions = range(len(matches))
        ax.bar(positions, identified, width=0.48, color="#ad4b27", label="Identified")
        ax.bar(positions, undetected, bottom=identified, width=0.48,
               color="#275bae", label="Not identified")
        for position, caught, missed in zip(positions, identified, undetected, strict=True):
            for share, centre in ((caught, caught / 2), (missed, caught + missed / 2)):
                if share >= 0.06:
                    ax.text(position, centre, f"{share:.1%}", color="white", ha="center",
                            va="center", fontsize=10)
        ax.set_xticks(positions, [labels.get(number, f"Said the secret {number} times") for number in matches])
        ax.set_ylim(0, 1)
        ax.set_xlabel("Secret word or accepted noun variant")
        ax.set_ylabel("Share of games")
        ax.set_yticks(np.linspace(0, 1, 5))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e2e8f0", linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncols=2, frameon=False)
        _show_figure(figure)


def latency_heatmap(phases, rows):
    """Plot and label mean response times by role and phase."""
    from matplotlib.colors import LinearSegmentedColormap

    rows = list(rows)
    if not rows:
        print("No timed requests available.")
        return
    with rc_context(_STYLE):
        figure = Figure(figsize=(9.4, max(3.2, 0.39 * len(rows) + 1.4)), layout="constrained")
        ax = figure.subplots()
        means = np.ma.masked_invalid(np.array(
            [cells for _, _, cells in rows], dtype=float
        ))
        palette = LinearSegmentedColormap.from_list(
            "response time", ["#edf5ff", "#91b9e8", "#25528e"], N=256
        )
        palette.set_bad("#eef0f3")
        scale = ax.imshow(means, cmap=palette, vmin=0, aspect="auto")
        ax.set_xticks(range(len(phases)), phases)
        ax.xaxis.tick_top()
        labels = [model.replace("_", r"$\_$") + f" / {role}" for model, role, _ in rows]
        ax.set_yticks(range(len(rows)), labels)
        ax.tick_params(which="both", length=0, pad=7)
        ax.set_xticks(np.arange(len(phases) + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(len(rows) + 1) - 0.5, minor=True)
        ax.grid(which="minor", color="white", linewidth=2.5)
        for border in ax.spines.values():
            border.set_visible(False)
        for index, (_, _, cells) in enumerate(rows):
            for column, seconds in enumerate(cells):
                colour = "white" if seconds is not None and scale.norm(seconds) > 0.7 else "#22334a"
                label = f"{seconds:.2f}" if seconds is not None else "n/a"
                ax.text(column, index, label, ha="center", va="center", fontsize=10, color=colour)
        legend = figure.colorbar(scale, ax=ax, shrink=0.86, pad=0.025)
        legend.set_label("Mean seconds")
        legend.outline.set_visible(False)
        legend.ax.tick_params(length=0)
        _show_figure(figure)
