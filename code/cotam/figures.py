from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from .protocol import Record
from .storage import load_json

BLUE = "steelblue"
TEAL = "teal"
RED = "indianred"
GREY = "slategray"


def style(axis: Axes, title: str, xlabel: str, ylabel: str) -> None:
    axis.set_title(title, loc="left", fontweight="bold", pad=12)
    axis.set_xlabel(xlabel)
    axis.set_ylabel(ylabel)
    axis.spines["right"].set_visible(False)
    axis.spines["top"].set_visible(False)
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="gainsboro", linewidth=0.65)


def save(fig: Figure, destination: Path) -> None:
    fig.savefig(
        destination, format="png", dpi=180, bbox_inches="tight", metadata={"Software": None}
    )
    plt.close(fig)


def colors(keys: list[str]) -> dict[str, Any]:
    palette = plt.get_cmap("tab20")
    result: dict[str, Any] = {key: palette(i % 20) for i, key in enumerate(keys)}
    if "cotam" in result:
        result["cotam"] = TEAL
    if "B4" in result:
        result["B4"] = RED
    return result


def models(report: Record) -> dict[str, Record]:
    return {name: item for name, item in report["methods"].items() if "macro" in item}


def interval_plot(axis: Axes, records: dict[str, Record], metric: str, label: str) -> None:
    keys = sorted(records, key=lambda key: records[key]["macro"][metric]["mean"])
    palette = colors(keys)
    for position, key in enumerate(keys):
        item = records[key]["macro"][metric]
        lo, hi = item["interval"]
        axis.hlines(position, lo, hi, color=palette[key], lw=2)
        axis.scatter(item["mean"], position, c=[palette[key]], s=38)
        individual = np.array([fold["value"] for fold in item["folds"]])
        offset = np.linspace(-0.1, 0.1, len(individual)) if len(individual) > 1 else np.zeros(1)
        axis.scatter(
            individual,
            position + offset,
            s=14,
            facecolors="none",
            edgecolors=palette[key],
            alpha=0.7,
        )
    axis.set_yticks(range(len(keys)), keys)
    axis.set_xlim(-0.015, 1.015)
    style(axis, label, "Fold mean and 95% interval", "")


def discrimination(report: Record) -> Figure:
    values = models(report)
    fig, axes = plt.subplots(1, 3, figsize=(13, max(3, len(values) * 0.4)), layout="constrained")
    for axis, key, label in zip(
        axes, ("auroc", "auprc", "brier"), ("AUROC", "AUPRC", "Brier score")
    ):
        interval_plot(axis, values, key, label)
    fig.suptitle(report["series"])
    return fig


def differentials(report: Record) -> Figure:
    rows = report["contrasts"]
    ordered = sorted(rows, key=lambda k: rows[k]["auroc"]["mean"])
    fig, axis = plt.subplots(figsize=(7, max(3, 0.47 * len(rows))), layout="constrained")
    labels = []
    for j, name in enumerate(ordered):
        item = rows[name]["auroc"]
        labels.append(name.removeprefix("cotam_minus_"))
        lo, hi = item["interval"]
        color = TEAL if item["mean"] >= 0 else RED
        axis.hlines(j, 100 * lo, 100 * hi, color=color, linewidth=2)
        axis.scatter(100 * item["mean"], j, s=36, color=color)
    axis.axvline(0, linestyle="--", color=GREY)
    axis.set_yticks(range(len(labels)), labels)
    style(
        axis, "Paired AUROC difference", "CoTAM minus comparison, percentage points", "Comparison"
    )
    return fig


def directed_grid(report: Record) -> Figure:
    panels = {k: entry for k, entry in models(report).items() if k in ("cotam", "B4")}
    fig, axes = plt.subplots(
        1, len(panels), figsize=(5 * len(panels), 4), squeeze=False, layout="constrained"
    )
    arms = ("I", "II", "III", "IV")
    for axis, (key, record) in zip(axes[0], panels.items()):
        m = np.full((4, 4), np.nan)
        for cell in record["matrix"]["cells"]:
            source, target = cell["source"], cell["target"]
            if source in arms and target in arms and target != source:
                m[arms.index(source), arms.index(target)] = cell["auroc"]
        view = axis.imshow(m, cmap="GnBu", vmin=0, vmax=1)
        for i, j in zip(*np.where(np.isfinite(m))):
            color = "white" if m[i, j] > 0.7 else "black"
            axis.text(j, i, f"{m[i,j]:.3f}", ha="center", va="center", color=color)
        axis.set_xticks(np.arange(4), arms)
        axis.set_yticks(np.arange(4), arms)
        axis.set_title(key)
        axis.set_xlabel("Test cohort")
        axis.set_ylabel("Development cohort")
        fig.colorbar(view, ax=axis, label="AUROC", shrink=0.75)
    return fig


def calibration(report: Record) -> Figure:
    values = models(report)
    keys = list(values)
    palette = colors(keys)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    reliability, benefit = axes
    reliability.plot([0, 1], [0, 1], linestyle="--", color=GREY)
    for i, (name, model) in enumerate(values.items()):
        data = model["participant_pooled"]
        cal = data["calibration"]
        if cal["status"] == "PASS":
            reliability.plot(cal["grid"], cal["implied"], color=palette[name], lw=1.25)
        bins = [b for b in data["bins"] if b["n"]]
        observed = [b["observed"] for b in bins]
        means = [b["mean"] for b in bins]
        sizes = [10 + 40 * b["n"] / data["n"] for b in bins]
        reliability.scatter(means, observed, s=sizes, c=[palette[name]], alpha=0.75)
        points = data["decision"]
        x = [point["threshold"] for point in points]
        y = [point["per_100"] for point in points]
        benefit.plot(x, y, label=name, color=palette[name], lw=1.4)
        if i == 0:
            baseline = [100 * q["treat_all"] for q in points]
            benefit.plot(x, baseline, color=GREY, linestyle="--", label="All")
            benefit.axhline(0, color="black", linewidth=0.75, label="None")
    style(reliability, "Calibration", "Mean probability", "Observed proportion")
    style(benefit, "Decision curves", "Threshold", "Net benefit per 100")
    benefit.legend(frameon=False, bbox_to_anchor=(1, 1), loc="upper left")
    return fig


def error_rates(report: Record) -> Figure:
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    selected = {k: v for k, v in models(report).items() if k in ("cotam", "B4")}
    palette = colors(list(selected))
    for name, record in selected.items():
        rows = record["participant_pooled"]["operating"]
        x = [row["threshold"] for row in rows]
        for axis, measure, title in zip(
            axes, ("missed_fraction", "false_alarm_fraction"), ("Missed events", "False alarms")
        ):
            y = [100 * row[measure] for row in rows]
            axis.plot(x, y, "o-", label=name, color=palette[name])
            for point, value in zip(rows, y):
                numerator = point["fn"] if measure == "missed_fraction" else point["fp"]
                denominator = numerator + (
                    point["tp"] if measure == "missed_fraction" else point["tn"]
                )
                axis.annotate(
                    f"{numerator}/{denominator}",
                    (point["threshold"], value),
                    xytext=(2, 6),
                    textcoords="offset points",
                    fontsize=8,
                )
            axis.set_xticks(x)
            axis.set_ylim(-3, 110)
            style(axis, title, "Decision threshold", "Percent")
    axes[0].legend(frameon=False)
    return fig


def fusion_chart(report: Record) -> Figure:
    groups: dict[str, dict[str, float]] = defaultdict(dict)
    for key, stats in report["weights"].items():
        arm, block = key.split(".")
        groups[arm][block] = stats["mean"]
    labels = sorted(groups)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.1), layout="constrained")
    bottom = np.zeros(len(labels))
    for tag, label, color in (("M", "Metagenome", BLUE), ("E", "Metabolome", TEAL)):
        values = np.array([groups[k].get(tag, 0) for k in labels])
        axes[0].bar(labels, values, bottom=bottom, label=label, color=color, width=0.55)
        bottom += values
        for position, stratum in enumerate(("within", "between")):
            cost = report["costs"].get(f"{tag}.{stratum}.geometric")
            if cost is None:
                continue
            dx = -0.08 if tag == "M" else 0.08
            axes[1].errorbar(
                position + dx, cost["mean"], yerr=cost["sd"], fmt="o", color=color, capsize=3
            )
    axes[0].legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.34), ncol=2)
    axes[1].set_xticks([0, 1], ["Within family", "Between families"])
    style(axes[0], "Mean fusion weights", "Target cohort", "Weight")
    style(axes[1], "Transport distance", "Platforms", "Mean with SD")
    return fig


def signature_chart(entries: list[Record]) -> Figure:
    ranked = sorted(entries, key=lambda r: abs(r["average_effect"]), reverse=True)[:20]
    ranked.reverse()
    labels = [str(row["name"]) for row in ranked]
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(11, max(3, 0.38 * len(labels))),
        layout="constrained",
        gridspec_kw={"width_ratios": [2, 1]},
    )
    for i, row in enumerate(ranked):
        val = row["average_effect"]
        tint = BLUE if val < 0 else RED
        axes[0].hlines(i, 0, val, color=tint, linewidth=1.4)
        axes[0].scatter(val, i, s=35, color=tint)
        axes[1].barh(i, row["selection"], height=0.53, color=TEAL)
    axes[0].set_yticks(range(len(labels)), labels, fontsize=8)
    axes[0].axvline(0, color=GREY, linewidth=0.75)
    axes[1].set_yticks([])
    axes[1].set_xlim(0, 1)
    style(axes[0], "Signed effects", "Attribution per standard deviation", "")
    style(axes[1], "Resampling", "Mean frequency", "")
    return fig


def sensitivity(frame: pd.DataFrame, variable: str) -> Figure:
    selected = frame.loc[(frame["variable"] == variable) & frame["complete"]]
    fig, axis = plt.subplots(figsize=(7, 4), layout="constrained")
    for (method, design), subset in selected.groupby(["method", "design"]):
        rows = subset.sort_values("level")
        x = rows["level"].to_numpy(dtype=float) * 100
        y = rows["estimate"].to_numpy(dtype=float)
        lo = rows["low"].to_numpy(dtype=float)
        hi = rows["high"].to_numpy(dtype=float)
        line = axis.plot(x, y, marker="o", label=f"{method} · {design}")[0]
        axis.fill_between(x, lo, hi, alpha=0.12, color=line.get_color())
    style(axis, "Sensitivity", variable.capitalize() + " (%)", "AUROC")
    axis.legend(frameon=False, bbox_to_anchor=(1, 1))
    return fig


def render(directory: Path) -> list[str]:
    index = load_json(directory / "index.json")
    output = directory / "figures"
    output.mkdir(exist_ok=True)
    generated = []
    for title in index["experiments"]:
        report = load_json(directory / title / "summary.json")
        if not models(report):
            continue
        figures = {"metrics": discrimination(report), "calibration": calibration(report)}
        if report["contrasts"]:
            figures["contrasts"] = differentials(report)
        if "cotam" in report["methods"]:
            figures["decisions"] = error_rates(report)
            if report["weights"] and report["costs"]:
                figures["weights"] = fusion_chart(report)
            if title.endswith(
                (
                    ".directed",
                    ".paired",
                    ".cross_region",
                    ".cross_platform",
                    ".genomes",
                    ".compounds",
                )
            ):
                figures["transfer"] = directed_grid(report)
        items = [
            entry
            for entry in report.get("signatures", [])
            if entry["average_effect"] is not None
            and entry["selection"] is not None
            and entry["name"].startswith(("M.", "E."))
        ]
        if items:
            figures["effects"] = signature_chart(items)
        for kind, fig in figures.items():
            name = title + "." + kind + ".png"
            save(fig, output / name)
            generated.append(name)
    if "sensitivity" in index["tables"]:
        data = pd.read_csv(directory / "tables" / "sensitivity.tsv", sep="\t")
        for variable in data["variable"].unique():
            name = variable + ".png"
            save(sensitivity(data, variable), output / name)
            generated.append(name)
    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw estimates from a completed analysis")
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    render(args.directory)


if __name__ == "__main__":
    main()
