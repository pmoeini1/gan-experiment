"""Compare the finished runs: rebuild the README's results table and the figures in results/.

    python compare.py

Run evaluate.py first; it writes the metrics.json files this reads.
"""

import csv
import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from data import load_mnist
from evaluate import generate
from models import NUM_PASSES, count_params, make_generator

SEEDS = [1, 2, 3]
RESULTS = Path("results")
README = Path("README.md")
TABLE_START, TABLE_END = "<!-- results:start -->", "<!-- results:end -->"

# (label, model, scoring mode in metrics.json)
ROWS = [
    ("regular", "regular", "standard"),
    ("regular_small", "regular_small", "standard"),
    ("loop", "loop", "standard"),
    ("gated_loop (weighted)", "gated_loop", "weighted"),
    ("gated_loop (early exit)", "gated_loop", "early_exit"),
]

BLUE, INK, MUTED, GRID, BASELINE = "#257de0", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "text.color": INK,
    "axes.edgecolor": BASELINE,
    "axes.labelcolor": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "savefig.dpi": 160,
    "savefig.bbox": "tight",
})


def run_dir(model, seed):
    return Path("outputs") / f"{model}_seed{seed}"


def load_scores(model, mode):
    return [json.loads((run_dir(model, seed) / "metrics.json").read_text())[mode] for seed in SEEDS]


def late_score_gap(model, last_rows=20):
    """How much higher the discriminator scored real images than fakes over the last 2,000 steps."""
    gaps = []
    for seed in SEEDS:
        with open(run_dir(model, seed) / "log.csv", newline="") as f:
            log = list(csv.DictReader(f))[-last_rows:]
        gaps.append(mean(float(row["score_real"]) - float(row["score_fake"]) for row in log))
    return mean(gaps)


def results_table():
    lines = [
        "| Model | Params | Distance (mean ± SD) | " + " | ".join(f"Seed {s}" for s in SEEDS)
        + " | Digits | Confident | Avg passes | Real-fake gap |",
        "|---|--:|--:|" + "--:|" * len(SEEDS) + "--:|--:|--:|--:|",
    ]
    for label, model, mode in ROWS:
        scores = load_scores(model, mode)
        distances = [s["distance"] for s in scores]
        passes = mean(s["avg_passes"] for s in scores) if "avg_passes" in scores[0] else NUM_PASSES
        cells = [
            label,
            f"{count_params(make_generator(model)):,}",
            f"{mean(distances):.1f} ± {stdev(distances):.1f}",
            *(f"{d:.1f}" for d in distances),
            f"{min(s['digits'] for s in scores)}/10",
            f"{mean(s['confident'] for s in scores):.0%}",
            f"{passes:.1f}",
            f"{late_score_gap(model) + 0.0:.4f}",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def plot_distances(path):
    fig, ax = plt.subplots(figsize=(7, 2.8))
    for y, (_, model, mode) in enumerate(ROWS):
        distances = [s["distance"] for s in load_scores(model, mode)]
        ax.scatter(distances, [y] * len(distances), s=60, color=BLUE, edgecolor="white", linewidth=1.5, zorder=3)
        ax.plot([mean(distances)] * 2, [y - 0.3, y + 0.3], color=INK, linewidth=2, zorder=2)
        ax.text(max(distances) + 0.5, y, f"{mean(distances):.1f}", va="center")
    ax.set_yticks(range(len(ROWS)), [label for label, _, _ in ROWS], color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 20)
    ax.set_xticks(range(0, 21, 5))
    ax.set_xlabel("Fréchet distance (lower is better)")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.tick_params(length=0)
    ax.spines["left"].set_visible(False)
    ax.set_title("Distance to real digits: one dot per seed, line and number show the mean", loc="left", fontsize=10)
    fig.savefig(path)
    plt.close(fig)


def plot_exit_steps(path):
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.8), sharey=True)
    panels = [("weighted", "Weight given to each pass"), ("early_exit", "Images stopping at each pass (early exit)")]
    passes = range(1, NUM_PASSES + 1)
    for ax, (mode, title) in zip(axes, panels):
        by_seed = [s["exit_shares"] for s in load_scores("gated_loop", mode)]
        average = [mean(shares) for shares in zip(*by_seed)]
        ax.bar(passes, average, width=0.6, color=BLUE)
        for x, share in zip(passes, average):
            ax.text(x, share + 0.015, f"{share:.0%}", ha="center", fontsize=9)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xticks(list(passes))
        ax.set_xlabel("Pass")
        ax.set_ylim(0, 0.75)
        ax.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.tick_params(length=0)
        ax.spines["left"].set_visible(False)
    fig.suptitle("Where gated_loop exits, averaged over seeds", x=0.07, y=1.04, ha="left", fontsize=11)
    fig.savefig(path)
    plt.close(fig)


def plot_samples(path, per_seed=8):
    """The first images each run makes from the same noise, not hand-picked."""
    def strip(images):  # (n, 1, 14, 14) -> one row of digits with gaps
        padded = torch.nn.functional.pad(images[:, 0], (1, 1, 1, 1), value=-1)
        return torch.cat(list(padded), dim=1)

    rows = []
    for label, model, mode in ROWS:
        strips = []
        for seed in SEEDS:
            checkpoint = torch.load(run_dir(model, seed) / "checkpoint.pt", map_location="cpu", weights_only=True)
            generator = make_generator(model).eval()
            generator.load_state_dict(checkpoint["generator_average"])
            strips.append(strip(generate(generator, per_seed, early_exit=mode == "early_exit")[0]))
        rows.append((label, strips))
    real = load_mnist(train=False)[0][: per_seed * len(SEEDS)]
    rows.append(("real MNIST", [strip(chunk) for chunk in real.split(per_seed)]))

    fig, axes = plt.subplots(len(rows), len(SEEDS), figsize=(11, 3.1), gridspec_kw={"wspace": 0.03, "hspace": 0.08})
    for row_axes, (label, strips) in zip(axes, rows):
        for ax, image in zip(row_axes, strips):
            ax.imshow(image, cmap="gray", vmin=-1, vmax=1, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
        row_axes[0].set_ylabel(label, rotation=0, ha="right", va="center", color=INK)
    for ax, seed in zip(axes[0], SEEDS):
        ax.set_title(f"Seed {seed}", fontsize=9, color=MUTED, pad=3)
    fig.savefig(path)
    plt.close(fig)


def update_readme(table):
    text = README.read_text(encoding="utf-8")
    before, rest = text.split(TABLE_START)
    after = rest.split(TABLE_END)[1]
    README.write_text(f"{before}{TABLE_START}\n{table}\n{TABLE_END}{after}", encoding="utf-8")


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    table = results_table()
    print(table)
    plot_distances(RESULTS / "distances.png")
    plot_exit_steps(RESULTS / "exit_steps.png")
    plot_samples(RESULTS / "samples.png")
    update_readme(table)
    print("\nUpdated README.md and the figures in results/")
