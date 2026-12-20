import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def draw(root):
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#b3bec9", "text.color": "#182d41", "axes.titleweight": "bold",
                         "xtick.color": "#42576b", "ytick.color": "#42576b"})
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.8), layout="constrained", width_ratios=[4, 7, 7])
    groups = ("coarse-v2", "shared-v2", "shared-v3")
    for ax, name, title in zip(axes, groups, ("Coarse + aux", "Shared + aux", "Shared + bias")):
        layers = read(root / f"{name}-analysis.json")["routing"]
        loads = np.array([layer["relative_load"] for layer in layers])
        im = ax.imshow(loads, cmap="RdBu_r", vmin=0, vmax=2, aspect="auto")
        ax.set_title(title, pad=12)
        ax.set_xticks(range(loads.shape[1]), range(1, loads.shape[1]+1))
        ax.set_yticks(range(len(loads)), range(1, len(loads)+1))
        ax.set_xlabel("Expert")
        if ax == axes[0]:
            ax.set_ylabel("Layer")
        for (i, j), value in np.ndenumerate(loads):
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(value-1) > 0.58 else "#0f2333")
    fig.colorbar(im, ax=axes, label="Assignments / layer mean", shrink=.86)
    fig.savefig(root / "experts.png", dpi=170)
    plt.close(fig)

    attn = ("A-gpt2", "B-mha", "C-mla", "D-dsa")
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.2), layout="constrained")
    small, batch, right = axes
    for ax in axes:
        ax.grid(axis="y", color="#dce5ed", linewidth=.7)
        ax.set_axisbelow(True)
    series = [("none", "Full prefix", "#97a9bb"), ("dynamic", "Dynamic", "#3761a1"),
              ("static", "Static", "#007e73")]
    for ax, file in [(small, "timed"), (batch, "batch")]:
        records = []
        for group in attn:
            path = root / f"{group}-{file}.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            records.append({row["mode"]: row["decode_ms_per_token"] for row in rows})
        for i, (mode, label, color) in enumerate(series):
            bars = ax.bar(np.arange(4)+(i-1)*.27, [r[mode] for r in records], width=.245, color=color, label=label)
            ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=2, rotation=90)
        ax.set_xticks(range(4), ["GPT-2", "MHA", "MLA", "DSA"])
        ax.set_ylabel("ms / decode step")
        row = rows[0]
        ax.set_title(f'Batch {row["batch"]}  ·  {row["prompt"]} + {row["steps"]} tokens', loc="left", pad=12)
        ax.legend(ncols=3, loc="upper left", frameon=False, fontsize=9, handlelength=1.3, columnspacing=1.2)
        ax.margins(y=.35)
    selection = read(root / "D-dsa-analysis.json")["selection"]
    for key, label, color in (("mass", "Attention mass", "#007e73"), ("recall", "Top-128 recall", "#3761a1")):
        right.plot(range(1, 13), [100*r[key] for r in selection], "o-", label=label, color=color, ms=4)
    right.set_title("DSA selection by layer", loc="left", pad=12)
    right.set(xticks=range(1, 13), ylim=(0, 100), xlabel="Layer", ylabel="Percent")
    right.legend(loc="lower right", frameon=False, fontsize=9)
    fig.savefig(root / "decode.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("results/diagnostics"))
    draw(parser.parse_args().root)
