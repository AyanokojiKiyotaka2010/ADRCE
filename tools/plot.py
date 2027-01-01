#!/usr/bin/env python3
"""Draws the failure map: the fastest single-threaded method per data shape and operation."""
import csv
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

COLORS = {"raw": "#b8b8b8", "zonemap": "#ffe08a", "rle": "#f4a261", "bitpack": "#7fc8a9", "delta": "#8ab6f9", "dict": "#d7a9e3"}


def main(source, target):
    sweeps = defaultdict(dict)
    with open(source, newline="") as f:
        for r in csv.DictReader(f):
            if r["method"] == "raw-parallel":  # multithreaded, so not comparable
                continue
            cell = sweeps[r["sweep"]].setdefault((int(r["param"]), r["op"]), {})
            cell[r["method"]] = float(r["speedup"])
    if not sweeps:
        sys.exit("no rows in " + source)
    fig, axes = plt.subplots(len(sweeps), 1, figsize=(10, 3 * len(sweeps)), squeeze=False)
    for ax, (name, cells) in zip(axes[:, 0], sweeps.items()):
        params = sorted({p for p, _ in cells})
        ops = list(dict.fromkeys(op for _, op in cells))
        for x, p in enumerate(params):
            for y, op in enumerate(ops):
                method, speedup = max(cells[p, op].items(), key=lambda kv: kv[1])
                key = "raw" if method.startswith("raw") else method
                ax.add_patch(plt.Rectangle((x, y), 1, 1, color=COLORS[key], ec="white"))
                label = "raw" if key == "raw" else f"{key} {speedup:.1f}x"
                ax.text(x + 0.5, y + 0.5, label, ha="center", va="center", fontsize=8)
        ax.set_xlim(0, len(params))
        ax.set_ylim(len(ops), 0)
        ax.set_xticks([i + 0.5 for i in range(len(params))], [str(p) for p in params])
        ax.set_yticks([i + 0.5 for i in range(len(ops))], ops)
        ax.set_title(name)
    fig.legend(handles=[Patch(color=c, label=k) for k, c in COLORS.items()], loc="upper center", ncol=6)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.5 / (3 * len(sweeps))))
    fig.savefig(target, dpi=130)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: plot.py survey.csv map.png")
    main(sys.argv[1], sys.argv[2])
