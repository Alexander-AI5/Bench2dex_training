"""Render observed training and evaluation metrics under ckpt/."""
import argparse
import csv
import os
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def save(fig, path):
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".png", delete=False) as tmp:
        name = tmp.name
    try:
        fig.savefig(name, dpi=160, bbox_inches="tight")
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)
        plt.close(fig)


def plot_loss(path, final):
    records = rows(path)
    steps = np.array([int(r["step"]) for r in records])
    loss = np.array([float(r["loss"]) for r in records])
    if len(steps) == 0 or np.any(np.diff(steps) <= 0) or not np.all(np.isfinite(loss)):
        raise ValueError("Expected finite loss values at increasing optimizer steps")
    if final and steps[-1] != 20000:
        raise ValueError("Final loss plot requires optimizer step 20000")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(steps, loss, color="#7a9eb5", lw=.7, alpha=.65, label="Logged training loss")
    w = min(100, len(loss))
    ax.plot(steps[w-1:], np.convolve(loss, np.ones(w)/w, mode="valid"),
            color="#114b64", lw=1.8, label=f"Trailing mean ({w} logged values)")
    ax.set(xlabel="Optimizer update", ylabel="Loss", title="Task 26  |  GR00T N1.7 training loss")
    ax.grid(axis="y", alpha=.2)
    ax.legend(frameon=False)
    save(fig, path.with_suffix(".png"))


def plot_success(path, final):
    records = rows(path)
    steps = np.arange(1, len(records) + 1)
    outcomes = np.array([{"1": 1, "0": 0, "true": 1, "false": 0}[r["success"].lower()] for r in records])
    if not len(steps) or [int(r["attempt"]) for r in records] != steps.tolist():
        raise ValueError("Expected consecutive, completed attempts starting at 1")
    if len(steps) > 30 or final and len(steps) != 30:
        raise ValueError("Final checkpoint requires 30 attempts")
    rates = np.cumsum(outcomes) / steps
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(steps, rates, marker="o", markersize=4, color="#17685c", lw=2)
    ax.set(xlabel="Completed closed-loop attempt", ylabel="Cumulative success rate",
           title=f"Task 26  |  Step 20,000  |  {outcomes.sum()}/{len(steps)} successes",
           xlim=(.75,30.25), ylim=(-.035,1.035))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=10, integer=True))
    ax.grid(axis="y", alpha=.2)
    save(fig, path.with_suffix(".png"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, default=Path(__file__).resolve().parents[1] / "ckpt")
    parser.add_argument("--final", action="store_true", help="Require all requested measurements.")
    args = parser.parse_args()
    for name, plot in (("loss", plot_loss), ("success", plot_success)):
        path = args.ckpt / f"{name}.csv"
        if args.final or path.is_file() and rows(path):
            plot(path, args.final)
