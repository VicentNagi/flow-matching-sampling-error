"""Shared CPU runtime and output conventions for the six experiments."""

import json
import os
import platform
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "ais6002-matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

# Paths stay relative to the extracted package, regardless of the working directory.
ROOT = Path(__file__).resolve().parents[1]
SEEDS = (11, 23, 37)
COLORS = ("#263548", "#ba5b30", "#207c77", "#7857a2")
# Keep CPU timing comparisons on one PyTorch compute thread.
torch.set_num_threads(1)


# Separate generators prevent sampling from changing the training stream.
def generator(seed):
    return torch.Generator().manual_seed(seed)


# The two hidden layers use smooth SiLU activations. The final velocity is unbounded.
def mlp(inputs, outputs, width=64):
    return nn.Sequential(
        nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, width),
        nn.SiLU(), nn.Linear(width, outputs),
    )


def optimizer_step(optimizer, loss):
    if not loss.isfinite():
        raise ValueError(f"Non-finite training loss: {loss.item()}")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()


def output_dir(letter):
    output = ROOT / "runs" / letter
    output.mkdir(parents=True, exist_ok=True)
    return output


def save_results(output, config, rows, **extra):
    results = {
        "environment": {
            "python": platform.python_version(), "torch": torch.__version__,
            "numpy": np.__version__, "matplotlib": matplotlib.__version__,
            "platform": platform.platform(), "device": "cpu", "threads": torch.get_num_threads(),
        },
        "config": {"seeds": SEEDS, **config}, "rows": rows, **extra,
    }
    # Stage the JSON beside its destination so a failed write cannot truncate the previous metrics.
    staged = output / "metrics.tmp"
    staged.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    staged.replace(output / "metrics.json")


def save_figure(figure, output, name):
    figure.savefig(output / f"{name}.png", dpi=155, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def total_variation(left, right):
    return float(0.5 * np.abs(left - right).sum())
