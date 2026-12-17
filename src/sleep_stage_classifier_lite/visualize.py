"""Preview figure built from a real pipeline run (matplotlib, Agg backend).

Four panels: true vs predicted overnight hypnogram, confusion matrix,
mean relative bandpower per stage, and the softmax training-loss curve.
Every number drawn here comes from the run that produced it.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .stages import BAND_NAMES, STAGES

# Classic hypnogram ordering: Wake at the top, N3 at the bottom.
_STAGE_Y = {"Wake": 4, "REM": 3, "N1": 2, "N2": 1, "N3": 0}


def _hypnogram_axis(ax, true_stages, pred_stages):
    hours = np.arange(len(true_stages)) * 30 / 3600
    to_y = lambda s: [_STAGE_Y[STAGES[int(v)]] for v in s]  # noqa: E731
    ax.step(hours, to_y(true_stages), where="post", lw=1.1,
            color="#1d3557", label="true")
    ax.step(hours, to_y(pred_stages), where="post", lw=0.8, alpha=0.65,
            color="#e63946", label="predicted")
    ordered = sorted(_STAGE_Y.items(), key=lambda kv: kv[1])
    ax.set_yticks([v for _, v in ordered])
    ax.set_yticklabels([k for k, _ in ordered])
    ax.set_xlabel("hours from lights-out")
    ax.set_title("Overnight hypnogram (30 s epochs)")
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(alpha=0.25)


def make_preview(path, *, true_stages, pred_stages, cm,
                 mean_rel_bandpower, loss_history, accuracy, kappa):
    """Render the 2x2 preview PNG and return ``path``."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    fig.suptitle(
        "sleep-stage-classifier-lite — synthetic EEG, softmax from scratch\n"
        f"held-out accuracy {accuracy:.3f} · Cohen's kappa {kappa:.3f}",
        fontsize=12)
    _hypnogram_axis(axes[0, 0], true_stages, pred_stages)

    ax = axes[0, 1]
    image = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(STAGES)), STAGES)
    ax.set_yticks(range(len(STAGES)), STAGES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("Confusion matrix (held-out epochs)")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black",
                    fontsize=9)
    fig.colorbar(image, ax=ax, shrink=0.85)

    ax = axes[1, 0]
    x = np.arange(len(BAND_NAMES))
    width = 0.16
    for i, stage in enumerate(STAGES):
        ax.bar(x + (i - 2) * width, mean_rel_bandpower[i], width, label=stage)
    ax.set_xticks(x, BAND_NAMES)
    ax.set_ylabel("mean relative bandpower")
    ax.set_title("Spectral fingerprint per stage (Welch bandpower)")
    ax.legend(fontsize=8, ncol=5)
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1, 1]
    ax.plot(loss_history, color="#2a9d8f", lw=1.4)
    ax.set_xlabel("gradient-descent epoch")
    ax.set_ylabel("cross-entropy loss")
    ax.set_title("Softmax regression training loss")
    ax.grid(alpha=0.25)

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
