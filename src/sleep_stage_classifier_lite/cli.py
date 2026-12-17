"""Command-line interface: demo / train / evaluate / hypnogram.

Examples:
    python -m sleep_stage_classifier_lite demo
    python -m sleep_stage_classifier_lite demo --preview assets/preview.png
    python -m sleep_stage_classifier_lite hypnogram --hours 8
"""
from __future__ import annotations

import argparse

import numpy as np

from .classifier import SoftmaxRegression, stratified_split
from .features import extract_dataset
from .generator import generate_dataset, generate_epoch
from .hypnogram import simulate_night, sleep_efficiency, stage_proportions
from .metrics import accuracy, cohens_kappa, confusion_matrix, format_report
from .stages import STAGES


def run_pipeline(epochs_per_stage: int = 120, seed: int = 42) -> dict:
    """Generate data, extract features, train, and evaluate on held-out data."""
    epochs, labels = generate_dataset(epochs_per_stage, seed=seed)
    features = extract_dataset(epochs)
    train_idx, test_idx = stratified_split(labels, 0.3, seed=seed)
    model = SoftmaxRegression().fit(features[train_idx], labels[train_idx])
    pred = model.predict(features[test_idx])
    # Mean relative bandpower per stage (first five feature columns).
    mean_rel = np.vstack([
        features[labels == i][:, :5].mean(axis=0)
        for i in range(len(STAGES))])
    return {
        "model": model, "features": features, "labels": labels,
        "train_idx": train_idx, "test_idx": test_idx, "pred": pred,
        "accuracy": accuracy(labels[test_idx], pred),
        "kappa": cohens_kappa(labels[test_idx], pred, len(STAGES)),
        "cm": confusion_matrix(labels[test_idx], pred, len(STAGES)),
        "mean_rel_bandpower": mean_rel,
    }


def predict_night(model: SoftmaxRegression, hours: float = 8.0,
                  seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """Simulate a night, synthesise its epochs, and classify each one."""
    true_stages = simulate_night(hours=hours, seed=seed)
    rng = np.random.default_rng(seed + 1000)
    epochs = np.vstack([generate_epoch(STAGES[s], rng=rng)
                        for s in true_stages])
    pred = model.predict(extract_dataset(epochs))
    return true_stages, pred


def _print_header(result: dict, epochs_per_stage: int) -> None:
    print("sleep-stage-classifier-lite")
    print("synthetic single-channel EEG - educational only, "
          "not a medical device")
    print(f"dataset: {epochs_per_stage * len(STAGES)} epochs "
          f"({epochs_per_stage}/stage, 30 s each, 100 Hz)")
    print(f"train/test: {len(result['train_idx'])}/"
          f"{len(result['test_idx'])} epochs (stratified 70/30)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sleep-stage-classifier-lite")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("demo", "train", "evaluate"):
        p = sub.add_parser(name)
        p.add_argument("--epochs-per-stage", type=int, default=120)
        p.add_argument("--seed", type=int, default=42)
        if name == "demo":
            p.add_argument("--preview", default=None,
                           help="also write the preview PNG to this path")
    p = sub.add_parser("hypnogram")
    p.add_argument("--hours", type=float, default=8.0)
    p.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)

    if args.command == "hypnogram":
        stages = simulate_night(hours=args.hours, seed=args.seed)
        print(f"simulated night: {args.hours:.1f} h, "
              f"{len(stages)} epochs of 30 s")
        for name, frac in stage_proportions(stages).items():
            print(f"  {name:<5} {frac * 100:5.1f}%  "
                  f"({frac * args.hours * 60:6.1f} min)")
        print(f"sleep efficiency: {sleep_efficiency(stages) * 100:.1f}%")
        return 0

    result = run_pipeline(args.epochs_per_stage, seed=args.seed)
    _print_header(result, args.epochs_per_stage)
    if args.command == "train":
        losses = result["model"].loss_history_
        print(f"training loss: {losses[0]:.3f} -> {losses[-1]:.3f} "
              f"over {len(losses)} gradient-descent epochs")
        return 0

    print()
    print(format_report(result["labels"][result["test_idx"]],
                        result["pred"], STAGES))

    if args.command == "demo":
        true_night, pred_night = predict_night(result["model"])
        night_acc = accuracy(true_night, pred_night)
        print()
        print(f"overnight hypnogram: {len(true_night)} epochs, "
              f"epoch agreement {night_acc:.3f}, "
              f"sleep efficiency {sleep_efficiency(true_night) * 100:.1f}%")
        for name, frac in stage_proportions(true_night).items():
            print(f"  {name:<5} {frac * 100:5.1f}% of night")
        if args.preview:
            from .visualize import make_preview
            make_preview(
                args.preview, true_stages=true_night, pred_stages=pred_night,
                cm=result["cm"],
                mean_rel_bandpower=result["mean_rel_bandpower"],
                loss_history=result["model"].loss_history_,
                accuracy=result["accuracy"], kappa=result["kappa"])
            print(f"preview written to {args.preview}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
