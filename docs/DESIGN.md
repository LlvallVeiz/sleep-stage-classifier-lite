# Design

## Pipeline

```
stage profile (stages.py)
  -> synthetic 30 s epoch, 100 Hz (generator.py)
  -> Welch PSD -> bandpower + entropy + Hjorth (features.py, 16 features)
  -> softmax regression, gradient descent (classifier.py)
  -> accuracy / Cohen's kappa / confusion matrix (metrics.py)
  -> Markov night simulation + per-epoch prediction (hypnogram.py, cli.py)
  -> preview figure from the same run (visualize.py)
```

## Modules

| Module | Responsibility |
| --- | --- |
| `stages.py` | AASM stage names, EEG band definitions, spectral profiles |
| `generator.py` | Frequency-domain synthetic EEG per stage, N2 spindles |
| `features.py` | Welch PSD, bandpower, spectral entropy, Hjorth parameters |
| `classifier.py` | Stratified split + softmax regression from scratch |
| `metrics.py` | Accuracy, Cohen's kappa, confusion matrix, per-stage F1 |
| `hypnogram.py` | Markov-chain overnight stage sequence, proportions |
| `visualize.py` | 2x2 preview PNG (hypnogram, confusion, bandpower, loss) |
| `cli.py` | `demo` / `train` / `evaluate` / `hypnogram` subcommands |

## Key parameters

- Epoch: 30 s (AASM), sampling rate 100 Hz, single channel, microvolts.
- Welch: 4 s Hann segments, 50% overlap.
- Features (16): relative + log absolute bandpower for delta/theta/alpha/
  sigma/beta, log total power, spectral entropy, log RMS, Hjorth mobility,
  Hjorth complexity, zero-crossing rate.
- Classifier: softmax regression, lr 0.5, 600 full-batch GD epochs,
  L2 = 1e-3, features standardised on the training split only.
- Default run: 120 epochs/stage (600 total), stratified 70/30 split,
  seed 42; night simulation seed 7.

## Honesty boundary

All data are synthetic and generated from the same textbook profiles the
features are designed around, so held-out accuracy is an upper-bound
demonstration of the pipeline, not an estimate of performance on real PSG.
See `docs/RESEARCH.md` for limitations and the Sleep-EDF next step.
