# sleep-stage-classifier-lite

Automatic sleep staging from a single EEG channel, built from scratch in
Python: synthetic AASM-stage EEG generation, Welch bandpower feature
extraction, and a softmax regression classifier trained by gradient descent
— NumPy only, no scikit-learn. A biomedical signal-processing and machine
learning portfolio project covering EEG spectral analysis, sleep medicine
fundamentals (Wake / N1 / N2 / N3 / REM), and honest model evaluation with
Cohen's kappa.

![Preview](assets/preview.png)

Built by [Muhammad Rivaldy Pratama](https://github.com/LlvallVeiz) (LlvallVeiz).

> **Honesty note:** the EEG in this project is *synthetic*, generated from
> textbook spectral profiles for education. This is not a medical device
> and the accuracy below is not a clinical claim.

## Results (default run, seed 42)

600 synthetic 30-second epochs (120 per stage, 100 Hz), stratified 70/30
train/test split, evaluated on 180 held-out epochs:

| Metric | Value |
| --- | --- |
| Accuracy | **0.944** |
| Cohen's kappa | **0.931** |
| Macro F1 | **0.944** |
| Overnight hypnogram epoch agreement (960 epochs) | **0.966** |

Per-stage F1: Wake 1.000, N1 0.865, N2 1.000, N3 1.000, REM 0.857. Every
held-out error is an N1↔REM confusion — the same pair that is hardest in
real automatic sleep staging, because both stages show low-amplitude
mixed theta activity. The full captured output of this run is in
[`examples/demo_output.txt`](examples/demo_output.txt), and the preview
figure above is rendered from that same run (hypnogram, confusion matrix,
mean relative bandpower per stage, training loss).

The simulated 8-hour night (seed 7) yields Wake 5.9%, N1 8.2%, N2 45.8%,
N3 17.7%, REM 22.3%, sleep efficiency 94.1% — see
[`examples/hypnogram_output.txt`](examples/hypnogram_output.txt).

## What it does

1. **Generates synthetic EEG per AASM stage** in the frequency domain:
   Gaussian spectral bumps weighted per stage (Wake = alpha/beta,
   N1 = theta, N2 = theta + sigma spindles, N3 = high-amplitude delta,
   REM = low-amplitude theta/beta), random phase, inverse FFT, plus
   explicit 13 Hz sleep-spindle bursts in N2 and per-epoch log-normal
   jitter so no two epochs are identical.
2. **Extracts 16 features from scratch**: Welch PSD (4 s Hann segments,
   50% overlap, implemented with `np.fft.rfft`), relative and log absolute
   bandpower for delta/theta/alpha/sigma/beta, spectral entropy, log RMS,
   Hjorth mobility/complexity, zero-crossing rate. (Sigma 12–16 Hz overlaps
   the beta band, so relative bandpowers need not sum to 1.)
3. **Trains softmax (multinomial logistic) regression from scratch**:
   full-batch gradient descent, L2 regularisation, feature standardisation
   fitted on the training split only, stratified split implemented by hand.
4. **Evaluates like the sleep literature**: accuracy, Cohen's kappa,
   macro F1, per-stage precision/recall, confusion matrix.
5. **Simulates a full night** with a Markov stage-transition model (REM
   pressure rises, N3 pressure fades), classifies every 30 s epoch, and
   plots the true vs predicted hypnogram.

## Quick start

```bash
pip install -r requirements.txt

PYTHONPATH=src python -m sleep_stage_classifier_lite demo
PYTHONPATH=src python -m sleep_stage_classifier_lite demo --preview assets/preview.png
PYTHONPATH=src python -m sleep_stage_classifier_lite train
PYTHONPATH=src python -m sleep_stage_classifier_lite evaluate --epochs-per-stage 200
PYTHONPATH=src python -m sleep_stage_classifier_lite hypnogram --hours 8
```

## Project layout

```
src/sleep_stage_classifier_lite/
  stages.py      AASM stages, EEG bands, spectral profiles
  generator.py   synthetic EEG epoch/dataset generation
  features.py    Welch PSD, bandpower, entropy, Hjorth (from scratch)
  classifier.py  stratified split + softmax regression (from scratch)
  metrics.py     accuracy, Cohen's kappa, confusion matrix, F1
  hypnogram.py   Markov overnight stage simulation
  visualize.py   preview figure from a real run
  cli.py         demo / train / evaluate / hypnogram
tests/           pytest suite (generator, features, classifier, metrics,
                 hypnogram, CLI)
examples/        run_demo.py + captured real outputs
docs/            RESEARCH.md (literature + references), DESIGN.md
assets/          preview.png rendered from the default run
```

## Tests

```bash
python -m pytest tests -q
```

## Skills demonstrated

Python, NumPy, biomedical signal processing, EEG spectral analysis
(Welch PSD, bandpower), sleep staging (AASM), machine learning from
scratch (softmax regression, gradient descent), model evaluation
(Cohen's kappa, confusion matrix, macro F1), Markov-chain simulation,
matplotlib data visualisation, pytest, CLI design.

## Limitations & next steps

- Synthetic data only; real EEG (e.g. PhysioNet Sleep-EDF) has artifacts,
  subject variability, and within-epoch transitions, and would score
  substantially lower — human inter-scorer kappa is ~0.75–0.85.
- Single channel: clinical scoring also uses EOG/EMG, which is what
  separates REM from N1 in practice.
- Epochs are classified independently; adding temporal smoothing
  (HMM/sequence model) is the natural next step.

Background, design rationale, and references: [`docs/RESEARCH.md`](docs/RESEARCH.md)
and [`docs/DESIGN.md`](docs/DESIGN.md).

## License

MIT — see [`LICENSE`](LICENSE).
