# Research notes — sleep-stage-classifier-lite

## Problem framing

Polysomnography (PSG) is the clinical gold standard for sleep studies, but
scoring a full night by hand is slow: a trained technologist labels every
30-second epoch as Wake, N1, N2, N3, or REM following the American Academy
of Sleep Medicine (AASM) scoring rules. Automatic sleep staging tries to
reproduce that labelling from EEG (often a single channel in wearable
devices), which is why spectral bandpower features and agreement statistics
such as Cohen's kappa are the standard toolkit in this literature.

This project is an educational, from-scratch miniature of that pipeline.
**The EEG here is synthetic** — generated from textbook spectral profiles —
so the numbers demonstrate the method, not clinical performance. It is not
a medical device and must not be used for diagnosis.

## What the literature says (and how it shaped this code)

- **30-second epochs, five stages.** AASM scoring assigns one of Wake, N1,
  N2, N3, REM to each 30 s epoch. The generator, hypnogram simulator, and
  classifier all use exactly that unit.
- **Stage spectral signatures.** Wake shows occipital alpha (8–13 Hz) plus
  beta; N1 is low-amplitude mixed theta (4–8 Hz) as alpha drops out; N2 is
  defined by sleep spindles (sigma, ~12–14 Hz) and K-complexes on a theta
  background; N3 is dominated by high-amplitude slow waves (delta,
  0.5–4 Hz); REM returns to low-amplitude mixed frequencies with sawtooth
  theta. `stages.py` encodes these as relative band weights, and the N2
  generator adds explicit spindle bursts.
- **Bandpower via Welch's method.** Averaging Hann-windowed periodograms
  (Welch, 1967) is the classic low-variance PSD estimator for short EEG
  segments. `features.py` implements it directly with NumPy FFTs and
  integrates delta/theta/alpha/sigma/beta power, alongside spectral
  entropy and Hjorth mobility/complexity.
- **N1 is the hard class.** Across automatic-staging studies, N1 has the
  lowest per-stage F1 because its theta pattern overlaps Wake and REM.
  That is exactly what the confusion matrix here shows: all held-out errors
  are N1↔REM confusions, while Wake/N2/N3 separate cleanly on synthetic
  data.
- **Kappa, not just accuracy.** Sleep-scoring agreement is reported with
  Cohen's kappa (Cohen, 1960), which corrects for chance agreement given
  imbalanced stage proportions (N2 alone is ~45–55% of a typical night).
  `metrics.py` implements kappa, macro F1, and per-stage precision/recall
  from scratch.
- **Real data would come from PhysioNet.** The standard open benchmark is
  the Sleep-EDF Expanded database (Kemp et al.), with whole-night PSG and
  hypnograms. Swapping the synthetic generator for Sleep-EDF epochs is the
  natural next step; expect substantially lower accuracy on real EEG
  (human inter-scorer kappa is typically ~0.75–0.85).

## Design choices

- **Softmax regression from scratch** (full-batch gradient descent, L2,
  standardised features) instead of scikit-learn, so the learning step is
  fully inspectable. A linear model is a fair baseline for bandpower
  features and keeps the decision boundary interpretable per band.
- **Markov hypnogram.** A first-order transition matrix with REM pressure
  rising and N3 pressure fading across the night reproduces plausible
  stage proportions (seed 7, 8 h: Wake 5.9%, N1 8.2%, N2 45.8%, N3 17.7%,
  REM 22.3%; sleep efficiency 94.1%).
- **Per-epoch jitter.** Band weights vary log-normally per epoch so the
  classifier cannot memorise a fixed spectrum per stage.

## Limitations

- Synthetic spectra are smooth Gaussian bumps; real EEG has artifacts
  (eye blinks, muscle, movement), subject variability, and stage
  transitions inside epochs.
- Single channel only; clinical scoring also uses EOG and chin EMG, which
  is what separates REM (rapid eye movements, atonia) from N1 in practice.
- No temporal context: real systems smooth predictions across neighbouring
  epochs (HMM/CRF/sequence models); this classifier scores epochs
  independently.

## References

- Berry, R. B., et al. *The AASM Manual for the Scoring of Sleep and
  Associated Events.* American Academy of Sleep Medicine.
  https://aasm.org/clinical-resources/scoring-manual/
- Iber, C., Ancoli-Israel, S., Chesson, A., & Quan, S. F. (2007). *The AASM
  Manual for the Scoring of Sleep and Associated Events: Rules,
  Terminology and Technical Specifications.* AASM, Westchester, IL.
- Welch, P. D. (1967). The use of fast Fourier transform for the estimation
  of power spectra: a method based on time averaging over short, modified
  periodograms. *IEEE Transactions on Audio and Electroacoustics*, 15(2),
  70–73. https://doi.org/10.1109/TAU.1967.1161901
- Cohen, J. (1960). A coefficient of agreement for nominal scales.
  *Educational and Psychological Measurement*, 20(1), 37–46.
  https://doi.org/10.1177/001316446002000104
- Kemp, B., Zwinderman, A. H., Tuk, B., Kamphuisen, H. A. C., & Oberye,
  J. J. L. (2000). Analysis of a sleep-dependent neuronal feedback loop:
  the slow-wave microcontinuity of the EEG. *IEEE Transactions on
  Biomedical Engineering*, 47(9), 1185–1194.
  https://doi.org/10.1109/10.867928 — dataset:
  https://physionet.org/content/sleep-edfx/1.0.0/
- Koley, B., & Dey, D. (2012). An ensemble system for automatic sleep
  stage classification using single channel EEG signal. *Computers in
  Biology and Medicine*, 42(12), 1186–1195.
  https://doi.org/10.1016/j.compbiomed.2012.09.012
- Hjorth, B. (1970). EEG analysis based on time domain properties.
  *Electroencephalography and Clinical Neurophysiology*, 29(3), 306–310.
  https://doi.org/10.1016/0013-4694(70)90143-4
- Rechtschaffen, A., & Kales, A. (Eds.). (1968). *A Manual of Standardized
  Terminology, Techniques and Scoring System for Sleep Stages of Human
  Subjects.* UCLA Brain Information Service.
