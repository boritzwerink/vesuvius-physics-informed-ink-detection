# Explicit multiscale CT features for papyrus ink segmentation

Research candidate for the Vesuvius Challenge Progress Prize, December 2026.

## Contribution
A matched residual U-Net comparison on three public Kaggle papyrus fragments: nine CT depths alone versus the same depths plus 24 deterministic local texture channels. The baseline uses zero-filled additional channels to preserve parameter count. Each held-out fragment is scored on the same 50,000 eroded-mask coordinates; both variants use identical training patch sampling and 6,000 steps per seed (42 and 43). Predictions are averaged across the two seeds before computing per-fragment AP and ROC-AUC; summary is an unweighted mean of fragments.

The 24 channels are derived from depth mean, standard deviation, and two depth differences, each filtered at Gaussian scales 4, 16, 32 pixels of the stride-2 grid. For each, the local residual is normalized by its local RMS, and log RMS is included. This is a fixed engineered representation of CT texture, not a direct measurement of ink composition or topography.

## Results
| Fragment | Raw AP | Hybrid AP | Difference (percentage points) |
|---|---:|---:|---:|
| 1 | 38.48% | 49.18% | 10.70 |
| 2 | 29.27% | 34.45% | 5.18 |
| 3 | 30.60% | 45.05% | 14.44 |
| Macro mean | 32.79% | 42.89% | 10.11 |

Relative macro AP gain: 30.83%. Macro ROC-AUC: 0.6641 to 0.7224. All six seed-by-fragment paired AP comparisons favour the hybrid. The equal-weight raw/hybrid ensemble underperforms the hybrid macro AP (40.98%).

## Reproduction
- Kaggle: https://www.kaggle.com/competitions/vesuvius-challenge-ink-detection/data . Accept dataset terms, create a notebook, import `run_on_kaggle_v5.ipynb`, attach the competition data, enable GPU, Save & Run All. It trains 12 networks and exports scores, maps and checkpoints. The original run used Tesla T4 and torch 2.11.0+cu130; exact floating-point reproducibility is not guaranteed. Data and original trained checkpoints are not included in this smaller audit package; the user has them in `scroll_v5_outputs.zip`.
- Audit without CT data or GPU: install numpy and scikit-learn, then execute `python audit_scores.py v5_scores.zip --out audit_reproduced.json` and `python spatial_check.py v5_scores.zip spatial_reproduced.json`. The bundled predictions/labels are derived from the competition data: verify redistribution terms before publishing; otherwise distribute the scripts only and regenerate locally.
- `audit.json` confirms all archived metrics and paired coordinates/labels; `spatial_check.json` contains descriptive paired resampling results (150 draws for each of two block sizes). Block sizes 128/256 are in stride-2 grid pixels. These resampling ranges are not confidence intervals for performance on new scrolls. No inference about statistical significance across scrolls is made.
- The comparison images in `evidence` show IR, reference mask, raw CNN, hybrid CNN and equal-weight combined predictions left to right. These are grayscale probabilities, not transcriptions.

## Limitations and next test
This is an exploratory benchmark. All three fragments have informed earlier development decisions; the leave-one-fragment-out training protocol does not create an untouched final test set. Only two training seeds were used. Predictions contain false positives and do not reliably recover readable text. No superiority over a published ink reader, transfer to intact scrolls, or discovery of new text is demonstrated. Identical nominal architecture and budget do not rule out advantages arising from normalization or extra input information rather than physical specificity. No standard Zarr integration has been validated.

For a prospective test, choose a labelled scroll absent from all training and tuning, verify the official checkpoint's training manifest, and lock the test before looking at predictions. Use the official 9 µm tutorial and compatible surface-volume Zarr data, compare its frozen checkpoint against the same checkpoint plus a residual feature branch trained only on disjoint scrolls. Match physical spatial scales and depth coordinate/orientation (do not assume Kaggle slice indices match). Include a raw-only fine-tuning control with identical training budget and seed, and report paired AP, precision/recall, maps and false positives across held-out scrolls. Do not select thresholds on test labels. Current curated scroll labels may be pseudo-labels, not independent infrared truth; document label provenance. The experiment is not yet implemented or executed here.

## Related work and submission
- https://scrollprize.org/open_problems/ink_detection — official learned 3D/2D ink reader.
- https://scrollprize.org/data_datasets — curated ink labels and surface volumes.
- https://zenodo.org/records/20649795 — 2D texture-based unsupervised ink detection.
- https://zenodo.org/records/20766169 — volumetric texture analysis.
- https://www.nature.com/articles/s41598-026-58467-1 — surface topography and ink detection; descriptor analysis distinct from network inputs.
- https://scrollprize.org/prizes — current rules; verify at submission.

We do not claim first use of texture or proof of novelty. A possible contribution is the controlled demonstration that fixed locally normalized multiscale features improve this particular matched architecture. An external benchmark and integration would materially strengthen the case. Review dataset terms and rights before publishing artifacts. No prize is guaranteed.
