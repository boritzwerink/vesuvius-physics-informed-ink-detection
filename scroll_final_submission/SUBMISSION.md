# Progress Prize submission draft

**Title:** Explicit locally normalized multiscale CT texture features for neural papyrus ink segmentation

We investigate fixed multiscale CT texture channels as complementary inputs to a residual U-Net. In exploratory leave-one-fragment-out experiments on three public papyrus fragments, with two seeds and matched training budgets, the hybrid achieves macro AP of 42.89% versus 32.79% for the raw-input control (approximately 30.8% relative improvement). All six paired seed-by-fragment comparisons improve. We provide code, paired scores for local verification, and a spatial robustness audit.

We also test a separate lightweight refinement pipeline around the official 9 µm reader. On three official validation regions, macro AP is 73.23% for the official checkpoint, 75.25% for prediction-only refinement and 74.70% for refinement with physical features. The latter improves AP versus the official checkpoint on all three cases but does not outperform prediction-only refinement overall. This suggests that engineered features can help the matched V5 architecture but are not yet established as complementary to the official reader.

Limitations: the Kaggle fragments guided iterative development; the official regions are not unseen to checkpoint development; labels may be influenced by earlier predictions. We do not claim new readable text, independently validated cross-scroll superiority, or first use of texture-based ink detection.

Repository: [insert public URL after publishing].
