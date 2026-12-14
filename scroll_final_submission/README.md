# Explicit multiscale CT texture for papyrus ink segmentation

## Main contribution
V5: controlled residual U-Net comparison on three Kaggle papyrus fragments. Adding deterministic locally normalized CT texture channels increases mean AP from 32.79% to 42.89% (+10.10 percentage points, approximately 30.8% relative). All six paired seed-by-fragment comparisons improve. See v5/README.md for the original protocol, code and audit. The original notebook and saved scores are included; the large CT data and trained weights are not bundled.

## Follow-up with official 9 µm reader
V6b: train two gradient-boosted refiners on native PHerc. 139 segments w035/w039/w040/w041 and evaluate on w044. The official baseline AP is 99.9175%, control 99.9244%, hybrid 99.9252%. The gain is negligible, and w044 contributed to official checkpoint development.

V6c: retain the V6b training features and hyperparameters, evaluate on the official validation masks for three aligned segments. The three macro AP values are 73.23% (official), 75.25% (prediction-only control), 74.70% (physical hybrid). The hybrid improves AP on all three segments versus official, but loses to the prediction-only control on two. The physical channels therefore do not demonstrate consistent incremental value in this transfer experiment. No claim of superiority over official methods is warranted. The evaluation regions were used in official checkpoint development; annotation provenance may include earlier predictions. The result is not an independent test on unseen scrolls. V6 uses a different representation and refinement architecture than V5, so it does not isolate a direct transfer of the V5 network.

## Reproduction
V5: see v5/README.md and included notebook. V6c score audit: `python v6c/reproduce_metrics.py` (numpy, scikit-learn). V6c runner requires the original Kaggle environment, official checkpoint and V6b feature caches; those are not bundled. V6b/V6c saved results and scores are provided for local review. The V6c script includes the corrected validation-mask selection. The results.json field intersection_pixels is a legacy name and actually reports the number of validation-mask pixels, not an intersection. V6b full reproduction is not self-contained in this archive.

## Limitations
Exploratory development on repeatedly consulted fragments; two seeds; no independently verified new text, no claim of novelty priority, no claim of reliable readability. V6 results are mixed. See original V5 audit for additional limitations. Some V5 README future-work language predates the V6 experiments; this root README supersedes it.

## Publication
This is a private review package. Check competition and dataset redistribution terms before posting predictions, annotations or comparison figures. If rights are unclear, publish only original code, aggregate metrics and documentation, not the evidence archives or images. Check current Progress Prize rules at https://scrollprize.org/prizes. Add a public repository URL before submitting. No prize is guaranteed.
