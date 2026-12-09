Mean over 2 seed(s); +/- is the standard deviation.

| Method | Recall on the 8 ORIGINAL identifiers (start -> end) | Forgetting | Avg. incremental macro-recall | Final macro-recall (13 classes) | Background false-positive rate |
|---|---|---|---|---|---|
| Fine-tune (naive) | 0.856 -> 0.069 | 0.781 +/- 0.005 | 0.408 +/- 0.023 | 0.143 +/- 0.009 | 0.021 +/- 0.005 |
| Distillation only (LwF) | 0.856 -> 0.002 | 0.810 +/- 0.000 | 0.310 +/- 0.001 | 0.112 +/- 0.009 | 0.037 +/- 0.001 |
| Replay only | 0.856 -> 0.933 | 0.014 +/- 0.006 | 0.906 +/- 0.004 | 0.907 +/- 0.004 | 0.306 +/- 0.003 |
| **Ours: replay + distillation + cosine head** | 0.856 -> 0.942 | -0.022 +/- 0.002 | 0.904 +/- 0.007 | 0.925 +/- 0.011 | 0.350 +/- 0.032 |
| Joint retrain (upper bound, not incremental) | 0.856 -> 0.890 | -0.015 +/- 0.001 | 0.844 +/- 0.014 | 0.866 +/- 0.008 | 0.151 +/- 0.009 |
