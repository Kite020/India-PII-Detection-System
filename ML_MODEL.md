# ML model – class-incremental learning (CIL)

## Goal
Add a **new PII identifier later** (e.g. `TAN`, `EMPLOYEE_ID`) so the model detects it, **without** degrading the identifiers it already
knows (no *catastrophic forgetting*), and without needing the original training data again.

## Model
Everything is plain **numpy/scipy** (no torch/sklearn – nothing to break on an EC2 upgrade).

* **Input** – a candidate span (the matched value + ≤80 characters of context) is turned into *hashed sparse features* (8192 dims, crc32):
  character-shape run-lengths, positional characters, prefixes, checksum-validity tokens, context words/bigrams at several distances, punctuation, script.
* **Network** – `Linear → ReLU → Linear → L2-normalise → cosine classifier` with a learnable scale. A cosine head keeps class scores
  comparable when classes are added (the usual cure for new-class bias). Manual back-prop, **gradient-checked** (`tests/test_incremental.py`).
* **Classes** – one per identifier plus a background class `__NONE__` ("looks like a number but isn't PII").
  The classifier is only one of three evidence sources: rules (checksums/structure) and keyword context are fused with it by `confidence.decide_tier`.

## How a new identifier is learned (`ml/trainer.py:add_identifiers`)
1. **Synthesise training data** for the new class from the user's examples (`ExampleSynth`: same character-class layout, varied separators, templates, keywords, look-alike negatives).
2. **Exemplar replay (iCaRL herding):** a small memory (1 800 samples total, balanced per class, background counted double) of *old* examples is stored with every model version and mixed into the session.
3. **Knowledge distillation:** logit KD (T = 2) on old classes + **LUCIR feature distillation** against the previous model (weight `lam_feat·sqrt(n_new/n_old)`, as in LUCIR: it grows with the number of new classes).
4. **Weight imprinting** initialises the new class head from the mean embedding of its examples; **inverse-frequency sample weights** stop the new class from dominating; old head learns at 0.3× rate.
5. **Temperature calibration** on the validation memory.
6. **Acceptance gate:** old-class macro recall on the held-out validation memory may fall at most `max_drop` (3 points). Otherwise the new version is saved but *not promoted* and the UI shows a forgetting report with per-class before/after recall.
7. Conflicting background exemplars (old "not PII" samples that look like the new identifier) are purged from memory.

Versions are immutable folders (`models/versions/vNNNN/{weights.npz, classes.json, exemplars.json, val.json, meta.json}`) with a `CURRENT` pointer →
**rollback = move the pointer**. Optionally mirrored to S3 (`MODEL_S3_URI`).

## Results
See `docs/cil_results.md` (+ `cil_results.png`, `cil_results.json`). Protocol: base model on the 8 built-in identifiers, then three incremental
sessions (+TAN, VEHICLE_REG) → (+INDIAN_MOBILE, UPI_ID) → (+CREDIT_CARD); metric = macro recall over *all classes seen so far* on a held-out
**hard** split (unseen templates/keywords/noise). Methods: naive fine-tuning, LwF (distillation only), replay only, **ours** (replay + KD + feature-KD + imprinting), and the *joint* upper bound (retrain on everything).
Reproduce: `python scripts/run_cil_benchmark.py --seeds 3`.

## Caveats (please read)
* **Training data is synthetic.** Generated templates around *valid* identifiers; real documents are messier. The held-out split uses different templates/keywords, but it is still synthetic.
  The shipped base model reaches ≈ 0.87 accuracy on that hard split; the **rule layer** (checksum/structure) makes the final structural call, so end-to-end precision on valid-structure values is higher than the classifier alone.
* A learned class needs **≥ 5** examples (20+ recommended) and sensible keywords; with only a regex and no context, a new identifier can only be shape-detected.
* Forgetting is *controlled*, not zero: the gate bounds it (default ≤ 3 recall points) and rejects sessions that exceed it.
* Use anonymised/synthetic examples only (Aadhaar Act s.29, DPDP Act 2023).

## Retraining the base model
`python scripts/train_base_model.py` (≈ 40 s) writes a new `v0001` into `macie_plus_plus/ml/models`.

## Benchmark summary (2 seeds, see docs/cil_results.md)
| Method | Original-8 recall start → end | Forgetting | Final macro-recall (13 classes) |
|---|---|---|---|
| Fine-tune (naive) | 0.856 → 0.069 | 0.781 | 0.143 |
| LwF (distillation only) | 0.856 → 0.002 | 0.810 | 0.112 |
| Replay only | 0.856 → 0.933 | 0.014 | 0.907 |
| **Ours** | 0.856 → 0.942 | −0.022 (no forgetting) | **0.925** |
| Joint retrain (upper bound) | 0.856 → 0.890 | −0.015 | 0.866 |

**Known weakness:** the classifier's own background false-positive rate on the hard split is high (≈ 0.35 for ours vs 0.15 for joint retrain) –
the incremental model is biased towards "PII" on look-alike background text. In the full pipeline this is contained because the rule layer
(checksum/structure) and context keywords must also agree before a finding is HIGH, and learned (ML-only) identifiers need p ≥ 0.9 plus context for HIGH.
Lowering it further (more background replay / threshold tuning per class) is the most useful next improvement.

## Accuracy of user-defined identifiers (v0.2.1)
A learned identifier is found in three steps: (1) its **regex** proposes candidates, (2) the **classifier** scores them, (3) `decide_tier` turns that into HIGH/MEDIUM/LOW.
All three were tightened after testing on phone / MRN / account-profile datasets:
* **Regex inferred from examples is separator-tolerant** (`98765 43210`, `+91-…`, `MRN-123-4567`), keeps shared prefixes (`MRN`), allows ±1 digit when the examples' lengths vary, and accepts the `+91/91/0` prefix for Indian-mobile-shaped examples. Too many layouts no longer errors.
* **Training data** now includes re-formatted values and dataset-style contexts (CSV rows, JSON, bare values), and background samples that contradicted the new class are removed.
* **Feature-distillation weight** now follows LUCIR (grows with new classes); it was inverted and froze the network when one class was added.
* **Tier rule** for learned identifiers no longer needs p ≥ 0.7: a keyword + class-beats-background gives MEDIUM, a bare value needs p ≥ 0.45.
Measured on held-out synthetic datasets (3 identifiers learned one after another, default mode, ~1000 values each): phone 92–99 %, MRN 100 %, account-profile no. 91–98 %, false-positive rate on look-alike numbers ≤ 2 %, original 8 identifiers unchanged. Reproduce with `tests/test_new_identifier_accuracy.py`.
**Limits:** values whose *length or prefix* never appears in the examples (and isn't covered by the ±1 rule) are not proposed – give examples that cover the range, or edit the regex; a bare 12-digit number is ambiguous with Aadhaar.
