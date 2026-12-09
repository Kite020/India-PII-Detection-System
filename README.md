# India PII Discovery with Incremental Learning
 
**India-specific, continually learning discovery of personal identifiers in cloud storage.**
Finds Aadhaar, PAN, GSTIN, IFSC, Driving Licence, Voter ID, Passport and UAN in files stored in S3 buckets,
and lets you teach it **new, organisation-specific identifiers from a few examples without forgetting the old ones**.
 
---
 
## Contents
- [Why this project](#why-this-project)
- [Key features](#key-features)
- [How detection works](#how-detection-works)
- [How a new identifier is learned](#how-a-new-identifier-is-learned)
- [Results](#results)
- [Quick start](#quick-start)
- [Command line](#command-line)
- [Configuration](#configuration)
- [Project structure](#project-structure)
- [Deployment](#deployment)
- [Testing](#testing)
- [Limitations](#limitations)
- [References](#references)
 
---
 
## Why this project
Organisations keep documents, exports and logs in cloud object storage such as Amazon S3, and often do not know which
files hold personal data. India's Digital Personal Data Protection Act, 2023 makes the data fiduciary responsible for it.
Existing discovery services cover only some Indian identifiers, need hand-written regular expressions for
organisation-specific IDs (policy numbers, employee IDs, MRNs), and rarely report how accurate a new rule is.
A learned detector that is extended naively also **forgets** what it knew before (catastrophic forgetting).
 
This project addresses four gaps together:
 
| Gap | What we do |
|---|---|
| **Coverage** | Built-in detectors for 8 Indian identifiers, including GSTIN, IFSC, Voter ID, Passport and UAN |
| **Extensibility** | Learn a new identifier from examples; the pattern is inferred, not hand-written |
| **Forgetting** | Class-incremental learning with replay and distillation, guarded by an acceptance gate |
| **Trustworthy accuracy** | Held-out recall and false alarms are measured *before* a new identifier goes live |
 
## Key features
- **Explainable findings.** Every finding has a type, a confidence tier (HIGH, MEDIUM, LOW "needs review") and a human-readable reason.
- **Validation, not just regex.** Checksums (Verhoeff, mod-36, Luhn) and structure rules reject random look-alikes.
- **Context aware.** Nearby keywords (English, Hindi, Gujarati and more) and table column headers raise or lower confidence.
- **Class-incremental model.** A small numpy network with iCaRL-style exemplar replay, LwF/LUCIR-style distillation, weight imprinting and a cosine classifier.
- **Two-sided accuracy gate.** A new identifier is promoted only if held-out recall ≥ 80%, false alarms ≤ 2%, and old-class recall drops ≤ 3 points. Failed sessions are kept for inspection, never activated.
- **Versioned model store with rollback.** Every model version is immutable; rollback moves one pointer.
- **Optional GLiNER second opinion** for learned identifiers (agreement, recall, veto).
- **Macie-style web console.** S3 buckets → upload → 5-step job wizard → findings, coverage gaps, redacted copies, JSON/CSV export, per-identifier counts.
- **Deployable.** Local folders for testing, real S3 for production, Docker and EC2 files included.
 
## How detection works
```
object (S3) → extract text (txt, csv, json, docx, xlsx, pdf, zip)
  → loose regex candidates → normalise (digits in other scripts, separators, OCR fix-ups)
  → validate (checksum / structure) → deny-list of dummy values
  → context keywords + table column headers
  → classifier  P(identifier | value, context)  [+ optional GLiNER]
  → confidence tier (HIGH / MEDIUM / LOW) → overlap resolution
```
Rules make the structural call. The classifier corroborates, can demote look-alikes (order or invoice numbers),
and is the only judge for *learned* identifiers. A failed checksum can never rise above LOW.
 
## How a new identifier is learned
```
User gives ≥10 examples (all layouts) + context keywords
   → infer a tolerant regex (layouts, separators, prefixes)
   → synthesise training data and look-alike negatives
   → stratified split: 75% train / 25% held out
   → Pass 1: train (replay + distillation), measure on held-out values through the FULL pipeline
        in five file conditions: named column, keyword sentence, generic header, headerless, bare text
   → Gate: recall ≥ 80%, false alarms ≤ 2%, old-class recall drop ≤ 3 points
   → Pass 2: retrain on all examples and promote the new model version (otherwise kept, not activated)
```
The report lists recall per layout, false-alarm rate per look-alike type and advice
(for example "add examples of layout X"). See [`ML_MODEL.md`](ML_MODEL.md) for details.
 
## Results
All figures below come from the synthetic benchmark in `docs/` unless stated otherwise. See [Limitations](#limitations).
 
### Forgetting control (class-incremental benchmark)
13 classes (8 original + 5 added over 4 sessions), 2 seeds, hard synthetic split.
 
| Method | Original-8 recall, start → end | Forgetting ↓ | Final macro-recall ↑ |
|---|---|---|---|
| Fine-tune (naive) | 0.856 → 0.069 | 0.781 | 0.143 |
| Distillation only (LwF) | 0.856 → 0.002 | 0.810 | 0.112 |
| Replay only | 0.856 → 0.933 | 0.014 | 0.907 |
| **Ours (replay + distillation + cosine head)** | **0.856 → 0.942** | **−0.022** | **0.925** |
| Joint retrain (reference) | 0.856 → 0.890 | −0.015 | 0.866 |
 
Negative forgetting means old recall slightly improved. Naive fine-tuning forgets almost everything.
 
### Learning new identifiers
Learned sequentially (phone → policy number with 8 layouts → MRN → employee ID), tested on fresh values:
 
| Condition | Recall |
|---|---|
| Named column or keyword in the sentence | about 91–100% |
| No cue at all (bare number in prose) | about 70–75% for plain-digit identifiers, by design |
| Mean false-alarm rate on look-alike data | ≤ 0.1% |
 
Ambiguous bare numbers are deliberately flagged as LOW ("needs review") rather than detected aggressively,
because a bare 10-digit number could be a phone number, an order ID or a timestamp.
 
### Real labelled file (476 policy numbers, 2 layouts)
| Stage | Recall |
|---|---|
| Rules + classifier | 91.4% |
| + GLiNER (original pattern) | 95.0% |
| After pattern generalisation | **99.8%** (475/476), same with or without GLiNER |
 
GLiNER helped when the learned pattern was incomplete; once the pattern was fixed it added no measurable gain.
The pattern fix was developed on this file, so treat 99.8% as validation on one real file, not a blind test.
 
Figures: [`docs/eval/`](docs/eval/) · [`docs/FIGURES.md`](docs/FIGURES.md) · [`docs/cil_results.md`](docs/cil_results.md)
 
![Recall by file condition](docs/eval/fig1_recall_by_condition.png)
![Forgetting matrix](docs/eval/fig4_forgetting_matrix.png)
 
### Comparison with other tools
Observations on our two datasets, plus AWS documentation for Amazon Macie. **Amazon Macie was not run head to head**, so
that comparison is about capabilities, not measured accuracy.
 
| | Amazon Macie (documentation) | Macie++ |
|---|---|---|
| Indian identifiers | Aadhaar, PAN, Driving Licence | Aadhaar, PAN, GSTIN, IFSC, Voter ID, Passport, Driving Licence, UAN |
| Custom identifiers | Hand-written regex and keywords | Learned from examples, pattern inferred |
| Accuracy check on a new identifier | Not documented | Held-out recall and false-alarm gate before activation |
| Findings | Match and metadata | Confidence tier and reason (checksum, context, classifier, GLiNER) |
 
Microsoft Presidio (default configuration plus custom recognizers) and Google Cloud DLP were run on the same datasets;
their output is unlabelled, so we report category relevance and speed, not accuracy.
 
## Quick start
Requires Python 3.10+.
 
```bash
git clone https://github.com/YOUR_USERNAME/india-pii-discovery-incremental-learning.git
cd india-pii-discovery-incremental-learning
 
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
 
python run_webapp.py               # open http://127.0.0.1:5000 (local folders act as S3 buckets)
```
For real S3:
```bash
STORAGE_BACKEND=s3 AWS_REGION=ap-south-1 python run_webapp.py
```
 
### Adding an identifier in the web console
**Managed identifiers → Add new identifier**: give a key, synthetic example values (10 or more, covering every layout),
context keywords, and optionally a regex or checksum. Review the **True accuracy (held-out)** report. The identifier is
activated only if the gate passes; earlier model versions can be rolled back.
 
## Command line
```bash
python -m macie_plus_plus scan tests/sample_data --out out/       # scan a folder
python -m macie_plus_plus learn --preset TAN                      # add an identifier from a preset
python -m macie_plus_plus evaluate --key POLICY_NO --values truth.txt [--file real.csv]   # recall per layout + why misses happened
python -m macie_plus_plus gliner                                  # GLiNER status
python scripts/run_cil_benchmark.py                               # forgetting benchmark
python scripts/evaluate_learning.py                               # learned-identifier figures
```
If installed with `pip install -e .`, the command `macie-pp` is also available.
 
## Configuration
| Variable | Meaning |
|---|---|
| `STORAGE_BACKEND` | `local` (default) or `s3` |
| `AWS_REGION`, `S3_BUCKET_ALLOWLIST`, `S3_ENDPOINT_URL`, `S3_SSE` | S3 settings (MinIO and LocalStack supported) |
| `MACIE_DATA_DIR` | Where models, database, reports and custom identifiers are stored |
| `MODEL_S3_URI` | Optional S3 mirror for the model store |
| `SECRET_KEY`, `APP_USERNAME`, `APP_PASSWORD` | Web console credentials, **change the defaults** |
| `MACIE_GLINER` | `auto` (default), `on` or `off` |
| `MACIE_GLINER_MODEL`, `MACIE_GLINER_THRESHOLD`, `MACIE_GLINER_DECOYS` | GLiNER model, score threshold and competing-label veto |
 
See `deploy/.env.example` for the full list.
 
### Optional: GLiNER
```bash
pip install gliner tiktoken protobuf sentencepiece
```
Uses the pre-trained `urchade/gliner_multi_pii-v1` model (downloaded on first use, not fine-tuned) and only for
learned identifiers. The system runs without it.
 
## Project structure
```
macie_plus_plus/      detection engine: validators, registry, detector, extractors, coverage, runtime, cli
macie_plus_plus/ml/   featurizer, incremental (class-incremental network), trainer (replay + distillation),
                      modelstore (versions, rollback), evalkit (true-accuracy evaluation), models/ (shipped base model)
webapp/               Flask console: storage (local / S3), jobs, views, templates
deploy/               systemd, nginx, gunicorn, IAM policy, user-data, .env.example
scripts/              train_base_model.py, run_cil_benchmark.py, evaluate_learning.py
tests/                automated tests (a fake S3 client is included)
docs/                 benchmark results and evaluation figures
```
 
## Deployment
Docker and EC2 deployment files are included. See [`DEPLOY_EC2.md`](DEPLOY_EC2.md).
```bash
docker compose up --build
```
Use an IAM role for S3 access, set a strong `SECRET_KEY` and `APP_PASSWORD`, and put the data directory on persistent storage.
 
## Testing
```bash
python tests/run_tests.py          # no pytest needed
```
Covers detectors, the class-incremental model, the accuracy gate, GLiNER integration (with fake models), storage and the web app.
 
## Limitations
- Most results come from **synthetic** data (templates around valid identifiers). The 476-value policy file is the only real labelled data. Expect lower accuracy on layouts very different from your examples.
- Plain-digit identifiers with **no cue** (no header, no keyword) reach only about 70–75% recall by design, to avoid false alarms. They are reported as LOW ("needs review").
- Forgetting is **bounded** (old recall may drop up to 3 points per session) but not zero, and small drifts can accumulate across many sessions.
- GLiNER gives no measurable gain once the learned pattern is good; it is a complementary check.
- The Amazon Macie comparison is based on AWS documentation, not a head-to-head run.
- The S3 backend is tested against an in-memory fake; run it once against your own account (or MinIO/LocalStack) before relying on it.
- Use only synthetic or anonymised examples. Do not commit real personal data (Aadhaar Act, section 29; DPDP Act, 2023).
 
## References
1. S.-A. Rebuffi et al. *iCaRL: Incremental Classifier and Representation Learning.* CVPR, 2017.
2. S. Hou et al. *Learning a Unified Classifier Incrementally via Rebalancing (LUCIR).* CVPR, 2019.
3. Z. Li, D. Hoiem. *Learning without Forgetting.* IEEE TPAMI, 2018.
4. H. Qi, M. Brown, D. Lowe. *Low-Shot Learning with Imprinted Weights.* CVPR, 2018.
5. U. Zaratiana et al. *GLiNER: Generalist Model for Named Entity Recognition using Bidirectional Transformer.* NAACL, 2024.
6. J. Verhoeff. *Error Detecting Decimal Codes.* Mathematisch Centrum, 1969.
7. Amazon Web Services. *Amazon Macie User Guide: managed data identifiers.*
8. Government of India. *The Digital Personal Data Protection Act, 2023.*
 
## License
MIT Lisence

## Author

Ankita Dash
 
