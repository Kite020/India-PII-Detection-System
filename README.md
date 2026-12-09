# Macie++ – India-specific sensitive-data discovery for S3

Macie++ finds Indian personal identifiers (Aadhaar, PAN, GSTIN, IFSC, Driving Licence, Voter ID, Passport, UAN) in documents
stored in **S3 buckets**, with an AWS-Macie-style console, explainable confidence tiers, explicit coverage-gap reporting and a
**class-incremental ML model**: new identifiers can be added later *without retraining from scratch and without forgetting the old ones*.

## What's new in v0.2
1. **Detection fixes** (driving licence & others) – see "What was fixed".
2. **Macie-style console:** S3 buckets → upload files/folders (or zip) → create a classification job (5-step wizard) → live progress → findings, coverage gaps, redacted copies, JSON/CSV export.
3. **Class-incremental learning (CIL):** *Managed identifiers → Add new identifier* (examples + keywords, optional regex/checksum) trains a new model version and promotes it only if old identifiers did not degrade. Versioned, roll-back-able.
4. **EC2-ready:** env-var config, IAM-role auth, gunicorn/systemd/nginx/Docker files – see `DEPLOY_EC2.md`.

## Quick start
```bash
pip install -r requirements.txt
python run_webapp.py                # http://127.0.0.1:5000  (local folders act as S3 buckets)
# real S3:  STORAGE_BACKEND=s3 AWS_REGION=ap-south-1 python run_webapp.py
python tests/run_tests.py           # full test-suite (no pytest needed)
python -m macie_plus_plus scan tests/sample_data --out out/        # CLI
python -m macie_plus_plus learn --preset TAN                        # add an identifier from the CLI
```

## How detection works
```
object (S3) → extract text (txt/csv/json/docx/xlsx/pdf/zip)
  → loose regex candidates → normalise (Devanagari etc. digits, separators, OCR fix-ups)
  → validate (Verhoeff / mod-36 / Luhn / structure) → deny-list of dummy values
  → multilingual context keywords (en, hi, gu, …) → ML classifier P(class | value, context)
  → tier: HIGH / MEDIUM / LOW  (a failed checksum can never be above LOW)
```
Rules make the structural call; the classifier corroborates, can demote look-alikes (order numbers, invoice ids) and is the
only judge for *learned* identifiers. Every finding carries a human-readable `reason`.

## What was fixed (v0.1 → v0.2)
* **Driving licence:** old regex only matched `KA0420230012345`-style without separators and only some state codes; now handles
  `KA-04-2023-0012345`, `MH12 20190012345`, 14-char single-digit-RTO forms, newer state codes (OR, UA, TG, CT, DN…), dynamic year bound.
* **Aadhaar** no longer matches inside 16-digit card numbers; **GSTIN** state codes 01–38/97/99 + checksum; **IFSC** unknown bank prefix is
  "weak", not rejected; **Voter ID** modern + legacy; **Passport** any valid series letter; **UAN** grouped forms.
* Context keywords use word boundaries (no more "pan" inside "company"), more keywords (DL:, licence, EPIC, NEFT…).
* The original ML layer silently turned off when the scikit-learn pickle did not match the installed version – replaced by a
  dependency-free numpy model stored as `npz + json`.

## Class-incremental learning (short)
See `ML_MODEL.md` for details and `docs/cil_results.md` for the benchmark.
In the UI: **Managed identifiers → Add new identifier**. In code: `Runtime(data_dir).learn(spec)`.

## Layout
```
macie_plus_plus/   engine: validators, registry, detector, extractors, coverage, runtime, cli
macie_plus_plus/ml model: featurizer, incremental (CIL net), trainer (replay+KD), modelstore (versions/S3), models/ (shipped v0001)
webapp/            Flask console: storage (Local/S3), jobs, views, templates, static
deploy/            systemd, nginx, gunicorn, IAM policy, user-data, .env.example
scripts/           train_base_model.py, run_cil_benchmark.py
tests/             run_tests.py + tests (fake S3 included)
```

## Honest limitations
* All ML training data is **synthetic** (generated templates around valid identifiers). Expect lower accuracy on very different real-world layouts; retrain/learn with your own anonymised samples.
* Shape-only identifiers (Passport, Voter ID, UAN) with no keyword nearby are intentionally reported at LOW or not at all.
* `S3Backend` is unit-tested against an in-memory fake client; run it once against your real account (or MinIO/LocalStack) before relying on it.
* The Local backend simulates S3 coverage gaps via `.restricted` / `.glacier` filename markers; real S3 uses real `StorageClass` / AccessDenied.


## v0.3.0: true accuracy, column awareness, GLiNER

* **True-accuracy gate.** `learn` holds out a layout-stratified 25 % of your examples, measures recall through the full pipeline in realistic file conditions, and promotes the identifier only at >= 80 %. The report (web UI "True accuracy (held-out)", `/api/learn/<id>`, CLI) lists per-layout recall and advice. Give 10+ examples covering every layout.
* **Column-aware tables.** Column headers act as context, and a column that is overwhelmingly one learned identifier is promoted as a whole (with a selectivity guard against ordinary numbers).
* **GLiNER (optional).** `pip install gliner` (downloads `urchade/gliner_multi_pii-v1`). Learned identifiers are then also searched zero-shot by label: GLiNER agreement promotes ambiguous values and finds layouts no learned regex covers. Control it with `MACIE_GLINER=auto|on|off`, `MACIE_GLINER_MODEL`, `MACIE_GLINER_THRESHOLD`. `macie-pp gliner` shows its status.
* **Evaluate on your own data:** `macie-pp evaluate --key POLICY_NO --values truth.txt [--file real.csv]` prints per-layout recall and why each miss happened.
* **Report graphs:** `python scripts/evaluate_learning.py` -> `docs/eval/*.png`, see `docs/FIGURES.md`.

### v0.3.1: truthful accuracy
* The learn gate is now two-sided: held-out **recall >= 80 %** and **false alarms <= 2 %** (mean) on look-alike data. The report shows an estimated precision and the worst look-alike condition.
* Learned regexes no longer accept ordinary words as codes (capital letters only when the examples' letters vary).
* GLiNER is offered competing labels and can lower confidence (veto) as well as raise it. `MACIE_GLINER_DECOYS=0` turns the veto off.

### v0.3.2 (from a real-file evaluation)
* Real policy file (476 values, 2 layouts): GLiNER lifted recall from 91.4 % to 95.0 %; the layout the examples did not cover went 0 % -> 60 %.
* The "reference number" competing label demoted 8 genuine policy numbers -> removed. Competing labels now: order number, tracking number, invoice number, transaction id, timestamp, postal code, amount, date.
* Learned codes with a literal prefix (`policy_`, `MRN-`) accept one digit of length slack and `_` as a separator, so `policy_123456_123` is found when only `policy_1234567_123` was shown. Look-alike checks stay at 0 % false alarms.
* `macie-pp evaluate --file` now explains each miss from a full-file scan (same column context as a real scan).
* If GLiNER fails to load on macOS/Python 3.13: `pip install tiktoken protobuf sentencepiece`.
