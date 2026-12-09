#!/usr/bin/env python3
"""Train the base (session 0) model and store it as version v0001.

    python scripts/train_base_model.py [--out DIR] [--seed N]

Default output is the model store shipped inside the package. On EC2 point
--out at the persistent volume (or set MACIE_MODEL_DIR).
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from macie_plus_plus.ml import trainer
from macie_plus_plus.ml.modelstore import ModelStore
from macie_plus_plus.ml.predictor import PACKAGE_MODEL_DIR

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=PACKAGE_MODEL_DIR)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
store = ModelStore(a.out)
bundle = trainer.train_base(seed=a.seed)
vid = store.save(bundle, note="base model: 8 built-in Indian identifiers")
print(f"saved {vid} to {a.out}")
