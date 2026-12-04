"""Export the top external classical ML recipe as browser-readable SVM weights."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from threadpoolctl import threadpool_limits

WEB = Path(__file__).resolve().parent
ROOT = WEB.parent
sys.path.insert(0, str(ROOT / "ablasi ML awal"))

import ml_features as ml
from run_external import original_features, primary_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", type=Path, default=ROOT / "Dataset")
    args = parser.parse_args()
    config = json.loads((ROOT / "ablasi ML awal/hasil_ml_external/run_config.json").read_text())
    recipe = next(row for row in config["recipes"] if
                  (row["input"], row["feature"], row["model"], row["augmentation"])
                  == ("E-S-K", "F1", "SVM", False))
    rows, photos = primary_inputs(args.primary)
    profile = ml.PROFILES[recipe["profile"]]
    cv2.setNumThreads(1)
    with threadpool_limits(limits=1):
        records = original_features(photos, recipe["input"], profile)
        matrix = np.vstack([np.concatenate([record[key] for key in ml.PACKAGES["F1"]])
                            for record in records])
        imputer, scaler, svm = ml.estimator("SVM", recipe["params"]).fit(
            matrix, [row["label"] for row in rows]
        )
    parameters = dict(
        labels=svm.classes_.tolist(), bins=profile["bins"], maxSide=ml.MAX_SIDE,
        median=imputer.statistics_.tolist(), mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(),
        gamma=svm._gamma, support=svm.support_vectors_.tolist(), counts=svm.n_support_.tolist(),
        coefficients=svm.dual_coef_.tolist(), intercept=svm.intercept_.tolist(),
    )
    (WEB / "dist/assets/model.json").write_text(
        json.dumps(parameters, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
