"""Refit the published classical ML configurations and evaluate on iNaturalist."""

import argparse
from collections import Counter
import hashlib
from importlib.metadata import version
from itertools import product
import json
from pathlib import Path
import platform

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, f1_score
from threadpoolctl import threadpool_limits

import ml_features as ml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SECONDARY_MANIFEST = ROOT / "Dataset_Sekunder" / "metadata.csv"
CONFIG_KEYS = ["input", "feature", "model", "augmentation"]
PCD_CONTRASTS = [
    ("E", "N"),
    ("S-O", "N"),
    ("S-K", "N"),
    ("E-S-O", "N"),
    ("E-S-K", "N"),
    ("E-S-O", "E"),
    ("E-S-K", "E"),
    ("E-S-O", "S-O"),
    ("E-S-K", "S-K"),
]
FEATURE_CONTRASTS = [
    ("F1", "F0"),
    ("F2", "F0"),
    ("F4", "F0"),
    ("F7", "F2"),
    ("F8", "F1"),
    ("F4", "F3"),
    ("F5", "F3"),
    ("F6", "F3"),
    ("F7", "F5"),
    ("F8", "F6"),
]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def locked_recipes():
    """Rank candidates by the saved primary inner scores with fold-local profiles."""
    recipes = []
    sources = {}
    for augment in (False, True):
        folder = HERE / ("hasil_ml_full_aug" if augment else "hasil_ml_full")
        profile_path = folder / "selected_profiles.json"
        tuning_path = folder / "inner_tuning.csv"
        profiles = json.loads(profile_path.read_text(encoding="utf-8"))
        if len(profiles) != 5 or {row["fold"] for row in profiles} != set(range(5)):
            raise ValueError(f"Expected five primary outer folds in {profile_path}")
        for row in profiles:
            expected = ml.PROFILES[row["profile"]] | {
                "bins": list(ml.PROFILES[row["profile"]]["bins"])
            }
            if any(row[key] != value for key, value in expected.items()):
                raise ValueError(
                    f"Feature profile differs from the published grid in {profile_path}"
                )
        votes = Counter(row["profile"] for row in profiles)
        profile = max(range(len(ml.PROFILES)), key=lambda pid: (votes[pid], -pid))
        tuning = pd.read_csv(tuning_path)
        tuning["candidate"] = tuning.params.map(
            lambda value: json.dumps(json.loads(value), sort_keys=True)
        )
        index = tuning.set_index(["input", "feature", "model", "candidate", "fold"])
        if not index.index.is_unique or len(index) != 108 * 9 * 5:
            raise ValueError(f"Missing or duplicate tuning scores in {tuning_path}")
        if not tuning.inner_macro_f1.between(0, 1).all():
            raise ValueError(f"Invalid tuning scores in {tuning_path}")
        for condition, feature, model in product(ml.CONDITIONS, ml.PACKAGES, ml.GRIDS):
            candidates = ml.GRIDS[model]
            scores = [
                float(
                    np.mean(
                        [
                            index.loc[
                                (
                                    condition,
                                    feature,
                                    model,
                                    json.dumps(params, sort_keys=True),
                                    fold,
                                ),
                                "inner_macro_f1",
                            ]
                            for fold in range(5)
                        ]
                    )
                )
                for params in candidates
            ]
            selected = int(np.argmax(scores))
            recipes.append(
                dict(
                    input=condition,
                    feature=feature,
                    model=model,
                    augmentation=augment,
                    profile=profile,
                    params=candidates[selected],
                    inner_macro_f1=scores[selected],
                )
            )
        for source in (profile_path, tuning_path):
            sources[str(source.relative_to(ROOT))] = digest(source)
    return recipes, sources


def primary_inputs(folder):
    rows = list(ml.primary_inventory().values())
    if len(rows) != 60 or len({row["label"] for row in rows}) != 6:
        raise ValueError("Expected 60 primary photos in six classes")
    metadata = pd.read_csv(folder / "metadata.csv")
    if list(metadata[["image", "label"]].itertuples(index=False, name=None)) != [
        (row["image"], row["label"]) for row in rows
    ]:
        raise ValueError(
            "Primary metadata differs from the published photo order or labels"
        )
    photos = [
        ml.resize_rgb(
            ml.load_photo(
                folder / row["label"] / row["image"], primary=True, verify=True
            )
        )
        for row in rows
    ]
    return rows, photos


def secondary_inputs(folder, labels):
    table = pd.read_csv(SECONDARY_MANIFEST)
    if (
        Counter(table.label) != {label: 25 for label in labels}
        or not table.split.eq("evaluation").all()
    ):
        raise ValueError("Expected 25 secondary evaluation photos per class")
    for column in ("image", "group_id", "sha256"):
        if table[column].isna().any() or not table[column].is_unique:
            raise ValueError(f"The secondary manifest requires unique {column} values")

    photos = []
    for row in table.itertuples(index=False):
        if Path(row.image).name != row.image:
            raise ValueError(f"Invalid secondary filename: {row.image}")
        path = folder / row.label / row.image
        if digest(path) != row.sha256:
            raise ValueError(
                f"Secondary file differs from the published manifest: {path}"
            )
        photos.append(ml.resize_rgb(ml.load_photo(path)))
    return table[["image", "observation_id", "label"]], photos


def original_features(photos, condition, profile):
    return [
        ml.extract_rgb_features(*ml.process_rgb(rgb, condition)[:2], profile, i)
        for i, rgb in enumerate(photos)
    ]


def augmented_features(photos, condition, profile):
    records = []
    for i, rgb in enumerate(photos):
        for kind_index, kind in enumerate(ml.AUGMENT_TYPES, 1):
            for copy in range(ml.AUGMENT_COPIES_PER_TYPE):
                rng = np.random.default_rng(
                    np.random.SeedSequence([ml.SEED, i, kind_index, copy])
                )
                transformed, mask, _ = ml.process_rgb(
                    ml.augment_rgb(rgb, kind, rng), condition
                )
                records.append(ml.extract_rgb_features(transformed, mask, profile, i))
    return records


def feature_blocks(records, vocabulary):
    blocks = {
        key: np.vstack([row[key] for row in records])
        for key in ("color", "sobel", "canny")
    }
    blocks["bovw"] = np.vstack(
        [ml.encode_histogram(vocabulary, row["desc"]) for row in records]
    )
    return blocks


def run_models(recipes, photos, train_labels, secondary, test_photos, labels):
    test_features = {
        pid: original_features(test_photos, "N", ml.PROFILES[pid])
        for pid in sorted({recipe["profile"] for recipe in recipes})
    }
    per_image = secondary.rename(columns={"label": "true"})
    true = per_image["true"].to_numpy()
    metrics, predictions, per_class = [], [], []
    for condition in ml.CONDITIONS:
        for pid in sorted(test_features):
            subset = [
                r for r in recipes if r["input"] == condition and r["profile"] == pid
            ]
            if not subset:
                continue
            profile = ml.PROFILES[pid]
            originals = original_features(photos, condition, profile)
            vocabulary = ml.fit_vocabulary(originals, profile["words"])
            train_blocks = feature_blocks(originals, vocabulary)
            test_blocks = feature_blocks(test_features[pid], vocabulary)
            augmented = None
            for recipe in sorted(subset, key=lambda r: r["augmentation"]):
                augment = recipe["augmentation"]
                if augment and augmented is None:
                    augmented = feature_blocks(
                        augmented_features(photos, condition, profile), vocabulary
                    )
                features = ml.PACKAGES[recipe["feature"]]
                train = np.column_stack([train_blocks[key] for key in features])
                fit_labels = train_labels
                if augment:
                    train = np.vstack(
                        [train, np.column_stack([augmented[key] for key in features])]
                    )
                    fit_labels = np.concatenate(
                        [
                            train_labels,
                            np.repeat(
                                train_labels,
                                len(ml.AUGMENT_TYPES) * ml.AUGMENT_COPIES_PER_TYPE,
                            ),
                        ]
                    )
                test = np.column_stack([test_blocks[key] for key in features])
                model = ml.estimator(recipe["model"], recipe["params"]).fit(
                    train, fit_labels
                )
                pred = model.predict(test)
                correct = true == pred
                key = {name: recipe[name] for name in CONFIG_KEYS}
                metrics.append(
                    dict(
                        recipe,
                        params=json.dumps(recipe["params"], sort_keys=True),
                        n_train_original=len(train_labels),
                        n_train_fit=len(fit_labels),
                        n_test=len(true),
                        correct=int(correct.sum()),
                        accuracy=float(correct.mean()),
                        macro_f1=f1_score(
                            true, pred, labels=labels, average="macro", zero_division=0
                        ),
                    )
                )
                predictions.append(per_image.assign(**key, pred=pred, correct=correct))
                report = classification_report(
                    true, pred, labels=labels, output_dict=True, zero_division=0
                )
                per_class.extend(
                    dict(key, label=label, **report[label]) for label in labels
                )
        print(
            f"{condition}: {len(metrics)}/{len(recipes)} configurations complete",
            flush=True,
        )
    return (
        pd.DataFrame(metrics),
        pd.concat(predictions, ignore_index=True),
        pd.DataFrame(per_class),
    )


def paired_deltas(summary, predictions):
    metrics = summary.set_index(CONFIG_KEYS)
    correct = {
        key: rows.set_index("image").correct.sort_index().to_numpy()
        for key, rows in predictions.groupby(CONFIG_KEYS)
    }
    rows = []
    for config in metrics.index:
        condition, feature, model, augment = config
        comparisons = [
            ("PCD", (before, feature, model, augment))
            for after, before in PCD_CONTRASTS
            if after == condition
        ] + [
            ("feature", (condition, before, model, augment))
            for after, before in FEATURE_CONTRASTS
            if after == feature
        ]
        if augment:
            comparisons.append(("augmentation", (condition, feature, model, False)))
        for axis, reference in comparisons:
            rows.append(
                dict(
                    zip(CONFIG_KEYS, config),
                    axis=axis,
                    **{
                        f"reference_{key}": value
                        for key, value in zip(CONFIG_KEYS, reference)
                    },
                    macro_f1_delta=metrics.loc[config, "macro_f1"]
                    - metrics.loc[reference, "macro_f1"],
                    accuracy_delta=metrics.loc[config, "accuracy"]
                    - metrics.loc[reference, "accuracy"],
                    only_current_correct=int(
                        (correct[config] & ~correct[reference]).sum()
                    ),
                    only_reference_correct=int(
                        (correct[reference] & ~correct[config]).sum()
                    ),
                )
            )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--primary", type=Path, default=ROOT / "Dataset", help="Primary image directory"
    )
    parser.add_argument(
        "--secondary",
        type=Path,
        default=SECONDARY_MANIFEST.parent,
        help="Secondary image directory",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=HERE / "hasil_ml_external",
        help="New results directory",
    )
    args = parser.parse_args()

    recipes, sources = locked_recipes()
    rows, photos = primary_inputs(args.primary)
    training_labels = np.array([row["label"] for row in rows])
    labels = sorted(set(training_labels))
    args.output.mkdir(parents=True, exist_ok=True)
    config = dict(
        seed=ml.SEED,
        train_photos=len(photos),
        evaluation_photos=150,
        pcd_scope="train_only",
        test_transform="EXIF-aware RGB decode, Lanczos resize capped at 640 px, unmasked ML features",
        profile_rule="Most frequent selected profile across five primary outer folds within each augmentation setting; ties use the earlier profile",
        hyperparameter_rule="Mean of five published inner-CV averages with fold-local profiles; ties use the earlier grid candidate",
        secondary_manifest_sha256=digest(SECONDARY_MANIFEST),
        primary_inventory_sha256=digest(
            ROOT / "deeplearning" / "splits" / "images.csv"
        ),
        primary_tuning_sha256=sources,
        runner_sha256=digest(Path(__file__)),
        features_sha256=digest(HERE / "ml_features.py"),
        environment=dict(
            python=platform.python_version(),
            platform=platform.platform(),
            **{
                name: version(name)
                for name in (
                    "numpy",
                    "pandas",
                    "Pillow",
                    "opencv-python",
                    "scikit-learn",
                    "scipy",
                )
            },
        ),
        recipes=recipes,
    )
    with (args.output / "run_config.json").open("x", encoding="utf-8") as stream:
        json.dump(config, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    secondary, test_photos = secondary_inputs(args.secondary, labels)
    cv2.setNumThreads(1)
    with threadpool_limits(limits=1):
        summary, predictions, per_class = run_models(
            recipes, photos, training_labels, secondary, test_photos, labels
        )
    if len(summary) != 216 or len(predictions) != 216 * len(secondary):
        raise RuntimeError("Unexpected result grid size")
    if predictions.duplicated(CONFIG_KEYS + ["image"]).any():
        raise RuntimeError("Duplicate secondary predictions")
    summary = summary.sort_values(
        ["macro_f1", "accuracy", *CONFIG_KEYS], ascending=[False, False] + [True] * 4
    )
    for name, data in (
        ("summary", summary),
        ("predictions", predictions),
        ("per_class", per_class),
        ("paired_deltas", paired_deltas(summary, predictions)),
    ):
        data.to_csv(args.output / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()
