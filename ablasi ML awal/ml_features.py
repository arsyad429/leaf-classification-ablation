"""Image processing, feature extraction, and estimators shared by the ML experiments."""

import csv
import hashlib
from functools import lru_cache
from itertools import product
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image, ImageOps
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SEED = 42
MAX_SIDE = 640
N_TREES = 200


AUGMENT_TYPES = (
    "gaussian_noise",
    "flip",
    "rotation",
    "corruption",
    "brightness",
    "contrast",
)

AUGMENT_COPIES_PER_TYPE = 1

AUGMENT_CONFIG = dict(
    noise_sigma=(3.0, 10.0),
    corruption_fraction=(0.002, 0.008),
    brightness_delta=(10.0, 20.0),
    contrast_factor=(0.85, 1.15),
)

CONDITIONS = {
    "N": ("K0", False, None),
    "E": ("K1", True, None),
    "S-O": ("K2", False, "otsu"),
    "S-K": ("K2", False, "kmeans"),
    "E-S-O": ("K3", True, "otsu"),
    "E-S-K": ("K3", True, "kmeans"),
}

PACKAGES = {
    "F0": ("color",),
    "F1": ("color", "sobel"),
    "F2": ("color", "canny"),
    "F3": ("bovw",),
    "F4": ("color", "bovw"),
    "F5": ("canny", "bovw"),
    "F6": ("sobel", "bovw"),
    "F7": ("color", "canny", "bovw"),
    "F8": ("color", "sobel", "bovw"),
}

PROFILES = [
    dict(bins=(12, 6, 6), words=20, low=50, high=100),
    dict(bins=(8, 4, 4), words=10, low=30, high=80),
    dict(bins=(16, 8, 8), words=40, low=80, high=160),
]

GRIDS = {
    "SVM": [dict(C=c, gamma=g) for c, g in product((0.1, 1, 10), ("scale", 0.01, 0.1))],
    "RF": [
        dict(max_depth=d, min_samples_leaf=l)
        for d, l in product((None, 5, 10), (1, 2, 4))
    ],
}


def augment_rgb(rgb, kind, rng, config=AUGMENT_CONFIG):
    """Konfigurasi kandidat; mengubah array baru, bukan file sumber."""
    x = rgb.astype(np.float32)
    if kind == "gaussian_noise":
        x += rng.normal(0, rng.uniform(*config["noise_sigma"]), x.shape).astype(
            np.float32
        )
    elif kind == "flip":
        x = np.flip(x, axis=int(rng.integers(0, 2))).copy()
    elif kind == "rotation":
        x = np.rot90(x, k=int(rng.integers(1, 4))).copy()
    elif kind == "corruption":
        fraction = rng.uniform(*config["corruption_fraction"])
        u = rng.random(x.shape[:2])
        x[u < fraction / 2] = 0
        x[(u >= fraction / 2) & (u < fraction)] = 255
    elif kind == "brightness":
        x += rng.uniform(*config["brightness_delta"]) * rng.choice([-1.0, 1.0])
    elif kind == "contrast":
        center = x.mean(axis=(0, 1), keepdims=True)
        x = (x - center) * rng.uniform(*config["contrast_factor"]) + center
    else:
        raise ValueError(kind)
    return np.ascontiguousarray(np.clip(np.rint(x), 0, 255).astype(np.uint8))


def process_rgb(rgb, condition, seed=SEED):
    rgb = rgb.copy()
    _, enhance, segmenter = CONDITIONS[condition]
    if enhance:
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        lab[:, :, 0] = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8)).apply(
            lab[:, :, 0]
        )
        rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    mask = np.ones(rgb.shape[:2], dtype=np.uint8)
    threshold = np.nan
    if segmenter == "otsu":
        a = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[:, :, 1]
        threshold, mask = cv2.threshold(
            a, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
    elif segmenter == "kmeans":
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
        rng = np.random.default_rng(seed)
        sample = lab[rng.choice(len(lab), min(len(lab), 5000), replace=False)]
        km = MiniBatchKMeans(
            n_clusters=4, random_state=seed, n_init=3, batch_size=512
        ).fit(sample)
        foreground = np.flatnonzero(km.cluster_centers_[:, 1] < 128)
        if len(foreground) == 0:
            foreground = [km.cluster_centers_[:, 1].argmin()]
        mask = (
            np.isin(km.predict(lab), foreground).reshape(rgb.shape[:2]).astype(np.uint8)
        )
    if segmenter:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return rgb, mask.astype(bool), threshold


def hist_orientation(mag, theta, domain):
    h = np.histogram(theta[domain], bins=8, range=(0, 180), weights=mag[domain])[
        0
    ].astype(float)
    return h / max(h.sum(), 1e-12)


def extract_rgb_features(rgb, mask, profile, source_seed, *, seed=SEED, smoke=False):
    p = profile
    clock = time.perf_counter()
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(float)
    color = []
    for ch, bins, limit in zip(range(3), p["bins"], (180, 256, 256)):
        h = np.histogram(hsv[:, :, ch][mask], bins=bins, range=(0, limit))[0].astype(
            float
        )
        color.extend(h / max(h.sum(), 1))
    for ch in (1, 2):
        vals = hsv[:, :, ch][mask] / 255
        mean = float(vals.mean()) if len(vals) else np.nan
        std = float(vals.std()) if len(vals) else np.nan
        skew = (
            float(np.mean(((vals - mean) / std) ** 3))
            if len(vals) and std > 1e-8
            else 0.0
        )
        color.extend([mean, std, skew])
    color = np.array(color) if mask.any() else np.full(sum(p["bins"]) + 6, np.nan)
    color_s = time.perf_counter() - clock
    clock = time.perf_counter()
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    domain = cv2.erode(
        mask.astype(np.uint8),
        np.ones((9, 9), np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(bool)

    def gradients(img):
        gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
        return cv2.magnitude(gx, gy), np.mod(np.degrees(np.arctan2(gy, gx)), 180)

    mag, theta = gradients(gray)
    sobel = (
        np.r_[
            mag[domain].mean(), mag[domain].std(), hist_orientation(mag, theta, domain)
        ]
        if domain.any()
        else np.full(10, np.nan)
    )
    sobel_s = time.perf_counter() - clock
    clock = time.perf_counter()
    smooth = cv2.GaussianBlur(gray, (5, 5), 1.0)
    mag, theta = gradients(smooth)
    edges = cv2.Canny(smooth, p["low"], p["high"], apertureSize=3, L2gradient=True) > 0
    selected = domain & edges
    canny = (
        np.r_[
            selected.sum() / domain.sum(),
            mag[selected].mean() if selected.any() else 0.0,
            hist_orientation(mag, theta, selected),
        ]
        if domain.any()
        else np.full(10, np.nan)
    )
    canny_s = time.perf_counter() - clock
    clock = time.perf_counter()
    sift = cv2.SIFT_create(nfeatures=300 if smoke else 1200)
    kp, desc = sift.detectAndCompute(gray, mask.astype(np.uint8) * 255)
    distance = cv2.distanceTransform(np.pad(mask.astype(np.uint8), 1), cv2.DIST_L2, 5)[
        1:-1, 1:-1
    ]
    keep = [
        j
        for j, k in enumerate(kp)
        if distance[
            min(round(k.pt[1]), gray.shape[0] - 1),
            min(round(k.pt[0]), gray.shape[1] - 1),
        ]
        > np.ceil(6 * k.size)
    ]
    desc = desc[keep] if desc is not None and keep else np.empty((0, 128), np.float32)
    limit = 100 if smoke else 300
    if len(desc) > limit:
        desc = desc[
            np.random.default_rng(seed + source_seed).choice(
                len(desc), limit, replace=False
            )
        ]
    return dict(
        color=color,
        sobel=sobel,
        canny=canny,
        desc=desc,
        timing=dict(
            color=color_s,
            sobel=sobel_s,
            canny=canny_s,
            bovw=time.perf_counter() - clock,
        ),
    )


def estimator(model, param, *, n_trees=N_TREES, seed=SEED):
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    if model == "SVM":
        return make_pipeline(imputer, StandardScaler(), SVC(kernel="rbf", **param))
    return make_pipeline(
        imputer,
        RandomForestClassifier(
            n_estimators=n_trees, random_state=seed, n_jobs=1, **param
        ),
    )


def pixel_hash(photo):
    shape = (photo.height, photo.width, 3)
    return hashlib.sha256(str(shape).encode() + photo.tobytes()).hexdigest()


@lru_cache(maxsize=1)
def primary_inventory():
    path = (
        Path(__file__).resolve().parents[1] / "deeplearning" / "splits" / "images.csv"
    )
    with path.open(encoding="utf-8", newline="") as stream:
        return {(row["label"], row["image"]): row for row in csv.DictReader(stream)}


def load_photo(path, *, primary=False, verify=False):
    with Image.open(path) as source:
        photo = ImageOps.exif_transpose(source).convert("RGB")
    if not primary:
        return photo
    row = primary_inventory().get((path.parent.name, path.name))
    if row is None:
        if verify:
            raise ValueError(
                f"Photo is absent from the published primary inventory: {path}"
            )
        return photo
    rotation = int(row["rotation_ccw_degrees"])
    if (rotation or verify) and pixel_hash(photo) != row["pixel_hash"]:
        if rotation:
            rotated = photo.rotate(rotation, expand=True)
            if pixel_hash(rotated) == row["pixel_hash"]:
                return rotated
        if verify:
            raise ValueError(f"Primary pixels differ from the published audit: {path}")
    return photo


def resize_rgb(photo, max_side=MAX_SIDE):
    width, height = photo.size
    scale = min(1.0, max_side / max(width, height))
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return np.asarray(photo.resize(size, Image.Resampling.LANCZOS)).copy()


def fit_vocabulary(records, words, *, seed=SEED):
    descriptors = np.concatenate([record["desc"] for record in records], axis=0)
    if len(descriptors) < words:
        raise ValueError(
            f"Only {len(descriptors)} training descriptors for a {words}-word vocabulary"
        )
    return MiniBatchKMeans(
        n_clusters=words, random_state=seed, n_init=3, batch_size=512
    ).fit(descriptors)


def encode_histogram(vocabulary, descriptors):
    words = vocabulary.n_clusters
    if not len(descriptors):
        return np.zeros(words)
    hist = np.bincount(vocabulary.predict(descriptors), minlength=words).astype(float)
    return hist / max(hist.sum(), 1)
