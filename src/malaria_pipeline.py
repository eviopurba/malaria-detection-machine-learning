from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
from skimage.feature import hog
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit


RANDOM_STATE = 42
LABELS = {"Parasitized": 1, "Uninfected": 0}
TARGET_NAMES = ["Uninfected", "Parasitized"]
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}


@dataclass(frozen=True)
class SplitConfig:
    test_size: float = 0.15
    val_size: float = 0.15
    random_state: int = RANDOM_STATE


def project_root() -> Path:
    return Path.cwd()


def relative_path(path: Path | str, root: Path | str | None = None) -> str:
    path = Path(path)
    root = Path.cwd() if root is None else Path(root)
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def discover_dataset_dir(root: Path | str = ".") -> Path:
    """Return the non-nested dataset directory when the common Kaggle duplicate exists."""
    root = Path(root)
    direct = root / "cell_images"
    nested = direct / "cell_images"
    if all((direct / label).is_dir() for label in LABELS):
        return direct
    if all((nested / label).is_dir() for label in LABELS):
        return nested
    raise FileNotFoundError("Expected Parasitized and Uninfected folders below cell_images/.")


def extract_patient_id(path: Path) -> str:
    """Approximate slide/patient grouping from NIH malaria filenames."""
    name = path.name
    match = re.match(r"^(C\d+[A-Z]*\d*)", name)
    if match:
        return match.group(1)
    return name.split("_cell_")[0]


def make_manifest(dataset_dir: Path | str) -> pd.DataFrame:
    dataset_dir = Path(dataset_dir)
    records = []
    for label_name, label in LABELS.items():
        for path in sorted((dataset_dir / label_name).iterdir()):
            if path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            try:
                with Image.open(path) as img:
                    width, height = img.size
                    mode = img.mode
            except (OSError, UnidentifiedImageError):
                records.append(
                    {
                        "path": relative_path(path),
                        "label_name": label_name,
                        "label": label,
                        "patient_id": extract_patient_id(path),
                        "width": np.nan,
                        "height": np.nan,
                        "mode": "unreadable",
                        "is_readable": False,
                    }
                )
                continue
            records.append(
                {
                    "path": relative_path(path),
                    "label_name": label_name,
                    "label": label,
                    "patient_id": extract_patient_id(path),
                    "width": width,
                    "height": height,
                    "mode": mode,
                    "is_readable": True,
                }
            )
    return pd.DataFrame.from_records(records)


def load_manifest(path: Path | str = "data/image_manifest.csv") -> pd.DataFrame:
    return pd.read_csv(path)


def save_json(payload: dict, path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


def load_json(path: Path | str) -> dict:
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def grouped_train_val_test_split(
    df: pd.DataFrame, config: SplitConfig = SplitConfig()
) -> pd.DataFrame:
    """Split by patient_id to reduce leakage from near-related cell crops."""
    df = df[df["is_readable"]].reset_index(drop=True).copy()
    gss = GroupShuffleSplit(
        n_splits=1, test_size=config.test_size, random_state=config.random_state
    )
    train_val_idx, test_idx = next(gss.split(df, groups=df["patient_id"]))
    train_val = df.iloc[train_val_idx].copy()
    test = df.iloc[test_idx].copy()

    relative_val = config.val_size / (1.0 - config.test_size)
    gss_val = GroupShuffleSplit(
        n_splits=1, test_size=relative_val, random_state=config.random_state
    )
    train_idx, val_idx = next(gss_val.split(train_val, groups=train_val["patient_id"]))
    train = train_val.iloc[train_idx].copy()
    val = train_val.iloc[val_idx].copy()

    train["split"] = "train"
    val["split"] = "val"
    test["split"] = "test"
    return pd.concat([train, val, test], ignore_index=True)


def balanced_sample(
    df: pd.DataFrame, max_per_class: int | None = None, random_state: int = RANDOM_STATE
) -> pd.DataFrame:
    if max_per_class is None:
        return df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    pieces = []
    for _, part in df.groupby("label", sort=True):
        n = min(max_per_class, len(part))
        pieces.append(part.sample(n=n, random_state=random_state))
    return pd.concat(pieces).sample(frac=1, random_state=random_state).reset_index(drop=True)


def load_image(path: Path | str, size: tuple[int, int] = (64, 64), grayscale: bool = False) -> np.ndarray:
    with Image.open(path) as img:
        img = img.convert("L" if grayscale else "RGB")
        img = img.resize(size)
        arr = np.asarray(img, dtype=np.float32) / 255.0
    return arr


def pixel_features(
    paths: Iterable[str], size: tuple[int, int] = (32, 32), grayscale: bool = True
) -> np.ndarray:
    features = [load_image(path, size=size, grayscale=grayscale).ravel() for path in paths]
    return np.vstack(features)


def hog_features(paths: Iterable[str], size: tuple[int, int] = (64, 64)) -> np.ndarray:
    features = []
    for path in paths:
        image = load_image(path, size=size, grayscale=True)
        features.append(
            hog(
                image,
                orientations=9,
                pixels_per_cell=(8, 8),
                cells_per_block=(2, 2),
                block_norm="L2-Hys",
                feature_vector=True,
            )
        )
    return np.vstack(features).astype(np.float32)


def evaluate_classifier(model, x: np.ndarray, y: np.ndarray) -> dict:
    y_pred = model.predict(x)
    metrics = {
        "accuracy": float(accuracy_score(y, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, y_pred)),
        "precision": float(precision_score(y, y_pred, zero_division=0)),
        "recall": float(recall_score(y, y_pred, zero_division=0)),
        "f1": float(f1_score(y, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y, y_pred).tolist(),
        "classification_report": classification_report(
            y, y_pred, target_names=TARGET_NAMES, zero_division=0, output_dict=True
        ),
    }
    scores = None
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(x)[:, 1]
    elif hasattr(model, "decision_function"):
        scores = model.decision_function(x)
    if scores is not None and len(np.unique(y)) == 2:
        metrics["roc_auc"] = float(roc_auc_score(y, scores))
    return metrics


def save_model(model, path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(path: Path | str):
    return joblib.load(path)
