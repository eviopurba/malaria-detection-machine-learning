from __future__ import annotations

from pathlib import Path
from textwrap import dedent

import nbformat as nbf


KERNEL = {
    "display_name": "Python (.venv malaria-detection)",
    "language": "python",
    "name": "malaria-detection",
}


def md(text: str):
    return nbf.v4.new_markdown_cell(dedent(text).strip())


def code(text: str):
    return nbf.v4.new_code_cell(dedent(text).strip())


def write_notebook(path: str, title: str, cells):
    nb = nbf.v4.new_notebook()
    nb["metadata"]["kernelspec"] = KERNEL
    nb["metadata"]["language_info"] = {"name": "python"}
    nb["cells"] = [md(f"# {title}"), *cells]
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, out)


COMMON_IMPORTS = """
import os
from pathlib import Path
import sys

ROOT = Path.cwd()
while not (ROOT / "src").exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent
os.chdir(ROOT)
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src import malaria_pipeline as mp

sns.set_theme(style="whitegrid")
"""


def main():
    write_notebook(
        "notebooks/01_problem_and_data_inspection.ipynb",
        "01 - Problem And Data Inspection",
        [
            md(
                """
                ## Learning note
                I am approaching this as a Medical Laboratory Technologist learning machine learning:
                the first responsibility is to understand the specimen image source, the labels, and the limits
                of what the model can claim. This project predicts whether a cropped red blood cell image is
                parasitized or uninfected; it is a learning model, not a clinical diagnostic device.
                """
            ),
            code(COMMON_IMPORTS),
            code(
                """
dataset_dir = mp.discover_dataset_dir(ROOT)
nested_dir = ROOT / "cell_images" / "cell_images"
dataset_display = dataset_dir.relative_to(ROOT)

print(f"Using dataset directory: {dataset_display}")
print(f"Nested duplicate exists: {nested_dir.exists()}")
for label in mp.LABELS:
    direct_count = len(list((dataset_dir / label).glob("*")))
    nested_count = len(list((nested_dir / label).glob("*"))) if (nested_dir / label).exists() else 0
    print(f"{label:12s} direct={direct_count:,} nested_duplicate={nested_count:,}")
                """
            ),
            md(
                """
                The folder contains a duplicated nested copy. I will use the direct `cell_images/Parasitized`
                and `cell_images/Uninfected` folders only, because including both copies would duplicate the
                same field images and contaminate model evaluation.
                """
            ),
            code(
                """
manifest = mp.make_manifest(dataset_dir)
Path("data").mkdir(exist_ok=True)
manifest.to_csv("data/image_manifest.csv", index=False)

manifest.drop(columns="path").head()
                """
            ),
            code(
                """
                summary = (
                    manifest.groupby("label_name")
                    .agg(images=("path", "count"), readable=("is_readable", "sum"), patients=("patient_id", "nunique"))
                    .reset_index()
                )
                summary
                """
            ),
            code(
                """
                manifest[["width", "height"]].describe()
                """
            ),
            code(
                """
unreadable = manifest.loc[~manifest["is_readable"]]
print(f"Unreadable files: {len(unreadable)}")
unreadable.drop(columns="path").head()
                """
            ),
            md(
                """
                Reflection: the classes are balanced, but the image sizes vary. A consistent resize step is
                necessary before modeling. The patient-like filename prefix will be used for grouped splitting
                to reduce optimistic leakage.
                """
            ),
        ],
    )

    write_notebook(
        "notebooks/02_eda.ipynb",
        "02 - Exploratory Data Analysis",
        [
            md(
                """
                ## Learning note
                EDA connects laboratory intuition with computation. I look for class balance, sample appearance,
                image-size variation, and broad color/intensity differences before choosing a model.
                """
            ),
            code(COMMON_IMPORTS),
            code(
                """
manifest = mp.load_manifest()
manifest = manifest[manifest["is_readable"]].copy()
manifest["area"] = manifest["width"] * manifest["height"]
manifest.drop(columns="path").head()
                """
            ),
            code(
                """
                fig, axes = plt.subplots(1, 2, figsize=(11, 4))
                sns.countplot(data=manifest, x="label_name", ax=axes[0])
                axes[0].set_title("Image count by class")
                sns.histplot(data=manifest, x="area", hue="label_name", bins=40, ax=axes[1])
                axes[1].set_title("Image area distribution")
                plt.tight_layout()
                """
            ),
            code(
                """
                sample = manifest.groupby("label_name", group_keys=False).sample(6, random_state=mp.RANDOM_STATE)
                fig, axes = plt.subplots(2, 6, figsize=(14, 5))
                for ax, (_, row) in zip(axes.ravel(), sample.iterrows()):
                    img = mp.load_image(row["path"], size=(96, 96), grayscale=False)
                    ax.imshow(img)
                    ax.set_title(row["label_name"], fontsize=9)
                    ax.axis("off")
                plt.tight_layout()
                """
            ),
            code(
                """
                stats = []
                sample_stats = manifest.groupby("label_name", group_keys=False).sample(500, random_state=mp.RANDOM_STATE)
                for _, row in sample_stats.iterrows():
                    img = mp.load_image(row["path"], size=(64, 64), grayscale=False)
                    stats.append({
                        "label_name": row["label_name"],
                        "mean_r": img[:, :, 0].mean(),
                        "mean_g": img[:, :, 1].mean(),
                        "mean_b": img[:, :, 2].mean(),
                        "gray_mean": img.mean(),
                        "gray_std": img.std(),
                    })
                image_stats = pd.DataFrame(stats)
                image_stats.groupby("label_name").mean()
                """
            ),
            code(
                """
                fig, axes = plt.subplots(1, 2, figsize=(11, 4))
                sns.boxplot(data=image_stats, x="label_name", y="gray_mean", ax=axes[0])
                axes[0].set_title("Mean intensity")
                sns.boxplot(data=image_stats, x="label_name", y="gray_std", ax=axes[1])
                axes[1].set_title("Intensity variation")
                plt.tight_layout()
                """
            ),
            md(
                """
                Reflection: parasitized cells often show darker or more textured regions, but the visual overlap
                is real. I should expect a raw-pixel baseline to work only moderately and a texture-aware feature
                representation to perform better.
                """
            ),
        ],
    )

    write_notebook(
        "notebooks/03_baseline_modeling.ipynb",
        "03 - Baseline Modeling",
        [
            md(
                """
                ## Learning note
                A baseline is the simplest honest benchmark. Here I compare a majority-strategy dummy classifier
                with logistic regression on small grayscale pixel vectors.
                """
            ),
            code(COMMON_IMPORTS),
            code(
                """
                from sklearn.dummy import DummyClassifier
                from sklearn.linear_model import LogisticRegression
                from sklearn.pipeline import make_pipeline
                from sklearn.preprocessing import StandardScaler

                manifest = mp.load_manifest()
                splits = mp.grouped_train_val_test_split(manifest)
                splits.to_csv("data/splits.csv", index=False)
                splits.groupby(["split", "label_name"]).size().unstack(fill_value=0)
                """
            ),
            code(
                """
                train = mp.balanced_sample(splits[splits["split"] == "train"], max_per_class=1500)
                val = mp.balanced_sample(splits[splits["split"] == "val"], max_per_class=800)

                x_train = mp.pixel_features(train["path"], size=(32, 32), grayscale=True)
                y_train = train["label"].to_numpy()
                x_val = mp.pixel_features(val["path"], size=(32, 32), grayscale=True)
                y_val = val["label"].to_numpy()

                x_train.shape, x_val.shape
                """
            ),
            code(
                """
                dummy = DummyClassifier(strategy="most_frequent")
                dummy.fit(x_train, y_train)

                baseline = make_pipeline(
                    StandardScaler(),
                    LogisticRegression(max_iter=1000, class_weight="balanced", random_state=mp.RANDOM_STATE),
                )
                baseline.fit(x_train, y_train)

                results = {
                    "dummy_majority": mp.evaluate_classifier(dummy, x_val, y_val),
                    "logistic_raw_pixels": mp.evaluate_classifier(baseline, x_val, y_val),
                }
                pd.DataFrame(results).T[["accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc"]]
                """
            ),
            code(
                """
                Path("models").mkdir(exist_ok=True)
                Path("reports").mkdir(exist_ok=True)
                mp.save_model(baseline, "models/baseline_logistic_pixels.joblib")
                mp.save_json(results, "reports/baseline_metrics.json")
                """
            ),
            md(
                """
                Reflection: the baseline is intentionally plain. If it performs decently, that means there is
                signal in staining, shape, or texture; if it fails, the next model needs better image features.
                """
            ),
        ],
    )

    write_notebook(
        "notebooks/04_advanced_modeling.ipynb",
        "04 - Advanced Modeling",
        [
            md(
                """
                ## Learning note
                Instead of jumping directly to deep learning, I am using HOG texture features with a linear SVM.
                This is a practical classic-vision step: it is explainable, fast enough for a laptop, and suitable
                for a simple learning project.
                """
            ),
            code(COMMON_IMPORTS),
            code(
                """
                from sklearn.ensemble import RandomForestClassifier
                from sklearn.pipeline import make_pipeline
                from sklearn.preprocessing import StandardScaler
                from sklearn.svm import LinearSVC

                splits = pd.read_csv("data/splits.csv")
                train = mp.balanced_sample(splits[splits["split"] == "train"], max_per_class=2500)
                val = mp.balanced_sample(splits[splits["split"] == "val"], max_per_class=1000)

                x_train = mp.hog_features(train["path"], size=(64, 64))
                y_train = train["label"].to_numpy()
                x_val = mp.hog_features(val["path"], size=(64, 64))
                y_val = val["label"].to_numpy()

                x_train.shape, x_val.shape
                """
            ),
            code(
                """
                svm_hog = make_pipeline(
                    StandardScaler(),
                    LinearSVC(C=1.0, class_weight="balanced", random_state=mp.RANDOM_STATE, max_iter=5000),
                )
                rf_hog = RandomForestClassifier(
                    n_estimators=250,
                    min_samples_leaf=2,
                    class_weight="balanced",
                    random_state=mp.RANDOM_STATE,
                    n_jobs=-1,
                )

                svm_hog.fit(x_train, y_train)
                rf_hog.fit(x_train, y_train)

                results = {
                    "linear_svm_hog": mp.evaluate_classifier(svm_hog, x_val, y_val),
                    "random_forest_hog": mp.evaluate_classifier(rf_hog, x_val, y_val),
                }
                pd.DataFrame(results).T[["accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc"]]
                """
            ),
            code(
                """
                mp.save_model(svm_hog, "models/advanced_linear_svm_hog.joblib")
                mp.save_model(rf_hog, "models/advanced_random_forest_hog.joblib")
                mp.save_json(results, "reports/advanced_metrics.json")
                """
            ),
            md(
                """
                Reflection: HOG features intentionally emphasize edges and local texture, which is aligned with
                what a laboratory observer checks when reviewing stained cell morphology.
                """
            ),
        ],
    )

    write_notebook(
        "notebooks/05_evaluation.ipynb",
        "05 - Evaluation",
        [
            md(
                """
                ## Learning note
                Evaluation should be held out until model choices are made. I use the test split once, with
                confusion matrix, recall, precision, F1, and ROC-AUC when the model exposes scores.
                """
            ),
            code(COMMON_IMPORTS),
            code(
                """
                from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay

                splits = pd.read_csv("data/splits.csv")
                test = mp.balanced_sample(splits[splits["split"] == "test"], max_per_class=None)
                y_test = test["label"].to_numpy()

                model_specs = {
                    "baseline_logistic_pixels": ("models/baseline_logistic_pixels.joblib", "pixel"),
                    "advanced_linear_svm_hog": ("models/advanced_linear_svm_hog.joblib", "hog"),
                    "advanced_random_forest_hog": ("models/advanced_random_forest_hog.joblib", "hog"),
                }

                test_results = {}
                for name, (model_path, feature_type) in model_specs.items():
                    model = mp.load_model(model_path)
                    x_test = (
                        mp.pixel_features(test["path"], size=(32, 32), grayscale=True)
                        if feature_type == "pixel"
                        else mp.hog_features(test["path"], size=(64, 64))
                    )
                    test_results[name] = mp.evaluate_classifier(model, x_test, y_test)

                results_table = pd.DataFrame(test_results).T
                results_table[["accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc"]]
                """
            ),
            code(
                """
                best_name = results_table["f1"].astype(float).idxmax()
                best_model_path, best_feature_type = model_specs[best_name]
                best_model = mp.load_model(best_model_path)
                x_test = (
                    mp.pixel_features(test["path"], size=(32, 32), grayscale=True)
                    if best_feature_type == "pixel"
                    else mp.hog_features(test["path"], size=(64, 64))
                )
                y_pred = best_model.predict(x_test)

                fig, ax = plt.subplots(figsize=(5, 5))
                ConfusionMatrixDisplay.from_predictions(
                    y_test, y_pred, display_labels=mp.TARGET_NAMES, cmap="Blues", ax=ax
                )
                ax.set_title(f"Confusion matrix: {best_name}")
                Path("reports/figures").mkdir(parents=True, exist_ok=True)
                plt.savefig("reports/figures/confusion_matrix_best_model.png", dpi=160, bbox_inches="tight")
                plt.show()
                """
            ),
            code(
                """
                if hasattr(best_model, "predict_proba") or hasattr(best_model, "decision_function"):
                    fig, ax = plt.subplots(figsize=(5, 5))
                    RocCurveDisplay.from_estimator(best_model, x_test, y_test, ax=ax)
                    ax.set_title(f"ROC curve: {best_name}")
                    plt.savefig("reports/figures/roc_curve_best_model.png", dpi=160, bbox_inches="tight")
                    plt.show()
                """
            ),
            code(
                """
                final_payload = {
                    "best_model": best_name,
                    "best_model_path": best_model_path,
                    "feature_type": best_feature_type,
                    "test_metrics": test_results[best_name],
                    "all_test_metrics": test_results,
                }
                mp.save_json(final_payload, "reports/final_test_metrics.json")
                final_payload
                """
            ),
            md(
                """
                Reflection: in a medical laboratory context, false negatives deserve special attention because
                missing parasitized cells is usually more consequential than flagging extra review candidates.
                """
            ),
        ],
    )

    write_notebook(
        "notebooks/06_tuning.ipynb",
        "06 - Tuning",
        [
            md(
                """
                ## Learning note
                Tuning is only useful after a baseline and a stronger model exist. I keep the search small so it
                improves the workflow without hiding the core learning objective behind compute time.
                """
            ),
            code(COMMON_IMPORTS),
            code(
                """
                from sklearn.model_selection import GridSearchCV, GroupKFold
                from sklearn.pipeline import make_pipeline
                from sklearn.preprocessing import StandardScaler
                from sklearn.svm import LinearSVC

                splits = pd.read_csv("data/splits.csv")
                train_val = splits[splits["split"].isin(["train", "val"])].copy()
                train_val = mp.balanced_sample(train_val, max_per_class=2500)

                x = mp.hog_features(train_val["path"], size=(64, 64))
                y = train_val["label"].to_numpy()
                groups = train_val["patient_id"].to_numpy()
                x.shape
                """
            ),
            code(
                """
                pipe = make_pipeline(
                    StandardScaler(),
                    LinearSVC(class_weight="balanced", random_state=mp.RANDOM_STATE, max_iter=7000),
                )
                param_grid = {
                    "linearsvc__C": [0.1, 0.5, 1.0, 2.0],
                }
                cv = GroupKFold(n_splits=3)
                search = GridSearchCV(
                    pipe,
                    param_grid=param_grid,
                    scoring="f1",
                    cv=cv,
                    n_jobs=-1,
                    verbose=1,
                )
                search.fit(x, y, groups=groups)
                pd.DataFrame(search.cv_results_).sort_values("rank_test_score").head()
                """
            ),
            code(
                """
                tuning_report = {
                    "best_params": search.best_params_,
                    "best_cv_f1": float(search.best_score_),
                }
                mp.save_model(search.best_estimator_, "models/tuned_linear_svm_hog.joblib")
                mp.save_json(tuning_report, "reports/tuning_metrics.json")
                tuning_report
                """
            ),
            md(
                """
                Reflection: I tuned only the regularization strength. A bigger search can be done later, but for a
                simple pipeline the main value is showing disciplined validation instead of chasing a single score.
                """
            ),
        ],
    )

    write_notebook(
        "notebooks/07_final_result_reflection.ipynb",
        "07 - Final Result Reflection And Conclusion",
        [
            md(
                """
                ## Learning note
                The final notebook is a laboratory-style sign-out: summarize what was done, what performed best,
                what the result means, and what should not be overclaimed.
                """
            ),
            code(COMMON_IMPORTS),
            code(
                """
                reports = {}
                for name, path in {
                    "baseline": "reports/baseline_metrics.json",
                    "advanced": "reports/advanced_metrics.json",
                    "test": "reports/final_test_metrics.json",
                    "tuning": "reports/tuning_metrics.json",
                }.items():
                    p = Path(path)
                    reports[name] = mp.load_json(p) if p.exists() else None

                reports
                """
            ),
            code(
                """
                rows = []
                if reports["test"] is not None:
                    for model_name, metrics in reports["test"]["all_test_metrics"].items():
                        rows.append({
                            "model": model_name,
                            "accuracy": metrics.get("accuracy"),
                            "balanced_accuracy": metrics.get("balanced_accuracy"),
                            "precision": metrics.get("precision"),
                            "recall": metrics.get("recall"),
                            "f1": metrics.get("f1"),
                            "roc_auc": metrics.get("roc_auc"),
                        })
                final_table = pd.DataFrame(rows).sort_values("f1", ascending=False)
                final_table
                """
            ),
            md(
                """
                ## Conclusion template

                - **Problem:** classify cropped red blood cell images as `Parasitized` or `Uninfected`.
                - **Data:** balanced NIH/Kaggle-style malaria cell image folders were inspected; the nested duplicate
                  directory was excluded.
                - **Baseline:** logistic regression on resized grayscale pixels established a simple benchmark.
                - **Advanced model:** HOG texture features with SVM/Random Forest tested stronger classic-vision features.
                - **Evaluation:** final comparison uses a held-out patient/group-aware test split.
                - **Clinical caution:** this notebook pipeline is educational and cannot replace validated microscopy,
                  laboratory QA, or regulated clinical diagnostic workflows.

                Reflection: the ML workflow mirrors good laboratory practice: verify sample identity, avoid contamination,
                compare against controls, document limitations, and report results conservatively.
                """
            ),
        ],
    )


if __name__ == "__main__":
    main()
