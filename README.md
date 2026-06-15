# Malaria Cell Image Classification

Simple machine learning pipeline for classifying cropped red blood cell images as `Parasitized` or `Uninfected`.

This project is educational. It is not a validated diagnostic system and should not replace microscopy review, laboratory quality control, or clinical decision-making.

## Environment

A project-local virtual environment has been created at `.venv`.

```bash
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

Use the kernel named `Python (.venv malaria-detection)` when opening the notebooks.

## Dataset

The dataset is not committed to Git. Download it from Kaggle:

https://www.kaggle.com/datasets/iarunava/cell-images-for-detecting-malaria/data

After downloading and extracting it, place the dataset folder at:

```text
cell_images/
```

The expected class folders are:

```text
cell_images/Parasitized/
cell_images/Uninfected/
```

## Notebook Order

1. `notebooks/01_problem_and_data_inspection.ipynb`
2. `notebooks/02_eda.ipynb`
3. `notebooks/03_baseline_modeling.ipynb`
4. `notebooks/04_advanced_modeling.ipynb`
5. `notebooks/05_evaluation.ipynb`
6. `notebooks/06_tuning.ipynb`
7. `notebooks/07_final_result_reflection.ipynb`

## Outputs

- `data/image_manifest.csv`: inspected image manifest.
- `data/splits.csv`: patient/group-aware train, validation, and test split.
- `models/`: saved baseline, advanced, and tuned models.
- `reports/`: metrics JSON files and evaluation figures.

The pipeline intentionally ignores the nested duplicate folder at `cell_images/cell_images/` and uses the direct `cell_images/Parasitized` and `cell_images/Uninfected` folders.
