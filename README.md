# Plant Disease Detection (Binary: Healthy vs Diseased)

This project is configured for binary plant-leaf classification with two classes:

- healthy
- diseased

The complete workflow lives in [Plant_Disease_Detection_Deep_Learning.ipynb](Plant_Disease_Detection_Deep_Learning.ipynb).

## Dataset Layout

Your dataset root must contain both class folders:

```
<dataset_root>/
  diseased/
    ... images (can be nested in subfolders)
  healthy/
    ... images (can be nested in subfolders)
```

Supported image extensions:

- .jpg
- .jpeg
- .png
- .bmp
- .webp
- .heic
- .heif

## What The Notebook Does

1. Validates the binary dataset structure and scans all image files recursively.
2. Prints discovered class folders and sample file names from each class.
3. Builds metadata and performs train/validation/test split.
4. Builds and trains 6 transfer-learning models:
  - ResNet50
  - EfficientNetB3
  - DenseNet201
  - InceptionV3
  - Xception
  - MobileNetV2
5. Tunes decision threshold per model on validation data.
6. Evaluates each model with accuracy, precision, recall, F1, ROC-AUC.
7. Renders confusion matrices for all 6 models.
8. Selects the best model and exports reproducible artifacts.

## Setup

Install dependencies in your environment:

```bash
pip install tensorflow numpy pandas matplotlib seaborn scikit-learn pillow pillow-heif gdown
```

## Dataset Source Priority

The notebook resolves dataset sources in this order:

1. `MANUAL_DATASET_ROOT` (if set)
2. Local zip file extraction (`LOCAL_ZIP_PATH`)
3. Google Drive folder/file download (`DRIVE_FOLDER_URL`)
4. Local auto-discovery in common folders

Default local zip path in the notebook:

```python
LOCAL_ZIP_PATH = r"C:\Users\tanma\OneDrive\Desktop\images.zip"
```

Default extract target:

```python
LOCAL_ZIP_EXTRACT_DIR = Path("./external_data") / "google_drive_dataset" / "local_zip_dataset"
```

The extraction step validates file count to ensure all zip contents are extracted.

## Manual Dataset Path

If you want to force a dataset path, set:

```python
MANUAL_DATASET_ROOT = "path/to/your/dataset_root"
```

The path must contain both `diseased/` and `healthy/` folders.

## HEIC/HEIF Support

The notebook installs and enables `pillow-heif` for HEIC/HEIF decoding.

The training pipeline uses:

- TensorFlow decode path for jpg/jpeg/png/bmp/webp
- PIL + pillow-heif decode path for heic/heif

This split avoids known PIL JPEG loader instability in mixed-format pipelines.

## Outputs

The notebook writes outputs under `./artifacts/`:

- `splits/train.csv`, `splits/val.csv`, `splits/test.csv`
- `checkpoints/best_resnet50.keras`
- `checkpoints/best_efficientnetb3.keras`
- `checkpoints/best_densenet201.keras`
- `checkpoints/best_inceptionv3.keras`
- `checkpoints/best_xception.keras`
- `checkpoints/best_mobilenetv2.keras`
- `export/plant_binary_classifier_<best_model_name>.keras`
- `export/label_map.json`
- `export/preprocess_config.json`
- `export/metrics.json`
- `export/all_model_metrics.json`
- `export/all_confusion_matrices.json`
- `export/all_classification_reports.json`
- `export/leaderboard.csv`
- `export/split_manifest.json`

## Notes

- The notebook is streamlined for binary healthy-vs-diseased training and inference.
- Two debug/smoke-test cells may exist in the notebook to validate loader stability before long training runs.
