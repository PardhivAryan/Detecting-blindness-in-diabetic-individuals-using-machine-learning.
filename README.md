# Detecting Blindness in Diabetic Individuals Using Machine Learning

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-ResNet50-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)
[![Status](https://img.shields.io/badge/status-research%20prototype-2f6f73)](#medical-disclaimer)

A complete deep-learning pipeline for grading diabetic retinopathy from retinal fundus images. The project prepares public ophthalmology datasets, trains a ResNet50 transfer-learning model, evaluates classification performance, exports TensorFlow Lite models, and serves local browser-based predictions with Grad-CAM visual explanations.

> This repository is intended for education, experimentation, and portfolio demonstration. It is not a clinical diagnostic system.

## Highlights

- Five-class diabetic retinopathy grading: No DR, Mild, Moderate, Severe, and Proliferative DR.
- Dataset preparation pipeline for EyePACS, APTOS 2019, and IDRiD-style disease grading datasets.
- ResNet50 transfer learning with class weighting, early stopping, checkpointing, fine-tuning, and reproducible splits.
- Evaluation reports with accuracy, precision, recall, F1, confusion matrices, and class-distribution plots.
- TensorFlow Lite conversion for standard and dynamically quantized mobile-friendly artifacts.
- Local web app with image upload, prediction history, SQLite persistence, and Grad-CAM overlays.
- Docker Compose setup for running the local inference UI.

## Repository Structure

```text
.
├── config.yaml                 # Dataset, training, model, and class configuration
├── Dockerfile                  # Container image for the local web app
├── docker-compose.yml          # Web app runtime with mounted models and outputs
├── requirements.txt            # Python runtime dependencies
├── src/
│   ├── extract_datasets.py     # Extracts local dataset ZIP files
│   ├── prepare_dataset.py      # Builds labeled processed image dataset
│   ├── preprocess.py           # Image loading and preprocessing utilities
│   ├── model.py                # ResNet50 model and custom metrics
│   ├── train.py                # Training and fine-tuning pipeline
│   ├── evaluate.py             # Test metrics and plots
│   ├── convert_to_tflite.py    # Keras to TFLite conversion
│   ├── predict.py              # Single-image CLI inference
│   ├── gradcam.py              # Grad-CAM generation
│   └── web_app.py              # Local HTTP inference application
├── notebooks/
│   └── exploratory_analysis.ipynb
├── data/                       # Local generated data, ignored by Git
├── models/                     # Local model artifacts, ignored except labels.txt
└── outputs/                    # Local reports, plots, uploads, and app database
```

Large datasets, trained model binaries, virtual environments, runtime databases, and generated outputs are intentionally ignored. This keeps the GitHub repository lightweight and reproducible.

## Dataset Setup

Download the dataset archives manually and place them in a local `datasets/` directory at the project root. The extraction script also handles an existing `Datasets/` directory for local compatibility.

Expected sources:

| Source | Target Images |
| --- | ---: |
| EyePACS | 2350 |
| APTOS 2019 | 800 |
| IDRiD Disease Grading | 350 |
| Total | 3500 |

The project does not download datasets automatically, call the Kaggle API, fabricate images, or infer missing labels. Labels must be present in the downloaded dataset files through CSV/XLSX metadata or class folders named `0`, `1`, `2`, `3`, and `4`.

## Quick Start

Use Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Run the full training pipeline:

```bash
python src/extract_datasets.py
python src/prepare_dataset.py --config config.yaml
python src/train.py --config config.yaml
python src/evaluate.py --config config.yaml
python src/convert_to_tflite.py --config config.yaml
```

## Training Pipeline

The default configuration in `config.yaml` uses:

| Setting | Value |
| --- | --- |
| Architecture | ResNet50 with ImageNet weights |
| Input size | 224 x 224 RGB |
| Split | 70% train, 15% validation, 15% test |
| Batch size | 32 |
| Initial training | Frozen ResNet50 backbone |
| Fine-tuning | Last ResNet layers unfrozen |
| Preprocessing | Circular crop enabled, CLAHE disabled by default |
| Random seed | 42 |

Generated training artifacts include:

```text
models/dr_resnet50_best.keras
models/dr_resnet50_final.keras
outputs/metrics/training_history.csv
outputs/metrics/training_log.csv
outputs/plots/accuracy_curve.png
outputs/plots/loss_curve.png
```

Model binaries are ignored by Git because they are large generated artifacts. Regenerate them locally by running the training and conversion commands above.

## Evaluation

```bash
python src/evaluate.py --config config.yaml
```

Evaluation writes:

```text
outputs/metrics/test_metrics.json
outputs/metrics/classification_report.txt
outputs/metrics/confusion_matrix.png
outputs/metrics/normalized_confusion_matrix.png
outputs/plots/class_distribution.png
```

Report the metrics generated by your own run. Do not claim paper-level accuracy unless your local `outputs/metrics/test_metrics.json` supports it.

## Inference

Run prediction for one image:

```bash
python src/predict.py --image path/to/fundus_image.jpg --model models/dr_resnet50_best.keras
```

Generate a Grad-CAM explanation:

```bash
python src/gradcam.py --image path/to/fundus_image.jpg --model models/dr_resnet50_best.keras
```

Convert the trained Keras model to TensorFlow Lite:

```bash
python src/convert_to_tflite.py --config config.yaml
```

## Local Web App

After training, start the browser-based inference app:

```bash
python src/web_app.py --model models/dr_resnet50_best.keras --config config.yaml --port 8001
```

Open:

```text
http://127.0.0.1:8001
```

The web app provides:

- Image upload for JPG, PNG, BMP, TIFF, and JPEG files.
- Model prediction with confidence score and per-class probabilities.
- Grad-CAM overlay generation.
- Recent prediction history.
- SQLite persistence at `outputs/web_app/dr_vision_lab.db`.

## Docker

Build and run the local inference UI:

```bash
docker compose up --build
```

Open:

```text
http://127.0.0.1:8002
```

The Docker Compose setup mounts:

- `./models` into `/app/models` as read-only model storage.
- `./outputs` into `/app/outputs` for generated app outputs and SQLite data.

Stop the service:

```bash
docker compose down
```

## Configuration

Most project settings live in `config.yaml`:

- Dataset directories and target source counts.
- Training hyperparameters.
- Train/validation/test split ratios.
- Preprocessing toggles.
- Model output paths.
- Class label names.

Adjust this file before running the pipeline if you want different image sizes, split ratios, target counts, or output paths.

## Reproducibility Notes

- The code sets a global random seed for dataset sampling and split generation.
- The training pipeline uses stratified splits when each class has enough samples.
- Hardware, TensorFlow version, GPU availability, dataset composition, and image quality can affect final metrics.
- Generated artifacts under `data/`, `models/`, and `outputs/` are local by design and should be regenerated instead of committed.

## Troubleshooting

| Issue | Suggested Action |
| --- | --- |
| Dataset ZIP not detected | Check that archives are in `datasets/` or `Datasets/`, then run `python src/extract_datasets.py --force`. |
| APTOS labels missing | Confirm that the archive contains a CSV with image IDs and diagnosis labels. |
| IDRiD spreadsheet loading fails | Reinstall dependencies with `pip install -r requirements.txt`. |
| Model file missing | Run `python src/train.py --config config.yaml` before prediction or web app startup. |
| TensorFlow install fails | Use a clean Python 3.10+ environment and install the TensorFlow build supported by your OS. |
| Port already in use | Start the web app with another `--port` value or edit `docker-compose.yml`. |
| Low accuracy | Review class balance, image quality, preprocessing options, split sizes, and training duration. |

## Medical Disclaimer

This project is for educational and research-prototype use only. It is not a medical device, is not validated for clinical deployment, and must not be used to diagnose, treat, or triage patients. Any health-related concern should be reviewed by a qualified medical professional.

## License

No open-source license has been selected yet. Add a license before distributing or accepting external reuse of this project.
