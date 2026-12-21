# CellScope - malaria cell classification

CellScope combines the existing deep-learning notebook and saved custom CNN with an animated React frontend and Flask API. It is an educational demonstration, not a medical diagnostic tool.

See [website instructions](docs/WEBSITE.md) and [deployment instructions](docs/DEPLOYMENT.md). The official [NIH/NLM dataset](https://lhncbc.nlm.nih.gov/LHC-research/LHC-projects/image-processing/malaria-datasheet.html) is not included in Git.

The fixed custom CNN achieved **92.82% held-out test accuracy** and **89.40% parasitized recall** on 4,134 cell images. Validation accuracy at the chosen 0.35 threshold was 96.20%; validation was used for selection. Results are not clinically validated.

Acknowledgment: [Epsilon AI](https://epsilonaiglobal.com).

---

## Earlier project notes

## Phase 6 - recorded final evaluation

The custom CNN and threshold 0.35 were selected before the recorded final test run. Held-out test: 92.82% accuracy, 95.95% parasitized precision, 89.40% parasitized recall, 92.56% F1, ROC-AUC 0.9684; confusion matrix (actual rows, predicted columns) [[1989, 78], [219, 1848]]. Validation accuracy was 96.20%; the 96% test target was not met. The test covers 4,134 cell images in 29 mapping groups; groups are not guaranteed independent patients. This is educational research, not medical diagnosis.

The inference model is `model/final_model.keras` (1,081,161 bytes), with `model/model_metadata.json`. Decode RGB, resize to 224x224 with TensorFlow bilinear `antialias=False`, pass float32 0-255, and do not divide externally: model scaling is embedded. Use inference mode, no augmentation; score >= 0.35 means parasitized. The score is not clinically calibrated. See `outputs/experiments/phase6/` for selection, test, group, and reload records. Do not use the test results to retune.

# Malaria Cell Classification Using Deep Learning

Deep Learning final project for classifying individual microscopic blood-cell images as uninfected or parasitized.

## Project goal

The classifier assigns one of two labels to each cell image:

| Label | Class |
| --- | --- |
| 0 | Uninfected |
| 1 | Parasitized |

The accuracy target is **at least 96%**, if the experiments support it. That figure is a goal. The baseline validation results are recorded below. The final test evaluation is recorded above.

This project is for education. It is not a medical diagnostic tool.

## Current status

Phase 1, inspection and foundation, Phase 2, the dataset audit and patient-aware splits, and Phase 3, the split review, WSL2 TensorFlow setup, and training-only augmentation examples, are complete. Phase 4 adopted and froze the group-quota split and trained three baseline models, compared on validation data. Phase 5 investigated MobileNetV2 reload consistency, analyzed validation performance by patient group, ran three predeclared experiments, and recommended a candidate from validation data. Final test evaluation is complete; the website, GitHub repository, deployment, and final video remain pending.

## Dataset

The raw images are already present locally and are treated as read-only:

- `data/raw/cell_images/Parasitized`
- `data/raw/cell_images/Uninfected`

Inspection on 20 December 2026 found:

| Location | PNG images | Other files |
| --- | ---: | --- |
| `data/raw/cell_images/Parasitized` | 13,779 | 1 hidden `Thumbs.db` |
| `data/raw/cell_images/Uninfected` | 13,779 | 1 hidden `Thumbs.db` |
| Total PNG images | 27,558 | |

Official source:

- [NLM malaria datasheet](https://lhncbc.nlm.nih.gov/LHC-research/LHC-projects/image-processing/malaria-datasheet.html)
- [NLM malaria downloads](https://lhncbc.nlm.nih.gov/LHC-downloads/downloads.html)

The official patient-to-cell mapping files are saved in `data/metadata/patient_mappings/`. Details and provenance are in [docs/DATASET.md](docs/DATASET.md).

The two class folders do **not** contain separate patients. All 151 patient-ID entries in the parasitized mapping also appear in the uninfected mapping.

## Patient-aware splits

The saved splits keep every canonical patient group in one split, across both classes. Phase 4 adopted the group-quota rule proposed by the phase 3 review, with seed 42:

- Groups with both classes: 105 training, 23 validation, 22 test.
- Uninfected-only groups: 35 training, 8 validation, 7 test.

| Split | File | Images | Patient groups | Uninfected | Parasitized | Both-class groups | Uninfected-only groups |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Training | `data/splits/train.csv` | 19,290 | 140 | 9,645 | 9,645 | 105 | 35 |
| Validation | `data/splits/validation.csv` | 4,134 | 31 | 2,067 | 2,067 | 23 | 8 |
| Test | `data/splits/test.csv` | 4,134 | 29 | 2,067 | 2,067 | 22 | 7 |

**The final test split is frozen before model training.**

| File | SHA-256 |
| --- | --- |
| `data/splits/train.csv` | `e64f1ae3e92a25a16c34c11bc8c9532874a4a9599568cade99ca87be4d89aae4` |
| `data/splits/validation.csv` | `bb01f7f73cd1b6cd9c8a1e22b21e400e41eba7422046f474d80396eec8def8f1` |
| `data/splits/test.csv` | `9e307a1ba6837faca5f784cda832e605dd43310ed9009dcc7f3689988cc7a704` |

The split summary is in `data/splits/split_summary.md`. Leakage-check results are in `outputs/audit/leakage_checks.md`. Independent verification is in `outputs/audit/phase4_split_verification.md`.

The earlier split files are archived in `data/splits/archive/phase2_patient_aware_split/`. The phase 3 review of that split is in `outputs/audit/split_review.md`.

The 50 uninfected-only mapping keys do not independently establish 50 different people.

## WSL2 environment and GPU

TensorFlow 2.22.0 is installed in the WSL2 environment `/home/elzok/.venvs/malaria-prediction-tf`, with Python 3.12.3. TensorFlow listed the NVIDIA GeForce RTX 3060, and a matrix multiplication ran on that GPU.

Setup, activation, and kernel selection are described in [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md). Tested package versions are in `requirements-wsl.txt`.

## Training-only augmentation

Section 8 of `notebooks/malaria_project.ipynb` shows augmentation examples from the training split. The baseline uses random horizontal and vertical flips and random rotation from -15� to +15�. Zoom of up to 10% and translation of up to 5% are optional and disabled in the baseline. Validation, test, and inference use deterministic preprocessing.

## Baseline validation results

The three baseline models were trained on the GPU in WSL2 and compared on validation data at threshold 0.5. Precision, recall, and F1 refer to the parasitized class.

| Model | Validation accuracy | Precision | Recall | F1 | ROC-AUC | Training time | Trainable parameters | Checkpoint size |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Custom CNN | 95.98% | 96.52% | 95.40% | 95.96% | 0.9907 | 17.4 min | 249,505 | 2.95 MiB |
| MobileNetV2, frozen base | 94.46% | 96.23% | 92.55% | 94.35% | 0.9840 | 6.8 min | 1,281 | 9.20 MiB |
| ResNet50, frozen base | 94.03% | 96.48% | 91.39% | 93.86% | 0.9852 | 11.8 min | 2,049 | 90.64 MiB |

These are validation results. The held-out test set has now been evaluated as recorded above. Details are in [docs/TRAINING.md](docs/TRAINING.md).

## Phase 5 validation results

Phase 5 compared three predeclared experiments with the baselines on validation data at threshold 0.5.

| Model | Validation accuracy | Precision | Recall | F1 | ROC-AUC | Checkpoint size |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A. MobileNetV2, partial fine-tuning | 95.86% | 97.35% | 94.29% | 95.80% | 0.9907 | 20.72 MiB |
| B. ResNet50, partial fine-tuning | 96.40% | 98.39% | 94.34% | 96.32% | 0.9933 | 204.73 MiB |
| C. Custom CNN without augmentation | 95.91% | 96.61% | 95.16% | 95.88% | 0.9881 | 2.95 MiB |

The recommended candidate from validation data is the Phase 4 custom CNN baseline, with a proposed threshold of 0.35. It has the highest parasitized recall at threshold 0.5 and the smallest checkpoint. Fine-tuned ResNet50 has higher validation accuracy and F1, with lower parasitized recall and a larger checkpoint. These are validation results. The final test evaluation is recorded above.

Run the Phase 5 experiments, or reuse completed runs:

```text
python src/train_phase5.py
python src/analyze_phase5.py
python src/check_reload_consistency.py
```

To rerun the audit and check the saved splits:

```text
python src/prepare_dataset.py
python src/verify_frozen_split.py
python -m unittest discover -s tests -v
```

To train the baseline models, or reuse completed runs:

```text
python src/train_baselines.py
```

Run the tests and the notebook in the WSL2 environment to use TensorFlow with the GPU. See [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md).

Existing split files are loaded and checked unless `--overwrite-splits` is used.

## Planned work

- Main notebook: `notebooks/malaria_project.ipynb`, with dataset exploration, at least five visualizations, experiments, and evaluation.
- Three architectures:
  1. A custom convolutional neural network.
  2. MobileNetV2 with transfer learning.
  3. ResNet50 with transfer learning.
- Training, validation, and test splits grouped so that one patient and exact duplicate images do not cross splits.
- Data augmentation applied only to the training set, with visual examples in the notebook.
- Evaluation with multiple metrics, including accuracy, precision, recall, F1-score, and a confusion matrix.
- Documented experiments and hyperparameter tuning.
- A saved final model in `model/`.
- A website built with React, Vite, Tailwind CSS, custom styling, and Motion for React, with a Flask API and TensorFlow/Keras inference.
- Deployment with Docker and Dokploy.
- GitHub documentation and a final video explaining the work.

## Repository layout

```text
notebooks/          Main project notebook
frontend/           Planned React and Vite application
backend/            Planned Flask API
model/              Planned location of the saved final model
data/raw/           Read-only local dataset; excluded from Git
data/metadata/      Official patient mappings, dataset manifest, and patient groups
data/splits/        Train, validation, and test manifests, with a split summary
outputs/            Audit reports and figures; later metrics and experiment records
src/                Dataset audit and splitting code
docs/               Dataset, preparation, website, deployment, and submission notes
tests/              Leakage-check tests
```

## Documentation

- [Project plan](PROJECT_PLAN.md)
- [Dataset](docs/DATASET.md)
- [Data preparation](docs/DATA_PREPARATION.md)
- [Website](docs/WEBSITE.md)
- [Deployment](docs/DEPLOYMENT.md)
- [Project explanation](docs/PROJECT_EXPLANATION.md)
- [Submission checklist](docs/SUBMISSION_CHECKLIST.md)
- [WSL2 environment](docs/ENVIRONMENT.md)
- [Baseline training](docs/TRAINING.md)

## Acknowledgment

Thanks to Epsilon AI. The Epsilon AI website is [https://epsilonaiglobal.com](https://epsilonaiglobal.com).

## Links

- GitHub repository: pending.
- Deployed application: pending.
- Final video: pending.

