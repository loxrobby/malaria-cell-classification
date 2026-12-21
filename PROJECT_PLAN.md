## Phase 6 — recorded final evaluation

The custom CNN and threshold 0.35 were selected before the recorded final test run. Held-out test: 92.82% accuracy, 95.95% parasitized precision, 89.40% parasitized recall, 92.56% F1, ROC-AUC 0.9684; confusion matrix (actual rows, predicted columns) [[1989, 78], [219, 1848]]. Validation accuracy was 96.20%; the 96% test target was not met. The test covers 4,134 cell images in 29 mapping groups; groups are not guaranteed independent patients. This is educational research, not medical diagnosis.

The inference model is `model/final_model.keras` (1,081,161 bytes), with `model/model_metadata.json`. Decode RGB, resize to 224x224 with TensorFlow bilinear `antialias=False`, pass float32 0–255, and do not divide externally: model scaling is embedded. Use inference mode, no augmentation; score >= 0.35 means parasitized. The score is not clinically calibrated. See `outputs/experiments/phase6/` for selection, test, group, and reload records. Do not use the test results to retune.

# Project Plan

## Goal

Build an educational deep-learning project, “Malaria Cell Classification Using Deep Learning”, that classifies individual microscopic blood-cell images into:

- `0`: Uninfected
- `1`: Parasitized

The target is at least 96% accuracy if the experiments support that result. It is a goal. Baseline validation results are recorded for phase 4. The final test result is recorded above.

## Existing dataset

| Class | Path | PNG images |
| --- | --- | ---: |
| Parasitized | `data/raw/cell_images/Parasitized` | 13,779 |
| Uninfected | `data/raw/cell_images/Uninfected` | 13,779 |
| Total | | 27,558 |

The raw dataset is read-only. It must not be renamed, moved, deleted, modified, or uploaded.

Each class folder also contains one hidden Windows `Thumbs.db` file. Those files are thumbnail caches, not cell images, and they remain untouched.

## Phase 1: inspection and foundation

Status: completed on 20 December 2026.

- Inspected the project root and counted the images.
- Checked for local patient mapping files. None were present.
- Retrieved the official NLM mapping files into a temporary directory outside the project and compared them with the local filenames.
- Inspected the development environment.
- Created the folder structure, ignore rules, documentation, and notebook outline.

Findings are recorded in [docs/DATASET.md](docs/DATASET.md).

## Phase 2: dataset audit and patient-aware splits

Status: completed on 20 December 2026.

- Saved the official mapping files in `data/metadata/patient_mappings/` and recorded their source URLs, download time, sizes, and SHA-256 hashes.
- Merged `C47P8thinOriginalOlympusCX21` and `C47P8thin_Original_Motic` into canonical patient group `P008`, following the NLM description of one patient ID read with two microscope models.
- Created `data/metadata/dataset_manifest.csv` with 27,558 images. Every image is mapped exactly once.
- Found 201 distinct original mapping keys and 200 canonical patient groups.
- Repeated the exact-duplicate checks. No byte-identical or decoded-pixel-identical duplicate groups were found.
- Created patient-aware splits with seed 42:
  - Training: 19,290 images, 140 patient groups.
  - Validation: 4,134 images, 30 patient groups.
  - Test: 4,134 images, 30 patient groups.
- Ran leakage checks and saved the results in `outputs/audit/`. All checks passed.
- Added the audit, exploration, split summary, and leakage checks to `notebooks/malaria_project.ipynb`.

Details are in [docs/DATASET.md](docs/DATASET.md) and [docs/DATA_PREPARATION.md](docs/DATA_PREPARATION.md).

### WSL2 and GPU readiness

Inspected without installing packages or changing settings:

- WSL2 distribution: Ubuntu 24.04.3 LTS.
- Python in Ubuntu: 3.12.3.
- `nvidia-smi` inside Ubuntu lists the NVIDIA GeForce RTX 3060 with 12,288 MiB.
- CUDA compiler 12.5 is present at `/usr/local/cuda/bin/nvcc`. cuDNN was not listed by `ldconfig`.
- The `pip` module is not installed for the Ubuntu Python. The `venv` and `ensurepip` modules are available.
- TensorFlow is not installed in Ubuntu, so TensorFlow GPU execution has not been tested.
- The project is accessible at `/mnt/e/Cursor/Malaria Predection`. The Ubuntu filesystem has about 915 GB available, and `/mnt/e` has about 2.1 TB available.

The GPU is visible to WSL2. Phase 3 installed TensorFlow in WSL2 and confirmed that TensorFlow can run an operation on the RTX 3060.

## Phase 3: split review, WSL2 environment, and augmentation

Status: completed on 20 December 2026. Model training has not started.

- Reviewed the saved splits independently. All 27,558 PNG paths appear exactly once. Every canonical patient group belongs to one split. The documented algorithm with seed 42 reproduces the saved membership. Report: `outputs/audit/split_review.md`.
- The local search evaluated candidate moves and swaps of whole groups to reduce squared deviation from the 70/15/15 targets for total images, uninfected images, parasitized images, and group count. There were 19,864 objective evaluations. Model performance and image pixels were not used.
- The uninfected-only groups are distributed as 17 in training, 16 in validation, and 17 in test. Parasitized images in validation and test are concentrated in a few groups. The saved splits were left unchanged. A predeclared alternative is proposed in the review.
- Created the WSL2 environment `/home/elzok/.venvs/malaria-prediction-tf` with Python 3.12.3 and TensorFlow 2.22.0. TensorFlow listed the NVIDIA GeForce RTX 3060, and a matrix multiplication ran on the GPU. Details: `docs/ENVIRONMENT.md` and `outputs/audit/gpu_verification.md`.
- Registered the Jupyter kernel `Python (Malaria Prediction TF - WSL2)`.
- Added training-only augmentation examples to section 8 of the notebook. Baseline: horizontal and vertical flips, and rotation within ±15°. Optional zoom up to 10% and translation up to 5% are shown and disabled in the baseline.
- The 15 unit tests passed in WSL. The notebook executed with the WSL kernel without errors.

## Phase 4: frozen group-quota split and baseline training

Status: completed on 21 December 2026. Final test evaluation is recorded above.

- Adopted the group-quota alternative proposed by the phase 3 review, with seed 42. Both-class groups: 105 training, 23 validation, 22 test. Uninfected-only groups: 35 training, 8 validation, 7 test.
- Actual split: training 19,290 images and 140 groups; validation 4,134 images and 31 groups; test 4,134 images and 29 groups. Each split has 50% uninfected and 50% parasitized images.
- Archived the previous split in `data/splits/archive/phase2_patient_aware_split/`.
- Independent verification passed: `outputs/audit/phase4_split_verification.md`.
- **The final test split is frozen before model training.**
- Trained a custom CNN, MobileNetV2 with a frozen ImageNet base, and ResNet50 with a frozen ImageNet base on the RTX 3060.
- Validation accuracy at threshold 0.5: custom CNN 95.98%, MobileNetV2 94.46%, ResNet50 94.03%.
- Details and output locations: `docs/TRAINING.md`.

## Phase 5: validation experiments and candidate recommendation

Status: completed on 21 December 2026. Final test evaluation is recorded above.

- The frozen split hashes matched Phase 4. Independent verification, leakage checks, and mapping coverage passed. The development pipeline refused the test split.
- MobileNetV2 reload checks found small score differences. Fresh GPU processes changed up to three validation class decisions for images with scores close to 0.5. All correct-preprocessing comparisons stayed within an absolute score tolerance of 0.01.
- Validation predictions were analyzed by patient group for the baselines and the Phase 5 experiments.
- The experiment plan was saved before training in `outputs/experiments/phase5/experiment_plan.json`.
- Validation accuracy at threshold 0.5: MobileNetV2 fine-tuned 95.86%, ResNet50 fine-tuned 96.40%, custom CNN without augmentation 95.91%.
- Recommended candidate: Phase 4 custom CNN baseline, with proposed threshold 0.35. Fine-tuned ResNet50 is the alternative with higher validation accuracy and F1.
- The held-out test set has now been evaluated as recorded above.
- Details: `docs/TRAINING.md`.

## Model training and remaining notebook work

Baseline training is complete. Final model selection and test evaluation are recorded above.

The main notebook is `notebooks/malaria_project.ipynb`. It already includes these visualizations:

1. Class counts.
2. Images per canonical patient group.
3. Image widths and heights.
4. Distribution of image widths.
5. Sample images from the training split.
6. Split composition and target versus actual proportions.
7. Patient groups per split.

Augmentation examples are included in section 8 and use training images only.

## Model training and experiments

Baseline experiments are complete and recorded in `outputs/experiments/`. Phase 5 fine-tuning and augmentation experiments are recorded in `outputs/experiments/phase5/`. Final test evaluation is recorded above.

Train and compare three architectures:

1. Custom CNN.
2. MobileNetV2 with transfer learning.
3. ResNet50 with transfer learning.

Record hyperparameters, training settings, and validation results for each experiment. Apply augmentation only to training data. Select the final model from validation results, then evaluate it once on the held-out test set.

Report multiple metrics. Do not report a result until it has been measured.

Environment note: TensorFlow 2.21.0 is installed for Python 3.10.11 on Windows, and TensorFlow reported that GPU support is unavailable on native Windows for TensorFlow 2.11 and later. The machine has an NVIDIA GeForce RTX 3060 with 12 GB of memory. Training uses the WSL2 TensorFlow environment, which can use that GPU. See `docs/ENVIRONMENT.md`.

## Final model

Pending. The candidate recommended from validation data is the Phase 4 custom CNN baseline, with proposed threshold 0.35. It has not been evaluated on the test set.

Save the selected model under `model/`. Record its architecture, input size, preprocessing, class mapping, and measured test metrics.

## Website

Pending.

Build the website with:

- React and Vite
- Tailwind CSS and custom styling
- Motion for React
- Flask backend API
- TensorFlow/Keras inference

Planned content is described in [docs/WEBSITE.md](docs/WEBSITE.md).

## Repository, deployment, and video

Pending.

- Create the GitHub repository and documentation.
- Deploy with Docker and Dokploy.
- Serve the React production build from the Python application on the same domain where practical.
- Load only the final selected model in the deployed application.
- Exclude the full dataset from the Docker image and the GitHub repository.
- Record the final video.
- The README acknowledges Epsilon AI and links to the Epsilon AI website, https://epsilonaiglobal.com.

Deployment plan: [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

## Leakage prevention

The saved splits assign canonical patient groups as whole units. The leakage checks confirm that no canonical patient group appears in more than one split.

The 50 uninfected-only mapping keys have no patient token and are grouped by their full mapping keys. Patient independence is supported by the official mapping groups, with that limitation recorded in [docs/DATASET.md](docs/DATASET.md).

A mapping key is the identifier on a row of an official mapping file. A canonical patient group is the project identifier that combines mapping keys belonging to the same patient. An image-level split assigns individual images and can separate one patient's images. A patient-aware split assigns whole patient groups.
