## Phase 6 — recorded final evaluation

The custom CNN and threshold 0.35 were selected before the recorded final test run. Held-out test: 92.82% accuracy, 95.95% parasitized precision, 89.40% parasitized recall, 92.56% F1, ROC-AUC 0.9684; confusion matrix (actual rows, predicted columns) [[1989, 78], [219, 1848]]. Validation accuracy was 96.20%; the 96% test target was not met. The test covers 4,134 cell images in 29 mapping groups; groups are not guaranteed independent patients. This is educational research, not medical diagnosis.

The inference model is `model/final_model.keras` (1,081,161 bytes), with `model/model_metadata.json`. Decode RGB, resize to 224x224 with TensorFlow bilinear `antialias=False`, pass float32 0–255, and do not divide externally: model scaling is embedded. Use inference mode, no augmentation; score >= 0.35 means parasitized. The score is not clinically calibrated. See `outputs/experiments/phase6/` for selection, test, group, and reload records. Do not use the test results to retune.

# Project Explanation

## Purpose

“Malaria Cell Classification Using Deep Learning” is an educational project. It classifies an image of a single blood cell as uninfected (`0`) or parasitized (`1`).

The project demonstrates dataset inspection, leakage-aware splitting, training of three deep-learning architectures, evaluation, and deployment of a classifier in a website. It is not a clinical diagnostic system.

## Data

The local dataset contains 13,779 parasitized PNG images and 13,779 uninfected PNG images in:

- `data/raw/cell_images/Parasitized`
- `data/raw/cell_images/Uninfected`

The images come from the NLM malaria cell-image dataset. Source details, mapping provenance, and the audit are in [DATASET.md](DATASET.md).

The official mapping files are saved in `data/metadata/patient_mappings/`. Every local PNG image is listed exactly once in the mapping for its class.

## Patient grouping and leakage

### Simple definitions

- A **mapping key** is the name at the start of a row in the official mapping file. The row lists the cell images that belong to that key.
- A **canonical patient group** is the name this project uses for one patient. Mapping keys that refer to the same patient receive the same canonical group.
- An **image-level split** puts images into training, validation, and test sets one by one. Two images from the same patient can end up in different sets.
- A **patient-aware split** puts all images of one canonical patient group into the same set.

### Why it matters

Images from one patient can be similar because they share slide, staining, and imaging conditions. If images from the same patient appear in both training and test data, the test score can overestimate performance on new patients.

The uninfected class includes cells from slides of infected patients. All 151 parasitized mapping keys also appear in the uninfected mapping.

The two mapping keys `C47P8thinOriginalOlympusCX21` and `C47P8thin_Original_Motic` are combined into group `P008`, because the NLM describes patient ID “C47P8thinOriginal” as having slide images read with two microscope models.

There are 200 canonical patient groups. The saved split assigns each group to one of training, validation, or test. Leakage checks found no patient group, mapping key, image path, source image, or exact duplicate shared between splits.

The 50 uninfected-only mapping keys have no patient token. Each is treated as its own group based on its mapping key. The mapping files do not independently prove that these are separate people, so patient independence is described within the limits of the official mappings.

## Current splits

Phase 4 adopted the group-quota split proposed by the phase 3 review. The seed is 42.

| Split | Images | Patient groups | Uninfected | Parasitized | Both-class groups | Uninfected-only groups |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Training | 19,290 | 140 | 9,645 | 9,645 | 105 | 35 |
| Validation | 4,134 | 31 | 2,067 | 2,067 | 23 | 8 |
| Test | 4,134 | 29 | 2,067 | 2,067 | 22 | 7 |

**The final test split is frozen before model training.** Details are in [DATA_PREPARATION.md](DATA_PREPARATION.md) and `data/splits/split_summary.md`. Verification is in `outputs/audit/phase4_split_verification.md`. The earlier split is archived in `data/splits/archive/phase2_patient_aware_split/`.

## Augmentation

Training images can be changed on the fly with horizontal flips, vertical flips, and rotations within ±15°. Small zoom and translation are optional. Validation, test, and website inference use fixed preprocessing. These settings will be compared later using validation data.

## Baseline models

| Model | Approach | Validation accuracy | Status |
| --- | --- | ---: | --- |
| Custom CNN | Convolutional network designed for this project | 95.98% | Baseline trained |
| MobileNetV2 | Transfer learning from frozen ImageNet weights | 94.46% | Baseline trained |
| ResNet50 | Transfer learning from frozen ImageNet weights | 94.03% | Baseline trained |

These are validation results at threshold 0.5. Details are in [TRAINING.md](TRAINING.md).

## Phase 5 experiments

Phase 5 ran three experiments that were planned before training:

| Experiment | What changed | Validation accuracy at threshold 0.5 |
| --- | --- | ---: |
| A. MobileNetV2 partial fine-tuning | Started from the frozen MobileNetV2 checkpoint and allowed blocks 14–16 and the final convolution to change, with learning rate 0.00001 | 95.86% |
| B. ResNet50 partial fine-tuning | Started from the frozen ResNet50 checkpoint and allowed the conv5 stage to change, with learning rate 0.00001 | 96.40% |
| C. Custom CNN without augmentation | Trained the custom CNN without random flips or rotation | 95.91% |

Fine-tuning lets part of a pretrained network adjust to the cell images. BatchNormalization layers stayed frozen and used their stored statistics, so fine-tuning did not change those statistics.

The custom CNN baseline is recommended as the candidate for final evaluation, with a proposed threshold of 0.35. It has the highest parasitized recall at threshold 0.5 and the smallest checkpoint. Fine-tuned ResNet50 has higher validation accuracy and F1. The recommendation is based on validation data, and the final test evaluation is pending.

Reloading the MobileNetV2 baseline checkpoint sometimes changed the predicted class of up to three validation images. Those images had scores close to 0.5, and the score differences were small. Details are in [TRAINING.md](TRAINING.md).

Patient-group analysis showed that validation images are unevenly distributed across groups. The largest group contains 13.91% of validation images. Group-level summaries describe this validation split and are not independent clinical estimates.

## Evaluation

Planned metrics:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix
- ROC curve and AUC, if appropriate for the predicted scores

Model selection will use validation results. The test set will be used for final evaluation.

The accuracy goal is at least 96%. The highest baseline validation accuracy is 95.98%, from the custom CNN. The final test result is recorded above.

## Application

A React website with a Flask API will let a user upload a cell image and see the prediction from the final model. The site will also explain malaria, microscopy, the workflow, the dataset, and the limitations of educational use.

## Deliverables

| Deliverable | Status |
| --- | --- |
| Main notebook | Dataset audit, exploration, splits, leakage checks, augmentation, baseline training, validation comparison, and Phase 5 validation experiments included; final test evaluation recorded above |
| Dataset manifest and patient-aware splits | Created and frozen |
| Three trained architectures | Baseline models trained and compared on validation data; Phase 5 fine-tuning and augmentation experiments compared on validation data |
| Saved final model | Pending |
| Web application | Pending |
| GitHub repository | Pending |
| Final video | Pending |
| Epsilon AI acknowledgment | Included in the README, with a link to the Epsilon AI website: https://epsilonaiglobal.com |
