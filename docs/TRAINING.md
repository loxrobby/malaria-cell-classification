## Phase 6 — recorded final evaluation

The custom CNN and threshold 0.35 were selected before the recorded final test run. Held-out test: 92.82% accuracy, 95.95% parasitized precision, 89.40% parasitized recall, 92.56% F1, ROC-AUC 0.9684; confusion matrix (actual rows, predicted columns) [[1989, 78], [219, 1848]]. Validation accuracy was 96.20%; the 96% test target was not met. The test covers 4,134 cell images in 29 mapping groups; groups are not guaranteed independent patients. This is educational research, not medical diagnosis.

The inference model is `model/final_model.keras` (1,081,161 bytes), with `model/model_metadata.json`. Decode RGB, resize to 224x224 with TensorFlow bilinear `antialias=False`, pass float32 0–255, and do not divide externally: model scaling is embedded. Use inference mode, no augmentation; score >= 0.35 means parasitized. The score is not clinically calibrated. See `outputs/experiments/phase6/` for selection, test, group, and reload records. Do not use the test results to retune.

# Baseline Training

Phase 4 trained three baseline architectures on the frozen group-quota split and compared them on the validation split. The test split was not used for model predictions or evaluation.

## Environment

Training runs in WSL2 Ubuntu with the project environment:

```bash
cd "/mnt/e/Cursor/Malaria Predection"
source /home/elzok/.venvs/malaria-prediction-tf/bin/activate
```

| Item | Recorded value |
| --- | --- |
| Python | 3.12.3 |
| Executable | `/home/elzok/.venvs/malaria-prediction-tf/bin/python` |
| TensorFlow | 2.22.0 |
| Keras | 3.16.0 |
| `nvidia-cublas-cu12` | 12.9.3.13 |
| `nvidia-cuda-runtime-cu12` | 12.9.79 |
| `nvidia-cudnn-cu12` | 9.29.0.40 |
| `nvidia-cuda-nvcc-cu12` | 12.9.86 |
| `nvidia-cuda-cupti-cu12` | 12.9.79 |
| GPU | NVIDIA GeForce RTX 3060, compute capability 8.6 |
| GPU memory before training | 12,288 MiB total, 1,038 MiB used, 11,073 MiB free |
| GPU memory growth | Enabled before GPU initialization |

TensorFlow placed the training operations on `/job:localhost/replica:0/task:0/device:GPU:0`. GPU memory use during training was about 5.2 GiB.

The notebook kernel **Python (Malaria Prediction TF - WSL2)** uses `/home/elzok/.venvs/malaria-prediction-tf/bin/python`. Open the project through **WSL: Connect to WSL** in Cursor and select that kernel. Instructions are in [ENVIRONMENT.md](ENVIRONMENT.md).

## Frozen split

| Split | Images | Uninfected | Parasitized | Patient groups | Both-class groups | Uninfected-only groups |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Training | 19,290 | 9,645 | 9,645 | 140 | 105 | 35 |
| Validation | 4,134 | 2,067 | 2,067 | 31 | 23 | 8 |
| Test | 4,134 | 2,067 | 2,067 | 29 | 22 | 7 |

| File | SHA-256 |
| --- | --- |
| `data/splits/train.csv` | `e64f1ae3e92a25a16c34c11bc8c9532874a4a9599568cade99ca87be4d89aae4` |
| `data/splits/validation.csv` | `bb01f7f73cd1b6cd9c8a1e22b21e400e41eba7422046f474d80396eec8def8f1` |
| `data/splits/test.csv` | `9e307a1ba6837faca5f784cda832e605dd43310ed9009dcc7f3689988cc7a704` |

**The final test split is frozen before model training.** Verification: `outputs/audit/phase4_split_verification.md`.

## Input pipeline

`src/data_pipeline.py` streams images in batches.

1. Decode the PNG as RGB.
2. Resize to 224 × 224 with bilinear interpolation, as float32 values from 0 to 255.
3. Training only: random horizontal and vertical flips, and random rotation from −15° to +15°, with black fill.
4. Each model applies its own preprocessing once, in its first layer.

| Model | Preprocessing |
| --- | --- |
| Custom CNN | Divide by 255, range 0 to 1 |
| MobileNetV2 | Keras MobileNetV2 preprocessing, `x / 127.5 - 1`, range −1 to 1 |
| ResNet50 | Keras ResNet50 preprocessing: RGB to BGR and subtraction of ImageNet means `[103.939, 116.779, 123.68]` |

Labels: `0 = Uninfected`, `1 = Parasitized`.

## Training settings

| Setting | Value |
| --- | --- |
| Input size | 224 × 224 × 3 |
| Batch size | 32 |
| Seed | 42 |
| Optimizer | Adam |
| Initial learning rate | 0.001 for all three models |
| Loss | Binary cross-entropy |
| Maximum epochs | 30 |
| Early stopping | Validation loss, patience 5, restore best weights |
| Checkpoint | Lowest validation loss, `save_best_only=True` |
| Learning-rate reduction | Validation loss, factor 0.5, patience 2, minimum 1e-6 |
| Decision threshold | 0.5 |
| MobileNetV2 and ResNet50 | ImageNet weights, `include_top=False`, base frozen, batch normalization in inference mode |

Seeds are fixed for Python, NumPy, and TensorFlow. GPU training can still differ slightly between runs and environments.

## Run training

```bash
cd "/mnt/e/Cursor/Malaria Predection"
source /home/elzok/.venvs/malaria-prediction-tf/bin/activate
python src/verify_frozen_split.py
python src/train_baselines.py
```

The models train one after another. Training stops if TensorFlow cannot see a GPU, or if the split files differ from the verified frozen split.

To train one model again:

```bash
python src/train_baselines.py --models custom_cnn --force
```

### Resume without retraining

`python src/train_baselines.py` loads a saved run when `outputs/experiments/<model>/result.json` and `outputs/checkpoints/<model>/best.keras` both exist. The notebook loads the saved histories, checkpoints, and validation scores, so executing it does not retrain completed models.

## Outputs

| Output | Location |
| --- | --- |
| Best checkpoint | `outputs/checkpoints/<model>/best.keras`, excluded from Git |
| Training history | `outputs/experiments/<model>/history.csv` and `history.json` |
| Run result and validation metrics | `outputs/experiments/<model>/result.json` |
| Validation scores | `outputs/experiments/<model>/validation_scores.npy` |
| Configuration, environment, and GPU | `outputs/experiments/experiment_config.json` |
| Comparison | `outputs/experiments/validation_comparison.csv` and `validation_comparison.json` |
| Training log | `outputs/experiments/training_run.log` |
| Image cache | `/home/elzok/.cache/malaria-prediction` |

The final deployment model has not been created.

To load the ResNet50 checkpoint, import `src/models.py` first. That import registers the custom `ResNet50Preprocess` layer:

```python
import sys
sys.path.insert(0, "src")
import models
import tensorflow as tf

model = tf.keras.models.load_model("outputs/checkpoints/resnet50/best.keras")
```

Reloading a checkpoint and predicting on validation images can produce scores that differ slightly from the scores saved after training, because GPU calculations can vary. During one notebook execution, the reloaded MobileNetV2 checkpoint classified 3 validation images differently at threshold 0.5, giving validation accuracy 94.39% instead of 94.46%. Later repeated evaluations matched the saved decisions. The reported comparison uses the scores saved after training, in `outputs/experiments/<model>/validation_scores.npy`. The notebook shows the difference observed when it reloads the checkpoints.

## Validation results

Metrics use the validation split and threshold 0.5. Precision, recall, and F1 refer to the parasitized class, label 1.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Epochs | Best epoch | Training time | Trainable parameters | Total parameters | Checkpoint size |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Custom CNN | 0.9598 | 0.9652 | 0.9540 | 0.9596 | 0.9907 | 24 | 19 | 17.4 min | 249,505 | 250,209 | 3,092,364 bytes (2.95 MiB) |
| MobileNetV2 | 0.9446 | 0.9623 | 0.9255 | 0.9435 | 0.9840 | 16 | 11 | 6.8 min | 1,281 | 2,259,265 | 9,644,186 bytes (9.20 MiB) |
| ResNet50 | 0.9403 | 0.9648 | 0.9139 | 0.9386 | 0.9852 | 13 | 8 | 11.8 min | 2,049 | 23,589,761 | 95,042,652 bytes (90.64 MiB) |

Confusion matrices, with rows as actual classes and columns as predictions, in the order Uninfected, Parasitized:

| Model | True uninfected, predicted uninfected | True uninfected, predicted parasitized | True parasitized, predicted uninfected | True parasitized, predicted parasitized |
| --- | ---: | ---: | ---: | ---: |
| Custom CNN | 1,996 | 71 | 95 | 1,972 |
| MobileNetV2 | 1,992 | 75 | 154 | 1,913 |
| ResNet50 | 1,998 | 69 | 178 | 1,889 |

The custom CNN has the highest validation accuracy, F1-score, recall, and ROC-AUC among these baselines. Its validation accuracy is 95.98%, which is below the 96% goal. This is a validation result, not a test result.

All three runs stopped through early stopping. Validation loss increased after each best epoch while training loss stayed similar or decreased, which is a mild sign of overfitting in the later epochs. The checkpoint keeps the epoch with the lowest validation loss.

Parasitized validation images are concentrated in a few patient groups. The largest group contributes 24.53% of validation parasitized images, and the three largest contribute 53.12%. This limits how much certainty can be attached to the validation scores.

The 50 uninfected-only mapping keys do not independently establish 50 different people.

## Next experiments, based on validation results

- Fine-tune the upper layers of MobileNetV2 and ResNet50 with a small learning rate, and compare with their frozen-base baselines on validation data.
- Compare a small set of decision thresholds on validation data before fixing the threshold.
- Review validation errors by patient group to see whether errors concentrate in particular groups.
- Compare augmentation settings on validation data.

The test set remains reserved until the final configuration and threshold are fixed.

## Phase 5: validation experiments and candidate recommendation

Phase 5 kept the frozen split and compared models on validation data only. No model was evaluated on the test set.

### Frozen split verification

The split hashes matched the Phase 4 hashes:

| File | SHA-256 |
| --- | --- |
| `data/splits/train.csv` | `e64f1ae3e92a25a16c34c11bc8c9532874a4a9599568cade99ca87be4d89aae4` |
| `data/splits/validation.csv` | `bb01f7f73cd1b6cd9c8a1e22b21e400e41eba7422046f474d80396eec8def8f1` |
| `data/splits/test.csv` | `9e307a1ba6837faca5f784cda832e605dd43310ed9009dcc7f3689988cc7a704` |

The independent verification, the existing leakage checks, and the mapping coverage checks passed. The development pipeline refused to load test rows and refused to build a test dataset.

### MobileNetV2 reload consistency

The investigation used `outputs/checkpoints/mobilenetv2/best.keras`, SHA-256 `2e9f6fde767d2201b803b5538aa625f1f7747d1bc1160c6ebcc06b9e3a705b6c`, and compared predictions with `outputs/experiments/mobilenetv2/validation_scores.npy`. Validation rows followed `validation.csv`. Validation images were not augmented. The loaded model contained the MobileNetV2 preprocessing layer, and its output matched Keras MobileNetV2 preprocessing.

| Comparison with saved scores | Maximum absolute score difference | Median absolute score difference | Changed classes at 0.5 | Validation accuracy |
| --- | ---: | ---: | ---: | ---: |
| Three predictions in the same process | 0.000838 | 0 | 0 | 94.46% |
| Second load in the same process | 0.000838 | 0 | 0 | 94.46% |
| Saved again and reloaded | 0.000838 | 0 | 0 | 94.46% |
| Direct call, `training=False` | 0.004700 | 0.000050 | 1 | 94.44% |
| Direct call, `training=True` | 0.004700 | 0.000050 | 1 | 94.44% |
| Fresh GPU process 1 | 0.003436 | 0.000039 | 0 | 94.46% |
| Fresh GPU process 2 | 0.007148 | 0.000059 | 3 | 94.39% |
| Fresh GPU process 3 | 0.005463 | 0.000042 | 3 | 94.39% |
| Fresh GPU process, batch size 1 | 0.004837 | 0.000053 | 0 | 94.46% |
| Fresh GPU process, batch size 64 | 0.004399 | 0.000041 | 1 | 94.44% |
| Fresh CPU processes 1 and 2 | 0.004259 | 0.000056 | 1 | 94.44% |
| Deliberately wrong preprocessing, input scaled to 0–1 | 0.970656 | 0.042415 | 618 | 82.17% |

The three images whose classes changed in fresh GPU processes 2 and 3 are parasitized. Their saved scores were 0.5048, 0.5015, and 0.5026. Two fresh CPU processes matched each other.

The score tolerance is 0.01. Every reload comparison with the correct preprocessing stayed within it. Wrong preprocessing exceeded it by a large margin and changed 618 decisions. The reload differences are therefore small numerical differences, and the changed decisions concern scores close to 0.5. Variation between fresh GPU processes is consistent with floating-point differences, but its exact source was not established.

Details: `outputs/experiments/phase5/reload_consistency/mobilenetv2_reload_consistency.json`. Automated check: `tests/test_reload_consistency.py`.

The first full test run failed in `test_incorrect_preprocessing_changes_scores_beyond_tolerance` because that check passed 128 validation images through the MobileNetV2 base in one call and ran out of GPU memory. The check was changed to process the same images in batches of 32. The seven reload consistency tests then passed. Log of the failed run: `outputs/tmp/phase5_tests.log`.

A later reload of all six checkpoints stayed within the tolerance of 0.01. In that check, the frozen MobileNetV2 baseline changed one class decision. The other five checkpoints changed none. Details: `outputs/experiments/phase5/reload_consistency/all_models_reload_check.json`.

### Patient-group validation analysis

Validation predictions were joined to `data/splits/validation.csv`. The validation split has 4,134 images and 31 patient groups: 23 groups contain both classes, and 8 contain only uninfected images. The largest group, `P020`, has 575 images, 13.91% of validation images. The largest three groups contain 31.45%, and the largest five contain 43.45%.

| Model | Pooled accuracy | Pooled parasitized recall | Unweighted mean of group accuracies | Mean group parasitized recall | Mean group uninfected specificity |
| --- | ---: | ---: | ---: | ---: | ---: |
| Custom CNN baseline | 95.98% | 95.40% | 96.12% | 92.99% | 96.58% |
| MobileNetV2, frozen base | 94.46% | 92.55% | 94.91% | 85.51% | 96.39% |
| ResNet50, frozen base | 94.03% | 91.39% | 94.94% | 88.12% | 96.67% |
| A. MobileNetV2 fine-tuned | 95.86% | 94.29% | 96.17% | 88.48% | 97.44% |
| B. ResNet50 fine-tuned | 96.40% | 94.34% | 96.88% | 90.27% | 98.45% |
| C. Custom CNN without augmentation | 95.91% | 95.16% | 96.12% | 92.75% | 96.67% |

Group parasitized recall is averaged over the 23 groups that contain parasitized images. It is not applicable to the 8 uninfected-only groups. The unweighted mean gives each group equal weight. The image-weighted mean of group accuracies equals pooled accuracy.

These summaries describe the validation groups. They are not independent clinical estimates. Groups with few images of a class have unstable rates. Per-group tables are in `outputs/experiments/phase5/group_analysis/`. Figures: `outputs/figures/phase5_group_sizes.png` and `outputs/figures/phase5_group_recall_specificity.png`.

### Predeclared experiments

The plan is `outputs/experiments/phase5/experiment_plan.json`, written before these experiments were trained.

| Setting | A. MobileNetV2 fine-tuning | B. ResNet50 fine-tuning | C. Custom CNN without augmentation |
| --- | --- | --- | --- |
| Starting point | `outputs/checkpoints/mobilenetv2/best.keras` | `outputs/checkpoints/resnet50/best.keras` | Random initialization |
| Unfrozen portion | Base layers from `block_14_expand`, index 125, through `out_relu`: blocks 14–16 and `Conv_1`, excluding BatchNormalization | Conv5 stage, from `conv5_block1_1_conv`, index 143, through `conv5_block3_out`, excluding BatchNormalization | All custom CNN layers |
| BatchNormalization | All BatchNormalization layers frozen; base called with `training=False`; moving statistics unchanged | All BatchNormalization layers frozen; base called with `training=False`; moving statistics unchanged | Custom CNN BatchNormalization follows its baseline behavior |
| Preprocessing | MobileNetV2: `x / 127.5 - 1` | ResNet50: RGB to BGR and ImageNet mean subtraction | Divide by 255 |
| Augmentation | Baseline flips and rotation, training only | Baseline flips and rotation, training only | None |
| Learning rate | 0.00001 | 0.00001 | 0.001 |
| Batch size | 32 | 32 | 32 |
| Maximum epochs | 30 | 30 | 30 |
| Stopping rule | Validation loss, patience 5 | Validation loss, patience 5 | Validation loss, patience 5 |
| Checkpoint selection | Lowest validation loss | Lowest validation loss | Lowest validation loss |
| Seed | 42 | 42 | 42 |
| Epochs completed | 15 | 10 | 15 |
| Best epoch | 10 | 5 | 10 |
| Training time | 7.2 min | 9.9 min | 10.6 min |
| Trainable parameters | 1,512,001 | 14,955,521 | 249,505 |
| Checkpoint size | 21,731,434 bytes (20.72 MiB) | 214,678,648 bytes (204.73 MiB) | 3,092,365 bytes (2.95 MiB) |

Each fine-tuning model was compiled again after its trainable layers changed. Fine-tuned checkpoint files include optimizer state. The model weights occupy about 8.62 MiB for MobileNetV2 and about 89.99 MiB for ResNet50.

During the first epoch of ResNet50 fine-tuning, TensorFlow logged a GPU memory allocation warning. The epoch completed and training continued. No experiment was retried.

### Phase 5 validation results at threshold 0.5

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | TN | FP | FN | TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Custom CNN baseline | 95.98% | 96.52% | 95.40% | 95.96% | 0.9907 | 1,996 | 71 | 95 | 1,972 |
| MobileNetV2, frozen base | 94.46% | 96.23% | 92.55% | 94.35% | 0.9840 | 1,992 | 75 | 154 | 1,913 |
| ResNet50, frozen base | 94.03% | 96.48% | 91.39% | 93.86% | 0.9852 | 1,998 | 69 | 178 | 1,889 |
| A. MobileNetV2 fine-tuned | 95.86% | 97.35% | 94.29% | 95.80% | 0.9907 | 2,014 | 53 | 118 | 1,949 |
| B. ResNet50 fine-tuned | 96.40% | 98.39% | 94.34% | 96.32% | 0.9933 | 2,035 | 32 | 117 | 1,950 |
| C. Custom CNN without augmentation | 95.91% | 96.61% | 95.16% | 95.88% | 0.9881 | 1,998 | 69 | 100 | 1,967 |

Removing augmentation from the custom CNN gave validation accuracy close to the augmented baseline, with slightly lower recall and ROC-AUC. Validation accuracy fell to 50.92% at epoch 3 of that run before recovering.

Comparison files: `outputs/experiments/phase5/validation_comparison.csv` and `validation_comparison.json`. Training curves: `outputs/figures/phase5_training_curves.png`.

### Threshold analysis

Validation thresholds from 0.30 to 0.70, in steps of 0.05, were compared. The selection rule was recorded before the analysis: keep 0.5 unless another listed threshold has higher parasitized recall and validation F1 at least as high as at 0.5. Among eligible thresholds, choose the highest F1, and if tied, the threshold closest to 0.5.

| Model | Proposed threshold | Accuracy | Precision | Recall | F1 | False positives | False negatives |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Custom CNN baseline | 0.35 | 96.20% | 95.69% | 96.76% | 96.22% | 90 | 67 |
| MobileNetV2, frozen base | 0.35 | 94.53% | 94.23% | 94.87% | 94.55% | 120 | 106 |
| ResNet50, frozen base | 0.30 | 94.56% | 94.62% | 94.48% | 94.55% | 111 | 114 |
| A. MobileNetV2 fine-tuned | 0.35 | 96.15% | 96.54% | 95.74% | 96.14% | 71 | 88 |
| B. ResNet50 fine-tuned | 0.30 | 96.71% | 97.63% | 95.74% | 96.68% | 48 | 88 |
| C. Custom CNN without augmentation | 0.30 | 96.18% | 95.82% | 96.57% | 96.19% | 87 | 71 |

The default comparison threshold remains 0.5. Threshold selection on validation data can overfit the validation set. Full table: `outputs/experiments/phase5/threshold_analysis.csv`. Figure: `outputs/figures/phase5_threshold_analysis.png`.

### Recommended candidate

The recommended candidate is the **Phase 4 custom CNN baseline**, `outputs/checkpoints/custom_cnn/best.keras`, with proposed threshold **0.35**.

At threshold 0.5 it has the highest parasitized recall among the six models, 95.40%, and 95 missed parasitized validation images. It has the smallest checkpoint, 2.95 MiB, and a simple architecture. Its reloaded validation decisions matched the saved decisions.

Fine-tuned ResNet50 has higher validation accuracy, 96.40%, F1, 96.32%, and ROC-AUC, 0.9933, at threshold 0.5. It has lower parasitized recall, 94.34%, and a checkpoint of 204.73 MiB. It is the alternative if accuracy and F1 are prioritized over recall, size, and simplicity.

This recommendation uses validation data. It does not state a test accuracy. The final test evaluation is recorded above. Record: `outputs/experiments/phase5/candidate_recommendation.json`.

The test set remains reserved until the final configuration and threshold are fixed.
