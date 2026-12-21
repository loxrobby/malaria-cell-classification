# Data Preparation

Status: **the dataset audit and patient-aware splits are complete**. The phase 3 split review is complete. In phase 4, the group-quota alternative proposed by that review was adopted and frozen before model training. The model pipelines use 224 × 224 RGB images.

## Inputs

Read-only images:

- `data/raw/cell_images/Parasitized`: label `1`
- `data/raw/cell_images/Uninfected`: label `0`

Official mappings:

- `data/metadata/patient_mappings/patientid_cellmapping_parasitized.csv`
- `data/metadata/patient_mappings/patientid_cellmapping_uninfected.csv`

Paths in the code and output files are relative to the project root.

## Reproducing the audit and splits

From the project root:

```text
python src/prepare_dataset.py
python -m unittest discover -s tests -v
```

`src/malaria_data.py` contains the parsing, grouping, duplicate checks, split assignment, and leakage checks. `src/prepare_dataset.py` runs the workflow and writes the reports.

If `data/splits/train.csv`, `data/splits/validation.csv`, and `data/splits/test.csv` already exist, the command loads and checks them. It replaces them only when run with `--overwrite-splits`.

The main notebook, `notebooks/malaria_project.ipynb`, explains the workflow and loads the saved splits.

## Terminology

| Term | Meaning |
| --- | --- |
| Mapping key | Identifier at the start of a row in an official mapping CSV. One row lists all cell filenames assigned to that key. |
| Canonical patient group | Identifier used to keep one patient's images together. Keys with the same patient token share a canonical group. |
| Image-level split | Assigns images individually. Images from one patient can land in different splits. |
| Patient-aware split | Assigns each canonical patient group as a whole, so all its images from both classes stay in one split. |

## Manifest

`data/metadata/dataset_manifest.csv` has 27,558 rows, one for every PNG image. Every row has mapping status `mapped_exactly_once`.

The two `Thumbs.db` files are listed in `outputs/audit/inventory.json` as non-image files. They are not included in the manifest.

## Patient grouping

- Mapping keys containing a patient token `P<number>` use canonical IDs `P001` to `P150`.
- `C47P8thinOriginalOlympusCX21` and `C47P8thin_Original_Motic` are both assigned to `P008`, following the NLM note that patient ID “C47P8thinOriginal” was read with two microscope models.
- The 50 uninfected-only mapping keys without a patient token use `UKEY_<mapping key>`.

There are 201 distinct original mapping keys and 200 canonical patient groups. Details are in [DATASET.md](DATASET.md).

## Splits

| File | Purpose |
| --- | --- |
| `data/splits/train.csv` | Training images |
| `data/splits/validation.csv` | Validation images |
| `data/splits/test.csv` | Test images, reserved for final evaluation |
| `data/splits/split_summary.md` | Split summary report |
| `data/splits/split_summary.json` | Split summary and method |

### Method

The current split uses the rule `stratum_group_quotas`, the alternative proposed in the phase 3 review. It was adopted in phase 4 before any model was trained. The choice was based on group composition. Model performance was not used.

**The final test split is frozen before model training.**

- Seed: `42`.
- Target proportions: 70% training, 15% validation, 15% test.
- Unit of assignment: the canonical patient group. All images of a group, across both classes, receive the same split.
- Strata: groups containing both classes, and groups containing only uninfected images.
- Each stratum receives group-count quotas by the largest-remainder rule applied to 70/15/15. Equal fractional remainders are resolved in the order training, validation, test.
- Within each stratum, group IDs are sorted, shuffled with a seed derived from 42, and ordered from largest to smallest by image count. The shuffle seeds are 1042 for both-class groups and 2042 for uninfected-only groups.
- Each group is placed in the split with the lowest objective among the splits whose quota for that stratum is not full.
- The objective is the sum of squared relative deviations from the 70/15/15 targets for total images, uninfected images, parasitized images, and number of groups, plus the squared relative deviations of each stratum's group counts from its quotas.
- A deterministic local search swaps two groups from the same stratum that are in different splits when that lowers the objective. These swaps preserve the quotas. Single-group moves are not used.
- If an exact duplicate connected different patient groups, those groups would be combined into one assignment unit. No such duplicate was found.
- Individual images are not moved or sampled to force balance.

| Stratum | Training quota | Validation quota | Test quota |
| --- | ---: | ---: | ---: |
| Groups with both classes | 105 | 23 | 22 |
| Uninfected-only groups | 35 | 8 | 7 |

The implementation is `assign_split_units_with_quotas` in `src/malaria_data.py`. It matches `proposed_alternative` in `src/review_splits.py`.

The previous phase 2 split files and summaries are archived in `data/splits/archive/phase2_patient_aware_split/`. The phase 3 review and leakage reports are archived in `outputs/audit/archive/phase3/`.

### Results

| Split | Images | Actual proportion | Target proportion | Patient groups | Mapping keys | Uninfected | Parasitized | Groups with both classes | Uninfected-only groups |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Training | 19,290 | 70.00% | 70% | 140 | 140 | 9,645 (50.00%) | 9,645 (50.00%) | 105 | 35 |
| Validation | 4,134 | 15.00% | 15% | 31 | 31 | 2,067 (50.00%) | 2,067 (50.00%) | 23 | 8 |
| Test | 4,134 | 15.00% | 15% | 29 | 30 | 2,067 (50.00%) | 2,067 (50.00%) | 22 | 7 |
| Total | 27,558 | 100% | 100% | 200 | 201 | 13,779 | 13,779 | 150 | 50 |

Compromise: validation has 31 patient groups and test has 29, because each stratum follows its own quota.

Both P8 microscope keys, `C47P8thinOriginalOlympusCX21` and `C47P8thin_Original_Motic`, belong to `P008`. All 144 images of `P008` are in the test split. Test therefore has 30 mapping keys and 29 canonical groups.

98 of the 200 groups are assigned to a different split from the archived phase 2 split.

### Frozen split SHA-256

- `data/splits/train.csv`: `e64f1ae3e92a25a16c34c11bc8c9532874a4a9599568cade99ca87be4d89aae4`
- `data/splits/validation.csv`: `bb01f7f73cd1b6cd9c8a1e22b21e400e41eba7422046f474d80396eec8def8f1`
- `data/splits/test.csv`: `9e307a1ba6837faca5f784cda832e605dd43310ed9009dcc7f3689988cc7a704`

Archived phase 2 split SHA-256:

- `data/splits/archive/phase2_patient_aware_split/train.csv`: `f93805f945d248ce3ec396cfd67f3d51adf24b6a5c6db625a08c7ce6c216b443`
- `data/splits/archive/phase2_patient_aware_split/validation.csv`: `20923c68e95eab780ba78dce91f680db50dd01aceb0b2ab1eb188f5c64bcab48`
- `data/splits/archive/phase2_patient_aware_split/test.csv`: `018d8691a627b9bac8e18c3cb0806ea76bb4fdd10cba943d9df3622272eb7f0c`

Independent verification of the frozen split is in `outputs/audit/phase4_split_verification.md`. It can be rerun with `python src/verify_frozen_split.py`.

## Leakage checks

Results are saved in `outputs/audit/leakage_checks.json` and `outputs/audit/leakage_checks.md`.

| Check | Result |
| --- | --- |
| Same image path in multiple splits | Passed. Paths in more than one split: 0. Paths repeated within a split: 0. |
| Same canonical patient group in multiple splits | Passed. Pairwise overlaps: 0, 0, and 0. |
| Same original mapping key in multiple splits | Passed. Pairwise overlaps: 0, 0, and 0. |
| Same exact duplicate group in multiple splits | Passed. Byte-identical duplicate groups: 0. Decoded-pixel duplicate groups: 0. |
| Image missing from the assigned dataset | Passed. Manifest images: 27,558. Assigned images: 27,558. Missing: 0. |
| Class label inconsistent with the label mapping | Passed. Inconsistent rows: 0. |
| Class absent from a split | Passed. Both classes are present in all three splits. |
| Same source image in multiple splits | Passed. Pairwise overlaps: 0, 0, and 0. |
| Split paths exist and are project-relative | Passed. Problems: 0. |

The source-image check uses the part of each filename before `_cell_<number>.png`, which names the microscope image from which the cell was cropped.

`tests/test_leakage_checks.py` checks the saved splits and confirms that the checks fail when an overlap, a missing image, an inconsistent label, or a missing class is introduced into an in-memory copy. It also confirms that regenerating the group-quota assignment with seed 42 reproduces the saved split membership, that the saved splits meet the stratum quotas, and that the archived phase 2 split matches the previous algorithm.

`tests/test_data_pipeline.py` checks pipeline shapes, label mapping, pixel ranges, training-only augmentation, validation ordering, model-specific preprocessing, refusal to load the test split during development, frozen transfer-learning bases, and loading a saved model with its preprocessing.

## Phase 3 split review

The phase 3 report describes the earlier split. That split is archived in `data/splits/archive/phase2_patient_aware_split/`. Phase 4 replaced it with the proposed group-quota alternative described above.

The review is saved in `outputs/audit/split_review.md` and `outputs/audit/split_review.json`. It can be rerun with:

```text
python src/review_splits.py
```

Findings:

- All 27,558 PNG files on disk appear exactly once across the three split files.
- Split rows match the manifest, and the recorded SHA-256 of each assigned image matches the current file.
- All 200 canonical patient groups belong to exactly one split across both labels.
- All 201 original mapping keys and all 1,408 source microscope images stay within one split.
- Both P8 microscope keys belong to `P008`, and all 144 images of `P008` are in training.
- Regenerating the assignment with seed 42 reproduced every saved row and its order.
- The algorithm uses class labels to balance class counts and group composition strata. It does not use image pixels or model performance.
- The objective is the sum of squared relative deviations from the 70/15/15 targets for total images, uninfected images, parasitized images, and number of groups.
- Greedy placement evaluated 600 candidates. Local search evaluated 825 moves and 18,439 swaps. Total objective evaluations: 19,864.
- The greedy result was uneven. Local search changed the assignment of 65 groups and produced the saved counts.

The exact image balance is the result of moving whole groups. No individual image was reassigned, copied, or omitted.

### Group composition limitation

| Split | Uninfected-only groups | Share of groups that are uninfected-only | Share of uninfected images from uninfected-only groups | Largest group's share of parasitized images | Top 3 groups' share of parasitized images |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training | 17 | 12.14% | 11.96% | 5.95% | 17.46% |
| Validation | 16 | 53.33% | 53.31% | 30.62% | 66.28% |
| Test | 17 | 56.67% | 56.07% | 29.80% | 67.30% |

The objective balances the total number of groups, but it does not balance uninfected-only groups separately. Validation and test therefore contain a larger share of uninfected images from uninfected-only groups, and their parasitized images come from fewer patient groups.

This is a composition limitation of the phase 2 split. It is not leakage between splits. Phase 4 replaced that split with the group-quota alternative.

A proposed alternative assigns quotas to each stratum: both-class groups 105 / 23 / 22, and uninfected-only groups 35 / 8 / 7, for training / validation / test. Phase 4 adopted this alternative before training.

The adopted split distributes uninfected-only groups as 35, 8, and 7. Parasitized images remain concentrated in large groups:

| Split | Groups containing parasitized images | Largest parasitized group | Share of parasitized images from that group | Share from the three largest groups | Share of uninfected images from uninfected-only groups |
| --- | ---: | --- | ---: | ---: | ---: |
| Training | 105 | `P029` | 6.56% | 18.36% | 24.92% |
| Validation | 23 | `P020` | 24.53% | 53.12% | 25.88% |
| Test | 22 | `P004` | 29.80% | 61.78% | 23.03% |

## Preprocessing

The phase 3 demonstration pipeline in `src/preprocessing.py` resizes images to 128 × 128 and scales pixel values from 0–255 to 0–1. Those figures show augmentation.

The model pipeline in `src/data_pipeline.py` uses the following stages:

1. Read each PNG and decode it as RGB.
2. Resize it to 224 × 224 with bilinear interpolation. The result is float32 with values from 0 to 255. Resizing a non-square image to a square changes its aspect ratio.
3. Training only: apply random horizontal and vertical flips and random rotation from −15° to +15°, with black fill. Augmentation is called with `training=True`.
4. Apply the model-specific preprocessing once, inside the model, as its first layer.

| Model | Preprocessing inside the model | Output range |
| --- | --- | --- |
| Custom CNN | `Rescaling(1/255)` | 0 to 1 |
| MobileNetV2 | Keras MobileNetV2 preprocessing, `x / 127.5 - 1` | −1 to 1 |
| ResNet50 | Keras ResNet50 preprocessing: RGB to BGR, then subtract ImageNet means `[103.939, 116.779, 123.68]` | Mean-centered BGR |

The pipeline does not scale pixels before they reach the model, so model preprocessing is not applied twice. Because preprocessing is part of each saved model, notebook evaluation and later inference receive the same RGB input in the range 0 to 255.

Images are loaded in batches through `tf.data`. Decoded and resized images are cached on disk at `/home/elzok/.cache/malaria-prediction`, before augmentation. The cache location can be changed with `MALARIA_CACHE_DIR`.

Validation data is read in the order of `data/splits/validation.csv` and is not shuffled. Training data is shuffled with seed 42.

The development pipeline refuses to load the test split.

## Augmentation

Augmentation is applied **only to the training split**, on the fly. No augmented copies are saved in `data/raw/`, and augmented images are not added to the split files.

| Transformation | Setting | Baseline |
| --- | --- | --- |
| Horizontal flip | `RandomFlip("horizontal_and_vertical")` | Included |
| Vertical flip | `RandomFlip("horizontal_and_vertical")` | Included |
| Rotation | Random angle from −15° to +15°, Keras factor 15/360 | Included |
| Zoom | Up to 10% in or out | Optional, disabled |
| Translation | Up to 5% of height and width | Optional, disabled |

Rotation, zoom, and translation use constant black fill with value 0 and bilinear interpolation. The cell images have black corners, and constant fill keeps exposed border pixels black. Strong color changes, blur, and aggressive crops are not used.

These settings are a starting point. They are not clinically validated. Later comparisons will use validation data. Test performance will not be used to choose augmentation.

Validation, test, and website inference use deterministic resizing and scaling.

Keras behavior was checked with the installed versions. Calling the augmentation layers with `training=False`, or through `predict`, returned the input unchanged. Calling them directly without a `training` argument applied the random transformation. The project functions therefore apply augmentation only for the training split, and validation and inference call deterministic preprocessing directly.

Visual examples are in section 8 of `notebooks/malaria_project.ipynb` and in:

- `outputs/figures/augmentation_original_training_images.png`
- `outputs/figures/augmentation_individual_transformations.png`
- `outputs/figures/augmentation_random_baseline.png`
