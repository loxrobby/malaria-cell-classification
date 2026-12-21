# Split Summary

Patient-aware training, validation, and test splits for the malaria cell images.

**The final test split is frozen before model training.** It is reserved for the final evaluation after the model configuration and decision threshold are fixed.

## Split method

- Split rule: `stratum_group_quotas`
- Random seed: `42`
- Target proportions: train 70%, validation 15%, test 15%
- Method: Whole canonical patient groups are assigned to one split. Groups are separated into strata by class composition: groups with both classes, and groups with only uninfected images. Each stratum receives group-count quotas for training, validation, and test by the largest-remainder rule applied to the 70/15/15 targets. Ties in the fractional remainders are broken by the split order training, validation, test. Within each stratum, group IDs are sorted, shuffled with a seed derived from 42, and ordered from largest to smallest by image count. Each group is placed in the split with the lowest objective among the splits whose quota for that stratum is not yet full. The objective is the sum of squared relative deviations from the 70/15/15 targets for total images, uninfected images, parasitized images, and number of groups, plus the squared relative deviations of each stratum's group counts from its quotas. A deterministic local search then swaps two groups from the same stratum that are in different splits whenever that lowers the objective. Swaps within a stratum preserve the quotas. Moves of a single group between splits are not used, because they would change the quota counts. Exact-duplicate groups that connect different patient groups would be joined into one split unit before assignment. Model performance is not used.
- The choice of this rule is based on group composition, as proposed in the phase 3 review. Model performance was not used to choose or compare splits.
- The test split is reserved for final evaluation and is not used for tuning or model selection.
- The previous phase 2 split files and their summaries are archived in `data/splits/archive/phase2_patient_aware_split/`.

### Group-count quotas

| Stratum | Training quota | Validation quota | Test quota |
| --- | ---: | ---: | ---: |
| both_classes | 105 | 23 | 22 |
| uninfected_only | 35 | 8 | 7 |

Compromise: validation and test can have different total group counts, because each stratum follows its own quota. Individual images are not moved or sampled to force balance.

## Images, groups, and classes

| Split | Images | Target images | Target proportion | Actual proportion | Patient groups | Uninfected images | Uninfected % of split | Parasitized images | Parasitized % of split | Groups with both classes | Uninfected-only groups |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 19,290 | 19,290.6 | 70% | 70.00% | 140 | 9,645 | 50.00% | 9,645 | 50.00% | 105 | 35 |
| validation | 4,134 | 4,133.7 | 15% | 15.00% | 31 | 2,067 | 50.00% | 2,067 | 50.00% | 23 | 8 |
| test | 4,134 | 4,133.7 | 15% | 15.00% | 29 | 2,067 | 50.00% | 2,067 | 50.00% | 22 | 7 |
| total | 27,558 | | | | 200 | 13,779 | | 13,779 | | | |

Patient groups differ in size, so the actual image proportions can differ from 70/15/15.

## Mapping coverage

| Class | Mapping rows | Local PNG files | Local PNG files mapped exactly once | Local files without mapping | Mapped files missing from disk | Repeated mapping entries |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Parasitized | 151 | 13,779 | 13,779 | 0 | 0 | 0 |
| Uninfected | 201 | 13,779 | 13,779 | 0 | 0 | 0 |

## Grouping

- Distinct original mapping keys across both classes: 201
- Canonical patient groups: 200
- Canonical groups containing both classes: 150
- Canonical groups containing only uninfected images: 50
- P8 microscope keys `C47P8thinOriginalOlympusCX21` and `C47P8thin_Original_Motic` were merged into `P008`.

## Exact duplicates

- Byte-identical duplicate groups: 0
- Decoded-pixel-identical duplicate groups: 0
- Duplicate groups with conflicting labels: 0
- Duplicate groups crossing patient groups: 0

## Limitations

- Canonical groups follow the official mapping keys and the NLM description of the patient token. The 50 uninfected-only mapping keys have no `P<number>` token, so each is treated as its own group under its full mapping key. The mapping files do not independently prove that those 50 keys are 50 different people, or that no unlisted relationship exists between groups.
- The NLM downloads page and the NLM datasheet report different patient counts. They are recorded separately and are not forced to match.
- Near-duplicate images were not searched. That remains a possible later investigation.
- Leakage-check results are saved in `outputs/audit/leakage_checks.json` and `outputs/audit/leakage_checks.md`.

## Split file SHA-256

- `data/splits/train.csv`: `e64f1ae3e92a25a16c34c11bc8c9532874a4a9599568cade99ca87be4d89aae4`
- `data/splits/validation.csv`: `bb01f7f73cd1b6cd9c8a1e22b21e400e41eba7422046f474d80396eec8def8f1`
- `data/splits/test.csv`: `9e307a1ba6837faca5f784cda832e605dd43310ed9009dcc7f3689988cc7a704`
