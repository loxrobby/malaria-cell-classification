# Dataset

## Source

The images are the NLM single-cell malaria dataset.

- Datasheet: https://lhncbc.nlm.nih.gov/LHC-research/LHC-projects/image-processing/malaria-datasheet.html
- Downloads page: https://lhncbc.nlm.nih.gov/LHC-downloads/downloads.html
- Single-cell image archive listed by the datasheet: https://data.lhncbc.nlm.nih.gov/public/Malaria/cell_images.zip

### Patient counts on the official pages

The [NLM downloads page](https://lhncbc.nlm.nih.gov/LHC-downloads/downloads.html) says the cell images were acquired from 150 *P. falciparum*-infected and 50 uninfected patients in Giemsa-stained thin blood smears collected and photographed at Chittagong Medical College Hospital, Bangladesh. It says the dataset contains 27,558 cell images with equal instances of parasitized and uninfected cells.

The [NLM datasheet](https://lhncbc.nlm.nih.gov/LHC-research/LHC-projects/image-processing/malaria-datasheet.html) describes the row “Thin Smears / Falciparum and uninfected patients” as “193 patients (148 infected + 45 uninfected patients)”. That row links to the full thin-smear image dataset, the single-cell dataset, and the patient mapping files.

The two pages report different numbers. They are recorded here as separate official descriptions. This project does not assume that both descriptions refer to the same dataset release, and it does not force them to match. The local files and the saved mapping files are audited directly.

## Local files

The raw data is read-only.

| Path | Contents |
| --- | --- |
| `data/raw/cell_images/Parasitized` | 13,779 PNG images and 1 hidden `Thumbs.db` |
| `data/raw/cell_images/Uninfected` | 13,779 PNG images and 1 hidden `Thumbs.db` |

Total PNG images: **27,558**.

No subfolders were found inside either class folder.

The two `Thumbs.db` files are hidden Windows thumbnail databases. They are reported as unexpected non-image files and are not processed as images. They remain unchanged.

| File | Size | SHA-256 |
| --- | ---: | --- |
| `data/raw/cell_images/Parasitized/Thumbs.db` | 9,425,408 bytes | `D18C8E683BC2E754EEB69F1615875399D1F660ADBC2ECF35CD7FF37D37B130F3` |
| `data/raw/cell_images/Uninfected/Thumbs.db` | 9,539,584 bytes | `D1D8C92F2E0D07371B13BC7D1A5518527816744B30B7CC853ABDE632BC394252` |

The inventory is saved in `outputs/audit/inventory.json`.

### Example filenames

Parasitized:

- `C100P61ThinF_IMG_20150918_144104_cell_162.png`
- `C100P61ThinF_IMG_20150918_144104_cell_163.png`
- `C100P61ThinF_IMG_20150918_144104_cell_164.png`
- `C99P60ThinF_IMG_20150918_142334_cell_5.png`

Uninfected:

- `C1_thinF_IMG_20150604_104722_cell_115.png`
- `C1_thinF_IMG_20150604_104722_cell_123.png`
- `C1_thinF_IMG_20150604_104722_cell_143.png`
- `C99P60ThinF_IMG_20150918_142128_cell_47.png`

### Image properties

All 27,558 PNG files could be opened and decoded. All are RGB.

| Class | Width range | Height range |
| --- | --- | --- |
| Parasitized | 46–394 px | 40–385 px |
| Uninfected | 49–247 px | 49–235 px |

Images have different sizes, so model inputs will need resizing. The input size has not been selected.

## Official patient-to-cell mapping files

### Provenance

The mapping links were taken from the NLM datasheet, which labels them “CSV files for Patient-ID to cell mappings”. Both files were downloaded on 20 December 2026 and saved in `data/metadata/patient_mappings/`.

| Saved file | Official source URL | Download time | Size | SHA-256 |
| --- | --- | --- | ---: | --- |
| `data/metadata/patient_mappings/patientid_cellmapping_parasitized.csv` | https://data.lhncbc.nlm.nih.gov/public/Malaria/patientid_cellmapping_parasitized.csv | 2026-12-20T18:54:04+02:00 | 761,124 bytes | `d0367e513397404e980baee2a641bce9ce329a22e62ea9007962dfca2f8418d3` |
| `data/metadata/patient_mappings/patientid_cellmapping_uninfected.csv` | https://data.lhncbc.nlm.nih.gov/public/Malaria/patientid_cellmapping_uninfected.csv | 2026-12-20T18:54:04+02:00 | 667,059 bytes | `a8577b21e7154724f4bbd18326218e2c63a99b22ab372b79a7530d36df6dab78` |

Both downloads returned HTTP 200. The server reported `Last-Modified: Wed, 28 Aug 2024 19:15:07 GMT` for both files. The hashes match the copies inspected in a temporary folder during phase 1.

Provenance is recorded in `data/metadata/patient_mappings/provenance.json`.

### Actual format

Both files are readable UTF-8 text with CRLF line endings and no byte-order mark. Neither file has a header row.

Each physical line is one mapping entry for one mapping key. A line is not one image. Its structure is:

```text
<mapping key>,['<filename>', '<filename>', ...]<optional trailing commas>
```

Example from the start of the parasitized file:

```text
C100P61ThinF,['C100P61ThinF_IMG_20150918_144104_cell_162.png', 'C100P61ThinF_IMG_20150918_144104_cell_163.png', ...]
```

The filename list is not enclosed in one quoted CSV field. A standard CSV reader splits the list at the commas between filenames. The project parser reads each line as text, uses the text before the first comma as the mapping key, and extracts the single-quoted filenames inside the square brackets.

| File | Rows | Mapping keys | Filename references |
| --- | ---: | ---: | ---: |
| Parasitized mapping | 151 | 151 | 13,779 |
| Uninfected mapping | 201 | 201 | 13,779 |

No parsing problems were found.

### Official description of the mappings

The NLM downloads page states:

- The patient ID is encoded in the cell name. Its example says that “P1” denotes the patient ID for `C33P1thinF_IMG_20150619_114756a_cell_179.png`.
- The parasitized mapping contains 151 patient-ID entries.
- The slide images for the parasitized patient ID “C47P8thinOriginal” are read from two different microscope models, Olympus and Motif. The filenames use the spelling `Motic`.
- The uninfected mapping contains 201 entries because normal cells from infected patients’ slides are also in the normal cell category, described there as 151 + 50 = 201.

### Mapping coverage

Results are saved in `outputs/audit/mapping_coverage.json`.

| Check | Parasitized | Uninfected |
| --- | ---: | ---: |
| Local PNG files | 13,779 | 13,779 |
| Local PNG files mapped exactly once | 13,779 | 13,779 |
| Local PNG files without a mapping | 0 | 0 |
| Mapped filenames missing from disk | 0 | 0 |
| Filenames listed more than once | 0 | 0 |
| Mapping keys repeated on multiple rows | 0 | 0 |
| Filenames whose prefix before `_IMG_` differs from the mapping key | 0 | 0 |

No filename is listed in both mapping files. There are no unresolved mapping entries.

## Dataset manifest

`data/metadata/dataset_manifest.csv` contains one row for each of the 27,558 PNG images.

| Column | Meaning |
| --- | --- |
| `relative_path` | Project-relative image path, using forward slashes |
| `filename` | Image filename |
| `class_name` | `Uninfected` or `Parasitized` |
| `label` | `0` for Uninfected, `1` for Parasitized |
| `mapping_key` | Original key from the official mapping row |
| `patient_group_id` | Canonical patient group |
| `mapping_status` | `mapped_exactly_once` for every image |
| `width`, `height` | Image dimensions in pixels |
| `color_mode` | Pillow color mode; `RGB` for every image |
| `file_size_bytes` | File size |
| `sha256` | SHA-256 of the file bytes |
| `decoded_pixel_sha256` | SHA-256 of the color mode, dimensions, and decoded pixels |
| `source_image_id` | Filename portion before `_cell_<number>.png` |

## Patient grouping

### Terms

- **Mapping key:** the identifier at the beginning of a row in an official mapping file, such as `C100P61ThinF`. It identifies the list of cell images on that row.
- **Canonical patient group:** the identifier this project uses to keep images that belong to the same patient together. It is derived from the mapping key.
- **Image-level split:** images are assigned to training, validation, or test one image at a time, without keeping a patient's images together. Images from the same patient can then occur in different splits.
- **Patient-aware split:** each canonical patient group is assigned as one unit to a single split. All of that group's images, from both classes, go to the same split.

### Canonicalization rule

The NLM statement that the patient ID is encoded as a `P` token was checked against all mapping keys.

- 151 distinct mapping keys contain a `P<number>` token. Each contains exactly one such token, and each matches `^C<number>` followed by an optional `A` or `B`, followed by `P<number>`.
- These keys use patient numbers P1 through P150.
- The canonical ID for such a key is the P number padded to three digits: `P001` through `P150`.
- The same mapping key receives the same canonical ID in both class files.
- 50 mapping keys contain no P token. They occur only in the uninfected mapping. Each keeps its full mapping key as its group, written as `UKEY_<mapping key>`, for example `UKEY_C1_thinF`.

### P8 microscope entries

`C47P8thinOriginalOlympusCX21` and `C47P8thin_Original_Motic` are merged into the canonical patient group **`P008`**.

Reason: the NLM downloads page states that the slide images for the parasitized patient ID “C47P8thinOriginal” are read from two different microscope models. Both keys contain patient token P8 and case number C47, and both appear in both class mappings.

| Mapping key | Parasitized images | Uninfected images |
| --- | ---: | ---: |
| `C47P8thinOriginalOlympusCX21` | 2 | 65 |
| `C47P8thin_Original_Motic` | 8 | 69 |
| Combined group `P008` | 10 | 134 |

All 144 images of `P008` are in the test split of the frozen phase 4 group-quota split. Both microscope keys remain together.

### Group counts and identifier checks

| Item | Count |
| --- | ---: |
| Distinct original mapping keys across both classes, before canonicalization | 201 |
| Canonical patient groups after canonicalization | 200 |
| Canonical groups containing both classes | 150 |
| Canonical groups containing only uninfected images | 50 |
| Canonical groups containing only parasitized images | 0 |

Checks for ambiguous or repeated identifiers:

- P8 is the only patient-token number shared by more than one mapping key.
- C47 is the only case number shared by more than one mapping key, and it belongs to the same two P8 keys.
- No case number is shared between a key with a P token and a key without one. Keys with a P token use case numbers C33–C189. Keys without a P token use C1–C7, C12, C13, and C201–C241.
- No mapping key has a canonical ID that differs between classes.
- No group other than `P008` contains more than one mapping key.
- All 151 parasitized mapping keys also occur in the uninfected mapping.

Group details are saved in:

- `data/metadata/patient_group_assignments.csv`: original mapping key to canonical group.
- `data/metadata/patient_groups.csv`: class composition of each canonical group.
- `outputs/audit/patient_grouping.json`: identifier checks.

### Remaining uncertainty

The grouping follows the official mapping keys and the NLM description of the patient token. The 50 uninfected-only keys have no patient token, so their separation relies on their distinct mapping keys. The mapping files do not independently demonstrate that those keys represent 50 different people, and they cannot exclude a relationship between groups that is not recorded in the files. Patient independence is supported by the verified mapping groups; it is not claimed to be proven beyond those records.

## Exact duplicates

Results are saved in `outputs/audit/duplicate_checks.json`. All 27,558 images were checked.

| Check | Method | Duplicate groups | Files in duplicate groups | Groups with conflicting labels | Groups crossing patient groups |
| --- | --- | ---: | ---: | ---: | ---: |
| Byte-identical files | SHA-256 of file bytes | 0 | 0 | 0 | 0 |
| Identical decoded images | SHA-256 of color mode, width, height, and decoded pixels | 0 | 0 | 0 | 0 |

Near-duplicate images, meaning visually similar images that are not identical, were not searched. That is a possible later investigation. Near-duplicate similarity is not used to delete images.

No image was excluded or altered.

## Split review

The phase 3 review of the earlier splits is in `outputs/audit/split_review.md`. It confirmed full coverage and separation of patient groups, and it documented the uneven distribution of uninfected-only groups across those splits.

Phase 4 adopted the group-quota alternative proposed by that review, before model training. The earlier split files are archived in `data/splits/archive/phase2_patient_aware_split/`. Independent verification of the frozen split is in `outputs/audit/phase4_split_verification.md`. All required coverage and leakage checks passed.

**The final test split is frozen before model training.**

The 50 uninfected-only mapping keys have no patient token. The mapping files do not independently establish that these keys represent 50 different people.
