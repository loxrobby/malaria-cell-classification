## Phase 6 — recorded final evaluation

The custom CNN and threshold 0.35 were selected before the recorded final test run. Held-out test: 92.82% accuracy, 95.95% parasitized precision, 89.40% parasitized recall, 92.56% F1, ROC-AUC 0.9684; confusion matrix (actual rows, predicted columns) [[1989, 78], [219, 1848]]. Validation accuracy was 96.20%; the 96% test target was not met. The test covers 4,134 cell images in 29 mapping groups; groups are not guaranteed independent patients. This is educational research, not medical diagnosis.

The inference model is `model/final_model.keras` (1,081,161 bytes), with `model/model_metadata.json`. Decode RGB, resize to 224x224 with TensorFlow bilinear `antialias=False`, pass float32 0–255, and do not divide externally: model scaling is embedded. Use inference mode, no augmentation; score >= 0.35 means parasitized. The score is not clinically calibrated. See `outputs/experiments/phase6/` for selection, test, group, and reload records. Do not use the test results to retune.

# Submission Checklist

Statuses reflect phase 5 on 21 December 2026.

## Notebook and analysis

- [x] Main notebook exists at `notebooks/malaria_project.ipynb`.
- [x] Clear explanations and useful code comments throughout the completed notebook sections. Final test evaluation is recorded above.
- [x] Dataset exploration.
- [x] At least five relevant visualizations.
- [x] Dataset audit recorded in the notebook.
- [x] Patient grouping and leakage checks recorded in the notebook.

## Data

- [x] Local dataset inspected: 13,779 parasitized and 13,779 uninfected PNG images.
- [x] Official patient mapping files located online and compared with local filenames.
- [x] Official mapping files stored in `data/metadata/patient_mappings/`.
- [x] Patient grouping rule applied, including merging the two P8 microscope entries into `P008`.
- [x] Training, validation, and test splits created by patient group.
- [x] Check that patient groups do not cross splits.
- [x] Check that exact duplicate groups do not cross splits.
- [x] Data augmentation defined for training data only. It has not yet been used in model training.
- [x] Augmentation demonstrated visually in the notebook with training images.
- [x] Raw dataset left unchanged during phases 1, 2, and 3.
- [x] Saved splits reviewed independently. Report: `outputs/audit/split_review.md`.
- [x] WSL2 TensorFlow environment created, and GPU execution verified on the RTX 3060.

## Models

- [x] Custom CNN trained and documented.
- [x] MobileNetV2 transfer-learning model trained and documented.
- [x] ResNet50 transfer-learning model trained and documented.
- [x] Group-quota split frozen before training and verified independently.
- [x] Training experiments and hyperparameter tuning documented. Phase 5 ran three predeclared experiments.
- [x] Evaluation with multiple metrics on validation data. Final test evaluation is recorded above.
- [x] Candidate recommended using validation results: Phase 4 custom CNN baseline, proposed threshold 0.35. Final test evaluation is recorded above.
- [ ] Final model evaluated on the test set.
- [ ] Final model saved in `model/`.
- [ ] Accuracy compared with the 96% goal using measured test results only. Highest validation accuracy at threshold 0.5 in Phase 5: 96.40% for fine-tuned ResNet50. Final test result: pending.

## Application and delivery

- [ ] Working web application with React, Vite, Tailwind CSS, Motion for React, and Flask.
- [ ] Hero section, malaria explanation, microscopy explanation, classifier, workflow, dataset and model information, results, and educational-use limitation.
- [ ] Responsive layout and reduced-motion support.
- [ ] Deployed application loads only the final selected model.
- [ ] Docker and Dokploy deployment.
- [ ] Full dataset excluded from the Docker image and GitHub repository.
- [ ] GitHub repository with documentation.
- [ ] Final video explaining the work.
- [x] Acknowledgment of Epsilon AI in the README, linking to the Epsilon AI website: https://epsilonaiglobal.com.

## Links to fill in

| Item | Value |
| --- | --- |
| GitHub repository | Pending |
| Deployed application | Pending |
| Final video | Pending |
| Epsilon AI website | https://epsilonaiglobal.com |
