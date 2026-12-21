<p align="center"><img src="assets/cellscope-logo.svg" alt="CellScope logo" width="420"></p>

<h1 align="center">A closer look at malaria, one cell at a time.</h1>

<p align="center"><strong>Created and developed by Youssef Hassan</strong><br>
A deep-learning research project and interactive web application for classifying individual microscopic blood-cell images.</p>

<p align="center"><a href="https://malaria.zokm.dev"><strong>Visit the project website → malaria.zokm.dev</strong></a> · <a href="notebooks/malaria_project.ipynb">Explore the notebook</a> · <a href="docs/DEPLOYMENT.md">Deployment guide</a></p>

![Animated illustration of the CellScope project workflow](assets/cellscope-workflow.gif)

> **Educational and research demonstration.** CellScope classifies individual cropped cell images similar to its dataset. It is not clinically validated and must not be used to diagnose malaria or make treatment decisions.

## The project

CellScope explores how convolutional neural networks can classify blood-cell images as **uninfected** or **parasitized**. The project follows the complete workflow: dataset auditing, patient-aware splitting, image preprocessing and augmentation, model training, evaluation, and deployment of the selected model in an interactive website.

- **Creator:** Youssef Hassan
- **Dataset:** [NIH/NLM malaria cell images](https://lhncbc.nlm.nih.gov/LHC-research/LHC-projects/image-processing/malaria-datasheet.html)
- **Models compared:** Custom CNN, MobileNetV2 and ResNet50
- **Application:** React + Vite frontend, Motion animations, Flask API and TensorFlow/Keras model
- **Deployment:** Docker, ready to connect to Dokploy
- **Acknowledgment:** [Epsilon AI](https://epsilonaiglobal.com)

## Data and methodology

The dataset contains **27,558** segmented cell images: 13,779 labeled uninfected and 13,779 labeled parasitized. Official patient-to-cell mappings were used to group images across both classes before splitting. The recorded split was:

| Split | Images | Mapping groups | Purpose |
| --- | ---: | ---: | --- |
| Training | 19,290 | 140 | Train the models |
| Validation | 4,134 | 31 | Compare experiments and select the model and threshold |
| Test | 4,134 | 29 | Evaluate the selected model |

The pipeline checks for overlap in image paths, canonical mapping groups, source microscope images, and exact duplicates. Some uninfected-only mapping keys cannot independently establish separate patient identities; the evaluation is therefore subject to that limitation. Near-duplicate images were not checked.

### Preprocessing and augmentation

Images are decoded as RGB and resized to **224 × 224** pixels. During training, the baseline augmentation uses random horizontal and vertical flips and rotation of approximately **−15° to +15°**, with black fill. Augmentation is applied on the fly to training data only. Validation, test and inference do not use random augmentation. The selected CNN scales pixel values internally; external inference inputs remain in the 0–255 range.

### Models and experiments

Three architectures were compared using the same validation split. The transfer-learning models were also partially fine-tuned. The table shows **validation accuracy at threshold 0.5**; these are not final test scores.

| Architecture | Approach | Validation accuracy |
| --- | --- | ---: |
| Custom CNN | Built from scratch with augmentation | 95.98% |
| MobileNetV2 | Transfer learning, partially fine-tuned | 95.86% |
| ResNet50 | Transfer learning, partially fine-tuned | 96.40% |

The custom CNN was selected considering recall, its compact model size, and ease of explanation. Its decision threshold was selected as **0.35** using validation data, before the final test evaluation. At that threshold the model achieved **96.20% validation accuracy**.

## Final held-out test results

The fixed custom CNN and threshold of 0.35 were evaluated on 4,134 held-out cell images:

| Metric | Result |
| --- | ---: |
| Accuracy | **92.82%** |
| Precision, parasitized | 95.95% |
| Recall, parasitized | 89.40% |
| F1, parasitized | 92.56% |
| ROC-AUC | 0.9684 |

The confusion matrix, with actual classes in rows and predicted classes in columns, is `[[1989, 78], [219, 1848]]`. The 96% **test** accuracy goal was not reached. A few groups contribute many images, and these cell-level results do not establish performance on new patients or other laboratories.

## Website features

- Interactive single-cell PNG/JPEG upload with a preview and built-in dataset examples.
- A prediction and parasitized-class model score; the score is not a clinically calibrated probability.
- An explanation of malaria, patient-aware splitting, augmentation and model experiments.
- Responsive design, animated visual elements and reduced-motion support.
- Educational-use and dataset limitations displayed alongside the classifier.

## Project structure

```text
frontend/           React interface and favicon
backend/            Model inference
app.py              Flask web application
model/              Selected model and metadata
notebooks/          Main project notebook
data/metadata/      Dataset manifest and official patient mappings
data/splits/        Frozen train, validation and test split records
outputs/            Selected audit and evaluation results
src/                Data preparation and model training code
docs/               Dataset, training and deployment documentation
assets/             README logo and animated workflow
```

The raw dataset and intermediate training checkpoints are not stored in this repository. Download the dataset using [the dataset guide](docs/DATASET.md). Recreating all training experiments requires an appropriate environment and retraining the excluded checkpoints.

## Run locally

Build the website and run the backend separately:

```bash
cd frontend
npm ci
npm run build
cd ..
pip install -r requirements-app.txt
python app.py
```

Open `http://127.0.0.1:8000`. Use a Python 3.12 environment compatible with TensorFlow 2.22 and Keras 3.16. For Docker and Dokploy configuration, see [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md). The [training guide](docs/TRAINING.md) and [main notebook](notebooks/malaria_project.ipynb) contain the research workflow.

---

**Created and developed by Youssef Hassan** · [Epsilon AI](https://epsilonaiglobal.com) · [Dataset source](https://lhncbc.nlm.nih.gov/LHC-research/LHC-projects/image-processing/malaria-datasheet.html)
