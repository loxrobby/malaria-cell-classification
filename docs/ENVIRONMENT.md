# WSL2 Environment

The TensorFlow environment for this project is in WSL2 Ubuntu. It is separate from the Windows Python installation.

## Installed environment

| Item | Value |
| --- | --- |
| Distribution | Ubuntu 24.04.3 LTS on WSL2 |
| Python | 3.12.3 |
| Virtual environment | `/home/elzok/.venvs/malaria-prediction-tf` |
| TensorFlow | 2.22.0, installed as `tensorflow[and-cuda]` |
| Keras | 3.16.0 |
| NumPy | 2.5.5 |
| pandas | 3.1.2 |
| Matplotlib | 3.11.2 |
| Pillow | 13.0.0 |
| ipykernel | 7.4.0 |
| nbformat | 5.11.1 |
| nbclient | 0.11.0 |
| Package list | `requirements-wsl.txt` |

The environment is on the Linux filesystem. It is not inside `data/raw/`.

The installation follows the official TensorFlow guide for Windows WSL2: https://www.tensorflow.org/install/pip. That guide uses `python3 -m pip install tensorflow[and-cuda]` and supports Python 3.12.

The NVIDIA packages required by TensorFlow are installed inside the virtual environment. The Windows GPU driver and the system CUDA installation were not modified.

## GPU verification

TensorFlow listed `/physical_device:GPU:0`, named **NVIDIA GeForce RTX 3060**, with compute capability 8.6.

A matrix multiplication ran on `/job:localhost/replica:0/task:0/device:GPU:0`. Details are in `outputs/audit/gpu_verification.md`.

## Open and activate the environment

Open Ubuntu from Windows PowerShell:

```text
wsl -d Ubuntu
```

In Ubuntu:

```bash
cd "/mnt/e/Cursor/Malaria Predection"
source /home/elzok/.venvs/malaria-prediction-tf/bin/activate
python --version
python -c "import tensorflow as tf; print(tf.__version__); print(tf.config.list_physical_devices('GPU'))"
```

The project and the dataset stay on the Windows drive. WSL sees that drive at `/mnt/e`. Project files use paths relative to the project root, so the same code works from Windows and from WSL.

Deactivate the environment with:

```bash
deactivate
```

## Recreate the environment

```bash
python3 -m venv /home/elzok/.venvs/malaria-prediction-tf
source /home/elzok/.venvs/malaria-prediction-tf/bin/activate
python -m pip install --upgrade pip
python -m pip install -r "/mnt/e/Cursor/Malaria Predection/requirements-wsl.txt"
python -m ipykernel install --user --name malaria-prediction-tf-wsl --display-name "Python (Malaria Prediction TF - WSL2)"
```

## Select the notebook kernel in Cursor

The registered kernel is named **Python (Malaria Prediction TF - WSL2)**. Its internal name is `malaria-prediction-tf-wsl`.

1. Open the project folder through the WSL connection in Cursor, so that Cursor uses the Ubuntu environment. The command palette entry is **WSL: Connect to WSL**, and the folder is `/mnt/e/Cursor/Malaria Predection`.
2. Open `notebooks/malaria_project.ipynb`.
3. Choose the kernel selector at the top right of the notebook.
4. Select **Python (Malaria Prediction TF - WSL2)**.
5. Run the notebook cells.

If Cursor is using Windows Python, this WSL kernel is not available in that session. The Windows installation has TensorFlow 2.21.0, and TensorFlow reports that GPU support is unavailable on native Windows for TensorFlow 2.11 and later. The augmentation cells can run there on the CPU, but the GPU check reports no GPU.

## Run checks from WSL

```bash
cd "/mnt/e/Cursor/Malaria Predection"
source /home/elzok/.venvs/malaria-prediction-tf/bin/activate
python src/review_splits.py
python -m unittest discover -s tests -v
python - <<'PY'
import nbformat
from nbclient import NotebookClient

path = "notebooks/malaria_project.ipynb"
notebook = nbformat.read(path, as_version=4)
NotebookClient(
    notebook,
    timeout=1800,
    kernel_name="malaria-prediction-tf-wsl",
    resources={"metadata": {"path": "notebooks"}},
).execute()
nbformat.write(notebook, path)
print("Notebook executed")
PY
```

Executing the notebook rewrites its saved outputs and regenerates the figures in `outputs/figures/`. Completed baseline runs are loaded from `outputs/experiments/` and `outputs/checkpoints/`, so notebook execution does not retrain them.

Baseline training commands and results are in [TRAINING.md](TRAINING.md).

`python src/prepare_dataset.py` loads and checks the existing split files. It replaces them only if `--overwrite-splits` is supplied. Do not use that option unless a replacement has been decided.

Reading images from `/mnt/e` is slower than reading from the Linux filesystem. The test suite took about 8 minutes in WSL during this phase.
