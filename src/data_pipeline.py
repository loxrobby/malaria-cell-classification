"""Batched input pipelines for training and validation.

Pipeline stages, in order:

1. Read the PNG file and decode it as RGB.
2. Resize it to 224 x 224 with bilinear interpolation. Pixel values stay in
   the range 0 to 255 and have type float32.
3. Training only: apply random horizontal and vertical flips and a random
   rotation from -15 to +15 degrees. Exposed borders are filled with black.
4. Model-specific preprocessing, applied once inside the model by the first
   layers of each architecture in ``src/models.py``.

The pipeline returns images in the range 0 to 255. Each model converts that
input with its own preprocessing layer, so the same input is valid for
notebook evaluation and for a saved model loaded later.

Validation data is read in the order of ``data/splits/validation.csv`` and is
not shuffled, so predictions line up with the labels in that file.

The test split is not loaded by the training or validation functions.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import tensorflow as tf

import malaria_data as md
import preprocessing as pp

PROJECT_ROOT = md.PROJECT_ROOT
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42
DEVELOPMENT_SPLITS = ("train", "validation")
# Decoded and resized images are cached on the Linux filesystem. Reading the
# cache from /mnt/e is slower, and the cache can be rebuilt from the images.
CACHE_DIR = Path(
    os.environ.get(
        "MALARIA_CACHE_DIR",
        str(Path.home() / ".cache" / "malaria-prediction"),
    )
)


def enable_gpu_memory_growth() -> list[str]:
    """Allow TensorFlow to allocate GPU memory as needed.

    Call this before TensorFlow initializes the GPU.
    """
    names = []
    for gpu in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            # Memory growth cannot be changed after the GPU is initialized.
            pass
        names.append(gpu.name)
    return names


def set_seeds(seed: int = SEED) -> None:
    tf.keras.utils.set_random_seed(seed)


def split_file_hash(split: str) -> str:
    return hashlib.sha256((PROJECT_ROOT / "data" / "splits" / f"{split}.csv").read_bytes()).hexdigest()


def load_split_rows(split: str) -> list[dict]:
    """Load rows for training or validation.

    The test split is refused so that model development cannot read it by
    accident.
    """
    if split not in DEVELOPMENT_SPLITS:
        raise ValueError(
            f"Split '{split}' is not available during model development. "
            "Only training and validation are loaded before the final evaluation."
        )
    rows = md.read_csv(PROJECT_ROOT / "data" / "splits" / f"{split}.csv")
    if any(row["split"] != split for row in rows):
        raise ValueError(f"Rows in {split}.csv have an unexpected split value.")
    return rows


def decode_and_resize(path: tf.Tensor) -> tf.Tensor:
    """Decode one PNG as RGB and resize it to 224 x 224.

    The result is float32 with values from 0 to 255. Resizing a non-square
    image to a square changes its aspect ratio.
    """
    image = tf.io.decode_png(tf.io.read_file(path), channels=3)
    image = tf.image.resize(tf.cast(image, tf.float32), IMAGE_SIZE, method="bilinear")
    image.set_shape([IMAGE_SIZE[0], IMAGE_SIZE[1], 3])
    return image


def build_dataset(
    split: str,
    batch_size: int = BATCH_SIZE,
    augment: bool | None = None,
    use_cache: bool = True,
    limit: int | None = None,
) -> tf.data.Dataset:
    """Create a batched dataset of (image, label) pairs.

    Images are float32 RGB values in [0, 255], shaped (batch, 224, 224, 3).
    Labels are float32: 0 for Uninfected and 1 for Parasitized.

    ``augment`` defaults to True for training and False otherwise. Augmentation
    is called with ``training=True`` only when it is enabled.
    """
    rows = load_split_rows(split)
    if limit is not None:
        rows = rows[:limit]
    if augment is None:
        augment = split == "train"
    if augment and split != "train":
        raise ValueError("Random augmentation is allowed only for the training split.")

    paths = [str(PROJECT_ROOT / row["relative_path"]) for row in rows]
    labels = np.asarray([int(row["label"]) for row in rows], dtype=np.float32)

    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
    dataset = dataset.map(
        lambda path, label: (decode_and_resize(path), label),
        num_parallel_calls=tf.data.AUTOTUNE,
        deterministic=True,
    )
    if use_cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        suffix = f"_limit{limit}" if limit is not None else ""
        cache_name = f"{split}_{IMAGE_SIZE[0]}_{split_file_hash(split)[:16]}{suffix}"
        # The cache stores decoded and resized images on disk, before any
        # random augmentation, so each epoch can apply new random changes.
        dataset = dataset.cache(str(CACHE_DIR / cache_name))

    if split == "train":
        dataset = dataset.shuffle(
            buffer_size=len(rows),
            seed=SEED,
            reshuffle_each_iteration=True,
        )

    dataset = dataset.batch(batch_size, drop_remainder=False)

    if augment:
        augmentation = pp.build_augmentation(include_optional=False, seed=pp.AUGMENTATION_SEED)

        def augment_batch(images, batch_labels):
            # Explicit training=True. A direct call without this argument is
            # not used, because phase 3 found that the default call augments.
            return augmentation(images, training=True), batch_labels

        dataset = dataset.map(augment_batch, num_parallel_calls=tf.data.AUTOTUNE, deterministic=True)

    return dataset.prefetch(tf.data.AUTOTUNE)


def validation_labels() -> np.ndarray:
    """Labels of the validation split in file order."""
    return np.asarray([int(row["label"]) for row in load_split_rows("validation")], dtype=np.int32)


def labels_from_dataset(dataset: tf.data.Dataset) -> np.ndarray:
    return np.concatenate([labels.numpy() for _, labels in dataset]).astype(np.int32)
