"""Checks for training-only augmentation and deterministic preprocessing.

Run from the project root with the WSL TensorFlow environment:

    python -m unittest discover -s tests -v

The checks read saved split files and training or validation images.
They do not write image files or change split manifests.
"""

import hashlib
import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import malaria_data as md

try:
    import tensorflow as tf
    import preprocessing as pp

    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)
except ImportError as error:  # TensorFlow is installed in the WSL environment.
    tf = None
    pp = None
    IMPORT_ERROR = error
else:
    IMPORT_ERROR = None


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@unittest.skipIf(tf is None, f"TensorFlow is unavailable: {IMPORT_ERROR}")
class PreprocessingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.splits = md.load_saved_splits()
        cls.train_rows = [
            row for row in cls.splits["train"] if int(row["label"]) == 0
        ][:4] + [
            row for row in cls.splits["train"] if int(row["label"]) == 1
        ][:4]
        cls.validation_rows = cls.splits["validation"][:4]
        cls.split_hashes = {
            name: file_hash(PROJECT_ROOT / "data" / "splits" / f"{name}.csv")
            for name in md.SPLIT_NAMES
        }

    def load_batch(self, rows):
        images = [pp.load_image(PROJECT_ROOT / row["relative_path"]) for row in rows]
        prepared = [pp.deterministic_preprocess(image) for image in images]
        return tf.stack(prepared)

    def test_training_batch_shapes_labels_and_range(self):
        batch = self.load_batch(self.train_rows)
        labels = [int(row["label"]) for row in self.train_rows]
        self.assertEqual(tuple(batch.shape), (len(self.train_rows), 128, 128, 3))
        self.assertTrue(set(labels) <= {0, 1})
        self.assertIn(0, labels)
        self.assertIn(1, labels)
        self.assertGreaterEqual(float(tf.reduce_min(batch)), 0.0)
        self.assertLessEqual(float(tf.reduce_max(batch)), 1.0)
        for row in self.train_rows:
            self.assertEqual(row["split"], "train")

    def test_augmentation_runs_and_keeps_shape_and_range(self):
        batch = self.load_batch(self.train_rows)
        augmentation = pp.build_augmentation(include_optional=True)
        augmented = pp.apply_augmentation(batch, augmentation, training=True)
        self.assertEqual(tuple(augmented.shape), tuple(batch.shape))
        self.assertTrue(bool(tf.reduce_all(tf.math.is_finite(augmented))))
        self.assertGreaterEqual(float(tf.reduce_min(augmented)), 0.0)
        self.assertLessEqual(float(tf.reduce_max(augmented)), 1.0 + 1e-5)

    def test_keras_layers_do_not_augment_when_training_is_false(self):
        batch = self.load_batch(self.train_rows)
        augmentation = pp.build_augmentation(include_optional=True)
        inference_output = augmentation(batch, training=False)
        np.testing.assert_allclose(inference_output.numpy(), batch.numpy(), rtol=0, atol=1e-6)

        # In the installed Keras version, a direct call without a training
        # argument applies the random transformation. Inference therefore
        # must not rely on that default call.
        default_output = augmentation(batch)
        self.assertFalse(np.allclose(default_output.numpy(), batch.numpy(), atol=1e-6))

        predicted = augmentation.predict(batch, verbose=0)
        np.testing.assert_allclose(predicted, batch.numpy(), rtol=0, atol=1e-6)

        training_outputs = [
            augmentation(batch, training=True).numpy()
            for _ in range(4)
        ]
        changed = any(not np.allclose(output, batch.numpy(), atol=1e-6) for output in training_outputs)
        self.assertTrue(changed, "Training mode did not change any of the sampled images.")

    def test_validation_and_inference_preprocessing_is_deterministic(self):
        augmentation = pp.build_augmentation(include_optional=True)
        for row in self.validation_rows:
            self.assertEqual(row["split"], "validation")
            image = pp.load_image(PROJECT_ROOT / row["relative_path"])
            first = pp.preprocess_for_split(image, "validation", augmentation)
            second = pp.preprocess_for_split(image, "validation", augmentation)
            inference = pp.preprocess_for_split(image, "inference", augmentation)
            expected = pp.deterministic_preprocess(image)
            np.testing.assert_array_equal(first.numpy(), second.numpy())
            np.testing.assert_array_equal(first.numpy(), inference.numpy())
            np.testing.assert_array_equal(first.numpy(), expected.numpy())

    def test_split_manifests_are_unchanged_by_preprocessing(self):
        batch = self.load_batch(self.train_rows)
        augmentation = pp.build_augmentation()
        pp.apply_augmentation(batch, augmentation, training=True)
        for name, before in self.split_hashes.items():
            after = file_hash(PROJECT_ROOT / "data" / "splits" / f"{name}.csv")
            self.assertEqual(before, after, name)
        for name in md.SPLIT_NAMES:
            paths = [row["relative_path"] for row in self.splits[name]]
            self.assertTrue(all(path.startswith("data/raw/cell_images/") for path in paths))
            self.assertEqual(len(paths), len(set(paths)))


if __name__ == "__main__":
    unittest.main()
