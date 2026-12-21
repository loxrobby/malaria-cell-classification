"""Save/reload consistency checks for the MobileNetV2 baseline checkpoint.

The checks use validation images only. The test split is not loaded.

A score difference within the tolerance is treated as a small numerical
difference. A preprocessing mismatch produces much larger score differences,
which the incorrect-preprocessing comparison demonstrates.
"""

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

try:
    import tensorflow as tf

    import data_pipeline as dp

    dp.enable_gpu_memory_growth()

    import models as model_lib
except ImportError as error:
    tf = None
    IMPORT_ERROR = error
else:
    IMPORT_ERROR = None

SCORE_TOLERANCE = 0.01
CHECKPOINT = PROJECT_ROOT / "outputs/checkpoints/mobilenetv2/best.keras"
SAVED_SCORES = PROJECT_ROOT / "outputs/experiments/mobilenetv2/validation_scores.npy"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@unittest.skipIf(tf is None, f"TensorFlow is unavailable: {IMPORT_ERROR}")
@unittest.skipUnless(CHECKPOINT.is_file() and SAVED_SCORES.is_file(), "MobileNetV2 baseline files are missing")
class MobileNetV2ReloadConsistencyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.checkpoint_hash = sha256(CHECKPOINT)
        cls.rows = dp.load_split_rows("validation")
        cls.dataset = dp.build_dataset("validation", batch_size=32, augment=False)
        cls.saved = np.load(SAVED_SCORES).reshape(-1)
        cls.model = tf.keras.models.load_model(CHECKPOINT)
        cls.reloaded = cls.model.predict(cls.dataset, verbose=0).reshape(-1)

    @classmethod
    def tearDownClass(cls):
        tf.keras.backend.clear_session()

    def test_validation_order_and_labels(self):
        labels = np.asarray([int(row["label"]) for row in self.rows])
        np.testing.assert_array_equal(dp.labels_from_dataset(self.dataset), labels)
        np.testing.assert_array_equal(dp.validation_labels(), labels)
        self.assertEqual(len(self.saved), len(self.rows))
        self.assertEqual(dp.split_file_hash("validation"), "bb01f7f73cd1b6cd9c8a1e22b21e400e41eba7422046f474d80396eec8def8f1")

    def test_preprocessing_layer_is_preserved(self):
        names = [layer.name for layer in self.model.layers]
        self.assertEqual(names.count("mobilenetv2_preprocess"), 1)
        layer = self.model.get_layer("mobilenetv2_preprocess")
        self.assertAlmostEqual(float(layer.scale), 1.0 / 127.5, places=7)
        self.assertAlmostEqual(float(layer.offset), -1.0, places=7)
        images, _ = next(iter(self.dataset))
        processed = model_lib.model_preprocessing(self.model, images).numpy()
        expected = tf.keras.applications.mobilenet_v2.preprocess_input(images.numpy().copy())
        np.testing.assert_allclose(processed, expected, rtol=1e-5, atol=1e-5)

    def test_reloaded_scores_are_within_numerical_tolerance(self):
        difference = np.abs(self.reloaded - self.saved)
        self.assertLessEqual(float(difference.max()), SCORE_TOLERANCE)

    def test_save_and_reload_copy_is_within_numerical_tolerance(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "mobilenetv2_copy.keras"
            self.model.save(path)
            copied = tf.keras.models.load_model(path)
            scores = copied.predict(self.dataset, verbose=0).reshape(-1)
        difference = np.abs(scores - self.reloaded)
        self.assertLessEqual(float(difference.max()), SCORE_TOLERANCE)
        self.assertEqual(sha256(CHECKPOINT), self.checkpoint_hash)

    def test_inference_mode_disables_dropout(self):
        dropout = self.model.get_layer("mobilenetv2_dropout")
        values = tf.ones((4, 1280))
        np.testing.assert_array_equal(dropout(values, training=False).numpy(), values.numpy())
        first = self.model.predict(self.dataset, verbose=0).reshape(-1)
        second = self.model.predict(self.dataset, verbose=0).reshape(-1)
        np.testing.assert_allclose(first, second, rtol=0, atol=SCORE_TOLERANCE)

    def test_batch_normalization_layers_are_frozen(self):
        base = next(layer for layer in self.model.layers if isinstance(layer, tf.keras.Model))
        bn_layers = [layer for layer in base.layers if isinstance(layer, tf.keras.layers.BatchNormalization)]
        self.assertEqual(len(bn_layers), 52)
        self.assertTrue(all(not layer.trainable for layer in bn_layers))

    def test_incorrect_preprocessing_changes_scores_beyond_tolerance(self):
        base = next(layer for layer in self.model.layers if isinstance(layer, tf.keras.Model))
        wrong_scores = []
        correct_scores = []
        # Use batches of 32 so the comparison fits in GPU memory.
        for batch, _ in self.dataset.take(4):
            images = batch.numpy()
            features = base(tf.constant(images / 255.0), training=False)
            pooled = self.model.get_layer("mobilenetv2_global_average_pool")(features)
            dropped = self.model.get_layer("mobilenetv2_dropout")(pooled, training=False)
            wrong_scores.append(np.asarray(self.model.get_layer("parasitized_probability")(dropped)).reshape(-1))
            correct_scores.append(self.model(tf.constant(images), training=False).numpy().reshape(-1))
        wrong = np.concatenate(wrong_scores)
        correct = np.concatenate(correct_scores)
        self.assertGreater(float(np.max(np.abs(wrong - correct))), SCORE_TOLERANCE)


if __name__ == "__main__":
    unittest.main()
