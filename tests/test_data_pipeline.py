"""Checks for the model input pipelines and model-specific preprocessing.

Run from the project root with the WSL TensorFlow environment:

    python -m unittest discover -s tests -v

Only training and validation images are loaded. The test split is not read
for model inputs or predictions.
"""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import malaria_data as md

try:
    import tensorflow as tf

    import data_pipeline as dp

    dp.enable_gpu_memory_growth()

    import models as model_lib
    import preprocessing as pp

    dp.enable_gpu_memory_growth()
except ImportError as error:
    tf = None
    IMPORT_ERROR = error
else:
    IMPORT_ERROR = None


@unittest.skipIf(tf is None, f"TensorFlow is unavailable: {IMPORT_ERROR}")
class DataPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cache = tempfile.TemporaryDirectory()
        cls.original_cache = dp.CACHE_DIR
        dp.CACHE_DIR = Path(cls.cache.name)
        cls.train = dp.build_dataset("train", batch_size=16, augment=True, limit=64)
        cls.train_plain = dp.build_dataset("train", batch_size=16, augment=False, limit=64)
        cls.validation = dp.build_dataset("validation", batch_size=16, augment=False, limit=64)

    @classmethod
    def tearDownClass(cls):
        dp.CACHE_DIR = cls.original_cache
        cls.cache.cleanup()

    def test_test_split_is_refused_during_development(self):
        with self.assertRaises(ValueError):
            dp.load_split_rows("test")

    def test_batch_shape_dtype_range_and_labels(self):
        images, labels = next(iter(self.validation))
        self.assertEqual(tuple(images.shape), (16, 224, 224, 3))
        self.assertEqual(images.dtype, tf.float32)
        self.assertEqual(labels.dtype, tf.float32)
        self.assertGreaterEqual(float(tf.reduce_min(images)), 0.0)
        self.assertLessEqual(float(tf.reduce_max(images)), 255.0)
        self.assertTrue(set(labels.numpy().astype(int).tolist()) <= {0, 1})

        rows = dp.load_split_rows("validation")
        for row in rows:
            expected = 0 if row["class_name"] == "Uninfected" else 1
            self.assertEqual(int(row["label"]), expected)
        self.assertEqual(md.CLASS_LABELS, {"Uninfected": 0, "Parasitized": 1})

    def test_training_augmentation_changes_images(self):
        plain = np.concatenate([images.numpy() for images, _ in self.train_plain])
        augmentation = pp.build_augmentation(include_optional=False, seed=pp.AUGMENTATION_SEED)
        changed = augmentation(plain[:16], training=True).numpy()
        unchanged = augmentation(plain[:16], training=False).numpy()
        self.assertFalse(np.allclose(changed, plain[:16], atol=1e-4))
        np.testing.assert_allclose(unchanged, plain[:16], atol=1e-5)
        self.assertGreaterEqual(float(changed.min()), 0.0)
        self.assertLessEqual(float(changed.max()), 255.0 + 1e-3)

    def test_augmentation_cannot_be_enabled_for_validation(self):
        with self.assertRaises(ValueError):
            dp.build_dataset("validation", augment=True, limit=8, use_cache=False)

    def test_validation_order_matches_csv(self):
        expected = dp.validation_labels()
        dataset = dp.build_dataset("validation", batch_size=32, augment=False)
        first = dp.labels_from_dataset(dataset)
        second = dp.labels_from_dataset(dataset)
        np.testing.assert_array_equal(first, expected)
        np.testing.assert_array_equal(second, expected)

        # Validation images are deterministic across passes.
        images_a = np.concatenate([images.numpy() for images, _ in self.validation])
        images_b = np.concatenate([images.numpy() for images, _ in self.validation])
        np.testing.assert_array_equal(images_a, images_b)

    def test_model_preprocessing_matches_keras_once(self):
        images, _ = next(iter(self.validation))
        cnn = model_lib.build_custom_cnn()
        mobilenet = model_lib.build_mobilenetv2()
        resnet = model_lib.build_resnet50()

        cnn_input = model_lib.model_preprocessing(cnn, images).numpy()
        np.testing.assert_allclose(cnn_input, images.numpy() / 255.0, rtol=1e-6, atol=1e-6)
        self.assertGreaterEqual(float(cnn_input.min()), 0.0)
        self.assertLessEqual(float(cnn_input.max()), 1.0)

        mobilenet_input = model_lib.model_preprocessing(mobilenet, images).numpy()
        expected_mobilenet = tf.keras.applications.mobilenet_v2.preprocess_input(images.numpy().copy())
        np.testing.assert_allclose(mobilenet_input, expected_mobilenet, rtol=1e-5, atol=1e-4)
        self.assertGreaterEqual(float(mobilenet_input.min()), -1.0 - 1e-5)
        self.assertLessEqual(float(mobilenet_input.max()), 1.0 + 1e-5)

        resnet_input = model_lib.model_preprocessing(resnet, images).numpy()
        expected_resnet = tf.keras.applications.resnet50.preprocess_input(images.numpy().copy())
        np.testing.assert_allclose(resnet_input, expected_resnet, rtol=1e-5, atol=1e-3)

        for model in (cnn, mobilenet, resnet):
            names = [layer.name for layer in model.layers]
            preprocessing_layers = [
                name for name in names
                if name in {"scale_to_0_1", "mobilenetv2_preprocess", "resnet50_preprocess"}
            ]
            self.assertEqual(len(preprocessing_layers), 1)
            self.assertEqual(model.input_shape, (None, 224, 224, 3))
            self.assertEqual(model.output_shape, (None, 1))
        tf.keras.backend.clear_session()

    def test_saved_model_keeps_preprocessing(self):
        images, _ = next(iter(self.validation))
        model = model_lib.build_resnet50()
        before = model(images, training=False).numpy()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "resnet50.keras"
            model.save(path)
            loaded = tf.keras.models.load_model(path)
            after = loaded(images, training=False).numpy()
        np.testing.assert_allclose(before, after, rtol=1e-5, atol=1e-5)
        self.assertIn("resnet50_preprocess", [layer.name for layer in loaded.layers])
        tf.keras.backend.clear_session()

    def test_transfer_bases_are_frozen(self):
        for builder in (model_lib.build_mobilenetv2, model_lib.build_resnet50):
            model = builder()
            base = next(
                layer for layer in model.layers
                if isinstance(layer, tf.keras.Model)
            )
            self.assertFalse(base.trainable)
            self.assertTrue(all(not layer.trainable for layer in base.layers))
            counts = model_lib.parameter_counts(model)
            self.assertLess(counts["trainable_parameters"], counts["non_trainable_parameters"])
        tf.keras.backend.clear_session()


if __name__ == "__main__":
    unittest.main()
