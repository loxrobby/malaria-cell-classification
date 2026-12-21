"""Image preprocessing and training-only augmentation.

Resizing and pixel scaling are deterministic preprocessing. Random
augmentation is separate and is applied only when a caller explicitly
requests training mode.

The demonstration input size below is used to show the pipeline. It is not
the final input size for the custom CNN, MobileNetV2, or ResNet50.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import tensorflow as tf

# Illustrative size for pipeline checks and augmentation figures.
# The input size for each model will be chosen later.
DEMO_IMAGE_SIZE = (128, 128)

# Baseline augmentation, active only during training.
FLIP_MODE = "horizontal_and_vertical"
ROTATION_DEGREES = 15.0
ROTATION_FACTOR = ROTATION_DEGREES / 360.0

# Optional transformations. They are demonstrated, and they are disabled in
# the baseline pipeline until validation experiments compare them.
OPTIONAL_ZOOM_FRACTION = 0.10
OPTIONAL_TRANSLATION_FRACTION = 0.05

# The cell images have black background in the corners. Constant fill with
# value 0 keeps newly exposed border pixels black. Reflection and nearest-pixel
# filling repeated edge pixels and produced visible streaks in the examples.
FILL_MODE = "constant"
FILL_VALUE = 0.0
AUGMENTATION_SEED = 42


def load_image(path: Path | str) -> tf.Tensor:
    """Read one PNG as an RGB uint8 tensor without changing the file."""
    contents = tf.io.read_file(str(path))
    image = tf.io.decode_png(contents, channels=3)
    image.set_shape([None, None, 3])
    return image


def resize_and_scale(image: tf.Tensor, size: tuple[int, int] = DEMO_IMAGE_SIZE) -> tf.Tensor:
    """Resize to a fixed square and scale pixel values from [0, 255] to [0, 1].

    This step is deterministic. It is preprocessing, not augmentation.
    Resizing to a square changes the aspect ratio when the source is not square.
    Model-specific scaling, such as the preprocessing used by pretrained
    MobileNetV2 or ResNet50, will be defined with those models.
    """
    image = tf.image.resize(tf.cast(image, tf.float32), size, method="bilinear")
    return image / 255.0


def deterministic_preprocess(image: tf.Tensor, size: tuple[int, int] = DEMO_IMAGE_SIZE) -> tf.Tensor:
    """Preprocessing for validation, test, and inference. No random changes."""
    return resize_and_scale(image, size)


def build_augmentation(include_optional: bool = False, seed: int = AUGMENTATION_SEED) -> tf.keras.Sequential:
    """Create the random augmentation layers used for training images.

    Flip: horizontal and vertical flips, each chosen independently.
    Rotation: a random angle from -15 to +15 degrees.
    Optional zoom: random zoom in or out by up to 10% on both axes.
    Optional translation: random shift by up to 5% of the height and width.
    """
    layers = [
        tf.keras.layers.RandomFlip(FLIP_MODE, seed=seed, name="random_flip"),
        tf.keras.layers.RandomRotation(
            ROTATION_FACTOR,
            fill_mode=FILL_MODE,
            fill_value=FILL_VALUE,
            interpolation="bilinear",
            seed=seed + 1,
            name="random_rotation",
        ),
    ]
    if include_optional:
        layers.extend([
            tf.keras.layers.RandomZoom(
                OPTIONAL_ZOOM_FRACTION,
                OPTIONAL_ZOOM_FRACTION,
                fill_mode=FILL_MODE,
                fill_value=FILL_VALUE,
                interpolation="bilinear",
                seed=seed + 2,
                name="optional_random_zoom",
            ),
            tf.keras.layers.RandomTranslation(
                OPTIONAL_TRANSLATION_FRACTION,
                OPTIONAL_TRANSLATION_FRACTION,
                fill_mode=FILL_MODE,
                fill_value=FILL_VALUE,
                interpolation="bilinear",
                seed=seed + 3,
                name="optional_random_translation",
            ),
        ])
    return tf.keras.Sequential(layers, name="training_augmentation")


def apply_augmentation(
    images: tf.Tensor,
    augmentation: tf.keras.Sequential,
    training: bool,
) -> tf.Tensor:
    """Apply augmentation only when ``training`` is True.

    Keras random augmentation layers skip their random transformation when
    called with ``training=False``. The explicit flag keeps that choice
    visible at the call site.
    """
    if not training:
        return images
    return augmentation(images, training=True)


def preprocess_for_split(
    image: tf.Tensor,
    split: str,
    augmentation: tf.keras.Sequential | None = None,
    size: tuple[int, int] = DEMO_IMAGE_SIZE,
) -> tf.Tensor:
    """Prepare one image according to its split.

    Training images receive deterministic resizing and scaling, followed by
    random augmentation. Validation, test, and inference images receive only
    deterministic resizing and scaling.
    """
    prepared = deterministic_preprocess(image, size)
    if split == "train":
        if augmentation is None:
            raise ValueError("Training preprocessing requires an augmentation pipeline.")
        return apply_augmentation(prepared, augmentation, training=True)
    if split in {"validation", "test", "inference"}:
        return prepared
    raise ValueError(f"Unknown split or mode: {split}")


def fixed_horizontal_flip(image: tf.Tensor) -> tf.Tensor:
    return tf.image.flip_left_right(image)


def fixed_vertical_flip(image: tf.Tensor) -> tf.Tensor:
    return tf.image.flip_up_down(image)


def fixed_rotation(image: tf.Tensor, degrees: float = ROTATION_DEGREES) -> tf.Tensor:
    """Rotate by a fixed angle so the rotation example has a known setting."""
    factor = degrees / 360.0
    layer = tf.keras.layers.RandomRotation(
        (factor, factor),
        fill_mode=FILL_MODE,
        fill_value=FILL_VALUE,
        interpolation="bilinear",
        seed=AUGMENTATION_SEED,
    )
    return layer(tf.expand_dims(image, 0), training=True)[0]


def fixed_zoom(image: tf.Tensor, fraction: float = OPTIONAL_ZOOM_FRACTION) -> tf.Tensor:
    """Zoom in by a fixed fraction for the optional zoom example.

    A negative Keras zoom factor zooms in.
    """
    layer = tf.keras.layers.RandomZoom(
        (-fraction, -fraction),
        (-fraction, -fraction),
        fill_mode=FILL_MODE,
        fill_value=FILL_VALUE,
        interpolation="bilinear",
        seed=AUGMENTATION_SEED,
    )
    return layer(tf.expand_dims(image, 0), training=True)[0]


def fixed_translation(
    image: tf.Tensor,
    fraction: float = OPTIONAL_TRANSLATION_FRACTION,
) -> tf.Tensor:
    """Shift by a fixed fraction of width and height for the translation example."""
    layer = tf.keras.layers.RandomTranslation(
        (fraction, fraction),
        (fraction, fraction),
        fill_mode=FILL_MODE,
        fill_value=FILL_VALUE,
        interpolation="bilinear",
        seed=AUGMENTATION_SEED,
    )
    return layer(tf.expand_dims(image, 0), training=True)[0]


def tensor_summary(tensor: tf.Tensor) -> dict:
    array = np.asarray(tensor)
    return {
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "min": float(array.min()),
        "max": float(array.max()),
    }
