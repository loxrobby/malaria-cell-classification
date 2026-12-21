"""Baseline architectures for binary malaria cell classification.

Every model accepts RGB images shaped (224, 224, 3) with pixel values from
0 to 255. The first layers of each model apply that model's preprocessing
exactly once:

- Custom CNN: divide by 255, giving values from 0 to 1.
- MobileNetV2: Keras ``mobilenet_v2.preprocess_input``, which maps 0 to 255
  onto -1 to 1.
- ResNet50: Keras ``resnet50.preprocess_input``, which converts RGB to BGR
  and subtracts the ImageNet channel means.

The output is one sigmoid value: the estimated probability that the image is
parasitized (label 1).
"""

from __future__ import annotations

import keras
import tensorflow as tf

from data_pipeline import IMAGE_SIZE

INPUT_SHAPE = (IMAGE_SIZE[0], IMAGE_SIZE[1], 3)
MODEL_NAMES = ("custom_cnn", "mobilenetv2", "resnet50")


def build_custom_cnn(learning_rate: float = 1e-3) -> tf.keras.Model:
    """A small convolutional network trained from random initialization."""
    inputs = tf.keras.Input(shape=INPUT_SHAPE, name="image_rgb_0_255")
    x = tf.keras.layers.Rescaling(1.0 / 255.0, name="scale_to_0_1")(inputs)

    for index, filters in enumerate((32, 64, 128, 128), start=1):
        x = tf.keras.layers.Conv2D(
            filters, 3, padding="same", use_bias=False, name=f"conv{index}"
        )(x)
        x = tf.keras.layers.BatchNormalization(name=f"batch_norm{index}")(x)
        x = tf.keras.layers.Activation("relu", name=f"relu{index}")(x)
        x = tf.keras.layers.MaxPooling2D(2, name=f"max_pool{index}")(x)

    x = tf.keras.layers.GlobalAveragePooling2D(name="global_average_pool")(x)
    x = tf.keras.layers.Dropout(0.4, name="dropout_1")(x)
    x = tf.keras.layers.Dense(64, activation="relu", name="dense_64")(x)
    x = tf.keras.layers.Dropout(0.3, name="dropout_2")(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="parasitized_probability")(x)

    model = tf.keras.Model(inputs, outputs, name="custom_cnn")
    return compile_model(model, learning_rate)


def _transfer_head(features: tf.Tensor, prefix: str) -> tf.Tensor:
    x = tf.keras.layers.GlobalAveragePooling2D(name=f"{prefix}_global_average_pool")(features)
    x = tf.keras.layers.Dropout(0.2, name=f"{prefix}_dropout")(x)
    return tf.keras.layers.Dense(1, activation="sigmoid", name="parasitized_probability")(x)


def build_mobilenetv2(learning_rate: float = 1e-3) -> tf.keras.Model:
    """ImageNet-pretrained MobileNetV2 with a frozen base and a binary head."""
    inputs = tf.keras.Input(shape=INPUT_SHAPE, name="image_rgb_0_255")
    # Keras MobileNetV2 preprocessing maps RGB values from 0..255 to -1..1:
    # x / 127.5 - 1. It is applied once, here, on the model's input.
    x = tf.keras.layers.Rescaling(1.0 / 127.5, offset=-1.0, name="mobilenetv2_preprocess")(inputs)
    base = tf.keras.applications.MobileNetV2(
        input_shape=INPUT_SHAPE,
        include_top=False,
        weights="imagenet",
    )
    base.trainable = False
    base._name = "mobilenetv2_base"
    # training=False keeps the frozen batch-normalization layers in inference
    # mode, so their moving statistics are not updated.
    features = base(x, training=False)
    outputs = _transfer_head(features, "mobilenetv2")
    model = tf.keras.Model(inputs, outputs, name="mobilenetv2")
    return compile_model(model, learning_rate)


@keras.saving.register_keras_serializable(package="malaria")
class ResNet50Preprocess(tf.keras.layers.Layer):
    """RGB to BGR conversion and ImageNet mean subtraction for ResNet50.

    The layer is registered so a saved ``.keras`` checkpoint can be loaded
    without passing custom objects.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.mean = tf.constant([103.939, 116.779, 123.68], dtype=tf.float32)

    def call(self, inputs):
        bgr = tf.reverse(inputs, axis=[-1])
        return bgr - self.mean

    def compute_output_shape(self, input_shape):
        return input_shape


def build_resnet50(learning_rate: float = 1e-3) -> tf.keras.Model:
    """ImageNet-pretrained ResNet50 with a frozen base and a binary head."""
    inputs = tf.keras.Input(shape=INPUT_SHAPE, name="image_rgb_0_255")
    x = ResNet50Preprocess(name="resnet50_preprocess")(inputs)
    base = tf.keras.applications.ResNet50(
        input_shape=INPUT_SHAPE,
        include_top=False,
        weights="imagenet",
    )
    base.trainable = False
    base._name = "resnet50_base"
    features = base(x, training=False)
    outputs = _transfer_head(features, "resnet50")
    model = tf.keras.Model(inputs, outputs, name="resnet50")
    return compile_model(model, learning_rate)


def compile_model(model: tf.keras.Model, learning_rate: float) -> tf.keras.Model:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.BinaryCrossentropy(name="binary_crossentropy"),
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="accuracy"),
            tf.keras.metrics.AUC(name="auc"),
        ],
    )
    return model


BUILDERS = {
    "custom_cnn": build_custom_cnn,
    "mobilenetv2": build_mobilenetv2,
    "resnet50": build_resnet50,
}


def build_model(name: str, learning_rate: float = 1e-3) -> tf.keras.Model:
    if name not in BUILDERS:
        raise ValueError(f"Unknown model: {name}")
    return BUILDERS[name](learning_rate=learning_rate)


def parameter_counts(model: tf.keras.Model) -> dict:
    trainable = int(sum(np_size(weight) for weight in model.trainable_weights))
    non_trainable = int(sum(np_size(weight) for weight in model.non_trainable_weights))
    return {
        "trainable_parameters": trainable,
        "non_trainable_parameters": non_trainable,
        "total_parameters": trainable + non_trainable,
    }


def np_size(weight) -> int:
    size = 1
    for dimension in weight.shape:
        size *= int(dimension)
    return size


def model_preprocessing(model: tf.keras.Model, images: tf.Tensor) -> tf.Tensor:
    """Return the output of the model's preprocessing layer."""
    names = {"scale_to_0_1", "mobilenetv2_preprocess", "resnet50_preprocess"}
    layer = next(layer for layer in model.layers if layer.name in names)
    return layer(images)
