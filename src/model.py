from __future__ import annotations

import tensorflow as tf


@tf.keras.utils.register_keras_serializable(package="DR")
class SparseMacroPrecision(tf.keras.metrics.Metric):
    """Macro precision for sparse multiclass labels."""

    def __init__(self, num_classes: int = 5, name: str = "macro_precision", **kwargs):
        super().__init__(name=name, **kwargs)
        self.num_classes = num_classes
        self.true_positives = self.add_weight(
            name="tp", shape=(num_classes,), initializer="zeros"
        )
        self.false_positives = self.add_weight(
            name="fp", shape=(num_classes,), initializer="zeros"
        )

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_true = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        y_pred = tf.argmax(y_pred, axis=-1, output_type=tf.int32)
        matrix = tf.math.confusion_matrix(
            y_true, y_pred, num_classes=self.num_classes, dtype=self.dtype
        )
        tp = tf.linalg.diag_part(matrix)
        fp = tf.reduce_sum(matrix, axis=0) - tp
        self.true_positives.assign_add(tp)
        self.false_positives.assign_add(fp)

    def result(self):
        precision = self.true_positives / (
            self.true_positives + self.false_positives + tf.keras.backend.epsilon()
        )
        return tf.reduce_mean(precision)

    def reset_state(self):
        self.true_positives.assign(tf.zeros_like(self.true_positives))
        self.false_positives.assign(tf.zeros_like(self.false_positives))

    def get_config(self):
        config = super().get_config()
        config.update({"num_classes": self.num_classes})
        return config


@tf.keras.utils.register_keras_serializable(package="DR")
class SparseMacroRecall(tf.keras.metrics.Metric):
    """Macro recall for sparse multiclass labels."""

    def __init__(self, num_classes: int = 5, name: str = "macro_recall", **kwargs):
        super().__init__(name=name, **kwargs)
        self.num_classes = num_classes
        self.true_positives = self.add_weight(
            name="tp", shape=(num_classes,), initializer="zeros"
        )
        self.false_negatives = self.add_weight(
            name="fn", shape=(num_classes,), initializer="zeros"
        )

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_true = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        y_pred = tf.argmax(y_pred, axis=-1, output_type=tf.int32)
        matrix = tf.math.confusion_matrix(
            y_true, y_pred, num_classes=self.num_classes, dtype=self.dtype
        )
        tp = tf.linalg.diag_part(matrix)
        fn = tf.reduce_sum(matrix, axis=1) - tp
        self.true_positives.assign_add(tp)
        self.false_negatives.assign_add(fn)

    def result(self):
        recall = self.true_positives / (
            self.true_positives + self.false_negatives + tf.keras.backend.epsilon()
        )
        return tf.reduce_mean(recall)

    def reset_state(self):
        self.true_positives.assign(tf.zeros_like(self.true_positives))
        self.false_negatives.assign(tf.zeros_like(self.false_negatives))

    def get_config(self):
        config = super().get_config()
        config.update({"num_classes": self.num_classes})
        return config


def build_resnet50_model(
    input_shape: tuple[int, int, int] = (224, 224, 3),
    num_classes: int = 5,
    learning_rate: float = 1e-4,
    dense_units: int = 256,
    dropout_rate: float = 0.4,
) -> tf.keras.Model:
    """Build and compile the ResNet50 transfer-learning model."""

    inputs = tf.keras.Input(shape=input_shape, name="fundus_image")
    base_model = tf.keras.applications.ResNet50(
        include_top=False,
        weights="imagenet",
        input_shape=input_shape,
        name="resnet50_base",
    )
    base_model.trainable = False

    x = base_model(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="global_average_pooling")(x)
    x = tf.keras.layers.BatchNormalization(name="head_batch_norm")(x)
    x = tf.keras.layers.Dropout(dropout_rate, name="head_dropout_1")(x)
    x = tf.keras.layers.Dense(dense_units, activation="relu", name="head_dense")(x)
    x = tf.keras.layers.Dropout(dropout_rate, name="head_dropout_2")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="dr_resnet50")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=[
            tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy"),
            SparseMacroPrecision(num_classes=num_classes),
            SparseMacroRecall(num_classes=num_classes),
        ],
    )
    return model


def unfreeze_for_finetuning(
    model: tf.keras.Model,
    learning_rate: float = 1e-5,
    train_last_n: int = 30,
    num_classes: int = 5,
) -> tf.keras.Model:
    """Unfreeze the last ResNet layers while keeping BatchNorm frozen."""

    try:
        base_model = model.get_layer("resnet50_base")
    except ValueError as exc:
        raise ValueError("Model does not contain a layer named resnet50_base") from exc

    base_model.trainable = True
    for layer in base_model.layers[:-train_last_n]:
        layer.trainable = False
    for layer in base_model.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=[
            tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy"),
            SparseMacroPrecision(num_classes=num_classes),
            SparseMacroRecall(num_classes=num_classes),
        ],
    )
    return model

