import tensorflow as tf
from tensorflow.keras import layers, Model, Input


class MNISTResidualModel:
    """
    ResNet-style CNN para clasificación MNIST.
    Usa residual blocks con BatchNormalization y GlobalAveragePooling.
    """

    def __init__(self, input_shape=(28, 28, 1), num_classes=10, dropout_rate=0.3):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.dropout_rate = dropout_rate
        self.model: Model | None = None

    def _residual_block(self, x, filters, stride=1):
        shortcut = x

        x = layers.Conv2D(filters, 3, strides=stride, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)

        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)

        # Proyección del shortcut si cambian las dimensiones
        if stride != 1 or shortcut.shape[-1] != filters:
            shortcut = layers.Conv2D(filters, 1, strides=stride, use_bias=False)(shortcut)
            shortcut = layers.BatchNormalization()(shortcut)

        x = layers.Add()([x, shortcut])
        x = layers.ReLU()(x)
        return x

    def build(self) -> Model:
        inputs = Input(shape=self.input_shape)

        # Stem
        x = layers.Conv2D(32, 3, padding="same", use_bias=False)(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)

        # Residual blocks con reducción de resolución progresiva
        x = self._residual_block(x, 32)           # 28×28×32
        x = self._residual_block(x, 64, stride=2) # 14×14×64
        x = self._residual_block(x, 64)            # 14×14×64
        x = self._residual_block(x, 128, stride=2) # 7×7×128

        # Clasificación
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(self.dropout_rate)(x)
        outputs = layers.Dense(self.num_classes, activation="softmax")(x)

        self.model = Model(inputs, outputs, name="mnist_residual_cnn")
        self.model.compile(
            optimizer="adam",
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        return self.model

    def save(self, path: str):
        self.model.save(path)

    def load(self, path: str) -> Model:
        self.model = tf.keras.models.load_model(path)
        return self.model


class build:
    """Interfaz compatible con el flujo del profesor (from TheModel import build)."""

    @staticmethod
    def build_it() -> Model:
        return MNISTResidualModel().build()
