import os
import json

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report

from TheModel import build


class GlobalAggregator:
    """
    Computa el modelo global a partir de los pesos de los modelos locales entrenados.

    Métodos de agregación disponibles:
      - fed_avg          : media simple de los pesos (McMahan et al., 2017)
      - weighted_fed_avg : media ponderada por cantidad de muestras de cada cliente
      - fed_median       : mediana coordinada, robusta a clientes con entrenamiento deficiente
    """

    def __init__(self, models_dir: str = "models/", metadata_path: str = "data/split_metadata.json"):
        self.models_dir = models_dir
        self.metadata_path = metadata_path
        self.local_models: list[tf.keras.Model] = []
        self.sample_counts: list[int] = []

    # ------------------------------------------------------------------
    # Carga
    # ------------------------------------------------------------------

    def load_local_models(self) -> list[tf.keras.Model]:
        """Carga todos los archivos *model_*.keras del directorio indicado, excluyendo global_model.keras."""
        EXCLUDED = {"initial_model.keras", "global_model.keras"}
        paths = sorted([
            os.path.join(self.models_dir, f)
            for f in os.listdir(self.models_dir)
            if f.endswith(".keras") and f not in EXCLUDED
        ])

        if not paths:
            raise FileNotFoundError(f"No se encontraron archivos .keras en '{self.models_dir}'")

        self.local_models = [tf.keras.models.load_model(p) for p in paths]
        print(f"{len(self.local_models)} modelos locales cargados: {[os.path.basename(p) for p in paths]}")
        return self.local_models

    def load_sample_counts(self) -> list[int]:
        """
        Lee la cantidad de muestras que usó cada cliente desde split_metadata.json.
        Este archivo lo genera data_splitter.py (fuera del repo).
        """
        if not os.path.isfile(self.metadata_path):
            raise FileNotFoundError(
                f"No se encontró '{self.metadata_path}'. "
                "Ejecuta data_splitter.py para generarlo."
            )
        with open(self.metadata_path) as f:
            meta = json.load(f)
        self.sample_counts = meta["sample_counts"]
        print(f"Muestras por cliente: {self.sample_counts}")
        return self.sample_counts

    # ------------------------------------------------------------------
    # Utilidades internas
    # ------------------------------------------------------------------

    def _get_all_weights(self) -> list[list[np.ndarray]]:
        if not self.local_models:
            raise RuntimeError("Primero llama a load_local_models().")
        return [m.get_weights() for m in self.local_models]

    def _build_global_model(self, averaged_weights: list[np.ndarray]) -> tf.keras.Model:
        global_model = build.build_it()
        global_model.set_weights(averaged_weights)
        return global_model

    # ------------------------------------------------------------------
    # Método 1: FedAvg — media simple (McMahan et al., 2017)
    # ------------------------------------------------------------------

    def fed_avg(self) -> tf.keras.Model:
        """
        Federated Averaging: promedio simple de los pesos de todos los clientes.

        Limitación: asume que cada cliente aportó la misma cantidad de datos,
        lo cual casi nunca es cierto en la práctica.
        """
        all_weights = self._get_all_weights()
        averaged = [np.mean(np.array(layer_weights), axis=0) for layer_weights in zip(*all_weights)]
        print("FedAvg: pesos promediados (media simple).")
        return self._build_global_model(averaged)

    # ------------------------------------------------------------------
    # Método 2: Weighted FedAvg — ponderado por n de muestras
    # ------------------------------------------------------------------

    def weighted_fed_avg(self, sample_counts: list[int] | None = None) -> tf.keras.Model:
        """
        FedAvg ponderado por la cantidad de muestras de cada cliente.

        Esto es lo que el paper original de McMahan propone realmente.
        Un cliente con más datos tiene mayor influencia en el modelo global,
        lo que es matemáticamente correcto cuando los datos están particionados
        de forma no uniforme.

        Args:
            sample_counts: lista con el n de muestras de cada cliente.
                           Si es None, intenta leerlo de split_metadata.json.
        """
        if sample_counts is None:
            if not self.sample_counts:
                self.load_sample_counts()
            sample_counts = self.sample_counts

        if len(sample_counts) != len(self.local_models):
            raise ValueError(
                f"sample_counts tiene {len(sample_counts)} elementos "
                f"pero hay {len(self.local_models)} modelos."
            )

        total = sum(sample_counts)
        weights_norm = [n / total for n in sample_counts]

        all_weights = self._get_all_weights()
        averaged = [
            sum(w * layer for w, layer in zip(weights_norm, layer_weights))
            for layer_weights in zip(*all_weights)
        ]
        print(f"Weighted FedAvg: pesos normalizados por n = {sample_counts} (total={total}).")
        return self._build_global_model(averaged)

    # ------------------------------------------------------------------
    # Método 3: FedMedian — mediana coordinada (Yin et al., 2018)
    # ------------------------------------------------------------------

    def fed_median(self) -> tf.keras.Model:
        """
        Federated Median: mediana coordinada de los pesos de todos los clientes.

        Referencia: Yin et al. (2018) "Byzantine-Robust Distributed Learning".

        A diferencia de FedAvg, la mediana es robusta a valores atípicos:
        si un cliente entrenó con datos corruptos o tiene distribución muy distinta
        a los demás, su modelo no jalará el global hacia un mal óptimo.
        Útil cuando no se puede garantizar la calidad de todos los clientes.
        """
        all_weights = self._get_all_weights()
        median_weights = [np.median(np.array(layer_weights), axis=0) for layer_weights in zip(*all_weights)]
        print("FedMedian: pesos agregados con mediana coordinada.")
        return self._build_global_model(median_weights)

    # ------------------------------------------------------------------
    # Calibración de BatchNormalization post-averaging
    # ------------------------------------------------------------------

    def calibrate_bn(self, model: tf.keras.Model, x_ref: np.ndarray, batch_size: int = 64) -> tf.keras.Model:
        """
        Recalibra las estadísticas de BatchNormalization tras el averaging.

        Problema: al promediar pesos de modelos con BN, las running stats
        (media y varianza móviles) quedan inconsistentes con los pesos gamma/beta
        promediados, causando que el modelo prediga una sola clase en inferencia.

        Solución: pasar x_ref por el modelo en modo training=True para que BN
        recompute sus estadísticas sobre la distribución de datos real.

        Referencia: Li et al. (2021) "FedBN: Federated Learning on Non-IID
        Features via Local Batch Normalization".
        """
        for i in range(0, len(x_ref), batch_size):
            model(x_ref[i:i + batch_size], training=True)
        return model

    # ------------------------------------------------------------------
    # Evaluación y guardado
    # ------------------------------------------------------------------

    def evaluate(self, global_model: tf.keras.Model, x_test: np.ndarray, y_test: np.ndarray):
        """Imprime accuracy y classification report completo sobre el conjunto de prueba."""
        y_pred_probs = global_model.predict(x_test, verbose=0)
        y_pred = np.argmax(y_pred_probs, axis=1)
        loss, acc = global_model.evaluate(x_test, y_test, verbose=0)
        print(f"  Loss: {loss:.4f} | Accuracy: {acc:.4f}\n")
        print(classification_report(y_test, y_pred, digits=4))

    def save(self, global_model: tf.keras.Model, path: str):
        global_model.save(path)
        print(f"Modelo global guardado en: {path}")

    # ------------------------------------------------------------------
    # Comparación de los tres métodos
    # ------------------------------------------------------------------

    def compare_all(
        self,
        x_test: np.ndarray,
        y_test: np.ndarray,
        sample_counts: list[int] | None = None,
        x_ref: np.ndarray | None = None,
    ):
        """
        Corre los tres métodos y muestra sus resultados lado a lado.

        Args:
            x_ref: datos de referencia para recalibrar BN tras el averaging.
                   Pasar x_test es suficiente. Si es None se omite la calibración
                   (puede producir resultados degenerados con modelos que usen BN).
        """
        methods = {
            "FedAvg (media simple)": self.fed_avg(),
            "Weighted FedAvg (ponderado por n)": self.weighted_fed_avg(sample_counts),
            "FedMedian (mediana coordinada)": self.fed_median(),
        }

        if x_ref is not None:
            print("Recalibrando BatchNormalization de cada modelo global...")
            for name, model in methods.items():
                self.calibrate_bn(model, x_ref)
                print(f"  ✓ {name}")

        for name, model in methods.items():
            print(f"\n{'='*60}")
            print(f"  {name}")
            print("="*60)
            self.evaluate(model, x_test, y_test)

        return methods
