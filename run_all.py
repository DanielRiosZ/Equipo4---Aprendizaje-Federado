"""
run_all.py — Orquestador del flujo de Aprendizaje Federado MNIST.

Ejecuta en secuencia:
  1. División de MNIST en N_CLIENTS partes estratificadas
  2. Creación del modelo inicial compartido (mismo punto de partida para todos)
  3. Entrenamiento local de cada cliente (curvas guardadas en plots/)
  4. Agregación global: FedAvg, Weighted FedAvg y FedMedian
  5. Guardado del mejor modelo global

Uso:
    python run_all.py
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")  # Backend no interactivo: guarda imágenes sin abrir ventanas
import matplotlib.pyplot as plt

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

# ── Rutas absolutas ─────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
PLOTS_DIR  = os.path.join(BASE_DIR, "plots")

os.chdir(BASE_DIR)
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR,  exist_ok=True)

# ── Parámetros ───────────────────────────────────────────────────────────────
N_CLIENTS = 4
EPOCHS    = 10


# ── Helpers ──────────────────────────────────────────────────────────────────

def header(msg: str):
    print(f"\n{'='*60}\n  {msg}\n{'='*60}")


def save_learning_curves(history, client_id: int):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    for ax, metric in zip(axes, ["accuracy", "loss"]):
        ax.plot(history.history[metric],          label="Train",      marker="o", ms=4)
        ax.plot(history.history[f"val_{metric}"], label="Validación", marker="o", ms=4)
        ax.set_title(f"{metric.capitalize()} — Cliente {client_id}")
        ax.set_xlabel("Época")
        ax.set_ylabel(metric.capitalize())
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.suptitle(f"Curvas de Aprendizaje — Cliente {client_id}", fontsize=13)
    plt.tight_layout()
    out = os.path.join(PLOTS_DIR, f"curves_client_{client_id}.png")
    plt.savefig(out, dpi=120)
    plt.close()
    print(f"  Curvas guardadas: plots/curves_client_{client_id}.png")


def save_confusion_matrices(global_models: dict, x_test, y_test):
    fig, axes = plt.subplots(1, len(global_models), figsize=(6 * len(global_models), 5))

    for ax, (name, model) in zip(axes, global_models.items()):
        y_pred = np.argmax(model.predict(x_test, verbose=0), axis=1)
        acc    = (y_pred == y_test).mean()
        cm     = confusion_matrix(y_test, y_pred)
        ConfusionMatrixDisplay(cm, display_labels=range(10)).plot(
            ax=ax, colorbar=False, cmap="Blues"
        )
        ax.set_title(f"{name}\nAcc: {acc:.4f}", fontsize=9)

    plt.suptitle("Matrices de Confusión — Modelos Globales", fontsize=13)
    plt.tight_layout()
    out = os.path.join(PLOTS_DIR, "global_confusion_matrices.png")
    plt.savefig(out, dpi=120)
    plt.close()
    print(f"Matrices de confusión guardadas: plots/global_confusion_matrices.png")


def save_accuracy_bar(global_models: dict, x_test, y_test):
    names = list(global_models.keys())
    accs  = [
        (np.argmax(m.predict(x_test, verbose=0), axis=1) == y_test).mean()
        for m in global_models.values()
    ]

    plt.figure(figsize=(8, 4))
    bars = plt.bar(names, accs, color=["#4878d0", "#ee854a", "#6acc65"], edgecolor="white")
    plt.ylim(min(accs) - 0.05, 1.0)
    plt.ylabel("Accuracy (test set)")
    plt.title("Comparación de métodos de agregación federada")
    plt.xticks(rotation=15, ha="right")
    plt.grid(axis="y", alpha=0.3)

    for bar, acc in zip(bars, accs):
        plt.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
            f"{acc:.4f}", ha="center", va="bottom", fontsize=10
        )

    plt.tight_layout()
    out = os.path.join(PLOTS_DIR, "global_accuracy_comparison.png")
    plt.savefig(out, dpi=120)
    plt.close()
    print(f"Comparación de accuracy guardada: plots/global_accuracy_comparison.png")


# ── Paso 1: División de datos ────────────────────────────────────────────────
header("1. Dividiendo MNIST en partes locales")

from data_splitter import DataSplitter
DataSplitter(n_clients=N_CLIENTS, target_dir=DATA_DIR).run()

# ── Paso 2: Modelo inicial compartido ────────────────────────────────────────
header("2. Creando modelo inicial compartido")

from TheModel import build

tf.random.set_seed(42)
initial_model = build.build_it()
initial_path  = os.path.join(MODELS_DIR, "initial_model.keras")
initial_model.save(initial_path)
print(f"Guardado: {initial_path}")

# ── Datos de prueba comunes ───────────────────────────────────────────────────
test_data = np.load(os.path.join(DATA_DIR, "test_data.npz"))
x_test    = test_data["x_test"]
y_test    = test_data["y_test"]

# ── Paso 3: Entrenamiento local por cliente ───────────────────────────────────
for client_id in range(N_CLIENTS):
    header(f"3.{client_id}  Entrenando Cliente {client_id}")

    local   = np.load(os.path.join(DATA_DIR, f"local_data_{client_id}.npz"))
    x_train = local["x_train"]
    y_train = local["y_train"]

    print(f"  Train: {x_train.shape}  |  Test: {x_test.shape}")
    dist = {int(c): int((y_train == c).sum()) for c in range(10)}
    print(f"  Distribución: {dist}")

    # Todos los clientes parten del mismo modelo inicial
    model   = tf.keras.models.load_model(initial_path)
    history = model.fit(
        x_train, y_train,
        epochs=EPOCHS,
        validation_data=(x_test, y_test),
        verbose=1,
    )

    save_learning_curves(history, client_id)

    y_pred = np.argmax(model.predict(x_test, verbose=0), axis=1)
    print(f"\nClassification Report — Cliente {client_id}\n")
    print(classification_report(y_test, y_pred, digits=4))

    model.save(os.path.join(MODELS_DIR, f"model_{client_id}.keras"))
    print(f"  Modelo guardado: models/model_{client_id}.keras")

# ── Paso 4: Agregación global ─────────────────────────────────────────────────
header("4. Computando modelo global")

from global_aggregator import GlobalAggregator

agg = GlobalAggregator(
    models_dir=MODELS_DIR,
    metadata_path=os.path.join(DATA_DIR, "split_metadata.json"),
)
agg.load_local_models()
global_models = agg.compare_all(x_test, y_test, x_ref=x_test)

# ── Paso 5: Selección y guardado del mejor modelo ────────────────────────────
header("5. Seleccionando y guardando el mejor modelo")

accuracies = {
    name: (np.argmax(m.predict(x_test, verbose=0), axis=1) == y_test).mean()
    for name, m in global_models.items()
}
best_name  = max(accuracies, key=accuracies.get)
best_model = global_models[best_name]

print(f"Mejor método : {best_name}")
print(f"Accuracy     : {accuracies[best_name]:.4f}")

agg.save(best_model, os.path.join(BASE_DIR, "global_model.keras"))

save_confusion_matrices(global_models, x_test, y_test)
save_accuracy_bar(global_models, x_test, y_test)

# ── Resumen final ─────────────────────────────────────────────────────────────
header("COMPLETADO")
print(f"  Modelo global : global_model.keras")
print(f"  Plots         : plots/")
for name, acc in accuracies.items():
    marker = " ← elegido" if name == best_name else ""
    print(f"    {name:<40} acc={acc:.4f}{marker}")
