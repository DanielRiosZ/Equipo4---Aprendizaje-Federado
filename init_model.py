"""
init_model.py — Ejecutar UNA SOLA VEZ antes de que cada cliente entrene.

Crea el modelo global con pesos iniciales fijos y lo guarda en models/.
Todos los clientes deben cargar este archivo como punto de partida,
garantizando que el promedio de pesos del modelo global tenga sentido.
"""

import os
import tensorflow as tf
from TheModel import build

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
os.makedirs(MODELS_DIR, exist_ok=True)

tf.random.set_seed(42)
model = build.build_it()

save_path = os.path.join(MODELS_DIR, "initial_model.keras")
model.save(save_path)
print(f"Modelo inicial guardado en: {save_path}")
print("Ahora cada cliente debe cargar este modelo antes de entrenar.")
