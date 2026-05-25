# Aprendizaje Federado — MNIST | Equipo 4

Implementación de un flujo completo de **Federated Learning** sobre la base de datos MNIST, usando TensorFlow y una arquitectura ResNet-style con conexiones residuales.

## Integrantes

Equipo 4 — Cloud Computing

| Nombre | Matrícula |
|---|---|
| Daniel Ríos Zúñiga | A01174445 |
| Rolando Ruiz Martínez | A00835733 |
| Ricardo Marín Pérez | A01174384 |
| Ana Camila Saavedra Casillas | A01252957 |

## Descripción

El aprendizaje federado permite entrenar un modelo global sin centralizar los datos. Cada cliente entrena un modelo local con su subconjunto de datos y solo comparte los pesos resultantes. El servidor agrega esos pesos para construir el modelo global.

```
Servidor
  ├── Distribuye initial_model.keras (mismo punto de partida para todos)
  │
  ├── Cliente 0 → entrena localmente → model_0.keras
  ├── Cliente 1 → entrena localmente → model_1.keras
  ├── Cliente 2 → entrena localmente → model_2.keras
  └── Cliente 3 → entrena localmente → model_3.keras
        ↓
  GlobalAggregator → FedAvg / Weighted FedAvg / FedMedian
        ↓
  global_model.keras
```

## Arquitectura del modelo

`TheModel.py` define un **ResNet-style CNN** con conexiones residuales, distinto al CNN secuencial del ejemplo de clase:

| Característica | Ejemplo de clase | Nuestro modelo |
|----------------|-----------------|----------------|
| Tipo | Sequential CNN | Functional API con skip connections |
| Normalización | Ninguna | BatchNormalization en cada bloque |
| Pooling | MaxPooling2D × 2 | GlobalAveragePooling2D (final) |
| Regularización | Ninguna | Dropout(0.3) |
| Concepto | Forward puro | Residual learning |

## Métodos de agregación

Implementados en `global_aggregator.py`:

| Método | Descripción | Referencia |
|--------|-------------|-----------|
| **FedAvg** | Media simple de los pesos de todos los clientes | McMahan et al., 2017 |
| **Weighted FedAvg** | Media ponderada por cantidad de muestras de cada cliente | McMahan et al., 2017 |
| **FedMedian** | Mediana coordinada — robusta a clientes con entrenamiento deficiente | Yin et al., 2018 |

> **Nota sobre BatchNormalization:** el promedio de pesos de modelos con BN deja las running stats (media/varianza móviles) inconsistentes con los gamma/beta promediados, causando que el modelo colapse a predecir una sola clase. Se aplica una calibración post-averaging (`calibrate_bn`) que pasa datos de referencia en `training=True` para restaurar estadísticas coherentes.

## Resultados

| Método | Accuracy (test set) |
|--------|-------------------|
| FedAvg | 96.48% |
| Weighted FedAvg | 96.48% |
| **FedMedian** | **97.21%** |

FedAvg y Weighted FedAvg producen el mismo resultado porque la división estratificada asigna exactamente 15,000 muestras a cada cliente (pesos uniformes). FedMedian supera a FedAvg en +0.73% gracias a su robustez frente a la varianza entre los óptimos locales de cada cliente.

## Estructura del repositorio

```
├── Orig/                        # Código de referencia del profesor
│   ├── TheModel.py
│   └── local_training.ipynb
│
├── TheModel.py                  # Modelo global (ResNet-style CNN)
├── global_aggregator.py         # FedAvg + Weighted FedAvg + FedMedian
├── init_model.py                # Genera el modelo inicial compartido
├── run_all.py                   # Orquestador: corre el flujo completo
│
├── local_training_0.ipynb       # Training loop — Cliente 0
├── local_training_1.ipynb       # Training loop — Cliente 1
├── local_training_2.ipynb       # Training loop — Cliente 2
├── local_training_3.ipynb       # Training loop — Cliente 3
├── global_model.ipynb           # Agregación y comparación de métodos
│
└── requirements.txt
```

> Los directorios `data/`, `models/` y `plots/` son generados localmente y no se incluyen en el repositorio.

## Instalación

```bash
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

Registrar el kernel para Jupyter en VS Code:

```bash
python -m ipykernel install --user --name mnist-federated --display-name "Python (mnist-federated)"
```

## Uso

### Opción A — Orquestador automático

Corre todo el flujo con un solo comando:

```bash
python run_all.py
```

### Opción B — Paso a paso

```bash
# 1. Dividir MNIST en 4 partes (ejecutar solo una vez, archivo confidencial)
python data_splitter.py

# 2. Crear el modelo inicial compartido
python init_model.py

# 3. Cada integrante abre su notebook y lo ejecuta completo
#    local_training_0.ipynb  →  CLIENT_ID = 0
#    local_training_1.ipynb  →  CLIENT_ID = 1
#    local_training_2.ipynb  →  CLIENT_ID = 2
#    local_training_3.ipynb  →  CLIENT_ID = 3

# 4. Abrir global_model.ipynb y ejecutar todo
```

## Dependencias

| Paquete | Versión |
|---------|---------|
| tensorflow | 2.15.0 |
| numpy | 1.26.4 |
| scikit-learn | 1.8.0 |
| matplotlib | 3.10.8 |
| ipykernel | 7.2.0 |
