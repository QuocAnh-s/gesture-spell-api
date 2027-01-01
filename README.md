# Gesture Spell API (`gesture-spell-api`)

[![Live Browser Demo](https://img.shields.io/badge/Live%20Demo-Draw%20Spells%20in%20Browser-38bdf8?style=flat-square&logo=googlechrome&logoColor=white)](https://quocanh-s.github.io/gesture-spell-api/)
[![CI](https://github.com/QuocAnh-s/gesture-spell-api/actions/workflows/ci.yml/badge.svg)](https://github.com/QuocAnh-s/gesture-spell-api/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![Zero TensorFlow](https://img.shields.io/badge/Runtime-Pure%20NumPy%20(Zero%20TF)-10b981?style=flat-square)
![Docker](https://img.shields.io/badge/Deploy-Docker%20%2F%20FastAPI-2496ED?style=flat-square&logo=docker&logoColor=white)

An **ultra-lightweight, zero-TensorFlow gesture recognition microservice** powering spell-casting for the 2D Tower Defense game [**Vệ Binh Cổ Thạch**](https://github.com/phamdangkhoa230305/VeBinhCoThach).

It extracts the trained 3-layer Quick, Draw! CNN (**220,903 parameters · 803 KB**) into a **pure-NumPy vectorized inference engine**, eliminates the ~500 MB TensorFlow runtime dependency, adds a **multi-signal out-of-distribution (OOD) stroke rejection guard**, and provides an **interactive HTML5 Drawing Canvas Web UI** alongside Unity-compatible REST endpoints.

> **[🌐 Try the Live Interactive Demo (Zero Install · Runs in Your Browser)](https://quocanh-s.github.io/gesture-spell-api/)** — draws directly on an HTML5 Canvas and executes the exact 220,903-parameter CNN (`862.9 KB` Float32 binary) client-side in ~10 ms on desktop or mobile.

---

## Why This Upgrade?

In the original game backend, serving an **862 KB** CNN required shipping full **TensorFlow** inside Docker (~500+ MB image & slow free-tier cold starts), and the rubric noted that **out-of-distribution / scribbled stroke rejection** was still an open limitation.

| Aspect | Original Backend (`VeBinhCoThach`) | Upgraded Microservice (`gesture-spell-api`) |
| :--- | :---: | :---: |
| **Inference Runtime** | TensorFlow / Keras (~500+ MB deps) | **Pure NumPy + Pillow (~20 MB deps)** |
| **CPU Latency (50 runs)** | Heavy TF cold-start + ~15–40 ms | **2.71 ms mean** (`1.89 ms` min · **~368 req/s**) |
| **Model Weights** | `gesture.keras` (900 KB) | Verified SHA-256 → `gesture_cnn_weights.npz` (**803.5 KB**) |
| **OOD Stroke Guard** | Confidence threshold (`≥ 0.55`) only | **Confidence + Normalized Entropy + Top-2 Margin + Ink Ratio** |
| **Interactive Demo** | Requires Unity client / APK | **Built-in HTML5 Drawing Canvas UI** (`http://127.0.0.1:8000`) |
| **Unity Compatibility** | `POST /predict?request_id=...` | **100% backward-compatible** + `/api/v1/predict` (JSON & Multipart) |

---

## Architecture

```mermaid
flowchart LR
    A["HTML5 Canvas / Unity APK\n(PNG Stroke)"] --> B["Preprocessing Contract\n(White Alpha Composite -> Invert -> Tight Crop + 15% Pad -> 64×64)"]
    B --> C["Pure-NumPy 3-Layer CNN\n(Conv5×5/24 -> Pool -> Conv3×3/36 -> Pool -> Conv3×3/48 -> Pool -> Dense64 -> Softmax3)"]
    C --> D["OOD Rejection Guard\n(Conf ≥ 0.55 · Entropy ≤ 0.65 · Margin ≥ 0.20 · Ink Ratio)"]
    D --> E["Spell Response JSON\n(☄️ Meteor | 🌪️ Wind | 🛡️ Barrier | Rejected)"]
```

### Spell Symbol Mapping

| Drawn Rune | Class Label | In-Game Spell | Effect in *Vệ Binh Cổ Thạch* |
| :---: | :---: | :--- | :--- |
| **△ Triangle** | `meteor` | **Meteor Strike** (*Thiên Thạch*) | Global AoE meteor impact across all lanes |
| **⚡ Zigzag** | `wind` | **Gale Storm** (*Bão Gió*) | Knocks up and slows all active enemies |
| **◯ Circle** | `barrier` | **Arcane Barrier** (*Kết Giới*) | Shields the fortress against incoming damage |

---

## Model Evaluation (Quick, Draw! Held-Out Test Set — 4,500 Images)

Trained on **366,118** deduplicated Google Quick, Draw! bitmap samples (`triangle`, `zigzag`, `circle`), evaluated on **4,500** held-out test images (1,500 per class):

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **`meteor` (triangle)** | 99.12% | 97.27% | 98.18% | 1,500 |
| **`wind` (zigzag)** | 96.91% | 98.40% | 97.65% | 1,500 |
| **`barrier` (circle)** | 98.21% | 98.53% | 98.37% | 1,500 |
| **Overall / Macro** | **98.07% Acc** | — | **98.07% Macro F1** | **4,500** |

| Confusion Matrix (4,500 test images) | Training & Validation Learning Curves |
| :---: | :---: |
| ![Confusion Matrix](docs/confusion-matrix.png) | ![Learning Curves](docs/learning-curves.png) |

---

## Quickstart

### 1. Run Locally with Zero TensorFlow (Only NumPy + Pillow)

```bash
git clone https://github.com/QuocAnh-s/gesture-spell-api.git
cd gesture-spell-api
pip install -r requirements.txt

# Windows PowerShell
$env:PYTHONPATH="src"; python -m gesture_spell_api serve --host 127.0.0.1 --port 8000

# Linux / macOS
PYTHONPATH=src python -m gesture_spell_api serve --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** in your browser and draw a **Triangle**, **Zigzag**, or **Circle** directly on the canvas (or click the 1-click Demo buttons).

### 2. Run CPU Benchmark & Re-Export Weights

```bash
# Benchmark pure-NumPy CNN latency on CPU
PYTHONPATH=src python -m gesture_spell_api benchmark --runs 50

# Verify SHA-256 checksum & re-export gesture.keras -> gesture_cnn_weights.npz
python scripts/export_keras_weights.py
```

### 3. Containerized Production Deployment (FastAPI + Docker)

```bash
docker compose up --build
# Interactive Canvas: http://localhost:8000/
# Swagger OpenAPI  : http://localhost:8000/docs
```

---

## Running Tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
# or
PYTHONPATH=src pytest -v
```

---

## Game Context & Credits

<p align="center">
  <img src="docs/main-menu.png" alt="Ve Binh Co Thach — Unity 2D Tower Defense Game" width="72%" />
</p>

- **Original Team Game Project:** [**Vệ Binh Cổ Thạch**](https://github.com/phamdangkhoa230305/VeBinhCoThach) — 2D Tower Defense (Unity 6000 URP 2D, ARCore, CNN Gesture Recognition, FastAPI, Docker, Adafruit IO), primary game repository maintained by **Pham Dang Khoa** alongside team members.
- **Dataset:** [Google Quick, Draw! Dataset](https://github.com/googlecreativelab/quickdraw-dataset) (CC BY 4.0).
- **Standalone Zero-TF Inference Microservice (`gesture-spell-api`):** Huynh Quoc Anh (`QuocAnh-s`) — pure-Python HDF5 weight extraction with SHA-256 verification, vectorized NumPy Conv2D/MaxPool2D engine, multi-signal OOD stroke rejection, HTML5 Drawing Canvas UI, unified FastAPI/HTTP service, Docker setup, and automated CI test suite.
