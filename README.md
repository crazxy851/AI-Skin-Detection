---
title: AI Skin Detection
emoji: ⚡
colorFrom: yellow
colorTo: blue
sdk: gradio
sdk_version: 6.33.0
python_version: '3.12'
app_file: app.py
pinned: false
---

# AI Skin Detection

A 100% local, offline AI Skin Disease Detection web application powered by FastAPI, Gradio, and PyTorch (`MobileNetV3-small`). Upload a skin photo to get a condition prediction, confidence score, severity level, basic care precautions, a medical disclaimer, and matching dermatologist recommendations.

## Features

- **Offline PyTorch Vision Model:** Uses `MobileNetV3-small` (`models/skin_model.pth` when present, or automatic demo-mode fallback) across 6 classes: `Acne`, `Eczema`, `Psoriasis`, `Fungal Infection`, `Rosacea`, and `Suspicious Lesion`.
- **FastAPI Backend:**
  - `GET /` — Serves the single-page web UI (`static/index.html`).
  - `GET /health` — Health check returning status, compute device (`cuda`/`cpu`), and `demo_mode`.
  - `POST /api/analyze` — Accepts an image upload (JPEG/PNG/WebP, max 5 MB) and optional `city` filter.
- **Gradio UI (`app.py`):** Hugging Face Spaces ZeroGPU interface calling `predictor.py` and `doctors.py`.
- **Dermatologist Suggestions:** Ranks matching specialists by condition and optional city (`doctors.py`).
- **Training Script:** `train.py` supports GPU/CPU fine-tuning on a local YOLOv8-formatted dataset.

## Installation

1. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # Linux/macOS
   source .venv/bin/activate
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Running the App

Start the FastAPI server with Uvicorn:
```bash
uvicorn main:app --reload
```
Then open `http://127.0.0.1:8000` in your browser.

Or run the Gradio UI:
```bash
python app.py
```

## Running Tests

```bash
pytest -v
```

> **Medical Disclaimer:** This application is for educational and informational purposes only and is not a substitute for professional medical diagnosis or treatment. Always consult a qualified dermatologist.
