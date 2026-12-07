from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from doctors import suggest_doctors
from predictor import _DEVICE, _DEMO_MODE, predict_skin_disease

STATIC_DIR = Path("static")
INDEX_FILE = STATIC_DIR / "index.html"

app = FastAPI(title="AI Skin Disease Detection", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

DISCLAIMER = (
    "⚠️ Medical Disclaimer: This tool is for informational purposes only and is NOT "
    "a substitute for professional medical diagnosis or treatment. Always consult a "
    "qualified dermatologist or healthcare provider."
)


@app.get("/")
async def serve_ui() -> FileResponse:
    return FileResponse(str(INDEX_FILE), media_type="text/html")


@app.get("/health")
async def health() -> JSONResponse:
    return JSONResponse({"status": "ok", "device": str(_DEVICE), "demo_mode": _DEMO_MODE})


@app.post("/api/analyze")
async def analyze(
    file: UploadFile = File(...),
    city: str | None = Form(None),
) -> JSONResponse:
    image_bytes = await file.read()

    try:
        result = predict_skin_disease(image_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}")

    doctors = suggest_doctors(condition=result["specialty_needed"], city=city)

    return JSONResponse({
        **result,
        "disclaimer": DISCLAIMER,
        "doctors": doctors,
    })
