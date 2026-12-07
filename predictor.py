from __future__ import annotations

import io
import os
import random
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image, UnidentifiedImageError
from torchvision import models, transforms

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MODEL_PATH = Path("models/skin_model.pth")
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
MAX_BYTES = 5 * 1024 * 1024  # 5 MB

CLASSES: list[str] = [
    "Acne",
    "Eczema",
    "Psoriasis",
    "Fungal Infection",
    "Rosacea",
    "Suspicious Lesion",
]

CLASS_META: dict[str, dict] = {
    "Acne": {
        "severity": "Mild–Moderate",
        "summary": "Acne is a common skin condition caused by clogged pores, bacteria, and excess oil.",
        "precautions": [
            "Wash face gently twice daily with a mild cleanser.",
            "Avoid touching or popping pimples.",
            "Use non-comedogenic moisturiser and sunscreen.",
            "Stay hydrated and maintain a low-glycaemic diet.",
        ],
        "specialty_needed": "Acne",
    },
    "Eczema": {
        "severity": "Mild–Severe",
        "summary": "Eczema (atopic dermatitis) causes dry, itchy, inflamed skin often triggered by allergens or stress.",
        "precautions": [
            "Moisturise frequently with fragrance-free emollients.",
            "Avoid known triggers (dust, pet dander, harsh soaps).",
            "Wear soft, breathable fabrics.",
            "Take short, lukewarm showers.",
        ],
        "specialty_needed": "Eczema",
    },
    "Psoriasis": {
        "severity": "Moderate–Severe",
        "summary": "Psoriasis is a chronic autoimmune condition causing rapid skin cell buildup and scaly patches.",
        "precautions": [
            "Keep skin well moisturised to reduce scaling.",
            "Avoid triggers: stress, smoking, alcohol, skin injury.",
            "Get moderate sun exposure under medical guidance.",
            "Follow prescribed topical or systemic therapy.",
        ],
        "specialty_needed": "Psoriasis",
    },
    "Fungal Infection": {
        "severity": "Mild–Moderate",
        "summary": "Fungal skin infections (ringworm, athlete's foot) are caused by dermatophytes thriving in warm, moist areas.",
        "precautions": [
            "Keep affected area clean and dry.",
            "Avoid sharing towels, footwear, or clothing.",
            "Wear breathable cotton clothing.",
            "Complete full course of antifungal treatment.",
        ],
        "specialty_needed": "Fungal infection",
    },
    "Rosacea": {
        "severity": "Mild–Moderate",
        "summary": "Rosacea is a chronic condition causing facial redness, visible blood vessels, and sometimes pimples.",
        "precautions": [
            "Use gentle, fragrance-free skincare products.",
            "Apply broad-spectrum SPF 30+ sunscreen daily.",
            "Identify and avoid personal triggers (spicy food, alcohol, heat).",
            "Consult a dermatologist for prescription topicals.",
        ],
        "specialty_needed": "Rosacea",
    },
    "Suspicious Lesion": {
        "severity": "High — Seek Medical Attention",
        "summary": "An unusual skin lesion that may warrant professional evaluation to rule out melanoma or other skin cancers.",
        "precautions": [
            "Do NOT ignore or self-treat this lesion.",
            "Schedule a dermatology appointment as soon as possible.",
            "Monitor for changes in size, shape, colour, or bleeding.",
            "Protect the area from sun exposure.",
        ],
        "specialty_needed": "Suspicious lesion",
    },
}

# ---------------------------------------------------------------------------
# Transform pipeline
# ---------------------------------------------------------------------------
_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# ---------------------------------------------------------------------------
# Model initialisation (cached at import time)
# ---------------------------------------------------------------------------
_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_DEMO_MODE = True


def _build_model() -> nn.Module:
    """Build MobileNetV3-small with 6-class head."""
    net = models.mobilenet_v3_small(weights=None)
    in_features = net.classifier[-1].in_features
    net.classifier[-1] = nn.Linear(in_features, len(CLASSES))
    return net


_MODEL: nn.Module = _build_model()

if MODEL_PATH.exists():
    try:
        state = torch.load(MODEL_PATH, map_location=_DEVICE, weights_only=True)
        _MODEL.load_state_dict(state)
        _DEMO_MODE = False
    except Exception:
        _DEMO_MODE = True  # corrupted weights — fall back to demo

_MODEL.to(_DEVICE)
_MODEL.eval()

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def predict_skin_disease(image_bytes: bytes) -> dict:
    """
    Validate image bytes and return prediction JSON.
    Raises ValueError for invalid images (triggers HTTP 400).
    """
    if len(image_bytes) > MAX_BYTES:
        raise ValueError("Image exceeds 5 MB limit.")

    try:
        img = Image.open(io.BytesIO(image_bytes))
    except UnidentifiedImageError:
        raise ValueError("Cannot identify image file. Upload JPEG, PNG, or WebP.")

    if img.format not in ALLOWED_FORMATS:
        raise ValueError(f"Unsupported format '{img.format}'. Use JPEG, PNG, or WebP.")

    img = img.convert("RGB")
    tensor = _TRANSFORM(img).unsqueeze(0).to(_DEVICE)

    with torch.no_grad():
        logits = _MODEL(tensor)           # (1, 6)
        probs = torch.softmax(logits, dim=1)[0]

    if _DEMO_MODE:
        # In demo mode produce a reproducible but visually varied distribution
        # so the UI looks alive without trained weights.
        seed = sum(image_bytes[:64])
        rng = random.Random(seed)
        raw = [rng.random() for _ in CLASSES]
        total = sum(raw)
        probs_list = [v / total for v in raw]
        idx = probs_list.index(max(probs_list))
        confidence = round(probs_list[idx] * 100, 1)
    else:
        idx = int(torch.argmax(probs).item())
        confidence = round(float(probs[idx].item()) * 100, 1)

    disease = CLASSES[idx]
    meta = CLASS_META[disease]

    return {
        "disease": disease,
        "confidence": confidence,
        "severity": meta["severity"],
        "summary": meta["summary"],
        "precautions": meta["precautions"],
        "specialty_needed": meta["specialty_needed"],
        "demo_mode": _DEMO_MODE,
        "device": str(_DEVICE),
    }
