from __future__ import annotations

import io

import gradio as gr
import spaces
from PIL import Image

from doctors import DOCTORS, suggest_doctors
from predictor import predict_skin_disease

DISCLAIMER = (
    "Medical Disclaimer: This tool is for educational and informational purposes only "
    "and is not a substitute for professional medical diagnosis or treatment. "
    "Always consult a qualified dermatologist."
)

CITIES = ["", *sorted({d["city"] for d in DOCTORS})]


@spaces.GPU
def analyze_skin(image: Image.Image | None, city: str) -> tuple[str, str]:
    if image is None:
        return "Please upload a skin photo (JPEG, PNG, or WebP).", ""

    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    try:
        pred = predict_skin_disease(buf.getvalue())
    except ValueError as exc:
        return f"Invalid image: {exc}", ""

    doctors = suggest_doctors(pred["specialty_needed"], city.strip() or None)

    precautions_md = "\n".join(f"- {item}" for item in pred["precautions"])
    demo_note = "\n> **Demo Mode:** Running with fallback weights.\n" if pred["demo_mode"] else ""

    prediction_md = (
        f"### Predicted Condition: {pred['disease']}\n"
        f"- **Confidence:** {pred['confidence']}%\n"
        f"- **Severity:** {pred['severity']}\n"
        f"- **Device:** `{pred['device']}`\n"
        f"{demo_note}\n"
        f"{pred['summary']}\n\n"
        f"**Recommended Precautions:**\n{precautions_md}\n\n"
        f"---\n*{DISCLAIMER}*"
    )

    doctors_md = "### Recommended Dermatologists\n" + "\n\n".join(
        f"**{doc['name']}** ({doc['rating']}★) — {doc['specialty']}  \n"
        f"{doc['clinic']}, {doc['city']} | {doc['phone']}"
        for doc in doctors
    )

    return prediction_md, doctors_md


with gr.Blocks(title="AI Skin Disease Detection") as demo:
    gr.Markdown(
        "# AI Skin Disease Detection\n"
        "Upload a clear photo of the affected skin area for local PyTorch analysis and specialist recommendations."
    )
    with gr.Row():
        with gr.Column(scale=1):
            image_input = gr.Image(type="pil", label="Upload Skin Photo")
            city_input = gr.Dropdown(
                choices=CITIES,
                value="",
                allow_custom_value=True,
                label="City (optional)",
            )
            analyze_btn = gr.Button("Analyze Skin Photo", variant="primary")
        with gr.Column(scale=1):
            prediction_output = gr.Markdown(label="Prediction")
            doctors_output = gr.Markdown(label="Recommended Dermatologists")

    analyze_btn.click(
        fn=analyze_skin,
        inputs=[image_input, city_input],
        outputs=[prediction_output, doctors_output],
    )

if __name__ == "__main__":
    demo.launch()
