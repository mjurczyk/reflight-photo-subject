"""Hugging Face Space demo. All logic lives in the `reflight_subject` package; this file
only wires it to Gradio. The JSON output is also available via the Space API
(`gradio_client`, api_name="/analyze")."""

import sys
from pathlib import Path

# Spaces install requirements.txt before the repo is copied in, so import from src/ directly.
sys.path.insert(0, str(Path(__file__).parent / "src"))

import gradio as gr  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from reflight_subject import Analyzer  # noqa: E402
from reflight_subject.image import load_rgb  # noqa: E402

analyzer = Analyzer()


def focus_overlay(image_path: str, result) -> Image.Image:
    """Original photo + subject box (thin, yellow) + red dot on the focus point."""
    im = Image.fromarray(load_rgb(image_path))
    if result.subject is None:
        return im
    d = ImageDraw.Draw(im)
    s = max(im.size) / 1000
    d.rectangle(result.subject.bbox, outline=(255, 196, 0), width=max(2, round(3 * s)))
    x, y = result.subject.focus_point
    r = max(6, round(14 * s))
    d.ellipse(
        (x - r, y - r, x + r, y + r),
        fill=(255, 0, 0),
        outline=(255, 255, 255),
        width=max(2, round(3 * s)),
    )
    return im


def run(image_path: str | None):
    if image_path is None:
        return None, None
    result = analyzer.analyze(image_path)
    return focus_overlay(image_path, result), result.to_dict()


with gr.Blocks(title="Reflight photo subject") as demo:
    gr.Markdown(
        "## Reflight photo subject\n"
        "Photo -> Setting , Subject , Focus\n\n"
        "[📸 Live Preview](https://apps.apple.com/us/app/reflight-neo/id6738710429)"
    )
    with gr.Row():
        inp = gr.Image(
            type="filepath",
            label="Photo (drag & drop)",
            sources=["upload", "clipboard"],
        )
        out_img = gr.Image(label="Subject & focus point", format="jpeg")
    out_json = gr.JSON(label="Result")
    inp.change(run, inputs=inp, outputs=[out_img, out_json], api_name="analyze")

if __name__ == "__main__":
    demo.launch()
