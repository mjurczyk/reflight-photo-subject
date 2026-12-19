"""Debug overlay: parts (thin boxes), subject (mask tint + thick box), focus point."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from .image import ImageInput, load_rgb
from .types import Result

SUBJECT = (255, 196, 0)
PART = (80, 200, 255)
FACE = (140, 255, 140)


def draw(image: ImageInput, result: Result) -> Image.Image:
    rgb = load_rgb(image).copy()
    if result.subject is not None:
        m = result.subject.mask
        rgb[m] = (0.6 * rgb[m] + 0.4 * np.array(SUBJECT)).astype(np.uint8)
    im = Image.fromarray(rgb)
    d = ImageDraw.Draw(im)
    lw = max(2, round(max(im.size) / 400))

    for p in result.parts:
        color = FACE if p.label == "face" else PART
        d.rectangle(p.bbox, outline=color, width=lw)
        d.text(
            (p.bbox[0] + 2 * lw, p.bbox[1] + lw), f"{p.label} {p.score:.2f}", fill=color
        )

    if result.subject is not None:
        s = result.subject
        d.rectangle(s.bbox, outline=SUBJECT, width=2 * lw)
        x, y = s.focus_point
        r = 6 * lw
        d.ellipse((x - r, y - r, x + r, y + r), outline=(255, 0, 0), width=lw)
        d.line((x - 2 * r, y, x + 2 * r, y), fill=(255, 0, 0), width=lw)
        d.line((x, y - 2 * r, x, y + 2 * r), fill=(255, 0, 0), width=lw)

    if result.setting is not None:
        st = result.setting
        d.text(
            (3 * lw, 3 * lw),
            f"{st.label} {st.confidence:.2f} · {st.environment}",
            fill=(255, 255, 255),
        )
    return im
