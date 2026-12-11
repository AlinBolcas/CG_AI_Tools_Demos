"""aibrush_enhance_picture.py - turn a clay render of the view into a picture with more detail, through the ArX
image route (Flare), then cut its ground away so Hi3D frames the subject.

    python3 aibrush_enhance_picture.py <clay.png> <out.png> "<subject, e.g. a rhino>" [look]

look: bronze (default: a blockout carved into an Arvolve bronze) or crisp (a finished model, every form sharpened
and resolved in light grey, for an iteration pass on a generated asset).

Keys come from the environment (ARX_API_KEY, optional ARX_API_URL) and are never printed. One image per call.
"""

import base64
import io
import json
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as nd

MODEL = "openai/gpt-image-2.6-flare"

# Structured prompts (Task, Rules, Output). Keep the view and the silhouette: Hi3D lifts this picture onto the mesh,
# so anything that moves the outline would fight the geometry.
BRONZE = """# Task
Turn this clay render of {subject} into a finished bronze sculpture of the same piece, photographed the same way.

# Rules
- Keep the exact silhouette, pose, proportions, camera and framing; only the surface changes.
- Sculpted detail carved into every form, deep enough to read as geometry under raking light.
- Arvolve sculpture language: forms as distilled momentum, surfaces like frozen turbulence with sweeping planes and spiral eddies.
- Patinated bronze, crisp studio light, plain flat black background, no floor, no shadow on the ground.

# Output
One image of the whole piece, same view and size as the input."""

CRISP = """# Task
Turn this clay render of {subject} into a finished studio photograph of the same object, modelled to the highest
standard, in a light grey matte material.

# Rules
- Keep the exact silhouette, pose, proportions, camera and framing; only the surface detail changes.
- Every form crisp and resolved: sharp, even bevels, clean flat faces, smooth confident curves, and the finest
  sculpted detail on small parts, deep enough to read as geometry.
- One uniform light grey matte surface: no texture, colour or gloss. Soft even studio light that reads every edge.
- Plain flat black background, no floor, no shadow on the ground.

# Output
One image of the whole piece, same view and size as the input."""
PROMPTS = {"bronze": BRONZE, "crisp": CRISP}


def env():
    key = os.environ.get("ARX_API_KEY")
    if not key:
        sys.exit("Set ARX_API_KEY (an ArX API key, arvolve.ai) to use the AI-enhanced picture.")
    return os.environ.get("ARX_API_URL", "https://api.arvolve.ai").rstrip("/"), key


def cut(img: Image.Image, look: str = "bronze") -> Image.Image:
    """Alpha from a dark plain ground. bronze: bright or coloured pixels, closed, holes filled, largest piece.
    crisp (light grey on black): every lit piece that is not a speck, open shapes left open (lettering, a 4's eye)."""
    a = np.asarray(img.convert("RGB")).astype(np.float32) / 255
    mx, mn = a.max(-1), a.min(-1)
    if look == "crisp":
        m = nd.binary_closing(mx > 0.07, structure=np.ones((3, 3)))
        lab, n = nd.label(m)
        sizes = nd.sum(m, lab, range(1, n + 1)) if n else np.zeros(0)
        m = np.isin(lab, 1 + np.nonzero(sizes >= 5e-4 * m.size)[0])
    else:
        m = (((mx - mn) / np.maximum(mx, 1e-3) > 0.16) & (mx > 0.10)) | (mx > 0.30)
        m = nd.binary_fill_holes(nd.binary_closing(m, structure=np.ones((9, 9))))
        lab, n = nd.label(m)
        if n:
            m = lab == 1 + int(np.argmax(nd.sum(m, lab, range(1, n + 1))))
    alpha = (nd.gaussian_filter(nd.binary_opening(m, np.ones((5, 5))).astype(np.float32), 1.0) * 255).astype(np.uint8)
    return Image.fromarray(np.dstack([(a * 255).astype(np.uint8), alpha]))


def main():
    src, out, subject = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    look = sys.argv[4] if len(sys.argv) > 4 else "bronze"
    clay = Image.open(src).convert("RGBA")
    flat = Image.new("RGBA", clay.size, (0, 0, 0, 255))
    flat.alpha_composite(clay)  # the model sees the clay on black, like the result it should return
    buf = io.BytesIO()
    flat.convert("RGB").save(buf, "PNG")
    data_uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    url, key = env()
    body = {"prompt": PROMPTS[look].format(subject=subject), "provider": "replicate", "model": MODEL, "quality": "medium",
            "aspect_ratio": "1:1", "input_images": [data_uri]}
    req = urllib.request.Request(f"{url}/image/generate", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "X-API-Key": key,
                                          "Authorization": f"Bearer {key}"}, method="POST")
    with urllib.request.urlopen(req, timeout=600) as r:
        res = json.loads(r.read())
    link = (res.get("urls") or [None])[0] or res.get("url") or res.get("image_url")
    if not link:
        raise SystemExit(f"[enhance] no image in the reply: {list(res)}")
    with urllib.request.urlopen(link, timeout=300) as r:
        img = Image.open(io.BytesIO(r.read()))
    out.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(out.with_name(out.stem + "_raw.png"))
    cut(img, look).resize(clay.size, Image.LANCZOS).save(out)
    print(f"[enhance] {out} ({MODEL}, medium, {look})")  # debug


if __name__ == "__main__":
    main()
