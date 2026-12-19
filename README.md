---
title: Reflight Photo Subject
emoji: 🎯
colorFrom: yellow
colorTo: red
sdk: gradio
python_version: "3.12"
app_file: app.py
pinned: false
license: apache-2.0
---

# Reflight Photo Subject

Determine [setting], [parts], and [subject] of from a 2D photograph.

## Spec

Built to run on non-GPU / weak hardware. Compatible with server-side pipelines / Hetzner / headless estimations.

The first call downloads the weights (~100MB.)

## Usage

```python
from reflight_subject import analyze

r = analyze("photo.jpg")                   # accepts a path, PIL.Image or RGB numpy array
r.setting.label, r.setting.environment
r.parts
r.subject.bbox, r.subject.focus_point
r.subject.reason
r.subject.mask
r.to_dict()
```

To keep the models loaded between calls, or to change options, create an `Analyzer` yourself:

```python
from reflight_subject import Analyzer

analyzer = Analyzer(use_depth=False, threads=2)
result = analyzer.analyze(img, steps={"setting"})
```

## Typings

```ts
// FIXME Add proper TypeScript-based typings definition here for output
```

## Installation

```bash
pip install "reflight-subject @ git+https://github.com/<you>/reflight-photo-subject"
```

Manually download models:

```bash
reflight-subject download --model-dir ./models # one-time run
```

Use `Analyzer(model_dir="./models")` or pass `--model-dir ./models`.

## CLI

```bash
reflight-subject samples/*.jpg > output.json
```

## Performance Estimates

Measured on Apple M1 Pro (CPU), default settings, 1024 px resolution:

| | Time per photo (full mem available) | Time per photo (shared mem) | Peak RAM |
|---|---|---|---|
| everything | ~430 ms | ~650–850 ms | ~560 MB |
| `use_depth=False` | ~370 ms | ~650 ms | ~520 MB |

## Subject Classes

```txt
// FIXME Add 1 by 1 list of currently handled subjects
```