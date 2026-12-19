---
title: Reflight Photo Subject
emoji: 📸
colorFrom: gray
colorTo: purple
sdk: gradio
python_version: "3.12"
app_file: app.py
pinned: false
license: mit
---

# Reflight Photo Subject

Determine [setting], [parts], and [subject] of from a 2D photograph.

[📸 Live Preview](https://apps.apple.com/us/app/reflight-neo/id6738710429) | [🤗 Space](https://huggingface.co/spaces/mjurczyk/reflight-photo-subject)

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
type SettingLabel =
  | "portrait" | "group" | "pet" | "wildlife" | "landscape" | "cityscape" | "street"
  | "food" | "product" | "macro" | "sports" | "event" | "artwork" | "document";

interface Setting {
  label: SettingLabel;
  confidence: number;
  environment: "indoor" | "outdoor";
  environment_confidence: number;
  scores: Record<SettingLabel, number>;
}

interface Part {
  label: string;
  score: number;
  bbox: [x0: number, y0: number, x1: number, y1: number];
  bbox_norm: [x0: number, y0: number, x1: number, y1: number];
}

interface Subject {
  label: string;
  bbox: [x0: number, y0: number, x1: number, y1: number];
  bbox_norm: [x0: number, y0: number, x1: number, y1: number];
  focus_point: [x: number, y: number];
  focus_point_norm: [x: number, y: number];
  confidence: number;
  reason: string;
  members: Part[];
}

interface Result {
  size: [width: number, height: number];
  setting: Setting | null;
  parts: Part[];
  subject: Subject | null;
  timings_ms: Partial<Record<
    "load" | "setting" | "detect" | "faces" | "saliency" | "depth" | "subject" | "total",
    number
  >>;
}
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
person
bicycle
car
motorcycle
airplane
bus
train
truck
boat
traffic light
fire hydrant
stop sign
parking meter
bench
bird
cat
dog
horse
sheep
cow
elephant
bear
zebra
giraffe
backpack
umbrella
handbag
tie
suitcase
frisbee
skis
snowboard
sports ball
kite
baseball bat
baseball glove
skateboard
surfboard
tennis racket
bottle
wine glass
cup
fork
knife
spoon
bowl
banana
apple
sandwich
orange
broccoli
carrot
hot dog
pizza
donut
cake
chair
couch
potted plant
bed
dining table
toilet
tv
laptop
mouse
remote
keyboard
cell phone
microwave
oven
toaster
sink
refrigerator
book
clock
vase
scissors
teddy bear
hair drier
toothbrush
salient region
group
```