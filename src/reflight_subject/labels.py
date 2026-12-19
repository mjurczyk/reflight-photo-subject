"""Label vocabularies.

SETTING_PROMPTS / ENVIRONMENT_PROMPTS are turned into text embeddings once, offline,
by ``scripts/build_label_embeddings.py`` -> ``data/label_embeddings.npz``. Inference only
runs the (small) image encoder. Edit prompts here, then re-run that script.
"""

from __future__ import annotations

# Several prompts per label; their embeddings are averaged ("prompt ensembling").
SETTING_PROMPTS: dict[str, list[str]] = {
    "portrait": [
        "a portrait photo of a person",
        "a close-up photo of a person's face",
        "a selfie of one person",
    ],
    "group": [
        "a photo of a group of people",
        "a selfie of two people together",
        "a photo of friends posing together",
    ],
    "pet": [
        "a photo of a pet",
        "a photo of a cat",
        "a photo of a dog",
    ],
    "wildlife": [
        "a wildlife photo of a wild animal",
        "a photo of a bird in nature",
    ],
    "landscape": [
        "a landscape photo of nature",
        "a scenic photo of mountains, sea or sky",
    ],
    "cityscape": [
        "a photo of a city skyline",
        "a photo of buildings and architecture",
    ],
    "street": [
        "a street photo of people in a city",
        "a photo of a busy street",
    ],
    "food": [
        "a photo of food on a plate",
        "a photo of a meal or a drink",
    ],
    "product": [
        "a product photo of an object",
        "a photo of a hand holding an object",
    ],
    "macro": [
        "a macro photo of a flower",
        "an extreme close-up photo of an insect or small detail",
    ],
    "sports": [
        "a sports photo of an athlete in action",
        "a photo of people playing a sport",
    ],
    "event": [
        "a photo of a concert or a party",
        "a photo of a crowd at an event",
    ],
    "artwork": [
        "a photo of a painting",
        "a drawing or illustration",
        "a cartoon character",
    ],
    "document": [
        "a photo of a document or a page of text",
        "a photo of a computer screen",
    ],
}

ENVIRONMENT_PROMPTS: dict[str, list[str]] = {
    "indoor": ["a photo taken indoors", "a photo inside a room"],
    "outdoor": ["a photo taken outdoors", "a photo outside in the open air"],
}

# D-FINE / COCO-80 class order (index == model output channel).
COCO_LABELS: tuple[str, ...] = (
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
)

ANIMALS = frozenset(
    {
        "bird",
        "cat",
        "dog",
        "horse",
        "sheep",
        "cow",
        "elephant",
        "bear",
        "zebra",
        "giraffe",
    }
)
VEHICLES = frozenset(
    {"bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat"}
)
FOOD = frozenset(
    {
        "banana",
        "apple",
        "sandwich",
        "orange",
        "broccoli",
        "carrot",
        "hot dog",
        "pizza",
        "donut",
        "cake",
        "bowl",
        "cup",
        "wine glass",
        "bottle",
    }
)
# Big furniture / fixtures: almost never what the photographer wants in focus.
BACKGROUND = frozenset(
    {
        "chair",
        "couch",
        "bed",
        "dining table",
        "toilet",
        "sink",
        "refrigerator",
        "oven",
        "microwave",
        "bench",
        "potted plant",
        "tv",
        "traffic light",
        "fire hydrant",
        "stop sign",
        "parking meter",
    }
)


def label_group(label: str) -> str:
    if label == "person":
        return "person"
    if label in ANIMALS:
        return "animal"
    if label in VEHICLES:
        return "vehicle"
    if label in FOOD:
        return "food"
    if label in BACKGROUND:
        return "background"
    if label == "salient region":
        return "salient"
    return "object"
