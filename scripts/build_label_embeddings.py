"""Regenerate src/reflight_subject/data/label_embeddings.npz.

Dev-only. Runs the MobileCLIP text encoder over the prompts in labels.py so that
inference never needs the text encoder or a tokenizer.

    uv pip install -e ".[labels]"
    python scripts/build_label_embeddings.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from reflight_subject.labels import ENVIRONMENT_PROMPTS, SETTING_PROMPTS
from reflight_subject.runtime import MODELS, create_session, model_path

CONTEXT_LENGTH = 77  # the text encoder's fixed sequence length
OUT = (
    Path(__file__).resolve().parents[1]
    / "src/reflight_subject/data/label_embeddings.npz"
)


def encode(
    session, tokenizer: Tokenizer, prompts: dict[str, list[str]]
) -> tuple[list[str], np.ndarray]:
    names, embeds = [], []
    for name, texts in prompts.items():
        vecs = []
        for text in texts:
            tokens = tokenizer.encode(text).ids[:CONTEXT_LENGTH]
            ids = np.zeros((1, CONTEXT_LENGTH), dtype=np.int64)  # open_clip pads with 0
            ids[0, : len(tokens)] = tokens
            (vec,) = session.run(None, {"input_ids": ids})
            vecs.append(vec[0] / np.linalg.norm(vec[0]))
        mean = np.mean(vecs, axis=0)
        names.append(name)
        embeds.append(mean / np.linalg.norm(mean))
    return names, np.stack(embeds).astype(np.float32)


def main() -> None:
    session = create_session(model_path("clip_text"))
    tokenizer = Tokenizer.from_file(model_path("clip_tokenizer"))
    setting_names, setting = encode(session, tokenizer, SETTING_PROMPTS)
    env_names, env = encode(session, tokenizer, ENVIRONMENT_PROMPTS)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT,
        setting_names=np.array(setting_names),
        setting=setting,
        environment_names=np.array(env_names),
        environment=env,
        clip_revision=np.array(MODELS["clip_text"].revision),
    )
    print(f"wrote {OUT} ({len(setting_names)} settings, {len(env_names)} environments)")


if __name__ == "__main__":
    main()
