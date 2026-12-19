"""Model registry, weight fetching and ONNX Runtime session creation.

Weights are never bundled: they are fetched from the Hugging Face Hub on first use
(pinned to a commit so results can't drift) and cached in the standard HF cache.
Set ``model_dir`` to a folder containing the same relative paths to run fully offline.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelSpec:
    repo_id: str
    filename: str
    revision: str
    license: str


# Everything here is CPU-friendly: ~119 MB of inference weights in total (92 MB without depth).
MODELS: dict[str, ModelSpec] = {
    # (a) MobileCLIP-S0 image encoder, zero-shot setting classification.
    "clip_vision": ModelSpec(
        "Xenova/mobileclip_s0",
        # fp32 (45.5 MB). int8 is NOT usable: its embeddings barely correlate with the
        # text embeddings. fp16 is accurate but ORT upcasts it on CPU and ends up using
        # ~2x the RAM of fp32 at the same speed.
        "onnx/vision_model.onnx",
        "757d59c9c6870a76a4b0306f05f5061bca15c39f",
        "Apple ML Research Model License",
    ),
    # Only used offline by scripts/build_label_embeddings.py, never at inference time.
    "clip_text": ModelSpec(
        "Xenova/mobileclip_s0",
        "onnx/text_model.onnx",
        "757d59c9c6870a76a4b0306f05f5061bca15c39f",
        "Apple ML Research Model License",
    ),
    "clip_tokenizer": ModelSpec(
        "Xenova/mobileclip_s0",
        "tokenizer.json",
        "757d59c9c6870a76a4b0306f05f5061bca15c39f",
        "Apple ML Research Model License",
    ),
    # (b) D-FINE small, COCO-80 object detector, fp32 (41.5 MB; ~150 ms on M1, ~0.7 s on a
    # 2-vCPU x86 HF Space). The int8 file is faster on ARM (~100 ms) but 3x slower on x86
    # (ConvInteger kernels). D-FINE nano missed obvious subjects (cats, people).
    "detector": ModelSpec(
        "onnx-community/dfine_s_coco-ONNX",
        "onnx/model.onnx",
        "a3cf03147a9b86c78475139115c8ac142577352d",
        "Apache-2.0",
    ),
    # (c) U^2-Net-p salient object segmentation.
    "saliency": ModelSpec(
        "BritishWerewolf/U-2-Netp",
        "onnx/model.onnx",  # 4.6 MB
        "7112208dbac3a3642496c8d54e2f0f9bb3dc1dc8",
        "Apache-2.0",
    ),
    # (b)+(c) YuNet face detector with 5 landmarks (eyes, nose, mouth corners).
    "faces": ModelSpec(
        "opencv/face_detection_yunet",
        "face_detection_yunet_2023mar.onnx",  # 0.2 MB
        "3cc26e7f1014a5ee5d74a42acee58bafc9d0a310",
        "MIT",
    ),
    # (c) optional: Depth Anything V2 Small, relative depth to prefer nearer subjects.
    "depth": ModelSpec(
        "onnx-community/depth-anything-v2-small",
        "onnx/model_quantized.onnx",  # 27.3 MB
        "4472b7362082ad9968fee890ca0f1e5aca36b93d",
        "Apache-2.0",
    ),
}


def model_path(name: str, model_dir: str | os.PathLike | None = None) -> str:
    """Local path of a model file, downloading (once) if needed."""
    spec = MODELS[name]
    if model_dir is not None:
        local = Path(model_dir) / spec.repo_id / spec.filename
        if not local.is_file():
            raise FileNotFoundError(
                f"{local} not found; run `reflight-subject download --model-dir {model_dir}`"
            )
        return str(local)

    from huggingface_hub import hf_hub_download

    return hf_hub_download(spec.repo_id, spec.filename, revision=spec.revision)


def download_all(
    model_dir: str | os.PathLike | None = None, include_depth: bool = True
) -> dict[str, str]:
    """Pre-fetch inference weights. With ``model_dir`` they are laid out for offline use."""
    names = ["clip_vision", "detector", "saliency", "faces"] + (
        ["depth"] if include_depth else []
    )
    out = {}
    for name in names:
        spec = MODELS[name]
        if model_dir is None:
            out[name] = model_path(name)
        else:
            from huggingface_hub import hf_hub_download

            target = Path(model_dir) / spec.repo_id
            out[name] = hf_hub_download(
                spec.repo_id, spec.filename, revision=spec.revision, local_dir=target
            )
    return out


def create_session(
    path: str, threads: int | None = None, providers: list[str] | None = None
):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.log_severity_level = 3
    # Low-memory machines: no pre-allocated arena / memory-pattern caching. Costs a few
    # percent of speed, saves a few hundred MB of resident memory across five sessions.
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False
    if threads:
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
    return ort.InferenceSession(
        path, sess_options=opts, providers=providers or ["CPUExecutionProvider"]
    )
