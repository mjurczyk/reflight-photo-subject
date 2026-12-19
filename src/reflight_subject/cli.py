"""``reflight-subject photo.jpg [--overlay out.jpg]`` and ``reflight-subject download``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["download"]:
        return _download(argv[1:])

    p = argparse.ArgumentParser(
        prog="reflight-subject", description="Analyze photos: setting, parts, subject."
    )
    p.add_argument("images", nargs="+", type=Path)
    p.add_argument(
        "--overlay", type=Path, help="write debug overlays to this directory"
    )
    p.add_argument(
        "--no-depth", action="store_true", help="skip the depth model (faster, smaller)"
    )
    p.add_argument(
        "--model-dir", type=Path, help="offline model folder (see `download`)"
    )
    p.add_argument("--threads", type=int)
    args = p.parse_args(argv)

    from .api import Analyzer
    from .viz import draw

    analyzer = Analyzer(
        use_depth=not args.no_depth, model_dir=args.model_dir, threads=args.threads
    )
    if args.overlay:
        args.overlay.mkdir(parents=True, exist_ok=True)
    for path in args.images:
        result = analyzer.analyze(path)
        print(json.dumps({"image": str(path), **result.to_dict()}))
        if args.overlay:
            draw(path, result).convert("RGB").save(
                args.overlay / f"{path.stem}.jpg", quality=88
            )
    return 0


def _download(argv: list[str]) -> int:
    p = argparse.ArgumentParser(
        prog="reflight-subject download", description="Pre-fetch model weights."
    )
    p.add_argument(
        "--model-dir",
        type=Path,
        help="lay files out here for offline use (default: HF cache)",
    )
    p.add_argument("--no-depth", action="store_true")
    args = p.parse_args(argv)

    from .runtime import download_all

    for name, path in download_all(
        args.model_dir, include_depth=not args.no_depth
    ).items():
        print(f"{name:12s} {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
