"""Command-line interface for Jev Grid Choice visual logo & object search."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .client import DEFAULT_MODEL, JevClient
from .finder import GridChoiceFinder
from .style import draw_boxes_pil
from .vision import load_upright_rgb


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="jev-grid-choice",
        description="Find a target logo or object in an image via Set-of-Mark 49-way Jev Choice + Box.",
    )
    parser.add_argument("image", type=Path, help="Path to target image (PNG or JPEG)")
    parser.add_argument("--ref", type=Path, default=None, help="Optional reference logo/object image")
    parser.add_argument("--out", type=Path, default=None, help="Optional path to save annotated PNG")
    parser.add_argument("--live", action="store_true", help="Call live Jev 1.14.0 API (requires TYPESAFE_API_KEY)")
    parser.add_argument("--cache", type=Path, default=None, help="Optional replay cache JSONL path")
    parser.add_argument("--rows", type=int, default=6)
    parser.add_argument("--cols", type=int, default=8)
    args = parser.parse_args()

    mode = "live" if args.live else "auto"
    default_cache = Path(__file__).resolve().parents[2] / "data/recorded_cache.jsonl"
    cache_path = args.cache if args.cache is not None else (None if args.live else default_cache)

    with JevClient(model=DEFAULT_MODEL, cache_path=cache_path, mode=mode) as client:
        finder = GridChoiceFinder(client, rows=args.rows, cols=args.cols)
        res = finder.find(args.image, reference_path=args.ref)

    payload = {
        "top_choice": res.top_choice,
        "choice_confidence": res.choice_confidence,
        "present_noul": res.present_noul,
        "detections": [d.to_dict() for d in res.detections],
        "ledger": res.ledger,
    }
    print(json.dumps(payload, indent=2))

    if args.out is not None:
        img = load_upright_rgb(args.image)
        ann = draw_boxes_pil(img, (), [d.to_dict() for d in res.detections])
        args.out.parent.mkdir(parents=True, exist_ok=True)
        ann.save(args.out, format="PNG")
        print(f"Saved annotated detection image to {args.out}")


if __name__ == "__main__":
    main()
