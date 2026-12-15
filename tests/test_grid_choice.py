"""Tests for standalone Jev Grid Choice package and offline recorded live replay."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from jev_grid_choice import BoxRect, GridChoiceFinder, JevClient, evaluate_scene_predictions
from jev_grid_choice.style import draw_grid_overlay
from jev_grid_choice.vision import MAX_SIDE, MIN_SIDE, prepare_for_jev

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_grid_overlay_generates_48_labeled_cells() -> None:
    img = Image.new("RGB", (800, 600), (254, 254, 254))
    gridded, cells = draw_grid_overlay(img, rows=6, cols=8)
    assert gridded.size == (800, 600)
    assert len(cells) == 48
    assert "A1" in cells and "F8" in cells


def test_prepare_for_jev_respects_bounds() -> None:
    small = Image.new("RGB", (100, 100), (240, 240, 240))
    prep = prepare_for_jev(small)
    assert MIN_SIDE <= prep.canvas_w <= MAX_SIDE
    assert MIN_SIDE <= prep.canvas_h <= MAX_SIDE


def test_recorded_live_jev_1_14_benchmark_replays_cleanly() -> None:
    manifest = json.loads((REPO_ROOT / "data/manifest.json").read_text(encoding="utf-8"))["scenes"]
    f1s = []
    neg_pass = False
    with JevClient(cache_path=REPO_ROOT / "data/recorded_cache.jsonl", mode="replay") as client:
        finder = GridChoiceFinder(client)
        for sc in manifest:
            res = finder.find(REPO_ROOT / "data" / sc["image_path"])
            gt = [BoxRect.from_mapping(b) for b in sc["gt_boxes"]]
            m = evaluate_scene_predictions(gt, res.detections)
            f1s.append(m["f1"])
            if sc["scene_id"] == "08_negative_control":
                neg_pass = bool(m["negative_pass"])
    assert neg_pass is True
    assert sum(f1s) / len(f1s) >= 0.91
