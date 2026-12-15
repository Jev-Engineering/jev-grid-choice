<!-- showcase:banner:start -->
<p align="center">
  <img src="docs/images/banner.png" alt="jev-grid-choice by Jev Engineering" width="100%">
</p>
<!-- showcase:banner:end -->

<!-- showcase:nav:start -->
**Jev Engineering** · [All repositories](https://github.com/Jev-Engineering) · [Contributing](https://github.com/Jev-Engineering/.github/blob/main/CONTRIBUTING.md) · [Security](https://github.com/Jev-Engineering/.github/blob/main/SECURITY.md)
<!-- showcase:nav:end -->

<p align="center">
  <img src="assets/banner.png" alt="TypeSafe AI retro-desktop halftone banner: Jev Grid Choice — Draw a chessboard. Ask one 49-way Choice. Snap the Box. Overall 83.54 (#1 of 10), Macro F1 0.917, 2.4 calls/scene, $0.0004/image" width="100%">
</p>

<div align="center">

# Jev Grid Choice

**Draw a chessboard. Ask one 49-way `Choice`. Snap the `Box`.** — Fast, calibrated visual object & logo search powered by TypeSafe Jev (`jev-1.14.0`).

![Model: jev-1.14.0](https://img.shields.io/badge/Model-jev--1.14.0-E551BA?style=flat-square&labelColor=1E1E1E)
![Overall: 83.54 / 100 (#1 of 10)](https://img.shields.io/badge/Overall-83.54%20%2F%20100%20(%231%20of%2010)-F386A1?style=flat-square&labelColor=1E1E1E)
![Macro F1: 0.917](https://img.shields.io/badge/Macro%20F1-0.917-E551BA?style=flat-square&labelColor=1E1E1E)
![Hard F1: 0.889](https://img.shields.io/badge/Hard%20F1-0.889-F386A1?style=flat-square&labelColor=1E1E1E)
![Latency: 0.45s / scene](https://img.shields.io/badge/Latency-0.45s%20%2F%20scene-E551BA?style=flat-square&labelColor=1E1E1E)
![Cost: $0.0004 / image](https://img.shields.io/badge/Cost-%240.0004%20%2F%20image-F386A1?style=flat-square&labelColor=1E1E1E)
![Neg Control: 0 / 0 FP](https://img.shields.io/badge/Neg%20Control-0%20%2F%200%20FP-E551BA?style=flat-square&labelColor=1E1E1E)
[![License: MIT](https://img.shields.io/badge/License-MIT-64748B?style=flat-square&labelColor=1E1E1E)](LICENSE)

[How It Works](#how-it-works) · [Live Results](#exact-8-scene-live-jev-1140-results) · [Usage](#usage) · [Demo Video & Notebook](#demo-video--notebook) · [Quick Start](#quick-start)

</div>

---

> [!NOTE]
> **Provenance.** Every metric in this repository comes from real recorded live `jev-1.14.0` inference (`TypeSafe-Danger-Zone-Images: true`, captured **2026-12-15**) across 8 hard synthetic scenes. The demo notebook ([`notebooks/jev_grid_choice_demo.ipynb`](notebooks/jev_grid_choice_demo.ipynb)) and `pytest` suite replay those 19 recorded live responses offline by default — live inference is opt-in via `TYPESAFE_API_KEY`.

## How It Works

Selected as the undisputed **#1 overall architecture (`83.54 / 100`)** out of ten unique pure-code + Jev visual search methods, **Jev Grid Choice** avoids brittle single-shot full-frame coordinate guesses and expensive sliding-window sweeps by converting coarse localization into a **49-way discrete `Choice` problem** — playing straight to Jev's RLCD-calibrated classification strength:

1. **Set-of-Mark Grid Overlay (Python):** Draw a crisp labeled `6×8` coordinate grid (`A1..F8`) over a working copy of the image.
2. **One 49-Way `Choice` + Companion `Noul` (Jev):** Ask which cell contains the target (`A1..F8 + NONE`) in one forward pass (~200 ms), returning a full calibrated 48-cell spatial probability heatmap.
3. **8-Connected Goldilocks Clustering (Python):** Merge adjacent hotspot cells and pad by `1.1×` cell width so the target sits at the optimal **5%–20% target-to-crop context ratio** — never clipped across cell boundaries and never over-zoomed.
4. **Ungridded High-Res `Box` + Companion `Noul` (Jev):** Lock pixel-tight bounds on each surviving cluster and fuse overlapping hits with Confidence-Weighted Boxes Fusion (WBF).

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'lineColor': '#E551BA'}}}%%
flowchart LR
    A["Image + Reference"]:::panel --> B["Overlay 6x8 A1..F8 Grid<br/>Set-of-Mark (Python)"]:::ink
    B --> C["1x Jev 49-Way Choice<br/>+ Companion Noul"]:::pink
    C --> D["8-Connected Clustering<br/>Goldilocks ROIs (Python)"]:::panel
    D --> E["Ungridded High-Res Crop<br/>Jev Box + Companion Noul"]:::pink
    E --> F["Weighted Boxes Fusion<br/>Verified Detections"]:::ink

    classDef ink fill:#1E1E1E,stroke:#F386A1,color:#FEFEFE
    classDef pink fill:#F386A1,stroke:#1E1E1E,color:#1E1E1E
    classDef panel fill:#DEDEDE,stroke:#1E1E1E,color:#1E1E1E
```

## Exact 8-Scene Live `jev-1.14.0` Results

| Scene | Top Cell (`Choice`) | F1 | IoU | Calls | Latency |
| --- | --- | :---: | :---: | :---: | :---: |
| `01_clean_dashboard` | `C7` (`0.49`) | `1.00` | `0.66` | `2` | `0.33s` |
| `02_tiny_waldo_collage` (`2800×2000`, 74px logo) | `F7` (`0.26`) | `0.67` | `0.71` | `3` | `0.46s` |
| `03_quadrant_straddle` (exact `0.5, 0.5` center) | `D5` (`0.55`) | `1.00` | `0.69` | `2` | `0.26s` |
| `04_dark_rotated_monochrome` (90° rotated white mark) | `E2` (`0.33`) | `1.00` | **`0.85`** | `2` | **`0.15s`** |
| `05_geometric_distractors` (19 pink/cube decoys) | `D6` (`0.83`) | `1.00` | `0.58` | `2` | `0.18s` |
| `06_multi_instance_wall` (3 authentic logos) | `B3` (`0.45`) — `3/3` preds | `0.67` | `0.49` | `4` | `0.45s` |
| `07_faded_occluded_scan` (noisy + sticky-note occl.) | `B7` (`0.91`) | `1.00` | `0.56` | `2` | `0.22s` |
| `08_negative_control` (0 logos, 12 pink decoys) | `NONE` (`conf 0.60`) — `0/0 FP` | **PASS** | `1.00` | `2` | `0.15s` |

**Aggregate:** Macro F1 **`0.917`** · Mean IoU **`0.693`** · Hard-Scene F1 **`0.889`** · **19 total calls** (`2.4` / scene) · **76,344 input tokens** · **`$0.00321` total (`$0.0004` / image)**.

## Usage

### Python API

```python
from jev_grid_choice import GridChoiceFinder, JevClient

with JevClient(mode="live") as client:  # reads TYPESAFE_API_KEY
    finder = GridChoiceFinder(client)
    result = finder.find(
        "photo.png",
        reference_path="assets/typesafe-ai-logo.png",
    )

print(result.top_choice, result.present_noul)  # Companion Noul = p(target present)
for det in result.detections:
    print(det.box.to_dict(), det.score, det.box_confidence)
```

### CLI

```bash
jev-grid-choice data/scenes/05_geometric_distractors.png --out detected.png
# Live call with your own image and key:
TYPESAFE_API_KEY=your_key_here jev-grid-choice photo.png --ref assets/typesafe-ai-logo.png --out detected.png --live
```

## Demo Video & Notebook

- **Interactive Notebook:** [`notebooks/jev_grid_choice_demo.ipynb`](notebooks/jev_grid_choice_demo.ipynb) — fully executed with embedded TypeSafe-themed probability heatmaps and 8-scene annotated detections (replays recorded live `jev-1.14.0` responses offline).
- **Viral X Demo Video:** [`media/jev_grid_choice_x.mp4`](media/jev_grid_choice_x.mp4) (1080p, 30fps, ElevenLabs `eleven_v3` expressive narration + synced stereo retro-desktop sound design; poster: [`media/jev_grid_choice_x_poster.png`](media/jev_grid_choice_x_poster.png), X launch copy: [`media/x_post_copy.md`](media/x_post_copy.md)).

## Quick Start

```bash
uv venv
uv pip install -e ".[dev]"
.venv/bin/pytest
```

## License

MIT — see [LICENSE](LICENSE).

<!-- showcase:credit:start -->
<!-- generated-by: github-showcase-skill v=1.0.0 std=ct-std-v1 -->
<p align="center"><sub>README styled with <a href="https://github.com/CompleteTech-Skills/github-showcase-skill">github-showcase-skill</a> by CompleteTech LLC · <a href="https://github.com/CompleteTech-Skills/github-showcase-skill#quick-start">Get the skill</a></sub></p>
<!-- showcase:credit:end -->

<!-- showcase:footer:start -->
<p align="center">
  <a href="https://www.complete.tech">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/CompleteTech-Skills/github-showcase-skill/main/assets/brand/logo-dark.png">
      <img src="https://raw.githubusercontent.com/CompleteTech-Skills/github-showcase-skill/main/assets/brand/logo.png" alt="CompleteTech LLC" width="200">
    </picture>
  </a>
  <br>
  Built by <a href="https://www.complete.tech">CompleteTech LLC</a> · Innovation at Every Integration
</p>
<!-- showcase:footer:end -->
