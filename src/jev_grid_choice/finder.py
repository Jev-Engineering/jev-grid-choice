"""Set-of-Mark Grid Choice Heatmap finder powered by TypeSafe Jev (jev-1.14.0).

Algorithm:
1. Overlay a crisp labeled 6x8 Set-of-Mark chessboard (A1..F8) on a working copy of the image.
2. Ask Jev ONE single 49-way Choice question (A1..F8 + NONE) alongside a Companion Noul presence gate.
3. Group high-probability cells into 8-connected spatial clusters in Python, padding each cluster by
   ~1.1 cell widths to construct Goldilocks-scale ungridded crops (~5-20% target area ratio).
4. Run ungridded high-resolution Box + Companion Noul on each surviving cluster and merge via
   Confidence-Weighted Boxes Fusion (WBF).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .client import JevClient
from .style import draw_grid_overlay
from .vision import (
    BoxRect,
    Detection,
    PreparedImage,
    load_upright_rgb,
    prepare_for_jev,
    prepare_reference_image,
    weighted_boxes_fusion,
)

DEFAULT_TARGET_DESC = (
    "the TypeSafe AI logo: an asymmetric interlocking double-cube geometric mark "
    "(two offset 3D isometric blocks joined diagonally, as shown in `ref_mark`, "
    "either on a pink square like `ref_pink` or monochrome in any color/orientation). "
    "Do NOT match ordinary single isometric cubes, plain hexagons, 6-pointed stars, "
    "or generic geometric icons."
)


@dataclass
class GridSearchResult:
    """Typed output returned by GridChoiceFinder.find() / find_image()."""

    detections: list[Detection]
    top_choice: str
    choice_confidence: float
    present_noul: float
    heatmap: np.ndarray
    top_cells: list[tuple[str, float]]
    clusters: list[tuple[str, float, BoxRect]]
    ledger: dict[str, Any]
    wall_seconds: float
    sample_answers: dict[str, Any] = field(default_factory=dict)

    @property
    def boxes(self) -> list[BoxRect]:
        return [d.box for d in self.detections]


class GridChoiceFinder:
    """Champion Set-of-Mark Grid Choice Heatmap visual locator for TypeSafe Jev 1.14.0."""

    def __init__(
        self,
        client: JevClient,
        *,
        rows: int = 6,
        cols: int = 8,
        cell_prob_thresh: float = 0.06,
        final_noul_thresh: float = 0.55,
        max_clusters: int = 4,
        target_description: str = DEFAULT_TARGET_DESC,
    ) -> None:
        if rows * cols >= 255:
            raise ValueError("rows * cols must be < 255 to leave room for the NONE option in Jev Choice.")
        self.client = client
        self.rows = rows
        self.cols = cols
        self.cell_prob_thresh = cell_prob_thresh
        self.final_noul_thresh = final_noul_thresh
        self.max_clusters = max_clusters
        self.target_description = target_description

    def find(
        self,
        image_path: str | Path,
        *,
        reference_paths: dict[str, str | Path] | None = None,
        reference_path: str | Path | None = None,
    ) -> GridSearchResult:
        """Load image_path + reference image(s) from disk and run Set-of-Mark Grid Choice search."""
        img = load_upright_rgb(image_path)
        refs: dict[str, PreparedImage] = {}
        if reference_paths is not None:
            for name, p in reference_paths.items():
                refs[name] = prepare_reference_image(p, fmt="PNG")
        elif reference_path is not None:
            refs["ref_pink"] = prepare_reference_image(reference_path, fmt="PNG")
            refs["ref_mark"] = refs["ref_pink"]
        else:
            root = Path(__file__).resolve().parents[2]
            refs["ref_pink"] = prepare_reference_image(root / "data/references/ref_pink_icon.png", fmt="PNG")
            refs["ref_mark"] = prepare_reference_image(root / "data/references/ref_dark_mark.png", fmt="PNG")
        return self.find_image(img, references=refs)

    def find_image(
        self,
        image: Image.Image,
        *,
        references: dict[str, PreparedImage],
    ) -> GridSearchResult:
        """Run Set-of-Mark Grid Choice Heatmap search on an in-memory PIL image."""
        self.client.reset_stats()
        t0 = time.perf_counter()

        # Stage 1: Overlay crisp A1..F8 Set-of-Mark coordinate grid & run 1x 49-way Choice + Noul
        base_prep = prepare_for_jev(image, max_side=1440, fmt="JPEG")
        gridded_img, cell_map = draw_grid_overlay(base_prep.image, self.rows, self.cols)
        grid_prep = prepare_for_jev(gridded_img, max_side=1440, fmt="JPEG")

        criteria: dict[str, Any] = {cid: None for cid in cell_map}
        criteria["NONE"] = "No authentic TypeSafe AI logo appears in any cell"

        state_s1: dict[str, Any] = {name: f"<{name}>" for name in references}
        state_s1["gridded_target"] = "<gridded>"
        assets_s1: dict[str, PreparedImage] = {f"<{name}>": img for name, img in references.items()}
        assets_s1["<gridded>"] = grid_prep

        r1 = self.client.decide(
            state=state_s1,
            assets=assets_s1,
            questions={
                "present": {
                    "type": "noul",
                    "instructions": f"Does `gridded_target` contain {self.target_description}?",
                },
                "cell": {
                    "type": "choice",
                    "instructions": (
                        f"Which labeled grid cell (A1..{chr(ord('A') + self.rows - 1)}{self.cols}) "
                        f"in `gridded_target` contains {self.target_description}? Pick NONE if absent."
                    ),
                    "criteria": criteria,
                },
            },
        )
        ans = r1["answers"]
        sample_answers: dict[str, Any] = dict(ans)
        p_present = float(ans["present"]["noul"])
        cell_probs: dict[str, float] = {k: float(v) for k, v in ans["cell"]["probabilities"].items()}

        heatmap = np.zeros((self.rows, self.cols), dtype=float)
        for r in range(self.rows):
            for c in range(self.cols):
                cid = f"{chr(ord('A') + r)}{c + 1}"
                heatmap[r, c] = cell_probs.get(cid, 0.0)

        ranked_cells = sorted(
            [(p, cid) for cid, p in cell_probs.items() if cid != "NONE"],
            key=lambda x: -x[0],
        )
        top_cells = [cid for p, cid in ranked_cells[:4] if p >= self.cell_prob_thresh]
        if not top_cells and p_present >= 0.45 and ranked_cells:
            top_cells = [ranked_cells[0][1]]

        # Stage 2: 8-connected cell clustering into Goldilocks-scale ungridded ROIs
        def _cell_rc(cid: str) -> tuple[int, int]:
            return ord(cid[0]) - ord("A"), int(cid[1:]) - 1

        clusters_raw: list[list[str]] = []
        for cid in top_cells:
            r, c = _cell_rc(cid)
            placed = False
            for cl in clusters_raw:
                if any(abs(r - _cell_rc(m)[0]) <= 1 and abs(c - _cell_rc(m)[1]) <= 1 for m in cl):
                    cl.append(cid)
                    placed = True
                    break
            if not placed:
                clusters_raw.append([cid])

        roi_boxes: list[tuple[str, float, BoxRect]] = []
        dx = 1.0 / self.cols
        dy = 1.0 / self.rows
        for cl in clusters_raw:
            l = min(cell_map[cid]["left"] for cid in cl)
            t = min(cell_map[cid]["top"] for cid in cl)
            ri = max(cell_map[cid]["right"] for cid in cl)
            b = max(cell_map[cid]["bottom"] for cid in cl)
            padded = BoxRect(
                max(0.0, l - 1.1 * dx),
                max(0.0, t - 1.1 * dy),
                min(1.0, ri + 1.1 * dx),
                min(1.0, b + 1.1 * dy),
            )
            roi_boxes.append(("+".join(cl), sum(cell_probs[cid] for cid in cl), padded))

        # Stage 3: Clean ungridded high-res Box + Companion Noul on each cluster
        detections: list[Detection] = []
        for idx, (cid, cp, rbox) in enumerate(roi_boxes[: self.max_clusters]):
            crop = prepare_for_jev(image, rbox, max_side=960, fmt="JPEG")
            state_s2: dict[str, Any] = {name: f"<{name}>" for name in references}
            state_s2["crop"] = "<crop>"
            assets_s2: dict[str, PreparedImage] = {f"<{name}>": img for name, img in references.items()}
            assets_s2["<crop>"] = crop
            r2 = self.client.decide(
                state=state_s2,
                assets=assets_s2,
                questions={
                    "present": {
                        "type": "noul",
                        "instructions": f"Does `crop` contain {self.target_description}?",
                    },
                    "bounds": {
                        "type": "box",
                        "instructions": (
                            "the authentic TypeSafe AI interlocking double-cube logo in `crop` "
                            "(matching `ref_pink` or `ref_mark`)"
                        ),
                    },
                },
            )
            a2 = r2["answers"]
            if idx == 0:
                sample_answers["zoom_present"] = a2["present"]
                sample_answers["zoom_bounds"] = a2["bounds"]
            p_crop = float(a2["present"]["noul"])
            if p_crop >= self.final_noul_thresh:
                detections.append(
                    Detection(
                        box=crop.local_to_global(a2["bounds"]["box"]),
                        score=round(p_crop, 4),
                        noul=round(p_crop, 4),
                        box_confidence=round(float(a2["bounds"].get("confidence", 0.0)), 4),
                        metadata={"grid_cluster": cid, "cluster_prob": round(cp, 4)},
                    )
                )

        detections = weighted_boxes_fusion(detections, iou_thresh=0.18)
        wall = round(time.perf_counter() - t0, 4)
        ledger = self.client.stats.to_dict()
        ledger["wall_seconds"] = wall
        return GridSearchResult(
            detections=detections,
            top_choice=str(ans["cell"]["choice"]),
            choice_confidence=float(ans["cell"]["confidence"]),
            present_noul=p_present,
            heatmap=heatmap,
            top_cells=[(cid, round(p, 4)) for p, cid in ranked_cells[:5]],
            clusters=roi_boxes,
            ledger=ledger,
            wall_seconds=wall,
            sample_answers=sample_answers,
        )
