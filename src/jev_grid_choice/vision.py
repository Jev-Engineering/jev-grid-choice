"""Jev 1.14 vision geometry, crop preparation, box projection, NMS/WBF, and evaluation.

Enforces TypeSafe Jev image limits locally before any API call:
- Still PNG or JPEG only, upright pixels (EXIF transposed)
- Side lengths: 280 <= width, height <= 1568
- Total pixel area: 78,400 <= width * height <= 2,458,624
- Per-image size <= 16 MiB, aggregate request <= 32 MiB
"""

from __future__ import annotations

import hashlib
import io
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

MIN_SIDE = 280
MAX_SIDE = 1568
MIN_AREA = 78_400
MAX_AREA = 2_458_624
MAX_IMAGE_BYTES = 16 * 1024 * 1024
MAX_REQUEST_BYTES = 32 * 1024 * 1024


@dataclass(frozen=True)
class BoxRect:
    """Normalized [0, 1] bounding rectangle in full-image or crop-local space."""

    left: float
    top: float
    right: float
    bottom: float

    def __post_init__(self) -> None:
        for name in ("left", "top", "right", "bottom"):
            val = getattr(self, name)
            if not math.isfinite(val):
                raise ValueError(f"Box edge {name} is non-finite: {val}")
        if not (0.0 <= self.left < self.right <= 1.0 + 1e-9):
            raise ValueError(f"Invalid horizontal box edges: left={self.left}, right={self.right}")
        if not (0.0 <= self.top < self.bottom <= 1.0 + 1e-9):
            raise ValueError(f"Invalid vertical box edges: top={self.top}, bottom={self.bottom}")

    def clamped(self) -> BoxRect:
        l = max(0.0, min(1.0, self.left))
        t = max(0.0, min(1.0, self.top))
        r = max(l + 1e-6, min(1.0, self.right))
        b = max(t + 1e-6, min(1.0, self.bottom))
        return BoxRect(l, t, r, b)

    @property
    def width(self) -> float:
        return max(0.0, self.right - self.left)

    @property
    def height(self) -> float:
        return max(0.0, self.bottom - self.top)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def cx(self) -> float:
        return 0.5 * (self.left + self.right)

    @property
    def cy(self) -> float:
        return 0.5 * (self.top + self.bottom)

    def to_dict(self) -> dict[str, float]:
        return {
            "left": round(float(self.left), 6),
            "top": round(float(self.top), 6),
            "right": round(float(self.right), 6),
            "bottom": round(float(self.bottom), 6),
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> BoxRect:
        b = raw["box"] if "box" in raw and isinstance(raw["box"], Mapping) else raw
        l = max(0.0, min(1.0, float(b["left"])))
        t = max(0.0, min(1.0, float(b["top"])))
        r = max(0.0, min(1.0, float(b["right"])))
        bt = max(0.0, min(1.0, float(b["bottom"])))
        if r <= l:
            r = min(1.0, l + 1e-4)
        if bt <= t:
            bt = min(1.0, t + 1e-4)
        return cls(l, t, r, bt)


@dataclass(frozen=True)
class Detection:
    """A single predicted logo detection in normalized full-image coordinates."""

    box: BoxRect
    score: float
    noul: float
    box_confidence: float
    label: str = "typesafe_logo"
    metadata: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "box": self.box.to_dict(),
            "score": round(float(self.score), 4),
            "noul": round(float(self.noul), 4),
            "box_confidence": round(float(self.box_confidence), 4),
            "label": self.label,
            "metadata": self.metadata or {},
        }


@dataclass(frozen=True)
class PreparedImage:
    """A Jev-compliant PNG/JPEG image crop with exact global-coordinate projection."""

    image: Image.Image
    data: bytes
    fmt: str
    sha256: str
    # Region of original full image covered by content pixels (normalized [0, 1])
    src_box: BoxRect
    # Content placement inside the prepared canvas (pixels)
    pad_left: int
    pad_top: int
    content_w: int
    content_h: int
    canvas_w: int
    canvas_h: int

    def local_to_global(self, local_box: BoxRect | Mapping[str, Any]) -> BoxRect:
        """Map a normalized box inside this prepared canvas back to full-image [0, 1] coords."""
        lb = local_box if isinstance(local_box, BoxRect) else BoxRect.from_mapping(local_box)
        # Map from canvas normalized [0,1] -> content normalized [0,1] (removing letterbox padding)
        cx0 = (lb.left * self.canvas_w - self.pad_left) / max(1, self.content_w)
        cy0 = (lb.top * self.canvas_h - self.pad_top) / max(1, self.content_h)
        cx1 = (lb.right * self.canvas_w - self.pad_left) / max(1, self.content_w)
        cy1 = (lb.bottom * self.canvas_h - self.pad_top) / max(1, self.content_h)
        cx0 = max(0.0, min(1.0, cx0))
        cy0 = max(0.0, min(1.0, cy0))
        cx1 = max(cx0 + 1e-5, min(1.0, cx1))
        cy1 = max(cy0 + 1e-5, min(1.0, cy1))
        # Map from content normalized -> full image normalized
        gl = self.src_box.left + cx0 * self.src_box.width
        gt = self.src_box.top + cy0 * self.src_box.height
        gr = self.src_box.left + cx1 * self.src_box.width
        gb = self.src_box.top + cy1 * self.src_box.height
        return BoxRect(
            max(0.0, min(1.0, gl)),
            max(0.0, min(1.0, gt)),
            max(0.0, min(1.0, max(gl + 1e-5, gr))),
            max(0.0, min(1.0, max(gt + 1e-5, gb))),
        )


def load_upright_rgb(path: str | Path) -> Image.Image:
    """Load an image, apply EXIF orientation, and convert to 8-bit RGB."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            bg = Image.new("RGB", im.size, (254, 254, 254))
            rgba = im.convert("RGBA")
            bg.paste(rgba, mask=rgba.split()[3])
            return bg
        return im.convert("RGB")


def encode_image_bytes(image: Image.Image, *, fmt: str = "JPEG", quality: int = 92) -> tuple[bytes, str]:
    """Encode PIL RGB image cleanly without EXIF metadata."""
    rgb = image.convert("RGB")
    buf = io.BytesIO()
    fmt_up = fmt.upper()
    if fmt_up == "PNG":
        rgb.save(buf, format="PNG", optimize=True)
        out_fmt = "png"
    else:
        rgb.save(buf, format="JPEG", quality=quality, subsampling=0)
        out_fmt = "jpeg"
    data = buf.getvalue()
    if len(data) > MAX_IMAGE_BYTES:
        # Re-encode with slightly lower quality if needed
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=80)
        data = buf.getvalue()
        out_fmt = "jpeg"
    return data, out_fmt


def prepare_for_jev(
    full_image: Image.Image,
    src_box: BoxRect | None = None,
    *,
    max_side: int = MAX_SIDE,
    fmt: str = "JPEG",
    pad_color: tuple[int, int, int] = (30, 30, 30),
    quality: int = 92,
) -> PreparedImage:
    """Crop ``src_box`` from ``full_image`` and resize/pad strictly into Jev [280, 1568] bounds."""
    rgb = full_image.convert("RGB")
    fw, fh = rgb.size
    box = src_box if src_box is not None else BoxRect(0.0, 0.0, 1.0, 1.0)
    x0 = max(0, int(math.floor(box.left * fw)))
    y0 = max(0, int(math.floor(box.top * fh)))
    x1 = min(fw, max(x0 + 2, int(math.ceil(box.right * fw))))
    y1 = min(fh, max(y0 + 2, int(math.ceil(box.bottom * fh))))
    actual_src = BoxRect(x0 / fw, y0 / fh, x1 / fw, y1 / fh)

    crop = rgb.crop((x0, y0, x1, y1))
    cw, ch = crop.size
    cap = min(MAX_SIDE, max(MIN_SIDE, int(max_side)))

    # Scale so largest side <= cap; if too small, scale up until smallest side >= MIN_SIDE
    # without exceeding cap on the longest side.
    scale = 1.0
    if max(cw, ch) > cap:
        scale = cap / max(cw, ch)
    elif min(cw, ch) < MIN_SIDE:
        scale = min(MIN_SIDE / min(cw, ch), cap / max(cw, ch))

    new_w = max(1, int(round(cw * scale)))
    new_h = max(1, int(round(ch * scale)))
    if (new_w, new_h) != (cw, ch):
        crop = crop.resize((new_w, new_h), Image.Resampling.LANCZOS)

    # Letterbox pad if either side is still < MIN_SIDE (e.g., narrow tomographic strip)
    canvas_w = max(MIN_SIDE, min(MAX_SIDE, new_w))
    canvas_h = max(MIN_SIDE, min(MAX_SIDE, new_h))
    if canvas_w != new_w or canvas_h != new_h:
        canvas = Image.new("RGB", (canvas_w, canvas_h), pad_color)
        pad_left = (canvas_w - new_w) // 2
        pad_top = (canvas_h - new_h) // 2
        canvas.paste(crop, (pad_left, pad_top))
        final_img = canvas
    else:
        pad_left = 0
        pad_top = 0
        final_img = crop

    assert MIN_SIDE <= final_img.width <= MAX_SIDE
    assert MIN_SIDE <= final_img.height <= MAX_SIDE
    assert MIN_AREA <= final_img.width * final_img.height <= MAX_AREA

    data, out_fmt = encode_image_bytes(final_img, fmt=fmt, quality=quality)
    digest = hashlib.sha256(data).hexdigest()
    return PreparedImage(
        image=final_img,
        data=data,
        fmt=out_fmt,
        sha256=digest,
        src_box=actual_src,
        pad_left=pad_left,
        pad_top=pad_top,
        content_w=new_w,
        content_h=new_h,
        canvas_w=canvas_w,
        canvas_h=canvas_h,
    )


def prepare_reference_image(path: str | Path, *, fmt: str = "PNG") -> PreparedImage:
    """Load a reference logo image and validate it into Jev bounds."""
    im = load_upright_rgb(path)
    return prepare_for_jev(im, fmt=fmt, pad_color=(254, 254, 254))


def expand_box(box: BoxRect, factor: float) -> BoxRect:
    """Expand a normalized box around its center by ``factor`` (clamped to [0, 1])."""
    hw = 0.5 * box.width * factor
    hh = 0.5 * box.height * factor
    cx, cy = box.cx, box.cy
    l = max(0.0, cx - hw)
    r = min(1.0, cx + hw)
    t = max(0.0, cy - hh)
    b = min(1.0, cy + hh)
    # Keep minimum window size if expanded against border
    if r - l < min(1.0, 2 * hw):
        if l == 0.0:
            r = min(1.0, 2 * hw)
        elif r == 1.0:
            l = max(0.0, 1.0 - 2 * hw)
    if b - t < min(1.0, 2 * hh):
        if t == 0.0:
            b = min(1.0, 2 * hh)
        elif b == 1.0:
            t = max(0.0, 1.0 - 2 * hh)
    return BoxRect(l, t, max(l + 1e-4, r), max(t + 1e-4, b))


def box_iou(a: BoxRect | Mapping[str, Any], b: BoxRect | Mapping[str, Any]) -> float:
    """Compute continuous Intersection-over-Union in normalized space."""
    ba = a if isinstance(a, BoxRect) else BoxRect.from_mapping(a)
    bb = b if isinstance(b, BoxRect) else BoxRect.from_mapping(b)
    ix0 = max(ba.left, bb.left)
    iy0 = max(ba.top, bb.top)
    ix1 = min(ba.right, bb.right)
    iy1 = min(ba.bottom, bb.bottom)
    iw = max(0.0, ix1 - ix0)
    ih = max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    union = ba.area + bb.area - inter
    return inter / union if union > 0.0 else 0.0


def nms_detections(detections: Sequence[Detection], iou_thresh: float = 0.40) -> list[Detection]:
    """Greedy Non-Maximum Suppression sorted by descending score."""
    ordered = sorted(detections, key=lambda d: d.score, reverse=True)
    kept: list[Detection] = []
    for cand in ordered:
        if all(box_iou(cand.box, k.box) < iou_thresh for k in kept):
            kept.append(cand)
    return kept


def weighted_boxes_fusion(detections: Sequence[Detection], iou_thresh: float = 0.35) -> list[Detection]:
    """Confidence-Weighted Boxes Fusion (WBF) for ensembling overlapping box predictions."""
    if not detections:
        return []
    ordered = sorted(detections, key=lambda d: d.score, reverse=True)
    clusters: list[list[Detection]] = []
    cluster_boxes: list[BoxRect] = []

    for det in ordered:
        best_idx = -1
        best_iou = iou_thresh
        for idx, cbox in enumerate(cluster_boxes):
            iou = box_iou(det.box, cbox)
            if iou >= best_iou:
                best_iou = iou
                best_idx = idx
        if best_idx == -1:
            clusters.append([det])
            cluster_boxes.append(det.box)
        else:
            clusters[best_idx].append(det)
            cluster_boxes[best_idx] = _fuse_cluster_box(clusters[best_idx])

    fused: list[Detection] = []
    for members in clusters:
        fbox = _fuse_cluster_box(members)
        weights = [max(1e-3, m.score) for m in members]
        wsum = sum(weights)
        mean_noul = sum(m.noul * w for m, w in zip(members, weights, strict=True)) / wsum
        mean_conf = sum(m.box_confidence * w for m, w in zip(members, weights, strict=True)) / wsum
        # Consensus boost capped at 1.0 when multiple independent views agree
        support_bonus = min(0.15, 0.05 * (len(members) - 1))
        fused_score = min(1.0, max(m.score for m in members) + support_bonus)
        fused.append(
            Detection(
                box=fbox,
                score=fused_score,
                noul=mean_noul,
                box_confidence=mean_conf,
                metadata={"cluster_size": len(members)},
            )
        )
    return sorted(fused, key=lambda d: d.score, reverse=True)


def _fuse_cluster_box(members: Sequence[Detection]) -> BoxRect:
    ws = [max(1e-3, m.score * max(0.15, m.box_confidence)) for m in members]
    wsum = sum(ws)
    l = sum(m.box.left * w for m, w in zip(members, ws, strict=True)) / wsum
    t = sum(m.box.top * w for m, w in zip(members, ws, strict=True)) / wsum
    r = sum(m.box.right * w for m, w in zip(members, ws, strict=True)) / wsum
    b = sum(m.box.bottom * w for m, w in zip(members, ws, strict=True)) / wsum
    return BoxRect(l, t, max(l + 1e-4, r), max(t + 1e-4, b))


def evaluate_scene_predictions(
    gt_boxes: Sequence[BoxRect],
    pred_detections: Sequence[Detection],
    *,
    iou_thresh: float = 0.50,
) -> dict[str, Any]:
    """Match predicted boxes greedily against ground-truth boxes and compute metrics."""
    ordered_preds = sorted(pred_detections, key=lambda d: d.score, reverse=True)
    matched_gt: set[int] = set()
    matched_ious: list[float] = []
    tp = 0
    fp = 0

    for pred in ordered_preds:
        best_gt = -1
        best_iou = 0.0
        for g_idx, gbox in enumerate(gt_boxes):
            if g_idx in matched_gt:
                continue
            iou = box_iou(pred.box, gbox)
            if iou > best_iou:
                best_iou = iou
                best_gt = g_idx
        if best_gt != -1 and best_iou >= iou_thresh:
            matched_gt.add(best_gt)
            matched_ious.append(best_iou)
            tp += 1
        else:
            fp += 1

    fn = len(gt_boxes) - len(matched_gt)
    # Also compute best IoU per GT even below threshold (diagnostic tightness)
    best_iou_per_gt: list[float] = []
    for gbox in gt_boxes:
        if ordered_preds:
            best_iou_per_gt.append(max(box_iou(p.box, gbox) for p in ordered_preds))
        else:
            best_iou_per_gt.append(0.0)

    if len(gt_boxes) == 0:
        # Negative control scene
        precision = 1.0 if fp == 0 else 0.0
        recall = 1.0 if fp == 0 else 0.0
        f1 = 1.0 if fp == 0 else 0.0
        mean_iou = 1.0 if fp == 0 else 0.0
        exact_negative_pass = fp == 0
    else:
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / len(gt_boxes)
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        mean_iou = sum(best_iou_per_gt) / len(gt_boxes)
        exact_negative_pass = None

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "gt_count": len(gt_boxes),
        "pred_count": len(ordered_preds),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "mean_iou": round(mean_iou, 4),
        "matched_ious": [round(x, 4) for x in matched_ious],
        "negative_pass": exact_negative_pass,
    }
