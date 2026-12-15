"""TypeSafe AI / Jev Cookbook visual branding, palette, and plotting helpers.

Matches the Jev-Engineering/cookbook visual design system:
- Signature palette: PINK (#F386A1), INK (#1E1E1E), MAGENTA (#E551BA),
  PANEL (#DEDEDE), PAPER (#FEFEFE), plus colorblind-safe BLUE and AMBER.
- Non-pyplot Figure objects safe for headless Agg and nbclient execution.
- Opaque PAPER figure backgrounds so notebooks stay crisp in GitHub dark mode.
"""

from __future__ import annotations

import io
from collections.abc import Mapping, Sequence
from typing import Any

import matplotlib as mpl
import numpy as np
from cycler import cycler
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from PIL import Image, ImageDraw, ImageFont

# --- Official TypeSafe / Jev Cookbook Palette ----------------------------------------------

PINK = "#F386A1"
INK = "#1E1E1E"
MAGENTA = "#E551BA"
PANEL = "#DEDEDE"
PAPER = "#FEFEFE"
BLUE = "#1F78A8"
AMBER = "#E8A33D"

CATEGORICAL: tuple[str, ...] = (INK, PINK, BLUE, AMBER)
SEQUENTIAL: tuple[str, ...] = ("#FBE3EA", PINK, "#B0287A", INK)
SEQUENTIAL_CMAP = LinearSegmentedColormap.from_list("jev_sequential", SEQUENTIAL)
_MARKERS = ("o", "s", "^", "D")


def rc_params() -> dict[str, Any]:
    """Return fresh matplotlib rcParams matching the TypeSafe Cookbook theme."""
    return {
        "figure.facecolor": PAPER,
        "figure.edgecolor": PAPER,
        "figure.dpi": 110,
        "figure.figsize": (7.2, 4.2),
        "axes.facecolor": PAPER,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.prop_cycle": cycler(color=list(CATEGORICAL), marker=list(_MARKERS)),
        "grid.color": PANEL,
        "grid.linewidth": 0.8,
        "lines.linewidth": 2.0,
        "lines.markersize": 6,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "legend.frameon": True,
        "legend.facecolor": PAPER,
        "legend.edgecolor": PANEL,
        "font.size": 10,
        "image.cmap": "jev_sequential",
        "savefig.facecolor": PAPER,
        "savefig.edgecolor": PAPER,
        "savefig.transparent": False,
        "savefig.bbox": "tight",
        "savefig.dpi": 110,
    }


def _figure_to_png(fig: Figure) -> bytes:
    buf = io.BytesIO()
    FigureCanvasAgg(fig)
    fig.savefig(buf, format="png", facecolor=PAPER, edgecolor=PAPER, dpi=110, bbox_inches="tight")
    return buf.getvalue()


def apply_style() -> None:
    """Apply TypeSafe matplotlib rcParams and register IPython PNG rendering."""
    if "jev_sequential" not in mpl.colormaps:
        mpl.colormaps.register(SEQUENTIAL_CMAP, name="jev_sequential")
    mpl.rcParams.update(rc_params())
    try:
        from IPython import get_ipython

        shell = get_ipython()
        if shell is not None and hasattr(shell, "display_formatter"):
            png_fmt = shell.display_formatter.formatters.get("image/png")
            if png_fmt is not None:
                png_fmt.for_type(Figure, _figure_to_png)
    except Exception:
        pass


def run_header_text(
    solution_id: str,
    title: str,
    mode: str,
    *,
    model: str = "jev-1.14.0",
    recorded_on: str | None = None,
    n_scenes: int | None = None,
) -> str:
    """Format the 3-line TypeSafe provenance run header."""
    sample = f" across {n_scenes} benchmark scenes" if n_scenes is not None else ""
    if mode == "live":
        line2 = f"Mode: live Jev API ({model}){sample}"
        line3 = (
            f"Calls are executing live against {model} with TypeSafe-Danger-Zone-Images: true. "
            "Metrics below measure this live run."
        )
    elif mode == "recorded":
        date_str = recorded_on or "unknown-date"
        line2 = f"Mode: offline replay of recorded live Jev inference ({model}, {date_str}){sample}"
        line3 = (
            f"All answers were captured from real live Jev calls to {model} on {date_str}. "
            "Metrics below describe that recorded benchmark sample."
        )
    else:
        raise ValueError(f"Unsupported run mode: {mode!r}")
    return f"Solution {solution_id}: {title}\n{line2}\n{line3}"


def run_header(
    solution_id: str,
    title: str,
    mode: str,
    *,
    model: str = "jev-1.14.0",
    recorded_on: str | None = None,
    n_scenes: int | None = None,
) -> None:
    """Print the 3-line provenance header (returns None for clean notebook cells)."""
    print(
        run_header_text(
            solution_id,
            title,
            mode,
            model=model,
            recorded_on=recorded_on,
            n_scenes=n_scenes,
        )
    )


def format_answer(name: str, answer: Mapping[str, Any]) -> str:
    """Format one raw Jev answer dict into a readable ASCII summary with bars."""
    kind = answer.get("type", "unknown")
    lines: list[str] = []
    if kind == "noul":
        p = float(answer["noul"])
        bar = "#" * round(p * 20)
        lines.append(f"[{name}] Noul: p(yes) = {p:.2f}  {bar}")
    elif kind == "choice":
        ch = answer["choice"]
        conf = float(answer.get("confidence", 0.0))
        lines.append(f"[{name}] Choice: {ch} (confidence {conf:.2f})")
        probs = sorted(answer.get("probabilities", {}).items(), key=lambda kv: -kv[1])
        for opt, p in probs[:6]:
            bar = "#" * round(float(p) * 20)
            lines.append(f"  {opt:<18} {float(p):.2f}  {bar}")
    elif kind == "score":
        sc = float(answer["score"])
        conf = float(answer.get("confidence", 0.0))
        lines.append(f"[{name}] Score: {sc:.2f} (confidence {conf:.2f})")
        probs = answer.get("probabilities", {})
        legend = answer.get("legend", {})
        for k in sorted(probs.keys(), key=lambda x: int(x)):
            p = float(probs[k])
            bar = "#" * round(p * 20)
            desc = str(legend.get(k, ""))[:44]
            lines.append(f"  {k} {desc:<44} {p:.2f}  {bar}")
    elif kind == "box":
        b = answer["box"]
        conf = float(answer.get("confidence", 0.0))
        lines.append(
            f"[{name}] Box (conf {conf:.2f}): "
            f"left={b['left']:.3f}, top={b['top']:.3f}, right={b['right']:.3f}, bottom={b['bottom']:.3f}"
        )
    else:
        lines.append(f"[{name}] {answer}")
    return "\n".join(lines)


def show_answer(name: str, answer: Mapping[str, Any]) -> None:
    """Print one formatted Jev answer."""
    print(format_answer(name, answer))


def draw_boxes_pil(
    image: Image.Image,
    gt_boxes: Sequence[Mapping[str, float]] = (),
    pred_boxes: Sequence[Mapping[str, Any]] = (),
) -> Image.Image:
    """Return a copy of image annotated with ground-truth (BLUE dashed) and predicted (MAGENTA) boxes."""
    out = image.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    w, h = out.size
    stroke = max(2, round(min(w, h) / 260))
    font = ImageFont.load_default()

    for idx, gb in enumerate(gt_boxes):
        x0, y0 = int(round(gb["left"] * w)), int(round(gb["top"] * h))
        x1, y1 = int(round(gb["right"] * w)), int(round(gb["bottom"] * h))
        # Dashed blue border for ground truth
        dash = max(8, stroke * 3)
        for x in range(x0, x1, dash * 2):
            draw.line([(x, y0), (min(x + dash, x1), y0)], fill=BLUE, width=stroke)
            draw.line([(x, y1), (min(x + dash, x1), y1)], fill=BLUE, width=stroke)
        for y in range(y0, y1, dash * 2):
            draw.line([(x0, y), (x0, min(y + dash, y1))], fill=BLUE, width=stroke)
            draw.line([(x1, y), (x1, min(y + dash, y1))], fill=BLUE, width=stroke)
        label = f"GT#{idx + 1}"
        ty = max(0, y0 - 16)
        draw.rectangle([x0, ty, x0 + 48, ty + 14], fill=BLUE)
        draw.text((x0 + 4, ty + 2), label, fill=PAPER, font=font)

    for idx, pb in enumerate(pred_boxes):
        b = pb["box"] if "box" in pb else pb
        score = pb.get("score", pb.get("confidence", None))
        x0, y0 = int(round(b["left"] * w)), int(round(b["top"] * h))
        x1, y1 = int(round(b["right"] * w)), int(round(b["bottom"] * h))
        draw.rectangle([x0, y0, x1, y1], outline=MAGENTA, width=stroke + 1)
        label = f"PRED#{idx + 1}" + (f" ({score:.2f})" if score is not None else "")
        ty = min(h - 15, y1 + 2)
        tw = max(72, len(label) * 7 + 8)
        draw.rectangle([x0, ty, min(w, x0 + tw), ty + 14], fill=INK)
        draw.text((x0 + 4, ty + 2), label, fill=PINK, font=font)

    return out


def plot_scene_grid(
    scene_renders: Sequence[tuple[str, Image.Image, str]],
    *,
    title: str = "Detections across benchmark scenes",
    cols: int = 2,
) -> Figure:
    """Plot a crisp grid of annotated benchmark scenes in TypeSafe style."""
    n = len(scene_renders)
    rows = max(1, (n + cols - 1) // cols)
    fig = Figure(figsize=(cols * 5.2, rows * 3.8), dpi=110, facecolor=PAPER)
    for i, (scene_name, img, subtitle) in enumerate(scene_renders):
        ax = fig.add_subplot(rows, cols, i + 1)
        ax.imshow(np.asarray(img))
        ax.set_title(f"{scene_name}\n{subtitle}", fontsize=9.5, loc="left", color=INK, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color(INK)
            spine.set_linewidth(1.0)
    fig.suptitle(title, x=0.02, ha="left", fontsize=13, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig


def plot_metric_bars(
    labels: Sequence[str],
    values: Sequence[float],
    *,
    title: str,
    xlabel: str,
    highlight_index: int | None = None,
    xlim: tuple[float, float] | None = None,
    fmt: str = "{:.2f}",
) -> Figure:
    """Horizontal TypeSafe bar chart with optional MAGENTA winner highlight."""
    fig = Figure(figsize=(7.6, max(3.6, 0.45 * len(labels) + 1.2)), dpi=110, facecolor=PAPER)
    ax = fig.add_subplot(111)
    y = np.arange(len(labels))
    colors = [
        MAGENTA if (highlight_index is not None and i == highlight_index) else PINK
        for i in range(len(labels))
    ]
    bars = ax.barh(y, values, color=colors, edgecolor=INK, linewidth=0.9, height=0.68)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.5, color=INK)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel, color=INK)
    ax.set_title(title, loc="left", color=INK, fontweight="bold")
    if xlim is not None:
        ax.set_xlim(*xlim)
    ax.grid(axis="x", color=PANEL, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    pad = (ax.get_xlim()[1] - ax.get_xlim()[0]) * 0.015
    for bar, v in zip(bars, values, strict=True):
        ax.text(
            bar.get_width() + pad,
            bar.get_y() + bar.get_height() / 2,
            fmt.format(v),
            va="center",
            ha="left",
            fontsize=8.8,
            color=INK,
            fontweight="bold",
        )
    fig.tight_layout()
    return fig


def plot_scene_heatmap(
    matrix: np.ndarray,
    row_labels: Sequence[str],
    col_labels: Sequence[str],
    *,
    title: str = "Per-scene localization IoU by solution",
) -> Figure:
    """Render a TypeSafe jev_sequential heatmap with annotated values."""
    fig = Figure(figsize=(max(7.6, 0.9 * len(col_labels) + 2.4), max(4.2, 0.45 * len(row_labels) + 1.4)), dpi=110, facecolor=PAPER)
    ax = fig.add_subplot(111)
    im = ax.imshow(matrix, cmap=SEQUENTIAL_CMAP, vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_xticklabels(col_labels, rotation=28, ha="right", fontsize=8.5, color=INK)
    ax.set_yticklabels(row_labels, fontsize=9, color=INK)
    ax.set_title(title, loc="left", color=INK, fontweight="bold")
    ax.grid(False)
    for r in range(matrix.shape[0]):
        for c in range(matrix.shape[1]):
            val = float(matrix[r, c])
            txt_color = PAPER if val >= 0.58 else INK
            ax.text(c, r, f"{val:.2f}", ha="center", va="center", color=txt_color, fontsize=8.3, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.ax.tick_params(labelsize=8.5, colors=INK)
    fig.tight_layout()
    return fig


def plot_pareto_scatter(
    names: Sequence[str],
    x_vals: Sequence[float],
    y_vals: Sequence[float],
    sizes: Sequence[float],
    *,
    winner_index: int | None = None,
    xlabel: str = "Mean Latency per Scene (s)",
    ylabel: str = "Composite Quality Score (0-100)",
    title: str = "Accuracy vs. Latency Trade-off (bubble size = API calls)",
) -> Figure:
    """Pareto trade-off bubble chart in TypeSafe palette."""
    fig = Figure(figsize=(7.6, 4.6), dpi=110, facecolor=PAPER)
    ax = fig.add_subplot(111)
    for i, (name, x, y, s) in enumerate(zip(names, x_vals, y_vals, sizes, strict=True)):
        is_win = winner_index is not None and i == winner_index
        ax.scatter(
            x,
            y,
            s=max(70.0, float(s) * 28.0),
            color=MAGENTA if is_win else PINK,
            edgecolors=INK,
            linewidths=1.8 if is_win else 1.1,
            zorder=5 if is_win else 3,
        )
        ax.annotate(
            name,
            (x, y),
            xytext=(7, 5),
            textcoords="offset points",
            fontsize=8.3,
            color=INK,
            fontweight="bold" if is_win else "normal",
        )
    ax.set_xlabel(xlabel, color=INK)
    ax.set_ylabel(ylabel, color=INK)
    ax.set_title(title, loc="left", color=INK, fontweight="bold")
    ax.grid(True, color=PANEL, linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig


def draw_grid_overlay(
    image: Image.Image,
    rows: int,
    cols: int,
    *,
    line_color: str = MAGENTA,
    label_bg: str = INK,
    label_fg: str = PAPER,
) -> tuple[Image.Image, dict[str, dict[str, float]]]:
    """Overlay an alphanumeric Set-of-Mark coordinate grid (A1..H8) on an image.

    Returns the annotated PIL image and a mapping cell_id -> normalized box.
    """
    out = image.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    w, h = out.size
    stroke = max(1, round(min(w, h) / 450))
    font = ImageFont.load_default()
    cells: dict[str, dict[str, float]] = {}

    for c in range(1, cols):
        x = int(round(c * w / cols))
        draw.line([(x, 0), (x, h)], fill=line_color, width=stroke)
    for r in range(1, rows):
        y = int(round(r * h / rows))
        draw.line([(0, y), (w, y)], fill=line_color, width=stroke)

    for r in range(rows):
        row_ch = chr(ord("A") + r)
        y0 = r / rows
        y1 = (r + 1) / rows
        for c in range(cols):
            x0 = c / cols
            x1 = (c + 1) / cols
            cid = f"{row_ch}{c + 1}"
            cells[cid] = {"left": x0, "top": y0, "right": x1, "bottom": y1}
            px = int(round(x0 * w)) + 3
            py = int(round(y0 * h)) + 3
            draw.rectangle([px, py, px + 24, py + 13], fill=label_bg)
            draw.text((px + 3, py + 1), cid, fill=label_fg, font=font)

    return out, cells


def plot_belief_heatmap(
    image: Image.Image,
    belief: np.ndarray,
    gt_boxes: Sequence[Mapping[str, float]] = (),
    pred_boxes: Sequence[Mapping[str, Any]] = (),
    *,
    title: str = "Spatial Belief Heatmap + Final Detections",
) -> Figure:
    """Side-by-side image with detections and normalized 2D belief/probability map."""
    fig = Figure(figsize=(9.6, 4.0), dpi=110, facecolor=PAPER)
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.imshow(np.asarray(draw_boxes_pil(image, gt_boxes, pred_boxes)))
    ax1.set_title("Detected Boxes (BLUE=GT, MAGENTA=Pred)", loc="left", fontsize=9.5, color=INK, fontweight="bold")
    ax1.set_xticks([])
    ax1.set_yticks([])

    ax2 = fig.add_subplot(1, 2, 2)
    im = ax2.imshow(belief, cmap=SEQUENTIAL_CMAP, aspect="auto")
    ax2.set_title("Normalized Probability / Belief Map", loc="left", fontsize=9.5, color=INK, fontweight="bold")
    ax2.set_xticks([])
    ax2.set_yticks([])
    fig.colorbar(im, ax=ax2, fraction=0.045, pad=0.03)
    for gb in gt_boxes:
        bh, bw = belief.shape
        rect = Rectangle(
            (gb["left"] * bw, gb["top"] * bh),
            (gb["right"] - gb["left"]) * bw,
            (gb["bottom"] - gb["top"]) * bh,
            fill=False,
            edgecolor=BLUE,
            linestyle="--",
            linewidth=1.5,
        )
        ax2.add_patch(rect)
    fig.suptitle(title, x=0.02, ha="left", fontsize=11.5, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return fig
