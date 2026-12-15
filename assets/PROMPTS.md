# Asset Provenance

## assets/icon.png
- Date: 2026-12-15
- Tool and model: Codex CLI 0.177.4 / not exposed
- Seed: not supported
- Reference images: none
- Prompt:
```text
NEON NIGHT REPO ICON · Jev-Engineering/jev-grid-choice

Create one square 1024 × 1024 px image of a single repository glyph.
Use a crisp, flat geometric technical silhouette inspired by TypeSafe AI's precision typed-decision engineering, with clean high-contrast vector strokes and one distinct solid accent spark.
Keep the background one perfectly flat, untextured #1E1E1E dark charcoal fill with zero vignette, texture, gradient, drop shadow, bloom, or edge glow, and keep the entire glyph comfortably inside the central 688 × 688 px square.
Size class SQUARE: a squarish glyph about 600 to 660 px on each side.

GLYPH: Target Grid Reticle. A minimal 4x4 orthogonal chessboard wireframe outlined cleanly with an accented outer targeting bracket framing the upper-right quadrant.
SPARK PLACEMENT: One solid filled diamond spark snapped cleanly onto the targeted intersection inside the upper-right quadrant.
PALETTE: crisp bold uniform-width geometric outline strictly in TypeSafe Rose Pink #F386A1 (no muddy glow halos); one solid filled accent spark strictly in Crisp TypeSafe White #FEFEFE.
The spark is the only filled shape and the only element in #FEFEFE; keep all outline strokes strictly in #F386A1 so the glyph and spark remain razor-sharp at 20 px and 48 px sizes. Zero cyan, zero teal, zero blue.

No text, letters, numbers, words, logos, brand marks, TypeSafe AI double-cube mark, human figures, or third-party IP.

Produce one image.
Do not render the repository name or any lettering in the image.

Fill the entire background with one perfectly flat #1E1E1E colour: no vignette, texture, gradient, shadow or glow in the background.
```
- Images requested: 1 per invocation (4 candidate slots); selected: slot 1 (reason: first passing candidate in generation order; passed strict family-ink, >= 4.5:1 contrast, live-area, and OCR checks with crisp 48 px legibility)
- Post-processing: showcase.py 1.0.0 (`content icon normalize --ground auto --strict --min-contrast 4.5` + `content icon check --strict --min-contrast 4.5 --ocr`); output sha256 `d648d4f349ecb5116dbee194fa2974df1a704018396217e4c626252f864e790f`; size 176.9 KB

Codex session `01a27957-4950-7943-bd80-87837a66a7de`; raw candidate `$CODEX_HOME/generated_images/01a27957-4950-7943-bd80-87837a66a7de/exec-2d2015f6-e3ff-45ae-bf26-e01eed5c349c.png` (copied to scratch before normalization).
