"""Quick manual test of the actual served pipeline (face-crop + two-stage
detector + classifier, models.analyze()) on your own photos. Renders soft,
color-coded highlight regions per concern (nearby same-type detections blend
into one blob, outlined like a segmentation boundary, instead of separate
hard boxes) plus a severity-scored legend card, and writes an HTML report.

Usage: python try_photos.py <photo_folder> <output_folder>
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import models

# no red, and orange/blue/green kept clearly apart in hue so no two
# concerns read as "the same color" at a glance
CONCERN_COLORS = {
    "acne": (33, 150, 243),                 # blue
    "blackhead": (69, 39, 160),             # indigo
    "whitehead": (0, 188, 212),             # cyan
    "dark_spots": (121, 85, 0),             # brown
    "pores_dilates": (56, 142, 60),         # green
    "wrinkles": (156, 39, 176),             # violet
    "eye_bag": (255, 152, 0),               # orange
    "rougeurs_sensibilite": (216, 27, 96),  # magenta/pink
    "dark_circle": (84, 110, 122),          # slate blue-gray
}
CONCERN_LABELS = {
    "acne": "Acne", "blackhead": "Blackheads", "whitehead": "Whiteheads",
    "dark_spots": "Dark spots", "pores_dilates": "Pores", "wrinkles": "Wrinkles",
    "eye_bag": "Eye bags", "rougeurs_sensibilite": "Redness", "dark_circle": "Dark circles",
}

HIGHLIGHT_ALPHA = 110  # 0-255, opacity at the center of a highlight blob
BLUR_RADIUS_FRAC = 0.03  # of image width, so it scales with photo size
PANEL_WIDTH = 280
PANEL_BG = (247, 248, 250)
TEXT_DARK = (33, 37, 41)
TEXT_MUTED = (120, 128, 136)


def _font(size, bold=False):
    names = ["arialbd.ttf", "arial.ttf"] if bold else ["arial.ttf"]
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _highlight_mask(size, px_boxes, blur_radius):
    """One blob per box, padded and blurred - nearby/overlapping boxes of the
    same concern merge into a single soft shape instead of separate hard
    rectangles, without needing explicit clustering."""
    mask = Image.new("L", size, 0)
    draw = ImageDraw.Draw(mask)
    for x0, y0, x1, y1 in px_boxes:
        pad_x, pad_y = (x1 - x0) * 0.2, (y1 - y0) * 0.2
        draw.ellipse([x0 - pad_x, y0 - pad_y, x1 + pad_x, y1 + pad_y], fill=255)
    return mask.filter(ImageFilter.GaussianBlur(blur_radius))


def _boundary_contours(mask, threshold=60):
    """Traces the outline of the (already blurred) highlight shape, like a
    segmentation boundary, instead of just filling it."""
    binary = (np.array(mask) > threshold).astype(np.uint8) * 255
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return contours, binary


def _centroid(binary):
    m = cv2.moments(binary, binaryImage=True)
    if m["m00"] == 0:
        return None
    return m["m10"] / m["m00"], m["m01"] / m["m00"]


def _draw_panel(canvas, detected, x0, height):
    """Draws the score-badge list and returns each badge's circle center in
    full-canvas coordinates, so the caller can connect it back to the zone
    on the photo with a leader line."""
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([x0, 0, x0 + PANEL_WIDTH, height], fill=PANEL_BG)
    draw.line([x0, 0, x0, height], fill=(222, 225, 229), width=2)

    title_font, name_font, score_font, muted_font = _font(18, bold=True), _font(15, bold=True), _font(17, bold=True), _font(12)
    pad = 24
    draw.text((x0 + pad, 22), "Detected concerns", fill=TEXT_DARK, font=title_font)

    if not detected:
        draw.text((x0 + pad, 60), "Nothing flagged on this photo.", fill=TEXT_MUTED, font=muted_font)
        return []

    anchors = []
    y = 64
    r = 22
    bar_w = PANEL_WIDTH - 2 * pad
    for concern in detected:
        color = CONCERN_COLORS.get(concern["id"], (120, 120, 120))
        label = CONCERN_LABELS.get(concern["id"], concern["id"])
        score = round(concern["confidence"] * 100)

        cx, cy = x0 + pad + r, y + r
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color)
        text = str(score)
        tw = draw.textlength(text, font=score_font)
        draw.text((cx - tw / 2, cy - 11), text, fill=(255, 255, 255), font=score_font)

        draw.text((cx + r + 14, y + 2), label, fill=TEXT_DARK, font=name_font)

        bar_y = y + 26
        bar_x0 = cx + r + 14
        bar_x1 = x0 + pad + bar_w
        draw.rounded_rectangle([bar_x0, bar_y, bar_x1, bar_y + 6], radius=3, fill=(226, 229, 232))
        fill_x1 = bar_x0 + (bar_x1 - bar_x0) * min(score, 100) / 100
        if fill_x1 > bar_x0:
            draw.rounded_rectangle([bar_x0, bar_y, fill_x1, bar_y + 6], radius=3, fill=color)

        anchors.append((concern["id"], cx, cy, r, color))
        y += 2 * r + 26
    return anchors


def annotate(image_path, report, out_path):
    im = Image.open(image_path).convert("RGB")
    W, H = im.size
    blur_radius = max(4, int(W * BLUR_RADIUS_FRAC))

    detected = [c for c in report if c["detected"] and c["boxes"]]

    overlay = Image.new("RGBA", im.size, (0, 0, 0, 0))
    boundaries = []  # (concern_id, contours, color, centroid) - drawn after the fill so they stay crisp
    for concern in detected:
        color = CONCERN_COLORS.get(concern["id"], (255, 255, 255))
        px_boxes = [[box[i] * (W if i % 2 == 0 else H) for i in range(4)] for box in concern["boxes"]]
        mask = _highlight_mask(im.size, px_boxes, blur_radius)
        color_layer = Image.new("RGBA", im.size, color + (0,))
        color_layer.putalpha(mask.point(lambda a: int(a * HIGHLIGHT_ALPHA / 255)))
        overlay = Image.alpha_composite(overlay, color_layer)
        contours, binary = _boundary_contours(mask)
        boundaries.append((concern["id"], contours, color, _centroid(binary)))

    blended = Image.alpha_composite(im.convert("RGBA"), overlay).convert("RGB")

    blended_bgr = cv2.cvtColor(np.array(blended), cv2.COLOR_RGB2BGR)
    for _, contours, color, _centroid_pt in boundaries:
        cv2.drawContours(blended_bgr, contours, -1, (color[2], color[1], color[0]), 2, lineType=cv2.LINE_AA)
    blended = Image.fromarray(cv2.cvtColor(blended_bgr, cv2.COLOR_BGR2RGB))

    canvas = Image.new("RGB", (W + PANEL_WIDTH, H), (255, 255, 255))
    canvas.paste(blended, (0, 0))
    anchors = _draw_panel(canvas, detected, W, H)

    # leader line from each zone's centroid on the photo out to its score circle
    draw = ImageDraw.Draw(canvas)
    centroid_by_id = {cid: pt for cid, _, _, pt in boundaries if pt is not None}
    for concern_id, cx, cy, r, color in anchors:
        start = centroid_by_id.get(concern_id)
        if start is None:
            continue
        draw.ellipse([start[0] - 4, start[1] - 4, start[0] + 4, start[1] + 4], fill=color, outline=(255, 255, 255), width=1)
        draw.line([start[0], start[1], cx - r, cy], fill=color, width=1)

    canvas.save(out_path, quality=92)
    return detected


def main():
    if len(sys.argv) != 3:
        print("Usage: python try_photos.py <photo_folder> <output_folder>")
        sys.exit(1)
    photo_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)

    models._load()
    rows = []
    photos = sorted(p for p in photo_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    for photo in photos:
        report = models.analyze(photo)
        out_path = out_dir / f"annotated_{photo.stem}.jpg"
        detected = annotate(photo, report, out_path)
        summary = [f"{CONCERN_LABELS.get(c['id'], c['id'])} ({round(c['confidence'] * 100)})" for c in detected]
        print(f"{photo.name}: {', '.join(summary) if summary else 'nothing detected'}")
        rows.append((photo.name, out_path.name, summary))

    cards = []
    for name, img, summary in rows:
        chips = "".join(f"<span class='chip'>{s}</span>" for s in summary) or "<span class='chip muted'>Nothing detected</span>"
        cards.append(f"""
        <div class="card">
          <img src="{img}">
          <div class="meta">
            <div class="filename">{name}</div>
            <div class="chips">{chips}</div>
          </div>
        </div>""")

    html = f"""<html><head><meta charset="utf-8"><style>
      body {{ font-family: -apple-system, Segoe UI, Roboto, sans-serif; background: #f4f5f7; margin: 0; padding: 40px; }}
      h1 {{ text-align: center; color: #212529; font-size: 24px; margin-bottom: 32px; }}
      .grid {{ display: flex; flex-wrap: wrap; gap: 24px; justify-content: center; }}
      .card {{ background: #fff; border-radius: 12px; box-shadow: 0 2px 10px rgba(0,0,0,0.08); overflow: hidden; width: 480px; }}
      .card img {{ width: 100%; display: block; }}
      .meta {{ padding: 14px 18px; }}
      .filename {{ font-weight: 600; color: #212529; margin-bottom: 8px; }}
      .chip {{ display: inline-block; background: #eef1f4; color: #495057; border-radius: 999px; padding: 4px 10px; font-size: 12px; margin: 0 6px 6px 0; }}
      .chip.muted {{ color: #adb5bd; }}
    </style></head><body>
      <h1>Skin Analysis - Test Report</h1>
      <div class="grid">{"".join(cards)}</div>
    </body></html>"""
    (out_dir / "report.html").write_text(html, encoding="utf-8")
    print(f"\nWrote {out_dir / 'report.html'}")


if __name__ == "__main__":
    main()
