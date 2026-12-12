"""Proves (or disproves) that the face-crop preprocessing step actually helps
on the failure mode it targets: uncontrolled framing (standing further back,
off-center, background visible) - the thing eval_face_crop_impact.py's test
set can't measure, since those photos are already pre-cropped to the face.

Method: take each labeled test photo (already face-filling, confirmed
earlier) and paste it, unscaled, onto a bigger neutral-gray canvas at a
random offset, so the face occupies a known, shrunken fraction of the new
frame - a direct, controlled simulation of "photographed from further back,
off-center, with background." This changes the geometry (what the face-crop
step targets) without blurring or compressing the image (which the existing
degradation-robustness test in training/build_twostage.py already covers separately).
Ground-truth boxes are transformed by the exact same affine mapping as the
image, so recall scoring stays correct.

This is still not real photos - no synthetic test fully replaces one - but it
isolates and directly tests the specific variable face-crop targets, with
real ground truth, using the same deployed models/thresholds.

Run from app/backend/: python eval_framing_robustness.py
"""
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

import models
from eval_face_crop_impact import DATA, iou, load_gt, predict

FACE_FRACTIONS = [1.0, 0.7, 0.5, 0.35]  # 1.0 = original framing (baseline)
VARIANTS_PER_IMAGE = 2
PAD_COLOR = (114, 114, 114)  # same neutral gray the detector's own letterbox uses
REPORT_PATH = Path(__file__).parent / "reports" / "framing_robustness_eval.json"


def simulate_framing(im, boxes, face_fraction, seed):
    if face_fraction >= 0.999:
        return im, boxes
    rng = random.Random(seed)
    W, H = im.size
    new_W, new_H = int(round(W / face_fraction)), int(round(H / face_fraction))
    canvas = Image.new("RGB", (new_W, new_H), PAD_COLOR)
    ox = rng.randint(0, new_W - W)
    oy = rng.randint(0, new_H - H)
    canvas.paste(im, (ox, oy))
    new_boxes = []
    for canon, (x0, y0, x1, y1) in boxes:
        new_boxes.append((canon, [
            (ox + x0 * W) / new_W,
            (oy + y0 * H) / new_H,
            (ox + x1 * W) / new_W,
            (oy + y1 * H) / new_H,
        ]))
    return canvas, new_boxes


def evaluate(face_fraction, use_face_crop):
    tp, n_gt = 0, 0
    for source in ("fsp", "spd"):
        img_dir = DATA / "images" / f"test_{source}"
        lbl_dir = DATA / "labels" / f"test_{source}"
        for img_path in sorted(img_dir.glob("*.jpg")):
            im = ImageOps.exif_transpose(Image.open(img_path)).convert("RGB")
            gt = load_gt(lbl_dir / (img_path.stem + ".txt"), source)
            if not gt:
                continue
            n_variants = 1 if face_fraction >= 0.999 else VARIANTS_PER_IMAGE
            for v in range(n_variants):
                framed_im, framed_gt = simulate_framing(im, gt, face_fraction, seed=hash((img_path.stem, v)))
                preds = predict(framed_im, use_face_crop)
                for canon, gbox in framed_gt:
                    n_gt += 1
                    if any(iou(np.array(gbox), np.array(pbox)) >= 0.3 for pbox in preds.get(canon, [])):
                        tp += 1
    return tp, n_gt


def main():
    models._load()
    print(f"{'face occupies':<16}{'recall (crop off)':<20}{'recall (crop on)':<20}{'delta':<8}")
    results = []
    for frac in FACE_FRACTIONS:
        tp_off, n_off = evaluate(frac, use_face_crop=False)
        tp_on, n_on = evaluate(frac, use_face_crop=True)
        r_off = tp_off / n_off if n_off else float("nan")
        r_on = tp_on / n_on if n_on else float("nan")
        print(f"{frac:<16}{f'{tp_off}/{n_off}={r_off:.3f}':<20}{f'{tp_on}/{n_on}={r_on:.3f}':<20}{r_on - r_off:+.3f}")
        results.append({"face_fraction": frac, "recall_crop_off": round(r_off, 4), "recall_crop_on": round(r_on, 4),
                         "n_gt_off": n_off, "n_gt_on": n_on})

    flat = {}
    for r in results:
        frac = r["face_fraction"]
        for k, v in r.items():
            if k != "face_fraction":
                flat[f"{k}_at_{frac}"] = v

    REPORT_PATH.parent.mkdir(exist_ok=True)
    REPORT_PATH.write_text(json.dumps(flat, indent=2))
    print(f"\nWrote {REPORT_PATH}")


if __name__ == "__main__":
    main()
