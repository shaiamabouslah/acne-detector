"""One-off validation script (not part of the app): measures whether the new
face-crop preprocessing step in models.py helps or hurts recall on the one
labeled test set that exists in this repo (data_yolo/images/test_fsp,
test_spd). Compares the SAME deployed ONNX models and thresholds with the
face-crop step on vs off, at IoU>=0.3 box-level matching per class.

This is a regression check, not proof of real-world improvement: this test
set is itself made of pre-cropped dataset photos (not the uncontrolled,
varied-framing phone photos the face-crop step actually targets), so a wash
here is expected and still useful - it means the new step isn't quietly
hurting the one accuracy number that was already validated.

Run from app/backend/: python eval_face_crop_impact.py
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

import models

REPORT_PATH = Path(__file__).parent / "reports" / "face_crop_eval.json"

ROOT = Path(__file__).parent.parent.parent
DATA = ROOT / "data_yolo"
# label .txt files use the same global 9-class index as detector_metadata.json's
# "classes" list, NOT source_classes.json (that file only documents which of
# the 9 classes each source bothers to annotate at all).
GLOBAL_CLASSES = models.DET_META["classes"]


def iou(a, b):
    lt = np.maximum(a[:2], b[:2])
    rb = np.minimum(a[2:], b[2:])
    inter = np.clip(rb - lt, 0, None).prod()
    def area(x):
        return max(0, x[2] - x[0]) * max(0, x[3] - x[1])
    denom = area(a) + area(b) - inter
    return inter / denom if denom > 0 else 0.0


def load_gt(label_path, source):
    boxes = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text().strip().splitlines():
        if not line.strip():
            continue
        idx, cx, cy, w, h = line.split()
        idx = int(idx)
        canon = models.DETECTOR_TO_CANON.get(GLOBAL_CLASSES[idx])
        if canon is None:
            continue
        cx, cy, w, h = float(cx), float(cy), float(w), float(h)
        boxes.append((canon, [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]))
    return boxes


def predict(im, use_face_crop):
    if use_face_crop:
        face_im, ox, oy, cw, ch = models._crop_to_face(im)
    else:
        face_im, ox, oy, cw, ch = im, 0, 0, im.width, im.height
    det, _ = models._run_detector(face_im)
    out = {}
    for canon, boxes in det.items():
        out[canon] = [models._remap_box(b, ox, oy, cw, ch, im.width, im.height) for b, _ in boxes]
    return out


def evaluate(use_face_crop):
    tp_by_class, n_gt_by_class = {}, {}
    for source in ("fsp", "spd"):
        img_dir = DATA / "images" / f"test_{source}"
        lbl_dir = DATA / "labels" / f"test_{source}"
        for img_path in sorted(img_dir.glob("*.jpg")):
            im = ImageOps.exif_transpose(Image.open(img_path)).convert("RGB")
            gt = load_gt(lbl_dir / (img_path.stem + ".txt"), source)
            if not gt:
                continue
            preds = predict(im, use_face_crop)
            for canon, gbox in gt:
                n_gt_by_class[canon] = n_gt_by_class.get(canon, 0) + 1
                hit = any(iou(np.array(gbox), np.array(pbox)) >= 0.3 for pbox in preds.get(canon, []))
                if hit:
                    tp_by_class[canon] = tp_by_class.get(canon, 0) + 1
    return {c: (tp_by_class.get(c, 0), n) for c, n in n_gt_by_class.items()}


def main():
    models._load()
    print("Running WITHOUT face-crop...")
    without = evaluate(False)
    print("Running WITH face-crop...")
    with_crop = evaluate(True)

    print(f"\n{'class':<22}{'recall (off)':<16}{'recall (on)':<16}{'n_gt':<6}")
    classes = sorted(set(without) | set(with_crop))
    for c in classes:
        tp_off, n_off = without.get(c, (0, 0))
        tp_on, n_on = with_crop.get(c, (0, 0))
        n = n_off or n_on
        r_off = tp_off / n_off if n_off else float("nan")
        r_on = tp_on / n_on if n_on else float("nan")
        print(f"{c:<22}{r_off:<16.3f}{r_on:<16.3f}{n:<6}")

    total_off = sum(tp for tp, _ in without.values())
    total_n_off = sum(n for _, n in without.values())
    total_on = sum(tp for tp, _ in with_crop.values())
    total_n_on = sum(n for _, n in with_crop.values())
    recall_off = total_off / total_n_off
    recall_on = total_on / total_n_on
    print(f"\nOVERALL recall without face-crop: {total_off}/{total_n_off} = {recall_off:.3f}")
    print(f"OVERALL recall with face-crop:    {total_on}/{total_n_on} = {recall_on:.3f}")

    REPORT_PATH.parent.mkdir(exist_ok=True)
    REPORT_PATH.write_text(json.dumps({
        "overall_recall_crop_off": round(recall_off, 4),
        "overall_recall_crop_on": round(recall_on, 4),
        "n_gt_total": total_n_off,
        "per_class": {
            c: {
                "recall_crop_off": round(without.get(c, (0, 0))[0] / without.get(c, (0, 1))[1], 4) if without.get(c, (0, 0))[1] else None,
                "recall_crop_on": round(with_crop.get(c, (0, 0))[0] / with_crop.get(c, (0, 1))[1], 4) if with_crop.get(c, (0, 0))[1] else None,
                "n_gt": (without.get(c, (0, 0))[1] or with_crop.get(c, (0, 0))[1]),
            }
            for c in classes
        },
    }, indent=2))
    print(f"\nWrote {REPORT_PATH}")


if __name__ == "__main__":
    main()
