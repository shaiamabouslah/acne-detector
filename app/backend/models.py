"""Loads the two exported ONNX models (face-lesion detector, concern classifier)
and merges their outputs into one list of skin concerns per photo."""
import json
from pathlib import Path

import mediapipe as mp
import numpy as np
import onnxruntime as ort
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision as mp_vision
from PIL import Image, ImageOps

# registers AVIF/HEIC decoders with Pillow as a side effect of importing them -
# stock Pillow can only open JPEG/PNG/etc, and browsers/phone cameras increasingly
# save photos in these formats even under a .jpg name, which 500'd every upload.
# Optional: the eval/DVC scripts that also import this module run under a
# separate (global) Python env that may not have these installed yet, and
# AVIF/HEIC support shouldn't be a hard requirement to load the CV models.
try:
    import pillow_avif  # noqa: F401
except ImportError:
    pass
try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass

MODELS_DIR = Path(__file__).parent / "models"
DET_META = json.loads((MODELS_DIR / "detector_metadata.json").read_text())
CLS_META = json.loads((MODELS_DIR / "classifier_metadata.json").read_text())
CLS_SCOPE = json.loads((MODELS_DIR / "classifier_scope.json").read_text())

PROV = ["CPUExecutionProvider"]
_detector_s1 = None
_detector_s2 = None
_classifier = None

FACE_DETECTOR_MODEL = MODELS_DIR / "blaze_face_short_range.tflite"
FACE_CROP_MARGIN = 0.7  # expand the detected face box by this fraction on each side
_face_detector = None

# canonical concern id -> detector class name (None if the detector does not cover it)
DETECTOR_TO_CANON = {
    "acne": "acne",
    "blackhead": "blackhead",
    "whitehead": "whitehead",
    "dark_spot": "dark_spots",
    "wrinkle": "wrinkles",
    "eye_bag": "eye_bag",
    "dark_circle": "dark_circle",
    "pore": "pores_dilates",
    "redness": "rougeurs_sensibilite",
}
# these two are only "weak" per detector_metadata.json's own verdict (no external
# validation at all, unlike the other detector-only concerns) - keep them tagged
# experimental rather than the detector's usual "fair" default.
WEAK_DETECTOR_CONCERNS = {"pores_dilates", "rougeurs_sensibilite"}
# canonical concern id -> classifier concern name, restricted to what scope.json
# actually vouches for (supported + experimental tiers only)
CLASSIFIER_TO_CANON = {}
for tier in ("supported", "experimental"):
    for name in CLS_SCOPE[tier]:
        CLASSIFIER_TO_CANON[name] = name  # classifier names already match canonical ids

CANON_STATUS = {}
for tier in ("supported", "experimental"):
    for name, spec in CLS_SCOPE[tier].items():
        CANON_STATUS[name] = tier
for canon in DETECTOR_TO_CANON.values():
    CANON_STATUS.setdefault(canon, "fair")
for canon in WEAK_DETECTOR_CONCERNS:
    CANON_STATUS[canon] = "experimental"

ALL_CONCERNS = [
    "acne", "dark_spots", "wrinkles", "blackhead", "whitehead", "eye_bag", "dark_circle",
    "pores_dilates", "rougeurs_sensibilite",
]


def _load():
    global _detector_s1, _detector_s2, _classifier
    if _detector_s1 is None:
        _detector_s1 = ort.InferenceSession(str(MODELS_DIR / "skin_stage1.onnx"), providers=PROV)
        _detector_s2 = ort.InferenceSession(str(MODELS_DIR / "skin_stage2.onnx"), providers=PROV)
        _classifier = ort.InferenceSession(str(MODELS_DIR / "skin_model.onnx"), providers=PROV)


def _load_face_detector():
    global _face_detector
    if _face_detector is None and FACE_DETECTOR_MODEL.exists():
        options = mp_vision.FaceDetectorOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=str(FACE_DETECTOR_MODEL))
        )
        _face_detector = mp_vision.FaceDetector.create_from_options(options)


def _crop_to_face(im):
    """Crops to the detected face (with margin) before the detector/classifier
    run, instead of feeding them the raw uploaded photo. Uncontrolled framing -
    different zoom, distance, and background across user photos - is a major
    source of the gap between in-distribution and external-photo accuracy, so
    normalizing scale/position this way is the single biggest lever available
    without retraining. Falls back to the untouched photo if no face is found
    or the face model isn't available, so this never breaks the pipeline.

    Returns (crop, offset_x, offset_y, crop_w, crop_h) in original-image pixel
    coordinates, so callers can map detection boxes on the crop back to
    normalized coordinates on the original photo."""
    _load_face_detector()
    W, H = im.size
    if _face_detector is None:
        return im, 0, 0, W, H
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.asarray(im))
    try:
        result = _face_detector.detect(mp_image)
    except Exception:
        return im, 0, 0, W, H
    if not result.detections:
        return im, 0, 0, W, H

    best = max(result.detections, key=lambda d: d.bounding_box.width * d.bounding_box.height)
    bb = best.bounding_box
    cx, cy = bb.origin_x + bb.width / 2, bb.origin_y + bb.height / 2
    side = max(bb.width, bb.height) * (1 + 2 * FACE_CROP_MARGIN)

    x0, y0 = max(0, int(cx - side / 2)), max(0, int(cy - side / 2))
    x1, y1 = min(W, int(cx + side / 2)), min(H, int(cy + side / 2))
    if x1 - x0 < 10 or y1 - y0 < 10:
        return im, 0, 0, W, H
    return im.crop((x0, y0, x1, y1)), x0, y0, x1 - x0, y1 - y0


def _letterbox(im, size):
    s = size / max(im.width, im.height)
    w, h = round(im.width * s), round(im.height * s)
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    px, py = (size - w) // 2, (size - h) // 2
    canvas.paste(im.resize((w, h), Image.BILINEAR), (px, py))
    return canvas, s, px, py


def _iou(a, b):
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(2)
    def area(x):
        return (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (area(a)[:, None] + area(b)[None] - inter + 1e-9)


def _nms(boxes, scores, thr=0.6):
    order, keep = scores.argsort()[::-1], []
    while len(order):
        i = order[0]
        keep.append(i)
        if len(order) == 1:
            break
        order = order[1:][_iou(boxes[i][None], boxes[order[1:]])[0] < thr]
    return keep


def _run_detector(im):
    classes = DET_META["classes"]
    thr9 = DET_META["thresholds"]
    sz, pad, minside = DET_META["crop"]["size"], DET_META["crop"]["pad"], DET_META["crop"]["min_side_px"]
    from_s1_7_to_9 = {1: 3, 2: 4, 3: 5, 4: 6, 5: 7, 6: 8}  # stage1's 7 classes -> index in the 9-class list

    canvas, s, px, py = _letterbox(im, DET_META["imgsz"])
    x = np.asarray(canvas, np.float32).transpose(2, 0, 1)[None] / 255.0
    out = _detector_s1.run(None, {_detector_s1.get_inputs()[0].name: x})[0][0].T
    cls, sc = out[:, 4:].argmax(1), out[:, 4:].max(1)
    m = sc >= 0.05
    cx, cy, w, h = out[m, 0], out[m, 1], out[m, 2], out[m, 3]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
    cls, sc = cls[m], sc[m]
    keep = []
    for c in set(cls.tolist()):
        idx = np.where(cls == c)[0]
        keep += [idx[i] for i in _nms(boxes[idx], sc[idx], 0.6)]
    if not keep:
        return {}, {}
    keep = np.array(keep, int)
    b = boxes[keep]
    b[:, [0, 2]] = (b[:, [0, 2]] - px) / s / im.width
    b[:, [1, 3]] = (b[:, [1, 3]] - py) / s / im.height
    b = np.clip(b, 0, 1)
    c, p = cls[keep], sc[keep]

    lesion_idx = np.where(c == 0)[0]
    other_idx = np.where(c != 0)[0]
    results = {}  # canon_name -> list of (box, score)
    near_miss = {}  # canon_name -> best raw score seen, even below its acceptance threshold

    for i in other_idx:
        name9 = classes[from_s1_7_to_9[int(c[i])]]
        canon = DETECTOR_TO_CANON.get(name9)
        if not canon:
            continue
        near_miss[canon] = max(near_miss.get(canon, 0.0), float(p[i]))
        if p[i] >= thr9[name9]:
            results.setdefault(canon, []).append((b[i].tolist(), float(p[i])))

    if len(lesion_idx):
        def crop(bb):
            W, H = im.size
            cx_, cy_ = (bb[0] + bb[2]) / 2 * W, (bb[1] + bb[3]) / 2 * H
            ww, hh = (bb[2] - bb[0]) * W, (bb[3] - bb[1]) * H
            side = max(ww, hh, minside) * (1 + pad)
            crop_im = im.crop((int(cx_ - side / 2), int(cy_ - side / 2), int(cx_ + side / 2), int(cy_ + side / 2)))
            return np.asarray(crop_im.resize((sz, sz), Image.BILINEAR))

        crops = np.stack([crop(b[i]) for i in lesion_idx]).astype(np.float32) / 255.0
        probs = _detector_s2.run(None, {"x": crops.transpose(0, 3, 1, 2)})[0]
        for j, i in enumerate(lesion_idx):
            k = 1 + int(probs[j, 1:].argmax())  # 1=acne 2=blackhead 3=whitehead
            name9 = ["background", "acne", "blackhead", "whitehead"][k]
            canon = DETECTOR_TO_CANON.get(name9)
            if not canon:
                continue
            score = float(p[i] * probs[j, k])
            near_miss[canon] = max(near_miss.get(canon, 0.0), score)
            if score >= thr9[name9]:
                results.setdefault(canon, []).append((b[i].tolist(), score))
    return results, near_miss


def _run_classifier(im):
    size = tuple(CLS_META["input"]["size"])
    img = im.resize(size, Image.BILINEAR)
    x = np.asarray(img, np.uint8).transpose(2, 0, 1)[None]
    probs = _classifier.run(None, {"image": x})[0][0]
    concerns = CLS_META["concerns"]
    out = {}
    for name, canon in CLASSIFIER_TO_CANON.items():
        p = float(probs[concerns.index(name)])
        tier = "supported" if name in CLS_SCOPE["supported"] else "experimental"
        thr = CLS_SCOPE[tier][name]["threshold"]
        out[canon] = (p, p >= thr)
    return out


def _remap_box(box, ox, oy, cw, ch, W, H):
    """Maps a box in crop-local normalized coordinates (as returned by
    _run_detector on the face crop) back to normalized coordinates on the
    original, uncropped photo - needed because the client overlays boxes on
    the original photo, not on the internal face crop."""
    x0, y0, x1, y1 = box
    return [
        (ox + x0 * cw) / W,
        (oy + y0 * ch) / H,
        (ox + x1 * cw) / W,
        (oy + y1 * ch) / H,
    ]


def analyze(image_path):
    """Runs both models on one photo and returns a merged, de-duplicated verdict per concern."""
    _load()
    im = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
    face_im, ox, oy, cw, ch = _crop_to_face(im)
    det, near_miss = _run_detector(face_im)
    cls = _run_classifier(face_im)
    def remap_box(box):
        return _remap_box(box, ox, oy, cw, ch, im.width, im.height)

    report = []
    for canon in ALL_CONCERNS:
        det_boxes = det.get(canon, [])
        det_score = max((s for _, s in det_boxes), default=0.0)
        cls_score, cls_detected = cls.get(canon, (0.0, False))
        detected = cls_detected or bool(det_boxes)
        confidence = max(det_score, cls_score)
        source = "classifier+detector" if (cls_detected and det_boxes) else ("classifier" if cls_detected else ("detector" if det_boxes else "none"))
        report.append({
            "id": canon,
            "detected": detected,
            "confidence": round(confidence, 3),
            # best raw signal even when it stayed under the acceptance threshold,
            # so chat can still ask about a near-miss instead of seeing a flat 0
            "near_miss": 0.0 if detected else round(max(near_miss.get(canon, 0.0), cls_score), 3),
            "status": CANON_STATUS.get(canon, "fair"),
            "source": source,
            "boxes": [remap_box(box) for box, _ in det_boxes],
        })
    report.sort(key=lambda r: r["confidence"], reverse=True)
    return report
