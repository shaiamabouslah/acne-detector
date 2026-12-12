"""Roboflow COCO exports -> one YOLO dataset with a photo-grouped split.

Splits come from the duplicate groups of facial-skin-audit (all augmented copies of one photo share a split).
Training keeps every copy; val and test keep one copy per photo. Val and test are separated by source because the
two sources annotate different classes, so each class is scored only on images from a source that annotates it.
"""
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps

AUDIT = Path(r"C:\Users\HP\Desktop\facial-skin-audit")
RAW = AUDIT / "data" / "raw"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent.parent / "data_yolo"
MAX_SIDE = 1024

CLASSES = ["acne", "blackhead", "whitehead", "dark_spot", "pore", "wrinkle", "eye_bag", "redness", "dark_circle"]
RENAME = {"acne": "acne", "blackhead": "blackhead", "blackheads": "blackhead", "whiteheads": "whitehead", "dark-spots": "dark_spot", "englarged-pores": "pore",
          "englarged pores": "pore", "wrinkles": "wrinkle", "eyebags": "eye_bag", "skin-redness": "redness", "dark circles": "dark_circle"}
SOURCES = {"face_skin_problems": ("face-skin-problems", "fsp"), "skin_problems_detection": ("skin-problems-detection", "spd")}

issues = pd.read_csv(AUDIT / "work" / "issues_report.csv")
split = pd.read_csv(AUDIT / "work" / "manifest_split.csv")
group_split = dict(zip(split.dup_group, split.split))
issues["split"] = issues.dup_group.map(group_split)
issues = issues[issues.issue.isna() & issues.split.notna()]
issues["is_rep"] = issues.keep.astype(bool)

if OUT.exists():
    shutil.rmtree(OUT)
stats, per_source_classes = Counter(), {}
for source, (folder, tag) in SOURCES.items():
    rows = issues[issues.source == source]
    ann = {}
    for part in ["train", "valid", "test"]:
        f = RAW / folder / part / "_annotations.coco.json"
        j = json.loads(f.read_text())
        cats = {c["id"]: RENAME.get(c["name"].lower()) for c in j["categories"]}
        imgs = {i["id"]: i for i in j["images"]}
        for a in j["annotations"]:
            im = imgs[a["image_id"]]
            ann.setdefault((part, im["file_name"]), (im, []))[1].append((cats[a["category_id"]], a["bbox"]))
    seen = set()
    for _, r in rows.iterrows():
        part = r.orig_split if r.orig_split != "val" else "valid"
        rel = Path(r.path)
        key = (rel.parts[-2], rel.name)
        im, boxes = ann.get(key, (None, []))
        if im is None:
            im = {"width": int(r.width), "height": int(r.height)}
        sp = r.split
        if sp != "train" and not r.is_rep:
            continue
        name = f"{sp}_{tag}"
        (OUT / "images" / name).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / name).mkdir(parents=True, exist_ok=True)
        stem = f"{tag}_{rel.stem}"[:150]
        img = ImageOps.exif_transpose(Image.open(RAW / rel)).convert("RGB")
        w, h = img.size
        lines = []
        for cls, (x, y, bw, bh) in boxes:
            if cls is None:
                continue
            x0, y0, x1, y1 = max(0, x), max(0, y), min(im["width"], x + bw), min(im["height"], y + bh)
            if x1 - x0 < 2 or y1 - y0 < 2:
                stats["tiny_dropped"] += 1
                continue
            lines.append(f"{CLASSES.index(cls)} {(x0 + x1) / 2 / im['width']:.6f} {(y0 + y1) / 2 / im['height']:.6f} {(x1 - x0) / im['width']:.6f} {(y1 - y0) / im['height']:.6f}")
            stats[f"{sp}/{tag}/{cls}"] += 1
            per_source_classes.setdefault(tag, set()).add(cls)
        if max(w, h) > MAX_SIDE:
            s = MAX_SIDE / max(w, h)
            img = img.resize((round(w * s), round(h * s)), Image.LANCZOS)
        img.save(OUT / "images" / name / f"{stem}.jpg", quality=92)
        (OUT / "labels" / name / f"{stem}.txt").write_text("\n".join(lines))
        stats[f"images/{name}"] += 1

(OUT / "source_classes.json").write_text(json.dumps({k: sorted(v) for k, v in per_source_classes.items()}, indent=1))
for k in sorted(stats):
    print(k, stats[k])
