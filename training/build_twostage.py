"""Builds skin_twostage.ipynb from the cell sources below. Usage: python build_twostage.py"""
import json
from pathlib import Path

CELLS = []


def md(text):
    CELLS.append(("markdown", text.strip("\n")))


def code(text):
    CELLS.append(("code", text.strip("\n")))


md(r'''
# Facial skin lesions in two stages: detect, then classify each box

Run 1 (one YOLO model with nine classes) counted acne well (Spearman 0.82 to 0.86) but could not tell acne, blackhead and whitehead apart and was weak on most other classes. Here the work is split:

1. **Stage 1, where**: a YOLO detector with merged lesion classes: *lesion* (acne + blackhead + whitehead are one class, because annotators disagree on which is which), dark spot, pore, wrinkle, eye bag, redness, dark circle.
2. **Stage 2, what**: a small CNN looks at a crop around every *lesion* box and decides *background* (false alarm), *acne*, *blackhead* or *whitehead*. It is trained on ground-truth crops with jitter (so it tolerates imprecise boxes) plus hard negatives taken from stage-1 false alarms.
3. **Stage 2b, which acne (experimental)**: a CNN trained on the Kaggle dataset *Acne Dataset Image* (tiswan14, close-up patches of blackhead, whitehead, papule, pustule, cyst) labels acne boxes with a subtype. Those patches are not face photos, there is no ground truth for subtypes on faces, so this label is shown as a hint and never scored end to end; it is scored only on held-out originals of its own dataset.

Questions answered with numbers on the untouched test photos:
* does stage 2 reduce false alarms of stage 1 (merged *lesion* class, AP50 and F1 with and without it)?
* how well can a crop be typed (acne / blackhead / whitehead), and what does the end-to-end result look like per type?
* how good is the subtype classifier on photos it has not seen?

Same data and rules as run 1: two Roboflow exports (CC BY 4.0) converted by `convert_to_yolo.py`, split by photo group, and every class scored **only on the sources that annotate it**. Not a diagnostic device. Run with Internet **On**; add the detector data and, for stage 2b, the dataset `tiswan14/acne-dataset-image` as inputs.
''')

code(r'''
import json, os, re, shutil, subprocess, sys, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
try:
    from IPython.display import display
except ImportError:
    display = print

warnings.filterwarnings("ignore")
try:
    import ultralytics
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics"], check=True)
    import ultralytics
from ultralytics import YOLO, settings
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image

settings.update({"mlflow": False})          # tracking is done explicitly below
ON_KAGGLE = Path("/kaggle/working").exists()
if ON_KAGGLE:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "mlflow"], check=False)

PRESET = os.environ.get("SKIN_PRESET", "fast")          # "demo" (checks the notebook runs), "fast"
CFG = dict(
    demo=dict(det="yolov8n.pt", epochs=1, imgsz=320, batch=8, fraction=0.04, hours=None, patience=5, crop_epochs=1, crop_cap=120, sub_epochs=1, sub_cap=200),
    fast=dict(det="yolov8s.pt", epochs=60, imgsz=960, batch=16, fraction=1.0, hours=4.5, patience=20, crop_epochs=18, crop_cap=4500, sub_epochs=25, sub_cap=4000),
)[PRESET]
IMGSZ = CFG["imgsz"]
SEED = 0
np.random.seed(SEED)
torch.manual_seed(SEED)
DEVICE = 0 if torch.cuda.is_available() else "cpu"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
WORKERS = 2 if torch.cuda.is_available() else 0

WORK = Path(os.environ.get("SKIN_WORK", "/kaggle/working" if ON_KAGGLE else "work"))
WORK.mkdir(parents=True, exist_ok=True)
OUT = WORK / "results"
OUT.mkdir(exist_ok=True)
FIG = OUT / "figs"
FIG.mkdir(exist_ok=True)
print(f"preset {PRESET} | device {DEV} | imgsz {IMGSZ} | detector {CFG['det']} | ultralytics {ultralytics.__version__}")

try:
    import mlflow
    # Shared tracking server (e.g. DagsHub) if its URI/credentials are available as
    # Kaggle Secrets (Add-ons > Secrets: MLFLOW_TRACKING_URI, _USERNAME, _PASSWORD) -
    # runs then land directly in the project's real MLflow, no manual backfill needed.
    # Falls back to a throwaway local sqlite (this Kaggle session only) otherwise.
    try:
        from kaggle_secrets import UserSecretsClient
        secrets = UserSecretsClient()
        for key in ("MLFLOW_TRACKING_URI", "MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD"):
            os.environ.setdefault(key, secrets.get_secret(key))
    except Exception:
        pass
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "").strip() or f"sqlite:///{(WORK / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("skin-detector-detection" if "MLFLOW_TRACKING_URI" in os.environ else "skin-twostage")
    MLFLOW_ON = True
    print("MLflow tracking to:", tracking_uri)
except Exception as e:
    MLFLOW_ON = False
    print("MLflow off:", type(e).__name__)
''')

md(r'''
## 1. Data: find, copy, merge the lesion classes
The detector data folder is read-only on Kaggle, so it is copied (about 175 MB). Two label sets are kept: the original nine classes (used for stage 2 and for the end-to-end scores) and a merged seven-class set for stage 1 (acne, blackhead, whitehead become *lesion*; two boxes of the same merged class that overlap by more than 0.7 are one).
''')

code(r'''
def assemble_parts(roots):
    parts = sorted(p for r in roots if r.exists() for p in r.rglob("skin_data.zip.part*"))
    if not parts:
        return None
    zip_path, target = WORK / "skin_data.zip", WORK / "data_src"
    if not target.exists():
        with open(zip_path, "wb") as out:
            for p in parts:
                out.write(p.read_bytes())
        shutil.unpack_archive(str(zip_path), str(target))
        zip_path.unlink()
        print(f"joined {len(parts)} parts into {target}")
    return target


def find_data():
    roots = [Path(os.environ["SKIN_INPUT"])] if os.environ.get("SKIN_INPUT") else [Path("/kaggle/input")]
    cands = [Path(os.environ["SKIN_DATA"])] if os.environ.get("SKIN_DATA") else []
    joined = assemble_parts(roots)
    if joined is not None:
        cands.append(joined)
    for root in roots + [Path(".")]:
        if root.exists():
            cands += [p.parent for p in root.rglob("source_classes.json") if list(json.loads(p.read_text())) != ["rfacne"]]
    for c in cands:
        if (c / "images").exists() and (c / "labels").exists():
            return c
    raise FileNotFoundError("dataset not found: add the skin-detector data as an input")


def find_extra():
    """The rfacne source built by the overlap notebook (skin_v2_det.zip or its unpacked folder), if it is attached."""
    roots = [Path(os.environ["SKIN_INPUT"])] if os.environ.get("SKIN_INPUT") else [Path("/kaggle/input")]
    target = WORK / "extra_det"
    for root in roots:
        if not root.exists():
            continue
        for z in root.rglob("skin_v2_det.zip"):
            if not target.exists():
                shutil.unpack_archive(str(z), str(target))
            return target
        for p in root.rglob("source_classes.json"):
            if list(json.loads(p.read_text())) == ["rfacne"] and (p.parent / "images").exists():
                return p.parent
    return None


SRC = find_data()
DATA = WORK / "data"
if not DATA.exists():
    shutil.copytree(SRC, DATA)
    EXTRA = find_extra()
    if EXTRA is not None:
        for kind in ("images", "labels"):
            for folder in sorted((EXTRA / kind).iterdir()):
                shutil.copytree(folder, DATA / kind / folder.name, dirs_exist_ok=True)
        merged = json.loads((DATA / "source_classes.json").read_text())
        merged.update(json.loads((EXTRA / "source_classes.json").read_text()))
        (DATA / "source_classes.json").write_text(json.dumps(merged))
        print("merged the rfacne source:", {f.name: len(list(f.glob("*.jpg"))) for f in sorted((EXTRA / "images").iterdir())})

CLASSES = ["acne", "blackhead", "whitehead", "dark_spot", "pore", "wrinkle", "eye_bag", "redness", "dark_circle"]
CLASSES7 = ["lesion", "dark_spot", "pore", "wrinkle", "eye_bag", "redness", "dark_circle"]
TO7 = [0, 0, 0, 1, 2, 3, 4, 5, 6]                     # index in CLASSES -> index in CLASSES7
FROM7 = {1: 3, 2: 4, 3: 5, 4: 6, 5: 7, 6: 8}           # non-lesion stage-1 class -> index in CLASSES
SOURCE_CLASSES = json.loads((DATA / "source_classes.json").read_text())
SOURCES = sorted(SOURCE_CLASSES)
ANN9 = {s: {CLASSES.index(c) for c in SOURCE_CLASSES[s]} for s in SOURCES}
ANN7 = {s: {TO7[i] for i in ANN9[s]} for s in SOURCES}
COLORS = dict(acne="#e63946", blackhead="#1d3557", whitehead="#48cae4", dark_spot="#ffb703", pore="#2a9d8f", wrinkle="#c77dff", eye_bag="#fb8500", redness="#ff70a6", dark_circle="#8d99ae", lesion="#e63946")


def iou_matrix(a, b):
    lt, rb = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(2)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (area(a)[:, None] + area(b)[None] - inter + 1e-9)


def read_labels(root, split, source):
    """{image stem: (class ids, normalised xyxy)} from YOLO label files."""
    out = {}
    for f in sorted((root / "labels" / f"{split}_{source}").glob("*.txt")):
        a = np.array([[float(v) for v in l.split()] for l in f.read_text().split("\n") if l.strip()]).reshape(-1, 5)
        xy = np.concatenate([a[:, 1:3] - a[:, 3:5] / 2, a[:, 1:3] + a[:, 3:5] / 2], 1)
        out[f.stem] = (a[:, 0].astype(int), xy)
    return out


SPLITS = ["train", "val", "test"]
GT9 = {(sp, s): read_labels(DATA, sp, s) for sp in SPLITS for s in SOURCES}

DATA_M = WORK / "data_m"
if not DATA_M.exists():
    shutil.copytree(DATA / "images", DATA_M / "images")
    for (sp, s), imgs in GT9.items():
        d = DATA_M / "labels" / f"{sp}_{s}"
        d.mkdir(parents=True, exist_ok=True)
        for k, (gc, gxy) in imgs.items():
            c7 = np.array([TO7[c] for c in gc], int)
            keep = np.ones(len(c7), bool)
            for c in set(c7.tolist()):
                idx = np.where(c7 == c)[0]
                if len(idx) > 1:
                    m = iou_matrix(gxy[idx], gxy[idx])
                    for a in range(len(idx)):
                        if keep[idx[a]]:
                            for b in range(a + 1, len(idx)):
                                if m[a, b] > 0.7:
                                    keep[idx[b]] = False
            lines = []
            for c, (x0, y0, x1, y1) in zip(c7[keep], gxy[keep]):
                lines.append(f"{c} {(x0 + x1) / 2:.6f} {(y0 + y1) / 2:.6f} {x1 - x0:.6f} {y1 - y0:.6f}")
            (d / f"{k}.txt").write_text("\n".join(lines))
GT7 = {(sp, s): read_labels(DATA_M, sp, s) for sp in SPLITS for s in SOURCES}


def write_yaml(name, train, val):
    lines = [f"path: {DATA_M.resolve().as_posix()}", "train: [" + ", ".join(train) + "]", "val: [" + ", ".join(val) + "]", "names:"] + [f"  {i}: {c}" for i, c in enumerate(CLASSES7)]
    p = WORK / f"{name}.yaml"
    p.write_text("\n".join(lines))
    return p


ALL = write_yaml("all", [f"images/train_{s}" for s in SOURCES], [f"images/val_{s}" for s in SOURCES])

rows = []
for (sp, s), imgs in GT9.items():
    for k, (gc, _) in imgs.items():
        rows.append(dict(split=sp, source=s, image=k, n=len(gc), **{c: int((gc == i).sum()) for i, c in enumerate(CLASSES)}))
IMG = pd.DataFrame(rows)
print("images per split and source:")
print(IMG.groupby(["split", "source"]).size().unstack())
print("\nboxes per class (original labels):")
display(IMG.groupby(["split", "source"])[CLASSES].sum())
n7 = pd.DataFrame([dict(split=sp, source=s, **{c: int(sum((gc == i).sum() for gc, _ in imgs.values())) for i, c in enumerate(CLASSES7)}) for (sp, s), imgs in GT7.items()]).set_index(["split", "source"]).sort_index()
print("boxes per class after merging (stage 1 labels):")
display(n7)
''')

md(r'''
## 2. Stage 1: train the merged-class detector
Mosaic and colour augmentation on, horizontal flip only (faces), mosaic switched off for the last epochs. Same recipe as run 1 so the two runs are comparable; only the labels changed.
''')

code(r'''
RUNS = WORK / "runs"
t0 = time.time()
name = Path(CFG["det"]).stem
model = YOLO(CFG["det"])
model.train(data=str(ALL), epochs=CFG["epochs"], imgsz=IMGSZ, batch=CFG["batch"], seed=SEED, project=str(RUNS), name=name, exist_ok=True, patience=CFG["patience"],
            cos_lr=True, close_mosaic=10, fliplr=0.5, flipud=0.0, degrees=8, scale=0.4, hsv_h=0.015, hsv_s=0.5, hsv_v=0.35, workers=WORKERS, device=DEVICE,
            fraction=CFG["fraction"], time=CFG["hours"], plots=False, verbose=False, amp=True)
BEST_PT = RUNS / name / "weights" / "best.pt"
MODEL = YOLO(str(BEST_PT))
print(f"{name}: {BEST_PT} ({BEST_PT.stat().st_size / 1e6:.1f} MB), trained in {(time.time() - t0) / 60:.0f} min")
''')

md(r'''
## 3. Scoring code shared by every stage
For each image and class, predictions are matched to ground truth greedily by confidence at IoU 0.5. Because a prediction's match does not depend on lower-confidence ones, one pass gives (score, is-true-positive) pairs; precision, recall and F1 at any threshold and AP50 (101-point interpolation) are then cheap, and the bootstrap resamples images. A class is only scored on the sources that annotate it.
''')

code(r'''
EMPTY = (np.zeros(0, int), np.zeros((0, 4)), np.zeros(0))


def predict_folder(model, folder, conf=0.05):
    out = {}
    for r in model.predict(source=str(folder), imgsz=IMGSZ, conf=conf, iou=0.6, max_det=300, verbose=False, stream=True, device=DEVICE):
        out[Path(r.path).stem] = (r.boxes.cls.cpu().numpy().astype(int), r.boxes.xyxyn.cpu().numpy(), r.boxes.conf.cpu().numpy())
    return out


def per_image(gt, pred, ci):
    gc, gxy = gt
    pc, pxy, ps = pred
    g = gxy[gc == ci]
    sel = pc == ci
    p, s = pxy[sel], ps[sel]
    order = np.argsort(-s)
    p, s = p[order], s[order]
    used = np.zeros(len(g), bool)
    tp = np.zeros(len(p))
    for i, box in enumerate(p):
        if len(g):
            ious = iou_matrix(box[None], g)[0]
            ious[used] = 0
            j = int(ious.argmax())
            if ious[j] >= 0.5:
                used[j] = True
                tp[i] = 1
    return s, tp, len(g)


def build(GT, PRED, split, ann, n_classes):
    R = {}
    for s in SOURCES:
        for k, g in GT[(split, s)].items():
            pr = PRED[(split, s)].get(k, EMPTY)
            for ci in range(n_classes):
                if ci in ann[s]:
                    R[(ci, s, k)] = per_image(g, pr, ci)
    return R


def pick(R, ci, sources=None, keys=None):
    items = [v for (c, s, k), v in R.items() if c == ci and (sources is None or s in sources) and (keys is None or (s, k) in keys)]
    if not items:
        return np.zeros(0), np.zeros(0), 0
    return np.concatenate([i[0] for i in items]), np.concatenate([i[1] for i in items]), sum(i[2] for i in items)


def prf_at(s, tp, n, thr):
    k = s >= thr
    t = tp[k].sum()
    f = k.sum() - t
    return t / max(1, t + f), t / max(1, n), 2 * t / max(1, 2 * t + f + (n - t))


def ap50(s, tp, n):
    if n == 0 or len(s) == 0:
        return 0.0
    o = np.argsort(-s)
    ct, cf = np.cumsum(tp[o]), np.cumsum(1 - tp[o])
    rec, prec = ct / n, ct / (ct + cf)
    mrec, mpre = np.concatenate([[0], rec, [1]]), np.concatenate([[1], prec, [0]])
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    return float(np.interp(np.linspace(0, 1, 101), mrec, mpre).mean())


GRID = np.round(np.linspace(0.05, 0.9, 35), 3)


def best_thr(R, ci, sources=None):
    s, tp, n = pick(R, ci, sources)
    best_t, best_f = 0.25, -1
    for t in GRID:
        f = prf_at(s, tp, n, t)[2]
        if f > best_f:
            best_t, best_f = float(t), f
    return best_t


def table(R, thr, ann, names, tag=""):
    rows = []
    for ci, c in enumerate(names):
        for s in SOURCES:
            if ci in ann[s]:
                sc, tp, n = pick(R, ci, [s])
                p, r, f = prf_at(sc, tp, n, thr[c])
                rows.append(dict(model=tag, source=s, concern=c, n_boxes=n, AP50=ap50(sc, tp, n), precision=p, recall=r, F1=f, threshold=thr[c]))
    return pd.DataFrame(rows)


rng = np.random.default_rng(0)


def boot_f1(R, ci, t, n=100):
    keys = sorted({(s, k) for (c, s, k) in R if c == ci})
    vals = []
    for _ in range(n):
        sel = [keys[i] for i in rng.integers(0, len(keys), len(keys))]
        items = [R[(ci, s, k)] for s, k in sel]
        s_, tp_ = np.concatenate([i[0] for i in items]), np.concatenate([i[1] for i in items])
        vals.append(prf_at(s_, tp_, sum(i[2] for i in items), t)[2])
    return np.percentile(vals, [2.5, 97.5])


def verdict_of(tab, c):
    t = tab[(tab.concern == c) & (tab.n_boxes >= 20)]
    if t.empty:
        return "too few test boxes to judge"
    ap = float(np.average(t.AP50, weights=t.n_boxes))
    return "usable" if ap >= 0.5 else "fair" if ap >= 0.25 else "weak"
''')

md(r'''
## 4. Stage 1 results on validation and test
Thresholds per class are chosen on validation (best F1), then applied to test.
''')

code(r'''
PRED7 = {(sp, s): predict_folder(MODEL, DATA_M / "images" / f"{sp}_{s}") for sp in ["val", "test"] for s in SOURCES}
R7_val = build(GT7, PRED7, "val", ANN7, len(CLASSES7))
R7_test = build(GT7, PRED7, "test", ANN7, len(CLASSES7))
THR7 = {c: best_thr(R7_val, i) for i, c in enumerate(CLASSES7)}
print("stage 1 thresholds:", THR7)
S1_TABLE = table(R7_test, THR7, ANN7, CLASSES7, "stage1")
display(S1_TABLE.round(3))
''')

md(r'''
## 5. Stage 2: crops around lesions, and a classifier that types them
Crop = the box grown by 35% (at least 24 px), resized to 96 x 96. Training samples:
* **acne / blackhead / whitehead**: ground-truth lesion boxes of the training photos; rare types get several jittered copies (shift up to 15% of the box, scale 0.8 to 1.25) so the classifier does not depend on perfectly placed boxes;
* **background**: stage-1 *lesion* detections on training photos that overlap no true lesion (the false alarms stage 2 must reject) plus random crops that overlap no annotated box.

Validation crops (same recipe on the validation photos) choose the best epoch; the test crops stay untouched. Backbone: ResNet-18, ImageNet weights, all layers fine-tuned.
''')

code(r'''
SZ, PAD, MINSIDE = 96, 0.35, 24
LES = {"acne": 1, "blackhead": 2, "whitehead": 3}          # stage 2 class ids, 0 = background
LES_NAMES = ["background", "acne", "blackhead", "whitehead"]
crng = np.random.default_rng(1)


def crop_box(im, b, jitter=False):
    W, H = im.size
    cx, cy, w, h = (b[0] + b[2]) / 2 * W, (b[1] + b[3]) / 2 * H, (b[2] - b[0]) * W, (b[3] - b[1]) * H
    if jitter:
        cx += crng.uniform(-0.15, 0.15) * max(w, h)
        cy += crng.uniform(-0.15, 0.15) * max(w, h)
        sc = crng.uniform(0.8, 1.25)
        w, h = w * sc, h * sc
    side = max(w, h, MINSIDE) * (1 + PAD)
    return np.asarray(im.crop((int(cx - side / 2), int(cy - side / 2), int(cx + side / 2), int(cy + side / 2))).resize((SZ, SZ), Image.BILINEAR))


def img_path(sp, s, k):
    return DATA / "images" / f"{sp}_{s}" / f"{k}.jpg"


def lesion_set(split, train):
    """Crops and labels for stage 2 from ground truth and (background) from stage-1 detections."""
    fg_boxes = []
    for s in SOURCES:
        for k, (gc, gxy) in GT9[(split, s)].items():
            for c, b in zip(gc, gxy):
                if CLASSES[c] in LES:
                    fg_boxes.append((s, k, LES[CLASSES[c]], b))
    counts = pd.Series([f[2] for f in fg_boxes]).value_counts().to_dict()
    cap = CFG["crop_cap"]
    chosen = []
    for cid in LES.values():
        items = [f for f in fg_boxes if f[2] == cid]
        crng.shuffle(items)
        items = items[:cap]
        copies = int(np.clip(np.ceil((cap / 3 if train else 1) / max(1, len(items))), 1, 6)) if train else 1
        for f in items:
            chosen += [(f, j > 0) for j in range(copies)]
    X, y, rows = [], [], []
    by_img = {}
    for (s, k, cid, b), jit in chosen:
        by_img.setdefault((s, k), []).append((cid, b, jit))
    bg_target = int(cap * 1.2)
    bg_pool = []
    for s in SOURCES:
        for k, (gc, gxy) in GT9[(split, s)].items():
            lesion_gt = gxy[np.isin(gc, [0, 1, 2])]
            pc, pxy, ps = PRED7[(split, s)].get(k, EMPTY) if split != "train" else TRAIN_PRED7[s].get(k, EMPTY)
            fp = pxy[(pc == 0) & (ps >= 0.05)]
            if len(fp) and len(lesion_gt):
                fp = fp[iou_matrix(fp, lesion_gt).max(1) < 0.3]
            for b in fp:
                bg_pool.append((s, k, b, "detector"))
            if len(gxy):
                for _ in range(2):
                    w, h = np.exp(crng.normal(np.log(0.05), 0.5, 2)).clip(0.01, 0.4)
                    x0, y0 = crng.uniform(0, 1 - w), crng.uniform(0, 1 - h)
                    b = np.array([x0, y0, x0 + w, y0 + h])
                    if iou_matrix(b[None], gxy).max() < 0.1:
                        bg_pool.append((s, k, b, "random"))
    order = crng.permutation(len(bg_pool))[:bg_target]
    for i in order:
        s, k, b, kind = bg_pool[i]
        by_img.setdefault((s, k), []).append((0, b, False))
    for (s, k), items in by_img.items():
        im = Image.open(img_path(split, s, k)).convert("RGB")
        for cid, b, jit in items:
            X.append(crop_box(im, b, jit))
            y.append(cid)
            rows.append((s, k))
    return np.stack(X), np.array(y), rows


TRAIN_PRED7 = {s: predict_folder(MODEL, DATA_M / "images" / f"train_{s}") for s in SOURCES}
t0 = time.time()
Xtr, ytr, _ = lesion_set("train", True)
Xva, yva, _ = lesion_set("val", False)
Xte, yte, ROWS_TE = lesion_set("test", False)
for nm, y in [("train", ytr), ("val", yva), ("test", yte)]:
    print(nm, {LES_NAMES[i]: int((y == i).sum()) for i in range(4)})
print(f"crops built in {time.time() - t0:.0f} s")

import matplotlib
import matplotlib.pyplot as plt
fig, ax = plt.subplots(4, 10, figsize=(15, 6.4))
for r in range(4):
    idx = np.where(ytr == r)[0]
    for c in range(10):
        ax[r, c].axis("off")
        if c < len(idx):
            ax[r, c].imshow(Xtr[idx[c * max(1, len(idx) // 10)]])
    ax[r, 0].set_title(LES_NAMES[r], fontsize=9, loc="left")
plt.tight_layout()
plt.savefig(FIG / "stage2_crops.png", dpi=80)
plt.show()
''')

code(r'''
IM_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IM_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def make_backbone(n_out):
    m = torchvision.models.resnet18()
    try:
        m.load_state_dict(torchvision.models.ResNet18_Weights.IMAGENET1K_V1.get_state_dict(progress=False))
        print("backbone: resnet18 ImageNet weights")
    except Exception:
        local = os.environ.get("SKIN_RESNET")
        if local and Path(local).exists():
            from safetensors.torch import load_file
            m.load_state_dict({k: v for k, v in load_file(local).items() if not k.startswith("fc.")}, strict=False)
            print("backbone: resnet18 ImageNet weights (local file)")
        else:
            print("backbone: random initialisation (pretrained weights unavailable)")
    m.fc = nn.Linear(512, n_out)
    return m


class Wrapped(nn.Module):
    """Normalisation and softmax inside the exported graph: input float32 NCHW RGB 0-1, output probabilities."""
    def __init__(self, m):
        super().__init__()
        self.m = m
        self.register_buffer("mean", IM_MEAN.clone())
        self.register_buffer("std", IM_STD.clone())

    def forward(self, x):
        return torch.softmax(self.m((x - self.mean) / self.std), 1)


def to_batch(X):
    return torch.from_numpy(X).permute(0, 3, 1, 2).float() / 255


def augment(x, min_scale):
    B, _, S, _ = x.shape
    out = []
    for i in range(B):
        side = max(8, int(S * np.random.uniform(min_scale, 1)))
        a, b = np.random.randint(0, S - side + 1), np.random.randint(0, S - side + 1)
        out.append(F.interpolate(x[i:i + 1, :, a:a + side, b:b + side], size=(SZ, SZ), mode="bilinear", align_corners=False))
    x = torch.cat(out)
    flip = torch.rand(B, 1, 1, 1, device=x.device) < 0.5
    x = torch.where(flip, x.flip(3), x)
    mean = x.mean((1, 2, 3), keepdim=True)
    x = (x - mean) * torch.empty(B, 1, 1, 1, device=x.device).uniform_(0.75, 1.25) + mean * torch.empty(B, 1, 1, 1, device=x.device).uniform_(0.75, 1.25)
    return x.clamp(0, 1)


@torch.no_grad()
def predict_probs(model, X, bs=256):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        x = to_batch(X[i:i + bs]).to(DEV)
        if x.shape[-1] != SZ:
            x = F.interpolate(x, size=(SZ, SZ), mode="bilinear", align_corners=False)
        out.append(torch.softmax(model((x - IM_MEAN.to(DEV)) / IM_STD.to(DEV)), 1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, model.fc.out_features))


from sklearn.metrics import f1_score, confusion_matrix, classification_report


def train_classifier(Xtr, ytr, Xva, yva, n_cls, epochs, min_scale, tag):
    model = make_backbone(n_cls).to(DEV)
    freq = np.bincount(ytr, minlength=n_cls).astype(float)
    weights = torch.tensor((freq.sum() / np.maximum(freq, 1) / n_cls) ** 0.5, dtype=torch.float32, device=DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    steps = epochs * int(np.ceil(len(Xtr) / 128))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-4, total_steps=max(steps, 1), pct_start=0.15)
    scaler = torch.amp.GradScaler("cuda", enabled=DEV == "cuda")
    best, best_state, hist = -1, None, []
    for ep in range(epochs):
        model.train()
        perm = np.random.permutation(len(Xtr))
        loss_sum = 0
        for i in range(0, len(perm), 128):
            idx = perm[i:i + 128]
            x = augment(to_batch(Xtr[idx]).to(DEV), min_scale)
            y = torch.from_numpy(ytr[idx]).to(DEV)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEV == "cuda"):
                loss = F.cross_entropy(model((x - IM_MEAN.to(DEV)) / IM_STD.to(DEV)), y, weight=weights, label_smoothing=0.1)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            loss_sum += float(loss) * len(idx)
        pv = predict_probs(model, Xva).argmax(1)
        f1 = f1_score(yva, pv, average="macro", labels=list(range(n_cls)), zero_division=0)
        hist.append(dict(epoch=ep + 1, loss=loss_sum / len(perm), val_macro_F1=f1))
        if f1 > best:
            best, best_state = f1, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.to(DEV).eval()
    print(f"{tag}: best validation macro F1 {best:.3f} over {epochs} epochs")
    return model, pd.DataFrame(hist)


t0 = time.time()
CLF2, HIST2 = train_classifier(Xtr, ytr, Xva, yva, 4, CFG["crop_epochs"], 0.85, "stage 2")
print(f"stage 2 trained in {(time.time() - t0) / 60:.1f} min")
display(HIST2.round(3).tail(6))
''')

md(r'''
## 6. How well can a crop be typed?
Ground-truth test crops only (perfect boxes), so this is the ceiling of stage 2. A classifier that always answers *acne* is the reference.
''')

code(r'''
P_te = predict_probs(CLF2, Xte)
pred_te = P_te.argmax(1)
fgm = yte > 0
print(f"4-class accuracy on test crops: {(pred_te == yte).mean():.3f} (always-acne reference: {(yte[fgm] == 1).mean():.3f} on lesion crops)")
print("\nlesion crops only (is it acne, blackhead or whitehead?), background excluded:")
pf = P_te[fgm][:, 1:].argmax(1) + 1
print(classification_report(yte[fgm], pf, labels=[1, 2, 3], target_names=LES_NAMES[1:], zero_division=0, digits=3))
CONF2 = pd.DataFrame(confusion_matrix(yte, pred_te, labels=range(4)), index=[f"true {n}" for n in LES_NAMES], columns=LES_NAMES)
display(CONF2)
bg_rejected = float((pred_te[yte == 0] == 0).mean()) if (yte == 0).any() else float("nan")
print(f"background crops (stage-1 false alarms and random patches) correctly rejected: {bg_rejected:.3f}")
CONF2.to_csv(OUT / "stage2_confusion.csv")
''')

md(r'''
## 7. Stage 1 + stage 2 on the test photos
Each stage-1 *lesion* box (confidence at least 0.05, at most 150 per photo) is cropped and typed. Two things are compared:
* **Localisation**: merged *lesion* class scored with the stage-1 confidence alone versus the confidence multiplied by stage 2's probability of not being background. This is the part of the idea that is about false alarms.
* **Typing**: final boxes carry the type with the highest stage-2 probability among acne / blackhead / whitehead and the score `stage-1 confidence x that probability`, then are scored per type with thresholds chosen on validation, exactly like run 1.
''')

code(r'''
def two_stage(split, source, model2, topk=150):
    """Returns (final 9-class predictions, stage-1 lesion-filtered 7-class predictions) for every image of a split/source."""
    final, filt = {}, {}
    folder = DATA / "images" / f"{split}_{source}"
    for k, (c, b, p) in PRED7[(split, source)].items():
        les = np.where(c == 0)[0]
        les = les[np.argsort(-p[les])][:topk]
        oth = np.where(c != 0)[0]
        cls9, bx, sc = [FROM7[int(c[i])] for i in oth], list(b[oth]), list(p[oth])
        cls7, bx7, sc7 = list(c[oth]), list(b[oth]), list(p[oth])
        if len(les):
            im = Image.open(folder / f"{k}.jpg").convert("RGB")
            P = predict_probs(model2, np.stack([crop_box(im, b[i]) for i in les]))
            for j, i in enumerate(les):
                kk = 1 + int(P[j, 1:].argmax())
                cls9.append(kk - 1); bx.append(b[i]); sc.append(p[i] * P[j, kk])
                cls7.append(0); bx7.append(b[i]); sc7.append(p[i] * (1 - P[j, 0]))
        final[k] = (np.array(cls9, int), np.array(bx).reshape(-1, 4), np.array(sc))
        filt[k] = (np.array(cls7, int), np.array(bx7).reshape(-1, 4), np.array(sc7))
    return final, filt


PRED9, PRED7F = {}, {}
for sp in ["val", "test"]:
    for s in SOURCES:
        PRED9[(sp, s)], PRED7F[(sp, s)] = two_stage(sp, s, CLF2)

R7F_val, R7F_test = build(GT7, PRED7F, "val", ANN7, len(CLASSES7)), build(GT7, PRED7F, "test", ANN7, len(CLASSES7))
t_plain, t_filt = best_thr(R7_val, 0), best_thr(R7F_val, 0)
rows = []
for s in SOURCES:
    for tag, R, t in [("stage 1 only", R7_test, t_plain), ("stage 1 x stage 2 (not background)", R7F_test, t_filt)]:
        sc, tp, n = pick(R, 0, [s])
        p, r, f = prf_at(sc, tp, n, t)
        rows.append(dict(source=s, version=tag, n_boxes=n, AP50=ap50(sc, tp, n), precision=p, recall=r, F1=f, threshold=t))
LOCAL = pd.DataFrame(rows)
print("merged lesion class (acne + blackhead + whitehead), localisation only:")
display(LOCAL.round(3))
LOCAL.to_csv(OUT / "localisation.csv", index=False)

R9_val, R9_test = build(GT9, PRED9, "val", ANN9, len(CLASSES)), build(GT9, PRED9, "test", ANN9, len(CLASSES))
THR9 = {c: best_thr(R9_val, i) for i, c in enumerate(CLASSES)}
TEST_TABLE = table(R9_test, THR9, ANN9, CLASSES, "two-stage").sort_values(["concern", "source"]).reset_index(drop=True)
CI = {c: boot_f1(R9_test, i, THR9[c]) for i, c in enumerate(CLASSES)}
TEST_TABLE["F1_low"] = [CI[c][0] for c in TEST_TABLE.concern]
TEST_TABLE["F1_high"] = [CI[c][1] for c in TEST_TABLE.concern]
print("final result per class (original nine classes), test photos:")
display(TEST_TABLE.round(3))
TEST_TABLE.to_csv(OUT / "test_metrics.csv", index=False)
THR9_JSON = THR9
''')

code(r'''
conf = pd.DataFrame(0, index=CLASSES, columns=CLASSES + ["missed"])
for s in SOURCES:
    for k, (gc, gxy) in GT9[("test", s)].items():
        pc, pxy, ps = PRED9[("test", s)].get(k, EMPTY)
        keep = np.array([ps[i] >= THR9[CLASSES[pc[i]]] for i in range(len(pc))], bool)
        pc, pxy = pc[keep], pxy[keep]
        for g, box in zip(gc, gxy):
            if CLASSES[g] not in SOURCE_CLASSES[s]:
                continue
            if len(pc):
                ious = iou_matrix(box[None], pxy)[0]
                j = int(ious.argmax())
                conf.loc[CLASSES[g], CLASSES[pc[j]] if ious[j] >= 0.4 else "missed"] += 1
            else:
                conf.loc[CLASSES[g], "missed"] += 1
print("true box (rows) -> what the two-stage model called it (columns):")
display(conf[conf.sum(1) > 0])
conf.to_csv(OUT / "confusion_types.csv")

COUNT_ROWS = []
for s in SOURCES:
    ks = list(GT9[("test", s)])
    t_cnt = np.array([(GT9[("test", s)][k][0] == 0).sum() for k in ks])
    p_cnt = np.array([int(((PRED9[("test", s)][k][0] == 0) & (PRED9[("test", s)][k][2] >= THR9["acne"])).sum()) if k in PRED9[("test", s)] else 0 for k in ks])
    t_all = np.array([np.isin(GT9[("test", s)][k][0], [0, 1, 2]).sum() for k in ks])
    p_all = np.array([int(((PRED7[("test", s)][k][0] == 0) & (PRED7[("test", s)][k][2] >= THR7["lesion"])).sum()) if k in PRED7[("test", s)] else 0 for k in ks])
    COUNT_ROWS.append(dict(source=s, photos=len(ks), spearman_acne=float(pd.Series(t_cnt).corr(pd.Series(p_cnt), method="spearman")), mean_true_acne=t_cnt.mean(), mean_pred_acne=p_cnt.mean(),
                           spearman_all_lesions=float(pd.Series(t_all).corr(pd.Series(p_all), method="spearman"))))
ACNE_COUNT = pd.DataFrame(COUNT_ROWS)
display(ACNE_COUNT.round(3))
''')

md(r'''
## 8. Stage 2b (experimental): which kind of acne?
Dataset *Acne Dataset Image* (tiswan14): close-up patches labelled blackhead, whitehead, papule, pustule or cyst, mostly augmented copies of a few originals. Honest handling: files are grouped by the original image id in the file name (all augmented copies of one original stay together), groups are split 60/20/20 per class, the score is computed on held-out groups only, and the number of distinct originals is printed. If a class has fewer than 8 originals the stage is skipped.
''')

code(r'''
SUB_NAMES = ["blackhead", "whitehead", "papule", "pustule", "cyst"]


def find_subtype_data():
    root = Path(os.environ["SKIN_INPUT"]) if os.environ.get("SKIN_INPUT") else Path("/kaggle/input")
    if not root.exists():
        return None
    for p in root.rglob("*"):
        if p.is_dir() and p.name.lower().startswith("papule"):
            return p.parent
    return None


def norm_class(folder):
    f = folder.lower()
    return next((n for n in SUB_NAMES if f.startswith(n[:5])), None)


def load_subtype(base, cap):
    srng = np.random.default_rng(2)
    recs = []
    for f in base.rglob("*"):
        if f.suffix.lower() in (".jpg", ".jpeg", ".png") and norm_class(f.parent.name):
            m = re.match(r"([A-Za-z]+\d+)", f.name)
            recs.append((norm_class(f.parent.name), m.group(1) if m else f.stem, f))
    df = pd.DataFrame(recs, columns=["cls", "group", "path"])
    print("files per class:", df.cls.value_counts().to_dict(), "| distinct originals per class:", df.groupby("cls").group.nunique().to_dict())
    if df.empty or df.groupby("cls").group.nunique().reindex(SUB_NAMES).fillna(0).min() < 8:
        return None
    split = {}
    for c, g in df.groupby("cls").group:
        gs = np.array(sorted(g.unique()))
        srng.shuffle(gs)
        a, b = int(len(gs) * 0.6), int(len(gs) * 0.8)
        for i, gname in enumerate(gs):
            split[(c, gname)] = "train" if i < a else "val" if i < b else "test"
    df["split"] = [split[(c, g)] for c, g in zip(df.cls, df.group)]
    out = {}
    for sp in SPLITS:
        d = df[df.split == sp]
        if sp == "train":
            d = pd.concat([x.sample(min(len(x), cap), random_state=0) for _, x in d.groupby("cls")])
        out[sp] = (np.stack([np.asarray(Image.open(p).convert("RGB").resize((128, 128), Image.BILINEAR)) for p in d.path]), np.array([SUB_NAMES.index(c) for c in d.cls]))
        print(sp, {n: int((out[sp][1] == i).sum()) for i, n in enumerate(SUB_NAMES)}, "| originals:", d.groupby("cls").group.nunique().to_dict())
    return out


SUB = None
base = find_subtype_data()
if base is None:
    print("tiswan14 data not found: stage 2b skipped (add dataset tiswan14/acne-dataset-image as an input)")
else:
    SUB = load_subtype(base, CFG["sub_cap"])
    if SUB is None:
        print("too few distinct originals per class: stage 2b skipped")

SUB_RESULT = None
if SUB is not None:
    CLF_SUB, HIST_SUB = train_classifier(SUB["train"][0], SUB["train"][1], SUB["val"][0], SUB["val"][1], 5, CFG["sub_epochs"], 0.5, "stage 2b")
    ps = predict_probs(CLF_SUB, SUB["test"][0]).argmax(1)
    yt = SUB["test"][1]
    print(f"held-out accuracy {(ps == yt).mean():.3f} (majority class reference {np.bincount(yt).max() / len(yt):.3f}), macro F1 {f1_score(yt, ps, average='macro', labels=range(5), zero_division=0):.3f}")
    print(classification_report(yt, ps, labels=range(5), target_names=SUB_NAMES, zero_division=0, digits=3))
    SUB_CONF = pd.DataFrame(confusion_matrix(yt, ps, labels=range(5)), index=[f"true {n}" for n in SUB_NAMES], columns=SUB_NAMES)
    display(SUB_CONF)
    SUB_CONF.to_csv(OUT / "subtype_confusion.csv")
    SUB_RESULT = dict(accuracy=float((ps == yt).mean()), majority=float(np.bincount(yt).max() / len(yt)), macro_F1=float(f1_score(yt, ps, average="macro", labels=range(5), zero_division=0)))
    acne_idx = [i for i in range(len(yte)) if yte[i] == 1][:400]
    pa = predict_probs(CLF_SUB, Xte[acne_idx]).argmax(1)
    print("what the subtype model says about ground-truth acne crops of the face photos (no truth available, descriptive only):", {SUB_NAMES[i]: int((pa == i).sum()) for i in range(5)})
''')

md(r'''
## 9. Robustness: the same test photos made worse
Whole pipeline (stage 1 + stage 2) on degraded copies of the test photos, scored with the same thresholds as the clean test (macro AP50 over source-class pairs with at least 20 boxes).
''')

code(r'''
from PIL import ImageFilter, ImageEnhance
import io


def jpeg(im, q):
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=q)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


VARIANTS = {
    "original": lambda im: im,
    "dark (x0.55)": lambda im: ImageEnhance.Brightness(im).enhance(0.55),
    "blur (r=2)": lambda im: im.filter(ImageFilter.GaussianBlur(2)),
    "jpeg q25": lambda im: jpeg(im, 25),
    "small (x0.5)": lambda im: im.resize((im.width // 2, im.height // 2), Image.BILINEAR),
}
DEG = WORK / "degraded"
ROB = []
n_test = {(ci, s): sum(v[2] for (c, s2, k), v in R9_test.items() if c == ci and s2 == s) for ci in range(len(CLASSES)) for s in SOURCES}
for vname, fn in VARIANTS.items():
    shutil.rmtree(DEG, ignore_errors=True)
    pred_v7 = {}
    for s in SOURCES:
        d = DEG / f"test_{s}"
        d.mkdir(parents=True)
        for p in (DATA / "images" / f"test_{s}").glob("*.jpg"):
            fn(Image.open(p).convert("RGB")).save(d / p.name, quality=92)
        pred_v7[s] = predict_folder(MODEL, d)
    for s in SOURCES:
        PRED7[("testdeg", s)] = pred_v7[s]
    final = {}
    for s in SOURCES:
        folder_backup = DATA / "images" / f"testdeg_{s}"
        if folder_backup.exists():
            shutil.rmtree(folder_backup)
        shutil.copytree(DEG / f"test_{s}", folder_backup)
        final[("test", s)] = two_stage("testdeg", s, CLF2)[0]
        shutil.rmtree(folder_backup)
    R = build(GT9, final, "test", ANN9, len(CLASSES))
    vals = []
    for ci in range(len(CLASSES)):
        for s in SOURCES:
            if ci in ANN9[s] and n_test[(ci, s)] >= 20:
                sc, tp, n = pick(R, ci, [s])
                vals.append(ap50(sc, tp, n))
    ROB.append(dict(variant=vname, macro_AP50=float(np.mean(vals))))
    for s in SOURCES:
        PRED7.pop(("testdeg", s), None)
shutil.rmtree(DEG, ignore_errors=True)
ROBUST = pd.DataFrame(ROB)
ROBUST["change"] = ROBUST.macro_AP50 - ROBUST.macro_AP50.iloc[0]
display(ROBUST.round(3))
ROBUST.to_csv(OUT / "robustness.csv", index=False)
''')

md(r'''
## 10. What the predictions look like
Eight random test photos, final two-stage boxes at the per-class thresholds.
''')

code(r'''
from PIL import ImageDraw


def draw(im, boxes, labels, width=3):
    im = im.copy()
    d = ImageDraw.Draw(im)
    for (x0, y0, x1, y1), c in zip(boxes, labels):
        d.rectangle([x0 * im.width, y0 * im.height, x1 * im.width, y1 * im.height], outline=COLORS[CLASSES[c]], width=width)
    return im


rng2 = np.random.default_rng(3)
pool = [(s, k) for s in SOURCES for k in GT9[("test", s)]]
picked = [pool[i] for i in rng2.choice(len(pool), min(8, len(pool)), replace=False)]
fig, ax = plt.subplots(2, 4, figsize=(18, 9.5))
for a, (s, k) in zip(ax.ravel(), picked):
    im = Image.open(img_path("test", s, k)).convert("RGB")
    pc, pxy, ps = PRED9[("test", s)][k]
    keep = np.array([ps[i] >= THR9[CLASSES[pc[i]]] for i in range(len(pc))], bool)
    a.imshow(draw(im, pxy[keep], pc[keep], width=max(2, im.width // 300)))
    a.set_title(f"{s}: " + (", ".join(f"{CLASSES[c]} {int((pc[keep] == c).sum())}" for c in sorted(set(pc[keep]))) if keep.any() else "nothing"), fontsize=9)
    a.axis("off")
fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=COLORS[c]) for c in CLASSES], labels=CLASSES, loc="lower center", ncol=9)
plt.tight_layout(rect=(0, 0.04, 1, 1))
plt.savefig(FIG / "test_predictions.png", dpi=90)
plt.show()
''')

md(r'''
## 11. Export: three ONNX files, a NumPy pipeline, parity and speed
`skin_stage1.onnx` (detector, merged classes), `skin_stage2.onnx` (crop 96 x 96 to probabilities of background / acne / blackhead / whitehead, normalisation and softmax inside), `skin_subtype.onnx` (crop to five subtype probabilities, if trained). The pipeline below needs only NumPy, Pillow and onnxruntime. ONNX and PyTorch are compared on identical square inputs.
''')

code(r'''
EXPORT = OUT / "export"
EXPORT.mkdir(exist_ok=True)
path_onnx = MODEL.export(format="onnx", imgsz=IMGSZ, simplify=True, opset=12, dynamic=False, device="cpu")
shutil.copy(path_onnx, EXPORT / "skin_stage1.onnx")
shutil.copy(BEST_PT, EXPORT / "skin_stage1.pt")


def export_cls(model, name, n_out):
    w = Wrapped(model).cpu().eval()
    kw = dict(input_names=["x"], output_names=["probs"], dynamic_axes={"x": {0: "n"}, "probs": {0: "n"}}, opset_version=12)
    try:
        torch.onnx.export(w, torch.zeros(1, 3, SZ, SZ), str(EXPORT / name), dynamo=False, **kw)
    except TypeError:
        torch.onnx.export(w, torch.zeros(1, 3, SZ, SZ), str(EXPORT / name), **kw)
    torch.save(model.state_dict(), EXPORT / name.replace(".onnx", ".pt"))
    model.to(DEV)


export_cls(CLF2, "skin_stage2.onnx", 4)
if SUB is not None:
    export_cls(CLF_SUB, "skin_subtype.onnx", 5)
try:
    import onnxruntime as ort
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnxruntime"], check=True)
    import onnxruntime as ort

PROV = ["CPUExecutionProvider"]
S1 = ort.InferenceSession(str(EXPORT / "skin_stage1.onnx"), providers=PROV)
S2 = ort.InferenceSession(str(EXPORT / "skin_stage2.onnx"), providers=PROV)
SB = ort.InferenceSession(str(EXPORT / "skin_subtype.onnx"), providers=PROV) if SUB is not None else None


def letterbox(im, size):
    s = size / max(im.width, im.height)
    w, h = round(im.width * s), round(im.height * s)
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    px, py = (size - w) // 2, (size - h) // 2
    canvas.paste(im.resize((w, h), Image.BILINEAR), (px, py))
    return canvas, s, px, py


def nms(boxes, scores, thr=0.6):
    order = scores.argsort()[::-1]
    keep = []
    while len(order):
        i = order[0]
        keep.append(i)
        if len(order) == 1:
            break
        ious = iou_matrix(boxes[i][None], boxes[order[1:]])[0]
        order = order[1:][ious < thr]
    return keep


def detect_stage1(im, conf=0.05, iou=0.6):
    canvas, s, px, py = letterbox(im, IMGSZ)
    x = np.asarray(canvas, np.float32).transpose(2, 0, 1)[None] / 255.0
    out = S1.run(None, {S1.get_inputs()[0].name: x})[0][0].T
    scores = out[:, 4:]
    cls, sc = scores.argmax(1), scores.max(1)
    m = sc >= conf
    cx, cy, w, h = out[m, 0], out[m, 1], out[m, 2], out[m, 3]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
    cls, sc = cls[m], sc[m]
    keep_all = []
    for c in set(cls.tolist()):
        idx = np.where(cls == c)[0]
        keep_all += [idx[i] for i in nms(boxes[idx], sc[idx], iou)]
    keep_all = np.array(keep_all, int)
    if not len(keep_all):
        return np.zeros(0, int), np.zeros((0, 4)), np.zeros(0)
    b = boxes[keep_all]
    b[:, [0, 2]] = (b[:, [0, 2]] - px) / s / im.width
    b[:, [1, 3]] = (b[:, [1, 3]] - py) / s / im.height
    return cls[keep_all], np.clip(b, 0, 1), sc[keep_all]


def run_cls(sess, crops):
    return sess.run(None, {"x": (np.stack(crops).astype(np.float32) / 255.0).transpose(0, 3, 1, 2)})[0]


def pipeline_onnx(im, with_subtype=False, topk=150):
    """Final boxes of the two-stage model: class index in CLASSES, normalised xyxy, score (and an optional subtype hint per box, '' if none)."""
    c, b, p = detect_stage1(im)
    les = np.where(c == 0)[0]
    les = les[np.argsort(-p[les])][:topk]
    oth = np.where(c != 0)[0]
    cls9, bx, sc, sub = [FROM7[int(c[i])] for i in oth], list(b[oth]), list(p[oth]), [""] * len(oth)
    if len(les):
        crops = [crop_box(im, b[i]) for i in les]
        P = run_cls(S2, crops)
        Q = run_cls(SB, crops) if (with_subtype and SB is not None) else None
        for j, i in enumerate(les):
            kk = 1 + int(P[j, 1:].argmax())
            cls9.append(kk - 1); bx.append(b[i]); sc.append(p[i] * P[j, kk])
            sub.append(SUB_NAMES[int(Q[j].argmax())] if (Q is not None and kk == 1) else "")
    return np.array(cls9, int), np.array(bx).reshape(-1, 4), np.array(sc), sub


PARITY = []
for s in SOURCES:
    for k in list(GT9[("test", s)])[:10]:
        sq = letterbox(Image.open(img_path("test", s, k)).convert("RGB"), IMGSZ)[0]
        c1, b1, p1, _ = pipeline_onnx(sq)
        r = MODEL.predict(source=sq, imgsz=IMGSZ, conf=0.05, iou=0.6, verbose=False, device=DEVICE)[0]
        c, b, p = r.boxes.cls.cpu().numpy().astype(int), r.boxes.xyxyn.cpu().numpy(), r.boxes.conf.cpu().numpy()
        PRED7[("par", s)] = {k: (c, b, p)}
        os.makedirs(DATA / "images" / f"par_{s}", exist_ok=True)
        sq.save(DATA / "images" / f"par_{s}" / f"{k}.jpg", quality=100)
        c2, b2, p2 = two_stage("par", s, CLF2)[0][k]
        keep1, keep2 = p1 >= 0.25, p2 >= 0.25
        matched = 0
        if keep1.sum() and keep2.sum():
            ious = iou_matrix(b1[keep1], b2[keep2])
            matched = sum(1 for i in range(keep1.sum()) if ious[i].max() > 0.8 and c2[keep2][ious[i].argmax()] == c1[keep1][i])
        PARITY.append(dict(onnx_boxes=int(keep1.sum()), torch_boxes=int(keep2.sum()), matched=matched))
        PRED7.pop(("par", s), None)
        shutil.rmtree(DATA / "images" / f"par_{s}", ignore_errors=True)
PAR = pd.DataFrame(PARITY)
PARITY_OK = bool(len(PAR) and PAR.matched.sum() >= 0.8 * max(PAR.onnx_boxes.sum(), PAR.torch_boxes.sum()))
print(f"pipeline ONNX vs PyTorch (score >= 0.25): boxes {PAR.onnx_boxes.sum()} vs {PAR.torch_boxes.sum()}, matched {PAR.matched.sum()} | parity ok: {PARITY_OK}")

xin = np.zeros((1, 3, IMGSZ, IMGSZ), np.float32)
t1 = time.time()
for _ in range(5):
    S1.run(None, {S1.get_inputs()[0].name: xin})
LAT1 = (time.time() - t1) / 5 * 1000
t1 = time.time()
for _ in range(5):
    S2.run(None, {"x": np.zeros((50, 3, SZ, SZ), np.float32)})
LAT2 = (time.time() - t1) / 5 * 1000
print(f"CPU latency: stage 1 {LAT1:.0f} ms, stage 2 {LAT2:.0f} ms for 50 crops")
for f in sorted(EXPORT.glob("*.onnx")):
    print(f.name, f"{f.stat().st_size / 1e6:.1f} MB")
''')

md(r'''
## 12. Metadata, model card, summary
Verdict per class on the test split (final two-stage result): **usable** AP50 >= 0.5, **fair** 0.25 to 0.5, **weak** below 0.25, on the source(s) annotating the class with at least 20 test boxes; fewer boxes means too few to judge. Show users only usable and fair classes. The subtype hint is experimental and is not part of any verdict.
''')

code(r'''
VERDICT = {c: verdict_of(TEST_TABLE, c) for c in CLASSES}
meta = dict(version=time.strftime("%Y-%m-%d"), stage1="skin_stage1.onnx", stage2="skin_stage2.onnx", subtype="skin_subtype.onnx" if SUB is not None else None,
            architecture=Path(CFG["det"]).stem, imgsz=IMGSZ, classes=CLASSES, stage1_classes=CLASSES7, stage2_classes=LES_NAMES, subtype_classes=SUB_NAMES if SUB is not None else None,
            crop=dict(size=SZ, pad=PAD, min_side_px=MINSIDE), thresholds=THR9, stage1_thresholds=THR7, nms_iou=0.6,
            input="stage 1: float32 NCHW RGB 0-1, letterbox to a square (grey 114), output (1, 4+7, anchors): cx, cy, w, h in input pixels then 7 class scores. Stage 2 and subtype: float32 NCHW 96x96 RGB 0-1 crop (box grown by 35%, at least 24 px of the original image), output probabilities",
            final_score="for a lesion box: stage-1 confidence x stage-2 probability of the chosen type (acne, blackhead or whitehead); other classes keep the stage-1 confidence",
            source_classes=SOURCE_CLASSES, verdict=VERDICT, onnx_parity_ok=PARITY_OK, latency_ms=dict(stage1=LAT1, stage2_50_crops=LAT2), preset=PRESET,
            subtype_note="experimental, trained on close-up patches of another dataset, never scored on face photos" if SUB is not None else None,
            licence_note="trained with ultralytics (AGPL-3.0); data CC BY 4.0 (Roboflow face-skin-problems, skin-problems-detection); subtype data: tiswan14/acne-dataset-image (Apache 2.0)")
(EXPORT / "metadata.json").write_text(json.dumps(meta, indent=1))


def md_table(df):
    d = df.round(3).reset_index(drop=True)
    return "\n".join(["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)] + ["| " + " | ".join(map(str, r)) + " |" for r in d.values])


sub_text = "not trained (dataset not attached)" if SUB_RESULT is None else f"held-out originals: accuracy {SUB_RESULT['accuracy']:.3f} (majority class {SUB_RESULT['majority']:.3f}), macro F1 {SUB_RESULT['macro_F1']:.3f}\n\n{md_table(SUB_CONF.reset_index().rename(columns={'index': 'true'}))}"
card = f"""# Two-stage facial skin lesion model card ({meta['version']})

**Use**: draw boxes on lesions in a facial photo and name the type. Cosmetic, not a diagnosis. Show only classes with verdict usable or fair.

**Pipeline**: stage 1 {meta['architecture']} at {IMGSZ} px with merged lesion classes ({', '.join(CLASSES7)}), {LAT1:.0f} ms on CPU; stage 2 ResNet-18 on 96 px crops (background, acne, blackhead, whitehead), {LAT2:.0f} ms for 50 crops; optional subtype hint (experimental).

**Data**: {int(len(IMG))} photos from two Roboflow exports, split by photo group (train {int((IMG.split == 'train').sum())}, val {int((IMG.split == 'val').sum())}, test {int((IMG.split == 'test').sum())}). Each class is scored only on sources that annotate it: {SOURCE_CLASSES}.

**Does stage 2 help localisation?** (merged lesion class, test)

{md_table(LOCAL)}

**Stage 2 on ground-truth test crops** (confusion, 4 classes)

{md_table(CONF2.reset_index().rename(columns={'index': 'true'}))}

**Final test results** (thresholds chosen on validation; F1 interval from 100 bootstrap resamplings of test photos):

{md_table(TEST_TABLE[['source', 'concern', 'n_boxes', 'AP50', 'precision', 'recall', 'F1', 'F1_low', 'F1_high', 'threshold']])}

**Verdicts**: {VERDICT}

**Counting** (Spearman of predicted vs true count per photo):

{md_table(ACNE_COUNT)}

**Confusion between types** (true box to predicted class):

{md_table(conf[conf.sum(1) > 0].reset_index().rename(columns={'index': 'true'}))}

**Robustness** (macro AP50, whole pipeline, degraded test photos):

{md_table(ROBUST)}

**Subtype hint (stage 2b)**: {sub_text}

**Known limits**
- About 1,100 photos in total: classes with few boxes have wide intervals.
- Boxes of pores, wrinkles, redness and dark circles are regions drawn by annotators, not precise lesions.
- Blackhead and whitehead labels disagree between annotators; stage 2 can only learn what the labels contain.
- Papule, pustule and cyst do not exist as face-photo boxes in this data; the subtype hint comes from close-up patches of another dataset and is not validated on faces.
- Lesions a source did not annotate are background for that source's photos, which lowers recall for those classes.
- Validate on real phone selfies before any use.
"""
(OUT / "model_card.md").write_text(card, encoding="utf-8")
summary = dict(preset=PRESET, verdict=VERDICT, thresholds=THR9, stage1_thresholds=THR7, localisation=LOCAL.to_dict("records"), counting=ACNE_COUNT.to_dict("records"), robustness=ROBUST.to_dict("records"),
               stage2_val_macro_F1=float(HIST2.val_macro_F1.max()), stage2_confusion=CONF2.to_dict(), background_rejected=bg_rejected, subtype=SUB_RESULT, onnx_parity_ok=PARITY_OK, latency_ms=dict(stage1=LAT1, stage2_50_crops=LAT2),
               images=IMG.groupby(["split", "source"]).size().rename("n").reset_index().to_dict("records"))
(OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
S1_TABLE.to_csv(OUT / "stage1_metrics.csv", index=False)
print(json.dumps({k: v for k, v in summary.items() if k not in ("images", "stage2_confusion")}, indent=1, default=float))
if MLFLOW_ON:
    with mlflow.start_run(run_name="two-stage"):
        mlflow.log_params(dict(preset=PRESET, detector=CFG["det"], imgsz=IMGSZ, det_epochs=CFG["epochs"], crop_epochs=CFG["crop_epochs"], crop_size=SZ))
        for _, r in TEST_TABLE.iterrows():
            mlflow.log_metric(f"test_AP50_{r.source}_{r.concern}", float(r.AP50))
            mlflow.log_metric(f"test_F1_{r.source}_{r.concern}", float(r.F1))
        for _, r in LOCAL.iterrows():
            mlflow.log_metric(f"lesion_AP50_{r.source}_{'filtered' if 'x' in r.version else 'stage1'}", float(r.AP50))
        for _, r in HIST2.iterrows():
            mlflow.log_metric("stage2_val_macro_F1", float(r.val_macro_F1), step=int(r.epoch))
        mlflow.log_artifact(str(OUT / "model_card.md"))
        mlflow.log_artifact(str(EXPORT / "metadata.json"))
''')

md(r'''
## 13. Zip and download
Everything needed is in `skin_twostage_results.zip` (three ONNX files, PyTorch weights, metadata with thresholds, model card, tables, figures). On Kaggle: *Save Version* (commit), then Output tab.
''')

code(r'''
zip_path = shutil.make_archive(str(WORK / "skin_twostage_results"), "zip", OUT)
print(zip_path, f"{Path(zip_path).stat().st_size / 1e6:.1f} MB")
''')

md(r'''
## 14. Try a photo
Put a face photo in `IMAGE_PATH` (or give a URL) and run the cell. Boxes are drawn with the exported ONNX pipeline, only for classes whose verdict is usable or fair; acne boxes carry the experimental subtype hint in the title if that model exists.
''')

code(r'''
IMAGE_PATH = ""
IMAGE_URL = ""
SHOW_ALL_CLASSES = False

if IMAGE_URL and not IMAGE_PATH:
    import requests
    IMAGE_PATH = str(WORK / "try.jpg")
    Path(IMAGE_PATH).write_bytes(requests.get(IMAGE_URL, timeout=20, headers={"User-Agent": "Mozilla/5.0"}).content)
if IMAGE_PATH:
    from PIL import ImageOps
    im = ImageOps.exif_transpose(Image.open(IMAGE_PATH)).convert("RGB")
    c, b, p, sub = pipeline_onnx(im, with_subtype=True)
    ok = np.array([(p[i] >= THR9[CLASSES[c[i]]]) and (SHOW_ALL_CLASSES or VERDICT[CLASSES[c[i]]] in ("usable", "fair")) for i in range(len(c))], bool)
    plt.figure(figsize=(8, 8))
    plt.imshow(draw(im, b[ok], c[ok], width=max(2, im.width // 300)))
    hints = [s for s, o in zip(sub, ok) if o and s]
    plt.title(", ".join(f"{CLASSES[k]} x{int((c[ok] == k).sum())}" for k in sorted(set(c[ok]))) + (f" | subtype hints (experimental): {pd.Series(hints).value_counts().to_dict()}" if hints else "") or "nothing detected", fontsize=9)
    plt.axis("off")
    plt.show()
else:
    print("set IMAGE_PATH or IMAGE_URL above, then run the cell again")
''')


def to_cell(kind, text):
    lines = text.split("\n")
    src = [l + "\n" for l in lines[:-1]] + [lines[-1]]
    cell = {"cell_type": kind, "metadata": {}, "source": src}
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
    return cell


nb = {"cells": [to_cell(k, t) for k, t in CELLS], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
Path(__file__).with_name("skin_twostage.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("skin_twostage.ipynb", len(CELLS), "cells")
