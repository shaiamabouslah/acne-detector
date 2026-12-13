"""Builds skin_detector.ipynb from the cell sources below. Usage: python build_notebook.py"""
import json
from pathlib import Path

CELLS = []


def md(text):
    CELLS.append(("markdown", text.strip("\n")))


def code(text):
    CELLS.append(("code", text.strip("\n")))


md('''
# Facial skin lesion detector (boxes with types), light enough for a phone

Task: draw a box around each lesion on a face photo and name it: **acne, blackhead, whitehead, dark spot, enlarged pore, wrinkle, eye bag, redness, dark circle**.
The classifier of the previous notebook only said *whether* a photo has a concern; a detector reports *where*, so several concerns on one face come out naturally (each box is its own object).

Data: two Roboflow exports (CC BY 4.0) converted to YOLO format by `convert_to_yolo.py`: 1,125 distinct photos, one split per photo group (augmented copies of a photo never cross splits).

| What | Choice and why |
|---|---|
| Model | small YOLO (nano and small) with ImageNet/COCO weights: 3 to 11 M parameters, ONNX of 6 to 45 MB, runs on a phone |
| Resolution | 960 px: acne boxes are about 2% of the image side, they vanish at 640 |
| Partial labels | the two sources annotate different classes (dark spot, whitehead, redness, eye bag only in `fsp`; dark circle only in `spd`). Validation and test are split by source and a class is scored **only on sources that annotate it**, otherwise every unannotated lesion would count as a false alarm |
| Selection | candidates compared on validation (macro AP50 over source-class pairs), thresholds per class chosen on validation, everything reported on the untouched test split |
| Subtypes | blackhead and whitehead have boxes; papule, pustule and nodule do not exist in these two sources and are not claimed |
| Deployment | ONNX export, own NumPy decoder (no ultralytics needed at inference), parity check against the PyTorch model |

Not a diagnostic device. Run with Internet **On** (downloads ultralytics and the pretrained weights). Add the dataset built by `convert_to_yolo.py` (folder with `images/`, `labels/`, `source_classes.json`, or the same thing split into `skin_data.zip.part*` files) as input.
''')

code('''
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

settings.update({"mlflow": False})          # tracking is done explicitly below

PRESET = os.environ.get("SKIN_PRESET", "fast")          # "demo" (checks the notebook runs), "fast", "full"
CFG = dict(
    demo=dict(candidates=["yolov8n.pt"], epochs=1, imgsz=320, batch=8, fraction=0.04, patience=5),
    fast=dict(candidates=["yolov8n.pt", "yolov8s.pt"], epochs=70, imgsz=960, batch=16, fraction=1.0, patience=20),
    full=dict(candidates=["yolov8n.pt", "yolo11n.pt", "yolov8s.pt", "yolo11s.pt"], epochs=100, imgsz=960, batch=16, fraction=1.0, patience=25),
)[PRESET]
IMGSZ = CFG["imgsz"]
SEED = 0
DEVICE = 0 if torch.cuda.is_available() else "cpu"
WORKERS = 2 if torch.cuda.is_available() else 0

WORK = Path(os.environ.get("SKIN_WORK", "/kaggle/working" if Path("/kaggle/working").exists() else "work"))
WORK.mkdir(parents=True, exist_ok=True)
OUT = WORK / "results"
OUT.mkdir(exist_ok=True)
FIG = OUT / "figs"
FIG.mkdir(exist_ok=True)
print(f"preset {PRESET} | device {DEVICE} | imgsz {IMGSZ} | candidates {CFG['candidates']} | ultralytics {ultralytics.__version__}")
''')

md('''
## 1. Data: find, copy, audit
The input folder is read-only on Kaggle, so it is copied (about 175 MB). The YAML files are written here with absolute paths (ultralytics resolves relative ones against its own datasets folder).
''')

code('''
def assemble_parts(roots):
    """The dataset can be stored as skin_data.zip.part00, part01, ... (the browser upload limits each file); join and unpack them."""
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
            cands += [p.parent for p in root.rglob("source_classes.json")]
    for c in cands:
        if (c / "images").exists() and (c / "labels").exists():
            return c
    raise FileNotFoundError("dataset not found: add the skin-detector data (folder with images/, labels/, source_classes.json, or its skin_data.zip.part* pieces) as an input")


SRC = find_data()
DATA = WORK / "data"
if not DATA.exists():
    shutil.copytree(SRC, DATA)
CLASSES = ["acne", "blackhead", "whitehead", "dark_spot", "pore", "wrinkle", "eye_bag", "redness", "dark_circle"]
SOURCE_CLASSES = json.loads((DATA / "source_classes.json").read_text())
SOURCES = sorted(SOURCE_CLASSES)


def write_yaml(name, train, val):
    lines = [f"path: {DATA.resolve().as_posix()}", "train: [" + ", ".join(train) + "]", "val: [" + ", ".join(val) + "]", "names:"] + [f"  {i}: {c}" for i, c in enumerate(CLASSES)]
    p = WORK / f"{name}.yaml"
    p.write_text("\\n".join(lines))
    return p


ALL = write_yaml("all", [f"images/train_{s}" for s in SOURCES], [f"images/val_{s}" for s in SOURCES])
YAML = {(sp, s): write_yaml(f"{sp}_{s}", [f"images/train_{t}" for t in SOURCES], [f"images/{sp}_{s}"]) for sp in ["val", "test"] for s in SOURCES}

rows = []
for folder in sorted((DATA / "labels").iterdir()):
    sp, s = folder.name.rsplit("_", 1)
    for f in folder.glob("*.txt"):
        ids = [int(l.split()[0]) for l in f.read_text().split("\\n") if l.strip()]
        rows.append(dict(split=sp, source=s, image=f.stem, n=len(ids), **{c: ids.count(i) for i, c in enumerate(CLASSES)}))
IMG = pd.DataFrame(rows)
print("images per split and source:")
print(IMG.groupby(["split", "source"]).size().unstack())
print("\\nboxes per class (rows: split/source):")
BOX = IMG.groupby(["split", "source"])[CLASSES].sum()
display(BOX)
print("empty label files:", int((IMG.n == 0).sum()), "| classes annotated per source:", SOURCE_CLASSES)
''')

md('''
## 2. Train the candidates
Each candidate is one MLflow run (if MLflow is installed). Mosaic and colour augmentation are on, horizontal flip only (faces), and mosaic is switched off for the last epochs. Early stopping uses the validation split of both sources; its fitness is only a rough guide (unannotated classes count as misses), the real comparison is in section 3.
''')

code('''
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
    mlflow.set_experiment("skin-detector-detection" if "MLFLOW_TRACKING_URI" in os.environ else "skin-detector")
    MLFLOW_ON = True
    print("MLflow tracking to:", tracking_uri)
except Exception as e:
    MLFLOW_ON = False
    print("MLflow off:", type(e).__name__)

RUNS = WORK / "runs"
TRAINED = {}
t0 = time.time()
for weights in CFG["candidates"]:
    name = Path(weights).stem
    print(f"\\n=== training {name} ({(time.time() - t0) / 60:.0f} min since start) ===")
    model = YOLO(weights)
    model.train(data=str(ALL), epochs=CFG["epochs"], imgsz=IMGSZ, batch=CFG["batch"], seed=SEED, project=str(RUNS), name=name, exist_ok=True, patience=CFG["patience"],
                cos_lr=True, close_mosaic=10, fliplr=0.5, flipud=0.0, degrees=8, scale=0.4, hsv_h=0.015, hsv_s=0.5, hsv_v=0.35, workers=WORKERS, device=DEVICE,
                fraction=CFG["fraction"], plots=False, verbose=False, amp=True)
    best = RUNS / name / "weights" / "best.pt"
    TRAINED[name] = best
    print(f"{name}: best weights {best} ({best.stat().st_size / 1e6:.1f} MB)")
print(f"training done in {(time.time() - t0) / 60:.0f} min")
''')

md('''
## 3. Which candidate? Per-class AP on validation, scored only where a class is annotated
AP50 = average precision at IoU 0.5 (a predicted box counts if it overlaps a true box by at least half). The score of a candidate is the mean AP50 over (source, class) pairs with at least 20 validation boxes.
''')

code('''
def count_boxes(split, source):
    return BOX.loc[(split, source)].to_dict()


def eval_split(model, split, tag):
    rows = []
    for s in SOURCES:
        r = model.val(data=str(YAML[(split, s)]), imgsz=IMGSZ, batch=CFG["batch"], conf=0.001, iou=0.6, plots=False, verbose=False, device=DEVICE, workers=WORKERS, split="val")
        n = count_boxes(split, s)
        for k, ci in enumerate(r.box.ap_class_index):
            p, rc, ap50, ap = r.box.class_result(k)
            rows.append(dict(model=tag, split=split, source=s, concern=CLASSES[int(ci)], n_boxes=int(n[CLASSES[int(ci)]]), P=p, R=rc, AP50=ap50, AP50_95=ap))
    return pd.DataFrame(rows)


VAL = pd.concat([eval_split(YOLO(str(w)), "val", n) for n, w in TRAINED.items()], ignore_index=True)
display(VAL[VAL.n_boxes >= 20].pivot_table(index=["source", "concern"], columns="model", values="AP50").round(3))
SCORES = VAL[VAL.n_boxes >= 20].groupby("model").AP50.mean().sort_values(ascending=False)
print("macro AP50 on validation:", SCORES.round(4).to_dict())
BEST = SCORES.index[0]
MODEL = YOLO(str(TRAINED[BEST]))
print("selected:", BEST)
if MLFLOW_ON:
    with mlflow.start_run(run_name="candidates"):
        mlflow.log_params(dict(preset=PRESET, imgsz=IMGSZ, epochs=CFG["epochs"], selected=BEST))
        for m, v in SCORES.items():
            mlflow.log_metric(f"val_macro_AP50_{m}", float(v))
        VAL.to_csv(OUT / "val_per_class.csv", index=False)
        mlflow.log_artifact(str(OUT / "val_per_class.csv"))
''')

md('''
## 4. Test results (untouched split) and per-class thresholds
Thresholds are chosen on **validation** (best F1 per class with IoU 0.5 matching), then applied to test. Precision and recall at that threshold are what a user would experience; AP50 shows the ranking quality independent of the threshold.
''')

code('''
IMG_EXT = {".jpg", ".jpeg", ".png"}


def read_gt(split, source):
    d = DATA / "labels" / f"{split}_{source}"
    out = {}
    for f in sorted(d.glob("*.txt")):
        a = np.array([[float(v) for v in l.split()] for l in f.read_text().split("\\n") if l.strip()]).reshape(-1, 5)
        xy = np.concatenate([a[:, 1:3] - a[:, 3:5] / 2, a[:, 1:3] + a[:, 3:5] / 2], 1)
        out[f.stem] = (a[:, 0].astype(int), xy)
    return out


def predict_folder(model, folder, conf=0.05):
    out = {}
    for r in model.predict(source=str(folder), imgsz=IMGSZ, conf=conf, iou=0.6, max_det=300, verbose=False, stream=True, device=DEVICE):
        out[Path(r.path).stem] = (r.boxes.cls.cpu().numpy().astype(int), r.boxes.xyxyn.cpu().numpy(), r.boxes.conf.cpu().numpy())
    return out


def iou_matrix(a, b):
    lt, rb = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(2)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (area(a)[:, None] + area(b)[None] - inter + 1e-9)


def match_counts(gt, pred, concern, thr):
    """TP, FP, FN for one class over images: greedy matching by confidence at IoU 0.5."""
    tp = fp = fn = 0
    ci = CLASSES.index(concern)
    for k, (gc, gxy) in gt.items():
        g = gxy[gc == ci]
        pc, pxy, pconf = pred.get(k, (np.zeros(0, int), np.zeros((0, 4)), np.zeros(0)))
        sel = (pc == ci) & (pconf >= thr)
        p, order = pxy[sel], np.argsort(-pconf[sel])
        p = p[order]
        used = np.zeros(len(g), bool)
        for box in p:
            if len(g):
                ious = iou_matrix(box[None], g)[0]
                ious[used] = 0
                j = int(ious.argmax())
                if ious[j] >= 0.5:
                    used[j] = True
                    tp += 1
                    continue
            fp += 1
        fn += int((~used).sum())
    return tp, fp, fn


def f1_of(tp, fp, fn):
    return 2 * tp / max(1, 2 * tp + fp + fn)


GRID = np.round(np.linspace(0.05, 0.9, 35), 3)
PRED = {}
for sp in ["val", "test"]:
    for s in SOURCES:
        PRED[(sp, s)] = predict_folder(MODEL, DATA / "images" / f"{sp}_{s}")
GT = {(sp, s): read_gt(sp, s) for sp in ["val", "test"] for s in SOURCES}

THR = {}
for c in CLASSES:
    srcs = [s for s in SOURCES if c in SOURCE_CLASSES[s]]
    best_t, best_f = 0.25, -1
    for t in GRID:
        tp = fp = fn = 0
        for s in srcs:
            a, b, d = match_counts(GT[("val", s)], PRED[("val", s)], c, t)
            tp, fp, fn = tp + a, fp + b, fn + d
        f = f1_of(tp, fp, fn)
        if f > best_f:
            best_t, best_f = float(t), f
    THR[c] = best_t
print("thresholds (best validation F1):", THR)

TEST = eval_split(MODEL, "test", BEST)
rows = []
for _, r in TEST.iterrows():
    tp, fp, fn = match_counts(GT[("test", r.source)], PRED[("test", r.source)], r.concern, THR[r.concern])
    rows.append(dict(source=r.source, concern=r.concern, n_boxes=r.n_boxes, AP50=r.AP50, AP50_95=r.AP50_95, precision=tp / max(1, tp + fp), recall=tp / max(1, tp + fn), F1=f1_of(tp, fp, fn), threshold=THR[r.concern]))
TEST_TABLE = pd.DataFrame(rows).sort_values(["concern", "source"]).reset_index(drop=True)
display(TEST_TABLE.round(3))
TEST_TABLE.to_csv(OUT / "test_metrics.csv", index=False)
''')

md('''
## 5. Confidence of the estimates, confusion between types, acne counting
* **Bootstrap**: F1 re-computed on 100 resamplings of the test photos, so a class with few boxes shows how wide its uncertainty is.
* **Confusion between types**: each true box is matched to the best-overlapping prediction of any class (IoU 0.4); the table shows what it was called. This is where blackhead / whitehead / acne confusions appear.
* **Acne counting**: Spearman correlation between predicted and true acne counts per photo, the number a skin-severity score would use.
''')

code('''
rng = np.random.default_rng(0)


def boot_f1(concern, n=100):
    srcs = [s for s in SOURCES if concern in SOURCE_CLASSES[s]]
    keys = [(s, k) for s in srcs for k in GT[("test", s)]]
    vals = []
    for _ in range(n):
        pick = [keys[i] for i in rng.integers(0, len(keys), len(keys))]
        tp = fp = fn = 0
        for s, k in pick:
            a, b, d = match_counts({k: GT[("test", s)][k]}, PRED[("test", s)], concern, THR[concern])
            tp, fp, fn = tp + a, fp + b, fn + d
        vals.append(f1_of(tp, fp, fn))
    return np.percentile(vals, [2.5, 97.5])


CI = {c: boot_f1(c) for c in CLASSES}
TEST_TABLE["F1_low"] = [CI[c][0] for c in TEST_TABLE.concern]
TEST_TABLE["F1_high"] = [CI[c][1] for c in TEST_TABLE.concern]

conf = pd.DataFrame(0, index=CLASSES, columns=CLASSES + ["missed"])
for s in SOURCES:
    for k, (gc, gxy) in GT[("test", s)].items():
        pc, pxy, pconf = PRED[("test", s)].get(k, (np.zeros(0, int), np.zeros((0, 4)), np.zeros(0)))
        keep = np.array([pconf[i] >= THR[CLASSES[pc[i]]] for i in range(len(pc))], bool)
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
print("true box (rows) -> what the model called it (columns):")
display(conf[conf.sum(1) > 0])
conf.to_csv(OUT / "confusion_types.csv")

def acne_pred_count(s, k):
    if k not in PRED[("test", s)]:
        return 0
    pc, _, pconf = PRED[("test", s)][k]
    return int(((pc == 0) & (pconf >= THR["acne"])).sum())


COUNT_ROWS = []
for s in SOURCES:
    t_cnt = np.array([(gc == 0).sum() for gc, _ in GT[("test", s)].values()])
    p_cnt = np.array([acne_pred_count(s, k) for k in GT[("test", s)]])
    COUNT_ROWS.append(dict(source=s, photos=len(t_cnt), spearman=float(pd.Series(t_cnt).corr(pd.Series(p_cnt), method="spearman")), mean_true=t_cnt.mean(), mean_pred=p_cnt.mean()))
ACNE_COUNT = pd.DataFrame(COUNT_ROWS)
display(ACNE_COUNT.round(3))
display(TEST_TABLE[["source", "concern", "n_boxes", "AP50", "precision", "recall", "F1", "F1_low", "F1_high"]].round(3))
''')

md('''
## 6. Robustness: the same test photos made worse
Phone selfies are darker, blurrier and more compressed than the web photos the model learned from. Each variant is applied to every test image and the model is re-scored (macro AP50 over source-class pairs with at least 20 boxes).
''')

code('''
from PIL import Image, ImageFilter, ImageEnhance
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
DEG = DATA.parent / "degraded"
shutil.rmtree(DEG, ignore_errors=True)
ROB = []
for vname, fn in VARIANTS.items():
    tag = re.sub(r"[^a-z0-9]+", "_", vname)
    for s in SOURCES:
        src_dir = DATA / "images" / f"test_{s}"
        dst = DEG / tag / "images" / f"test_{s}"
        (DEG / tag / "labels").mkdir(parents=True, exist_ok=True)
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copytree(DATA / "labels" / f"test_{s}", DEG / tag / "labels" / f"test_{s}", dirs_exist_ok=True)
        for p in src_dir.glob("*.jpg"):
            fn(Image.open(p).convert("RGB")).save(dst / p.name, quality=92)
    scores = []
    for s in SOURCES:
        y = DEG / f"{tag}_{s}.yaml"
        y.write_text("\\n".join([f"path: {(DEG / tag).resolve().as_posix()}", f"train: images/test_{s}", f"val: images/test_{s}", "names:"] + [f"  {i}: {c}" for i, c in enumerate(CLASSES)]))
        r = MODEL.val(data=str(y), imgsz=IMGSZ, batch=CFG["batch"], conf=0.001, iou=0.6, plots=False, verbose=False, device=DEVICE, workers=WORKERS)
        n = count_boxes("test", s)
        for k, ci in enumerate(r.box.ap_class_index):
            if n[CLASSES[int(ci)]] >= 20:
                scores.append(r.box.class_result(k)[2])
    ROB.append(dict(variant=vname, macro_AP50=float(np.mean(scores)) if scores else float("nan")))
ROBUST = pd.DataFrame(ROB)
ROBUST["change"] = ROBUST.macro_AP50 - ROBUST.macro_AP50.iloc[0]
display(ROBUST.round(3))
ROBUST.to_csv(OUT / "robustness.csv", index=False)
shutil.rmtree(DEG, ignore_errors=True)
''')

md('''
## 7. What the predictions look like
Eight random test photos with predicted boxes (at the per-class thresholds). Colours per class are in the legend.
''')

code('''
import matplotlib
import matplotlib.pyplot as plt
from PIL import ImageDraw

COLORS = dict(acne="#e63946", blackhead="#1d3557", whitehead="#48cae4", dark_spot="#ffb703", pore="#2a9d8f", wrinkle="#c77dff", eye_bag="#fb8500", redness="#ff70a6", dark_circle="#8d99ae")


def draw(im, boxes, labels, confs, width=3):
    im = im.copy()
    d = ImageDraw.Draw(im)
    for (x0, y0, x1, y1), c, p in zip(boxes, labels, confs):
        d.rectangle([x0 * im.width, y0 * im.height, x1 * im.width, y1 * im.height], outline=COLORS[CLASSES[c]], width=width)
    return im


rng2 = np.random.default_rng(3)
pool = [(s, k) for s in SOURCES for k in GT[("test", s)]]
picked = [pool[i] for i in rng2.choice(len(pool), min(8, len(pool)), replace=False)]
fig, ax = plt.subplots(2, 4, figsize=(18, 9.5))
for a, (s, k) in zip(ax.ravel(), picked):
    im = Image.open(DATA / "images" / f"test_{s}" / f"{k}.jpg").convert("RGB")
    pc, pxy, pconf = PRED[("test", s)][k]
    keep = np.array([pconf[i] >= THR[CLASSES[pc[i]]] for i in range(len(pc))], bool)
    a.imshow(draw(im, pxy[keep], pc[keep], pconf[keep], width=max(2, im.width // 300)))
    a.set_title(f"{s}: " + ", ".join(f"{CLASSES[c]} {int((pc[keep] == c).sum())}" for c in sorted(set(pc[keep]))) if keep.any() else f"{s}: nothing", fontsize=9)
    a.axis("off")
fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=COLORS[c]) for c in CLASSES], labels=CLASSES, loc="lower center", ncol=9)
plt.tight_layout(rect=(0, 0.04, 1, 1))
plt.savefig(FIG / "test_predictions.png", dpi=90)
plt.show()
''')

md('''
## 8. Export: ONNX with a NumPy decoder, parity and speed
The ONNX file holds only the network. The decoder below (letterbox, class-wise confidence, NMS) is what an app has to implement; here ONNX plus decoder are checked against the PyTorch predictions of ultralytics on the same square input.
''')

code('''
EXPORT = OUT / "export"
EXPORT.mkdir(exist_ok=True)
path_onnx = MODEL.export(format="onnx", imgsz=IMGSZ, simplify=True, opset=12, dynamic=False, device="cpu")
shutil.copy(path_onnx, EXPORT / "skin_detector.onnx")
shutil.copy(TRAINED[BEST], EXPORT / "skin_detector.pt")
try:
    import onnxruntime as ort
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnxruntime"], check=True)
    import onnxruntime as ort

SESS = ort.InferenceSession(str(EXPORT / "skin_detector.onnx"), providers=["CPUExecutionProvider"])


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


def detect_onnx(im, conf=0.05, iou=0.6):
    """Returns class ids, normalised xyxy boxes (of the original image), scores."""
    canvas, s, px, py = letterbox(im, IMGSZ)
    x = np.asarray(canvas, np.float32).transpose(2, 0, 1)[None] / 255.0
    out = SESS.run(None, {SESS.get_inputs()[0].name: x})[0][0].T          # (anchors, 4 + classes)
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


PARITY = []
sample = [(s, k) for s in SOURCES for k in list(GT[("test", s)])[:12]]
for s, k in sample:
    im = letterbox(Image.open(DATA / "images" / f"test_{s}" / f"{k}.jpg").convert("RGB"), IMGSZ)[0]          # same square input for both, so only the export and the decoder are compared
    c1, b1, p1 = detect_onnx(im, conf=0.25)
    r = MODEL.predict(source=im, imgsz=IMGSZ, conf=0.25, iou=0.6, verbose=False, device=DEVICE)[0]
    c2, b2, p2 = r.boxes.cls.cpu().numpy().astype(int), r.boxes.xyxyn.cpu().numpy(), r.boxes.conf.cpu().numpy()
    if len(c1) and len(c2):
        ious = iou_matrix(b1, b2)
        matched = sum(1 for i in range(len(c1)) if ious[i].max() > 0.9 and c2[ious[i].argmax()] == c1[i])
    else:
        matched = 0
    PARITY.append(dict(onnx_boxes=len(c1), torch_boxes=len(c2), matched=matched))
PAR = pd.DataFrame(PARITY)
PARITY_OK = bool(len(PAR) and PAR.matched.sum() >= 0.85 * max(PAR.onnx_boxes.sum(), PAR.torch_boxes.sum()))
print(f"ONNX vs PyTorch: boxes {PAR.onnx_boxes.sum()} vs {PAR.torch_boxes.sum()}, matched {PAR.matched.sum()} | parity ok: {PARITY_OK}")
t1 = time.time()
for _ in range(5):
    SESS.run(None, {SESS.get_inputs()[0].name: np.zeros((1, 3, IMGSZ, IMGSZ), np.float32)})
LATENCY_MS = (time.time() - t1) / 5 * 1000
print(f"onnx {(EXPORT / 'skin_detector.onnx').stat().st_size / 1e6:.1f} MB | CPU latency {LATENCY_MS:.0f} ms per image at {IMGSZ}px")
''')

md('''
## 9. Metadata, model card, summary
Verdict per class on the test split: **usable** AP50 >= 0.5, **fair** 0.25 to 0.5, **weak** below 0.25, counted on the source(s) that annotate the class and only with at least 20 test boxes; fewer boxes means **too few to judge**. Only usable and fair classes should be shown to users.
''')

code('''
def verdict(c):
    t = TEST_TABLE[(TEST_TABLE.concern == c)]
    t = t[t.n_boxes >= 20]
    if t.empty:
        return "too few test boxes to judge"
    ap = float(np.average(t.AP50, weights=t.n_boxes))
    return "usable" if ap >= 0.5 else "fair" if ap >= 0.25 else "weak"


VERDICT = {c: verdict(c) for c in CLASSES}
meta = dict(version=time.strftime("%Y-%m-%d"), model="skin_detector.onnx", architecture=BEST, imgsz=IMGSZ, classes=CLASSES, thresholds=THR, nms_iou=0.6,
            input="float32 NCHW RGB 0-1, letterbox to a square (grey 114), output (1, 4+classes, anchors): cx, cy, w, h in input pixels then class scores",
            source_classes=SOURCE_CLASSES, verdict=VERDICT, onnx_parity_ok=PARITY_OK, onnx_latency_ms=LATENCY_MS, preset=PRESET,
            licence_note="trained with ultralytics (AGPL-3.0); data CC BY 4.0 (Roboflow face-skin-problems, skin-problems-detection)")
(EXPORT / "metadata.json").write_text(json.dumps(meta, indent=1))


def md_table(df):
    d = df.round(3).reset_index(drop=True)
    return "\\n".join(["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)] + ["| " + " | ".join(map(str, r)) + " |" for r in d.values])


card = f"""# Facial skin lesion detector model card ({meta['version']})

**Use**: draw boxes on lesions in a facial photo and name the type. Cosmetic, not a diagnosis. Show only classes with verdict usable or fair.

**Model**: {BEST} at {IMGSZ} px, {(EXPORT / 'skin_detector.onnx').stat().st_size / 1e6:.1f} MB ONNX, {LATENCY_MS:.0f} ms per image on CPU. Selected among {', '.join(TRAINED)} on validation macro AP50.

**Data**: {int(IMG.groupby('split').size().sum())} photos from two Roboflow exports, split by photo group (train {int((IMG.split == 'train').sum())}, val {int((IMG.split == 'val').sum())}, test {int((IMG.split == 'test').sum())}). The sources annotate different classes, so each class is scored only on sources that annotate it: {SOURCE_CLASSES}.

**Test results** (thresholds chosen on validation; F1 interval from 100 bootstrap resamplings of test photos):

{md_table(TEST_TABLE[['source', 'concern', 'n_boxes', 'AP50', 'AP50_95', 'precision', 'recall', 'F1', 'F1_low', 'F1_high', 'threshold']])}

**Verdicts**: {VERDICT}

**Acne counting** (Spearman of predicted vs true count per photo):

{md_table(ACNE_COUNT)}

**Confusion between types** (true box to predicted class):

{md_table(conf[conf.sum(1) > 0].reset_index().rename(columns={'index': 'true'}))}

**Robustness** (macro AP50 on degraded test photos):

{md_table(ROBUST)}

**Known limits**
- About 1,100 photos in total: classes with few boxes (blackhead, whitehead, eye bag, dark circle, redness) have wide intervals.
- Boxes of pores, wrinkles, redness and dark circles are regions drawn by annotators, not precise lesions; annotators also disagree.
- Papule, pustule and nodule/cyst are not in this data and are not detected.
- Lesions that a source did not annotate are background for that source's photos, which lowers recall for those classes.
- Validate on real phone selfies before any use.
"""
(OUT / "model_card.md").write_text(card, encoding="utf-8")
summary = dict(preset=PRESET, selected=BEST, val_macro_AP50=SCORES.round(4).to_dict(), thresholds=THR, verdict=VERDICT, acne_count=ACNE_COUNT.to_dict("records"), robustness=ROBUST.to_dict("records"), onnx_parity_ok=PARITY_OK, onnx_latency_ms=LATENCY_MS,
               images=IMG.groupby(["split", "source"]).size().rename("n").reset_index().to_dict("records"))
(OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
TEST_TABLE.to_csv(OUT / "test_metrics.csv", index=False)
print(json.dumps({k: v for k, v in summary.items() if k not in ("images",)}, indent=1, default=float))
if MLFLOW_ON:
    with mlflow.start_run(run_name="selected-model-test"):
        mlflow.set_tag("stage", "test")
        mlflow.log_params(dict(model=BEST, imgsz=IMGSZ))
        for _, r in TEST_TABLE.iterrows():
            mlflow.log_metric(f"test_AP50_{r.source}_{r.concern}", float(r.AP50))
            mlflow.log_metric(f"test_F1_{r.source}_{r.concern}", float(r.F1))
        mlflow.log_artifact(str(OUT / "model_card.md"))
        mlflow.log_artifact(str(EXPORT / "metadata.json"))
''')

md('''
## 10. Zip and download
Everything needed is in `skin_detector_results.zip` (ONNX, PyTorch weights, metadata with thresholds, model card, tables, figures). On Kaggle: *Save Version* (commit), then Output tab.
''')

code('''
zip_path = shutil.make_archive(str(WORK / "skin_detector_results"), "zip", OUT)
print(zip_path, f"{Path(zip_path).stat().st_size / 1e6:.1f} MB")
''')

md('''
## 11. Try a photo
Put a face photo in `IMAGE_PATH` (or give a URL), run the cell: boxes are drawn with the exported ONNX model and the per-class thresholds, only for classes whose verdict is usable or fair.
''')

code('''
IMAGE_PATH = ""
IMAGE_URL = ""
SHOW_ALL_CLASSES = False

if IMAGE_URL and not IMAGE_PATH:
    import io as _io
    import requests
    IMAGE_PATH = str(WORK / "try.jpg")
    Path(IMAGE_PATH).write_bytes(requests.get(IMAGE_URL, timeout=20, headers={"User-Agent": "Mozilla/5.0"}).content)
if IMAGE_PATH:
    from PIL import ImageOps
    im = ImageOps.exif_transpose(Image.open(IMAGE_PATH)).convert("RGB")
    c, b, p = detect_onnx(im, conf=0.05)
    ok = np.array([(p[i] >= THR[CLASSES[c[i]]]) and (SHOW_ALL_CLASSES or VERDICT[CLASSES[c[i]]] in ("usable", "fair")) for i in range(len(c))], bool)
    plt.figure(figsize=(8, 8))
    plt.imshow(draw(im, b[ok], c[ok], p[ok], width=max(2, im.width // 300)))
    plt.title(", ".join(f"{CLASSES[k]} x{int((c[ok] == k).sum())}" for k in sorted(set(c[ok]))) or "nothing detected")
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
Path(__file__).with_name("skin_detector.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("skin_detector.ipynb", len(CELLS), "cells")
