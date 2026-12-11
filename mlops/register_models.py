"""Registers the two backfilled detector runs as Model Registry versions and
sets aliases to match what is actually deployed in app/backend/models/.
Run after mlops/backfill_mlflow.py.

Usage: python mlops/register_models.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mlops.registry import register_version, set_alias

RUN1_ID = "febf591c79c34bf7ac044a63fd8ec26e"
RUN2_ID = "96efdc24a9f342159f7e332e6246fe41"


def main():
    v1 = register_version(
        "skin-lesion-detector-stage1", RUN1_ID, "skin_detector.onnx",
        description=(
            "Single-stage yolov8s, trained on 1,125 photos (fsp+spd). Test AP50: "
            "fsp acne 0.293, spd acne 0.339. Verdict usable only for acne (fair) "
            "and eye_bag (usable), dark_circle (fair); blackhead/whitehead/dark_spot/"
            "pore/wrinkle/redness weak."
        ),
        tags={"pipeline": "single-stage"},
    )
    v2 = register_version(
        "skin-lesion-detector-stage1", RUN2_ID, "skin_stage1.onnx",
        description=(
            "Stage 1 of the two-stage pipeline (merged lesion classes), retrained "
            "on 8,242 photos including the rfacne source. Test AP50 on the SAME old "
            "test sets: fsp acne 0.261, spd acne 0.325 - slightly below v1 - but "
            "blackhead/whitehead/dark_spot verdicts move from weak to fair, and the "
            "model gains a stage-2 crop classifier (separate registry entry) and "
            "subtype head. Promoted over v1 for broader reliable class coverage, "
            "not because acne AP50 improved - it didn't."
        ),
        tags={"pipeline": "two-stage"},
    )
    set_alias("skin-lesion-detector-stage1", "previous", v1)
    set_alias("skin-lesion-detector-stage1", "champion", v2)
    print(f"skin-lesion-detector-stage1: v{v1}=previous, v{v2}=champion")

    v_stage2 = register_version(
        "skin-lesion-classifier-stage2", RUN2_ID, "skin_stage2.onnx",
        description=(
            "ResNet-18 crop classifier (background/acne/blackhead/whitehead), "
            "introduced in the two-stage pipeline. Stage-2 val macro F1 0.498. "
            "Does not improve localisation AP50 over stage-1-only (tested); its "
            "value is the per-type subtype signal and background rejection "
            "(0.576 of stage-1 false alarms rejected)."
        ),
        tags={"pipeline": "two-stage"},
    )
    set_alias("skin-lesion-classifier-stage2", "champion", v_stage2)
    print(f"skin-lesion-classifier-stage2: v{v_stage2}=champion (only version)")

    v_subtype = register_version(
        "skin-lesion-subtype", RUN2_ID, "skin_subtype.onnx",
        description=(
            "Experimental acne-subtype hint (blackhead/whitehead/papule/pustule/"
            "cyst), trained on close-up patches from a single source (tiswan14), "
            "not validated on full face photos. Accuracy 0.661 vs majority-class "
            "0.276. Not used to gate the main pipeline's verdicts."
        ),
        tags={"pipeline": "two-stage", "status": "experimental"},
    )
    set_alias("skin-lesion-subtype", "champion", v_subtype)
    print(f"skin-lesion-subtype: v{v_subtype}=champion (experimental)")


if __name__ == "__main__":
    main()
