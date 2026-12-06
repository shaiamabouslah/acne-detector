"""Executes the code cells of the notebook in one namespace (local test). Usage: python run_local.py [notebook] [stop_after_cell_index]"""
import json
import sys
import time
import traceback
from pathlib import Path

nb = json.loads(Path(sys.argv[1] if len(sys.argv) > 1 else "skin_concerns_v2.ipynb").read_text(encoding="utf-8"))
stop = int(sys.argv[2]) if len(sys.argv) > 2 else 10**9
ns = {"__name__": "__main__"}
code_i = 0
for k, c in enumerate(nb["cells"]):
    if c["cell_type"] != "code":
        continue
    code_i += 1
    if code_i > stop:
        break
    src = "".join(c["source"])
    t0 = time.time()
    print(f"\n########## code cell {code_i} (notebook cell {k}): {src.strip().splitlines()[0][:70]}", flush=True)
    try:
        exec(compile(src, f"cell{code_i}", "exec"), ns)
    except Exception:
        traceback.print_exc()
        print(f"FAILED in code cell {code_i}", flush=True)
        sys.exit(1)
    print(f"-- cell {code_i} done in {time.time() - t0:.0f}s", flush=True)
print("ALL CELLS OK")
