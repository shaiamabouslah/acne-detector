import sys
from pathlib import Path

# the backend's modules (rag, models, auth, database, main...) are flat, top-level
# imports, not a package - make sure app/backend/ is importable regardless of
# where pytest is invoked from.
sys.path.insert(0, str(Path(__file__).parent.parent))
