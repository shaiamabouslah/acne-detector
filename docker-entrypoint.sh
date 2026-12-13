#!/bin/sh
# Model weights (app/backend/models/*.onnx, *.tflite) are DVC-tracked and
# deliberately NOT baked into the image (see .dockerignore) - they live in a
# named volume instead, so rebuilding the image never re-ships multi-hundred-
# MB binaries and a weight update doesn't require a new image at all. On
# first container start (empty volume) this pulls them from the DagsHub DVC
# remote; on later starts the volume already has them, so it's a no-op.
set -e

cd /app
MODELS_DIR="/app/app/backend/models"

if [ -f "$MODELS_DIR/skin_model.onnx" ] && [ -f "$MODELS_DIR/skin_stage1.onnx" ]; then
    echo "Model weights already present in the volume - skipping pull."
elif [ -n "$DAGSHUB_USER" ] && [ -n "$DAGSHUB_TOKEN" ]; then
    echo "Model weights missing from the volume - pulling from DagsHub..."
    dvc remote modify --local dagshub auth basic
    dvc remote modify --local dagshub user "$DAGSHUB_USER"
    dvc remote modify --local dagshub password "$DAGSHUB_TOKEN"
    dvc pull app/backend/models/*.dvc -r dagshub || echo "WARNING: dvc pull failed - serving without real weights."
else
    echo "WARNING: DAGSHUB_USER/DAGSHUB_TOKEN not set and the volume is empty - serving without real weights."
fi

cd /app/app/backend
exec "$@"
