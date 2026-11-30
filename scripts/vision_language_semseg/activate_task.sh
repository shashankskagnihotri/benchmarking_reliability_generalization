#!/bin/bash
# Select the conda environment for this array task. The lookup uses the
# repository manifest and does not import a model.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
if [ -n "${CONDA_EXE:-}" ]; then
  CONDA_ROOT="$(cd "$(dirname "$CONDA_EXE")/.." && pwd)"
elif [ -f /ceph/sagnihot/miniconda3/etc/profile.d/conda.sh ]; then
  CONDA_ROOT=/ceph/sagnihot/miniconda3
elif [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
  CONDA_ROOT="$HOME/miniconda3"
else
  echo "conda.sh was not found. Set CONDA_EXE or install conda." >&2
  exit 1
fi
source "$CONDA_ROOT/etc/profile.d/conda.sh"
PYBIN="$CONDA_ROOT/bin/python"
ENV_NAME=$(PYTHONPATH="$REPO/semantic_segmentation" "$PYBIN" - << 'PY'
import os
from semsegbench.vlseg.manifest import experiment_for
# VLSEG_INDEX selects the manifest row when one Slurm array is split into
# image shards. Unset, the array task id is the manifest row, as before.
index = os.environ.get("VLSEG_INDEX") or os.environ["SLURM_ARRAY_TASK_ID"]
spec = experiment_for(os.environ["VLSEG_GROUP"], int(index))
envs = {
    "san": "vlseg_san",
    "catseg": "vlseg_catseg",
    "sed": "vlseg_sed",
    "fcclip": "vlseg_fcclip",
    "maftp": "vlseg_maft",
    "sam3": "vlseg_sam3",
}
print(envs[spec["model_key"]])
PY
)
# conda’s activate.d scripts reference unset variables.
set +u
conda activate "$ENV_NAME"
set -u
export PYTHONNOUSERSITE=1
# Stock mmengine 0.10.6. The shared OpenMMLab env points at a RAW-image
# fork of mmengine that adds parameters absent from these checkpoints.
export PYTHONPATH="$REPO/semantic_segmentation/.vlseg_py:$REPO/semantic_segmentation/mmsegmentation:$REPO/semantic_segmentation${PYTHONPATH:+:$PYTHONPATH}"
echo "environment ${ENV_NAME}"
