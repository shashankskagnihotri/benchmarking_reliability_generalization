#!/bin/bash
#SBATCH --job-name=vlsemseg_san1
#SBATCH --output=slurm/vision_language_semseg/clean/%j.out
#SBATCH --error=slurm/vision_language_semseg/clean/%j.err
#SBATCH --account=ml-staff
#SBATCH --qos=walltime5d
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --mem=100G
#SBATCH --time=00:40:00
#SBATCH --partition=gpu-vram-94gb
#SBATCH --gres-flags=enforce-binding

# One ADE20K image on one H100. Not one of the 258 full evaluations.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
if [ -f /ceph/sagnihot/miniconda3/etc/profile.d/conda.sh ]; then
  source /ceph/sagnihot/miniconda3/etc/profile.d/conda.sh
elif [ -n "${CONDA_EXE:-}" ]; then
  source "$(cd "$(dirname "$CONDA_EXE")/.." && pwd)/etc/profile.d/conda.sh"
else
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
fi
set +u
conda activate vlseg_san
set -u
export PYTHONPATH="semantic_segmentation/.vlseg_py:semantic_segmentation/mmsegmentation:semantic_segmentation${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
echo "start $(date --iso-8601=seconds) host $(hostname) gpu ${CUDA_VISIBLE_DEVICES:-} job ${SLURM_JOB_ID:-}"
python scripts/vision_language_semseg/one_image_san.py
status=$?
echo "end $(date --iso-8601=seconds) exit ${status}"
exit ${status}
