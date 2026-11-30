#!/bin/bash
#SBATCH --job-name=vlsemseg_sam31
#SBATCH --output=slurm/vision_language_semseg/clean/%j.out
#SBATCH --error=slurm/vision_language_semseg/clean/%j.err
#SBATCH --account=ml-staff
#SBATCH --qos=walltime5d
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --mem=100G
#SBATCH --time=03:00:00
#SBATCH --partition=gpu-vram-94gb,gpu-vram-48gb,gpu-vram-32gb
#SBATCH --gres-flags=enforce-binding

# One ADE20K image. Not one of the 258 full evaluations.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export PYTHONNOUSERSITE=1
if [ -x /ceph/sagnihot/miniconda3/envs/vlseg_sam3/bin/python ]; then
  export PATH="/ceph/sagnihot/miniconda3/envs/vlseg_sam3/bin:${PATH}"
else
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
  set +u
  conda activate vlseg_sam3
  set -u
fi
export PYTHONPATH="semantic_segmentation${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
hash -r
echo "start $(date --iso-8601=seconds) host $(hostname) gpu ${CUDA_VISIBLE_DEVICES:-} job ${SLURM_JOB_ID:-}"
python scripts/vision_language_semseg/one_image_sam3.py
status=$?
echo "end $(date --iso-8601=seconds) exit ${status}"
exit ${status}
