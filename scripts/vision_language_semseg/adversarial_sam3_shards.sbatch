#!/bin/bash
# One SAM 3 ADE20K attack, split into disjoint image shards.
# 2000 images at the measured ~15 min/image is 500 GPU-hours. Eight shards
# are 250 images and about 62.5 hours, which fits a 5-day wall. CHUNK stays 8.
# Submit once per attack index 30-35:
#   sbatch scripts/vision_language_semseg/adversarial_sam3_shards.sbatch 30
#SBATCH --job-name=vlsemseg_sam3atk
#SBATCH --output=slurm/vision_language_semseg/adversarial/%A_%a.out
#SBATCH --error=slurm/vision_language_semseg/adversarial/%A_%a.err
#SBATCH --account=ml-staff
#SBATCH --qos=walltime5d
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --mem=100G
#SBATCH --time=5-00:00:00
#SBATCH --partition=gpu-vram-94gb,gpu-vram-48gb
#SBATCH --array=0-7
#SBATCH --mail-type=ALL
#SBATCH --mail-user=shashank.agnihotri@uni-mannheim.de
#SBATCH --gres-flags=enforce-binding

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
ATTACK_INDEX=${1:?SAM 3 attack index 30-35}
SHARD_COUNT=8
if (( ATTACK_INDEX < 30 || ATTACK_INDEX > 35 )); then
  echo "refusing attack index ${ATTACK_INDEX}; this script is only for SAM 3 attacks 30-35" >&2
  exit 2
fi
if (( SLURM_ARRAY_TASK_ID < 0 || SLURM_ARRAY_TASK_ID >= SHARD_COUNT )); then
  echo "array task ${SLURM_ARRAY_TASK_ID} is outside ${SHARD_COUNT} shards" >&2
  exit 2
fi
export VLSEG_GROUP=adversarial
export VLSEG_INDEX=${ATTACK_INDEX}
export VLSEG_SHARD_COUNT=${SHARD_COUNT}
export VLSEG_SHARD_INDEX=${SLURM_ARRAY_TASK_ID}
source scripts/vision_language_semseg/activate_task.sh
export PYTHONUNBUFFERED=1
echo "start $(date --iso-8601=seconds) host $(hostname) gpu ${CUDA_VISIBLE_DEVICES:-} job ${SLURM_JOB_ID:-} task ${SLURM_ARRAY_TASK_ID:-} attack ${VLSEG_INDEX} shard ${VLSEG_SHARD_INDEX}/${VLSEG_SHARD_COUNT}"
python scripts/vision_language_semseg/run_experiment.py
status=$?
echo "end $(date --iso-8601=seconds) exit ${status}"
exit ${status}
