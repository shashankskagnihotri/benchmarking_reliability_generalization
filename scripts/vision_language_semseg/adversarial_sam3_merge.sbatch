#!/bin/bash
# Sum one SAM 3 attack's shard counts and write metrics.json.
# Depends on that attack's shard array. No dataset metric is written before
# the 2000 image ids are present exactly once.
#   sbatch --dependency=afterok:SHARD_JOB scripts/vision_language_semseg/adversarial_sam3_merge.sbatch 30
#SBATCH --job-name=vlsemseg_sam3mrg
#SBATCH --output=slurm/vision_language_semseg/adversarial/%j.out
#SBATCH --error=slurm/vision_language_semseg/adversarial/%j.err
#SBATCH --account=ml-staff
#SBATCH --qos=walltime5d
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --mem=100G
#SBATCH --time=01:00:00
#SBATCH --partition=gpu-vram-94gb,gpu-vram-48gb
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
export VLSEG_GROUP=adversarial
export VLSEG_INDEX=${ATTACK_INDEX}
export VLSEG_SHARD_COUNT=${SHARD_COUNT}
export VLSEG_MERGE=1
unset VLSEG_SHARD_INDEX
source scripts/vision_language_semseg/activate_task.sh
export PYTHONUNBUFFERED=1
echo "start $(date --iso-8601=seconds) host $(hostname) job ${SLURM_JOB_ID:-} merge attack ${VLSEG_INDEX} shards ${VLSEG_SHARD_COUNT}"
python scripts/vision_language_semseg/run_experiment.py
status=$?
echo "end $(date --iso-8601=seconds) exit ${status}"
exit ${status}
