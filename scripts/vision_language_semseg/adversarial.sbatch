#!/bin/bash
#SBATCH --job-name=vlsemseg_adv
#SBATCH --output=slurm/vision_language_semseg/adversarial/%A_%a.out
#SBATCH --error=slurm/vision_language_semseg/adversarial/%A_%a.err
#SBATCH --account=ml-staff
#SBATCH --qos=walltime5d
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --mem=100G
#SBATCH --time=24:00:00
#SBATCH --partition=gpu-vram-94gb,gpu-vram-48gb
# Tasks 0-29 are SAN, CAT-Seg, SED, FC-CLIP, and MAFT+.
# SAM 3 is indices 30-35. Those six attacks are eight image shards each:
#   sbatch scripts/vision_language_semseg/adversarial_sam3_shards.sbatch INDEX
#   sbatch --dependency=afterok:SHARD_JOB scripts/vision_language_semseg/adversarial_sam3_merge.sbatch INDEX
#SBATCH --array=0-29
#SBATCH --mail-type=ALL
#SBATCH --mail-user=shashank.agnihotri@uni-mannheim.de
#SBATCH --gres-flags=enforce-binding

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export VLSEG_GROUP=adversarial
source scripts/vision_language_semseg/activate_task.sh
export PYTHONUNBUFFERED=1
echo "start $(date --iso-8601=seconds) host $(hostname) gpu ${CUDA_VISIBLE_DEVICES:-} job ${SLURM_JOB_ID:-} task ${SLURM_ARRAY_TASK_ID:-}"
python scripts/vision_language_semseg/run_experiment.py
status=$?
echo "end $(date --iso-8601=seconds) exit ${status}"
exit ${status}
