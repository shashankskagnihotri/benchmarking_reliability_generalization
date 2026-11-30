"""Run the manifest row selected by the Slurm array task."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "semantic_segmentation"))

from semsegbench.vlseg.runner import merge_experiment, run_experiment


def main():
    group = os.environ["VLSEG_GROUP"]
    index_text = os.environ.get("VLSEG_INDEX") or os.environ.get("SLURM_ARRAY_TASK_ID")
    if not index_text:
        raise SystemExit("VLSEG_INDEX or SLURM_ARRAY_TASK_ID is required")
    index = int(index_text)
    shard_count_text = os.environ.get("VLSEG_SHARD_COUNT", "")
    shard_index_text = os.environ.get("VLSEG_SHARD_INDEX", "")
    if os.environ.get("VLSEG_MERGE", "") == "1":
        if shard_count_text == "":
            raise SystemExit("VLSEG_SHARD_COUNT is required to merge shards")
        merge_experiment(group, index, int(shard_count_text))
        return
    if shard_count_text != "" or shard_index_text != "":
        if shard_count_text == "" or shard_index_text == "":
            raise SystemExit("VLSEG_SHARD_INDEX and VLSEG_SHARD_COUNT must be set together")
        run_experiment(
            group,
            index,
            shard_index=int(shard_index_text),
            shard_count=int(shard_count_text),
        )
        return
    run_experiment(group, index)


if __name__ == "__main__":
    main()
