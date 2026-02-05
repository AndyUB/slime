import json
import os
from datetime import datetime, timezone


def append_training_timing(args, duration_seconds: float, *, rollout_count: int) -> None:
    if not args.training_timing_log_file:
        return

    log_path = args.training_timing_log_file
    log_dir = os.path.dirname(log_path)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "duration_seconds": duration_seconds,
        "rollout_count": rollout_count,
        "start_rollout_id": args.start_rollout_id,
        "num_rollout": args.num_rollout,
        "train_backend": args.train_backend,
        "actor_num_nodes": args.actor_num_nodes,
        "actor_num_gpus_per_node": args.actor_num_gpus_per_node,
        "total_gpus": args.world_size,
    }

    with open(log_path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
