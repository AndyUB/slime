import ray

from slime.ray.placement_group import create_placement_groups, create_rollout_manager
from slime.utils.arguments import parse_args
from slime.utils.logging_utils import configure_logger
from slime.utils.tracking_utils import init_tracking


def run_rollout_only(args):
    assert args.debug_rollout_only, "rollout_only.py requires --debug-rollout-only."
    configure_logger()
    pgs = create_placement_groups(args)
    init_tracking(args)

    rollout_manager, _ = create_rollout_manager(args, pgs["rollout"])

    for rollout_id in range(args.start_rollout_id, args.num_rollout):
        ray.get(rollout_manager.generate.remote(rollout_id))

    ray.get(rollout_manager.dispose.remote())


if __name__ == "__main__":
    args = parse_args()
    run_rollout_only(args)
