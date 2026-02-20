import time

import ray

from slime.ray.placement_group import create_placement_groups, create_rollout_manager, create_training_models
from slime.utils.arguments import parse_args
from slime.utils.logging_utils import configure_logger
from slime.utils.misc import should_run_periodic_action
from slime.utils.timing_utils import AsyncTrainTimingRecorder
from slime.utils.tracking_utils import init_tracking


def train_only(args):
    assert args.debug_train_only, "train_only.py requires --debug-train-only or --load-debug-rollout-data."
    configure_logger()
    pgs = create_placement_groups(args)
    init_tracking(args)

    rollout_manager, num_rollout_per_epoch = create_rollout_manager(args, pgs["rollout"])
    actor_model, critic_model = create_training_models(args, pgs, rollout_manager)

    actor_model.update_weights()

    if args.check_weight_update_equal:
        ray.get(rollout_manager.check_weights.remote(action="compare"))

    timing_recorder = AsyncTrainTimingRecorder(args)

    for rollout_id in range(args.start_rollout_id, args.num_rollout):
        rollout_data_ref = ray.get(rollout_manager.generate.remote(rollout_id))

        if args.use_critic:
            critic_train_handle = critic_model.async_train(rollout_id, rollout_data_ref)
            if rollout_id >= args.num_critic_only_steps:
                actor_train_start = time.perf_counter()
                ray.get(actor_model.async_train(rollout_id, rollout_data_ref))
                timing_recorder.record_actor_async_train(
                    rollout_id=rollout_id,
                    duration_seconds=time.perf_counter() - actor_train_start,
                )
            ray.get(critic_train_handle)
        else:
            actor_train_start = time.perf_counter()
            ray.get(actor_model.async_train(rollout_id, rollout_data_ref))
            timing_recorder.record_actor_async_train(
                rollout_id=rollout_id,
                duration_seconds=time.perf_counter() - actor_train_start,
            )

        if should_run_periodic_action(rollout_id, args.save_interval, num_rollout_per_epoch):
            actor_model.save_model(rollout_id)
            if args.use_critic:
                critic_model.save_model(rollout_id)

        if should_run_periodic_action(rollout_id, args.eval_interval, num_rollout_per_epoch):
            ray.get(rollout_manager.eval.remote(rollout_id))

    ray.get(rollout_manager.dispose.remote())
    timing_recorder.finalize()


if __name__ == "__main__":
    args = parse_args()
    train_only(args)

