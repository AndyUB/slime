import ray

from slime.ray.placement_group import create_placement_groups, create_rollout_manager, create_training_models
from slime.utils.arguments import parse_args
from slime.utils.logging_utils import configure_logger
from slime.utils.misc import should_run_periodic_action
from slime.utils.tracking_utils import init_tracking


# The framework supports other asynchronous approaches such as fully async (which is shown in examples/full_async).
def train(args):
    assert not args.colocate, "Colocation is not supported for async training."
    configure_logger()
    # allocate the GPUs
    pgs = create_placement_groups(args)
    init_tracking(args)

    # create the rollout manager, with sglang engines inside.
    # need to initialize rollout manager first to calculate num_rollout
    rollout_manager, num_rollout_per_epoch = create_rollout_manager(args, pgs["rollout"])
    # rollout_manager: ray.actor.ActorHandle[RolloutManager]
    # num_rollout_per_epoch: int | None

    # create the actor and critic models
    # critic_model is None if advantage_estimator is not "ppo"
    actor_model, critic_model = create_training_models(args, pgs, rollout_manager)

    # always update weight first so that sglang has the loaded weights from training.
    actor_model.update_weights()

    if args.check_weight_update_equal:
        ray.get(rollout_manager.check_weights.remote(action="compare"))

    # async train loop.
    rollout_data_next_future = rollout_manager.generate.remote(args.start_rollout_id)
    for rollout_id in range(args.start_rollout_id, args.num_rollout):
        # Sync the last generation
        if rollout_data_next_future is not None:
            rollout_data_curr_ref = ray.get(rollout_data_next_future)

        # Start the next rollout early.
        if rollout_id + 1 < args.num_rollout:
            rollout_data_next_future = rollout_manager.generate.remote(rollout_id + 1)

        # use_critic = advantage_estimator == "ppo"
        if args.use_critic:
            critic_train_handle = critic_model.async_train(rollout_id, rollout_data_curr_ref)
            if rollout_id >= args.num_critic_only_steps:
                ray.get(actor_model.async_train(rollout_id, rollout_data_curr_ref))
            ray.get(critic_train_handle)
        else:
            ray.get(actor_model.async_train(rollout_id, rollout_data_curr_ref))

        # Default save_interval is None => disable saving
        if should_run_periodic_action(rollout_id, args.save_interval, num_rollout_per_epoch):
            actor_model.save_model(rollout_id)
            if args.use_critic:
                critic_model.save_model(rollout_id)
            if args.rollout_global_dataset:
                ray.get(rollout_manager.save.remote(rollout_id))

        # Default update_weights_interval is 1
        if (rollout_id + 1) % args.update_weights_interval == 0:
            # sync generate before update weights to prevent update weight in the middle of generation
            rollout_data_curr_ref = ray.get(x) if (x := rollout_data_next_future) is not None else None
            rollout_data_next_future = None
            actor_model.update_weights()

        # Default eval_interval is None => disable eval
        if should_run_periodic_action(rollout_id, args.eval_interval, num_rollout_per_epoch):
            ray.get(rollout_manager.eval.remote(rollout_id))

    ray.get(rollout_manager.dispose.remote())


def _async_loop_minimal(rollout_manager, actor_model, args):
    rollout_data_next_future = rollout_manager.generate.remote(args.start_rollout_id)
    for rollout_id in range(args.start_rollout_id, args.num_rollout):
        # Sync the last generation
        # This branch is only entered in the first iteration
        if rollout_data_next_future is not None:
            rollout_data_curr_ref = ray.get(rollout_data_next_future)

        # Start the next rollout early.
        # This branch is not entered in the last iteration
        if rollout_id + 1 < args.num_rollout:
            rollout_data_next_future = rollout_manager.generate.remote(rollout_id + 1)

        ray.get(actor_model.async_train(rollout_id, rollout_data_curr_ref))

        # sync generate before update weights to prevent update weight in the middle of generation
        rollout_data_curr_ref = ray.get(x) if (x := rollout_data_next_future) is not None else None
        rollout_data_next_future = None
        actor_model.update_weights()

    ray.get(rollout_manager.dispose.remote())


import argparse
from slime.ray.rollout import RolloutManager
from slime.ray.actor_group import RayTrainGroup


def _async_loop_minimal_unrolled(
    rollout_manager: RolloutManager,
    actor_model: RayTrainGroup,
    args: argparse.Namespace,
):
    rollout_data_next_future = rollout_manager.generate.remote(args.start_rollout_id)
    # Sync the first generation
    rollout_data_curr_ref = ray.get(rollout_data_next_future)

    for rollout_id in range(args.start_rollout_id, args.num_rollout - 1):
        # Start the next rollout early.
        # Rollout - rollout_id + 1
        rollout_data_next_future = rollout_manager.generate.remote(rollout_id + 1)

        # Train - rollout_id
        ray.get(actor_model.async_train(rollout_id, rollout_data_curr_ref))

        # sync generate before update weights to prevent update weight in the middle of generation
        # Sync rollout - rollout_id + 1
        rollout_data_curr_ref = ray.get(rollout_data_next_future)
        # Update - rollout_id
        actor_model.update_weights()

    ray.get(actor_model.async_train(args.num_rollout - 1, rollout_data_curr_ref))
    actor_model.update_weights()

    ray.get(rollout_manager.dispose.remote())


def rollout_only(
    rollout_manager: RolloutManager,
    args: argparse.Namespace,
    num_warmups: int,
    num_benchmarks: int,
) -> None:
    import time
    import numpy as np

    rollout_id = args.start_rollout_id
    rollout_times = []
    for i in range(num_warmups + num_benchmarks):
        start_time = time.perf_counter()
        rollout_data_next_future = rollout_manager.generate.remote(args.start_rollout_id)
        # Sync the first generation
        ray.get(rollout_data_next_future)
        end_time = time.perf_counter()
        elapse = end_time - start_time

        is_warmup = i < num_warmups
        label = "Warmup" if is_warmup else "Benchmark"
        print(f"{label}#{i+1} rollout_id={rollout_id} time={elapse:.4f} secs")
        if rollout_id >= num_warmups:
            rollout_times.append(elapse)
    avg_time, std_time = np.mean(rollout_times), np.std(rollout_times)
    avg_tput = args.global_batch_size / avg_time
    # avg plus minus std
    print(f"[Result] avg time: {avg_time:.4f}(±{std_time:.4f}) secs, tput: {avg_tput:.2f} samples/sec")
    ray.get(rollout_manager.dispose.remote())


def rollout_main():
    args = parse_args()
    configure_logger()
    # allocate the GPUs
    pgs = create_placement_groups(args)
    # init_tracking(args)

    # create the rollout manager, with sglang engines inside.
    # need to initialize rollout manager first to calculate num_rollout
    rollout_manager, num_rollout_per_epoch = create_rollout_manager(args, pgs["rollout"])
    rollout_only(rollout_manager, args, num_warmups=5, num_benchmarks=20)


if __name__ == "__main__":
    args = parse_args()
    train(args)
