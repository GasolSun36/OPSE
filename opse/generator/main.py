"""Entry point of the generator RL: veRL's PPO/GRPO trainer (third_party/verl_generator) with the opsdcons reward
worker (opse.generator.reward_worker) in place of veRL's RewardModelWorker.

  python -m opse.generator.main <hydra overrides>        (scripts/stage1_generator_rl.sh builds the overrides)
  python -m opse.generator.main --cfg job <overrides>    print the resolved config and exit

The substitution happens INSIDE the TaskRunner Ray actor, not in the driver: veRL runs its TaskRunner as a Ray actor
in a separate process that re-imports veRL, so a patch applied in the driver would be invisible there and the run would
silently train against veRL's stock RewardModelWorker. run_ppo(task_runner_class=...) is veRL's hook for recipes to
swap the TaskRunner, so the patch rides inside a subclass that applies it in its own process before veRL resolves any
worker class. Both the driver and the Ray workers need opse and the veRL fork on PYTHONPATH (exported before
`ray start`).

The Hydra config is veRL's own ppo_trainer.yaml, taken from the veRL package on PYTHONPATH.
"""
import os

import hydra
import ray
import verl
from verl.trainer.main_ppo import TaskRunner, run_ppo

CONFIG_DIR = os.path.join(os.path.dirname(os.path.abspath(verl.__file__)), "trainer", "config")


class GenRLTaskRunner(TaskRunner):
    def run(self, config):
        import verl.workers.fsdp_workers as fw

        from opse.generator.reward_worker import GenRewardWorker
        fw.RewardModelWorker = GenRewardWorker
        print(f"[genrl] in-actor patch: RewardModelWorker -> {GenRewardWorker.__module__}.{GenRewardWorker.__name__}",
              flush=True)
        return super().run(config)


@hydra.main(config_path=CONFIG_DIR, config_name="ppo_trainer", version_base=None)
def main(config):
    run_ppo(config, task_runner_class=ray.remote(num_cpus=1)(GenRLTaskRunner))


if __name__ == "__main__":
    main()
