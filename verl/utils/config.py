# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from dataclasses import is_dataclass
from typing import Any, Optional
import logging

from omegaconf import DictConfig, ListConfig, OmegaConf

logger = logging.getLogger(__name__)

__all__ = ["omega_conf_to_dataclass", "validate_config", "_validate_eagle3_serial_training_config"]


def _validate_eagle3_serial_training_config(config: DictConfig) -> None:
    """Validate EAGLE3 draft-training config before any worker is initialized.

    Semantics (v3: draft training rides along with actor steps, it does not own a
    separate global step):
    - Every step is a full actor step; every k steps (``global_steps % k == 0``)
      features are additionally collected and the draft is trained once.
    - ``total_training_steps == actor_training_steps`` (no longer actor + draft).
    - ``draft_training_steps = actor_training_steps // k`` counts *draft training
      events*, not steps.
    - The schedule period is ``k`` (see ``SerialTrainingScheduler.should_train_draft``),
      not the ``k + 1`` of the removed v1/v2 alternating-step design.

    Only two hard checks: ``actor_training_steps`` must be set and ``k`` must be
    >= 1. Divisibility (``actor_training_steps % k``) only warns: a remainder just
    means the final partial cycle trains the draft one time fewer, which is not a
    correctness problem.

    Args:
        config: Hydra config object.

    Raises:
        ValueError: ``actor_training_steps`` missing, or ``k < 1``.
    """
    # Skip everything when draft training is off.
    eagle3_config = config.algorithm.get('eagle3', {})
    if not eagle3_config.get('enable_train', False):
        return

    # 1. Read the parameters.
    actor_training_steps = config.trainer.get('actor_training_steps', None)
    k = eagle3_config.get('actor_steps_per_draft_step', 5)

    # 2. actor_training_steps is required.
    if actor_training_steps is None:
        raise ValueError(
            "[Serial Training] 'actor_training_steps' must be set when draft training is enabled.\n"
            "Example:\n"
            "trainer:\n"
            "  actor_training_steps: 100  # total steps; every step is an actor step\n"
            "algorithm:\n"
            "  eagle3:\n"
            "    enable_train: true\n"
            "    actor_steps_per_draft_step: 5  # k=5: train draft once every 5 steps"
        )

    # 3. k must be a positive integer (k<1 makes global_steps % k a division by zero
    #    or a condition that never fires).
    k = int(k)
    if k < 1:
        raise ValueError(
            f"[Serial Training] actor_steps_per_draft_step must be >= 1, got {k}."
        )

    # 4. Derived quantities: total == actor; draft_training_steps counts events.
    draft_training_steps = actor_training_steps // k
    total_training_steps = actor_training_steps

    # 5. Divisibility warns only -- a remainder costs one draft training event.
    if actor_training_steps % k != 0:
        logger.warning(
            "[Serial Training] actor_training_steps (%d) is not a multiple of k (%d): the "
            "final %d step(s) form a partial cycle with no draft training. This is not a "
            "correctness issue; adjust actor_training_steps to %d or %d to align cycles.",
            actor_training_steps,
            k,
            actor_training_steps % k,
            (actor_training_steps // k) * k,
            (actor_training_steps // k + 1) * k,
        )

    # 6. Report the validated config.
    logger.info("=" * 60)
    logger.info("[Serial Training] Configuration validated (before training):")
    logger.info(f"  actor_training_steps:       {actor_training_steps}")
    logger.info(f"  actor_steps_per_draft_step: {k}")
    logger.info(f"  draft_training_steps:       {draft_training_steps} (draft training events = actor // k)")
    logger.info(f"  total_training_steps:       {total_training_steps} (equals actor_training_steps)")
    logger.info(f"  training_ratio:             Actor:{actor_training_steps} / Draft:{draft_training_steps} = {k}:1")
    logger.info(f"  period (k):                 train draft once every {k} step(s)")
    logger.info("=" * 60)


def omega_conf_to_dataclass(config: DictConfig | dict, dataclass_type: Optional[type[Any]] = None) -> Any:
    """
    Convert an OmegaConf DictConfig to a dataclass.

    Args:
        config: The OmegaConf DictConfig or dict to convert.
        dataclass_type: The dataclass type to convert to. When dataclass_type is None,
            the DictConfig must contain _target_ to be instantiated via hydra.instantiate API.

    Returns:
        The dataclass instance.
    """
    # Got an empty config
    if not config:
        return dataclass_type if dataclass_type is None else dataclass_type()
    # Got an object
    if not isinstance(config, DictConfig | ListConfig | dict | list):
        return config

    if dataclass_type is None:
        assert "_target_" in config, (
            "When dataclass_type is not provided, config must contain _target_. "
            "See trainer/config/ppo_trainer.yaml algorithm section for an example. "
            f"Got config: {config}"
        )
        from hydra.utils import instantiate

        return instantiate(config, _convert_="partial")

    if not is_dataclass(dataclass_type):
        raise ValueError(f"{dataclass_type} must be a dataclass")
    cfg = OmegaConf.create(config)  # in case it's a dict
    # pop _target_ to avoid hydra instantiate error, as most dataclass do not have _target_
    # Updated (vermouth1992) We add _target_ to BaseConfig so that it is compatible.
    # Otherwise, this code path can't support recursive instantiation.
    # if "_target_" in cfg:
    #     cfg.pop("_target_")
    cfg_from_dataclass = OmegaConf.structured(dataclass_type)
    # let cfg override the existing vals in `cfg_from_dataclass`
    cfg_merged = OmegaConf.merge(cfg_from_dataclass, cfg)
    # now convert to `dataclass_type`
    config_object = OmegaConf.to_object(cfg_merged)
    return config_object


def update_dict_with_config(dictionary: dict, config: DictConfig):
    for key in dictionary:
        if hasattr(config, key):
            dictionary[key] = getattr(config, key)


def validate_config(
    config: DictConfig,
    use_reference_policy: bool,
    use_critic: bool,
) -> None:
    """Validate an OmegaConf DictConfig.

    Args:
        config (DictConfig): The OmegaConf DictConfig to validate.
        use_reference_policy (bool): is ref policy needed
        use_critic (bool): is critic needed
    """
    # === EAGLE3 draft-training validation, before any worker is initialized ===
    _validate_eagle3_serial_training_config(config)

    # number of GPUs total
    n_gpus = config.trainer.n_gpus_per_node * config.trainer.nnodes

    if not config.actor_rollout_ref.actor.use_dynamic_bsz:
        if config.actor_rollout_ref.actor.strategy == "megatron":
            model_parallel_size = (
                config.actor_rollout_ref.actor.megatron.tensor_model_parallel_size
                * config.actor_rollout_ref.actor.megatron.pipeline_model_parallel_size
            )
            assert (
                n_gpus % (model_parallel_size * config.actor_rollout_ref.actor.megatron.context_parallel_size) == 0
            ), (
                f"n_gpus ({n_gpus}) must be divisible by model_parallel_size ({model_parallel_size}) times "
                f"context_parallel_size ({config.actor_rollout_ref.actor.megatron.context_parallel_size})"
            )
            megatron_dp = n_gpus // (
                model_parallel_size * config.actor_rollout_ref.actor.megatron.context_parallel_size
            )
            minimal_bsz = megatron_dp * config.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu
        else:
            minimal_bsz = n_gpus

        # 1. Check total batch size for data correctness
        real_train_batch_size = config.data.train_batch_size * config.actor_rollout_ref.rollout.n
        assert real_train_batch_size % minimal_bsz == 0, (
            f"real_train_batch_size ({real_train_batch_size}) must be divisible by minimal possible batch size "
            f"({minimal_bsz})"
        )

    # A helper function to check "micro_batch_size" vs "micro_batch_size_per_gpu"
    # We throw an error if the user sets both. The new convention is "..._micro_batch_size_per_gpu".
    def check_mutually_exclusive(mbs, mbs_per_gpu, name: str):
        """Validate mutually exclusive micro batch size configuration options.

        Ensures that users don't set both deprecated micro_batch_size and
        the new micro_batch_size_per_gpu parameters simultaneously.

        Args:
            mbs: Deprecated micro batch size parameter value.
            mbs_per_gpu: New micro batch size per GPU parameter value.
            name (str): Configuration section name for error messages.

        Raises:
            ValueError: If both parameters are set or neither is set.
        """
        settings = {
            "actor_rollout_ref.ref": "log_prob_micro_batch_size",
            "actor_rollout_ref.rollout": "log_prob_micro_batch_size",
        }

        if name in settings:
            param = settings[name]
            param_per_gpu = f"{param}_per_gpu"

            if mbs is None and mbs_per_gpu is None:
                raise ValueError(f"[{name}] Please set at least one of '{name}.{param}' or '{name}.{param_per_gpu}'.")

            if mbs is not None and mbs_per_gpu is not None:
                raise ValueError(
                    f"[{name}] You have set both '{name}.{param}' AND '{name}.{param_per_gpu}'. Please remove "
                    f"'{name}.{param}' because only '*_{param_per_gpu}' is supported (the former is deprecated)."
                )

    # Actor validation done in ActorConfig.__post_init__ and validate()
    actor_config = omega_conf_to_dataclass(config.actor_rollout_ref.actor)
    actor_config.validate(n_gpus, config.data.train_batch_size, config.actor_rollout_ref.model)

    if not config.actor_rollout_ref.actor.use_dynamic_bsz:
        if use_reference_policy:
            # reference: log_prob_micro_batch_size vs. log_prob_micro_batch_size_per_gpu
            check_mutually_exclusive(
                config.actor_rollout_ref.ref.log_prob_micro_batch_size,
                config.actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu,
                "actor_rollout_ref.ref",
            )

        #  The rollout section also has log_prob_micro_batch_size vs. log_prob_micro_batch_size_per_gpu
        check_mutually_exclusive(
            config.actor_rollout_ref.rollout.log_prob_micro_batch_size,
            config.actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu,
            "actor_rollout_ref.rollout",
        )

    if config.algorithm.get("use_kl_in_reward", False) and config.actor_rollout_ref.actor.use_kl_loss:
        print("NOTICE: You have both enabled in-reward kl and kl loss.")

    # critic
    if use_critic:
        critic_config = omega_conf_to_dataclass(config.critic)
        critic_config.validate(n_gpus, config.data.train_batch_size)

    if config.data.get("val_batch_size", None) is not None:
        print(
            "WARNING: val_batch_size is deprecated."
            + " Validation datasets are sent to inference engines as a whole batch,"
            + " which will schedule the memory themselves."
        )

    # check eval config
    if config.actor_rollout_ref.rollout.val_kwargs.do_sample:
        assert config.actor_rollout_ref.rollout.temperature > 0, (
            "validation gen temperature should be greater than 0 when enabling do_sample"
        )

    # check LoRA rank in vLLM
    lora_config = config.actor_rollout_ref.model.get("lora", {})
    lora_rank = lora_config.get("rank", 0)
    if lora_rank <= 0:
        lora_rank = config.actor_rollout_ref.model.get("lora_rank", 0)
    if lora_config.get("merge", False):
        lora_rank = 0
    if lora_rank > 0 and config.actor_rollout_ref.rollout.name == "vllm":
        from verl.workers.rollout.vllm_rollout.utils import get_vllm_max_lora_rank

        get_vllm_max_lora_rank(lora_rank)

    print("[validate_config] All configuration checks passed successfully!")
