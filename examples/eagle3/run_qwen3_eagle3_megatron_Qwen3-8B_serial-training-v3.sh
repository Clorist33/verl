#!/usr/bin/env bash
# Train the actor every step; collect features and train EAGLE3 every k steps.
# Usage: bash examples/eagle3/run_qwen3_eagle3_megatron_Qwen3-8B_serial-training-v3.sh
# Override ACTOR_TRAINING_STEPS and ACTOR_STEPS_PER_DRAFT_STEP as needed.
set -xeuo pipefail

# Runtime and Ray settings.
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}
export HCCL_CONNECT_TIMEOUT=1500
export HCCL_HOST_SOCKET_PORT_RANGE=60000-60500
export HCCL_NPU_SOCKET_PORT_RANGE=61000-62000
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
export TASK_QUEUE_ENABLE=1
export CUDA_DEVICE_MAX_CONNECTIONS=1
export DISABLE_L2_CACHE=1
export HCCL_OP_EXPANSION_MODE=${HCCL_OP_EXPANSION_MODE:-AIV}
export VLLM_USE_V1=1
export VLLM_LOGGING_LEVEL=INFO

RAY_RUNNING=false
if ray status >/dev/null 2>&1; then
    CURRENT_GPUS=$(python3 -c "import ray; ray.init(address='auto'); g=ray.cluster_resources().get('GPU',0); ray.shutdown(); print(g)" 2>/dev/null || echo "0")
    if [ "$CURRENT_GPUS" = "16.0" ]; then
        echo "OK: Ray cluster already running with 16 GPUs"
        RAY_RUNNING=true
    else
        echo "Ray cluster has $CURRENT_GPUS GPUs (expected 16); restarting..."
        ray stop --force 2>/dev/null || true
        sleep 3
    fi
fi
if [ "$RAY_RUNNING" = false ]; then
    ray start --head --num-gpus=16 --resources='{"NPU": 16}'
    sleep 2
fi

# Model and experiment settings.
POLICY_PATH=${POLICY_PATH:-/home/weight/Qwen3-8B}
DRAFT_PATH=${DRAFT_PATH:-/home/weight/qwen3_8b_eagle3}

NNODES=${NNODES:-1}
NPUS_PER_NODE=${NPUS_PER_NODE:-16}

DRAFT_ENABLE_TRAIN=${DRAFT_ENABLE_TRAIN:-True}
EAGLE3_ENABLE_ROLLOUT=${EAGLE3_ENABLE_ROLLOUT:-True}
TTT_LENGTH=${TTT_LENGTH:-1}

ACTOR_TRAINING_STEPS=${ACTOR_TRAINING_STEPS:-100}
ACTOR_STEPS_PER_DRAFT_STEP=${ACTOR_STEPS_PER_DRAFT_STEP:-1}

DRAFT_TP=${DRAFT_TP:-1}
DRAFT_LR=${DRAFT_LR:-1e-5}
LOSS_WEIGHT=${LOSS_WEIGHT:-1.0}
NUM_SPEC_TOKENS=${NUM_SPEC_TOKENS:-3}
ENABLE_VOCAB_COMPRESSION=${ENABLE_VOCAB_COMPRESSION:-True}
DRAFT_VOCAB_SIZE=${DRAFT_VOCAB_SIZE:-32000}
VOCAB_MAPPING_PATH=${VOCAB_MAPPING_PATH:-""}

DRAFT_PPO_MICRO_BATCH_SIZE_PER_GPU=${DRAFT_PPO_MICRO_BATCH_SIZE_PER_GPU:-8}
DRAFT_STEPS_PER_TRIGGER=${DRAFT_STEPS_PER_TRIGGER:-16}
DRAFT_TRAIN_BATCH_SIZE_PER_GPU=${DRAFT_TRAIN_BATCH_SIZE_PER_GPU:-4}

#         DRAFT_COLLECT_MAX_TOKENS=${DRAFT_COLLECT_MAX_TOKENS:-16384}
DRAFT_COLLECT_MAX_SAMPLES=${DRAFT_COLLECT_MAX_SAMPLES:-64}
DRAFT_COLLECT_MAX_TOKENS=${DRAFT_COLLECT_MAX_TOKENS:-32832}

DRAFT_COLLECT_WINDOW_ROWS=${DRAFT_COLLECT_WINDOW_ROWS:-512}
DRAFT_COLLECT_WINDOW_MODE=${DRAFT_COLLECT_WINDOW_MODE:-random}
DRAFT_COLLECT_SAMPLE_RATE=${DRAFT_COLLECT_SAMPLE_RATE:-1.0}

DRAFT_LR_SCHEDULER_TYPE=${DRAFT_LR_SCHEDULER_TYPE:-constant}
DRAFT_LR_WARMUP_STEPS=${DRAFT_LR_WARMUP_STEPS:-0}
DRAFT_LR_DECAY_STEPS=${DRAFT_LR_DECAY_STEPS:-60}
DRAFT_LR_MIN_RATIO=${DRAFT_LR_MIN_RATIO:-0.0}

# Data and batch settings.
TRAIN_FILE=${TRAIN_FILE:-/home/t00972278/dataset/dapo-math-17k/dapo-math-17k.parquet}
VAL_FILE=${VAL_FILE:-/home/t00972278/dataset/dapo-math-17k/test.parquet}

DATA_SHUFFLE=${DATA_SHUFFLE:-True}
DATA_SEED=${DATA_SEED:-1234}
max_prompt_length=${MAX_PROMPT_LENGTH:-512}
max_response_length=${MAX_RESPONSE_LENGTH:-8192}

train_prompt_bsz=${TRAIN_BATCH_SIZE:-32}
train_prompt_mini_bsz=${PPO_MINI_BATCH_SIZE:-8}
ACTOR_PPO_MICRO_BATCH_SIZE_PER_GPU=${ACTOR_PPO_MICRO_BATCH_SIZE_PER_GPU:-8}

n_resp_per_prompt=${ROLLOUT_N:-8}
actor_lr=${ACTOR_LR:-1e-6}
total_epochs=${TOTAL_EPOCHS:-1}
total_training_steps=${TOTAL_TRAINING_STEPS:-${ACTOR_TRAINING_STEPS}}
save_freq=${SAVE_FREQ:--1}
test_freq=${TEST_FREQ:--1}
ppo_max_token_len=$((max_prompt_length + max_response_length))

# Parallel settings.
train_tp=${TRAIN_TP:-4}
train_pp=1
train_cp=1
train_sp=${TRAIN_SP:-True}
train_ep=1
train_etp=1
gen_tp=${GEN_TP:-1}

project_name=${PROJECT_NAME:-verl_eagle3}
experiment_name=${EXPERIMENT_NAME:-qwen3_8b_eagle3_serial_v3}
CKPTS_DIR=${CKPTS_DIR:-"/home/t00972278/verl/ckpts/${project_name}/${experiment_name}"}

PROFILE_STEPS=${PROFILE_STEPS:-[2]}
PROFILE_ROLLOUT=${PROFILE_ROLLOUT:-False}
PROFILE_ACTOR=${PROFILE_ACTOR:-False}
PROFILE_SAVE_PATH=${PROFILE_SAVE_PATH:-/home/t00972278/desk/eagle3_train/eagle3_result/profile_eagle3/with-stack/gen-tp1-only}

export VERL_FILE_LOGGER_ROOT="/home/t00972278/desk/eagle3_train/eagle3_result/logs/metrics"
export TENSORBOARD_DIR="/home/t00972278/desk/eagle3_train/eagle3_result/logs/tb/${experiment_name}"
TRAINER_LOGGER='["console","file","tensorboard"]'

# Run metadata.
RUN_CONFIG_DIR="/home/t00972278/desk/eagle3_train/eagle3_result/run_configs"
mkdir -p "${RUN_CONFIG_DIR}"
RUN_TAG="$(date +%Y%m%d_%H%M%S)"
RUN_CONFIG_FILE="${RUN_CONFIG_DIR}/${experiment_name}_${RUN_TAG}.txt"
{
    echo "==== EAGLE3 serial-v3 run config | ${RUN_TAG} ===="
    echo "git_branch  : $(git -C /home/t00972278/verl branch --show-current)"
    echo "git_commit  : $(git -C /home/t00972278/verl rev-parse --short HEAD)"
    echo "policy      : ${POLICY_PATH}"
    echo "draft       : ${DRAFT_PATH}"
    echo "serial      : actor_steps=${ACTOR_TRAINING_STEPS} k=${ACTOR_STEPS_PER_DRAFT_STEP}"
    echo "collect     : max_samples/rank=${DRAFT_COLLECT_MAX_SAMPLES} max_tokens/rank=${DRAFT_COLLECT_MAX_TOKENS}"
    echo "collect     : window=${DRAFT_COLLECT_WINDOW_ROWS}(+1) mode=${DRAFT_COLLECT_WINDOW_MODE} rate=${DRAFT_COLLECT_SAMPLE_RATE} min_response_rows=$((DRAFT_COLLECT_WINDOW_ROWS + 1))"
    echo "draft       : tp=${DRAFT_TP} lr=${DRAFT_LR} deferred_chunk=${DRAFT_PPO_MICRO_BATCH_SIZE_PER_GPU} ttt=${TTT_LENGTH}"
    echo "draft_inner : steps_per_trigger=${DRAFT_STEPS_PER_TRIGGER} batch_per_gpu=${DRAFT_TRAIN_BATCH_SIZE_PER_GPU}"
    echo "draft_inner : total_updates=${ACTOR_TRAINING_STEPS}/${ACTOR_STEPS_PER_DRAFT_STEP}x${DRAFT_STEPS_PER_TRIGGER}"
    echo "draft_sched : type=${DRAFT_LR_SCHEDULER_TYPE} warmup=${DRAFT_LR_WARMUP_STEPS} decay=${DRAFT_LR_DECAY_STEPS} min_ratio=${DRAFT_LR_MIN_RATIO}"
    echo "vocab       : compression=${ENABLE_VOCAB_COMPRESSION} draft_vocab=${DRAFT_VOCAB_SIZE}"
    echo "rollout     : spec_decode=${EAGLE3_ENABLE_ROLLOUT} num_spec_tokens=${NUM_SPEC_TOKENS} n=${n_resp_per_prompt} gen_tp=${gen_tp}"
    echo "batch       : train_bsz=${train_prompt_bsz} mini=${train_prompt_mini_bsz} actor_micro=${ACTOR_PPO_MICRO_BATCH_SIZE_PER_GPU}"
    echo "seq         : prompt<=${max_prompt_length} response<=${max_response_length}"
    echo "parallel    : tp=${train_tp} pp=${train_pp} cp=${train_cp} sp=${train_sp} (16 cards -> dp=$((16 / train_tp)))"
    echo "actor_lr    : ${actor_lr}"
    echo "steps       : total=${total_training_steps} save_freq=${save_freq} epochs=${total_epochs}"
    echo "data        : ${TRAIN_FILE}"
    echo "sampler     : shuffle=${DATA_SHUFFLE} seed=${DATA_SEED}"
    echo "metrics     : ${VERL_FILE_LOGGER_ROOT}/${project_name}/${experiment_name}.jsonl"
    echo "tensorboard : ${TENSORBOARD_DIR}"
} | tee "${RUN_CONFIG_FILE}"

########################### parameter arrays ###########################

# Hydra overrides.
DATA=(
    data.train_files="['$TRAIN_FILE']"
    data.val_files="['$VAL_FILE']"
    data.prompt_key=prompt
    data.train_batch_size=${train_prompt_bsz}
    data.max_prompt_length=${max_prompt_length}
    data.max_response_length=${max_response_length}
    data.filter_overlong_prompts=False
    data.truncation='left'
    data.trust_remote_code=True
    data.shuffle=${DATA_SHUFFLE}
    data.seed=${DATA_SEED}
)

MODEL=(
    actor_rollout_ref.model.path="${POLICY_PATH}"
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.trust_remote_code=True
    actor_rollout_ref.model.eagle3.enable_train=${DRAFT_ENABLE_TRAIN}
    actor_rollout_ref.model.eagle3.enable_rollout=${EAGLE3_ENABLE_ROLLOUT}
    actor_rollout_ref.model.eagle3.draft_model_path="${DRAFT_PATH}"
    actor_rollout_ref.model.eagle3.loss_weight=${LOSS_WEIGHT}
    actor_rollout_ref.model.eagle3.capture_layer_ids=[]
    actor_rollout_ref.model.eagle3.method=eagle3
    actor_rollout_ref.model.eagle3.num_speculative_tokens=${NUM_SPEC_TOKENS}
    actor_rollout_ref.model.eagle3.draft_optim_lr=${DRAFT_LR}
    actor_rollout_ref.model.eagle3.draft_optim_weight_decay=0.01
    actor_rollout_ref.model.eagle3.draft_optim_clip_grad=1.0
    actor_rollout_ref.model.eagle3.draft_optim_offload=${DRAFT_OPTIM_OFFLOAD:-False}
    actor_rollout_ref.model.eagle3.draft_forward_checkpoint=${DRAFT_FWD_CKPT:-True}
    actor_rollout_ref.model.eagle3.draft_lr_scheduler_type=${DRAFT_LR_SCHEDULER_TYPE}
    actor_rollout_ref.model.eagle3.draft_lr_warmup_steps=${DRAFT_LR_WARMUP_STEPS}
    actor_rollout_ref.model.eagle3.draft_lr_decay_steps=${DRAFT_LR_DECAY_STEPS}
    actor_rollout_ref.model.eagle3.draft_lr_min_ratio=${DRAFT_LR_MIN_RATIO}
    actor_rollout_ref.model.eagle3.enable_vocab_compression=${ENABLE_VOCAB_COMPRESSION}
    actor_rollout_ref.model.eagle3.draft_vocab_size=${DRAFT_VOCAB_SIZE}
    actor_rollout_ref.model.eagle3.vocab_mapping_path="${VOCAB_MAPPING_PATH}"
    actor_rollout_ref.model.eagle3.backend=megatron
    actor_rollout_ref.model.eagle3.ttt_length=${TTT_LENGTH}
    actor_rollout_ref.model.eagle3.draft_pipeline_stage=last
    actor_rollout_ref.model.eagle3.allow_pp_gt_1=False
    actor_rollout_ref.model.eagle3.draft_tensor_parallel_size=${DRAFT_TP}
)

ALGORITHM=(
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False
    algorithm.kl_ctrl.kl_coef=0.0
    +algorithm.eagle3.actor_steps_per_draft_step=${ACTOR_STEPS_PER_DRAFT_STEP}
)

ACTOR=(
    actor_rollout_ref.actor.use_torch_compile=False
    actor_rollout_ref.actor.use_dynamic_bsz=False
    actor_rollout_ref.actor.use_kl_loss=True
    actor_rollout_ref.actor.kl_loss_coef=0.001
    actor_rollout_ref.actor.entropy_coeff=0
    actor_rollout_ref.actor.ppo_epochs=1
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${ppo_max_token_len}
    actor_rollout_ref.actor.ppo_mini_batch_size=${train_prompt_mini_bsz}
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${ACTOR_PPO_MICRO_BATCH_SIZE_PER_GPU}
    ++actor_rollout_ref.actor.draft_ppo_micro_batch_size_per_gpu=${DRAFT_PPO_MICRO_BATCH_SIZE_PER_GPU}
    ++actor_rollout_ref.actor.draft_steps_per_trigger=${DRAFT_STEPS_PER_TRIGGER}
    ++actor_rollout_ref.actor.draft_train_batch_size_per_gpu=${DRAFT_TRAIN_BATCH_SIZE_PER_GPU}
    ++actor_rollout_ref.actor.draft_collect_max_samples_per_replica=${DRAFT_COLLECT_MAX_SAMPLES}
    ++actor_rollout_ref.actor.draft_collect_max_tokens_per_replica=${DRAFT_COLLECT_MAX_TOKENS}
    ++actor_rollout_ref.actor.draft_collect_window_train_rows=${DRAFT_COLLECT_WINDOW_ROWS}
    ++actor_rollout_ref.actor.draft_collect_window_mode=${DRAFT_COLLECT_WINDOW_MODE}
    ++actor_rollout_ref.actor.draft_collect_sample_rate=${DRAFT_COLLECT_SAMPLE_RATE}
    actor_rollout_ref.actor.optim.lr=${actor_lr}
    actor_rollout_ref.actor.megatron.tensor_model_parallel_size=${train_tp}
    actor_rollout_ref.actor.megatron.pipeline_model_parallel_size=${train_pp}
    actor_rollout_ref.actor.megatron.context_parallel_size=${train_cp}
    actor_rollout_ref.actor.megatron.sequence_parallel=${train_sp}
    actor_rollout_ref.actor.megatron.expert_model_parallel_size=${train_ep}
    actor_rollout_ref.actor.megatron.expert_tensor_parallel_size=${train_etp}
    actor_rollout_ref.actor.megatron.param_offload=True
    actor_rollout_ref.actor.megatron.grad_offload=True
    actor_rollout_ref.actor.megatron.optimizer_offload=True
    actor_rollout_ref.actor.megatron.use_mbridge=True
    actor_rollout_ref.actor.megatron.vanilla_mbridge=True
    +actor_rollout_ref.actor.megatron.override_transformer_config.recompute_method=uniform
    +actor_rollout_ref.actor.megatron.override_transformer_config.recompute_granularity=full
    +actor_rollout_ref.actor.megatron.override_transformer_config.recompute_num_layers=1
    actor_rollout_ref.actor.profiler.enable=${PROFILE_ACTOR}
    actor_rollout_ref.actor.profiler.all_ranks=False
    actor_rollout_ref.actor.profiler.ranks="[0]"
    actor_rollout_ref.actor.profiler.tool_config.npu.discrete=True
    actor_rollout_ref.actor.profiler.tool_config.npu.contents="['npu','cpu']"
    actor_rollout_ref.actor.profiler.tool_config.npu.level=level1
    actor_rollout_ref.actor.profiler.tool_config.npu.analysis=True
    # actor_rollout_ref.actor.megatron_config.full_determinism=true
)

REF=(
    actor_rollout_ref.ref.use_torch_compile=False
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=False
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${ppo_max_token_len}
    actor_rollout_ref.ref.megatron.tensor_model_parallel_size=${train_tp}
    actor_rollout_ref.ref.megatron.pipeline_model_parallel_size=${train_pp}
    actor_rollout_ref.ref.megatron.context_parallel_size=${train_cp}
    actor_rollout_ref.ref.megatron.sequence_parallel=${train_sp}
    actor_rollout_ref.ref.megatron.expert_model_parallel_size=${train_ep}
    actor_rollout_ref.ref.megatron.expert_tensor_parallel_size=${train_etp}
    actor_rollout_ref.ref.megatron.param_offload=True
    actor_rollout_ref.ref.megatron.use_mbridge=True
    actor_rollout_ref.ref.megatron.vanilla_mbridge=True
    # actor_rollout_ref.ref.megatron_config.full_determinism=true
)

ROLLOUT=(
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.n=${n_resp_per_prompt}
    actor_rollout_ref.rollout.temperature=1.0
    actor_rollout_ref.rollout.top_p=1.0
    actor_rollout_ref.rollout.top_k=-1
    actor_rollout_ref.rollout.gpu_memory_utilization=0.7
    actor_rollout_ref.rollout.tensor_model_parallel_size=${gen_tp}
    actor_rollout_ref.rollout.enforce_eager=${ENFORCE_EAGER:-False}
    actor_rollout_ref.rollout.enable_chunked_prefill=True
    # +actor_rollout_ref.rollout.engine_kwargs.vllm.speculative_config.draft_sample_method=${DRAFT_SAMPLE_METHOD:-greedy}
    # +actor_rollout_ref.rollout.engine_kwargs.vllm.async_scheduling=${ASYNC_SCHEDULING:-True}
    # actor_rollout_ref.rollout.full_determinism=true
    # actor_rollout_ref.rollout.seed=42

    actor_rollout_ref.rollout.max_num_batched_tokens=8192
    actor_rollout_ref.rollout.max_num_seqs=16
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=False
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${ppo_max_token_len}
    actor_rollout_ref.rollout.val_kwargs.n=1
    actor_rollout_ref.rollout.val_kwargs.do_sample=True
    actor_rollout_ref.rollout.val_kwargs.temperature=1.0
    actor_rollout_ref.rollout.profiler.enable=${PROFILE_ROLLOUT}
    actor_rollout_ref.rollout.profiler.all_ranks=False
    actor_rollout_ref.rollout.profiler.ranks="[0]"
    actor_rollout_ref.rollout.profiler.tool_config.npu.discrete=True
    actor_rollout_ref.rollout.profiler.tool_config.npu.contents="['npu','cpu','stack']"
    actor_rollout_ref.rollout.profiler.tool_config.npu.profile_token_start=30
    actor_rollout_ref.rollout.profiler.tool_config.npu.profile_token_end=60
)

TRAINER=(
    trainer.logger="${TRAINER_LOGGER}"
    trainer.project_name="${project_name}"
    trainer.experiment_name="${experiment_name}"
    trainer.nnodes="${NNODES}"
    trainer.n_gpus_per_node="${NPUS_PER_NODE}"
    trainer.device='npu'
    trainer.val_before_train=False
    trainer.total_epochs=${total_epochs}
    trainer.total_training_steps=${total_training_steps}
    +trainer.actor_training_steps=${ACTOR_TRAINING_STEPS}
    trainer.save_freq=${save_freq}
    trainer.test_freq=${test_freq}
    trainer.default_local_dir="${CKPTS_DIR}"
)

PROFILER=(
    global_profiler.tool=npu
    global_profiler.steps="${PROFILE_STEPS}"
    global_profiler.save_path="${PROFILE_SAVE_PATH}"
)

########################### launch ###########################
python3 -m verl.trainer.main_ppo \
    --config-path=config \
    --config-name='ppo_megatron_trainer.yaml' \
    "${DATA[@]}" \
    "${MODEL[@]}" \
    "${ALGORITHM[@]}" \
    "${ACTOR[@]}" \
    "${REF[@]}" \
    "${ROLLOUT[@]}" \
    "${TRAINER[@]}" \
    "${PROFILER[@]}" \
    "$@"
