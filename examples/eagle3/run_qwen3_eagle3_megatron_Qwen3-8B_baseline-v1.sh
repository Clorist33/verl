#!/usr/bin/env bash
# BASELINE V1 | Qwen3-8B | 纯 GRPO，无 EAGLE3 | Megatron | Ascend NPU
# ===========================================================================
# 本脚本是 run_qwen3_eagle3_megatron_Qwen3-8B_serial-training-v3.sh 的对照基线：
# 完全关闭 EAGLE3 —— 既不训练 draft，也不在 rollout 侧做投机解码。
#
# ---- 与 serial-training-v3 的差异 ----
#   ① DRAFT_ENABLE_TRAIN=False      -> Megatron 侧不构建 draft，不采集 hidden
#   ② EAGLE3_ENABLE_ROLLOUT=False   -> vLLM 不带 speculative_config，普通自回归解码
#   ③ ENABLE_SERIAL_TRAINING=False  -> 走 _step_once_parallel（原版 PPO 主干）
#   ④ 删掉全部 draft 专有参数（LR / 采集配额 / 内循环 / scheduler），留着只会误导
#   其余（模型、数据、batch、并行度、actor_lr、采样参数）与 v3 逐项一致，
#   这样两边的差异只有 EAGLE3 本身。
#
# ---- 三个开关为什么这么设 ----
#   Eagle3Config.enable 是从两个子开关**自动推导**的（workers/config/model.py:134）：
#       if self.enable_train or self.enable_rollout: self.enable = True
#   所以 enable_train=False + enable_rollout=False 会让 enable 自动为 False，
#   整条 eagle3 链路（draft 构建 / hidden capture / vLLM spec config）都不建立。
#   不需要、也没有单独的 eagle3.enable=False 可传。
#
#   ENABLE_SERIAL_TRAINING=False 严格说是冗余的 —— _is_serial_training_enabled
#   （trainer_base.py:665）已经会因 enable_train=False 回落到并行主干。这里显式
#   设 False 是为了让配置自解释，别人读脚本时不必去追那个回落逻辑。
#
# ---- 本基线用来回答什么 ----
#   EAGLE3 的净收益 = v3 的吞吐/接受率 − 本基线的吞吐
#   关注 perf/throughput、timing_s/step、timing_s/gen，以及 response 长度分布
#   （长度分布必须与 v3 接近，否则两边的 token 量不可比）。
#   本基线没有 rollout/acceptance_rate 等 spec 指标 —— 没有 draft 就没有接受率。
#
# Usage:
#   bash examples/eagle3/run_qwen3_eagle3_megatron_Qwen3-8B_baseline-v1.sh
#   # 覆盖示例（步数要与对照的 v3 轮次一致）：
#   ACTOR_TRAINING_STEPS=100 bash examples/eagle3/run_qwen3_eagle3_megatron_Qwen3-8B_baseline-v1.sh
# ===========================================================================
set -xeuo pipefail

# ===== 关键环境变量必须最先设置 =====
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

# ============================================
# Ray 集群预检查和启动
# ============================================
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

# ===== 路径 =====
# DRAFT_PATH 仍需给一个合法路径：Eagle3Config.__post_init__ 在 enable_rollout=True
# 时会校验它非空（model.py:137-139）。本基线 enable_rollout=False，该校验不触发，
# 但保留变量便于与 v3 对照阅读。draft 权重不会被加载。
POLICY_PATH=${POLICY_PATH:-/home/weight/Qwen3-8B}
DRAFT_PATH=${DRAFT_PATH:-/home/weight/qwen3_8b_eagle3}

# ===== 硬件（Qwen3-8B Dense: 16 卡, TP4 x DP4）=====
NNODES=${NNODES:-1}
NPUS_PER_NODE=${NPUS_PER_NODE:-16}

# ===== EAGLE3 全关（本基线的核心）=====
# 两个子开关都为 False -> Eagle3Config.enable 自动推导为 False
DRAFT_ENABLE_TRAIN=${DRAFT_ENABLE_TRAIN:-False}
EAGLE3_ENABLE_ROLLOUT=${EAGLE3_ENABLE_ROLLOUT:-False}
# 冗余但自解释：enable_train=False 时 trainer 已会回落到并行主干
ENABLE_SERIAL_TRAINING=${ENABLE_SERIAL_TRAINING:-False}

# ===== 训练步数 =====
# 与 v3 保持同一口径：v3 下 total == actor，这里没有 draft 步，两者天然相同。
# 对照实验时必须与 v3 轮次用同一个值。
ACTOR_TRAINING_STEPS=${ACTOR_TRAINING_STEPS:-100}

# ===== 数据 / batch / 调度（与 v3 逐项一致）=====
TRAIN_FILE=${TRAIN_FILE:-/home/t00972278/dataset/dapo-math-17k/dapo-math-17k.parquet}
VAL_FILE=${VAL_FILE:-/home/t00972278/dataset/dapo-math-17k/test.parquet}

# 采样顺序：与 v3 用同一 seed，两边才吃到同一批 prompt（否则数据不可比）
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

# ===== 并行度（与 v3 一致）=====
train_tp=${TRAIN_TP:-4}
train_pp=1
train_cp=1
train_sp=${TRAIN_SP:-True}
train_ep=1
train_etp=1
gen_tp=${GEN_TP:-1}

project_name=${PROJECT_NAME:-verl_eagle3}
experiment_name=${EXPERIMENT_NAME:-qwen3_8b_baseline_v1}
CKPTS_DIR=${CKPTS_DIR:-"/home/t00972278/verl/ckpts/${project_name}/${experiment_name}"}

# ===== profiling =====
PROFILE_STEPS=${PROFILE_STEPS:-[2]}
PROFILE_ROLLOUT=${PROFILE_ROLLOUT:-False}
PROFILE_ACTOR=${PROFILE_ACTOR:-False}
PROFILE_SAVE_PATH=${PROFILE_SAVE_PATH:-/home/t00972278/desk/eagle3_train/eagle3_result/profile_baseline/with-stack/gen-tp1-only}

# ===== 指标持久化 =====
export VERL_FILE_LOGGER_ROOT="/home/t00972278/desk/eagle3_train/eagle3_result/logs/metrics"
export TENSORBOARD_DIR="/home/t00972278/desk/eagle3_train/eagle3_result/logs/tb/${experiment_name}"
TRAINER_LOGGER='["console","file","tensorboard"]'

# ===== 参数配置记录 =====
RUN_CONFIG_DIR="/home/t00972278/desk/eagle3_train/eagle3_result/run_configs"
mkdir -p "${RUN_CONFIG_DIR}"
RUN_TAG="$(date +%Y%m%d_%H%M%S)"
RUN_CONFIG_FILE="${RUN_CONFIG_DIR}/${experiment_name}_${RUN_TAG}.txt"
{
    echo "==== BASELINE V1 run config | ${RUN_TAG} (无 EAGLE3) ===="
    echo "git_branch  : $(git -C /home/t00972278/verl branch --show-current)"
    echo "git_commit  : $(git -C /home/t00972278/verl rev-parse --short HEAD)"
    echo "policy      : ${POLICY_PATH}"
    echo "eagle3      : enable_train=${DRAFT_ENABLE_TRAIN} enable_rollout=${EAGLE3_ENABLE_ROLLOUT} serial=${ENABLE_SERIAL_TRAINING}  (全关)"
    echo "batch       : train_bsz=${train_prompt_bsz} mini=${train_prompt_mini_bsz} actor_micro=${ACTOR_PPO_MICRO_BATCH_SIZE_PER_GPU}"
    echo "seq         : prompt<=${max_prompt_length} response<=${max_response_length}"
    echo "rollout     : n=${n_resp_per_prompt} gen_tp=${gen_tp}  (无投机解码)"
    echo "parallel    : tp=${train_tp} pp=${train_pp} cp=${train_cp} sp=${train_sp} (16 cards -> dp=$((16 / train_tp)))"
    echo "actor_lr    : ${actor_lr}"
    echo "steps       : total=${total_training_steps} save_freq=${save_freq} epochs=${total_epochs}"
    echo "data        : ${TRAIN_FILE}"
    echo "sampler     : shuffle=${DATA_SHUFFLE} seed=${DATA_SEED}"
    echo "metrics     : ${VERL_FILE_LOGGER_ROOT}/${project_name}/${experiment_name}.jsonl"
    echo "tensorboard : ${TENSORBOARD_DIR}"
} | tee "${RUN_CONFIG_FILE}"

########################### parameter arrays ###########################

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

# EAGLE3 相关只保留三个开关 + draft_model_path。
# draft_optim_* / draft_collect_* / draft_lr_* 全部省略：enable_train=False 时
# setup_eagle3_training 直接 early-return，这些字段不会被读到，写进来只会让人
# 误以为 baseline 也在训 draft。
MODEL=(
    actor_rollout_ref.model.path="${POLICY_PATH}"
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.trust_remote_code=True
    actor_rollout_ref.model.eagle3.enable_train=${DRAFT_ENABLE_TRAIN}
    actor_rollout_ref.model.eagle3.enable_rollout=${EAGLE3_ENABLE_ROLLOUT}
    actor_rollout_ref.model.eagle3.draft_model_path="${DRAFT_PATH}"
)

ALGORITHM=(
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False
    algorithm.kl_ctrl.kl_coef=0.0
    +algorithm.eagle3.enable_serial_training=${ENABLE_SERIAL_TRAINING}
)

# draft_* 的 ++ 覆盖全部去掉（v3 里那批 draft_steps_per_trigger /
# draft_collect_* 等）：它们只被 v3 的延后训练路径读，本基线不走那条路。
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
)

# 采样参数与 v3 逐项一致（temperature/top_p/top_k/max_num_seqs/batched_tokens），
# 否则生成分布不同，吞吐对比会掺入采样差异。
# 没有 num_speculative_tokens：enable_rollout=False 时 vLLM 不带 speculative_config
# （vllm_async_server.py:401 的分支不进入），走普通自回归解码。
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

# 没有 +trainer.actor_training_steps：那是 v3 串行调度用的，
# ENABLE_SERIAL_TRAINING=False 时 _initialize_serial_training_config 不执行。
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
