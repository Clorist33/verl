#!/usr/bin/env bash
# BASELINE V2 | Qwen3-8B | EAGLE3 只推理不训练 | Megatron | Ascend NPU
# ===========================================================================
# 三个基线/实验的关系（其余配置三者逐项一致，便于两两对照）：
#
#   baseline-v1 : eagle3 全关          —— 纯 GRPO，普通自回归解码
#   baseline-v2 : 只开推理，不训 draft —— 本脚本
#   serial-v3   : 推理 + 训 draft      —— run_..._serial-training-v3.sh
#
# 这样能把 EAGLE3 的两部分收益拆开：
#   v2 − v1 = 投机解码本身的收益（用磁盘上那份未训练的 draft）
#   v3 − v2 = draft 在线训练带来的增量
#
# ---- 与 baseline-v1 的唯一差异 ----
#   EAGLE3_ENABLE_ROLLOUT: False → True
#   随之必须补两个字段（Eagle3Config.__post_init__ 会校验，缺了直接报错）：
#     draft_model_path       非空          （model.py:139）
#     num_speculative_tokens > 0           （model.py:144）
#   vLLM 侧只消费这两个 + 写死的 method="eagle3"
#   （build_eagle3_speculative_config，vllm_rollout/utils.py:821-829）。
#
# ---- draft 训练相关参数为什么仍然全部省略 ----
#   enable_train=False 时 engine.initialize 的 `if _e3.enable_train` 不成立
#   （transformer_impl.py:465），setup_eagle3_training 压根不被调用；即便调用，
#   它自己第一行也 early-return（engine_support.py: "EARLY RETURN (enable_train falsy)"）。
#   所以 draft_optim_* / draft_collect_* / draft_lr_* / ttt_length / loss_weight
#   全部不会被读到 —— 写进来只会让人误以为 baseline 也在训 draft。
#
# ---- 本基线的 draft 权重从哪来 ----
#   vLLM 自己从 DRAFT_PATH 加载磁盘上那份**未经训练**的 draft，全程不变。
#   Megatron 侧不构建 draft，不采集 hidden，不导出权重 —— 所以推理侧的
#   draft 权重从头到尾就是 ckpt 原样。
#   注意 embed_tokens：draft ckpt 本身不含它（实测 pytorch_model.bin 只有 15 个键），
#   vLLM 初始化时会把 drafter 的 embedding 指向 target 的对象
#   （llm_base_proposer.py:556 的引用赋值），所以它仍会随 actor 更新而变。
#   这一条 v2 和 v3 相同，不是两者的差异来源。
#
# ---- 本基线该看什么 ----
#   有 rollout/acceptance_rate 和 rollout/mean_acceptance_length —— 有 draft 就有接受率，
#   但它们应该**基本持平**（draft 不训练，只随 policy 漂移小幅波动）。
#   实测参考：未训练时 38.4% → 43.4%，是 policy 变化带来的自然漂移，不是学习。
#   吞吐看 perf/throughput 和 timing_per_token_ms/gen
#   （不要用 timing_s/gen —— V1 里它含 replay_buffer.sample + sleep_replicas，
#    不是纯生成时间）。
#
# Usage:
#   bash examples/eagle3/run_qwen3_eagle3_megatron_Qwen3-8B_baseline-v2.sh
#   # 对照实验时步数要与 v1 / v3 一致：
#   ACTOR_TRAINING_STEPS=100 bash examples/eagle3/run_qwen3_eagle3_megatron_Qwen3-8B_baseline-v2.sh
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
# DRAFT_PATH 在本基线是**必需**的（不同于 v1）：enable_rollout=True 时
# Eagle3Config.__post_init__ 会校验它非空，且 vLLM 要用它加载 drafter。
POLICY_PATH=${POLICY_PATH:-/home/weight/Qwen3-8B}
DRAFT_PATH=${DRAFT_PATH:-/home/weight/qwen3_8b_eagle3}

# ===== 硬件（Qwen3-8B Dense: 16 卡, TP4 x DP4）=====
NNODES=${NNODES:-1}
NPUS_PER_NODE=${NPUS_PER_NODE:-16}

# ===== EAGLE3：只开推理（本基线的核心）=====
# enable_train=False  -> Megatron 侧不建 draft、不采 hidden、不导出权重
# enable_rollout=True -> vLLM 带 speculative_config，用磁盘上那份未训练的 draft
# 两个子开关只要有一个为 True，Eagle3Config.enable 就自动推导为 True
# （model.py:134-135），所以推理链路会正常建立。
DRAFT_ENABLE_TRAIN=${DRAFT_ENABLE_TRAIN:-False}
EAGLE3_ENABLE_ROLLOUT=${EAGLE3_ENABLE_ROLLOUT:-True}
# 冗余但自解释：enable_train=False 时 _is_serial_training_enabled 已会回落到并行主干
ENABLE_SERIAL_TRAINING=${ENABLE_SERIAL_TRAINING:-False}

# 投机解码的 token 数。enable_rollout=True 时必须 > 0（model.py:144 有校验）。
# 与 serial-v3 保持一致，否则 v2/v3 的接受率不可比（接受率上限是 num_spec_tokens）。
NUM_SPEC_TOKENS=${NUM_SPEC_TOKENS:-3}

# ===== 训练步数 =====
# 对照实验时必须与 v1 / v3 用同一个值
ACTOR_TRAINING_STEPS=${ACTOR_TRAINING_STEPS:-100}

# ===== 数据 / batch / 调度（与 v1、v3 逐项一致）=====
TRAIN_FILE=${TRAIN_FILE:-/home/t00972278/dataset/dapo-math-17k/dapo-math-17k.parquet}
VAL_FILE=${VAL_FILE:-/home/t00972278/dataset/dapo-math-17k/test.parquet}

# 采样顺序：三个脚本用同一 seed，才吃到同一批 prompt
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

# ===== 并行度（与 v1、v3 一致）=====
train_tp=${TRAIN_TP:-4}
train_pp=1
train_cp=1
train_sp=${TRAIN_SP:-True}
train_ep=1
train_etp=1
gen_tp=${GEN_TP:-1}

project_name=${PROJECT_NAME:-verl_eagle3}
experiment_name=${EXPERIMENT_NAME:-qwen3_8b_baseline_v2_rollout_only}
CKPTS_DIR=${CKPTS_DIR:-"/home/t00972278/verl/ckpts/${project_name}/${experiment_name}"}

# ===== profiling =====
PROFILE_STEPS=${PROFILE_STEPS:-[2]}
PROFILE_ROLLOUT=${PROFILE_ROLLOUT:-False}
PROFILE_ACTOR=${PROFILE_ACTOR:-False}
PROFILE_SAVE_PATH=${PROFILE_SAVE_PATH:-/home/t00972278/desk/eagle3_train/eagle3_result/profile_baseline_v2/with-stack/gen-tp1-only}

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
    echo "==== BASELINE V2 run config | ${RUN_TAG} (EAGLE3 只推理，不训 draft) ===="
    echo "git_branch  : $(git -C /home/t00972278/verl branch --show-current)"
    echo "git_commit  : $(git -C /home/t00972278/verl rev-parse --short HEAD)"
    echo "policy      : ${POLICY_PATH}"
    echo "draft       : ${DRAFT_PATH}  (磁盘原版，全程不变)"
    echo "eagle3      : enable_train=${DRAFT_ENABLE_TRAIN} enable_rollout=${EAGLE3_ENABLE_ROLLOUT} serial=${ENABLE_SERIAL_TRAINING}"
    echo "spec        : num_spec_tokens=${NUM_SPEC_TOKENS}  (接受长度上限 = ${NUM_SPEC_TOKENS}+1)"
    echo "batch       : train_bsz=${train_prompt_bsz} mini=${train_prompt_mini_bsz} actor_micro=${ACTOR_PPO_MICRO_BATCH_SIZE_PER_GPU}"
    echo "seq         : prompt<=${max_prompt_length} response<=${max_response_length}"
    echo "rollout     : n=${n_resp_per_prompt} gen_tp=${gen_tp}"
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

# 比 v1 多了 num_speculative_tokens 和 method（enable_rollout=True 的必需项）。
# 仍然没有 draft_optim_* / draft_collect_* / draft_lr_* / ttt_length / loss_weight
# / enable_vocab_compression / draft_vocab_size / use_megatron_draft 等 ——
# 那些只被训练路径读，enable_train=False 时 setup_eagle3_training 直接 early-return。
MODEL=(
    actor_rollout_ref.model.path="${POLICY_PATH}"
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.trust_remote_code=True
    actor_rollout_ref.model.eagle3.enable_train=${DRAFT_ENABLE_TRAIN}
    actor_rollout_ref.model.eagle3.enable_rollout=${EAGLE3_ENABLE_ROLLOUT}
    actor_rollout_ref.model.eagle3.draft_model_path="${DRAFT_PATH}"
    actor_rollout_ref.model.eagle3.method=eagle3
    actor_rollout_ref.model.eagle3.num_speculative_tokens=${NUM_SPEC_TOKENS}
)

ALGORITHM=(
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False
    algorithm.kl_ctrl.kl_coef=0.0
    +algorithm.eagle3.enable_serial_training=${ENABLE_SERIAL_TRAINING}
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

# 采样参数与 v1、v3 逐项一致，否则生成分布不同、吞吐与接受率都不可比。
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
