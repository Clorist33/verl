!/usr/bin/env bash
# EAGLE3 | Qwen3-8B | 纯 rollout 调试（standalone server）| vLLM | Ascend NPU
# ===========================================================================
# 由 cbx.sh 裁剪而来：屏蔽 actor/ref/critic/draft 训练等一切训练侧组件，
# 只起 vLLM standalone rollout server（verl.trainer.main_generation_server，
# 内部走 RolloutReplica.init_standalone()），从 parquet 读 prompt 批量生成，
# 结果写回 data.output_path 指定的 parquet。
#
# 与训练版的关键差异：
#   1. 入口从 main_ppo 换成 main_generation_server（默认 ppo_trainer 配置，
#      不组合 megatron section，所以 ACTOR/REF/ALGORITHM 数组整体删除——
#      传 megatron.* 键会直接 hydra 报错，且这些键在此入口下无人消费）。
#   2. eagle3 只保留 rollout 侧三个开关 + 两个参数；投机解码配置在
#      vllm_async_server.py:392 处由 model_config.eagle3.{enable,enable_rollout}
#      触发，build_eagle3_speculative_config 已强制 draft load_format=auto
#      （draft 权重从磁盘加载，见 utils.py:848 注释）。
#   3. 主模型权重：standalone 模式下 load_format=dummy 会被自动改成 auto
#      （vllm_async_server.py:177-179），这里仍显式写 auto 以防行为漂移。
#   4. main_generation_server.py:131 断言 temperature==0 时 n 必须为 1。
#   5. 数据集 prompt 列必须本身就是 chat messages 格式（dapo-math-17k 满足，
#      已验证 prompt 列为 [{'role': 'user', 'content': ...}]）。
#
# Usage:
#   bash examples/eagle3/cbx_rollout_only.sh
#   GEN_TP=4 MAX_RESPONSE_LENGTH=4096 bash examples/eagle3/cbx_rollout_only.sh
# ===========================================================================
set -xeuo pipefail

# ===== 关键环境变量必须最先设置 =====
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-12,13,14,15}
export HCCL_CONNECT_TIMEOUT=1500
export HCCL_HOST_SOCKET_PORT_RANGE=60000-60500
export HCCL_NPU_SOCKET_PORT_RANGE=61000-62000
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
export TASK_QUEUE_ENABLE=1
export CUDA_DEVICE_MAX_CONNECTIONS=1
export DISABLE_L2_CACHE=1
export HCCL_OP_EXPANSION_MODE=${HCCL_OP_EXPANSION_MODE:-AIV}
export VLLM_USE_V1=1
# 与训练 actor 环境对齐：训练入口 main_ppo 会给所有 ray actor 注入
# VLLM_DISABLE_COMPILE_CACHE=1（verl/trainer/constants_ppo.py:85），而
# vllm/envs.py use_aot_compile() 在 compile cache 关闭时默认不走 AOT。
# standalone 入口 main_generation_server 的 runtime_env 是硬编码的最小集，
# 不含这一项，导致 torch 2.10+ 下 AOT 默认开启、在 torch 2.10.0+cpu wheel 上
# profile_run 直接抛 "aot_compile is not supported"。这里显式补齐两个开关。
export VLLM_DISABLE_COMPILE_CACHE=${VLLM_DISABLE_COMPILE_CACHE:-1}
export VLLM_USE_AOT_COMPILE=${VLLM_USE_AOT_COMPILE:-0}

# ============================================
# Ray 集群预检查和启动
# ============================================
NNODES=${NNODES:-1}
NPUS_PER_NODE=${NPUS_PER_NODE:-4}
EXPECTED_GPUS="${NPUS_PER_NODE}.0"

RAY_RUNNING=false
if ray status >/dev/null 2>&1; then
    CURRENT_GPUS=$(python3 -c "import ray; ray.init(address='auto'); g=ray.cluster_resources().get('GPU',0); ray.shutdown(); print(g)" 2>/dev/null || echo "0")
    if [ "$CURRENT_GPUS" = "$EXPECTED_GPUS" ]; then
        echo "OK: Ray cluster already running with ${NPUS_PER_NODE} GPUs"
        RAY_RUNNING=true
    else
        echo "Ray cluster has $CURRENT_GPUS GPUs (expected ${NPUS_PER_NODE}); restarting..."
        ray stop --force 2>/dev/null || true
        sleep 3
    fi
fi
if [ "$RAY_RUNNING" = false ]; then
    ray start --head --num-gpus=${NPUS_PER_NODE} --resources="{\"NPU\": ${NPUS_PER_NODE}}"
    sleep 2
fi

# ===== 路径 =====
POLICY_PATH=${POLICY_PATH:-/home/weight/Qwen3-8B}
DRAFT_PATH=${DRAFT_PATH:-/home/weight/qwen3_8b_eagle3}

# ===== rollout 侧投机解码开关（训练侧开关一律不需要）=====
EAGLE3_ENABLE_ROLLOUT=${EAGLE3_ENABLE_ROLLOUT:-True}
NUM_SPEC_TOKENS=${NUM_SPEC_TOKENS:-3}

# ===== 数据 / 生成长度 =====
TRAIN_FILE=${TRAIN_FILE:-/home/t00972278/dataset/dapo-math-17k/test_32.parquet}
OUTPUT_PATH=${OUTPUT_PATH:-/home/t00972278/desk/eagle3_train/eagle3_result/rollout_debug/gen_output.parquet}
max_prompt_length=${MAX_PROMPT_LENGTH:-512}
max_response_length=${MAX_RESPONSE_LENGTH:-8192}

# ===== 采样 =====
# 注意：temperature=0 时 main_generation_server 强制 n=1；要 n>1 必须升温。
ROLLOUT_N=${ROLLOUT_N:-8}
TEMPERATURE=${TEMPERATURE:-1.0}
TOP_P=1.0
TOP_K=-1


# ===== rollout 并行度 =====
# server 副本数 = NPUS_PER_NODE / gen_tp，数据集按副本数均分。
gen_tp=${GEN_TP:-1}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.7}

# ===== profiling =====
PROFILE_ROLLOUT=${PROFILE_ROLLOUT:-False}

project_name=${PROJECT_NAME:-verl_eagle3}
experiment_name=${EXPERIMENT_NAME:-cbx0}

# ===== 参数配置记录 =====
RUN_CONFIG_DIR="/home/t00972278/desk/eagle3_train/eagle3_result/run_configs"
mkdir -p "${RUN_CONFIG_DIR}" "$(dirname "${OUTPUT_PATH}")"
RUN_TAG="$(date +%Y%m%d_%H%M%S)"
RUN_CONFIG_FILE="${RUN_CONFIG_DIR}/${experiment_name}_${RUN_TAG}.txt"
{
    echo "==== EAGLE3 rollout-only debug run | ${RUN_TAG} ===="
    echo "git_branch  : $(git -C /home/t00972278/verl branch --show-current)"
    echo "git_commit  : $(git -C /home/t00972278/verl rev-parse --short HEAD)"
    echo "policy      : ${POLICY_PATH}"
    echo "draft       : ${DRAFT_PATH}"
    echo "rollout     : spec_decode=${EAGLE3_ENABLE_ROLLOUT} num_spec_tokens=${NUM_SPEC_TOKENS} n=${ROLLOUT_N} gen_tp=${gen_tp} replicas=$((NPUS_PER_NODE / gen_tp))"
    echo "sampling    : temperature=${TEMPERATURE} top_p=${TOP_P} top_k=${TOP_K}"
    echo "seq         : prompt<=${max_prompt_length} response<=${max_response_length}"
    echo "data        : ${TRAIN_FILE}"
    echo "output      : ${OUTPUT_PATH}"
} | tee "${RUN_CONFIG_FILE}"

########################### parameter arrays ###########################

DATA=(
    data.train_files="['$TRAIN_FILE']"
    data.prompt_key=prompt
    +data.output_path="${OUTPUT_PATH}"
    data.max_prompt_length=${max_prompt_length}
    data.max_response_length=${max_response_length}
    data.trust_remote_code=True
)

MODEL=(
    actor_rollout_ref.model.path="${POLICY_PATH}"
    actor_rollout_ref.model.trust_remote_code=True
    # enable 显式给 True：Eagle3Config.__post_init__ 本会从 enable_rollout 自动推导，
    # 但推导发生在 dataclass 实例化时，standalone 链路若只拿 OmegaConf 节点则会漏。
    actor_rollout_ref.model.eagle3.enable=True
    actor_rollout_ref.model.eagle3.enable_rollout=${EAGLE3_ENABLE_ROLLOUT}
    actor_rollout_ref.model.eagle3.draft_model_path="${DRAFT_PATH}"
    actor_rollout_ref.model.eagle3.method=eagle3
    actor_rollout_ref.model.eagle3.num_speculative_tokens=${NUM_SPEC_TOKENS}
)

ROLLOUT=(
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.n=${ROLLOUT_N}
    actor_rollout_ref.rollout.temperature=${TEMPERATURE}
    actor_rollout_ref.rollout.top_p=${TOP_P}
    actor_rollout_ref.rollout.top_k=${TOP_K}
    actor_rollout_ref.rollout.gpu_memory_utilization=${GPU_MEM_UTIL}
    actor_rollout_ref.rollout.tensor_model_parallel_size=${gen_tp}
    actor_rollout_ref.rollout.enforce_eager=${ENFORCE_EAGER:-False}
    actor_rollout_ref.rollout.enable_chunked_prefill=True
    actor_rollout_ref.rollout.load_format=auto
    actor_rollout_ref.rollout.max_num_seqs=16
    actor_rollout_ref.rollout.full_determinism=true
    actor_rollout_ref.rollout.seed=42
    # ---- engine_kwargs 透传（与 cbx.sh 同，需要时取消注释）----
    # +actor_rollout_ref.rollout.engine_kwargs.vllm.async_scheduling=${ASYNC_SCHEDULING:-True}
    actor_rollout_ref.rollout.profiler.enable=${PROFILE_ROLLOUT}
    actor_rollout_ref.rollout.profiler.all_ranks=False
    actor_rollout_ref.rollout.profiler.ranks="[0]"
    actor_rollout_ref.rollout.profiler.tool_config.npu.discrete=True
    actor_rollout_ref.rollout.profiler.tool_config.npu.contents="['npu','cpu','stack']"
    actor_rollout_ref.rollout.profiler.tool_config.npu.profile_token_start=30
    actor_rollout_ref.rollout.profiler.tool_config.npu.profile_token_end=60
)

TRAINER=(
    trainer.nnodes="${NNODES}"
    trainer.n_gpus_per_node="${NPUS_PER_NODE}"
    trainer.device='npu'
)

########################### launch ###########################
# 不传 --config-path/--config-name：main_generation_server 自带
# config_path="config", config_name="ppo_trainer"（FSDP 组合配置，无 megatron
# section；本入口只消费 data/model/rollout/trainer 四块，其余键不存在也不必传）。
python3 -m verl.trainer.main_generation_server \
    "${DATA[@]}" \
    "${MODEL[@]}" \
    "${ROLLOUT[@]}" \
    "${TRAINER[@]}" \
    "$@"
