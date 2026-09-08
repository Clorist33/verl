"""Standalone vLLM Eagle3 smoke test without an HTTP server."""

import os
import time

from vllm import LLM, SamplingParams


policy_path = os.getenv("POLICY_PATH", "/home/weight/Qwen3-8B")
draft_path = os.getenv("DRAFT_PATH", "/home/weight/qwen3_8b_eagle3")
max_tokens = int(os.getenv("MAX_TOKENS", "32"))
num_outputs = int(os.getenv("N", "1"))
num_speculative_tokens = int(os.getenv("NUM_SPEC_TOKENS", "3"))

llm = LLM(
    model=policy_path,
    trust_remote_code=True,
    tensor_parallel_size=4,
    distributed_executor_backend="mp",
    gpu_memory_utilization=0.7,
    max_model_len=32768,
    max_num_batched_tokens=8192,
    max_num_seqs=16,
    enable_chunked_prefill=True,
    speculative_config={
        "method": "eagle3",
        "model": draft_path,
        "num_speculative_tokens": num_speculative_tokens,
    },
)

sampling_params = SamplingParams(
    n=num_outputs,
    max_tokens=max_tokens,
    temperature=1.0,
    top_p=1.0,
)

started = time.perf_counter()
outputs = llm.generate(
    ["Solve this problem carefully and give the final answer: 1+1="],
    sampling_params,
)
elapsed = time.perf_counter() - started
generated = sum(len(candidate.token_ids) for output in outputs for candidate in output.outputs)
print(f"wall_s={elapsed:.6f}")
print(f"completion_tokens={generated}")
print(f"completion_tokens_per_s={generated / elapsed:.3f}")
