#!/usr/bin/env bash
# Send one request to the standalone vLLM server and report wall time/tokens.
# Start eagle3_inference_server.sh separately first.

set -euo pipefail

URL=${URL:-http://127.0.0.1:9090/v1/completions}
MODEL=${MODEL:-qwen3}
PROMPT=${PROMPT:-"Solve this problem carefully and give the final answer: 1+1="}
MAX_TOKENS=${MAX_TOKENS:-8192}
N=${N:-8}
TEMPERATURE=${TEMPERATURE:-1.0}
TOP_P=${TOP_P:-1.0}
OUT=${OUT:-/tmp/vllm_single_infer_response.json}

PAYLOAD=$(python3 - "${MODEL}" "${PROMPT}" "${MAX_TOKENS}" "${N}" "${TEMPERATURE}" "${TOP_P}" <<'PY'
import json
import sys

model, prompt, max_tokens, n, temperature, top_p = sys.argv[1:]
print(json.dumps({
    "model": model,
    "prompt": prompt,
    "max_tokens": int(max_tokens),
    "n": int(n),
    "temperature": float(temperature),
    "top_p": float(top_p),
}))
PY
)

START_NS=$(date +%s%N)
curl -fsS "${URL}" \
    -H 'Content-Type: application/json' \
    -d "${PAYLOAD}" \
    -o "${OUT}"
END_NS=$(date +%s%N)

ELAPSED_MS=$(( (END_NS - START_NS) / 1000000 ))
python3 - "${OUT}" "${ELAPSED_MS}" <<'PY'
import json
import sys

path, elapsed_ms = sys.argv[1:]
with open(path) as f:
    data = json.load(f)
usage = data.get("usage", {})
print(f"wall_ms={elapsed_ms}")
print(f"choices={len(data.get('choices', []))}")
print(f"prompt_tokens={usage.get('prompt_tokens', 'NA')}")
print(f"completion_tokens={usage.get('completion_tokens', 'NA')}")
if usage.get("completion_tokens") and int(elapsed_ms) > 0:
    print(f"completion_tokens_per_s={usage['completion_tokens'] * 1000 / int(elapsed_ms):.3f}")
PY
