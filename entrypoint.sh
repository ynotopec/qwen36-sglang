#!/usr/bin/env bash
set -euo pipefail

ARGS=(sglang serve)

build_profile_args() {
  ARGS+=(
    --model-path "${MODEL_PATH}"
    --served-model-name "${SERVED_MODEL_NAME}"
    --tp-size "${TP_SIZE}"
    --mem-fraction-static "${MEM_FRACTION_STATIC}"
    --reasoning-parser "${REASONING_PARSER:-qwen3}"
  )

  if [[ "${USE_SGLANG_DEFAULTS:-0}" != "1" ]]; then
    ARGS+=(
      --context-length "${CONTEXT_LENGTH}"
      --sampling-defaults model
    )
    if [[ "${MAX_RUNNING_REQUESTS}" != auto ]]; then
      ARGS+=( --max-running-requests "${MAX_RUNNING_REQUESTS}" )
    fi
    if [[ "${MAX_QUEUED_REQUESTS}" != auto ]]; then
      ARGS+=( --max-queued-requests "${MAX_QUEUED_REQUESTS}" )
    fi
  fi

  if [[ "${TRUST_REMOTE_CODE:-0}" == "1" ]]; then
    ARGS+=( --trust-remote-code )
  fi

  if [[ -n "${ATTENTION_BACKEND:-}" ]]; then
    ARGS+=( --attention-backend "${ATTENTION_BACKEND}" )
  fi

  if [[ "${DISABLE_PREFILL_CUDA_GRAPH:-0}" == "1" ]]; then
    ARGS+=( --disable-prefill-cuda-graph )
  fi

  if [[ -n "${MAMBA_FULL_MEMORY_RATIO:-}" ]]; then
    ARGS+=( --mamba-full-memory-ratio "${MAMBA_FULL_MEMORY_RATIO}" )
  fi

  if [[ -n "${CHUNKED_PREFILL_SIZE:-}" ]]; then
    ARGS+=( --chunked-prefill-size "${CHUNKED_PREFILL_SIZE:-}" )
  fi

  if [[ -n "${MAX_PREFILL_TOKENS:-}" ]]; then
    ARGS+=( --max-prefill-tokens "${MAX_PREFILL_TOKENS}" )
  fi

  if [[ -n "${FP4_GEMM_BACKEND:-}" ]]; then
    ARGS+=( --fp4-gemm-backend "${FP4_GEMM_BACKEND}" )
  fi

  if [[ -n "${PAGE_SIZE:-}" ]]; then
    ARGS+=( --page-size "${PAGE_SIZE}" )
  fi

  if [[ -n "${MAX_MAMBA_CACHE_SIZE:-}" ]]; then
    ARGS+=( --max-mamba-cache-size "${MAX_MAMBA_CACHE_SIZE}" )
  fi

  if [[ "${PLE_OFFLOAD_EMBEDDING:-0}" == "1" ]]; then
    ARGS+=( --ple-offload-embedding )
    if [[ -n "${PLE_OFFLOAD_BACKEND:-}" ]]; then
      ARGS+=( --ple-offload-backend "${PLE_OFFLOAD_BACKEND}" )
    fi
    if [[ -n "${PLE_OFFLOAD_DIR:-}" ]]; then
      ARGS+=( --ple-offload-dir "${PLE_OFFLOAD_DIR}" )
    fi
  fi

  if [[ "${ENABLE_SLEEP_ON_IDLE:-0}" == "1" ]]; then
    ARGS+=( --sleep-on-idle )
  fi

  if [[ -n "${KV_CACHE_DTYPE:-}" ]]; then
    case "${KV_CACHE_DTYPE}" in
      fp8)
        echo "KV_CACHE_DTYPE=fp8 is not a valid SGLang CLI value; using fp8_e4m3." >&2
        ARGS+=( --kv-cache-dtype fp8_e4m3 )
        ;;
      auto|fp8_e5m2|fp8_e4m3|bf16|bfloat16|fp4_e2m1)
        ARGS+=( --kv-cache-dtype "${KV_CACHE_DTYPE}" )
        ;;
      *)
        echo "ERROR: Unsupported KV_CACHE_DTYPE='${KV_CACHE_DTYPE}'." >&2
        echo "Supported values: auto, fp8_e5m2, fp8_e4m3, bf16, bfloat16, fp4_e2m1." >&2
        exit 2
        ;;
    esac
  fi

  if [[ "${ENABLE_TOOLS:-1}" == "1" ]]; then
    ARGS+=( --tool-call-parser "${TOOL_CALL_PARSER:-qwen3_coder}" )
    if [[ -n "${TOOL_SERVER:-}" ]]; then
      ARGS+=( --tool-server "${TOOL_SERVER}" )
    fi
  fi

  if [[ "${ENABLE_MTP:-1}" == "1" ]]; then
    ARGS+=(
      --speculative-algo "${SPECULATIVE_ALGORITHM:-NEXTN}"
      --speculative-num-draft-tokens "${SPECULATIVE_NUM_DRAFT_TOKENS:-4}"
    )
    if [[ "${ENABLE_MAMBA_RADIX_CACHE:-1}" == "1" ]]; then
      ARGS+=( --mamba-radix-cache-strategy "${MAMBA_RADIX_CACHE_STRATEGY:-extra_buffer}" )
    fi
    if [[ "${SPECULATIVE_ALGORITHM:-NEXTN}" != "DFLASH" ]]; then
      ARGS+=(
        --speculative-num-steps "${SPECULATIVE_NUM_STEPS:-3}"
        --speculative-eagle-topk "${SPECULATIVE_EAGLE_TOPK:-1}"
      )
    fi
    if [[ -n "${SPECULATIVE_DRAFT_MODEL_PATH:-}" ]]; then
      ARGS+=( --speculative-draft-model-path "${SPECULATIVE_DRAFT_MODEL_PATH}" )
    fi
    if [[ -n "${SPECULATIVE_DRAFT_MODEL_QUANTIZATION:-}" ]]; then
      ARGS+=( --speculative-draft-model-quantization "${SPECULATIVE_DRAFT_MODEL_QUANTIZATION}" )
    fi
  fi

  if [[ "${LANGUAGE_MODEL_ONLY:-0}" == "1" ]]; then
    ARGS+=( --language-model-only )
  fi

  if [[ -n "${MAMBA_SSM_DTYPE:-}" ]]; then
    ARGS+=( --mamba-ssm-dtype "${MAMBA_SSM_DTYPE}" )
  fi

  if [[ "${ENABLE_MIXED_CHUNK:-0}" == "1" ]]; then
    ARGS+=( --enable-mixed-chunk )
  fi

  if [[ -n "${MOE_RUNNER_BACKEND:-}" ]]; then
    ARGS+=( --moe-runner-backend "${MOE_RUNNER_BACKEND}" )
  fi
}

if [[ -n "${SGLANG_ARGS:-}" ]]; then
  # NUL delimiters preserve quoted empty values and whitespace in individual arguments.
  mapfile -d '' -t custom_args < <(python3 - "${SGLANG_ARGS}" <<'PY'
import os
import shlex
import sys

try:
    args = shlex.split(sys.argv[1])
except ValueError as error:
    sys.exit(f"ERROR: Invalid SGLANG_ARGS: {error}")

managed_options = ("--host", "--port", "--api-key", "--admin-api-key", "--config")
for arg in args:
    option = arg.partition("=")[0]
    if option.startswith("--") and any(flag.startswith(option) for flag in managed_options):
        sys.exit(f"ERROR: The wrapper manages {option}.")

for arg in args:
    sys.stdout.buffer.write(os.fsencode(arg) + b"\0")
PY
  )
  if (( ${#custom_args[@]} == 0 )); then
    echo "ERROR: SGLANG_ARGS must contain a valid list of SGLang options." >&2
    exit 2
  fi
  ARGS+=("${custom_args[@]}")
else
  build_profile_args
fi

ARGS+=( --host 0.0.0.0 --port "${HTTP_PORT}" )

if [[ -n "${SGLANG_SECRETS_FILE:-}${API_KEY:-}${ADMIN_API_KEY:-}" ]]; then
  credentials_dir="$(mktemp -d /dev/shm/qwen36-sglang.XXXXXXXX)"
  trap 'rm -rf -- "${credentials_dir}"' EXIT

  python3 - "${credentials_dir}" "${SGLANG_SECRETS_FILE:-}" <<'PY'
import json
import os
from pathlib import Path
import sys

directory = Path(sys.argv[1])
credentials_file = sys.argv[2]
os.umask(0o077)

if credentials_file:
    raw = Path(credentials_file).read_bytes().split(b"\0")
    if len(raw) != 4 or raw[-1] or not raw[0] or not raw[1]:
        sys.exit("ERROR: Invalid mounted credentials file.")
    api_key, admin_api_key, hf_token = map(os.fsdecode, raw[:3])
else:
    api_key = os.environ.get("API_KEY", "")
    admin_api_key = os.environ.get("ADMIN_API_KEY", "")
    hf_token = os.environ.get("HF_TOKEN", "")

# JSON is valid YAML and keeps credential values as strings.
config = {
    name: value
    for name, value in (("api-key", api_key), ("admin-api-key", admin_api_key))
    if value
}
(directory / "auth.yaml").write_text(json.dumps(config), encoding="utf-8")
if hf_token:
    (directory / "hf-token").write_text(hf_token, encoding="utf-8")
PY

  ARGS+=( --config "${credentials_dir}/auth.yaml" )
  unset API_KEY ADMIN_API_KEY HF_TOKEN
  if [[ -f "${credentials_dir}/hf-token" ]]; then
    export HF_TOKEN_PATH="${credentials_dir}/hf-token"
  fi
fi

echo "Launching SGLang:"
printf ' %q' "${ARGS[@]}"
echo

health_url="http://127.0.0.1:${HTTP_PORT}/health"
monitor_interval="${HEALTHCHECK_MONITOR_INTERVAL:-15}"
max_failures="${HEALTHCHECK_MONITOR_MAX_FAILURES:-8}"
start_grace="${HEALTHCHECK_MONITOR_START_GRACE:-900}"

validate_nonnegative_integer() {
  local name="$1"
  local value="$2"
  if [[ ! "${value}" =~ ^[0-9]+$ ]]; then
    echo "ERROR: ${name} must be a non-negative integer; got '${value}'." >&2
    exit 2
  fi
}

validate_positive_integer() {
  local name="$1"
  local value="$2"
  validate_nonnegative_integer "${name}" "${value}"
  if (( 10#${value} == 0 )); then
    echo "ERROR: ${name} must be greater than zero." >&2
    exit 2
  fi
}

validate_nonnegative_integer HEALTHCHECK_MONITOR_START_GRACE "${start_grace}"
validate_positive_integer HEALTHCHECK_MONITOR_INTERVAL "${monitor_interval}"
validate_positive_integer HEALTHCHECK_MONITOR_MAX_FAILURES "${max_failures}"
start_grace=$((10#${start_grace}))
monitor_interval=$((10#${monitor_interval}))
max_failures=$((10#${max_failures}))

"${ARGS[@]}" &
server_pid=$!

cleanup() {
  trap - INT TERM
  if kill -0 "${server_pid}" 2>/dev/null; then
    kill -TERM "${server_pid}" 2>/dev/null || true
    wait "${server_pid}" || true
  fi
}
trap cleanup INT TERM

(
  start_ts=$(date +%s)
  fails=0
  while kill -0 "${server_pid}" 2>/dev/null; do
    now_ts=$(date +%s)
    if (( now_ts - start_ts < start_grace )); then
      sleep "${monitor_interval}"
      continue
    fi

    if curl -fsS "${health_url}" >/dev/null 2>&1; then
      fails=0
    else
      fails=$((fails + 1))
      echo "[watchdog] /health failed (${fails}/${max_failures}) on ${health_url}" >&2
      if (( fails >= max_failures )); then
        echo "[watchdog] Health check failed repeatedly; terminating sglang pid ${server_pid} to trigger container restart." >&2
        kill -TERM "${server_pid}" 2>/dev/null || true
        sleep 10
        kill -KILL "${server_pid}" 2>/dev/null || true
        break
      fi
    fi
    sleep "${monitor_interval}"
  done
) &
monitor_pid=$!

set +e
wait "${server_pid}"
exit_code=$?
set -e
kill "${monitor_pid}" 2>/dev/null || true
wait "${monitor_pid}" 2>/dev/null || true
exit "${exit_code}"
