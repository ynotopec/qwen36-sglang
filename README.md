# sglang-qwen36

Serve `nvidia/Qwen3.6-35B-A3B-NVFP4` with SGLang in Docker. An optional,
dependency-free `RadixArk/Qwen3.8-27B-NVFP4` profile is documented in
`.env.example` as a minimal override of the Qwen3.6 defaults.

## Features
- idempotent `install.sh`
- `source run.sh [IP] [PORT]`
- API token required
- compatible H100 / DGX Spark
- optional tools and MTP
- optional Qwen3.8 NVFP4 configuration using the packages from the base image

## Requirements
- Docker
- NVIDIA Container Toolkit
- NVIDIA GPU
- enough VRAM / memory headroom

## Install
```bash
./install.sh
```

If `.env` does not exist, it is created from `.env.example`.

`install.sh` and `run.sh` now treat `.env.example` as the default source of truth: any unset variable is loaded from commented defaults in `.env.example`, and `.env` only overrides what you change. This includes `BASE_IMAGE`, so you can pin the upstream SGLang Docker image/tag in `.env` after copying it from `.env.example`.

## Configure

Edit `.env` and set at least:

```bash
API_KEY=replace-with-a-private-token
```

Quote values containing shell metacharacters, for example
`API_KEY='a-private$key'`, because `.env` is sourced by Bash.

Optional:

* `HF_TOKEN` if the model download requires authentication
* `ADMIN_API_KEY` for admin endpoints; when unset it defaults to `API_KEY`
* `ENABLE_MTP=0` to disable speculative decoding / MTP (`1` by default)
* `REASONING_PARSER=...` and `TOOL_CALL_PARSER=...` to override the default Qwen parsers
* `LANGUAGE_MODEL_ONLY=1` to pass `--language-model-only`
* `SPECULATIVE_ALGORITHM=EAGLE` to select EAGLE instead of the default `NEXTN`
* `SPECULATIVE_DRAFT_MODEL_QUANTIZATION=fp8` to set the draft model quantization
* `MAMBA_RADIX_CACHE_STRATEGY=extra_buffer` to tune MTP mamba radix-cache scheduling without using the deprecated SGLang scheduler flag
* `ENABLE_MAMBA_RADIX_CACHE=0` to omit that scheduler flag for DFlash models which do not initialize its Mamba tracking buffers
* `MOE_RUNNER_BACKEND=flashinfer_cutlass` selects the NVFP4-compatible FlashInfer MoE backend (the wrapper default); override it only when your model and SGLang build support another backend
* `CHUNKED_PREFILL_SIZE=4096` to pass `--chunked-prefill-size`; leave it unset to omit the SGLang flag
* `MAX_PREFILL_TOKENS=8192` to pass `--max-prefill-tokens`; leave it unset to omit the SGLang flag
* `USE_SGLANG_DEFAULTS=1` to omit the wrapper's explicit context length, request limits, and `--sampling-defaults model`
* `ATTENTION_BACKEND=flashinfer`, `DISABLE_PREFILL_CUDA_GRAPH=1`, and `MAMBA_FULL_MEMORY_RATIO=4.59` expose the remaining Qwen3.8 launch settings
* `ENABLE_MIXED_CHUNK=1` to enable SGLang mixed-chunk scheduling (`0` by default)
* `ENABLE_SLEEP_ON_IDLE=0` to opt out of SGLang `--sleep-on-idle` (`1` by default)
* `TOOL_SERVER=...` if using tool execution
* `KV_CACHE_DTYPE=...` to override KV cache precision (for example `auto`, `fp8_e4m3`, or `fp8_e5m2`)
* `FLASHINFER_DISABLE_VERSION_CHECK=0` if you want to re-enable strict `flashinfer`/`flashinfer-jit-cache` version checks
* `BASE_IMAGE=lmsysorg/sglang:latest-runtime` to use the default stable runtime image, or set a versioned tag to pin the upstream SGLang release used by `install.sh`
* `UPGRADE_SGLANG=1` only if you explicitly want to replace base-image SGLang binaries (off by default for CUDA compatibility)
* `UPGRADE_TRANSFORMERS=1` only if you explicitly want a bleeding-edge `transformers` build

If you omit `HF_TOKEN`, Hugging Face may repeatedly print unauthenticated/rate-limit warnings during model download.

### Credential files

`run.sh` reads `API_KEY`, `ADMIN_API_KEY`, and `HF_TOKEN` from the existing
settings and stores them in a private host file under
`${XDG_STATE_HOME:-$HOME/.local/state}/qwen36-sglang`. The directory uses
mode 0700 and each container's file uses mode 0600. The file stays in place
across container restarts. Rerun `./run.sh` after changing the credentials.

Docker mounts the file read-only. The entrypoint gives SGLang a private
`--config` path and gives Hugging Face a token-file path. Rebuild the wrapper
with `./install.sh` before using this version of `run.sh`.

Older SGLang images may log their server configuration, including credentials.
Use an upstream build that redacts keys if you rely on SGLang's startup logs.

Hub downloads are stored under `${HOME}/.cache/huggingface/hub` and mounted as
`/app/models/hub` in the container.

### Pass SGLang CLI options directly

Set `SGLANG_ARGS` in `.env` to replace the wrapper's generated SGLang model
and tuning flags with the options that follow `sglang serve`. The string can
span multiple lines. Use inner quotes around values containing spaces, for
example `SGLANG_ARGS="--model-path '/app/models/My Model' --tp 1"`.
An empty or unset value selects the existing variable-based profiles.

Docker settings, runtime environment variables, port publishing, and the health
watchdog still apply. The wrapper supplies the container bind address,
`HTTP_PORT`, `API_KEY`, and `ADMIN_API_KEY`. Use `HOST` and `PUBLISH_PORT`
to configure the published address and port. The wrapper reserves `--config`
for its credentials file.

To try the RadixArk Qwen4-35B-A3B NVFP4 command with TP=1 and NEXTN, uncomment
the full `SGLANG_ARGS` block in [`.env.example`](.env.example). Set your
private `API_KEY` and select a `BASE_IMAGE` that supports the model and its
CLI options. Run `./install.sh` to rebuild the wrapper, then `./run.sh`.
See the [Qwen4 cookbook](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4)
for upstream image and hardware guidance.

### Qwen3.8 DFlash profile

To reproduce the RadixArk Qwen3.8 DFlash command entirely from `.env`, copy its
profile from the end of `.env.example`, set `API_KEY`, then run `./run.sh` with
no positional arguments:

```dotenv
API_KEY=replace-with-a-private-token
BASE_IMAGE=lmsysorg/sglang:dev-cu13
MODEL_PATH=RadixArk/Qwen3.8-27B-NVFP4
SERVED_MODEL_NAME=qwen3.8
HTTP_PORT=30000
MEM_FRACTION_STATIC=0.80
USE_SGLANG_DEFAULTS=1
TRUST_REMOTE_CODE=1
ATTENTION_BACKEND=flashinfer
CHUNKED_PREFILL_SIZE=2048
MAMBA_FULL_MEMORY_RATIO=11.01
MAMBA_RADIX_CACHE_STRATEGY=extra_buffer_lazy
MAMBA_SSM_DTYPE=float32
ENABLE_SLEEP_ON_IDLE=0
SPECULATIVE_ALGORITHM=DFLASH
SPECULATIVE_DRAFT_MODEL_PATH=incoai/Qwen3.8-27B-DFlash2
SPECULATIVE_NUM_DRAFT_TOKENS=8
```

Run `./install.sh` after changing `BASE_IMAGE`, then start the server with
`./run.sh`. Merely restarting a container built from `latest-runtime` does not
replace its SGLang model registry.

The spaced comments in the optional profile are deliberately excluded from the
default loader. The Qwen3.6 defaults already provide FP8 KV cache, MTP, and the
reasoning/tool parsers, so they are intentionally absent from this minimal
override. `ENABLE_SLEEP_ON_IDLE=0` removes the Qwen3.6 default flag that was not
present in the supplied Qwen3.8 command. `USE_SGLANG_DEFAULTS=1` likewise omits
the Qwen3.6 context/request tuning and lets SGLang choose those defaults.
For `DFLASH`, the wrapper does not emit `--speculative-num-steps` or
`--speculative-eagle-topk`, because neither option was part of the supplied
DFlash launch profile.
Positional arguments to `run.sh`, when supplied, still override `HOST` and
`PUBLISH_PORT`.

### Hermes Agent on a single DGX Spark

For a host-local Hermes Agent, copy the **Hermes Agent on one DGX Spark**
assignments from `.env.example` into `.env`, uncomment them, and set your
private `API_KEY`. Run `./install.sh && ./run.sh`. In `hermes model`, select
a custom endpoint, enter `http://127.0.0.1:30000/v1`, the same API key, and
model name `custom`. Set the client temperature to 0 for greedy tool calls.

The profile uses NVIDIA CDI (`GPU_DEVICE=nvidia.com/gpu=all`), reserves a
0.50 static memory fraction on a shared Spark, and configures a 262144-token
window. The Mamba ratio of 1.86 assumes 32768 tokens per turn on average
(input plus output). Each request limit accepts `auto` to omit its SGLang
flag independently. For Docker installations using the NVIDIA runtime, set
`GPU_DEVICE=all` to use `--gpus all`.

### Muse Glimmer

The Muse Glimmer command can likewise be expressed through `.env`. Copy the
Muse profile at the end of `.env.example`, set `API_KEY`, run `./install.sh`,
and then run `./run.sh`. In particular, the wrapper now exposes the two Muse
parsers, FP8 draft-model quantization, and language-model-only mode:

```dotenv
API_KEY=replace-with-a-private-token
BASE_IMAGE=lmsysorg/sglang:dev-cu13
MODEL_PATH=RadixArk/Muse-Glimmer-NVFP4
SERVED_MODEL_NAME=muse-glimmer
MEM_FRACTION_STATIC=0.38
USE_SGLANG_DEFAULTS=1
REASONING_PARSER=muse
TOOL_CALL_PARSER=muse
ENABLE_SLEEP_ON_IDLE=0
ENABLE_MAMBA_RADIX_CACHE=0
SPECULATIVE_ALGORITHM=DFLASH
SPECULATIVE_DRAFT_MODEL_PATH=meta-models/Muse-Glimmer-30B-assistant
SPECULATIVE_DRAFT_MODEL_QUANTIZATION=fp8
KV_CACHE_DTYPE=fp8_e4m3
LANGUAGE_MODEL_ONLY=1
```

The managed launch still adds operational arguments such as the bind address,
port, served model name, API keys, and tensor-parallel size. As with the Qwen3.8
DFlash profile, use an SGLang image that contains DFlash and the relevant model
registrations; the example selects the CUDA 13 development image for that
reason.

The Muse profile deliberately disables the wrapper's Mamba radix-cache flag.
Enabling it for this target/draft pair can route requests through SGLang's
Mamba radix-cache v2 preparation even though its ping-pong tracking buffer was
not initialized, causing the scheduler to fail on the first request with
`TypeError: 'NoneType' object is not subscriptable`.

To reproduce the NVIDIA Qwen3.6 NVFP4/EAGLE launch profile with the pinned
`v0.5.15.post1-cu130` base image, copy the matching minimal block from
`.env.example` into `.env`, set `API_KEY`, then run `./install.sh` and
`./run.sh 0.0.0.0 8572`. Values omitted from that block already match the
wrapper defaults. The wrapper additionally enables API authentication and uses
its managed-container defaults (named container, restart policy, cache mount,
and port publishing) rather than the one-shot `docker run` lifecycle.

## Run

### Optional Qwen3.8 Flash Next with PLE file offload

Copy the `NVIDIA Qwen3.8 Flash Next NVFP4 / NEXTN` profile from the end of
`.env.example` into `.env`, uncomment its assignments, and set a private
`API_KEY`. Select a `BASE_IMAGE` that includes
`nvidia/Qwen3.8-Flash-Next-NVFP4` support and the PLE offload flags; support in
the moving default image is not guaranteed. Then run `./install.sh` and
`./run.sh` without positional arguments to publish port 30000.

The profile adds `FP4_GEMM_BACKEND`, `PAGE_SIZE`, `MAX_MAMBA_CACHE_SIZE`,
`PLE_OFFLOAD_EMBEDDING`, and `PLE_OFFLOAD_BACKEND`. Optional `PLE_OFFLOAD_DIR`
maps to `--ple-offload-dir` inside the container. Set `PLE_OFFLOAD_HOST_DIR`
to a local NVMe directory to bind-mount it there (default container target:
`/app/ple`). Both mount paths must be absolute, without commas; quote paths
containing spaces in `.env`. Without that mount, SGLang uses its container
storage, or the location selected by `SGLANG_CACHE_DIR` / `PLE_OFFLOAD_DIR`.
`SGLANG_CACHE_DIR`, when set, is a container path forwarded to SGLang.

Allow at least 47.7 GiB for the sparse PLE table, in addition to model/image
storage. Its default location is `$SGLANG_CACHE_DIR/ple/<model>`.
Until the upstream rewrite issue is fixed, stop the container and delete only
the exact previous PLE table file before each boot. Rewriting a populated table
has been reported at roughly 17 MB/s (~55 minutes), versus GB/s (~8 minutes)
for a fresh sparse file. The launcher does not delete files automatically.
The profile uses `RESTART_POLICY=no` so manual cleanup can precede every boot,
and increases watchdog startup grace to 1800 seconds.

The wrapper still supplies authentication, its served model name, queue and
sampling settings. This profile disables sleep-on-idle, tool parsing, and the
wrapper's explicit Mamba radix-cache flag, and selects automatic KV precision
to follow the supplied command. Other profiles and defaults remain unchanged.

Wrapper argument checks can run without a GPU:

```bash
python3 -m unittest discover -s tests -v
```

```bash
source ./run.sh 0.0.0.0 8080
```

## Health

```bash
curl http://127.0.0.1:8080/health
```

## OpenAI-compatible API

```bash
curl http://127.0.0.1:8080/v1/models \
  -H "Authorization: Bearer ${API_KEY}"
```

### Chat completion

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer ${API_KEY}" \
  -d '{
    "model": "qwen3.6",
    "messages": [
      {"role": "user", "content": "Bonjour"}
    ]
  }'
```

## Suggested defaults

### H100

* `TP_SIZE=1`
* `MEM_FRACTION_STATIC=0.80`
* `CONTEXT_LENGTH=131072`
* `MAX_RUNNING_REQUESTS=32`

### DGX Spark

Start conservatively:

* `TP_SIZE=1`
* `MEM_FRACTION_STATIC=0.72`
* `CONTEXT_LENGTH=65536`
* `MAX_RUNNING_REQUESTS=8`

Then increase gradually.

## Notes

* SGLang supports `--api-key`, `--admin-api-key`, `--reasoning-parser`, `--tool-call-parser`, and speculative decoding flags.
* Qwen provides SGLang recommendations for this FP8 model, including `reasoning-parser qwen3`, `tool-call-parser qwen3_coder`, and MTP-related flags.
* If you hit OOM, reduce `MEM_FRACTION_STATIC`, `CONTEXT_LENGTH`, or `MAX_RUNNING_REQUESTS`.
* If you see `python -m sglang.launch_server is still supported`, update your startup command to `sglang serve`.
* Warnings like `Unexpected error during package walk: cutlass.cute.experimental` are generally non-fatal in current SGLang/CUTLASS combinations.
* `Using default W8A8 Block FP8 kernel config ... Config file not found ...` is also non-fatal: SGLang falls back to a safe default FP8 kernel. You can ignore it for first boot, or run SGLang's FP8 tuning workflow to generate a device-specific config for better throughput.
* This image defaults `FLASHINFER_DISABLE_VERSION_CHECK=1` to avoid startup failures caused by transient package skew in upstream base images.
* `run.sh` now defaults to `RESTART_POLICY=unless-stopped`, so the container auto-restarts when SGLang hangs or crashes. Set `RESTART_POLICY=no` to keep the previous one-shot `--rm` behavior.

## Troubleshooting: unsupported NVFP4 MoE backend

If startup fails during FlashInfer autotuning with:

```text
NotImplementedError: Unsupported moe_runner_backend for NVFP4 MoE: MoeRunnerBackend.FLASHINFER_TRTLLM
```

SGLang selected its TensorRT-LLM MoE runner, which does not implement the NVFP4 path. This wrapper explicitly passes `--moe-runner-backend flashinfer_cutlass` by default. Rebuild the image and recreate the container so the updated entrypoint is used. You can configure the value with `MOE_RUNNER_BACKEND`, but NVFP4 models should keep `flashinfer_cutlass`.

## Troubleshooting: `DFlash2DraftModel` is not registered

If the Qwen3.8 profile fails with:

```text
ValueError: Cannot find model module. 'DFlash2DraftModel' is not a registered model
```

the container's SGLang build predates DFlash2 model registration. This is a
runtime compatibility error, not a missing `--trust-remote-code` flag: the
draft model config has no Transformers `auto_map` fallback, so an older SGLang
registry cannot load it. Keep `BASE_IMAGE=lmsysorg/sglang:dev-cu13` in the
Qwen3.8 profile, run `./install.sh` to rebuild, and recreate the container with
`./run.sh`. Do not set `UPGRADE_SGLANG=1` on an old stable image as a shortcut,
because replacing its CUDA-matched wheels independently can produce an
incoherent CUDA runtime.

## Troubleshooting: `TORCHINDUCTOR_COMPILE_THREADS` parse errors

If startup fails with:

```text
ValueError: invalid literal for int() with base 10: ''
```

make sure `TORCHINDUCTOR_COMPILE_THREADS` is either unset/commented out or set to an integer such as `2`. `run.sh` intentionally omits the variable from `docker run` when it is empty because PyTorch treats an empty-but-present environment variable as invalid.

## Troubleshooting: `/health` returns 503 with detokenizer heartbeat timeout

If logs repeatedly show messages like:

* `Health check failed. Server couldn't get a response from detokenizer...`
* `GET /health ... 503 Service Unavailable`

while `/v1/models` can still return `200`, it usually means an internal SGLang worker got stuck (often after driver/CUDA stack changes) rather than an API-key/network issue.

Recommended actions:

1. Keep the default `RESTART_POLICY=unless-stopped` so Docker restarts the container automatically on process failure.
2. Rebuild and run with conservative memory settings first (for example lower `MEM_FRACTION_STATIC` and `MAX_RUNNING_REQUESTS`), then scale up.
3. If the issue started right after a CUDA or base-image update, pin your previously known-good image/tag instead of tracking moving `dev` tags.
4. If startup fails with `libnvrtc.so.12` / `Could not load any common_ops library`, rebuild without Python package overrides so base-image CUDA-matched binaries are kept (default behavior in this repo now).
5. This image now includes an internal watchdog in `entrypoint.sh`: if `/health` keeps failing after startup grace, it terminates SGLang so Docker restart policy can recover automatically. Tune with `HEALTHCHECK_MONITOR_START_GRACE`, `HEALTHCHECK_MONITOR_INTERVAL`, and `HEALTHCHECK_MONITOR_MAX_FAILURES`.

### CUDA stack mismatch quick check

If logs show both:

* `Compute capability ... 12.1` not supported by current PyTorch build, and/or
* `ImportError: libnvrtc.so.12` while runtime reports CUDA 13

you likely have a mixed wheel stack (for example, upgraded `sglang-kernel` built for a different CUDA ABI).
This repository now avoids overriding SGLang by default; only opt-in to upgrades when intentionally testing a matching wheel index.

[1]: https://hub.docker.com/r/lmsysorg/sglang/tags "lmsysorg/sglang - Docker Image"
[2]: https://github.com/sgl-project/sglang/issues/20973 "[Bug] can't load AxionML/Qwen3.5-35B-A3B-NVFP4 on fresh `lmsysorg/sglang:dev-cu13` on Nvidia DGX Spark · Issue #20973 · sgl-project/sglang · GitHub"
[3]: https://docs.sglang.ai/advanced_features/server_arguments.html "Server Arguments — SGLang"
