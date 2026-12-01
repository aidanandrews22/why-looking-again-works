# aidan_vision

ROI-based visual reasoning agent. Uses an LLM agent (GPT-5.4 or local Gemma) with a VLM-backed extract_roi tool (OpenRouter or local Qwen2.5-VL) for multi-step visual question answering.

## Setup (Python 3.12, CUDA 12.8)

```bash
# 1. torch + torchvision (CUDA 12.8)
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu128 --force-reinstall

# 2. flash-attention (pre-built wheel for cu12 / torch 2.10 / cp312)
pip install "https://github.com/lesj0610/flash-attention/releases/download/v2.8.3-cu12-torch2.10-cp312/flash_attn-2.8.3%2Bcu12torch2.10cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"

# 3. exllamav3 (dev branch, no-deps to avoid torch overwrite)
pip install --no-deps "git+https://github.com/turboderp-org/exllamav3.git@dev" --force-reinstall

# 4. transformers from source (needed for latest Qwen2.5-VL support)
pip install git+https://github.com/huggingface/transformers accelerate

# 5. this package (editable install)
pip install -e ".[local]"
```

Order matters — torch must be installed before flash-attention and exllamav3.

## Usage

```python
from aidan_vision import oas, OASConfig

# GPT-5.4 agent + OpenRouter VLM (default)
answer = oas("image.png", "What color is the bike?")

# Local Gemma agent + local Qwen VLM
cfg = OASConfig(
    agent_model="gemma-4-31b-it",
    agent_base_url="http://localhost:1234/v1",
    vlm_backend="local",
)
answer = oas("image.png", "What color is the bike?", config=cfg)
```

### Gemma server (separate env)

The Gemma server wraps the local exllamav3 model behind an OpenAI-compatible
`/v1/chat/completions` endpoint. It runs in its own conda env because
exllamav3 pins `pydantic==2.11.0` which conflicts with openai-agents.

```bash
# gemma env setup (one time; rebuilt 2026-10-25 on the 5090 host)
# Pin ExLlamaV3 to v0.0.29: v0.0.30+ gives Gemma-4 sliding-window layers a per-batch-slot
# fp16 cache that OOMs the 5090 with this server's Cache() call. Prebuilt sm_120 wheels
# (torch 2.11.0+cu130) live in ../__extras__/wheels/.
conda create -n gemma -c conda-forge python=3.12 -y && conda activate gemma
pip3 install torch==2.11.0 torchvision --index-url https://download.pytorch.org/whl/cu130
pip install ../__extras__/wheels/flash_attn-2.8.3.post2-cp312-cp312-linux_x86_64.whl
pip install --no-deps ../__extras__/wheels/exllamav3-0.0.29-cp312-cp312-linux_x86_64.whl
pip install transformers==5.5.4 accelerate
pip install fastapi uvicorn Pillow huggingface_hub pydantic==2.11.0 ninja formatron kbnf marisa_trie xformers

# terminal 1 — start server (loads model, serves on :1234)
conda activate gemma
export TORCH_CUDA_ARCH_LIST=12.0   # RTX 5090; the prebuilt kernels are sm_120 only
python gemma_server.py                  # default port 1234
python gemma_server.py --port 9000      # custom port

# terminal 2 — run agent against it (argus env)
conda activate argus
python -m aidan_vision \
    --agent-model gemma-4-31b-it \
    --agent-base-url http://localhost:1234/v1 \
    --vlm-backend local \
    --benchmark path/to/benchmark.json
```

## Leakage-Controlled ROI Modes

The runner supports explicit ROI tool-output modes for preregistered experiments:

- `full`: historical behavior; returns crop image plus prompt echo, source, bbox, and detector label.
- `crop_only`: primary clean treatment; returns crop image plus generic non-informative text.
- `label_only`, `bbox_only`: detector text-only leakage controls; no crop image is returned.
- `prompt_only`: echoes the agent's ROI request without a detector call or crop image.

DocVQA dry-run example with crop-only config recorded but no model calls:

```bash
conda run -n argus python -m aidan_vision.benchmarks.docvqa_run \
  --manifest path/to/manifest.json \
  --dry-run \
  --roi-output-mode crop_only \
  --max-roi-calls 3 \
  --output-dir output/docvqa_crop_only_dry
```

The generic benchmark CLI exposes the same controls:

```bash
conda run -n argus python -m aidan_vision \
  --benchmark path/to/benchmark.json \
  --roi-output-mode crop_only \
  --max-roi-calls 3
```

## Study 2 paper audit (ZoomBench + TreeBench)

`python -m aidan_vision.benchmarks.paper_audit`, registered in
`TEMP-context-visual-reasoning-prereg/pre-registration-paper-audit.md` (final 2026-11-05).
Planners (any OpenAI-compatible Chat Completions endpoint, or the OpenAI Responses API),
grounders (local HF or an OpenAI-compatible server, each with its bbox convention; the first
is primary), and every cap come from a models file that the lock freezes:
`paper_audit_models.example.json`. A planner under a further grounder runs in `<planner>@<grounder>`
and re-grounds the planner's saved query for the grounded conditions only.

The Qwen3.8 planner server runs in its own env (ExLlamaV3 1.6.6; Gemma's env stays pinned):

```bash
conda create -p ~/.conda/envs/qwen38 --override-channels -c conda-forge python=3.12
pip install torch==2.11.0 torchvision --index-url https://download.pytorch.org/whl/cu128
pip install --no-deps "https://github.com/turboderp-org/exllamav3/releases/download/v1.6.6/exllamav3-1.6.6%2Bcu128.torch2.11.0-cp312-cp312-linux_x86_64.whl"
pip install transformers==5.5.4 accelerate fastapi uvicorn Pillow huggingface_hub pydantic==2.11.0 ninja formatron kbnf marisa_trie safetensors tokenizers sentencepiece numpy
```

```bash
R=/home/aidansa/Research/vlm-reasoning/output
# 1. Dry lock: downloads both benchmarks at pinned revisions; no model access.
conda run -n argus python -m aidan_vision.benchmarks.paper_audit lock \
  --models paper_audit_models.example.json --output-dir $R/paper_audit_lock_YYYYMMDD
L="--lock-dir $R/paper_audit_lock_YYYYMMDD --lock-digest <digest> --output-dir $R/paper_audit_run_YYYYMMDD"
# 2. One planner server at a time on GPU 0, auditing into the run root:
env CUDA_VISIBLE_DEVICES=0 GEMMA_MAX_SEQ_LEN=16384 conda run -n gemma python gemma_server.py \
  --audit-dir $R/paper_audit_run_YYYYMMDD/request_audit                      # port 1234
env CUDA_VISIBLE_DEVICES=0 QWEN_MAX_SEQ_LEN=32768 ~/.conda/envs/qwen38/bin/python qwen_server.py \
  --audit-dir $R/paper_audit_run_YYYYMMDD/request_audit                      # port 1235
# 3. Smoke per planner (all grounders, GPU 1), then grounder_alone, then the gate.
env CUDA_VISIBLE_DEVICES=1 infisical run --env=dev -- conda run -n argus \
  python -m aidan_vision.benchmarks.paper_audit run $L --smoke --planner gemma   # likewise qwen38, luna
... paper_audit run $L --smoke --grounder-alone
... paper_audit gate $L
# 4. Resumable stages, each in its own tmux window (optionally --benchmark / --grounder).
... paper_audit run $L --planner gemma
... paper_audit run $L --planner qwen38
... paper_audit run $L --planner luna
... paper_audit run $L --grounder-alone
# 5. Analysis once every attempt is terminal.
... paper_audit analyze $L
```

## Locked Local ROI Probe

The V*Bench/CV-Bench probe uses commit-pinned local Gemma and Qwen snapshots.
Its CLI intentionally exposes no model, revision, endpoint, retry, timeout, or
generation-limit overrides. Run the dry validation before starting either GPU.

```bash
conda run -n argus python -m aidan_vision.benchmarks.probe_run \
  --lock-dir /home/aidan/Code/Research/vlm-reasoning/output/probe_vstar30_cv30_dry_20260731_v2 \
  --output-dir /home/aidan/Code/Research/vlm-reasoning/output/probe_vstar30_cv30_local_20260808 \
  --dry-run
```

Start the answer-model server on physical GPU 0. Request auditing is required
for the smoke gate.

```bash
env CUDA_VISIBLE_DEVICES=0 \
  TORCH_EXTENSIONS_DIR=/tmp/torch_extensions_gemma5090 \
  TORCH_CUDA_ARCH_LIST=12.0 \
  conda run -n gemma python aidan_vision/gemma_server.py \
  --host 127.0.0.1 --port 1234 \
  --audit-dir /home/aidan/Code/Research/vlm-reasoning/output/probe_vstar30_cv30_local_20260808/request_audit
```

Run the fixed two-attempt smoke on physical GPU 1. Prediction correctness does
not affect this operational gate.

```bash
env CUDA_VISIBLE_DEVICES=1 \
  conda run -n argus python -m aidan_vision.benchmarks.probe_run \
  --lock-dir /home/aidan/Code/Research/vlm-reasoning/output/probe_vstar30_cv30_dry_20260731_v2 \
  --output-dir /home/aidan/Code/Research/vlm-reasoning/output/probe_vstar30_cv30_local_20260808 \
  --smoke
```

Only after `smoke_gate.json` reports `passed: true`, run or resume the full
matrix:

```bash
env CUDA_VISIBLE_DEVICES=1 \
  conda run -n argus python -m aidan_vision.benchmarks.probe_run \
  --lock-dir /home/aidan/Code/Research/vlm-reasoning/output/probe_vstar30_cv30_dry_20260731_v2 \
  --output-dir /home/aidan/Code/Research/vlm-reasoning/output/probe_vstar30_cv30_local_20260808 \
  --continue-on-error
```

Use explicit error retry only after inspecting the preserved failed attempt:

```bash
env CUDA_VISIBLE_DEVICES=1 \
  conda run -n argus python -m aidan_vision.benchmarks.probe_run \
  --lock-dir /home/aidan/Code/Research/vlm-reasoning/output/probe_vstar30_cv30_dry_20260731_v2 \
  --output-dir /home/aidan/Code/Research/vlm-reasoning/output/probe_vstar30_cv30_local_20260808 \
  --retry-errors --continue-on-error
```

### CLI

```bash
# run benchmark (default: GPT-5.4 + OpenRouter)
python -m aidan_vision --benchmark path/to/benchmark.json

# with local models
python -m aidan_vision \
    --agent-model gemma-4-31b-it \
    --agent-base-url http://localhost:1234/v1 \
    --vlm-backend local \
    --benchmark path/to/benchmark.json
```
