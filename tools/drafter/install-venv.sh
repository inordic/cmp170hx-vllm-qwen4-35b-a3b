#!/bin/bash
# The drafter-training venv (/opt/drafter/venv), separate from vLLM's. As installed on 2026-12-05.
# NeMo AutoModel 0.7.0 is installed without its dependencies; only its DFlash2 modules are used (train.py, dmodel.py).
set -eu
U=/opt/qwen4/tools/bin/uv
$U venv -q /opt/drafter/venv --python /usr/bin/python3.12
export VIRTUAL_ENV=/opt/drafter/venv
$U pip install -q "torch==2.14.0" "triton==3.8.0" --index-url https://download.pytorch.org/whl/cu130 --extra-index-url https://pypi.org/simple
$U pip install -q "transformers==5.25.1" safetensors torchao torchdata datasets pillow huggingface_hub pyyaml numpy packaging \
  fsspec tqdm pydantic pyarrow pandas
$U pip install -q --no-deps "nemo_automodel==0.7.0"
/opt/drafter/venv/bin/python -c "from nemo_automodel.components.speculative.dflash.dflash2_core import DFlash2TrainerModule; print('drafter venv OK')"
