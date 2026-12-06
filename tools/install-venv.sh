#!/bin/bash
set -ux
/opt/qwen4/tools/bin/pip -q install uv
UV=/opt/qwen4/tools/bin/uv
$UV venv -p 3.12 /opt/qwen4/venv
. /opt/qwen4/venv/bin/activate
$UV pip install -U vllm --pre --extra-index-url https://wheels.vllm.ai/nightly --index-strategy unsafe-best-match
python -c "import vllm, torch; print(\"VLLM\", vllm.__version__, \"TORCH\", torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_capability())"
pip list 2>/dev/null | grep -i -E "^(vllm|torch|flashinfer|triton|transformers|xgrammar|fla|flash)" ; $UV pip list 2>/dev/null | grep -i -E "^(vllm|torch|flashinfer|triton|transformers|xgrammar|flash)"
echo INSTALL DONE
