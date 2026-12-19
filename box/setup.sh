#!/usr/bin/env bash
# Set up a GPU box the way this study's was on 19 Dec 2026, then serve with box/serve.sh.
#
# The box: a CloudRift VM, 1x RTX PRO 6000 Blackwell Workstation (96 GB), Ubuntu 24.04.1, NVIDIA driver 580.159.03 and
# the CUDA 13.3 toolkit preinstalled, NVIDIA's apt repository already configured. This script is reconstructed from the
# box's own records, copied to results/environment/ before it was terminated: apt-compat.log and apt-upgrade.log
# (packages), vllm-install.log and pip-freeze.txt (the venv; pip-freeze.txt is the authority), models.txt (the
# Hugging Face revision of every file downloaded) and box.txt (hardware, driver, CUDA packages).
#
#   # from the laptop, in this repo
#   tar cf - box determinism kld polling spec strength agentic/cc_replay.py agentic/notools_raw.py \
#     | ssh glimmer 'mkdir -p ~/lab && tar xf - -C ~/lab'
#   ssh glimmer 'bash ~/lab/box/setup.sh'          # BF16=0 skips the 60 GB reference checkpoint
#   ssh -N -L 18001:127.0.0.1:18000 glimmer &      # the tunnel the laptop-side scripts expect
#
# Downloads about 80 GB: NVFP4 17.4 GB, its DFlash-2 drafter 1.9 GB, BF16 59.6 GB. The BF16 checkpoint is needed only
# for the reference runs (the KLD study and the BF16 rows of the determinism test). No Hugging Face token is needed.
set -euo pipefail
BF16=${BF16:-1}

# python3.12-dev: Triton and torch.compile build against Python.h (apt-upgrade.log: 3.12.3-1ubuntu0.19).
# cuda-compat-13-2: vLLM 0.35.0's wheels are built with CUDA 13.2 and the driver speaks 13.0; NVIDIA's forward
# compatibility library (595.112.13) supports this card without a driver upgrade or reboot. serve.sh puts it on
# LD_LIBRARY_PATH; nothing else on the box uses it.
sudo apt-get update
sudo apt-get install -y python3.12-dev cuda-compat-13-2

# uv 0.14.0, and two uv tools: the Hugging Face CLI 2.8.0 and LLMTraceFX 1.66.0 (box/phase2.sh drives its optimizer).
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
# shellcheck disable=SC1091
. "$HOME/.local/bin/env"
uv tool install "huggingface-hub[hf-xet]==2.8.0"
uv tool install "llmtracefx[yaml]==1.66.0"

# vLLM 0.35.0 from PyPI with PyTorch 2.14.0+cu132 (200 packages, vllm-install.log), then FlashInfer's prebuilt cubins
# and JIT cache for CUDA 13.0 (the 8 further packages in pip-freeze.txt), so the first start does not compile them.
uv venv ~/vllm-env --python 3.12
uv pip install -p ~/vllm-env vllm==0.35.0 --torch-backend=cu132
uv pip install -p ~/vllm-env flashinfer-cubin==0.7.6.post1 "flashinfer-jit-cache==0.7.6.post1+cu130" \
  --extra-index-url https://flashinfer.ai/whl/cu130

# Muse Glimmer support: the release's muse_glimmer.py replaced by the one in vllm-project/vllm#75696 (commit 9a768a06),
# kept here as box/vllm-pr75696/muse_glimmer.py; box/vllm-0.35.0-stock-*.py are the files it ships with, for diffing.
site=$(~/vllm-env/bin/python -c 'import vllm, os; print(os.path.dirname(vllm.__file__))')
install -m 644 ~/lab/box/vllm-pr75696/muse_glimmer.py "$site/model_executor/models/muse_glimmer.py"
echo "011a7fa301754b0c  $site/model_executor/models/muse_glimmer.py (expected sha256 prefix)"
sha256sum "$site/model_executor/models/muse_glimmer.py" | cut -c1-16

# The checkpoints, at the revisions this study used (results/environment/models.txt).
mkdir -p ~/models
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4 --revision 10be8b0abc62ea899ac715f7d9ad29517b203604 \
  --local-dir ~/models/NVFP4 2>&1 | tee ~/models/download.log
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant --revision 29586efd3008f8df8f0c6fd573ec283e3cd85e43 \
  --local-dir ~/models/NVFP4-assistant 2>&1 | tee -a ~/models/download.log
if [ "$BF16" = 1 ]; then
  hf download meta-models/Muse-Glimmer-1.5-30B --revision 4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa \
    --local-dir ~/models/BF16 2>&1 | tee ~/models/download-bf16.log
fi

echo "done: CKPT=NVFP4 DFLASH=1 PREFIX=1 ~/lab/box/serve.sh starts the as-served configuration on 127.0.0.1:18000"
