#!/usr/bin/env bash
# Called from the first cell of every notebook (cwd = repo root).
# Idempotent: re-running in the same Colab session is fast.
set -euo pipefail

if [ ! -f /tmp/.t2s_installed ]; then
  echo "[bootstrap] installing GPU deps (vllm / trl / peft ...), takes ~3-5 min the first time"
  pip uninstall -y -q torchao 2>/dev/null || true
  pip install -q -r requirements-colab.txt
  pip install -q -e .
  touch /tmp/.t2s_installed
else
  pip install -q -e . --no-deps
fi

export T2S_ROOT="${T2S_ROOT:-/content/drive/MyDrive/text2sql_rl}"
mkdir -p "$T2S_ROOT"/{data,ckpt,runs,synth}

python - <<'EOF'
import torch, importlib
print("[bootstrap] GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE")
for m in ["vllm", "trl", "peft", "transformers"]:
    try:
        print(f"[bootstrap] {m}=={importlib.import_module(m).__version__}")
    except Exception as e:
        print(f"[bootstrap] {m}: import failed: {e}")
EOF
