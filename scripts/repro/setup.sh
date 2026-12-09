#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$root"

model_id=deepseek-ai/DeepSeek-V4.1-Flash-1017
model_revision=08c8657f02291e11b6f6b63e0e16014f8e748518
venv=${DEEPINFER_VENV:-"$root/.venv"}

usage() {
    cat <<'EOF'
Usage: bash scripts/repro/setup.sh {check [checkpoint-dir]|build|weights <checkpoint-dir>|weights-check <checkpoint-dir>}
  check    Print local Ascend devices and check the Linux and build toolchain.
  build    Build the pinned upstream project in .venv (override with DEEPINFER_VENV).
  weights  Download the pinned official Hugging Face checkpoint (about 510 GB).
  weights-check  Verify checkpoint files and indexed shard presence without an NPU.
Optional: CANN_ENV_FILE points to the CANN set_env.sh supplied by the host.
EOF
}

die() { printf 'Error: %s\n' "$*" >&2; exit 1; }

load_cann() {
    local cann_env=${CANN_ENV_FILE:-/usr/local/Ascend/ascend-toolkit/set_env.sh}
    if [[ -n ${CANN_ENV_FILE:-} && ! -r $cann_env ]]; then
        die "CANN_ENV_FILE is not readable: $cann_env"
    fi
    if [[ -r $cann_env ]]; then
        set +u
        # shellcheck disable=SC1090
        source "$cann_env"
        set -u
    fi
    export DEEPINFER_ACCELERATOR=ascend
}

check_host() {
    [[ $(uname -s) == Linux && $(uname -m) == aarch64 ]] || die "Ascend build requires a Linux aarch64 host."
    load_cann
    local tool compiler version
    for tool in python3.12 git npu-smi bisheng; do
        command -v "$tool" >/dev/null || die "Missing $tool. Load the server's CANN 9.3 environment and Python 3.12."
    done
    for compiler in "${CC:-gcc}" "${CXX:-g++}"; do
        command -v "$compiler" >/dev/null || die "Missing $compiler (GCC/G++ 13 or later required)."
        version=$("$compiler" -dumpfullversion -dumpversion)
        [[ $version =~ ^[0-9]+ ]] && (( ${version%%.*} >= 13 )) || die "GCC/G++ 13 or later required; $compiler reports $version."
        printf '%s %s\n' "$compiler" "$version"
    done
    python3.12 --version
    printf 'Bisheng: %s\n' "$(command -v bisheng)"
    printf 'Check that the reported devices are Ascend 950DT and the loaded CANN release is 9.3.\n'
    npu-smi info
}

check_checkpoint() {
    local checkpoint=$1
    "${2:-$(command -v python3.12)}" - "$checkpoint" <<'PY'
import json
import sys
from pathlib import Path

checkpoint = Path(sys.argv[1]).resolve()
for name in ("config.json", "model.safetensors.index.json", "encoding/encoding.py"):
    if not (checkpoint / name).is_file():
        raise SystemExit(f"Missing {name} in {checkpoint}")
index = json.loads((checkpoint / "model.safetensors.index.json").read_text())
shards = set(index["weight_map"].values())
if not shards:
    raise SystemExit(f"No safetensors shards in {checkpoint}")
missing = sorted(name for name in shards if not (checkpoint / name).is_file())
if missing:
    raise SystemExit(f"Missing {len(missing)} safetensors shards in {checkpoint}, including {missing[0]}")
print(f"Found checkpoint config, encoder and {len(shards)} indexed shards at {checkpoint}")
PY
}

case ${1:---help} in
    check)
        (( $# <= 2 )) || die 'Usage: setup.sh check [checkpoint-dir]'
        check_host
        if [[ -n ${2:-${DEEPINFER_HF_MODEL_DIR:-}} ]]; then
            check_checkpoint "${2:-$DEEPINFER_HF_MODEL_DIR}"
        fi
        ;;
    build)
        (( $# == 1 )) || die 'Usage: setup.sh build'
        check_host
        if [[ ! -x $venv/bin/python ]]; then
            python3.12 -m venv "$venv"
        fi
        export PATH="$venv/bin:$PATH"
        python -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version'
        bash ./build.sh
        python -c 'from deepinfer._C.engine import Scheduler; print("DeepInfer native extension imports successfully")'
        printf 'Before running benchmarks, activate the environment with: source %q\n' "$venv/bin/activate"
        ;;
    weights)
        (( $# == 2 )) || die 'Usage: setup.sh weights <checkpoint-dir>'
        [[ -x $venv/bin/python ]] || die "Build the .venv first or set DEEPINFER_VENV."
        "$venv/bin/python" - "$model_id" "$model_revision" "$2" <<'PY'
import sys
from huggingface_hub import snapshot_download

repo_id, revision, local_dir = sys.argv[1:]
print(f"Downloading {repo_id}@{revision} into {local_dir} (about 510 GB)", flush=True)
snapshot_download(repo_id, revision=revision, local_dir=local_dir)
PY
        check_checkpoint "$2" "$venv/bin/python"
        checkpoint=$(cd -- "$2" && pwd)
        printf 'In each benchmark shell: export DEEPINFER_HF_MODEL_DIR=%q\n' "$checkpoint"
        ;;
    weights-check)
        (( $# == 2 )) || die 'Usage: setup.sh weights-check <checkpoint-dir>'
        check_checkpoint "$2" python3.12
        printf '[PASS] Checkpoint files are present.\n'
        ;;
    -h|--help) usage ;;
    *) usage >&2; exit 2 ;;
esac
