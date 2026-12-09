#!/usr/bin/env bash
set -euo pipefail

revision=${1:?expected source revision}
test "$(git rev-parse HEAD)" = "$revision"
printf '[PASS] Image checkout %s\n' "$revision"

python -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version; print(sys.version)'
if [[ ${CANN_VERSION:-} != '' ]]; then printf 'CANN: %s\n' "$CANN_VERSION"; fi
command -v bisheng
python -m pip check
python - <<'PY'
from importlib.metadata import version
from importlib.util import find_spec

for package in ("torch", "torch-npu", "datasets"):
    print(f"{package} {version(package)}")
for module in ("deep_select", "flash_mla", "deep_ep", "deep_gemm"):
    if find_spec(module) is None:
        raise SystemExit(f"Missing vendor module: {module}")
print("[PASS] Python, CANN compiler, and vendor packages")
PY

native=$(find -L deepinfer/_so/ascend-aarch64 -maxdepth 1 -type f -name '_C*.so' -print -quit)
[[ -n "$native" ]] || { printf 'Missing DeepInfer native extension.\n' >&2; exit 1; }
LC_ALL=C readelf -h "$native" | awk '/Machine:/ && /AArch64/ { found = 1 } END { exit !found }'
printf '[PASS] AArch64 native extension %s\n' "$native"

python examples/offline_inference.py --help >/dev/null
printf '[PASS] Offline CLI starts without NPU or weights\n'
