#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$script_dir/perf.sh"

usage() {
    cat <<'EOF'
Usage: scripts/repro/regression.sh {smoke|short|long|all|goldens} [--tag TAG] [--devices 0,1,...] [--dry-run]

  smoke    8 Ascend 950 NPUs on one node: text/VL generation and structured output.
           Prints sampled output, token count, draft acceptance and decode PPL.
  short    16 Ascend 950 NPUs: official EP16/CP8/DP2 decode-PPL and structured-output regression.
  long     Same 16 NPUs: official 16,389-input, 4,096-output decode-PPL regression.
  all      Both official tests in sequence; run short first to warm up compilation caches.
  goldens  Print the shipped Ascend expected values; no NPU required.

For 2x8 run on both nodes with WORLD_SIZE=2, RANK=0/1, and the same MASTER_ADDR.
The upstream short test pins DEVICE_OFFSET=0 and MASTER_PORT=23333 (TCP port 23283).
Set DEEPINFER_HF_MODEL_DIR to the matching local -1017 checkpoint to avoid a download.
EOF
}

print_goldens() {
    python3 - "$1" <<'PY'
import json
import sys
from pathlib import Path

requested = sys.argv[1]
goldens = Path('tests/models/offline_decode_ppl.json')
data = json.loads(goldens.read_text())['ascend']
print(f'Published Ascend decode PPL fingerprints ({goldens}, EP16/CP8/DP2)')
for workload, ranks in data.items():
    if requested in {workload, 'all', 'goldens'}:
        for rank, values in ranks.items():
            print(f'  {workload} DP {rank}: {values}')
PY
}

case "${1:-}" in
    -h|--help|'') usage; exit 0 ;;
    smoke|short|long|all|goldens) mode="$1" ;;
    *) repro_die "Unknown mode: $1" ;;
esac
shift
tag='' requested='' dry=0
while (( $# )); do
    case "$1" in
        --tag) [[ -n "${2:-}" ]] || repro_die 'Missing --tag value.'; tag="$2"; shift ;;
        --devices) [[ -n "${2:-}" ]] || repro_die 'Missing --devices value.'; requested="$2"; shift ;;
        --dry-run) dry=1 ;;
        -h|--help) usage; exit 0 ;;
        *) repro_die "Unknown option: $1" ;;
    esac
    shift
done

if [[ -n "${DEEPINFER_HF_MODEL_DIR:-}" && "$DEEPINFER_HF_MODEL_DIR" != /* ]]; then
    export DEEPINFER_HF_MODEL_DIR="$PWD/$DEEPINFER_HF_MODEL_DIR"
fi
repo_root="$(cd -- "$script_dir/../.." && pwd)"
cd "$repo_root"
if [[ "$mode" == goldens ]]; then
    print_goldens "$mode"
    exit 0
fi

tag="${tag:-ascend-${mode}-$(date -u +%Y%m%dT%H%M%SZ)}"
[[ "$tag" =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] || repro_die 'Use a tag consisting of letters, digits, dots, dashes or underscores.'
if [[ "$mode" == smoke ]]; then
    [[ "${WORLD_SIZE:-1}" == 1 ]] || repro_die 'Smoke runs on one node. Set WORLD_SIZE=1 and RANK=0.'
    repro_configure_ascend 8 1 "$dry" "$requested"
    command=(python -u examples/offline_inference.py --ep 8 --cp 1 --check_structured_output)
else
    if [[ "$mode" != long && "${DEVICE_OFFSET:-0}" != 0 ]]; then
        repro_die 'The official short workload fixes DEVICE_OFFSET=0. Use the first device group.'
    fi
    repro_configure_ascend 16 8 "$dry" "$requested"
    export DEEPINFER_DECODE_PPL_GOLDEN="$repo_root/tests/models/offline_decode_ppl.json"
    command=(python -u -m pytest -v -s)
    if [[ "$mode" == short || "$mode" == all ]]; then
        command+=(tests/models/test_offline_inference.py::test_offline_inference)
    fi
    if [[ "$mode" == long || "$mode" == all ]]; then
        command+=(tests/models/test_offline_inference_long.py::test_offline_inference_long_decode_ppl)
    fi
fi
logs="$repo_root/sweeps/$tag/rank-$RANK"
printf 'Command:'; repro_print_command "${command[@]}"
printf 'Log: %s/run.log\n' "$logs"
if (( dry )); then exit 0; fi

mkdir -p "$(dirname "$logs")"
mkdir "$logs" || repro_die 'A log directory for this rank already exists; choose a fresh --tag.'
{
    if [[ "$mode" != smoke ]]; then print_goldens "$mode"; fi
    "${command[@]}"
    if [[ "$mode" == smoke ]]; then
        printf '\nPASS: generation, regex/JSON/EBNF structure and EOS checks.\n'
    else
        printf '\nPASS: this node matched the shipped %s decode-PPL values exactly.\n' "$mode"
    fi
} 2>&1 | tee "$logs/run.log"
