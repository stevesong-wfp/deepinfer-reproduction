#!/usr/bin/env bash

repro_die() {
    printf 'Error: %s\n' "$*" >&2
    exit 2
}

# Shared by the two launchers. Measure the same mapping that examples/_config.py
# uses before it imports torch, so a visibility mask cannot silently be widened.
repro_configure_ascend() {
    local ep="$1" cp="$2" dry_run="$3" requested="$4" devices
    local -a selected
    export DEEPINFER_ACCELERATOR=ascend
    export RANK="${RANK:-0}" WORLD_SIZE="${WORLD_SIZE:-1}" DEVICE_OFFSET="${DEVICE_OFFSET:-0}"
    export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
    [[ "$RANK" =~ ^(0|[1-9][0-9]*)$ && "$WORLD_SIZE" =~ ^[1-9][0-9]*$ && "$DEVICE_OFFSET" =~ ^(0|[1-9][0-9]*)$ ]] ||
        repro_die 'RANK and DEVICE_OFFSET must be nonnegative integers; WORLD_SIZE must be a positive integer.'
    (( RANK < WORLD_SIZE && ep % (WORLD_SIZE * cp) == 0 )) ||
        repro_die "Expected RANK < WORLD_SIZE and EP=$ep divisible by WORLD_SIZE=$WORLD_SIZE × CP=$cp."
    if (( WORLD_SIZE > 1 )); then
        case "${MASTER_ADDR:-}" in
            ''|localhost|127.*|::1|0.0.0.0)
                repro_die 'Set MASTER_ADDR to the address of the rank-0 host reachable by every node.' ;;
        esac
    fi
    export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
    requested="${requested:-${ASCEND_RT_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-}}}"
    if [[ -n "$requested" && ! "$requested" =~ ^(0|[1-9][0-9]*)(,(0|[1-9][0-9]*))*$ ]]; then
        repro_die 'The visible Ascend list must contain comma-separated device IDs, such as 0,1,2,3,4,5,6,7.'
    fi
    if [[ -n "$requested" ]]; then
        IFS=, read -r -a selected <<< "$requested"
        (( ${#selected[@]} >= ep / WORLD_SIZE )) ||
            repro_die "This mode requires $((ep / WORLD_SIZE)) NPUs per node, but only ${#selected[@]} were listed."
    fi
    if (( dry_run )); then
        devices="${requested:-<auto-discovered>}"
    else
        devices="$(python - "$ep" "$cp" "$WORLD_SIZE" "$RANK" "$DEVICE_OFFSET" "$requested" <<'PY'
import platform
import sys
from pathlib import Path

if sys.version_info[:2] != (3, 12):
    raise SystemExit('Activate the Python 3.12 environment built for DeepInfer.')
if platform.system() != 'Linux' or platform.machine() not in {'aarch64', 'arm64'}:
    raise SystemExit('The Ascend 950 runtime needs Linux aarch64.')

from deep_cluster.hardware import accelerator_kind, get_actual_num_gpus

ep, cp, nodes, rank, offset = map(int, sys.argv[1:6])
requested = sys.argv[6]
if accelerator_kind() != 'ascend':
    raise SystemExit('The Ascend 950 runtime needs Linux aarch64 and /dev/davinci_manager.')
physical = get_actual_num_gpus()
per_node = ep // nodes
if physical < per_node:
    raise SystemExit(f'This mode needs {per_node} local NPUs; DeepInfer discovered {physical} physical devices.')
devices = [
    offset + (engine_rank * cp % physical // cp) * cp + cp_rank
    for engine_rank in range(rank * per_node // cp, (rank + 1) * per_node // cp)
    for cp_rank in range(cp)
]
if len(set(devices)) != per_node or max(devices) >= physical:
    raise SystemExit(f'DeepInfer device mapping {devices} is incompatible with this host; check DEVICE_OFFSET and topology.')
missing = [device for device in devices if not Path(f'/dev/davinci{device}').exists()]
if missing:
    raise SystemExit(f'Missing device nodes for the assigned Ascend IDs {missing}.')
if requested and not set(devices).issubset(map(int, requested.split(','))):
    raise SystemExit(f'DeepInfer would use Ascend device IDs {devices}, outside the requested list {requested}. Check DEVICE_OFFSET and topology.')
print(','.join(map(str, devices)))
PY
)" || repro_die 'Ascend preflight failed.'
        export ASCEND_RT_VISIBLE_DEVICES="$devices" CUDA_VISIBLE_DEVICES="$devices"
        if [[ -n "${DEEPINFER_HF_MODEL_DIR:-}" && ! -f "${DEEPINFER_HF_MODEL_DIR}/config.json" ]]; then
            repro_die 'DEEPINFER_HF_MODEL_DIR must point to the local HF checkpoint directory containing config.json.'
        fi
    fi
    printf 'Ascend topology: EP=%s CP=%s DP=%s nodes=%s node rank=%s local NPUs=%s IDs=%s MASTER_ADDR=%s\n' \
        "$ep" "$cp" "$((ep / cp))" "$WORLD_SIZE" "$RANK" "$((ep / WORLD_SIZE))" "$devices" "$MASTER_ADDR"
    printf 'Checkpoint: %s\n' "${DEEPINFER_HF_MODEL_DIR:-deepseek-ai/DeepSeek-V4.1-Flash-1017 (HF cache or download)}"
}

repro_print_command() {
    printf ' %q' "$@"
    printf '\n'
}

repro_perf_usage() {
    cat <<'EOF'
Usage: scripts/repro/perf.sh {point|prefill|decode|encoder} [--tag TAG] [--devices 0,1,...] [--profile] [--dry-run]

  point    One 8-NPU benchmark at 32K context; prints prefill and decode metrics.
  prefill  Official 128K Ascend prefill sweep on one 8-NPU node.
  decode   Official 128K Ascend decode sweep on 64 NPUs in one scale-up domain.
  encoder  Official vision encoder sweep on one NPU.

--profile enables trace export for point only. Sweeps disable runtime profiling.
For multi-node decode, run once per node with the same --tag, WORLD_SIZE,
MASTER_ADDR and MASTER_PORT, and a distinct node RANK (starting at zero).
Set DEEPINFER_HF_MODEL_DIR to a local -1017 checkpoint to avoid a download.
EOF
}

repro_perf_summary() {
    python - "$1" "$2" <<'PY'
import json
import sys
from pathlib import Path

mode, path = sys.argv[1:]
records = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
if not records:
    raise SystemExit(f'No rank-0 results were written to {path}.')
print('\nAscend 950 benchmark results')
for row in records:
    if mode in {'point', 'prefill'}:
        tokens = row.get('prefill_tokens_per_s_per_gpu')
        prefix = f"Prefill chunk={row['prefill_batch_size']}:"
        if tokens is None:
            print(f'{prefix} N/A (no clean steady-state interval)')
        else:
            ms = 1000 * row['prefill_window_seconds'] / row['prefill_window_steps']
            print(f'{prefix} {tokens:,.1f} non-cached tokens/s/NPU, {ms:.2f} ms/step')
    if mode in {'point', 'decode'}:
        sps = row.get('decode_avg_sps')
        prefix = f"Decode requests/rank={row['decode_num_requests']}:"
        if sps is None:
            print(f'{prefix} N/A (no clean steady-state interval)')
        else:
            acceptance = 0.75 if mode == 'decode' else 1.0
            user_tps = sps * (1 + row['nextn'] * acceptance)
            per_npu = user_tps * row['decode_num_requests'] / row['cp']
            print(f"{prefix} {sps:.2f} steps/s, max {row['decode_max_step_ms']:.2f} ms/step, "
                  f'{per_npu:,.1f} tokens/s/NPU, {user_tps:.1f} tokens/s/user (assumed draft acceptance {acceptance:.0%})')
    if mode == 'encoder':
        print(f"Encoder images/batch={row['num_images']}: {row['encoder_avg_ms']:.2f} ms/batch, "
              f"{row['encoder_images_per_s_per_gpu']:.1f} images/s/NPU, "
              f"{row['encoder_tokens_per_s_per_gpu']:,.1f} equivalent LLM tokens/s/NPU")
print(f'Raw JSONL: {path}')
PY
}

repro_perf_main() {
    case "${1:-}" in
        -h|--help|'') repro_perf_usage; return ;;
        point|prefill|decode|encoder) ;;
        *) repro_die "Unknown mode: $1" ;;
    esac
    local mode="$1" tag='' requested='' dry=0 profile=0 ep root output logs
    local -a command
    shift
    while (( $# )); do
        case "$1" in
            --tag) [[ -n "${2:-}" ]] || repro_die 'Missing --tag value.'; tag="$2"; shift ;;
            --devices) [[ -n "${2:-}" ]] || repro_die 'Missing --devices value.'; requested="$2"; shift ;;
            --dry-run) dry=1 ;;
            --profile) profile=1 ;;
            -h|--help) repro_perf_usage; return ;;
            *) repro_die "Unknown option: $1" ;;
        esac
        shift
    done
    if (( profile )) && [[ "$mode" != point ]]; then
        repro_die '--profile applies to the point mode.'
    fi

    root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
    if [[ -n "${DEEPINFER_HF_MODEL_DIR:-}" && "$DEEPINFER_HF_MODEL_DIR" != /* ]]; then
        export DEEPINFER_HF_MODEL_DIR="$PWD/$DEEPINFER_HF_MODEL_DIR"
    fi
    cd "$root"
    case "$mode" in
        point|prefill) ep=8 ;;
        decode) ep=64 ;;
        encoder) ep=1 ;;
    esac
    if [[ "$mode" != decode && "${WORLD_SIZE:-1}" != 1 ]]; then
        repro_die "$mode runs on one node. Set WORLD_SIZE=1 and RANK=0."
    fi
    if [[ "${WORLD_SIZE:-1}" != 1 && -z "$tag" ]]; then
        repro_die 'Pass the same --tag on every node for multi-node decode.'
    fi
    tag="${tag:-ascend-${mode}-$(date -u +%Y%m%dT%H%M%SZ)}"
    [[ "$tag" =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] || repro_die 'Use a tag consisting of letters, digits, dots, dashes or underscores.'

    repro_configure_ascend "$ep" 1 "$dry" "$requested"
    export MASTER_PORT="${MASTER_PORT:-29500}"
    [[ "$MASTER_PORT" =~ ^[1-9][0-9]*$ ]] && (( MASTER_PORT > 50 && MASTER_PORT <= 65530 )) ||
        repro_die 'MASTER_PORT must be an integer between 51 and 65530.'
    output="$root/sweeps/$tag"
    logs="$output/rank-$RANK"
    case "$mode" in
        point)
            command=(env "PROFILE=$profile" DEEPINFER_USE_NEXTN_DECODE=5 DEEPINFER_ENABLE_MTP_VARLEN=0
                DEEPINFER_OVERRIDE_NUM_EXTRA_EXPERTS=32 DEEPINFER_BATCH_INVARIANT=0 DEEPINFER_ZERO_OVERHEAD_SCHEDULING=1
                python -u examples/benchmark.py --ep 8 --cp 1 --max_model_len 65536
                --tracing_path "$logs/traces" --result_jsonl "$output/results.jsonl") ;;
        prefill)
            command=(env DEEPINFER_USE_NEXTN_DECODE=5 DEEPINFER_OVERRIDE_NUM_EXTRA_EXPERTS=32
                DEEPINFER_BATCH_INVARIANT=0 DEEPINFER_ZERO_OVERHEAD_SCHEDULING=1
                bash examples/sweep/run_sweep.sh prefill "$tag" 131072
                --sweep_values 2048 4096 8192 16384 32768 --ep 8 --cp 1 --non_cached_tokens 4096 --decode_num_requests 64) ;;
        decode)
            command=(env DEEPINFER_OVERRIDE_NUM_EXTRA_EXPERTS=64 DEEPINFER_BATCH_INVARIANT=0 DEEPINFER_ZERO_OVERHEAD_SCHEDULING=1
                bash examples/sweep/run_sweep.sh decode "$tag" 131072 3 0.75
                --sweep_values 8 16 32 64 128 256 --ep 64 --cp 1 --yoco_clip 0 --prefill_batch_size 32768) ;;
        encoder)
            command=(bash examples/sweep/run_sweep.sh encoder "$tag"
                --sweep_values 1 2 4 8 16 32 --dp 1 --image_size 800 800 --warmup 3 --repeats 10) ;;
    esac
    printf 'Command:'; repro_print_command "${command[@]}"
    printf 'Output directory: %s\n' "$output"
    if (( dry )); then return; fi
    if (( RANK == 0 )) && [[ -e "$output/results.jsonl" ]]; then
        repro_die "Results already exist for $tag; choose a fresh --tag."
    fi
    mkdir -p "$output"
    mkdir "$logs" || repro_die "A log directory for this rank already exists; choose a new --tag."
    "${command[@]}" 2>&1 | tee "$logs/run.log"
    if (( RANK == 0 )); then
        repro_perf_summary "$mode" "$output/results.jsonl" | tee "$output/summary.txt"
    else
        printf 'Results and plots are written on rank 0. Local log: %s/run.log\n' "$logs"
    fi
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    set -euo pipefail
    repro_perf_main "$@"
fi
