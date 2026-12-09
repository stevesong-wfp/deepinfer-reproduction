#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash scripts/repro/docker-run.sh [OPTIONS] -- COMMAND [ARGS...]

Commands:
  check                     Check native extension, NPU visibility and a tiny NPU computation
  weights-check             Check the mounted model index, encoder and listed shards (CPU only)
  smoke                     Run 8-NPU generation and structured-output checks
  perf point|prefill|decode|encoder [args...]
  regression smoke|short|long|all|goldens [args...]
  quality aime|gpqa|hle [args...]
  shell [bash args...]      Open Bash, or run Bash with the supplied arguments

Options:
  --model-dir /PATH         Host -1017 checkpoint (defaults to DEEPINFER_HF_MODEL_DIR)
  --data-dir /PATH          Host eval data directory, mounted at /opt/deepinfer/eval/data
  --output-dir PATH         Host results root (defaults to this repo's sweeps/docker)
  --devices 0,1,...|none    Host NPU IDs (defaults to the IDs needed for this command)
  --image IMAGE             Local image (default deepinfer:ascend950)
  --runtime ascend|manual   Registered Ascend runtime (default), or explicit /dev mapping
  --env NAME                Forward a host environment variable without putting its value in argv
  --docker-arg ARG          Extra Docker option, one argument per occurrence
  --dry-run                 Print the command without calling Docker or creating directories

Distributed commands inherit RANK, WORLD_SIZE, MASTER_ADDR and MASTER_PORT.
Quality score-only expects OUT_DIR in /opt/deepinfer/eval/outputs inside the container.
EOF
}

die() {
    printf 'docker-run: %s\n' "$*" >&2
    exit 2
}

bind_path() {
    local source="$1" target="$2" mode="${3:-}"
    [[ "$source" != *','* ]] || die "A Docker bind path cannot contain a comma: $source"
    docker_args+=(--mount "type=bind,source=$source,target=$target${mode:+,$mode}")
}

bind_if_present() {
    if [[ -e "$1" ]]; then bind_path "$1" "${2:-$1}" readonly; fi
}

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
workdir=/opt/deepinfer
container_model=/models/DeepSeek-V4.1-Flash-1017
model=${DEEPINFER_HF_MODEL_DIR:-}
data=''
output="$root/sweeps/docker"
device_list=''
image=deepinfer:ascend950
runtime=ascend
dry=0
extra=()

while (( $# )); do
    case "$1" in
        --) shift; break ;;
        -h|--help) usage; exit 0 ;;
        --dry-run) dry=1; shift; continue ;;
        --model-dir|--data-dir|--output-dir|--devices|--image|--runtime|--env|--docker-arg)
            [[ -n "${2:-}" ]] || die "$1 needs an argument" ;;
        *) die "Unknown option $1. Put -- before the command." ;;
    esac
    case "$1" in
        --model-dir) model=$2 ;;
        --data-dir) data=$2 ;;
        --output-dir) output=$2 ;;
        --devices) device_list=$2 ;;
        --image) image=$2 ;;
        --runtime) runtime=$2 ;;
        --env)
            [[ "$2" =~ ^[a-zA-Z_][a-zA-Z0-9_]*$ ]] || die '--env takes a name, not a name=value pair.'
            extra+=(--env "$2") ;;
        --docker-arg) extra+=("$2") ;;
    esac
    shift 2
done

[[ "$runtime" == ascend || "$runtime" == manual ]] || die '--runtime must be ascend or manual.'
[[ "$image" != -* ]] || die '--image must be a Docker image name.'
if (( $# == 0 )); then usage; exit 0; fi

command=$1
shift
total=0
interactive=0
case "$command" in
    check) launch=(python docker/ascend950/device-check.py "$@"); total=1 ;;
    weights-check)
        (( $# == 0 )) || die 'weights-check uses --model-dir before -- or DEEPINFER_HF_MODEL_DIR.'
        [[ -n "$model" ]] || die 'Set --model-dir or DEEPINFER_HF_MODEL_DIR to the host checkpoint.'
        launch=(bash scripts/repro/setup.sh weights-check "$container_model") ;;
    smoke) launch=(bash scripts/repro/regression.sh smoke "$@"); total=8 ;;
    perf)
        launch=(bash scripts/repro/perf.sh "$@")
        case "${1:-}" in
            point|prefill) total=8 ;;
            decode) total=64 ;;
            encoder) total=1 ;;
        esac ;;
    regression)
        launch=(bash scripts/repro/regression.sh "$@")
        case "${1:-}" in
            smoke) total=8 ;;
            short|long|all) total=16 ;;
        esac ;;
    quality)
        launch=(bash scripts/repro/quality.sh "$@")
        if [[ -n "${1:-}" ]]; then total=${EP:-8}; fi
        for arg in "$@"; do
            if [[ "$arg" == --score-only ]]; then total=0; fi
        done ;;
    shell) launch=(bash "$@"); interactive=1 ;;
    *) die "Unknown command $command" ;;
esac
if (( ! interactive )); then
    for arg in "$@"; do
        if [[ "$arg" == -h || "$arg" == --help ]]; then total=0; fi
    done
fi

export RANK="${RANK:-0}" WORLD_SIZE="${WORLD_SIZE:-1}" DEVICE_OFFSET="${DEVICE_OFFSET:-0}"
[[ "$RANK" =~ ^(0|[1-9][0-9]*)$ && "$WORLD_SIZE" =~ ^[1-9][0-9]*$ && "$DEVICE_OFFSET" =~ ^(0|[1-9][0-9]*)$ ]] ||
    die 'RANK and DEVICE_OFFSET must be nonnegative integers, and WORLD_SIZE must be positive.'
[[ "$total" =~ ^(0|[1-9][0-9]*)$ ]] && (( RANK < WORLD_SIZE && total % WORLD_SIZE == 0 )) ||
    die 'The device count must be divisible by WORLD_SIZE, and node RANK must be less than WORLD_SIZE.'
needed=$((total / WORLD_SIZE))
if (( needed > 0 && WORLD_SIZE > 1 )); then
    case "${MASTER_ADDR:-}" in
        ''|localhost|127.*|::1|0.0.0.0) die 'Set MASTER_ADDR to the rank-0 host address reachable by every node.' ;;
    esac
fi

if [[ -z "$device_list" ]]; then
    if (( needed > 0 || interactive )); then
        device_list=${ASCEND_RT_VISIBLE_DEVICES:-}
        if [[ -z "$device_list" ]]; then
            count=$needed
            if (( interactive )); then count=8; fi
            for ((i=DEVICE_OFFSET; i<DEVICE_OFFSET+count; i++)); do device_list+="${device_list:+,}$i"; done
        fi
    else
        device_list=none
    fi
fi
if [[ "$device_list" == none ]]; then
    (( needed == 0 )) || die "$command requires $needed local NPUs."
else
    [[ "$device_list" =~ ^(0|[1-9][0-9]*)(,(0|[1-9][0-9]*))*$ ]] || die '--devices must be a comma-separated list of IDs, or none.'
    IFS=, read -r -a device_ids <<< "$device_list"
    seen=,
    for id in "${device_ids[@]}"; do
        [[ "$seen" != *",$id,"* ]] || die "Duplicate NPU ID: $id"
        seen+="$id,"
    done
    (( ${#device_ids[@]} >= needed )) || die "$command needs $needed NPUs per host; got ${#device_ids[@]}."
fi

[[ -z "$model" || "$model" == /* ]] || die '--model-dir must be an absolute host path.'
[[ -z "$data" || "$data" == /* ]] || die '--data-dir must be an absolute host path.'
if [[ "$output" != /* ]]; then output="$PWD/$output"; fi
if (( needed > 0 )) && [[ "$command" != check ]]; then
    [[ -n "$model" ]] || die 'Set --model-dir or DEEPINFER_HF_MODEL_DIR to the host checkpoint.'
fi
image_ref=$image
if (( ! dry )); then
    command -v docker >/dev/null || die 'Docker is not installed on this host.'
    image_ref=$(docker image inspect --format '{{.Id}}' "$image") \
        || die "Could not inspect local image $image. Check the Docker context or run docker-build.sh."
    [[ "$image_ref" == sha256:* ]] || die "Could not resolve a local image ID for $image."
    if [[ -n "$model" && ! -f "$model/config.json" ]]; then die "Missing checkpoint config: $model/config.json"; fi
    if [[ -n "$data" && ! -d "$data" ]]; then die "Eval data directory does not exist: $data"; fi
    if [[ "$device_list" != none ]]; then
        [[ $(uname -sm) == 'Linux aarch64' && -c /dev/davinci_manager ]] || die 'NPU runs require a Linux aarch64 host with the Ascend 950 driver loaded.'
        for id in "${device_ids[@]}"; do [[ -c "/dev/davinci$id" ]] || die "Missing /dev/davinci$id"; done
    fi
fi

docker_args=(run --rm --init --workdir "$workdir" --network host --ipc host)
if (( interactive )); then
    docker_args+=(-i)
    if [[ -t 0 && -t 1 ]]; then docker_args+=(-t); fi
fi
if [[ "$device_list" == none ]]; then
    docker_args+=(--runtime runc)
else
    docker_args+=(--ulimit memlock=-1:-1 --env "ASCEND_RT_VISIBLE_DEVICES=$device_list" --env "CUDA_VISIBLE_DEVICES=$device_list")
    if [[ "$runtime" == ascend ]]; then
        docker_args+=(--runtime ascend --env "ASCEND_VISIBLE_DEVICES=$device_list")
        bind_if_present /usr/local/Ascend/driver/tools/hccn_tool
    else
        # Manual Ascend 950 mapping follows the vendor device list. UB paths vary by host image.
        docker_args+=(--runtime runc --device /dev/davinci_manager)
        for id in "${device_ids[@]}"; do docker_args+=(--device "/dev/davinci$id"); done
        for node in /dev/hisi_hdc /dev/ummu /dev/uburma; do
            if (( dry )) || [[ -c "$node" ]]; then docker_args+=(--device "$node"); fi
        done
        if [[ -c /dev/devmm_svm ]]; then docker_args+=(--device /dev/devmm_svm); fi
        if (( ! dry )) && [[ ! -d /usr/local/Ascend/driver ]]; then die 'Missing /usr/local/Ascend/driver; use the Ascend runtime or supply the driver mount.'; fi
        bind_path /usr/local/Ascend/driver /usr/local/Ascend/driver readonly
        bind_if_present /usr/local/dcmi
        bind_if_present /etc/ascend_install.info
        npu_smi=$(command -v npu-smi || true)
        if [[ "$npu_smi" == /* ]]; then bind_if_present "$npu_smi" /usr/local/bin/npu-smi; fi
        if [[ ${ASCEND_UB_DRV_MOUNT:-True} != False ]]; then
            for path in /usr/bin/urma_admin /usr/lib64/urma /usr/lib64/libummu* /usr/lib64/liburma* /usr/lib64/libnl* \
                /usr/lib/aarch64-linux-gnu/urma /usr/lib/aarch64-linux-gnu/libummu* /usr/lib/aarch64-linux-gnu/liburma*; do
                bind_if_present "$path"
            done
        fi
    fi
    for path in /etc/hccn.conf /etc/hccl_rootinfo.json /etc/hixlep /lib/route.conf; do bind_if_present "$path"; done
fi

for name in RANK WORLD_SIZE MASTER_ADDR MASTER_PORT DEVICE_OFFSET GLOO_SOCKET_IFNAME HCCL_SOCKET_IFNAME HCCL_IF_IP \
    HCCL_CONNECT_TIMEOUT HCCL_EXEC_TIMEOUT HCCL_HOST_SOCKET_PORT_RANGE HCCL_NPU_SOCKET_PORT_RANGE \
    ASCEND_LOCAL_COMM_RES ASCEND_GLOBAL_COMM_RES ASCEND_UB_DRV_MOUNT ASCEND_RUNTIME_MOUNTS ASCEND_ALLOW_LINK; do
    if [[ -n ${!name+x} ]]; then docker_args+=(--env "$name"); fi
done
if [[ "$command" == quality ]]; then
    for name in EVAL_JUDGE_BASE_URL EVAL_JUDGE_MODEL EVAL_JUDGE_API_KEY OUT_DIR DATA_FILE EP CP N_SAMPLE LIMIT MAX_LEN \
        MAX_NUM_SEQS REASONING_EFFORT JUDGE_CONCURRENCY; do
        if [[ -n ${!name+x} ]]; then docker_args+=(--env "$name"); fi
    done
fi
if [[ -n "$model" ]]; then
    bind_path "$model" "$container_model" readonly
    docker_args+=(--env "DEEPINFER_HF_MODEL_DIR=$container_model")
fi
if [[ -n "$data" ]]; then bind_path "$data" "$workdir/eval/data"; fi
bind_path "$output/sweeps" "$workdir/sweeps"
bind_path "$output/eval/outputs" "$workdir/eval/outputs"
if (( ${#extra[@]} )); then docker_args+=("${extra[@]}"); fi
docker_args+=("$image_ref" "${launch[@]}")

printf 'Host results: %s\n' "$output"
if (( dry )); then printf 'docker'; printf ' %q' "${docker_args[@]}"; printf '\n'; exit 0; fi
printf 'Using local image %s (%s)\n' "$image" "$image_ref"
mkdir -p -- "$output/sweeps" "$output/eval/outputs"
exec docker "${docker_args[@]}"
