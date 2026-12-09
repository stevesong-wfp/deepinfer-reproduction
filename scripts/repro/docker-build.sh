#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash scripts/repro/docker-build.sh [--image NAME] [--base IMAGE] [--jobs N] [--dry-run]
Build the committed checkout, including its pinned Ascend vendor submodules, for Linux arm64.
Image tag defaults to deepinfer:ascend950. --base overrides the pinned Ubuntu CANN developer image.
Commit code changes before building. No checkpoints, private Git configuration, or working-tree files are sent to the builder.
EOF
}

die() { printf 'docker-build: %s\n' "$*" >&2; exit 2; }

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$root"
image=deepinfer:ascend950
base=''
jobs=${MAX_JOBS:-8}
dry=0
while (( $# )); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --dry-run) dry=1; shift; continue ;;
        --image|--base|--jobs) [[ -n ${2:-} ]] || die "Missing argument for $1" ;;
        *) die "Unknown option $1" ;;
    esac
    case "$1" in
        --image) image=$2 ;;
        --base) base=$2 ;;
        --jobs) jobs=$2 ;;
    esac
    shift 2
done
[[ "$jobs" =~ ^[1-9][0-9]*$ ]] || die '--jobs must be a positive integer.'
[[ "$image" != -* ]] || die '--image must be a Docker tag.'

revision=$(git rev-parse --verify HEAD)
git cat-file -e "${revision}:docker/ascend950/Dockerfile" 2>/dev/null || die 'Commit the Docker files before building.'
build=(docker build --platform linux/arm64 --progress plain --tag "$image"
       --build-arg "MAX_JOBS=$jobs" --build-arg "SOURCE_REVISION=$revision")
if [[ -n "$base" ]]; then build+=(--build-arg "CANN_BASE=$base"); fi
printf 'Building %s from %s\n' "$image" "$revision"
if (( dry )); then
    printf ' %q' "${build[@]}" '<temporary context from Git HEAD>'; printf '\n'
    exit 0
fi

[[ $(uname -s) == Linux && $(uname -m) == aarch64 ]] || die 'Build on a native Linux aarch64 Docker host.'
docker info >/dev/null
if [[ $(git rev-parse --is-shallow-repository) == true ]]; then die 'Full Git history is needed for the snapshot. Run git fetch --unshallow.'; fi

context=$(mktemp -d)
trap 'rm -rf -- "$context"' EXIT
git bundle create "$context/source.bundle" HEAD
git show "${revision}:docker/ascend950/Dockerfile" >"$context/Dockerfile"
"${build[@]}" "$context"
docker image inspect --format 'Built image {{.Id}} ({{.Os}}/{{.Architecture}})' "$image"
