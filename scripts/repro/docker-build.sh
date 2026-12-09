#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash scripts/repro/docker-build.sh [--image NAME] [--base IMAGE | --quay | --local-base IMAGE]
                                          [--jobs N] [--legacy] [--dry-run]
Build the committed checkout, including its pinned Ascend vendor submodules, for Linux arm64.
Image tag defaults to deepinfer:ascend950. --base overrides the pinned Ubuntu CANN developer image.
--quay selects the same official ARM64 image on Quay instead of Docker Hub.
--local-base uses an image already loaded in this daemon. Package downloads still need network access.
Commit code changes before building. No checkpoints, private Git configuration, or working-tree files are sent to the builder.
Buildx uses explicit --load. If Buildx is unavailable, use the native ARM64 Docker builder.
--legacy (or DOCKER_BUILDKIT=0) selects the native classic builder explicitly.
Neither path requires Docker daemon experimental mode. Build logs are saved under logs/.
EOF
}

die() { printf 'docker-build: %s\n' "$*" >&2; exit 2; }

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$root"
image=deepinfer:ascend950
base=''
base_mode=''
jobs=${MAX_JOBS:-8}
dry=0
legacy=0
while (( $# )); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --dry-run) dry=1; shift; continue ;;
        --legacy) legacy=1; shift; continue ;;
        --quay|--base|--local-base)
            [[ -z "$base_mode" ]] || die 'Choose one of --base, --quay, or --local-base.'
            base_mode=$1
            if [[ $1 == --quay ]]; then shift; continue; fi
            [[ -n ${2:-} && $2 != -* ]] || die "Missing argument for $1" ;;
        --image|--jobs) [[ -n ${2:-} ]] || die "Missing argument for $1" ;;
        *) die "Unknown option $1" ;;
    esac
    case "$1" in
        --image) image=$2 ;;
        --base|--local-base) base=$2 ;;
        --jobs) jobs=$2 ;;
    esac
    shift 2
done
[[ "$jobs" =~ ^[1-9][0-9]*$ ]] || die '--jobs must be a positive integer.'
[[ "$image" != -* ]] || die '--image must be a Docker tag.'

revision=$(git rev-parse --verify HEAD)
for file in docker/ascend950/Dockerfile docker/ascend950/entrypoint.sh docker/ascend950/verify-image.sh; do
    git cat-file -e "${revision}:$file" 2>/dev/null || die "Missing $file in Git HEAD. Update or commit the Docker files before building."
done
if [[ "$base_mode" == --quay ]]; then
    base=$(bash scripts/repro/docker-image.sh base-ref)
    committed_base=$(git show "${revision}:docker/ascend950/Dockerfile" | sed -n 's/^ARG CANN_BASE=//p')
    [[ "$committed_base" == *@"${base##*@}" ]] || die 'Quay digest does not match the committed Dockerfile.'
fi
build_args=(--tag "$image" --build-arg "MAX_JOBS=$jobs" --build-arg "SOURCE_REVISION=$revision")
if [[ -n "$base" ]]; then build_args+=(--build-arg "CANN_BASE=$base"); fi
buildx=(docker buildx build --platform linux/arm64 --load --progress plain)
classic=(env DOCKER_BUILDKIT=0 docker build "${build_args[@]}")
if [[ ${DOCKER_BUILDKIT:-} == 0 ]]; then legacy=1; fi
printf 'Building %s from %s\n' "$image" "$revision"
if (( dry )); then
    if (( ! legacy )); then
        if [[ "$base_mode" == --local-base ]]; then buildx+=(--builder '<active Docker context>'); fi
        printf 'With Buildx:'; printf ' %q' "${buildx[@]}" "${build_args[@]}" '<temporary context from Git HEAD>'; printf '\n'
        printf 'Classic fallback:'
    else
        printf 'Classic builder:'
    fi
    printf ' %q' "${classic[@]}" '<temporary context from Git HEAD>'; printf '\n'
    exit 0
fi

mkdir -p "$root/logs"
log_file="$root/logs/ascend-docker-build-$(date -u +%Y%m%dT%H%M%SZ)-$$.log"
: >"$log_file"
printf 'Build log: %s\n' "$log_file"

status() { printf '%s\n' "$*" | tee -a "$log_file"; }
fail() { status "[FAIL] $phase — $*"; printf 'Build log: %s\n' "$log_file" >&2; exit 1; }

phase='1/4 Host and Docker'
status "[$phase] Check Linux arm64, the Docker daemon, and builder availability."
[[ $(uname -s) == Linux && $(uname -m) == aarch64 ]] || fail 'Build on a native Linux aarch64 Docker host.'
docker_context=$(docker context show 2>>"$log_file") || docker_context=${DOCKER_CONTEXT:-default}
status "Docker context: $docker_context${DOCKER_HOST:+ (DOCKER_HOST is set)}"
server=$(docker info --format '{{.OSType}} {{.Architecture}} {{.ServerVersion}} {{.Name}}' 2>>"$log_file") \
    || fail 'Cannot connect to this Docker daemon. Use the same Docker context and user for build and inspect.'
read -r server_os server_arch server_version server_name <<<"$server"
status "Docker server $server_name: $server_version, $server_os/$server_arch"
[[ "$server_os" == linux && ( "$server_arch" == aarch64 || "$server_arch" == arm64 ) ]] \
    || fail 'Use a Linux arm64 Docker daemon for both building and running the image.'
if [[ "$base_mode" == --local-base ]]; then
    base_record=$(docker image inspect --format '{{.Os}}/{{.Architecture}} {{.Id}}' "$base" 2>>"$log_file") \
        || fail "Local base $base is missing in context $docker_context. Load its archive first."
    [[ "$base_record" == 'linux/arm64 sha256:'* ]] || fail "Expected a Linux arm64 base, got $base_record."
    status "[PASS] Local base $base | $base_record"
    # Builders with their own image store cannot see an image loaded into this daemon.
    if (( ! legacy )); then
        builder=$(docker buildx inspect "$docker_context" 2>>"$log_file") || builder=''
        if [[ $(awk '$1 == "Driver:" { print $2; exit }' <<<"$builder") == docker ]]; then
            buildx+=(--builder "$docker_context")
        else
            legacy=1
        fi
    fi
fi
if (( ! legacy )) && docker buildx version 2>&1 | tee -a "$log_file"; then
    build=("${buildx[@]}" "${build_args[@]}")
    status 'Builder: Buildx with explicit --load.'
else
    build=("${classic[@]}")
    status 'Builder: native classic Docker (DOCKER_BUILDKIT=0).'
fi
status "[PASS] $phase"

phase='2/4 Git build input'
status "[$phase] Package committed source $revision."
if [[ $(git rev-parse --is-shallow-repository) == true ]]; then
    fail 'Full Git history is needed for the snapshot. Run git fetch --unshallow.'
fi

context=$(mktemp -d) || fail 'Cannot create the temporary Docker context.'
trap 'rm -rf -- "$context"' EXIT
git bundle create "$context/source.bundle" HEAD 2>&1 | tee -a "$log_file" || fail 'Git bundle creation failed.'
git bundle verify "$context/source.bundle" 2>&1 | tee -a "$log_file" || fail 'Git bundle verification failed.'
bundle_head=$(git bundle list-heads "$context/source.bundle" HEAD) || fail 'Cannot read the bundled Git revision.'
[[ "$bundle_head" == "$revision HEAD" ]] || fail 'HEAD changed during snapshot creation. Run the build again.'
git show "${revision}:docker/ascend950/Dockerfile" >"$context/Dockerfile" || fail 'Cannot write the committed Dockerfile.'
status "[PASS] $phase"

phase='3/4 Build and export command'
status "[$phase] Build Linux arm64 and request local delivery of $image."
"${build[@]}" "$context" 2>&1 | tee -a "$log_file" || fail 'The build command failed during compilation or image export. See the first failing step in the log.'
status "[PASS] $phase returned successfully."

phase='4/4 Local image verification'
status "[$phase] Verify tag, platform, Git revision, and files inside the loaded image."
record=$(docker image inspect --format '{{.Id}} {{.Os}}/{{.Architecture}} {{index .Config.Labels "org.opencontainers.image.revision"}}' "$image" 2>>"$log_file") \
    || fail "Image tag $image was not found in Docker context $docker_context."
read -r image_id platform image_revision <<<"$record"
[[ "$image_id" == sha256:* && "$platform" == linux/arm64 && "$image_revision" == "$revision" ]] \
    || fail "Image metadata mismatch. Expected linux/arm64 at $revision, got $record."
docker run --rm --runtime runc --network none "$image_id" \
    bash docker/ascend950/verify-image.sh "$revision" 2>&1 | tee -a "$log_file" \
    || fail 'The image loaded, but its CPU-only container verification failed.'
status "[PASS] IMAGE READY — $image | $image_id | $platform | Git $image_revision | context $docker_context"
status "Build log: $log_file"
