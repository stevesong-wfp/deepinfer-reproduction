#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  bash scripts/repro/docker-image.sh base-ref
  bash scripts/repro/docker-image.sh fetch-base ARCHIVE.tar.gz
  bash scripts/repro/docker-image.sh save IMAGE ARCHIVE.tar.gz
  bash scripts/repro/docker-image.sh load IMAGE ARCHIVE.tar.gz

fetch-base downloads the official linux/arm64 CANN developer image from Quay.
The saved base is tagged deepinfer-cann-base:9.3.0-beta.2-950-arm64.
save exports an image built with docker-build.sh or the pinned CANN base.
Transfer the archive and its .sha256 file together. load verifies both, then
imports into the current Docker daemon. It never pulls an image.
EOF
}

die() { printf 'docker-image: %s\n' "$*" >&2; exit 1; }

# Same ARM64 manifest as the Dockerfile's Docker Hub base.
base_digest=sha256:2bd31fa3a48d0239866da0f635a9ba812062756519494400987306dd1e7ba7be
base_ref="quay.io/ascend/cann@$base_digest"
base_tag=deepinfer-cann-base:9.3.0-beta.2-950-arm64
base_layers=dc822b601e74f4963ca488ddc859df70ed165a3f66c503c28fd28d23150b9ce5
app_source=https://github.com/stevesong-wfp/deepinfer-reproduction

case ${1:-} in
    -h|--help) usage; exit 0 ;;
    base-ref) [[ $# == 1 ]] || die 'Usage: docker-image.sh base-ref'; printf '%s\n' "$base_ref"; exit 0 ;;
    fetch-base) [[ $# == 2 ]] || die 'Usage: docker-image.sh fetch-base ARCHIVE.tar.gz'; image=$base_tag; archive=$2 ;;
    save|load) [[ $# == 3 ]] || die "Usage: docker-image.sh $1 IMAGE ARCHIVE.tar.gz"; image=$2; archive=$3 ;;
    *) usage >&2; exit 2 ;;
esac
operation=$1
[[ "${image##*/}" == *:* && "$image" != -* && "$image" != *[@[:space:]]* ]] || die 'Pass a tagged Docker image, such as deepinfer:ascend950.'
[[ "$archive" == *.tar.gz ]] || die 'Archive name must end in .tar.gz.'
case "$archive" in /*) ;; *) archive="./$archive" ;; esac
filename=${archive##*/}
checksum="$archive.sha256"
if command -v sha256sum >/dev/null; then
    sha256=(sha256sum)
elif command -v shasum >/dev/null; then
    sha256=(shasum -a 256)
else
    die 'Install sha256sum or shasum.'
fi

hash_input() {
    local record
    record=$("${sha256[@]}") || return
    printf '%s\n' "${record%% *}"
}

describe_image() {
    local record platform layers source
    record=$(docker image inspect --format '{{.Id}} {{.Os}}/{{.Architecture}}' "$image") \
        || die "Image $image was not found in the current Docker daemon."
    read -r image_id platform <<<"$record"
    [[ "$image_id" == sha256:* && "$platform" == linux/arm64 ]] || die "Expected linux/arm64 for $image, got $record."
    # Diff IDs persist across different Docker image stores and archive formats.
    layers=$(docker image inspect --format '{{range .RootFS.Layers}}{{println .}}{{end}}' "$image_id") \
        || die "Cannot read the root filesystem layers for $image."
    [[ -n "$layers" ]] || die "Image $image has no root filesystem layers."
    fingerprint=$(printf '%s\n' "$layers" | hash_input) || die 'Cannot checksum the image layers.'
    revision=''
    if [[ "$image" == "$base_tag" ]]; then
        [[ "$fingerprint" == "$base_layers" ]] || die "$image does not match the pinned official CANN layers."
    else
        record=$(docker image inspect --format '{{index .Config.Labels "org.opencontainers.image.source"}} {{index .Config.Labels "org.opencontainers.image.revision"}}' "$image_id") \
            || die "Cannot read DeepInfer image metadata for $image."
        read -r source revision <<<"$record"
        [[ "$source" == "$app_source" && "$revision" =~ ^[0-9a-f]{40}$ ]] \
            || die "$image must be built with docker-build.sh or use the official base tag $base_tag."
    fi
}

if [[ "$operation" == load ]]; then
    [[ -s "$archive" && -s "$checksum" ]] || die "Transfer both $archive and $checksum before loading."
    {
        IFS= read -r archive_record && read -r marker label saved_tag saved_layers extra
    } <"$checksum" || die "Invalid checksum file $checksum."
    expected_hash=${archive_record%% *}
    [[ "$expected_hash" =~ ^[0-9a-f]{64}$ && "$archive_record" == "$expected_hash  $filename" &&
       "$marker" == '#' && "$label" == image && "$saved_tag" == "$image" &&
       "$saved_layers" =~ ^[0-9a-f]{64}$ && -z "$extra" ]] \
        || die "Checksum file $checksum does not describe $filename and $image."
    printf '[1/3] Verify archive SHA-256 %s\n' "$archive"
    actual_hash=$(hash_input <"$archive") || die "Cannot checksum $archive."
    [[ "$actual_hash" == "$expected_hash" ]] || die 'Archive checksum mismatch. Copy the archive again.'
    printf '[PASS] Archive SHA-256 verified\n'
    printf '[2/3] Load into the current Docker daemon\n'
    docker image load --input "$archive" || die 'Docker image load failed.'
    describe_image
    [[ "$fingerprint" == "$saved_layers" ]] || die "Loaded layers do not match the archive metadata for $image."
    printf '[PASS] Loaded %s | %s | linux/arm64\n' "$image" "$image_id"
    printf '[3/3] Verify loaded image\n'
    if [[ -n "$revision" ]]; then
        docker run --rm --runtime runc --network none "$image_id" bash docker/ascend950/verify-image.sh "$revision" \
            || die 'DeepInfer CPU-only image verification failed.'
        printf '[PASS] DeepInfer image Git revision %s\n' "$revision"
    else
        printf '[PASS] Pinned CANN root filesystem layers verified\n'
    fi
    printf '[PASS] IMAGE LOADED — %s\n' "$image"
    exit 0
fi

[[ ! -e "$archive" && ! -e "$checksum" ]] || die "Output already exists. Choose an unused archive name."
work="$archive.exporting"
mkdir -- "$work" || die "Cannot start export at $work. Verify the target directory exists."
trap 'rm -f -- "$work/image.tar.gz" "$work/image.sha256"; rmdir -- "$work"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if [[ "$operation" == fetch-base ]]; then
    printf '[1/3] Pull pinned CANN base %s\n' "$base_ref"
    daemon_arch=$(docker info --format '{{.Architecture}}') || die 'Cannot connect to the current Docker daemon.'
    pull=(docker pull)
    case "$daemon_arch" in aarch64|arm64) ;; *) pull+=(--platform linux/arm64) ;; esac
    "${pull[@]}" "$base_ref" || die 'Quay download failed. Retry on an ARM64 Docker host with registry access.'
    docker image tag "$base_ref" "$base_tag" || die 'Could not tag the downloaded CANN base.'
else
    printf '[1/3] Check local image %s\n' "$image"
fi
describe_image
printf '[PASS] %s | %s | linux/arm64%s\n' "$image" "$image_id" "${revision:+ | Git $revision}"

printf '[2/3] Export and compress image\n'
docker image save "$image" | gzip -1 >"$work/image.tar.gz" || die 'Docker image export failed.'
[[ -s "$work/image.tar.gz" ]] || die 'Exported archive is empty.'
printf '[3/3] Write archive SHA-256 and image metadata\n'
archive_hash=$(hash_input <"$work/image.tar.gz") || die 'Cannot checksum the exported archive.'
printf '%s  %s\n# image %s %s\n' "$archive_hash" "$filename" "$image" "$fingerprint" >"$work/image.sha256"
mv -- "$work/image.tar.gz" "$archive"
mv -- "$work/image.sha256" "$checksum"
printf '[PASS] ARCHIVE READY — %s\nTransfer both files:\n  %s\n  %s\n' "$image" "$archive" "$checksum"
