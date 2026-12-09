# CANN 9.3.0-beta.2, Ubuntu 22.04, Python 3.12, linux/arm64.
ARG CANN_BASE=docker.io/ascendai/cann@sha256:2bd31fa3a48d0239866da0f635a9ba812062756519494400987306dd1e7ba7be
FROM ${CANN_BASE}

USER root
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ARG MAX_JOBS=8
ARG DEBIAN_FRONTEND=noninteractive
RUN printf '[IMAGE 1/6] Install build dependencies on the ARM64 CANN base\n' \
    && test "$(uname -m)" = aarch64 \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
       binutils build-essential ca-certificates cmake curl git libgmp-dev libibverbs-dev \
       libmpc-dev libmpfr-dev libnuma-dev ninja-build pkg-config xz-utils zlib1g-dev \
    && rm -rf /var/lib/apt/lists/* \
    && command -v cmake && command -v git \
    && printf '[PASS] ARM64 base and system build dependencies\n'

# Build the host compiler in a separate prefix. The CANN device compiler still
# has the distro toolchain available in /usr, independent of CC/CXX.
RUN printf '[IMAGE 2/6] Build and check GCC 13.4\n' \
    && cd /tmp \
    && curl --fail --location --retry 3 -o gcc-13.4.0.tar.xz \
       https://gcc.gnu.org/ftp/gcc/releases/gcc-13.4.0/gcc-13.4.0.tar.xz \
    && printf '%s  %s\n' \
       9b4b83ecf51ef355b868608b8d257b2fa435c06d2719cb86657a7c2c2a0828ff4ce04e9bac1055bbcad8ed5b4da524cafaef654785e23a50233d95d89201e35f \
       gcc-13.4.0.tar.xz | sha512sum -c - \
    && tar -xJf gcc-13.4.0.tar.xz \
    && mkdir gcc-build && cd gcc-build \
    && ../gcc-13.4.0/configure --prefix=/opt/gcc-13.4.0 --enable-languages=c,c++ \
       --disable-bootstrap --disable-multilib --with-system-zlib \
    && make -j"${MAX_JOBS}" && make install-strip \
    && cd / && rm -rf /tmp/gcc-build /tmp/gcc-13.4.0 /tmp/gcc-13.4.0.tar.xz \
    && dirname "$(/opt/gcc-13.4.0/bin/g++ -print-file-name=libstdc++.so.6)" >/etc/ld.so.conf.d/deepinfer-gcc.conf \
    && ldconfig \
    && test "$(/opt/gcc-13.4.0/bin/g++ -dumpfullversion)" = 13.4.0 \
    && printf '#include <format>\nint main() { std::format("{}", 1); }\n' | /opt/gcc-13.4.0/bin/g++ -std=c++20 -x c++ -fsyntax-only - \
    && printf '[PASS] GCC 13.4 and C++20 headers\n'

ENV DEEPINFER_ACCELERATOR=ascend \
    DEEPINFER_VENV=/opt/deepinfer-venv \
    CC=/opt/gcc-13.4.0/bin/gcc \
    CXX=/opt/gcc-13.4.0/bin/g++ \
    PYTHONUNBUFFERED=1

RUN printf '[IMAGE 3/6] Prepare the Python 3.12 environment\n' \
    && python3.12 -m venv "$DEEPINFER_VENV" \
    && "$DEEPINFER_VENV/bin/python" -m pip install --no-cache-dir \
       'setuptools==80.9.0' 'wheel==0.45.1' \
    && "$DEEPINFER_VENV/bin/python" -c 'import sys; assert sys.version_info[:2] == (3, 12); print(sys.version)' \
    && printf '[PASS] Python 3.12 environment\n'

ARG SOURCE_REVISION
LABEL org.opencontainers.image.revision=${SOURCE_REVISION} \
      org.opencontainers.image.source="https://github.com/stevesong-wfp/deepinfer-reproduction"
WORKDIR /opt/deepinfer
COPY source.bundle /tmp/source.bundle
RUN printf '[IMAGE 4/6] Restore and verify Git revision %s\n' "$SOURCE_REVISION" \
    && git init -q \
    && git fetch --no-tags /tmp/source.bundle HEAD \
    && git checkout -q --detach FETCH_HEAD \
    && test "$(git rev-parse HEAD)" = "$SOURCE_REVISION" \
    && rm -f /tmp/source.bundle \
    && printf '[PASS] Committed DeepInfer source %s\n' "$SOURCE_REVISION"

# Build without host devices. Do the device probe from docker run on the NPU host.
RUN printf '[IMAGE 5/6] Build Ascend operators and DeepInfer\n' \
    && /bin/bash docker/ascend950/entrypoint.sh bash -e -o pipefail -c '\
      command -v bisheng && bisheng --version && "$CXX" --version \
      && export PIP_NO_CACHE_DIR=1 MAX_JOBS="$1" \
      && printf "[IMAGE] Install pinned Ascend Python dependencies\n" \
      && python -m pip install -r requirements-ascend.txt "datasets==4.4.1" \
      && printf "[PASS] Ascend Python dependencies installed\n[IMAGE] Build pinned vendor operators and SHMEM\n" \
      && bash scripts/build_vendor.sh \
      && printf "[PASS] Vendor wheels built and installed\n[IMAGE] Compile DeepInfer native extension\n" \
      && bash scripts/build.sh build \
      && printf "[PASS] DeepInfer native build completed\n"' \
      build "${MAX_JOBS}"

RUN printf '[IMAGE 6/6] Verify built files and dependencies before export\n' \
    && /bin/bash docker/ascend950/entrypoint.sh bash docker/ascend950/verify-image.sh "$SOURCE_REVISION"

ENTRYPOINT ["/bin/bash", "/opt/deepinfer/docker/ascend950/entrypoint.sh"]
CMD ["bash"]
