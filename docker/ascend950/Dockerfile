# CANN 9.3.0-beta.2, Ubuntu 22.04, Python 3.12, linux/arm64.
ARG CANN_BASE=docker.io/ascendai/cann@sha256:2bd31fa3a48d0239866da0f635a9ba812062756519494400987306dd1e7ba7be
FROM ${CANN_BASE}

USER root
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ARG MAX_JOBS=8
ARG DEBIAN_FRONTEND=noninteractive
RUN test "$(uname -m)" = aarch64 \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
       binutils build-essential ca-certificates cmake curl git libgmp-dev libibverbs-dev \
       libmpc-dev libmpfr-dev libnuma-dev ninja-build pkg-config xz-utils zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*

# Build the host compiler in a separate prefix. The CANN device compiler still
# has the distro toolchain available in /usr, independent of CC/CXX.
RUN cd /tmp \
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
    && ldconfig

ENV DEEPINFER_ACCELERATOR=ascend \
    DEEPINFER_VENV=/opt/deepinfer-venv \
    CC=/opt/gcc-13.4.0/bin/gcc \
    CXX=/opt/gcc-13.4.0/bin/g++ \
    PYTHONUNBUFFERED=1

RUN python3.12 -m venv "$DEEPINFER_VENV" \
    && "$DEEPINFER_VENV/bin/python" -m pip install --no-cache-dir \
       'setuptools==80.9.0' 'wheel==0.45.1'

ARG SOURCE_REVISION
LABEL org.opencontainers.image.revision=${SOURCE_REVISION} \
      org.opencontainers.image.source="https://github.com/stevesong-wfp/deepinfer-reproduction"
WORKDIR /opt/deepinfer
COPY source.bundle /tmp/source.bundle
RUN git init -q \
    && git fetch --no-tags /tmp/source.bundle HEAD \
    && git checkout -q --detach FETCH_HEAD \
    && test "$(git rev-parse HEAD)" = "$SOURCE_REVISION" \
    && rm -f /tmp/source.bundle

# Build without host devices. Do the device probe from docker run on the NPU host.
RUN /bin/bash docker/ascend950/entrypoint.sh bash -e -o pipefail -c '\
      command -v bisheng && bisheng --version && "$CXX" --version \
      && PIP_NO_CACHE_DIR=1 MAX_JOBS="$1" bash ./build.sh \
      && python -m pip install --no-cache-dir "datasets==4.4.1" \
      && python -m pip check \
      && find -L deepinfer/_so/ascend-aarch64 -maxdepth 1 -type f -name "*.so" -print -quit | grep -q .' \
      build "${MAX_JOBS}"

ENTRYPOINT ["/bin/bash", "/opt/deepinfer/docker/ascend950/entrypoint.sh"]
CMD ["bash"]
