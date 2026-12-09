#!/usr/bin/env bash
set -e

cann_env=${CANN_ENV_FILE:-/usr/local/Ascend/ascend-toolkit/set_env.sh}
if [[ -r "$cann_env" ]]; then
    # shellcheck disable=SC1090
    source "$cann_env"
elif [[ -n ${CANN_ENV_FILE:-} || -z ${ASCEND_HOME_PATH:-} ]]; then
    printf 'CANN environment missing: %s\n' "$cann_env" >&2
    exit 1
fi

gcc_lib=$(< /etc/ld.so.conf.d/deepinfer-gcc.conf)
export LD_LIBRARY_PATH="$gcc_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="${DEEPINFER_VENV:-/opt/deepinfer-venv}/bin:$PATH"
export DEEPINFER_ACCELERATOR=ascend
cd /opt/deepinfer
exec "$@"
