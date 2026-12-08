#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash scripts/repro/quality.sh {aime|gpqa|hle} [--smoke|--reference]
       [--judge rule|llm] [--generate-only|--score-only]

The default run scores AIME and GPQA locally with the upstream rule judge.
HLE scoring requires --judge llm or --reference. --generate-only saves outputs
without a judge. The LLM judge sends eval questions, answers, and model responses
to EVAL_JUDGE_BASE_URL using EVAL_JUDGE_MODEL and EVAL_JUDGE_API_KEY.

Inputs:
  DEEPINFER_HF_MODEL_DIR  Local DeepSeek-V4.1-Flash-1017 checkpoint directory
  MODEL                  Optional explicit local directory or Hugging Face model ID
  DATA_FILE              JSONL override. Defaults to eval/data for the chosen task
  OUT_DIR                Output directory. Required for --score-only
  EP, CP                 Defaults to EP=8 and CP=1 on one Ascend 950 node
  N_SAMPLE, LIMIT        Sample and task overrides for non-reference runs
  MAX_LEN, MAX_NUM_SEQS, REASONING_EFFORT  Optional non-reference overrides
  JUDGE_CONCURRENCY      Parallel judge calls, default 16
  PYTHON                 Python command from the build environment, default python

--smoke uses one sample per task by default and enough tasks for all DP ranks.
--reference uses the published dataset size, sample count, and generation defaults.
Sources: eval/README.md and eval/{aime,gpqa,hle}/run.sh in the pinned snapshot.
EOF
}

fail() {
    printf 'quality: %s\n' "$*" >&2
    exit 2
}

if [[ $# -eq 0 || $1 == --help || $1 == -h ]]; then
    usage
    exit 0
fi

bench=$1
shift
case "$bench" in
    aime) dataset=aime_2026.jsonl; task_count=30; default_samples=32; reference=99.9 ;;
    gpqa) dataset=gpqa_diamond.jsonl; task_count=198; default_samples=8; reference=93.4 ;;
    hle) dataset=hle_test.jsonl; task_count=2500; default_samples=1; reference=42.6 ;;
    *) fail "choose aime, gpqa, or hle" ;;
esac

mode=full
action=run
judge=
while [[ $# -gt 0 ]]; do
    case "$1" in
        --smoke|--reference)
            [[ $mode == full ]] || fail "choose one run mode"
            mode=${1#--}
            ;;
        --generate-only|--score-only)
            [[ $action == run ]] || fail "choose one run stage"
            action=${1#--}
            ;;
        --judge)
            [[ $# -ge 2 ]] || fail "--judge requires rule or llm"
            judge=$2
            [[ $judge == rule || $judge == llm ]] || fail "--judge requires rule or llm"
            shift
            ;;
        --help|-h) usage; exit 0 ;;
        *) fail "unknown argument: $1" ;;
    esac
    shift
done

if [[ $action != generate-only ]]; then
    if [[ $mode == reference ]]; then
        [[ $judge != rule ]] || fail "--reference requires the LLM judge"
        judge=llm
    fi
    if [[ $bench == hle && $judge != llm ]]; then
        fail "HLE requires --judge llm or --generate-only"
    fi
    judge=${judge:-rule}
    if [[ $judge == llm ]]; then
        [[ -n ${EVAL_JUDGE_BASE_URL:-} && -n ${EVAL_JUDGE_MODEL:-} && -n ${EVAL_JUDGE_API_KEY:-} ]] ||
            fail "set EVAL_JUDGE_BASE_URL, EVAL_JUDGE_MODEL and EVAL_JUDGE_API_KEY for the selected judge service"
    fi
fi

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$repo"
python_bin=${PYTHON:-python}
out=${OUT_DIR:-}

if [[ $action == score-only ]]; then
    [[ -n $out && -f $out/meta.json ]] || fail "set OUT_DIR to a completed generation directory"
    "$python_bin" - "$out/meta.json" "$bench" "$mode" "$default_samples" <<'PY'
import json
import sys
from pathlib import Path

path, bench, mode, samples = sys.argv[1:]
metadata = json.loads(Path(path).read_text())
if metadata.get("bench") != bench:
    raise SystemExit(f"Requested {bench} but this output directory contains {metadata.get('bench')}")
if mode == "reference":
    recipe = {"ep": 8, "cp": 1, "n_sample": int(samples), "temperature": 1.0, "top_p": 1.0,
              "reasoning_effort": 100, "max_len": 147456, "max_num_seqs": 384, "limit": None}
    if any(metadata.get(key) != value for key, value in recipe.items()):
        raise SystemExit("The saved generation settings differ from the upstream reference recipe")
PY
else
    [[ ${RANK:-0} == 0 && ${WORLD_SIZE:-1} == 1 ]] || fail "quality generation expects a single node (RANK=0 WORLD_SIZE=1)"
    export RANK=0 WORLD_SIZE=1 DEEPINFER_ACCELERATOR="${DEEPINFER_ACCELERATOR:-ascend}"
    ep=${EP:-8}
    cp=${CP:-1}
    [[ $ep =~ ^[1-9][0-9]*$ && $cp =~ ^[1-9][0-9]*$ ]] || fail "EP and CP must be positive integers"
    (( ep % cp == 0 )) || fail "EP must be divisible by CP"
    dp=$((ep / cp))
    data=${DATA_FILE:-$repo/eval/data/$dataset}
    [[ -s $data ]] || fail "missing dataset $data (see eval/README.md for the JSONL format)"
    model=${MODEL:-${DEEPINFER_HF_MODEL_DIR:-}}
    [[ -n $model ]] || fail "set DEEPINFER_HF_MODEL_DIR for a local checkpoint, or explicitly set MODEL for Hugging Face"
    if [[ -d $model ]]; then
        model=$(cd -- "$model" && pwd)
        [[ -r $model/config.json && -r $model/encoding/encoding.py ]] ||
            fail "the checkpoint must include config.json and encoding/encoding.py"
    elif [[ -z ${MODEL:-} || $model == /* || $model == .* ]]; then
        fail "checkpoint directory does not exist: $model"
    else
        # The explicit Hub model ID takes precedence over a checkpoint from the environment.
        unset DEEPINFER_HF_MODEL_DIR
    fi

    samples=${N_SAMPLE:-$default_samples}
    len=${MAX_LEN:-147456}
    max_seqs=${MAX_NUM_SEQS:-384}
    effort=${REASONING_EFFORT:-100}
    limit=${LIMIT:-}
    if [[ $mode == smoke ]]; then
        samples=${N_SAMPLE:-1}
        len=${MAX_LEN:-8192}
        max_seqs=${MAX_NUM_SEQS:-8}
        limit=${LIMIT:-$dp}
    elif [[ $mode == reference ]]; then
        [[ $ep == 8 && $cp == 1 && $samples == "$default_samples" && $len == 147456 && $max_seqs == 384 && $effort == 100 && -z $limit ]] ||
            fail "use the upstream EP8/CP1 generation defaults without overrides for --reference"
    fi
    [[ $samples =~ ^[1-9][0-9]*$ && ( -z $limit || $limit =~ ^[1-9][0-9]*$ ) ]] ||
        fail "N_SAMPLE and LIMIT must be positive integers"

    # Check exactly the same record loader as the engine, before starting any device ranks.
    "$python_bin" - "$repo/eval" "$bench" "$data" "$samples" "$dp" "$limit" "$mode" "$task_count" <<'PY'
from pathlib import Path
import sys

eval_dir, bench, data, samples, dp, limit, mode, expected = sys.argv[1:]
sys.path.insert(0, eval_dir)
from common.loader import load_bench

problems = load_bench(bench).load(data)
if mode == "reference" and len(problems) != int(expected):
    raise SystemExit(f"Expected {expected} {bench} tasks for --reference, found {len(problems)}")
if bench == "hle":
    images = [problem for problem in problems if problem.has_image]
    if mode == "reference" and len(images) != 342:
        raise SystemExit(f"HLE-Full needs 342 image tasks, found {len(images)}")
    for problem in images:
        if not problem.image_paths or any(not Path(path).is_file() for path in problem.image_paths):
            raise SystemExit(f"Missing local image for HLE task {problem.task_id}")
tasks = min(int(limit), len(problems)) if limit else len(problems)
if tasks * int(samples) < int(dp):
    raise SystemExit(f"Need at least {dp} rollouts so each DP rank receives a request")
print(f"{bench}: {tasks} tasks, {samples} samples per task, {dp} DP ranks ({mode})", flush=True)
PY

    if [[ $DEEPINFER_ACCELERATOR == ascend ]]; then
        # The example remaps each rank before importing torch. Check that mapping
        # against the assigned devices before the generation processes start.
        # shellcheck source=perf.sh
        source "$repo/scripts/repro/perf.sh"
        repro_configure_ascend "$ep" "$cp" 0 ''
    fi

    out=${out:-$repo/eval/outputs/$bench/${mode}-$(date -u +%Y%m%dT%H%M%SZ)-$$}
    mkdir -p -- "$(dirname -- "$out")"
    mkdir -- "$out" || fail "choose a new OUT_DIR for generation or use --score-only for a previous run"
    gen=(--bench "$bench" --data-file "$data" --model-name "$model" --out-dir "$out" --ep "$ep" --cp "$cp"
         --n-sample "$samples" --max-len "$len" --max-num-seqs "$max_seqs" --reasoning-effort "$effort")
    if [[ -n $limit ]]; then
        gen+=(--limit "$limit")
    fi
    "$python_bin" eval/run_eval.py "${gen[@]}"
fi

if [[ $action == generate-only ]]; then
    printf 'Raw rollouts: %s\n' "$out"
    exit 0
fi

score=(--out-dir "$out" --judge "$judge" --judge-concurrency "${JUDGE_CONCURRENCY:-16}")
if [[ $action == score-only && -n ${DATA_FILE:-} ]]; then
    score+=(--data-file "$DATA_FILE")
fi
"$python_bin" eval/score.py "${score[@]}"
"$python_bin" - "$out/summary.json" "$reference" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
summary = json.loads(path.read_text())
print(f"{summary['bench']} local Pass@1 ({summary['judge']}) = {summary['Pass@1']:.2%}")
print(f"DeepInfer full-dataset LLM-judge reference Pass@1 = {sys.argv[2]}%")
print(f"Summary: {path.resolve()}")
if not summary["coverage_complete"]:
    raise SystemExit("Evaluation incomplete: one or more tasks or samples are missing")
PY
