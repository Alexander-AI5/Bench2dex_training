#!/usr/bin/env bash
# Preserve paired held-out scenes and simulators, selecting an idle GPU for each policy model.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ${1:-} != --run-pair ]]; then
    mkdir -p logs
    exec 9>logs/evaluation-wait.lock
    flock -n 9 || exit 0
    echo "$$" > logs/evaluation-driver.pid
    echo "$(date -Is) waiting for step 5000 and the four training GPUs"
    until [[ -f ckpt/checkpoint-5000/archive_info.json ]]; do sleep 10; done
    export CUDA_DEVICE_ORDER=PCI_BUS_ID
    lock_dir="${XDG_CACHE_HOME:-$HOME/.cache}/g1-gpu-launcher"
    mkdir -p "$lock_dir"
    exec 8>"$lock_dir/0-2-3-7.lock"
    flock 8
    exec bash scripts/wait_evaluate.sh --run-pair
fi

retry() {
    for attempt in 1 2 3; do
        echo "$(date -Is) try $attempt: $*"
        if "$@"; then return 0; fi
        if ((attempt < 3)); then sleep 15; fi
    done
    return 1
}

compute_jobs() {
    nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader,nounits
}
# The two physical simulators retain their original assignments. When 7 is busy,
# both independent model servers fit on an unused 24 GiB 3090.
until [[ -z "$(compute_jobs 0)$(compute_jobs 2)$(compute_jobs 3)" ]]; do sleep 10; done
primary_gpu=7
if [[ -n "$(compute_jobs 7)" ]]; then primary_gpu=3; fi
echo "$(date -Is) primary model=$primary_gpu sim=0; second model=3 sim=2"
mkdir -p ckpt/evaluation/worker2
rm -f ckpt/evaluation/worker2/driver-failed
retry python3 -u scripts/evaluate.py --model-gpu "$primary_gpu" --sim-gpu 0 >>logs/evaluation.log 2>&1 &
primary_pid=$!
until [[ -s ckpt/evaluation/checkpoint.json ]]; do
    if ! kill -0 "$primary_pid" 2>/dev/null; then wait "$primary_pid"; exit 1; fi
    sleep 2
done

if [[ ! -f ckpt/evaluation/attempt-20.json ]]; then
    retry python3 -u scripts/evaluate_tail.py --start 13 --end 20 --model-gpu 3 --sim-gpu 2 >>logs/evaluation-tail.log 2>&1 &
    tail_pid=$!
    if ! wait "$tail_pid"; then
        touch ckpt/evaluation/worker2/driver-failed
        wait "$primary_pid" || true
        exit 1
    fi
fi
wait "$primary_pid"
python3 diagnostics/compare_paired_rollouts.py "${BASELINE_EVAL_DIR:-../task26-groot/ckpt/evaluation}" >>logs/evaluation.log
python3 diagnostics/compare_paired_rollouts.py ../task26-grasp50/ckpt/evaluation --output ckpt/paired-parent-rollouts.json >>logs/evaluation.log
echo "$(date -Is) paired evaluation complete"
