#!/usr/bin/env bash
set -euo pipefail
job=/data/gxy/task26-n15-repro
cd "$job"
exec 9>logs/queue.lock
flock -n 9 || exit 0
stage() { echo "$(date -Is) $*" | tee logs/status; }
trap 'code=$?; if ((code)); then echo "$(date -Is) failed exit=$code" > "$job/logs/status"; fi' EXIT
stage waiting_for_both_n17_evaluations
until [[ -s ../task26-lr5e5/ckpt/verified-release.json && -s ../task26-lr1e4/ckpt/verified-release.json ]]; do sleep 20; done
stage preparing_n15_environment_and_base
for i in 1 2 3; do
 if bash scripts/setup_n15.sh >>logs/setup.log 2>&1; then break; fi
 [[ $i != 3 ]] || exit 1
 sleep 20
done
export PATH=/data/gxy/groot_n15_env/bin:$PATH
bench=/data/gxy/Bench2Dex
export PYTHONPATH="$bench/policy/GR00T_n15/src:$bench" CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
readarray -t inputs < <(python -c 'import json; j=json.load(open("manifests/task_config.json"))["job"];print(j["prompt"]);print(j["action_dim"])')
stage waiting_for_eight_gpus
while [[ -n $(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits) ]]; do sleep 30; done
cd "$bench"
stage_training() { echo "$(date -Is) $*" > "$job/logs/status"; }
stage_training training_n15_eight_gpus
for i in 1 2 3; do
 args=()
 if compgen -G "$job/ckpt/checkpoint-*/trainer_state.json" >/dev/null; then args+=(--resume); fi
 if python -u policy/GR00T_n15/scripts/gr00t_finetune.py --hdf5-native --dataset-path "$job/data/train" --output-dir "$job/ckpt" --base-model-path /data/gxy/policy_ckpt/pretrained/GR00T-N1.5-3B --data-config policy.GR00T_n15.gr00t_dex2bench_config:Dex2BenchGR00TDataConfig --embodiment-tag new_embodiment --num-gpus 8 --batch-size 2 --gradient-accumulation-steps 4 --max-steps 20000 --save-steps 1000 --seed 42 --max-state-dim 64 --max-action-dim 64 --learning-rate 0.0001 --report-to tensorboard --dataloader-num-workers 2 --hdf5-prompt "${inputs[0]}" --hdf5-truncate-at-homing --hdf5-use-active-dof --hdf5-robot-key multi_iiwa7_with_sharpa --hdf5-state-dim "${inputs[1]}" --hdf5-action-dim "${inputs[1]}" --hdf5-camera-map stereo_left=cam_stereo_left --hdf5-camera-map stereo_right=cam_stereo_right --hdf5-camera-map right_wrist=cam_wrist_right --hdf5-camera-map left_wrist=cam_wrist_left "${args[@]}" >>"$job/logs/train.log" 2>&1; then break; fi
 [[ $i != 3 ]] || exit 1
done
cd "$job"
stage evaluating_n15
for i in 1 2 3; do
 if python3 -u scripts/evaluate_n15.py --sim-gpu 0 --model-gpu 3 >>logs/evaluation.log 2>&1; then break; fi
 [[ $i != 3 ]] || exit 1
done
stage complete
