#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
py=/data/gxy/groot_n17_env/bin/python
while true; do
    if [[ -s ckpt/loss.csv ]] && (( $(wc -l <ckpt/loss.csv) > 1 )); then
        "$py" scripts/plot_curves.py
    fi
    if [[ -s ckpt/success.csv ]] && (( $(wc -l <ckpt/success.csv) == 31 )) && [[ -f ckpt/checkpoint-20000/archive_info.json ]]; then
        "$py" scripts/plot_curves.py --final
        "$py" scripts/summarize.py
        exit
    fi
    sleep 60
done
