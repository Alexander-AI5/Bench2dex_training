#!/usr/bin/env bash
set -eu
cd /data/gxy/task26-n17-sft
while :; do
    tmp=$(mktemp .snapshot.XXXXXX)
    if ssh -T -o BatchMode=yes -o ConnectTimeout=8 -o ServerAliveInterval=5 -o ServerAliveCountMax=2 \
        -o IdentitiesOnly=yes -i ~/.ssh/task26_monitor_a100 \
        -o UserKnownHostsFile=~/.ssh/task26_monitor_hosts -o StrictHostKeyChecking=yes \
        -p 17100 gxy@js3.blockelite.cn >"$tmp" &&
        python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); assert d["id"] == "task26-a100-n17" and d["training"]["target"] == 20000' "$tmp"; then
        mv "$tmp" monitor-snapshot.json
    else
        rm -f "$tmp"
    fi
    sleep 10
done
