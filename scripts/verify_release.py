"""Verify the 30 archived replays and check which CUDA processes belong to this run."""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
CKPT=ROOT/'ckpt'

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(4<<20),b''):h.update(chunk)
    return h.hexdigest()

def owned_processes():
    raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True)
    matches=[]
    for token in set(raw.split()):
        if not token.isdigit():continue
        proc=Path('/proc')/token
        try:
            if proc.stat().st_uid!=os.getuid():continue
            cwd=(proc/'cwd').resolve(strict=True)
            args=(proc/'cmdline').read_bytes().split(b'\0')
        except (OSError,PermissionError):continue
        if cwd==ROOT or ROOT in cwd.parents or any(str(ROOT).encode()+b'/' in value for value in args):
            matches.append(int(token))
    return matches

def main():
    official=json.loads((CKPT/'evaluation/checkpoint.json').read_text())
    signature=digest(CKPT/'checkpoint-20000/model.safetensors')
    assert official['model.safetensors']==signature
    with (CKPT/'success.csv').open() as stream: rows=list(csv.DictReader(stream))
    assert len(rows)==30
    anchors=[];scores=[];seeds=[]
    for i,row in enumerate(rows,1):
        trial=json.loads((CKPT/row['evidence']).read_text())
        metrics=trial['result']
        assert int(row['attempt'])==metrics['episode_index']==i
        assert trial['checkpoint_sha256']==signature and metrics['error'] is None
        assert metrics['episode_seed']==int(row['seed']) and metrics['stable_success']==bool(int(row['success']))
        assert digest(CKPT/'evaluation'/trial['replay']['file'])==trial['replay']['sha256']
        seeds.append(metrics['episode_seed']);anchors.append(trial['anchor_sha256']);scores.append(metrics['latched_stage_completion_rate'])
    assert len(set(seeds))==30 and len(set(anchors[:20]))==20 and anchors[20:]==anchors[:20:2]
    for _ in range(30):
        active=owned_processes()
        if not active:break
        time.sleep(5)
    if active:raise RuntimeError(f'Run still owns CUDA PIDs {active}')
    result=dict(training_steps=20000,attempts=30,stable_successes=sum(int(r['success']) for r in rows),
                lscr=sum(scores)/30,verified_replays=30,weight_sha256=signature,owned_gpu_pids=active,
                verified_at=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    dest=CKPT/'verified-release.json';tmp=dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(result,indent=2)+'\n');tmp.replace(dest)
    print(dest.read_text(),flush=True)

if __name__=='__main__':main()
