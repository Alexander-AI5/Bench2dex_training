"""Verify and index this run's small artifacts in the shared results repository."""
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
RUN = (ROOT / 'ckpt').resolve()
REPO = RUN.parents[1]

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()

def main():
    signature = digest(RUN/'checkpoint-5000/model.safetensors')
    official = json.loads((RUN/'evaluation/checkpoint.json').read_text())
    assert signature == official['model.safetensors']
    assert (REPO/'ckpt/checkpoint-5000-expert-phases/model.safetensors').samefile(RUN/'checkpoint-5000/model.safetensors')
    with (RUN/'success.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert [int(r['attempt']) for r in rows]==list(range(1,21))
    reached, wins = [], 0
    phases = {k:0 for k in ('place_can_1','place_can_2','place_can_3','place_can_4')}
    files = [RUN/p for p in ('RESULTS.md','loss.png','success.png','sampling-audit.json','demo12-comparison.json',
                              'paired-rollouts.json','paired-parent-rollouts.json','training-runtime.json','loss.csv','success.csv','evaluation/checkpoint.json')]
    for i,row in enumerate(rows,1):
        ev = RUN/row['evidence']
        record = json.loads(ev.read_text())
        result = record['result']
        parent = json.loads((REPO/'ckpt/grasp50/evaluation'/ev.name).read_text())
        assert record['checkpoint_sha256']==signature and record['anchor_sha256']==parent['anchor_sha256']
        assert record['demo_id']==parent['demo_id'] and result['episode_seed']==parent['result']['episode_seed']
        assert result['episode_index']==i and result['error'] is None and result['stable_success']==bool(int(row['success']))
        assert digest(ev.with_suffix('.mp4'))==record['replay']['sha256']
        files.append(ev)
        geo = ev.with_name(f'grasp-{i:02d}.json')
        if geo.exists():
            g = json.loads(geo.read_text())
            assert g['checkpoint_sha256']==signature and g['anchor_sha256']==record['anchor_sha256']
            files.append(geo)
        wins += int(result['stable_success'])
        reached.append(result['latched_stage_completion_rate'])
        for key in phases:
            phases[key] += int(result['stage_completion'][key])
    audit = json.loads((RUN/'sampling-audit.json').read_text())
    assert audit['completed_steps']==5000 and set(audit['draws_by_bucket'].values())=={10000}
    assert len(reached)==20 and all(math.isfinite(x) for x in reached)
    out = RUN/'verification.json'
    out.write_text(json.dumps(dict(weights=signature,verified_replays=20,stable_successes=wins,mean_lscr=sum(reached)/20,
                                   stage_counts=phases,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()),
                              indent=2)+'\n')
    files.append(out)
    rel = [str(p.relative_to(REPO)) for p in files]
    assert all(p.is_file() for p in files)
    subprocess.run(['git','add','-f','--',*rel],cwd=REPO,check=True)
    if subprocess.run(['git','diff','--cached','--quiet','--',*rel],cwd=REPO).returncode==1:
        subprocess.run(['git','commit','--only','-m','Archive 5000 expert-phase updates and 20 verified paired rollouts','--',*rel],cwd=REPO,check=True)
    print(out.read_text())

if __name__=='__main__':
    main()
