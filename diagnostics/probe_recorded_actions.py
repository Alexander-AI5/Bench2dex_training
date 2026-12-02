"""Probe final deployed policy from recorded states, without feeding demonstration actions to the policy."""
import csv
import io
import json
from pathlib import Path
import sys

import h5py
import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / 'ckpt/checkpoint-5000'
OUT = Path(__file__).resolve().parent
BENCH = ROOT.parent / 'Bench2Dex'
sys.path[:0] = [str(BENCH), str(BENCH / 'policy/GR00T_n17'), str(ROOT.parent / 'policy_ckpt/_n17_runtime')]
from deploy_policy import ArchiveSession
from loader import load_policy


def camera_image(f, name, t):
    with Image.open(io.BytesIO(bytes(f[f'cameras/{name}/rgb'][int(t)]))) as im:
        return np.asarray(im.convert('RGB'))


def profile_groups(names):
    arm = np.array([n.removeprefix("multi_") in [f"A{i}" for i in range(1, 8)] for n in names])
    right = np.array([n.startswith("multi_") for n in names])
    return {"all":np.ones(len(names),bool), "arms":arm, "hands":~arm, "left_arm":arm&~right,
            "right_arm":arm&right, "left_hand":~arm&~right, "right_hand":~arm&right}


def error_summary(pred, target, state):
    err = pred-target
    model = pred-state
    expert = target-state
    return {
        "n": int(err.size),
        "sum_absolute_error": float(np.abs(err).sum()),
        "sum_hold_error":float(np.abs(expert).sum()),
        "sum_absolute_pred_motion":float(np.abs(model).sum()),
        "sum_model_squared":float(np.square(model).sum()),
        "sum_expert_squared":float(np.square(expert).sum()),
        "sum_dot":float((model*expert).sum()),
        "end_abs_error":float(np.abs(err[-1]).mean()),
        "end_hold_error":float(np.abs(expert[-1]).mean()),
    }


def main():
    torch.set_num_threads(3)
    contract=json.loads((CKPT/'task_config.json').read_text())
    names=contract['profile']['joint_names']
    groups=profile_groups(names)
    all_files=json.loads((ROOT/'manifests/source.json').read_text())['files']
    episodes=sorted((r for r in all_files if Path(r['path']).stem.count('_')==1),key=lambda r:r['demo_id'])
    assert len(episodes)==50 and len({r['demo_id'] for r in episodes})==50
    session=ArchiveSession(contract,load_policy(CKPT,device='cuda:0'))
    records=[]
    for item in episodes:
        with h5py.File(ROOT/item['path']) as f:
            state_names=f['robot/joint_names'].asstr()[:].tolist()
            action_names=f['action/action_names'].asstr()[:].tolist()
            states=f['robot/qpos'][:][:,[state_names.index(k) for k in names]].astype(np.float32)
            actions=f['action/commanded'][:][:,[action_names.index(k) for k in names]].astype(np.float32)
            valid=(f['frame_valid'][:] & f['action/action_valid'][:] &
                   (f['time/sim_step'][:]<f['meta/homing_start_sim_step'][()]) &
                   np.isfinite(states).all(1) & np.isfinite(actions).all(1))
            starts=np.flatnonzero(np.convolve(valid.astype(int),np.ones(16,int),'valid')==16)
            assert len(starts)>16
            arm_changes=actions[starts+15][:,groups['arms']]-states[starts][:,groups['arms']]
            selected={label:int(starts[round(frac*(len(starts)-1))]) for label,frac in
                      [('start',0.),('q20',.2),('q40',.4),('q60',.6),('q80',.8),('end',1.)]}
            selected['peak_arm_motion']=int(starts[np.argmax(np.abs(arm_changes).mean(1))])
            if item['demo_id']%10==0:
                print(item['demo_id'], selected, flush=True)
            for label,t in selected.items():
                state=states[t]
                observation={"robot_key":contract['profile']['robot_key'],"joint_names":names,
                             "joint_action":{"vector":state},"observation":{
                                 cam:{"rgb":camera_image(f,cam,t)} for cam in contract['profile']['camera_map'].values()}}
                seed=438100+item['demo_id']*1000+t
                session.reset(seed=seed)
                pred=session.get_action_chunk(observation)
                for group,mask in groups.items():
                    row=dict(split=item['split'],demo_id=item['demo_id'],position=label,frame=t,
                             seed=seed,group=group)
                    row.update(error_summary(pred[:,mask].astype(float),actions[t:t+16,mask].astype(float),state[mask]))
                    records.append(row)
    session.close()
    with (OUT/'recorded_action_errors.csv').open('w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(records[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(records)
    print('Saved',len(records),'records',flush=True)


if __name__=='__main__':
    main()
