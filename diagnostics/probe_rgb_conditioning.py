"""Paired image-swap ablation on held-out expert states with identical diffusion noise."""
from pathlib import Path
import csv
import json
import h5py
import numpy as np
import torch
from probe_recorded_actions import CKPT, ROOT, OUT, ArchiveSession, load_policy, camera_image, profile_groups


def indices(f, names):
    state_names=f['robot/joint_names'].asstr()[:].tolist()
    action_names=f['action/action_names'].asstr()[:].tolist()
    states=f['robot/qpos'][:][:,[state_names.index(k) for k in names]].astype(np.float32)
    actions=f['action/commanded'][:][:,[action_names.index(k) for k in names]].astype(np.float32)
    valid=f['frame_valid'][:] & f['action/action_valid'][:] & (f['time/sim_step'][:]<f['meta/homing_start_sim_step'][()])
    starts=np.flatnonzero(np.convolve(valid.astype(int),np.ones(16,int),'valid')==16)
    return states,actions,starts


def main():
    torch.set_num_threads(3)
    contract=json.loads((CKPT/'task_config.json').read_text())
    names=contract['profile']['joint_names']
    groups=profile_groups(names)
    items=sorted((r for r in json.loads((ROOT/'manifests/source.json').read_text())['files'] if r['split']=='eval'),key=lambda r:r['demo_id'])
    session=ArchiveSession(contract,load_policy(CKPT,device='cuda:0'))
    results=[]
    for i,item in enumerate(items):
        other=items[(i+1)%len(items)]
        with h5py.File(ROOT/item['path']) as f,h5py.File(ROOT/other['path']) as alt:
            states,actions,starts=indices(f,names)
            later=starts[starts>=50]
            peak=later[np.argmax(np.abs(actions[later+15][:,groups['arms']]-states[later][:,groups['arms']]).mean(1))]
            _,_,others=indices(alt,names)
            for t,srcpos in ((starts[len(starts)//2],"middle"),(peak,"peak_after_frame_50")):
                other_t=int(others[len(others)//5 if srcpos=="middle" else len(others)*4//5])
                cams=contract['profile']['camera_map'].values()
                obs={"robot_key":contract['profile']['robot_key'],"joint_names":names,"joint_action":{"vector":states[t]},
                     "observation":{cam:{"rgb":camera_image(f,cam,t)} for cam in cams}}
                seed=438100+item['demo_id']*1000+int(t)
                first={}
                variants=[('real',None,seed),('another_noise',None,seed+1),
                          ('swapped',{cam:{"rgb":camera_image(alt,cam,other_t)} for cam in cams},seed)]
                for variant,images,this_seed in variants:
                    session.reset(seed=this_seed)
                    pred=session.get_action_chunk({**obs,'observation':images or obs['observation']})
                    if variant=='real':
                        first=pred.copy()
                    for group in ('all','arms','hands'):
                        mask=groups[group]
                        expected=actions[t:t+16,mask]
                        p=pred[:,mask]
                        q=states[t,mask]
                        ref=first[:,mask]
                        results.append(dict(demo_id=item['demo_id'],frame=t,position=srcpos,variant=variant,group=group,
                                            substitute_demo=other['demo_id'],substitute_frame=other_t,seed=this_seed,
                                            model_mae_rad=float(np.abs(p-expected).mean()),
                                            hold_mae_rad=float(np.abs(q-expected).mean()),
                                            deviation_from_real_rad=float(np.abs(p-ref).mean())))
    session.close()
    with (OUT/'heldout_rgb_ablation.csv').open('w') as stream:
        w=csv.DictWriter(stream,fieldnames=list(results[0]),lineterminator='\n');w.writeheader();w.writerows(results)
    print(len(results),'rows',flush=True)

if __name__=='__main__':
    main()
