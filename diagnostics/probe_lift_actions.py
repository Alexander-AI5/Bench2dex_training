"""Compare the final policy to expert commands around recorded objects' first sustained 2 cm lift."""
import argparse
import csv
from pathlib import Path
import json
import h5py
import numpy as np
import torch
from probe_rgb_conditioning import indices
from probe_recorded_actions import CKPT, ROOT, OUT, ArchiveSession, load_policy, camera_image, profile_groups

ITEMS=[('chef','obj_002_master_chef_can_2','left'),('meat','obj_010_potted_meat_can_5','right'),
       ('milk','obj_151_milk_box_4','right'),('msg','obj_171_msg_3','left')]


def main(checkpoint=CKPT, output_dir=OUT):
    torch.set_num_threads(3)
    contract=json.loads((checkpoint/'task_config.json').read_text())
    names=contract['profile']['joint_names']
    groups=profile_groups(names)
    episodes=sorted((r for r in json.loads((ROOT/'manifests/source.json').read_text())['files'] if r['split']=='eval'),key=lambda r:r['demo_id'])
    session=ArchiveSession(contract,load_policy(checkpoint,device='cuda:0'))
    records=[]
    for i,item in enumerate(episodes):
        alt_item=episodes[(i+1)%len(episodes)]
        with h5py.File(ROOT/item['path']) as f,h5py.File(ROOT/alt_item['path']) as alt:
            states,actions,starts=indices(f,names)
            _,_,alt_starts=indices(alt,names)
            cameras=contract['profile']['camera_map'].values()
            for short,key,side in ITEMS:
                z=f['objects/'+key+'/pose_world'][:starts[-1]+16,2]
                high=z>=float(z[0])+.02
                first=np.flatnonzero(np.convolve(high.astype(int),np.ones(3,int),'valid')==3)
                if not len(first):
                    print('no_event',item['demo_id'],short)
                    continue
                lift=int(first[0])
                for offset in (-8,0,6):
                    t=lift+offset
                    if t not in starts: continue
                    state=states[t]
                    obs={"robot_key":contract['profile']['robot_key'],"joint_names":names,"joint_action":{"vector":state},
                         "observation":{cam:{"rgb":camera_image(f,cam,t)} for cam in cameras}}
                    seed=438100+item['demo_id']*1000+t
                    session.reset(seed=seed)
                    true_pred=session.get_action_chunk(obs)
                    alt_t=int(alt_starts[len(alt_starts)//5 if t>len(states)//2 else len(alt_starts)*4//5])
                    swapped={**obs,"observation":{cam:{"rgb":camera_image(alt,cam,alt_t)} for cam in cameras}}
                    session.reset(seed=seed)
                    swapped_pred=session.get_action_chunk(swapped)
                    for part in ('arm','hand'):
                        mask=groups[side+'_'+part]
                        expert=actions[t:t+16,mask]
                        output=true_pred[:,mask]
                        records.append(dict(demo_id=item['demo_id'],object=short,side=side,part=part,lift_frame=lift,offset=offset,frame=t,
                                            other_id=alt_item['demo_id'],other_frame=alt_t,seed=seed,
                                            model_mae_rad=float(np.abs(output-expert).mean()),
                                            hold_mae_rad=float(np.abs(state[mask]-expert).mean()),
                                            model_motion_rad=float(np.abs(output-state[mask]).mean()),
                                            swapped_mae_rad=float(np.abs(swapped_pred[:,mask]-expert).mean()),
                                            swap_change_rad=float(np.abs(swapped_pred[:,mask]-output).mean())))
    session.close()
    output_dir.mkdir(parents=True, exist_ok=True)
    temp = output_dir / '.heldout_lift_actions.tmp'
    with temp.open('w', newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(records[0]),lineterminator='\n')
        w.writeheader(); w.writerows(records)
    temp.replace(output_dir/'heldout_lift_actions.csv')
    print('scored',len(records),flush=True)

if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CKPT)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    main(args.checkpoint, args.output_dir)
