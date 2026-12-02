"""Compare the checkpoint rerun with its own recorded demonstration at 20 Hz."""
import argparse
import csv
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[2]
URDF=ROOT.parent/'dex2bench_dataset/URDF-Zoo/kuka+sharpa/multi_iiwa7_with_sharpa.urdf'
TARGETS={'obj_002_master_chef_can_2':('left','Master Chef can'), 'obj_171_msg_3':('left','MSG'),
         'obj_151_milk_box_4':('multi_right','Milk carton'), 'obj_010_potted_meat_can_5':('multi_right','Potted meat can')}

def fingertip_kinematics(names, q, bodies, pos, quat):
    transforms={'link_0':(np.broadcast_to(pos,(len(q),3)),Rotation.from_quat(np.tile(quat[[1,2,3,0]],(len(q),1))))}
    joints=ET.parse(URDF).findall('joint')
    while joints:
        for j in joints.copy():
            parent=j.find('parent').get('link')
            if parent not in transforms:
                continue
            offset=j.find('origin')
            xyz=np.fromstring(offset.get('xyz','0 0 0'),sep=' ')
            ori=Rotation.from_euler('xyz',np.fromstring(offset.get('rpy','0 0 0'),sep=' '))
            x,r=transforms[parent]
            world_pos=x+r.apply(xyz)
            world_rot=r*ori
            if j.get('type')!='fixed':
                axis=np.fromstring(j.find('axis').get('xyz'),sep=' ')
                angle=q[:,names.index(j.get('name'))]
                world_rot=world_rot*Rotation.from_rotvec(angle[:,None]*axis)
            transforms[j.find('child').get('link')]=(world_pos,world_rot)
            joints.remove(j)
    return np.stack([transforms[name][0] for name in bodies],axis=1)

def runs(x):
    indices=np.flatnonzero(np.diff(np.r_[False,x,False]))
    return np.diff(indices.reshape(-1,2),axis=1).ravel()

def score(phase, t, object_pose, pts, corners_local, finger_names):
    rot=Rotation.from_quat(object_pose[:,3:])
    lo,hi=corners_local.min(0),corners_local.max(0)
    loc=np.stack([rot.inv().apply(pts[:,i]-object_pose[:,:3]) for i in range(5)],axis=1)
    gaps=np.linalg.norm(np.maximum(0,np.maximum(lo-loc,loc-hi)),axis=2)
    thumb=gaps[:,finger_names.index('thumb')]
    others=np.delete(gaps,finger_names.index('thumb'),axis=1).min(1)
    two_sided=np.maximum(thumb,others)
    k=np.argmin(two_sided)
    thumb_pos=pts[:,finger_names.index('thumb')]
    idx_pos=pts[:,finger_names.index('index')]
    aperture=np.linalg.norm(thumb_pos-idx_pos,axis=1)
    center=object_pose[:,:3]+rot.apply((lo+hi)/2)
    height=(center-center[0])[:,2]
    disp=np.linalg.norm((center-center[0])[:,:2],axis=1)
    i=np.flatnonzero(two_sided<=.02)
    info={'source':phase,'nearest_tip_mm':gaps.min()*1000,'two_tips_mm':np.sort(gaps,axis=1)[:,1].min()*1000,
          'thumb_and_any_other_min_mm':two_sided[k]*1000,'closest_thumb_other_s':t[k],
          'first_thumb_other_within_20mm_s':t[i[0]] if len(i) else None,
          'longest_thumb_other_within_20mm_s':max(runs(two_sided<=.02),default=0)/20,
          'closest_thumb_other_aperture_mm':aperture[k]*1000,
          'max_height_gain_mm':height.max()*1000,'max_planar_displacement_mm':disp.max()*1000,
          'longest_height_gain_gt20mm_s':max(runs(height>.02),default=0)/20,
          'first_height_gain_gt20mm_s':t[np.flatnonzero(height>.02)[0]] if (height>.02).any() else None}
    return info, np.stack([gaps.min(1)*100,two_sided*100,height*100,aperture*100],axis=1)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('trace_dir',type=Path)
    d=p.parse_args().trace_dir
    meta=json.loads((d/'trace_meta.json').read_text())
    trace=np.load(d/'trace.npz')
    trial=json.loads((ROOT/'ckpt/evaluation/attempt-01.json').read_text())
    bodies=meta['body_names']
    i=bodies.index('link_0')
    root_pos,root_rot=trace['body_pos'][0,i],trace['body_quat_wxyz'][0,i]
    tips=[name for name in bodies if 'fingertip' in name]
    fks=fingertip_kinematics(meta['joint_names'],trace['qpos'],tips,root_pos,root_rot)
    actual=trace['body_pos'][:,[bodies.index(n) for n in tips]]
    discrepancies=np.linalg.norm(fks-actual,axis=2)
    audit={'fk_median_mm':float(np.median(discrepancies)*1000),'fk_p99_mm':float(np.quantile(discrepancies,.99)*1000),'fk_max_mm':float(np.max(discrepancies)*1000),'policy_observations':len(trace['step'])}
    if audit['fk_max_mm']>5: raise ValueError(audit)
    clk=trace['step']/60
    with h5py.File(ROOT/trial['anchor']) as h:
        end=np.searchsorted(h['time/sim_step'][:],h['meta/homing_start_sim_step'][()])
        te=(h['time/sim_step'][:end]-h['time/sim_step'][0])/60
        joints=h['robot/joint_names'].asstr()[:].tolist()
        expert=fingertip_kinematics(joints,h['robot/qpos'][:end],tips,root_pos,root_rot)
        objects={key:h['objects'][key]['pose_world'][:end] for key in TARGETS}
    fig,axes=plt.subplots(4,2,figsize=(11,9),sharex=True)
    summary=[]
    for n,(obj,(side,label)) in enumerate(TARGETS.items()):
        bounds=meta['initial_object_bounds'][obj]
        p0=np.array(bounds['pose'])
        corners=Rotation.from_quat(p0[3:]).inv().apply(np.array(bounds['corners_world'])-p0[:3])
        po=trace['object_pose_xyzw'][:,meta['object_ids'].index(obj)]
        idx=[j for j,name in enumerate(tips) if name.startswith(side)]
        fingers=[tips[j].split('_')[-2] for j in idx]
        audit[obj+'_initial_position_diff_mm']=float(np.linalg.norm(po[0,:3]-objects[obj][0,:3])*1000)
        for source,t,poses,hand in [('model',clk,po,actual),('demonstration',te,objects[obj],expert)]:
            info,signals=score(source,t,poses,hand[:,idx],corners,fingers)
            info={'object':obj,'assigned_hand':side,**info}
            summary.append(info)
            for j,column in enumerate([1,2]):
                axes[n,j].plot(t,signals[:,column],label=source,linewidth=1.3,color='#C15F3F' if source=='model' else '#206A78')
        axes[n,0].set_ylabel(label+'\ncm')
        for ax in axes[n]:
            ax.grid(axis='y',alpha=.2)
            ax.axhline(2,color='#707773',ls=':',lw=1)
    axes[0,0].set_title('Assigned thumb and nearest other finger\nDistance to object bounding box')
    axes[0,1].set_title('Object geometric center\nHeight relative to episode start')
    axes[0,1].legend()
    for ax in axes[-1]:ax.set_xlabel('Simulated time (s)')
    for name,cond in [('left_arm', lambda n:n.startswith('A')),('right_arm',lambda n:n.startswith('multi_A')),
                        ('left_hand',lambda n:n.startswith('left_')),('right_hand',lambda n:n.startswith('multi_right_'))]:
        idx=[i for i,j in enumerate(meta['joint_names']) if j in meta['active_names'] and cond(j)]
        err=np.abs(trace['qpos'][:,idx]-trace['target'][:,idx])
        audit[name+'_target_tracking_mae_rad']=float(err.mean())
        audit[name+'_target_tracking_p95_rad']=float(np.quantile(err,.95))
    fig.tight_layout()
    fig.savefig(d/'grasp_phases.png',dpi=150)
    (d/'trace_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    with (d/'object_phases.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=summary[0])
        writer.writeheader()
        writer.writerows(summary)
    print(audit)
    for row in summary: print(row)
if __name__=='__main__':
    main()
