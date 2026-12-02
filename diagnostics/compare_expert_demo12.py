"""Compare the held-out demo for trial 7 with the two prior matched policy rollouts."""
import json
import sys
from pathlib import Path
import h5py
import numpy as np
from scipy.spatial.transform import Rotation
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / 'Bench2Dex'))
from success.custom import task_26_canned_food_tray_line_arrangement as task
CHEF = 'obj_002_master_chef_can_2'

def pose_summary(poses, bounds):
    rot = Rotation.from_quat(poses[:,3:])
    center = poses[:,:3] + rot.apply(np.mean(bounds,axis=0))
    tilt = np.rad2deg(np.arccos(np.clip(rot.apply([0,0,1])[:,2],-1,1)))
    return {'highest_center_lift_mm': round(float(1000*(center[:,2].max()-center[0,2])),2),
            'final_upright_tilt_deg': round(float(tilt[-1]),2),
            'max_upright_tilt_deg': round(float(tilt.max()),2)}

def main():
    item = next(r for r in json.loads((ROOT/'manifests/source.json').read_text())['files']
                if r['demo_id']==12 and r['split']=='eval')
    out = {'demo_id':12,'heldout_attempt':7}
    with h5py.File(ROOT/item['path']) as f:
        cutoff = np.searchsorted(f['time/sim_step'][:],f['meta/homing_start_sim_step'][()])
        valid = f['frame_valid'][:cutoff].astype(bool)
        bounds = json.loads(f['meta/local_bboxes'][()])[CHEF]
        poses = f['objects/'+CHEF+'/pose_world'][:cutoff]
        fields = {k:{v:f[f'objects/{k}/{v}'][:cutoff] for v in ('pose_world','lin_vel_world','ang_vel_world')}
                  for k in [*task._ALL_OBJ_IDS,'obj_130_tray_1']}
        events = {k:[] for k in [*task._ALL_OBJ_IDS,'terminal']}
        for i in range(cutoff):
            state = {k:{v:a[i] for v,a in group.items()} for k,group in fields.items()}
            for k in events:
                params = {'phase':'terminal'} if k=='terminal' else {'phase':'stage','object':k}
                events[k].append(bool(valid[i] and task.check_success(state,{},params)))
        expert = pose_summary(poses[valid],bounds)
        expert['first_stable_start_s'] = {k:round(int(np.flatnonzero(np.convolve(mask,np.ones(11),'valid')==11)[0])/20,2)
                                         for k,mask in events.items()}
        out['official_demonstration_prehoming'] = expert
    for run in ('grasp50','grasp-relative'):
        run_root = ROOT.parent/('task26-'+run)
        evidence = json.loads((run_root/'ckpt/evaluation/attempt-07.json').read_text())
        assert evidence['demo_id']==12 and evidence['anchor_sha256']==item['sha256']
        poses = np.load(run_root/evidence['benchmark_output']/'grasp-trace.npz')['poses_w_xyzw'][:,0]
        info = pose_summary(poses,bounds)
        info.update(json.loads((run_root/'ckpt/evaluation/grasp-07.json').read_text())['objects'][CHEF])
        info['first_completion_step']=evidence['result']['stage_first_completion_step']['place_can_1']
        info['final_completion']=evidence['result']['current_stage_completion']['place_can_1']
        out[run] = info
    (ROOT/'ckpt/demo12-comparison.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))

if __name__=='__main__':
    main()
