"""Observe post-physics joint, body, commanded and object poses at 20 Hz."""
import json
import os
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT.parent/'Bench2Dex'))
import run_policy as rp
from benchmark.metric_tracker import MetricTracker
out=Path(rp.args_cli.output_dir)
execution_horizon=int(os.environ.get("TASK26_DIAGNOSTIC_PREFIX",16))
if not 1 <= execution_horizon <= 16:
    raise ValueError("Execution horizon must be between 1 and 16")
if execution_horizon < 16:
    get_actions=rp.RemotePolicyClient.get_action
    def truncated_actions(client,*args,**kwargs):
        actions=np.asarray(get_actions(client,*args,**kwargs))
        if actions.shape != (16,54):
            raise ValueError(f"Unexpected action chunk {actions.shape}")
        return actions[:execution_horizon]
    rp.RemotePolicyClient.get_action=truncated_actions
(out/"execution_protocol.json").write_text(json.dumps({"predicted_horizon":16,"execution_horizon":execution_horizon,"capture_rate_hz":20}))

update=MetricTracker.update
command=rp._joint_command_context
get_states=rp._get_object_states
robot=None
rows=[]
boxes={}
def instrument_command(art, *args, **kwargs):
    global robot
    robot=art
    return command(art,*args,**kwargs)
def instrument_states(objects, *args):
    result=get_states(objects,*args)
    if not boxes:
        try:
            from pxr import Usd,UsdGeom
            import omni.usd
            stage=omni.usd.get_context().get_stage()
            cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render','proxy'])
            for key in result:
                obj=objects[key]
                path=obj.root_physx_view.prim_paths[0]
                prim=stage.GetPrimAtPath(path)
                # Untransformed bound in the object's local coordinates. Keep all
                # eight world corners from the current USD prim at initialization.
                world=cache.ComputeWorldBound(prim)
                corners=[list(world.GetMatrix().Transform(world.GetRange().GetCorner(i))) for i in range(8)]
                boxes[key]={'path':path,'corners_world':corners, 'pose':result[key]['pose_world'].tolist()}
        except Exception as exc:
            boxes['error']=repr(exc)
    return result
def instrument_update(self,states,*,sim_step,**kw):
    result=update(self,states,sim_step=sim_step,**kw)
    if sim_step%3==0 and robot is not None:
        data=robot.data
        cmd=kw['joint_command']
        names=list(robot.body_names)
        objids=sorted(states)
        if not rows:
            info={'body_names':names,'object_ids':objids,'joint_names':cmd['full_joint_names'],'active_names':cmd['active_joint_names'],'initial_object_bounds':boxes,'dt':kw['dt'],'contact_fields':{k:list(v.keys()) for k,v in states.items()}}
            (out/'trace_meta.json').write_text(json.dumps(info,indent=2))
        item=(sim_step,data.body_link_pos_w[0].detach().cpu().numpy().copy(),
              data.body_link_quat_w[0].detach().cpu().numpy().copy(),
              np.stack([states[k]['pose_world'] for k in objids]).copy(),
              kw['robot_state']['qpos'].copy(),cmd['expanded_full_target'].copy())
        rows.append(item)
        if sim_step in (0, 300, 600,1200,1800,2400,2610): save()
    return result
def save():
    if rows:
        fields=['step','body_pos','body_quat_wxyz','object_pose_xyzw','qpos','target']
        np.savez_compressed(out/'trace.npz.tmp',**{key:np.asarray(vals) for key,vals in zip(fields,zip(*rows))})
        (out/'trace.npz.tmp.npz').replace(out/'trace.npz')
rp._joint_command_context=instrument_command
rp._get_object_states=instrument_states
MetricTracker.update=instrument_update
import atexit
atexit.register(save)
try:
    rp.main()
finally:
    save()
