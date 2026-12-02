"""Run instrumented trial 1 with the frozen evaluation settings."""
from pathlib import Path
import json
import os
import sys
import subprocess
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import evaluate as e
if len(sys.argv) != 2:
    raise SystemExit("Pass a fresh output directory")
out = Path(sys.argv[1]).resolve()
out.mkdir(parents=True, exist_ok=False)
anchor = json.loads((e.EVAL/'attempt-01.json').read_text())['anchor']
with e.policy_server(3, out) as port:
    cmd = [str(e.SIM_ENV/'bin/python'), '-u', str(HERE/'trace_rollout.py'), '--headless', '--device', 'cuda:0',
           '--kit_args=--/renderer/multiGpu/enabled=false','--task',e.SCENE,'--robot-key',e.ROBOT,
           '--policy-type','REMOTE','--policy-name','GR00T_n17','--policy-display-name','task26-groot/checkpoint-5000',
           '--remote-port',str(port),'--enable-rgb','--active-dof','--early-stop','--generalization-profile','none',
           '--anchor-hdf5',str(ROOT/anchor),'--seed','100000000','--start-episode','1','--num-episodes','1',
           '--episode-steps',str(e.rollout_budget()[0]),'--output-dir',str(out)]
    env = dict(os.environ,OMNI_KIT_ACCEPT_EULA='YES')
    env.pop('CUDA_VISIBLE_DEVICES',None)
    env['LD_LIBRARY_PATH']=str(e.SIM_ENV/'glu/usr/lib/x86_64-linux-gnu')+':'+env.get('LD_LIBRARY_PATH','')
    with (out/'sim.log').open('w') as f:
        subprocess.run(cmd,check=True,env=env,cwd=e.BENCH,stdout=f,stderr=subprocess.STDOUT)
