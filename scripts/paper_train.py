"""Task 26 single-task N1.7 full fine-tuning using the Bench2Dex Appendix F budget."""
import csv
import fcntl
import hashlib
import math
import os
import shutil
import sys
import time
from functools import partial
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, MixedPrecision, StateDictType, FullStateDictConfig
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from safetensors.torch import save_file
from train import ROOT, MODEL_ROOT, MANIFESTS, RUNTIME_DEFAULT, Windows, make_model, make_processor, read, write_atomic

STEPS=20000
BATCH=64
RATE=1e-4
SEED=42
CKPT=ROOT/'ckpt'
FINAL=CKPT/f'checkpoint-{STEPS}'

def save_resume(model, optimizer, rank, step, previous, spec):
    folder=CKPT/f'resume-{step:05}'
    folder.mkdir(exist_ok=True)
    target=folder/f'rank-{rank}.pt'
    temp=target.with_suffix('.tmp')
    torch.save(dict(step=step, spec=spec, cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(),
                    shards={n:p.detach().cpu() for n,p in model.named_parameters()},
                    optimizer=optimizer.state_dict()),temp)
    temp.replace(target)
    dist.barrier()
    if rank==0:
        write_atomic(CKPT/'resume-index.json',dict(step=step,world_size=dist.get_world_size()))
        if previous and previous!=step: shutil.rmtree(CKPT/f'resume-{previous:05}')
    dist.barrier()

def run():
    local=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local);dist.init_process_group('nccl',device_id=torch.device('cuda',local))
    rank=dist.get_rank();world=dist.get_world_size();assert world in (4,7,8)
    if rank==0:
        lock=(CKPT/'.paper.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if FINAL.is_dir(): return
    torch.set_num_threads(2);torch.manual_seed(SEED)
    sys.path.insert(0,RUNTIME_DEFAULT)
    base=MODEL_ROOT/'GR00T-N1.7-3B';cosmos=MODEL_ROOT/'Cosmos-Reason2-2B'
    stage=CKPT/'processor';stage.mkdir(exist_ok=True)
    alias=stage/'nvidia/Cosmos-Reason2-2B'
    if rank==0:
        alias.parent.mkdir(exist_ok=True)
        if not alias.exists(): alias.symlink_to(cosmos)
    dist.barrier()
    template=read(MANIFESTS/'task_config.json');profile=template['profile']
    micro=int(os.environ.get('PAPER_MICRO_BATCH','1')); accum=math.ceil(BATCH/(world*micro))
    assert micro == 1
    ids=[int(x) for x in os.environ.get('TRAIN_PHYSICAL_GPUS',os.environ['CUDA_VISIBLE_DEVICES']).split(',')]
    spec=dict(max_steps=STEPS,effective_batch=BATCH,local_batch_size=micro,gradient_accumulation=accum,
              base_model='nvidia/GR00T-N1.7-3B',base_revision='373d34e2723d928870157d07dc216a19a624b5bb',parent_task_steps=0,peak_lr=RATE,warmup_steps=1000,trainable='full backbone and full action head',optimizer='AdamW',
              dtype='FP32 sharded master, BF16 compute',sampling='uniform valid training windows',world_size=world,
              train_manifest_sha256=hashlib.sha256((MANIFESTS/'train.json').read_bytes()).hexdigest())
    runtime=dict(world_size=world,global_batch_size=BATCH,local_batch_size=micro,gpu_ids=ids,gradient_accumulation=accum,
                 device_name=torch.cuda.get_device_name(),backend='FSDP FULL_SHARD')
    if rank==0:
        write_atomic(CKPT/'training-runtime.json',runtime)
        template.update(training=spec,base_model='nvidia/GR00T-N1.7-3B')
        template['job']['max_steps']=STEPS
        write_atomic(stage/'task_config.json',template)
        processor=make_processor(base,alias,profile,stage,MANIFESTS/'statistics.json',False)
    dist.barrier()
    if rank:
        from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor
        processor=Gr00tN1d7Processor.from_pretrained(stage,model_name=str(alias));processor.eval()
    samples=Windows(read(MANIFESTS/'train.json'),profile)
    model,_=make_model(base,alias,profile['embodiment_id'],full=True)
    assert all(p.requires_grad for p in model.parameters()), "Frozen parameters in full fine-tune"
    blocks=set(type(layer) for seq in (model.backbone.model.language_model.layers,model.backbone.model.visual.blocks,
                                       model.action_head.model.transformer_blocks) for layer in seq)
    model.backbone.model.config.text_config.use_cache=False
    model.backbone.model.language_model.config.use_cache=False
    config=model.config
    if rank==0: print('Fully trainable parameters:',sum(p.numel() for p in model.parameters() if p.requires_grad),flush=True)
    wrapper=partial(transformer_auto_wrap_policy,transformer_layer_cls=blocks)
    model=FSDP(model,auto_wrap_policy=wrapper,device_id=local,
               mixed_precision=MixedPrecision(param_dtype=torch.bfloat16,reduce_dtype=torch.float32,buffer_dtype=torch.bfloat16),
               limit_all_gathers=True,use_orig_params=True)
    optimizer=torch.optim.AdamW(model.parameters(),lr=RATE,weight_decay=1e-5,fused=True)
    torch.manual_seed(SEED+rank)
    resume=CKPT/'resume-index.json';previous=read(resume)['step'] if resume.exists() else 0
    old_world=read(resume).get("world_size",4) if previous else world
    if previous and old_world != world:
        from reshard_resume import restore
        restore(CKPT/f'resume-{previous:05}',old_world,model,optimizer,spec,previous)
        torch.manual_seed(SEED+previous*world+rank)
    elif previous:
        saved=torch.load(CKPT/f'resume-{previous:05}'/f'rank-{rank}.pt',map_location='cpu',weights_only=True,mmap=True)
        assert saved['spec']==spec and saved['step']==previous
        with torch.no_grad():
            for n,p in model.named_parameters():p.copy_(saved['shards'][n])
        optimizer.load_state_dict(saved['optimizer']);torch.set_rng_state(saved['cpu']);torch.cuda.set_rng_state(saved['cuda']);del saved
    if rank==0:
        lossfile=CKPT/'loss.csv'
        kept=lossfile.read_text().splitlines()[1:previous+1] if previous else []
        assert len(kept)==previous
        tmp=lossfile.with_suffix('.tmp');tmp.write_text('\n'.join(['step,loss',*kept])+'\n');tmp.replace(lossfile)
        log=lossfile.open('a',buffering=1)
    start=previous;clock=time.monotonic()
    for step in range(previous+1,STEPS+1):
        draws=np.random.default_rng([SEED,step]).choice(samples.ends[-1],BATCH,replace=False)
        slots=np.arange(accum*world).reshape(accum,world)[:,rank]
        factor=step/1000 if step<=1000 else 0.5*(1+math.cos(math.pi*(step-1000)/(STEPS-1000)))
        optimizer.param_groups[0]['lr']=RATE*factor
        optimizer.zero_grad(set_to_none=True)
        value=torch.zeros((),device=local)
        for slot in slots:
            micro_indices=[draws[slot % BATCH]]
            batch=processor.collator([processor(samples.sample(int(i))) for i in micro_indices])
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss=model(**batch)['loss'] * (world/BATCH if slot < BATCH else 0.0)
            loss.backward();value+=loss.detach().float()
        model.clip_grad_norm_(1.0)
        dist.all_reduce(value);v=value.item()/world
        if not math.isfinite(v):raise FloatingPointError(step)
        optimizer.step()
        if rank==0:
            log.write(f'{step},{v}\n')
            if step<=3 or step%10==0:
                runtime.update(step=step,seconds_per_step=(time.monotonic()-clock)/(step-start))
                write_atomic(CKPT/'training-runtime.json',runtime)
                print(f'step={step} mean_loss={v:.6f} seconds/update={runtime["seconds_per_step"]:.3f}',flush=True)
        if step in (10,11) or step%250==0:
            save_resume(model,optimizer,rank,step,previous,spec);previous=step
    with FSDP.state_dict_type(model,StateDictType.FULL_STATE_DICT,FullStateDictConfig(offload_to_cpu=True,rank0_only=True)):
        state=model.state_dict()
    if rank==0:
        dest=CKPT/'.export-20000';dest.mkdir(exist_ok=True)
        # Clone tied tensors before safetensors serialization.
        save_file({k:(t.bfloat16() if t.is_floating_point() else t).contiguous().clone() for k,t in state.items()},str(dest/'model.safetensors'),metadata={'format':'pt'})
        config.model_name='nvidia/Cosmos-Reason2-2B';config.save_pretrained(dest)
        for name in ('processor_config.json','embodiment_id.json','statistics.json','task_config.json'):shutil.copy2(stage/name,dest/name)
        write_atomic(dest/'archive_info.json',dict(format_version=1,variant='gr00t_n17',task='26',robot=profile['robot_key'],
            checkpoint_step=STEPS,source_checkpoint='nvidia/GR00T-N1.7-3B',tactile_tensor_count=0,
            cosmos_path_relative_to_repository=os.path.relpath(cosmos,FINAL.resolve().parents[2]),
            training_state_included=False,training_spec=spec))
        dest.rename(FINAL)
    dist.barrier();dist.destroy_process_group()

if __name__=='__main__':run()
