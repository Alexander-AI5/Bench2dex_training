"""Task 26 RGB-only parameter-efficient fine-tuning using NVIDIA's N1.7 training loss."""
import argparse
import bisect
import csv
from contextlib import nullcontext
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import h5py
import numpy as np
from PIL import Image
from safetensors.torch import load_file, save_model
import torch
import torch.distributed as dist
from torch import nn
from functools import partial
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, MixedPrecision, StateDictType, FullStateDictConfig, FullOptimStateDictConfig
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from transformers import AutoConfig, AutoModel

ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = ROOT / "manifests"
RUNTIME_DEFAULT = "/data/gxy/policy_ckpt/_n17_runtime/Isaac-GR00T-N1.7"
MODEL_ROOT = Path("/data/gxy/policy_ckpt/pretrained")
STEPS = 40000
RATE = 1e-4
SEED = 42


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n")


class Windows:
    """Uniform samples over complete windows from the frozen train split."""
    def __init__(self, rows, profile):
        self.rows = rows
        self.profile = profile
        self.ends = np.cumsum([r["windows"] for r in rows]).tolist()
        self.frames = [np.concatenate([np.arange(a, b) for a, b in r["valid_ranges"]]) for r in rows]
        self.files = {}

    def sample(self, index):
        from gr00t.data.embodiment_tags import EmbodimentTag
        from gr00t.data.types import MessageType, VLAStepData

        i = bisect.bisect_right(self.ends, index)
        row = self.rows[i]
        if i not in self.files:
            self.files[i] = h5py.File(ROOT / row["path"], "r", rdcc_nbytes=1048576)
        episode = self.files[i]
        start = index - (self.ends[i - 1] if i else 0)
        frames = self.frames[i][start:start + self.profile["action_horizon"]]
        t = int(frames[0])
        state = episode["robot/qpos"][t][row["state_columns"]].astype(np.float32)[None]
        actions = episode["action/commanded"][frames][:, row["action_columns"]].astype(np.float32)
        views = {}
        for key, camera in self.profile["camera_map"].items():
            with Image.open(io.BytesIO(bytes(episode[f"cameras/{camera}/rgb"][t]))) as rgb:
                views[key] = np.asarray(rgb.convert("RGB"))[None]
        sample = VLAStepData(images=views, states={"qpos": state}, actions={"qpos": actions},
                             text=self.profile["prompt"], embodiment=EmbodimentTag.NEW_EMBODIMENT)
        return [{"type": MessageType.EPISODE_STEP.value, "content": sample}]


def make_processor(base, cosmos, profile, stage, statistics, relative):
    from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor

    settings = read(base / "processor_config.json")
    kwargs = settings["processor_kwargs"]
    def modality(offsets, keys):
        return {"delta_indices": offsets, "modality_keys": keys}
    action = modality(list(range(profile["action_horizon"])), ["qpos"])
    action["action_configs"] = [{"rep": "RELATIVE" if relative else "ABSOLUTE", "type": "NON_EEF", "format": "DEFAULT"}]
    kwargs.update(model_name="nvidia/Cosmos-Reason2-2B", use_relative_action=relative)
    kwargs["modality_configs"] = {"new_embodiment": {
        "video": modality([0], list(profile["camera_map"])),
        "state": modality([0], ["qpos"]), "action": action,
        "language": modality([0], ["annotation.human.action.task_description"])}}
    write(stage / "processor_config.json", settings)
    write(stage / "embodiment_id.json", {"new_embodiment": profile["embodiment_id"]})
    shutil.copyfile(statistics, stage / "statistics.json")
    processor = Gr00tN1d7Processor.from_pretrained(stage, model_name=str(cosmos))
    processor.eval()  # deterministic crops for evaluation and a resumable first RGB baseline
    return processor


class ActiveLinear(nn.Module):
    """Optimize only the active robot's row of an upstream CategorySpecificLinear."""
    def __init__(self, original, category):
        super().__init__()
        self.W = nn.Parameter(original.W[category].detach().float().clone())
        self.b = nn.Parameter(original.b[category].detach().float().clone())

    def forward(self, x, cat_ids):
        return torch.nn.functional.linear(x, self.W.T, self.b)


def make_model(base, cosmos, category, device="cuda"):
    import gr00t.model  # Register N1.7.

    config = AutoConfig.from_pretrained(base, local_files_only=True)
    config.model_name = str(cosmos)
    config.tune_visual = config.tune_llm = False
    config.tune_diffusion_model = config.tune_vlln = config.tune_projector = True
    config.tune_top_llm_layers = 0
    model = AutoModel.from_config(config).to(dtype=torch.bfloat16)
    index = read(base / "model.safetensors.index.json")["weight_map"]
    supplied = set()
    for shard in sorted(set(index.values())):
        state = load_file(str(base / shard))
        result = model.load_state_dict(state, strict=False)
        if result.unexpected_keys:
            raise ValueError(f"Unknown generic checkpoint weights: {result.unexpected_keys}")
        supplied.update(state)
        del state
    missing = set(model.state_dict()) - supplied
    # Hugging Face deduplicates tied lm_head and token embeddings in sharded files.
    pointers = {p.data_ptr() for k,p in model.state_dict().items() if k in supplied}
    unmatched = [k for k in missing if model.state_dict()[k].data_ptr() not in pointers]
    if unmatched:
        raise ValueError(f"Uninitialized model parameters: {unmatched}")
    # Upstream samples Beta on CPU before moving times to the action dtype.
    # Model construction under the BF16 config otherwise creates a BF16 Dirichlet.
    model.action_head.beta_dist = torch.distributions.Beta(
        torch.tensor(config.noise_beta_alpha, dtype=torch.float32),
        torch.tensor(config.noise_beta_beta, dtype=torch.float32))
    model.requires_grad_(False)
    model.backbone.eval()
    model.action_head.float().requires_grad_(True).train()
    if any(p.requires_grad for p in model.backbone.parameters()):
        raise RuntimeError("VLM freeze failed")
    return model.to(device), {}



def export(model, originals, profile, base, cosmos, stage, ckpt, step, spec):
    final = ckpt / f"checkpoint-{step}"
    if final.is_dir():
        if read(final / "archive_info.json")["checkpoint_step"] != step:
            raise ValueError(f"Unexpected existing checkpoint {final}")
        return
    dest = ckpt / f".export-{step}"
    dest.mkdir(exist_ok=True)
    for name, original in originals.items():
        updated = model.get_submodule(name)
        with torch.no_grad():
            original.W[profile["embodiment_id"]].copy_(updated.W)
            original.b[profile["embodiment_id"]].copy_(updated.b)
        parent, child = name.rsplit(".", 1)
        setattr(model.get_submodule(parent), child, original)
    model.cpu().eval()
    model.config.model_name = "nvidia/Cosmos-Reason2-2B"
    model.config.save_pretrained(dest)
    save_model(model, str(dest / "model.safetensors"), metadata={"format":"pt"})
    for name in ("processor_config.json", "embodiment_id.json", "statistics.json", "task_config.json"):
        shutil.copyfile(stage / name, dest / name)
    write(dest / "archive_info.json", {
        "format_version": 1, "variant": "gr00t_n17", "task": "26",
        "robot": profile["robot_key"], "checkpoint_step": step,
        "source_checkpoint": "nvidia/GR00T-N1.7-3B",
        "cosmos_path_relative_to_repository": os.path.relpath(cosmos, final.resolve().parents[2]),
        "training_state_included": True, "training_state": "resume.pt",
        "tactile_tensor_count": 0, "training_spec": spec})
    if not (dest / "resume.pt").exists():
        os.link(ckpt / "resume.pt", dest / "resume.pt")
    dest.rename(final)


def write_atomic(path, obj):
    temp = path.with_suffix(".json.tmp")
    write(temp, obj)
    temp.replace(path)


def run(args):
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError("Learning rate must be finite and positive")
    rank, local_rank = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    if args.batch_size % args.micro_batch_size:
        raise ValueError("Microbatch must divide each rank's batch size")
    torch.cuda.set_device(local_rank)
    free, total = torch.cuda.mem_get_info(local_rank)
    budget = free - (1 << 30)
    if budget <= 0:
        raise RuntimeError("CUDA out of memory before initialization")
    torch.cuda.set_per_process_memory_fraction(budget / total, local_rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local_rank))
    world = dist.get_world_size()
    if world != len(os.environ["CUDA_VISIBLE_DEVICES"].split(",")):
        raise ValueError("Use one training process for each selected physical GPU")
    main = rank == 0
    sys.path.insert(0, str(args.runtime.resolve()))
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    ckpt = args.output.resolve()
    ckpt.mkdir(parents=True, exist_ok=True)
    if main:
        lock = (ckpt / ".train.lock").open("a")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    ids = [int(v) for v in os.environ["CUDA_VISIBLE_DEVICES"].split(",")]
    member = dict(rank=rank, physical_gpu=ids[local_rank], pid=os.getpid(),
                  uuid=str(torch.cuda.get_device_properties(local_rank).uuid))
    members = [None] * world
    dist.all_gather_object(members, member)
    runtime = dict(world_size=world, local_batch_size=args.batch_size,
                   global_batch_size=world*args.batch_size, gpu_ids=ids, members=members,
                   device_name=torch.cuda.get_device_name(local_rank), micro_batch_size=args.micro_batch_size, backend=dist.get_backend())
    if main:
        write_atomic(ckpt / "training-runtime.json", runtime)
        print(f"DDP initialized: {runtime}", flush=True)
    stage = ckpt / "processor"
    stage.mkdir(exist_ok=True)
    rows = read(MANIFESTS / "train.json")
    template = read(MANIFESTS / "task_config.json")
    profile = template["profile"].copy()
    profile.update(dataset_path="manifests/train.json", episode_count=len(rows),
                   training_windows=sum(r["windows"] for r in rows),
                   training_split="30 original demos, two RGB replays each", validation_episode_count=0)
    statistics = MANIFESTS / ("statistics-relative.json" if args.relative_actions else "statistics.json")
    spec = dict(max_steps=STEPS, effective_batch=args.batch_size * world, world_size=world, local_batch_size=args.batch_size, learning_rate=args.learning_rate, seed=SEED,
                warmup_steps=2000, minimum_lr_ratio=0.0, weight_decay=1e-5, scheduler="cosine", bf16=True,
                input="four RGB views + qpos + instruction", action_horizon=profile["action_horizon"],
                trainable="entire N1.7 action head; frozen visual and language backbone",
                preprocessing="official deterministic eval RGB transforms", optimizer="AdamW",
                data_manifest_sha256=hashlib.sha256((MANIFESTS / "train.json").read_bytes()).hexdigest(),
                stats_sha256=hashlib.sha256(statistics.read_bytes()).hexdigest())
    parent_steps = 0
    if args.init_checkpoint:
        parent = args.init_checkpoint.resolve(strict=True)
        if parent == ckpt or parent.parent == ckpt:
            raise ValueError("Warm-start output must be separate from its parent")
        archive = read(parent / "archive_info.json")
        parent_spec = archive["training_spec"]
        if (archive["variant"] != "gr00t_n17" or archive["robot"] != profile["robot_key"]
                or archive["task"] != "26" or parent_spec["data_manifest_sha256"] != spec["data_manifest_sha256"]):
            raise ValueError("Incompatible parent checkpoint or training split")
        parent_steps = parent_spec.get("cumulative_steps", archive["checkpoint_step"])
        parent_state = parent / "resume.pt"
        if main:
            digest = hashlib.sha256()
            with parent_state.open("rb") as stream:
                for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                    digest.update(block)
        hashes = [digest.hexdigest() if main else None]
        dist.broadcast_object_list(hashes, src=0)
        spec.update(parent_checkpoint=parent.name, parent_step=parent_steps, parent_state_sha256=hashes[0],
                    optimizer_initialization="fresh", cumulative_steps=parent_steps + STEPS)
    if args.relative_actions:
        spec.update(action_representation="joint target minus observed starting qpos", controller_outputs="absolute")
    sampler = None
    if args.sampling in ("grasp50", "expert-phases", "right-placement"):
        from grasp_sampling import GraspSampler, sha256
        manifest_name = "expert-phases" if args.sampling == "right-placement" else args.sampling
        sampling_path = MANIFESTS / (manifest_name + ".json")
        manifest = read(sampling_path)
        if manifest["train_sha256"] != spec["data_manifest_sha256"]:
            raise ValueError("The grasp manifest was built from a different training split")
        if args.sampling == "right-placement":
            from right_placement import RightPlacementSampler
            sampler = RightPlacementSampler(manifest, rows)
        elif args.sampling == "expert-phases":
            from expert_phases import PhaseSampler
            sampler = PhaseSampler(manifest)
        else:
            sampler = GraspSampler(manifest)
        schedule = sampler.schedule(STEPS, SEED, spec["effective_batch"], step_offset=parent_steps)
        schedule_hash = sampler.audit(schedule, STEPS)["global_index_sha256_le_int64"]
        all_hashes = [None] * world
        dist.all_gather_object(all_hashes, schedule_hash)
        if len(set(all_hashes)) != 1:
            raise RuntimeError("Sampler schedules differ across DDP ranks")
        spec.update(sampling=args.sampling, sampling_manifest_sha256=sha256(sampling_path),
                    sampling_schedule_sha256=schedule_hash)
        if main:
            print(f"Sampling {args.sampling}: {sampler.audit(schedule, STEPS)['draws_by_bucket']}, schedule {schedule_hash}", flush=True)
    cosmos_alias = stage / "nvidia/Cosmos-Reason2-2B"
    if main:
        write(stage / "task_config.json", {"format_version":1, "profile":profile, "training":spec,
              "job":{"task":"26", "robot":profile["robot_key"], "prompt":profile["prompt"],
                     "task_name":template["job"]["task_name"], "seed":SEED, "max_steps":STEPS},
              "episodes":[{k:r[k] for k in ("path","frames","windows")} for r in rows],
              "base_model":"nvidia/GR00T-N1.7-3B"})
        cosmos_alias.parent.mkdir(exist_ok=True)
        if not cosmos_alias.is_symlink():
            cosmos_alias.symlink_to(args.cosmos.resolve(), target_is_directory=True)
        if cosmos_alias.resolve() != args.cosmos.resolve():
            raise ValueError("Unexpected Cosmos dependency path")
        processor = make_processor(args.base, cosmos_alias, profile, stage, statistics, args.relative_actions)
    dist.barrier()
    if not main:
        from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor
        processor = Gr00tN1d7Processor.from_pretrained(stage, model_name=str(cosmos_alias))
        processor.eval()
    samples = Windows(rows, profile)
    model, originals = make_model(args.base, cosmos_alias, profile["embodiment_id"], device="cpu")
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    if main:
        write_atomic(ckpt / "parameters.json", dict(trainable=trainable, total=total,
                     trainable_vlm=sum(p.numel() for p in model.backbone.parameters() if p.requires_grad)))
    model.backbone.to(local_rank)
    head = model.action_head
    print(f"Trainable action-head parameters: {sum(p.numel() for p in head.parameters() if p.requires_grad):,}", flush=True)
    # A plain dict lets FSDP attach its pre-backward hooks to the upstream BatchFeature.
    head.register_forward_hook(lambda module, inputs, output: dict(output))
    layers = {type(layer) for layer in head.modules()
              if type(layer).__name__ in {"BasicTransformerBlock", "CategorySpecificLinear"}}
    model.action_head = FSDP(head, device_id=local_rank, use_orig_params=True,
        auto_wrap_policy=partial(transformer_auto_wrap_policy, transformer_layer_cls=layers),
        mixed_precision=MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.float32),
        limit_all_gathers=True)
    head = model.action_head
    if args.recompute:
        from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
            CheckpointImpl, apply_activation_checkpointing, checkpoint_wrapper,
        )
        apply_activation_checkpointing(
            head, checkpoint_wrapper_fn=partial(checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT),
            check_fn=lambda layer: type(layer).__name__ == "BasicTransformerBlock",
        )
    FSDP.set_state_dict_type(head, StateDictType.FULL_STATE_DICT,
        FullStateDictConfig(offload_to_cpu=True, rank0_only=True),
        FullOptimStateDictConfig(offload_to_cpu=True, rank0_only=True))
    torch.manual_seed(SEED + rank)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.learning_rate, betas=(0.9, 0.999), eps=1e-8, weight_decay=spec["weight_decay"])
    resume = ckpt / "resume.pt"
    last = 0
    history = []
    if resume.exists():
        saved = torch.load(resume, map_location="cpu", mmap=True, weights_only=True)
        if saved["spec"] != spec:
            raise ValueError("Resume settings differ from the saved run")
        head.load_state_dict(saved["action_head"])
        optimizer.load_state_dict(FSDP.optim_state_dict_to_load(head, optimizer, saved["optimizer"]))
        torch.set_rng_state(saved["rank_rng"][rank]["cpu"])
        torch.cuda.set_rng_state(saved["rank_rng"][rank]["cuda"])
        last, history = saved["step"], saved["history"]
        del saved
    elif args.init_checkpoint:
        raise ValueError("This run starts from the official base or its own FSDP checkpoint")
    loss_file = ckpt / "loss.csv"
    # On resume discard any rows after the last atomic optimizer checkpoint.
    if main:
        with loss_file.with_suffix(".csv.tmp").open("w") as f:
            writer = csv.writer(f)
            writer.writerow(["step", "loss"])
            writer.writerows(history)
        loss_file.with_suffix(".csv.tmp").replace(loss_file)
    t0 = time.monotonic()
    with (loss_file.open("a", buffering=1) if main else nullcontext()) as log:
        writer = csv.writer(log) if main else None
        for step in range(last + 1, STEPS + 1):
            if sampler is None:
                rng = np.random.default_rng([SEED, parent_steps + step])
                global_indices = rng.choice(samples.ends[-1], size=world*args.batch_size, replace=False)
            else:
                global_indices = schedule[step - 1]
            indices = global_indices.reshape(world, args.batch_size)[rank]
            warmup = spec["warmup_steps"]
            if step <= warmup:
                factor = step / warmup
            else:
                progress = (step - warmup) / (STEPS - warmup)
                cosine = (1 + math.cos(math.pi * progress)) / 2
                floor = spec["minimum_lr_ratio"]
                factor = floor + (1 - floor) * cosine
            optimizer.param_groups[0]["lr"] = args.learning_rate * factor
            optimizer.zero_grad(set_to_none=True)
            chunks = np.split(indices, len(indices) // args.micro_batch_size)
            reduced = torch.zeros((), device=local_rank, dtype=torch.float32)
            for i, chunk in enumerate(chunks):
                batch = processor.collator([processor(samples.sample(int(j))) for j in chunk])
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = model(**batch)["loss"] / len(chunks)
                loss.backward()
                reduced += loss.detach().float()
            grad_norm = head.clip_grad_norm_(1.0)
            if not torch.isfinite(grad_norm):
                raise FloatingPointError(f"Nonfinite gradient at step {step}")
            optimizer.step()
            dist.all_reduce(reduced)
            value = reduced.item() / world
            if not math.isfinite(value):
                raise FloatingPointError(f"Nonfinite loss at step {step}")
            if main:
                history.append((step, value))
                writer.writerow((step, value))
                if step <= last + 3 or step % 20 == 0:
                    elapsed = (time.monotonic()-t0) / (step-last)
                    runtime.update(step=step, seconds_per_step=elapsed)
                    write_atomic(ckpt / "training-runtime.json", runtime)
                    if sampler is not None:
                        write_atomic(ckpt / "sampling-audit.json", sampler.audit(schedule, step))
                    print(f"step={step} mean_loss={value:.5f} seconds/update={elapsed:.3f}", flush=True)
            if step == 5 or step % 500 == 0:
                rank_rng = [None] * world
                dist.all_gather_object(rank_rng, {"cpu":torch.get_rng_state(), "cuda":torch.cuda.get_rng_state()})
                weights = head.state_dict()
                opt_state = FSDP.optim_state_dict(head, optimizer)
                if main:
                    torch.save({"step":step, "action_head":weights,
                                "optimizer":opt_state, "history":history, "spec":spec,
                                "rank_rng":rank_rng}, ckpt / ".resume.tmp")
                    (ckpt / ".resume.tmp").replace(resume)
                    if step == 20000:
                        milestone = ckpt / "step-20000.pt"
                        if not milestone.exists():
                            os.link(resume, milestone)
                del weights, opt_state
                dist.barrier()
    dist.barrier()
    dist.destroy_process_group()
    if main:
        final_model, _ = make_model(args.base, cosmos_alias, profile["embodiment_id"], device="cpu")
        saved = torch.load(resume, map_location="cpu", mmap=True, weights_only=True)
        final_model.action_head.load_state_dict(saved["action_head"])
        export(final_model, originals, profile, args.base, args.cosmos, stage, ckpt, STEPS, spec)
        print(f"Exported checkpoint-{STEPS}", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", type=Path, default=MODEL_ROOT / "GR00T-N1.7-3B")
    cli.add_argument("--cosmos", type=Path, default=MODEL_ROOT / "Cosmos-Reason2-2B")
    cli.add_argument("--runtime", type=Path, default=Path(RUNTIME_DEFAULT))
    cli.add_argument("--output", type=Path, default=ROOT / "ckpt")
    cli.add_argument("--learning-rate", type=float, default=RATE)
    cli.add_argument("--init-checkpoint", type=Path, help="Inherit trainable weights and start a new optimizer schedule")
    cli.add_argument("--relative-actions", action="store_true", help="Fit joint displacements from the observed state")
    cli.add_argument("--sampling", choices=("uniform", "grasp50", "expert-phases", "right-placement"), default="uniform")
    cli.add_argument("--batch-size", type=int, default=16)
    cli.add_argument("--micro-batch-size", type=int, default=4)
    cli.add_argument("--recompute", action="store_true")
    run(cli.parse_args())
