"""Run the vendored N1.5 task trainer with sharded training on shared 3090s."""
from contextlib import nullcontext
import os
import sys
import tyro
from pathlib import Path
from functools import partial
import torch
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import StateDictType, FullStateDictConfig
from policy.GR00T_n15.scripts import gr00t_finetune as official
from gr00t.experiment.trainer import DualBrainTrainer
from transformers import TrainerCallback


class StopAtFiveThousand(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step >= 5000:
            control.should_save = True
            control.should_training_stop = True
        return control


def save_model(self, output_dir=None, _internal_call=False):
    wrapped = self.accelerator._models[-1]
    with FSDP.state_dict_type(wrapped, StateDictType.FULL_STATE_DICT,
                              FullStateDictConfig(offload_to_cpu=True,rank0_only=True)):
        state = wrapped.state_dict()
    if self.args.should_save:
        self.model.save_pretrained(output_dir or self.args.output_dir, state_dict=state)
    self.accelerator.wait_for_everyone()


class ShardedRunner(official.TrainRunner):
    def __init__(self,model,**kwargs):
        # FSDP registers its pre-backward hooks on tensors in plain dicts.
        # The upstream BatchFeature wraps the loss in a UserDict.
        model.register_forward_hook(lambda module, inputs, result: dict(result))
        super().__init__(model=model.float(),**kwargs)

    def train(self):
        # Trainer enters accelerator.no_sync explicitly on intermediate batches.
        # Reduce-scatter every microbatch to avoid full gradients on each GPU.
        self.trainer.accelerator.no_sync = lambda model: nullcontext()
        self.trainer.add_callback(StopAtFiveThousand())
        self.trainer.train(resume_from_checkpoint=self.resume_from_checkpoint)
        self.trainer.save_state()


if __name__=='__main__':
    os.environ['FSDP_AUTO_WRAP_POLICY']='TRANSFORMER_BASED_WRAP'
    os.environ['FSDP_STATE_DICT_TYPE']='FULL_STATE_DICT'
    original=official.TrainingArguments
    official.TrainingArguments=partial(original,fsdp='full_shard auto_wrap',
        fsdp_config={'transformer_layer_cls_to_wrap':['BasicTransformerBlock','Qwen3DecoderLayer','SiglipEncoderLayer','CategorySpecificLinear','EagleBackbone'],'use_orig_params':True},
        accelerator_config={'gradient_accumulation_kwargs':{'sync_each_batch':True}})
    official.TrainRunner=ShardedRunner
    DualBrainTrainer.save_model=save_model
    official.main(tyro.cli(official.ArgsConfig))
