"""Decide once from the verified 30 rollouts; prepare a comparison only below 30%."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import subprocess

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT.parent/'task26-head-20k/ckpt'
OUT=ROOT/'ckpt'
def read(p):return json.loads(p.read_text())

def main():
    verified=read(SOURCE/'verified-release.json')
    assert verified['attempts']==verified['verified_replays']==30 and not verified['owned_gpu_pids']
    episodes=[read(SOURCE/f'evaluation/attempt-{i:02d}.json') for i in range(1,31)]
    wins=sum(row['result']['stable_success'] for row in episodes)
    assert wins==verified['stable_successes'] and all(row['checkpoint_sha256']==verified['weight_sha256'] for row in episodes)
    decision=dict(wins=wins,attempts=30,threshold=0.30,retrain=wins<9,parent_sha256=verified['weight_sha256'])
    if wins<9:
        stages=Counter(k for row in episodes for k,hit in row['result']['stage_completion'].items() if hit)
        sustained=0; near=0; available=0
        for i in range(1,31):
            path=SOURCE/f'evaluation/grasp-{i:02d}.json'
            if not path.exists(): continue
            g=read(path)
            assert g['checkpoint_sha256']==verified['weight_sha256'] and g['anchor_sha256']==episodes[i-1]['anchor_sha256']
            obj=g['objects']['obj_002_master_chef_can_2'];available+=1
            near+=int(obj['longest_thumb_and_other_le20mm_s']>=.5)
            sustained+=int(obj['longest_near_and_raised_s']>=.5)
        # Select the strongest supervision for the earliest weak stage.
        counts=[5,4,3,2] if near*2<available else [3,5,4,2] if sustained*2<available else [3,3,6,2]
        if not available: counts=[4,4,4,2]
        bench=ROOT.parent/'Bench2Dex'
        decision.update(phase_counts=counts,stage_counts=dict(stages),geometry_episodes=available,first_can_near=near,
                        first_can_lift=sustained,official_revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=bench,text=True).strip())
        text=f"""# 低于门槛后的配对分析

本轮成功 {wins}/30，LSCR 为 {verified['lscr']:.2%}。各阶段曾达成次数为 {dict(stages)}。在 {available} 条有效几何记录中，首罐双指持续靠近半秒的回合为 {near}，同时抬升的回合为 {sustained}。

Bench2Dex 论文附录 F 报告 N1.5 的单任务全参数训练、20,000 步、全局 batch 64、AdamW、峰值学习率 1e-4 和 5% 预热。发布代码的 train.sh 默认 20,000 步和 batch 64；gr00t_finetune.py 的默认开关冻结视觉与语言模型，开放投影与扩散模型。具体任务是否覆盖这些默认开关需以其 checkpoint 日志为准。本轮 N1.7 冻结主干，训练投影和最后一个动作 Transformer 块，全局 batch 为 14。

追加轮延续父模型的已训练参数，把动作 Transformer 的可训练范围从最后一层扩大到最后三层；新增层使用 N1.7 基础模型对应参数。学习率降至 5e-5。每个 batch 按接近、抬升、放稳和其他阶段分配 {counts} 个训练窗口。留出轨迹只用于诊断。保持 20,000 步及同一组 30 次推理，便于配对比较。

[论文附录 F](https://arxiv.org/html/2609.15726v1#A6) · [训练入口](https://github.com/Bench2Dex/Bench2Dex/blob/{decision['official_revision']}/policy/GR00T_n15/train.sh) · [微调代码](https://github.com/Bench2Dex/Bench2Dex/blob/{decision['official_revision']}/policy/GR00T_n15/scripts/gr00t_finetune.py)
"""
        (OUT/'COMPARISON.md').write_text(text)
    for dest in [SOURCE/'decision.json',OUT/'decision.json']:
        tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(decision,indent=2)+'\n');tmp.replace(dest)
    return 0 if wins<9 else 9
if __name__=='__main__':raise SystemExit(main())
