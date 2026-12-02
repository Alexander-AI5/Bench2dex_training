# Bench2dex_training

## GR00T N1.7 训练与评估

本项目管理 G1 上罐头食品托盘布置任务（Bench2Dex Task 26）的单任务微调。机器人为双臂 IIWA7 + Sharpa。模型读取当前四路 RGB、54 维关节状态和英文指令，预测未来 16 个控制步的关节目标。

## Checkpoint 分支

每个已导出的权重都有独立分支，分支内的 CHECKPOINT.md 记录父权重、文件位置与 SHA-256。

- [baseline](https://github.com/Alexander-AI5/Bench2dex_training/blob/ckpt/baseline-5k/CHECKPOINT.md)
- [grasp50](https://github.com/Alexander-AI5/Bench2dex_training/blob/ckpt/grasp50-5k/CHECKPOINT.md)
- [grasp-relative](https://github.com/Alexander-AI5/Bench2dex_training/blob/ckpt/grasp-relative-5k/CHECKPOINT.md)
- [expert-phases](https://github.com/Alexander-AI5/Bench2dex_training/blob/ckpt/expert-phases-5k/CHECKPOINT.md)

## 实验版本

| Git 标签 | 训练策略 | G1 权重位置（相对 /data/gxy/task26-groot/ckpt） |
| --- | --- | --- |
| grasp50 | 50% 的训练窗口来自抬升前后，绝对关节目标 | grasp50/checkpoint-5000 |
| grasp-relative | 从 grasp50 续训，预测相对当前姿态的关节增量 | grasp-relative/checkpoint-5000 |
| expert-phases | 从 grasp50 续训，按接近、抬升、放稳及其余时段采样，使用绝对关节目标 | expert-phases/checkpoint-5000 |

训练和评估代码来自对应标签提交说明中标注的 G1 Git SHA。main 同时包含实验看板及权重归档入口。权重、仿真录像和 HDF5 数据位于 G1。manifests 下记录训练切分与窗口。

## 本轮启动配置

G1 上本轮运行目录为 /data/gxy/task26-expert-phases。下面是复现该轮的训练命令，依赖 G1 上的 N1.7 运行环境、官方数据链接、基础模型和父权重。每卡 batch 为 2，每次同步更新使用 8 个窗口。

```shell
cd /data/gxy/task26-expert-phases
G1_TRAIN_GPU_IDS=0,2,3,4 bash scripts/launch_train.sh \
  --sampling expert-phases --learning-rate 0.00005 \
  --init-checkpoint ../task26-grasp50/ckpt/checkpoint-5000
```

scripts/wait_evaluate.sh 加载最终权重，在 20 个预留场景上做配对闭环推理。scripts/refresh_plots.sh 生成 loss 与成功率曲线。共享看板由 /data/gxy/task26-groot/monitor/server.py 提供，monitor/runs 中的配置引用 G1 目录布局。三轮均使用同一划分，30 个训练示教编号对应 60 条重放。

## 任务 26 局部微调 · 20,000 步

在 G1 的 /data/gxy/task26-head-20k 运行 scripts/single_env_run.sh。训练从 GR00T N1.7-3B 的官方基础权重开始，使用四路 RGB、关节状态和任务指令。冻结视觉语言主干，更新 49,523,332 个参数。七卡 DDP，每卡 batch 2，全局 batch 14，训练 20,000 次优化器更新。峰值学习率 1e-4，前 1,000 步预热。训练样本均匀采自任务 26 的有效示教窗口。

训练结束导出权重，再在一个仿真实例中依次做 30 次闭环推理。前 20 次沿用配对留出场景，后 10 次用新的回合种子复测其中 10 个。最后验证录像、成功率和 GPU 释放情况。观测台运行编号为 task26-head-20k。
