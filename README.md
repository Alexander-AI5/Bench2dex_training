# Bench2dex_training

## GR00T N1.7 训练与评估

本项目管理 G1 上罐头食品托盘布置任务（Bench2Dex Task 26）的单任务微调。机器人为双臂 IIWA7 + Sharpa。模型读取当前四路 RGB、54 维关节状态和英文指令，预测未来 16 个控制步的关节目标。

## Checkpoint 分支

每个已导出的权重都有独立分支，分支内的 CHECKPOINT.md 记录父权重、文件位置与 SHA-256。

- [baseline](https://github.com/Alexander-AI5/Bench2dex_training/blob/ckpt/baseline-5k/CHECKPOINT.md)
- [grasp50](https://github.com/Alexander-AI5/Bench2dex_training/blob/ckpt/grasp50-5k/CHECKPOINT.md)
- [grasp-relative](https://github.com/Alexander-AI5/Bench2dex_training/blob/ckpt/grasp-relative-5k/CHECKPOINT.md)
- [expert-phases](https://github.com/Alexander-AI5/Bench2dex_training/blob/ckpt/expert-phases-5k/CHECKPOINT.md)

### 20,000 步单任务微调

| 版本 | 训练策略 | 推理与曲线 |
| --- | --- | --- |
| 第一轮 | 四路 RGB，冻结主干，训练投影和最后一个动作层 | [30 次推理](https://github.com/Alexander-AI5/Bench2dex_training/tree/ckpt/head-20k/inference) |
| 追加轮 | 从第一轮续训，开放最后三个动作层，提高放置阶段的采样比例 | [30 次推理与 N1.5 对照](https://github.com/Alexander-AI5/Bench2dex_training/tree/ckpt/head-retry-20k/inference) |

每个版本的 `inference/evaluation` 包含逐回合录像及判定记录。`inference` 中的 `loss.png` 和 `success.png` 展示训练损失和累计成功率。权重位于各版本 `CHECKPOINT.md` 标出的 G1 路径。

## 实验版本

| Git 标签 | 训练策略 | G1 权重位置（相对 /data/gxy/task26-groot/ckpt） |
| --- | --- | --- |
| grasp50 | 50% 的训练窗口来自抬升前后，绝对关节目标 | grasp50/checkpoint-5000 |
| grasp-relative | 从 grasp50 续训，预测相对当前姿态的关节增量 | grasp-relative/checkpoint-5000 |
| expert-phases | 从 grasp50 续训，按接近、抬升、放稳及其余时段采样，使用绝对关节目标 | expert-phases/checkpoint-5000 |

训练和评估代码来自对应标签提交说明中标注的 G1 Git SHA。main 同时包含实验看板及权重归档入口。权重、仿真录像和 HDF5 数据位于 G1。manifests 下记录训练切分与窗口。

## expert-phases 版本启动配置

G1 上 expert-phases 运行目录为 /data/gxy/task26-expert-phases。下面是复现该轮的训练命令，依赖 G1 上的 N1.7 运行环境、官方数据链接、基础模型和父权重。每卡 batch 为 2，每次同步更新使用 8 个窗口。

```shell
cd /data/gxy/task26-expert-phases
G1_TRAIN_GPU_IDS=0,2,3,4 bash scripts/launch_train.sh \
  --sampling expert-phases --learning-rate 0.00005 \
  --init-checkpoint ../task26-grasp50/ckpt/checkpoint-5000
```

scripts/wait_evaluate.sh 加载最终权重，在 20 个预留场景上做配对闭环推理。scripts/refresh_plots.sh 生成 loss 与成功率曲线。共享看板由 /data/gxy/task26-groot/monitor/server.py 提供，monitor/runs 中的配置引用 G1 目录布局。三轮均使用同一划分，30 个训练示教编号对应 60 条重放。
