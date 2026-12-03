# Bench2Dex Task 26 · GR00T N1.7 右手放置续训

## 任务和观测

双臂 IIWA7 配 Sharpa 手。左手将主厨罐头、味精瓶放上托盘，右手将牛奶盒、午餐肉罐头放上托盘。在线成功要求四件物体同时满足判定并持续 0.5 秒。模型读取四路当前 RGB、54 维关节状态和指令，输出未来 16 步的绝对关节目标。本实验关闭触觉。模型收到的原始指令如下。

> Use left hand to place the master chef can and MSG onto the tray, use right hand to place the milk box and potted meat can onto the tray.

训练使用 30 个原始示教编号对应的 60 条重放。评估为单仿真环境上的 30 次闭环推理，使用 20 个留出场景，另 10 次复用其中的场景并更换种子。历轮使用同一组种子，适合配对比较；这组评估结果已用于选择新策略，因此不能视作独立盲测。

## 训练代码与已有证据

N1.5 官方 train.sh 默认 20,000 步和 batch 64，Trainer 将 batch 参数传作每卡 batch。gr00t_finetune.py 默认冻结语言和视觉主干，训练投影和扩散模型，峰值学习率 1e-4，预热比例 5%。论文附录 F 报告全主干微调和全局 batch 64。论文设置与发布脚本的默认值需分别解读。[论文](https://arxiv.org/html/2609.15726v1#A6) · [启动脚本](https://github.com/Bench2Dex/Bench2Dex/blob/1adaa1be0bb462dd3d4425110cdd614b933992c9/policy/GR00T_n15/train.sh) · [微调入口](https://github.com/Bench2Dex/Bench2Dex/blob/1adaa1be0bb462dd3d4425110cdd614b933992c9/policy/GR00T_n15/scripts/gr00t_finetune.py)

本项目 N1.7 的 scripts/train.py 使用模型自带的流匹配损失、AdamW、梯度裁剪 1.0、1,000 步预热和余弦衰减。前两轮使用相同训练集，但采样分布和开放的动作层数有变化。以下为每轮首尾各 1,000 步训练 loss 的均值，尚无独立验证 loss。

| 版本 | 首 1,000 步 | 末 1,000 步 | 闭环成功 | 平均阶段完成率 |
| --- | ---: | ---: | ---: | ---: |
| head-20k | 0.79306 | 0.02399 | 0/30 | 12.50% |
| head-retry | 0.03267 | 0.01082 | 0/30 | 25.83% |

head-retry 在第 9,001–10,000 步和第 15,001–16,000 步均值分别为 0.01985 和 0.01285。该轮四件物体至少一次达到放置条件的回合数依次为 13、13、2、3。第 11 回合四个阶段先后全部触发，结束时只剩两个满足条件。证据指向右手两件物体和多物体状态保持；尚无法单独区分动作顺序、接触误差和后续碰动的影响。

## 本轮实验

从 head-retry 的 40,000 累计步权重继续，父模型 SHA-256 为 e360eb164b2250f516e5976a00d72d3d179236c94fbb8524cc0c24bbdc0b0060。本轮新增 20,000 次优化器更新，累计目标为 60,000。继承可训练权重，重建优化器及学习率计划。冻结主干，训练当前机器人的投影、最后三个动作 Transformer 块和输出投影。峰值学习率 5e-5，七卡各 2 个窗口，全局 batch 14。

本轮主要改动为训练采样。上一轮每批按接近、抬升、放置、其他分配 3/3/6/2 个窗口，四个物体共用池。本轮每批抽取 3 个右手抬升附近窗口、4 个右手放置附近窗口、7 个其余窗口。右手放置窗口延伸至示教稳定放置起点后 40 帧，覆盖撤手。窗口来自训练示教，策略效果由相同评估协议检验。

| 项目 | 位置 |
| --- | --- |
| 训练代码分支 | experiment/right-placement-20k |
| G1 工作目录 | /data/gxy/task26-right-placement |
| 启动入口 | scripts/single_env_run.sh |
| 采样代码 | scripts/right_placement.py |
| 训练日志 | logs/train.log |
| 共享结果目录 | /data/gxy/task26-groot/ckpt/right-placement |
| 权重归档 | /data/gxy/task26-groot/ckpt/checkpoint-20000-right-placement |
| 观测台 | [本轮训练和评估](http://127.0.0.1:8765/?run=task26-right-placement) |

## 最终结果

本轮已完成 20,000 步，累计 60,000 步。以 250 步计算平均训练 loss，第 1–250 步为 0.01314，第 1,001–1,250 步为 0.02474，第 9,751–10,000 步为 0.01399，末 250 步为 0.00872。预热重启与前期升高的时间一致，缺少仅改变学习率的对照实验。

相同协议下成功 1/30（3.33%），平均阶段完成率 32.50%。30 个回放均已校验，本任务显卡进程数为 0。最终模型 SHA-256 为 5a49f3a42e96d54361dc01368db1d35ff2628ff8a234ecdd104d07068542b007。
