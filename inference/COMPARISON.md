# 低于门槛后的配对分析

本轮成功 0/30，LSCR 为 12.50%。各阶段曾达成次数为 {'place_can_2': 5, 'place_can_1': 10}。在 30 条有效几何记录中，首罐双指持续靠近半秒的回合为 29，同时抬升的回合为 15。

Bench2Dex 论文附录 F 报告 N1.5 的单任务全参数训练、20,000 步、全局 batch 64、AdamW、峰值学习率 1e-4 和 5% 预热。发布代码的 train.sh 默认 20,000 步和 batch 64；gr00t_finetune.py 的默认开关冻结视觉与语言模型，开放投影与扩散模型。具体任务是否覆盖这些默认开关需以其 checkpoint 日志为准。本轮 N1.7 冻结主干，训练投影和最后一个动作 Transformer 块，全局 batch 为 14。

追加轮延续父模型的已训练参数，把动作 Transformer 的可训练范围从最后一层扩大到最后三层；新增层使用 N1.7 基础模型对应参数。学习率降至 5e-5。每个 batch 按接近、抬升、放稳和其他阶段分配 [3, 3, 6, 2] 个训练窗口。留出轨迹只用于诊断。保持 20,000 步及同一组 30 次推理，便于配对比较。

[论文附录 F](https://arxiv.org/html/2609.15726v1#A6) · [训练入口](https://github.com/Bench2Dex/Bench2Dex/blob/1adaa1be0bb462dd3d4425110cdd614b933992c9/policy/GR00T_n15/train.sh) · [微调代码](https://github.com/Bench2Dex/Bench2Dex/blob/1adaa1be0bb462dd3d4425110cdd614b933992c9/policy/GR00T_n15/scripts/gr00t_finetune.py)
