# 训练与推理看板

在 G1 的仓库根目录启动服务。它使用 Python 3 标准库，监听 G1 的回环地址。已有的服务位于 tmux 会话 `task26-monitor` 中。

```sh
python3 monitor/server.py --port 8765
```

在本机打开 SSH 隧道，再用浏览器访问 `http://127.0.0.1:8765`。VS Code 的端口转发也可以转发远端的 8765 端口。

```sh
ssh -N -L 8765:127.0.0.1:8765 g1
```

## 注册新实验

复制 `monitor/runs/task26.json`，设定唯一的 `id` 并将配置保存为 `monitor/runs/<id>.json`。界面下次刷新时即可选择新实验。文件名和 ID 可使用字母、数字、下划线和连字符。`root` 相对注册文件所在目录解析，也可填写绝对路径。指标、完成标记和媒体路径均相对 `root` 解析。代码与归档分处两个目录时，可在注册文件中添加 `process_root` 指向训练和评估的工作目录。脚本与日志相对 `process_root` 解析，默认使用 `root`。两个目录都相对注册文件解析。

| 配置项 | 数据来源及用途 |
| --- | --- |
| `name`、`subtitle`、`meta` | 实验名称、简短说明和机器人、模型等元数据 |
| `training.target`、`evaluation.target` | 总优化步数、要完成的闭环评估轮数 |
| `training.metrics` | UTF-8 CSV。默认列名为 `step,loss`，可用 `step_column,loss_column` 修改 |
| `evaluation.metrics` | UTF-8 CSV。默认列名为 `attempt,success`，可用 `attempt_column,success_column` 修改，成功值支持 0/1 和 true/false |
| `training.plot_image`、`evaluation.plot_image` | 可选的原始曲线 PNG 文件，落盘后相应图表显示“查看 PNG”，可在浏览器打开并保存 |
| `training.runtime` | 可选的实际资源 JSON。由已初始化的训练进程写入 `world_size,local_batch_size,global_batch_size,gpu_ids,device_name`，供前端显示 |
| `process_script` | 对应阶段的 Python 或 Shell 执行脚本。进程须从实验根目录启动，后端按工作目录与脚本精确匹配 |
| `queue_script`、`queue_tmux` | 等待依赖的脚本或 tmux 会话。探测到真实等待器才报告排队 |
| `log`、`stale_seconds` | 运行日志以及运行进程多久没有更新记录会提示停滞 |
| `training.complete_file` | 可选的检查点完成标记，仅在最后一个检查点已完整写入后生成 |
| `evaluation.live_image`、`evaluation.live_info` | 活动场景 JPEG 及下述逐帧元数据 |
| `evaluation.preview_image` | 可选的官方示范初始场景 JPEG，用于等待实时画面期间 |
| `evaluation.video_pattern` | 已完成轮次的 MP4 路径模板，如 `outputs/trial-{trial:02d}.mp4` |

训练 CSV 可以按步追加，也可按固定间隔写入。最后一个完整行的换行符供服务识别写入边界。评估轮次从 1 开始，可附加 `demo_id,seed,physics_steps`。失败的闭环尝试写入 `success=0`。等待基础设施重试的运行应等到产生有效评估记录再发布。后端按最前面连续的已确认轮次重新计算累计成功率。结果为空时，成功率返回 `null`。

在推理循环获取观察时，将 JPEG 图像和 JSON 元数据分别写入临时文件并原子替换。JSON 中 `attempt` 是从 1 开始的轮次，`physics_step` 是真实物理步，`updated_at` 是 UTC ISO 时间戳，`status` 是 `running` 或 `completed`。实验可根据任务附加 `demo_id` 和 `checkpoint_step`。回放视频应在编码完成后再原子发布到模板指定的位置。

## 接口和状态

- `GET /api/runs` 列出已注册的实验。
- `GET /api/runs/<id>` 返回训练与评估进度、曲线和已完成轮次。图像与视频使用返回的 `*_url`。浏览器可对 MP4 使用字节范围请求以拖动进度。
- `running` 表示发现了实际的工作进程。最后一次写入超过指定时间，或已有部分结果但已配置的工作进程消失时，状态为 `stalled`。
- `queued` 表示等待脚本或 tmux 会话仍在。`completed` 要求达到已设置的目标；若配置了完成标记，还需该文件已存在。
- `failed` 表示工作进程、等待进程均已退出且日志中有错误记录。`unreported` 表示没有足够的信号判断进程状态。客户端仍可读取已有指标。

任务 26 接入四路 RGB 画面，分别来自双目相机和左右腕部相机。训练曲线读取 `ckpt/loss.csv`，评估曲线读取 `ckpt/success.csv`，按已确认的 `stable_success` 统计。重启看板会重新读取磁盘记录。

## 并行仿真与乱序结果

`evaluation.primary_name` 设置主相机名称。可选的 `evaluation.streams` 为其他仿真器设置 `id,name,process_script,live_image,live_info`。每个选项显示该仿真器上报的真实轮次和物理步数。超过 45 秒没有更新时显示最近一帧。

若副进程会先完成较大编号的轮次，可再配置其 `first,last,evidence_pattern`。该路径仅接受评估器已验证并原子发布的单轮结果文件。任务 26 会核对轮次、终止状态以及 `evidence_identity` 中登记的最终检查点指纹。已完成推理统计已核验的唯一轮次，待汇总轮次会在表格中标记。累计成功率、曲线和对应的 PNG 使用主进程按轮次顺序发布的 CSV。后续汇总会按轮次去重。

## 抓取对照视频

可在任务配置的 `evaluation.diagnostic_videos` 中登记一个 MP4 列表。每项填写唯一的 `id`、选择器中的 `label`、任务目录内的 `file` 及可选的 `caption`。画面下拉框可播放各段对照，切换后复制地址栏即可分享所选片段。其他任务可按需省略该列表。
