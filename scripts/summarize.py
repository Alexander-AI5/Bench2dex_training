"""Verify task 26 measurements and write the final checkpoint report."""
import csv
import json
import math
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "ckpt"


def read_table(name):
    with (CKPT / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text())


def main():
    loss = read_table("loss.csv")
    if [int(row["step"]) for row in loss] != list(range(1, 20001)):
        raise ValueError("Missing or duplicated optimizer update")
    values = [float(row["loss"]) for row in loss]
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Non-finite training loss")

    rows = read_table("success.csv")
    if [int(row["attempt"]) for row in rows] != list(range(1, 31)):
        raise ValueError("Expected all 30 completed evaluation attempts")
    source = read_json(ROOT / "manifests/source.json")
    heldout = {row["demo_id"]: row["sha256"] for row in source["files"] if row["split"] == "eval"}
    if {int(row["demo_id"]) for row in rows} != set(heldout):
        raise ValueError("Attempts do not match the official held-out demo split")
    signature = read_json(CKPT / "evaluation/checkpoint.json")["model.safetensors"]
    wins = 0
    for n, row in enumerate(rows, 1):
        record = read_json(CKPT / row["evidence"])
        metrics = record["result"]
        result = int(row["success"])
        wins += result
        if not (metrics["stable_success"] is bool(result) and result in (0, 1)
                and record["checkpoint_sha256"] == signature and int(row["checkpoint_step"]) == 20000
                and record["anchor_sha256"] == heldout[int(row["demo_id"])]
                and math.isclose(float(row["cumulative_success_rate"]), wins/n)):
            raise ValueError(f"Inconsistent evidence in attempt {n}")

    runtime = read_json(CKPT / "training-runtime.json")
    ids = ", ".join(map(str, runtime["gpu_ids"]))
    lines = [
        "# 罐头食品托盘布置 · GR00T N1.7",
        "",
        f"最终第 20,000 步权重在 30 次闭环推理中成功 {wins} 次，累计成功率为 {wins/30:.0%}。",
        "前 20 次沿用既有留出场景，后 10 次复用其中 10 个锚点并使用新的回合种子。仿真器根据任务条件连续保持 0.5 秒判定成功。",
        "",
        "## 训练",
        "",
        f"- G1 物理 GPU 为 {ids}，每卡 batch 为 {runtime['local_batch_size']}，全局 batch 为 {runtime['global_batch_size']}。",
        "- 30 个训练示范编号、60 条重放，使用四路 RGB、关节状态与语言指令。",
        f"- 首个和末个 batch 的训练 loss 分别为 {values[0]:.6f} 和 {values[-1]:.6f}。",
        f"- 前 100 步和后 100 步的平均训练 loss 分别为 {fmean(values[:100]):.6f} 和 {fmean(values[-100:]):.6f}。",
        "- 权重保存在 `checkpoint-20000/model.safetensors`。SHA-256 为 `" + signature + "`。",
        "",
        "## 曲线与测量记录",
        "",
        "![20,000 次优化器更新的训练 loss](loss.png)",
        "",
        "![30 次闭环推理的累计成功率](success.png)",
        "",
        "[训练记录](loss.csv) · [逐次评估记录](success.csv) · [权重哈希](evaluation/checkpoint.json)",
        "",
    ]
    temp = CKPT / ".results.tmp"
    temp.write_text("\n".join(lines))
    temp.replace(CKPT / "RESULTS.md")


if __name__ == "__main__":
    main()
