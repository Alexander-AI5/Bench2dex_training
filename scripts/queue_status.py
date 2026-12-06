from pathlib import Path
import csv
import re


def training_progress(path):
    if not path.exists():
        return ""
    with path.open("rb") as log:
        log.seek(max(0, path.stat().st_size - 131072))
        latest = log.read().rsplit(b"ChildFailedError:", 1)[-1]
    steps = re.findall(rb"(\d+)/20000\s*\[", latest)
    return f"  训练 {min(int(steps[-1]), 5000)}/5000" if steps else "  等待首步记录"

base=Path('/data/gxy')
for name in ('lr5e5','lr1e4','n15-repro'):
    p=base/('task26-'+name)
    metrics=p/'ckpt/success.csv'
    rows=list(csv.DictReader(metrics.open())) if metrics.exists() else []
    phase=p/'logs/status'
    evidence=p/'ckpt/verified-release.json'
    status = phase.read_text().strip() if phase.exists() else "queued"
    if "training_n15_eight_gpus" in status:
        status += training_progress(p / "logs/train.log")
    print(f'{name:12}  推理 {len(rows)}/30  已成功 {sum(int(r["success"]) for r in rows)}  核验 {evidence.exists()}' if name!='n15-repro' else f'{name:12}  {status}  推理 {len(rows)}/30')
