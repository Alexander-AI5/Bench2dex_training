from pathlib import Path
import csv
import json
base=Path('/data/gxy')
for name in ('lr5e5','lr1e4','n15-repro'):
    p=base/('task26-'+name)
    metrics=p/'ckpt/success.csv'
    rows=list(csv.DictReader(metrics.open())) if metrics.exists() else []
    phase=p/'logs/status'
    evidence=p/'ckpt/verified-release.json'
    print(f'{name:12}  推理 {len(rows)}/30  已成功 {sum(int(r["success"]) for r in rows)}  核验 {evidence.exists()}' if name!='n15-repro' else f'{name:12}  {phase.read_text().strip() if phase.exists() else "queued"}  推理 {len(rows)}/30')
