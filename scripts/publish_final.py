"""Install a verified sibling checkpoint on the same data disk by atomic rename."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

BASE = Path(__file__).resolve().parents[2] / "task26-groot/ckpt"
COSMOS = BASE.parents[1] / "policy_ckpt/pretrained/Cosmos-Reason2-2B"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run_id")
    args = cli.parse_args()
    if not re.fullmatch(r"[a-z][a-z0-9-]+", args.run_id):
        cli.error("Expected a short run ID")
    src = BASE / args.run_id / "checkpoint-20000"
    dst = BASE / f"checkpoint-20000-{args.run_id}"
    info = json.loads((src / "archive_info.json").read_text())
    if info["checkpoint_step"] != 20000 or not (COSMOS / "tokenizer.json").is_file():
        raise ValueError("Missing checkpoint or model dependency")
    info["cosmos_path_relative_to_repository"] = os.path.relpath(COSMOS, dst.parents[2])
    if dst.exists():
        if (dst / "model.safetensors").samefile(src / "model.safetensors") and json.loads((dst / "archive_info.json").read_text()) == info:
            return
        raise ValueError(f"Different existing checkpoint at {dst}")
    stage = Path(tempfile.mkdtemp(prefix=f".publish-{args.run_id}-",dir=BASE))
    try:
        for item in src.iterdir():
            if item.name != "archive_info.json":
                os.link(item,stage / item.name)
        (stage / "archive_info.json").write_text(json.dumps(info,indent=2)+"\n")
        stage.rename(dst)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    print(dst)


if __name__ == "__main__":
    main()
