"""Verify the official Task26 split, processor, generic weights and trainable scope."""
from pathlib import Path
import hashlib
import sys
import tempfile
import torch
import train

root = train.ROOT
manifest = train.read(train.MANIFESTS / "source.json")
rows = train.read(train.MANIFESTS / "train.json")
assert manifest["dataset"] == "Bench2Dex/teleopdata"
train_paths = {r["path"] for r in rows}
assert train_paths == {f["path"] for f in manifest["files"] if f["split"] == "train"}
assert len(rows) == 60 and len({r["demo_id"] for r in rows}) == 30
assert not ({r["demo_id"] for r in rows} & set(manifest["heldout_original_ids"]))
for entry in manifest["files"]:
    path = root / entry["path"]
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != entry["sha256"]:
        raise ValueError(f"Invalid official recording: {path}")
print("Verified official split and all 80 recording hashes", flush=True)
sys.path.insert(0, train.RUNTIME_DEFAULT)
base = train.MODEL_ROOT / "GR00T-N1.7-3B"
cosmos = train.MODEL_ROOT / "Cosmos-Reason2-2B"
profile = train.read(train.MANIFESTS / "task_config.json")["profile"]
with tempfile.TemporaryDirectory(dir=root) as tmp:
    alias = Path(tmp) / "nvidia" / "Cosmos-Reason2-2B"
    alias.parent.mkdir()
    alias.symlink_to(cosmos, target_is_directory=True)
    cosmos = alias
    processor = train.make_processor(base, cosmos, profile, Path(tmp), train.MANIFESTS / "statistics.json", False)
    sample = train.Windows(rows, profile).sample(0)
    batch = processor.collator([processor(sample)])
    model, _ = train.make_model(base, cosmos, profile["embodiment_id"], device="cpu")
    assert all(not p.requires_grad for p in model.backbone.parameters())
    assert all(p.requires_grad for p in model.action_head.parameters())
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        loss = model(**batch)["loss"].item()
    import math
    assert math.isfinite(loss)
    print(f"Ready: cpu_loss={loss}, trainable_action_head={sum(p.numel() for p in model.action_head.parameters())}, trainable_vlm=0", flush=True)
