"""Return four GPU indices with sufficient free memory for the replicated SFT."""
import subprocess

output = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
    text=True,
)
devices = []
for row in output.splitlines():
    index, free_mib = map(int, row.split(","))
    if free_mib >= 32 * 1024:
        devices.append((free_mib, index))
if len(devices) >= 4:
    selected = sorted(index for _, index in sorted(devices, reverse=True)[:4])
    print(",".join(map(str, selected)))
