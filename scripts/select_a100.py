"""Return four GPU indices with sufficient free memory for the replicated SFT."""
import subprocess

output = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
    text=True,
)
target = (4, 5, 6, 7)
free_memory = dict(tuple(map(int, row.split(","))) for row in output.splitlines())
if all(free_memory.get(index, 0) >= 14 * 1024 for index in target):
    print(",".join(map(str, target)))
