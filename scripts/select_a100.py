"""Return the target GPUs only when each uses less than 40 GiB."""
import subprocess

output = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
    text=True,
)
target = (4, 5, 6, 7)
used_memory = dict(tuple(map(int, row.split(","))) for row in output.splitlines())
if all(index in used_memory and used_memory[index] < 40 * 1024 for index in target):
    print(",".join(map(str, target)))
