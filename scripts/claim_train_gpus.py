"""Start one training rank per idle GPU, then form a four-rank local FSDP group."""
import csv
import os
from pathlib import Path
import runpy
import signal
import socket
import subprocess
import sys
import tempfile
import time

PREFERENCE = (0, 2, 3, 7, 4, 5, 6, 1)
WORLD = int(os.environ.get("TRAIN_WORLD_SIZE", "7"))


def idle_cards():
    def query(kind, fields):
        output = subprocess.check_output(
            ['nvidia-smi', f'--query-{kind}={fields}', '--format=csv,noheader,nounits'], text=True)
        return list(csv.reader(output.splitlines(), skipinitialspace=True))
    busy = {row[0] for row in query('compute-apps', 'gpu_uuid,pid')}
    return {int(index) for index, uuid, free in query('gpu', 'index,uuid,memory.free')
            if uuid not in busy and int(free) > 22500}


def worker(folder, gpu):
    import torch
    if gpu not in idle_cards():
        return 75
    torch.cuda.set_device(0)
    if torch.cuda.mem_get_info()[0] < 22 * (1 << 30):
        return 75
    reservation = torch.empty(21 * (1 << 30), dtype=torch.uint8, device='cuda:0')
    (folder / f'ready-{gpu}').touch()
    print(f'Claimed GPU {gpu}, pid {os.getpid()}', flush=True)
    gate = folder / 'group'
    while not gate.exists():
        time.sleep(1)
    cards = gate.read_text().split(',')
    os.environ.update(RANK=str(cards.index(str(gpu))), LOCAL_RANK='0', WORLD_SIZE=str(WORLD),
                      TRAIN_PHYSICAL_GPUS=','.join(cards))
    del reservation
    torch.cuda.empty_cache()  # Release the large waiting block before FSDP and NCCL allocate.
    runpy.run_path(str(Path(__file__).with_name('paper_train.py')), run_name='__main__')
    return 0


def launch():
    processes = {}
    with tempfile.TemporaryDirectory(dir='logs') as directory:
        folder = Path(directory).resolve()
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = str(sock.getsockname()[1])
        try:
            while True:
                for gpu, proc in list(processes.items()):
                    status = proc.poll()
                    if status == 75:
                        del processes[gpu]
                    elif status is not None:
                        raise RuntimeError(f'GPU {gpu} exited before rendezvous: {status}')
                free = idle_cards()
                for gpu in PREFERENCE:
                    if len(processes) == WORLD:
                        break
                    if gpu in free and gpu not in processes:
                        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu),
                                   MASTER_ADDR='127.0.0.1', MASTER_PORT=port)
                        processes[gpu] = subprocess.Popen(
                            [sys.executable, __file__, str(folder), str(gpu)], env=env)
                if len(processes) == WORLD and all((folder/f'ready-{n}').exists() for n in processes):
                    break
                time.sleep(2)
            cards = ','.join(map(str, processes))
            tmp = folder / 'group.tmp'
            tmp.write_text(cards)
            tmp.replace(folder / 'group')
            print(f'Starting FSDP on {cards}', flush=True)
            while any(proc.poll() is None for proc in processes.values()):
                if any(proc.poll() not in (None, 0) for proc in processes.values()):
                    raise RuntimeError('A training rank failed')
                time.sleep(2)
            if any(proc.returncode for proc in processes.values()):
                raise RuntimeError('Training failed')
        finally:
            for proc in processes.values():
                if proc.poll() is None:
                    proc.terminate()
            for proc in processes.values():
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


if __name__ == '__main__':
    if len(sys.argv) == 3:
        sys.exit(worker(Path(sys.argv[1]), int(sys.argv[2])))
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: sys.exit(1))
    launch()
