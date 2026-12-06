from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib,subprocess,requests
root=Path('/data/gxy/policy_ckpt/pretrained/Cosmos-Reason2-2B');root.mkdir(exist_ok=True,parents=True)
url='https://modelscope.cn/models/nv-community/Cosmos-Reason2-2B'
rows=requests.get('https://modelscope.cn/api/v1/models/nv-community/Cosmos-Reason2-2B/repo/files',timeout=60).json()['Data']['Files']
def fetch(r):
    path=root/r['Path']
    if path.suffix not in ('.json','.txt','.safetensors'):return
    tmp=path.with_suffix('.part'+path.suffix)
    subprocess.run(['curl','-fLsS','--retry','5','--retry-all-errors','-C','-','-o',str(tmp),url+'/resolve/master/'+path.name],check=True)
    sha=hashlib.sha256()
    with tmp.open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):sha.update(block)
    assert sha.hexdigest()==r['Sha256'], path
    tmp.replace(path);print(path.name,flush=True)
with ThreadPoolExecutor(5) as pool:list(pool.map(fetch,rows))
