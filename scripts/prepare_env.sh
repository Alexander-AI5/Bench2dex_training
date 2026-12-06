set -eu
cd /data/gxy/task26-n17-sft
python3 - <<'PY'
import io,zipfile,requests,hashlib
from pathlib import Path
f=next(f for f in requests.get('https://pypi.org/pypi/uv/0.13.13/json',timeout=30).json()['urls'] if 'manylinux' in f['filename'] and 'x86_64' in f['filename'])
b=requests.get(f['url'],timeout=180); b.raise_for_status(); assert hashlib.sha256(b.content).hexdigest()==f['digests']['sha256']
with zipfile.ZipFile(io.BytesIO(b.content)) as z:
 p=Path('scripts/uv'); p.write_bytes(z.read(next(n for n in z.namelist() if n.endswith('/bin/uv') or n.endswith('/scripts/uv')))); p.chmod(0o755)
PY
export UV_CACHE_DIR=/data/gxy/task26-n17-sft/.uv-cache UV_HTTP_TIMEOUT=240
[[ -x .venv/bin/python ]] || scripts/uv venv --python /usr/bin/python3 .venv
scripts/uv pip install --python .venv/bin/python --index-strategy unsafe-best-match --index https://download.pytorch.org/whl/cu128 --default-index https://pypi.org/simple -r scripts/g1-requirements.txt
