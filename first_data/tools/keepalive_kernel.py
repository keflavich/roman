"""Keep the Nexus Jupyter server active: start one kernel through the API (token used once),
then run a trivial command in it every 4 minutes over its local connection file (no token needed).
Kernel output counts as server activity. Also tries the API ping as a second signal.
Stop: touch ~/gc1054/STOP_KEEPALIVE"""
import os, time, json, datetime, requests
from pathlib import Path
from jupyter_client import BlockingKernelClient
from jupyter_core.paths import jupyter_runtime_dir
H = Path.home() / 'gc1054'; LOG = H / 'keepalive.log'
B = f"http://127.0.0.1:8888{os.environ['JUPYTERHUB_SERVICE_PREFIX']}"
tok = os.environ.get('JUPYTERHUB_API_TOKEN', '')
def log(m):
    lines = (LOG.read_text().splitlines() if LOG.exists() else [])[-199:]
    lines.append(f"{datetime.datetime.utcnow():%Y-%m-%dT%H:%M:%SZ} {m}"); LOG.write_text('\n'.join(lines) + '\n')
def new_kernel():
    r = requests.post(B + 'api/kernels', headers={'Authorization': 'token ' + tok}, json={'name': 'python3'}, timeout=30)
    r.raise_for_status(); kid = r.json()['id']
    cf = Path(jupyter_runtime_dir()) / f'kernel-{kid}.json'
    for _ in range(30):
        if cf.exists(): break
        time.sleep(1)
    kc = BlockingKernelClient(); kc.load_connection_file(str(cf)); kc.start_channels(); kc.wait_for_ready(timeout=300)
    (H / 'keepalive_kernel.id').write_text(kid)
    return kid, kc
(H / 'keepalive.pid').write_text(str(os.getpid()))
(H / 'STOP_KEEPALIVE').unlink(missing_ok=True)
kc = None
try:
    kid, kc = new_kernel(); log(f'started kernel {kid}')
except Exception as e:
    log(f'kernel start failed ({type(e).__name__}); API ping only, retrying the kernel each cycle')
while not (H / 'STOP_KEEPALIVE').exists():
    try:
        if kc is None: raise RuntimeError('no kernel')
        kc.execute_interactive('1', timeout=60, output_hook=lambda m: None); k = 'kernel=ok'
    except Exception as e:
        k = f'kernel=ERR {type(e).__name__}'
        try: kid, kc = new_kernel(); k += f' restarted {kid}'
        except Exception as e2: k += f' restart failed {type(e2).__name__}'
    try:
        p = requests.get(B + 'api/contents/gc1054?content=0', headers={'Authorization': 'token ' + tok}, timeout=20).status_code
        s = requests.get(B + 'api/status', headers={'Authorization': 'token ' + tok}, timeout=20)
        la = s.json().get('last_activity') if s.ok else ''
    except Exception as e:
        p, la = type(e).__name__, ''
    log(f'{k} ping={p} server_last_activity={la}')
    time.sleep(240)
log('stopped')
