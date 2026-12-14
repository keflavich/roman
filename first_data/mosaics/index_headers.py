"""Index true sky cell and parity of every GC (executions 03-05) coadd from its ASDF header.
usage: python -I index_headers.py S3_LISTING OUT_CSV   (resumable)"""
import re, sys, os, csv, time, requests, threading
from concurrent.futures import ThreadPoolExecutor
from math import radians as r, sin, cos, degrees, hypot
B = 'https://stpubdata.s3.amazonaws.com/roman/public/1054/L3/'
K = 4800 * .055 / 3600
loc = threading.local()
def one(a):
    n, size = a
    s = loc.__dict__.setdefault('s', requests.Session())
    for t in range(6):
        try:
            for nb in (300_000, 1_500_000, 6_000_000):
                x = s.get(B + n, headers={'Range': f'bytes=0-{nb}'}, timeout=60); x.raise_for_status()
                x = x.content.decode('latin1'); i = x.rfind('\n    wcsinfo:\n')
                if i >= 0 and 'y_ref:' in x[i:i + 2500]:
                    break
            h = x[i:i + 2500]; g = lambda k: float(re.search(r'\n      ' + k + r': *([-\d.e+]+)', h)[1])
            m = [float(v) for p in re.findall(r'- \[([-\d.e+]+), *([-\d.e+]+)\]', h)[:2] for v in p]
            ra, de, r0, d0 = map(r, (g('ra'), g('dec'), g('ra_ref'), g('dec_ref')))
            c = sin(d0) * sin(de) + cos(d0) * cos(de) * cos(ra - r0)
            E = degrees(cos(de) * sin(ra - r0) / c) / K
            N = degrees((cos(d0) * sin(de) - sin(d0) * cos(de) * cos(ra - r0)) / c) / K
            assert hypot(E - round(E), N - round(N)) < 1e-3 and abs(m[0]) == 1 == m[3] and m[1] == m[2] == 0, (E, N, m)
            p = n.split('_'); return [n, size, p[4], p[2][1:], p[3].split('x')[0], round(E), round(N), int(m[0]), g('ra'), g('dec')]
        except Exception as e:
            err = e; time.sleep(2 ** t)
    print('FAILED', n, repr(err), flush=True)
if __name__ == '__main__':
    L = [(q[3].split('/')[-1], int(q[2])) for q in map(str.split, open(sys.argv[1])) if re.search(r'_p_v0[345]\d+_.*_coadd\.asdf$', q[3])]
    done = {q[0] for q in csv.reader(open(sys.argv[2]))} if os.path.exists(sys.argv[2]) else set()
    todo = [a for a in L if a[0] not in done]; print(len(L), 'files', len(todo), 'to do', flush=True); t0 = time.time()
    with open(sys.argv[2], 'a', newline='') as f, ThreadPoolExecutor(24) as ex:
        w = csv.writer(f)
        for i, q in enumerate(ex.map(one, todo), 1):
            if q: w.writerow(q)
            if i % 5000 == 0: f.flush(); print(i, round(time.time() - t0), 's', flush=True)
    print('DONE', flush=True)
