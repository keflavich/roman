"""Step 1 of the band-merged Roman GC catalog: pull per-visit L4 source catalogs
(romancal 1.2.0 only) that touch the JWST-GC treasury (program 10678) footprint,
apply loose quality cuts, keep only sources inside the footprint, and write one
small parquet per input catalog to ~/gc1054/gccat/det/.

Final (strict) cuts are applied in gccat_merge.py, so they can be tuned without refetching.
"""
import os, sys, json, time, pickle, re, csv
import numpy as np, pyarrow as pa, pyarrow.parquet as pq, pyarrow.fs as pfs
from concurrent.futures import ThreadPoolExecutor, as_completed
from shapely import contains_xy

HOME = os.path.expanduser('~/gc1054')
OUT = os.path.join(HOME, 'gccat', os.environ.get('GCCAT_DET', 'det')); os.makedirs(OUT, exist_ok=True)
FOOT = pickle.load(open(os.path.join(HOME, 'gccat', os.environ.get('GCCAT_FOOTPRINT', 'jwstgc_footprint.pkl')), 'rb'))
FOOT_B = FOOT.buffer(5 / 3600)          # keep sources up to 5" outside, trimmed again at merge
fs = pfs.S3FileSystem(anonymous=True, region='us-east-1')
L4 = 'stpubdata/roman/public/1054/L4/'
COLS = ['ra_psf', 'dec_psf', 'ra_psf_err', 'dec_psf_err', 'x_psf', 'y_psf',
        'psf_flux', 'psf_flux_err', 'psf_gof', 'psf_flags', 'warning_flags',
        'image_flags', 'image_flags2', 'is_extended', 'nn_distance',
        'det_significance', 'sharpness', 'roundness1']

def meta(md, k):
    v = md.get(('roman.meta.' + k).encode()); return v.decode() if v is not None else None

def one(name):
    out = os.path.join(OUT, name.replace('_cat.parquet', '.parquet'))
    if os.path.exists(out + '.skip') or (os.path.exists(out) and not os.environ.get('GCCAT_REDO')):
        return name, 'done'
    path = L4 + name
    md = pq.read_schema(path, filesystem=fs).metadata
    ver = meta(md, 'calibration_software_version')
    if ver != '1.2.0':                       # also rejects the mirrored 1.0.2 products
        open(out + '.skip', 'w').write(f'version {ver}\n'); return name, f'skip {ver}'
    t = pq.read_table(path, columns=COLS, filesystem=fs)
    d = {c: t[c].to_numpy(zero_copy_only=False) for c in COLS}
    nx = int(meta(md, 'wcsinfo.image_shape.1') or 5000); ny = int(meta(md, 'wcsinfo.image_shape.0') or 5000)
    ok = (np.isfinite(d['ra_psf']) & np.isfinite(d['dec_psf']) & np.isfinite(d['ra_psf_err'])
          & np.isfinite(d['dec_psf_err']) & np.isfinite(d['psf_flux']) & np.isfinite(d['psf_flux_err'])
          & (d['psf_flux_err'] > 0) & (d['psf_flux'] / np.where(d['psf_flux_err'] > 0, d['psf_flux_err'], np.inf) >= 5)
          & (d['psf_flags'] == 0) & (d['warning_flags'] == 0) & (d['image_flags'] == 0) & (d['image_flags2'] == 0))
    ok &= contains_xy(FOOT_B, d['ra_psf'], d['dec_psf'])
    edge = np.minimum.reduce([d['x_psf'], d['y_psf'], nx - 1 - d['x_psf'], ny - 1 - d['y_psf']])
    m = name.split('_'); visit = m[2][1:]          # e.g. 03008001001018
    tab = {c: d[c][ok] for c in COLS if c not in ('x_psf', 'y_psf', 'psf_flags', 'warning_flags', 'image_flags', 'image_flags2')}
    tab['edge_px'] = edge[ok].astype(np.float32)
    n = int(ok.sum())
    tab['filter'] = np.full(n, m[4]); tab['visit'] = np.full(n, visit); tab['cell'] = np.full(n, m[3])
    tm = meta(md, 'coadd_info.time_mean')
    from astropy.time import Time
    tab['mjd'] = np.full(n, Time(tm).mjd if tm else np.nan)
    pq.write_table(pa.table(tab), out + '.tmp', compression='zstd'); os.replace(out + '.tmp', out)
    return name, f'ok {n}/{t.num_rows}'

if __name__ == '__main__':
    names = [l.strip() for l in open(sys.argv[1]) if l.strip()]
    t0 = time.time(); done = 0; stats = {}
    with ThreadPoolExecutor(8) as ex:
        fut = {ex.submit(one, n): n for n in names}
        for f in as_completed(fut):
            n = fut[f]
            try: _, s = f.result()
            except Exception as e: s = f'FAILED {type(e).__name__}: {e}'
            stats[s.split()[0]] = stats.get(s.split()[0], 0) + 1
            done += 1
            if s.startswith('FAILED'): print(n, s, flush=True)
            if done % 200 == 0 or done == len(names):
                print(f'{done}/{len(names)} {time.time()-t0:.0f}s {stats}', flush=True)
    print('FETCH DONE', stats, flush=True)
