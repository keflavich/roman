"""Program 1054 L3 coadds -> one 0.11" (2x2 binned) FITS per (skycell, filter).

Resumable: finished cells are skipped. Cells are done outward from Sgr A*.
  python -I mosaic_cells.py --radius 10 --filters F213      # small patch
  python -I mosaic_cells.py --workers 4                     # everything
Token is read from MAST_API_TOKEN if set, and is never written out.
"""
import argparse, os, sys, tempfile, time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import asdf, numpy as np, requests
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

HERE = Path(__file__).resolve().parent
URLS = ('https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:ROMAN/product/',
        'https://mast.stsci.edu/search/roman/api/v0.1/retrieve_product?product_name=')
FILTERS = ['F062', 'F106', 'F129', 'F158', 'F184', 'F213']


class Refused(Exception):
    """MAST refuses the file on every endpoint; retrying will not help."""


def download(name, dest, tries=4):
    tok = os.environ.get('MAST_API_TOKEN')
    hdr = {'Authorization': 'token ' + tok} if tok else {}
    for k in range(tries):
        codes = []
        for u in URLS:
            try:
                with requests.get(u + name, headers=hdr, stream=True, timeout=120) as r:
                    codes.append(r.status_code)
                    if r.status_code != 200:
                        continue
                    n = 0
                    with open(dest, 'wb') as f:
                        for c in r.iter_content(1 << 22):
                            f.write(c); n += len(c)
                    want = r.headers.get('content-length')
                    if want and not r.headers.get('content-encoding') and int(want) != n:
                        raise IOError(f'short read {n}/{want}')
                    with open(dest, 'rb') as f:
                        if f.read(5) != b'#ASDF':
                            raise IOError('not an ASDF file')
                    return n
            except (requests.RequestException, IOError) as e:
                codes.append(type(e).__name__)
        if all(c in (400, 401, 403, 404) for c in codes):
            raise Refused(f'{name}: {codes}')
        time.sleep(5 * 2 ** k)
    raise IOError(f'{name}: {codes}')


def fits_wcs(meta):
    """FITS TAN WCS from the coadd wcsinfo, checked against the file's gWCS."""
    i = meta['wcsinfo']
    ny, nx = i['image_shape']
    g = meta['wcs']
    x = np.array([0, nx - 1, 0, nx - 1, nx / 2]); y = np.array([0, 0, ny - 1, ny - 1, ny / 2])
    ra, dec = g(x, y, with_bounding_box=False)
    ra, dec = (np.asarray(getattr(v, 'value', v), float) for v in (ra, dec))
    best = None
    for scale in (i['pixel_scale_ref'], i['pixel_scale_ref'] / 3600):   # deg or arcsec
        w = WCS(naxis=2)
        w.wcs.ctype = 'RA---TAN', 'DEC--TAN'; w.wcs.radesys = 'ICRS'
        w.wcs.crval = i['ra_ref'], i['dec_ref']
        w.wcs.crpix = i['x_ref'] + 1, i['y_ref'] + 1
        w.wcs.cdelt = scale, scale
        o = np.radians(i['orientation_ref'])
        w.wcs.pc = np.array(i['rotation_matrix']) if 'rotation_matrix' in i else \
            [[-np.cos(o), np.sin(o)], [np.sin(o), np.cos(o)]]
        px, py = w.all_world2pix(ra, dec, 0)
        err = np.nanmax(np.hypot(px - x, py - y))
        if np.isfinite(err) and (best is None or err < best[0]):
            best = err, w
    if best is None or best[0] > 0.02:
        raise ValueError(f'FITS WCS disagrees with gWCS by {best and best[0]} px')
    return best[1]


def combine(paths):
    """Weighted mean over visits and over each 2x2 block; NaN where no weight."""
    num = den = ref = None
    for p in paths:
        with asdf.open(p, memmap=False, lazy_load=True) as f:
            r = f['roman']
            w = fits_wcs(r['meta'])
            d = np.asarray(getattr(r['data'], 'value', r['data']), 'f4')
            wt = np.array(r['weight'], 'f4')
        good = np.isfinite(d) & np.isfinite(wt) & (wt > 0)
        wt[~good] = 0
        if num is None:
            ref, num, den = w, np.zeros(d.shape, 'f8'), np.zeros(d.shape, 'f8')
        elif d.shape != num.shape or not np.allclose(
                w.all_pix2world([[0, 0]], 0), ref.all_pix2world([[0, 0]], 0), atol=1e-7, rtol=0):
            raise ValueError('visits are not on one grid')
        num += np.where(good, d, 0) * wt
        den += wt
    ny, nx = num.shape
    pad = ((0, ny % 2), (0, nx % 2))
    num, den = (np.pad(v, pad).reshape((ny + 1) // 2, 2, (nx + 1) // 2, 2).sum(axis=(1, 3)) for v in (num, den))
    out = np.divide(num, den, out=np.full(num.shape, np.nan), where=den > 0)
    b = ref.deepcopy()
    b.wcs.crpix = (np.array(ref.wcs.crpix) - 0.5) / 2 + 0.5
    b.wcs.cdelt = np.array(ref.wcs.cdelt) * 2
    return out.astype('f4'), b


def do_cell(job):
    cell, filt, names, out, local = job
    out = Path(out); nb = 0; t = time.time()
    with tempfile.TemporaryDirectory(prefix='gc1054_', dir='/tmp') as td:
        paths = []
        for n in names:
            if local:
                paths.append(n); continue
            p = os.path.join(td, n); nb += download(n, p); paths.append(p)
        img, w = combine(paths)
    h = w.to_header()
    h['BUNIT'] = 'MJy/sr'; h['FILTER'] = filt; h['SKYCELL'] = cell; h['NMEMBER'] = len(names)
    h['BINNING'] = 2; h['SKYFILT'] = f'{cell}_{filt.lower()}'
    for n in names:
        h['HISTORY'] = os.path.basename(n)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + '.part')
    fits.HDUList([fits.PrimaryHDU(), fits.CompImageHDU(
        img, h, compression_type='RICE_1', quantize_level=16, quantize_method=2, dither_seed=1)]
        ).writeto(tmp, overwrite=True, output_verify='silentfix')
    os.replace(tmp, out)
    return f'{cell} {filt}', nb, time.time() - t


def jobs(a):
    t = Table.read(HERE / 'obs1054.ecsv')
    t = t[(t['calib_level'] == 3) & np.isin(t['filters'], a.filters)]
    # s_ra/s_dec are projection-region centres for L3, so use the footprint
    P = np.array([np.array(str(s).split()[-8:], float).reshape(4, 2).mean(0) for s in t['s_region']])
    sep = SkyCoord(P[:, 0], P[:, 1], unit='deg').separation(SkyCoord(266.41684, -29.00781, unit='deg')).arcmin
    g, d = defaultdict(list), {}
    for url, f, s in zip(t['dataURL'], t['filters'], sep):
        n = str(url).rsplit('/', 1)[1]; k = (n.split('_')[3], str(f))
        g[k].append(n); d[k] = s
    ks = sorted((k for k in g if d[k] <= a.radius), key=lambda k: (d[k], k))
    return [(c, f, sorted(g[c, f]), str(Path(a.out) / f'{c}_{f.lower()}.fits'), False) for c, f in ks]


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--radius', type=float, default=1e9, help='arcmin from Sgr A*')
    p.add_argument('--filters', nargs='+', default=FILTERS)
    p.add_argument('--workers', type=int, default=3)
    p.add_argument('--out', default=str(HERE / 'groups'))
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    J = jobs(a); todo = [j for j in J if not os.path.exists(j[3])]
    print(f'{len(J)} cells, {len(todo)} to do, {sum(len(j[2]) for j in todo)} files', flush=True)
    if a.dry_run or not todo:
        sys.exit()
    t0, done, nb, bad = time.time(), 0, 0, []
    with ProcessPoolExecutor(a.workers) as ex:
        fut = {ex.submit(do_cell, j): j for j in todo}
        for f in as_completed(fut):
            try:
                _, b, _ = f.result(); done += 1; nb += b
            except Refused as e:
                print('REFUSED, stopping:', e, flush=True)
                ex.shutdown(cancel_futures=True); sys.exit(2)
            except Exception as e:
                bad.append(fut[f][:2]); print('FAILED', fut[f][:2], repr(e)[:300], flush=True)
                if len(bad) >= 20 and len(bad) > done:
                    print('too many failures, stopping', flush=True)
                    ex.shutdown(cancel_futures=True); sys.exit(3)
            if done and (done <= 3 or done % 25 == 0):
                el = time.time() - t0
                print(f'{done}/{len(todo)} {nb/1e9:.1f} GB {nb/1e6/el:.0f} MB/s '
                      f'ETA {el/done*(len(todo)-done)/3600:.1f} h', flush=True)
    print(f'DONE {done} ok, {len(bad)} failed {bad[:10]}', flush=True)
    sys.exit(bool(bad))
