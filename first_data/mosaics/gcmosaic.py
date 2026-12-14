"""Full-field 0.11"/pixel mosaic of the program 1054 Galactic Center imaging, one filter.

Inputs are romancal 1.2.0 L3 visit coadds (matrix sign -1 in l3_index.csv), read
from the public bucket s3://stpubdata/roman/public/1054/L3/.

    python -I gcmosaic.py plan     --filter f184 [--radius ARCMIN]
    python -I gcmosaic.py fetch    --filter f184 [--workers 3]
    python -I gcmosaic.py offsets  --filter f184
    python -I gcmosaic.py assemble --filter f184 [--workers 2]
    python -I gcmosaic.py overview --filter f184

Output grid: the 267m27 projection-region TAN grid binned 2x2 (0.11"/pixel), so
cells of that region are placed by integer shifts; cells of other regions are
resampled bilinearly (data*weight and weight separately).  Each visit file gets
one additive sky offset, solved by least squares over all overlaps.

fetch : each file -> 2x2 weighted bin -> placed on the output grid ->
        WORK/sub/<name>.fits (data, weight; RICE) + 16x16 block-median map.
offsets, assemble: per-file offsets, then tiles OUT/tile_rRR_cCC.fits.
Every step is resumable.
"""
import argparse, csv, json, os, sys, tempfile, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import asdf
import numpy as np
import requests
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS

HERE = Path(__file__).resolve().parent
BUCKET = 'https://stpubdata.s3.amazonaws.com/roman/public/1054/L3/'
BLK = 16          # block size (output pixels) for sky matching
TILE = 8192       # output tile size
SGRA = SkyCoord(266.41684, -29.00781, unit='deg')


def paths(a):
    w = Path(a.work) / a.filter
    o = Path(a.out) / f'{a.filter}_mosaic'
    return w, o


# ---------------------------------------------------------------- WCS helpers
def file_wcs(meta):
    """FITS TAN WCS of a coadd (0.055"), checked against its gWCS."""
    i = meta['wcsinfo']
    w = WCS(naxis=2)
    w.wcs.ctype = 'RA---TAN', 'DEC--TAN'; w.wcs.radesys = 'ICRS'
    w.wcs.crval = i['ra_ref'], i['dec_ref']
    w.wcs.crpix = i['x_ref'] + 1, i['y_ref'] + 1
    w.wcs.cdelt = i['pixel_scale_ref'], i['pixel_scale_ref']
    w.wcs.pc = np.array(i['rotation_matrix'], float)
    w.wcs.set()
    ny, nx = i['image_shape']
    x = np.array([0, nx - 1, 0, nx - 1, nx / 2]); y = np.array([0, 0, ny - 1, ny - 1, ny / 2])
    ra, dec = meta['wcs'](x, y, with_bounding_box=False)
    ra, dec = (np.asarray(getattr(v, 'value', v), float) for v in (ra, dec))
    px, py = w.all_world2pix(ra, dec, 0)
    err = np.nanmax(np.hypot(px - x, py - y))
    if not err < 0.02:
        raise ValueError(f'TAN WCS differs from gWCS by {err} px')
    if w.wcs.pc[0, 0] != -1:
        raise ValueError('not a romancal 1.2.0 (sign -1) grid')
    return w


def binned_wcs(w):
    b = w.deepcopy()
    b.wcs.crpix = (np.array(w.wcs.crpix) - 0.5) / 2 + 0.5
    b.wcs.cdelt = np.array(w.wcs.cdelt) * 2
    b.wcs.set()
    return b


def load_grid(work):
    g = json.load(open(work / 'grid.json'))
    w = WCS(fits.Header.fromstring(g['header'], sep='\n'))
    return w, g


# ---------------------------------------------------------------- plan
def plan(a):
    work, _ = paths(a)
    work.mkdir(parents=True, exist_ok=True)
    rows = [r for r in csv.reader(open(HERE / 'l3_index.csv'))
            if r[2] == a.filter and r[7] == '-1']
    c = SkyCoord([float(r[8]) for r in rows], [float(r[9]) for r in rows], unit='deg')
    keep = c.separation(SGRA).arcmin <= a.radius
    rows = [r for r, k in zip(rows, keep) if k]; c = c[keep]
    # base grid: 267m27 region, cell (50, 50), binned 2x2
    w = WCS(naxis=2)
    w.wcs.ctype = 'RA---TAN', 'DEC--TAN'; w.wcs.radesys = 'ICRS'
    w.wcs.crval = 266.53846153846155, -27.486426250381285
    w.wcs.crpix = 1250.5, 1250.5
    s = 0.055 / 3600 * 2
    w.wcs.cdelt = s, s
    w.wcs.pc = [[-1, 0], [0, 1]]
    ref = HERE / 'grid_reference.json'
    if ref.exists() and not a.new_grid:
        R = json.load(open(ref))
        json.dump({'header': R['header'], 'nx': R['nx'], 'ny': R['ny'], 'filter': a.filter,
                   'files': [r[0] for r in rows]}, open(work / 'grid.json', 'w'))
        print(f'{len(rows)} files, {sum(int(r[1]) for r in rows) / 1e12:.2f} TB; reference grid '
              f'{R["nx"]} x {R["ny"]} from {ref.name}')
        return
    x, y = w.all_world2pix(c.ra.deg, c.dec.deg, 0)
    half = 1250 * 1.42 + 8          # half-diagonal of a rotated cell
    x0 = int(np.floor((x.min() - half) / BLK) * BLK); y0 = int(np.floor((y.min() - half) / BLK) * BLK)
    nx = int(np.ceil((x.max() + half - x0) / BLK) * BLK); ny = int(np.ceil((y.max() + half - y0) / BLK) * BLK)
    w.wcs.crpix = 1250.5 - x0, 1250.5 - y0
    h = w.to_header(); h['NAXIS'] = 2; h['NAXIS1'] = nx; h['NAXIS2'] = ny
    json.dump({'header': h.tostring(sep='\n'), 'nx': nx, 'ny': ny, 'filter': a.filter,
               'files': [r[0] for r in rows]}, open(work / 'grid.json', 'w'))
    print(f'{len(rows)} files, {sum(int(r[1]) for r in rows) / 1e12:.2f} TB; '
          f'grid {nx} x {ny} = {nx * ny / 1e9:.2f} Gpix at 0.11"; '
          f'{len(range(0, ny, TILE)) * len(range(0, nx, TILE))} tiles')


# ---------------------------------------------------------------- fetch
def download_partial(name, dest):
    """Fetch only the head of the file through the end of block 1 (data, weight)."""
    import re
    s = requests.Session()
    t = s.get(BUCKET + name, headers={'Range': 'bytes=-65536'}, timeout=60); t.raise_for_status()
    m = re.search(rb'#ASDF BLOCK INDEX\n%YAML 1.1\n---\n(.*?)\n\.\.\.', t.content, re.S)
    off = [int(v) for v in re.findall(rb'- (\d+)', m.group(1))] if m else []
    if len(off) < 3:
        raise IOError('no usable block index')
    r = s.get(BUCKET + name, headers={'Range': f'bytes=0-{off[2] - 1}'}, timeout=120); r.raise_for_status()
    if len(r.content) != off[2] or not r.content.startswith(b'#ASDF'):
        raise IOError('bad partial read')
    open(dest, 'wb').write(r.content)
    return len(r.content)


def read_coadd(p):
    with asdf.open(p, memmap=False, lazy_load=True) as f:
        r = f['roman']
        w = file_wcs(r['meta'])
        d = np.asarray(getattr(r['data'], 'value', r['data']), 'f4')
        wt = np.array(r['weight'], 'f4')
    return w, d, wt


def download(name, dest):
    for k in range(6):
        try:
            with requests.get(BUCKET + name, stream=True, timeout=120) as r:
                r.raise_for_status()
                n = 0
                with open(dest, 'wb') as f:
                    for ch in r.iter_content(1 << 22):
                        f.write(ch); n += len(ch)
            want = int(r.headers.get('content-length', n))
            if n != want:
                raise IOError(f'short read {n}/{want}')
            return n
        except (requests.RequestException, IOError) as e:
            err = e; time.sleep(5 * 2 ** k)
    raise IOError(f'{name}: {err}')


def place(name, work, gw, nx, ny):
    out = work / 'sub' / (name.replace('_coadd.asdf', '.fits'))
    if out.exists() or out.with_suffix('.empty').exists():
        return 0
    with tempfile.TemporaryDirectory(prefix='gcm_', dir='/tmp') as td:
        p = os.path.join(td, name)
        try:
            nb = download_partial(name, p)
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                w, d, wt = read_coadd(p)
        except Exception:          # layout differs or read failed: whole file
            nb = download(name, p)
            w, d, wt = read_coadd(p)
    good = np.isfinite(d) & np.isfinite(wt) & (wt > 0)
    if not good.any():      # empty product (no contributing exposures): record and skip
        out.parent.mkdir(parents=True, exist_ok=True)
        out.with_suffix('.empty').write_text(name + '\n')
        return nb
    wt = np.where(good, wt, 0).astype('f8'); dw = np.where(good, d, 0) * wt
    ny0, nx0 = d.shape
    pad = ((0, ny0 % 2), (0, nx0 % 2))
    bw, bdw = (np.pad(v, pad).reshape((ny0 + 1) // 2, 2, (nx0 + 1) // 2, 2).sum(axis=(1, 3)) for v in (wt, dw))
    b = binned_wcs(w)
    same = np.allclose(b.wcs.crval, gw.wcs.crval, rtol=0, atol=1e-10) and np.allclose(b.wcs.pc, gw.wcs.pc)
    shift = np.array(gw.wcs.crpix) - np.array(b.wcs.crpix)
    if same and np.allclose(shift, np.round(shift), atol=1e-6):
        X0, Y0 = (int(round(v)) for v in shift)
        sw, sdw = bw, bdw
        how = 'shift'
    else:   # resample onto the output grid (bilinear, data*weight and weight)
        from scipy.ndimage import map_coordinates
        cy, cx = np.array(bw.shape) - 1
        ra, dec = b.all_pix2world([0, cx, 0, cx], [0, 0, cy, cy], 0)
        gx, gy = gw.all_world2pix(ra, dec, 0)
        X0, Y0 = int(np.floor(gx.min())) - 1, int(np.floor(gy.min())) - 1
        X1, Y1 = int(np.ceil(gx.max())) + 2, int(np.ceil(gy.max())) + 2
        yy, xx = np.mgrid[Y0:Y1, X0:X1]
        ra, dec = gw.all_pix2world(xx.ravel(), yy.ravel(), 0)
        fx, fy = b.all_world2pix(ra, dec, 0)
        coords = np.array([fy, fx])
        sw = map_coordinates(bw, coords, order=1, mode='constant', cval=0).reshape(xx.shape)
        sdw = map_coordinates(bdw, coords, order=1, mode='constant', cval=0).reshape(xx.shape)
        how = 'interp'
    # crop to the output grid and to where there is weight
    ys, xs = np.nonzero(sw > 0)
    if len(ys) == 0:
        raise ValueError('no valid pixels')
    ya, yb, xa, xb = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    ya = max(ya, -Y0); xa = max(xa, -X0); yb = min(yb, ny - Y0); xb = min(xb, nx - X0)
    sw, sdw = sw[ya:yb, xa:xb], sdw[ya:yb, xa:xb]; X0 += xa; Y0 += ya
    img = np.divide(sdw, sw, out=np.full(sw.shape, np.nan), where=sw > 0).astype('f4')
    # block-median map on the global BLK lattice, for sky matching
    px, py = X0 % BLK, Y0 % BLK
    m = np.pad(img, ((py, -(py + img.shape[0]) % BLK), (px, -(px + img.shape[1]) % BLK)), constant_values=np.nan)
    m = m.reshape(m.shape[0] // BLK, BLK, m.shape[1] // BLK, BLK).transpose(0, 2, 1, 3).reshape(m.shape[0] // BLK, m.shape[1] // BLK, -1)
    nval = np.isfinite(m).sum(-1)
    with np.errstate(all='ignore'):
        import warnings; warnings.simplefilter('ignore')
        blk = np.where(nval >= BLK * BLK // 2, np.nanmedian(m, -1), np.nan).astype('f4')
    h = fits.Header()
    h['X0'] = X0; h['Y0'] = Y0; h['BX0'] = (X0 - px) // BLK; h['BY0'] = (Y0 - py) // BLK
    h['SRC'] = name; h['PLACE'] = how
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + '.part')
    fits.HDUList([fits.PrimaryHDU(header=h),
                  fits.CompImageHDU(img, name='DATA', compression_type='RICE_1', quantize_level=16,
                                    quantize_method=2, dither_seed=1),
                  fits.CompImageHDU(sw.astype('f4'), name='WEIGHT', compression_type='RICE_1',
                                    quantize_level=16, quantize_method=2, dither_seed=1),
                  fits.ImageHDU(blk, name='BLOCK')]).writeto(tmp, overwrite=True)
    os.replace(tmp, out)
    return nb


def fetch(a):
    work, _ = paths(a)
    gw, g = load_grid(work)
    todo = [n for n in g['files'] if not any((work / 'sub' / n.replace('_coadd.asdf', e)).exists()
                                             for e in ('.fits', '.empty'))]
    print(f'{len(g["files"])} files, {len(todo)} to fetch', flush=True)
    t0, done, nb, bad = time.time(), 0, 0, []
    with ProcessPoolExecutor(a.workers) as ex:
        fut = {ex.submit(place, n, work, gw, g['nx'], g['ny']): n for n in todo}
        for f in as_completed(fut):
            try:
                nb += f.result(); done += 1
            except Exception as e:
                bad.append(fut[f]); print('FAILED', fut[f], repr(e)[:300], flush=True)
                if len(bad) >= 20 and len(bad) > done:
                    print('too many failures, stopping', flush=True); ex.shutdown(cancel_futures=True); sys.exit(3)
            if done and (done <= 3 or done % 100 == 0):
                el = time.time() - t0
                print(f'{done}/{len(todo)} {nb / 1e9:.0f} GB {nb / 1e6 / el:.0f} MB/s '
                      f'ETA {el / done * (len(todo) - done) / 3600:.1f} h', flush=True)
    print(f'FETCH DONE {done} ok, {len(bad)} failed', flush=True)
    sys.exit(bool(bad))


# ---------------------------------------------------------------- offsets
def offsets(a):
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import lsqr
    work, _ = paths(a)
    _, g = load_grid(work)
    names = [n for n in g['files'] if (work / 'sub' / n.replace('_coadd.asdf', '.fits')).exists()]
    B = []
    for n in names:
        with fits.open(work / 'sub' / n.replace('_coadd.asdf', '.fits')) as f:
            B.append((f[0].header['BX0'], f[0].header['BY0'], f['BLOCK'].data.astype('f4')))
    # neighbours via a coarse spatial hash
    from collections import defaultdict
    H = defaultdict(list); S = 64
    for i, (x, y, m) in enumerate(B):
        for hx in range(x // S, (x + m.shape[1]) // S + 1):
            for hy in range(y // S, (y + m.shape[0]) // S + 1):
                H[hx, hy].append(i)
    pairs = set()
    for v in H.values():
        pairs.update((i, j) for i in v for j in v if i < j)
    rows, cols, vals, rhs, wts = [], [], [], [], []; k = 0; stats = []
    for i, j in pairs:
        (xi, yi, mi), (xj, yj, mj) = B[i], B[j]
        xa, xb = max(xi, xj), min(xi + mi.shape[1], xj + mj.shape[1])
        ya, yb = max(yi, yj), min(yi + mi.shape[0], yj + mj.shape[0])
        if xb <= xa or yb <= ya:
            continue
        d = mi[ya - yi:yb - yi, xa - xi:xb - xi] - mj[ya - yj:yb - yj, xa - xj:xb - xj]
        d = d[np.isfinite(d)]
        if d.size < 20:
            continue
        med = float(np.median(d)); w = np.sqrt(min(d.size, 2000))
        rows += [k, k]; cols += [i, j]; vals += [w, -w]; rhs.append(w * med); k += 1
        stats.append((i, j, d.size, med))
    n = len(B)
    lam = 1e-3     # weak pull to zero fixes each connected component's level
    rows += list(range(k, k + n)); cols += list(range(n)); vals += [lam] * n; rhs += [0] * n
    A = coo_matrix((vals, (rows, cols)), shape=(k + n, n)).tocsr()
    o = lsqr(A, np.array(rhs), atol=1e-10, btol=1e-10, iter_lim=20000)[0]
    res = np.array([med - (o[i] - o[j]) for i, j, _, med in stats])
    raw = np.array([s[3] for s in stats])
    for dst in (work / 'offsets.csv', HERE / f'offsets_{a.filter}.csv'):
        with open(dst, 'w') as f:
            for nm, v in zip(names, o):
                f.write(f'{nm},{v:.6f}\n')
    np.savetxt(HERE / f'offsets_{a.filter}_pairs.txt',
               np.c_[[s[0] for s in stats], [s[1] for s in stats], [s[2] for s in stats], raw, res],
               fmt=['%d', '%d', '%d', '%.4f', '%.4f'], header='i j nblocks diff_before diff_after (MJy/sr)')
    print(f'{n} files, {k} overlapping pairs; offsets {np.percentile(o, [1, 50, 99]).round(3)} MJy/sr; '
          f'|pair diff| median before {np.median(abs(raw)):.3f}, after {np.median(abs(res)):.3f}; '
          f'p99 before {np.percentile(abs(raw), 99):.3f}, after {np.percentile(abs(res), 99):.3f}')


# ---------------------------------------------------------------- assemble
def tile_job(tr, tc, work, out, g, entries, off):
    gw = WCS(fits.Header.fromstring(g['header'], sep='\n'))
    dst = out / f'tile_r{tr:02d}_c{tc:02d}.fits'
    if dst.exists():
        return 0
    y0, x0 = tr * TILE, tc * TILE
    ny, nx = min(TILE, g['ny'] - y0), min(TILE, g['nx'] - x0)
    num = np.zeros((ny, nx)); den = np.zeros((ny, nx)); used = 0
    for n, X0, Y0, sy, sx in entries:
        xa, xb = max(X0, x0), min(X0 + sx, x0 + nx); ya, yb = max(Y0, y0), min(Y0 + sy, y0 + ny)
        if xb <= xa or yb <= ya:
            continue
        with fits.open(work / 'sub' / n.replace('_coadd.asdf', '.fits')) as f:
            d = f['DATA'].data[ya - Y0:yb - Y0, xa - X0:xb - X0].astype('f8')
            w = f['WEIGHT'].data[ya - Y0:yb - Y0, xa - X0:xb - X0].astype('f8')
        ok = np.isfinite(d) & (w > 0)
        num[ya - y0:yb - y0, xa - x0:xb - x0] += np.where(ok, (d - off[n]) * w, 0)
        den[ya - y0:yb - y0, xa - x0:xb - x0] += np.where(ok, w, 0)
        used += 1
    if not used:
        return 0
    img = np.divide(num, den, out=np.full(num.shape, np.nan), where=den > 0).astype('f4')
    w = gw.deepcopy(); w.wcs.crpix = np.array(gw.wcs.crpix) - [x0, y0]
    h = w.to_header()
    h['BUNIT'] = 'MJy/sr'; h['FILTER'] = g['filter'].upper(); h['TELESCOP'] = 'Roman'; h['INSTRUME'] = 'WFI'
    h['PROGRAM'] = 1054; h['MOSX0'] = (x0, 'tile origin x in full mosaic (0-based)')
    h['MOSY0'] = (y0, 'tile origin y in full mosaic (0-based)')
    h['MOSNX'] = g['nx']; h['MOSNY'] = g['ny']; h['NINPUT'] = used
    h['COMMENT'] = 'romancal 1.2.0 L3 visit coadds, 2x2 weighted bin, sky-matched, weighted mean'
    tmp = dst.with_name(dst.name + '.part')
    fits.HDUList([fits.PrimaryHDU(),
                  fits.CompImageHDU(img, h, name='SCI', compression_type='RICE_1', quantize_level=16,
                                    quantize_method=2, dither_seed=1),
                  fits.CompImageHDU(den.astype('f4'), w.to_header(), name='WHT', compression_type='RICE_1',
                                    quantize_level=8, quantize_method=2, dither_seed=1)]
                 ).writeto(tmp, overwrite=True)
    os.replace(tmp, dst)
    return used


def assemble(a):
    work, out = paths(a)
    _, g = load_grid(work)
    out.mkdir(parents=True, exist_ok=True)
    off = dict((r[0], float(r[1])) for r in csv.reader(open(work / 'offsets.csv')))
    entries = []
    for n in off:
        h = fits.getheader(work / 'sub' / n.replace('_coadd.asdf', '.fits'), 0)
        s = fits.getheader(work / 'sub' / n.replace('_coadd.asdf', '.fits'), 'DATA')
        entries.append((n, h['X0'], h['Y0'], s['NAXIS2'], s['NAXIS1']))
    jobs = [(r, c) for r in range(-(-g['ny'] // TILE)) for c in range(-(-g['nx'] // TILE))]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        fut = {ex.submit(tile_job, r, c, work, out, g, entries, off): (r, c) for r, c in jobs}
        for i, f in enumerate(as_completed(fut), 1):
            try:
                f.result()
            except Exception as e:
                print('FAILED tile', fut[f], repr(e)[:300], flush=True)
            if i % 10 == 0 or i == len(jobs):
                print(f'{i}/{len(jobs)} tiles {time.time() - t0:.0f} s', flush=True)
    print('ASSEMBLE DONE', flush=True)


def overview(a, factor=16):
    import glob
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    work, out = paths(a)
    gw, g = load_grid(work)
    O = np.full((-(-g['ny'] // factor), -(-g['nx'] // factor)), np.nan, 'f4')
    for t in sorted(glob.glob(str(out / 'tile_r*_c*.fits'))):
        with fits.open(t) as f:
            h = f['SCI'].header; d = f['SCI'].data
        ny, nx = (s // factor * factor for s in d.shape)
        with np.errstate(all='ignore'):
            import warnings; warnings.simplefilter('ignore')
            b = np.nanmean(d[:ny, :nx].reshape(ny // factor, factor, nx // factor, factor), axis=(1, 3))
        O[h['MOSY0'] // factor:h['MOSY0'] // factor + b.shape[0], h['MOSX0'] // factor:h['MOSX0'] // factor + b.shape[1]] = b
    w = gw.deepcopy(); w.wcs.crpix = (np.array(gw.wcs.crpix) - 0.5) / factor + 0.5; w.wcs.cdelt = np.array(gw.wcs.cdelt) * factor
    hh = w.to_header(); hh['BUNIT'] = 'MJy/sr'; hh['FILTER'] = g['filter'].upper()
    fits.PrimaryHDU(O, hh).writeto(out / f'overview_{g["filter"]}_x{factor}.fits', overwrite=True)
    v = np.nanpercentile(O, [0.5, 99.5])
    fig = plt.figure(figsize=(12, 12 * O.shape[0] / O.shape[1])); ax = fig.add_axes([0, 0, 1, 1]); ax.axis('off')
    ax.imshow(np.arcsinh((O - v[0]) / (v[1] - v[0]) * 20), origin='lower', cmap='gray', vmin=0, vmax=np.arcsinh(20))
    fig.savefig(out / f'overview_{g["filter"]}.png', dpi=150)
    print('overview', O.shape, out)


def qa(a):
    """Median sky per tile, residual steps between overlapping visits, dropped inputs."""
    import glob
    work, out = paths(a)
    _, g = load_grid(work)
    with open(out / 'tile_sky.csv', 'w') as f:
        f.write('tile,median_MJy_sr,p10,p90,ninput\n')
        for t in sorted(glob.glob(str(out / 'tile_r*_c*.fits'))):
            with fits.open(t) as h:
                d = h['SCI'].data
                v = d[::4, ::4][np.isfinite(d[::4, ::4])]
                if v.size < 100:          # sparse edge tile: use every pixel
                    v = d[np.isfinite(d)]
                if v.size == 0:
                    f.write(f'{os.path.basename(t)},nan,nan,nan,{h["SCI"].header["NINPUT"]}\n')
                    continue
                f.write(f'{os.path.basename(t)},{np.median(v):.4f},{np.percentile(v, 10):.4f},'
                        f'{np.percentile(v, 90):.4f},{h["SCI"].header["NINPUT"]}\n')
    P = np.loadtxt(HERE / f'offsets_{a.filter}_pairs.txt')
    after = np.abs(P[:, 4])
    print(f'pair steps after sky matching: median {np.median(after):.3f}, p90 {np.percentile(after, 90):.3f}, '
          f'p99 {np.percentile(after, 99):.3f} MJy/sr; pairs > 0.3: {(after > 0.3).sum()} of {len(after)}')
    drop = []
    for n in g['files']:
        stem = work / 'sub' / n.replace('_coadd.asdf', '')
        if Path(str(stem) + '.empty').exists():
            drop.append((n, 'empty product: no pixel with finite data and weight > 0'))
        elif not Path(str(stem) + '.fits').exists():
            drop.append((n, 'not processed (fetch failed)'))
    with open(out / f'dropped_inputs_{a.filter}.txt', 'w') as f:
        f.write(f'# {a.filter}: {len(drop)} of {len(g["files"])} romancal 1.2.0 inputs not used\n')
        for n, why in drop:
            f.write(f'{n}\t{why}\n')
    print(f'dropped {len(drop)} of {len(g["files"])} inputs; tile sky in {out / "tile_sky.csv"}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('step', choices=['plan', 'fetch', 'offsets', 'assemble', 'overview', 'qa'])
    p.add_argument('--filter', default='f184')
    p.add_argument('--radius', type=float, default=1e9, help='arcmin from Sgr A* (plan only)')
    p.add_argument('--workers', type=int, default=3)
    p.add_argument('--work', default='/tmp/gc1054_work')
    p.add_argument('--new-grid', action='store_true', help='ignore grid_reference.json')
    p.add_argument('--out', default=str(HERE))
    a = p.parse_args()
    {'plan': plan, 'fetch': fetch, 'offsets': offsets, 'assemble': assemble, 'overview': overview, 'qa': qa}[a.step](a)
