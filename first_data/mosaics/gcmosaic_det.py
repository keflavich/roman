"""F062 (or any filter) mosaic with sky matching per detector exposure.

Same inputs, grid, tiling and binning as gcmosaic.py, but the additive sky offset
is solved per L2 member (one exposure x one SCA, i.e. one *_cal.asdf named in
meta.resample.members) instead of per L3 visit coadd.  The member of each pixel
comes from the coadd's `context` bit map (bit i of plane p = member 32p+i).

    python -I gcmosaic_det.py plan     --filter f062
    python -I gcmosaic_det.py fetch    --filter f062 --workers 3
    python -I gcmosaic_det.py offsets  --filter f062
    python -I gcmosaic_det.py assemble --filter f062 --workers 2
    python -I gcmosaic_det.py overview --filter f062
    python -I gcmosaic_det.py qa       --filter f062

Work files go to WORK/<filter>/sub/ on the home disk (survives a server restart).
Each sub file: DATA, WEIGHT (binned, placed), CODE (int16 index into the file's
combination table, -1 = none), COMBOS (table: code -> member names), BLOCK (cube:
one 16x16 block-median map per single-member code).
"""
import argparse, csv, json, os, re, sys, tempfile, time, warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import asdf
import numpy as np
import requests
from astropy.io import fits
from astropy.wcs import WCS

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gcmosaic as G

HERE = G.HERE; BUCKET = G.BUCKET; BLK = G.BLK; TILE = G.TILE
SEP = '|'


def paths(a):
    return Path(a.work) / a.filter, Path(a.out) / f'{a.filter}_mosaic_detsky'


def plan(a):
    work, _ = paths(a)
    G.plan(argparse.Namespace(**{**vars(a), 'work': str(Path(a.work))}))


def download_head(name, dest, nblocks=3):
    """Bytes 0 .. end of block nblocks-1 (data, weight, context)."""
    s = requests.Session()
    for k in range(6):
        try:
            t = s.get(BUCKET + name, headers={'Range': 'bytes=-65536'}, timeout=60); t.raise_for_status()
            m = re.search(rb'#ASDF BLOCK INDEX\n%YAML 1.1\n---\n(.*?)\n\.\.\.', t.content, re.S)
            off = [int(v) for v in re.findall(rb'- (\d+)', m.group(1))] if m else []
            if len(off) <= nblocks:
                raise IOError('no usable block index')
            r = s.get(BUCKET + name, headers={'Range': f'bytes=0-{off[nblocks] - 1}'}, timeout=300)
            r.raise_for_status()
            if len(r.content) != off[nblocks] or not r.content.startswith(b'#ASDF'):
                raise IOError('bad partial read')
            open(dest, 'wb').write(r.content)
            return len(r.content)
        except (requests.RequestException, IOError) as e:
            err = e; time.sleep(5 * 2 ** k)
    raise IOError(f'{name}: {err}')


def read_coadd(p):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with asdf.open(p, memmap=False, lazy_load=True) as f:
            r = f['roman']
            w = G.file_wcs(r['meta'])
            d = np.asarray(getattr(r['data'], 'value', r['data']), 'f4')
            wt = np.array(r['weight'], 'f4')
            ctx = np.array(r['context'], 'u4')
            members = [str(m) for m in r['meta']['resample']['members']]
    return w, d, wt, ctx, members


def block_median(img, X0, Y0):
    px, py = X0 % BLK, Y0 % BLK
    m = np.pad(img, ((py, -(py + img.shape[0]) % BLK), (px, -(px + img.shape[1]) % BLK)), constant_values=np.nan)
    m = m.reshape(m.shape[0] // BLK, BLK, m.shape[1] // BLK, BLK).transpose(0, 2, 1, 3).reshape(m.shape[0] // BLK, m.shape[1] // BLK, -1)
    nval = np.isfinite(m).sum(-1)
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return np.where(nval >= BLK * BLK // 4, np.nanmedian(m, -1), np.nan).astype('f4'), (X0 - px) // BLK, (Y0 - py) // BLK


def place(name, work, gw, nx, ny):
    out = work / 'sub' / name.replace('_coadd.asdf', '.fits')
    if out.exists() or out.with_suffix('.empty').exists():
        return 0
    with tempfile.TemporaryDirectory(prefix='gcd_', dir='/tmp') as td:
        p = os.path.join(td, name)
        nb = download_head(name, p)
        w, d, wt, ctx, members = read_coadd(p)
    good = np.isfinite(d) & np.isfinite(wt) & (wt > 0)
    if not good.any():
        out.parent.mkdir(parents=True, exist_ok=True)
        out.with_suffix('.empty').write_text(name + '\n')
        return nb
    # member combination per pixel -> code
    key = np.zeros(d.shape, 'u8')
    if ctx.shape[0] > 2:
        raise ValueError(f'{ctx.shape[0]} context planes (>64 members) not supported')
    for pl in range(ctx.shape[0]):
        key |= ctx[pl].astype('u8') << np.uint64(32 * pl)
    key[~good] = 0
    ukeys, code = np.unique(key, return_inverse=True); code = code.reshape(d.shape).astype('i4')
    combos = []
    for k in ukeys:
        k = int(k); combos.append([members[i] for i in range(64) if k >> i & 1])
    code = np.where(key == 0, -1, code)
    # 2x2 weighted bin (as gcmosaic), code from the top-left sub-pixel
    wt = np.where(good, wt, 0).astype('f8'); dw = np.where(good, d, 0) * wt
    ny0, nx0 = d.shape
    pad = ((0, ny0 % 2), (0, nx0 % 2))
    bw, bdw = (np.pad(v, pad).reshape((ny0 + 1) // 2, 2, (nx0 + 1) // 2, 2).sum(axis=(1, 3)) for v in (wt, dw))
    bcode = np.pad(code, pad, constant_values=-1)[::2, ::2]
    # where the 4 sub-pixels mix codes, keep the code only if it is unanimous among good sub-pixels
    cs = np.pad(code, pad, constant_values=-1).reshape(bcode.shape[0], 2, bcode.shape[1], 2)
    cmax = cs.max(axis=(1, 3)); cs_min = np.where(cs < 0, 1 << 30, cs).min(axis=(1, 3))
    bcode = np.where(cmax == cs_min, cmax, -2)          # -2: mixed (edge between members)
    del d, wt, dw, code, key, ctx, cs
    b = G.binned_wcs(w)
    same = np.allclose(b.wcs.crval, gw.wcs.crval, rtol=0, atol=1e-10) and np.allclose(b.wcs.pc, gw.wcs.pc)
    shift = np.array(gw.wcs.crpix) - np.array(b.wcs.crpix)
    if same and np.allclose(shift, np.round(shift), atol=1e-6):
        X0, Y0 = (int(round(v)) for v in shift)
        sw, sdw, sc = bw, bdw, bcode
        how = 'shift'
    else:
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
        sc = map_coordinates(bcode.astype('f4'), coords, order=0, mode='constant', cval=-1).reshape(xx.shape).astype('i4')
        how = 'interp'
    ys, xs = np.nonzero(sw > 0)
    if len(ys) == 0:
        raise ValueError('no valid pixels')
    ya, yb, xa, xb = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    ya = max(ya, -Y0); xa = max(xa, -X0); yb = min(yb, ny - Y0); xb = min(xb, nx - X0)
    sw, sdw, sc = sw[ya:yb, xa:xb], sdw[ya:yb, xa:xb], sc[ya:yb, xa:xb]; X0 += xa; Y0 += ya
    img = np.divide(sdw, sw, out=np.full(sw.shape, np.nan), where=sw > 0).astype('f4')
    # block medians per single-member code
    single = [i for i, c in enumerate(combos) if len(c) == 1]
    cube, BX0, BY0 = [], None, None
    for i in single:
        bm, BX0, BY0 = block_median(np.where(sc == i, img, np.nan), X0, Y0)
        cube.append(bm)
    if not cube:
        bm, BX0, BY0 = block_median(np.full(img.shape, np.nan, 'f4'), X0, Y0); cube = [bm]; single = [-1]
    h = fits.Header()
    h['X0'] = X0; h['Y0'] = Y0; h['BX0'] = BX0; h['BY0'] = BY0
    h['SRC'] = name; h['PLACE'] = how; h['NMEMBER'] = len(members)
    ctab = fits.BinTableHDU.from_columns([
        fits.Column('code', 'J', array=np.arange(len(combos))),
        fits.Column('members', f'{max(1, max(len(SEP.join(c)) for c in combos))}A',
                    array=np.array([SEP.join(c) for c in combos]))], name='COMBOS')
    bh = fits.ImageHDU(np.array(cube, 'f4'), name='BLOCK'); bh.header['CODES'] = ','.join(map(str, single))
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + '.part')
    fits.HDUList([fits.PrimaryHDU(header=h),
                  fits.CompImageHDU(img, name='DATA', compression_type='RICE_1', quantize_level=16,
                                    quantize_method=2, dither_seed=1),
                  fits.CompImageHDU(sw.astype('f4'), name='WEIGHT', compression_type='RICE_1',
                                    quantize_level=16, quantize_method=2, dither_seed=1),
                  fits.CompImageHDU(sc.astype('i2'), name='CODE', compression_type='RICE_1'),
                  ctab, bh]).writeto(tmp, overwrite=True)
    os.replace(tmp, out)
    return nb


def fetch(a):
    work, _ = paths(a)
    gw, g = G.load_grid(work)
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


def sub_files(work, g):
    return [n for n in g['files'] if (work / 'sub' / n.replace('_coadd.asdf', '.fits')).exists()]


def offsets(a):
    """One additive offset per L2 member, least squares over all block overlaps of different members."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import lsqr
    work, _ = paths(a)
    _, g = G.load_grid(work)
    names = sub_files(work, g)
    mid = {}; B = []          # B: (member index, bx0, by0, block map)
    for n in names:
        with fits.open(work / 'sub' / n.replace('_coadd.asdf', '.fits')) as f:
            h = f[0].header; codes = [int(c) for c in f['BLOCK'].header['CODES'].split(',')]
            combos = [str(m).split(SEP) for m in f['COMBOS'].data['members']]
            cube = f['BLOCK'].data
            for c, m in zip(codes, cube):
                if c < 0 or not np.isfinite(m).any():
                    continue
                mem = combos[c][0]
                B.append((mid.setdefault(mem, len(mid)), h['BX0'], h['BY0'], m.astype('f4')))
    print(f'{len(names)} files, {len(B)} member block maps, {len(mid)} members', flush=True)
    H = defaultdict(list); S = 64
    for i, (_, x, y, m) in enumerate(B):
        for hx in range(x // S, (x + m.shape[1]) // S + 1):
            for hy in range(y // S, (y + m.shape[0]) // S + 1):
                H[hx, hy].append(i)
    acc = defaultdict(list)        # (member a, member b) -> list of block differences
    seen = set()
    for v in H.values():
        for ii, i in enumerate(v):
            for j in v[ii + 1:]:
                if (i, j) in seen:
                    continue
                seen.add((i, j))
                (ma, xi, yi, mi), (mb, xj, yj, mj) = B[i], B[j]
                if ma == mb:
                    continue
                xa, xb = max(xi, xj), min(xi + mi.shape[1], xj + mj.shape[1])
                ya, yb = max(yi, yj), min(yi + mi.shape[0], yj + mj.shape[0])
                if xb <= xa or yb <= ya:
                    continue
                d = mi[ya - yi:yb - yi, xa - xi:xb - xi] - mj[ya - yj:yb - yj, xa - xj:xb - xj]
                d = d[np.isfinite(d)]
                if d.size:
                    if ma < mb: acc[ma, mb].append(d)
                    else: acc[mb, ma].append(-d)
    del seen
    rows, cols, vals, rhs = [], [], [], []; k = 0; stats = []
    for (i, j), ds in acc.items():
        d = np.concatenate(ds)
        if d.size < 20:
            continue
        med = float(np.median(d)); w = np.sqrt(min(d.size, 2000))
        rows += [k, k]; cols += [i, j]; vals += [w, -w]; rhs.append(w * med); k += 1
        stats.append((i, j, d.size, med))
    n = len(mid); lam = 1e-3
    rows += list(range(k, k + n)); cols += list(range(n)); vals += [lam] * n; rhs += [0] * n
    A = coo_matrix((vals, (rows, cols)), shape=(k + n, n)).tocsr()
    o = lsqr(A, np.array(rhs), atol=1e-10, btol=1e-10, iter_lim=50000)[0]
    res = np.array([med - (o[i] - o[j]) for i, j, _, med in stats]); raw = np.array([s[3] for s in stats])
    inv = {v: k for k, v in mid.items()}
    for dst in (work / 'member_offsets.csv', HERE / f'member_offsets_{a.filter}.csv'):
        with open(dst, 'w') as f:
            for i in range(n):
                f.write(f'{inv[i]},{o[i]:.6f}\n')
    np.savetxt(HERE / f'member_offsets_{a.filter}_pairs.txt',
               np.c_[[s[0] for s in stats], [s[1] for s in stats], [s[2] for s in stats], raw, res],
               fmt=['%d', '%d', '%d', '%.4f', '%.4f'], header='i j nblocks diff_before diff_after (MJy/sr)')
    print(f'{n} members, {k} overlapping member pairs; offsets {np.percentile(o, [1, 50, 99]).round(3)} MJy/sr; '
          f'|pair diff| median before {np.median(abs(raw)):.4f}, after {np.median(abs(res)):.4f}; '
          f'p99 before {np.percentile(abs(raw), 99):.3f}, after {np.percentile(abs(res), 99):.3f}', flush=True)


def tile_job(tr, tc, work, out, g, entries, moff):
    gw = WCS(fits.Header.fromstring(g['header'], sep='\n'))
    dst = out / f'tile_r{tr:02d}_c{tc:02d}.fits'
    if dst.exists():
        return 0
    y0, x0 = tr * TILE, tc * TILE
    ny, nx = min(TILE, g['ny'] - y0), min(TILE, g['nx'] - x0)
    num = np.zeros((ny, nx)); den = np.zeros((ny, nx)); used = 0; nomatch = 0
    for n, X0, Y0, sy, sx in entries:
        xa, xb = max(X0, x0), min(X0 + sx, x0 + nx); ya, yb = max(Y0, y0), min(Y0 + sy, y0 + ny)
        if xb <= xa or yb <= ya:
            continue
        with fits.open(work / 'sub' / n.replace('_coadd.asdf', '.fits')) as f:
            d = f['DATA'].data[ya - Y0:yb - Y0, xa - X0:xb - X0].astype('f8')
            w = f['WEIGHT'].data[ya - Y0:yb - Y0, xa - X0:xb - X0].astype('f8')
            c = f['CODE'].data[ya - Y0:yb - Y0, xa - X0:xb - X0].astype('i4')
            combos = [str(m).split(SEP) for m in f['COMBOS'].data['members']]
        # offset per code: mean over the code's members; mixed/unknown pixels (-1, -2) get the
        # weight-free mean over all members of the file present in this cut-out
        known = [[moff[m] for m in cm if m in moff] for cm in combos]
        coff = np.array([np.mean(k) if k else np.nan for k in known] + [np.nan])
        allm = np.nanmean(coff[:-1]) if np.isfinite(coff[:-1]).any() else 0.0
        coff[~np.isfinite(coff)] = allm
        offmap = np.where(c >= 0, coff[np.clip(c, 0, len(coff) - 1)], allm)
        ok = np.isfinite(d) & (w > 0)
        nomatch += int((ok & (c < 0)).sum())
        num[ya - y0:yb - y0, xa - x0:xb - x0] += np.where(ok, (d - offmap) * w, 0)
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
    h['NMIXPIX'] = (nomatch, 'input pixels at member edges (file-mean offset)')
    h['COMMENT'] = 'romancal 1.2.0 L3 visit coadds, 2x2 weighted bin, sky-matched per L2 member, weighted mean'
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
    _, g = G.load_grid(work)
    out.mkdir(parents=True, exist_ok=True)
    moff = dict((r[0], float(r[1])) for r in csv.reader(open(work / 'member_offsets.csv')))
    entries = []
    for n in sub_files(work, g):
        p = work / 'sub' / n.replace('_coadd.asdf', '.fits')
        h = fits.getheader(p, 0); s = fits.getheader(p, 'DATA')
        entries.append((n, h['X0'], h['Y0'], s['NAXIS2'], s['NAXIS1']))
    jobs = [(r, c) for r in range(-(-g['ny'] // TILE)) for c in range(-(-g['nx'] // TILE))]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        fut = {ex.submit(tile_job, r, c, work, out, g, entries, moff): (r, c) for r, c in jobs}
        for i, f in enumerate(as_completed(fut), 1):
            try:
                f.result()
            except Exception as e:
                print('FAILED tile', fut[f], repr(e)[:300], flush=True)
            if i % 10 == 0 or i == len(jobs):
                print(f'{i}/{len(jobs)} tiles {time.time() - t0:.0f} s', flush=True)
    print('ASSEMBLE DONE', flush=True)


def _shim(a):
    """gcmosaic overview/qa with this script's output folder and pair file."""
    b = argparse.Namespace(**vars(a))
    G.paths = lambda _a: paths(_a)
    return b


def overview(a):
    G.overview(_shim(a))


def qa(a):
    import shutil
    work, out = paths(a)
    # gcmosaic.qa reads offsets_<f>_pairs.txt from HERE; point it at the member pairs temporarily
    src = HERE / f'member_offsets_{a.filter}_pairs.txt'; pf = HERE / f'offsets_{a.filter}_pairs.txt'
    keep = pf.with_suffix('.txt.filebased'); shutil.copy(pf, keep)
    try:
        shutil.copy(src, pf); G.qa(_shim(a))
    finally:
        shutil.copy(keep, pf); keep.unlink()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('step', choices=['plan', 'fetch', 'offsets', 'assemble', 'overview', 'qa'])
    p.add_argument('--filter', default='f062')
    p.add_argument('--radius', type=float, default=1e9)
    p.add_argument('--workers', type=int, default=3)
    p.add_argument('--work', default=str(HERE / 'work_detsky'))
    p.add_argument('--new-grid', action='store_true')
    p.add_argument('--out', default=str(HERE))
    a = p.parse_args()
    {'plan': plan, 'fetch': fetch, 'offsets': offsets, 'assemble': assemble, 'overview': overview, 'qa': qa}[a.step](a)
