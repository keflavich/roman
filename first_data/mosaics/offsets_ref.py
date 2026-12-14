"""Sky offsets for re-fetched files, matched to finished mosaic tiles held fixed (offset 0).
usage: python -I offsets_ref.py WORK_DIR TILE_DIR   (writes WORK_DIR/offsets.csv)"""
import sys, glob, json, warnings, numpy as np
from pathlib import Path
from astropy.io import fits
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsqr
warnings.simplefilter('ignore')
BLK, T = 16, 8192
work, tdir = Path(sys.argv[1]), Path(sys.argv[2])
g = json.load(open(work / 'grid.json'))
names = [n for n in g['files'] if (work / 'sub' / n.replace('_coadd.asdf', '.fits')).exists()]
B = []
for n in names:
    with fits.open(work / 'sub' / n.replace('_coadd.asdf', '.fits')) as f:
        B.append((f[0].header['BX0'], f[0].header['BY0'], f['BLOCK'].data.astype('f4')))
nf = len(B)
# fixed references: block medians of finished tiles that touch any re-fetched file
bx0 = min(b[0] for b in B); bx1 = max(b[0] + b[2].shape[1] for b in B)
by0 = min(b[1] for b in B); by1 = max(b[1] + b[2].shape[0] for b in B)
refs = []
for t in sorted(glob.glob(str(tdir / 'tile_r*_c*.fits'))):
    h = fits.getheader(t, 'SCI'); x0, y0 = h['MOSX0'] // BLK, h['MOSY0'] // BLK
    if x0 > bx1 or y0 > by1 or x0 + T // BLK < bx0 or y0 + T // BLK < by0:
        continue
    near = [i for i, (x, y, m) in enumerate(B) if x < x0 + T // BLK and x + m.shape[1] > x0 and y < y0 + T // BLK and y + m.shape[0] > y0]
    if not near:
        continue
    d = fits.getdata(t, 'SCI'); ny, nx = (s // BLK * BLK for s in d.shape)
    m = d[:ny, :nx].reshape(ny // BLK, BLK, nx // BLK, BLK).transpose(0, 2, 1, 3).reshape(ny // BLK, nx // BLK, -1)
    ok = np.isfinite(m).sum(-1) >= BLK * BLK // 2
    refs.append((x0, y0, np.where(ok, np.nanmedian(m, -1), np.nan).astype('f4')))
print(f'{nf} files, {len(refs)} finished reference tiles', flush=True)
allb = B + refs
rows, cols, vals, rhs = [], [], [], []; k = 0; raw = []; nref = 0
for i in range(nf):
    xi, yi, mi = allb[i]
    for j in range(len(allb)):
        if j == i or (j < nf and j < i):
            continue
        xj, yj, mj = allb[j]
        xa, xb = max(xi, xj), min(xi + mi.shape[1], xj + mj.shape[1]); ya, yb = max(yi, yj), min(yi + mi.shape[0], yj + mj.shape[0])
        if xb <= xa or yb <= ya:
            continue
        d = mi[ya - yi:yb - yi, xa - xi:xb - xi] - mj[ya - yj:yb - yj, xa - xj:xb - xj]; d = d[np.isfinite(d)]
        if d.size < 20:
            continue
        med = float(np.median(d)); w = np.sqrt(min(d.size, 2000))
        if j < nf:
            rows += [k, k]; cols += [i, j]; vals += [w, -w]; rhs.append(w * med)
        else:   # reference fixed at 0: o_i = med; weight references strongly
            w *= 3; rows.append(k); cols.append(i); vals.append(w); rhs.append(w * med); nref += 1
        raw.append((i, j, med)); k += 1
lam = 1e-3
rows += list(range(k, k + nf)); cols += list(range(nf)); vals += [lam] * nf; rhs += [0] * nf
A = coo_matrix((vals, (rows, cols)), shape=(k + nf, nf)).tocsr()
o = lsqr(A, np.array(rhs), atol=1e-10, btol=1e-10, iter_lim=20000)[0]
res = np.array([med - (o[i] - (o[j] if j < nf else 0)) for i, j, med in raw]); r0 = np.array([m for *_, m in raw])
isref = np.array([j >= nf for _, j, _ in raw])
print(f'{k} overlaps ({nref} with finished tiles); offsets {np.percentile(o, [1, 50, 99]).round(3)}; '
      f'|diff| to finished tiles before {np.median(abs(r0[isref])):.3f} after {np.median(abs(res[isref])):.3f}; '
      f'file-file before {np.median(abs(r0[~isref])):.3f} after {np.median(abs(res[~isref])):.3f}')
with open(work / 'offsets.csv', 'w') as f:
    for n, v in zip(names, o):
        f.write(f'{n},{v:.6f}\n')
