"""Acceptance test for an aligned catalog version (python -I gccat_accept.py v3).

A. Aligned detections (S/N>30) of Gaia stars (good, isolated, F213>=15) minus Gaia DR3 (PM + parallax),
   median per execution x filter x 4' cell; compared with the same for the RAW pipeline detections.
B. Aligned detections of catalog objects (F213 >= 15, not confused, n_astro >= 3) minus the object's
   catalog F213 position, median per execution x filter x 4' cell, for all stars and for red stars
   (F158 - F213 > 1.5, the GC/bulge population; no external catalog involved).
Writes gccat/diag/accept_<V>_{gaia,f213}.csv and prints the worst cells.
"""
import sys, numpy as np, pandas as pd, pyarrow.parquet as pq
sys.path.insert(0, '/home/adam-g-ginsburg/gc1054')
from gccat_merge import tanplane, FILTERS
from scipy.spatial import cKDTree

def cquery(tree, pts_x, pts_y, r, chunk=2_000_000):
    d = np.empty(len(pts_x)); j = np.empty(len(pts_x), np.int64)
    for lo in range(0, len(pts_x), chunk):
        dd, jj = tree.query(np.c_[pts_x[lo:lo + chunk], pts_y[lo:lo + chunk]], distance_upper_bound=r)
        d[lo:lo + chunk] = dd; j[lo:lo + chunk] = jj
    return d, j
V = sys.argv[1]; H = '/home/adam-g-ginsburg/gc1054/gccat/'; CELL = 240.0
cat = pq.read_table(H + f'out/roman1054_gc_jwstgc_bandmerged_{V}.parquet',
                    columns=['id', 'ra', 'dec', 'confused', 'n_astro', 'f213_mag', 'f158_mag', 'f213_n', 'f213_dra_mas', 'f213_ddec_mas']).to_pandas()
D = pq.read_table(H + f'aligned_{V}.parquet', columns=['x', 'y', 'ex', 'fidx', 'psf_flux', 'psf_flux_err', 'edge_px']).to_pandas()
D = D[(D.psf_flux / D.psf_flux_err > 30) & (D.edge_px >= 20)][['x', 'y', 'ex', 'fidx']].reset_index(drop=True)
dx, dy = D.x.values, D.y.values

def cells(gx, gy, j, k, ex, fi, dE, dN, extra=None):
    T = pd.DataFrame({'ix': np.floor(gx[j[k]] / CELL).astype(int), 'iy': np.floor(gy[j[k]] / CELL).astype(int),
                      'ex': ex[k], 'filter': np.array(FILTERS)[fi[k]], 'dE': dE, 'dN': dN})
    if extra is not None: T['red'] = extra
    return T

def summarize(T, by, name):
    g = T.groupby(by); S = g[['dE', 'dN']].median().join(g.size().rename('n')).reset_index(); S = S[S.n >= 30]
    S['off'] = np.hypot(S.dE, S.dN)
    S.to_csv(H + f'diag/accept_{V}_{name}.csv', index=False, float_format='%.3f')
    print(f'--- {name}: {len(S)} cells (n>=30); |offset| p50 {S.off.median():.2f}, p90 {S.off.quantile(.9):.2f}, p99 {S.off.quantile(.99):.2f}, '
          f'max {S.off.max():.2f} mas; cells > 3 mas: {(S.off > 3).sum()}, > 5 mas: {(S.off > 5).sum()}')
    print(S.sort_values('off', ascending=False).head(8).round(2).to_string(index=False))
    return S

# A. Gaia
M = pd.read_parquet(H + f'out/gaia_match_roman1054_gc_jwstgc_bandmerged_{V}.parquet'); M = M[M.good]
c = cat.set_index('id').loc[M.roman_id.values]; k = c.f213_mag.values >= 15; M = M[k]; c = c[k]
gra = c.ra.values - M.dra_mas.values / 3.6e6 / np.cos(np.radians(c.dec.values)); gdec = c.dec.values - M.ddec_mas.values / 3.6e6
gx, gy = tanplane(gra, gdec)
dist, j = cquery(cKDTree(np.c_[gx, gy]), dx, dy, 0.1); k = np.isfinite(dist)
A = cells(gx, gy, j, k, D.ex.values, D.fidx.values, (dx[k] - gx[j[k]]) * 1000, (dy[k] - gy[j[k]]) * 1000)
summarize(A, ['ix', 'iy', 'ex', 'filter'], 'gaia')
# B. internal, against the catalog F213 position
o = cat[(~cat.confused) & (cat.n_astro >= 3) & (cat.f213_n > 0) & (cat.f213_mag >= 15) & np.isfinite(cat.f213_dra_mas) & np.isfinite(cat.f213_ddec_mas)]
ox, oy = tanplane(o.ra.values, o.dec.values)
ox = ox + o.f213_dra_mas.values / 1000; oy = oy + o.f213_ddec_mas.values / 1000
red = (o.f158_mag.values - o.f213_mag.values) > 1.5
dist, j = cquery(cKDTree(np.c_[ox, oy]), dx, dy, 0.05); k = np.isfinite(dist)
B = cells(ox, oy, j, k, D.ex.values, D.fidx.values, (dx[k] - ox[j[k]]) * 1000, (dy[k] - oy[j[k]]) * 1000, red[j[k]])
summarize(B, ['ix', 'iy', 'ex', 'filter'], 'f213_all')
summarize(B[B.red], ['ix', 'iy', 'ex', 'filter'], 'f213_red')
