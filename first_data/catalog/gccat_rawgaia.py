"""Raw pipeline (pre-block-adjustment) detection positions minus Gaia DR3, per execution, on a 4' grid."""
import sys, glob, numpy as np, pandas as pd, pyarrow.parquet as pq
sys.path.insert(0, '/home/adam-g-ginsburg/gc1054')
from gccat_merge import tanplane
from scipy.spatial import cKDTree
H = '/home/adam-g-ginsburg/gc1054/gccat/'; CELL = 240.0
M = pd.read_parquet(H + 'out/gaia_match_roman1054_gc_jwstgc_bandmerged_v2.parquet'); M = M[M.good]
C = pq.read_table(H + 'out/roman1054_gc_jwstgc_bandmerged_v2.parquet', columns=['id', 'ra', 'dec', 'f213_mag']).to_pandas().set_index('id').loc[M.roman_id.values]
M = M[(C.f213_mag.values >= 15)]; C = C[(C.f213_mag.values >= 15)]
gra = C.ra.values - M.dra_mas.values / 3.6e6 / np.cos(np.radians(C.dec.values)); gdec = C.dec.values - M.ddec_mas.values / 3.6e6
gx, gy = tanplane(gra, gdec); tree = cKDTree(np.c_[gx, gy])
out = []
for f in sorted(glob.glob(H + 'det_ABC/*.parquet')):
    d = pq.read_table(f, columns=['ra_psf', 'dec_psf', 'psf_flux', 'psf_flux_err', 'edge_px', 'filter', 'visit']).to_pandas()
    d = d[(d.psf_flux / d.psf_flux_err > 30) & (d.edge_px >= 20)]
    if not len(d): continue
    x, y = tanplane(d.ra_psf.values, d.dec_psf.values)
    dist, j = tree.query(np.c_[x, y], distance_upper_bound=0.1)
    k = np.isfinite(dist)
    if not k.any(): continue
    jj = j[k]
    out.append(pd.DataFrame({'gi': jj, 'ex': str(d.visit.values[0])[:2], 'filter': d['filter'].values[k],
                             'dE': (x[k] - gx[jj]) * 1000, 'dN': (y[k] - gy[jj]) * 1000}))
R = pd.concat(out, ignore_index=True)
R['ix'] = np.floor(gx[R.gi] / CELL).astype(int); R['iy'] = np.floor(gy[R.gi] / CELL).astype(int)
R.to_parquet(H + 'diag/raw_minus_gaia_detections.parquet')
print(len(R), 'raw detections matched to', R.gi.nunique(), 'Gaia stars')
print('whole field, raw detections minus Gaia (median mas):')
print(R.groupby(['ex', 'filter'])[['dE', 'dN']].median().round(2).join(R.groupby(['ex', 'filter']).size().rename('n')).to_string())
