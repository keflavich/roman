"""Neighbour sidecar for the v4 catalog (python -I gccat_neighbours.py v4).

1. Reads the FLAGGED detections (any of psf/warning/image/image2 flags != 0) of every romancal 1.2.0 L4 catalog
   used for v4 (the files with an ok extract in gccat/det_ABC), brighter than 19 mag (segment or PSF flux),
   inside the footprint + 5". Positions: segment centroid (the PSF fit is unreliable for these).
2. Groups them into objects (friends-of-friends, 0.15" link); per object: mean position, per-band brightest
   segment mag and median PSF mag, OR of the flags, n detections, and `sat_like` (psf_flags bit 1 = masked pixels
   in the PSF fit, typical of a saturated core, in >= half the detections).
   Objects within 0.10" of a v4 object are the same star (in_v4); the rest are added to the neighbour pool.
3. For every v4 object: the nearest other pool entry within 0.5" and the brightest one within 0.5".
Outputs (gccat/out/): roman1054_gc_neighbours_<V>.parquet, roman1054_gc_flagged_bright_sources_<V>.parquet
"""
import os, sys, pickle, time, numpy as np, pandas as pd, pyarrow.parquet as pq, pyarrow.fs as pafs
from concurrent.futures import ThreadPoolExecutor
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
sys.path.insert(0, '/home/adam-g-ginsburg/gc1054')
from gccat_merge import tanplane, untan
from shapely import contains_xy
V = sys.argv[1]; H = '/home/adam-g-ginsburg/gc1054/gccat/'
BANDS = ['f062', 'f087', 'f106', 'f129', 'f146', 'f158', 'f184', 'f213']
fs = pafs.S3FileSystem(anonymous=True, region='us-east-1')
foot = pickle.load(open(H + 'jwstgc_ABC_footprint.pkl', 'rb')).buffer(5 / 3600)
names = [n.strip() for n in open(H + 'inputs_ABC.txt')]
names = [n for n in names if os.path.exists(H + 'det_ABC/' + n.replace('_cat.parquet', '.parquet'))]
COLS = ['ra_centroid', 'dec_centroid', 'psf_flux', 'segment_flux', 'psf_flags', 'warning_flags', 'image_flags', 'image_flags2']

def one(n):
    t = pq.read_table('stpubdata/roman/public/1054/L4/' + n, filesystem=fs, columns=COLS).to_pandas()
    f = (t.psf_flags != 0) | (t.warning_flags != 0) | (t.image_flags != 0) | (t.image_flags2 != 0)
    with np.errstate(all='ignore'):
        ms = 31.4 - 2.5 * np.log10(t.segment_flux.where(t.segment_flux > 0)); mp = 31.4 - 2.5 * np.log10(t.psf_flux.where(t.psf_flux > 0))
    k = f & ((ms < 19) | (mp < 19)) & np.isfinite(t.ra_centroid)
    t = t[k].copy(); t['mag_seg'] = ms[k]; t['mag_psf'] = mp[k]
    t = t[contains_xy(foot, t.ra_centroid.values, t.dec_centroid.values)]
    b = n.split('_'); t['band'] = b[4]; t['visit'] = b[2][1:]
    return t.drop(columns=['psf_flux', 'segment_flux'])

t0 = time.time()
with ThreadPoolExecutor(8) as ex:
    F = pd.concat(list(ex.map(one, names)), ignore_index=True)
print(f'{len(names)} catalogs read in {time.time() - t0:.0f} s; {len(F)} flagged detections brighter than 19 mag', flush=True)
x, y = tanplane(F.ra_centroid.values, F.dec_centroid.values)
pairs = cKDTree(np.c_[x, y]).query_pairs(0.15, output_type='ndarray')
G = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(F), len(F)))
_, lab = connected_components(G, directed=False)
F['obj'] = lab; F['x'] = x; F['y'] = y; F['sat1'] = (F.psf_flags.values & 1) > 0
g = F.groupby('obj')
O = pd.DataFrame({'x': g.x.mean(), 'y': g.y.mean(), 'n_det': g.size(), 'sat_like': g.sat1.mean() >= 0.5,
                  'psf_flags_or': g.psf_flags.agg(np.bitwise_or.reduce), 'warning_flags_or': g.warning_flags.agg(np.bitwise_or.reduce),
                  'image_flags_or': g.image_flags.agg(np.bitwise_or.reduce)})
for b in BANDS:
    s = F[F.band == b].groupby('obj')
    O[f'{b}_mag_seg_min'] = s.mag_seg.min().astype('f4'); O[f'{b}_mag_psf_med'] = s.mag_psf.median().astype('f4'); O[f'{b}_n'] = s.size()
    O[f'{b}_n'] = O[f'{b}_n'].fillna(0).astype('i2')
O = O.reset_index(drop=True)
print(f'{len(O)} flagged objects; sat_like {O.sat_like.sum()}', flush=True)
# v4
C = pq.read_table(H + f'out/roman1054_gc_jwstgc_bandmerged_{V}.parquet', columns=['id', 'ra', 'dec', 'f184_mag', 'f213_mag']).to_pandas()
cx, cy = tanplane(C.ra.values, C.dec.values)
d, j = cKDTree(np.c_[cx, cy]).query(np.c_[O.x.values, O.y.values], distance_upper_bound=0.10)
O['in_v4'] = np.isfinite(d); O['v4_id'] = np.where(O.in_v4, C.id.values[np.minimum(j, len(C) - 1)], -1)
O['ra'], O['dec'] = untan(O.x.values, O.y.values)
# best brightness estimate for the flagged object: brightest of segment / PSF per band
def best(b): return np.fmin(O[f'{b}_mag_seg_min'].values, O[f'{b}_mag_psf_med'].values)
O['f184_mag_est'] = best('f184').astype('f4'); O['f213_mag_est'] = best('f213').astype('f4')
O.insert(0, 'flag_id', np.arange(len(O), dtype=np.int64))
# neighbour pool: all v4 objects + flagged objects not in v4
P_x = np.r_[cx, O.x.values[~O.in_v4]]; P_y = np.r_[cy, O.y.values[~O.in_v4]]
nv = len(C); fo = O[~O.in_v4].reset_index(drop=True)
# for v4 objects that ARE a flagged object, carry the flagged brightness too (their v4 mag can be biased faint)
v4flag184 = pd.Series(O.f184_mag_est.values[O.in_v4], index=O.v4_id.values[O.in_v4]).groupby(level=0).min()
v4flag213 = pd.Series(O.f213_mag_est.values[O.in_v4], index=O.v4_id.values[O.in_v4]).groupby(level=0).min()
v4sat = pd.Series(O.sat_like.values[O.in_v4], index=O.v4_id.values[O.in_v4]).groupby(level=0).max()
idpos = pd.Series(np.arange(nv), index=C.id.values)
m184 = C.f184_mag.values.astype('f4').copy(); m213 = C.f213_mag.values.astype('f4').copy(); sat = np.zeros(nv, bool)
ii = idpos.loc[v4flag184.index].values
m184[ii] = np.fmin(m184[ii], v4flag184.values); m213[ii] = np.fmin(m213[ii], v4flag213.values); sat[ii] = v4sat.values
P_m184 = np.r_[m184, fo.f184_mag_est.values]; P_m213 = np.r_[m213, fo.f213_mag_est.values]; P_sat = np.r_[sat, fo.sat_like.values]
P_inv4 = np.r_[np.ones(nv, bool), np.zeros(len(fo), bool)]; P_id = np.r_[C.id.values, fo.flag_id.values]
tree = cKDTree(np.c_[P_x, P_y])
K = 8
out = {k: [] for k in ['sep', 'pi']}
dd, jj = tree.query(np.c_[cx, cy], k=K + 1, distance_upper_bound=0.5)
dd = dd[:, 1:]; jj = jj[:, 1:]          # drop self (each v4 object is in the pool at distance 0)
valid = np.isfinite(dd)
own184 = C.f184_mag.values; own213 = C.f213_mag.values
def col(arr, fill):
    a = np.full(jj.shape, fill, dtype=np.asarray(arr).dtype if np.asarray(arr).dtype != bool else bool)
    a[valid] = np.asarray(arr)[jj[valid]]; return a
N184 = col(P_m184, np.nan); N213 = col(P_m213, np.nan); NS = col(P_sat, False)
with np.errstate(invalid='ignore'):
    br = np.where(np.isfinite(N184) & np.isfinite(own184)[:, None], N184 < own184[:, None],
                 np.where(np.isfinite(N213) & np.isfinite(own213)[:, None], N213 < own213[:, None], NS)) & valid
# nearest
n0 = valid[:, 0]
R = pd.DataFrame({'id': C.id.values,
                  'nb_sep_arcsec': np.where(n0, dd[:, 0] , np.nan).astype('f4'),
                  'nb_in_v4': np.where(n0, P_inv4[np.where(n0, jj[:, 0], 0)], False),
                  'nb_v4_id': np.where(n0 & P_inv4[np.where(n0, jj[:, 0], 0)], P_id[np.where(n0, jj[:, 0], 0)], -1),
                  'nb_flag_id': np.where(n0 & ~P_inv4[np.where(n0, jj[:, 0], 0)], P_id[np.where(n0, jj[:, 0], 0)], -1),
                  'nb_f184_mag': N184[:, 0], 'nb_f213_mag': N213[:, 0], 'nb_saturated': NS[:, 0], 'nb_brighter': br[:, 0]})
# brightest neighbour within 0.5" (by F184, else F213, saturated counts as brightest)
key = np.where(NS, -99.0, np.where(np.isfinite(N184), N184, np.where(np.isfinite(N213), N213 + 0.5, 99.0)))
key = np.where(valid, key, np.inf); kb = np.argmin(key, axis=1); rows = np.arange(len(C)); vb = valid[rows, kb]
R['bright_nb_sep_arcsec'] = np.where(vb, dd[rows, kb], np.nan).astype('f4')
R['bright_nb_f184_mag'] = np.where(vb, N184[rows, kb], np.nan).astype('f4'); R['bright_nb_f213_mag'] = np.where(vb, N213[rows, kb], np.nan).astype('f4')
R['bright_nb_saturated'] = vb & NS[rows, kb]; R['bright_nb_brighter'] = vb & br[rows, kb]
R['bright_nb_in_v4'] = vb & P_inv4[np.where(vb, jj[rows, kb], 0)]
R['n_brighter_within_0p4'] = (br & (dd < 0.4)).sum(1).astype('i2')
R['self_flagged_mag_f184'] = pd.Series(m184, index=C.id.values).where(pd.Series(np.isin(C.id.values, v4flag184.index), index=C.id.values)).values.astype('f4')
os.makedirs(H + 'out', exist_ok=True)
R.to_parquet(H + f'out/roman1054_gc_neighbours_{V}.parquet', compression='zstd', index=False)
B = O[(O.f184_mag_est < 17) | (O.f213_mag_est < 17) | O.sat_like].drop(columns=['x', 'y'])
B.to_parquet(H + f'out/roman1054_gc_flagged_bright_sources_{V}.parquet', compression='zstd', index=False)
print(f'wrote neighbours ({len(R)} rows; with a neighbour within 0.5": {n0.sum()}; nearest is brighter: {R.nb_brighter.sum()}; '
      f'nearest not in v4: {(n0 & ~R.nb_in_v4).sum()}) and flagged bright sources ({len(B)} rows, sat_like {B.sat_like.sum()}, in_v4 {B.in_v4.sum()}) '
      f'in {time.time() - t0:.0f} s', flush=True)
