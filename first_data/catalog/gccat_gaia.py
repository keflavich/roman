"""External check of the Roman band-merged catalog against Gaia DR3 propagated to the Roman epoch.
Gaia is NOT used in building the catalog (beyond the pipeline's own per-SCA tweakreg ties); this is a check.
Usage: python gccat_gaia.py <catalog.parquet>   (env GCCAT_FOOTPRINT selects the footprint pickle)
Writes <catalog>_gaia_check.txt and gaia_match_<catalog>.parquet in the same directory."""
import os, sys, pickle, io
import numpy as np, pandas as pd, pyarrow.parquet as pq
from scipy.spatial import cKDTree
from shapely import contains_xy

HOME = os.path.expanduser('~/gc1054/gccat')
cat = sys.argv[1]
FOOTPRINT = os.environ.get('GCCAT_FOOTPRINT', 'jwstgc_footprint.pkl')
foot = pickle.load(open(os.path.join(HOME, FOOTPRINT), 'rb'))
gpath = os.path.join(HOME, 'gaiadr3_' + FOOTPRINT.replace('.pkl', '.parquet'))
buf = io.StringIO()
def P(*a):
    print(*a, flush=True); print(*a, file=buf)

if not os.path.exists(gpath):
    import pyvo as vo, warnings
    warnings.simplefilter('ignore')   # pyvo's 'truncated' warning is spurious here: COUNT(*) equals rows returned
    tap = vo.dal.TAPService('https://mast.stsci.edu/vo-tap/api/v0.1/gaiadr3/')
    x0, y0, x1, y1 = foot.bounds
    cols = ('source_id, ra, dec, ra_error, dec_error, pmra, pmdec, pmra_error, pmdec_error, parallax, '
            'phot_g_mean_mag, phot_bp_mean_mag, phot_rp_mean_mag, ruwe, astrometric_params_solved, '
            'ipd_frac_multi_peak, duplicated_source')
    parts = []
    for d in np.arange(y0 - 0.01, y1 + 0.01, 0.02):
        q = (f'SELECT {cols} FROM dbo.gaia_source WHERE ra BETWEEN {x0-0.01} AND {x1+0.01} '
             f'AND dec BETWEEN {d} AND {d + 0.02}')
        parts.append(tap.run_async(q, maxrec=500_000).to_table().to_pandas())
    G = pd.concat(parts).drop_duplicates('source_id'); G.to_parquet(gpath)
G = pd.read_parquet(gpath)
G = G[contains_xy(foot, G.ra.values, G.dec.values)]
R = pq.read_table(cat).to_pandas()
ep = 2000 + (np.nanmedian(R.mjd_mean) - 51544.5) / 365.25; dt = ep - 2016.0
P(f'catalog {os.path.basename(cat)}: {len(R)} objects; Roman median epoch {ep:.3f}; Gaia DR3 in footprint {len(G)}')
G = G[np.isfinite(G.pmra) & np.isfinite(G.pmdec) & (G.ruwe < 1.4) & (~G.duplicated_source) & (G.ipd_frac_multi_peak <= 2)].copy()
cosd = np.cos(np.radians(G.dec))
G['ra_e'] = G.ra + G.pmra * dt / 3.6e6 / cosd; G['dec_e'] = G.dec + G.pmdec * dt / 3.6e6
G['err_e'] = np.sqrt((G.ra_error**2 + (G.pmra_error * dt)**2 + G.dec_error**2 + (G.pmdec_error * dt)**2) / 2)
P(f'Gaia used: 5/6-parameter solutions, RUWE<1.4, not duplicated, ipd_frac_multi_peak<=2: {len(G)}; propagated by {dt:.3f} yr')
d0 = np.radians(-28.8)
def xy(ra, dec): return np.c_[(ra - 266.37) * np.cos(d0) * 3600, (dec + 28.8) * 3600]
t = cKDTree(xy(R.ra.values, R.dec.values))
dist, j = t.query(xy(G.ra_e.values, G.dec_e.values), distance_upper_bound=0.15)
m = np.isfinite(dist)
d2, _ = t.query(xy(G.ra_e.values[m], G.dec_e.values[m]), k=2)
mm = np.where(m)[0][d2[:, 1] > 0.3]                      # isolated: no 2nd Roman object within 0.3"
g = G.iloc[mm].reset_index(drop=True); r = R.iloc[j[mm]].reset_index(drop=True)
# parallax: Roman observes from Sun-Earth L2 (~1.01 x Earth's barycentric position). Apply the annual-parallax
# displacement for each star at its Roman mean epoch (Gaia DR3 positions are barycentric).
from astropy.time import Time
from astropy.coordinates import get_body_barycentric
pos = get_body_barycentric('earth', Time(r.mjd_mean.values.astype(float), format='mjd', scale='tdb'))
X, Y, Z = (pos.x.to_value('AU') * 1.01, pos.y.to_value('AU') * 1.01, pos.z.to_value('AU') * 1.01)
al, de_ = np.radians(g.ra_e.values), np.radians(g.dec_e.values)
plx = np.where(np.isfinite(g.parallax.values), g.parallax.values, 0.0)
d_ra = plx * (X * np.sin(al) - Y * np.cos(al))                                     # mas, along RA*cos(dec)
d_de = plx * (X * np.cos(al) * np.sin(de_) + Y * np.sin(al) * np.sin(de_) - Z * np.cos(de_))
g['ra_e'] = g.ra_e + d_ra / 3.6e6 / np.cos(de_); g['dec_e'] = g.dec_e + d_de / 3.6e6
P(f'parallax displacement applied (observer = 1.01 x Earth barycentric): median |shift| {np.median(np.hypot(d_ra, d_de)):.2f} mas, '
  f'p90 {np.percentile(np.hypot(d_ra, d_de), 90):.2f} mas')
good = (~r.confused.values) & (r.n_astro.values >= 3)
cg = np.cos(np.radians(g.dec_e.values))
def offs(ra, dec): return (ra - g.ra_e.values) * cg * 3.6e6, (dec - g.dec_e.values) * 3.6e6
dra, ddec = offs(r.ra.values, r.dec.values)
P(f'isolated matches within 0.15": {len(mm)}; with n_astro>=3 and not confused: {good.sum()}')
def rob(v): v = v[np.isfinite(v)]; return (np.median(v), 1.4826 * np.median(np.abs(v - np.median(v))), len(v)) if len(v) else (np.nan, np.nan, 0)
def line(lbl, s, a=dra, b=ddec):
    (ma, sa, n), (mb, sb, _) = rob(a[s]), rob(b[s])
    if n < 10: return
    P(f'  {lbl:28s} N={n:6d}  dRA {ma:+6.2f} +- {sa/np.sqrt(n):4.2f} (rob.sig {sa:5.2f})   dDec {mb:+6.2f} +- {sb/np.sqrt(n):4.2f} (rob.sig {sb:5.2f}) mas'
      f'   [Gaia err {np.median(g.err_e.values[s]):4.2f}, Roman err {np.median(np.hypot(r.ra_err_mas.values[s], r.dec_err_mas.values[s])/np.sqrt(2)):4.2f}]')
P('Roman minus Gaia (all-band mean positions), by G magnitude:')
for lo, hi in [(10, 16), (16, 17), (17, 18), (18, 19), (19, 20), (20, 21.5)]:
    line(f'G {lo}-{hi}', good & (g.phot_g_mean_mag.values >= lo) & (g.phot_g_mean_mag.values < hi))
best = good & (g.phot_g_mean_mag.values < 19)
far = best & np.isfinite(g.parallax.values) & (g.parallax.values < 0.3) & ((g.phot_bp_mean_mag - g.phot_rp_mean_mag).values > 2.0)
P('Distant (Gaia parallax < 0.3 mas, BP-RP > 2.0, G<19; bulge/GC-like population):')
line('distant all-band', far)
a_, b_ = offs(r.ra.values + r['f213_dra_mas'].values / cg / 3.6e6, r.dec.values + r['f213_ddec_mas'].values / 3.6e6)
line('distant F213 position', far & (r['f213_n'].values > 0), a_, b_)
P('Bright subset G<19, split by Gaia BP-RP tercile:')
bprp = (g.phot_bp_mean_mag - g.phot_rp_mean_mag).values; ok = best & np.isfinite(bprp)
q1, q2 = np.percentile(bprp[ok], [33.3, 66.7])
for lbl, s in [(f'BP-RP < {q1:.2f}', ok & (bprp < q1)), (f'{q1:.2f} <= BP-RP < {q2:.2f}', ok & (bprp >= q1) & (bprp < q2)), (f'BP-RP >= {q2:.2f}', ok & (bprp >= q2))]:
    line(lbl, s)
P('G<19, per-execution positions (all-band mean + exNN offset; only stars measured in that execution):')
for ex in ['02', '03', '04', '05']:
    if f'ex{ex}_dra_mas' not in r: continue
    a, b = offs(r.ra.values + r[f'ex{ex}_dra_mas'].values / cg / 3.6e6, r.dec.values + r[f'ex{ex}_ddec_mas'].values / 3.6e6)
    line(f'execution {ex}', best & (r[f'ex{ex}_n'].values > 0), a, b)
P('G<19, per-band positions (all-band mean + band offset):')
for f in ['f062', 'f087', 'f106', 'f129', 'f146', 'f158', 'f184', 'f213']:
    a, b = offs(r.ra.values + r[f'{f}_dra_mas'].values / cg / 3.6e6, r.dec.values + r[f'{f}_ddec_mas'].values / 3.6e6)
    line(f'{f}', best & (r[f'{f}_n'].values > 0), a, b)
# spatial structure in 4' boxes
bx = np.floor((g.ra_e.values - 265.5) * np.cos(d0) * 15).astype(int); by = np.floor((g.dec_e.values + 29.5) * 15).astype(int)
T = pd.DataFrame({'bx': bx[best], 'by': by[best], 'dra': dra[best], 'ddec': ddec[best]}).groupby(['bx', 'by']).agg(
    n=('dra', 'size'), dra=('dra', 'median'), ddec=('ddec', 'median'), sra=('dra', lambda v: 1.4826 * np.median(np.abs(v - np.median(v)))))
T = T[T.n >= 20]
exp = np.median(T.sra / np.sqrt(T.n)) * 1.2533
P(f"4' boxes with >=20 G<19 stars: {len(T)}; box medians RA p10/p50/p90 {np.round(np.percentile(T.dra, [10, 50, 90]), 2)}, "
  f"Dec {np.round(np.percentile(T.ddec, [10, 50, 90]), 2)} mas; box-to-box std RA {T.dra.std():.2f}, Dec {T.ddec.std():.2f} mas "
  f"(expected from noise alone ~{exp:.2f} mas)")
base = os.path.splitext(cat)[0]
open(base + '_gaia_check.txt', 'w').write(buf.getvalue())
pd.DataFrame({'source_id': g.source_id.values, 'roman_id': r.id.values, 'G': g.phot_g_mean_mag.values, 'bp_rp': bprp,
              'dra_mas': dra, 'ddec_mas': ddec, 'good': good}).to_parquet(os.path.join(os.path.dirname(cat), 'gaia_match_' + os.path.basename(cat)))
