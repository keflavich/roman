"""Regional check of the v2 block adjustment: applied correction (v2 - raw) and v2 F213 - Gaia on a 4' grid."""
import sys, numpy as np, pandas as pd, pyarrow.parquet as pq
sys.path.insert(0, '/home/adam-g-ginsburg/gc1054')
from gccat_merge import tanplane, untan
from astropy.coordinates import SkyCoord
H = '/home/adam-g-ginsburg/gc1054/gccat/'; CELL = 240.0
T = pd.read_csv(H + 'out/roman1054_gc_catalog_corrections_v2.csv', dtype={'execution': str, 'visit': str})
rot = T.rotation_mas_per_arcmin.values / 60000; sc = T.scale_ppm.values * 1e-6; s1 = T.shear1_ppm.values * 1e-6; s2 = T.shear2_ppm.values * 1e-6
P = np.c_[T.shift_ra_mas / 1000, sc + s1, s2 - rot, T.shift_dec_mas / 1000, s2 + rot, sc - s1]
P[~T.used.values] = np.nan
C0 = np.c_[T.centre_x_arcsec.values, T.centre_y_arcsec.values]
D = pq.read_table(H + 'aligned_v2.parquet', columns=['catid', 'x', 'y', 'ex', 'fidx', 'psf_flux', 'psf_flux_err']).to_pandas()
D = D[(D.psf_flux / D.psf_flux_err) > 30]
c = D.catid.values; u = D.x.values - C0[c, 0]; v = D.y.values - C0[c, 1]; p = P[c]
D['cx'] = 1000 * (p[:, 0] + p[:, 1] * u + p[:, 2] * v); D['cy'] = 1000 * (p[:, 3] + p[:, 4] * u + p[:, 5] * v)
D['ix'] = np.floor(D.x / CELL).astype(int); D['iy'] = np.floor(D.y / CELL).astype(int)
g = D.groupby(['ix', 'iy'])
R = pd.DataFrame({'n_det': g.size(), 'corr_E': g.cx.mean(), 'corr_N': g.cy.mean()})
for e in [2, 3, 4, 5]:
    ge = D[D.ex == e].groupby(['ix', 'iy'])
    R[f'corr_E_ex{e:02d}'] = ge.cx.mean(); R[f'corr_N_ex{e:02d}'] = ge.cy.mean(); R[f'ndet_ex{e:02d}'] = ge.size()
del D
# Gaia: F213 position (F213>=15) minus Gaia, and all-band mean minus Gaia
M = pd.read_parquet(H + 'out/gaia_match_roman1054_gc_jwstgc_bandmerged_v2.parquet')
cat = pq.read_table(H + 'out/roman1054_gc_jwstgc_bandmerged_v2.parquet', columns=['id', 'ra', 'dec', 'f213_mag', 'f213_n', 'f213_dra_mas', 'f213_ddec_mas', 'ex02_n']).to_pandas().set_index('id')
r = cat.loc[M.roman_id.values]
k = M.good.values & (r.f213_n.values > 0) & (r.f213_mag.values >= 15)
x, y = tanplane(r.ra.values, r.dec.values)
G = pd.DataFrame({'ix': np.floor(x / CELL).astype(int), 'iy': np.floor(y / CELL).astype(int),
                  'gE': M.dra_mas.values + r.f213_dra_mas.values, 'gN': M.ddec_mas.values + r.f213_ddec_mas.values,
                  'mE': M.dra_mas.values, 'mN': M.ddec_mas.values})[k]
gg = G.groupby(['ix', 'iy'])
R['gaia_n'] = gg.size(); R['f213_minus_gaia_E'] = gg.gE.median(); R['f213_minus_gaia_N'] = gg.gN.median()
R['mean_minus_gaia_E'] = gg.mE.median(); R['mean_minus_gaia_N'] = gg.mN.median()
R['gaia_err_E'] = gg.gE.agg(lambda s: 1.2533 * 1.4826 * np.median(np.abs(s - s.median())) / np.sqrt(len(s)))
R = R.reset_index()
ra, dec = untan((R.ix.values + 0.5) * CELL, (R.iy.values + 0.5) * CELL)
gal = SkyCoord(ra, dec, unit='deg').galactic
R.insert(2, 'l', ((gal.l.deg + 180) % 360) - 180); R.insert(3, 'b', gal.b.deg); R.insert(4, 'ra', ra); R.insert(5, 'dec', dec)
R = R.sort_values('l'); R.to_csv(H + 'diag/regional_v2_4arcmin.csv', index=False, float_format='%.3f')
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 300)
S = R[(R.b > -0.22) & (R.b < 0.16) & (R.gaia_n >= 15)]
print(S[['l', 'b', 'n_det', 'corr_E', 'corr_N', 'corr_E_ex02', 'corr_N_ex02', 'corr_E_ex03', 'corr_N_ex03', 'corr_E_ex04', 'corr_N_ex04', 'gaia_n', 'f213_minus_gaia_E', 'f213_minus_gaia_N', 'mean_minus_gaia_E', 'mean_minus_gaia_N']].round(1).to_string(index=False))
