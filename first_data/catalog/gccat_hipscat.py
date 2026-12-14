"""Write the v4 catalog as a HiPS catalog (progressive catalog) for Aladin Lite.

usage: python -I gccat_hipscat.py [V] [OUTDIR]    (defaults: v4, ~/gc1054/gccat/hips_<V>)

Selection: the clean astrometric stars (~confused & pos_from_astro_bands & n_astro >= 3), about 2.3 M.
Sources are ranked by brightness (F213 mag, else F184, F158, F129; a band is skipped where its flux scatter is > 50%). Each HEALPix tile keeps its brightest
not-yet-placed sources:
  order 1 and 2: Norder1/Allsky.tsv and Norder2/Allsky.tsv (Aladin Lite always draws these)
  order 3 .. 11: up to CAP sources per tile
  order 12 (hips_order): all remaining sources
Aladin Lite draws every order from 1 up to the view's order, so zooming in fills in fainter stars; at the
deepest zoom (FoV below about 1') every selected source is shown.
Format, as read by Aladin Lite 3.x ProgressiveCat: properties; Metadata.xml (VOTable FIELDs, RA/Dec found
by UCD pos.eq.ra / pos.eq.dec); tiles Norder<o>/Dir<10000*floor(n/10000)>/Npix<n>.tsv, whose first two
lines (column names, a comment) are skipped by the reader.
"""
import os, sys, time, shutil, numpy as np, pandas as pd, pyarrow.parquet as pq
from astropy_healpix import HEALPix
import astropy.units as u

V = sys.argv[1] if len(sys.argv) > 1 else 'v4'
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.expanduser(f'~/gc1054/gccat/hips_{V}')
SRC = os.path.expanduser(f'~/gc1054/gccat/out/roman1054_gc_jwstgc_bandmerged_{V}.parquet')
MAXO, CAP, CAP_ALLSKY = 12, 500, 300
BANDS = ['f213', 'f184', 'f158', 'f129']
COLS = [('id', 'long', None, 'meta.id;meta.main', '{:d}'),
        ('ra', 'double', 'deg', 'pos.eq.ra;meta.main', '{:.8f}'),
        ('dec', 'double', 'deg', 'pos.eq.dec;meta.main', '{:.8f}'),
        ('f213_mag', 'float', 'mag', 'phot.mag;em.IR.K', '{:.3f}'),
        ('f184_mag', 'float', 'mag', 'phot.mag;em.IR', '{:.3f}'),
        ('f158_mag', 'float', 'mag', 'phot.mag;em.IR.H', '{:.3f}'),
        ('f129_mag', 'float', 'mag', 'phot.mag;em.IR.J', '{:.3f}'),
        ('ra_err_mas', 'float', 'mas', 'stat.error;pos.eq.ra', '{:.2f}'),
        ('dec_err_mas', 'float', 'mas', 'stat.error;pos.eq.dec', '{:.2f}'),
        ('n_astro', 'int', None, 'meta.number', '{:d}'),
        ('min_nn_dist_arcsec', 'float', 'arcsec', 'pos.angDistance', '{:.3f}')]

t0 = time.time()
need = (['id', 'ra', 'dec', 'confused', 'pos_from_astro_bands', 'n_astro', 'ra_err_mas', 'dec_err_mas', 'min_nn_dist_arcsec']
        + [f'{b}_mag' for b in BANDS] + [f'{b}_{k}' for b in BANDS for k in ('flux', 'flux_std')])
C = pq.read_table(SRC, columns=need).to_pandas()
C = C[~C.confused & C.pos_from_astro_bands & (C.n_astro >= 3)].reset_index(drop=True)
# rank by the first band whose mean is trustworthy (a handful of objects have one wild detection: scatter > 50%)
good = lambda b: C[f'{b}_mag'].where(~(C[f'{b}_flux_std'] / C[f'{b}_flux'] > 0.5))
rank = good(BANDS[0])
for b in BANDS[1:]:
    rank = rank.fillna(good(b))
C['rank'] = rank.fillna(99.0)
C = C.sort_values('rank', kind='stable').reset_index(drop=True)
hp = HEALPix(nside=2 ** MAXO, order='nested', frame='icrs')
pix = hp.lonlat_to_healpix(C.ra.values * u.deg, C.dec.values * u.deg).astype(np.int64)
print(f'{len(C)} clean sources from {SRC}', flush=True)

def fmt(df):
    out = []
    for name, _, _, _, f in COLS:
        v = df[name].values
        if f.endswith('d}'):
            out.append(pd.Series(v.astype(np.int64)).astype(str).values)
        else:
            s = np.array([f.format(x) if np.isfinite(x) else '' for x in v], dtype=object)
            out.append(s)
    return ['\t'.join(r) for r in zip(*out)]

HEAD = '\t'.join(c[0] for c in COLS)
def write(path, df, note):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        f.write(HEAD + '\n# ' + note + '\n')
        if len(df):
            f.write('\n'.join(fmt(df)) + '\n')

if os.path.isdir(OUT):
    shutil.rmtree(OUT)
os.makedirs(OUT)
order_of = np.full(len(C), -1, np.int8)
for o in range(1, MAXO + 1):
    free = np.flatnonzero(order_of < 0)
    if not len(free):
        break
    tile = pix[free] >> (2 * (MAXO - o))
    if o == MAXO:
        take = free
    else:
        cap = CAP_ALLSKY if o <= 2 else CAP
        k = pd.Series(tile).groupby(tile).cumcount().values   # rank within tile (rows are sorted bright first)
        take = free[k < cap]
    order_of[take] = o
    sub = C.iloc[take]
    if o <= 2:
        write(f'{OUT}/Norder{o}/Allsky.tsv', sub, f'order {o}: {len(sub)} sources')
    else:
        tt = pix[take] >> (2 * (MAXO - o))
        for n, idx in pd.Series(np.arange(len(take))).groupby(tt):
            write(f'{OUT}/Norder{o}/Dir{(n // 10000) * 10000}/Npix{n}.tsv', sub.iloc[idx.values], f'order {o} tile {n}')
    print(f'order {o}: {len(take)} sources in {len(np.unique(pix[take] >> (2 * (MAXO - o))))} tiles ({time.time() - t0:.0f} s)', flush=True)

fields = '\n'.join(f'<FIELD name="{n}" datatype="{d}"' + (f' unit="{un}"' if un else '') + f' ucd="{ucd}"/>' for n, d, un, ucd, _ in COLS)
open(f'{OUT}/Metadata.xml', 'w').write(f'''<?xml version="1.0" encoding="UTF-8"?>
<VOTABLE version="1.4">
<RESOURCE>
<TABLE name="roman1054_gc_{V}">
<DESCRIPTION>Roman program 1054 band-merged catalog {V}, clean astrometric stars</DESCRIPTION>
{fields}
<DATA><TABLEDATA></TABLEDATA></DATA>
</TABLE>
</RESOURCE>
</VOTABLE>
''')
ra0, de0 = float(np.median(C.ra)), float(np.median(C.dec))
open(f'{OUT}/properties', 'w').write(f'''creator_did = ivo://LOCAL/C/roman1054_gc_{V}
obs_title = Roman 1054 GC catalog {V} (clean astrometric stars)
dataproduct_type = catalog
hips_version = 1.4
hips_frame = equatorial
hips_order = {MAXO}
hips_order_min = 1
hips_tile_format = tsv
hips_cat_nrows = {len(C)}
hips_initial_ra = {ra0:.5f}
hips_initial_dec = {de0:.5f}
hips_initial_fov = 1.0
hips_release_date = {time.strftime('%Y-%m-%dT%H:%MZ', time.gmtime())}
''')
n_tiles = sum(len(f) for _, _, f in os.walk(OUT))
print(f'wrote {OUT}: {n_tiles} files, {len(C)} sources, max per order-12 tile '
      f'{np.bincount(pd.factorize(pix[order_of == MAXO])[0]).max() if (order_of == MAXO).any() else 0} ({time.time() - t0:.0f} s)', flush=True)
