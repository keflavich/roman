"""Coverage products for the Roman band-merged catalog.
1. skycell table: one row per (skycell, filter, execution) with number of input catalogs, detections passing the
   loose cuts inside the footprint, and how many catalogs the block adjustment used/dropped.
2. coverage image (FITS, 6"/pixel TAN): per band, number of catalog objects measured in that band, and an
   'observed' mask (any input catalog footprint, cut or not) so 'no stars' and 'stars cut' can be told apart.
Usage: python gccat_coverage.py <version>   (env GCCAT_FOOTPRINT, GCCAT_DET)"""
import os, sys, glob, pickle
import numpy as np, pandas as pd, pyarrow.parquet as pq
from astropy.io import fits
from astropy.wcs import WCS
from shapely import contains_xy
from shapely.geometry import Polygon

H = os.path.expanduser('~/gc1054/gccat'); V = sys.argv[1]
FOOT = os.environ.get('GCCAT_FOOTPRINT', 'jwstgc_footprint.pkl'); DET = os.environ.get('GCCAT_DET', 'det')
foot = pickle.load(open(os.path.join(H, FOOT), 'rb'))
# 1. skycell table
rows = []
for f in glob.glob(os.path.join(H, DET, '*.parquet')):
    b = os.path.basename(f).replace('.parquet', '').split('_')
    n = pq.ParquetFile(f).metadata.num_rows
    rows.append(dict(skycell=b[3], filter=b[4], execution=b[2][1:3], visit=b[2][1:], n_det_loose=n))
skip = [os.path.basename(f).split('_') for f in glob.glob(os.path.join(H, DET, '*.skip'))]
S = pd.DataFrame(rows)
CT = pd.read_csv(os.path.join(H, 'out', f'roman1054_gc_catalog_corrections_{V}.csv'), dtype={'execution': str, 'visit': str})
CT['used'] = CT['used'].astype(str).str.lower() == 'true'
u = CT.groupby(['skycell', 'filter', 'execution']).agg(n_cat_aligned=('used', 'sum'), n_cat_dropped=('used', lambda v: (~v).sum()))
T = S.groupby(['skycell', 'filter', 'execution']).agg(n_input_catalogs=('visit', 'size'), n_det_loose=('n_det_loose', 'sum')).join(u, how='left').fillna(0).reset_index()
T['n_cat_with_no_detections_in_footprint'] = T.n_input_catalogs - T.n_cat_aligned - T.n_cat_dropped
T.to_csv(os.path.join(H, 'out', f'roman1054_gc_skycell_coverage_{V}.csv'), index=False)
print('skycell rows', len(T), 'skycells', T.skycell.nunique())
# 2. coverage image
x0, y0, x1, y1 = foot.bounds; ra0, de0 = (x0 + x1) / 2, (y0 + y1) / 2; pix = 6 / 3600
w = WCS(naxis=2); w.wcs.ctype = ['RA---TAN', 'DEC--TAN']; w.wcs.crval = [ra0, de0]; w.wcs.cdelt = [-pix, pix]
nx = int((x1 - x0) * np.cos(np.radians(de0)) / pix) + 20; ny = int((y1 - y0) / pix) + 20
w.wcs.crpix = [nx / 2, ny / 2]
C = pq.read_table(os.path.join(H, 'out', f'roman1054_gc_jwstgc_bandmerged_{V}.parquet')).to_pandas()
px, py = w.world_to_pixel_values(C.ra.values, C.dec.values); ix = np.round(px).astype(int); iy = np.round(py).astype(int)
hdus = [fits.PrimaryHDU(header=w.to_header())]
yy, xx = np.mgrid[0:ny, 0:nx]; rr, dd = w.pixel_to_world_values(xx, yy)
infoot = contains_xy(foot, rr, dd)
hdus.append(fits.ImageHDU(infoot.astype(np.uint8), header=w.to_header(), name='FOOTPRINT'))
hdus.append(fits.ImageHDU(np.bincount(iy * nx + ix, minlength=nx * ny).reshape(ny, nx).astype(np.int32), header=w.to_header(), name='N_ALL'))
for b in ['f062', 'f087', 'f106', 'f129', 'f146', 'f158', 'f184', 'f213']:
    s = C[f'{b}_n'].values > 0
    hdus.append(fits.ImageHDU(np.bincount(iy[s] * nx + ix[s], minlength=nx * ny).reshape(ny, nx).astype(np.int32), header=w.to_header(), name=f'N_{b.upper()}'))
# observed mask per band: union of input catalog sky-cell footprints (from their detections' convex hull is too
# optimistic in empty areas; use detections passing the LOOSE cuts at 6" resolution, which marks area that was
# imaged and catalogued, before the strict cuts)
for b in ['f062', 'f087', 'f106', 'f129', 'f146', 'f158', 'f184', 'f213']:
    m = np.zeros(ny * nx, np.int32)
    for f in glob.glob(os.path.join(H, DET, f'*_{b}.parquet')):
        d = pq.read_table(f, columns=['ra_psf', 'dec_psf']).to_pandas()
        if not len(d): continue
        qx, qy = w.world_to_pixel_values(d.ra_psf.values, d.dec_psf.values)
        k = np.round(qy).astype(int) * nx + np.round(qx).astype(int); k = k[(k >= 0) & (k < nx * ny)]
        m[np.unique(k)] += 1
    hdus.append(fits.ImageHDU(m.reshape(ny, nx), header=w.to_header(), name=f'NCAT_LOOSE_{b.upper()}'))
hl = fits.HDUList(hdus)
hl[0].header['COMMENT'] = 'N_<band>: objects in the merged catalog measured in that band, per 6" pixel.'
hl[0].header['COMMENT'] = 'NCAT_LOOSE_<band>: input catalogs with >=1 loose-cut detection in the pixel (imaged + catalogued).'
hl[0].header['COMMENT'] = 'NCAT_LOOSE>0 with N=0 -> stars present but removed by strict cuts or matching; both 0 -> not covered.'
hl.writeto(os.path.join(H, 'out', f'roman1054_gc_coverage_{V}.fits'), overwrite=True)
print('coverage image', nx, ny)
