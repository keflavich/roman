"""Step 2 of the band-merged Roman GC catalog: cross-match per-visit detections
(from gccat_fetch.py) across visits and filters, and average them.

Method
- Strict cuts on detections (see CUTS below).
- Remove intra-visit duplicates (same visit+filter seen in two overlapping sky cells): keep the one farthest from its cell edge.
- Match in a gnomonic plane: friends-of-friends with link length R_LINK, done in 1' tiles with a margin;
  an object belongs to the tile whose core contains its mean position.
- Objects with >1 detection from the same visit+filter after dedup are 'confused' (blend or split) and flagged.
- Alignment (GCCAT_ALIGN=lsq, v4): one (dRA, dDec) shift per input catalog of an astrometric band, solved by global
  least squares (objects eliminated by Schur complement), 2 mas prior, two passes with a 5-sigma clip.
  GCCAT_ALIGN=none: raw pipeline positions (v4raw).
- Astrometry: inverse-variance mean of the detections in the astrometric bands only (GCCAT_ASTRO, default
  F129,F158,F184,F213; F146/F087/F106 have colour-dependent errors in romancal 1.2.0), per-detection
  sigma = sqrt(formal^2 + floor^2), floor fitted per filter so that bright-star repeat scatter has reduced chi2 ~ 1.
  One 3-sigma clipping pass. Objects with no astrometric-band detection fall back to all bands (pos_from_astro_bands False).
- Photometry: per filter, inverse-variance mean PSF flux (nJy) of all detections (not clipped), plus scatter; AB mags.
"""
import os, sys, glob, time, json
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from shapely import contains_xy
import pickle

HOME = os.path.expanduser('~/gc1054/gccat')
FILTERS = ['f062', 'f087', 'f106', 'f129', 'f146', 'f158', 'f184', 'f213']
R_LINK = 0.08          # arcsec, friends-of-friends link length (~0.7 native pixel)
TILE = 60.0            # arcsec
MARGIN = 1.0           # arcsec
CUTS = dict(snr_min=10.0, edge_min=20.0, extended=False)
RA0, DEC0 = 266.37, -28.73
FOOTPRINT = os.environ.get('GCCAT_FOOTPRINT', 'jwstgc_footprint.pkl')
VERSION = os.environ.get('GCCAT_VERSION', 'v1')

def tanplane(ra, dec):
    a, d = np.radians(ra), np.radians(dec); a0, d0 = np.radians(RA0), np.radians(DEC0)
    c = np.sin(d0) * np.sin(d) + np.cos(d0) * np.cos(d) * np.cos(a - a0)
    x = np.cos(d) * np.sin(a - a0) / c
    y = (np.cos(d0) * np.sin(d) - np.sin(d0) * np.cos(d) * np.cos(a - a0)) / c
    return np.degrees(x) * 3600, np.degrees(y) * 3600      # arcsec; x increases to the east

def untan(x, y):
    x, y = np.radians(x / 3600), np.radians(y / 3600); a0, d0 = np.radians(RA0), np.radians(DEC0)
    rho = np.hypot(x, y); c = np.arctan(rho)
    with np.errstate(invalid='ignore', divide='ignore'):
        dec = np.arcsin(np.cos(c) * np.sin(d0) + np.where(rho > 0, y * np.sin(c) * np.cos(d0) / rho, 0))
        ra = a0 + np.arctan2(x * np.sin(c), rho * np.cos(d0) * np.cos(c) - y * np.sin(d0) * np.sin(c))
    return np.degrees(ra) % 360, np.degrees(dec)

ASTRO_BANDS = os.environ.get('GCCAT_ASTRO', 'f129,f158,f184,f213').split(',')
CATNAMES = []          # catid -> 'visit_cell_filter'

def load():
    """Memory-lean loader: strict cuts per file, numeric columns only; visit/cell/filter as integer codes."""
    files = sorted(glob.glob(os.path.join(HOME, os.environ.get('GCCAT_DET', 'det'), '*.parquet')))
    cols = ['ra_psf', 'dec_psf', 'ra_psf_err', 'dec_psf_err', 'psf_flux', 'psf_flux_err', 'nn_distance', 'edge_px', 'is_extended', 'mjd']
    parts = []; n0 = 0; visits = {}; cells = {}
    for i, f in enumerate(files):
        b = os.path.basename(f)[:-8].split('_')               # r01054 p vVISIT CELL FILTER
        visit, cell, filt = b[2][1:], b[3], b[4]
        CATNAMES.append(f'{visit}_{cell}_{filt}')
        t = pq.read_table(f, columns=cols).to_pandas(); n0 += len(t)
        if not len(t): continue
        snr = t.psf_flux / t.psf_flux_err
        t = t[(snr >= CUTS['snr_min']) & (t.edge_px >= CUTS['edge_min']) & (~t.is_extended)].drop(columns='is_extended')
        for c in ['ra_psf_err', 'dec_psf_err', 'psf_flux', 'psf_flux_err', 'nn_distance', 'edge_px']:
            t[c] = t[c].astype(np.float32)
        t['catid'] = np.int32(i); t['vis'] = np.int32(visits.setdefault(visit, len(visits)))
        t['cellc'] = np.int32(cells.setdefault(cell, len(cells))); t['fidx'] = np.int8(FILTERS.index(filt))
        t['ex'] = np.int8(int(visit[:2])); parts.append(t)
    D = pd.concat(parts, ignore_index=True); del parts
    print(f'{len(files)} catalogs, {n0} detections, {len(D)} after strict cuts', flush=True)
    D['x'], D['y'] = tanplane(D.ra_psf.values, D.dec_psf.values)
    D.drop(columns=['ra_psf', 'dec_psf'], inplace=True)          # not needed after projection; saves memory
    D['vf'] = (D.vis.values.astype(np.int64) * 16 + D.fidx.values).astype(np.int32)
    return D

def dedupe(D):
    """intra-visit duplicates from overlapping sky cells (cells overlap ~200 px): same visit+filter, different cell."""
    cand = np.flatnonzero(D.edge_px.values < 260)
    t = cKDTree(np.c_[D.x.values[cand], D.y.values[cand]])
    p = cand[t.query_pairs(R_LINK, output_type='ndarray')]
    vf = D.vf.values; cell = D.cellc.values; edge = D.edge_px.values
    p = p[(vf[p[:, 0]] == vf[p[:, 1]]) & (cell[p[:, 0]] != cell[p[:, 1]])]
    drop = np.where(edge[p[:, 0]] < edge[p[:, 1]], p[:, 0], p[:, 1])
    keep = np.ones(len(D), bool); keep[drop] = False
    print(f'removed {(~keep).sum()} intra-visit duplicates from overlapping cells', flush=True)
    return D[keep].reset_index(drop=True)

def group(D):
    """friends-of-friends labels over the whole field, done tile by tile."""
    x, y = D.x.values, D.y.values
    lab = -np.ones(len(D), np.int64); nextlab = 0
    ix = np.floor((x - x.min()) / TILE).astype(int); iy = np.floor((y - y.min()) / TILE).astype(int)
    order = np.lexsort((iy, ix)); keys = ix[order] * 100000 + iy[order]
    bounds = np.flatnonzero(np.diff(keys)) + 1; starts = np.r_[0, bounds]; ends = np.r_[bounds, len(keys)]
    tree = cKDTree(np.c_[x, y])
    x00, y00 = x.min(), y.min()
    for s, e in zip(starts, ends):
        i0, j0 = ix[order[s]], iy[order[s]]
        xl, yl = x00 + i0 * TILE, y00 + j0 * TILE
        idx = np.array(tree.query_ball_point([xl + TILE / 2, yl + TILE / 2], r=TILE / np.sqrt(2) + MARGIN + 1))
        sel = idx[(x[idx] >= xl - MARGIN) & (x[idx] < xl + TILE + MARGIN) & (y[idx] >= yl - MARGIN) & (y[idx] < yl + TILE + MARGIN)]
        if len(sel) == 0: continue
        t = cKDTree(np.c_[x[sel], y[sel]]); p = t.query_pairs(R_LINK, output_type='ndarray')
        g = coo_matrix((np.ones(len(p)), (p[:, 0], p[:, 1])), shape=(len(sel), len(sel)))
        nc, cl = connected_components(g, directed=False)
        # group mean positions; keep groups whose mean lies in the tile core
        cnt = np.bincount(cl, minlength=nc)
        mx = np.bincount(cl, x[sel], nc) / cnt; my = np.bincount(cl, y[sel], nc) / cnt
        core = (mx >= xl) & (mx < xl + TILE) & (my >= yl) & (my < yl + TILE)
        m = core[cl]
        newlab = -np.ones(nc, np.int64); newlab[core] = np.arange(core.sum()) + nextlab; nextlab += core.sum()
        lab[sel[m]] = newlab[cl[m]]
    print(f'{nextlab} groups; {(lab < 0).sum()} detections unassigned (should be ~0)', flush=True)
    return lab

def align(D, lab, niter=3, snr_ref=50.0, nmin_shift=30, nmin_affine=200):
    """Block adjustment: per input catalog (visit+cell+filter) a linear transform onto the consensus positions.
    Consensus = per-object median of S/N>snr_ref detections (>=3 detections).
    Gauge: after each iteration the star-count-weighted mean shift, mean rotation and mean scale change over all
    catalogs are removed, so the absolute frame (position, orientation, scale) stays the average of the per-visit
    pipeline Gaia ties. Catalogs with < nmin_shift reference stars are dropped (not corrected, not used)."""
    cat = D.catid.values; names = CATNAMES
    x = D.x.values.copy(); y = D.y.values.copy()
    snr = (D.psf_flux / D.psf_flux_err).values
    ncat = len(names); total = {c: np.zeros(6) for c in range(ncat)}     # accumulated [dx, a, b, dy, c, d] (about catalog centre)
    centre = {}; nref = np.zeros(ncat, int); rms = np.full(ncat, np.nan); keep_cat = np.zeros(ncat, bool)
    for it in range(niter):
        b = snr > snr_ref
        df = pd.DataFrame({'lab': lab[b], 'x': x[b], 'y': y[b]})
        g = df.groupby('lab'); ref = g[['x', 'y']].median(); n = g.size(); ref = ref[n >= 3]
        m = b & np.isin(lab, ref.index.values)
        rx = ref.x.reindex(lab[m]).values; ry = ref.y.reindex(lab[m]).values
        cm = cat[m]; xm = x[m]; ym = y[m]
        order = np.argsort(cm, kind='stable'); cs = cm[order]
        starts = np.r_[0, np.flatnonzero(np.diff(cs)) + 1] if len(cs) else np.array([], int); ends = np.r_[starts[1:], len(cs)]
        corr = {}
        keep_cat[:] = False
        for s0, e0 in zip(starts, ends):
            k = order[s0:e0]; c = cs[s0]; nk = len(k); nref[c] = nk
            if nk < nmin_shift: continue
            keep_cat[c] = True
            u, v = xm[k], ym[k]; du = rx[k] - u; dv = ry[k] - v
            if c not in centre: centre[c] = (np.median(u), np.median(v))
            u0, v0 = centre[c]
            A = np.c_[np.ones(nk), u - u0, v - v0]
            w = np.ones(nk, bool)
            if nk >= nmin_affine:
                for _ in range(3):
                    px = np.linalg.lstsq(A[w], du[w], rcond=None)[0]; py = np.linalg.lstsq(A[w], dv[w], rcond=None)[0]
                    r = np.hypot(du - A @ px, dv - A @ py); sig = 1.4826 * np.median(r[w]) + 1e-9; w = r < 4 * sig
            else:
                px = np.array([np.median(du), 0, 0]); py = np.array([np.median(dv), 0, 0])
                r = np.hypot(du - px[0], dv - py[0])
            rms[c] = np.sqrt(np.mean(r[w]**2)) * 1000 / np.sqrt(2)          # per-axis rms after the fit, mas
            corr[c] = (px, py, nk)
        # gauge: remove weighted mean shift, rotation, scale (and the two shear terms) over all catalogs
        W = np.array([v[2] for v in corr.values()], float); P = np.array([np.r_[v[0], v[1]] for v in corr.values()])
        mean = (W[:, None] * P).sum(0) / W.sum()      # [dx, dxx, dxy, dy, dyx, dyy]
        for c in corr:
            px, py, nk = corr[c]; px = px - mean[:3]; py = py - mean[3:]; corr[c] = (px, py, nk)
        sh = []
        for c, (px, py, nk) in corr.items():
            sel = cat == c; u0, v0 = centre[c]
            A = np.c_[np.ones(sel.sum()), x[sel] - u0, y[sel] - v0]
            x[sel] += A @ px; y[sel] += A @ py
            total[c] += np.r_[px, py]; sh.append(np.hypot(px[0], py[0]) * 1000)
        print(f'align iter {it}: {len(corr)} catalogs corrected, {ncat - len(corr)} dropped (<{nmin_shift} ref stars); '
              f'shift median {np.median(sh):.2f} p90 {np.percentile(sh, 90):.2f} max {np.max(sh):.2f} mas; '
              f'gauge removed: shift ({mean[0]*1000:+.3f},{mean[3]*1000:+.3f}) mas, '
              f'rot {0.5*(mean[4]-mean[2])*206265e3/206265:+.2e} rad, scale {0.5*(mean[1]+mean[5]):+.2e}', flush=True)
    # correction table
    rows = []
    for c in range(ncat):
        t = total[c]; vis, cell, filt = names[c].split('_')
        rows.append(dict(catalog=names[c], execution=vis[:2], visit=vis, skycell=cell, filter=filt, used=bool(keep_cat[c]),
                         n_ref=int(nref[c]), shift_ra_mas=t[0] * 1000, shift_dec_mas=t[3] * 1000,
                         rotation_mas_per_arcmin=0.5 * (t[4] - t[2]) * 60 * 1000, scale_ppm=0.5 * (t[1] + t[5]) * 1e6,
                         shear1_ppm=0.5 * (t[1] - t[5]) * 1e6, shear2_ppm=0.5 * (t[2] + t[4]) * 1e6,
                         rms_after_mas=rms[c], centre_x_arcsec=centre.get(c, (np.nan, np.nan))[0],
                         centre_y_arcsec=centre.get(c, (np.nan, np.nan))[1]))
    T = pd.DataFrame(rows)
    T['centre_ra'], T['centre_dec'] = untan(T.centre_x_arcsec.values, T.centre_y_arcsec.values)
    D['x'] = x; D['y'] = y; del x, y
    good = keep_cat[cat]
    if not good.all():
        D.drop(index=np.flatnonzero(~good), inplace=True); D.reset_index(drop=True, inplace=True)
    return D, T

def align_lsq(D, lab, snr_ref=50.0, nmin=30, sigma_prior_mas=2.0, sigma_det_mas=4.0):
    """v3 block adjustment: one SHIFT per input catalog, solved jointly with the object positions by sparse least squares:
         x_i + s_c(i) - X_o(i) = 0   (weight: 1/sigma_det^2, divided by the number of detections of that object in the
                                      same execution+filter, so every execution+filter counts once per object)
         s_c = 0                     (prior, sigma_prior: each catalog stays near its own pipeline Gaia tie)
       A direct global solve, so no regional drift mode: a collective shift of any set of catalogs costs prior weight.
       Two passes, the second without detections > 5 sigma from the first solution."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import lsqr
    cat = D.catid.values; names = CATNAMES; ncat = len(names)
    snr = (D.psf_flux / D.psf_flux_err).values
    isA = np.array([f in ASTRO_BANDS for f in FILTERS])
    b = (snr > snr_ref) & (lab >= 0) & isA[D.fidx.values]
    idx = np.flatnonzero(b)
    df = pd.DataFrame({'lab': lab[idx], 'grp': (D.ex.values[idx].astype(np.int16) * 16 + D.fidx.values[idx]).astype(np.int16)})
    ngrp = df.groupby('lab').grp.nunique(); ndet = df.groupby('lab').size()
    okobj = ngrp.index[(ngrp >= 2) & (ndet >= 3)]
    m = df.lab.isin(okobj).values; idx = idx[m]; df = df[m].reset_index(drop=True)
    gsize = df.groupby(['lab', 'grp']).lab.transform('size').values
    w = 1.0 / gsize
    nref = np.bincount(cat[idx], minlength=ncat)
    catA = np.array([n.split('_')[2] in ASTRO_BANDS for n in names])
    usecat = (nref >= nmin) & catA
    k = usecat[cat[idx]]; idx = idx[k]; w = w[k]; labs = df.lab.values[k]
    uo, oi = np.unique(labs, return_inverse=True); nobj = len(uo)
    nref = np.bincount(cat[idx], minlength=ncat)
    cache = os.path.join(HOME, f'align_lsq_{VERSION}.npz')
    if os.path.exists(cache):
        z = np.load(cache); T = {k: z[k] for k in z.files}; print('loaded cached shifts', cache, flush=True)
        keep = None
    else:
        T = {}
        keep = np.ones(len(idx), bool)
        for ax in ('x', 'y'):
            v = D[ax].values[idx].astype('f8')
            mean0 = np.bincount(oi, weights=v * w, minlength=nobj) / np.bincount(oi, weights=w, minlength=nobj)
            r0 = (v - mean0[oi]) * 1000.0                      # mas, relative to the initial weighted object mean
            for ps in range(2):
                kk = keep
                # eliminate the object positions exactly (Schur complement) -> ncat x ncat normal equations for the shifts
                wi = (w * kk) / sigma_det_mas**2; ci = cat[idx]
                Wo = np.bincount(oi, wi, nobj); qo = np.bincount(oi, wi * r0, nobj)
                Bm = coo_matrix((wi, (oi, ci)), shape=(nobj, ncat)).tocsr()          # sums duplicates
                Dinv = 1.0 / np.where(Wo > 0, Wo, np.inf)
                Nm = np.diag(np.bincount(ci, wi, ncat)) - (Bm.T @ Bm.multiply(Dinv[:, None]).tocsr()).toarray()
                Nm[np.diag_indices(ncat)] += 1.0 / sigma_prior_mas**2
                rhs = -(np.bincount(ci, wi * r0, ncat) - Bm.T @ (Dinv * qo))
                s = np.linalg.solve(Nm, rhs); del Bm, Nm
                X = (qo + np.bincount(oi, wi * s[ci], nobj)) * Dinv
                res = r0 + s[ci] - X[oi]; n = kk.sum()
                sig = 1.4826 * np.median(np.abs(res[kk]))
                print(f'align_lsq {ax} pass {ps}: {n} detections, {nobj} objects, {usecat.sum()} catalogs; '
                      f'resid sigma {sig:.2f} mas; shift p1/50/99 {np.percentile(s[usecat], [1, 50, 99]).round(2)} mas', flush=True)
                if ps == 0:
                    keep = keep & (np.abs(res) < 5 * sig)
            T[ax] = s; T[ax + '_rms'] = np.sqrt(np.bincount(cat[idx][keep], weights=res[keep] ** 2, minlength=ncat) / np.maximum(np.bincount(cat[idx][keep], minlength=ncat), 1)) 
        np.savez(cache, **T)
        del v, r0, res, X, wi, ci, Wo, qo, keep, mean0
    del idx, w, df, labs, oi
    import gc as _gc; _gc.collect()
    # apply to every detection of the catalog
    sx_ = np.where(usecat, T['x'] / 1000.0, 0.0); sy_ = np.where(usecat, T['y'] / 1000.0, 0.0)
    xv = D['x'].to_numpy(copy=True); yv = D['y'].to_numpy(copy=True)
    for lo in range(0, len(D), 2_000_000):         # in place, in chunks
        hi = lo + 2_000_000; cc = cat[lo:hi]
        xv[lo:hi] += sx_[cc].astype(xv.dtype); yv[lo:hi] += sy_[cc].astype(yv.dtype)
    D['x'] = xv; D['y'] = yv
    keepcat = usecat | ~catA                       # non-astrometric-band catalogs are kept, unshifted
    rows = []
    for c in range(ncat):
        vis, cell, filt = names[c].split('_')
        rows.append(dict(catalog=names[c], execution=vis[:2], visit=vis, skycell=cell, filter=filt, used=bool(keepcat[c]),
                         astrometric_band=bool(catA[c]), shifted=bool(usecat[c]),
                         n_ref=int(nref[c]), shift_ra_mas=T['x'][c] if usecat[c] else 0.0, shift_dec_mas=T['y'][c] if usecat[c] else 0.0,
                         rotation_mas_per_arcmin=0.0, scale_ppm=0.0, shear1_ppm=0.0, shear2_ppm=0.0,
                         rms_after_mas=np.sqrt(0.5 * (T['x_rms'][c] ** 2 + T['y_rms'][c] ** 2)) if usecat[c] else np.nan))
    CT = pd.DataFrame(rows)
    sel = keepcat[cat]
    cx = pd.Series(D.x.values[sel]).groupby(cat[sel]).median(); cy = pd.Series(D.y.values[sel]).groupby(cat[sel]).median()
    CT['centre_x_arcsec'] = cx.reindex(range(ncat)).values; CT['centre_y_arcsec'] = cy.reindex(range(ncat)).values
    CT['centre_ra'], CT['centre_dec'] = untan(CT.centre_x_arcsec.values, CT.centre_y_arcsec.values)
    W = CT[CT.shifted]; ww = W.n_ref / W.n_ref.sum()
    print(f'align_lsq: net n_ref-weighted shift ({(ww * W.shift_ra_mas).sum():+.3f}, {(ww * W.shift_dec_mas).sum():+.3f}) mas; '
          f'{(~keepcat).sum()} astrometric-band catalogs dropped (<{nmin} ref detections); {(~catA).sum()} other-band catalogs kept unshifted', flush=True)
    if not sel.all():
        D.drop(index=np.flatnonzero(~sel), inplace=True); D.reset_index(drop=True, inplace=True)
    return D, CT

def fit_floor(D, lab):
    """per-filter astrometric noise floor (mas) so that bright repeat scatter has reduced chi2 ~ 1 per axis."""
    floors = {}
    for fi, f in enumerate(FILTERS):
        m = (D.fidx.values == fi) & (lab >= 0)
        if m.sum() < 1000: floors[f] = np.nan; continue
        l = lab[m]; x = D.x.values[m]; y = D.y.values[m]
        ex = D.ra_psf_err.values[m]; ey = D.dec_psf_err.values[m]
        cnt = np.bincount(l); ok = cnt[l] >= 2
        snr = (D.psf_flux / D.psf_flux_err).values[m]
        mx = np.bincount(l, x) / np.maximum(cnt, 1); my = np.bincount(l, y) / np.maximum(cnt, 1)
        rx = (x - mx[l]) * 1000; ry = (y - my[l]) * 1000                     # mas, same-filter repeats
        b = ok & (snr > 100)
        if b.sum() < 200: floors[f] = np.nan; continue
        n = cnt[l][b]; corr = n / (n - 1)                                     # unbiased residual variance
        def chi(fl): return np.median((rx[b]**2 + ry[b]**2) * corr / 2 / ((ex[b] * 1000)**2 + fl**2))
        lo, hi = 0.0, 50.0
        T = np.log(2)                     # median of chi2(2 dof)/2 for correctly scaled errors
        if chi(0) <= T: floors[f] = 0.0; continue
        for _ in range(40):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if chi(mid) > T else (lo, mid)
        floors[f] = (lo + hi) / 2
    print('astrometric floor per filter (mas):', {k: round(v, 2) for k, v in floors.items()}, flush=True)
    return floors

def reduce(D, lab, floors):
    m = lab >= 0; D = D[m].reset_index(drop=True); lab = lab[m]
    fl = np.array([floors.get(f, np.nan) for f in FILTERS]); fl = np.where(np.isfinite(fl), fl, np.nanmax(fl))
    sx = np.hypot(D.ra_psf_err.values * 1000, fl[D.fidx.values]); sy = np.hypot(D.dec_psf_err.values * 1000, fl[D.fidx.values])
    x = D.x.values; y = D.y.values; N = lab.max() + 1
    isA = np.array([f in ASTRO_BANDS for f in FILTERS])[D.fidx.values]
    use = isA.copy()                                                        # astrometry: astrometric bands only
    for it in range(2):                                                     # mean, clip 3 sigma, mean again
        wx = use / sx**2; wy = use / sy**2
        Wx = np.bincount(lab, wx, N); Wy = np.bincount(lab, wy, N)
        mx = np.bincount(lab, wx * x, N) / np.maximum(Wx, 1e-30); my = np.bincount(lab, wy * y, N) / np.maximum(Wy, 1e-30)
        if it == 0:
            r2 = ((x - mx[lab]) * 1000 / sx)**2 + ((y - my[lab]) * 1000 / sy)**2
            use = r2 < 3**2 * 2
    nast = np.bincount(lab, use, N).astype(np.int16)
    # objects with no astrometric-band detection: unweighted-error mean of all detections, flagged
    noA = np.bincount(lab, isA, N) == 0
    if noA.any():
        w1x = 1 / sx**2; w1y = 1 / sy**2
        ax_ = np.bincount(lab, w1x * x, N) / np.bincount(lab, w1x, N); ay_ = np.bincount(lab, w1y * y, N) / np.bincount(lab, w1y, N)
        mx = np.where(noA, ax_, mx); my = np.where(noA, ay_, my)
        Wx = np.where(noA, np.bincount(lab, w1x, N), Wx); Wy = np.where(noA, np.bincount(lab, w1y, N), Wy)
    # spread between execution+filter group means BEFORE the clip (weighted means of all detections of each group)
    grp = (D.ex.values.astype(np.int64) * 16 + D.fidx.values).astype(np.int64)
    ia = np.flatnonzero(isA)                                               # astrometric-band groups only
    gk = lab[ia].astype(np.int64) * 256 + grp[ia]
    ug, gi = np.unique(gk, return_inverse=True); gl = ug // 256
    w0x = 1 / sx[ia]**2; w0y = 1 / sy[ia]**2
    gx = np.bincount(gi, w0x * x[ia]) / np.bincount(gi, w0x); gy = np.bincount(gi, w0y * y[ia]) / np.bincount(gi, w0y)
    G = pd.DataFrame({'l': gl, 'x': gx, 'y': gy}).groupby('l')
    rng = G.agg(xmin=('x', 'min'), xmax=('x', 'max'), ymin=('y', 'min'), ymax=('y', 'max'), ng=('x', 'size')).reindex(range(N))
    chi2 = np.bincount(lab, use * (((x - mx[lab]) * 1000 / sx)**2 + ((y - my[lab]) * 1000 / sy)**2), N)
    dof = np.maximum(2 * nast - 2, 1)
    ra, dec = untan(mx, my)
    out = {'ra': ra, 'dec': dec,
           'ra_err_mas': (1 / np.sqrt(Wx)).astype(np.float32), 'dec_err_mas': (1 / np.sqrt(Wy)).astype(np.float32),
           'astro_rchi2': (chi2 / dof).astype(np.float32), 'n_astro': nast, 'pos_from_astro_bands': ~noA,
           'n_det': np.bincount(lab, minlength=N).astype(np.int16), 'n_groups': rng.ng.fillna(0).values.astype(np.int16),
           'group_range_ra_mas': ((rng.xmax - rng.xmin).values * 1000).astype(np.float32),
           'group_range_dec_mas': ((rng.ymax - rng.ymin).values * 1000).astype(np.float32)}
    # confusion: >1 detection of the same visit+filter in a group
    key = lab.astype(np.int64) * 10_000_000 + D.vf.values
    _, c = np.unique(key, return_counts=True)
    multi = np.zeros(N, bool); u, inv = np.unique(key, return_inverse=True)
    multi[(u // 10_000_000)[c > 1]] = True
    out['confused'] = multi
    out['n_visits'] = np.array(pd.Series(D.vis.values[use]).groupby(lab[use]).nunique().reindex(range(N), fill_value=0).values, np.int16)
    mjd = D.mjd.values
    out['mjd_mean'] = (np.bincount(lab, use * mjd, N) / np.maximum(nast, 1)).astype(np.float32)
    out['min_nn_dist_arcsec'] = pd.Series(D.nn_distance.values).groupby(lab).min().reindex(range(N)).values.astype(np.float32)
    exv = np.char.zfill(D.ex.values.astype(str), 2)
    for ex in ['02', '03', '04', '05']:
        s_ = use & (exv == ex); wx2 = s_ / sx**2; wy2 = s_ / sy**2
        with np.errstate(invalid='ignore', divide='ignore'):
            out[f'ex{ex}_dra_mas'] = ((np.bincount(lab, wx2 * x, N) / np.bincount(lab, wx2, N) - mx) * 1000).astype(np.float32)
            out[f'ex{ex}_ddec_mas'] = ((np.bincount(lab, wy2 * y, N) / np.bincount(lab, wy2, N) - my) * 1000).astype(np.float32)
        out[f'ex{ex}_n'] = np.bincount(lab, s_, N).astype(np.int16)
    f = D.psf_flux.values; fe = D.psf_flux_err.values
    for fi, fn in enumerate(FILTERS):
        s = D.fidx.values == fi                                             # photometry: every detection of the band (no astrometric clip)
        w = s / fe**2; W = np.bincount(lab, w, N); n = np.bincount(lab, s, N)
        mf = np.bincount(lab, w * f, N) / np.where(W > 0, W, np.nan)
        var = np.bincount(lab, s * (f - np.nan_to_num(mf)[lab])**2, N) / np.maximum(n - 1, 1)
        with np.errstate(invalid='ignore', divide='ignore'):
            out[f'{fn}_flux'] = mf.astype(np.float32)
            out[f'{fn}_flux_err'] = np.where(W > 0, 1 / np.sqrt(W), np.nan).astype(np.float32)
            out[f'{fn}_flux_std'] = np.where(n > 1, np.sqrt(var), np.nan).astype(np.float32)
            out[f'{fn}_mag'] = (-2.5 * np.log10(mf) + 31.4).astype(np.float32)
            out[f'{fn}_mag_err'] = (1.0857 / (mf * np.sqrt(W))).astype(np.float32)
            sp = (s & use) if fn in ASTRO_BANDS else s                     # band position: clipped detections for astrometric bands
            wx2 = sp / sx**2; wy2 = sp / sy**2
            dxf = np.bincount(lab, wx2 * x, N) / np.bincount(lab, wx2, N) - mx
            dyf = np.bincount(lab, wy2 * y, N) / np.bincount(lab, wy2, N) - my
            out[f'{fn}_dra_mas'] = (dxf * 1000).astype(np.float32)        # filter mean minus all-filter mean, east
            out[f'{fn}_ddec_mas'] = (dyf * 1000).astype(np.float32)
        out[f'{fn}_n'] = n.astype(np.int16)
    return pd.DataFrame(out)

def reduce_chunked(D, lab, floors, chunk=500_000):
    """run reduce() on blocks of objects so temporaries scale with the block, not the whole field."""
    m = lab >= 0; idx = np.flatnonzero(m); l = lab[idx]
    order = np.argsort(l, kind='stable'); idx = idx[order]; l = l[order]; del order
    N = lab.max() + 1; outs = []
    for lo in range(0, N, chunk):
        hi = min(lo + chunk, N)
        a, b = np.searchsorted(l, [lo, hi])
        if b <= a: continue
        sub = D.iloc[idx[a:b]].reset_index(drop=True)
        ll = l[a:b] - lo
        # compact labels inside the block so every group id has detections
        u, inv = np.unique(ll, return_inverse=True)
        outs.append(reduce(sub, inv.astype(np.int64), floors))
        del sub
        print(f'reduce: objects {lo}-{hi} done', flush=True)
    return pd.concat(outs, ignore_index=True)

if __name__ == '__main__':
    t0 = time.time()
    ck = os.path.join(HOME, f'aligned_{VERSION}.parquet'); ckt = os.path.join(HOME, 'out', f'roman1054_gc_catalog_corrections_{VERSION}.csv')
    if os.path.exists(ck) and os.path.exists(ckt):
        D = pd.read_parquet(ck); CT = pd.read_csv(ckt, dtype={'execution': str, 'visit': str}); print('loaded aligned checkpoint', len(D), flush=True)
    else:
        D = load(); D = dedupe(D)
        lab = group(D)
        mode = os.environ.get('GCCAT_ALIGN', 'lsq')
        if mode == 'none':          # raw pipeline positions, no block adjustment
            CT = pd.DataFrame({'catalog': CATNAMES}); CT['used'] = True; CT['shift_ra_mas'] = 0.0; CT['shift_dec_mas'] = 0.0
            print('no alignment (GCCAT_ALIGN=none)', flush=True)
        elif mode == 'lsq':
            D, CT = align_lsq(D, lab)
        else:
            D, CT = align(D, lab)
        del lab
        os.makedirs(os.path.join(HOME, 'out'), exist_ok=True)
        D.to_parquet(ck); CT.to_csv(ckt, index=False, float_format='%.4f'); print('wrote aligned checkpoint', flush=True)
    import gc; gc.collect()
    lab = group(D)                     # regroup on aligned positions
    floors = fit_floor(D, lab)
    C = reduce_chunked(D, lab, floors); del D
    foot = pickle.load(open(os.path.join(HOME, FOOTPRINT), 'rb'))
    C = C[contains_xy(foot, C.ra.values, C.dec.values)].reset_index(drop=True)
    C.insert(0, 'id', np.arange(len(C), dtype=np.int64))
    os.makedirs(os.path.join(HOME, 'out'), exist_ok=True)
    out = os.path.join(HOME, 'out', f'roman1054_gc_jwstgc_bandmerged_{VERSION}.parquet')
    CT.to_csv(os.path.join(HOME, 'out', f'roman1054_gc_catalog_corrections_{VERSION}.csv'), index=False, float_format='%.4f')
    md = {'version': VERSION, 'astrometric_bands': ASTRO_BANDS, 'align': os.environ.get('GCCAT_ALIGN', 'lsq'), 'footprint': FOOTPRINT, 'floors_mas': floors, 'cuts': CUTS, 'r_link_arcsec': R_LINK, 'tan_center': [RA0, DEC0]}
    t = pa.Table.from_pandas(C, preserve_index=False).replace_schema_metadata({'gccat': json.dumps(md, default=float)})
    pq.write_table(t, out, compression='zstd')
    print(f'wrote {out}: {len(C)} objects, {os.path.getsize(out)/1e9:.2f} GB, {time.time()-t0:.0f} s', flush=True)
