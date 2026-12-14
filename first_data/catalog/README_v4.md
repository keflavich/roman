# Roman program 1054 band-merged, time-averaged catalog over the JWST-GC (program 10678) field — v4

Built 2026-12-12 on the Roman Research Nexus from public MAST L4 products. These are derived products from early Roman data.
Check the release/embargo status before any public use.

**v4 replaces v2 and v3. Do not use v2 or v3.** The v2 block adjustment introduced a regional error of 10–15 mas at
l ≈ −0.3 … +0.2, and v3 inherited part of it. Both came from F146 positions, which carry a colour-dependent error of up to
about 20 mas for red stars, entering the alignment (see "Why v4" below).

## Files

| file | content |
|---|---|
| `roman1054_gc_jwstgc_bandmerged_v4.parquet` | **main catalog**: 4,736,641 objects, 92 columns, aligned (0.69 GB) |
| `roman1054_gc_jwstgc_bandmerged_v4raw.parquet` | the same catalog with **no** block adjustment: raw pipeline positions, same columns. For checking that the alignment does no harm |
| `roman1054_gc_catalog_corrections_v4.csv` | per-input-catalog shift applied in v4 (2,828 rows) |
| `roman1054_gc_skycell_coverage_v4.csv`, `roman1054_gc_coverage_v4.fits` | coverage per sky cell × filter × execution; 6″ coverage maps (FOOTPRINT, N_ALL, N_<band>, NCAT_LOOSE_<band>) |
| `*_v4_gaia_check.txt`, `*_v4raw_gaia_check.txt` | Gaia DR3 comparison, quoted below |
| `gaia_match_*_v4*.parquet` | the Gaia–Roman pairs used there |
| `diag/accept_v4*_{gaia,f213_all,f213_red}.csv` | acceptance tests per execution × filter × 4′ cell (see below) |
| `jwstgc_ABC_footprint.wkt` | footprint polygon (ICRS deg) |
| `code/` | the scripts that made all of the above |
| `SHA256SUMS` | checksums |

## Footprint

The JWST-GC Legacy Survey area (program 10678, NIRCam F212N + F480M) requested by the JWST pipeline:
- strip A+C: l −0.65 … +0.78, b −0.21 … +0.15;
- off-plane control tiles B: l −0.18 … +0.03, b +0.51 … +0.64.

Total area is 0.543 deg². An object is kept if its mean position is inside the polygon. 99.9 % of the 6″ footprint pixels contain F213 objects.

## Inputs and detection cuts

- MAST L4 per-visit source catalogs `r01054_p_v<visit>_<skycell>_<filter>_cat.parquet` (one visit coadd of one sky cell in one filter), **romancal 1.2.0 only**. The 888 mirrored romancal 1.0.2 files were rejected.
- Executions 02 (F087, F146, F213), 03 (F062, F184, F213), 04 (F106, F129, F158) and 05 (F062, F184, F213). Execution 01 is trailed and was not used.
- 2,828 catalogs were used. One file (`r01054_p_v05011001001019_267m31x54y71_f213_cat.parquet`) has no PSF columns and is excluded.
- Epochs MJD 61312–61333; the median is 2026.778.
- Each detection is kept only if all of the following hold:
  - all four flag columns are 0;
  - `is_extended` is False;
  - PSF S/N ≥ 10;
  - it lies ≥ 20 px from the sky-cell edge.
- Duplicates of the same visit+filter in two overlapping sky cells are reduced to one.
- Matching is friends-of-friends with a 0.08″ link. `confused` = more than one detection of the same visit+filter in one object (5.8 %).

## Astrometric bands (new in v4)

**Positions come from F129, F158, F184 and F213 only.** For the same stars in the raw pipeline catalogs, measured relative to F213:

| band | blue stars (F146−F213 < 0.5) | red stars (F146−F213 1.5–2.5) | reddest (> 2.5) |
|---|---|---|---|
| F146 | −3.5 / +1.0 mas | −11.7 / +14.3 | −16.3 / +17.2 |
| F087 | −0.9 / −0.7 | −4.6 / +2.0 | — |
| F106 | +1.2 / +0.8 | +2.5 / +3.2 | — |
| F062 | about −1.5 / −1.2 at all colours (few red stars) | | |
| F129, F158, F184 | within about ±1.5 mas at all colours | | |

The offsets are E/N. The F146 error grows with stellar colour, so it is probably a chromatic centroid effect in the very wide F146 filter: the pipeline ties each exposure to Gaia, and Gaia stars are much bluer than the GC population. F062, F087, F106 and F146 keep full photometry, and their position offsets are still reported in `<band>_dra_mas` / `_ddec_mas`, but they do **not** enter the position, the alignment or `n_astro`.

530,496 objects have no detection in an astrometric band. Their position is the mean of the other bands, and `pos_from_astro_bands` is False. **Do not use those objects as astrometric references.**

## Block adjustment (v4)

- **Model:** one shift per input catalog (visit × sky cell × filter), in the astrometric bands only. There are no rotation, scale or shear terms.
- **Solve:** the shifts and all object positions are solved together by least squares, as one global solve rather than an iteration. The object positions are eliminated exactly, leaving a 2,828 × 2,828 system for the shifts.
- **Reference stars:** detections with S/N > 50 of objects that have ≥ 2 execution+filter groups and ≥ 3 detections, about 19 M detections of 2.5 M objects.
- **Weighting:** each execution+filter group counts once per object, so a band observed in many visits cannot outvote the others.
- **Clipping:** a second pass drops detections more than 5σ from the solution.
- **Prior:** each shift is pulled toward 0 with σ = 2 mas, i.e. toward that catalog's own pipeline Gaia tie. Because the solve is global, a collective drift of any group of catalogs costs prior weight and cannot happen; this is what failed in v2.
- **Result:**
  - net shift weighted by number of reference stars: (+0.11, −0.06) mas;
  - shift percentiles (1/10/50/90/99): E −5.5 / −2.7 / +0.1 / +2.6 / +4.5 mas, N −7.2 / −2.8 / 0.0 / +2.9 / +6.4 mas;
  - residual rms per catalog: median 4.0 mas.
- **Dropped:** 154 astrometric-band catalogs with fewer than 30 reference detections, almost all edge slivers.
- **Kept unshifted:** the 1,321 catalogs in other bands. The `astrometric_band`, `shifted` and `used` columns in the corrections table mark these cases.
- **Pipeline tie upstream:** romancal tweakreg aligns each SCA of each exposure to Gaia DR3. VIRAC2 and 2MASS are not used anywhere.

## Averaging

**Position.** Each detection's error is σ = √(formal² + floor²). The per-filter floor is fitted from same-filter repeat scatter:

| F129 | F158 | F184 | F213 |
|---|---|---|---|
| 2.15 | 2.49 | 3.98 | 4.13 mas |

The position is the inverse-variance mean of the astrometric-band detections, after one 3σ clip.
- `ra_err_mas` / `dec_err_mas` give the error of the mean, excluding frame terms.
- Clean objects (not confused, n_astro ≥ 3): 2.31 M, with median error 1.4 mas (p90 2.1) and median `astro_rchi2` 1.01.

**Photometry.** Per band, the inverse-variance mean PSF flux uses **every** detection of the band. Unlike v2/v3, it no longer depends on the astrometric clip.

## Columns

**Position and quality**
- `id`, `ra`, `dec`: ICRS deg, apparent position as seen from Sun–Earth L2 at `mjd_mean`, with no parallax or proper-motion correction.
- `ra_err_mas`, `dec_err_mas`, `astro_rchi2`, `n_astro`: astrometric detections used.
- `pos_from_astro_bands`: see above.

**Detections and visits**
- `n_det`: all detections in all bands.
- `n_groups`: number of astrometric execution+filter groups.
- `confused`, `n_visits`, `mjd_mean`.
- `min_nn_dist_arcsec`: smallest pipeline nearest-neighbour distance, a crowding indicator.

**Group spread**
- `group_range_ra_mas`, `group_range_dec_mas`: the max − min of the execution+filter group mean positions, in the astrometric bands and **before** the clip.
- A star whose groups disagree shows up here instead of being silently clipped to one side.
- It is noise-dominated for single-detection groups. Typical medians are about 11 mas at F213 16–19, rising to 27 mas at F213 15–16 and 45 mas at F213 < 15, where bright stars are biased.

**Per execution**
- `exNN_dra_mas`, `exNN_ddec_mas`, `exNN_n`: the astrometric-band mean of execution NN minus the catalog position.

**Per band**
- `<band>_flux`, `_flux_err`, `_flux_std` (nJy); `_mag`, `_mag_err` (AB); `_n`.
- `<band>_dra_mas`, `<band>_ddec_mas`: that band's mean position minus the catalog position. The RA offset includes cos δ.
- **Position in band b** = ra + b_dra_mas / (3.6e6 cos δ), dec + b_ddec_mas / 3.6e6.

## Recommended selection for an astrometric reference

`~confused & pos_from_astro_bands & n_astro >= 3 & f213_mag >= 15`, using the F213 position.

Below F213 ≈ 15 the F213 band is biased by 2–4 mas and its scatter doubles. At F213 15–16 the bias is under 0.5 mas, but the scatter is about 1.5× that of fainter stars.

## Validation

**Gaia DR3.** Gaia stars were propagated per star to the Roman epoch with proper motion and parallax (observer at L2). They are cut to RUWE < 1.4, not duplicated, ipd_frac_multi_peak ≤ 2, and isolated. Full numbers are in `*_gaia_check.txt`. Values are Roman minus Gaia (RA, Dec) in mas:

| | v4 | v4raw | (v2, withdrawn) |
|---|---|---|---|
| G 17–19, all-band mean | (−1.4, −1.7) / (−0.5, −0.7) | similar | |
| distant red stars (ϖ < 0.3, BP−RP > 2), F213 position | **(−0.8, +1.7)** | (−1.1, +1.4) | (−2.5, +3.1) |
| per execution 02 / 03 / 04 / 05, G < 19 | (−0.7, −2.9) / (−0.6, −0.2) / (−0.8, −1.3) / (−1.0, −0.3) | similar | |
| 4′ box medians, box-to-box std | **1.1 / 1.0** (noise alone 0.67) | 1.07 / 1.02 | 1.7 / 1.5 |

The G 17–19 row gives the G 17–18 bin, then the G 18–19 bin.

**Acceptance test** (`diag/`). For each execution × filter × 4′ cell, the median of (aligned detection − reference), astrometric bands only, S/N > 30. The numbers are the 50th / 90th / 99th percentiles of |offset| over cells:

| test | v4 | v4raw |
|---|---|---|
| vs Gaia (F213 ≥ 15 Gaia stars) | 2.0 / 3.8 / 5.2 mas | 2.2 / 4.5 / 6.7 |
| vs the object's catalog F213 position, all F213 ≥ 15 stars | **0.7 / 1.8 / 4.2** | 1.8 / 5.1 / 7.2 |
| same, red stars only (F158 − F213 > 1.5) | **0.8 / 2.0 / 4.2** | 1.9 / 5.4 / 8.2 |

The cells versus Gaia are limited by Gaia's per-star errors and by about 1 mas of structure on 4′ scales. The internal test shows the alignment removes catalog-to-catalog offsets of a few mas without moving the frame.

## Known limitations

- **Coadd positions.** These are L4 visit-coadd positions. A Roman distortion residual common to all visits, if any, is not removed.
- **Colour dependence.** The absolute tie is the mean of the per-exposure pipeline Gaia ties. For very red GC stars, the F213 position differs from Gaia by about (−1, +1.5) mas, and we cannot tell whether Roman or Gaia is responsible.
- **Remaining structure.** About 0.8 mas rms of structure on 4′ scales against Gaia remains, beyond the noise.
- **Execution 02 Dec.** Execution 02 has a Dec offset against Gaia of about −2.9 mas. Its only astrometric band is F213, observed once.

## Why v4 (history)

- **v2 (withdrawn).** v2 used per-catalog affine fits iterated against a per-object median, with a global gauge. Execution 02 F146 has about 10× more catalogs than any other band, and its positions are off by 10–20 mas for red stars. That pulled the consensus, and whole groups of catalogs drifted by 10–15 mas at l ≈ −0.3 … +0.2.
- **v3 (withdrawn).** v3 used the global least-squares solve but still included F146, which left a smaller version of the same error.
- **v4.** v4 drops F146 (and F062, F087, F106) from the astrometry.

## Reproducing

Run `code/gccat_fetch.py`, then `code/gccat_merge.py`, with these environment variables:
- `GCCAT_FOOTPRINT=jwstgc_ABC_footprint.pkl GCCAT_DET=det_ABC GCCAT_VERSION=v4 GCCAT_ALIGN=lsq` for v4;
- `GCCAT_ALIGN=none GCCAT_VERSION=v4raw` for v4raw.

Then run `gccat_gaia.py`, `gccat_accept.py <version>` and `gccat_coverage.py <version>`. On the 2-core, 12 GB Nexus server, a merge takes about 25 min.
