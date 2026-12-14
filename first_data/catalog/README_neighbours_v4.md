# Neighbour sidecar for roman1054_gc_jwstgc_bandmerged_v4 (2026-12-13)

Code: code/gccat_neighbours.py. Inputs: the same 2,828 romancal 1.2.0 L4 catalogs as v4.

## roman1054_gc_neighbours_v4.parquet
One row per v4 object, in v4 row order; key `id` = v4 `id`. The pool of neighbours is all v4 objects plus the
flagged L4 objects described below that are not already in v4. Everything is within 0.5"; NaN or -1 means no neighbour.

- `nb_*`: the nearest neighbour.
  - `nb_sep_arcsec`
  - `nb_in_v4`
  - `nb_v4_id` / `nb_flag_id`
  - `nb_f184_mag` / `nb_f213_mag`
  - `nb_saturated`
  - `nb_brighter`: by F184, else F213, else nb_saturated.
- `bright_nb_*`: the brightest neighbour within 0.5", with the same fields. A saturated neighbour ranks as brightest.
- `n_brighter_within_0p4`: the number of brighter neighbours within 0.4".
- `self_flagged_mag_f184`: if this v4 object also has flagged L4 detections, the brighter of its v4 F184 mag and the flagged estimate.

Neighbour magnitudes for v4 objects are the v4 mags. Where a v4 object also has flagged detections, the brighter of
the two is used, because v4 mags of near-saturated stars can be too faint.

## roman1054_gc_flagged_bright_sources_v4.parquet
L4 detections with any flag set (psf/warning/image/image2) and segment or PSF mag < 19, inside footprint + 5".
They are linked into objects by friends-of-friends (0.15") at the mean segment-centroid position. This file keeps
the objects with F184 or F213 estimate < 17, or with `sat_like`.

- `flag_id`
- `ra`, `dec`
- `n_det`
- per band:
  - `<b>_mag_seg_min`: brightest segment mag.
  - `<b>_mag_psf_med`
  - `<b>_n`
- `f184_mag_est`, `f213_mag_est`: min of segment and PSF.
- OR of the flag bits.
- `in_v4`, `v4_id`: the same star as a v4 object within 0.10".
- `sat_like`: psf_flags bit 0 is set in >= half of the detections.

CAVEAT: `sat_like` is NOT a clean saturation flag. It spans F184 14-19, and its median is 16.0. The reliable bright-host
indicator is `f184_mag_est` / `f213_mag_est`. For saturated cores these are lower limits on brightness: a segment flux
with a clipped core is too faint.
