# Roman program 1054 (Galactic Center) — first-data processing

Code and small products from processing the public Roman program 1054 Galactic Center data on the Roman Research Nexus,
December 2026. The inputs are the romancal 1.2.0 L3 visit coadds and L4 source catalogs in `s3://stpubdata/roman/public/1054/`.
The large outputs (the mosaics and the catalog parquet files) are not in this repository.

## mosaics/ — full-field mosaics, one per filter, at 0.11"/pixel

Filters: F062, F106, F129, F158, F184, F213. All six share one grid and tiling: 210 tiles of 8192², TAN projection
on the 267m27 projection region, binned 2×2.

The archive has no field-wide image: about 58k separate coadds, each one visit × filter × sky cell, with their sky
levels set independently. `l3_index.csv` lists every coadd with the true sky cell and parity read from its ASDF header.
The romancal 1.0.2 coadds in the bucket are mirrored, and some are misnamed. Only the 1.2.0 coadds (parity -1) are used.

| file | purpose |
|---|---|
| `index_headers.py` | build `l3_index.csv` from the ASDF headers (range requests) |
| `gcmosaic.py` | `plan` / `fetch` / `offsets` / `assemble` / `overview`: bin each coadd 2×2, place it on the common grid, fit one additive sky offset per coadd by least squares over all overlaps, then assemble the tiles. Resumable |
| `gcmosaic_det.py` | F062 variant: one sky offset per L2 member (exposure × detector), using the coadd `context` map and `meta.resample.members` |
| `gcmosaic_f184_version.py` | the earlier version used for F184 |
| `mosaic_cells.py` | earlier approach: one 2×2-binned FITS per sky cell from MAST |
| `offsets_ref.py` | sky offsets for re-fetched files, matched against finished tiles |
| `verify_tiles.py`, `run_filters.sh`, `run_f062_detsky.sh` | verification and drivers |
| `grid_reference.json` | the output grid |
| `sky_offsets/` | fitted per-file offsets (and per-member offsets for F062) |
| `qa/` | F062 dark-region QA |

Known issue: in the faint high-extinction regions, F062 shows detector-sized background patches of about ±0.02 MJy/sr
(about 3% of the sky), plus parallel streaks. One offset per detector exposure does not remove them (`qa/f062_mosaic_detsky_qa_dark_region.png`).
The other filters are crowding-dominated at that level.

## catalog/ — band-merged, time-averaged astrometric catalog over the JWST-GC (program 10678) field, v4

4.7 M objects, built from the L4 per-visit catalogs. See `catalog/README_v4.md` for the method, columns and validation,
and `catalog/README_neighbours_v4.md` for the neighbour sidecar.

Key finding: in the romancal 1.2.0 L4 catalogs, **F146 positions carry a colour-dependent error of up to about 20 mas for
red stars** (F087 about 5 mas, F106 about 3 mas). It is invisible against Gaia, because Gaia stars are blue. v4 therefore
uses only F129, F158, F184 and F213 for astrometry, with one shift per catalog solved by global least squares under a 2 mas prior.
Validation against Gaia DR3 and against JWST-GC F212N gives about 2 mas per tile.

### How the v4 catalog is made

The pipeline has three stages: fetch, merge, validate. All of it runs on a 2-core, 15 GB Nexus server.

1. **Fetch** (`gccat_fetch.py inputs_ABC.txt`; about 15 min).
   - Reads each listed L4 per-visit sky-cell catalog (`*_cat.parquet`, 3,716 files touching the footprint) straight
     from `s3://stpubdata`, fetching only the columns it needs.
   - Rejects anything that is not romancal 1.2.0, which also drops the mirrored 1.0.2 products. Execution 01 is
     excluded because it is trailed.
   - Keeps detections with S/N ≥ 5, all four flag columns = 0, and position within 5″ of the footprint.
   - Writes one small parquet per catalog, with visit, sky cell, MJD and distance from the cell edge.
2. **Merge** (`gccat_merge.py`, configured by environment variables; about 25 min).
   1. **Strict cuts:** S/N ≥ 10, ≥ 20 px from the sky-cell edge, not `is_extended`.
   2. **Dedupe:** the same visit and filter seen in two overlapping sky cells keeps the copy farther from its cell edge.
   3. **Group:** friends-of-friends with a 0.08″ link (about 0.7 native pixel), in 1′ tiles with a margin. An object
      with more than one detection from the same visit and filter is flagged `confused`.
   4. **Align** (`GCCAT_ALIGN=lsq`): one (ΔRA, ΔDec) shift per input catalog, only for catalogs in the astrometric bands.
      - **Reference detections:** S/N > 50, from objects seen in ≥ 2 execution × filter groups and with ≥ 3 detections.
      - **Weighting:** each group counts once per object.
      - **Solve:** global least squares, with the object positions eliminated by Schur complement, leaving a dense
        system of about 2,800 unknowns. A σ = 2 mas prior pulls each shift toward zero, which fixes the gauge to the
        mean pipeline Gaia tie. Two passes with a 5σ clip.
      - **Catalogs with < 30 references** are dropped from the astrometry.
      - **Catalogs in other bands** are kept unshifted, for photometry.

      `GCCAT_ALIGN=none` skips this step and gives `v4raw`.
   5. **Astrometric noise floor** per filter, chosen so that bright stars' repeat scatter has reduced χ² ≈ 1.
   6. **Average:**
      - **Position:** inverse-variance mean of the detections in the astrometric bands only (`GCCAT_ASTRO`,
        default F129,F158,F184,F213), with one 3σ clip. Objects with no astrometric-band detection fall back to all
        bands and get `pos_from_astro_bands` = False.
      - **Per-band position offsets.**
      - **Photometry:** per-band inverse-variance mean PSF flux (nJy) of all detections, unclipped, with its scatter,
        converted to AB.
      - **Diagnostics:** `n_det`, `n_groups` and `group_range_*`.

      Done in chunks of 500k objects to fit in memory.
3. **Validate.**
   - `gccat_gaia.py`: against Gaia DR3, propagated to the Roman epoch with proper motion and parallax.
   - `gccat_accept.py`: per execution × filter × 4′ cell, against Gaia and against each object's F213 position, for
     all stars and for red stars.
   - `gccat_coverage.py`: coverage per sky cell and per pixel.
   - `gccat_neighbours.py`: the neighbour and bright-star sidecar.

`run_v4.sh` is the exact driver that was used. It needs `jwstgc_ABC_footprint.pkl`, which is the shapely polygon
`shapely.from_wkt(open('jwstgc_ABC_footprint.wkt').read())` pickled. Set `GCCAT_FOOTPRINT`, `GCCAT_DET`
and `GCCAT_VERSION` as in `run_v4.sh`.

**Recommended reference-star selection:** `~confused & pos_from_astro_bands & n_astro >= 3 & f213_mag >= 15`.
Use the catalog position, or the F213 position. Do not use F146, F087, F106 or F062 positions for astrometry.

| file | purpose |
|---|---|
| `gccat_fetch.py` | column-pruned extraction of the L4 catalogs inside the footprint |
| `gccat_merge.py` | grouping, alignment (`GCCAT_ALIGN=lsq\|none`) and averaging |
| `gccat_gaia.py`, `gccat_accept.py`, `gccat_rawgaia.py`, `gccat_regional.py`, `gccat_diag.py` | validation |
| `gccat_coverage.py` | per-sky-cell and per-pixel coverage |
| `gccat_neighbours.py` | neighbour / bright-star sidecar (ring artifacts) |
| `gccat_hipscat.py` | writes the clean v4 stars as a HiPS (progressive) catalog for Aladin Lite |
| `run_v*.sh` | drivers. v2 and v3 were withdrawn and are kept for the record |
| `inputs_ABC.txt`, `jwstgc_ABC_footprint.wkt` | inputs and footprint |
| `*corrections*.csv`, `*coverage*.csv`, `*gaia_check.txt`, `diag/` | per-catalog shifts and validation tables |

## viewer/

`v4_overlay.py` overlays the v4 HiPS catalog on the Roman bulge colour mosaic viewer of
[skterry/GB_mosaic](https://github.com/skterry/GB_mosaic). Put it next to `rgb_mosaic_nexus.py` and run:

```python
from v4_overlay import show_mosaic_with_v4
view = show_mosaic_with_v4(target="266.41684 -29.00781", fov=0.3)
```

It only works inside the Nexus, because the mosaic tiles are in a non-public bucket.

## tools/

Keep-alive for the Nexus Jupyter server during long runs. It reads `JUPYTERHUB_API_TOKEN` from the environment.
