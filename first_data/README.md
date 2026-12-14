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

| file | purpose |
|---|---|
| `gccat_fetch.py` | column-pruned extraction of the L4 catalogs inside the footprint |
| `gccat_merge.py` | grouping, alignment (`GCCAT_ALIGN=lsq\|none`) and averaging |
| `gccat_gaia.py`, `gccat_accept.py`, `gccat_rawgaia.py`, `gccat_regional.py`, `gccat_diag.py` | validation |
| `gccat_coverage.py` | per-sky-cell and per-pixel coverage |
| `gccat_neighbours.py` | neighbour / bright-star sidecar (ring artifacts) |
| `run_v*.sh` | drivers. v2 and v3 were withdrawn and are kept for the record |
| `inputs_ABC.txt`, `jwstgc_ABC_footprint.wkt` | inputs and footprint |
| `*corrections*.csv`, `*coverage*.csv`, `*gaia_check.txt`, `diag/` | per-catalog shifts and validation tables |

## tools/

Keep-alive for the Nexus Jupyter server during long runs. It reads `JUPYTERHUB_API_TOKEN` from the environment.
