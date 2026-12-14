#!/bin/bash
# F062 mosaic with sky matching per L2 member (detector exposure). Resumable.
cd ~/gc1054
echo $$ > run_f062_detsky.pid
f=f062; out=~/gc1054/${f}_mosaic_detsky
echo "== start $(date -u +%FT%TZ)"
for try in 1 2 3; do python -I gcmosaic_det.py fetch --filter $f --workers 3 && break; echo "fetch attempt $try had failures"; done
python -I gcmosaic_det.py offsets --filter $f && python -I gcmosaic_det.py assemble --filter $f --workers 2 \
  && python -I gcmosaic_det.py overview --filter $f && python -I gcmosaic_det.py qa --filter $f || { echo "== FAILED"; exit 1; }
(cd $out && python -I ../verify_tiles.py . && sha256sum tile_*.fits overview_${f}_x16.fits overview_${f}.png tile_sky.csv dropped_inputs_${f}.txt > SHA256SUMS)
echo "== DONE $(date -u +%FT%TZ) tiles=$(ls $out/tile_*.fits | wc -l) size=$(du -sh $out | cut -f1)"
