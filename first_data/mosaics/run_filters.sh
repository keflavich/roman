#!/bin/bash
# Mosaic each filter on the F184 grid. Resumable: a filter with SHA256SUMS is skipped,
# and every step inside gcmosaic.py skips finished work.
cd ~/gc1054
echo $$ > ~/gc1054/run_filters.pid
for f in "$@"; do
  out=~/gc1054/${f}_mosaic
  if [ -s $out/SHA256SUMS ]; then echo "== $f already done"; continue; fi
  echo "== $f start $(date -u +%FT%TZ)"
  python -I gcmosaic.py plan --filter $f || exit 1
  for try in 1 2 3; do python -I gcmosaic.py fetch --filter $f --workers 3 && break; echo "fetch attempt $try had failures"; done
  { [ -s /tmp/gc1054_work/$f/offsets.csv ] || python -I gcmosaic.py offsets --filter $f; } && python -I gcmosaic.py assemble --filter $f --workers 2 \
    && python -I gcmosaic.py overview --filter $f && python -I gcmosaic.py qa --filter $f || { echo "== $f FAILED"; exit 1; }
  (cd $out && python -I ../verify_tiles.py . && sha256sum tile_*.fits overview_${f}_x16.fits overview_${f}.png tile_sky.csv dropped_inputs_${f}.txt > SHA256SUMS)
  echo "== $f DONE $(date -u +%FT%TZ) tiles=$(ls $out/tile_*.fits | wc -l) size=$(du -sh $out | cut -f1)"
  rm -rf /tmp/gc1054_work/$f/sub
done
echo "== ALL FINISHED $(date -u +%FT%TZ)"
