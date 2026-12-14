#!/bin/bash
cd ~/gc1054
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 GCCAT_FOOTPRINT=jwstgc_ABC_footprint.pkl GCCAT_DET=det_ABC
ulimit -v $((7*1024*1024))
for V in v3 v3raw; do
  nice python -I gccat_gaia.py gccat/out/roman1054_gc_jwstgc_bandmerged_$V.parquet > /dev/null && echo "GAIA $V DONE"
  nice python -I gccat_accept.py $V && echo "ACCEPT $V DONE"
done
nice python -I gccat_coverage.py v3 && echo COVERAGE_DONE
