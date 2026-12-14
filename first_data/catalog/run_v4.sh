#!/bin/bash
# v4: astrometry from F129,F158,F184,F213; lsq shift alignment (v4) and none (v4raw)
cd ~/gc1054
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export GCCAT_FOOTPRINT=jwstgc_ABC_footprint.pkl GCCAT_DET=det_ABC
ulimit -v $((9*1024*1024))
GCCAT_VERSION=v4 GCCAT_ALIGN=lsq nice python -I gccat_merge.py && echo "V4 MERGE DONE" || { echo "V4 FAILED"; exit 1; }
GCCAT_VERSION=v4raw GCCAT_ALIGN=none nice python -I gccat_merge.py && echo "V4RAW MERGE DONE" || echo "V4RAW FAILED"
cd ~/gc1054 && (setsid nohup ./run_f062_detsky.sh >> f062_detsky.log 2>&1 < /dev/null &)
export OPENBLAS_NUM_THREADS=1 GCCAT_FOOTPRINT=jwstgc_ABC_footprint.pkl GCCAT_DET=det_ABC
ulimit -v $((6*1024*1024))
for V in v4 v4raw; do
  nice python -I gccat_gaia.py gccat/out/roman1054_gc_jwstgc_bandmerged_$V.parquet > /dev/null && echo "GAIA $V DONE"
  nice python -I gccat_accept.py $V && echo "ACCEPT $V DONE"
done
nice python -I gccat_coverage.py v4 && echo COVERAGE_DONE
nice python -I gccat_accept.py v4 && echo "ACCEPT v4 RERUN DONE"
echo ALL_V4_DONE
