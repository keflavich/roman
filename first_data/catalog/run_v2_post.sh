#!/bin/bash
cd ~/gc1054
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 GCCAT_FOOTPRINT=jwstgc_ABC_footprint.pkl GCCAT_DET=det_ABC
ulimit -v $((10*1024*1024))
nice python -I gccat_gaia.py gccat/out/roman1054_gc_jwstgc_bandmerged_v2.parquet && echo GAIA_DONE
nice python -I gccat_coverage.py v2 && echo COVERAGE_DONE
