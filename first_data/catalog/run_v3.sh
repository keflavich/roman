#!/bin/bash
# v3 (least-squares shift-only alignment with prior) and v3raw (no alignment), A+B+C footprint
cd ~/gc1054
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export GCCAT_FOOTPRINT=jwstgc_ABC_footprint.pkl GCCAT_DET=det_ABC
ulimit -v $((9*1024*1024))
GCCAT_VERSION=v3 GCCAT_ALIGN=lsq nice python -I gccat_merge.py && echo "V3 MERGE DONE" || { echo "V3 FAILED"; exit 1; }
GCCAT_VERSION=v3raw GCCAT_ALIGN=none nice python -I gccat_merge.py && echo "V3RAW MERGE DONE" || echo "V3RAW FAILED"
