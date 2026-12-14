#!/bin/bash
cd ~/gc1054
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export GCCAT_FOOTPRINT=jwstgc_ABC_footprint.pkl GCCAT_DET=det_ABC GCCAT_VERSION=v2
ulimit -v $((10*1024*1024))          # 10 GB address-space cap: an overrun kills this process, not the server
nice python -I gccat_merge.py && echo "V2 MERGE DONE"
