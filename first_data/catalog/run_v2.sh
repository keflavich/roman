#!/bin/bash
cd ~/gc1054
export GCCAT_FOOTPRINT=jwstgc_ABC_footprint.pkl GCCAT_DET=det_ABC GCCAT_VERSION=v2
nice python -I -c "
import sys, runpy; sys.argv=['gccat_fetch.py','gccat/inputs_ABC.txt']; runpy.run_path('/home/adam-g-ginsburg/gc1054/gccat_fetch.py', run_name='__main__')" && \
nice python -I gccat_merge.py && echo "V2 DONE"
