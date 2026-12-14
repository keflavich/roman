import glob,sys,numpy as np
from astropy.io import fits
bad=[]; n=0; nin=[]
for t in sorted(glob.glob(sys.argv[1]+'/tile_r*_c*.fits')):
    try:
        with fits.open(t) as f:
            f.verify('exception'); s=f['SCI'].data; w=f['WHT'].data; h=f['SCI'].header
            assert s.shape==w.shape and s.shape[0]<=8192 and s.shape[1]<=8192
            nin.append(h['NINPUT']); n+=1
            assert np.isfinite(s[w>0]).all()
    except Exception as e: bad.append((t,repr(e)[:120]))
print('tiles ok',n,'bad',len(bad),bad[:5],'NINPUT range',min(nin),max(nin))
print('leftover partial files',glob.glob(sys.argv[1]+'/*.part'))
