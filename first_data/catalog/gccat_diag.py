import sys; sys.path.insert(0, '/home/adam-g-ginsburg/gc1054')
import numpy as np, pandas as pd
import gccat_merge as G
D = G.dedupe(G.load()); lab = G.group(D)
snr = (D.psf_flux / D.psf_flux_err).values
# reference: per-object median position from S/N>50 detections, all filters
b = snr > 50
df = pd.DataFrame({'lab': lab[b], 'x': D.x.values[b], 'y': D.y.values[b]})
ref = df.groupby('lab')[['x', 'y']].median(); cnt = df.groupby('lab').size()
ref = ref[cnt >= 3]
m = b & np.isin(lab, ref.index.values)
dx = (D.x.values[m] - ref.x.reindex(lab[m]).values) * 1000; dy = (D.y.values[m] - ref.y.reindex(lab[m]).values) * 1000
cat = (D.visit.values[m] + '_' + D.cell.values[m] + '_' + D['filter'].values[m])
T = pd.DataFrame({'cat': cat, 'dx': dx, 'dy': dy, 'filt': D['filter'].values[m], 'ex': [v[:2] for v in D.visit.values[m]]})
g = T.groupby('cat').agg(n=('dx', 'size'), mdx=('dx', 'median'), mdy=('dy', 'median'),
                          sx=('dx', lambda v: 1.4826 * np.median(np.abs(v - np.median(v)))),
                          sy=('dy', lambda v: 1.4826 * np.median(np.abs(v - np.median(v)))), filt=('filt', 'first'), ex=('ex', 'first'))
g['off'] = np.hypot(g.mdx, g.mdy)
g.to_csv('/home/adam-g-ginsburg/gc1054/gccat/catalog_offsets.csv')
pd.set_option('display.width', 200)
print(g.groupby(['ex', 'filt']).agg(ncat=('n', 'size'), med_off=('off', 'median'), p90_off=('off', lambda v: np.percentile(v, 90)), max_off=('off', 'max'), med_scatter=('sx', 'median')).round(1))
print(g.sort_values('off', ascending=False).head(15).round(1))
