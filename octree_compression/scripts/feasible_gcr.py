import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
"""可行域分析：对 CR>=8 且 RMSE<=0.65σ 的全部候选补算 GCR，检验"约束筛选+Pareto择优"方案。"""
import sys
import time

import numpy as np
import pandas as pd

from octree_compression.evaluate import FastEval          # noqa: E402
import gcr_lean                        # noqa: E402

NPZ = r'D:\voxel\fast\out\full107m.npz'
SIG = 869.49
FIN = 2

t0 = time.time()
ev = FastEval(NPZ, with_grad=False, with_values=True)
print('load %.0fs' % (time.time() - t0), flush=True)
values32 = ev.values.astype(np.float32)
go = gcr_lean.grad_sublattice(values32, ev.meta['dx'], ev.meta['dy'], ev.meta['dz'])
print('orig grads ready', flush=True)

d = pd.read_csv(r'D:\voxel\fast\results\full107m_draft_f2.csv')
act = d[d.CR >= 1.001].copy()
act['RMSE_sig'] = act.RMSE / SIG
feas8 = act[(act.CR >= 8) & (act.RMSE_sig <= 0.65)].copy()
feas6 = act[(act.CR >= 6) & (act.RMSE_sig <= 0.65)].copy()
print('CR>=8 & RMSE<=0.65σ: %d / %d 活跃; CR>=6: %d' % (len(feas8), len(act), len(feas6)), flush=True)

rows = []
for i, r in feas8.iterrows():
    w = (r.w_grad, r.w_std, r.w_entropy, r.w_structure)
    isf = ev.finalize(ev.leaves(*w, 0.0, 0.12, 1.0))
    m = ev.metrics(isf, finest_level=FIN)
    recon = gcr_lean.build_recon(ev, isf)
    gr = gcr_lean.grad_sublattice(recon, ev.meta['dx'], ev.meta['dy'], ev.meta['dz'])
    g = gcr_lean.pearson(go, gr)
    del recon, gr
    rows.append(dict(idx=i, w_grad=w[0], w_std=w[1], w_entropy=w[2], w_structure=w[3],
                     CR=round(m['CR'], 3), RMSE_sig=round(m['RMSE'] / SIG, 4),
                     GCR=round(g, 4), HGCR=round(m['HGCR_%'], 2)))
    print('idx=%d CR=%.2f RMSE=%.3fσ GCR=%.4f HGCR=%.1f%% w=(%.3f,%.3f,%.3f,%.3f)' % (
        i, m['CR'], m['RMSE'] / SIG, g, m['HGCR_%'], *w), flush=True)

f = pd.DataFrame(rows)
f.to_csv(r'D:\voxel\fast\results\feasible_gcr107m.csv', index=False)
print('== GCR>=0.90:', (f.GCR >= 0.90).sum(), '/', len(f))
print(f[f.GCR >= 0.90].sort_values('CR', ascending=False).to_string(index=False))
print('== GCR>=0.92:', (f.GCR >= 0.92).sum())
print('total %.0fs' % (time.time() - t0))
