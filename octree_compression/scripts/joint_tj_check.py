import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
"""阈值×权重联合微调验证：对可行池配置在 T_J 邻域扫描，检验推荐配置的联合稳健性/最优性。

说明：候选 = 两阶段可行池（CR>=8 且 RMSE/σ<=0.65，共 234 组）；
      T_J ∈ {0.10, 0.115, 0.12, 0.125, 0.13}；ε_c=0.05；预算不变（CR>=8、RMSE/σ<=0.65、GCR>=0.90）。
输出：results/joint_tj_check.csv + 打印联合最优与推荐配置对比。
"""

import os
import sys
import time

import numpy as np
import pandas as pd

from octree_compression.evaluate import FastEval          # noqa: E402
import gcr_lean                        # noqa: E402

NPZ = r'D:\voxel\fast\out\full107m.npz'
SIG = 869.49
PMAX = 999856.35
R = r'D:\voxel\fast\results'
TJ_GRID = [0.10, 0.115, 0.12, 0.125, 0.13]

t0 = time.time()
ev = FastEval(NPZ, with_grad=False, with_values=True)
print('[load] %.0fs' % (time.time() - t0), flush=True)
values32 = ev.values.astype(np.float32)
go = gcr_lean.grad_sublattice(values32, ev.meta['dx'], ev.meta['dy'], ev.meta['dz'])

d1 = pd.read_csv(os.path.join(R, 'full107m_draft_f2.csv'))
d2 = pd.read_csv(os.path.join(R, 'full107m_stage2_T012.csv'))
feas = pd.concat([d1[(d1.CR >= 8) & (d1.RMSE / SIG <= 0.65)],
                  d2[(d2.CR >= 8) & (d2.RMSE / SIG <= 0.65)]], ignore_index=True)
print('[*] 可行池候选 %d 组 × T_J %s' % (len(feas), TJ_GRID), flush=True)


def gcr_of(w, tj):
    isf = ev.finalize(ev.leaves(w[0], w[1], w[2], w[3], 0.0, tj, 1.0))
    m = ev.metrics(isf, finest_level=2)
    recon = gcr_lean.build_recon(ev, isf)
    gr = gcr_lean.grad_sublattice(recon, ev.meta['dx'], ev.meta['dy'], ev.meta['dz'])
    g = gcr_lean.pearson(go, gr)
    del recon, gr
    return m, g


rows = []
for i, r in feas.iterrows():
    w = (r.w_grad, r.w_std, r.w_entropy, r.w_structure)
    for tj in TJ_GRID:
        m, g = gcr_of(w, tj)
        rows.append(dict(idx=i, w_grad=w[0], w_std=w[1], w_entropy=w[2],
                         w_structure=w[3], T_J=tj, CR=float(m['CR']),
                         RMSE=float(m['RMSE']), RMSE_sig=float(m['RMSE'] / SIG),
                         GCR=float(g),
                         HGCR=float(m['HGCR_%'])))
    if (i + 1) % 40 == 0:
        pd.DataFrame(rows).to_csv(os.path.join(R, 'joint_tj_check.csv'),
                                  index=False)
        print('  %d/%d' % (i + 1, len(feas)), flush=True)

df = pd.DataFrame(rows)
df.to_csv(os.path.join(R, 'joint_tj_check.csv'), index=False)
pass3 = df[(df.CR >= 8) & (df.RMSE_sig <= 0.65) & (df.GCR >= 0.90)]
print('[*] 联合扫描通过全部预算的组合数: %d（总组合 %d）' % (len(pass3), len(df)),
      flush=True)
best = pass3.loc[pass3.CR.idxmax()]
print('[*] 联合最优: idx=%d T_J=%.3f w=(%.4f,%.4f,%.4f,%.4f) CR=%.2f RMSE=%.1f(%.3fσ) '
      'GCR=%.4f HGCR=%.1f%%' % (best.idx, best.T_J, best.w_grad, best.w_std,
                                best.w_entropy, best.w_structure, best.CR,
                                best.RMSE, best.RMSE_sig, best.GCR, best.HGCR))
# 现推荐配置在网格上的表现
rec = df[(np.abs(df.w_grad - 0.0685) < 1e-9) & (np.abs(df.w_std - 0.7978) < 1e-9)]
if len(rec):
    for _, r in rec.iterrows():
        print('[*] 现推荐配置 @T_J=%.3f: CR=%.2f RMSE=%.3fσ GCR=%.4f' %
              (r.T_J, r.CR, r.RMSE_sig, r.GCR))
# 各 T_J 下通过全部预算的组合数
print('[*] 各 T_J 通过预算数:',
      pass3.groupby('T_J').size().to_dict())
print('[*] 总耗时 %.1f min' % ((time.time() - t0) / 60))
