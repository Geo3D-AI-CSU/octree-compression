import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
"""先平滑后计算的 GCR 下的阈值×权重联合微调验证（替代 joint_tj_check.py 的未平滑版）。

候选 = 两阶段可行池（CR>=8 且 RMSE/σ<=0.65）；T_J ∈ {0.10,0.115,0.12,0.125,0.13}；
GCR 为先平滑后计算的（σ=1 高斯平滑后步长2梯度相关）；预算 GCR_smooth>=0.975。
输出：results/joint_tj_check_smooth.csv
"""

import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from octree_compression.evaluate import FastEval          # noqa: E402
import gcr_lean                        # noqa: E402

NPZ = r'D:\voxel\fast\out\full107m.npz'
SIG = 869.49
R = r'D:\voxel\fast\results'
TJ_GRID = [0.10, 0.115, 0.12, 0.125, 0.13]
GCR_THR = 0.975

t0 = time.time()
ev = FastEval(NPZ, with_grad=False, with_values=True)
print('[load] %.0fs' % (time.time() - t0), flush=True)
v = ev.values.astype(np.float32)
dx = dy = dz = ev.meta['dx']


def grad_step(a):
    gx = (a[4::2, 2::2, 2::2] - a[:-4:2, 2::2, 2::2]) / (4 * dx)
    gy = (a[2::2, 4::2, 2::2] - a[2::2, :-4:2, 2::2]) / (4 * dy)
    gz = (a[2::2, 2::2, 4::2] - a[2::2, 2::2, :-4:2]) / (4 * dz)
    return gx, gy, gz


def pearson(go3, gr3):
    n = 0
    sa = sb = saa = sbb = sab = 0.0
    for a, b in zip(go3, gr3):
        a = np.asarray(a, dtype=np.float64).ravel()
        b = np.asarray(b, dtype=np.float64).ravel()
        ok = np.isfinite(a) & np.isfinite(b)
        a, b = a[ok], b[ok]
        n += a.size
        sa += a.sum(); sb += b.sum()
        saa += np.dot(a, a); sbb += np.dot(b, b); sab += np.dot(a, b)
    cov = sab / n - (sa / n) * (sb / n)
    va = saa / n - (sa / n) ** 2
    vb = sbb / n - (sb / n) ** 2
    return float(cov / np.sqrt(va * vb))


vm = float(np.nanmean(v[ev.valid]))
vf = np.where(ev.valid, v, vm).astype(np.float32)
go_s = grad_step(gaussian_filter(vf, sigma=1.0, mode='nearest'))
print('[orig smooth grad ready]', flush=True)


def smoothed_gcr(recon):
    rf = np.where(ev.valid, recon, vm).astype(np.float32)
    rr = gaussian_filter(rf, sigma=1.0, mode='nearest')
    g = pearson(go_s, grad_step(rr))
    del rf, rr
    return g


d1 = pd.read_csv(os.path.join(R, 'full107m_draft_f2.csv'))
d2 = pd.read_csv(os.path.join(R, 'full107m_stage2_T012.csv'))
feas = pd.concat([d1[(d1.CR >= 8) & (d1.RMSE / SIG <= 0.65)],
                  d2[(d2.CR >= 8) & (d2.RMSE / SIG <= 0.65)]], ignore_index=True)
print('[*] 候选 %d × T_J %s' % (len(feas), TJ_GRID), flush=True)

rows = []
for i, r in feas.iterrows():
    w = (r.w_grad, r.w_std, r.w_entropy, r.w_structure)
    for tj in TJ_GRID:
        isf = ev.finalize(ev.leaves(*w, 0.0, tj, 1.0))
        m = ev.metrics(isf, finest_level=2)
        g = smoothed_gcr(gcr_lean.build_recon(ev, isf))
        rows.append(dict(idx=i, w_grad=w[0], w_std=w[1], w_entropy=w[2],
                         w_structure=w[3], T_J=tj, CR=float(m['CR']),
                         RMSE=float(m['RMSE']), RMSE_sig=float(m['RMSE'] / SIG),
                         GCR=float(g), HGCR=float(m['HGCR_%'])))
        del isf
    if (i + 1) % 40 == 0:
        pd.DataFrame(rows).to_csv(os.path.join(R, 'joint_tj_check_smooth.csv'),
                                  index=False)
        print('  %d/%d' % (i + 1, len(feas)), flush=True)

df = pd.DataFrame(rows)
df.to_csv(os.path.join(R, 'joint_tj_check_smooth.csv'), index=False)
pass3 = df[(df.CR >= 8) & (df.RMSE_sig <= 0.65) & (df.GCR >= GCR_THR)]
print('[*] 各 T_J 通过预算数:', pass3.groupby('T_J').size().to_dict(), flush=True)
best = pass3.loc[pass3.CR.idxmax()]
print('[*] 联合最优: idx=%d T_J=%.3f CR=%.2f RMSE=%.3fσ GCR=%.4f' %
      (best.idx, best.T_J, best.CR, best.RMSE_sig, best.GCR), flush=True)
rec = df[(np.abs(df.w_grad - 0.0685) < 1e-3) & (np.abs(df.w_std - 0.7978) < 1e-3)]
for _, r in rec.iterrows():
    print('[*] 推荐配置 @T_J=%.3f: CR=%.2f RMSE=%.3fσ GCR=%.4f' %
          (r.T_J, r.CR, r.RMSE_sig, r.GCR))
print('[*] 总耗时 %.1f min' % ((time.time() - t0) / 60))
