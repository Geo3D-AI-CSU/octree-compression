import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
"""公平化 GCR 全量重算 + 消融实验（C1 四指标、C3 块代表值线性拟合）。

一、公平化 GCR（σ=1 高斯平滑后求步长2梯度相关）：
  - 均匀 2/3/4、iso-CR-2/3、推荐配置
  - 234 可行池（feasible_gcr107m.csv + stage2_gcr107m.csv）
  - 204 前沿子集（frontier_gcr107m.csv）
  输出：results/smoothed_gcr_pool.csv / smoothed_gcr_frontier.csv / smoothed_gcr_baselines.json
二、C1 消融：单一指标（仅σ′/仅G′/仅H′/仅S′）vs 全四项 @T_J=0.12
  输出：results/ablation_c1.json
三、C3 消融：均匀 s=2/3/4 块代表值 均值 vs 平面拟合（对数空间）
  输出：results/ablation_c3.json
"""

import json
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
W = (0.0685231166064812, 0.7977696076999287, 0.0286983093032359, 0.1050089663903542)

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


# 原始场平滑梯度（算一次复用）
vm = float(np.nanmean(v[ev.valid]))
vf = np.where(ev.valid, v, vm).astype(np.float32)
v_smooth = gaussian_filter(vf, sigma=1.0, mode='nearest')
go_smooth = grad_step(v_smooth)
print('[orig smooth grad ready]', flush=True)


def smoothed_gcr(recon):
    rf = np.where(ev.valid, recon, vm).astype(np.float32)
    rr = gaussian_filter(rf, sigma=1.0, mode='nearest')
    g = pearson(go_smooth, grad_step(rr))
    del rf, rr
    return g


def block_means(valid, s):
    nx, ny, nz = v.shape
    px, py, pz = (-(-nx // s) * s, -(-ny // s) * s, -(-nz // s) * s)
    pad = np.full((px, py, pz), np.nan, dtype=np.float32)
    pad[:nx, :ny, :nz] = v
    vpad = np.zeros((px, py, pz), dtype=bool)
    vpad[:nx, :ny, :nz] = valid
    bx, by, bz = px // s, py // s, pz // s
    r = pad.reshape(bx, s, by, s, bz, s)
    rv = vpad.reshape(bx, s, by, s, bz, s)
    cnt = rv.sum(axis=(1, 3, 5))
    ssum = np.where(rv, r, 0.0).sum(axis=(1, 3, 5), dtype=np.float64)
    mean = np.where(cnt > 0, ssum / np.maximum(cnt, 1), np.nan)
    return np.repeat(np.repeat(np.repeat(mean, s, 0), s, 1), s, 2)[:nx, :ny, :nz]


def recon_of(w, tj):
    return gcr_lean.build_recon(ev, ev.finalize(ev.leaves(*w, 0.0, tj, 1.0)))


# ---------- 一、公平化 GCR：基线与关键配置 ----------
print('\n=== 公平化 GCR（σ=1）基线 ===', flush=True)
base = {}
for name, recon in [
        ('uniform2', block_means(ev.valid, 2)),
        ('uniform3', block_means(ev.valid, 3)),
        ('uniform4', block_means(ev.valid, 4)),
        ('isoCR2', recon_of(W, 0.1160424268245697)),
        ('isoCR3', recon_of(W, 0.1495983850955963)),
        ('recommended', recon_of(W, 0.12))]:
    base[name] = smoothed_gcr(recon)
    print('  %-12s %.4f' % (name, base[name]), flush=True)
    del recon
json.dump(base, open(os.path.join(R, 'smoothed_gcr_baselines.json'), 'w'),
          ensure_ascii=False, indent=2)

# ---------- 二、公平化 GCR：234 可行池 ----------
print('\n=== 公平化 GCR：可行池 ===', flush=True)
pool_rows = []
for fcsv in ('feasible_gcr107m.csv', 'stage2_gcr107m.csv'):
    ddf = pd.read_csv(os.path.join(R, fcsv))
    for i, r in ddf.iterrows():
        ww = (r.w_grad, r.w_std, r.w_entropy, r.w_structure)
        sg = smoothed_gcr(recon_of(ww, 0.12))
        pool_rows.append(dict(src=fcsv, w_grad=ww[0], w_std=ww[1],
                              w_entropy=ww[2], w_structure=ww[3],
                              CR=float(r.CR), RMSE_sig=float(r.RMSE_sig)
                              if 'RMSE_sig' in ddf.columns else float(r.RMSE) / SIG,
                              GCR_old=float(r.GCR), GCR_smooth=sg))
        if len(pool_rows) % 40 == 0:
            print('  %d' % len(pool_rows), flush=True)
pdf = pd.DataFrame(pool_rows)
pdf.to_csv(os.path.join(R, 'smoothed_gcr_pool.csv'), index=False)
print('  可行池 %d 组完成' % len(pdf), flush=True)

# ---------- 三、公平化 GCR：204 前沿子集 ----------
print('\n=== 公平化 GCR：前沿子集 ===', flush=True)
fdf = pd.read_csv(os.path.join(R, 'frontier_gcr107m.csv'))
fr_rows = []
for i, r in fdf.iterrows():
    ww = (r.w_grad, r.w_std, r.w_entropy, r.w_structure)
    sg = smoothed_gcr(recon_of(ww, r.T_J))
    fr_rows.append(dict(w_grad=ww[0], w_std=ww[1], w_entropy=ww[2],
                        w_structure=ww[3], T_J=r.T_J, CR=float(r.CR),
                        RMSE=float(r.RMSE), GCR_old=float(r.GCR), GCR_smooth=sg))
    if (i + 1) % 40 == 0:
        print('  %d/%d' % (i + 1, len(fdf)), flush=True)
fr = pd.DataFrame(fr_rows)
fr.to_csv(os.path.join(R, 'smoothed_gcr_frontier.csv'), index=False)
print('  前沿 %d 组完成' % len(fr), flush=True)

# ---------- 四、C1 消融：单一指标 vs 全四项 ----------
print('\n=== C1 消融（@T_J=0.12）===', flush=True)
c1 = {}
for name, ww in [('仅σ′', (0.0, 1.0, 0.0, 0.0)),
                 ('仅G′', (1.0, 0.0, 0.0, 0.0)),
                 ('仅H′', (0.0, 0.0, 1.0, 0.0)),
                 ('仅S′', (0.0, 0.0, 0.0, 1.0)),
                 ('全四项(推荐)', W)]:
    isf = ev.finalize(ev.leaves(*ww, 0.0, 0.12, 1.0))
    m = ev.metrics(isf, finest_level=2)
    c1[name] = dict(CR=round(float(m['CR']), 3), RMSE=round(float(m['RMSE']), 2),
                    RMSE_sig=round(float(m['RMSE'] / SIG), 3),
                    HGCR=round(float(m['HGCR_%']), 2))
    print('  %-12s CR=%.2f RMSE=%.1f(%.3fσ) HGCR=%.1f%%' %
          (name, c1[name]['CR'], c1[name]['RMSE'], c1[name]['RMSE_sig'],
           c1[name]['HGCR']), flush=True)
json.dump(c1, open(os.path.join(R, 'ablation_c1.json'), 'w'),
          ensure_ascii=False, indent=2)

# ---------- 五、C3 消融：块代表值 均值 vs 平面拟合（均匀框架） ----------
print('\n=== C3 消融：块代表值（均匀 s=2/3/4）===', flush=True)


def linear_fit_rmse(s):
    nx, ny, nz = v.shape
    px, py, pz = (-(-nx // s) * s, -(-ny // s) * s, -(-nz // s) * s)
    pad = np.full((px, py, pz), np.nan, dtype=np.float32)
    pad[:nx, :ny, :nz] = v
    vpad = np.zeros((px, py, pz), dtype=bool)
    vpad[:nx, :ny, :nz] = ev.valid
    bx, by, bz = px // s, py // s, pz // s
    r = pad.reshape(bx, s, by, s, bz, s).transpose(0, 2, 4, 1, 3, 5)
    rv = vpad.reshape(bx, s, by, s, bz, s).transpose(0, 2, 4, 1, 3, 5)
    cnt = rv.sum(axis=(3, 4, 5))
    o = np.arange(s, dtype=np.float32) - (s - 1) / 2.0
    ii, jj, kk = np.meshgrid(o, o, o, indexing='ij')
    rf = np.where(rv, r, 0.0).astype(np.float64)
    S0 = rf.sum(axis=(3, 4, 5))
    S1 = (rf * ii).sum(axis=(3, 4, 5))
    S2 = (rf * jj).sum(axis=(3, 4, 5))
    S3 = (rf * kk).sum(axis=(3, 4, 5))
    ii2 = (rv.astype(np.float64) * (ii ** 2)).sum(axis=(3, 4, 5))
    jj2 = (rv.astype(np.float64) * (jj ** 2)).sum(axis=(3, 4, 5))
    kk2 = (rv.astype(np.float64) * (kk ** 2)).sum(axis=(3, 4, 5))
    full = cnt == s ** 3
    c0 = np.where(full, S0 / cnt, S0 / np.maximum(cnt, 1)).astype(np.float32)
    c1 = np.where(full & (ii2 > 0), S1 / ii2, 0.0).astype(np.float32)
    c2 = np.where(full & (jj2 > 0), S2 / jj2, 0.0).astype(np.float32)
    c3 = np.where(full & (kk2 > 0), S3 / kk2, 0.0).astype(np.float32)
    plane = (c0[..., None, None, None] + c1[..., None, None, None] * ii
             + c2[..., None, None, None] * jj + c3[..., None, None, None] * kk)
    phys_orig = 10.0 ** np.where(rv, r, 0.0).astype(np.float32) - 1e-3
    phys_recon = 10.0 ** plane - 1e-3
    d2 = np.where(rv, (phys_recon - phys_orig) ** 2, 0.0)
    sse = float(d2.sum())
    n = int(rv.sum())
    return float(np.sqrt(sse / n))


c3 = {}
for s in (2, 3, 4):
    mean_rmse = {'2': 578.24, '3': 722.25, '4': 774.86}[str(s)]
    lf = linear_fit_rmse(s)
    c3[str(s)] = dict(mean_rmse=mean_rmse, linear_rmse=round(lf, 2),
                      reduction=round(100 * (1 - lf / mean_rmse), 1))
    print('  s=%d 均值RMSE=%.2f  平面拟合RMSE=%.2f  降低%.1f%%' %
          (s, mean_rmse, lf, c3[str(s)]['reduction']), flush=True)
json.dump(c3, open(os.path.join(R, 'ablation_c3.json'), 'w'),
          ensure_ascii=False, indent=2)
print('[done] 总耗时 %.1f min' % ((time.time() - t0) / 60))
