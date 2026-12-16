import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
"""误差分解分析：均匀降采样与自适应八叉树的 RMSE 在高梯度区/均质区的分解。

回答：自适应方法的优势体现在哪里、量级多大。
输出：err_decomp.txt（打印）+ results/err_decomp.json
"""

import json
import sys
import time

import numpy as np

from octree_compression.evaluate import FastEval          # noqa: E402
import gcr_lean                        # noqa: E402

NPZ = r'D:\voxel\fast\out\full107m.npz'
SIG = 869.49

t0 = time.time()
ev = FastEval(NPZ, with_grad=True, with_values=True)
print('[load] %.0fs' % (time.time() - t0), flush=True)
values32 = ev.values.astype(np.float32)
nx, ny, nz = ev.nx, ev.ny, ev.nz

# 高梯度掩码（全格网梯度模值前10%，与 HGCR 定义一致）
ge = np.sqrt(ev.g[0] ** 2 + ev.g[1] ** 2 + ev.g[2] ** 2)
ge[~ev.valid] = np.nan
thr = np.nanpercentile(ge, 90)
hmask = (ge >= thr) & ev.valid
print('[mask] n_high=%d（加速引擎计算 %d）' % (int(hmask.sum()), ev.n_high), flush=True)
del ge, ev.g
ev.g = None

phys = 10.0 ** values32 - 1e-3


def rmse_split(recon_log):
    """返回 (整体RMSE, 高梯度区RMSE, 均质区RMSE)，物理空间，仅有效体素。"""
    ok = ev.valid & np.isfinite(recon_log)
    r = 10.0 ** recon_log - 1e-3
    d2 = (r[ok] - phys[ok]) ** 2
    h = hmask[ok]
    return (float(np.sqrt(d2.mean())),
            float(np.sqrt(d2[h].mean())),
            float(np.sqrt(d2[~h].mean())))


def block_means_padded(values32, valid, s):
    """s³ 分块对数均值（与 baseline_107m.py 计算方式相同）。"""
    nx, ny, nz = values32.shape
    px, py, pz = (-(-nx // s) * s, -(-ny // s) * s, -(-nz // s) * s)
    if (px, py, pz) != (nx, ny, nz):
        pad = np.full((px, py, pz), np.nan, dtype=np.float32)
        pad[:nx, :ny, :nz] = values32
        vpad = np.zeros((px, py, pz), dtype=bool)
        vpad[:nx, :ny, :nz] = valid
    else:
        pad, vpad = values32, valid
    bx, by, bz = px // s, py // s, pz // s
    r = pad.reshape(bx, s, by, s, bz, s)
    rv = vpad.reshape(bx, s, by, s, bz, s)
    cnt = rv.sum(axis=(1, 3, 5))
    with np.errstate(invalid='ignore'):
        ssum = np.where(rv, r, 0.0).sum(axis=(1, 3, 5), dtype=np.float64)
    with np.errstate(invalid='ignore', divide='ignore'):
        mean = np.where(cnt > 0, ssum / np.maximum(cnt, 1), np.nan)
    return mean.astype(np.float32), cnt.astype(np.int32), (bx, by, bz)


# ---------- 1) 均匀 2×2×2 ----------
t = time.time()
mean, cnt, _ = block_means_padded(values32, ev.valid, 2)
recon_u = np.repeat(np.repeat(np.repeat(mean, 2, 0), 2, 1), 2, 2)[:nx, :ny, :nz]
u_all, u_hi, u_lo = rmse_split(recon_u)
print('[uniform s=2] %.0fs  整体=%.2f  高梯度区=%.2f  均质区=%.2f' % (
    time.time() - t, u_all, u_hi, u_lo), flush=True)
del recon_u, mean, cnt

# ---------- 2) 自适应 iso-CR s=2（T_J=0.11604，CR≈8.0） ----------
W = (0.0685231166064812, 0.7977696076999287, 0.0286983093032359, 0.1050089663903542)
t = time.time()
isf = ev.finalize(ev.leaves(*W, 0.0, 0.1160424268245697, 1.0))
recon_a = gcr_lean.build_recon(ev, isf)
a_all, a_hi, a_lo = rmse_split(recon_a)
print('[iso-CR s=2] %.0fs  整体=%.2f  高梯度区=%.2f  均质区=%.2f' % (
    time.time() - t, a_all, a_hi, a_lo), flush=True)
del recon_a, isf

# ---------- 3) 推荐配置（T_J=0.12，CR=9.22） ----------
t = time.time()
isf = ev.finalize(ev.leaves(*W, 0.0, 0.12, 1.0))
recon_r = gcr_lean.build_recon(ev, isf)
r_all, r_hi, r_lo = rmse_split(recon_r)
print('[推荐配置] %.0fs  整体=%.2f  高梯度区=%.2f  均质区=%.2f' % (
    time.time() - t, r_all, r_hi, r_lo), flush=True)
del recon_r, isf

# ---------- 4) 均匀 3×3×3 对照 ----------
t = time.time()
mean, cnt, _ = block_means_padded(values32, ev.valid, 3)
recon_u3 = np.repeat(np.repeat(np.repeat(mean, 3, 0), 3, 1), 3, 2)[:nx, :ny, :nz]
u3_all, u3_hi, u3_lo = rmse_split(recon_u3)
print('[uniform s=3] %.0fs  整体=%.2f  高梯度区=%.2f  均质区=%.2f' % (
    time.time() - t, u3_all, u3_hi, u3_lo), flush=True)
del recon_u3, mean, cnt

out = dict(
    uniform2=dict(all=u_all, hi=u_hi, lo=u_lo),
    isoCR2=dict(all=a_all, hi=a_hi, lo=a_lo),
    recommended=dict(all=r_all, hi=r_hi, lo=r_lo),
    uniform3=dict(all=u3_all, hi=u3_hi, lo=u3_lo),
)
json.dump(out, open(r'D:\voxel\fast\results\err_decomp.json', 'w'),
          ensure_ascii=False, indent=2)
print(json.dumps(out, ensure_ascii=False, indent=2))
print('[done] 总耗时 %.0fs' % (time.time() - t0))
