import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
"""内存精简的 GCR 估计器（107M 单轨重制用）。

思路：
  - 不加载 g0/g1/g2（3×854MB float64），梯度一律用步长2中心差分从 values 现算，
    原始场与重构场用同一估计器 → 计算方式一致。
  - 在等步长抽样子格网（每分量约1.3×10⁷样本）上做 Pearson；三分量按分量配对
    累加，等价于 z-score 拼接后的全局相关。
  - 流式累加 n/Σx/Σy/Σx²/Σy²/Σxy，不物化拼接数组。
内存峰值 ≈ FastEval(无grad) + values(float32) + recon(float32)。
"""

import sys

import numpy as np



def build_recon(ev, isf, dtype=np.float32):
    """按叶块层级重构属性场（对数空间值）。"""
    nx, ny, nz = ev.nx, ev.ny, ev.nz
    recon = np.full((nx, ny, nz), np.nan, dtype=dtype)
    for L in range(ev.Lmax):
        m = isf[L]
        if not m.any():
            continue
        s = 1 << L
        up = np.repeat(np.repeat(np.repeat(m, s, 0), s, 1), s, 2)[:nx, :ny, :nz]
        if L == 0:
            recon[up] = ev.values[up]
        else:
            mv = np.repeat(np.repeat(np.repeat(ev.f[L]['mean'], s, 0), s, 1), s, 2)
            recon[up] = mv[:nx, :ny, :nz][up].astype(dtype)
            del mv
        del up
    return recon


def grad_sublattice(a, dx, dy, dz):
    """三分量步长2中心差分（每分量约 (M/2)^3 样本，含边界裁剪）。

    gx 定义在 x∈{2,4,...,Mx-4}（中心点），y,z∈{2,4,...}；其余分量同理。
    原始场与重构场调用同一函数 → 估计器匹配。
    """
    gx = (a[4::2, 2::2, 2::2] - a[:-4:2, 2::2, 2::2]) / (4.0 * dx)
    gy = (a[2::2, 4::2, 2::2] - a[2::2, :-4:2, 2::2]) / (4.0 * dy)
    gz = (a[2::2, 2::2, 4::2] - a[2::2, 2::2, :-4:2]) / (4.0 * dz)
    return gx, gy, gz


def pearson(go3, gr3):
    """按分量配对的流式 Pearson（等价于三分量 z-score 拼接后的相关）。"""
    n = 0
    sa = sb = saa = sbb = sab = 0.0
    for a, b in zip(go3, gr3):
        a = np.asarray(a, dtype=np.float64).ravel()
        b = np.asarray(b, dtype=np.float64).ravel()
        ok = np.isfinite(a) & np.isfinite(b)
        a = a[ok]
        b = b[ok]
        n += a.size
        sa += a.sum()
        sb += b.sum()
        saa += np.dot(a, a)
        sbb += np.dot(b, b)
        sab += np.dot(a, b)
    if n == 0:
        return float('nan')
    cov = sab / n - (sa / n) * (sb / n)
    va = saa / n - (sa / n) ** 2
    vb = sbb / n - (sb / n) ** 2
    return float(cov / np.sqrt(va * vb)) if va > 0 and vb > 0 else float('nan')


def rmse_stream(recon, values, valid):
    """全格网 RMSE（物理空间，逐切片流式）。recon/values 为对数空间。"""
    n = 0
    s2 = 0.0
    for i in range(recon.shape[0]):
        r = recon[i]
        v = values[i]
        ok = valid[i] & np.isfinite(r) & np.isfinite(v)
        d = (10.0 ** r[ok] - 1e-3) - (10.0 ** v[ok] - 1e-3)
        n += d.size
        s2 += float(np.dot(d, d))
    return float(np.sqrt(s2 / n)) if n else float('nan')


def gcr_sublattice(ev, isf, values32, valid):
    """给定叶结构，返回 (GCR, 全格网RMSE物理空间)。"""
    dx, dy, dz = ev.meta['dx'], ev.meta['dy'], ev.meta['dz']
    recon = build_recon(ev, isf)
    go = grad_sublattice(values32, dx, dy, dz)
    gr = grad_sublattice(recon, dx, dy, dz)
    g = pearson(go, gr)
    rmse = rmse_stream(recon, values32, valid)
    del recon
    return g, rmse
