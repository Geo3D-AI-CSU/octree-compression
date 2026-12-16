import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
"""107M 单轨基线（早期计算方式）：均匀下采样 s=2/3/4 + 随机粗化空模型 + iso-CR。

均匀部分只依赖 values（内存 ~1.5GB，可与搜索并行）。
随机粗化/iso-CR 需要 FastEval，须等搜索结束后运行（--mode random / --mode isocr）。

指标计算方式（与加速引擎一致）：
  - 块代表值 = 块内对数均值（物理空间几何均值）
  - RMSE 在物理空间，对几何代表值
  - GCR = gcr_lean 精简估计器（步长2中心差分 + 等步长子格网，原始/重构同一估计器）
  - HGCR 计算方式 finest=2（早期：最高及次高分辨率层级）
  - σ_107M = 869.49 mD，PMAX = 999856.35 mD
"""

import argparse
import json
import sys
import time

import numpy as np


NPZ = r'D:\voxel\fast\out\full107m.npz'
SIG = 869.49
PMAX = 999856.35
OUT_JSON = r'D:\voxel\fast\results\baseline107m.json'


def load_values32():
    z = np.load(NPZ)
    values = z['values']                      # float64 (392,520,524) 对数空间
    packed = z['valid_mask']
    nv = 392 * 520 * 524
    valid = np.unpackbits(packed, count=nv).reshape(392, 520, 524).astype(bool)
    return values.astype(np.float32), valid


def block_means_padded(values32, valid, s):
    """按 s^3 分块求对数均值（几何代表值）；不足整块的边缘按有效体素归一。"""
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


def uniform_baseline(s, go_grads, meta):
    import gcr_lean
    values32, valid = load_values32()
    t0 = time.time()
    mean, cnt, shape = block_means_padded(values32, valid, s)
    n_valid = int(valid.sum())
    n_blocks = int((cnt > 0).sum())
    # 全格网 recon
    nx, ny, nz = values32.shape
    recon = np.repeat(np.repeat(np.repeat(mean, s, 0), s, 1), s, 2)[:nx, :ny, :nz]
    # RMSE（物理空间，几何代表值）
    n = 0
    s2 = 0.0
    for i in range(nx):
        rv = recon[i]
        vv = values32[i]
        ok = valid[i] & np.isfinite(rv)
        d = (10.0 ** rv[ok] - 1e-3) - (10.0 ** vv[ok] - 1e-3)
        n += d.size
        s2 += float(np.dot(d, d))
    rmse = float(np.sqrt(s2 / n))
    gr = gcr_lean.grad_sublattice(recon, meta['dx'], meta['dy'], meta['dz'])
    del recon
    gcr = gcr_lean.pearson(go_grads, gr)
    # HGCR@finest=2：均匀 s=2 全部为次高分辨率块 → 100%；s>2 全部 > 2 → 0%
    hgcr = 100.0 if s <= 2 else 0.0
    fine_vol = 100.0 if s <= 2 else 0.0
    cr = n_valid / n_blocks
    row = dict(s=s, CR=cr, blocks=n_blocks, RMSE=rmse, RMSE_sig=rmse / SIG,
               PSNR=float(20 * np.log10(PMAX / rmse)), GCR=gcr,
               HGCR=hgcr, fine_vol=fine_vol, HGCR_lift=1.0,
               Score=cr * gcr * hgcr / 100.0)
    del values32, valid
    print('[uniform s=%d] %.1fs  CR=%.3f RMSE=%.1f(%.3fσ) GCR=%.4f PSNR=%.2f Score=%.3f'
          % (s, time.time() - t0, row['CR'], rmse, row['RMSE_sig'], gcr, row['PSNR'], row['Score']),
          flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', default='uniform', choices=['uniform', 'random', 'isocr'])
    a = ap.parse_args()

    meta = json.load(open(NPZ + '.meta.json', encoding='utf-8'))

    if a.mode == 'uniform':
        # 原始场梯度（子格网）只算一次
        values32, valid = load_values32()
        go = gcr_grads_once(values32, meta)
        del values32, valid
        rows = []
        for s in (2, 3, 4):
            rows.append(uniform_baseline(s, go, meta))
        json.dump(rows, open(OUT_JSON, 'w', encoding='utf-8'),
                  ensure_ascii=False, indent=2)
        print('[ok] written', OUT_JSON, flush=True)


def gcr_grads_once(values32, meta):
    import gcr_lean
    return gcr_lean.grad_sublattice(values32, meta['dx'], meta['dy'], meta['dz'])


if __name__ == '__main__':
    main()
