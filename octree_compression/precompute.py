"""按块尺寸分层、自底向上的特征预计算。

产物：每一层每个块的四个 norm + norm_mse + valid_ratio + mean + cnt + 物理空间一阶/二阶和。
这些量与权重 w 无关，算一次即可反复用于权重搜索。

仅读取 voxel_grid 模块，不做任何修改。
"""

import os
import sys
import time

import numpy as np

from .voxel_grid import VoxelGrid          # noqa: E402
from .blockfeat import block_norms, block_norms_stream   # noqa: E402

STREAM_THRESHOLD = 8_000_000      # 单块体素数超过此值改用流式计算

KEYS = ['norm_grad', 'norm_std', 'norm_entropy', 'norm_structure',
        'norm_mse', 'valid_ratio', 'mean', 'cnt', 'sum_p', 'sum_p2', 'sse_b', 'degen']


def _phys(v, use_log):
    if use_log:
        return np.power(10.0, v) - 1e-3
    return v


def _level_shapes(nx, ny, nz, s):
    """该层的块索引范围 N*，以及完整（未被边界截断）的块数 M*。"""
    N = (-(-nx // s), -(-ny // s), -(-nz // s))
    M = (nx // s, ny // s, nz // s)
    return N, M


def _phys_sums(pb, rec, target_voxels=8_000_000):
    """物理空间的一阶和、二阶和、重构误差平方和（沿 x 分块累加，内存可控）。"""
    sx = pb.shape[0]
    per_x = max(1, pb.size // max(1, sx))
    xchunk = max(1, int(target_voxels // max(1, per_x)))
    sp = sp2 = sse = 0.0
    i = 0
    while i < sx:
        j = min(sx, i + xchunk)
        c = pb[i:j]
        v = ~np.isnan(c)
        if v.any():
            cc = np.where(v, c, 0.0)
            sp += float(cc.sum())
            sp2 += float((cc * cc).sum())
            dd = np.where(v, c - rec, 0.0)
            sse += float((dd * dd).sum())
        i = j
    return sp, sp2, sse


def _upsum(prev, N):
    """把上一层的计数按 2x2x2 聚合到本层块网格（越界处补 0）。"""
    tgt = (2 * N[0], 2 * N[1], 2 * N[2])
    a = np.zeros(tgt, dtype=prev.dtype)
    a[:prev.shape[0], :prev.shape[1], :prev.shape[2]] = prev
    return (a.reshape(N[0], 2, N[1], 2, N[2], 2)
             .transpose(0, 2, 4, 1, 3, 5).sum(axis=(3, 4, 5)))


def _to_blocks(sub, nbx, My, Mz, s):
    """(nbx*s, My*s, Mz*s) -> (nbx*My*Mz, s, s, s)"""
    return (sub.reshape(nbx, s, My, s, Mz, s)
               .transpose(0, 2, 4, 1, 3, 5)
               .reshape(-1, s, s, s))


def precompute_level(values, P, s, N, M, dx, dy, dz, max_std, max_grad,
                     use_log, chunk_voxels=8_000_000):
    nx, ny, nz = values.shape
    Nx, Ny, Nz = N
    Mx, My, Mz = M

    out = {k: np.empty((Nx, Ny, Nz), dtype=np.float64) for k in KEYS}

    # ---------- 完整块：批量 ----------
    if Mx > 0 and My > 0 and Mz > 0:
        n_per_chunk = max(1, int(chunk_voxels // (s * s * s)))
        for i0 in range(0, Mx, n_per_chunk):
            i1 = min(Mx, i0 + n_per_chunk)
            nbx = i1 - i0
            sub = values[i0 * s:i1 * s, :My * s, :Mz * s]
            V = _to_blocks(sub, nbx, My, Mz, s)

            r = block_norms(V, dx, dy, dz, max_std, max_grad)

            subp = P[i0 * s:i1 * s, :My * s, :Mz * s]
            Pb = _to_blocks(subp, nbx, My, Mz, s)
            vp = ~np.isnan(Pb)
            p2 = np.where(vp, Pb * Pb, 0.0).sum(axis=(1, 2, 3))
            p1 = np.where(vp, Pb, 0.0).sum(axis=(1, 2, 3))
            # 块内重构误差平方和（物理空间），直接累加避免大数相消
            rec = _phys(r['mean'], use_log)
            sse = np.where(vp, (Pb - rec[:, None, None, None]) ** 2, 0.0).sum(axis=(1, 2, 3))
            del Pb, vp, subp, sub, V

            shape3 = (nbx, My, Mz)
            for k in KEYS:
                if k == 'sum_p':
                    out[k][i0:i1, :My, :Mz] = p1.reshape(shape3)
                elif k == 'sum_p2':
                    out[k][i0:i1, :My, :Mz] = p2.reshape(shape3)
                elif k == 'sse_b':
                    out[k][i0:i1, :My, :Mz] = sse.reshape(shape3)
                else:
                    out[k][i0:i1, :My, :Mz] = r[k].reshape(shape3)
            del r

    # ---------- 被边界截断的块：慢路径（数量很少）----------
    n_slow = 0
    for i in range(Nx):
        for j in range(Ny):
            for k in range(Nz):
                if i < Mx and j < My and k < Mz:
                    continue
                blk = values[i * s:(i + 1) * s, j * s:(j + 1) * s, k * s:(k + 1) * s]
                if blk.size > STREAM_THRESHOLD:
                    r = block_norms_stream(blk[None, ...], dx, dy, dz, max_std, max_grad)
                else:
                    r = block_norms(blk[None, ...], dx, dy, dz, max_std, max_grad)
                pb = P[i * s:(i + 1) * s, j * s:(j + 1) * s, k * s:(k + 1) * s]
                rec = float(_phys(r['mean'][0], use_log))
                sp, sp2, sseb = _phys_sums(pb, rec)
                del blk, pb
                for key in ('norm_grad', 'norm_std', 'norm_entropy', 'norm_structure',
                            'norm_mse', 'valid_ratio', 'mean', 'cnt', 'degen'):
                    out[key][i, j, k] = r[key][0]
                out['sum_p'][i, j, k] = sp
                out['sum_p2'][i, j, k] = sp2
                out['sse_b'][i, j, k] = sseb
                n_slow += 1
    return out, n_slow


def _global_stats(values, dx, dy, dz):
    """与 VoxelGrid._compute_global_stats 完全一致的归一化统计量。"""
    v = values[~np.isnan(values)]
    rng = float(np.max(v) - np.min(v))
    mstd = rng / 2.0 if rng > 0 else 1.0
    ms = min(dx, dy, dz)
    return mstd, (rng / ms if ms > 0 else 1.0)


def precompute_grid(values, spacing, octree_size, use_log, out_path,
                    chunk_voxels=8_000_000, verbose=True, origin=(0.0, 0.0, 0.0)):
    """直接在给定网格上做预计算（供已聚合到内存的降采样档位使用）。"""
    t0 = time.time()
    nx, ny, nz = values.shape
    dx, dy, dz = spacing
    max_std, max_grad = _global_stats(values, dx, dy, dz)
    return _precompute_core(values, (nx, ny, nz), (dx, dy, dz), octree_size,
                            max_std, max_grad, use_log, out_path,
                            chunk_voxels, verbose, origin, t0)


def precompute(csv_path, attr, use_log, out_path, chunk_voxels=8_000_000, verbose=True):
    gm = VoxelGrid(csv_path, attr, use_log=use_log)
    values, origin, spacing, octree_size, stats = gm.get_voxel_data()
    nx, ny, nz = values.shape
    dx, dy, dz = spacing
    return _precompute_core(values, (nx, ny, nz), (dx, dy, dz), octree_size,
                            stats['max_std'], stats['max_grad'], use_log, out_path,
                            chunk_voxels, verbose, origin, time.time())


def _precompute_core(values, shape, spacing, octree_size,
                     max_std, max_grad, use_log, out_path,
                     chunk_voxels, verbose, origin, t0):
    nx, ny, nz = shape
    dx, dy, dz = spacing

    if verbose:
        print(f'[*] 网格 {nx}x{ny}x{nz} = {nx*ny*nz:,}，octree_size={octree_size}')
        print(f'[*] max_std={max_std:.6g}  max_grad={max_grad:.6g}  '
              f'dx,dy,dz={dx},{dy},{dz}')

    P = _phys(values, use_log)          # 物理空间值，用于 RMSE

    Lmax = int(round(np.log2(octree_size)))
    payload = {}
    meta = dict(nx=nx, ny=ny, nz=nz, dx=float(dx), dy=float(dy), dz=float(dz),
                max_std=float(max_std), max_grad=float(max_grad),
                octree_size=int(octree_size), use_log=int(bool(use_log)),
                origin=[float(o) for o in origin], Lmax=Lmax)

    vm = ~np.isnan(values)
    payload['valid_mask'] = np.packbits(vm)
    payload['values'] = values            # 供完整评估（GCR / 逐块 Local GCR）使用
    meta['n_valid'] = int(np.count_nonzero(vm))

    total_slow = 0
    for L in range(1, Lmax + 1):
        s = 1 << L
        N, M = _level_shapes(nx, ny, nz, s)
        ts = time.time()
        out, n_slow = precompute_level(values, P, s, N, M, dx, dy, dz,
                                       max_std, max_grad, use_log, chunk_voxels)
        total_slow += n_slow
        for k in KEYS:
            payload[f'L{L}_{k}'] = out[k]
        if verbose:
            nb = N[0] * N[1] * N[2]
            print(f'    L={L:2d} s={s:5d}  块数={nb:>11,}  慢路径={n_slow:>5d}  '
                  f'{time.time()-ts:6.1f}s')
            sys.stdout.flush()

    del P
    if verbose:
        print(f'[*] 慢路径块合计 {total_slow:,}')

    # ---- HGCR 所需：全局梯度能量与 top-10% 掩码 ----
    if verbose:
        print('[*] 计算全局梯度能量（HGCR 用）...')
        sys.stdout.flush()
    from .utils import _gradient_matching_dense
    g = _gradient_matching_dense(values, dx, dy, dz, octree_size)
    # 原始梯度场与权重无关，存下来供 Global GCR 复用（避免每次重算）
    payload['g0'] = np.ascontiguousarray(g[0])
    payload['g1'] = np.ascontiguousarray(g[1])
    payload['g2'] = np.ascontiguousarray(g[2])
    ge = g[0] * g[0]
    ge += g[1] * g[1]
    ge += g[2] * g[2]
    np.sqrt(ge, out=ge)          # 逐步累加，避免同时存在 3 个 854MB 临时数组
    del g
    p90 = np.nanpercentile(ge[vm], 90)
    high = vm & (ge >= p90)              # NaN 参与比较得 False，与原版一致
    payload['high_grad_mask'] = np.packbits(high)
    meta['p90_grad_energy'] = float(p90)
    meta['n_high_grad'] = int(np.count_nonzero(high))

    # 梯度能量（无效体素记 0），供能量加权的 HGCR / GESR 使用
    E0 = np.where(vm, ge, 0.0)
    np.nan_to_num(E0, copy=False, nan=0.0)   # 高侧边界体素梯度为 NaN，按 0 计入
    HE0 = E0 * high                      # 仅高梯度体素的能量
    del ge
    meta['e_all'] = float(E0.sum())
    meta['e_high'] = float(HE0.sum())

    # 每个块内的层级聚合：计数 + 能量，HGCR / GESR 无需每次重建 level_grid
    if verbose:
        print('[*] 层级聚合高梯度体素计数与梯度能量...')
        sys.stdout.flush()
    cur_h = high.astype(np.int32)        # 计数用整型，省一半内存
    cur_e = E0                           # 全体素梯度能量
    cur_he = HE0                         # 高梯度体素梯度能量
    payload['H0'] = cur_h
    payload['E0'] = cur_e
    payload['HE0'] = cur_he
    for L in range(1, Lmax + 1):
        s = 1 << L
        N, _ = _level_shapes(nx, ny, nz, s)
        cur_h = _upsum(cur_h, N)
        cur_e = _upsum(cur_e, N)
        cur_he = _upsum(cur_he, N)
        payload[f'H{L}'] = cur_h
        payload[f'E{L}'] = cur_e
        payload[f'HE{L}'] = cur_he
    del vm, high, cur_h, cur_e, cur_he, E0, HE0

    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    np.savez(out_path, **payload)
    with open(out_path + '.meta.json', 'w', encoding='utf-8') as f:
        import json
        json.dump(meta, f, ensure_ascii=False, indent=2)
    if verbose:
        print(f'[*] 已保存 {out_path}  ({time.time()-t0:.1f}s)')
    return out_path, meta


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', default=None)
    ap.add_argument('--npy', default=None,
                    help='直接读取已聚合好的 .npy 网格（跳过 CSV/parquet 解析）')
    ap.add_argument('--spacing', default=None,
                    help='配合 --npy 使用，三个方向的间距，逗号分隔')
    ap.add_argument('--attr', default='PERM')
    ap.add_argument('--out', required=True)
    ap.add_argument('--use_log', action='store_true')
    ap.add_argument('--chunk_voxels', type=int, default=8_000_000)
    a = ap.parse_args()

    if a.npy:
        vals = np.load(a.npy)
        sp = [float(x) for x in a.spacing.split(',')]
        md = int(max(vals.shape))
        ots = 1
        while ots < md:
            ots *= 2
        print(f'[*] 已载入 {a.npy}：{vals.shape}，spacing={sp}')
        precompute_grid(vals, tuple(sp), ots, a.use_log, a.out, a.chunk_voxels)
    else:
        precompute(a.csv, a.attr, a.use_log, a.out, a.chunk_voxels)
