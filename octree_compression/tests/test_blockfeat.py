import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
"""单元测试：批量特征计算 vs 原 lean 版 compute_energy_functional（逐位比对）。"""

import sys
import numpy as np


from octree_compression.block_metrics import compute_energy_functional  # 原版（只读引用）
from octree_compression.blockfeat import block_norms

rng = np.random.default_rng(20261022)

DX, DY, DZ = 12.5, 12.5, 2.0
MAX_STD, MAX_GRAD = 3.1, 40.0

W_ONE = {
    'grad':    (1.0, 0.0, 0.0, 0.0),
    'std':     (0.0, 1.0, 0.0, 0.0),
    'entropy': (0.0, 0.0, 1.0, 0.0),
    'structure': (0.0, 0.0, 0.0, 1.0),
}


def make_batch(B, s, nan_frac, rng):
    V = rng.normal(1.5, 0.8, size=(B, s, s, s))
    if nan_frac > 0:
        m = rng.random((B, s, s, s)) < nan_frac
        V[m] = np.nan
    # 混入一些"块内恒定"和"有效数不足"的退化块，覆盖分支
    if B > 4:
        V[0] = V[0].flat[0]
        V[1][:] = np.nan
        V[2].flat[:3] = np.nan
    return V


def run_case(s, nan_frac, B=200):
    V = make_batch(B, s, nan_frac, rng)
    stats = {'max_std': MAX_STD, 'max_grad': MAX_GRAD, 'dx': DX, 'dy': DY, 'dz': DZ}

    got = block_norms(V, DX, DY, DZ, MAX_STD, MAX_GRAD)

    ref = {k: np.empty(B) for k in W_ONE}
    ref['mse'] = np.empty(B)
    for i in range(B):
        for k, w in W_ONE.items():
            j, e = compute_energy_functional(V[i], stats, w[0], w[1], w[2], w[3], 0.0)
            ref[k][i] = j
            if k == 'grad':
                ref['mse'][i] = e

    print(f'\n=== size={s}  nan_frac={nan_frac} ===')
    worst = 0.0
    for key, mine in [('norm_grad', got['norm_grad']),
                      ('norm_std', got['norm_std']),
                      ('norm_entropy', got['norm_entropy']),
                      ('norm_structure', got['norm_structure']),
                      ('norm_mse', got['norm_mse'])]:
        r = ref['mse'] if key == 'norm_mse' else ref[key.replace('norm_', '')]
        a, b = np.asarray(mine, float), np.asarray(r, float)
        both_inf = np.isinf(a) & np.isinf(b)
        finite = ~(np.isinf(a) | np.isinf(b) | np.isnan(a) | np.isnan(b))
        d = np.abs(a[finite] - b[finite])
        mx = d.max() if d.size else 0.0
        worst = max(worst, mx)
        n_inf_mismatch = int((np.isinf(a) ^ np.isinf(b)).sum())
        print(f'  {key:14s} 最大绝对差={mx:.3e}  inf不一致={n_inf_mismatch}  '
              f'两者皆inf={int(both_inf.sum())}')
    return worst


if __name__ == '__main__':
    overall = 0.0
    for s in (2, 4, 8, 16):
        for nf in (0.0, 0.25):
            overall = max(overall, run_case(s, nf))
    print(f'\n总体最大绝对差 = {overall:.3e}')
    print('PASS' if overall < 1e-9 else 'FAIL')
