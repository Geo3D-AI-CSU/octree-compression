import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
"""一致性测试：流式路径 vs 常规批量路径，必须给出相同结果。"""

import sys
import numpy as np

from octree_compression.blockfeat import block_norms, block_norms_stream

rng = np.random.default_rng(7)
DX, DY, DZ = 5.55775, 5.55775, 5.55775
MAX_STD, MAX_GRAD = 4.98293, 1.79315

worst = 0.0
for (sx, sy, sz) in [(2, 2, 2), (196, 260, 262), (97, 51, 37), (31, 200, 40)]:
    V = rng.normal(1.5, 0.8, size=(1, sx, sy, sz))
    m = rng.random((1, sx, sy, sz)) < 0.05
    V[m] = np.nan
    a = block_norms(V, DX, DY, DZ, MAX_STD, MAX_GRAD)
    b = block_norms_stream(V, DX, DY, DZ, MAX_STD, MAX_GRAD, target_voxels=1_000_000)
    print(f'块 {sx}x{sy}x{sz} = {sx*sy*sz:,}')
    for k in ('norm_grad', 'norm_std', 'norm_entropy', 'norm_structure',
              'norm_mse', 'valid_ratio', 'mean', 'cnt'):
        d = abs(float(a[k][0]) - float(b[k][0]))
        worst = max(worst, d)
        print(f'   {k:16s} 批量={float(a[k][0]):.12f}  流式={float(b[k][0]):.12f}  差={d:.3e}')

print(f'\n总体最大差 = {worst:.3e}')
print('PASS' if worst < 1e-9 else 'FAIL')
