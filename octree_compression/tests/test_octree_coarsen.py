# -*- coding: utf-8 -*-
"""自适应八叉树体素合并的端到端冒烟测试。

兼容 pytest 与直接运行（python test_octree_coarsen.py）。
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from octree_compression.octree_coarsen import OctreeCoarsen

# 论文推荐配置（表1）
W_GRAD, W_STD, W_ENTROPY, W_STRUCTURE = 0.0685, 0.7978, 0.0287, 0.1050
T_J = 0.12


def _make_stats(arr):
    v = arr[~np.isnan(arr)]
    rng = float(v.max() - v.min())
    return {
        "max_val": float(v.max()),
        "min_val": float(v.min()),
        "max_std": rng / 2.0 if rng > 0 else 1.0,
        "max_grad": rng / 1.0 if rng > 0 else 1.0,
        "dx": 1.0, "dy": 1.0, "dz": 1.0,
    }


def _smooth_field(shape, seed=0):
    """生成具有空间结构的平滑场（避免整场合并，更贴近真实数据）。"""
    from scipy.ndimage import gaussian_filter
    rng = np.random.default_rng(seed)
    w = rng.normal(size=shape)
    u = gaussian_filter(w, sigma=1.5, mode="reflect")
    return (u - u.mean()) / (u.std() + 1e-9)


def test_octree_produces_compressed_blocks():
    """平滑场应被部分合并，块数为 2 的幂尺寸且全部有限。"""
    arr = _smooth_field((16, 16, 16))
    octree = OctreeCoarsen(arr, _make_stats(arr),
                           W_GRAD, W_STD, W_ENTROPY, W_STRUCTURE, 0.0,
                           threshold_J=T_J, threshold_E=1.0, max_print=0)
    octree.build(0, 0, 0, 16)
    blocks = octree.get_blocks()

    assert len(blocks) > 0
    assert len(blocks) < arr.size, "平滑场应产生压缩（块数 < 体素数）"
    for (x, y, z, size, val) in blocks:
        assert size in (1, 2, 4, 8, 16)
        assert size & (size - 1) == 0, "块尺寸应为 2 的幂"
        assert np.isfinite(val), "块代表值应为有限数"
        assert 0 <= x < 16 and 0 <= y < 16 and 0 <= z < 16


def test_high_variation_field_keeps_more_detail():
    """高波动场应比平缓场保留更多细块（更少的合并）。"""
    smooth = np.full((16, 16, 16), 3.0) + np.random.default_rng(1).normal(0, 0.01, (16, 16, 16))
    rough = np.random.default_rng(1).normal(0, 10.0, (16, 16, 16))

    def n_blocks(a):
        o = OctreeCoarsen(a, _make_stats(a), W_GRAD, W_STD, W_ENTROPY, W_STRUCTURE,
                          0.0, threshold_J=T_J, threshold_E=1.0, max_print=0)
        o.build(0, 0, 0, 16)
        return len(o.get_blocks())

    assert n_blocks(rough) >= n_blocks(smooth)


def test_nan_boundary_is_preserved():
    """含 NaN 的区域不应被当作有效数据合并，NaN 体素不产生块。"""
    arr = _smooth_field((16, 16, 16))
    arr[0, :, :] = np.nan  # 整片 x=0 层无效
    octree = OctreeCoarsen(arr, _make_stats(arr),
                           W_GRAD, W_STD, W_ENTROPY, W_STRUCTURE, 0.0,
                           threshold_J=T_J, threshold_E=1.0, max_print=0)
    octree.build(0, 0, 0, 16)
    blocks = octree.get_blocks()
    for (x, y, z, size, val) in blocks:
        assert not np.isnan(val)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    print("all tests passed")
