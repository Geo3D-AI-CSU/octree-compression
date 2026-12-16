# -*- coding: utf-8 -*-
"""综合局部复杂度函数 compute_energy_functional 的单元测试。

兼容 pytest 与直接运行（python test_block_metrics.py）。
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from octree_compression.block_metrics import compute_energy_functional


def _stats():
    return {
        "max_val": 100.0,
        "min_val": 0.0,
        "max_std": 50.0,
        "max_grad": 100.0,
        "dx": 1.0, "dy": 1.0, "dz": 1.0,
    }


def test_too_few_valid_voxels_returns_inf():
    """有效体素少于 4 时直接返回 (inf, inf)。"""
    block = np.full((2, 2, 2), np.nan)
    block[0, 0, 0] = 1.0
    J, E = compute_energy_functional(block, _stats(), 1, 1, 1, 1, 0.0)
    assert np.isinf(J) and np.isinf(E)


def test_constant_block_has_zero_std_and_grad():
    """常数块：纯标准差权重下复杂度应为 0。"""
    block = np.full((4, 4, 4), 5.0)
    J, E = compute_energy_functional(block, _stats(), 0.0, 1.0, 0.0, 0.0, 0.0)
    assert abs(J) < 1e-9


def test_weight_normalization_is_scale_invariant():
    """权重仅相对比例起作用（内部会重归一化）。"""
    block = np.random.default_rng(0).normal(size=(4, 4, 4))
    J1, _ = compute_energy_functional(block, _stats(), 1, 1, 1, 1, 0.0)
    J2, _ = compute_energy_functional(block, _stats(), 3, 3, 3, 3, 0.0)
    assert abs(J1 - J2) < 1e-12


def test_high_contrast_block_has_larger_complexity():
    """属性波动大的块，其复杂度应高于平缓块。"""
    smooth = np.full((4, 4, 4), 5.0)
    rough = np.random.default_rng(1).uniform(0, 100, size=(4, 4, 4))
    Js, _ = compute_energy_functional(smooth, _stats(), 0.25, 0.25, 0.25, 0.25, 0.0)
    Jr, _ = compute_energy_functional(rough, _stats(), 0.25, 0.25, 0.25, 0.25, 0.0)
    assert Jr > Js


def test_nan_filled_gradient_does_not_leak():
    """含 NaN 的块：梯度差分前用有效均值临时填充，不应产生 NaN 复杂度。"""
    rng = np.random.default_rng(2)
    block = rng.normal(size=(4, 4, 4))
    block[0, 0, 0] = np.nan
    J, E = compute_energy_functional(block, _stats(), 0.25, 0.25, 0.25, 0.25, 0.0)
    assert np.isfinite(J) and np.isfinite(E)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    print("all tests passed")
