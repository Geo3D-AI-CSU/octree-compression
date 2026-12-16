# -*- coding: utf-8 -*-
"""自适应八叉树三维地质属性体素模型压缩 (Adaptive Octree Compression)。

本包实现了论文《基于自适应八叉树和 Pareto 多目标优化的三维地质属性模型压缩》中的算法。
代码分两个部分：

1. 算法主实现（与论文公式一一对应，最适合阅读）
   - :mod:`octree_compression.voxel_grid`     —— 1.1 数据预处理与三维格网映射
   - :mod:`octree_compression.block_metrics`  —— 1.2 局部属性误差与综合复杂度度量
   - :mod:`octree_compression.octree_coarsen` —— 1.3 自适应八叉树体素合并规则
   - :mod:`octree_compression.utils`          —— 1.4 评估指标 (CR/RMSE/PSNR/GCR/HGCR)

2. 高性能向量化引擎（让 1.5 万组权重搜索在上亿体素上可行）
   - :mod:`octree_compression.blockfeat`      —— 逐块四维归一化特征的批量计算
   - :mod:`octree_compression.precompute`     —— 按块尺寸分层、自底向上的特征预计算
   - :mod:`octree_compression.evaluate`       —— 基于预计算特征的快速八叉树评估

命令行驱动脚本位于 :mod:`octree_compression.scripts`，测试位于
:mod:`octree_compression.tests`。
"""

__version__ = "1.0.0"

from . import voxel_grid
from . import block_metrics
from . import octree_coarsen
from . import utils
from . import blockfeat
from . import precompute
from . import evaluate

from .voxel_grid import VoxelGrid
from .block_metrics import compute_energy_functional
from .octree_coarsen import OctreeCoarsen
from .utils import evaluate_and_save, _gradient_matching_dense

__all__ = [
    "VoxelGrid",
    "compute_energy_functional",
    "OctreeCoarsen",
    "evaluate_and_save",
    "_gradient_matching_dense",
    "voxel_grid",
    "block_metrics",
    "octree_coarsen",
    "utils",
    "blockfeat",
    "precompute",
    "evaluate",
    "__version__",
]
