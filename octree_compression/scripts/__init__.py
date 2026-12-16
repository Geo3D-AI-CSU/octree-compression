# -*- coding: utf-8 -*-
"""实验与复现脚本。

每个脚本均可独立运行，例如从仓库根目录：

    python -m octree_compression.scripts.run_coarsen --csv data/database/sample_grid.csv ...

或直接：

    python octree_compression/scripts/run_coarsen.py --csv ...

脚本顶部会自动把仓库根目录加入 ``sys.path``，因此无需额外安装即可导入
``octree_compression`` 包。
"""
