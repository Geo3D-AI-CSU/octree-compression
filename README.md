# 自适应八叉树三维地质属性体素模型压缩

基于**自适应八叉树**与 **Pareto 多目标优化**的三维地质属性（孔隙度、渗透率等）体素模型压缩方法。配套论文：《基于自适应八叉树和 Pareto 多目标优化的三维地质属性模型压缩》。

在一个渗透率模型（392×520×524，约 1.07 亿体素，体素间距 5.56 m）上，推荐配置取得 **CR = 9.22**（数据压缩约 9 倍）、**RMSE = 535.31 mD（0.616σ）**、**PSNR = 65.43 dB**、**GCR = 0.977**、**HGCR = 66.37%**；与同等压缩比的均匀降采样相比，RMSE 降低 10.9%（CR=8.0）与 5.3%（CR=26.7），其中高梯度区误差降低 53.9%。

## 算法简介

三维地质模型由大量体素（voxel，记录单个属性值——如渗透率——的最小立方体单元）组成。随着建模精度提高，体素数量可达到上亿个，存储和传输压力很大。

本方法做的是**有选择地压缩**：对属性变化平缓、可用单个平均值近似的大片区域进行合并；对属性变化剧烈的位置（如矿化富集带、断层附近）保留更细的划分。这样在减少数据量的同时，避免丢失关键地质特征。

用来组织这种多种尺度划分的数据结构是**八叉树（octree）**：从整体立方体出发，每次沿三个坐标方向对半切分为 8 个子块，逐层细分。具体"哪些块可以合并"由论文定义的**综合局部复杂度函数**（融合梯度强度、标准差、信息熵、方向结构四个指标）判定，并受**复杂度阈值**与**父子一致性**两条规则约束。

## 目录结构

```
octree-compression/
├── octree_compression/          # Python 根包（算法源代码）
│   ├── voxel_grid.py            # 1.1 数据预处理与三维格网映射（VoxelGrid）
│   ├── block_metrics.py         # 1.2 综合局部复杂度函数（compute_energy_functional）
│   ├── octree_coarsen.py        # 1.3 自适应八叉树合并规则（OctreeCoarsen）
│   ├── utils.py                 # 1.4 评估指标 CR/RMSE/PSNR/GCR/HGCR
│   ├── blockfeat.py             # 向量化逐块特征计算（加速引擎）
│   ├── precompute.py            # 按块尺寸分层、自底向上的特征预计算
│   ├── evaluate.py              # 基于预计算特征的快速八叉树评估（FastEval）
│   ├── scripts/                 # 实验与复现脚本
│   └── tests/                   # 测试代码
├── docs/                        # 文档
│   ├── 三维地质属性模型的自适应八叉树压缩.docx   # 论文电子版（Word）
│   ├── 我的 EndNote 个人图书馆 .enl / .Data    # EndNote 参考文献库
│   ├── Figures/                 # 论文图件（图1~图10）
│   ├── index.rst / modules.rst  # Sphinx 文档入口
│   └── README.md
├── data/                        # 数据
│   ├── config.ini               # 复现实验的配置（推荐权重/阈值等）
│   └── database/                # 原始/中间/结果数据（大文件不入库，见 data/README.md）
├── requirements.txt
├── setup.py
├── README.md
└── .gitignore
```

## 快速开始

```bash
# 1. 安装依赖
pip install -e .

# 2. 在示例数据上运行一次完整压缩（推荐配置）
python octree_compression/scripts/run_coarsen.py \
    --csv data/database/sample_grid.csv \
    --output output/sample_blocks.csv \
    --attr PERM --use_log \
    --threshold_J 0.12 --threshold_E 1.0 \
    --w_grad 0.0685 --w_std 0.7978 --w_entropy 0.0287 --w_structure 0.1050 \
    --penalty_coef 0.0

# 3. 运行测试
python octree_compression/tests/test_block_metrics.py
python octree_compression/tests/test_octree_coarsen.py
```

> Windows 终端中文乱码时，可先执行 `set PYTHONUTF8=1` 或 `set PYTHONIOENCODING=utf-8`（仅影响控制台显示，不影响输出文件）。

## 算法概述（与论文章节对应）

| 论文章节 | 内容 | 代码位置 |
|---|---|---|
| 1.1 | 数据预处理：线性记录 → 三维数组、对数变换、有效性掩码 | `voxel_grid.py` |
| 1.2 | 综合局部复杂度 C(B)：融合归一化标准差、平均梯度强度、信息熵、方向无序度（结构张量） | `block_metrics.py` |
| 1.3 | 自底向上递归合并：复杂度阈值 + 父子一致性双重约束 | `octree_coarsen.py` |
| 1.4 | 评估指标：CR、RMSE、PSNR、GCR、HGCR | `utils.py` |
| 2.x | 两阶段 15000 组权重搜索、可行域筛选、Pareto 前沿 | `scripts/search.py`、`stage2_107m.py`、`pareto.py`、`feasible_gcr.py` |
| 3.x | 基线对照（均匀/随机粗化）、误差分解、消融 | `scripts/baseline_107m.py`、`err_decomp.py`、`iso_rmse107m.py`、`ablate_indicator.py` |

## 代码分成两个部分

**① 算法主实现（`octree_compression/`）**

即 `voxel_grid.py`、`block_metrics.py`、`octree_coarsen.py`、`utils.py` 四个文件，与论文公式一一对应，最适合理解和复现。实现上只分配实际数据尺寸的内存（不把网格补成 2 的幂），因此能处理上亿体素。

**② 向量化加速引擎（`blockfeat.py` / `precompute.py` / `evaluate.py`）**

论文第二章要做 15000 组权重的随机搜索——即把同一套数据用 15000 种不同的参数各压缩一遍。若每次都从头算，速度不可接受。这三个文件的做法是：把与参数无关的特征（每个块的四个归一化指标等）**提前一次性批量算好**存成 `.npz`，换一组参数只做"加权求和 + 自底向上传播"这一轻量运算，从而让 15000 组搜索在上亿体素上也能跑完。

## 复现论文实验

完整复现需先获得数据（见 `data/README.md`）。主要流程：

```bash
# ① 用 octree_expand.py 把原始数据（约 167 万体素）4 倍细分扩展成上亿体素数据
python octree_compression/scripts/octree_expand.py

# ② 预计算特征（生成 *.npz，与参数无关，只算一次）
python octree_compression/precompute.py --csv <数据.csv> --attr PERM --use_log --out out/full.npz

# ③ 第一阶段 5000 组 Dirichlet 随机搜索
python octree_compression/scripts/search.py --npz out/full.npz --n 5000 --thresholds 0.12 --finest 4 --out results/full_0.12.csv

# ④ 第二阶段低熵区定向加密采样 10000 组
python octree_compression/scripts/stage2_107m.py

# ⑤ Pareto 前沿 + 可行域筛选 + 推荐配置
python octree_compression/scripts/pareto.py
python octree_compression/scripts/feasible_gcr.py

# ⑥ 基线对照（均匀降采样 / 随机粗化 / 等压缩比 / 等误差）
python octree_compression/scripts/baseline_107m.py

# ⑦ 论文配图
python octree_compression/scripts/figs4_107m.py
```

各脚本在文件头部均有说明，并保留了论文中的固定常量（数据标准差、峰值、推荐权重等），可直接对照论文核对数字。最终参数以 `data/config.ini` 为准。

## scripts/ 脚本清单

`octree_compression/scripts/` 下的脚本均可独立运行（每个脚本头部会自动把仓库根目录加入 `sys.path`，因此无需额外安装即可导入包）。按用途分组如下：

### 命令行入口

| 脚本 | 作用 |
|---|---|
| `run_coarsen.py` | **主入口**。读入一个体素数据文件（CSV/Parquet），跑一次完整的自适应八叉树压缩，输出"分块结果 CSV"和"指标汇总 CSV"（CR/RMSE/PSNR/GCR/HGCR 等）。对应论文 1.1–1.4 的参考实现。 |

### 数据生成

| 脚本 | 作用 |
|---|---|
| `octree_expand.py` | 把原始数据（约 167 万体素）做 4 倍细分（2 级八分，每块 2×2×2 细分两次），扩展成论文所用的上亿体素数据，输出 Parquet 和 CSV.gz 两种格式。 |

### 权重搜索（论文第二章的两阶段 15000 组）

| 脚本 | 作用 |
|---|---|
| `search.py` | 第一阶段：按 Dirichlet 分布在权重空间全空间随机采样 5000 组。 |
| `stage2_107m.py` | 第二阶段：在低熵区（熵权重 ≤ 0.15）定向加密采样 10000 组。 |

### 基线对照与误差分析

| 脚本 | 作用 |
|---|---|
| `baseline_107m.py` | 上亿体素数据上的基线对照：均匀降采样、随机粗化、等压缩比、等误差。 |
| `err_decomp.py` | 重建误差的空间分解（高梯度区 vs 均质区），对应论文图 9c。 |
| `iso_rmse107m.py` | 在上亿体素数据上补算等误差（iso-RMSE）对照，对应论文图 10。 |

### 参数优化、Pareto 与消融

| 脚本 | 作用 |
|---|---|
| `pareto.py` | Pareto 前沿分析：非支配排序、拐点选取、出图（对应论文图 6）。 |
| `feasible_gcr.py` | 对满足压缩/误差预算的候选补算 GCR，做结构保真预算筛选。 |
| `joint_tj_check.py` | 阈值 × 权重联合微调验证（推荐配置的稳健性）。 |
| `joint_tj_check_smooth.py` | 同上，但 GCR 改为"先做高斯平滑再计算"。 |
| `ablate_indicator.py` | 消融：逐个删除单一复杂度指标（把该指标权重归零并重归一化其余权重），对应论文 3.5 节表 3。 |
| `fair_gcr_ablation.py` | 公平化 GCR 全量重算 + 消融实验。 |

### 论文配图

| 脚本 | 作用 |
|---|---|
| `figs4_107m.py` | 上亿体素数据的论文主图（图 1–9 的相关系数、热力图、三元相图、箱线图、漏斗、Pareto 前沿、阈值敏感性、基线对照等）。 |
| `figs5_107m.py` | 追加图（等误差压缩比对照、推荐配置块尺度分布等）。 |
| `fig4_box_107m.py` | 图 4 可行/退化配置权重分布箱线图。 |
| `fig5_funnel.py` | 图 5 两阶段约束筛选漏斗。 |

### 工具

| 脚本 | 作用 |
|---|---|
| `gcr_lean.py` | 内存精简的 GCR 估计器（多个上亿体素脚本共用的辅助模块）。 |

## 测试

```bash
pip install pytest
pytest octree_compression/tests/
```

- `test_block_metrics.py` / `test_octree_coarsen.py`：复杂度函数与合并算法的单元/冒烟测试。
- `test_blockfeat.py` / `test_stream.py`：加速引擎与参考实现的一致性。

## 依赖

见 `requirements.txt`。核心：numpy、pandas、scipy、pyarrow、matplotlib。
