# data 数据目录说明

- `config.ini` —— 复现论文实验所需的全部参数（数据集信息、八叉树阈值、推荐权重、搜索设置、推荐配置性能指标）。
- `database/` —— 原始数据、中间数据与结果数据。
- `database/sample_grid.csv` —— 32×32×32 合成示例（含一条高渗通道），用于快速跑通流程与测试。

## 原始/结果数据（未上传 GitHub）

论文使用的真实数据集为 392×520×524（约 1.07 亿体素，间距 5.55775 m）的渗透率模型，体量达数 GB，
超过 GitHub 单文件 100 MB 限制，故未随仓库上传。原始数据文件位于本机（示例路径）：

| 文件 | 说明 | 规模 |
|---|---|---|
| `grid_cleaned_nan.csv` | 原始父数据（约 167 万体素，间距 22.231 m） | ~112 MB |
| `grid_octree_l2.parquet` / `.csv.gz` | 论文采用的上亿体素数据（由 `octree_expand.py` 4 倍细分得到，392×520×524，间距 5.55775 m） | ~1.8–2.1 GB |

上传方式（三选一）：

1. **Git LFS**：`git lfs track "data/database/*.parquet"` 后正常提交（需仓库开启 LFS）。
2. **外部存储**：数据存网盘/对象存储，在 `data/README.md` 中记录下载地址与校验和。
3. **不提交数据**：保持 `.gitignore` 现状，仅提交 `sample_grid.csv` 与生成脚本，读者用 `scripts/octree_expand.py` 自行生成扩展数据复现。

## 数据格式

输入 CSV/Parquet 需包含以下列（其余列忽略，`--attr` 指定目标属性名）：

```
CELL_CENTER_X, CELL_CENTER_Y, CELL_CENTER_Z, PERM
```
