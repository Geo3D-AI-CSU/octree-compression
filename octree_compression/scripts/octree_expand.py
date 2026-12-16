import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
# -*- coding: utf-8 -*-
"""
将 grid_cleaned_nan.csv 做 2 级八分（每块 2x2x2 细分两次 → 64 个子块），
同时输出 Parquet + CSV.gz，两种格式存的是同一份数据。

核心约束（严格均值守恒 + 有界扰动）:
  - 每个父块的 64 个子块，其对父块的 log10 偏离之和恒为 0
    → 64 个子块的【几何均值】== 父块，下采样可精确还原父块。
  - 每个子块相对父块的相对偏离被硬钳制在 ±EPSILON 以内
    （对整组做等比例缩放，缩放不破坏零和）。
  - 扰动的两级结构：第 1 级造粗尺度块差异，第 2 级在块内造细尺度纹理。
  - PERM 中的 NaN 原样向下继承（NaN 父块 → 64 个 NaN 子块）。

用法:
  python -I octree_expand.py                # 全量生成
  MAX_PARENTS=2000 python -I octree_expand.py   # 只跑前 2000 个父块做快速测试
"""
import gzip
import os
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# ---------------- 可调参数 ----------------
SRC = "grid_cleaned_nan.csv"
OUT_PARQUET = "grid_octree_l2.parquet"
OUT_CSV = "grid_octree_l2.csv.gz"

LEVELS = 2             # 细分层级 (2 级 → 8^2 = 64 个子块)
EPSILON = 0.20         # 子块相对父块的最大相对偏离 (20%)
SIGMA1 = 0.02          # 第 1 级噪声 (log10 单位, 典型 ~4.7%)
SIGMA2 = 0.015         # 第 2 级噪声 (log10 单位, 典型 ~3.5%)
SEED = 20261016
CHUNK_PARENTS = 50000  # 每次读入并处理的父块数 (内存控制)
FLOAT_FMT = "%.12g"    # CSV 浮点输出精度 (12 位有效数字, 足以无损还原)
CSV_COMPRESS = 6       # gzip 压缩级别
MAX_PARENTS = int(os.environ.get("MAX_PARENTS", "0")) or None  # 非 None 时只处理前 N 个父块

COLUMNS = ["RowName", "CELL_CENTER_X", "CELL_CENTER_Y", "CELL_CENTER_Z", "PERM", "POR"]
# ------------------------------------------

B_TOTAL = np.log10(1.0 + EPSILON)   # 累计 log10 偏离上限 (log10(1.2) ≈ 0.07918)

rng = np.random.default_rng(SEED)

# --- 预计算 64 个子块相对父块的索引与几何偏移 (只算一次, 与父块无关) ---
_i = np.arange(4)
gi, gj, gk = np.meshgrid(_i, _i, _i, indexing="ij")
gi, gj, gk = gi.ravel(), gj.ravel(), gk.ravel()                    # 每个长度 64
block_idx = (gi // 2) * 4 + (gj // 2) * 2 + (gk // 2)              # 所属第 1 级块 (0..7)
child_in_block = (gi % 2) * 4 + (gj % 2) * 2 + (gk % 2)            # 块内子块 (0..7)


def refine_field(values, sigma1, sigma2):
    """values: (P,) 父块值 (可为 NaN)。返回 (子块值(P,64), 触发缩放父块数, 最大|对数偏离|)。

    保证: 对每个非 NaN 父块, 其 64 个子块的几何均值 == 父块 (对数域 64 维零和)。
    """
    P = values.shape[0]
    # 第 1 级: 8 个一级块的对数偏离, 居中使和 = 0
    d1 = rng.normal(0.0, sigma1, (P, 8))
    d1 -= d1.mean(axis=1, keepdims=True)
    # 第 2 级: 每个一级块内 8 个子块的对数偏离, 居中使和 = 0
    d2 = rng.normal(0.0, sigma2, (P, 8, 8))
    d2 -= d2.mean(axis=2, keepdims=True)

    # 64 个子块的累计对数偏离 (P, 64); 其在 64 维上零和 → 几何均值 == 父块
    delta = d1[:, block_idx] + d2[:, block_idx, child_in_block]

    # 硬上限: 若某父块最大 |偏离| 超过 B_TOTAL, 整组等比例缩放 (缩放保持零和)
    m = np.abs(delta).max(axis=1)
    scale = np.where(m > B_TOTAL, B_TOTAL / m, 1.0)
    delta = delta * scale[:, None]

    n_rescale = int(np.sum(scale < 1.0))
    max_abs = float(np.abs(delta).max())

    out = values[:, None] * np.power(10.0, delta)   # NaN 父块 → NaN 子块
    return out, n_rescale, max_abs


def main():
    t0 = time.time()

    # 1) 由 X 列求体素边长 S
    xs = pd.read_csv(SRC, usecols=["CELL_CENTER_X"])["CELL_CENTER_X"].to_numpy()
    S = float(np.diff(np.unique(xs))[0])
    del xs
    OX = (gi - 1.5) * (S / 4.0)
    OY = (gj - 1.5) * (S / 4.0)
    OZ = (gk - 1.5) * (S / 4.0)
    print(f"体素边长 S={S:.6f}  →  子块边长 S/4={S/4:.6f}", flush=True)
    print(f"目标: 每父块 8^{LEVELS}={8**LEVELS} 个子块, 硬上限 ±{EPSILON:.0%}, "
          f"σ1={SIGMA1} σ2={SIGMA2}, seed={SEED}", flush=True)

    reader = pd.read_csv(SRC, chunksize=CHUNK_PARENTS)

    pq_writer = None
    csv_f = gzip.open(OUT_CSV, "wt", compresslevel=CSV_COMPRESS, newline="", encoding="utf-8")
    csv_f.write(",".join(COLUMNS) + "\n")

    n_parents = 0
    n_out = 0
    max_dev = 0.0
    n_rescale_total = 0
    rowname_next = 1

    for chunk in reader:
        if MAX_PARENTS is not None and n_parents >= MAX_PARENTS:
            break
        P = len(chunk)
        if MAX_PARENTS is not None:
            chunk = chunk.iloc[: max(0, MAX_PARENTS - n_parents)]
            P = len(chunk)
        if P == 0:
            break

        cx = chunk["CELL_CENTER_X"].to_numpy(dtype=np.float64)
        cy = chunk["CELL_CENTER_Y"].to_numpy(dtype=np.float64)
        cz = chunk["CELL_CENTER_Z"].to_numpy(dtype=np.float64)
        perm = chunk["PERM"].to_numpy(dtype=np.float64)
        por = chunk["POR"].to_numpy(dtype=np.float64)

        # 乘法扰动 + 几何均值守恒 要求值为正 (NaN 除外)
        if np.any((~np.isnan(perm)) & (perm <= 0.0)) or np.any((~np.isnan(por)) & (por <= 0.0)):
            raise ValueError("存在 <=0 的 PERM/POR, 乘法扰动的几何均值守恒不适用")

        perm_sub, rc1, md1 = refine_field(perm, SIGMA1, SIGMA2)   # (P, 64)
        por_sub, rc2, md2 = refine_field(por, SIGMA1, SIGMA2)

        n_rescale_total += rc1 + rc2
        max_dev = max(max_dev, md1, md2)

        x_sub = cx[:, None] + OX[None, :]
        y_sub = cy[:, None] + OY[None, :]
        z_sub = cz[:, None] + OZ[None, :]

        r_flat = rowname_next + np.arange(P * 64, dtype=np.int64)
        rowname_next += P * 64
        x_flat = x_sub.ravel()
        y_flat = y_sub.ravel()
        z_flat = z_sub.ravel()
        p_flat = perm_sub.ravel()
        q_flat = por_sub.ravel()

        # --- 写 Parquet (zstd) ---
        table = pa.table(
            [r_flat, x_flat, y_flat, z_flat, p_flat, q_flat], names=COLUMNS
        )
        if pq_writer is None:
            pq_writer = pq.ParquetWriter(OUT_PARQUET, table.schema, compression="zstd")
        pq_writer.write_table(table)

        # --- 写 CSV.gz (同一份数据, 同一精度) ---
        pd.DataFrame(
            {
                "RowName": r_flat,
                "CELL_CENTER_X": x_flat,
                "CELL_CENTER_Y": y_flat,
                "CELL_CENTER_Z": z_flat,
                "PERM": p_flat,
                "POR": q_flat,
            }
        ).to_csv(csv_f, header=False, index=False, float_format=FLOAT_FMT)

        n_parents += P
        n_out += P * 64
        print(f"  已处理父块 {n_parents:,} → 子块 {n_out:,}  (本块 {P:,})", flush=True)

    pq_writer.close()
    csv_f.close()
    print(f"\n完成: 共 {n_out:,} 个子块, 用时 {time.time()-t0:.1f}s", flush=True)
    print(f"最大相对偏离 = {10.0**max_dev - 1.0:+.3%}  (上限 {EPSILON:.0%})", flush=True)
    print(f"触发整组缩放的字段-父块次数 = {n_rescale_total:,}", flush=True)

    # --- 校验: 从 Parquet 读回第 1 个父块的 64 个子块, 验证几何均值 == 父块 ---
    pf = pq.ParquetFile(OUT_PARQUET)
    first = pf.read_row_group(0).slice(0, 64).to_pandas()
    src_first = pd.read_csv(SRC, nrows=1)
    for col, val in [("PERM", src_first["PERM"].iloc[0]), ("POR", src_first["POR"].iloc[0])]:
        gm = np.exp(np.log(first[col].to_numpy(dtype=np.float64)).mean())
        print(f"校验(第1父块) {col}: 父={val:.10g}  64子块几何均值={gm:.10g}  "
              f"相对误差={abs(gm/val-1.0):.2e}", flush=True)


if __name__ == "__main__":
    main()
