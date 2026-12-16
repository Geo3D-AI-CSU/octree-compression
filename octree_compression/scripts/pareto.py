import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
"""Pareto 前沿分析：非支配排序 + 拐点选取 + 出图。

目标向量（默认）：
    最大化 CR、最小化 RMSE、最大化 GESR_lift（选择性首选计算方式）

用法：
    python pareto.py --csv results/orig1m_Tfine.csv --tag orig1m
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

for _f in ('Microsoft YaHei', 'SimHei', 'SimSun'):
    try:
        font_manager.findfont(_f, fallback_to_default=False)
        plt.rcParams['font.sans-serif'] = [_f]
        break
    except Exception:
        continue
plt.rcParams['axes.unicode_minus'] = False

MAXIMIZE = ['CR', 'GESR_lift']
MINIMIZE = ['RMSE']


def _build_X(df, cols):
    """目标矩阵，统一成"越大越好"，并按各自极差归一化到 [0,1]。"""
    X = np.empty((len(df), len(cols)))
    for j, c in enumerate(cols):
        v = df[c].to_numpy(dtype=float)
        if c in MINIMIZE:
            v = -v
        lo, hi = np.nanmin(v), np.nanmax(v)
        X[:, j] = (v - lo) / (hi - lo) if hi > lo else 0.5
    return X


def nondominated(df, cols=None, eps=0.0):
    """返回非支配解的布尔掩码。eps>0 时使用 ε-支配，避免维数灾难下"全部非支配"。"""
    cols = cols or (MAXIMIZE + MINIMIZE)
    X = _build_X(df, cols)
    keep = np.ones(len(df), dtype=bool)
    order = np.lexsort(tuple(-X[:, j] for j in range(len(cols))))
    for i, idx in enumerate(order):
        if not keep[idx]:
            continue
        for j in range(i + 1, len(order)):
            k = order[j]
            if not keep[k]:
                continue
            ge = np.all(X[k] + eps >= X[idx])
            gt = np.any(X[k] > X[idx] + eps)
            if ge and gt:
                keep[k] = False
    return keep


def knee_point(sub, cols=None):
    """归一化目标空间里离理想点最近的点（拐点）。"""
    cols = cols or (MAXIMIZE + MINIMIZE)
    X = np.empty((len(sub), len(cols)))
    for j, c in enumerate(cols):
        v = sub[c].to_numpy(dtype=float)
        if c in MINIMIZE:
            v = -v
        lo, hi = np.nanmin(v), np.nanmax(v)
        X[:, j] = (v - lo) / (hi - lo) if hi > lo else 0.5
    ideal = np.nanmax(X, axis=0)
    d = np.sqrt(((X - ideal) ** 2).sum(axis=1))
    return int(sub.index[int(np.argmin(d))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', nargs='+', required=True)
    ap.add_argument('--tag', default='out')
    ap.add_argument('--outdir', default='figs')
    ap.add_argument('--max_cr', type=float, default=None)
    ap.add_argument('--tj', type=float, nargs='*', default=None,
                    help='只保留这些 threshold_J')
    ap.add_argument('--eps', type=float, default=0.02,
                    help='ε-支配的网格宽度（归一化目标空间）')
    a = ap.parse_args()

    d = pd.concat([pd.read_csv(p) for p in a.csv], ignore_index=True)
    d = d.replace([np.inf, -np.inf], np.nan).dropna(subset=['CR', 'RMSE'])
    for c in ('GESR_lift', 'HGCR_lift', 'GESR_%', 'HGCR_%', 'HGCR_E_lift'):
        if c in d.columns:
            d = d[d[c].notna()]
    if a.tj:
        d = d[d.threshold_J.isin(a.tj)]
    if a.max_cr:
        d = d[d.CR <= a.max_cr]
    print(f'[*] 载入 {len(d):,} 条可行解')

    os.makedirs(a.outdir, exist_ok=True)

    mask = nondominated(d, eps=a.eps)
    front = d[mask].sort_values('CR')
    print(f'[*] 三维非支配前沿（CR↑ RMSE↓ GESR_lift↑）共 {len(front)} 个点')

    rows = [('最高压缩比 CR', d.loc[d.CR.idxmax()]),
            ('最低误差 RMSE', d.loc[d.RMSE.idxmin()]),
            ('最高选择性 GESR_lift', d.loc[d.GESR_lift.idxmax()])]
    kn = None
    if len(front):
        kn = d.loc[knee_point(front)]
        rows.append(('Pareto 拐点（推荐）', kn))

    show = ['w_grad', 'w_std', 'w_entropy', 'w_structure', 'threshold_J',
            'CR', 'RMSE', 'Num_Blocks', 'HGCR_%', 'Fine_Vol_%', 'HGCR_lift',
            'GESR_%', 'GESR_lift', 'HGCR_E_%', 'HGCR_E_lift']
    show = [c for c in show if c in d.columns]
    print('\n' + '=' * 40)
    for name, r in rows:
        print(f'--- {name} ---')
        for c in show:
            v = r[c]
            print(f'    {c:16s} {v:>12.4f}' if abs(v) < 1e6 else
                  f'    {c:16s} {v:>12.4g}')
    print('=' * 40)

    out_csv = os.path.join(a.outdir, f'{a.tag}_front.csv')
    front.to_csv(out_csv, index=False)
    print(f'[*] 前沿已保存 {out_csv}')

    # ---------- 出图 ----------
    fig, ax = plt.subplots(2, 3, figsize=(15, 9))
    sc = ax[0][0].scatter(d.RMSE, d.CR, s=6, c=d.GESR_lift, cmap='viridis', alpha=.7)
    if len(front):
        ax[0][0].plot(front.RMSE, front.CR, 'r-', lw=1.6, label='Pareto 前沿')
    ax[0][0].set_xlabel('RMSE (mD)'); ax[0][0].set_ylabel('CR')
    ax[0][0].set_title('CR – RMSE（颜色 = GESR_lift）'); ax[0][0].legend()
    fig.colorbar(sc, ax=ax[0][0])
    if kn is not None:
        ax[0][0].plot([kn.RMSE], [kn.CR], 'r*', ms=16, mec='k')

    ax[0][1].scatter(d.CR, d['GESR_lift'], s=6, alpha=.6)
    if len(front):
        ax[0][1].plot(front.CR, front['GESR_lift'], 'r-', lw=1.6)
    ax[0][1].set_xlabel('CR'); ax[0][1].set_ylabel('GESR_lift')
    ax[0][1].set_title('CR – 选择性（能量加权）')
    if kn is not None:
        ax[0][1].plot([kn.CR], [kn['GESR_lift']], 'r*', ms=16, mec='k')

    ax[0][2].scatter(d.CR, d['HGCR_%'], s=6, alpha=.6, label='HGCR')
    ax[0][2].scatter(d.CR, d['Fine_Vol_%'], s=6, alpha=.6, label='随机基线')
    ax[0][2].set_xlabel('CR'); ax[0][2].set_ylabel('%')
    ax[0][2].set_title('HGCR 与其随机基线'); ax[0][2].legend()

    ax[1][0].scatter(d.CR, d['HGCR_lift'], s=6, alpha=.6, label='HGCR_lift')
    ax[1][0].scatter(d.CR, d['GESR_lift'], s=6, alpha=.6, label='GESR_lift')
    ax[1][0].set_xlabel('CR'); ax[1][0].set_ylabel('lift')
    ax[1][0].set_title('两种 lift 计算方式对比'); ax[1][0].legend()

    ax[1][1].scatter(d['Fine_Vol_%'], d['HGCR_%'], s=6, alpha=.6)
    ax[1][1].plot([0, 100], [0, 100], 'k--', lw=1, label='随机基线')
    ax[1][1].set_xlabel('细块体积占比（随机基线）%'); ax[1][1].set_ylabel('HGCR %')
    ax[1][1].set_title('HGCR vs 随机基线'); ax[1][1].legend()

    ax[1][2].scatter(d['Fine_Vol_%'], d['GESR_%'], s=6, alpha=.6)
    ax[1][2].plot([0, 100], [0, 100], 'k--', lw=1, label='随机基线')
    ax[1][2].set_xlabel('细块体积占比（随机基线）%'); ax[1][2].set_ylabel('GESR %')
    ax[1][2].set_title('GESR vs 随机基线'); ax[1][2].legend()

    fig.tight_layout()
    p = os.path.join(a.outdir, f'{a.tag}_pareto.png')
    fig.savefig(p, dpi=150)
    print(f'[*] 图已保存 {p}')


if __name__ == '__main__':
    sys.exit(main())
