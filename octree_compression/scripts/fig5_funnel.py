import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
# -*- coding: utf-8 -*-
"""图5：两阶段约束筛选漏斗。

数据：results/full107m_draft_f2.csv（阶段一）+ results/full107m_stage2_T012.csv（阶段二）
      + results/feasible_gcr107m.csv（阶段一 GCR）+ results/stage2_gcr107m.csv（阶段二 GCR，若存在）
输出：figs4/fig5_funnel.png
"""
import os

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

R = r'D:\voxel\fast\results'
OUT = r'D:\voxel\fast\figs4'
SIG = 869.49
C_MAIN, C_ACC, C_OK, C_PUR = '#2b6cb0', '#c0392b', '#27865a', '#8e44ad'


def stage_counts(csv, gcr_csv=None):
    d = pd.read_csv(os.path.join(R, csv))
    total = len(d)
    low = int((d.w_entropy <= 0.15).sum())
    cr8 = int(((d.w_entropy <= 0.15) & (d.CR >= 8)).sum())
    rmse = int(((d.w_entropy <= 0.15) & (d.CR >= 8)
                & (d.RMSE / SIG <= 0.65)).sum())
    gcr = None
    if gcr_csv and os.path.exists(os.path.join(R, gcr_csv)):
        g = pd.read_csv(os.path.join(R, gcr_csv))
        gcr = int((g.GCR >= 0.90).sum())
    return dict(total=total, low=low, cr8=cr8, rmse=rmse, gcr=gcr)


def draw(ax, s, title):
    keys = ['total', 'low', 'cr8', 'rmse', 'gcr']
    labels = ['全部样本', '低熵条件\n$w_{entropy}$≤0.15', 'CR≥8',
              'RMSE/σ≤0.65', 'GCR≥0.90']
    colors = ['#c3c9d4', C_MAIN, C_ACC, C_OK, C_PUR]
    y = np.arange(len(keys))[::-1]
    vals = [s[k] for k in keys]
    bars = ax.barh(y, [v if v is not None else 1 for v in vals],
                   color=colors, alpha=.92, height=.58)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=10)
    for yi, v in zip(y, vals):
        ax.text(3 if v is not None else 1.3, yi,
                ('%d' % v) if v is not None else '待定',
                va='center', fontsize=10, fontweight='bold')
    ax.set_xscale('log')
    ax.set_xlim(2, s['total'] * 2.4)
    ax.set_title(title, fontsize=11)
    ax.grid(axis='x', alpha=.25, lw=.6)
    ax.set_axisbelow(True)


s1 = stage_counts('full107m_draft_f2.csv', 'feasible_gcr107m.csv')
s2 = stage_counts('full107m_stage2_T012.csv', 'stage2_gcr107m.csv')

fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.6))
draw(axes[0], s1, '(a) 第一阶段：全空间采样 5 000 组')
draw(axes[1], s2, '(b) 第二阶段：低熵区域定向采样 10 000 组')
fig.tight_layout()
fig.savefig(os.path.join(OUT, 'fig5_funnel.png'), dpi=170)
plt.close(fig)
print('[fig] fig5_funnel.png')
print('stage1:', s1)
print('stage2:', s2)
