import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
# -*- coding: utf-8 -*-
"""图4：可行配置与退化配置的权重分布箱线图。

数据：results/full107m_draft_f2.csv（第一阶段 5000 组）
      + results/full107m_stage2_T012.csv（第二阶段，若存在则合并）
分组：可行组（CR>=8 且 RMSE/σ<=0.65）/ 退化组（CR<1.001）
输出：figs4/fig4_box.png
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
C_MAIN, C_ACC = '#2b6cb0', '#c0392b'
LBL = {'w_grad': r'$w_{grad}$', 'w_std': r'$w_{std}$',
       'w_entropy': r'$w_{entropy}$', 'w_structure': r'$w_{structure}$'}
WS = ['w_grad', 'w_std', 'w_entropy', 'w_structure']
SIG = 869.49

d = pd.read_csv(os.path.join(R, 'full107m_draft_f2.csv'))
s2 = os.path.join(R, 'full107m_stage2_T012.csv')
if os.path.exists(s2):
    d = pd.concat([d, pd.read_csv(s2)], ignore_index=True)
feas = d[(d.CR >= 8) & (d.RMSE / SIG <= 0.65)].copy()
degen = d[d.CR < 1.001].copy()
print('feas n=%d, degen n=%d' % (len(feas), len(degen)))

fig, ax = plt.subplots(figsize=(8.6, 4.6))
pos = np.arange(len(WS))
off = 0.19
bw = 0.32

for k, (grp, color, lab) in enumerate([
        (feas, C_MAIN, '可行组（n=%d，CR中位 %.2f）' % (len(feas), feas.CR.median())),
        (degen, C_ACC, '退化组（n=%d，CR≈1）' % len(degen))]):
    data = [grp[w].values for w in WS]
    bp = ax.boxplot(data, positions=pos + (k - 0.5) * off * 2, widths=bw,
                    patch_artist=True, showfliers=True,
                    medianprops=dict(color='k', lw=1.4),
                    whiskerprops=dict(color=color, lw=1.0),
                    capprops=dict(color=color, lw=1.0),
                    flierprops=dict(marker='o', ms=2.5, mfc=color,
                                    mec='none', alpha=.45))
    for patch in bp['boxes']:
        patch.set_facecolor(color)
        patch.set_alpha(.55)
        patch.set_edgecolor(color)
    ax.plot([], [], color=color, lw=6, alpha=.55, label=lab)

# 中位数标注
for i, w in enumerate(WS):
    ax.text(i - off, feas[w].median() + 0.025, '%.3f' % feas[w].median(),
            ha='center', fontsize=8, color=C_MAIN)
    ax.text(i + off, degen[w].median() + 0.025, '%.3f' % degen[w].median(),
            ha='center', fontsize=8, color=C_ACC)

ax.set_xticks(pos)
ax.set_xticklabels([LBL[w] for w in WS], fontsize=12)
ax.set_ylabel('权重取值')
ax.set_ylim(-0.03, 1.02)
ax.set_xlim(-0.6, 3.75)
ax.legend(fontsize=9, loc='upper right', framealpha=.95)
ax.grid(axis='y', alpha=.25, lw=.6)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(os.path.join(OUT, 'fig4_box.png'), dpi=170)
plt.close(fig)
print('[fig] fig4_box.png')
