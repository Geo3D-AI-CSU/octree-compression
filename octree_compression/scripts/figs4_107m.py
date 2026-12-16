import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
"""107M 单轨论文图表（早期草稿版本 + 保留的有用图）。

输入：results/full107m_draft_f2.csv、results/subset_gcr107m.csv、
      results/paper107m_numbers.json、results/baseline107m.json
输出：figs4/fig1..fig11 png
"""

import json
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
plt.rcParams.update({'font.size': 10.5, 'axes.grid': True,
                     'grid.alpha': .25, 'grid.linewidth': .6})

C_MAIN, C_ACC, C_GREY, C_OK = '#2b6cb0', '#c0392b', '#7f8c8d', '#27865a'
LBL = {'w_grad': r'$w_{grad}$', 'w_std': r'$w_{std}$',
       'w_entropy': r'$w_{entropy}$', 'w_structure': r'$w_{structure}$'}
WS = ['w_grad', 'w_std', 'w_entropy', 'w_structure']

R = r'D:\voxel\fast\results'
OUT = r'D:\voxel\fast\figs4'
os.makedirs(OUT, exist_ok=True)

d = pd.read_csv(os.path.join(R, 'full107m_draft_f2.csv'))
degen = d.CR < 1.001
act = d[~degen].copy()
act['pre'] = act['CR'] * act['HGCR_%'] / 100.0
sub = pd.read_csv(os.path.join(R, 'subset_gcr107m.csv'))
N = json.load(open(os.path.join(R, 'paper107m_numbers.json'), encoding='utf-8'))
UNI = json.load(open(os.path.join(R, 'baseline107m.json'), encoding='utf-8'))


def sv(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=170)
    plt.close(fig)
    print('[fig]', name, flush=True)


# ---------------- 图1 相关性（全空间样本） ----------------
def fig1():
    ca = N['stats']['corr_all']
    objs = ['CR', 'RMSE', 'HGCR', 'lift']
    obj_lbl = {'CR': 'CR', 'RMSE': 'RMSE', 'HGCR': 'HGCR',
               'lift': 'HGCR_lift'}
    n_obj = len(objs)
    x = np.arange(len(WS))
    wdt = 0.19
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    for k, o in enumerate(objs):
        vals = [ca[w][o] for w in WS]
        bars = ax.bar(x + (k - (n_obj - 1) / 2) * wdt, vals, wdt,
                      label=obj_lbl[o], alpha=.9)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2,
                    v + (0.02 if v >= 0 else -0.055), '%.2f' % v,
                    ha='center', fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([LBL[w] for w in WS])
    ax.set_ylabel('Pearson 相关系数（全空间样本 n=%d）' % N['stats']['n'])
    ax.axhline(0, color='k', lw=.8)
    ax.legend(fontsize=9, ncol=4)
    ax.set_ylim(-1.05, 1.05)
    fig.tight_layout()
    sv(fig, 'fig1_corr.png')


# ---------------- 图2 两两热力图（可行配置比例，分级色阶） ----------------
def fig2():
    from itertools import combinations
    from matplotlib.colors import ListedColormap, BoundaryNorm
    pairs = list(combinations(WS, 2))
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 7))
    bins = np.linspace(0, 1, 15)  # 14×14 分格
    d = pd.read_csv(os.path.join(R, 'full107m_draft_f2.csv'))
    d['feas'] = ((d.CR >= 8) & (d.RMSE / 869.49 <= 0.65)).astype(float)
    hms = []
    for a, b in pairs:
        z = d[[a, b, 'feas']].copy()
        z['i'] = pd.cut(z[a], bins)
        z['j'] = pd.cut(z[b], bins)
        hm = z.pivot_table(index='j', columns='i', values='feas',
                           observed=True).sort_index(ascending=True)
        hms.append(hm)
    # 分级色阶：线性图例（等距分级），低值区也具可见颜色
    edges = [0, 0.01, 0.03, 0.06, 0.12, 0.40]
    colors = ['#ffffff', '#ffffb2', '#fecc5c', '#fd8d3c', '#f03b20', '#bd0026']
    cmap = ListedColormap(colors)
    cmap.set_bad('white')  # 无样本格保持白色
    norm = BoundaryNorm(edges, cmap.N, clip=True)
    ticks = np.linspace(0, 1, 5)
    for ax, hm, (a, b) in zip(axes.ravel(), hms, pairs):
        im = ax.imshow(hm.values, origin='lower', aspect='auto',
                       extent=[0, 1, 0, 1], cmap=cmap, norm=norm)
        ax.set_title('%s × %s' % (LBL[a], LBL[b]), fontsize=11)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.tick_params(axis='both', labelsize=8)
    fig.subplots_adjust(wspace=.30, hspace=.34)
    cbar = fig.colorbar(im, ax=axes, orientation='horizontal',
                        fraction=.035, pad=.10,
                        ticks=edges, boundaries=edges)
    cbar.ax.set_xticklabels(['0%', '1%', '3%', '6%', '12%', '≥35%'],
                            fontsize=9)
    cbar.set_label('可行配置比例（CR≥8且RMSE/σ≤0.65，分级显示）', fontsize=10)
    sv(fig, 'fig2_heat.png')


# ---------------- 图3 三元相图（全样本压缩比双层着色，方案B） ----------------
def _tern_xy(p, q, r):
    s = p + q + r
    p, q, r = p / s, q / s, r / s
    return q + r / 2, r * np.sqrt(3) / 2


def _tern_grid(ax, n=5):
    """画三元内部网格线（等 p/q/r 线，间隔 1/n）。"""
    for i in range(1, n):
        c = i / n
        h = c * np.sqrt(3) / 2
        # 常数 r：水平线
        ax.plot([c / 2, 1 - c / 2], [h, h], color='#d5d5d5', lw=.4, zorder=0)
        # 常数 q：从左下顶点出发
        ax.plot([c, (1 + c) / 2], [0, (1 - c) * np.sqrt(3) / 2],
                color='#d5d5d5', lw=.4, zorder=0)
        # 常数 p：从右下顶点出发
        ax.plot([1 - c, (1 - c) / 2], [0, (1 - c) * np.sqrt(3) / 2],
                color='#d5d5d5', lw=.4, zorder=0)


def fig3():
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from matplotlib.patches import Polygon
    p10 = N['stats']['w_p10']
    p90 = N['stats']['w_p90']
    d = pd.read_csv(os.path.join(R, 'full107m_draft_f2.csv'))
    cr_max = float(d.CR.max())
    norm = Normalize(vmin=np.log10(4), vmax=np.log10(cr_max))
    smap = ScalarMappable(norm=norm, cmap='OrRd')
    fig, axes = plt.subplots(4, 2, figsize=(8.6, 14.2))
    for row, w in enumerate(WS):
        for col, (tag, fix) in enumerate([('P10', p10[w]), ('P90', p90[w])]):
            ax = axes[row, col]
            rest = [u for u in WS if u != w]
            band = d[(d[w] >= fix - .04) & (d[w] <= fix + .04)]
            if len(band) < 5:
                band = d.iloc[(d[w] - fix).abs().argsort()[:200]]
            ax.set_title('固定 %s = %.3f（%s）' % (LBL[w], fix, tag),
                         fontsize=10)
            ax.set_xlim(-.05, 1.05)
            ax.set_ylim(-.06, .94)
            ax.set_xticks([])
            ax.set_yticks([])
            # 去直角矩形边框
            for sp in ax.spines.values():
                sp.set_visible(False)
            _tern_grid(ax)
            # 三角形边框
            ax.plot([0, 1, .5, 0], [0, 0, np.sqrt(3) / 2, 0], 'k-', lw=1.0)
            ax.annotate(LBL[rest[0]], (0, -.05), ha='center', fontsize=10)
            ax.annotate(LBL[rest[1]], (1, -.05), ha='center', fontsize=10)
            ax.annotate(LBL[rest[2]], (.5, .90), ha='center', fontsize=10)
            # 三角形裁剪路径：让大尺寸标记不越出边框
            tri_clip = Polygon([[0, 0], [1, 0], [.5, np.sqrt(3) / 2]],
                               closed=True, transform=ax.transData)
            # 低压缩样本（CR<4）中性灰作底，可见以填充三角
            low = band[band.CR < 4]
            if len(low):
                lx, ly = _tern_xy(low[rest[0]].values, low[rest[1]].values,
                                  low[rest[2]].values)
                sc = ax.scatter(lx, ly, c='#c8c8c8', s=9, alpha=.6, lw=0,
                                zorder=2)
                sc.set_clip_path(tri_clip)
            # 高压缩样本（CR≥4）OrRd 着色，深红高压缩突出
            hi = band[band.CR >= 4]
            if len(hi):
                hx, hy = _tern_xy(hi[rest[0]].values, hi[rest[1]].values,
                                  hi[rest[2]].values)
                sc = ax.scatter(hx, hy, c=np.log10(hi.CR.values), s=40,
                                alpha=.95, cmap='OrRd', norm=norm,
                                edgecolors='#111111', linewidths=.35, zorder=3)
                sc.set_clip_path(tri_clip)
    # 底部色带放在独立 axes，避开与最底一行三角形重叠
    fig.subplots_adjust(left=.05, right=.95, top=.97, bottom=.075,
                        hspace=.38, wspace=.18)
    cax = fig.add_axes([.12, .022, .76, .016])
    cbar = fig.colorbar(smap, cax=cax, orientation='horizontal',
                        ticks=np.log10([4, 10, 20, 50, 100, 200]))
    cbar.ax.set_xticklabels(['4', '10', '20', '50', '100', '200'])
    cbar.set_label('压缩比 CR（对数色标；灰色点为 CR<4）', fontsize=10)
    sv(fig, 'fig3_ternary.png')


# ---------------- 图4 雷达 ----------------
def fig4():
    top = act.nlargest(50, 'pre')
    bot = act.nsmallest(50, 'pre')
    ang = np.linspace(0, 2 * np.pi, 4, endpoint=False).tolist()
    ang += ang[:1]
    fig = plt.figure(figsize=(5.4, 5))
    ax = fig.add_subplot(111, polar=True)
    for g, c, lbl in [(top, C_MAIN, '预评分前50名'), (bot, C_ACC, '预评分后50名')]:
        vals = [g[w].mean() for w in WS]
        vals += vals[:1]
        ax.plot(ang, vals, '-o', color=c, lw=1.6, ms=4, label=lbl)
        ax.fill(ang, vals, color=c, alpha=.12)
    ax.set_xticks(ang[:-1])
    ax.set_xticklabels([LBL[w] for w in WS])
    ax.set_ylim(0, .75)
    ax.legend(loc='upper right', bbox_to_anchor=(1.28, 1.12), fontsize=9)
    sv(fig, 'fig4_radar.png')


# ---------------- 图5 预评分分布 ----------------
def fig5():
    fig, ax = plt.subplots(figsize=(6.6, 4))
    ax.hist(act['pre'], bins=60, color=C_MAIN, alpha=.85)
    ax.axvline(act['pre'].median(), color='k', ls='--', lw=1,
               label='中位数 %.2f' % act['pre'].median())
    b = N['best']
    ax.axvline(b['CR'] * b['HGCR'] / 100, color=C_ACC, lw=1.6,
               label='最优配置 %.2f' % (b['CR'] * b['HGCR'] / 100))
    ax.set_xlabel('预评分  CR×HGCR/100')
    ax.set_ylabel('样本数')
    ax.legend(fontsize=9)
    ax.set_title('活跃样本 n=%d（另有 %d 组退化样本 CR≈1 未计入）'
                 % (len(act), N['stats']['n_degen']))
    fig.tight_layout()
    sv(fig, 'fig5_predist.png')


# ---------------- 图6 Pareto（CR–GCR 与 CR–RMSE 双视角） ----------------
def fig6():
    # CR–RMSE 前沿：基于第一阶段全空间活跃样本
    d = pd.read_csv(os.path.join(R, 'full107m_draft_f2.csv'))
    act = d[d.CR >= 1.001]
    # 可行配置（平滑 GCR>=0.975）
    feas = None
    pool = os.path.join(R, 'smoothed_gcr_pool.csv')
    if os.path.exists(pool):
        pf = pd.read_csv(pool)
        feas = pf[pf.GCR_smooth >= 0.975].copy()
        feas['RMSE'] = feas['RMSE_sig'] * 869.49
    fig, ax = plt.subplots(figsize=(7.4, 5.4))
    ax.scatter(act.CR, act.RMSE, s=12, alpha=.5, color=C_GREY,
               label='活跃样本(n=%d)' % len(act))
    # 非支配前沿（max CR, min RMSE）
    pts = act[['CR', 'RMSE']].sort_values('CR', ascending=False).values
    front = []
    best_r = np.inf
    for cr, rm in pts:
        if rm < best_r:
            front.append((cr, rm))
            best_r = rm
    front = np.array(front)
    ax.plot(front[:, 0], front[:, 1], '-', color=C_OK, lw=1.8, label='非支配前沿')
    if feas is not None and len(feas):
        ax.scatter(feas.CR, feas.RMSE, s=30, alpha=.95, facecolors='none',
                   edgecolors=C_OK, lw=1.2, zorder=4,
                   label='可行配置（通过全部预算，n=%d）' % len(feas))
    bud = 0.65 * 869.49
    ax.axhspan(0, bud, color=C_OK, alpha=.07, lw=0, zorder=0)
    ax.axhline(bud, color=C_OK, ls='--', lw=1.1, label='误差预算 RMSE/σ≤0.65')
    for u in UNI:
        ax.scatter([u['CR']], [u['RMSE']], marker='s', s=70, color=C_ACC, zorder=5)
        ax.annotate('均匀%d×%d×%d' % (u['s'], u['s'], u['s']),
                    (u['CR'], u['RMSE']), textcoords='offset points',
                    xytext=(-10, 10), fontsize=9)
    rn = N['random_null']
    ax.scatter([rn['CR']], [rn['RMSE']], marker='x', s=70, color='k', zorder=5)
    ax.annotate('随机粗化', (rn['CR'], rn['RMSE']), textcoords='offset points',
                xytext=(8, -14), fontsize=9)
    b = N['best']
    ax.scatter([b['CR']], [b['RMSE']], marker='*', s=280, color=C_MAIN, zorder=6,
               label='推荐配置')
    ax.set_xscale('log')
    ax.set_xlabel('压缩比 CR（对数轴）')
    ax.set_ylabel('RMSE（mD）')
    ax.legend(fontsize=9, loc='upper left')
    fig.tight_layout()
    sv(fig, 'fig6_pareto.png')


# ---------------- 图7 T_J 敏感性 ----------------
def fig7():
    tj = [t[0] for t in N['tj_sweep']]
    cr = [t[1] for t in N['tj_sweep']]
    rm = [100.0 * t[2] / N['sigma'] for t in N['tj_sweep']]
    hg = [t[3] for t in N['tj_sweep']]
    fig, ax = plt.subplots(figsize=(7.2, 4.7))
    ax.plot(tj, cr, 'o-', color=C_MAIN, lw=1.8)
    ax.set_yscale('log')
    ax.set_xlabel('阈值 $T_J$')
    ax.set_ylabel('CR（对数轴）', color=C_MAIN)
    ax.tick_params(axis='y', colors=C_MAIN)
    ax2 = ax.twinx()
    ax2.plot(tj, rm, 's--', color=C_ACC, lw=1.5)
    ax2.plot(tj, hg, '^:', color=C_OK, lw=1.5)
    ax2.set_ylabel('RMSE/σ ×100  与  HGCR（%）')
    ax2.set_ylim(0, 100)
    ax2.grid(False)

    # 曲线末端直接标注（避免图例遮挡）
    ax.annotate('CR', (tj[-1], cr[-1]), textcoords='offset points',
                xytext=(6, 4), color=C_MAIN, fontsize=10, fontweight='bold')
    ax2.annotate('RMSE/σ×100', (tj[-1], rm[-1]), textcoords='offset points',
                 xytext=(-14, 12), color=C_ACC, fontsize=9)
    ax2.annotate('HGCR', (tj[-1], hg[-1]), textcoords='offset points',
                 xytext=(6, -2), color=C_OK, fontsize=9, fontweight='bold')
    ax.set_xlim(0.095, 0.156)
    fig.tight_layout()
    sv(fig, 'fig7_tjsens.png')


# ---------------- 图8 分辨率阶梯（沿用） ----------------
def fig8():
    L = N['ladder']
    fig, ax = plt.subplots(figsize=(7.6, 5))
    for key, lbl, mk in [('lo', '98×130×131（低分辨率）', 'o'),
                         ('mid', '196×260×262（中分辨率）', 's'),
                         ('hi', '392×520×524（高分辨率）', '^')]:
        ax.plot(L['TJ'], L[key], mk + '-', lw=1.8, ms=5, label=lbl)
    ax.axvline(0.12, color=C_OK, ls=':', lw=1.2)
    ax.set_yscale('log')
    ax.set_xlabel('阈值 $T_J$')
    ax.set_ylabel('可达压缩比 CR（对数轴）')
    ax.set_title('CR 的分辨率依赖性：同一地质体、同一算法、同一权重')
    ax.legend(fontsize=9)
    fig.tight_layout()
    sv(fig, 'fig8_ladder.png')


# ---------------- 图9 加速引擎 ----------------
def fig9():
    E = N['engine']
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.9))
    axes[0].bar(['逐节点递归', '分层预计算引擎'],
                [E['old_single_min'] * 60, E['single_s']], color=[C_GREY, C_MAIN])
    axes[0].set_yscale('log')
    axes[0].set_ylabel('单次全量压缩耗时（秒，对数轴）')
    for i, v in enumerate([E['old_single_min'] * 60, E['single_s']]):
        axes[0].text(i, v * 1.3, '%g s' % v, ha='center', fontsize=10)
    # 15 000 组（两阶段合计）：旧方案 47 min/次 外推，新引擎按实测单次 1.95 s 外推
    old_h = E['old_single_min'] * 15000 / 60.0
    new_h = E['single_s'] * 15000 / 3600.0
    axes[1].bar(['逐节点递归(估)', '分层预计算引擎'],
                [old_h, new_h], color=[C_GREY, C_MAIN])
    axes[1].set_yscale('log')
    axes[1].set_ylabel('15 000 组搜索耗时（小时，对数轴）')
    for i, v in enumerate([old_h, new_h]):
        axes[1].text(i, v * 1.3, '%.1f h' % v, ha='center', fontsize=10)
    fig.tight_layout()
    sv(fig, 'fig9_speedup.png')


# ---------------- 图10 基线率-失真 + 误差空间分解 ----------------
def fig10():
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.6))
    ax = axes[0]
    tj = [t[0] for t in N['tj_sweep']]
    ax.plot([t[2] for t in N['tj_sweep']], [t[1] for t in N['tj_sweep']],
            'o-', color=C_MAIN, lw=1.6, ms=5, label='本方法（$T_J$ 0.10→0.15）')
    uni_off = {2: (-6, 12), 3: (10, 6), 4: (-52, 8)}
    for u in UNI:
        ax.scatter([u['RMSE']], [u['CR']], marker='s', s=60, color=C_ACC, zorder=5)
        ax.annotate('均匀%d（CR=%.1f）' % (u['s'], u['CR']), (u['RMSE'], u['CR']),
                    textcoords='offset points', xytext=uni_off[u['s']], fontsize=8)
    rn = N['random_null']
    ax.scatter([rn['RMSE']], [rn['CR']], marker='x', s=70, color='k', zorder=5)
    ax.annotate('同块数随机粗化', (rn['RMSE'], rn['CR']), textcoords='offset points',
                xytext=(10, -14), fontsize=8)
    iso_off = [(6, -16), (-30, 10)]
    for k, r in enumerate(N['isoCR']):
        ax.scatter([r['RMSE']], [r['CR']], marker='D', s=50, color=C_OK, zorder=5)
        ax.annotate('等CR %d档' % (k + 2), (r['RMSE'], r['CR']),
                    textcoords='offset points', xytext=iso_off[k], fontsize=8)
    ax.set_yscale('log')
    ax.set_xlabel('RMSE（mD）')
    ax.set_ylabel('CR（对数轴）')
    ax.legend(fontsize=9, loc='upper left')
    ax.set_title('(a) 压缩比–重建误差')

    ax = axes[1]
    labels = ['本方法最优', '随机粗化\n(同块数)', '均匀2', '均匀3', '均匀4']
    gcrs = [0.9775, 0.9439, 0.9911, 0.9251, 0.8978]  # 先平滑后计算的 GCR
    x = np.arange(len(labels))
    ax.bar(x, gcrs, .5, color=C_MAIN, alpha=.9, label='GCR')
    for i, v in enumerate(gcrs):
        ax.text(i, v + .006, '%.3f' % v, ha='center', fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel('GCR（全局梯度相关性）')
    ax.set_ylim(0.85, 1.02)
    ax.set_title('(b) 结构保真度（GCR）对照')

    # (c) 重建误差的空间分解（高梯度区 vs 均质区）
    ax = axes[2]
    ed = json.load(open(os.path.join(R, 'err_decomp.json'), encoding='utf-8'))
    glabels = ['均匀2×2×2\n(CR=8.0)', '本文等CR\n(CR=8.0)', '本文推荐配置\n(CR=9.22)']
    hi = [ed['uniform2']['hi'], ed['isoCR2']['hi'], ed['recommended']['hi']]
    lo = [ed['uniform2']['lo'], ed['isoCR2']['lo'], ed['recommended']['lo']]
    x = np.arange(3)
    b1 = ax.bar(x - .19, hi, .38, color=C_ACC, alpha=.92, label='高梯度区（梯度前10%）')
    b2 = ax.bar(x + .19, lo, .38, color=C_MAIN, alpha=.75, label='均质区')
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 12,
                    '%.0f' % b.get_height(), ha='center', fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(glabels, fontsize=9)
    ax.set_ylabel('RMSE（mD）')
    ax.set_ylim(0, 850)
    ax.legend(fontsize=9, loc='upper right')
    ax.set_title('(c) 重建误差的空间分解')
    fig.tight_layout()
    sv(fig, 'fig10_baseline.png')


# ---------------- 图11 HGCR 与随机基线 ----------------
def fig11():
    fig, ax = plt.subplots(figsize=(6.8, 5))
    ax.scatter(act['Fine_Vol_%'], act['HGCR_%'], s=9, alpha=.5, color=C_MAIN)
    lo, hi = 0, 100
    ax.plot([lo, hi], [lo, hi], 'k--', lw=1.3, label='随机分配基线 y = x')
    b = N['best']
    ax.scatter([b['fine_vol']], [b['HGCR']], marker='*', s=260, color=C_ACC,
               zorder=5, label='最优配置（提升 %.2f 倍）' % b['HGCR_lift'])
    ax.set_xlabel('次高及以上分辨率体素占比（随机分配基线）(%)')
    ax.set_ylabel('HGCR (%)')
    ax.set_xlim(-2, 102)
    ax.set_ylim(-2, 102)
    ax.legend(fontsize=9)
    fig.tight_layout()
    sv(fig, 'fig11_hgcr.png')


if __name__ == '__main__':
    fig1(); fig2(); fig3(); fig4(); fig5(); fig6()
    fig7(); fig8(); fig9(); fig10(); fig11()
    print('[done] 全部图表已输出到', OUT)
