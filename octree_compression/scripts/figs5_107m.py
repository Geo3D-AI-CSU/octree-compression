import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
"""追加图：fig12 等误差条件下压缩比对照；fig13 推荐配置块尺度分布 + ε_c 影响。

读取 results/iso_rmse107m.json、results/levels107m.json、paper107m_numbers.json。
"""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

R = r'D:\voxel\fast\results'
OUT = r'D:\voxel\fast\figs4'
os.makedirs(OUT, exist_ok=True)

N = json.load(open(os.path.join(R, 'paper107m_numbers.json'), encoding='utf-8'))
ISO = json.load(open(os.path.join(R, 'iso_rmse107m.json'), encoding='utf-8'))
LV = json.load(open(os.path.join(R, 'levels107m.json'), encoding='utf-8'))
UNI = N['uniform']

C_MAIN, C_ACC, C_GREY, C_OK = '#2b6cb0', '#c0392b', '#7f8c8d', '#27865a'


def sv(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=170)
    plt.close(fig)
    print('[fig]', name, flush=True)


def fig12():
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.4))

    # (a) iso-RMSE：同一误差预算下的压缩比
    ax = axes[0]
    labels = ['均匀 2×2×2\nRMSE %.0f mD' % UNI[0]['RMSE'],
              '均匀 3×3×3\nRMSE %.0f mD' % UNI[1]['RMSE'],
              '均匀 4×4×4\nRMSE %.0f mD' % UNI[2]['RMSE']]
    x = np.arange(3)
    wd = 0.36
    octree_cr = [ISO[0]['CR'], ISO[1]['CR'], ISO[2]['CR']]
    uni_cr = [u['CR'] for u in UNI]
    b1 = ax.bar(x - wd / 2, uni_cr, wd, color=C_GREY, label='均匀下采样')
    b2 = ax.bar(x + wd / 2, octree_cr, wd, color=C_MAIN, label='本文方法（等 RMSE）')
    for b, v in list(zip(b1, uni_cr)) + list(zip(b2, octree_cr)):
        ax.text(b.get_x() + b.get_width() / 2, v / 2, '%.1f' % v,
                ha='center', va='center', fontsize=9, color='w')
    for i, r in enumerate(ISO):
        g = r['CR_gain']
        ax.annotate('%.2f×' % g, (i + wd / 2, octree_cr[i] + 2),
                    ha='center', fontsize=10,
                    color=C_OK if g >= 1 else C_ACC, fontweight='bold')
    ax.set_ylim(0, 74)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel('压缩比 CR')
    ax.legend(fontsize=9)
    ax.set_title('(a) 等 RMSE 条件下的压缩比对照')

    # (b) iso-CR：同一压缩比下的 RMSE 与 GCR
    ax = axes[1]
    xs = np.array([0, 0.5])
    wd = 0.2
    for i, (iso, u) in enumerate(zip(N['isoCR'][:2], UNI[:2])):
        pass
    labels2 = ['CR %.1f\n(均匀2档)' % UNI[0]['CR'],
               'CR %.1f\n(均匀3档)' % UNI[1]['CR']]
    vals_u = [UNI[0]['RMSE'], UNI[1]['RMSE']]
    vals_o = [N['isoCR'][0]['RMSE'], N['isoCR'][1]['RMSE']]
    b1 = ax.bar(xs - wd / 2, vals_u, wd, color=C_GREY, label='均匀下采样')
    b2 = ax.bar(xs + wd / 2, vals_o, wd, color=C_MAIN, label='本文方法（等 CR）')
    for b, v in list(zip(b1, vals_u)) + list(zip(b2, vals_o)):
        ax.text(b.get_x() + b.get_width() / 2, v / 2, '%.0f' % v,
                ha='center', va='center', fontsize=9, color='w')
    for i, (u, o) in enumerate(zip(vals_u, vals_o)):
        ax.annotate('%.1f%%' % (100 * (o - u) / u), (xs[i] + wd / 2, max(u, o) + 28),
                    ha='center', fontsize=10, color=C_OK, fontweight='bold')
    ax.set_ylim(0, 800)
    ax.set_xlim(-0.35, 0.85)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels2, fontsize=9)
    ax.set_ylabel('RMSE（mD）')
    ax.legend(fontsize=9)
    ax.set_title('(b) 等 CR 条件下的重建误差对照')
    fig.tight_layout()
    sv(fig, 'fig12_iso.png')


def fig13():
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2))
    # (a) 推荐配置块尺度分布
    ax = axes[0]
    p = {int(k): v for k, v in LV['best_levels']['pct'].items()}
    lv = sorted(p)
    names = {0: '1³（未合并）', 1: '2³', 2: '4³', 3: '8³', 4: '16³', 5: '32³',
             6: '64³', 7: '128³', 8: '256³'}
    vals = [p[k] for k in lv]
    cols = [C_ACC, C_MAIN, C_OK, '#8e44ad', '#d35400', '#16a085',
            '#7f8c8d', '#2c3e50', '#95a5a6']
    b = ax.bar([names[k] for k in lv], vals,
               color=[cols[k % len(cols)] for k in lv])
    for bb, v in zip(b, vals):
        ax.text(bb.get_x() + bb.get_width() / 2, v + 0.8, '%.1f%%' % v,
                ha='center', fontsize=9)
    ax.set_ylabel('占最终块数的比例（%）')
    ax.set_title('(a) 推荐配置的块尺度构成（CR=%.2f）' % LV['best_levels']['CR'])

    # (b) ε_c 对可达压缩比的影响
    ax = axes[1]
    tags = ['父—子一致性容差\n$\\varepsilon_c$=0.01', '$\\varepsilon_c$=0.05\n（本文）',
            '$\\varepsilon_c$=1.0']
    e01, e05, e10 = LV['eps_0.01'], LV['eps_0.05'], LV['eps_1']
    crs = [e01['CR'], e05['CR'], e10['CR']]
    rms = [e01['RMSE'], e05['RMSE'], e10['RMSE']]
    xx = np.arange(3)
    l1, = ax.plot(xx, crs, 'o-', color=C_MAIN, lw=1.8, label='可达压缩比 CR')
    ax.set_yscale('log')
    ax.set_ylabel('压缩比 CR（对数轴）', color=C_MAIN)
    ax.set_xticks(xx)
    ax.set_xticklabels(tags, fontsize=9)
    ax2 = ax.twinx()
    l2, = ax2.plot(xx, rms, 's--', color=C_ACC, lw=1.6, label='RMSE（mD）')
    ax2.set_ylabel('RMSE（mD）', color=C_ACC)
    ax2.grid(False)
    ax.legend(handles=[l1, l2], fontsize=9, loc='upper left')
    ax.set_title('(b) 一致性容差的作用（$T_J$=2.0 充分放宽）')
    for i, (c, r) in enumerate(zip(crs, rms)):
        ax.annotate('%.1f' % c, (i, c * 1.6), ha='center', fontsize=9,
                    color=C_MAIN)
    fig.tight_layout()
    sv(fig, 'fig13_levels.png')


if __name__ == '__main__':
    fig12()
    fig13()
    print('[done]')
