import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
"""第二阶段定向加密采样：w_entropy<=0.15 区域 10000 组（T_J=0.12, T_E=1.0, finest=2）。

采样：Dirichlet(1,1,1,1) 拒绝采样（接受率约39%），seed=1234（可复现）。
计算方式与 results/full107m_draft_f2.csv 完全一致（字段、阈值、finest_level）。
输出：results/full107m_stage2_T012.csv
"""

import argparse
import csv
import sys
import time

import numpy as np

from octree_compression.evaluate import FastEval  # noqa: E402

FIELDS = ['w_grad', 'w_std', 'w_entropy', 'w_structure',
          'threshold_J', 'threshold_E', 'penalty_coef', 'finest_level',
          'CR', 'RMSE', 'Num_Blocks', 'Space_Saving_%',
          'HGCR_%', 'Fine_Vol_%', 'HGCR_lift', 'HGCR_gain_pp',
          'GESR_%', 'GESR_lift', 'HGCR_E_%', 'HGCR_E_lift']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--npz', default=r'D:\voxel\fast\out\full107m.npz')
    ap.add_argument('--csv', default=r'D:\voxel\fast\results\full107m_stage2_T012.csv')
    ap.add_argument('--n', type=int, default=10000)
    ap.add_argument('--wh-max', type=float, default=0.15)
    ap.add_argument('--tj', type=float, default=0.12)
    ap.add_argument('--te', type=float, default=1.0)
    ap.add_argument('--finest', type=int, default=2)
    ap.add_argument('--seed', type=int, default=1234)
    ap.add_argument('--checkpoint', type=int, default=100)
    a = ap.parse_args()

    print('[*] 加载预计算特征（约需数分钟）...', flush=True)
    t_load = time.time()
    ev = FastEval(a.npz)
    print('[*] 加载完成 %.0fs  网格 %dx%dx%d 有效体素 %d Lmax=%d' % (
        time.time() - t_load, ev.nx, ev.ny, ev.nz, ev.n_valid, ev.Lmax), flush=True)

    # 拒绝采样：Dirichlet(1,1,1,1)，接受 w_entropy <= wh_max（3倍过采样保证充足）
    rng = np.random.default_rng(a.seed)
    W = rng.dirichlet((1, 1, 1, 1), size=a.n * 3)
    W = W[W[:, 2] <= a.wh_max][:a.n]
    assert len(W) == a.n, '拒绝采样池不足（接受率过低），需加大过采样倍数'
    print('[*] 已生成 %d 组定向样本（w_entropy<=%.2f，seed=%d）' % (a.n, a.wh_max, a.seed),
          flush=True)

    fout = open(a.csv, 'w', newline='', encoding='utf-8')
    wr = csv.DictWriter(fout, fieldnames=FIELDS)
    wr.writeheader()

    t0 = time.time()
    for k, w in enumerate(W, 1):
        m = ev.evaluate(w[0], w[1], w[2], w[3], 0.0, a.tj, a.te, a.finest)
        row = {'w_grad': w[0], 'w_std': w[1], 'w_entropy': w[2], 'w_structure': w[3],
               'threshold_J': a.tj, 'threshold_E': a.te,
               'penalty_coef': 0.0, 'finest_level': a.finest}
        for key in FIELDS:
            row.setdefault(key, m.get(key, ''))
        wr.writerow(row)
        if k % a.checkpoint == 0:
            fout.flush()
            el = time.time() - t0
            eta = el / k * (a.n - k)
            print('    %d/%d  CR=%.3f  HGCR=%.2f%%  已用 %.1fmin  剩余 %.1fmin' % (
                k, a.n, m['CR'], m.get('HGCR_%', float('nan')), el / 60, eta / 60),
                flush=True)
    fout.close()
    print('[*] 完成，总耗时 %.1f min；结果写入 %s' % ((time.time() - t0) / 60, a.csv),
          flush=True)


if __name__ == '__main__':
    main()
