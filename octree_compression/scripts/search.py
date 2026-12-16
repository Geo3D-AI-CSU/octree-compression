import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
"""在预计算特征上做大规模权重搜索。

用法示例：
  python search.py --npz out/full107m.npz --n 5000 --thresholds 0.12 --threshold_E 1.0 \
                   --finest 4 --out results/full_0.12.csv
"""

import argparse
import csv
import os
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
    ap.add_argument('--npz', required=True)
    ap.add_argument('--n', type=int, default=5000)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--thresholds', type=float, nargs='+', default=[0.12])
    ap.add_argument('--threshold_E', type=float, default=1.0)
    ap.add_argument('--penalty_coef', type=float, default=0.0)
    ap.add_argument('--finest', type=int, default=4)
    ap.add_argument('--out', required=True)
    ap.add_argument('--checkpoint', type=int, default=25)
    a = ap.parse_args()

    ev = FastEval(a.npz)
    print(f'[*] 网格 {ev.nx}x{ev.ny}x{ev.nz}，有效体素 {ev.n_valid:,}，'
          f'高梯度 {ev.n_high:,}，Lmax={ev.Lmax}')

    rng = np.random.default_rng(a.seed)
    W = rng.dirichlet((1, 1, 1, 1), size=a.n)

    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    fout = open(a.out, 'w', newline='', encoding='utf-8')
    wr = csv.DictWriter(fout, fieldnames=FIELDS)
    wr.writeheader()

    t0 = time.time()
    total = a.n * len(a.thresholds)
    done = 0
    for tj in a.thresholds:
        for i in range(a.n):
            wg, we, wh, ws = W[i]
            m = ev.evaluate(wg, we, wh, ws, a.penalty_coef, tj, a.threshold_E, a.finest)
            row = {
                'w_grad': wg, 'w_std': we, 'w_entropy': wh, 'w_structure': ws,
                'threshold_J': tj, 'threshold_E': a.threshold_E,
                'penalty_coef': a.penalty_coef, 'finest_level': a.finest,
            }
            for k in FIELDS:
                row.setdefault(k, m.get(k, ''))
            wr.writerow(row)
            done += 1
            if done % a.checkpoint == 0:
                fout.flush()
                el = time.time() - t0
                eta = el / done * (total - done)
                print(f'    {done}/{total}  CR={m["CR"]:.3f}  RMSE={m["RMSE"]:.2f}  '
                      f'HGCR={m["HGCR_%"]:.2f}%  lift={m["HGCR_lift"]:.3f}  '
                      f'GESR={m.get("GESR_%", float("nan")):.2f}%  '
                      f'已用 {el/60:.1f}min  预计剩余 {eta/60:.1f}min')
                sys.stdout.flush()
    fout.close()
    print(f'[*] 完成，结果写入 {a.out}，总耗时 {(time.time()-t0)/60:.1f} 分钟')


if __name__ == '__main__':
    main()
