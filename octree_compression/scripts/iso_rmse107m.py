import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
"""补算 iso-RMSE 对照：在 107M 上找到与均匀基线同 RMSE 的八叉树配置，报告其 CR。

跨方法比较不能用绝对 HGCR（受细块占比污染），但 iso-CR / iso-RMSE 的 RMSE/CR 对照是干净的。
输入：results/paper107m_numbers.json（best.w, best.T_J）+ results/baseline107m.json
输出：results/iso_rmse107m.json
"""
import json
import sys
import time

import numpy as np

from octree_compression.evaluate import FastEval                      # noqa: E402
import gcr_lean                                    # noqa: E402

NPZ = r'D:\voxel\fast\out\full107m.npz'
SIG = 869.49
PMAX = 999856.35
FIN = 2


def main():
    N = json.load(open(r'D:\voxel\fast\results\paper107m_numbers.json',
                       encoding='utf-8'))
    UNI = json.load(open(r'D:\voxel\fast\results\baseline107m.json',
                         encoding='utf-8'))
    ev = FastEval(NPZ, with_grad=False, with_values=True)
    values32 = ev.values.astype(np.float32)
    go = gcr_lean.grad_sublattice(values32, ev.meta['dx'], ev.meta['dy'],
                                  ev.meta['dz'])

    W = tuple(N['best']['w'])
    TJ0 = N['best']['T_J']

    def run(tj):
        isf = ev.finalize(ev.leaves(W[0], W[1], W[2], W[3], 0.0, tj, 1.0))
        m = ev.metrics(isf, finest_level=FIN)
        recon = gcr_lean.build_recon(ev, isf)
        gr = gcr_lean.grad_sublattice(recon, ev.meta['dx'], ev.meta['dy'],
                                      ev.meta['dz'])
        g = gcr_lean.pearson(go, gr)
        del recon, gr
        return dict(T_J=tj, CR=m['CR'], blocks=int(m['Num_Blocks']),
                    RMSE=m['RMSE'], RMSE_sig=m['RMSE'] / SIG,
                    PSNR=float(20 * np.log10(PMAX / m['RMSE'])),
                    HGCR=m['HGCR_%'], fine_vol=m['Fine_Vol_%'],
                    HGCR_lift=m['HGCR_lift'], GCR=g,
                    Score=m['CR'] * g * m['HGCR_%'] / 100.0)

    out = []
    for u in UNI:
        tgt = u['RMSE']
        # RMSE 随 T_J 单调增 → 二分
        lo, hi = 0.02, 2.0
        for _ in range(26):
            mid = 0.5 * (lo + hi)
            r = run(mid)
            if r['RMSE'] < tgt:
                lo = mid
            else:
                hi = mid
        row = run(0.5 * (lo + hi))
        row['target'] = 'uniform s=%d' % u['s']
        row['u'] = u
        row['CR_gain'] = row['CR'] / u['CR']
        out.append(row)
        print('[isoRMSE %s] target RMSE=%.1f → 八叉树 T_J=%.4f CR=%.2f '
              'RMSE=%.1f GCR=%.4f | 均匀 CR=%.2f → CR增益 %.2fx'
              % (row['target'], tgt, row['T_J'], row['CR'], row['RMSE'],
                 row['GCR'], u['CR'], row['CR_gain']), flush=True)

    json.dump(out, open(r'D:\voxel\fast\results\iso_rmse107m.json', 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=2)
    print('[ok] written iso_rmse107m.json')


if __name__ == '__main__':
    main()
