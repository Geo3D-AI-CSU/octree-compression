import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
# -*- coding: utf-8 -*-
"""消融分析：从推荐配置出发，逐个删除单一复杂度指标（把该指标权重归零并重归一化其余权重），
评估 CR/RMSE/HGCR，对应论文 3.5 节表 3。"""
import sys
from octree_compression.evaluate import FastEval

SIGMA = 869.49   # 渗透率全局标准差（mD），来自 §3.1

ev = FastEval(r'D:\voxel\fast\out\full107m.npz')

def run(name, w):
    m = ev.evaluate(w[0], w[1], w[2], w[3], 0.0, 0.12, 1.0, 2)
    print('%-14s w=(%.4f,%.4f,%.4f,%.4f)  CR=%.2f  RMSE=%.2f mD (%.3fσ)  HGCR=%.2f%%  Fine=%.2f%%  lift=%.3f'
          % (name, w[0], w[1], w[2], w[3], m['CR'], m['RMSE'], m['RMSE'] / SIGMA,
             m['HGCR_%'], m['Fine_Vol_%'], m['HGCR_lift']))

w0 = [0.0685, 0.7978, 0.0287, 0.1050]   # 推荐配置（精确）

def leaveout(idx):
    w = list(w0)
    w[idx] = 0.0
    s = sum(w)
    return [x / s for x in w]

print('== 自检：推荐配置（应 CR≈9.22, RMSE≈535.31, HGCR≈66.37, lift≈1.035）==')
run('完整(推荐)', w0)
print()
print('== 消融 ==')
run('删 w_grad', leaveout(0))
run('删 w_std', leaveout(1))
run('删 w_entropy', leaveout(2))
run('删 w_structure', leaveout(3))
