"""基于预计算特征的快速八叉树评估。

换一组权重只做三件事：线性组合得 J_B、自底向上传播叶子掩码、聚合指标。
不含任何逐块 Python 循环，因此 5000 组权重可在上亿体素的数据上完成搜索。
"""

import json

import numpy as np

EPS_CONSIST = 0.05

KEYS = ['norm_grad', 'norm_std', 'norm_entropy', 'norm_structure',
        'norm_mse', 'valid_ratio', 'mean', 'cnt', 'sum_p', 'sum_p2', 'sse_b', 'degen']


class FastEval:
    def __init__(self, npz_path, with_grad=False, with_values=False):
        self.z = np.load(npz_path)
        with open(npz_path + '.meta.json', encoding='utf-8') as f:
            m = json.load(f)
        self.meta = m
        self.nx, self.ny, self.nz = m['nx'], m['ny'], m['nz']
        self.Lmax = m['Lmax']
        self.n_valid = m['n_valid']
        self.n_high = m['n_high_grad']
        self.use_log = bool(m['use_log'])
        self.octree_size = m['octree_size']

        self.shape = {}
        for L in range(self.Lmax + 1):
            s = 1 << L
            self.shape[L] = (-(-self.nx // s), -(-self.ny // s), -(-self.nz // s))

        self.f = {}
        for L in range(1, self.Lmax + 1):
            d = {}
            for k in KEYS:
                key = f'L{L}_{k}'
                if key in self.z.files:
                    d[k] = self.z[key]
                elif k == 'degen':
                    # 旧产物没有 degen 字段：该层所有块都是完整 s^3，不可能退化
                    d[k] = np.zeros(self.shape[L], dtype=bool)
                else:
                    raise KeyError(key)
            self.f[L] = d

        nv = self.nx * self.ny * self.nz
        self.valid = np.unpackbits(self.z['valid_mask'], count=nv).reshape(
            self.nx, self.ny, self.nz).astype(bool)

        self.H = {0: self.z['H0']}
        for L in range(1, self.Lmax + 1):
            self.H[L] = self.z[f'H{L}']

        # 梯度能量的层级聚合（能量加权指标用；老产物没有则为 None）
        if 'E0' in self.z.files:
            self.E = {0: self.z['E0']}
            self.HE = {0: self.z['HE0']}
            for L in range(1, self.Lmax + 1):
                self.E[L] = self.z[f'E{L}']
                self.HE[L] = self.z[f'HE{L}']
            self.e_all = float(m.get('e_all', 0.0))
            self.e_high = float(m.get('e_high', 0.0))
        else:
            self.E = self.HE = None
            self.e_all = self.e_high = 0.0

        self.g = [self.z['g0'], self.z['g1'], self.z['g2']] if with_grad else None
        self.values = self.z['values'] if with_values else None

    # ---------- 层级归约 ----------
    def _pad_to(self, prev, N, fill):
        tgt = (2 * N[0], 2 * N[1], 2 * N[2])
        a = np.full(tgt, fill, dtype=prev.dtype)
        a[:prev.shape[0], :prev.shape[1], :prev.shape[2]] = prev
        return a.reshape(N[0], 2, N[1], 2, N[2], 2).transpose(0, 2, 4, 1, 3, 5)

    def _upall(self, prev, N):
        return self._pad_to(prev, N, False).all(axis=(3, 4, 5))

    def _upmax(self, prev, N):
        return self._pad_to(prev.astype(np.float64), N, -np.inf).max(axis=(3, 4, 5))

    # ---------- 合并判定 ----------
    def leaves(self, w_grad, w_std, w_entropy, w_structure, penalty_coef, T_J, T_E):
        tot = w_grad + w_std + w_entropy + w_structure
        if tot > 0:
            wg = w_grad / tot
            we = w_std / tot
            wh = w_entropy / tot
            ws = w_structure / tot
        else:
            wg = we = wh = ws = 0.25

        leaf = {0: self.valid}
        Jv = None
        for L in range(1, self.Lmax + 1):
            N = self.shape[L]
            f = self.f[L]
            cl = self._upall(leaf[L - 1], N)
            C = (wg * f['norm_grad'] + we * f['norm_std']
                 + wh * f['norm_entropy'] + ws * f['norm_structure'])
            J = C * (1.0 + penalty_coef * (1.0 - f['valid_ratio']))
            mse = f['norm_mse']
            # 原版 block_metrics 的退化分支：min(block.shape) < 2 时直接 return norm_mse
            # （既不是加权组合，也不乘边界惩罚）。边界被截断的块才会走到这里。
            dg = f['degen'] > 0.5
            if dg.any():
                J = np.where(dg, mse, J)
            if L == 1:
                cond = (J <= T_J) & (mse <= T_E)
            else:
                mj = self._upmax(Jv, N)
                cond = (J <= T_J) & (mse <= T_E) & (J <= mj + EPS_CONSIST)
            leaf[L] = cl & cond
            Jv = np.where(leaf[L], J, -np.inf)
        return leaf

    def finalize(self, leaf):
        """最终块 = 本层是叶子且父层不是叶子（根层不作为块，与原版一致）。"""
        isf = {}
        for L in range(self.Lmax):
            N = self.shape[L]
            p = np.repeat(np.repeat(np.repeat(leaf[L + 1], 2, 0), 2, 1), 2, 2)
            p = p[:N[0], :N[1], :N[2]]
            isf[L] = leaf[L] & ~p
        return isf

    # ---------- 快速指标 ----------
    def metrics(self, isf, finest_level=4):
        counts = {}
        vol_valid = {}
        n_blocks = 0
        sse = 0.0
        hg = 0.0
        cf = 0.0
        e_fine = 0.0          # 细块内的梯度能量（全体素）
        e_high_fine = 0.0     # 细块内的梯度能量（仅高梯度体素）
        for L in range(self.Lmax):
            m = isf[L]
            c = int(np.count_nonzero(m))
            counts[L] = c
            n_blocks += c
            if c == 0:
                vol_valid[L] = 0.0
                continue
            if L == 0:
                vol_valid[L] = float(c)
            else:
                vol_valid[L] = float(self.f[L]['cnt'][m].sum())
                sse += float(self.f[L]['sse_b'][m].sum())
            if (1 << L) <= finest_level:
                hg += float(self.H[L][m].sum())
                cf += vol_valid[L]
                if self.E is not None:
                    e_fine += float(self.E[L][m].sum())
                    e_high_fine += float(self.HE[L][m].sum())

        cr = self.n_valid / n_blocks if n_blocks > 0 else 1.0
        rmse = float(np.sqrt(sse / self.n_valid)) if self.n_valid else float('nan')
        hgcr = 100.0 * hg / self.n_high if self.n_high else float('nan')
        fine_frac = 100.0 * cf / self.n_valid if self.n_valid else float('nan')

        out = {
            'Num_Original': self.n_valid,
            'Num_Blocks': n_blocks,
            'CR': cr,
            'Space_Saving_%': (1.0 - 1.0 / cr) * 100.0 if cr > 0 else float('nan'),
            'RMSE': rmse,
            'HGCR_%': hgcr,
            'Fine_Vol_%': fine_frac,               # 随机基线：全体体素落在细块的比例
            'HGCR_lift': hgcr / fine_frac if fine_frac > 0 else float('nan'),
            'HGCR_gain_pp': hgcr - fine_frac,
        }

        if self.E is not None and self.e_all > 0:
            gesr = 100.0 * e_fine / self.e_all
            hgcr_e = 100.0 * e_high_fine / self.e_high if self.e_high > 0 else float('nan')
            out['GESR_%'] = gesr                   # 梯度能量落在细块的比例
            out['GESR_lift'] = gesr / fine_frac if fine_frac > 0 else float('nan')
            out['HGCR_E_%'] = hgcr_e               # 高梯度体素的能量落在细块的比例
            out['HGCR_E_lift'] = hgcr_e / gesr if gesr > 0 else float('nan')
        out['counts'] = counts
        out['vol_valid'] = vol_valid
        return out

    def evaluate(self, w_grad, w_std, w_entropy, w_structure, penalty_coef,
                 T_J, T_E, finest_level=4):
        leaf = self.leaves(w_grad, w_std, w_entropy, w_structure, penalty_coef, T_J, T_E)
        isf = self.finalize(leaf)
        return self.metrics(isf, finest_level)

    # ---------- 完整评估（Global GCR / Local GCR），开销大，仅用于校验与终选 ----------
    def _reconstruct(self, isf):
        nx, ny, nz = self.nx, self.ny, self.nz
        recon = np.full((nx, ny, nz), np.nan)
        lvl = np.zeros((nx, ny, nz), dtype=np.int16)
        for L in range(self.Lmax):
            m = isf[L]
            if not m.any():
                continue
            s = 1 << L
            up = np.repeat(np.repeat(np.repeat(m, s, 0), s, 1), s, 2)[:nx, :ny, :nz]
            if L == 0:
                recon[up] = self.values[up]
            else:
                mv = np.repeat(np.repeat(np.repeat(self.f[L]['mean'], s, 0), s, 1), s, 2)
                recon[up] = mv[:nx, :ny, :nz][up]
                del mv
            lvl[up] = s
            del up
        return recon, lvl

    def full_metrics(self, isf, finest_level=4, dx=None, dy=None, dz=None):
        import sys
        from .utils import _gradient_matching_dense

        m = self.meta
        dx = m['dx'] if dx is None else dx
        dy = m['dy'] if dy is None else dy
        dz = m['dz'] if dz is None else dz

        recon, lvl = self._reconstruct(isf)
        go = self.g
        if go is None:
            raise RuntimeError('需要 with_grad=True 才能计算 Global GCR')
        gr = _gradient_matching_dense(recon, dx, dy, dz, self.octree_size)

        vmask = self.valid
        rmask = ~np.isnan(recon)
        eval_mask = vmask & rmask

        gv = (eval_mask & ~np.isnan(go[0]) & ~np.isnan(go[1]) & ~np.isnan(go[2])
              & ~np.isnan(gr[0]) & ~np.isnan(gr[1]) & ~np.isnan(gr[2]))

        def zs(arrs):
            flat = np.concatenate([a[gv].ravel() for a in arrs])
            sd = np.std(flat)
            return (flat - np.mean(flat)) / sd if sd > 0 else flat - np.mean(flat)

        gcr = float(np.corrcoef(zs(go), zs(gr))[0, 1])

        # HGCR（与原版一致：用 level_grid）
        ge = np.sqrt(go[0] ** 2 + go[1] ** 2 + go[2] ** 2)
        p90 = np.nanpercentile(ge[eval_mask], 90)
        hm = eval_mask & (ge >= p90)
        hgcr = 100.0 * np.count_nonzero(lvl[hm] <= finest_level) / max(1, np.count_nonzero(hm))

        # Local GCR
        blocks = self.block_list(isf)
        locals_ = []
        for (x, y, z, s, v) in blocks:
            sl = (slice(x, x + s), slice(y, y + s), slice(z, z + s))
            e = np.sqrt(go[0][sl] ** 2 + go[1][sl] ** 2 + go[2][sl] ** 2)
            with np.errstate(invalid='ignore'):
                sd = np.nanstd(e)
            if not np.isnan(sd):
                locals_.append(1.0 / (1.0 + sd))
        return {'Global_GCR': gcr,
                'HGCR_%_recon': hgcr,
                'Mean_Local_GCR': float(np.mean(locals_)) if locals_ else float('nan'),
                'eval_mask': eval_mask}

    def block_list(self, isf):
        out = []
        for L in range(self.Lmax):
            m = isf[L]
            if not m.any():
                continue
            s = 1 << L
            idx = np.argwhere(m)
            if L == 0:
                vals = self.values[tuple(idx.T)]
            else:
                vals = self.f[L]['mean'][m]
            for (i, j, k), v in zip(idx, vals):
                out.append((int(i) * s, int(j) * s, int(k) * s, s, float(v)))
        return out
