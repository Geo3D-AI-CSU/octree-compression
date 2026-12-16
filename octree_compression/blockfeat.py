"""逐块特征的批量（向量化）计算。

目标：与 block_metrics.compute_energy_functional 在数学上等价，
但一次处理 (B, s, s, s) 的一整批块，避免 Python 递归。

关键：四个 norm 与权重 w 无关，因此这里只算 norm，权重留到搜索阶段再乘。
"""

import numpy as np

LOG8 = np.log(8.0)
TWO_PI_3 = 2.0943951023931953


def grad_axis(V, axis, h):
    """等价于 np.gradient 沿第 axis 个空间轴（V 形状为 (B, s0, s1, s2)）。

    复现 np.gradient 的边界行为：内部中心差分，两端一阶单侧差分。
    """
    a = axis + 1
    n = V.shape[a]
    if n <= 1:
        return np.zeros_like(V)
    d = np.diff(V, axis=a)
    if n == 2:
        g = np.concatenate([d, d], axis=a)
    else:
        first = np.take(d, [0], axis=a)
        last = np.take(d, [n - 2], axis=a)
        inter = (np.take(d, np.arange(1, n - 1), axis=a) +
                 np.take(d, np.arange(0, n - 2), axis=a)) * 0.5
        g = np.concatenate([first, inter, last], axis=a)
    return g / h


def eig3_sym(a00, a11, a22, a01, a02, a12):
    """3x3 实对称矩阵特征值的解析闭式解，返回 (e1 >= e2 >= e3)。"""
    p1 = a01 * a01 + a02 * a02 + a12 * a12
    q = (a00 + a11 + a22) / 3.0
    p2 = (a00 - q) ** 2 + (a11 - q) ** 2 + (a22 - q) ** 2 + 2.0 * p1
    p = np.sqrt(np.maximum(p2, 0.0) / 6.0)
    small = p < 1e-14
    ps = np.where(small, 1.0, p)
    b00 = (a00 - q) / ps
    b11 = (a11 - q) / ps
    b22 = (a22 - q) / ps
    b01 = a01 / ps
    b02 = a02 / ps
    b12 = a12 / ps
    det = (b00 * (b11 * b22 - b12 * b12)
           - b01 * (b01 * b22 - b12 * b02)
           + b02 * (b01 * b12 - b11 * b02))
    r = np.clip(det * 0.5, -1.0, 1.0)
    phi = np.arccos(r) / 3.0
    e1 = q + 2.0 * p * np.cos(phi)
    e3 = q + 2.0 * p * np.cos(phi + TWO_PI_3)
    e2 = 3.0 * q - e1 - e3
    e1 = np.where(small, q, e1)
    e2 = np.where(small, q, e2)
    e3 = np.where(small, q, e3)
    return e1, e2, e3


def block_norms(V, dx, dy, dz, max_std, max_grad):
    """批量计算块的四个归一化特征。

    参数
    ----
    V : (B, s, s, s) float 数组，可含 NaN
    dx, dy, dz : 体素间距
    max_std, max_grad : 全局归一化基准

    返回
    ----
    dict，每项形状为 (B,)：
        norm_grad, norm_std, norm_entropy, norm_structure,
        norm_mse, valid_ratio, mean, cnt, sse_p, sse_p2
    (sse_p / sse_p2 为物理空间一阶/二阶和，由调用方在 log 模式下另行填充)
    """
    B = V.shape[0]
    ax = (1, 2, 3)
    nvox = V.shape[1] * V.shape[2] * V.shape[3]
    # 原版：min(block.shape) < 2 时提前返回 (norm_mse, norm_mse)，
    # 即 J_B 直接取 norm_mse 而非加权组合。这里用标志位标记，由搜索阶段处理。
    degen = min(V.shape[1], V.shape[2], V.shape[3]) < 2

    valid = ~np.isnan(V)
    cnt = valid.sum(axis=ax).astype(np.float64)
    total = float(nvox)

    csafe = np.where(cnt > 0, cnt, 1.0)

    # ---- 均值（等价于 np.mean(block[valid])）----
    sum_v = np.where(valid, V, 0.0).sum(axis=ax)
    mean = sum_v / csafe

    # ---- MSE / std ----
    dev = np.where(valid, V - mean[:, None, None, None], 0.0)
    mse = (dev * dev).sum(axis=ax) / csafe
    std = np.sqrt(np.maximum(mse, 0.0))

    norm_mse = mse / (max_std ** 2 + 1e-8)
    norm_std = np.clip(std / (max_std + 1e-8), 0.0, 1.0)

    # ---- 梯度（NaN 处填块均值后再求导，与原版一致）----
    Vf = np.where(valid, V, mean[:, None, None, None])
    gx = grad_axis(Vf, 0, dx)
    gy = grad_axis(Vf, 1, dy)
    gz = grad_axis(Vf, 2, dz)

    def masked_sum(x):
        return np.where(valid, x, 0.0).sum(axis=ax)

    def masked_sum2(x, y):
        return np.where(valid, x * y, 0.0).sum(axis=ax)

    sum_gx = masked_sum(gx)
    sum_gy = masked_sum(gy)
    sum_gz = masked_sum(gz)
    mgx = sum_gx / csafe
    mgy = sum_gy / csafe
    mgz = sum_gz / csafe

    gm = np.sqrt(gx * gx + gy * gy + gz * gz)
    norm_grad = np.clip(masked_sum(gm) / csafe / (max_grad + 1e-8), 0.0, 1.0)

    # ---- 结构张量（协方差）----
    cxx = masked_sum2(gx, gx) / csafe - mgx * mgx
    cyy = masked_sum2(gy, gy) / csafe - mgy * mgy
    czz = masked_sum2(gz, gz) / csafe - mgz * mgz
    cxy = masked_sum2(gx, gy) / csafe - mgx * mgy
    cxz = masked_sum2(gx, gz) / csafe - mgx * mgz
    cyz = masked_sum2(gy, gz) / csafe - mgy * mgz

    e1, e2, e3 = eig3_sym(cxx, cyy, czz, cxy, cxz, cyz)
    a1 = np.abs(e1)
    a2 = np.abs(e2)
    a3 = np.abs(e3)
    l1 = np.maximum(np.maximum(a1, a2), a3)
    l3 = np.minimum(np.minimum(a1, a2), a3)
    anisotropy = (l1 - l3) / (l1 + 1e-8)
    norm_structure = np.clip(1.0 - anisotropy, 0.0, 1.0)

    # ---- 信息熵（块内 min/max 自适应的 8 分箱，等价于 np.histogram(bins=8)）----
    flat = V.reshape(B, -1)
    vflat = valid.reshape(B, -1)
    vmin = np.where(vflat, flat, np.inf).min(axis=1)
    vmax = np.where(vflat, flat, -np.inf).max(axis=1)
    span = vmax - vmin
    deg = ~(span > 0)                        # 块内取值恒定 -> 熵为 0
    # 与 np.histogram 的快速路径一致：乘倒数而非除宽度
    recip = np.where(deg, 0.0, 8.0 / np.where(deg, 1.0, span))
    b = (flat - vmin[:, None]) * recip[:, None]
    np.floor(b, out=b)
    np.clip(b, 0, 7, out=b)
    bidx = b.astype(np.int64) + np.arange(B, dtype=np.int64)[:, None] * 8
    hist = np.bincount(bidx[vflat], minlength=B * 8).reshape(B, 8).astype(np.float64)
    p = hist / csafe[:, None]
    with np.errstate(divide='ignore', invalid='ignore'):
        ent = -np.sum(np.where(p > 0, p * np.log(np.where(p > 0, p, 1.0)), 0.0), axis=1)
    ent = np.where(deg, 0.0, ent)
    norm_entropy = np.clip(ent / LOG8, 0.0, 1.0)

    out = {
        'norm_grad': norm_grad,
        'norm_std': norm_std,
        'norm_entropy': norm_entropy,
        'norm_structure': norm_structure,
        'norm_mse': norm_mse,
        'valid_ratio': cnt / total,
        'mean': mean,
        'cnt': cnt,
        'sum_v': sum_v,
        'degen': np.full(B, degen, dtype=bool),
    }
    # cnt < 4 的块：原版直接返回 (inf, inf)，这里置 inf 供搜索阶段识别
    bad = cnt < 4
    if bad.any():
        out['norm_mse'] = np.where(bad, np.inf, out['norm_mse'])
    return out


def scalar_block_norms(block, dx, dy, dz, max_std, max_grad):
    """单个块的慢路径（用于边界被截断的块），逻辑与 block_norms 完全一致。"""
    res = block_norms(block[None, ...], dx, dy, dz, max_std, max_grad)
    return {k: (v[0] if np.ndim(v) else v) for k, v in res.items()}


def _xranges(n, chunk):
    i = 0
    while i < n:
        j = min(n, i + chunk)
        yield i, j
        i = j


def block_norms_stream(V, dx, dy, dz, max_std, max_grad, target_voxels=8_000_000):
    """单个超大块的流式计算（沿 x 分块累加），结果与 block_norms 等价但内存可控。

    顶层块被边界截断后体积可能接近整个数据域，一次性计算会爆内存。
    y/z 方向梯度不需要 x 向邻居，可直接分块；x 方向梯度带 1 层 halo 后裁掉。
    """
    assert V.shape[0] == 1
    sx, sy, sz = V.shape[1:]
    xchunk = max(1, int(target_voxels // max(1, sy * sz)))

    # ---- 第 1 遍：有效计数、一阶和、块内 min/max（直方图分箱需要）----
    cnt = 0.0
    s1 = 0.0
    vmin = np.inf
    vmax = -np.inf
    for a0, a1 in _xranges(sx, xchunk):
        sub = V[:, a0:a1]
        val = ~np.isnan(sub)
        c = float(val.sum())
        if c == 0:
            continue
        cnt += c
        s1 += float(np.where(val, sub, 0.0).sum())
        vmin = min(vmin, float(np.where(val, sub, np.inf).min()))
        vmax = max(vmax, float(np.where(val, sub, -np.inf).max()))

    if cnt < 4:
        return {k: np.array([0.0]) for k in
                ('norm_grad', 'norm_std', 'norm_entropy', 'norm_structure',
                 'mean', 'cnt')} | {'norm_mse': np.array([np.inf]),
                                    'valid_ratio': np.array([cnt / (sx * sy * sz)]),
                                    'cnt': np.array([cnt]), 'mean': np.array([0.0]),
                                    'sum_v': np.array([s1])}

    mean = s1 / cnt
    nvox = sx * sy * sz

    # ---- 第 2 遍：累加二阶量与梯度统计量 ----
    sumsq = 0.0
    sgx = sgy = sgz = 0.0
    sxx = syy = szz = sxy = sxz = syz = 0.0
    sgm = 0.0
    span = vmax - vmin
    deg = not (span > 0)
    recip = 0.0 if deg else 8.0 / span
    hist = np.zeros(8, dtype=np.float64)

    for a0, a1 in _xranges(sx, xchunk):
        sub = V[:, a0:a1]
        val = ~np.isnan(sub)
        if not val.any():
            continue
        core = np.where(val, sub, mean)

        d = np.where(val, sub - mean, 0.0)
        sumsq += float((d * d).sum())
        del d

        e0 = max(0, a0 - 1)
        e1 = min(sx, a1 + 1)
        gx_full = grad_axis(np.where(~np.isnan(V[:, e0:e1]), V[:, e0:e1], mean), 0, dx)
        off = a0 - e0
        gx = gx_full[:, off:off + (a1 - a0)]
        del gx_full
        gy = grad_axis(core, 1, dy)
        gz = grad_axis(core, 2, dz)

        gm = np.sqrt(gx * gx + gy * gy + gz * gz)
        sgm += float(np.where(val, gm, 0.0).sum())

        def ms(x):
            return float(np.where(val, x, 0.0).sum())

        def ms2(x, y):
            return float(np.where(val, x * y, 0.0).sum())

        sgx += ms(gx)
        sgy += ms(gy)
        sgz += ms(gz)
        sxx += ms2(gx, gx)
        syy += ms2(gy, gy)
        szz += ms2(gz, gz)
        sxy += ms2(gx, gy)
        sxz += ms2(gx, gz)
        syz += ms2(gy, gz)

        if not deg:
            b = (sub - vmin) * recip
            np.floor(b, out=b)
            np.clip(b, 0, 7, out=b)
            hist += np.bincount(b[val & ~np.isnan(sub)].astype(np.int64), minlength=8)
        del core, gx, gy, gz, gm

    mse = sumsq / cnt
    std = np.sqrt(max(mse, 0.0))
    mgx, mgy, mgz = sgx / cnt, sgy / cnt, sgz / cnt
    cxx = sxx / cnt - mgx * mgx
    cyy = syy / cnt - mgy * mgy
    czz = szz / cnt - mgz * mgz
    cxy = sxy / cnt - mgx * mgy
    cxz = sxz / cnt - mgx * mgz
    cyz = syz / cnt - mgy * mgz

    e1, e2, e3 = eig3_sym(np.array([cxx]), np.array([cyy]), np.array([czz]),
                          np.array([cxy]), np.array([cxz]), np.array([cyz]))
    a1, a2, a3 = abs(e1[0]), abs(e2[0]), abs(e3[0])
    l1, l3 = max(a1, a2, a3), min(a1, a2, a3)
    norm_structure = float(np.clip(1.0 - (l1 - l3) / (l1 + 1e-8), 0.0, 1.0))

    p = hist / cnt
    ent = -np.sum(p[p > 0] * np.log(p[p > 0])) if not deg else 0.0

    return {
        'norm_grad': np.array([float(np.clip(sgm / cnt / (max_grad + 1e-8), 0.0, 1.0))]),
        'norm_std': np.array([float(np.clip(std / (max_std + 1e-8), 0.0, 1.0))]),
        'norm_entropy': np.array([float(np.clip(ent / LOG8, 0.0, 1.0))]),
        'norm_structure': np.array([norm_structure]),
        'norm_mse': np.array([mse / (max_std ** 2 + 1e-8)]),
        'valid_ratio': np.array([cnt / float(nvox)]),
        'mean': np.array([mean]),
        'cnt': np.array([cnt]),
        'sum_v': np.array([s1]),
        'degen': np.array([min(sx, sy, sz) < 2]),
    }


def combine(w_grad, w_std, w_entropy, w_structure, penalty_coef, f):
    """由四个 norm 合成 J_B（权重在这一步才介入）。"""
    tot = w_grad + w_std + w_entropy + w_structure
    if tot > 0:
        wg = w_grad / tot
        we = w_std / tot
        wh = w_entropy / tot
        ws = w_structure / tot
    else:
        wg = we = wh = ws = 0.25
    C = (wg * f['norm_grad'] + we * f['norm_std']
         + wh * f['norm_entropy'] + ws * f['norm_structure'])
    return C * (1.0 + penalty_coef * (1.0 - f['valid_ratio']))
