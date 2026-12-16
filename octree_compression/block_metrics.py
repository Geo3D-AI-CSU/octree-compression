import numpy as np


def compute_energy_functional(block, stats,
                              w_grad, w_std, w_entropy, w_structure,
                              penalty_coef):
    valid_mask = ~np.isnan(block)
    valid_count = valid_mask.sum()
    total_count = block.size

    if valid_count < 4:
        return float('inf'), float('inf')

    valid_ratio = valid_count / total_count

    block_valid = block[valid_mask]
    mean_val = np.mean(block_valid)

    # -------------------------
    # 1. MSE
    # -------------------------
    mse = np.mean((block_valid - mean_val) ** 2)
    norm_mse = mse / (stats['max_std'] ** 2 + 1e-8)

    if min(block.shape) < 2:
        return norm_mse, norm_mse

    # -------------------------
    # 2. 局部填充（仅用于梯度）
    # -------------------------
    block_filled = np.copy(block)
    block_filled[~valid_mask] = mean_val

    # -------------------------
    # 3. std
    # -------------------------
    norm_std = np.clip(np.std(block_valid) / (stats['max_std'] + 1e-8), 0.0, 1.0)

    # -------------------------
    # 4. gradient
    # -------------------------
    gx, gy, gz = np.gradient(block_filled, stats['dx'], stats['dy'], stats['dz'])

    gx_v, gy_v, gz_v = gx[valid_mask], gy[valid_mask], gz[valid_mask]

    grad_mag = np.sqrt(gx_v ** 2 + gy_v ** 2 + gz_v ** 2)
    norm_grad = np.clip(np.mean(grad_mag) / (stats['max_grad'] + 1e-8), 0.0, 1.0)

    # -------------------------
    # 5. structure tensor
    # -------------------------
    gx_m = gx_v - np.mean(gx_v)
    gy_m = gy_v - np.mean(gy_v)
    gz_m = gz_v - np.mean(gz_v)

    J_tensor = np.array([
        [np.mean(gx_m * gx_m), np.mean(gx_m * gy_m), np.mean(gx_m * gz_m)],
        [np.mean(gy_m * gx_m), np.mean(gy_m * gy_m), np.mean(gy_m * gz_m)],
        [np.mean(gz_m * gx_m), np.mean(gz_m * gy_m), np.mean(gz_m * gz_m)]
    ])

    try:
        eigvals = np.linalg.eigvals(J_tensor)
        l1, l2, l3 = sorted(np.abs(eigvals), reverse=True)
        anisotropy = (l1 - l3) / (l1 + 1e-8)
    except Exception:
        anisotropy = 0.0

    norm_structure = np.clip(1.0 - anisotropy, 0.0, 1.0)

    # -------------------------
    # 6. entropy
    # -------------------------
    try:
        hist, _ = np.histogram(block_valid, bins=8)
        p = hist / (np.sum(hist) + 1e-8)
        p = p[p > 0]
        entropy = -np.sum(p * np.log(p))
        norm_entropy = np.clip(entropy / np.log(8), 0.0, 1.0)
    except ValueError:
        norm_entropy = 0.0

    # -------------------------
    # 7. 综合局部复杂度 C(B)
    # -------------------------
    total_w = w_grad + w_std + w_entropy + w_structure
    if total_w > 0:
        w_g = w_grad / total_w
        w_e = w_std / total_w
        w_h = w_entropy / total_w
        w_s = w_structure / total_w
    else:
        w_g = w_e = w_h = w_s = 0.25

    C_B = (w_g * norm_grad +
           w_e * norm_std +
           w_h * norm_entropy +
           w_s * norm_structure)

    # 公式(16): 边界惩罚 J_B = C(B) · (1 + λ·(1-η))
    penalty = 1.0 + penalty_coef * (1.0 - valid_ratio)

    J_B = C_B * penalty

    return J_B, norm_mse
