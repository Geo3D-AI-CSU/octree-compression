import pandas as pd
import numpy as np
from collections import defaultdict


def _gradient_matching_dense(field, dx, dy, dz, octree_size):
    """在"不补零"网格上，复现"补齐做法"（octree_size^3 + 高侧 NaN 填充）的梯度。

    补齐做法中，数据位于 [0,nx)，NaN 填充位于 [nx, octree_size)，因此：
      - 高侧边界体素：中心差分遇到 NaN 邻居 → 梯度为 NaN
      - 低侧边界体素(x=0)：数组边 → 单侧差分 → 有限值
    这里仅在高侧补 1 个体素的 NaN 后求导再裁剪，即可逐位复现。
    """
    nx, ny, nz = field.shape
    padx = 1 if nx < octree_size else 0
    pady = 1 if ny < octree_size else 0
    padz = 1 if nz < octree_size else 0
    padded = np.full((nx + padx, ny + pady, nz + padz), np.nan)
    padded[:nx, :ny, :nz] = field
    g = np.gradient(padded, dx, dy, dz)
    return (g[0][:nx, :ny, :nz],
            g[1][:nx, :ny, :nz],
            g[2][:nx, :ny, :nz])


def calculate_local_gcr(blocks, g_orig):
    local_metrics = []
    level_metrics = defaultdict(list)

    for (x, y, z, size, val) in blocks:
        slc = (slice(x, x + size), slice(y, y + size), slice(z, z + size))

        go_x = g_orig[0][slc]
        go_y = g_orig[1][slc]
        go_z = g_orig[2][slc]

        grad_energy = np.sqrt(go_x ** 2 + go_y ** 2 + go_z ** 2)

        with np.errstate(invalid='ignore'):
            complexity = np.nanstd(grad_energy)

        if np.isnan(complexity):
            local_score = np.nan
        else:
            local_score = 1.0 / (1.0 + complexity)

        local_metrics.append(local_score)
        level_metrics[size].append(local_score)

    return local_metrics, level_metrics


def evaluate_and_save(blocks, origin, spacing, attr_name, grid_manager, output_path, use_log=False, finest_level=1):
    dx, dy, dz = spacing
    ox, oy, oz = origin
    octree_size = grid_manager.octree_size

    recon_grid = np.full_like(grid_manager.values, np.nan)
    level_grid = np.full_like(grid_manager.values, np.nan)

    lod_counts = defaultdict(int)
    lod_volumes = defaultdict(int)

    for (x, y, z, size, val) in blocks:
        recon_grid[x:x + size, y:y + size, z:z + size] = val
        level_grid[x:x + size, y:y + size, z:z + size] = size

        lod_counts[size] += 1
        lod_volumes[size] += size ** 3

    orig_mask = ~np.isnan(grid_manager.values)
    recon_mask = ~np.isnan(recon_grid)
    eval_mask = orig_mask & recon_mask

    orig_vals = grid_manager.values[eval_mask]
    recon_vals = recon_grid[eval_mask]

    n_orig = np.sum(orig_mask)
    n_blocks = len(blocks)
    cr = n_orig / n_blocks if n_blocks > 0 else 1.0
    space_saving = (1.0 - 1.0 / cr) * 100

    total_blocks = sum(lod_counts.values())
    total_volume = sum(lod_volumes.values())

    if use_log:
        orig_vals_phys = 10 ** orig_vals - 1e-3
        recon_vals_phys = 10 ** recon_vals - 1e-3
    else:
        orig_vals_phys = orig_vals
        recon_vals_phys = recon_vals

    if len(orig_vals_phys) > 0:
        rmse = np.sqrt(np.mean((orig_vals_phys - recon_vals_phys) ** 2))
        max_val = np.max(orig_vals_phys)
        psnr = 20 * np.log10(max_val / (rmse + 1e-12))
        max_ae = np.max(np.abs(orig_vals_phys - recon_vals_phys))
    else:
        rmse, psnr, max_ae = np.nan, np.nan, np.nan

    # 全局 GCR / HGCR：梯度用高侧 NaN 填充复现补齐做法的边界行为
    g_orig = _gradient_matching_dense(grid_manager.values, dx, dy, dz, octree_size)
    g_recon = _gradient_matching_dense(recon_grid, dx, dy, dz, octree_size)

    grad_energy_full = np.sqrt(g_orig[0] ** 2 + g_orig[1] ** 2 + g_orig[2] ** 2)
    valid_grad_energy = grad_energy_full[eval_mask]

    if len(valid_grad_energy) > 0:
        p90_threshold = np.nanpercentile(valid_grad_energy, 90)
        high_grad_mask = eval_mask & (grad_energy_full >= p90_threshold)

        high_grad_levels = level_grid[high_grad_mask]
        # 最细分辨率 = 数据固有最细有意义尺度（原生体素=1；4 倍下采样数据=父尺度 4）
        captured_by_high_res = np.sum(high_grad_levels <= finest_level)
        total_high_grad_voxels = len(high_grad_levels)

        hgcr = captured_by_high_res / total_high_grad_voxels if total_high_grad_voxels > 0 else np.nan
    else:
        hgcr = np.nan

    grad_valid_mask = eval_mask & \
                      ~np.isnan(g_orig[0]) & ~np.isnan(g_orig[1]) & ~np.isnan(g_orig[2]) & \
                      ~np.isnan(g_recon[0]) & ~np.isnan(g_recon[1]) & ~np.isnan(g_recon[2])

    if np.any(grad_valid_mask):
        def flatten_std(*arrays):
            flat = np.concatenate([a[grad_valid_mask].ravel() for a in arrays])
            if np.std(flat) > 0:
                return (flat - np.mean(flat)) / np.std(flat)
            else:
                return flat - np.mean(flat)

        orig_flat = flatten_std(*g_orig)
        recon_flat = flatten_std(*g_recon)
        gcr_global = np.corrcoef(orig_flat, recon_flat)[0, 1]
    else:
        gcr_global = np.nan

    local_gcrs, level_gcrs_dict = calculate_local_gcr(blocks, g_orig)

    valid_local_gcrs = [v for v in local_gcrs if not np.isnan(v)]
    mean_local_gcr = np.mean(valid_local_gcrs) if valid_local_gcrs else np.nan

    mean_gcr_per_level = {}
    for lvl, vals in level_gcrs_dict.items():
        valid_vals = [v for v in vals if not np.isnan(v)]
        mean_gcr_per_level[lvl] = np.mean(valid_vals) if valid_vals else np.nan

    print("\n" + "=" * 80)
    print("[算法性能评估指标 - Algorithm Performance]")
    print(f"  > 原始体素数量: {n_orig}")
    print(f"  > 优化后块数量: {n_blocks}")
    print(f"  > 压缩比 (CR): {cr:.2f}X (节省 {space_saving:.2f}%)")
    print(f"  > 均方根误差 (RMSE): {rmse:.4f}")
    print(f"  > 最大绝对误差 (MaxAE): {max_ae:.4f}")
    print(f"  > 峰值信噪比 (PSNR): {psnr:.2f} dB")
    print(f"  > 高梯度区捕捉率 (HGCR - Top 10%): {hgcr * 100:.2f}%" if not np.isnan(hgcr) else "  > 高梯度区捕捉率 (HGCR): NaN")
    print(f"  > 全局结构梯度一致性 (Global GCR): {gcr_global if not np.isnan(gcr_global) else 'NaN'}")
    print(f"  > 局部平均特征捕捉度 (Mean Local GCR): {mean_local_gcr if not np.isnan(mean_local_gcr) else 'NaN'}")
    print("=" * 80 + "\n")

    metrics_row = {
        "Num_Original": n_orig,
        "Num_Blocks": n_blocks,
        "CR": cr,
        "Space_Saving_%": space_saving,
        "RMSE": rmse,
        "MaxAE": max_ae,
        "PSNR_dB": psnr,
        "HGCR_%": hgcr * 100 if not np.isnan(hgcr) else np.nan,
        "Global_GCR": gcr_global,
        "Mean_Local_GCR": mean_local_gcr
    }

    for lvl in sorted(lod_counts.keys()):
        metrics_row[f"Mean_GCR_Level_{lvl}"] = mean_gcr_per_level.get(lvl, np.nan)
        metrics_row[f"Count_Pct_Level_{lvl}"] = lod_counts[lvl] / total_blocks * 100
        metrics_row[f"Vol_Pct_Level_{lvl}"] = lod_volumes[lvl] / total_volume * 100

    metrics_df = pd.DataFrame([metrics_row])
    metrics_path = output_path.replace(".csv", "_metrics_localGCR.csv")
    metrics_df.to_csv(metrics_path, index=False)
    print(f"[*] 论文评估指标已保存: {metrics_path}")

    output_data = []
    for i, (x, y, z, size, val) in enumerate(blocks):
        block_center_x = ox + (x + size / 2.0 - 0.5) * dx
        block_center_y = oy + (y + size / 2.0 - 0.5) * dy
        block_center_z = oz + (z + size / 2.0 - 0.5) * dz

        block_gcr = local_gcrs[i] if i < len(local_gcrs) else np.nan

        if use_log and not np.isnan(val):
            physical_val = 10 ** val - 1e-3
        else:
            physical_val = val

        output_data.append({
            "BLOCK_CENTER_X": block_center_x,
            "BLOCK_CENTER_Y": block_center_y,
            "BLOCK_CENTER_Z": block_center_z,
            "SCALE_X": size * dx,
            "SCALE_Y": size * dy,
            "SCALE_Z": size * dz,
            "OCTREE_LEVEL": size,
            f"MEAN_{attr_name}": physical_val,
            "Local_GCR": block_gcr
        })

    pd.DataFrame(output_data).to_csv(output_path, index=False)
    print(f"[*] 块信息 CSV 已保存: {output_path}")
