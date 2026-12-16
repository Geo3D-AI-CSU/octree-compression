import numpy as np
import csv
from .block_metrics import compute_energy_functional


class OctreeCoarsen:
    def __init__(self, voxel_array, stats,
                 w_grad, w_std, w_entropy, w_structure, penalty_coef,
                 threshold_J=0.3, threshold_E=0.01, max_print=200):
        self.grid = voxel_array
        self.nx, self.ny, self.nz = voxel_array.shape  # 实际网格尺寸（未补零）
        self.stats = stats
        self.w_grad = w_grad
        self.w_std = w_std
        self.w_entropy = w_entropy
        self.w_structure = w_structure
        self.penalty_coef = penalty_coef
        self.T_J = threshold_J
        self.T_E = threshold_E
        self.final_blocks = []
        self.epsilon_consist = 0.05
        self._debug_counter = 0
        self.max_print = max_print

        print(
            f"[*] OctreeCoarsen 初始化完成: threshold_J={self.T_J}, threshold_E={self.T_E}, epsilon={self.epsilon_consist}"
        )

    def build(self, x, y, z, size, depth=0):
        # 跳过数据范围之外：块完全在数据外 → 无效（补齐做法中这些位置是 NaN 填充区）
        if x >= self.nx or y >= self.ny or z >= self.nz:
            return False, None, float('inf')

        indent = "  " * depth

        if size == 1:
            val = self.grid[x, y, z]
            if np.isnan(val):
                return False, None, float('inf')
            return True, val, 1e-6

        half = size // 2
        children_status = []

        for i in range(2):
            for j in range(2):
                for k in range(2):
                    status = self.build(
                        x + i * half,
                        y + j * half,
                        z + k * half,
                        half,
                        depth + 1
                    )
                    children_status.append(
                        (x + i * half, y + j * half, z + k * half, half, status)
                    )

        valid_children = [s for _, _, _, _, s in children_status if s[0]]

        if len(valid_children) == 8:

            block = self.grid[x:x + size, y:y + size, z:z + size]
            J_B, norm_E_B = compute_energy_functional(
                block, self.stats,
                self.w_grad, self.w_std, self.w_entropy, self.w_structure,
                self.penalty_coef)

            child_J = [s[2] for s in valid_children]
            max_child_J = max(child_J) if len(child_J) > 0 else 0.0

            if half == 1:
                consistency_check = True
            else:
                consistency_check = (J_B <= max_child_J + self.epsilon_consist)

            if self._debug_counter < self.max_print:
                print(
                    f"{indent}[Check] pos=({x},{y},{z}), size={size}, "
                    f"J_B={J_B:.4f}, E={norm_E_B:.4f}, child_max={max_child_J:.4f}, "
                    f"cons={consistency_check}"
                )
                self._debug_counter += 1

            if J_B <= self.T_J and norm_E_B <= self.T_E and consistency_check:
                mean_val = np.nanmean(block)
                return True, mean_val, J_B

        # fallback：收集子节点
        for cx, cy, cz, csize, cstatus in children_status:
            is_leaf, cval, _ = cstatus
            if is_leaf and cval is not None and not np.isnan(cval):
                self.final_blocks.append((cx, cy, cz, csize, cval))

        return False, None, float('inf')

    def get_blocks(self):
        print(f"[*] 总共生成 final_blocks 数量: {len(self.final_blocks)}")
        return self.final_blocks
