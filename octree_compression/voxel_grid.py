import pandas as pd
import numpy as np


class VoxelGrid:
    def __init__(self, csv_path, attr_name, use_log=False):
        print(f"[*] 正在加载数据: {csv_path}...")
        self.attr_name = attr_name
        self.use_log = use_log
        self.df = self._load_dataframe(csv_path, attr_name)

        self._build_grid()
        self._compute_global_stats()

    def _load_dataframe(self, path, attr_name):
        """按扩展名读取 CSV / CSV.gz / Parquet，只取需要的列（省内存）。"""
        cols = ['CELL_CENTER_X', 'CELL_CENTER_Y', 'CELL_CENTER_Z', attr_name]
        try:
            if path.lower().endswith('.parquet'):
                return pd.read_parquet(path, columns=cols)
            return pd.read_csv(path, usecols=cols)
        except Exception as e:
            raise ValueError(f"读取数据失败 ({path}): {e}")

    def _build_grid(self):
        ux = np.sort(self.df['CELL_CENTER_X'].unique())
        uy = np.sort(self.df['CELL_CENTER_Y'].unique())
        uz = np.sort(self.df['CELL_CENTER_Z'].unique())

        nx, ny, nz = len(ux), len(uy), len(uz)
        self.dx, self.dy, self.dz = (
            ux[1] - ux[0] if nx > 1 else 1.0,
            uy[1] - uy[0] if ny > 1 else 1.0,
            uz[1] - uz[0] if nz > 1 else 1.0,
        )
        self.origin = (ux[0], uy[0], uz[0])

        # 递归根尺寸仍取 2 的幂，但【不分配】octree_size^3 的补齐数组（补齐做法才会这么做）
        max_dim = max(nx, ny, nz)
        self.octree_size = 1
        while self.octree_size < max_dim:
            self.octree_size *= 2

        # 只分配实际尺寸 nx*ny*nz（不补零；对 392×520×524 = 1.07 亿体素约 0.85GB）
        self.values = np.full((nx, ny, nz), np.nan)

        map_x = {val: i for i, val in enumerate(ux)}
        map_y = {val: i for i, val in enumerate(uy)}
        map_z = {val: i for i, val in enumerate(uz)}

        raw_values = self.df[self.attr_name].values

        if self.use_log:
            valid_mask = ~np.isnan(raw_values)
            transformed_values = np.copy(raw_values)
            transformed_values[valid_mask] = np.log10(raw_values[valid_mask] + 1e-3)
            self.df[self.attr_name] = transformed_values
        else:
            self.df[self.attr_name] = raw_values

        self.values[self.df['CELL_CENTER_X'].map(map_x).values,
                    self.df['CELL_CENTER_Y'].map(map_y).values,
                    self.df['CELL_CENTER_Z'].map(map_z).values] = self.df[self.attr_name].values

        del self.df  # 释放 DataFrame（107M 时约省 3.4GB）

    def _compute_global_stats(self):
        valid_data = self.values[~np.isnan(self.values)]
        self.global_max = np.max(valid_data)
        self.global_min = np.min(valid_data)

        data_range = self.global_max - self.global_min
        self.theoretical_max_std = data_range / 2.0 if data_range > 0 else 1.0

        min_spacing = min(self.dx, self.dy, self.dz)
        self.theoretical_max_grad = data_range / min_spacing if min_spacing > 0 else 1.0

    def get_voxel_data(self):
        stats = {
            'max_val': self.global_max,
            'min_val': self.global_min,
            'max_std': self.theoretical_max_std,
            'max_grad': self.theoretical_max_grad,
            'dx': self.dx, 'dy': self.dy, 'dz': self.dz
        }
        return self.values, self.origin, (self.dx, self.dy, self.dz), self.octree_size, stats
