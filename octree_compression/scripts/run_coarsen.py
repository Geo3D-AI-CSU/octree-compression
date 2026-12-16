import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import os
import argparse
from octree_compression.voxel_grid import VoxelGrid
from octree_compression.octree_coarsen import OctreeCoarsen
from octree_compression.utils import evaluate_and_save


def main():
    parser = argparse.ArgumentParser(description="自适应八叉树地质属性体素压缩算法（主实现）")

    parser.add_argument('--csv', type=str, required=True, help="输入 CSV 文件完整路径")
    parser.add_argument('--output', type=str, default='output/blocks_result.csv',
                        help="输出 CSV 完整路径")

    parser.add_argument('--attr', type=str, default='PERM', help="轻量化目标属性 (如 PERM 或 POR)")

    parser.add_argument('--threshold_J', type=float, default=0.25, help="特征能量阈值")
    parser.add_argument('--threshold_E', type=float, default=1.0, help="MSE误差约束 (1.0=关闭该约束)")
    parser.add_argument('--finest_level', type=int, default=1, help="HGCR 最细分辨率尺度（原生体素=1；4 倍下采样=4）")

    parser.add_argument('--use_log', action='store_true', help="是否启用对数变换")

    parser.add_argument('--w_grad', type=float, required=True, help="w1 梯度能量权重")
    parser.add_argument('--w_std', type=float, required=True, help="w2 标准差权重")
    parser.add_argument('--w_entropy', type=float, required=True, help="w3 信息熵权重")
    parser.add_argument('--w_structure', type=float, required=True, help="w4 结构张量权重")
    parser.add_argument('--penalty_coef', type=float, required=True, help="lambda 边界惩罚系数")

    args = parser.parse_args()

    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    grid_manager = VoxelGrid(args.csv, args.attr, use_log=args.use_log)
    voxels, origin, spacing, octree_size, stats = grid_manager.get_voxel_data()

    print(f"[*] 开始构建自适应八叉树 (属性: {args.attr}, 对数处理: {args.use_log})...")

    octree = OctreeCoarsen(voxels, stats,
                           args.w_grad, args.w_std, args.w_entropy, args.w_structure,
                           args.penalty_coef,
                           threshold_J=args.threshold_J,
                           threshold_E=args.threshold_E)

    octree.build(0, 0, 0, octree_size)
    blocks = octree.get_blocks()
    print(f"[*] 八叉树构建完成！生成了 {len(blocks)} 个自适应 Block。")

    evaluate_and_save(blocks, origin, spacing, args.attr, grid_manager, args.output, use_log=args.use_log, finest_level=args.finest_level)

    print(f"[*] 结果已保存至: {args.output}")


if __name__ == "__main__":
    main()
