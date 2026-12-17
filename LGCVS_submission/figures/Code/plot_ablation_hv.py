"""用两份消融结果及其配套评估日志绘制五目标原始尺度的累计 HV 迭代曲线。"""

import argparse
import csv
from pathlib import Path

import numpy as np

from plot_hv_iterations import (
    REFERENCE, SCRIPT_DIR, cumulative_hv, load_values, objectives_from_values, plot_curves,
)


ABLATION_DIR = SCRIPT_DIR.parents[3] / "LGVCS_EAAI" / "消融实验"
POP_SIZE = 50
RUNS = range(1, 6)
# 图例、带符号的结果文件、原始日志目录、该目录下的独立运行目录。
VARIANTS = [
    ("w/o Stage 1", "W_O Stage1_pareto_front.csv", "W_O Stage1", "stage2_{}_pro"),
    ("w/o Stage 1 + w/o Prompt", "W_O Stage1+W_O_Prompt_pareto_front.csv",
     "W_O Stage1+W_O Prompt", "stage2_{}"),
]


def run_curves(root, front_file, log_dir, run_dir_pattern, reference):
    front = load_values(root / "pareto_front_negative" / front_file, signed=True)
    if len(front) != len(RUNS) * POP_SIZE:
        raise ValueError(f"{front_file}: 预计每次运行各有 {POP_SIZE} 条末批记录。")

    curves = []
    for run in RUNS:
        path = root / "消融实验数据" / log_dir / run_dir_pattern.format(run) / "evaluations.csv"
        history = load_values(path)
        final_batch = front[(run - 1) * POP_SIZE:run * POP_SIZE]
        if not np.array_equal(history[-POP_SIZE:], final_batch):
            raise ValueError(f"{path} 最后 {POP_SIZE} 条记录与 {front_file} 第 {run} 组不匹配。")
        # 前面各批来自完整日志，最后一批取用户指定文件中的对应 50 行。
        values = np.vstack((history[:-POP_SIZE], final_batch))
        curve = cumulative_hv(objectives_from_values(values), reference, POP_SIZE)
        curves.append(curve)
    return curves


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ablation-dir", type=Path, default=ABLATION_DIR,
                        help="包含 pareto_front_negative 和 消融实验数据 的目录")
    parser.add_argument("--output-dir", type=Path, default=SCRIPT_DIR / "hv_results")
    parser.add_argument("--reference", type=float, nargs=5, default=REFERENCE,
                        metavar=("SD", "NEG_TIT", "NEG_TET", "MAX_CHANGE", "N_CHANGED"))
    args = parser.parse_args()
    reference = np.asarray(args.reference)
    if not np.isfinite(reference).all():
        parser.error("参考点必须为五个有限数值。")

    means = {}
    table_rows = []
    for label, front_file, log_dir, run_dir_pattern in VARIANTS:
        curves = run_curves(args.ablation_dir, front_file, log_dir, run_dir_pattern, reference)
        checkpoints = [row["evaluations"] for row in curves[0]]
        if any([row["evaluations"] for row in curve] != checkpoints for curve in curves[1:]):
            raise ValueError(f"{front_file}: 五次运行的评估检查点不一致。")
        means[label] = []
        for iteration, records in enumerate(zip(*curves), 1):
            hvs = [row["cumulative_hv"] for row in records]
            mean_hv = float(np.mean(hvs))
            means[label].append(dict(iteration=iteration, cumulative_hv=mean_hv))
            table_rows.append([front_file, iteration, records[0]["evaluations"], *hvs, mean_hv])
        print(f"{front_file}: runs={len(curves)}, checkpoints={len(checkpoints)}, "
              f"final mean cumulative HV={means[label][-1]['cumulative_hv']:g}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    table = args.output_dir / "ablation_hv_iterations.csv"
    with table.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["front_file", "iteration", "evaluations_per_run",
                         *(f"run_{run}_cumulative_hv" for run in RUNS), "mean_cumulative_hv"])
        writer.writerows(table_rows)
    figure = args.output_dir / "ablation_hv_iterations.png"
    plot_curves(means, reference, POP_SIZE, figure, ylabel="Mean cumulative HV (5 runs)",
                xlabel="Stage 2 iteration (50 evaluations per run)",
                zero_label="HV = 0 for both variants at every checkpoint")
    print(table, figure, sep="\n")


if __name__ == "__main__":
    main()
