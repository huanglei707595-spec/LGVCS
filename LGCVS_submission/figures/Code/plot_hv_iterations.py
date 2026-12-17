"""按 CSV 的评估顺序绘制五目标累计 HV，支持多次独立运行的平均曲线。"""

import argparse
import csv
from pathlib import Path

import matplotlib
from matplotlib import font_manager
import numpy as np
from pymoo.indicators.hv import HV
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# 在下方两个引号内粘贴文件夹的完整路径，然后直接运行本脚本。
# 每个文件夹是一组，每份 CSV 是一次运行，每组在图中画一条平均累计 HV 曲线。
MEAN_FOLDER_1 = r"D:\study\2026\11月EAAI大修\LGVCS_EAAI\敏感性实验分析\新建文件夹\1"
MEAN_FOLDER_2 = r"D:\study\2026\11月EAAI大修\LGVCS_EAAI\敏感性实验分析\新建文件夹\2"

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR.parents[1] / "LGVCS数据" / "LGVCS数据" / "行人过马路-RAIN" / "拼接后的数据"
PARAMETERS = (
    "max_rpm", "dampRateFullT", "dampRateZero_CE", "dampRateZero_CD",
    "gearSwitchTime", "clutchStrength", "mass", "dragCoeff",
    "tireFric", "dampRate", "radius", "maxBrakeTorque",
)
BASELINE = np.array([5800, 0.15, 2, 0.35, 0.5, 10, 2404, 0.3, 3.5, 0.25, 35.5, 1500])
# 最小化坐标依次为 SafetyDegree、-TIT、-TET、最大相对改变量、改变参数数量。
REFERENCE = (12, 5, 5, 1, 12)


def load_values(path, *, signed=False):
    """读取有/无表头的 15 列数据；signed=None 时按 TIT、TET 的符号识别输入。"""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        rows = []
        for row in reader:
            if len(row) != 15:
                raise ValueError(f"{path}:{reader.line_num}: 需要 15 列，实际为 {len(row)} 列。")
            if reader.line_num == 1 and tuple(row[:12]) == PARAMETERS:
                if row[12:] not in (["SaftyDegree", "TIT", "TET"], ["SafetyDegree", "TIT", "TET"]):
                    raise ValueError(f"{path}: 最后三列应为 SaftyDegree/SafetyDegree、TIT、TET。")
                continue
            try:
                rows.append([float(value) for value in row])
            except ValueError as exc:
                raise ValueError(f"{path}:{reader.line_num}: 数据含非数值字段。") from exc
    values = np.asarray(rows, dtype=float)
    if not rows or not np.isfinite(values).all():
        raise ValueError(f"{path}: 数据为空或含非有限值。")
    if signed is False or (signed is None and np.all(values[:, 13:15] >= 0)):
        values[:, 13:15] *= -1
    if (values[:, 13:15] > 0).any():
        raise ValueError(f"{path}: TIT、TET 符号与输入约定不符 (signed={signed})。")
    return values


def objectives_from_values(values):
    # 对齐 evaluate_CrashWithModel4.py 的 lowhigh_boundary 和 unchangeCounter。
    # 严格落在容差区间内的参数视为未改变。依 CSV 中保存的参数精度重建。
    tolerance = np.select([BASELINE > 1000, BASELINE > 100, BASELINE > 1],
                          [0.01, 0.02, 0.04], default=0.08)
    parameters = values[:, :12]
    changed = (parameters <= BASELINE * (1 - tolerance)) | (parameters >= BASELINE * (1 + tolerance))
    relative_change = np.where(changed, np.abs(parameters - BASELINE) / BASELINE, 0.0)
    return np.column_stack((values[:, 12:15],
                            relative_change.max(axis=1), changed.sum(axis=1)))


def load_objectives(path):
    return objectives_from_values(load_values(path))


def cumulative_hv(objectives, reference, batch_size):
    """每个检查点使用到该行的所有评估记录，最后不足一批也计入。"""
    indicator = HV(ref_point=reference)
    sorter = NonDominatedSorting()
    front = np.empty((0, len(reference)))
    inside_count = 0
    hv = 0.0
    records = []
    for iteration, start in enumerate(range(0, len(objectives), batch_size), 1):
        batch = objectives[start:start + batch_size]
        # 与参考点任一维相等时，沿该维的宽度为零。
        inside = batch[np.all(batch < reference, axis=1)]
        inside_count += len(inside)
        if len(inside):
            candidates = np.unique(np.vstack((front, inside)), axis=0)
            front = candidates[sorter.do(candidates, only_non_dominated_front=True)]
            hv = float(indicator(front))
        records.append(dict(iteration=iteration, evaluations=start + len(batch),
                            inside_reference=inside_count, cumulative_hv=hv))
    return records


def plot_curves(results, reference, batch_size, output, *, ylabel="Cumulative HV", xlabel=None,
                zero_label="HV = 0 for both runs"):
    fig, ax = plt.subplots(figsize=(8, 4.6), constrained_layout=True)
    styles = [
        dict(color="#176781", linewidth=2.8),
        dict(color="#A1461D", linewidth=1.4, linestyle="--", marker="o",
             markerfacecolor="white", markersize=4),
    ]
    for (name, records), style in zip(results.items(), styles):
        ax.step([r["iteration"] for r in records], [r["cumulative_hv"] for r in records],
                where="post", label=name, markevery=max(1, len(records) // 10), **style)
    ref_label = ", ".join(f"{v:g}" for v in reference)
    ax.set(title=f"Five-objective hypervolume   ·   Reference ({ref_label})",
           xlabel=xlabel or f"Iteration (batches of {batch_size} evaluations)", ylabel=ylabel)
    if all(records[-1]["cumulative_hv"] == 0 for records in results.values()):
        ax.set_ylim(-0.5, 0.5)
        ax.set_yticks([0])
        ax.text(0.5, 0.56, zero_label, ha="center", transform=ax.transAxes)
    ax.spines[["top", "right"]].set_visible(False)
    legend_font = None
    if any(not name.isascii() for name in results):
        installed = {f.name for f in font_manager.fontManager.ttflist}
        legend_font = next(({"family": family} for family in
                            ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "SimSun")
                            if family in installed), None)
    ax.legend(loc="upper left", frameon=False, prop=legend_font)
    ax.grid(axis="y", color="#D8DEE2", linewidth=0.7)
    fig.savefig(output, dpi=200)
    plt.close(fig)


def mean_hv_curve(inputs, budget, reference, batch_size):
    """各次运行单独算 HV，在共同的评估检查点等权平均。"""
    curves = [cumulative_hv(points[:budget], reference, batch_size) for points in inputs]
    mean_curve = []
    for records in zip(*curves):
        hvs = [record["cumulative_hv"] for record in records]
        mean_curve.append(dict(iteration=records[0]["iteration"], evaluations=records[0]["evaluations"],
                               run_hvs=hvs, cumulative_hv=float(np.mean(hvs))))
    return mean_curve


def save_mean_curve(run_ids, data_dir, output_dir, reference, batch_size):
    names = [f"merged_{run}" for run in run_ids]
    inputs = [load_objectives(data_dir / f"{name}.csv") for name in names]
    budget = min(map(len, inputs))
    mean_curve = mean_hv_curve(inputs, budget, reference, batch_size)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = "hv_mean_runs_" + "_".join(map(str, run_ids))
    table = output_dir / f"{stem}.csv"
    with table.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["iteration", "evaluations_per_run", *names, "mean_cumulative_hv"])
        for row in mean_curve:
            writer.writerow([row["iteration"], row["evaluations"], *row["run_hvs"], row["cumulative_hv"]])

    figure = output_dir / f"{stem}.png"
    label = "Runs " + ", ".join(map(str, run_ids))
    plot_curves({label: mean_curve}, reference, batch_size, figure,
                ylabel="Mean cumulative HV", zero_label="Mean HV = 0 at every checkpoint")
    print(f"{label}: {budget} evaluations per run, final mean HV={mean_curve[-1]['cumulative_hv']:.6f}")
    print(table, figure, sep="\n")


def save_folder_means(folders, output_dir, reference, batch_size):
    paths = [Path(folder).resolve() for folder in folders]
    if paths[0] == paths[1]:
        raise ValueError("请填写两个不同的运行数据文件夹。")
    labels = paths.copy()
    # 同名子目录（如两个场景的“拼接后的数据”）用最近的不同目录名标注。
    while labels[0].name == labels[1].name and all(path.name for path in labels):
        labels = [path.parent for path in labels]
    groups = {}
    for label, folder in zip(labels, paths):
        if not folder.is_dir():
            raise ValueError(f"找不到文件夹：{folder}")
        files = sorted(folder.glob("*.csv"))
        if not files:
            files = sorted(folder.glob("*/evaluations.csv"))
        if not files:
            raise ValueError(f"{folder} 中未找到 CSV 或运行子目录下的 evaluations.csv。")
        groups[label.name or str(label)] = [
            objectives_from_values(load_values(file, signed=None)) for file in files
        ]

    budget = min(len(points) for runs in groups.values() for points in runs)
    means = {label: mean_hv_curve(runs, budget, reference, batch_size) for label, runs in groups.items()}
    output_dir.mkdir(parents=True, exist_ok=True)
    table = output_dir / "hv_folder_means.csv"
    with table.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["folder", "label", "run_count", "iteration", "evaluations_per_run", "mean_cumulative_hv"])
        for folder, (label, curve) in zip(paths, means.items()):
            count = len(groups[label])
            writer.writerows([str(folder), label, count, r["iteration"], r["evaluations"], r["cumulative_hv"]]
                             for r in curve)
            print(f"{label}: {count} runs, {budget} evaluations per run, final mean HV={curve[-1]['cumulative_hv']:.6f}")
    figure = output_dir / "hv_folder_means.png"
    plot_curves(means, reference, batch_size, figure, ylabel="Mean cumulative HV",
                zero_label="Mean HV = 0 for both groups at every checkpoint")
    print(table, figure, sep="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="merged_N.csv 所在目录")
    parser.add_argument("--mean-runs", type=int, nargs="*", metavar="N",
                        help="只画所选运行的平均 HV；省略编号时采用 1 2 3。")
    parser.add_argument("--output-dir", type=Path, default=SCRIPT_DIR / "hv_results")
    parser.add_argument("--batch-size", type=int, default=50, help="每个迭代检查点包含的评估记录数")
    parser.add_argument("--reference", type=float, nargs=5, default=REFERENCE,
                        metavar=("SD", "NEG_TIT", "NEG_TET", "MAX_CHANGE", "N_CHANGED"))
    args = parser.parse_args()
    reference = np.asarray(args.reference, dtype=float)
    if args.batch_size <= 0 or not np.isfinite(reference).all():
        parser.error("batch-size 必须为正数，参考点的五个坐标必须为有限值。")

    if args.mean_runs is not None:
        run_ids = args.mean_runs or [1, 2, 3]
        if len(run_ids) < 2 or min(run_ids) < 1 or len(set(run_ids)) != len(run_ids):
            parser.error("--mean-runs 需要至少两个互不重复的正整数运行编号。")
        save_mean_curve(run_ids, args.data_dir, args.output_dir, reference, args.batch_size)
        return

    if MEAN_FOLDER_1 or MEAN_FOLDER_2:
        if not (MEAN_FOLDER_1 and MEAN_FOLDER_2):
            parser.error("请在脚本顶部同时填写 MEAN_FOLDER_1 和 MEAN_FOLDER_2。")
        save_folder_means([MEAN_FOLDER_1, MEAN_FOLDER_2], args.output_dir, reference, args.batch_size)
        return

    results = {}
    for name in ("merged_1", "merged_2"):
        objectives = load_objectives(args.data_dir / f"{name}.csv")
        records = cumulative_hv(objectives, reference, args.batch_size)
        results[name] = records
        last = records[-1]
        print(f"{name}: n={len(objectives)}, max(TIT)={-objectives[:, 1].min():g}, "
              f"max(TET)={-objectives[:, 2].min():g}, "
              f"inside_reference={last['inside_reference']}, HV={last['cumulative_hv']:g}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    table = args.output_dir / "hv_iterations.csv"
    with table.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["run", "iteration", "evaluations",
                                                    "inside_reference", "cumulative_hv"])
        writer.writeheader()
        for name, records in results.items():
            writer.writerows(dict(run=name, **row) for row in records)
    figure = args.output_dir / "hv_iterations.png"
    plot_curves(results, reference, args.batch_size, figure)
    print(table, figure, sep="\n")


if __name__ == "__main__":
    main()
