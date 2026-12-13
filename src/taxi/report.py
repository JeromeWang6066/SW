"""Rebuild the human-readable tables and chart from scored aggregates."""
from __future__ import annotations

import csv

from .metrics import FLOWS, METRICS, SLICES, by_method
from .protocol import LOG, PUBLIC, SOURCES, read
from .validation import signature

NAMES = dict(scratch="从零训练", teacher="源城教师", zero="零预测", last="上一小时",
             day="前一天同一小时", P0="P0 微调", P1="P1 固定仿射", P2="P2 固定钟点偏差",
             P3="P3 滚动仿射", P4="P4 同类日", P5="P5 连续 72 小时", P6="P6 两票",
             P7="P7 补全量", P8="P8 补一半", P9="P9 独立 β", vote1="一票",
             vote3="三票", old2="旧两票")
REFS = {"P1": "P0", "P2": "P1", "P3": "P1", "P4": "P3", "P5": "P4",
        "P6": "P4", "P7": "P6", "P8": "P6", "P9": "P6"}
BLOCKS = {
    "简单基线及静态模型": ["zero", "last", "day", "scratch", "P0", "kd-1", "init_kd-1", "P1", "P2"],
    "滚动校正和日内反馈": [f"P{i}" for i in range(3, 10)],
    "投票对照": ["vote1", "vote3", "old2"],
    "CHI 蒸馏权重扫描": [f"{m}-{k}" for m in ("kd", "init_kd") for k in (0.1, 0.5, 1, 5)],
    "源城测试集（与 DC 分开）": ["teacher"],
}
TITLES = dict(all="全时段 · 1440 小时", weekday="工作日 · 1032 小时", weekend="周末 · 408 小时")


def label(key):
    if key in NAMES:
        return NAMES[key]
    return key.replace("init_kd-", "教师初始化 KD λ=").replace("kd-", "随机初始化 KD λ=")


def cells(table):
    values = []
    for c in (*FLOWS, "avg"):
        for i in range(2):
            if c not in table:
                values.append("—")
                continue
            sd = table[c]["sd"]
            values.append(f"{table[c]['mean'][i]:.4f}" + (f" ± {sd[i]:.4f}" if sd else ""))
    return " | ".join(values)


def delta(a, b):
    if "avg" not in a or "avg" not in b:
        return "—"
    return " / ".join(f"{x-y:+.4f}" for x, y in zip(a["avg"]["mean"], b["avg"]["mean"]))


def tables(index, period):
    lines = ["## " + TITLES[period], ""]
    for block, methods in BLOCKS.items():
        lines.extend(["### " + block, "",
                      "|路线|方法|上车 MAE|上车 RMSE|下车 MAE|下车 RMSE|平均 MAE|平均 RMSE|",
                      "|---|---|---:|---:|---:|---:|---:|---:|"])
        for m in methods:
            for s in ("dc", *SOURCES):
                if (s, m) not in index or ("扫描" in block and s != "chi"):
                    continue
                lines.append(f"|{s.upper()}|{label(m)}|{cells(index[s, m][period])}|")
        lines.append("")
    lines.extend(["### 双通道均值的变化", "",
                  "表内顺序为 ΔMAE / ΔRMSE。负数代表误差降低。P5 仅作替代窗口对照。", "",
                  "|路线|方法|减微调 P0|分步参照|减分步参照|", "|---|---|---:|---|---:|"])
    for s in SOURCES:
        for m, ref in REFS.items():
            cur = index.get((s, m), {}).get(period, {})
            lines.append(f"|{s.upper()}|{m}|{delta(cur, index[s, 'P0'][period])}|"
                         f"{ref}|{delta(cur, index[s, ref][period])}|")
    return lines + [""]


def interval(v, i):
    return f"{v['delta'][i]:+.4f} [{v['low'][i]:+.4f}, {v['high'][i]:+.4f}]"


def headline(results, lock):
    lines = [
        "# DC Taxi · 上车和下车的三天迁移实验", "",
        "源城列为迁移起点，目标均为 DC。源教师另表。每个通道独立训练，先在每个种子内等权平均两项 MAE、两项已开方的 RMSE，再统计五个种子的均值 ± 样本标准差。单位是每格每小时的次数。简单基线为确定值。", "",
        "主表按官方预处理对真值截尾。全年统计量包含未来分布信息。滚动校正用到了已发生的目标城观测，不能与静态迁移直接排名。旧上车测试段已经用于前期研究。", "",
        "[结果解读](findings.md) · [实验协议](../../TAXI_DUAL_FLOW_PLAN.md) · [复现和论文参照](../../TAXI_DUAL_FLOW_RUNBOOK.md) · [验证锁](validation.json) · [每次结果](runs.json) · [统计汇总](results.json) · [尺度核验](scale.md)", "",
        "![全时段五次运行的上下车平均误差](comparison.png)", "",
        "## 全时段配对差", "",
        "候选减参照，负值表示误差降低。区间为 2000 次按天配对重抽的 95% 分位区间。五次方向按种子 42–46 排列，− 表示 MAE 下降。", "",
        "|路线|比较|ΔMAE [95%]|ΔRMSE [95%]|方向|判定|", "|---|---|---:|---:|---|---|",
    ]
    for v in results["comparisons"]:
        title = f"|{v['source'].upper()}|{v['candidate']} − {v['reference']}|"
        if "by_seed" not in v:
            lines.append(title + "—|—|—|覆盖不足|")
            continue
        signs = "".join("−" if a < 0 else "+" if a > 0 else "0" for a, _ in v["by_seed"])
        lines.append(title + f"{interval(v, 0)}|{interval(v, 1)}|{signs}|{v['verdict']}|")
    lines.extend(["", "## 每次验证校准", "",
                  "工作日验证集估计 β，测试时固定。表内样本量按格小时计算。未采用的组合不填补，配对不全时不报五次均值。", "",
                  "|任务|验证触发|β|采用|测试触发|每天平均新增格|", "|---|---:|---:|---|---:|---:|"])
    for k, v in lock["calibration"].items():
        b = v["beta"]
        audit = results["audits"][k]
        slope = f"{b['slope']:.6f}" if b["slope"] is not None else "—"
        lines.append(f"|{k}|{b['n']}|{slope}|{'是' if b['adopted'] else '否'}|"
                     f"{audit['fired']}|{audit['votes']['mean_admitted']:.2f}|")
    return lines + [""]


def scale_tables(results):
    lines = ["# 流量尺度与截尾核验", "",
             "只替换评价标签，预测和用于校正的历史序列保持不变。原始流量的最大值和截尾数均来自测试段。该对照不评估改用训练期归一化后重新训练的影响。", "",
             "|数据|总点数|原始均值|最大值|上限|截尾数|比例|", "|---|---:|---:|---:|---:|---:|---:|"]
    for k, v in results["populations"].items():
        lines.append(f"|{k}|{v['n']}|{v['mean']:.4f}|{v['maximum']:.0f}|{v['scale']:.0f}|"
                     f"{v['clipped']}|{v['fraction']:.3%}|")
    lines.extend(["", "## 分组样本", "", "门按三天原始流量是否至少为 150 划分。均值使用截尾计数。", "",
                  "|数据|分组|点数|占比|真实均值|", "|---|---|---:|---:|---:|"])
    for k, v in results["populations"].items():
        for name, group in v["groups"].items():
            mean = "—" if group["mean"] is None else f"{group['mean']:.4f}"
            lines.append(f"|{k}|{name}|{group['n']}|{group['n']/v['n']:.2%}|{mean}|")
    lines.extend(["", "## 原始真值比截尾真值多出的误差", "",
                  "每列按通道计算两套标签下的平均误差之差，顺序为 ΔMAE / ΔRMSE。", "",
                  "|路线|方法|上车|下车|两通道平均|", "|---|---|---:|---:|---:|"])
    for item in results["summary"]:
        table = item["scores"]
        row = []
        for channel in (*FLOWS, "avg"):
            raw = table["raw_all"].get(channel)
            clipped = table["all"].get(channel)
            row.append(" / ".join(f"{x-y:+.4f}" for x, y in zip(raw["mean"], clipped["mean"]))
                       if raw and clipped else "—")
        lines.append(f"|{item['source'].upper()}|{label(item['method'])}|" + "|".join(row) + "|")
    for key, title in [("raw_all", "全时段未截尾真值"), ("high", "过门格"), ("low", "门下格"),
                       ("positive", "真实正值"), ("zero", "真实零值")]:
        lines.extend(["", "## " + title, "", "|路线|方法|上车 MAE|上车 RMSE|下车 MAE|下车 RMSE|平均 MAE|平均 RMSE|",
                      "|---|---|---:|---:|---:|---:|---:|---:|"])
        for item in results["summary"]:
            if key in item["scores"]:
                lines.append(f"|{item['source'].upper()}|{label(item['method'])}|{cells(item['scores'][key])}|")
    return lines


def chart(index):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    methods = ["P0", "P1", "P2", "P4", "P6", "P9"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
    fig.suptitle("DC Taxi   /   3-day training   /   1,440 test hours", fontsize=16)
    for i, ax in enumerate(axes):
        ax.set_title(["MAE", "RMSE"][i] + "   ·   mean ± SD", loc="left")
        for city, offset, color in [("ny", -.10, "#21658A"), ("chi", .10, "#BA461D")]:
            vals = [index.get((city, m), {}).get("all", {}).get("avg") for m in methods]
            x = [j + offset for j, v in enumerate(vals) if v]
            ax.errorbar(x, [v["mean"][i] for v in vals if v], yerr=[v["sd"][i] for v in vals if v],
                        fmt="o", capsize=4, color=color, label=city.upper() + " → DC")
        ax.set_xticks(range(6), ["P0\nFT", "P1\nAffine", "P2\nClock", "P4\nRolling", "P6\nVote", "P9\nβ"])
        ax.set_ylabel("Trips per cell-hour")
        ax.axvline(2.5, ls="--", lw=1, color="0.65")
        for x, label in [(0.25, "Static"), (0.75, "Online corrections")]:
            ax.text(x, -.17, label, transform=ax.transAxes, ha="center", va="top", color="0.3")
        ax.grid(axis="y", alpha=.18)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
    fig.savefig(PUBLIC / "comparison.png", dpi=160)
    plt.close(fig)


def report(expected):
    results = read(PUBLIC / "results.json")
    lock = read(PUBLIC / "validation.json")
    rows = read(PUBLIC / "runs.json")
    if results["lock"] != expected or signature(lock) != expected or by_method(rows) != results["summary"]:
        raise ValueError("inconsistent report inputs")
    index = {(v["source"], v["method"]): v["scores"] for v in results["summary"]}
    lines = headline(results, lock)
    for period in SLICES:
        lines.extend(tables(index, period))
    chart(index)
    for name, body in [("README", lines), ("scale", scale_tables(results))]:
        (PUBLIC / (name + ".md")).write_text("\n".join(body).strip() + "\n", encoding="utf-8", newline="\n")
    LOG.mkdir(parents=True, exist_ok=True)
    with (LOG / "summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        out = csv.writer(f)
        out.writerow(["source", "method", "slice", "channel", "metric", "mean", "sd", "runs"])
        for (s, m), table in index.items():
            for slot, channel in table.items():
                for flow in (*FLOWS, "avg"):
                    if flow not in channel:
                        continue
                    data = channel[flow]
                    for i, metric in enumerate(METRICS):
                        sd = data["sd"][i] if data["sd"] else None
                        out.writerow([s, m, slot, flow, metric, data["mean"][i], sd, 5 if sd is not None else 1])
