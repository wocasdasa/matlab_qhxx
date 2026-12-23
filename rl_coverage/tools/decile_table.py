#!/usr/bin/env python3
"""十分位耗时表：把 decile_probe 的逐局 JSON 汇总成 CSV + markdown 表。

用法:
    python tools/decile_table.py --probe-dir outputs/decile_probe/r7ft --tag r7ft \
        --metrics-csv outputs_archive/r7_终评30区/细档_argmax/metrics.csv \
        --out outputs/r7ft5M_终评30区/十分位耗时.csv \
        [--compare-csv outputs_archive/r7_终评30区/十分位耗时.csv --compare-label r7]

- --metrics-csv 只取区域类型和行为统计（episode,region_kind,geometry_cells），
  其中 geometry_cells 是全程累计几何足迹格次，不是区域需求格数；同 seed 协议下各模型共享同一批区域，
  可用本模型 30 区评估的 metrics.csv。
- --compare-csv 指向另一张十分位耗时.csv 时，追加打印两段平均差与逐局 90→100% 对比。
  对照行与差值行按“两侧同时具有该段数据的同一局”配对求均值，缺失段或整行缺失不崩溃、显示为“—”。
"""
import argparse
import csv
import json
import sys
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--probe-dir", required=True)
p.add_argument("--tag", required=True, help="探针 JSON 文件名前缀 <tag>_ep<N>.json")
p.add_argument("--metrics-csv", required=True, help="区域元数据来源 metrics.csv")
p.add_argument("--out", required=True, help="输出 十分位耗时.csv 路径")
p.add_argument("--compare-csv", default=None)
p.add_argument("--compare-label", default="对照")
args = p.parse_args()

KIND_ZH = {"concave": "凹形", "convex": "凸形", "rect": "矩形"}
SEGS = list(range(10, 101, 10))

meta = {}
with open(args.metrics_csv) as f:
    for r in csv.DictReader(f):
        meta[int(r["episode"])] = (r["region_kind"], r["geometry_cells"])

probe_dir = Path(args.probe_dir)


def load_probe(ep):
    d = json.loads((probe_dir / f"{args.tag}_ep{ep}.json").read_text())
    cross = {int(k): v for k, v in d["cross"].items()}
    segs, prev = [], 0.0
    for k in SEGS:
        t = cross.get(k)
        segs.append(None if t is None else t - prev)
        prev = t if t is not None else prev
    return segs, d["final_t"]


def load_compare(path):
    out = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            ep = int(r["地图"].replace("ep", ""))
            segs = [float(r[f"{k-10}→{k}%"]) if r[f"{k-10}→{k}%"] else None
                    for k in SEGS]
            out[ep] = (segs, float(r["合计"]))
    return out


eps = sorted(meta) if meta else range(30)
rows = []
for ep in eps:
    segs, total = load_probe(ep)
    kind, cells = meta.get(ep, ("?", "?"))
    rows.append((ep, KIND_ZH.get(kind, kind), cells, segs, total))

header = ["地图", "类型", "累计足迹格次"] + [f"{k-10}→{k}%" for k in SEGS] + ["合计"]
out_path = Path(args.out)
out_path.parent.mkdir(parents=True, exist_ok=True)
with open(out_path, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(header)
    for ep, kind, cells, segs, total in rows:
        w.writerow([f"ep{ep}", kind, cells]
                   + ["" if s is None else round(s, 1) for s in segs] + [total])


def mean_present(values: list[float | None]) -> float | None:
    present = [value for value in values if value is not None]
    return sum(present) / len(present) if present else None


def format_mean(value: float | None, bold: bool = False) -> str:
    if value is None:
        return "—"
    text = f"{value:.0f}"
    return f"**{text}**" if bold else text


def avg_col(rows_: list[tuple], i: int) -> float | None:
    return mean_present([r[3][i] for r in rows_])


print("| " + " | ".join(header) + " |")
print("|" + "---|" * len(header))
for ep, kind, cells, segs, total in rows:
    line = [f"ep{ep}", kind, str(cells)]
    line += ["—" if s is None else f"{s:.0f}" for s in segs]
    line.append(f"{total:.0f}")
    print("| " + " | ".join(line) + " |")
avg = [avg_col(rows, i) for i in range(10)]
avg_total = sum(r[4] for r in rows) / len(rows)
print(f"| **{args.tag} 平均** | — | — | "
      + " | ".join(format_mean(a, bold=True) for a in avg)
      + f" | **{avg_total:.0f}** |")

if args.compare_csv:
    cmp_ = load_compare(args.compare_csv)
    row_by_ep = {r[0]: r for r in rows}
    common_eps = sorted(set(row_by_ep) & set(cmp_))

    def paired_means(
        pairs: list[tuple[float | None, float | None]],
    ) -> tuple[float | None, float | None]:
        valid = [(a, b) for a, b in pairs if a is not None and b is not None]
        if not valid:
            return None, None
        return (
            sum(a for a, _ in valid) / len(valid),
            sum(b for _, b in valid) / len(valid),
        )

    paired = [
        paired_means([(row_by_ep[ep][3][i], cmp_[ep][0][i]) for ep in common_eps])
        for i in range(10)
    ]
    paired_total = paired_means(
        [(row_by_ep[ep][4], cmp_[ep][1]) for ep in common_eps]
    )
    print(f"| {args.compare_label} 配对平均 | — | — | "
          + " | ".join(format_mean(b) for _, b in paired)
          + f" | {format_mean(paired_total[1])} |")
    print(f"| Δ({args.tag}−{args.compare_label},配对) | — | — | "
          + " | ".join(
              "—" if a is None else f"{a - b:+.0f}" for a, b in paired
          )
          + " | "
          + ("—" if paired_total[0] is None else f"{paired_total[0] - paired_total[1]:+.0f}")
          + " |")
    print(f"\n逐局 90→100% 变化({args.compare_label} → {args.tag},Δ):")
    for ep in eps:
        a = cmp_[ep][0][9] if ep in cmp_ else None
        b = row_by_ep[ep][3][9]
        if a is None or b is None:
            print(f"  ep{ep}: {format_mean(a)} → {format_mean(b)} (缺少十分位数据)")
            continue
        flag = " ⬇" if b < a else (" ⬆" if b > a else "")
        print(f"  ep{ep}: {a:.0f} → {b:.0f} ({b-a:+.0f}s){flag}")

print(f"\nCSV: {out_path}", file=sys.stderr)
