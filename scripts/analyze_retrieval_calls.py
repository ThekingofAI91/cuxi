"""按「检索调用次数」分组，比较五维得分。

背景：agent 档由模型自己决定查不查、查几次（tool_max_rounds=2，每轮可发多个 tool_call）。
sink 直接累加不去重，所以次数直接决定注入规模：
    0 次 → 6 条都没有，纯人设作答
    1 次 → 6 条原文（+ 最多 8 条图谱证据）
    2 次 → 翻倍

用法：
    .venv/Scripts/python.exe scripts/analyze_retrieval_calls.py [结果文件]
默认读 tests/eval_results_5point_agent.json。
"""

import json
import sys
from pathlib import Path

METRICS = [
    ("faithfulness", "忠实度"),
    ("relevancy", "相关性"),
    ("context_precision", "上下文精确度"),
    ("key_points_coverage", "要点覆盖率"),
    ("voice_consistency", "口吻一致性"),
]


def avg(rows, metric):
    vals = [r["evaluation"][metric] for r in rows if (r.get("evaluation") or {}).get(metric) is not None]
    return (round(sum(vals) / len(vals), 2), len(vals)) if vals else (None, 0)


def main(path: str) -> None:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = data["results"]
    known = [r for r in rows if "retrieval_calls" in r]
    if not known:
        print("结果里没有 retrieval_calls 字段——这份数据跑在加字段之前，或用的是 once/vector_only 档")
        print(f"（full 档代码只查一次，字段恒为 0；这份文件共 {len(rows)} 题）")
        return

    print(f"文件: {path}")
    print(f"题目数: {len(rows)} | 有检索次数记录的: {len(known)}\n")

    buckets = {0: [], 1: [], 2: [], 3: []}
    for r in known:
        n = int(r.get("retrieval_calls") or 0)
        buckets[min(n, 3)].append(r)

    labels = {0: "0 次（模型选择不查）", 1: "1 次", 2: "2 次", 3: "3 次及以上"}
    total = len(known)
    print("=" * 78)
    print("① 检索调用次数分布")
    print("=" * 78)
    for k in (0, 1, 2, 3):
        n = len(buckets[k])
        if n:
            print(f"  {labels[k]:<20} {n:3d} 题 ({n / total * 100:.1f}%)")

    print()
    print("=" * 78)
    print("② 各组五维均分")
    print("=" * 78)
    header = f"{'维度':<16}" + "".join(f"{labels[k]:<22}" for k in (0, 1, 2, 3) if buckets[k])
    print(header)
    for m, label in METRICS:
        line = f"{label:<16}"
        for k in (0, 1, 2, 3):
            if not buckets[k]:
                continue
            a, n = avg(buckets[k], m)
            line += f"{str(a):<14}(n={n:<4})".ljust(22)
        print(line)

    print()
    print("=" * 78)
    print("③ 核心对比：只查一次 vs 追加查（>=2 次）")
    print("=" * 78)
    once = buckets[1]
    multi = buckets[2] + buckets[3]
    if once and multi:
        print(f"{'维度':<16}{'1 次':<12}{'>=2 次':<12}{'差值':<10}{'1次n':<8}{'多次n'}")
        for m, label in METRICS:
            a, na = avg(once, m)
            b, nb = avg(multi, m)
            d = round(b - a, 2) if (a is not None and b is not None) else None
            print(f"{label:<16}{str(a):<12}{str(b):<12}{str(d):<10}{na:<8}{nb}")
        print()
        # 五维总分（单题求和，范围 5-25），避免五个维度各自为政看不出总体
        def total_of(r):
            vals = [(r.get("evaluation") or {}).get(m) for m, _ in METRICS]
            return sum(vals) if all(v is not None for v in vals) else None

        ta = [total_of(r) for r in once]
        tb = [total_of(r) for r in multi]
        ta = [x for x in ta if x is not None]
        tb = [x for x in tb if x is not None]
        if ta and tb:
            print(f"五维总分（满分 25）: 1 次 {sum(ta)/len(ta):.2f} (n={len(ta)}) "
                  f"→ >=2 次 {sum(tb)/len(tb):.2f} (n={len(tb)}) | 差 {sum(tb)/len(tb) - sum(ta)/len(ta):+.2f}")
    else:
        print("某一组为空，无法对比")

    print()
    print("=" * 78)
    print("④ 各组注入条数与耗时")
    print("=" * 78)
    for k in (0, 1, 2, 3):
        if not buckets[k]:
            continue
        ctx = sorted(len(r.get("contexts") or []) for r in buckets[k])
        sec = sorted((r.get("timing") or {}).get("answer_seconds") or 0 for r in buckets[k])
        print(f"  {labels[k]:<20} 注入中位 {ctx[len(ctx)//2]:3d} 条 | 回答耗时中位 {sec[len(sec)//2]:5.1f}s")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "tests/eval_results_5point_agent.json")
