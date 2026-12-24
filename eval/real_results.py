"""Aggregate, render and verify stored research judgments without starting a model."""

from __future__ import annotations

import csv
import json
from math import sqrt
from pathlib import Path

from research_agent.evaluation import citation_stats, percentile, report_body
from research_agent.models import EXECUTED_STATUSES

OUT = Path(__file__).resolve().parent / "real"
CACHED_MS = 5  # a search answered from the shared query cache takes a few milliseconds at most


def _retrieval_failed(row: dict) -> bool:
    return not any(call["status"] in {"success", "empty"} for call in row["tool_calls"])


def summarize(rows: list[dict]) -> dict:
    answerable = [r for r in rows if r["type"] != "unanswerable"]
    unanswerable = [r for r in rows if r["type"] == "unanswerable"]
    completed = [r for r in answerable if r["status"] == "completed"]
    points = [k for r in answerable for k in r["key_points"]]
    claims = [c for r in completed for c in r["claims"]]
    executed = [c for r in rows for c in r["tool_calls"] if c["status"] in EXECUTED_STATUSES]
    covered = sum(k["covered"] for k in points)
    latencies = [r["latency_ms"] for r in rows]

    def percent(numerator: float, total: int) -> float | None:
        return round(100 * numerator / total, 1) if total else None

    def by_type(kind: str) -> float | None:
        pts = [k for r in answerable if r["type"] == kind for k in r["key_points"]]
        return percent(sum(k["covered"] for k in pts), len(pts))

    return {
        "answerable": len(answerable),
        "completed": len(completed),
        "raw_answerable_refusals": sum(r["refused"] for r in answerable),
        "false_refusals": sum(r["refused"] and not _retrieval_failed(r) for r in answerable),
        "retrieval_failures": sum(_retrieval_failed(r) for r in rows),
        "key_points": len(points),
        "key_points_covered": covered,
        "key_point_recall": percent(covered, len(points)),
        "key_point_recall_factual": by_type("factual"),
        "key_point_recall_comparative": by_type("comparative"),
        "claims": len(claims),
        "citation_faithfulness": percent(sum(c["supported"] for c in claims), len(claims)),
        "citation_coverage": percent(sum(r["citation_coverage"] for r in completed), len(completed)),
        "unknown_citation_reports": sum(bool(r["unknown_citations"]) for r in completed),
        "unanswerable": len(unanswerable),
        "correct_refusals": sum(r["refused"] and not _retrieval_failed(r) for r in unanswerable),
        "tool_calls": len(executed),
        "tool_success_rate": percent(sum(c["status"] in {"success", "empty"} for c in executed), len(executed)),
        "effective_result_rate": percent(sum(c["status"] == "success" for c in executed), len(executed)),
        "avg_evidence": round(sum(r["evidence_count"] for r in rows) / len(rows), 1),
        "latency_p50_s": round(percentile(latencies, 50) / 1000, 1),
        "latency_p95_s": round(percentile(latencies, 95) / 1000, 1),
        "avg_tokens": round(sum(r["prompt_tokens"] + r["completion_tokens"] for r in rows) / len(rows)),
    }


def render_markdown(meta: dict, summaries: dict[str, dict], rows: dict[str, list[dict]]) -> str:
    names = {"planner": "Planner + Researcher + Writer", "no_planner": "去掉 Planner（只用原问题检索）"}

    def rate(value: float | None) -> str:
        return "—" if value is None else f"{value}%"

    def ratio(count: int, total: int) -> str:
        return f"{count}/{total}" if total else "—"

    metrics = [
        ("要点召回率", lambda s: f"{rate(s['key_point_recall'])}（{s['answerable']} 道可回答题，"
                           f"{ratio(s['key_points_covered'], s['key_points'])} 个要点）"),
        ("　事实题 / 对比题", lambda s: f"{rate(s['key_point_recall_factual'])} / {rate(s['key_point_recall_comparative'])}"),
        ("引用忠实度", lambda s: f"{rate(s['citation_faithfulness'])}（{s['claims']} 句）"),
        ("正文引用覆盖率", lambda s: f"{rate(s['citation_coverage'])}（{s['completed']} 份报告）"),
        ("出现不存在的引用编号", lambda s: f"{s['unknown_citation_reports']} 份"),
        ("不可回答题正确拒答", lambda s: ratio(s['correct_refusals'], s['unanswerable'])),
        ("可回答题原始拒答（含检索失败）", lambda s: ratio(s["raw_answerable_refusals"], s["answerable"])),
        ("可回答题误拒答", lambda s: ratio(s['false_refusals'], s['answerable'])),
        ("检索完全失败", lambda s: f"{s['retrieval_failures']} 题"),
        ("工具调用成功率 / 有效结果率", lambda s: f"{rate(s['tool_success_rate'])} / {rate(s['effective_result_rate'])}（{s['tool_calls']} 次）"),
        ("平均证据数", lambda s: f"{s['avg_evidence']}"),
        ("延迟 P50 / P95", lambda s: f"{s['latency_p50_s']} s / {s['latency_p95_s']} s"),
        ("平均 token / 题", lambda s: f"{s['avg_tokens']}"),
    ]
    lines = [
        "# 真实模型评测结果",
        "",
        f"由 `python eval/run_real_eval.py` 生成。Agent 模型 `{meta['model']}`，裁判模型 `{meta['judge']}`"
        "，均为 Ollama 本地运行、temperature 0。"
        f"网页搜索：{meta['search']}，结果按查询及条数缓存在 `{meta.get('cache', 'search_cache.json')}`，命中缓存会影响延迟。",
        "",
        "| 指标 | " + " | ".join(names[c] for c in summaries) + " |",
        "| --- | " + " | ".join("---" for _ in summaries) + " |",
    ]
    for label, fmt in metrics:
        lines.append(f"| {label} | " + " | ".join(fmt(s) for s in summaries.values()) + " |")
    lines += [
        "",
        "要点召回率由裁判逐条判断报告是否表达了标准要点。被拒答的可回答题按 0 计。"
        "没有任何成功或空结果调用的题目单列为检索失败，保留在题目分母中，不计入正确拒答或误拒答。"
        "引用忠实度按可回答题每份报告的前 8 个带引用句子汇总，含未知编号的句子直接判为不支持。"
        "正文引用覆盖率按有报告的可回答题等权平均。工具比率以所有题目实际执行的逻辑调用总数为分母。"
        "延迟采用最近秩法，含搜索与模型调用，不含裁判。无样本时显示破折号。"
        f"按固定种子从裁判结果中抽取约 20%（{meta['spot_check']} 条）导出到 `spot_check.csv` 供人工复核，"
        "填写 `human` 列后运行 `--agreement` 计算一致率。",
        "",
    ]
    for config, config_rows in rows.items():
        lines += [f"## 逐题明细：{names[config]}", "", "| ID | 状态 | 要点召回 | 引用忠实 | 证据数 | 耗时 s |", "| --- | --- | --- | --- | --- | --- |"]
        for r in config_rows:
            kp = f"{sum(k['covered'] for k in r['key_points'])}/{len(r['key_points'])}" if r["key_points"] else "-"
            cl = f"{sum(c['supported'] for c in r['claims'])}/{len(r['claims'])}" if r["claims"] else "-"
            status = "retrieval_failed" if _retrieval_failed(r) else r['status']
            lines.append(f"| {r['id']} | {status} | {kp} | {cl} | {r['evidence_count']} | {r['latency_ms'] / 1000:.1f} |")
        lines.append("")
    return "\n".join(lines)


def _check_rows(config: str, questions: list[dict], rows: list[dict], saved: dict, version: int) -> dict:
    for q, row in zip(questions, rows, strict=True):
        if (any(row[k] != q[k] for k in ("id", "type", "question"))
                or [k["point"] for k in row["key_points"]] != q.get("key_points", [])):
            raise ValueError(f"{config} 的题目或标准要点不匹配")
        if (row["status"] not in {"completed", "insufficient_evidence"}
                or type(row["refused"]) is not bool
                or row["refused"] != (row["status"] == "insufficient_evidence")
                or any(type(k["covered"]) is not bool for k in row["key_points"])
                or any(type(c["supported"]) is not bool for c in row["claims"])
                or (row["refused"] and (row["claims"] or any(k["covered"] for k in row["key_points"])))):
            raise ValueError(f"{config} 的拒答或判断记录无效")
        # The original run counted its automatically appended references.
        text = row["report"] if version == 1 else report_body(row["report"], row["evidence_count"])
        coverage, unknown = citation_stats(text, row["evidence_count"])
        if row["citation_coverage"] != round(coverage, 4) or row["unknown_citations"] != unknown:
            raise ValueError(f"{config} 的引用统计与报告不一致")
    summary = summarize(rows)
    expected = summary.copy()
    if version == 1:
        # Replay the archived rank formula only when validating the old snapshot.
        for key in ("raw_answerable_refusals", "retrieval_failures", "key_points", "key_points_covered"):
            del expected[key]
        times = sorted(row["latency_ms"] for row in rows)
        for pct in (50, 95):
            rank = min(len(times), round(pct / 100 * len(times) + 0.5))
            expected[f"latency_p{pct}_s"] = round(times[rank - 1] / 1000, 1)
    for key, value in expected.items():
        if saved[key] != value:
            raise ValueError(f"{config} 的 {key} 与逐题判断不一致")
    return summary


def _print_counts(config: str, rows: list[dict], summary: dict, saved: dict) -> None:
    print(f"{config} 要点 {summary['key_points_covered']}/{summary['key_points']}，"
          f"忠实句 {sum(c['supported'] for r in rows for c in r['claims'])}/{summary['claims']}，"
          f"正确拒答 {summary['correct_refusals']}/{summary['unanswerable']}")
    for kind in ("factual", "comparative"):
        points = [k for r in rows if r["type"] == kind for k in r["key_points"]]
        if points:
            print(f"  {kind} {sum(p['covered'] for p in points)}/{len(points)}")
    coverage = [
        round(citation_stats(report_body(r["report"], r["evidence_count"]), r["evidence_count"])[0], 4)
        for r in rows if r["type"] != "unanswerable" and r["status"] == "completed"
    ]
    if coverage:
        print(f"  当前正文覆盖率 {sum(coverage) / len(coverage):.2%}，存档 {saved['citation_coverage']}%")
    print(f"  当前最近秩 P50 {summary['latency_p50_s']} s，存档 {saved['latency_p50_s']} s")


def _print_time(config: str, rows: list[dict]) -> None:
    """Search time depends on what an earlier configuration left in the cache, so report the rest separately."""
    calls = [call for row in rows for call in row["tool_calls"]]
    outside_search = [row["latency_ms"] - sum(call["elapsed_ms"] for call in row["tool_calls"]) for row in rows]
    print(f"{config} 每题搜索 {len(calls) / len(rows):.1f} 次，共 {len(calls)} 次："
          f"{CACHED_MS} 毫秒内返回（缓存）{sum(call['elapsed_ms'] <= CACHED_MS for call in calls)} 次，"
          f"超时 {sum(call['status'] == 'timeout' for call in calls)} 次。"
          f"模型用时 P50 {percentile(outside_search, 50) / 1000:.1f} s")


def _wilson(hits: int, n: int) -> tuple[float, float]:
    z, rate = 1.96, hits / n
    center = (rate + z * z / (2 * n)) / (1 + z * z / n)
    margin = z * sqrt(rate * (1 - rate) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return center - margin, center + margin


def corrected_rate(yes: int, total: int, reviewed: list[tuple[str, str]]) -> tuple[float, float, float] | None:
    """Share that is really "是", with a 95% interval, all in percent.

    `reviewed` holds (judge, reviewer) pairs. Each verdict of the judge is weighted by how often the
    reviewer said "是" to it. The interval joins the two Wilson intervals (MOVER) and covers only the
    sampling error of the review, not mistakes of the reviewer.
    """
    estimate = below = above = 0.0
    for verdict, count in (("是", yes), ("否", total - yes)):
        if not count:
            continue
        labels = [reviewer for judge, reviewer in reviewed if judge == verdict]
        if not labels:
            return None
        share, hits = count / total, labels.count("是")
        low, high = _wilson(hits, len(labels))
        estimate += share * hits / len(labels)
        below += (share * (hits / len(labels) - low)) ** 2
        above += (share * (high - hits / len(labels))) ** 2
    return 100 * estimate, 100 * (estimate - sqrt(below)), 100 * (estimate + sqrt(above))


def _print_corrected(config: str, rows: list[dict], reviews: list[dict]) -> None:
    judged = {
        "key_point": ("要点召回", [k["covered"] for r in rows if r["type"] != "unanswerable" for k in r["key_points"]]),
        "claim": ("引用忠实度", [c["supported"] for r in rows if r["type"] != "unanswerable" for c in r["claims"]]),
    }
    parts = []
    for kind, (name, verdicts) in judged.items():
        pairs = [(r["judge"], r["reviewer_claude"].strip()) for r in reviews
                 if r["kind"] == kind and r["reviewer_claude"].strip()]
        result = corrected_rate(sum(verdicts), len(verdicts), pairs) if verdicts else None
        if result:
            parts.append(f"{name} {result[0]:.1f}%（95% 区间 {result[1]:.1f}% 到 {result[2]:.1f}%，抽检 {len(pairs)} 条）")
    if parts:
        print(f"{config} 按抽检校正：" + "，".join(parts))


def _reviews(directory: Path) -> list[dict]:
    path = directory / "spot_check.csv"
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return [row for row in csv.DictReader(handle) if row.get("reviewer_claude")]


def audit(directory: Path) -> int:
    """Recount existing judgments. No search, model, or changes to the stored run."""
    try:
        data = json.loads((directory / "results.json").read_text(encoding="utf-8"))
        questions = json.loads((OUT / "questions.json").read_text(encoding="utf-8"))["questions"]
        count = data["meta"]["questions"]
        version = data["meta"].get("metric_version", 1)
        if version not in (1, 2):
            raise ValueError("不支持的评测版本")
        if not 0 < count <= len(questions) or not data["rows"] or data["rows"].keys() != data["summary"].keys():
            raise ValueError("题量或配置不匹配")
        reviews = _reviews(directory)
        print("仅核对题目、已存判断与汇总，未调用模型或搜索。")
        for config, rows in data["rows"].items():
            saved = data["summary"][config]
            summary = _check_rows(config, questions[:count], rows, saved, version)
            _print_counts(config, rows, summary, saved)
            _print_time(config, rows)
            _print_corrected(config, rows, reviews)
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
        print(f"核对失败：{exc}")
        return 1
    return 0


def agreement(column: str = "human", directory: Path = OUT) -> int:
    """Agreement between the judge and a reviewer column of spot_check.csv (`human` by default)."""
    path = directory / "spot_check.csv"
    if not path.is_file():
        print(f"未找到复核表 {path}")
        return 1
    try:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, strict=True)
            fields = reader.fieldnames or []
            if column == "judge" or not {"kind", "judge", column}.issubset(fields):
                print("请指定独立的复核列，例如 human 或 reviewer_claude")
                return 1
            if len(fields) != len(set(fields)):
                print("复核表列名不能重复")
                return 1
            rows, pending = [], 0
            for row in reader:
                if (None in row or None in row.values() or row["kind"] not in {"claim", "key_point"}
                        or row["judge"] not in {"是", "否"} or row[column].strip() not in {"", "是", "否"}):
                    print(f"复核表第 {reader.line_num} 行的列数、类型或标签无效")
                    return 1
                if row[column].strip():
                    rows.append(row)
                else:
                    pending += 1
    except (OSError, UnicodeError, csv.Error):
        print("无法读取复核表，请检查文件权限和 UTF-8 CSV 格式")
        return 1
    print(f"共 {len(rows) + pending} 条，已复核 {len(rows)} 条，未复核 {pending} 条")
    if not rows:
        print(f"{path} 的 {column} 列还没有填写（填“是”或“否”）")
        return 1
    agree = sum(r[column].strip() == r["judge"] for r in rows)
    print(f"裁判与 {column} 一致：{agree}/{len(rows)} = {100 * agree / len(rows):.1f}%")
    for kind in ("key_point", "claim"):
        part = [r for r in rows if r["kind"] == kind]
        if part:
            strict = sum(r["judge"] == "否" and r[column].strip() == "是" for r in part)
            lenient = sum(r["judge"] == "是" and r[column].strip() == "否" for r in part)
            same = sum(r[column].strip() == r["judge"] for r in part)
            print(f"  {kind}: {same}/{len(part)}（裁判判否而复核为是 {strict} 条，裁判判是而复核为否 {lenient} 条）")
    return 0
