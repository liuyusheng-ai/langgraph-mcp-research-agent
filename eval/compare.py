"""Is the gap between the two archived runs larger than chance? No search, no model.

    python eval/compare.py

Both runs answered the same questions, so the comparison is paired. Key points of
one question succeed or fail together, which is why whole questions are resampled.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "real" / "results.json"
RESAMPLES, SEED = 100_000, 42

# (key points covered with the Planner, covered without it, key points in total)
Pair = tuple[int, int, int]


def load_pairs(rows: dict[str, list[dict]], kinds: set[str]) -> list[Pair]:
    pairs = []
    for left, right in zip(rows["planner"], rows["no_planner"], strict=True):
        if left["id"] != right["id"] or len(left["key_points"]) != len(right["key_points"]):
            raise ValueError("两组的题目或要点不一致，不能配对比较")
        if left["type"] in kinds:
            hits = [sum(point["covered"] for point in row["key_points"]) for row in (left, right)]
            pairs.append((hits[0], hits[1], len(left["key_points"])))
    return pairs


def difference(pairs: list[Pair]) -> float:
    """Recall with the Planner minus recall without it, in percentage points."""
    return 100 * sum(a - b for a, b, _ in pairs) / sum(total for *_, total in pairs)


def interval(pairs: list[Pair], resamples: int = RESAMPLES, seed: int = SEED) -> tuple[float, float]:
    """95% percentile bootstrap interval of the difference."""
    rng = random.Random(seed)
    values = sorted(difference(rng.choices(pairs, k=len(pairs))) for _ in range(resamples))
    return values[int(0.025 * resamples)], values[int(0.975 * resamples) - 1]


def sign_flip_p(pairs: list[Pair]) -> float:
    """Exact two-sided p: how often would randomly swapping the runs look at least this lopsided?"""
    ways = {0: 1}
    for a, b, _ in pairs:
        following: dict[int, int] = {}
        for total, count in ways.items():
            for step in (a - b, b - a):
                following[total + step] = following.get(total + step, 0) + count
        ways = following
    observed = abs(sum(a - b for a, b, _ in pairs))
    return sum(count for total, count in ways.items() if abs(total) >= observed) / 2 ** len(pairs)


def main() -> int:
    rows = json.loads(RESULTS.read_text(encoding="utf-8"))["rows"]
    print(f"有 Planner 对比无 Planner，按题重采样 {RESAMPLES} 次（seed {SEED}），未调用模型或搜索。")
    for name, kinds in (("事实题", {"factual"}), ("对比题", {"comparative"}), ("合计", {"factual", "comparative"})):
        pairs = load_pairs(rows, kinds)
        points = sum(total for *_, total in pairs)
        left, right = (100 * sum(pair[i] for pair in pairs) / points for i in (0, 1))
        low, high = interval(pairs)
        print(f"{name}：{len(pairs)} 题 {points} 个要点，召回 {left:.1f}% 对 {right:.1f}%，"
              f"差 {difference(pairs):+.1f} 个百分点，95% 区间 {low:+.1f} ~ {high:+.1f}，p = {sign_flip_p(pairs):.3f}")
    print("题量小、每组只跑了一遍，差异只能看方向。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
