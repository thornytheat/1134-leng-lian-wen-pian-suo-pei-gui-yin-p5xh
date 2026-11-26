"""校准版本的留出验收。

新版校准只有在未参与任何拟合、且在截点前结案的留出票上通过验收才生效：
整体均方误差下降、覆盖不足八成组误差不升、且不存在旧版可评而新版拒评的覆盖退化。
任一组缺少可比样本时也留用旧版。
"""

from dataclasses import dataclass, replace
from math import fsum

from .contracts import ClaimProbability
from .engine import predict

COVERAGE_INDEX = 1
LOW_COVERAGE = 0.8
NEW_LABEL = "新版校准"
OLD_LABEL = "旧版基线"


def uncalibrated(model):
    """旧版：同一参考模型，但不施加校准斜率与截距。"""
    return replace(
        model,
        intercept_adjustment=0.0,
        weight_adjustment=1.0,
        adjustment_count=0,
    )


def holdout(examples, split, cutoff):
    """既未进入参考折也未进入校准折、且在截点前结案的票。"""
    return tuple(
        row
        for row in examples
        if row.evidence_on < split and split < row.decided_on <= cutoff
    )


@dataclass(frozen=True)
class CohortScore:
    cohort: str
    rows: int
    comparable: int
    old_scored: int
    new_scored: int
    old_error: float | None
    new_error: float | None

    @property
    def coverage_regressed(self):
        return self.new_scored < self.old_scored


@dataclass(frozen=True)
class VersionDecision:
    model: ClaimProbability
    baseline: ClaimProbability
    challenger: ClaimProbability
    accepted: bool
    holdout: int
    overall: CohortScore
    low_coverage: CohortScore
    reasons: tuple[str, ...]

    @property
    def coverage_regressed(self):
        return self.overall.coverage_regressed or self.low_coverage.coverage_regressed

    def record(self):
        return {
            "选用": NEW_LABEL if self.accepted else OLD_LABEL,
            "生效": self.accepted,
            "留出样本": self.holdout,
            "覆盖退化": self.coverage_regressed,
            "整体": _cohort_record(self.overall),
            "低覆盖组": _cohort_record(self.low_coverage),
            "保留原因": list(self.reasons),
        }


def _cohort_record(score):
    return {
        "留出样本": score.rows,
        "可比样本": score.comparable,
        "旧版评分": score.old_scored,
        "新版评分": score.new_scored,
        "旧版均方误差": _round(score.old_error),
        "新版均方误差": _round(score.new_error),
    }


def _round(value):
    return None if value is None else round(value, 8)


def _cohort(label, rows, old, new):
    comparable = 0
    old_scored = 0
    new_scored = 0
    old_errors = []
    new_errors = []
    for row in rows:
        old_probability = predict(old, row.vector).probability
        new_probability = predict(new, row.vector).probability
        if old_probability is not None:
            old_scored += 1
        if new_probability is not None:
            new_scored += 1
        if old_probability is not None and new_probability is not None:
            comparable += 1
            old_errors.append((old_probability - float(row.upheld)) ** 2)
            new_errors.append((new_probability - float(row.upheld)) ** 2)
    return CohortScore(
        cohort=label,
        rows=len(rows),
        comparable=comparable,
        old_scored=old_scored,
        new_scored=new_scored,
        old_error=fsum(old_errors) / comparable if comparable else None,
        new_error=fsum(new_errors) / comparable if comparable else None,
    )


def compare_versions(old, new, rows):
    """按整体与覆盖不足八成组分别比较两版误差与覆盖。"""
    rows = tuple(rows)
    low_rows = [row for row in rows if row.vector[COVERAGE_INDEX] < LOW_COVERAGE]
    return _cohort("整体", rows, old, new), _cohort("低覆盖", low_rows, old, new)


def reasons_for(overall, low):
    """返回留用旧版的原因；空元组表示新版通过验收。"""
    reasons = []
    if overall.comparable == 0:
        reasons.append("整体没有可比留出样本")
    if low.comparable == 0:
        reasons.append("低覆盖组没有可比留出样本")
    if overall.coverage_regressed or low.coverage_regressed:
        reasons.append("新版拒评而旧版可评，覆盖退化")
    if overall.comparable and overall.new_error >= overall.old_error:
        reasons.append("整体均方误差未下降")
    if low.comparable and low.new_error > low.old_error:
        reasons.append("低覆盖组误差上升")
    return tuple(reasons)


def decide(fitted, examples, split, cutoff):
    """在留出票上验收新版校准，返回实际用于生产与排队的版本。"""
    rows = holdout(examples, split, cutoff)
    old = uncalibrated(fitted)
    overall, low = compare_versions(old, fitted, rows)
    reasons = reasons_for(overall, low)
    accepted = not reasons
    return VersionDecision(
        model=fitted if accepted else old,
        baseline=old,
        challenger=fitted,
        accepted=accepted,
        holdout=len(rows),
        overall=overall,
        low_coverage=low,
        reasons=reasons,
    )
