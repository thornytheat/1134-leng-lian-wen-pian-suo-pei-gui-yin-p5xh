from csv import DictReader
from datetime import date
from .contracts import ClosedClaim
from .engine import error_statistics, fit, predict
from .selection import decide, holdout


def read(path):
    with path.open(newline="", encoding="utf-8-sig") as source:
        return tuple(
            ClosedClaim(
                row["claim"],
                date.fromisoformat(row["evidence_on"]),
                date.fromisoformat(row["decided_on"]),
                tuple(
                    float(row[key])
                    for key in ("degree_hours", "coverage", "dominance", "peak")
                ),
                row["upheld"] == "1",
            )
            for row in DictReader(source)
        )


def score(model, trips):
    return {
        trip.waybill: predict(model, trip.features, trip.disputed) for trip in trips
    }


def assess(examples, split, cutoff):
    return decide(fit(examples, split, cutoff), examples, split, cutoff)


def evidence(decision, estimates, history, split, cutoff):
    rows = holdout(history, split, cutoff)
    calibrated = [
        (predict(decision.model, row.vector).probability, row.upheld) for row in rows
    ]
    counts = error_statistics(calibrated)
    return {
        "title": "责任分类",
        "summary": (
            f"参考 {decision.model.reference_count} 票，"
            f"校准 {decision.challenger.adjustment_count} 票，"
            f"选用{'新版' if decision.accepted else '旧版'}"
        ),
        "records": [
            {
                "运单": key,
                "原估计": round(p.raw_probability, 4),
                "校准概率": None if p.probability is None else round(p.probability, 4),
                "分布距离": round(p.distance, 4),
                "分类状态": p.status,
            }
            for key, p in estimates.items()
        ],
        "版本验收": decision.record(),
        "留出统计": counts,
    }
