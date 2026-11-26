from dataclasses import replace
from datetime import date

from coldroute.liability_model.contracts import ClaimProbability, ClosedClaim
from coldroute.liability_model.engine import fit, predict
from coldroute.liability_model.selection import (
    CohortScore,
    compare_versions,
    decide,
    holdout,
    reasons_for,
    uncalibrated,
)

SPLIT = date(2026, 10, 1)
CUTOFF = date(2026, 11, 6)


def claim(name, evidence_on, decided_on, coverage=0.9, upheld=True, degree=1.0):
    return ClosedClaim(
        name, evidence_on, decided_on, (degree, coverage, 0.7, 10.0), upheld
    )


def model(lower=None, upper=None, slope=1.0, offset=0.0):
    return ClaimProbability(
        center=(0.0, 0.0, 0.0, 0.0),
        scale=(1.0, 1.0, 1.0, 1.0),
        lower=lower if lower is not None else (-5.0, -5.0, -5.0, -5.0),
        upper=upper if upper is not None else (5.0, 5.0, 5.0, 20.0),
        mean_upheld=(1.0, 1.0, 1.0, 1.0),
        mean_dismissed=(-1.0, -1.0, -1.0, -1.0),
        ratio=1.0,
        intercept_adjustment=offset,
        weight_adjustment=slope,
        reference_count=10,
        adjustment_count=5,
    )


def test_holdout_excludes_samples_decided_after_cutoff():
    rows = [
        claim("ref", date(2026, 9, 1), date(2026, 9, 20)),
        claim("fit", date(2026, 10, 2), date(2026, 10, 20)),
        claim("hold", date(2026, 9, 25), date(2026, 10, 5)),
        claim("late", date(2026, 9, 26), date(2026, 11, 7)),
    ]
    assert [row.filing for row in holdout(rows, SPLIT, CUTOFF)] == ["hold"]


def test_holdout_boundaries_belong_to_their_fit_fold():
    rows = [
        claim("reference", date(2026, 9, 1), SPLIT),
        claim("adjustment", SPLIT, date(2026, 11, 1)),
        claim("cutoff-day", date(2026, 9, 2), CUTOFF),
    ]
    assert [row.filing for row in holdout(rows, SPLIT, CUTOFF)] == ["cutoff-day"]


def test_old_version_strips_calibration_but_keeps_reference_fold():
    calibrated = model(slope=2.0, offset=-0.5)
    baseline = uncalibrated(calibrated)
    assert baseline.weight_adjustment == 1.0 and baseline.intercept_adjustment == 0.0
    assert baseline.adjustment_count == 0
    assert baseline.center == calibrated.center == (0.0, 0.0, 0.0, 0.0)


def test_new_version_is_accepted_on_real_settled_claims():
    from coldroute.pipeline import DATA
    from coldroute.liability_model.service import read

    examples = read(DATA / "settled_claim_vectors.csv")
    decision = decide(fit(examples, SPLIT, CUTOFF), examples, SPLIT, CUTOFF)
    assert decision.accepted and decision.reasons == ()
    assert decision.model == decision.challenger
    assert decision.overall.new_error < decision.overall.old_error
    assert decision.low_coverage.new_error <= decision.low_coverage.old_error
    assert decision.record()["选用"] == "新版校准"


def test_missing_holdout_falls_back_to_old_version():
    examples = [
        claim(str(i), date(2026, 9, i), date(2026, 9, 20), upheld=i % 2 == 0)
        for i in range(1, 9)
    ]
    examples.append(claim("fit", date(2026, 10, 2), date(2026, 10, 20)))
    decision = decide(fit(examples, SPLIT, CUTOFF), examples, SPLIT, CUTOFF)
    assert not decision.accepted and decision.model == decision.baseline
    assert "整体没有可比留出样本" in decision.reasons
    assert "低覆盖组没有可比留出样本" in decision.reasons


def test_no_comparable_low_coverage_sample_keeps_old_version():
    rows = [claim("hold", date(2026, 9, 25), date(2026, 10, 5), coverage=1.0)]
    overall, low = compare_versions(model(), model(), rows)
    reasons = reasons_for(overall, low)
    assert low.comparable == 0 and "低覆盖组没有可比留出样本" in reasons


def test_low_coverage_error_must_not_increase():
    low = CohortScore("低覆盖", 3, 3, 3, 3, 0.10, 0.11)
    overall = CohortScore("整体", 5, 5, 5, 5, 0.20, 0.18)
    assert "低覆盖组误差上升" in reasons_for(overall, low)


def test_overall_error_must_decrease_strictly():
    low = CohortScore("低覆盖", 3, 3, 3, 3, 0.10, 0.10)
    overall = CohortScore("整体", 5, 5, 5, 5, 0.20, 0.20)
    assert "整体均方误差未下降" in reasons_for(overall, low)


def test_new_abstaining_where_old_scores_is_coverage_regression():
    rows = [
        claim("inside", date(2026, 9, 25), date(2026, 10, 5), degree=1.0),
        claim("edge", date(2026, 9, 26), date(2026, 10, 6), degree=9.0),
    ]
    baseline = model(lower=(-5.0, -5.0, -5.0, -5.0), upper=(10.0, 5.0, 5.0, 20.0))
    narrow = model(lower=(-5.0, -5.0, -5.0, -5.0), upper=(4.0, 5.0, 5.0, 20.0))
    overall, _ = compare_versions(baseline, narrow, rows)
    assert overall.old_scored == 2 and overall.new_scored == 1
    assert "新版拒评而旧版可评，覆盖退化" in reasons_for(overall, overall)


def test_disputed_trips_still_get_no_probability_under_either_version():
    rows = [claim("hold", date(2026, 9, 25), date(2026, 10, 5))]
    overall, _ = compare_versions(model(), model(), rows)
    disputed = (1.0, 0.9, 0.7, 10.0)
    assert predict(model(), disputed, disputed=True).probability is None
    assert overall.comparable == 1
