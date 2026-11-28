"""The evidence contract, the fusion algebra and the verdict.

The two tests that matter here are a **positive** and a **control**:

* with the truth among the candidates, fusion must rank it first and the verdict must say
  "located";
* with the truth *removed*, the verdict must refuse to say "located".

The control is the more important of the two. Every search returns a winner, so a tool that
only passes the positive test is indistinguishable from one that always claims success.
"""

from __future__ import annotations

import numpy as np
import pytest

from aerolocate import fusion, regions
from aerolocate import verdict as V
from aerolocate.evidence import (
    EXCLUSION,
    STRENGTH,
    CategoricalEvidence,
    EvidenceKind,
    PointEvidence,
    RankedPointsEvidence,
    SurfaceEvidence,
    TimeEvidence,
    TimeWindow,
    bounded_support,
    dump_evidence,
)
from aerolocate.geo import BBox, haversine_m

TRUTH = (40.8756, -73.5283)
T_TRUTH = 1_700_000_000.0


# ----------------------------------------------------------------- the sign convention


def test_bounded_support_endpoints():
    assert bounded_support(1.0) == pytest.approx(STRENGTH)
    assert bounded_support(0.0) == pytest.approx(-EXCLUSION)
    assert bounded_support(EXCLUSION / (STRENGTH + EXCLUSION)) == pytest.approx(0.0, abs=1e-9)


def test_bounded_support_is_monotone_and_bounded():
    s = np.linspace(-1.0, 2.0, 101)         # deliberately outside [0, 1]
    v = bounded_support(s)
    assert np.all(np.diff(v) >= -1e-12)
    assert v.min() >= -EXCLUSION - 1e-9
    assert v.max() <= STRENGTH + 1e-9


def test_agreement_must_outrank_ignorance():
    """The bug this encodes: with penalty-only evidence, a hypothesis no module has an
    opinion about scores 0 and beats every hypothesis any module supports."""
    ev = PointEvidence(analyzer="exif", kind=EvidenceKind.POINT, summary="",
                       lat=TRUTH[0], lon=TRUTH[1], sigma_m=50.0)
    at_truth = float(ev.log_likelihood(np.array([TRUTH[0]]), np.array([TRUTH[1]]), np.array([np.nan]))[0])
    far = float(ev.log_likelihood(np.array([0.0]), np.array([0.0]), np.array([np.nan]))[0])
    abstain = 0.0
    assert at_truth > abstain > far


def test_evidence_out_of_competence_abstains_exactly():
    """A module with nothing to say must return exactly 0, never a small negative."""
    ev = SurfaceEvidence(analyzer="weather", kind=EvidenceKind.SURFACE, summary="", fn=None)
    out = ev.log_likelihood(np.array([10.0, 20.0]), np.array([30.0, 40.0]), np.array([np.nan] * 2))
    assert np.all(out == 0.0)


def test_ranked_points_abstains_far_from_every_candidate():
    ev = RankedPointsEvidence(analyzer="doppler", kind=EvidenceKind.POINT, summary="",
                              points=[(TRUTH[0], TRUTH[1], 4.0)], sigma_m=200.0)
    near = float(ev.log_likelihood(np.array([TRUTH[0]]), np.array([TRUTH[1]]), np.array([np.nan]))[0])
    far = float(ev.log_likelihood(np.array([-30.0]), np.array([20.0]), np.array([np.nan]))[0])
    assert near == pytest.approx(STRENGTH, abs=0.01)
    assert far == pytest.approx(-EXCLUSION, abs=0.01)


def test_nan_time_does_not_propagate():
    ev = TimeEvidence(analyzer="enf", kind=EvidenceKind.TIME, summary="",
                      windows=[TimeWindow(T_TRUTH - 10, T_TRUTH + 10)])
    out = ev.log_likelihood(np.array([0.0]), np.array([0.0]), np.array([np.nan]))
    assert np.all(np.isfinite(out)) and out[0] == 0.0


def test_categorical_abstains_on_unknown_region_codes():
    ev = CategoricalEvidence(analyzer="visual_cues", kind=EvidenceKind.CATEGORICAL,
                             summary="", priors={"ZZ": 0.0, "QQ": 0.0})
    out = ev.log_likelihood(np.array([40.0]), np.array([-74.0]), np.array([np.nan]))
    assert np.all(out == 0.0)


# ------------------------------------------------------------------------- the verdict


def _decoys(n=600, seed=7):
    rng = np.random.default_rng(seed)
    return (rng.uniform(25, 49, n), rng.uniform(-124, -67, n), rng.normal(3.3, 0.18, n))


def test_verdict_locates_a_clear_winner():
    la, lo, sc = _decoys()
    la = np.append(la, TRUTH[0])
    lo = np.append(lo, TRUTH[1])
    sc = np.append(sc, 6.0)
    vd = V.verdict(la, lo, sc)
    assert vd.verdict == V.LOCATED
    assert vd.p < 0.1
    assert vd.winner["lat"] == pytest.approx(TRUTH[0])


def test_verdict_refuses_when_there_is_no_right_answer():
    """The control. A field of pure decoys must not be called 'located'."""
    la, lo, sc = _decoys()
    vd = V.verdict(la, lo, sc)
    assert vd.verdict != V.LOCATED


def test_verdict_insufficient_when_everything_is_one_cluster():
    la = np.full(200, 40.0) + np.random.default_rng(0).normal(0, 0.002, 200)
    lo = np.full(200, -74.0)
    vd = V.verdict(la, lo, np.random.default_rng(1).normal(0, 1, 200))
    assert vd.verdict == V.INSUFFICIENT
    assert "within" in vd.reason or "too few" in vd.reason


def test_verdict_refuses_a_degenerate_null():
    """A flat tail cannot calibrate anything.

    One point-like piece of evidence saturates every distant hypothesis at exactly its
    exclusion floor, so the rivals tie precisely and `exp(-gap/0)` is a limit rather than a
    measurement. An earlier version reported "located, p = 0" for a single unverified EXIF
    GPS tag with nothing corroborating it.
    """
    la = np.concatenate([[40.0], np.linspace(20, 35, 200)])
    lo = np.concatenate([[-74.0], np.linspace(-100, -80, 200)])
    sc = np.concatenate([[9.6], np.full(200, -3.2)])      # every rival identical
    vd = V.verdict(la, lo, sc)
    assert vd.verdict == V.INSUFFICIENT
    assert "distinct" in vd.reason
    assert not np.isfinite(vd.p)


def test_verdict_accepts_a_tail_with_genuine_spread():
    """The degenerate-null guard must not reject real distributions."""
    rng = np.random.default_rng(5)
    la = np.concatenate([[40.0], rng.uniform(20, 35, 300)])
    lo = np.concatenate([[-74.0], rng.uniform(-100, -80, 300)])
    sc = np.concatenate([[9.6], rng.normal(-3.2, 0.3, 300)])
    vd = V.verdict(la, lo, sc)
    assert vd.verdict == V.LOCATED
    assert np.isfinite(vd.p) and vd.p < 0.1


def test_verdict_caveat_is_always_present():
    for args in ((np.array([]), np.array([]), np.array([])),
                 _decoys()):
        vd = V.verdict(*args)
        assert vd.caveat()


def test_thinning_collapses_a_dense_cluster_to_one_draw():
    rng = np.random.default_rng(3)
    la = np.concatenate([np.full(500, 40.0) + rng.normal(0, 0.003, 500), np.arange(10, 30, 1.0)])
    lo = np.concatenate([np.full(500, -74.0) + rng.normal(0, 0.003, 500), np.full(20, -100.0)])
    sc = np.concatenate([rng.normal(5, 0.1, 500), rng.normal(1, 0.1, 20)])
    keep = V.thin_by_distance(la, lo, sc, min_km=5.0)
    # the 500-point cluster must contribute one representative, not 500
    cluster = np.count_nonzero(np.abs(la[keep] - 40.0) < 0.1)
    assert cluster == 1
    assert len(keep) >= 15


def test_thinning_is_fast_at_fusion_scale():
    """The quadratic version of this was unusable; guard against its return."""
    import time

    rng = np.random.default_rng(0)
    n = 200_000
    la, lo = rng.uniform(25, 49, n), rng.uniform(-124, -67, n)
    sc = rng.normal(0, 1, n)
    t0 = time.time()
    V.thin_by_distance(la, lo, sc, min_km=5.0)
    assert time.time() - t0 < 20.0


# -------------------------------------------------------------------------- the fusion


def _doppler_evidence(include_truth=True, seed=7):
    rng = np.random.default_rng(seed)
    pts = [(TRUTH[0], TRUTH[1], 4.10)] if include_truth else []
    for _ in range(600):
        pts.append((float(rng.uniform(25, 49)), float(rng.uniform(-124, -67)),
                    float(rng.normal(3.3, 0.18))))
    return RankedPointsEvidence(analyzer="doppler", kind=EvidenceKind.POINT,
                                summary="2 flyovers", confidence=0.8,
                                points=pts, sigma_m=300.0, t=T_TRUTH)


def _enf_evidence():
    return TimeEvidence(analyzer="enf", kind=EvidenceKind.TIME, summary="time fixed",
                        windows=[TimeWindow(T_TRUTH - 120, T_TRUTH + 120, p=0.01)])


def _mains_evidence():
    return CategoricalEvidence(
        analyzer="visual_cues", kind=EvidenceKind.CATEGORICAL, summary="60 Hz",
        priors={c: 0.0 for c in regions.mains_frequency_countries(60.0)},
    )


def test_fusion_ranks_the_truth_first():
    res = fusion.fuse([_doppler_evidence(), _enf_evidence(), _mains_evidence()],
                      box=BBox(24, 50, -125, -66))
    top = res.top(1)[0]
    assert float(haversine_m(top["lat"], top["lon"], *TRUTH)) < 500.0
    assert res.verdict.verdict == V.LOCATED
    assert res.verdict.p < 0.01


def test_fusion_control_without_the_truth_does_not_claim_located():
    res = fusion.fuse([_doppler_evidence(include_truth=False), _enf_evidence(), _mains_evidence()],
                      box=BBox(24, 50, -125, -66))
    assert res.verdict.verdict != V.LOCATED


def test_fusion_explains_which_modules_drove_the_winner():
    res = fusion.fuse([_doppler_evidence(), _enf_evidence(), _mains_evidence()],
                      box=BBox(24, 50, -125, -66))
    text = res.explain()
    assert "doppler" in text and "enf" in text
    contrib = res.top(1)[0]["contributions"]
    assert contrib["doppler"] > contrib["visual_cues"]


def test_fusion_falls_back_to_a_region_when_nothing_proposes():
    res = fusion.fuse([_enf_evidence(), _mains_evidence()], box=BBox(24, 50, -125, -66))
    assert res.used_grid
    assert any("region" in n for n in res.notes)


def test_reported_candidates_are_distinct_places():
    res = fusion.fuse([_doppler_evidence(), _enf_evidence()], box=BBox(24, 50, -125, -66))
    rows = res.top(8)
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            d = float(haversine_m(rows[i]["lat"], rows[i]["lon"], rows[j]["lat"], rows[j]["lon"]))
            assert d >= 900.0, "candidate rows must not be copies of one answer"


def test_credible_region_never_exceeds_the_search_area():
    box = BBox(24, 50, -125, -66)
    res = fusion.fuse([_enf_evidence(), _mains_evidence()], box=box)
    assert res.region_km2 <= box.area_km2() * 1.001
    for v in res.region_km2_single.values():
        if np.isfinite(v):
            assert v <= box.area_km2() * 1.001


def test_device_evidence_never_enters_the_sum():
    from aerolocate.evidence import Evidence

    dev = Evidence(analyzer="device", kind=EvidenceKind.DEVICE, summary="camera X")
    res = fusion.fuse([_doppler_evidence(), dev], box=BBox(24, 50, -125, -66))
    assert "device" not in res.per_analyzer


def test_a_crashing_analyzer_does_not_lose_the_others():
    class Exploding(SurfaceEvidence):
        def log_likelihood(self, lat, lon, t):
            raise ValueError("boom")

    bad = Exploding(analyzer="weather", kind=EvidenceKind.SURFACE, summary="")
    res = fusion.fuse([_doppler_evidence(), bad], box=BBox(24, 50, -125, -66))
    top = res.top(1)[0]
    assert float(haversine_m(top["lat"], top["lon"], *TRUTH)) < 500.0


def test_time_axis_collapses_when_nothing_couples_space_and_time():
    la, lo, t, used_grid, notes = fusion.build_hypotheses(
        [_enf_evidence(), _mains_evidence()], box=BBox(24, 50, -125, -66), grid_km=50.0
    )
    assert len(np.unique(t)) == 1
    assert any("collapsed" in n for n in notes)


def test_time_axis_survives_when_a_module_does_couple():
    surf = SurfaceEvidence(analyzer="shadow", kind=EvidenceKind.SURFACE, summary="",
                           fn=lambda a, b, c: np.zeros(np.shape(a)), couples_time=True)
    _la, _lo, t, _g, _n = fusion.build_hypotheses(
        [_enf_evidence(), surf], box=BBox(24, 50, -125, -66), grid_km=200.0
    )
    assert len(np.unique(t)) > 1


# ------------------------------------------------------------------------ serialisation


def test_evidence_json_is_strict_and_finite(tmp_path):
    ev = [
        _doppler_evidence(),
        _enf_evidence(),
        PointEvidence(analyzer="exif", kind=EvidenceKind.POINT, summary="gps",
                      lat=1.0, lon=2.0, detail={"nan": float("nan"), "inf": float("inf"),
                                                "arr": np.arange(3)}),
    ]
    p = dump_evidence(ev, tmp_path / "evidence.json")
    import json

    # allow_nan=False on the way out, so a strict reader must succeed
    data = json.loads(p.read_text(encoding="utf-8"), parse_constant=lambda c: pytest.fail(c))
    assert data["responsible_use"]
    assert len(data["evidence"]) == 3
    det = data["evidence"][2]["detail"]
    assert det["nan"] is None and det["inf"] is None and det["arr"] == [0, 1, 2]
