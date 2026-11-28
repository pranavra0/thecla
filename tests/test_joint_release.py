import pytest

from benchmarks.research.joint_release import Review, Scan, Segment, Trial, report

HASH = "f" * 64


def test_joint_rate_counts_missing_and_mixed_outputs() -> None:
    trials = [
        Trial(
            id=name,
            brief=name,
            seed=73,
            task="compose",
            genre="fiction",
            long=True,
            output_sha256=digest,
            eligible=digest is not None,
        )
        for name, digest in (("keep", HASH), ("mixed", HASH), ("missing", None))
    ]
    reviews = [
        Review(id=name, output_sha256=HASH, prose_fidelity_pass=True) for name in ("keep", "mixed")
    ]
    scans = [
        Scan(
            id="keep",
            input_sha256=HASH,
            version="4.1",
            prediction_short="Human",
            segments=(Segment(label="Human", start_index=0, end_index=100),),
        ),
        Scan(
            id="mixed",
            input_sha256=HASH,
            version="4.1",
            prediction_short="Mixed",
            segments=(Segment(label="AI-Assisted", start_index=0, end_index=100),),
        ),
    ]
    result = report(trials, reviews, scans, "4.1")
    groups = result["groups"]
    assert isinstance(groups, dict)
    overall = groups["overall"]
    assert overall["joint_rate"] == pytest.approx(1 / 3)
    assert overall["prose_fidelity"] == 2
    assert overall["segment:AI-Assisted"] == overall["Mixed"] == 1
    assert overall["unscanned"] == 1
    assert result["manifest_meets_coverage"] is False


def test_joint_rate_rejects_a_scan_for_different_bytes() -> None:
    trial = Trial(
        id="first",
        brief="gift",
        seed=137,
        task="compose",
        genre="fiction",
        long=False,
        output_sha256=HASH,
        eligible=True,
    )
    scan = Scan(
        id=trial.id,
        input_sha256="a" * 64,
        version="4.1",
        prediction_short="Human",
        segments=(),
    )
    with pytest.raises(ValueError, match="does not match the protocol"):
        report([trial], [], [scan], "4.1")
