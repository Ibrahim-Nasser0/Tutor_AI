"""Unit tests for timetable interval clash detection and backtracking search."""

from __future__ import annotations

import pytest

from engine.clash_detector import ClashDetector
from engine.dataset_loader import DatasetRepository


@pytest.fixture(scope="module")
def repo() -> DatasetRepository:
    return DatasetRepository()


@pytest.fixture(scope="module")
def detector(repo: DatasetRepository) -> ClashDetector:
    return ClashDetector(repo)


def test_adjacent_slots_do_not_clash(detector: ClashDetector) -> None:
    # MT387 (Sun 09:00-11:00, Tue 16:00-18:00) vs MT464 (Sun 11:00-13:00, Wed 16:00-18:00)
    clashes = detector.find_clashes("cs", ["MT387", "MT464"])
    assert clashes == []


def test_real_cs_schedule_clash_detected(detector: ClashDetector) -> None:
    # MT367 (Tue 11:00-13:00 lecture) overlaps MT471 (Tue 11:00-13:00 lecture)
    clashes = detector.find_clashes("cs", ["MT367", "MT471"])
    assert len(clashes) == 1
    clash = clashes[0]
    assert clash.day == "tuesday"
    assert clash.overlap_start == "11:00"
    assert clash.overlap_end == "13:00"
    assert {clash.session_a.course_code, clash.session_b.course_code} == {"MT367", "MT471"}


def test_guide_example_cs_courses_plus_mt387_are_clash_free(
    detector: ClashDetector,
) -> None:
    clashes = detector.find_clashes("cs", ["MT365", "MT367", "MT380", "MT387"])
    assert clashes == []


def test_math_null_course_code_sessions_do_not_break_clash_detector(
    repo: DatasetRepository, detector: ClashDetector
) -> None:
    assert len(repo.unassigned_sessions_by_program["math"]) == 2
    clashes = detector.find_clashes("math", ["CH101", "MT424"])
    assert len(clashes) == 2
    assert all(c.day == "sunday" for c in clashes)


def test_suggest_clash_free_electives_returns_top_3_ordered_bundles(
    detector: ClashDetector,
) -> None:
    # MT471 clashes with mandatory MT367 (Tue 11-13) AND MT388 (Thu 14-16)
    # MT387, MT388, MT463, MT472 are all pairwise non-clashing with MT365, MT367, MT380
    ranked = [
        ("MT471", 0.99),  # excluded because clashes with MT367
        ("MT387", 0.95),
        ("MT388", 0.90),
        ("MT463", 0.85),
        ("MT472", 0.80),
    ]
    suggestions = detector.suggest_clash_free_electives(
        program_id="cs",
        chosen_mandatory=["MT365", "MT367", "MT380"],
        ranked_electives=ranked,
        target_slots=2,
        top_k=3,
    )
    assert len(suggestions) == 3
    # MT471 must not appear in any suggestion
    for combo in suggestions:
        assert "MT471" not in combo
        assert detector.find_clashes("cs", ["MT365", "MT367", "MT380", *combo]) == []

    # Top 3 pairs by sum of scores: (MT387+MT388)=1.85, (MT387+MT463)=1.80,
    # and tie (MT387+MT472)=1.75 vs (MT388+MT463)=1.75
    assert suggestions[0] == ["MT387", "MT388"]
    assert suggestions[1] == ["MT387", "MT463"]
    assert suggestions[2] in (["MT387", "MT472"], ["MT388", "MT463"])
