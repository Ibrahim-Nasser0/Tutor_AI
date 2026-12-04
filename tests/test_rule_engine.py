"""Unit tests for deterministic SCU Faculty of Science academic bylaw rules."""

from __future__ import annotations

import pytest

from engine.dataset_loader import DatasetRepository, UnknownProgramError
from engine.rule_engine import AcademicRuleEngine
from engine.schemas import EligibilityStatus, StudentContext


@pytest.fixture(scope="module")
def repo() -> DatasetRepository:
    return DatasetRepository()


@pytest.fixture(scope="module")
def engine(repo: DatasetRepository) -> AcademicRuleEngine:
    return AcademicRuleEngine(repo)


def _eval_map(bundle) -> dict[str, object]:
    return {ev.course_code: ev for ev in bundle.evaluations}


def test_credit_caps_across_academic_stages(engine: AcademicRuleEngine) -> None:
    regular = engine.compute_credit_cap(
        StudentContext(program_id="cs", level=2, completed_credits=60, term_type="regular")
    )
    assert regular.max_credits == 18
    assert regular.allows_coreq is False

    for pre_grad_credits in (101, 102, 103):
        pre_grad = engine.compute_credit_cap(
            StudentContext(
                program_id="cs",
                level=4,
                completed_credits=pre_grad_credits,
                term_type="regular",
            )
        )
        assert pre_grad.max_credits == 21
        assert pre_grad.allows_coreq is False

    for grad_credits in (122, 134, 145):
        grad = engine.compute_credit_cap(
            StudentContext(
                program_id="cs",
                level=4,
                completed_credits=grad_credits,
                term_type="regular",
            )
        )
        assert grad.max_credits == 24
        assert grad.allows_coreq is True

    summer = engine.compute_credit_cap(
        StudentContext(program_id="cs", level=4, completed_credits=125, term_type="summer")
    )
    assert summer.max_credits == 9
    assert summer.allows_coreq is False


def test_over_credit_cap_triggers_bylaw_alert(engine: AcademicRuleEngine) -> None:
    bundle = engine.evaluate(
        StudentContext(
            program_id="cs",
            level=3,
            completed_credits=76,
            enrolled_or_chosen_courses=[
                "MT365", "MT367", "MT380", "MT368", "MT379", "MT387", "MT388"
            ],  # 7 * 3 = 21 > 18
        )
    )
    assert bundle.credit_cap == 18
    assert bundle.selected_credits == 21
    assert any("يتجاوز الحد الأقصى" in msg for msg in bundle.bylaw_alerts_ar)


def test_single_prereq_blocked_and_graduation_coreq_exception(
    engine: AcademicRuleEngine,
) -> None:
    # Guide Section 4 reference scenario (76 cr, missing MT364 for MT387)
    bundle_regular = engine.evaluate(
        StudentContext(
            program_id="cs",
            level=3,
            completed_credits=76,
            passed_courses=["MT103", "MT104", "MT231", "MT261", "MT263", "MT264"],
            chosen_courses=["MT365", "MT367", "MT380"],
            goal="track_focus",
            selected_tracks=["ai_ml", "backend"],
        )
    )
    ev_regular = _eval_map(bundle_regular)["MT387"]
    assert ev_regular.eligibility_status == EligibilityStatus.BLOCKED_MISSING_PREREQ
    assert ev_regular.missing_prerequisites == ["MT364"]
    assert ev_regular.scores.track_fit == pytest.approx(0.98)
    assert ev_regular.has_schedule_clash is False

    # Same missing single prereq in graduation term (>= 122 cr) -> coreq exception
    bundle_grad = engine.evaluate(
        StudentContext(
            program_id="cs",
            level=4,
            completed_credits=124,
            passed_courses=["MT103", "MT104", "MT231", "MT261", "MT263", "MT264"],
            chosen_courses=["MT364"],
        )
    )
    ev_grad = _eval_map(bundle_grad)["MT387"]
    assert ev_grad.eligibility_status == EligibilityStatus.GRADUATION_COREQ_EXCEPTION
    assert ev_grad.missing_prerequisites == ["MT364"]
    assert any("فصل التخرج فقط" in w for w in ev_grad.bylaw_warnings_ar)


def test_multi_prereq_conditional_vs_blocked(engine: AcademicRuleEngine) -> None:
    # MT476 requires ["MT364", "MT231"]
    bundle_failed_one = engine.evaluate(
        StudentContext(
            program_id="cs",
            level=4,
            completed_credits=110,
            passed_courses=["MT231"],
            failed_courses=["MT364"],
        )
    )
    ev_cond = _eval_map(bundle_failed_one)["MT476"]
    assert ev_cond.eligibility_status == EligibilityStatus.CONDITIONAL_MULTI_PREREQ
    assert ev_cond.missing_prerequisites == ["MT364"]
    assert any("المرشد ووحدة IT" in w for w in ev_cond.bylaw_warnings_ar)

    # Not failed MT364 (simply not taken yet) -> blocked
    bundle_not_taken = engine.evaluate(
        StudentContext(
            program_id="cs",
            level=4,
            completed_credits=110,
            passed_courses=["MT231"],
            failed_courses=[],
        )
    )
    assert (
        _eval_map(bundle_not_taken)["MT476"].eligibility_status
        == EligibilityStatus.BLOCKED_MISSING_PREREQ
    )

    # Failed BOTH prereqs -> blocked
    bundle_failed_two = engine.evaluate(
        StudentContext(
            program_id="cs",
            level=4,
            completed_credits=110,
            passed_courses=[],
            failed_courses=["MT364", "MT231"],
        )
    )
    assert (
        _eval_map(bundle_failed_two)["MT476"].eligibility_status
        == EligibilityStatus.BLOCKED_MISSING_PREREQ
    )


def test_higher_level_registration_rule(engine: AcademicRuleEngine) -> None:
    # Level 2 student looking at Level 3 MT387 (prereq MT364)
    bundle_ok = engine.evaluate(
        StudentContext(
            program_id="cs",
            level=2,
            completed_credits=48,
            passed_courses=["MT364"],
        )
    )
    ev_ok = _eval_map(bundle_ok)["MT387"]
    assert ev_ok.eligibility_status == EligibilityStatus.ELIGIBLE
    assert any("مستوى أعلى" in w for w in ev_ok.bylaw_warnings_ar)

    # Level 2 student cannot use conditional_multi_prereq on Level 4 MT476 (**)
    bundle_blocked = engine.evaluate(
        StudentContext(
            program_id="cs",
            level=2,
            completed_credits=48,
            passed_courses=["MT231"],
            failed_courses=["MT364"],
        )
    )
    assert (
        _eval_map(bundle_blocked)["MT476"].eligibility_status
        == EligibilityStatus.BLOCKED_MISSING_PREREQ
    )


def test_elective_quotas_unop_and_facop(engine: AcademicRuleEngine) -> None:
    bundle = engine.evaluate(
        StudentContext(
            program_id="cs",
            level=3,
            completed_credits=80,
            passed_courses=["UN04", "BT101", "BT102", "GE102"],
            chosen_courses=["BT109"],
        )
    )
    assert bundle.quota_status["UNOP"].remaining_courses == 0
    assert bundle.quota_status["FACOP"].remaining_courses == 0
    ev_map = _eval_map(bundle)
    assert ev_map["UN05"].eligibility_status == EligibilityStatus.QUOTA_EXCEEDED
    assert ev_map["BT101"].eligibility_status == EligibilityStatus.ALREADY_PASSED
    assert ev_map["GE103"].eligibility_status == EligibilityStatus.QUOTA_EXCEEDED


def test_mt313_dual_entry_facop_vs_coop4(engine: AcademicRuleEngine) -> None:
    # Level 2 student with open FACOP quota and no MT210/MT104 -> eligible via FACOP
    bundle_l2 = engine.evaluate(
        StudentContext(
            program_id="cs",
            level=2,
            completed_credits=40,
            passed_courses=[],
        )
    )
    ev_l2 = _eval_map(bundle_l2)["MT313"]
    assert ev_l2.elective_group == "FACOP"
    assert ev_l2.eligibility_status == EligibilityStatus.ELIGIBLE

    # Level 3 student with FACOP full and MT210+MT104 passed -> eligible via COOP4
    bundle_l3 = engine.evaluate(
        StudentContext(
            program_id="cs",
            level=3,
            completed_credits=76,
            passed_courses=["BT101", "BT102", "BT109", "GE102", "MT210", "MT104"],
        )
    )
    ev_l3 = _eval_map(bundle_l3)["MT313"]
    assert ev_l3.elective_group == "COOP4"
    assert ev_l3.eligibility_status == EligibilityStatus.ELIGIBLE


def test_program_specific_requirement_types(engine: AcademicRuleEngine) -> None:
    cs_map = _eval_map(
        engine.evaluate(StudentContext(program_id="cs", level=3, completed_credits=70))
    )
    stat_map = _eval_map(
        engine.evaluate(StudentContext(program_id="stat_cs", level=3, completed_credits=70))
    )
    assert cs_map["MT380"].requirement_type == "mandatory_major"
    assert cs_map["MT368"].requirement_type == "mandatory_major"
    assert stat_map["MT380"].requirement_type == "elective_major"
    assert stat_map["MT368"].requirement_type == "elective_major"


def test_unverified_credits_do_not_crash_and_warn(engine: AcademicRuleEngine) -> None:
    bundle = engine.evaluate(
        StudentContext(
            program_id="math",
            level=2,
            completed_credits=36,
            chosen_courses=["CH101", "MT214"],  # CH101=3 verified, MT214=None unverified
        )
    )
    assert bundle.selected_credits == 3
    assert bundle.unverified_credit_courses == ["MT214"]
    assert any("MT214" in msg for msg in bundle.bylaw_alerts_ar)


def test_summer_semester_rules(engine: AcademicRuleEngine) -> None:
    # Graduating student who already took new summer before cannot take new non-failed courses
    bundle_grad_repeat = engine.evaluate(
        StudentContext(
            program_id="cs",
            level=4,
            completed_credits=126,
            term_type="summer",
            has_taken_new_summer_before=True,
            passed_courses=["MT103", "MT104"],
            failed_courses=["MT261"],
        )
    )
    ev_map = _eval_map(bundle_grad_repeat)
    assert ev_map["MT261"].eligibility_status == EligibilityStatus.ELIGIBLE
    assert ev_map["MT261"].is_retake is True
    assert ev_map["MT202"].eligibility_status == EligibilityStatus.QUOTA_EXCEEDED

    # Non-graduating student at 9 cr lifetime cap: failed retake allowed, new course blocked
    bundle_lifetime = engine.evaluate(
        StudentContext(
            program_id="cs",
            level=2,
            completed_credits=50,
            term_type="summer",
            summer_new_credits_taken=9,
            failed_courses=["MT261"],
        )
    )
    ev_life = _eval_map(bundle_lifetime)
    assert ev_life["MT261"].eligibility_status == EligibilityStatus.ELIGIBLE
    assert ev_life["MT202"].eligibility_status == EligibilityStatus.QUOTA_EXCEEDED

    # At-risk dismissal student may take new mandatory courses up to 9 cr
    bundle_at_risk = engine.evaluate(
        StudentContext(
            program_id="cs",
            level=2,
            completed_credits=45,
            term_type="summer",
            is_at_risk_dismissal=True,
            passed_courses=["MT103", "MT104", "MT201"],
        )
    )
    assert _eval_map(bundle_at_risk)["MT202"].eligibility_status == EligibilityStatus.ELIGIBLE

    # First-time non-graduating non-at-risk summer student cannot take faculty electives
    bundle_first_time = engine.evaluate(
        StudentContext(
            program_id="cs",
            level=2,
            completed_credits=45,
            term_type="summer",
            passed_courses=["MT103", "MT104", "MT201"],
        )
    )
    first_map = _eval_map(bundle_first_time)
    assert first_map["MT202"].eligibility_status == EligibilityStatus.ELIGIBLE
    assert first_map["GE103"].eligibility_status == EligibilityStatus.QUOTA_EXCEEDED


def test_unknown_program_raises_error(engine: AcademicRuleEngine) -> None:
    with pytest.raises(UnknownProgramError):
        engine.evaluate(StudentContext(program_id="physics", level=1, completed_credits=0))
