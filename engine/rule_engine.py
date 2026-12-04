"""Deterministic SCU Faculty of Science academic bylaw and eligibility engine."""

from __future__ import annotations

from collections.abc import Iterable

from config.settings import SETTINGS
from engine.clash_detector import ClashDetector
from engine.dataset_loader import DatasetRepository
from engine.schemas import (
    CourseEvaluation,
    CourseRecord,
    CourseScores,
    CreditCapEvaluation,
    ElectiveQuotaStatus,
    EligibilityStatus,
    ProgramPlan,
    ProgramPlanEntry,
    RecommendationBundle,
    StudentContext,
)

ELECTIVE_REQUIREMENT_TYPES: frozenset[str] = frozenset(
    {
        "elective",
        "elective_faculty",
        "elective_major",
        "elective_university",
    }
)


class AcademicRuleEngine:
    """100% deterministic evaluator for credit caps, prerequisites, quotas, and clashes."""

    def __init__(
        self,
        repo: DatasetRepository,
        clash_detector: ClashDetector | None = None,
    ) -> None:
        self.repo = repo
        self.clash_detector = clash_detector or ClashDetector(repo)

    def compute_credit_cap(self, student: StudentContext) -> CreditCapEvaluation:
        """Compute term credit cap and co-requisite eligibility from bylaw_rules.json."""
        bylaws = self.repo.bylaw_rules
        warnings: list[str] = []

        selected_credits = 0
        unverified_courses: list[str] = []
        for code in student.enrolled_or_chosen_courses:
            course = self.repo.get_course(code)
            if course is None or not course.credits_verified or course.credit_hours is None:
                unverified_courses.append(code)
            else:
                selected_credits += course.credit_hours

        if unverified_courses:
            warnings.append(
                "بعض المقررات المختارة لم تُوثق ساعاتها المعتمدة بعد في ملف المقررات: "
                + "، ".join(unverified_courses)
            )

        grad_rule = self._find_load_rule("rule_grad_term_24cr")
        pre_grad_rule = self._find_load_rule("rule_pre_grad_21cr")
        grad_min = int(grad_rule.get("min_completed_credits", 122)) if grad_rule else 122

        if student.term_type == "summer":
            summer_rules = bylaws.get("summer_semester_rules", {})
            tracks = summer_rules.get("tracks", [])
            track_caps = [
                int(t["max_credits"])
                for t in tracks
                if "max_credits" in t
            ]
            max_credits = max(track_caps) if track_caps else SETTINGS.default_summer_max_credits
            allows_coreq = False
            rule_id = "summer_semester_9cr"

            if student.completed_credits >= grad_min and student.has_taken_new_summer_before:
                warnings.append(
                    "تنبيه الفصل الصيفي: الطالب المقبل على التخرج الذي درس مواد مستجدة في صيفي سابق "
                    "لا يُعفى من شرط الرسوب للمقررات المستجدة."
                )

            lifetime_cap = self._summer_lifetime_new_cap()
            if student.summer_new_credits_taken >= lifetime_cap:
                warnings.append(
                    f"تم استنفاد الحد الأقصى التاريخي للمواد المستجدة في الفصل الصيفي ({lifetime_cap} ساعات)."
                )
        else:
            if grad_rule and student.completed_credits >= int(
                grad_rule.get("min_completed_credits", 122)
            ):
                max_credits = int(grad_rule.get("max_term_credits", 24))
                allows_coreq = bool(
                    grad_rule.get("allows_corequisite_for_single_prereq", True)
                )
                rule_id = str(grad_rule.get("id", "rule_grad_term_24cr"))
            elif (
                pre_grad_rule
                and int(pre_grad_rule.get("min_completed_credits", 101))
                <= student.completed_credits
                <= int(pre_grad_rule.get("max_completed_credits", 103))
            ):
                max_credits = int(pre_grad_rule.get("max_term_credits", 21))
                allows_coreq = bool(
                    pre_grad_rule.get("allows_corequisite_for_single_prereq", False)
                )
                rule_id = str(pre_grad_rule.get("id", "rule_pre_grad_21cr"))
            else:
                max_credits = SETTINGS.default_regular_max_credits
                allows_coreq = False
                rule_id = "standard_regular_18cr"

        is_over_cap = selected_credits > max_credits
        if is_over_cap:
            warnings.append(
                f"إجمالي الساعات المختارة ({selected_credits} ساعة) يتجاوز الحد الأقصى المسموح ({max_credits} ساعة)."
            )

        return CreditCapEvaluation(
            max_credits=max_credits,
            allows_coreq=allows_coreq,
            rule_id=rule_id,
            selected_credits=selected_credits,
            unverified_credit_courses=unverified_courses,
            is_over_cap=is_over_cap,
            warnings_ar=warnings,
        )

    def _find_load_rule(self, rule_id: str) -> dict | None:
        for rule in self.repo.bylaw_rules.get("credit_load_rules", []):
            if rule.get("id") == rule_id:
                return rule
        return None

    def _summer_lifetime_new_cap(self) -> int:
        summer_rules = self.repo.bylaw_rules.get("summer_semester_rules", {})
        for track in summer_rules.get("tracks", []):
            if track.get("category") == "first_time_new_courses":
                return int(track.get("lifetime_max_credits", 9))
        return SETTINGS.default_summer_max_credits

    def check_elective_quotas(
        self, plan: ProgramPlan, student: StudentContext
    ) -> dict[str, ElectiveQuotaStatus]:
        """Compute completed/chosen vs required counts for FACOP, UNOP, and COOP4."""
        quotas_meta = plan.group_quotas or {}
        if not quotas_meta:
            return {}

        passed_or_chosen = set(student.passed_courses) | set(
            student.enrolled_or_chosen_courses
        )
        passed_set = set(student.passed_courses)

        # Group courses cleanly; handle dual-entry courses (e.g. MT313) without double-counting
        single_group_courses: dict[str, set[str]] = {g: set() for g in quotas_meta}
        dual_candidates: list[tuple[str, list[ProgramPlanEntry]]] = []

        for code in sorted(passed_or_chosen):
            entries = self.repo.get_plan_entries(plan.program_id, code)
            groups = [e.elective_group for e in entries if e.elective_group]
            unique_groups = list(dict.fromkeys(groups))
            if len(unique_groups) == 1 and unique_groups[0] in single_group_courses:
                single_group_courses[unique_groups[0]].add(code)
            elif len(unique_groups) > 1:
                dual_candidates.append((code, entries))

        for code, entries in dual_candidates:
            assigned_group = self._assign_dual_course_group(
                code=code,
                entries=entries,
                single_group_courses=single_group_courses,
                quotas_meta=quotas_meta,
                passed_set=passed_set,
                student_level=student.level,
            )
            if assigned_group in single_group_courses:
                single_group_courses[assigned_group].add(code)

        status_map: dict[str, ElectiveQuotaStatus] = {}
        for group_name, meta in quotas_meta.items():
            req_raw = meta.get("required_courses")
            req_count = int(req_raw) if req_raw is not None else None
            credits_per_course = (
                int(meta["credits_per_course"])
                if meta.get("credits_per_course") is not None
                else None
            )
            completed_count = len(single_group_courses.get(group_name, set()))
            remaining = (
                max(0, req_count - completed_count) if req_count is not None else None
            )
            status_map[group_name] = ElectiveQuotaStatus(
                group=group_name,
                required_courses=req_count,
                completed_or_chosen_courses=completed_count,
                remaining_courses=remaining,
                credits_per_course=credits_per_course,
            )
        return status_map

    def _assign_dual_course_group(
        self,
        code: str,
        entries: list[ProgramPlanEntry],
        single_group_courses: dict[str, set[str]],
        quotas_meta: dict[str, dict],
        passed_set: set[str],
        student_level: int,
    ) -> str | None:
        course = self.repo.get_course(code)
        eligible_groups: list[tuple[str, int]] = []
        for entry in entries:
            if not entry.elective_group:
                continue
            prereqs = self._resolve_prerequisites(course, entry)
            missing = [p for p in prereqs if p not in passed_set]
            if not missing:
                eligible_groups.append((entry.elective_group, entry.recommended_level))

        # Prefer capped group with remaining slots if eligible (e.g., FACOP at Level 2)
        for group_name, rec_level in eligible_groups:
            meta = quotas_meta.get(group_name, {})
            req = meta.get("required_courses")
            if req is not None and len(single_group_courses.get(group_name, set())) < int(req):
                if student_level <= rec_level or len(eligible_groups) == 1:
                    return group_name

        # Next prefer major elective group if student is at/above its level and eligible
        for group_name, rec_level in eligible_groups:
            if group_name == "COOP4" and student_level >= rec_level:
                return group_name

        if eligible_groups:
            return eligible_groups[0][0]
        return entries[0].elective_group

    @staticmethod
    def _resolve_prerequisites(
        course: CourseRecord | None, entry: ProgramPlanEntry
    ) -> list[str]:
        if entry.prerequisites_override is not None:
            return list(entry.prerequisites_override)
        if course is not None:
            return list(course.default_prerequisites)
        return []

    def check_prerequisites(
        self,
        course_code: str,
        entry: ProgramPlanEntry,
        student: StudentContext,
        allows_coreq: bool,
        quota_status: dict[str, ElectiveQuotaStatus],
        remaining_summer_new_budget: int | None = None,
    ) -> tuple[EligibilityStatus, list[str], list[str], bool]:
        """Evaluate prerequisites, higher-level load rule, quotas, and summer constraints."""
        course = self.repo.get_course(course_code)
        passed_set = set(student.passed_courses)
        failed_set = set(student.failed_courses)
        chosen_set = set(student.enrolled_or_chosen_courses)

        is_retake = course_code in failed_set and course_code not in passed_set
        warnings: list[str] = []

        if course_code in passed_set:
            return EligibilityStatus.ALREADY_PASSED, [], warnings, False

        prereqs = self._resolve_prerequisites(course, entry)
        missing = [p for p in prereqs if p not in passed_set]

        # Enforce elective group quota before offering unselected electives
        if (
            entry.elective_group
            and course_code not in chosen_set
            and entry.elective_group in quota_status
        ):
            q_info = quota_status[entry.elective_group]
            if q_info.remaining_courses is not None and q_info.remaining_courses <= 0:
                warnings.append(
                    f"تم استيفاء الحد المطلوب لمجموعة {entry.elective_group} "
                    f"({q_info.required_courses} مقررات)."
                )
                return EligibilityStatus.QUOTA_EXCEEDED, missing, warnings, is_retake

        # Summer term constraints for non-failed (new) courses
        if student.term_type == "summer" and not is_retake:
            summer_block_or_warn = self._evaluate_summer_new_course(
                course=course,
                entry=entry,
                student=student,
                remaining_summer_new_budget=remaining_summer_new_budget,
            )
            if summer_block_or_warn[0] is not None:
                warnings.extend(summer_block_or_warn[1])
                return summer_block_or_warn[0], missing, warnings, is_retake
            warnings.extend(summer_block_or_warn[1])

        higher_level = entry.recommended_level > student.level

        if len(missing) == 0:
            if higher_level:
                warnings.append(
                    f"مادة من مستوى أعلى (المستوى {entry.recommended_level}): "
                    "مسموح بتسجيلها لاستيفاء العبء الدراسي بشرط اجتياز المتطلب السابق."
                )
            return EligibilityStatus.ELIGIBLE, [], warnings, is_retake

        if len(prereqs) == 1 and len(missing) == 1:
            if allows_coreq:
                warnings.append(
                    f"سجل المادة ومتطلبها ({missing[0]}) معاً في فصل التخرج فقط."
                )
                return (
                    EligibilityStatus.GRADUATION_COREQ_EXCEPTION,
                    missing,
                    warnings,
                    is_retake,
                )
            return (
                EligibilityStatus.BLOCKED_MISSING_PREREQ,
                missing,
                warnings,
                is_retake,
            )

        if len(prereqs) >= 2 and len(missing) == 1:
            if missing[0] in failed_set:
                if higher_level:
                    warnings.append(
                        f"التسجيل من مستوى أعلى (المستوى {entry.recommended_level}) "
                        "يتطلب اجتياز جميع المتطلبات السابقة أولاً."
                    )
                    return (
                        EligibilityStatus.BLOCKED_MISSING_PREREQ,
                        missing,
                        warnings,
                        is_retake,
                    )
                warnings.append(
                    f"مسموح بالرسوب في متطلب واحد ({missing[0]}) بشرط اجتياز الباقي — عبر المرشد ووحدة IT."
                )
                return (
                    EligibilityStatus.CONDITIONAL_MULTI_PREREQ,
                    missing,
                    warnings,
                    is_retake,
                )
            return (
                EligibilityStatus.BLOCKED_MISSING_PREREQ,
                missing,
                warnings,
                is_retake,
            )

        return (
            EligibilityStatus.BLOCKED_MISSING_PREREQ,
            missing,
            warnings,
            is_retake,
        )

    def _evaluate_summer_new_course(
        self,
        course: CourseRecord | None,
        entry: ProgramPlanEntry,
        student: StudentContext,
        remaining_summer_new_budget: int | None,
    ) -> tuple[EligibilityStatus | None, list[str]]:
        """Apply SCU summer rules for courses the student has not previously failed."""
        warnings: list[str] = []
        if student.is_at_risk_dismissal:
            return None, warnings

        grad_rule = self._find_load_rule("rule_grad_term_24cr")
        grad_min = int(grad_rule.get("min_completed_credits", 122)) if grad_rule else 122

        if student.completed_credits >= grad_min:
            if student.has_taken_new_summer_before:
                warnings.append(
                    "غير مسموح تسجيل مقرر مستجد في الصيفي لسبق دراسة مقررات مستجدة في فصول صيفية سابقة."
                )
                return EligibilityStatus.QUOTA_EXCEEDED, warnings
            return None, warnings

        # Non-graduating, non-at-risk new summer course -> 9 cr lifetime cap & mandatory-first scope
        course_credits = (
            course.credit_hours
            if course and course.credits_verified and course.credit_hours is not None
            else 0
        )
        if (
            remaining_summer_new_budget is not None
            and course_credits > remaining_summer_new_budget
        ):
            warnings.append(
                "تسجيل هذه المادة المستجدة يتجاوز الحد الأقصى التاريخي للصيفي (9 ساعات طوال سنوات الدراسة)."
            )
            return EligibilityStatus.QUOTA_EXCEEDED, warnings

        if entry.requirement_type in {"mandatory_major", "elective_major"}:
            warnings.append(
                "تسجيل مقررات التخصص للمستجدين في الصيفي يتطلب موافقة القسم المختص (بحد أقصى 9 ساعات صيفي إجمالاً)."
            )
        elif entry.requirement_type in {"elective_faculty", "elective_university", "elective"}:
            warnings.append(
                "تسجيل المستجدين في الفصل الصيفي يقتصر على مقررات الكلية الإجبارية ومقررات التخصص المعتمدة من القسم."
            )
            return EligibilityStatus.QUOTA_EXCEEDED, warnings

        return None, warnings

    def _evaluate_best_entry(
        self,
        course_code: str,
        entries: list[ProgramPlanEntry],
        student: StudentContext,
        allows_coreq: bool,
        quota_status: dict[str, ElectiveQuotaStatus],
        remaining_summer_new_budget: int | None,
    ) -> tuple[ProgramPlanEntry, EligibilityStatus, list[str], list[str], bool]:
        """Select the best curriculum entry when a course belongs to dual groups (e.g. MT313)."""
        if len(entries) == 1:
            entry = entries[0]
            status, missing, warnings, is_retake = self.check_prerequisites(
                course_code=course_code,
                entry=entry,
                student=student,
                allows_coreq=allows_coreq,
                quota_status=quota_status,
                remaining_summer_new_budget=remaining_summer_new_budget,
            )
            return entry, status, missing, warnings, is_retake

        status_priority = {
            EligibilityStatus.ALREADY_PASSED: 0,
            EligibilityStatus.ELIGIBLE: 1,
            EligibilityStatus.CONDITIONAL_MULTI_PREREQ: 2,
            EligibilityStatus.GRADUATION_COREQ_EXCEPTION: 3,
            EligibilityStatus.QUOTA_EXCEEDED: 4,
            EligibilityStatus.BLOCKED_MISSING_PREREQ: 5,
        }

        candidates = []
        for entry in entries:
            status, missing, warnings, is_retake = self.check_prerequisites(
                course_code=course_code,
                entry=entry,
                student=student,
                allows_coreq=allows_coreq,
                quota_status=quota_status,
                remaining_summer_new_budget=remaining_summer_new_budget,
            )
            # Prefer level-appropriate group as tie-breaker
            level_penalty = 0 if entry.recommended_level <= student.level else 1
            candidates.append(
                (
                    status_priority[status],
                    level_penalty,
                    entry,
                    status,
                    missing,
                    warnings,
                    is_retake,
                )
            )

        candidates.sort(key=lambda item: (item[0], item[1]))
        _, _, best_entry, best_status, best_missing, best_warnings, best_retake = (
            candidates[0]
        )
        groups_desc = " / ".join(
            f"{e.elective_group or e.requirement_type} (مستوى {e.recommended_level})"
            for e in entries
        )
        best_warnings = list(best_warnings) + [
            f"مادة مزدوجة في الخطة ({groups_desc}) — تم تطبيق مسار {best_entry.elective_group or best_entry.requirement_type}."
        ]
        return best_entry, best_status, best_missing, best_warnings, best_retake

    def _compute_track_fit(
        self, course: CourseRecord | None, selected_tracks: Iterable[str]
    ) -> float:
        if course is None or not course.track_weights:
            return 0.0
        tracks = list(selected_tracks)
        if not tracks:
            return round(max(course.track_weights.values()), 4)
        return round(
            max((float(course.track_weights.get(slug, 0.0)) for slug in tracks), default=0.0),
            4,
        )

    def _build_standard_bylaw_alerts(
        self, student: StudentContext, cap_info: CreditCapEvaluation
    ) -> list[str]:
        alerts: list[str] = []
        procedures = self.repo.bylaw_rules.get("academic_procedures", {})
        reg = procedures.get("registration_verification", {})
        if reg.get("advisor_must_save_on_system"):
            alerts.append(
                "التسجيل يتم على برنامج ابن الهيثم ولازم المرشد الأكاديمي يضغط حفظ وتوقع على الاستمارة الإلكترونية النهائية."
            )

        higher_rule = self.repo.bylaw_rules.get("prerequisite_rules", {}).get(
            "higher_level_registration", {}
        )
        if higher_rule.get("allowed_to_fulfill_load"):
            alerts.append(
                "مسموح التسجيل من مستوى أعلى لاستيفاء العبء الدراسي بشرط اجتياز المتطلب السابق."
            )

        drop_add = procedures.get("drop_and_add", {})
        withdrawal = procedures.get("withdrawal_stop_enrollment", {})
        if drop_add.get("term_week") and withdrawal.get("deadline_term_week"):
            alerts.append(
                f"الحذف والإضافة متاح عبر المرشد في الأسبوع {drop_add['term_week']}، "
                f"وإيقاف القيد متاح حتى نهاية الأسبوع {withdrawal['deadline_term_week']}."
            )

        alerts.extend(cap_info.warnings_ar)
        return alerts

    def evaluate(self, student: StudentContext) -> RecommendationBundle:
        """Run full deterministic bylaw, quota, prerequisite, and clash evaluation."""
        plan = self.repo.get_program(student.program_id)
        cap_info = self.compute_credit_cap(student)
        quota_status = self.check_elective_quotas(plan, student)

        # Track remaining summer lifetime new-course budget if applicable
        remaining_summer_new_budget: int | None = None
        if student.term_type == "summer":
            lifetime_cap = self._summer_lifetime_new_cap()
            chosen_new_credits = 0
            failed_set = set(student.failed_courses)
            passed_set = set(student.passed_courses)
            for code in student.enrolled_or_chosen_courses:
                if code not in failed_set and code not in passed_set:
                    c = self.repo.get_course(code)
                    if c and c.credits_verified and c.credit_hours is not None:
                        chosen_new_credits += c.credit_hours
            remaining_summer_new_budget = max(
                0, lifetime_cap - student.summer_new_credits_taken - chosen_new_credits
            )

        evaluations: list[CourseEvaluation] = []
        recommended_electives: list[CourseEvaluation] = []
        chosen_set = set(student.enrolled_or_chosen_courses)

        # Evaluate each unique course in the program plan in deterministic curriculum order
        grouped_entries = self.repo.plan_entries_by_program.get(plan.program_id, {})
        for course_code, entries in grouped_entries.items():
            course = self.repo.get_course(course_code)
            best_entry, status, missing, warnings, is_retake = self._evaluate_best_entry(
                course_code=course_code,
                entries=entries,
                student=student,
                allows_coreq=cap_info.allows_coreq,
                quota_status=quota_status,
                remaining_summer_new_budget=remaining_summer_new_budget,
            )

            clashing_with = self.clash_detector.clashes_with_selection(
                plan.program_id, course_code, student.enrolled_or_chosen_courses
            )
            has_clash = bool(clashing_with)
            track_fit = self._compute_track_fit(course, student.selected_tracks)

            stats = course.intelligence_stats if course else None
            diff = stats.difficulty_posterior if stats else None
            strictness = stats.doctor_strictness_posterior if stats else None
            gpa_ease = stats.gpa_ease_posterior if stats else None

            # Baseline deterministic score prior to Milestone 3 ML ranker override
            clash_bonus = 0.0 if has_clash else 0.15
            eligible_bonus = (
                1.0
                if status
                in {
                    EligibilityStatus.ELIGIBLE,
                    EligibilityStatus.CONDITIONAL_MULTI_PREREQ,
                    EligibilityStatus.GRADUATION_COREQ_EXCEPTION,
                }
                else 0.0
            )
            baseline_score = round(eligible_bonus + track_fit + clash_bonus, 4)

            reason_parts: list[str] = []
            if status == EligibilityStatus.ELIGIBLE:
                reason_parts.append("مستوفية المتطلبات")
            elif status == EligibilityStatus.CONDITIONAL_MULTI_PREREQ:
                reason_parts.append("تسجيل مشروط عبر المرشد ووحدة IT")
            elif status == EligibilityStatus.GRADUATION_COREQ_EXCEPTION:
                reason_parts.append("استثناء التخرج للتسجيل المتزامن")
            elif status == EligibilityStatus.BLOCKED_MISSING_PREREQ:
                reason_parts.append("متوقف على متطلب: " + "، ".join(missing))
            elif status == EligibilityStatus.QUOTA_EXCEEDED:
                reason_parts.append("تم استيفاء حصة المجموعة الاختيارية")
            elif status == EligibilityStatus.ALREADY_PASSED:
                reason_parts.append("تم اجتياز المادة مسبقاً")

            if student.selected_tracks and track_fit > 0:
                reason_parts.append(f"تطابق مع التراك بنسبة {int(round(track_fit * 100))}%")
            if has_clash:
                reason_parts.append("يوجد تعارض جدول مع: " + "، ".join(clashing_with))

            evaluation = CourseEvaluation(
                course_code=course_code,
                title_ar=course.title_ar if course else course_code,
                credit_hours=course.credit_hours if course else None,
                credits_verified=course.credits_verified if course else False,
                recommended_level=best_entry.recommended_level,
                requirement_type=best_entry.requirement_type,
                elective_group=best_entry.elective_group,
                eligibility_status=status,
                is_retake=is_retake,
                missing_prerequisites=missing,
                bylaw_warnings_ar=warnings,
                has_schedule_clash=has_clash,
                clashing_with=clashing_with,
                scores=CourseScores(
                    track_fit=track_fit,
                    difficulty=diff,
                    doctor_strictness=strictness,
                    gpa_ease=gpa_ease,
                    final_rank_score=baseline_score,
                ),
                reason_ar=" — ".join(reason_parts),
            )
            evaluations.append(evaluation)

            is_elective = (
                best_entry.requirement_type in ELECTIVE_REQUIREMENT_TYPES
                or best_entry.elective_group is not None
            )
            if (
                is_elective
                and status != EligibilityStatus.ALREADY_PASSED
                and course_code not in chosen_set
            ):
                recommended_electives.append(evaluation)

        status_order = {
            EligibilityStatus.ELIGIBLE: 0,
            EligibilityStatus.CONDITIONAL_MULTI_PREREQ: 1,
            EligibilityStatus.GRADUATION_COREQ_EXCEPTION: 2,
            EligibilityStatus.BLOCKED_MISSING_PREREQ: 3,
            EligibilityStatus.QUOTA_EXCEEDED: 4,
            EligibilityStatus.ALREADY_PASSED: 5,
        }
        recommended_electives.sort(
            key=lambda item: (
                status_order[item.eligibility_status],
                item.has_schedule_clash,
                -item.scores.track_fit,
                -item.scores.final_rank_score,
                item.course_code,
            )
        )

        clash_report = self.clash_detector.find_clashes(
            plan.program_id, student.enrolled_or_chosen_courses
        )

        eligible_electives_for_search = [
            ev
            for ev in recommended_electives
            if ev.eligibility_status
            in {
                EligibilityStatus.ELIGIBLE,
                EligibilityStatus.CONDITIONAL_MULTI_PREREQ,
                EligibilityStatus.GRADUATION_COREQ_EXCEPTION,
            }
            and self.repo.is_offered_in_schedule(plan.program_id, ev.course_code)
        ]
        clash_free_suggestions = self.clash_detector.suggest_clash_free_electives(
            program_id=plan.program_id,
            chosen_mandatory=student.enrolled_or_chosen_courses,
            ranked_electives=eligible_electives_for_search,
            target_slots=1,
            top_k=3,
            require_scheduled=True,
        )

        return RecommendationBundle(
            program_id=plan.program_id,
            credit_cap=cap_info.max_credits,
            allows_coreq=cap_info.allows_coreq,
            credit_cap_rule_id=cap_info.rule_id,
            selected_credits=cap_info.selected_credits,
            unverified_credit_courses=cap_info.unverified_credit_courses,
            bylaw_alerts_ar=self._build_standard_bylaw_alerts(student, cap_info),
            quota_status=quota_status,
            evaluations=evaluations,
            recommended_electives=recommended_electives,
            clash_report=clash_report,
            clash_free_suggestions=clash_free_suggestions,
        )
