"""Timetable interval overlap solver and clash-free elective combination search."""

from __future__ import annotations

from collections.abc import Sequence

from engine.dataset_loader import DatasetRepository
from engine.schemas import (
    ClashConflict,
    ClashSessionRef,
    CourseEvaluation,
    ScheduleSession,
    format_minutes_to_hhmm,
    normalize_course_code,
)

DAY_NAMES_AR: dict[str, str] = {
    "sunday": "الأحد",
    "monday": "الإثنين",
    "tuesday": "الثلاثاء",
    "wednesday": "الأربعاء",
    "thursday": "الخميس",
    "friday": "الجمعة",
    "saturday": "السبت",
}

SESSION_TYPE_AR: dict[str, str] = {
    "lecture": "محاضرة",
    "practical": "عملي",
    "tutorial": "سكشن",
    "seminar": "سيمنار",
}


def sessions_overlap(a: ScheduleSession, b: ScheduleSession) -> tuple[bool, int, int]:
    """Return (overlaps, overlap_start_min, overlap_end_min) for two schedule sessions."""
    if a.day != b.day:
        return False, 0, 0
    overlap_start = max(a.start_min, b.start_min)
    overlap_end = min(a.end_min, b.end_min)
    if overlap_start < overlap_end:
        return True, overlap_start, overlap_end
    return False, 0, 0


def _session_to_ref(session: ScheduleSession) -> ClashSessionRef:
    return ClashSessionRef(
        course_code=session.course_code,
        title_ar=session.title_ar,
        session_type=session.session_type,
        day=session.day,
        start_time=session.start_time,
        end_time=session.end_time,
        location=session.location,
        instructor=session.instructor,
    )


class ClashDetector:
    """Detects S2 schedule collisions and searches for clash-free elective bundles."""

    def __init__(self, repo: DatasetRepository) -> None:
        self.repo = repo

    def find_clashes(
        self, program_id: str, course_codes: Sequence[str]
    ) -> list[ClashConflict]:
        """Find all pairwise session overlaps among distinct courses in a program."""
        pid = program_id.strip().lower()
        self.repo.get_program(pid)

        unique_codes: list[str] = []
        seen: set[str] = set()
        for raw in course_codes:
            code = normalize_course_code(raw)
            if code and code not in seen:
                seen.add(code)
                unique_codes.append(code)

        sessions_map = {
            code: self.repo.get_sessions(pid, code) for code in unique_codes
        }
        conflicts: list[ClashConflict] = []

        for idx in range(len(unique_codes)):
            code_a = unique_codes[idx]
            sessions_a = sessions_map[code_a]
            if not sessions_a:
                continue
            for jdx in range(idx + 1, len(unique_codes)):
                code_b = unique_codes[jdx]
                sessions_b = sessions_map[code_b]
                if not sessions_b:
                    continue
                for sa in sessions_a:
                    for sb in sessions_b:
                        overlaps, ov_start, ov_end = sessions_overlap(sa, sb)
                        if overlaps:
                            start_str = format_minutes_to_hhmm(ov_start)
                            end_str = format_minutes_to_hhmm(ov_end)
                            day_ar = DAY_NAMES_AR.get(sa.day, sa.day)
                            type_a = SESSION_TYPE_AR.get(
                                sa.session_type, sa.session_type
                            )
                            type_b = SESSION_TYPE_AR.get(
                                sb.session_type, sb.session_type
                            )
                            conflicts.append(
                                ClashConflict(
                                    day=sa.day,
                                    overlap_start=start_str,
                                    overlap_end=end_str,
                                    session_a=_session_to_ref(sa),
                                    session_b=_session_to_ref(sb),
                                    description_ar=(
                                        f"تعارض يوم {day_ar} ({start_str}–{end_str}) "
                                        f"بين {code_a} ({type_a}) و{code_b} ({type_b})."
                                    ),
                                )
                            )
        return conflicts

    def courses_conflict(
        self, program_id: str, code_a: str, code_b: str
    ) -> bool:
        """Return True if any session of code_a overlaps any session of code_b."""
        norm_a = normalize_course_code(code_a)
        norm_b = normalize_course_code(code_b)
        if not norm_a or not norm_b or norm_a == norm_b:
            return False
        sessions_a = self.repo.get_sessions(program_id, norm_a)
        sessions_b = self.repo.get_sessions(program_id, norm_b)
        if not sessions_a or not sessions_b:
            return False
        for sa in sessions_a:
            for sb in sessions_b:
                overlaps, _, _ = sessions_overlap(sa, sb)
                if overlaps:
                    return True
        return False

    def clashes_with_selection(
        self,
        program_id: str,
        candidate_code: str,
        selected_codes: Sequence[str],
    ) -> list[str]:
        """Return sorted unique selected course codes that clash with candidate_code."""
        cand = normalize_course_code(candidate_code)
        clashing: list[str] = []
        seen: set[str] = set()
        for raw in selected_codes:
            other = normalize_course_code(raw)
            if not other or other == cand or other in seen:
                continue
            if self.courses_conflict(program_id, cand, other):
                seen.add(other)
                clashing.append(other)
        return clashing

    def suggest_clash_free_electives(
        self,
        program_id: str,
        chosen_mandatory: Sequence[str],
        ranked_electives: Sequence[CourseEvaluation | tuple[str, float] | str],
        target_slots: int = 1,
        top_k: int = 3,
        require_scheduled: bool = False,
    ) -> list[list[str]]:
        """Backtracking branch-and-bound search returning top_k clash-free combinations."""
        pid = program_id.strip().lower()
        self.repo.get_program(pid)

        if target_slots <= 0 or top_k <= 0:
            return []

        mandatory_codes: list[str] = []
        mandatory_set: set[str] = set()
        for raw in chosen_mandatory:
            code = normalize_course_code(raw)
            if code and code not in mandatory_set:
                mandatory_set.add(code)
                mandatory_codes.append(code)

        # Extract (course_code, score) pairs while deduplicating and filtering mandatory clashes
        scored_candidates: list[tuple[str, float]] = []
        seen_candidates: set[str] = set()
        total = max(len(ranked_electives), 1)
        for idx, item in enumerate(ranked_electives):
            if isinstance(item, CourseEvaluation):
                code = normalize_course_code(item.course_code)
                score = (
                    item.scores.final_rank_score
                    if item.scores.final_rank_score > 0
                    else item.scores.track_fit
                )
            elif isinstance(item, tuple):
                code = normalize_course_code(item[0])
                score = float(item[1])
            else:
                code = normalize_course_code(item)
                score = float(total - idx)

            if not code or code in mandatory_set or code in seen_candidates:
                continue
            if require_scheduled and not self.repo.is_offered_in_schedule(pid, code):
                continue
            if self.clashes_with_selection(pid, code, mandatory_codes):
                continue
            seen_candidates.add(code)
            scored_candidates.append((code, score))

        if len(scored_candidates) < target_slots:
            return []

        # Sort descending by score so optimistic pruning yields true top-k combinations quickly
        scored_candidates.sort(key=lambda pair: pair[1], reverse=True)
        n = len(scored_candidates)

        # Precompute pairwise conflict lookup among candidates
        conflict_pairs: set[tuple[int, int]] = set()
        for i in range(n):
            for j in range(i + 1, n):
                if self.courses_conflict(
                    pid, scored_candidates[i][0], scored_candidates[j][0]
                ):
                    conflict_pairs.add((i, j))

        # Suffix upper bound for branch-and-bound pruning
        scores_only = [s for _, s in scored_candidates]
        best_solutions: list[tuple[float, list[str]]] = []

        def _min_kept_score() -> float:
            if len(best_solutions) < top_k:
                return float("-inf")
            return best_solutions[-1][0]

        def _backtrack(
            start_idx: int, picked_indices: list[int], running_score: float
        ) -> None:
            needed = target_slots - len(picked_indices)
            if needed == 0:
                combo = [scored_candidates[i][0] for i in picked_indices]
                best_solutions.append((running_score, combo))
                best_solutions.sort(key=lambda x: x[0], reverse=True)
                if len(best_solutions) > top_k:
                    best_solutions.pop()
                return

            if n - start_idx < needed:
                return

            # Optimistic upper bound: sum of next `needed` highest scores
            optimistic_bound = running_score + sum(
                scores_only[start_idx : start_idx + needed]
            )
            if optimistic_bound <= _min_kept_score():
                return

            for idx in range(start_idx, n - needed + 1):
                if any((p, idx) in conflict_pairs for p in picked_indices):
                    continue
                picked_indices.append(idx)
                _backtrack(
                    idx + 1, picked_indices, running_score + scores_only[idx]
                )
                picked_indices.pop()

        _backtrack(0, [], 0.0)
        return [combo for _, combo in best_solutions]
