"""In-memory loader and indexer for cleaned canonical dataset JSON files."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from config.settings import SETTINGS
from engine.schemas import (
    CourseRecord,
    ExamRule,
    FaqItem,
    ProgramPlan,
    ProgramPlanEntry,
    ScheduleSession,
    normalize_course_code,
)


class UnknownProgramError(KeyError):
    """Raised when a requested academic program_id is not present in program_plans.json."""


class DatasetRepository:
    """Loads and indexes dataset/canonical/*.json once at startup."""

    def __init__(self, dataset_dir: Path | None = None) -> None:
        self.dataset_dir = Path(dataset_dir or SETTINGS.dataset_dir)

        self.bylaw_rules: dict[str, Any] = self._load_json("bylaw_rules.json")
        exams_doc = self._load_json("exam_rules.json")
        faqs_doc = self._load_json("faq_regulations.json")
        self.opportunities_seed: dict[str, Any] = self._load_json(
            "opportunities_seed.json"
        )
        master_doc = self._load_json("courses_master.json")
        plans_doc = self._load_json("program_plans.json")
        sched_doc = self._load_json("term_schedules_s2_2026.json")

        self.exam_rules: list[ExamRule] = [
            ExamRule.model_validate(item) for item in exams_doc.get("rules", [])
        ]
        self.faqs: list[FaqItem] = [
            FaqItem.model_validate(item) for item in faqs_doc.get("faqs", [])
        ]

        # Index courses by normalized code
        self.courses_by_code: dict[str, CourseRecord] = {}
        for raw_course in master_doc.get("courses", []):
            course = CourseRecord.model_validate(raw_course)
            self.courses_by_code[course.course_code] = course

        # Index program plans, preserving multiple entries per course_code (e.g., MT313 in cs)
        self.total_graduation_credits: int = int(
            plans_doc.get(
                "total_graduation_credits",
                self.bylaw_rules.get("graduation", {}).get(
                    "total_required_credits", 146
                ),
            )
        )
        self.programs_by_id: dict[str, ProgramPlan] = {}
        self.plan_by_program: dict[str, dict[str, ProgramPlanEntry]] = {}
        self.plan_entries_by_program: dict[str, dict[str, list[ProgramPlanEntry]]] = {}

        for raw_prog in plans_doc.get("programs", []):
            plan = ProgramPlan.model_validate(raw_prog)
            self.programs_by_id[plan.program_id] = plan
            by_code_list: dict[str, list[ProgramPlanEntry]] = defaultdict(list)
            primary_by_code: dict[str, ProgramPlanEntry] = {}
            for entry in plan.entries:
                by_code_list[entry.course_code].append(entry)
                primary_by_code.setdefault(entry.course_code, entry)
            self.plan_entries_by_program[plan.program_id] = dict(by_code_list)
            self.plan_by_program[plan.program_id] = primary_by_code

        # Index S2 schedule sessions by (program_id, course_code); keep course_code=None separate
        self.schedule_term_id: str = sched_doc.get("term_id", "")
        self.daily_activity_break: dict[str, str] = sched_doc.get(
            "daily_activity_break", {}
        )
        self.all_sessions: list[ScheduleSession] = []
        self.sessions_by_program_course: dict[str, dict[str, list[ScheduleSession]]] = (
            defaultdict(lambda: defaultdict(list))
        )
        self.unassigned_sessions_by_program: dict[str, list[ScheduleSession]] = (
            defaultdict(list)
        )

        for raw_session in sched_doc.get("sessions", []):
            session = ScheduleSession.model_validate(raw_session)
            self.all_sessions.append(session)
            if session.course_code is None:
                self.unassigned_sessions_by_program[session.program_id].append(session)
            else:
                self.sessions_by_program_course[session.program_id][
                    session.course_code
                ].append(session)

    def _load_json(self, filename: str) -> dict[str, Any]:
        path = self.dataset_dir / filename
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)

    @staticmethod
    def normalize_code(code: str) -> str:
        return normalize_course_code(code)

    def list_program_ids(self) -> list[str]:
        return list(self.programs_by_id.keys())

    def get_program(self, program_id: str) -> ProgramPlan:
        pid = program_id.strip().lower()
        if pid not in self.programs_by_id:
            raise UnknownProgramError(f"Unknown program_id: '{program_id}'")
        return self.programs_by_id[pid]

    def get_course(self, course_code: str) -> CourseRecord | None:
        return self.courses_by_code.get(normalize_course_code(course_code))

    def get_plan_entries(
        self, program_id: str, course_code: str
    ) -> list[ProgramPlanEntry]:
        pid = program_id.strip().lower()
        self.get_program(pid)
        code = normalize_course_code(course_code)
        return self.plan_entries_by_program.get(pid, {}).get(code, [])

    def get_sessions(self, program_id: str, course_code: str) -> list[ScheduleSession]:
        pid = program_id.strip().lower()
        code = normalize_course_code(course_code)
        return list(self.sessions_by_program_course.get(pid, {}).get(code, []))

    def is_offered_in_schedule(self, program_id: str, course_code: str) -> bool:
        return bool(self.get_sessions(program_id, course_code))

    def get_active_doctors(self, program_id: str, course_code: str) -> list[str]:
        """Return deduplicated instructors currently teaching the course in S2 2026."""
        doctors: list[str] = []
        seen: set[str] = set()
        for session in self.get_sessions(program_id, course_code):
            if session.instructor:
                # Split combined names like "د. أحمد أبو المجد - د. هويدا إبراهيم"
                for part in session.instructor.split(" - "):
                    cleaned = part.strip()
                    if cleaned and cleaned not in seen:
                        seen.add(cleaned)
                        doctors.append(cleaned)
        course = self.get_course(course_code)
        if course:
            for doc in course.doctors_observed_s2_2026:
                cleaned = doc.strip()
                if cleaned and cleaned not in seen:
                    seen.add(cleaned)
                    doctors.append(cleaned)
        return doctors
