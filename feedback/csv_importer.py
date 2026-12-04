"""Google Form / Sheet CSV ingestion into ModerationStore pending_review queue."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

from pydantic import BaseModel, Field

from engine.dataset_loader import DatasetRepository
from engine.schemas import normalize_course_code
from feedback.moderation_store import (
    DuplicateFeedbackError,
    FeedbackSubmission,
    FeedbackValidationError,
    ModerationStore,
)


class CsvImportReport(BaseModel):
    """Structured summary of a Google Sheet CSV import batch."""

    total_rows: int = 0
    inserted_pending: int = 0
    skipped_sample_ignore: int = 0
    skipped_duplicates: int = 0
    rejected_invalid: int = 0
    errors: list[str] = Field(default_factory=list)


def _compute_row_hash(payload: dict[str, str]) -> str:
    serialized = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


class CsvFeedbackImporter:
    """Validates and ingests student rating CSV exports into pending_review."""

    def __init__(
        self,
        store: ModerationStore,
        repo: DatasetRepository | None = None,
        default_term_id: str = "google_form_seed",
        default_checkpoint_phase: str = "finalExam",
    ) -> None:
        self.store = store
        self.repo = repo or store.repo
        self.default_term_id = default_term_id
        self.default_checkpoint_phase = default_checkpoint_phase

    def import_file(self, csv_path: Path | str) -> CsvImportReport:
        path = Path(csv_path)
        text = path.read_text(encoding="utf-8-sig")
        return self.import_csv_text(text)

    def import_csv_text(self, csv_text: str) -> CsvImportReport:
        report = CsvImportReport()
        cleaned_text = csv_text.lstrip("\ufeff")
        reader = csv.DictReader(io.StringIO(cleaned_text))

        for line_num, raw_row in enumerate(reader, start=2):
            report.total_rows += 1
            row = {
                (k.strip() if k else ""): (v.strip() if isinstance(v, str) else "")
                for k, v in raw_row.items()
            }

            raw_status = row.get("moderation_status", "").lower()
            if raw_status == "sample_ignore":
                report.skipped_sample_ignore += 1
                continue

            course_code = normalize_course_code(row.get("course_code", ""))
            doctor_name = row.get("doctor_name", "")
            term_id = row.get("term_id") or self.default_term_id
            checkpoint_phase = (
                row.get("checkpoint_phase") or self.default_checkpoint_phase
            )

            if not course_code or not doctor_name:
                report.rejected_invalid += 1
                report.errors.append(
                    f"Row {line_num}: missing required course_code or doctor_name."
                )
                continue

            try:
                difficulty = int(row.get("course_difficulty_1_to_5", ""))
                strictness = int(row.get("doctor_strictness_1_to_5", ""))
                gpa_ease = int(row.get("gpa_friendliness_1_to_5", ""))
            except ValueError:
                report.rejected_invalid += 1
                report.errors.append(
                    f"Row {line_num}: ratings must be integers in 1..5."
                )
                continue

            if not (1 <= difficulty <= 5 and 1 <= strictness <= 5 and 1 <= gpa_ease <= 5):
                report.rejected_invalid += 1
                report.errors.append(
                    f"Row {line_num}: rating values out of 1..5 bounds."
                )
                continue

            notes = row.get("notes") or row.get("one_line_advice") or ""
            track_slug = row.get("recommended_track_slug", "").lower() or None

            canonical_for_hash = {
                "student_id_hash": row.get("student_id_hash", ""),
                "course_code": course_code,
                "doctor_name": doctor_name,
                "term_id": term_id,
                "checkpoint_phase": checkpoint_phase,
                "difficulty": str(difficulty),
                "strictness": str(strictness),
                "gpa_ease": str(gpa_ease),
                "notes": notes,
            }
            row_hash = _compute_row_hash(canonical_for_hash)
            if self.store.has_row_hash(row_hash):
                report.skipped_duplicates += 1
                continue

            student_id_hash = row.get("student_id_hash") or f"csv_{row_hash[:16]}"

            try:
                submission = FeedbackSubmission(
                    student_id_hash=student_id_hash,
                    student_level=row.get("student_level") or None,
                    program_id=row.get("program_id") or None,
                    course_code=course_code,
                    doctor_name=doctor_name,
                    term_id=term_id,
                    checkpoint_phase=checkpoint_phase,
                    course_difficulty=difficulty,
                    doctor_strictness=strictness,
                    gpa_friendliness=gpa_ease,
                    workload_type=row.get("workload_type") or None,
                    exam_style=row.get("exam_style") or None,
                    recommended_track_slug=track_slug,
                    one_line_advice=notes or None,
                )
                # ModerationStore.submit_feedback always enforces moderation_status='pending_review'
                self.store.submit_feedback(
                    submission, source="csv_import", row_hash=row_hash
                )
                report.inserted_pending += 1
            except DuplicateFeedbackError:
                report.skipped_duplicates += 1
            except (FeedbackValidationError, ValueError) as exc:
                report.rejected_invalid += 1
                report.errors.append(f"Row {line_num}: {exc}")

        return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Import Google Form CSV feedback into StudySync pending_review queue."
    )
    parser.add_argument("csv_path", type=Path, help="Path to exported CSV file")
    parser.add_argument(
        "--term-id", default="google_form_seed", help="Default term_id if absent in CSV"
    )
    parser.add_argument(
        "--phase",
        default="finalExam",
        help="Default checkpoint_phase if absent in CSV",
    )
    args = parser.parse_args()

    repo = DatasetRepository()
    store = ModerationStore(repo=repo)
    importer = CsvFeedbackImporter(
        store=store,
        repo=repo,
        default_term_id=args.term_id,
        default_checkpoint_phase=args.phase,
    )
    report = importer.import_file(args.csv_path)
    print(report.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
