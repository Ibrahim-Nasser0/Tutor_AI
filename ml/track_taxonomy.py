"""Exact 15 StudySync canonical career track slugs, metadata, and lexicon loader."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from config.settings import SETTINGS

CANONICAL_TRACKS: tuple[str, ...] = (
    "mobile",
    "frontend",
    "backend",
    "fullstack",
    "game_dev",
    "embedded_iot",
    "ai_ml",
    "data_science",
    "data_engineering",
    "cybersecurity",
    "cloud_devops",
    "networking",
    "ui_ux",
    "qa_testing",
    "problem_solving",
)

CANONICAL_TRACK_SET: frozenset[str] = frozenset(CANONICAL_TRACKS)

TRACK_METADATA: dict[str, dict[str, Any]] = {
    "mobile": {
        "domain": "Mobile Development",
        "title_ar": "تطوير تطبيقات الموبايل",
        "seed_keywords": [
            "Flutter", "Dart", "Android", "Kotlin", "iOS", "Swift",
            "React Native", "Mobile App Development", "تطوير الموبايل",
        ],
    },
    "frontend": {
        "domain": "Frontend Web",
        "title_ar": "تطوير واجهات الويب",
        "seed_keywords": [
            "React", "Next.js", "Angular", "Vue", "TypeScript", "CSS", "HTML",
            "JavaScript", "Frontend", "تطوير الواجهات",
        ],
    },
    "backend": {
        "domain": "Backend & APIs",
        "title_ar": "تطوير الأنظمة الخلفية وواجهات البرمجة",
        "seed_keywords": [
            "Node.js", "FastAPI", "Django", ".NET", "REST", "Databases", "SQL",
            "APIs", "Backend", "Server-side", "قواعد البيانات",
        ],
    },
    "fullstack": {
        "domain": "Full-Stack Web",
        "title_ar": "تطوير الويب المتكامل",
        "seed_keywords": [
            "MERN", "Web Architecture", "Frontend", "Backend", "Full-Stack",
            "Next.js", "Web Application Development", "تطوير الويب المتكامل",
        ],
    },
    "game_dev": {
        "domain": "Game Development",
        "title_ar": "تطوير الألعاب والرسوميات",
        "seed_keywords": [
            "Unity", "Unreal", "C#", "OpenGL", "Computer Graphics", "Vectors",
            "3D Graphics", "Shaders", "Game Development", "الرسم بالحاسب",
        ],
    },
    "embedded_iot": {
        "domain": "Embedded & IoT",
        "title_ar": "الأنظمة المدمجة وإنترنت الأشياء",
        "seed_keywords": [
            "C/C++", "Computer Organization", "Architecture", "OS", "RTOS",
            "Embedded Systems", "Microcontroller", "IoT", "Arduino", "ESP32",
        ],
    },
    "ai_ml": {
        "domain": "AI & Machine Learning",
        "title_ar": "الذكاء الاصطناعي وتعلم الآلة",
        "seed_keywords": [
            "Machine Learning", "Neural Networks", "Deep Learning", "NLP",
            "Computer Vision", "PyTorch", "TensorFlow", "AI", "الشبكات العصبية",
        ],
    },
    "data_science": {
        "domain": "Data Science & Analytics",
        "title_ar": "علم وتحليل البيانات",
        "seed_keywords": [
            "Statistics", "Regression", "Probability", "Pandas", "NumPy",
            "Data Analysis", "Statistical Inference", "الإحصاء", "تحليل البيانات",
        ],
    },
    "data_engineering": {
        "domain": "Data Engineering",
        "title_ar": "هندسة البيانات",
        "seed_keywords": [
            "SQL", "Database Design", "ETL", "Warehousing", "Distributed Systems",
            "Spark", "Airflow", "Data Pipelines", "هندسة البيانات",
        ],
    },
    "cybersecurity": {
        "domain": "Cybersecurity",
        "title_ar": "الأمن السيبراني والتشفير",
        "seed_keywords": [
            "Cryptography", "Network Security", "OS", "Access Control",
            "Penetration Testing", "Security", "OWASP", "الأمن السيبراني", "التشفير",
        ],
    },
    "cloud_devops": {
        "domain": "Cloud & DevOps",
        "title_ar": "الحوسبة السحابية وDevOps",
        "seed_keywords": [
            "Operating Systems", "Distributed Systems", "Docker", "Queuing",
            "Kubernetes", "CI/CD", "AWS", "Cloud Computing", "نظم التشغيل",
        ],
    },
    "networking": {
        "domain": "Networking & Systems",
        "title_ar": "الشبكات والنظم",
        "seed_keywords": [
            "Computer Networks", "Routing", "Protocols", "Linux", "TCP/IP",
            "CCNA", "Network Administration", "شبكات الحاسب",
        ],
    },
    "ui_ux": {
        "domain": "UI/UX & Product Design",
        "title_ar": "تصميم واجهات وتجربة المستخدم",
        "seed_keywords": [
            "Systems Design", "Prototyping", "User Flows", "Graphics", "Figma",
            "UI/UX", "Wireframing", "Usability", "تصميم الواجهات",
        ],
    },
    "qa_testing": {
        "domain": "QA & Software Testing",
        "title_ar": "اختبار وضمان جودة البرمجيات",
        "seed_keywords": [
            "Software Engineering", "SDLC", "Verification", "Unit Testing",
            "QA", "Pytest", "Selenium", "Playwright", "هندسة البرمجيات",
        ],
    },
    "problem_solving": {
        "domain": "Algorithms & Competitive Prog.",
        "title_ar": "الخوارزميات وحل المشكلات",
        "seed_keywords": [
            "Data Structures", "Algorithms", "Discrete Math", "Complexity",
            "Graph Theory", "Dynamic Programming", "ICPC", "ECPC", "هياكل البيانات",
        ],
    },
}


def is_valid_track_slug(slug: str) -> bool:
    """Return True if slug matches one of StudySync's 15 canonical track identifiers."""
    return slug.strip().lower() in CANONICAL_TRACK_SET


def load_track_skill_lexicon(path: Path | None = None) -> dict[str, Any]:
    """Load bilingual EN/AR track skill lexicon from dataset/opportunities/track_skill_lexicon.json."""
    lexicon_path = path or (SETTINGS.opportunities_dataset_dir / "track_skill_lexicon.json")
    with lexicon_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)
