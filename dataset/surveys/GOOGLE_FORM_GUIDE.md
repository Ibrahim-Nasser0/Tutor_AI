# دليل إنشاء استبيان Google Form لجمع تقييمات المواد والدكاترة (Seed Dataset)

> **الهدف**: تجميع تقييمات الطلاب الحاليين والخريجين في **Google Sheet** بطريقة منظمة وموحدة ليتم استيرادها عبر مراجعة الـ **Admin** إلى `courses_master.json` قبل تشغيل التطبيق على نطاق واسع.

---

## 1. الأسئلة المطلوبة داخل Google Form (بالترتيب)

استخدم خيارات Dropdown من ملف [form_dropdown_options_cs_stat_math.csv](file:///e:/StudySync%20Project/study_sync/dataset/surveys/form_dropdown_options_cs_stat_math.csv) لتجنب اختلاف تهجئة الأكواد وأسماء الدكاترة:

| # | نص السؤال في الفورم | نوع السؤال (Google Form) | القيم / الملاحظات | العمود المقابل في الـ CSV |
|---|---|---|---|---|
| 1 | **البرنامج / التخصص** | Multiple choice (مطلوب) | `cs` (علوم الحاسب)، `stat_cs` (إحصاء وعلوم حاسب)، `math` (رياضيات) | `program_id` |
| 2 | **المستوى الدراسي الحالي** | Dropdown (مطلوب) | `1`, `2`, `3`, `4`, `خريج` | `student_level` |
| 3 | **كود واسم المادة** | Dropdown (مطلوب) | انسخ قائمة المواد من العمودين `course_code` + `title_ar` في `form_dropdown_options_cs_stat_math.csv` | `course_code`, `course_title_ar` |
| 4 | **اسم دكتور المادة اللي درست معاه** | Dropdown / Short Answer (مطلوب) | يساعدنا نفصل تقييم المادة عن أسلوب الدكتور لو الدكتور اتغير بعدين | `doctor_name` |
| 5 | **نسبة صعوبة المادة نفسها (من 1 إلى 5)** | Linear scale (`1` إلى `5`) | `1 = سهلة جداً وخفيفة` ← → `5 = دسمة ومعقدة` | `course_difficulty_1_to_5` |
| 6 | **شدة تقييم وامتحانات الدكتور (من 1 إلى 5)** | Linear scale (`1` إلى `5`) | `1 = متعاون وبيراعي في الدرجات` ← → `5 = تصحيح شديد وامتحانات تقيلة` | `doctor_strictness_1_to_5` |
| 7 | **قد إيه المادة مناسبة للمّ الدرجات (GPA Ease)؟** | Linear scale (`1` إلى `5`) | `1 = صعب تجيب تقدير عالي` ← → `5 = بتلم درجات بسهولة` | `gpa_friendliness_1_to_5` |
| 8 | **طبيعة الشغل والمذاكرة في المادة** | Multiple choice | `memorization` (حفظ ونظري)، `math_proofs` (رياضة وإثباتات)، `coding_projects` (كود ومشاريع)، `balanced` (متوازن) | `workload_type` |
| 9 | **شكل الامتحانات الغالب** | Multiple choice | `mcq`، `essay_problems` (مسائل/مقالي)، `practical_project` (عملي/مشروع)، `mcq_and_problems` (مزيج) | `exam_style` |
| 10 | **أكتر تراك شغل المادة فادتك فيه (اختياري)** | Dropdown | أحد الـ 15 تراك (`ai_ml`, `backend`, `frontend`, `mobile`, `cybersecurity`, `data_science`, ...) | `recommended_track_slug` |
| 11 | **نصيحة مختصرة أو ملاحظات للي هيسجل المادة** | Paragraph (اختياري) | تُراجع من الـ **Admin** لمنع أي إساءة شخصية قبل الاعتماد | `notes` |

---

## 2. ربط الفورم بـ Google Sheet والتصدير

1. من داخل Google Form اضغط تبويب **Responses** ← اضغط أيقونة **Link to Sheets** لإنشاء Google Sheet مربوط تلقائياً.
2. دورياً (أو عند جمع كل دفعة تقييمات)، نزّل الشيت بصيغة **CSV (`File -> Download -> Comma Separated Values`)**.
3. استخدم أسماء الأعمدة الموحدة الموجودة في [student_rating_survey_template.csv](file:///e:/StudySync%20Project/study_sync/dataset/surveys/student_rating_survey_template.csv) واجعل عمود `moderation_status` يبدأ دائماً بـ **`pending_review`** حتى يراجعه الـ Admin ويحوّله إلى **`approved`**.
