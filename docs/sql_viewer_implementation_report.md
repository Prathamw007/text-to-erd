# SQL Preview & Download Implementation Report

## 1. Summary

Added a light-first SQL DDL viewer ([frontend/src/components/SqlViewer.jsx](file:///Users/pratham/Desktop/Projects/text-to-erd/frontend/src/components/SqlViewer.jsx)) to the **SQL DDL** view in [frontend/src/App.jsx](file:///Users/pratham/Desktop/Projects/text-to-erd/frontend/src/App.jsx), reusing the exact `sql_ddl` returned by the backend `/api/generate-erd` endpoint (`to_sql_ddl` in [src/engine/serializers.py](file:///Users/pratham/Desktop/Projects/text-to-erd/src/engine/serializers.py)).

---

## 2. Files Inspected & Modified

### Inspected
- [frontend/src/App.jsx](file:///Users/pratham/Desktop/Projects/text-to-erd/frontend/src/App.jsx)
- [frontend/src/index.css](file:///Users/pratham/Desktop/Projects/text-to-erd/frontend/src/index.css)
- [frontend/src/api/erdApi.js](file:///Users/pratham/Desktop/Projects/text-to-erd/frontend/src/api/erdApi.js)
- [src/api/main.py](file:///Users/pratham/Desktop/Projects/text-to-erd/src/api/main.py)
- [src/engine/serializers.py](file:///Users/pratham/Desktop/Projects/text-to-erd/src/engine/serializers.py)

### Modified / Added
| File | Change |
|---|---|
| [frontend/src/components/SqlViewer.jsx](file:///Users/pratham/Desktop/Projects/text-to-erd/frontend/src/components/SqlViewer.jsx) | Added `SqlViewer` and `sanitizeSqlFilename`: light-first code panel with line numbers, lightweight SQL keyword/type/number highlighting, vertical/horizontal scroll (`max-h-[640px] overflow-auto`), **Copy SQL** with clipboard error handling, **Download .sql** using `Blob` + sanitized `<project>_schema.sql` filename, success/error status pill, and empty state when `sql_ddl` is empty. |
| [frontend/src/App.jsx](file:///Users/pratham/Desktop/Projects/text-to-erd/frontend/src/App.jsx) | Replaced the inline dark `<pre>` block in the `activeView === "sql"` view with `<SqlViewer sql={result.sql_ddl} projectName={...} />` deriving `projectName` from the matched example label or first table name. |
| [docs/sql_viewer_implementation_report.md](file:///Users/pratham/Desktop/Projects/text-to-erd/docs/sql_viewer_implementation_report.md) | This report. |

No backend files, model checkpoints, datasets, or schema-generation rules were modified.

---

## 3. SQL Correctness Check (University Example)

Verified against `POST http://localhost:8000/api/generate-erd` with:

> `"A university has multiple departments. Each department offers multiple courses. Students enroll in courses, and each student can enroll in multiple courses. Each course can have multiple students."`

Actual returned `sql_ddl`:

```sql
CREATE TABLE university (
    university_id INT PRIMARY KEY
);

CREATE TABLE department (
    department_id INT PRIMARY KEY,
    university_id INT NOT NULL,
    FOREIGN KEY (university_id) REFERENCES university(university_id) ON DELETE RESTRICT
);

CREATE TABLE course (
    course_id INT PRIMARY KEY,
    department_id INT NOT NULL,
    FOREIGN KEY (department_id) REFERENCES department(department_id) ON DELETE RESTRICT
);

CREATE TABLE student (
    student_id INT PRIMARY KEY
);

CREATE TABLE student_course (
    student_id INT NOT NULL,
    course_id INT NOT NULL,
    PRIMARY KEY (student_id, course_id),
    FOREIGN KEY (student_id) REFERENCES student(student_id) ON DELETE CASCADE,
    FOREIGN KEY (course_id) REFERENCES course(course_id) ON DELETE CASCADE
);
```

Verified properties:
- Creation order places parent entity tables before child/junction tables (`university` → `department` → `course` → `student` → `student_course`).
- Primary-key constraints on all 4 entity tables and composite `PRIMARY KEY (student_id, course_id)` on `student_course`.
- Compatible `INT` types between every referenced PK and FK (`department.university_id`, `course.department_id`, `student_course.student_id`, `student_course.course_id`).
- No redundant `student.course_id` foreign key.

---

## 4. Verification Results

- **Backend pytest suite (`.venv/bin/pytest -v`):** **`50 passed, 1 warning in 10.68s`** (`0` failed, `0` skipped).
- **Frontend production build (`npm --prefix frontend run build`):** **`vite build` succeeded in `2.71s`**.
- **Live FastAPI API verification:**
  - University prompt → HTTP `200` with exact DDL above (`university_schema.sql` in UI).
  - Hospital prompt → HTTP `200` returning Hospital DDL (`CREATE TABLE hospital`, `CREATE TABLE appointment`, etc., replacing University SQL).
- **Live Chrome browser verification (`http://localhost:5173/`):**
  - University prompt generated `5` tables (`university`, `department`, `course`, `student`, `student_course`) with no `student.course_id` FK.
  - **SQL DDL** tab displayed `university_schema.sql` (`27` lines), light-first styling with line numbers and keyword/type highlighting.
  - **Copy SQL** showed `"Copied SQL to clipboard"`; **Download .sql** showed `"Downloaded university_schema.sql"`.
  - Switching to **Hospital** and re-generating replaced the SQL cleanly with `hospital_schema.sql` (`32` lines) for `hospital`, `doctor`, `medical_department`, `patient`, and `appointment`.
  - `0` console errors, `0` failed network requests, and no visual issues observed.
