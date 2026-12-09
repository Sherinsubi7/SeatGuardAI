from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Literal
from datetime import datetime, timezone
import csv
import io
import re
import sqlite3
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

from sklearn.ensemble import IsolationForest


app = FastAPI(
    title="SeatGuard AI",
    description="Student Admission Compliance and Risk Analysis System",
    version="1.6.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent
DATABASE_PATH = BASE_DIR / "seatguard_reviews.db"

NEAR_CAPACITY_THRESHOLD = 80

REQUIRED_COLUMNS = [
    "student_name",
    "apaar_id",
    "institution_id",
    "program",
    "approved_intake",
    "permitted_supernumerary",
]

REVIEW_STATUSES = [
    "Pending Review",
    "Verified",
    "Needs Correction",
]


# ---------------------------------------------------------
# REQUEST MODELS
# ---------------------------------------------------------

class ReviewUpdate(BaseModel):
    status: Literal[
        "Pending Review",
        "Verified",
        "Needs Correction",
    ]


class AIExplanationRequest(BaseModel):
    record_type: Literal["student", "program"]

    alerts: list[str] = Field(default_factory=list)

    risk_score: int | None = None
    risk_level: str | None = None

    ml_anomaly: bool = False
    ml_anomaly_reason: str | None = None

    capacity_status: str | None = None
    capacity_utilization_percent: float | None = None
    capacity_warning: str | None = None


# ---------------------------------------------------------
# DATABASE
# ---------------------------------------------------------

def get_connection():
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database():
    with get_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS admission_reviews (
                record_key TEXT PRIMARY KEY,
                review_status TEXT NOT NULL DEFAULT 'Pending Review',
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS review_audit_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                record_key TEXT NOT NULL,
                previous_status TEXT NOT NULL,
                new_status TEXT NOT NULL,
                changed_at TEXT NOT NULL
            )
        """)


initialize_database()


# ---------------------------------------------------------
# RECORD KEY AND REVIEW STATUS
# ---------------------------------------------------------

def create_record_key(student):
    key_data = "|".join([
        student.get("student_name", "").strip().lower(),
        student.get("apaar_id", "").strip(),
        student.get("institution_id", "").strip().lower(),
        student.get("program", "").strip().lower(),
    ])

    return hashlib.sha256(
        key_data.encode("utf-8")
    ).hexdigest()


def get_review_status(record_key):
    with get_connection() as connection:
        result = connection.execute(
            """
            SELECT review_status
            FROM admission_reviews
            WHERE record_key = ?
            """,
            (record_key,),
        ).fetchone()

    if result:
        return result["review_status"]

    return "Pending Review"


# ---------------------------------------------------------
# VALIDATION HELPERS
# ---------------------------------------------------------

def is_valid_apaar(apaar_id):
    # Format check only; not official APAAR verification.
    return bool(re.fullmatch(r"\d{12}", apaar_id or ""))


def parse_non_negative_integer(value):
    try:
        number = int(value)

        if number < 0:
            return None

        if str(number) != str(value).strip():
            return None

        return number

    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------
# RISK SCORE
# ---------------------------------------------------------

def calculate_risk(student_alerts):
    score = 0

    if "Possible cross-institution duplicate APAAR ID" in student_alerts:
        score += 60
    elif "Duplicate APAAR ID" in student_alerts:
        score += 40

    if "Invalid APAAR ID format" in student_alerts:
        score += 25

    if "Missing student name" in student_alerts:
        score += 10

    score = min(score, 100)

    if score >= 60:
        level = "High"
    elif score >= 30:
        level = "Medium"
    else:
        level = "Low"

    return score, level


# ---------------------------------------------------------
# EXPLAINABLE ALERTS
# ---------------------------------------------------------

STUDENT_ALERT_EXPLANATIONS = {
    "Missing student name": {
        "explanation": (
            "The student_name field is empty in this CSV record."
        ),
        "suggested_check": (
            "Check the student's name in the source record "
            "and enter it in the student_name column."
        ),
    },
    "Invalid APAAR ID format": {
        "explanation": (
            "The APAAR ID does not contain exactly 12 digits "
            "according to this prototype's format check."
        ),
        "suggested_check": (
            "Check the ID against the authorized source record. "
            "This system checks format only, not official validity."
        ),
    },
    "Duplicate APAAR ID": {
        "explanation": (
            "The same 12-digit APAAR ID appears more than once "
            "in the uploaded CSV."
        ),
        "suggested_check": (
            "Check whether the repeated records represent the "
            "same student or an intentional duplicate entry."
        ),
    },
    "Possible cross-institution duplicate APAAR ID": {
        "explanation": (
            "The same formatted APAAR ID appears with more than "
            "one institution ID in the uploaded CSV."
        ),
        "suggested_check": (
            "Confirm the student's institution and admission "
            "records with an authorized source before making changes."
        ),
    },
    "Invalid approved intake": {
        "explanation": (
            "The approved_intake value is not a valid "
            "non-negative whole number."
        ),
        "suggested_check": (
            "Check the approved intake value and enter a "
            "non-negative whole number in the CSV."
        ),
    },
    "Invalid permitted supernumerary seats": {
        "explanation": (
            "The permitted_supernumerary value is not a valid "
            "non-negative whole number."
        ),
        "suggested_check": (
            "Check the permitted supernumerary seat value and "
            "enter a non-negative whole number in the CSV."
        ),
    },
}


PROGRAM_ALERT_EXPLANATIONS = {
    "Inconsistent approved intake values in program records": {
        "explanation": (
            "Student rows for this institution and program contain "
            "different approved_intake values."
        ),
        "suggested_check": (
            "Compare the intake values with the authorized program "
            "approval record and correct inconsistent CSV entries."
        ),
    },
    "Inconsistent permitted supernumerary values in program records": {
        "explanation": (
            "Student rows for this institution and program contain "
            "different permitted_supernumerary values."
        ),
        "suggested_check": (
            "Check the permitted supernumerary values against the "
            "authorized source and make the program records consistent."
        ),
    },
    "Admissions exceed total permitted seats": {
        "explanation": (
            "The number of student records in this program is greater "
            "than approved intake plus permitted supernumerary seats."
        ),
        "suggested_check": (
            "Check the enrolment count and seat values against the "
            "authorized admission records."
        ),
    },
}


def explain_alerts(alerts, explanation_map):
    explanations = []

    for alert in alerts:
        details = explanation_map.get(
            alert,
            {
                "explanation": (
                    "This alert was generated by a validation rule "
                    "in the current SeatGuard AI prototype."
                ),
                "suggested_check": (
                    "Review the related CSV fields and confirm them "
                    "against an authorized source."
                ),
            },
        )

        explanations.append({
            "alert": alert,
            "explanation": details["explanation"],
            "suggested_check": details["suggested_check"],
        })

    return explanations


# ---------------------------------------------------------
# SEAT CAPACITY
# ---------------------------------------------------------

def calculate_capacity(total_permitted_seats, actual_enrolment):
    remaining_seats = max(
        0,
        total_permitted_seats - actual_enrolment
    )

    excess_admissions = max(
        0,
        actual_enrolment - total_permitted_seats
    )

    if total_permitted_seats > 0:
        utilization = round(
            actual_enrolment / total_permitted_seats * 100,
            2
        )
    else:
        utilization = 0.0

    if excess_admissions > 0:
        capacity_status = "Over Capacity"
        capacity_warning = (
            f"{excess_admissions} admission(s) exceed "
            "the total permitted seats."
        )
        capacity_explanation = (
            "The enrolment count is higher than the total permitted "
            "seats calculated from the uploaded values."
        )
        capacity_suggested_check = (
            "Check enrolment, approved intake, and permitted "
            "supernumerary values against authorized records."
        )

    elif total_permitted_seats == 0:
        capacity_status = "At Capacity"
        capacity_warning = "No permitted seats are available."
        capacity_explanation = (
            "The calculated total permitted seat count is zero."
        )
        capacity_suggested_check = (
            "Confirm the intake and permitted supernumerary values "
            "with the authorized program approval record."
        )

    elif actual_enrolment >= total_permitted_seats:
        capacity_status = "At Capacity"
        capacity_warning = "All permitted seats are occupied."
        capacity_explanation = (
            "The enrolment count has reached the calculated "
            "total permitted seats."
        )
        capacity_suggested_check = (
            "Check whether the enrolment count and permitted "
            "seat values are accurate."
        )

    elif utilization >= NEAR_CAPACITY_THRESHOLD:
        capacity_status = "Near Capacity"
        capacity_warning = (
            f"Capacity is at {utilization}% "
            "of permitted seats."
        )
        capacity_explanation = (
            f"Capacity utilization is at or above the prototype "
            f"warning threshold of {NEAR_CAPACITY_THRESHOLD}%."
        )
        capacity_suggested_check = (
            "Review the remaining seats before recording additional "
            "admissions. This threshold is a dashboard setting."
        )

    else:
        capacity_status = "Available"
        capacity_warning = (
            f"{remaining_seats} permitted seat(s) remain."
        )
        capacity_explanation = (
            "The enrolment count is below the calculated "
            "total permitted seats."
        )
        capacity_suggested_check = (
            "Continue checking enrolment against authorized "
            "program seat records."
        )

    return {
        "remaining_seats": remaining_seats,
        "capacity_utilization_percent": utilization,
        "capacity_status": capacity_status,
        "capacity_warning": capacity_warning,
        "capacity_explanation": capacity_explanation,
        "capacity_suggested_check": capacity_suggested_check,
    }


# ---------------------------------------------------------
# MACHINE LEARNING ANOMALY DETECTION
# ---------------------------------------------------------

def run_isolation_forest(program_reports):
    minimum_programs = 5

    result = {
        "model": "Isolation Forest",
        "status": "insufficient_data",
        "message": (
            "At least 5 program groups are required "
            "for this prototype's anomaly analysis."
        ),
        "programs_analyzed": len(program_reports),
        "anomalous_programs": 0,
    }

    for program in program_reports:
        program["ml_anomaly"] = False
        program["ml_anomaly_score"] = None
        program["ml_anomaly_reason"] = None

    if len(program_reports) < minimum_programs:
        return result

    features = []

    for program in program_reports:
        permitted = program["total_permitted_seats"]
        enrolment = program["actual_enrolment"]

        utilization = (
            enrolment / permitted
            if permitted > 0
            else 0
        )

        features.append([
            program["approved_intake"],
            program["permitted_supernumerary"],
            permitted,
            enrolment,
            utilization,
            program["excess_admissions"],
        ])

    try:
        model = IsolationForest(
            n_estimators=100,
            contamination="auto",
            random_state=42,
        )

        predictions = model.fit_predict(features)
        raw_scores = model.score_samples(features)

        anomalous_count = 0

        for index, program in enumerate(program_reports):
            is_anomaly = int(predictions[index]) == -1

            anomaly_score = round(
                float(-raw_scores[index]),
                4
            )

            program["ml_anomaly"] = is_anomaly
            program["ml_anomaly_score"] = anomaly_score

            if is_anomaly:
                anomalous_count += 1
                program["ml_anomaly_reason"] = (
                    "Admission pattern differs from other "
                    "programs in this uploaded CSV."
                )

        result = {
            "model": "Isolation Forest",
            "status": "completed",
            "message": (
                "Anomalies are unusual patterns for human review. "
                "They do not prove an admission violation."
            ),
            "programs_analyzed": len(program_reports),
            "anomalous_programs": anomalous_count,
        }

    except Exception:
        result = {
            "model": "Isolation Forest",
            "status": "error",
            "message": "ML anomaly analysis could not be completed.",
            "programs_analyzed": len(program_reports),
            "anomalous_programs": 0,
        }

    return result


# ---------------------------------------------------------
# BASIC ENDPOINTS
# ---------------------------------------------------------

@app.get("/")
def home():
    return {
        "project": "SeatGuard AI",
        "message": "Student Admission Compliance System",
        "status": "running",
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


# ---------------------------------------------------------
# REVIEW STATUS + AUDIT HISTORY RECORDING
# ---------------------------------------------------------

@app.put("/review/{record_key}")
def update_review(record_key: str, review: ReviewUpdate):
    if not re.fullmatch(r"[a-f0-9]{64}", record_key):
        raise HTTPException(
            status_code=400,
            detail="Invalid student record reference."
        )

    changed_at = datetime.now(timezone.utc).isoformat()

    with get_connection() as connection:
        existing = connection.execute(
            """
            SELECT review_status
            FROM admission_reviews
            WHERE record_key = ?
            """,
            (record_key,),
        ).fetchone()

        previous_status = (
            existing["review_status"]
            if existing
            else "Pending Review"
        )

        connection.execute(
            """
            INSERT INTO admission_reviews (
                record_key,
                review_status,
                updated_at
            )
            VALUES (?, ?, ?)
            ON CONFLICT(record_key)
            DO UPDATE SET
                review_status = excluded.review_status,
                updated_at = excluded.updated_at
            """,
            (
                record_key,
                review.status,
                changed_at,
            ),
        )

        if previous_status != review.status:
            connection.execute(
                """
                INSERT INTO review_audit_history (
                    record_key,
                    previous_status,
                    new_status,
                    changed_at
                )
                VALUES (?, ?, ?, ?)
                """,
                (
                    record_key,
                    previous_status,
                    review.status,
                    changed_at,
                ),
            )

    return {
        "message": "Review status saved successfully.",
        "record_key": record_key,
        "previous_status": previous_status,
        "review_status": review.status,
        "changed_at": changed_at,
    }


# ---------------------------------------------------------
# AUDIT HISTORY API
# ---------------------------------------------------------

@app.get("/audit-history")
def get_audit_history(
    record_key: str = None,
    limit: int = 100,
):
    if limit < 1 or limit > 500:
        raise HTTPException(
            status_code=400,
            detail="Limit must be between 1 and 500."
        )

    if record_key is not None:
        if not re.fullmatch(r"[a-f0-9]{64}", record_key):
            raise HTTPException(
                status_code=400,
                detail="Invalid student record reference."
            )

    with get_connection() as connection:
        if record_key:
            rows = connection.execute(
                """
                SELECT
                    id,
                    record_key,
                    previous_status,
                    new_status,
                    changed_at
                FROM review_audit_history
                WHERE record_key = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (record_key, limit),
            ).fetchall()
        else:
            rows = connection.execute(
                """
                SELECT
                    id,
                    record_key,
                    previous_status,
                    new_status,
                    changed_at
                FROM review_audit_history
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

    history = [
        dict(row)
        for row in rows
    ]

    return {
        "total_records": len(history),
        "history": history,
    }


# ---------------------------------------------------------
# VALIDATE STUDENTS
# ---------------------------------------------------------

@app.post("/validate-students")
async def validate_students(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a CSV file."
        )

    content = await file.read()

    try:
        decoded_content = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise HTTPException(
            status_code=400,
            detail="The CSV file must use UTF-8 encoding."
        )

    reader = csv.DictReader(
        io.StringIO(decoded_content)
    )

    if not reader.fieldnames:
        raise HTTPException(
            status_code=400,
            detail="The CSV file is empty or has no header row."
        )

    reader.fieldnames = [
        name.strip() if name else ""
        for name in reader.fieldnames
    ]

    missing_columns = [
        column for column in REQUIRED_COLUMNS
        if column not in reader.fieldnames
    ]

    if missing_columns:
        raise HTTPException(
            status_code=400,
            detail={
                "message": "Required columns are missing.",
                "missing_columns": missing_columns,
                "required_columns": REQUIRED_COLUMNS,
            }
        )

    raw_records = []

    for row in reader:
        cleaned_row = {}

        for key, value in row.items():
            if key:
                cleaned_row[key.strip()] = (
                    value or ""
                ).strip()

        if not any(cleaned_row.values()):
            continue

        raw_records.append(cleaned_row)

    if not raw_records:
        raise HTTPException(
            status_code=400,
            detail="The CSV file contains no student records."
        )

    apaar_counts = Counter(
        row["apaar_id"]
        for row in raw_records
        if is_valid_apaar(row.get("apaar_id", ""))
    )

    apaar_institutions = defaultdict(set)

    for row in raw_records:
        apaar_id = row.get("apaar_id", "")

        if is_valid_apaar(apaar_id):
            institution_id = row.get("institution_id", "")

            if institution_id:
                apaar_institutions[apaar_id].add(
                    institution_id
                )

    cross_institution_ids = {
        apaar_id
        for apaar_id, institutions
        in apaar_institutions.items()
        if len(institutions) > 1
    }

    student_records = []
    program_groups = defaultdict(list)

    for row in raw_records:
        student_name = row.get("student_name", "")
        apaar_id = row.get("apaar_id", "")
        institution_id = row.get("institution_id", "")
        program = row.get("program", "")

        approved_intake_text = row.get(
            "approved_intake", ""
        )

        supernumerary_text = row.get(
            "permitted_supernumerary", ""
        )

        alerts = []

        if not student_name:
            alerts.append("Missing student name")

        if not is_valid_apaar(apaar_id):
            alerts.append("Invalid APAAR ID format")

        if (
            is_valid_apaar(apaar_id)
            and apaar_counts[apaar_id] > 1
        ):
            alerts.append("Duplicate APAAR ID")

        if apaar_id in cross_institution_ids:
            alerts.append(
                "Possible cross-institution duplicate APAAR ID"
            )

        approved_intake = parse_non_negative_integer(
            approved_intake_text
        )

        permitted_supernumerary = (
            parse_non_negative_integer(
                supernumerary_text
            )
        )

        if approved_intake is None:
            alerts.append("Invalid approved intake")

        if permitted_supernumerary is None:
            alerts.append(
                "Invalid permitted supernumerary seats"
            )

        if (
            institution_id
            and program
            and approved_intake is not None
            and permitted_supernumerary is not None
        ):
            group_key = (institution_id, program)

            program_groups[group_key].append({
                "approved_intake": approved_intake,
                "permitted_supernumerary":
                    permitted_supernumerary,
            })

        risk_score, risk_level = calculate_risk(alerts)

        student_status = (
            "Flagged" if alerts else "Valid"
        )

        record_key = create_record_key(row)
        review_status = get_review_status(record_key)

        student_records.append({
            "record_key": record_key,
            "student_name": student_name,
            "apaar_id": apaar_id,
            "institution_id": institution_id,
            "program": program,
            "student_alerts": alerts,
            "student_alert_explanations": explain_alerts(
                alerts,
                STUDENT_ALERT_EXPLANATIONS
            ),
            "student_status": student_status,
            "risk_score": risk_score,
            "risk_level": risk_level,
            "review_status": review_status,
        })

    program_reports = []

    for (institution_id, program), records in (
        program_groups.items()
    ):
        alerts = []

        approved_values = {
            record["approved_intake"]
            for record in records
        }

        supernumerary_values = {
            record["permitted_supernumerary"]
            for record in records
        }

        if len(approved_values) > 1:
            alerts.append(
                "Inconsistent approved intake values "
                "in program records"
            )

        if len(supernumerary_values) > 1:
            alerts.append(
                "Inconsistent permitted supernumerary "
                "values in program records"
            )

        approved_intake = max(approved_values)

        permitted_supernumerary = max(
            supernumerary_values
        )

        total_permitted_seats = (
            approved_intake
            + permitted_supernumerary
        )

        actual_enrolment = len(records)

        excess_admissions = max(
            0,
            actual_enrolment
            - total_permitted_seats
        )

        if excess_admissions > 0:
            alerts.append(
                "Admissions exceed total permitted seats"
            )

        compliance_status = (
            "Review Required" if alerts
            else "Compliant"
        )

        capacity_data = calculate_capacity(
            total_permitted_seats,
            actual_enrolment,
        )

        program_reports.append({
            "institution_id": institution_id,
            "program": program,
            "approved_intake": approved_intake,
            "permitted_supernumerary":
                permitted_supernumerary,
            "total_permitted_seats":
                total_permitted_seats,
            "actual_enrolment": actual_enrolment,
            "excess_admissions": excess_admissions,
            "compliance_status": compliance_status,
            "alerts": alerts,
            "program_alert_explanations": explain_alerts(
                alerts,
                PROGRAM_ALERT_EXPLANATIONS
            ),
            **capacity_data,
        })

    ml_model_result = run_isolation_forest(
        program_reports
    )

    program_anomaly_lookup = {
        (
            program["institution_id"],
            program["program"],
        ): program
        for program in program_reports
    }

    anomalous_students = 0

    for student in student_records:
        group_key = (
            student["institution_id"],
            student["program"],
        )

        program_result = program_anomaly_lookup.get(
            group_key
        )

        if program_result:
            student["ml_anomaly"] = (
                program_result["ml_anomaly"]
            )

            student["ml_anomaly_score"] = (
                program_result["ml_anomaly_score"]
            )

            student["ml_anomaly_reason"] = (
                program_result["ml_anomaly_reason"]
            )

            if student["ml_anomaly"]:
                anomalous_students += 1

        else:
            student["ml_anomaly"] = False
            student["ml_anomaly_score"] = None
            student["ml_anomaly_reason"] = None

    total_records = len(student_records)

    valid_records = sum(
        1 for record in student_records
        if record["student_status"] == "Valid"
    )

    flagged_records = total_records - valid_records

    high_risk_records = sum(
        1 for record in student_records
        if record["risk_level"] == "High"
    )

    medium_risk_records = sum(
        1 for record in student_records
        if record["risk_level"] == "Medium"
    )

    low_risk_records = sum(
        1 for record in student_records
        if record["risk_level"] == "Low"
    )

    cross_institution_duplicate_records = sum(
        1 for record in student_records
        if (
            "Possible cross-institution duplicate APAAR ID"
            in record["student_alerts"]
        )
    )

    programs_requiring_review = sum(
        1 for report in program_reports
        if report["compliance_status"] == "Review Required"
    )

    near_capacity_programs = sum(
        1 for report in program_reports
        if report["capacity_status"] == "Near Capacity"
    )

    at_capacity_programs = sum(
        1 for report in program_reports
        if report["capacity_status"] == "At Capacity"
    )

    over_capacity_programs = sum(
        1 for report in program_reports
        if report["capacity_status"] == "Over Capacity"
    )

    summary = {
        "total_records": total_records,
        "valid_records": valid_records,
        "flagged_records": flagged_records,
        "cross_institution_duplicate_records":
            cross_institution_duplicate_records,
        "total_programs": len(program_reports),
        "programs_requiring_review":
            programs_requiring_review,
        "high_risk_records": high_risk_records,
        "medium_risk_records": medium_risk_records,
        "low_risk_records": low_risk_records,
        "ml_anomalous_programs":
            ml_model_result["anomalous_programs"],
        "ml_anomalous_students":
            anomalous_students,
        "near_capacity_programs": near_capacity_programs,
        "at_capacity_programs": at_capacity_programs,
        "over_capacity_programs": over_capacity_programs,
    }

    return {
        "summary": summary,
        "student_records": student_records,
        "program_reports": program_reports,
        "ml_model": ml_model_result,
    }


# ---------------------------------------------------------
# FIX AND RECHECK
# ---------------------------------------------------------

def read_recheck_csv(file_content, filename):
    if not filename or not filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail=f"{filename}: Please upload a CSV file."
        )

    try:
        decoded = file_content.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise HTTPException(
            status_code=400,
            detail=f"{filename}: CSV must use UTF-8 encoding."
        )

    reader = csv.DictReader(io.StringIO(decoded))

    if not reader.fieldnames:
        raise HTTPException(
            status_code=400,
            detail=f"{filename}: CSV has no header row."
        )

    reader.fieldnames = [
        column.strip() if column else ""
        for column in reader.fieldnames
    ]

    missing_columns = [
        column for column in REQUIRED_COLUMNS
        if column not in reader.fieldnames
    ]

    if missing_columns:
        raise HTTPException(
            status_code=400,
            detail={
                "filename": filename,
                "message": "Required columns are missing.",
                "missing_columns": missing_columns,
            }
        )

    records = []

    for row in reader:
        cleaned = {}

        for key, value in row.items():
            if key:
                cleaned[key.strip()] = (value or "").strip()

        if any(cleaned.values()):
            records.append(cleaned)

    if not records:
        raise HTTPException(
            status_code=400,
            detail=f"{filename}: No student records found."
        )

    return records


def get_recheck_alerts(records):
    alerts_by_row = {}

    apaar_counts = Counter(
        row.get("apaar_id", "")
        for row in records
        if is_valid_apaar(row.get("apaar_id", ""))
    )

    apaar_institutions = defaultdict(set)

    for row in records:
        apaar_id = row.get("apaar_id", "")

        if is_valid_apaar(apaar_id):
            institution_id = row.get("institution_id", "")

            if institution_id:
                apaar_institutions[apaar_id].add(institution_id)

    cross_institution_ids = {
        apaar_id
        for apaar_id, institutions in apaar_institutions.items()
        if len(institutions) > 1
    }

    for index, row in enumerate(records, start=1):
        alerts = []

        student_name = row.get("student_name", "")
        apaar_id = row.get("apaar_id", "")

        if not student_name:
            alerts.append("Missing student name")

        if not is_valid_apaar(apaar_id):
            alerts.append("Invalid APAAR ID format")

        if (
            is_valid_apaar(apaar_id)
            and apaar_counts[apaar_id] > 1
        ):
            alerts.append("Duplicate APAAR ID")

        if apaar_id in cross_institution_ids:
            alerts.append(
                "Possible cross-institution duplicate APAAR ID"
            )

        if parse_non_negative_integer(
            row.get("approved_intake", "")
        ) is None:
            alerts.append("Invalid approved intake")

        if parse_non_negative_integer(
            row.get("permitted_supernumerary", "")
        ) is None:
            alerts.append(
                "Invalid permitted supernumerary seats"
            )

        alerts_by_row[index] = alerts

    return alerts_by_row


@app.post("/fix-and-recheck")
async def fix_and_recheck(
    original_file: UploadFile = File(...),
    corrected_file: UploadFile = File(...),
):
    original_content = await original_file.read()
    corrected_content = await corrected_file.read()

    original_records = read_recheck_csv(
        original_content,
        original_file.filename or "original.csv",
    )

    corrected_records = read_recheck_csv(
        corrected_content,
        corrected_file.filename or "corrected.csv",
    )

    if len(original_records) != len(corrected_records):
        raise HTTPException(
            status_code=400,
            detail={
                "message": (
                    "The original and corrected CSV files must "
                    "contain the same number of student rows."
                ),
                "original_rows": len(original_records),
                "corrected_rows": len(corrected_records),
                "instruction": (
                    "Keep all original student rows in the corrected "
                    "file and preserve their row order."
                ),
            }
        )

    original_alerts = get_recheck_alerts(original_records)
    corrected_alerts = get_recheck_alerts(corrected_records)

    resolved_issues = []
    remaining_issues = []
    new_issues = []

    for row_number in range(1, len(original_records) + 1):
        old_alerts = set(original_alerts[row_number])
        new_alerts = set(corrected_alerts[row_number])

        for alert in sorted(old_alerts - new_alerts):
            resolved_issues.append({
                "row_number": row_number,
                "issue": alert,
                "status": "Resolved",
            })

        for alert in sorted(old_alerts & new_alerts):
            remaining_issues.append({
                "row_number": row_number,
                "issue": alert,
                "status": "Still Remaining",
            })

        for alert in sorted(new_alerts - old_alerts):
            new_issues.append({
                "row_number": row_number,
                "issue": alert,
                "status": "New Issue",
            })

    original_issue_count = sum(
        len(alerts)
        for alerts in original_alerts.values()
    )

    corrected_issue_count = sum(
        len(alerts)
        for alerts in corrected_alerts.values()
    )

    return {
        "message": "Fix and Recheck comparison completed.",
        "summary": {
            "original_student_records": len(original_records),
            "corrected_student_records": len(corrected_records),
            "original_issue_count": original_issue_count,
            "corrected_issue_count": corrected_issue_count,
            "resolved_issues": len(resolved_issues),
            "remaining_issues": len(remaining_issues),
            "new_issues": len(new_issues),
            "all_issues_resolved": corrected_issue_count == 0,
        },
        "resolved_issues": resolved_issues,
        "remaining_issues": remaining_issues,
        "new_issues": new_issues,
    }


# ---------------------------------------------------------
# AI EXPLANATION ASSISTANT
# ---------------------------------------------------------

@app.post("/ai-explanation")
def ai_explanation(request: AIExplanationRequest):

    explanations = []
    recommended_actions = []

    # Explain validation alerts
    if request.alerts:
        explanations.append(
            f"The {request.record_type} record has "
            f"{len(request.alerts)} validation alert(s)."
        )

        for alert in request.alerts:
            explanations.append(
                f"Alert: {alert}."
            )

            recommended_actions.append(
                f"Review '{alert}' and check the related "
                "information against an authorized source."
            )

    else:
        explanations.append(
            "No validation alerts were provided for this record."
        )

    # Explain student risk score
    if request.record_type == "student":
        if request.risk_score is not None:
            explanations.append(
                f"The rule-based risk score is "
                f"{request.risk_score} out of 100."
            )

        if request.risk_level:
            explanations.append(
                f"The calculated risk level is "
                f"{request.risk_level}."
            )

        if request.risk_level == "High":
            recommended_actions.append(
                "Prioritize this record for human review."
            )

        elif request.risk_level == "Medium":
            recommended_actions.append(
                "Review the flagged fields before completing "
                "the admission record."
            )

        elif request.risk_level == "Low":
            recommended_actions.append(
                "Complete the normal review process."
            )

    # Explain ML anomaly result
    if request.ml_anomaly:
        explanations.append(
            "The Isolation Forest model marked this program "
            "pattern as unusual compared with other program "
            "groups in the uploaded dataset."
        )

        if request.ml_anomaly_reason:
            explanations.append(
                request.ml_anomaly_reason
            )

        recommended_actions.append(
            "Review the unusual pattern. An ML anomaly is "
            "not proof of an error or violation."
        )

    else:
        explanations.append(
            "The provided ML result does not mark this "
            "record's program as anomalous."
        )

    # Explain program capacity
    if request.record_type == "program":
        if request.capacity_status:
            explanations.append(
                f"The calculated capacity status is "
                f"{request.capacity_status}."
            )

        if request.capacity_utilization_percent is not None:
            explanations.append(
                f"Capacity utilization is "
                f"{request.capacity_utilization_percent}%."
            )

        if request.capacity_warning:
            explanations.append(
                request.capacity_warning
            )

        if request.capacity_status in [
            "Near Capacity",
            "At Capacity",
            "Over Capacity",
        ]:
            recommended_actions.append(
                "Check enrolment and permitted seat values "
                "against authorized program records."
            )

    if not recommended_actions:
        recommended_actions.append(
            "Continue the normal admission compliance review."
        )

    # Remove repeated recommendations
    recommended_actions = list(
        dict.fromkeys(recommended_actions)
    )

    return {
        "assistant": "SeatGuard AI Explanation Assistant",
        "explanation_type": "Rule-based explanation",
        "record_type": request.record_type,
        "summary": (
            "The explanation is based on the validation, "
            "risk, capacity, and ML results supplied to "
            "this endpoint."
        ),
        "explanations": explanations,
        "recommended_actions": recommended_actions,
        "important_notice": (
            "This assistant provides decision support only. "
            "It does not officially verify APAAR IDs, prove "
            "fraud, or make admission decisions. Confirm "
            "information using authorized records."
        ),
    }