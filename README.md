# SeatGuard AI

**Student Admission Compliance and Risk Analysis System**

SeatGuard AI is a prototype designed to help review student admission records, identify possible data issues, and monitor program seat capacity.

## Features

- CSV student data validation
- Duplicate and cross-institution duplicate detection
- Risk scoring with explainable alerts
- Program seat capacity warnings
- Isolation Forest anomaly detection
- Correction report download
- Fix and Recheck workflow
- Review status tracking and audit history
- Compliance report generation
- Dashboard charts
- AI Explanation Assistant for explaining flagged results

## Tech Stack

- Python
- FastAPI
- Scikit-learn
- SQLite
- HTML, CSS and JavaScript

## Project Structure

```text
SeatGuardAI/
├── backend/
│   └── main.py
├── frontend/
│   └── index.html
├── sample_data/
│   └── sample_students.csv
├── screenshots/
├── .gitignore
├── requirements.txt
└── README.md
```

## Setup and Run

Create a virtual environment from the project folder:

```bash
python -m venv .venv
```

Install the dependencies:

```bash
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Start the backend:

```bash
cd backend
..\.venv\Scripts\python.exe -m uvicorn main:app --reload
```

Open the API documentation at:

`http://127.0.0.1:8000/docs`

To open the dashboard, open `frontend/index.html` using VS Code Live Server.

## CSV Format

The CSV file must contain these columns:

- `student_name`
- `apaar_id`
- `institution_id`
- `program`
- `approved_intake`
- `permitted_supernumerary`

A synthetic sample file is available in `sample_data/sample_students.csv`.

## Screenshots
## Screenshots

### Dashboard
![Dashboard](screenshots/dashboard.png)

### Validation results
![Validation results 1](screenshots/validation-results1.png)
![Validation results 2](screenshots/validation-results2.png)

### Seat capacity and ML anomaly detection
![Seat capacity and ML 1](screenshots/capacity-and-ml1.png)
![Seat capacity and ML 2](screenshots/capacity-and-ml2.png)

### Compliance report
![Compliance report](screenshots/compliance-report.png)
## Limitations

- This is a prototype and is not an official AICTE application.
- APAAR IDs are checked for format only; they are not verified against an official database.
- Anomaly detection results are signals for human review, not proof of fraud or a violation.
- The system does not replace official admission review or institutional decision-making.

## Disclaimer

SeatGuard AI is an educational project created for demonstration purposes. Use synthetic or properly authorized data only. Do not upload real student personal information to a public repository.
