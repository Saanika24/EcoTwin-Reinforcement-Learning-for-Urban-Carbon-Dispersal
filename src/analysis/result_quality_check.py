
from pathlib import Path
import pandas as pd
import numpy as np


# Find project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Folders containing generated experiment results
RESULT_FOLDERS = [
    PROJECT_ROOT,
    PROJECT_ROOT / "results" / "csv"
]

OUTPUT_FOLDER = PROJECT_ROOT / "results" / "csv"
OUTPUT_FILE = OUTPUT_FOLDER / "result_quality_report.csv"


def find_csv_files():
    """Find CSV files in configured result folders."""

    files = set()

    for folder in RESULT_FOLDERS:
        if folder.exists():
            for file in folder.glob("*.csv"):
                if file.resolve() != OUTPUT_FILE.resolve():
                    files.add(file.resolve())

    return sorted(files)


def inspect_csv(file_path):
    """Inspect one CSV file and calculate data-quality metrics."""

    try:
        df = pd.read_csv(file_path)

        if df.empty:
            return {
                "file": str(file_path.relative_to(PROJECT_ROOT)),
                "rows": 0,
                "columns": len(df.columns),
                "missing_values": 0,
                "duplicate_rows": 0,
                "infinite_values": 0,
                "empty_columns": len(df.columns),
                "status": "EMPTY",
                "details": "CSV contains no data rows"
            }

        missing_values = int(df.isna().sum().sum())
        duplicate_rows = int(df.duplicated().sum())

        numeric_df = df.select_dtypes(include=[np.number])

        infinite_values = int(
            np.isinf(numeric_df.to_numpy()).sum()
        )

        empty_columns = int(
            df.isna().all().sum()
        )

        problems = []

        if missing_values:
            problems.append("Missing values")

        if duplicate_rows:
            problems.append("Duplicate rows")

        if infinite_values:
            problems.append("Infinite numeric values")

        if empty_columns:
            problems.append("Completely empty columns")

        status = "PASS" if not problems else "REVIEW"

        return {
            "file": str(file_path.relative_to(PROJECT_ROOT)),
            "rows": len(df),
            "columns": len(df.columns),
            "missing_values": missing_values,
            "duplicate_rows": duplicate_rows,
            "infinite_values": infinite_values,
            "empty_columns": empty_columns,
            "status": status,
            "details": "; ".join(problems) if problems else "No issues detected"
        }

    except Exception as error:
        return {
            "file": str(file_path.relative_to(PROJECT_ROOT)),
            "rows": 0,
            "columns": 0,
            "missing_values": 0,
            "duplicate_rows": 0,
            "infinite_values": 0,
            "empty_columns": 0,
            "status": "ERROR",
            "details": str(error)
        }


def main():

    csv_files = find_csv_files()

    if not csv_files:
        print("No CSV files found in the configured result folders.")
        return

    print(f"Found {len(csv_files)} CSV files.")
    print("Starting data-quality checks...\n")

    reports = []

    for file_path in csv_files:
        report = inspect_csv(file_path)
        reports.append(report)

        print(
            f"{report['status']}: "
            f"{report['file']} | "
            f"Rows: {report['rows']} | "
            f"Issues: {report['details']}"
        )

    report_df = pd.DataFrame(reports)

    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

    report_df.to_csv(OUTPUT_FILE, index=False)

    print("\nDATA QUALITY SUMMARY")
    print("--------------------")
    print(f"Files inspected: {len(report_df)}")
    print(f"Passed: {(report_df['status'] == 'PASS').sum()}")
    print(f"Need review: {(report_df['status'] == 'REVIEW').sum()}")
    print(f"Errors: {(report_df['status'] == 'ERROR').sum()}")
    print(f"\nReport saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
