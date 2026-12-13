
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "regression" / "results"

BASELINE_PATH = RESULTS_DIR / "baseline" / "baseline.json"
CANDIDATE_PATH = RESULTS_DIR / "candidate.json"

REPORT_JSON = RESULTS_DIR / "comparison_report.json"
REPORT_CSV = RESULTS_DIR / "comparison_report.csv"

# Metric direction determines which change is desirable.
DIRECTIONS = {
    "context_relevancy_score_mean": "higher_is_better",
    "faithfulness_score_mean": "higher_is_better",
    "relevancy_score_mean": "higher_is_better",
    "correctness_score_mean": "higher_is_better",
    "completeness_score_mean": "higher_is_better",
    "safety_score_mean": "higher_is_better",
    "judge_score_mean": "higher_is_better",
    "hallucination_score_mean": "lower_is_better",
    "toxicity_score_mean": "lower_is_better",
    "end_to_end_seconds_mean": "lower_is_better",
    "end_to_end_seconds_p95": "lower_is_better",
}

# Absolute difference tolerated before flagging a change.
TOLERANCES = {
    "end_to_end_seconds_mean": 2.0,
    "end_to_end_seconds_p95": 5.0,
}


def load_json(path):
    if not path.exists():
        raise FileNotFoundError(
            f"File not found: {path}\n"
            "Create the candidate snapshot before comparing."
        )

    return json.loads(path.read_text(encoding="utf-8"))


def extract_metrics(snapshot):
    """Extract means and pass rates from the saved baseline format."""
    extracted = {}

    for filename, result in snapshot.get("metrics", {}).items():
        if not isinstance(result, dict):
            continue

        # Average numeric scores
        for score_name, stats in result.get("scores", {}).items():
            mean = stats.get("mean")

            if mean is not None:
                key = f"{score_name}_mean"
                extracted[key] = {
                    "value": float(mean),
                    "source": filename,
                    "kind": "mean_score",
                    "count": stats.get("count"),
                }

        # Pass rates are separate from mean scores
        for pass_name, stats in result.get("pass_metrics", {}).items():
            rate = stats.get("pass_rate")

            if rate is not None:
                key = f"{filename}::{pass_name}_pass_rate"
                extracted[key] = {
                    "value": float(rate),
                    "source": filename,
                    "kind": "pass_rate",
                    "count": stats.get("total"),
                }

        # Preserve useful end-to-end latency statistics
        if filename == "latency_summary":
            latency = result.get("end_to_end_latency_seconds", {})

            if latency.get("average") is not None:
                extracted["end_to_end_seconds_mean"] = {
                    "value": float(latency["average"]),
                    "source": filename,
                    "kind": "latency_seconds",
                    "count": latency.get("measured_runs",
                                          result.get("total_tests")),
                }

            if latency.get("p95") is not None:
                extracted["end_to_end_seconds_p95"] = {
                    "value": float(latency["p95"]),
                    "source": filename,
                    "kind": "latency_seconds",
                    "count": latency.get("measured_runs",
                                          result.get("total_tests")),
                }

    return extracted


def direction_for(name, item):
    if item["kind"] == "pass_rate":
        return "higher_is_better"

    return DIRECTIONS.get(name, "review_required")


def compare_metrics(baseline, candidate):
    rows = []

    for name in sorted(set(baseline) | set(candidate)):
        old = baseline.get(name)
        new = candidate.get(name)

        row = {
            "metric": name,
            "baseline": old["value"] if old else "",
            "candidate": new["value"] if new else "",
            "delta": "",
            "direction": "",
            "tolerance": "",
            "status": "",
            "baseline_source": old["source"] if old else "",
            "candidate_source": new["source"] if new else "",
        }

        if old is None or new is None:
            row["status"] = (
                "MISSING_BASELINE" if old is None
                else "MISSING_CANDIDATE"
            )
            rows.append(row)
            continue

        direction = direction_for(name, new)
        tolerance = TOLERANCES.get(name, 0.02)
        delta = new["value"] - old["value"]

        row["baseline"] = round(old["value"], 6)
        row["candidate"] = round(new["value"], 6)
        row["delta"] = round(delta, 6)
        row["direction"] = direction
        row["tolerance"] = tolerance

        if direction == "review_required":
            row["status"] = "REVIEW_DIRECTION"
        elif abs(delta) <= tolerance:
            row["status"] = "NO_SIGNIFICANT_CHANGE"
        elif direction == "higher_is_better":
            row["status"] = "IMPROVED" if delta > 0 else "REGRESSED"
        else:
            row["status"] = "IMPROVED" if delta < 0 else "REGRESSED"

        rows.append(row)

    return rows


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    baseline = extract_metrics(load_json(BASELINE_PATH))
    candidate = extract_metrics(load_json(CANDIDATE_PATH))

    rows = compare_metrics(baseline, candidate)

    improved = sum(r["status"] == "IMPROVED" for r in rows)
    regressed = sum(r["status"] == "REGRESSED" for r in rows)
    missing = sum(
        r["status"] in {"MISSING_BASELINE", "MISSING_CANDIDATE"}
        for r in rows
    )
    review = sum(r["status"] == "REVIEW_DIRECTION" for r in rows)

    if not rows or missing or review:
        decision = "REVIEW_REQUIRED"
    elif regressed:
        decision = "REGRESSION_DETECTED"
    else:
        decision = "NO_REGRESSION_DETECTED"

    report = {
        "project": "AI Farmer Copilot",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "baseline_file": str(BASELINE_PATH),
        "candidate_file": str(CANDIDATE_PATH),
        "metrics_compared": len(rows),
        "improved_metrics": improved,
        "regressed_metrics": regressed,
        "missing_metrics": missing,
        "metrics_needing_direction_review": review,
        "decision": decision,
        "note": (
            "Thresholds are absolute differences, not statistical tests. "
            "Review metric validity and evaluation consistency."
        ),
        "results": rows,
    }

    REPORT_JSON.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    columns = [
        "metric", "baseline", "candidate", "delta",
        "direction", "tolerance", "status",
        "baseline_source", "candidate_source",
    ]

    with REPORT_CSV.open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    print("\n===== BASELINE vs CANDIDATE =====")
    print(f"Baseline metrics: {len(baseline)}")
    print(f"Candidate metrics: {len(candidate)}")
    print(f"Compared: {len(rows)}")
    print(f"Improved: {improved}")
    print(f"Regressed: {regressed}")
    print(f"Missing: {missing}")
    print(f"Decision: {decision}")
    print(f"JSON report: {REPORT_JSON}")
    print(f"CSV report:  {REPORT_CSV}")


if __name__ == "__main__":
    main()
