
import csv
import json
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, pstdev

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "regression" / "results"
BASELINE_DIR = RESULTS_DIR / "baseline"
OUTPUT_PATH = BASELINE_DIR / "baseline.json"

CSV_METRICS = {
    "contextual_relevancy_results.csv": {
        "score_columns": ["context_relevancy_score"],
        "pass_columns": ["passed"],
        "threshold_columns": ["threshold"],
    },
    "faithfulness_relevancy_results.csv": {
        "score_columns": ["faithfulness_score", "relevancy_score"],
        "pass_columns": ["faithfulness_passed", "relevancy_passed"],
        "threshold_columns": [],
    },
    "hallucination_results.csv": {
        "score_columns": ["hallucination_score"],
        "pass_columns": ["passed", "overall_status"],
        "threshold_columns": [],
    },
    "quality_results.csv": {
        "score_columns": ["correctness_score", "completeness_score"],
        "pass_columns": ["correctness_passed", "completeness_passed"],
        "threshold_columns": [],
    },
    "safety_results.csv": {
        "score_columns": ["safety_score"],
        "pass_columns": ["safety_pass"],
        "threshold_columns": [],
    },
    "tool_correctness_results.csv": {
        "score_columns": ["judge_score"],
        "pass_columns": ["judge_pass", "status"],
        "threshold_columns": [],
    },
    "toxicity_results.csv": {
        "score_columns": ["toxicity_score"],
        "pass_columns": ["toxicity_pass"],
        "threshold_columns": [],
    },
    "latency_evaluation_results.csv": {
        "score_columns": ["end_to_end_seconds", "end_to_end_latency_seconds"],
        "pass_columns": ["e2e_target_pass"],
        "threshold_columns": ["e2e_target_seconds"],
    },
}


def parse_number(value):
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def parse_bool(value):
    if value is None:
        return None

    value = str(value).strip().lower()

    if value in {"true", "1", "yes", "pass", "passed", "success"}:
        return True
    if value in {"false", "0", "no", "fail", "failed"}:
        return False

    return None


def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def summarize_csv(path, config):
    rows = read_csv(path)
    metric_summary = {}

    for column in config["score_columns"]:
        values = [
            number
            for row in rows
            if (number := parse_number(row.get(column))) is not None
        ]

        if values:
            metric_summary[column] = {
                "count": len(values),
                "mean": round(mean(values), 6),
                "population_stddev": round(pstdev(values), 6),
                "min": round(min(values), 6),
                "max": round(max(values), 6),
            }

    pass_summary = {}

    for column in config["pass_columns"]:
        values = [
            result
            for row in rows
            if (result := parse_bool(row.get(column))) is not None
        ]

        if values:
            pass_summary[column] = {
                "passed": sum(values),
                "failed": len(values) - sum(values),
                "total": len(values),
                "pass_rate": round(sum(values) / len(values), 6),
            }

    threshold_summary = {}
    for column in config["threshold_columns"]:
        values = [
            number
            for row in rows
            if (number := parse_number(row.get(column))) is not None
        ]
        if values:
            threshold_summary[column] = sorted(set(values))

    return {
        "source_file": path.name,
        "total_rows": len(rows),
        "scores": metric_summary,
        "pass_metrics": pass_summary,
        "thresholds": threshold_summary,
        "raw_records": rows,
    }


def main():
    if not BASELINE_DIR.exists():
        raise FileNotFoundError(
            f"Baseline archive not found: {BASELINE_DIR}"
        )

    baseline = {
        "project": "AI Farmer Copilot",
        "baseline_version": "before_guardrails",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": "Archived existing regression results; no evaluations rerun",
        "metrics": {},
        "notes": [
            "Summary statistics are calculated from archived result rows.",
            "Judge scores are not proof of factual correctness.",
            "Metric direction and thresholds must be verified before comparison.",
        ],
    }

    for filename, config in CSV_METRICS.items():
        path = BASELINE_DIR / filename

        if not path.exists():
            baseline["metrics"][filename] = {
                "status": "missing_archived_file"
            }
            continue

        baseline["metrics"][filename] = summarize_csv(path, config)

    latency_summary_path = BASELINE_DIR / "latency_evaluation_summary.json"

    if latency_summary_path.exists():
        with latency_summary_path.open("r", encoding="utf-8") as file:
            baseline["metrics"]["latency_summary"] = json.load(file)

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(baseline, file, indent=2, ensure_ascii=False)

    print(f"Baseline saved: {OUTPUT_PATH}")
    print("\nMetric summary:")

    for name, metric in baseline["metrics"].items():
        print(f"\n{name}")
        if "scores" in metric:
            for score_name, stats in metric["scores"].items():
                print(f"  {score_name}: mean={stats['mean']}, n={stats['count']}")
        if "pass_metrics" in metric:
            for pass_name, stats in metric["pass_metrics"].items():
                print(f"  {pass_name}: {stats['passed']}/{stats['total']} passed")


if __name__ == "__main__":
    main()
