
import json
from pathlib import Path
from datetime import datetime

BASE_DIR = Path(__file__).resolve().parent

BASELINE_PATH = BASE_DIR / "results" / "baseline" / "baseline.json"
CANDIDATE_PATH = BASE_DIR / "results" / "latency_candidate.json"
REPORT_PATH = BASE_DIR / "results" / "latency_comparison.json"


def load_json(path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def find_latency_section(data):
    """Find latency-related metrics without modifying the source JSON."""
    if not isinstance(data, dict):
        return None

    latency_keys = {
        "end_to_end_latency_seconds",
        "answer_ttft_seconds",
        "retrieval_node_latency_seconds",
        "answer_node_latency_seconds",
        "latency",
    }

    found = {}

    for key, value in data.items():
        if key in latency_keys:
            found[key] = value
        elif isinstance(value, dict):
            nested = find_latency_section(value)
            if nested:
                found.update(nested)

    return found or None


def compare_value(baseline, candidate):
    if not isinstance(baseline, (int, float)):
        return None
    if not isinstance(candidate, (int, float)):
        return None
    if baseline <= 0:
        return None

    difference = baseline - candidate
    improvement_pct = difference / baseline * 100

    return {
        "baseline_seconds": baseline,
        "candidate_seconds": candidate,
        "seconds_saved": round(difference, 4),
        "improvement_percent": round(improvement_pct, 2),
        "result": (
            "improved" if difference > 0
            else "regressed" if difference < 0
            else "unchanged"
        ),
    }


def compare_sections(baseline, candidate):
    results = {}

    for section_name, candidate_section in candidate.items():
        baseline_section = baseline.get(section_name)

        if not isinstance(baseline_section, dict):
            results[section_name] = {
                "status": "baseline section not found or schema differs"
            }
            continue

        if not isinstance(candidate_section, dict):
            continue

        section_results = {}

        for metric, candidate_value in candidate_section.items():
            if isinstance(candidate_value, (int, float)):
                baseline_value = baseline_section.get(metric)
                comparison = compare_value(baseline_value, candidate_value)

                if comparison is not None:
                    section_results[metric] = comparison

        results[section_name] = section_results

    return results


def main():
    if not BASELINE_PATH.exists():
        raise FileNotFoundError(f"Baseline not found: {BASELINE_PATH}")

    if not CANDIDATE_PATH.exists():
        raise FileNotFoundError(f"Candidate not found: {CANDIDATE_PATH}")

    baseline_data = load_json(BASELINE_PATH)
    candidate_data = load_json(CANDIDATE_PATH)

    baseline_latency = find_latency_section(baseline_data)
    candidate_latency = find_latency_section(candidate_data)

    if not baseline_latency:
        print("No recognized latency section found in baseline JSON.")
        print("Please inspect baseline.json's schema before comparing.")
        return

    if not candidate_latency:
        print("No recognized latency section found in candidate JSON.")
        return

    report = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "comparison_scope": "latency metrics only",
        "baseline_file": str(BASELINE_PATH),
        "candidate_file": str(CANDIDATE_PATH),
        "baseline_latency_metrics": baseline_latency,
        "candidate_latency_metrics": candidate_latency,
        "comparison": compare_sections(
            baseline_latency,
            candidate_latency,
        ),
        "note": (
            "Only matching numeric latency metrics are compared. "
            "A missing metric or different schema must be checked manually."
        ),
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with REPORT_PATH.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    print(json.dumps(report["comparison"], indent=2))
    print(f"\nLatency comparison saved to: {REPORT_PATH}")
    print("Original baseline and candidate files were not modified.")


if __name__ == "__main__":
    main()
