
import os
import subprocess
import sys
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = PROJECT_ROOT / "regression" / "metrics"
RESULTS_DIR = PROJECT_ROOT / "regression" / "results"

EVALUATION_SCRIPTS = [
    "contextual_relevancy_regression.py",
    "faithfulness_relevancy_regression.py",
    "hallucination_regression.py",
    "latency_regression.py",
    "quality_regression.py",
    "safety_regression.py",
    "tool_correctness_regression.py",
    "toxicity_regression.py",
]


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("AI FARMER COPILOT - REGRESSION TEST SUITE")
    print(f"Started: {datetime.now().isoformat(timespec='seconds')}")
    print("=" * 65)

    results = []
    env = os.environ.copy()

    # Make project modules such as agent.graph importable.
    existing_path = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        str(PROJECT_ROOT)
        if not existing_path
        else str(PROJECT_ROOT) + os.pathsep + existing_path
    )

    for script_name in EVALUATION_SCRIPTS:
        script_path = METRICS_DIR / script_name

        print(f"\n{'-' * 65}")
        print(f"Running: {script_name}")
        print("-" * 65)

        if not script_path.exists():
            print(f"ERROR: Script not found: {script_path}")
            results.append((script_name, "MISSING"))
            continue

        try:
            completed = subprocess.run(
                [sys.executable, "-u", str(script_path)],
                cwd=str(PROJECT_ROOT),
                env=env,
                text=True,
                check=False,
            )

            if completed.returncode == 0:
                results.append((script_name, "SUCCESS"))
                print(f"\nSUCCESS: {script_name}")
            else:
                results.append((script_name, "FAILED"))
                print(
                    f"\nFAILED: {script_name} "
                    f"(exit code {completed.returncode})"
                )

        except KeyboardInterrupt:
            print("\nSuite interrupted by user.")
            raise
        except Exception as exc:
            results.append((script_name, "ERROR"))
            print(f"\nERROR: {script_name}: {exc}")

    print("\n" + "=" * 65)
    print("REGRESSION SUITE SUMMARY")
    print("=" * 65)

    for script_name, status in results:
        print(f"{status:10} | {script_name}")

    successful = sum(status == "SUCCESS" for _, status in results)
    failed = len(results) - successful

    print("-" * 65)
    print(f"Total scripts: {len(results)}")
    print(f"Successful: {successful}")
    print(f"Failed/missing: {failed}")

    if failed:
        print(
            "\nSome evaluations did not complete successfully. "
            "Fix their errors before creating a candidate snapshot."
        )
        sys.exit(1)

    print("\nAll evaluation scripts completed without process errors.")
    print("Next: verify result files and generate the combined summary.")


if __name__ == "__main__":
    main()
