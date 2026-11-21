import csv
import statistics
from collections import defaultdict
from pathlib import Path

input_file = Path("results/scenario_results.csv")
output_file = Path("results/scenario_summary.csv")

metrics = [
    "packets_received",
    "packets_lost",
    "pdr_percent",
    "plr_percent",
    "average_delay_ms",
    "average_jitter_ms",
    "throughput_mbps",
]

groups = defaultdict(list)

with input_file.open(newline="") as f:
    reader = csv.DictReader(f)

    for row in reader:
        scenario = row["scenario"]

        for metric in metrics:
            groups[scenario].append if False else None

        groups[scenario].append({
            metric: float(row[metric]) for metric in metrics
        })

summary = []

for scenario in ["good", "moderate", "poor"]:
    runs = groups[scenario]

    result = {
        "scenario": scenario,
        "number_of_runs": len(runs),
    }

    for metric in metrics:
        values = [run[metric] for run in runs]

        result[f"{metric}_mean"] = statistics.mean(values)
        result[f"{metric}_std"] = statistics.stdev(values)

    summary.append(result)

with output_file.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=summary[0].keys())
    writer.writeheader()
    writer.writerows(summary)

print("STATISTICAL ANALYSIS")
print("=" * 65)

for row in summary:
    print(f"\nScenario: {row['scenario'].upper()}")
    print(f"Runs: {row['number_of_runs']}")

    for metric in metrics:
        mean = row[f"{metric}_mean"]
        std = row[f"{metric}_std"]
        print(f"{metric}: {mean:.4f} +/- {std:.4f}")

print(f"\nSummary CSV saved to: {output_file}")
