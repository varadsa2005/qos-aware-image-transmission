
import csv
import math
import statistics
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_CSV = (
    PROJECT_ROOT
    / "outputs"
    / "network_optimization"
    / "controlled"
    / "controlled_90_runs.csv"
)

OUTPUT_CSV = (
    PROJECT_ROOT
    / "outputs"
    / "network_optimization"
    / "controlled"
    / "controlled_statistical_summary.csv"
)

SCENARIOS = ["good", "moderate", "poor"]


def to_float(value):
    if value is None or value == "":
        return None

    try:
        return float(value)
    except (ValueError, TypeError):
        return None


def summarize(values):
    values = [v for v in values if v is not None]

    if not values:
        return {
            "count": 0,
            "mean": None,
            "std": None,
            "ci_lower": None,
            "ci_upper": None,
        }

    mean = statistics.mean(values)

    if len(values) > 1:
        std = statistics.stdev(values)
        margin = 1.96 * std / math.sqrt(len(values))
    else:
        std = 0.0
        margin = 0.0

    return {
        "count": len(values),
        "mean": mean,
        "std": std,
        "ci_lower": mean - margin,
        "ci_upper": mean + margin,
    }


if not INPUT_CSV.is_file():
    raise FileNotFoundError(f"Input CSV not found: {INPUT_CSV}")

with open(INPUT_CSV, "r", newline="") as file:
    rows = list(csv.DictReader(file))

if len(rows) != 90:
    raise ValueError(
        f"Expected 90 records, but found {len(rows)}. "
        "Check the experiment CSV."
    )

summary_rows = []

print("\n==========================================")
print(" CONTROLLED EXPERIMENT: STATISTICAL RESULTS")
print("==========================================")

for scenario in SCENARIOS:

    group = [
        row for row in rows
        if row["scenario"] == scenario
    ]

    successful = [
        row for row in group
        if row["success_rate"] == "1.0"
    ]

    failed_count = len(group) - len(successful)
    success_rate = len(successful) / len(group) * 100

    # Duration across all runs where a duration was recorded.
    all_durations = [
        to_float(row["duration_ms"])
        for row in group
    ]

    # Duration among successful transfers only.
    successful_durations = [
        to_float(row["duration_ms"])
        for row in successful
    ]

    retransmissions = [
        to_float(row["retransmissions"])
        for row in group
    ]

    goodput = [
        to_float(row["goodput_mbps"])
        for row in group
    ]

    pdr = [
        to_float(row["pdr_percent"])
        for row in group
    ]

    duration_stats = summarize(all_durations)
    success_duration_stats = summarize(successful_durations)
    retransmission_stats = summarize(retransmissions)
    goodput_stats = summarize(goodput)
    pdr_stats = summarize(pdr)

    print(f"\n{scenario.upper()} SCENARIO")
    print("------------------------------------------")
    print(f"Total runs: {len(group)}")
    print(f"Successful transfers: {len(successful)}")
    print(f"Failed transfers: {failed_count}")
    print(f"Success rate: {success_rate:.2f}%")

    print("\nDuration across recorded runs:")
    print(f"Mean: {duration_stats['mean']:.3f} ms")
    print(f"Std deviation: {duration_stats['std']:.3f} ms")
    print(
        f"95% CI: "
        f"[{duration_stats['ci_lower']:.3f}, "
        f"{duration_stats['ci_upper']:.3f}] ms"
    )

    print("\nDuration for successful transfers only:")
    print(f"Mean: {success_duration_stats['mean']:.3f} ms")

    print("\nRetransmissions:")
    print(f"Mean: {retransmission_stats['mean']:.3f}")
    print(f"Std deviation: {retransmission_stats['std']:.3f}")

    print("\nGoodput:")
    print(f"Mean: {goodput_stats['mean']:.5f} Mbps")

    print("\nPacket delivery ratio:")
    print(f"Mean: {pdr_stats['mean']:.3f}%")

    summary_rows.append({
        "scenario": scenario,
        "total_runs": len(group),
        "successful_transfers": len(successful),
        "failed_transfers": failed_count,
        "success_rate_percent": success_rate,

        "duration_count": duration_stats["count"],
        "mean_duration_ms": duration_stats["mean"],
        "std_duration_ms": duration_stats["std"],
        "duration_ci_lower_ms": duration_stats["ci_lower"],
        "duration_ci_upper_ms": duration_stats["ci_upper"],

        "successful_duration_mean_ms":
            success_duration_stats["mean"],

        "mean_retransmissions": retransmission_stats["mean"],
        "std_retransmissions": retransmission_stats["std"],

        "mean_goodput_mbps": goodput_stats["mean"],
        "mean_pdr_percent": pdr_stats["mean"],
    })


# Save summary CSV
with open(OUTPUT_CSV, "w", newline="") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=summary_rows[0].keys(),
    )
    writer.writeheader()
    writer.writerows(summary_rows)


print("\n==========================================")
print(" STATISTICAL ANALYSIS COMPLETED")
print("==========================================")
print(f"Summary saved to:\n{OUTPUT_CSV}")
print("==========================================")
