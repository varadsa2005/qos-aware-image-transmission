
import csv
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

INPUT_CSV = (
    ROOT / "outputs/network_optimization/controlled/"
    "controlled_statistical_summary.csv"
)

OUTPUT_DIR = (
    ROOT / "outputs/network_optimization/controlled/figures"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with open(INPUT_CSV, "r", newline="") as file:
    rows = list(csv.DictReader(file))

scenarios = [row["scenario"].capitalize() for row in rows]

def values(column):
    return [float(row[column]) for row in rows]


def save_plot(filename):
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {OUTPUT_DIR / filename}")


# 1. Mean latency with 95% confidence intervals
means = values("mean_duration_ms")
lower = values("duration_ci_lower_ms")
upper = values("duration_ci_upper_ms")

errors = [
    [mean - low for mean, low in zip(means, lower)],
    [high - mean for mean, high in zip(means, upper)],
]

plt.figure(figsize=(8, 5))
plt.bar(scenarios, means, yerr=errors, capsize=6)
plt.title("Mean Image Transmission Duration")
plt.xlabel("Network Scenario")
plt.ylabel("Duration (ms)")
plt.grid(axis="y", alpha=0.3)
save_plot("mean_latency_confidence_interval.png")


# 2. Transfer success rate
success = values("success_rate_percent")

plt.figure(figsize=(8, 5))
plt.bar(scenarios, success)
plt.title("Image Transfer Success Rate")
plt.xlabel("Network Scenario")
plt.ylabel("Successful Transfers (%)")
plt.ylim(0, 105)
plt.grid(axis="y", alpha=0.3)
save_plot("transfer_success_rate.png")


# 3. Mean retransmissions
retransmissions = values("mean_retransmissions")
retransmission_std = values("std_retransmissions")

plt.figure(figsize=(8, 5))
plt.bar(
    scenarios,
    retransmissions,
    yerr=retransmission_std,
    capsize=6,
)
plt.title("Average Packet Retransmissions")
plt.xlabel("Network Scenario")
plt.ylabel("Mean Retransmissions per Run")
plt.grid(axis="y", alpha=0.3)
save_plot("mean_retransmissions.png")


# 4. Mean goodput
goodput = values("mean_goodput_mbps")

plt.figure(figsize=(8, 5))
plt.bar(scenarios, goodput)
plt.title("Average Effective Goodput")
plt.xlabel("Network Scenario")
plt.ylabel("Goodput (Mbps)")
plt.grid(axis="y", alpha=0.3)
save_plot("mean_goodput.png")


print("\nAll four figures generated successfully.")
