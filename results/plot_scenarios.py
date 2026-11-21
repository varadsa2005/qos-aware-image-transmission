import csv
from pathlib import Path
import matplotlib.pyplot as plt

input_file = Path("results/scenario_summary.csv")
output_dir = Path("results/graphs")
output_dir.mkdir(parents=True, exist_ok=True)

with input_file.open(newline="") as f:
    data = list(csv.DictReader(f))

scenarios = ["Good", "Moderate", "Poor"]

plots = [
    ("throughput_mbps", "Throughput Comparison",
     "Throughput (Mbps)", "01_throughput.png"),

    ("average_delay_ms", "Average Delay Comparison",
     "Average Delay (ms)", "02_delay.png"),

    ("average_jitter_ms", "Average Jitter Comparison",
     "Average Jitter (ms)", "03_jitter.png"),

    ("pdr_percent", "Packet Delivery Ratio Comparison",
     "PDR (%)", "04_pdr.png"),

    ("plr_percent", "Packet Loss Ratio Comparison",
     "PLR (%)", "05_plr.png"),
]

for metric, title, ylabel, filename in plots:

    mean_column = f"{metric}_mean"
    std_column = f"{metric}_std"

    means = [float(row[mean_column]) for row in data]
    errors = [float(row[std_column]) for row in data]

    plt.figure(figsize=(8, 5))

    plt.bar(
        scenarios,
        means,
        yerr=errors,
        capsize=6
    )

    plt.title(title)
    plt.xlabel("Network Scenario")
    plt.ylabel(ylabel)
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()

    output_path = output_dir / filename
    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"Created: {output_path}")

print("\nAll five comparison graphs generated successfully.")
