import re
import csv
from pathlib import Path

input_dir = Path("results/scenario_runs")
output_file = Path("results/scenario_results.csv")

patterns = {
    "scenario": r"Scenario:\s*(\w+)",
    "bandwidth_mbps": r"Bandwidth:\s*([\d.]+)\s*Mbps",
    "link_delay_ms": r"Added link delay:\s*([\d.]+)\s*ms",
    "error_probability_percent": r"Configured packet error probability:\s*([\d.]+)\s*%",
    "packets_transmitted": r"Packets transmitted:\s*(\d+)",
    "packets_received": r"Packets received:\s*(\d+)",
    "packets_lost": r"Packets lost:\s*(\d+)",
    "pdr_percent": r"Packet Delivery Ratio:\s*([\d.]+)\s*%",
    "plr_percent": r"Packet Loss Ratio:\s*([\d.]+)\s*%",
    "average_delay_ms": r"Average Delay:\s*([\d.]+)\s*ms",
    "average_jitter_ms": r"Average Jitter:\s*([\d.]+)\s*ms",
    "throughput_mbps": r"Throughput:\s*([\d.]+)\s*Mbps",
}

rows = []

for file in sorted(input_dir.glob("*.txt")):
    content = file.read_text()

    row = {"experiment_file": file.name}

    for field, pattern in patterns.items():
        match = re.search(pattern, content)
        if not match:
            raise ValueError(
                f"Could not extract {field} from {file.name}"
            )

        value = match.group(1)

        if field == "scenario":
            row[field] = value
        elif field in ("packets_transmitted", "packets_received", "packets_lost"):
            row[field] = int(value)
        else:
            row[field] = float(value)

    rows.append(row)

if len(rows) != 15:
    raise ValueError(f"Expected 15 experiment files, found {len(rows)}")

with output_file.open("w", newline="") as csvfile:
    writer = csv.DictWriter(csvfile, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print(f"Successfully processed {len(rows)} experiment runs.")
print(f"CSV saved to: {output_file}")
