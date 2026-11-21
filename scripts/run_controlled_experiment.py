
import csv
import sys
import time
from pathlib import Path

# Make the project root importable
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from ns3_bridge import run_ns3_transfer


# ---------------- CONFIGURATION ----------------

IMAGE_PATH = PROJECT_ROOT / "controlled_experiment.jpg"

SCENARIOS = ["good", "moderate", "poor"]

NUMBER_OF_RUNS = 30
SEED = 12345

PAYLOAD = 1033
RETRIES = 1
TIMEOUT_MS = 500

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "network_optimization"
    / "controlled"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = OUTPUT_DIR / "controlled_90_runs.csv"


# ---------------- VALIDATION ----------------

if not IMAGE_PATH.is_file():
    raise FileNotFoundError(
        f"Controlled JPEG not found: {IMAGE_PATH}"
    )


# ---------------- EXPERIMENT ----------------

fieldnames = [
    "scenario",
    "seed",
    "run",
    "total_packets",
    "received_packets",
    "retransmissions",
    "pdr_percent",
    "residual_loss",
    "success_rate",
    "transfer_complete",
    "byte_identical",
    "duration_ms",
    "goodput_mbps",
    "return_code",
    "error",
]

total_experiments = len(SCENARIOS) * NUMBER_OF_RUNS
completed_experiments = 0

start_time = time.time()

print("\n======================================")
print(" CONTROLLED NS-3 EXPERIMENT")
print("======================================")
print(f"Image: {IMAGE_PATH}")
print(f"Seed: {SEED}")
print(f"Runs per scenario: {NUMBER_OF_RUNS}")
print(f"Total simulations: {total_experiments}")
print(f"CSV output: {CSV_PATH}")
print("======================================\n")


# Write results after every simulation so progress is preserved.
with open(CSV_PATH, "w", newline="") as csvfile:

    writer = csv.DictWriter(
        csvfile,
        fieldnames=fieldnames,
    )

    writer.writeheader()
    csvfile.flush()

    for scenario in SCENARIOS:

        print(f"\n========== {scenario.upper()} SCENARIO ==========")

        for run_number in range(1, NUMBER_OF_RUNS + 1):

            completed_experiments += 1

            print(
                f"\n[{completed_experiments}/{total_experiments}] "
                f"Running {scenario}, run {run_number}..."
            )

            try:
                result = run_ns3_transfer(
                    input_path=IMAGE_PATH,
                    scenario=scenario,
                    payload=PAYLOAD,
                    retries=RETRIES,
                    timeout_ms=TIMEOUT_MS,
                    seed=SEED,
                    run=run_number,
                )

                row = {
                    key: result.get(key)
                    for key in fieldnames
                }

                writer.writerow(row)
                csvfile.flush()

                print(
                    f"Success: {result.get('success_rate')}"
                )
                print(
                    f"Retransmissions: "
                    f"{result.get('retransmissions')}"
                )
                print(
                    f"Duration: {result.get('duration_ms')} ms"
                )

                if result.get("error"):
                    print(f"Warning: {result['error']}")

            except Exception as error:

                # Record unexpected errors without losing other runs.
                row = {
                    "scenario": scenario,
                    "seed": SEED,
                    "run": run_number,
                    "success_rate": 0.0,
                    "transfer_complete": False,
                    "byte_identical": False,
                    "error": str(error),
                }

                writer.writerow(row)
                csvfile.flush()

                print(f"ERROR: {error}")

print("\n======================================")
print(" EXPERIMENT FINISHED")
print("======================================")

elapsed = time.time() - start_time

print(f"Total simulations: {completed_experiments}")
print(f"Elapsed time: {elapsed / 60:.2f} minutes")
print(f"Results saved to: {CSV_PATH}")
print("======================================")
