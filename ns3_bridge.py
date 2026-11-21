
import re
import subprocess
import json
from pathlib import Path

NS3_DIR = Path.home() / "Documents/ns3-work/ns-3-dev"
NS3_EXEC = NS3_DIR / "ns3"


def extract(pattern, output, cast=float, default=None):
    match = re.search(pattern, output, re.MULTILINE)

    if not match:
        return default

    try:
        return cast(match.group(1))
    except (ValueError, TypeError):
        return default


def run_ns3_transfer(
    input_path,
    scenario="good",
    payload=1024,
    retries=3,
    timeout_ms=500.0,
    seed=12345,
    run=1,
):
    input_path = Path(input_path).resolve()

    if not input_path.is_file():
        raise FileNotFoundError(f"Input image not found: {input_path}")

    if scenario not in {"good", "moderate", "poor"}:
        raise ValueError("Scenario must be good, moderate, or poor")

    if run < 1:
        raise ValueError("Run number must be at least 1")

    output_dir = Path("outputs/ns3_bridge").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / (
        f"received_{scenario}_seed{seed}_run{run}.jpg"
    )

    command = [
        str(NS3_EXEC),
        "run",
        "scratch/qos-image-transfer-real"
        f" --input={input_path}"
        f" --output={output_path}"
        f" --scenario={scenario}"
        f" --payload={int(payload)}"
        f" --retries={int(retries)}"
        f" --timeoutMs={float(timeout_ms)}"
        f" --seed={int(seed)}"
        f" --run={int(run)}",
    ]

    try:
        result = subprocess.run(
            command,
            cwd=NS3_DIR,
            capture_output=True,
            text=True,
            timeout=360,
        )

        output = result.stdout + "\n" + result.stderr
        return_code = result.returncode

    except subprocess.TimeoutExpired as error:
        return {
            "scenario": scenario,
            "seed": seed,
            "run": run,
            "transfer_complete": False,
            "byte_identical": False,
            "success_rate": 0.0,
            "return_code": None,
            "error": "NS-3 simulation timed out",
            "output_path": str(output_path),
        }

    # Extract simulator metrics even when NS-3 exits with a failure code.
    total = extract(
        r"Total packets:\s*(\d+)", output, int
    )

    received = extract(
        r"Unique packets received:\s*(\d+)", output, int
    )

    retransmissions = extract(
        r"Retransmissions:\s*(\d+)", output, int
    )

    pdr_percent = extract(
        r"Packet delivery ratio:\s*([\d.]+)", output
    )

    duration_ms = extract(
        r"Transfer duration:\s*([\d.]+)\s*ms", output
    )

    goodput_mbps = extract(
        r"Approximate goodput:\s*([\d.]+)\s*Mbps", output
    )

    completed = (
        extract(
            r"Transfer completed:\s*(YES|NO)",
            output,
            str,
        ) == "YES"
    )

    identical = (
        extract(
            r"Byte-for-byte identical:\s*(YES|NO)",
            output,
            str,
        ) == "YES"
    )

    residual_loss = (
        1.0 - received / total
        if total is not None and total > 0 and received is not None
        else None
    )

    success = completed and identical and return_code == 0

    # Preserve failed simulations instead of stopping the experiment.
    metrics = {
        "scenario": scenario,
        "seed": seed,
        "run": run,
        "total_packets": total,
        "received_packets": received,
        "retransmissions": retransmissions,
        "pdr_percent": pdr_percent,
        "residual_loss": residual_loss,
        "success_rate": float(success),
        "transfer_complete": completed,
        "byte_identical": identical,
        "duration_ms": duration_ms,
        "goodput_mbps": goodput_mbps,
        "return_code": return_code,
        "error": None if success else "Transfer failed or was incomplete",
        "output_path": str(output_path),
    }

    # If NS-3 failed before printing its metrics, preserve its output.
    if total is None:
        metrics["error"] = (
            "Simulator metrics unavailable. "
            "Check the simulator output."
        )
        metrics["simulator_output"] = output[-3000:]

    return metrics


if __name__ == "__main__":
    image = Path("controlled_experiment.jpg")

    if not image.is_file():
        raise FileNotFoundError(
            "controlled_experiment.jpg not found in the project folder"
        )

    metrics = run_ns3_transfer(
        input_path=image,
        scenario="poor",
        payload=1033,
        retries=1,
        timeout_ms=500,
        seed=12345,
        run=1,
    )

    print("\nPYTHON RECEIVED NS-3 METRICS:")
    print(json.dumps(metrics, indent=2))
