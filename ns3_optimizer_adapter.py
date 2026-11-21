import re
import subprocess
from pathlib import Path

import numpy as np

NS3_DIR = Path.home() / "Documents/ns3-work/ns-3-dev"
NS3_EXEC = NS3_DIR / "ns3"

WORK_DIR = Path("outputs/ns3_optimizer").resolve()
WORK_DIR.mkdir(parents=True, exist_ok=True)

# Cache avoids running the same NS-3 experiment repeatedly.
RESULT_CACHE = {}


def read_metric(pattern, output, cast=float, default=None):
    match = re.search(pattern, output, re.MULTILINE)
    if not match:
        if default is not None:
            return default
        raise ValueError(f"Missing metric {pattern}\n{output}")
    return cast(match.group(1))


def simulate_one(n_bytes, payload, retries, scenario):
    n_bytes = max(1, int(np.ceil(n_bytes)))
    payload = max(1, int(round(payload)))
    retries = max(0, int(round(retries)))

    key = (n_bytes, payload, retries, scenario)

    if key in RESULT_CACHE:
        return RESULT_CACHE[key]

    input_path = WORK_DIR / f"input_{n_bytes}.bin"
    output_path = WORK_DIR / f"received_{n_bytes}_{payload}_{retries}_{scenario}.bin"

    # Create a deterministic binary file of the requested size.
    pattern = bytes(range(256))
    repeats = (n_bytes + len(pattern) - 1) // len(pattern)
    input_path.write_bytes((pattern * repeats)[:n_bytes])

    command = [
        str(NS3_EXEC),
        "run",
        (
            "scratch/qos-image-transfer-real"
            f" --input={input_path}"
            f" --output={output_path}"
            f" --scenario={scenario}"
            f" --payload={payload}"
            f" --retries={retries}"
            " --timeoutMs=500"
        ),
    ]

    result = subprocess.run(
        command,
        cwd=NS3_DIR,
        capture_output=True,
        text=True,
        timeout=360,
    )

    output = result.stdout + "\n" + result.stderr

    # A failed transfer can still provide useful network metrics.
    total = read_metric(r"Total packets:\s*(\d+)", output, int)
    received = read_metric(
        r"Unique packets received:\s*(\d+)", output, int
    )

    completed = read_metric(
        r"Transfer completed:\s*(YES|NO)", output, str
    ) == "YES"

    identical = read_metric(
        r"Byte-for-byte identical:\s*(YES|NO)", output, str
    ) == "YES"

    duration = read_metric(
        r"Transfer duration:\s*([\d.]+)\s*ms", output
    )

    goodput = read_metric(
        r"Approximate goodput:\s*([\d.]+)\s*Mbps",
        output,
        default=0.0,
    )

    residual_loss = 1.0 - received / total if total else 1.0

    metrics = (
        float(duration),
        float(residual_loss),
        float(completed and identical),
    )

    RESULT_CACHE[key] = metrics

    print(
        f"NS3 {scenario}: bytes={n_bytes}, payload={payload}, "
        f"retries={retries}, received={received}/{total}, "
        f"duration={duration:.2f} ms, goodput={goodput:.4f} Mbps",
        flush=True,
    )

    return metrics


def network_function(scenario="good"):
    """Return the array-compatible network callback expected by optimize.py."""

    def network(n_bytes, payload, retries):
        n_bytes = np.atleast_1d(np.asarray(n_bytes, dtype=float))
        payload = np.atleast_1d(np.asarray(payload, dtype=float))
        retries = np.atleast_1d(np.asarray(retries, dtype=float))

        n_bytes, payload, retries = np.broadcast_arrays(
            n_bytes, payload, retries
        )

        results = [
            simulate_one(n, p, t, scenario)
            for n, p, t in zip(n_bytes, payload, retries)
        ]

        results = np.asarray(results, dtype=float)

        return results[:, 0], results[:, 1], results[:, 2]

    return network


if __name__ == "__main__":
    network = network_function("good")

    latency, loss, success = network(
        np.array([7740.0]),
        np.array([1024.0]),
        np.array([3.0]),
    )

    print("\nADAPTER TEST")
    print("Latency:", latency)
    print("Residual loss:", loss)
    print("Success rate:", success)
