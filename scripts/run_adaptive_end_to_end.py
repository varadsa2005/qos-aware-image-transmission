import time
import hashlib
from pathlib import Path

import pandas as pd
from PIL import Image

from smartqos_dl import pipeline as P
from smartqos_dl.enhance import enhance
from ns3_bridge import run_ns3_transfer


# --------------------------------------------------
# EXPERIMENT CONFIGURATION
# --------------------------------------------------

INPUT_IMAGE = Path("controlled_experiment.jpg")
OUTPUT_DIR = Path("outputs/adaptive_experiment")

PAYLOAD = 1033
RETRIES = 1
TIMEOUT_MS = 500
SEED = 35791

ENHANCEMENT = "hybrid"

RESULT_FILE = OUTPUT_DIR / "adaptive_results.csv"


# These are the configured NS-3 network profiles.
# They are known simulation conditions, not live
# measurements of the user's internet connection.

NETWORK_PROFILES = {
    "good": {
        "bandwidth_mbps": 10.0,
        "delay_ms": 10.0,
        "packet_error": 0.001,
    },
    "moderate": {
        "bandwidth_mbps": 2.0,
        "delay_ms": 50.0,
        "packet_error": 0.02,
    },
    "poor": {
        "bandwidth_mbps": 0.5,
        "delay_ms": 100.0,
        "packet_error": 0.05,
    },
}


# --------------------------------------------------
# ADAPTIVE DECISION ENGINE
# --------------------------------------------------

def select_compression(network):
    """
    Select actual compression settings using
    network bandwidth, delay and packet error rate.
    """

    bandwidth = network["bandwidth_mbps"]
    delay = network["delay_ms"]
    packet_error = network["packet_error"]

    if (
        bandwidth >= 5.0
        and delay < 30.0
        and packet_error < 0.01
    ):
        return {
            "q": 90,
            "r": 1.0,
            "decision": "High quality / low compression",
        }

    elif (
        bandwidth >= 1.0
        and delay < 80.0
        and packet_error < 0.03
    ):
        return {
            "q": 70,
            "r": 0.75,
            "decision": "Balanced compression",
        }

    else:
        return {
            "q": 45,
            "r": 0.50,
            "decision": "Aggressive compression",
        }


# --------------------------------------------------
# VALIDATION
# --------------------------------------------------

if not INPUT_IMAGE.is_file():
    raise FileNotFoundError(
        f"Input image not found: {INPUT_IMAGE}"
    )

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

if RESULT_FILE.exists():
    raise FileExistsError(
        f"{RESULT_FILE} already exists. "
        "Move or rename the old results before rerunning."
    )

original = P.load_rgb(INPUT_IMAGE)
H, W = original.shape[:2]

original_hash = hashlib.sha256(
    INPUT_IMAGE.read_bytes()
).hexdigest()

print("\n========== ADAPTIVE SMART QoS EXPERIMENT ==========")
print("Original image:", INPUT_IMAGE)
print("Dimensions:", W, "x", H)
print("Enhancement:", ENHANCEMENT)


# --------------------------------------------------
# RUN ADAPTIVE EXPERIMENT
# --------------------------------------------------

rows = []

run_ids = {
    "good": 301,
    "moderate": 302,
    "poor": 303,
}

for scenario, network in NETWORK_PROFILES.items():

    print("\n\n========================================")
    print(f"NETWORK: {scenario.upper()}")
    print("========================================")

    # 1. ADAPTIVE DECISION

    settings = select_compression(network)

    q = settings["q"]
    r = settings["r"]

    print("\nNetwork measurements:")
    print(network)

    print("\nAdaptive controller decision:")
    print(settings["decision"])
    print("Selected JPEG quality Q:", q)
    print("Selected resize ratio R:", r)

    # 2. ACTUAL IMAGE COMPRESSION

    start = time.perf_counter()

    jpeg_bytes, sender_decoded = P.transmit(
        original,
        q,
        r,
    )

    compression_ms = (
        time.perf_counter() - start
    ) * 1000

    compressed_path = (
        OUTPUT_DIR / f"compressed_{scenario}.jpg"
    )

    compressed_path.write_bytes(jpeg_bytes)

    compressed_size = len(jpeg_bytes)

    print("\nActual compression:")
    print("Compressed file:", compressed_path)
    print("Compressed bytes:", compressed_size)
    print("Compression time:", round(compression_ms, 2), "ms")
    print("BPP:", round(P.bpp(compressed_size, W, H), 5))

    # 3. ACTUAL NS-3 IMAGE TRANSMISSION

    print("\nStarting actual NS-3 image transmission...")

    network_result = run_ns3_transfer(
        input_path=compressed_path,
        scenario=scenario,
        payload=PAYLOAD,
        retries=RETRIES,
        timeout_ms=TIMEOUT_MS,
        seed=SEED,
        run=run_ids[scenario],
    )

    print("\nNetwork results:")
    print("Transfer complete:", network_result["transfer_complete"])
    print("Byte identical:", network_result["byte_identical"])
    print("Latency:", network_result.get("duration_ms"))
    print("Goodput:", network_result.get("goodput_mbps"))
    print("Retransmissions:", network_result.get("retransmissions"))

    row = {
        "scenario": scenario,
        "bandwidth_mbps": network["bandwidth_mbps"],
        "configured_delay_ms": network["delay_ms"],
        "packet_error_probability": network["packet_error"],
        "selected_q": q,
        "selected_r": r,
        "decision": settings["decision"],
        "compressed_bytes": compressed_size,
        "compression_ms": compression_ms,
        "bpp": P.bpp(compressed_size, W, H),
        "network_latency_ms": network_result.get("duration_ms"),
        "goodput_mbps": network_result.get("goodput_mbps"),
        "retransmissions": network_result.get("retransmissions"),
        "residual_loss": network_result.get("residual_loss"),
        "transfer_complete": network_result["transfer_complete"],
        "byte_identical": network_result["byte_identical"],
    }

    # 4. RECEIVER-SIDE RECONSTRUCTION AND ENHANCEMENT

    if network_result["success_rate"] == 1.0:

        received_path = Path(network_result["output_path"])
        received_bytes = received_path.read_bytes()

        received_hash = hashlib.sha256(
            received_bytes
        ).hexdigest()

        hash_matches = (
            hashlib.sha256(jpeg_bytes).hexdigest()
            == received_hash
        )

        receiver_decoded = P.load_rgb(received_path)

        print("\nReceiver-side hybrid enhancement starting...")

        start = time.perf_counter()

        restored = enhance(
            receiver_decoded,
            q=q,
            r=r,
            out_size=(W, H),
            bgr=False,
            method=ENHANCEMENT,
        )

        enhancement_ms = (
            time.perf_counter() - start
        ) * 1000

        enhanced_path = (
            OUTPUT_DIR / f"enhanced_{scenario}.png"
        )

        Image.fromarray(restored).save(enhanced_path)

        image_ssim = P.ssim_rgb(original, restored)
        image_psnr = P.psnr(original, restored)

        print("\nReceiver results:")
        print("Received JPEG hash matches:", hash_matches)
        print("Enhancement time:", round(enhancement_ms, 2), "ms")
        print("Final SSIM:", round(image_ssim, 6))
        print("Final PSNR:", round(image_psnr, 4), "dB")
        print("Enhanced image:", enhanced_path)

        row.update({
            "jpeg_hash_matches": hash_matches,
            "enhancement_ms": enhancement_ms,
            "final_ssim": image_ssim,
            "final_psnr": image_psnr,
            "enhanced_image": str(enhanced_path),
        })

    else:

        print("\nTransmission failed.")
        print("Receiver enhancement skipped.")

        row.update({
            "jpeg_hash_matches": False,
            "enhancement_ms": None,
            "final_ssim": None,
            "final_psnr": None,
            "enhanced_image": None,
        })

    rows.append(row)


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

df = pd.DataFrame(rows)

df.to_csv(RESULT_FILE, index=False)

print("\n\n========== ADAPTIVE EXPERIMENT COMPARISON ==========")
print(df.to_string(index=False))

print("\nOriginal image SHA-256:", original_hash)
print("Results saved to:", RESULT_FILE)
print("\nAdaptive experiment finished.")
