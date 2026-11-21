import time
import hashlib
from pathlib import Path

import pandas as pd
from PIL import Image

from smartqos_dl import pipeline as P
from smartqos_dl.enhance import enhance
from ns3_bridge import run_ns3_transfer


# ---------- EXPERIMENT CONFIGURATION ----------
INPUT_IMAGE = Path("controlled_experiment.jpg")

Q = 70
R = 0.75
ENHANCEMENT = "hybrid"

PAYLOAD = 1033
RETRIES = 1
TIMEOUT_MS = 500

SEED = 24680
RUN_IDS = {
    "good": 201,
    "moderate": 202,
    "poor": 203,
}

OUTPUT_DIR = Path("outputs/end_to_end")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RESULT_FILE = OUTPUT_DIR / "fixed_config_results.csv"

if not INPUT_IMAGE.is_file():
    raise FileNotFoundError(f"Input image not found: {INPUT_IMAGE}")

if RESULT_FILE.exists():
    raise FileExistsError(
        f"{RESULT_FILE} already exists. Rename it before running again."
    )


# ---------- LOAD ORIGINAL IMAGE ----------
original = P.load_rgb(INPUT_IMAGE)
H, W = original.shape[:2]

print("\n========== END-TO-END EXPERIMENT ==========")
print("Input:", INPUT_IMAGE)
print("Original dimensions:", W, "x", H)
print("Q:", Q, "| R:", R, "| Enhancement:", ENHANCEMENT)


# ---------- RUN THREE NETWORK SCENARIOS ----------
rows = []

for scenario, run_id in RUN_IDS.items():

    print(f"\n\n========== {scenario.upper()} NETWORK ==========")

    # 1. Actually compress and resize the image.
    start = time.perf_counter()
    jpeg_bytes, decoded_sender = P.transmit(original, Q, R)
    compression_ms = (time.perf_counter() - start) * 1000

    compressed_path = OUTPUT_DIR / f"compressed_{scenario}.jpg"
    compressed_path.write_bytes(jpeg_bytes)

    print("Compressed JPEG size:", len(jpeg_bytes), "bytes")
    print("Compression time:", round(compression_ms, 2), "ms")

    # 2. Transmit the ACTUAL compressed JPEG through NS-3.
    network_result = run_ns3_transfer(
        input_path=compressed_path,
        scenario=scenario,
        payload=PAYLOAD,
        retries=RETRIES,
        timeout_ms=TIMEOUT_MS,
        seed=SEED,
        run=run_id,
    )

    print("Transfer complete:", network_result["transfer_complete"])
    print("Byte identical:", network_result["byte_identical"])
    print("Network latency:", network_result["duration_ms"], "ms")
    print("Goodput:", network_result["goodput_mbps"], "Mbps")
    print("Retransmissions:", network_result["retransmissions"])

    row = {
        "scenario": scenario,
        "q": Q,
        "r": R,
        "enhancement": ENHANCEMENT,
        "compressed_bytes": len(jpeg_bytes),
        "compression_ms": compression_ms,
        "network_latency_ms": network_result["duration_ms"],
        "goodput_mbps": network_result["goodput_mbps"],
        "retransmissions": network_result["retransmissions"],
        "residual_loss": network_result["residual_loss"],
        "transfer_complete": network_result["transfer_complete"],
        "byte_identical": network_result["byte_identical"],
    }

    # 3. Decode and enhance the image at the receiver.
    if network_result["success_rate"] == 1.0:

        received_path = Path(network_result["output_path"])

        received_bytes = received_path.read_bytes()

        receiver_decoded = P.load_rgb(received_path)

        start = time.perf_counter()

        restored = enhance(
            receiver_decoded,
            q=Q,
            r=R,
            out_size=(W, H),
            bgr=False,
            method=ENHANCEMENT,
        )

        enhancement_ms = (time.perf_counter() - start) * 1000

        enhanced_path = OUTPUT_DIR / f"enhanced_{scenario}.png"
        Image.fromarray(restored).save(enhanced_path)

        image_ssim = P.ssim_rgb(original, restored)
        image_psnr = P.psnr(original, restored)

        original_hash = hashlib.sha256(jpeg_bytes).hexdigest()
        received_hash = hashlib.sha256(received_bytes).hexdigest()

        print("Enhancement time:", round(enhancement_ms, 2), "ms")
        print("Final image SSIM:", round(image_ssim, 6))
        print("Final image PSNR:", round(image_psnr, 4), "dB")
        print("JPEG SHA-256 matches:", original_hash == received_hash)
        print("Enhanced image saved:", enhanced_path)

        row.update({
            "enhancement_ms": enhancement_ms,
            "final_ssim": image_ssim,
            "final_psnr": image_psnr,
            "jpeg_hash_matches": original_hash == received_hash,
            "enhanced_image": str(enhanced_path),
        })

    else:
        print("Transfer failed. Receiver enhancement skipped.")

        row.update({
            "enhancement_ms": None,
            "final_ssim": None,
            "final_psnr": None,
            "jpeg_hash_matches": False,
            "enhanced_image": None,
        })

    rows.append(row)


# ---------- SAVE RESULTS ----------
df = pd.DataFrame(rows)
df.to_csv(RESULT_FILE, index=False)

print("\n\n========== FINAL COMPARISON ==========")
print(df.to_string(index=False))

print("\nResults saved to:", RESULT_FILE)
print("\nEnd-to-end experiment finished.")
