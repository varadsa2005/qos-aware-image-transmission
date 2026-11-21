# QoS-Aware Image Transmission

## Project Overview

This project investigates Quality of Service (QoS) under different network conditions as a foundation for an adaptive image transmission framework.

The current networking phase uses NS-3 simulations to study how bandwidth, propagation delay, packet errors, and queue limitations affect network performance.

## Current Implementation

### 1. Point-to-Point Network Experiments

Implemented in `scratch/qos-scenarios.cc`.

Three network scenarios are configured:

| Scenario | Bandwidth | Propagation Delay | Packet Error Probability |
|---|---:|---:|---:|
| Good | 10 Mbps | 10 ms | 0.1% |
| Moderate | 2 Mbps | 50 ms | 2% |
| Poor | 0.5 Mbps | 100 ms | 5% |

The simulation uses UDP traffic with 1,000 packets of 1,024 bytes each, transmitted at 1 ms intervals.

An explicit DropTail queue with a maximum size of 100 packets is configured.

Five randomized runs were conducted for each scenario.

### 2. Wi-Fi Experiments

Implemented in the following files:

- `scratch/qos-wifi.cc`
- `scratch/qos-wifi-baseline-working.cc`
- `scratch/qos-wifi-phyerror-2pct.cc`

These experiments investigate packet reception errors and MAC-layer transmission behavior in an IEEE 802.11g ad hoc network.

## Performance Metrics

The experiments collect:

- Throughput
- Average end-to-end delay
- Jitter
- Packet Delivery Ratio (PDR)
- Packet Loss Ratio (PLR)
- Transmitted and received packet counts

## Preliminary Point-to-Point Results

Mean results across five randomized runs:

| Metric | Good | Moderate | Poor |
|---|---:|---:|---:|
| Throughput (Mbps) | 8.3256 | 1.9283 | 0.4662 |
| Delay (ms) | 10.8432 | 1276.0976 | 3097.8312 |
| Jitter (ms) | 0.0000 | 3.0186 | 15.1201 |
| PDR (%) | 99.9000 | 78.0200 | 37.6400 |
| PLR (%) | 0.1000 | 21.9800 | 62.3600 |

The offered application traffic is approximately 8.192 Mbps. It exceeds the configured bandwidth in the moderate and poor scenarios, resulting in congestion and packet loss.

The observed packet loss combines queue-related drops and configured packet errors; these sources have not yet been independently quantified.

## Experiment Results and Analysis

The `results/` directory contains:

- `scenario_runs/` — Raw outputs from all 15 experiments.
- `queue_validation/` — Additional validation runs.
- `scenario_results.csv` — Extracted experiment-level data.
- `scenario_summary.csv` — Mean and standard deviation summaries.
- `parse_scenarios.py` — Raw output extraction script.
- `analyze_scenarios.py` — Statistical analysis script.
- `plot_scenarios.py` — Graph generation script.
- `graphs/` — Generated performance graphs.

## Reproducibility

The simulations were conducted using NS-3 version 3.49.

To reproduce the Point-to-Point experiments:

1. Place `qos-scenarios.cc` in the NS-3 `scratch/` directory.
2. Build NS-3.
3. Run each scenario with different random run numbers.

Example:

```bash
./ns3 build
./ns3 run "scratch/qos-scenarios --scenario=good --RngRun=1"
./ns3 run "scratch/qos-scenarios --scenario=moderate --RngRun=1"
./ns3 run "scratch/qos-scenarios --scenario=poor --RngRun=1"
```

## Adaptive Image Transmission Framework

The project has been extended with a Python-based adaptive image transmission pipeline integrated with NS-3.

### Architecture

The adaptive pipeline follows these stages:

1. Load the original RGB image.
2. Obtain the configured network profile.
3. Select JPEG quality (Q) and resize ratio (R).
4. Resize and compress the actual image into JPEG format.
5. Packetize and transmit the compressed JPEG through NS-3.
6. Reconstruct the JPEG at the receiver.
7. Apply hybrid image enhancement.
8. Evaluate image quality and network performance.

### Adaptive Compression Controller

Implemented in:

- `scripts/run_adaptive_end_to_end.py`

The controller uses bandwidth, propagation delay and packet error probability to select compression parameters.

| Network | Bandwidth | Delay | Packet Error | Q | R |
|---|---:|---:|---:|---:|---:|
| Good | 10 Mbps | 10 ms | 0.001 | 90 | 1.00 |
| Moderate | 2 Mbps | 50 ms | 0.02 | 70 | 0.75 |
| Poor | 0.5 Mbps | 100 ms | 0.05 | 45 | 0.50 |

These are threshold-based initial decision rules using predefined NS-3 profiles. They do not represent automatic live internet measurements.

### Image Compression

Implemented in:

- `smartqos_dl/pipeline.py`

The sender performs image resizing using OpenCV and JPEG encoding using Pillow.

The selected Q and R values are applied to the actual input image, producing different JPEG files for different network conditions.

### NS-3 Image Transmission

Implemented in:

- `ns3_bridge.py`
- `scratch/qos-image-transfer-real.cc`

The Python bridge invokes the NS-3 C++ simulation to transmit the actual compressed JPEG file.

The transmission implementation includes packetization, sequence numbers, acknowledgements and retransmission support.

The experiment uses:

- Packet payload: 1033 bytes
- Maximum retransmissions: 1
- ACK timeout: 500 ms

### Receiver-Side Image Enhancement

Implemented in:

- `smartqos_dl/enhance.py`

The receiver reconstructs and decodes the received JPEG, then applies the hybrid enhancement method.

Model artifacts:

- `outputs/checkpoints/H_core.npz`
- `outputs/tuning/hybrid_params.json`

The enhanced image is restored to the original image dimensions.

### Image Quality and Network Metrics

The framework evaluates:

- SSIM (Structural Similarity Index)
- PSNR (Peak Signal-to-Noise Ratio)
- BPP (Bits Per Pixel)
- Compression time
- Enhancement time
- Network latency
- Goodput
- Retransmissions
- Residual loss
- JPEG file integrity

### Adaptive Experiment Results

The initial adaptive pilot experiment produced the following results:

| Metric | Good | Moderate | Poor |
|---|---:|---:|---:|
| Selected Q | 90 | 70 | 45 |
| Selected R | 1.00 | 0.75 | 0.50 |
| Compressed size (bytes) | 38876 | 17325 | 6376 |
| BPP | 2.3270 | 1.0370 | 0.3816 |
| Network latency (ms) | 793.23 | 1774.06 | 2009.86 |
| Goodput (Mbps) | 0.3921 | 0.0781 | 0.0254 |
| Retransmissions | 0 | 0 | 1 |
| Final SSIM | 0.9916 | 0.9124 | 0.7568 |
| Final PSNR (dB) | 39.96 | 29.92 | 25.06 |

All three JPEG transmissions completed successfully, and the received JPEG files were verified byte-for-byte against the transmitted files.

These results are from an initial single-run pilot experiment and should not be interpreted as statistically validated performance.

### Adaptive Experiment Artifacts

The `outputs/adaptive_experiment/` directory contains:

- `adaptive_results.csv` — Experimental metrics.
- `compressed_good.jpg` — Good-network compressed image.
- `compressed_moderate.jpg` — Moderate-network compressed image.
- `compressed_poor.jpg` — Poor-network compressed image.
- `enhanced_good.png` — Good-network receiver output.
- `enhanced_moderate.png` — Moderate-network receiver output.
- `enhanced_poor.png` — Poor-network receiver output.

The `outputs/end_to_end/` directory contains results from the earlier fixed-configuration experiment.

### Python Installation

Create and activate a Python virtual environment, then install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### NS-3 Configuration

Install and build a compatible NS-3 environment separately.

The current Python bridge expects NS-3 at:

`~/Documents/ns3-work/ns-3-dev`

If NS-3 is installed elsewhere, update the `NS3_DIR` setting in `ns3_bridge.py`.

Copy `scratch/qos-image-transfer-real.cc` into the NS-3 installation's `scratch/` directory and build NS-3.

### Running the Experiments

From the project root:

Run the adaptive end-to-end experiment:

```bash
PYTHONPATH=. python scripts/run_adaptive_end_to_end.py
```

Run the earlier fixed-configuration experiment:

```bash
PYTHONPATH=. python scripts/run_end_to_end_experiment.py
```

The adaptive experiment writes its results to:

`outputs/adaptive_experiment/`

Existing experiment results are protected from accidental overwriting.

### Current Limitations and Future Work

- Network conditions currently come from predefined NS-3 profiles rather than live internet measurements.
- Compression settings use initial threshold-based rules and are not yet optimized.
- Repeated experiments and statistical validation are required.
- Fixed-versus-adaptive performance comparisons remain to be completed.
- Live network feedback and automatic adaptation to changing conditions are future extensions.
