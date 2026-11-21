"""Analytic model of the team's stop-and-wait transfer (qos-image-transfer-real.cc), for single transfers.
One packet in flight, so no queueing: each attempt costs one RTT if data and ACK both arrive, else the 500 ms timeout.
Data and ACK frames each carry 35 bytes of overhead (5 app + 8 UDP + 20 IPv4 + 2 PPP)."""
import numpy as np
LINKS = {"good": (10e6, 10.0, 0.001), "moderate": (2e6, 50.0, 0.02), "poor": (0.5e6, 100.0, 0.05)}
OVH, TO = 35, 500.0

def transfer_stats(nbytes, payload, retries, scenario):
    """Arrays in -> P(complete), E[duration | complete] in ms, E[wire bytes]; broadcast over inputs."""
    rate, d, p = LINKS[scenario]
    nbytes, payload, retries = np.broadcast_arrays(np.asarray(nbytes, float), np.asarray(payload, float), np.asarray(retries, float))
    n = np.ceil(nbytes / payload)
    last = nbytes - (n - 1) * payload
    rtt = lambda b: 2 * d + 8 * (b + 2 * OVH) / rate * 1000.0
    s = (1 - p) ** 2                                  # data and its ACK both survive
    f = 1 - s
    k = np.arange(4).reshape((-1,) + (1,) * nbytes.ndim)  # failed attempts before success, up to 3 retries
    pk = np.where(k <= retries, f ** k * s, 0.0)      # P(k failures then success)
    p_pkt = pk.sum(0)                                 # P(packet delivered within retries)
    ek = (k * pk).sum(0) / p_pkt                      # E[failures | delivered]
    p_ok = p_pkt ** n
    dur = (n - 1) * rtt(payload) + rtt(last) + n * ek * TO
    wire = (n - 1) * (payload + OVH) * (1 + ek) + (last + OVH) * (1 + ek)
    return p_ok, dur, wire
