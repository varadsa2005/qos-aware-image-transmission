"""Does the sender need to know the receiver enhances?  Image side only (mean over the 10 tuning images).
receiver-unaware sender: (q, r) from the SSIM-bpp front with no enhancement; the receiver then applies hybrid.
receiver-aware sender:  (q, r) chosen with hybrid's SSIM.  Compared at equal SSIM targets (bits needed)."""
import json
import numpy as np
import _paths
from smartqos_dl import optimize as O
from fastnd import nondominated3
sur = O.Surrogate(_paths.need_cache())
q = np.arange(10, 96, dtype=float); r = np.round(np.arange(10, 101) / 100.0, 2)
Q, R = [a.ravel() for a in np.meshgrid(q, r, indexing="ij")]
s0, b0, _ = sur(Q, R, np.zeros(len(Q), int))
s2, b2, _ = sur(Q, R, np.full(len(Q), 2))
F0 = np.c_[1 - s0, b0, np.zeros(len(Q))]
unaware = nondominated3(F0)                       # SSIM-bpp front without enhancement
F2 = np.c_[1 - s2, b2, np.zeros(len(Q))]
aware = nondominated3(F2)
out = {"unaware_front_settings": int(unaware.sum()), "aware_front_settings": int(aware.sum()), "targets": {}}
for target in (0.80, 0.85, 0.90, 0.95):
    bu = b2[unaware & (s2 >= target)].min() if (unaware & (s2 >= target)).any() else None
    ba = b2[s2 >= target].min()
    iu = np.where(unaware & (s2 >= target))[0]; ia = np.where(s2 >= target)[0]
    ku = iu[np.argmin(b2[iu])]; ka = ia[np.argmin(b2[ia])]
    out["targets"][str(target)] = dict(bpp_receiver_unaware=round(float(bu), 4), bpp_receiver_aware=round(float(ba), 4),
                                       bits_saved_pct=round(100 * (1 - ba / bu), 2),
                                       unaware_setting=f"q{int(Q[ku])} r{R[ku]:.2f}", aware_setting=f"q{int(Q[ka])} r{R[ka]:.2f}")
print(json.dumps(out, indent=1))
json.dump(out, open(_paths.RESULTS / "receiver_aware.json", "w"), indent=1)
