"""Is joint (sender + transport + receiver) optimisation worth it under the team's complete-or-fail ARQ?
Every design is scored with the same joint objectives as joint_exact.py and compared, per scenario, with the
exact joint front (hypervolume share, normalised between the joint front's ideal and nadir points).
Designs restrict which settings may be combined:
  joint               all q, r, e, payload, retries                         (exact reference)
  image front + tx    (q, r, e) only from the image-side front, any transport  -> is the problem separable?
  e=none front + tx   (q, r) chosen for an unenhanced receiver, any e and transport -> sender unaware of receiver
  fixed transport     any (q, r, e), payload 1033 and 1 retry (team's controller)
  S1 + fixed tx       image-side front with payload 1033, 1 retry (today's optimiser + team transport)
  no enhancement      e = none only, everything else free
  hybrid only         e = hybrid only, everything else free
Plus the team's threshold controller point per scenario against the joint front."""
import json, time
import numpy as np
import _paths
from smartqos_dl import optimize as O
from audited_optimizers import Normaliser, raw_objectives
from sw_model import transfer_stats
from fastnd import nondominated3
PIX = 768 * 512
sur = O.Surrogate(_paths.need_cache())
REF = np.full(3, 1.1)

def joint_obj(q, r, e, pay, ret, sc):
    s, b, t = sur.per_image(q, r, e)
    p_ok, dur, wire = transfer_stats(b * PIX / 8.0, pay[:, None], ret[:, None], sc)
    return np.stack([1 - (p_ok * s).mean(1), dur.mean(1) + t.mean(1), (wire * 8 / PIX).mean(1)], 1)

def eval_set(Gimg, PAYS, RETS, sc):
    """Gimg: (n, 3) image settings; every combination with the given transports."""
    T = np.array(np.meshgrid(np.arange(len(Gimg)), PAYS, RETS, indexing="ij")).reshape(3, -1).T
    I = T[:, 0].astype(int)
    out = []
    for i in range(0, len(T), 50000):
        sl = slice(i, i + 50000)
        out.append(joint_obj(Gimg[I[sl], 0], Gimg[I[sl], 1], Gimg[I[sl], 2].astype(int), T[sl, 1], T[sl, 2], sc))
    return np.vstack(out)

q = np.arange(10, 96, dtype=float); r = np.round(np.arange(10, 101) / 100.0, 2)
GI = np.array(np.meshgrid(q, r, np.arange(3), indexing="ij")).reshape(3, -1).T          # 23,478 image settings
s, b, t = sur(GI[:, 0], GI[:, 1], GI[:, 2].astype(int))
FI = raw_objectives(s, b, t)
img_front = GI[nondominated3(FI)]
none = GI[GI[:, 2] == 0]; s0, b0, t0 = sur(none[:, 0], none[:, 1], none[:, 2].astype(int))
none_front_qr = none[nondominated3(raw_objectives(s0, b0, t0))][:, :2]
none_front_any_e = np.vstack([np.c_[none_front_qr, np.full(len(none_front_qr), e)] for e in range(3)])
PAY, RET = np.array([256, 512, 768, 1024, 1200], float), np.arange(4, dtype=float)
CTRL = {"good": (90, 1.0), "moderate": (70, 0.75), "poor": (45, 0.5)}
print("image-side front", len(img_front), "settings; e=none front", len(none_front_qr), flush=True)

res = {"image_front_settings": int(len(img_front)), "none_front_settings": int(len(none_front_qr))}
for sc in ("good", "moderate", "poor"):
    t0_ = time.time()
    FJ = eval_set(GI, PAY, RET, sc)
    front = FJ[nondominated3(FJ)]; norm = Normaliser(front); hv_ref = O.hv3d(norm(front), REF)
    hv = lambda A: float(O.hv3d(norm(A[nondominated3(A)]), REF) / hv_ref)  # noqa: E731
    designs = {
        "image front + any transport": (img_front, PAY, RET),
        "e=none front, any e, any transport": (none_front_any_e, PAY, RET),
        "any image setting, fixed transport (1033 B, 1 retry)": (GI, np.array([1033.0]), np.array([1.0])),
        "image front, fixed transport (today's S1 + team transport)": (img_front, np.array([1033.0]), np.array([1.0])),
        "no enhancement (e = none)": (GI[GI[:, 2] == 0], PAY, RET),
        "hybrid only (e = hybrid)": (GI[GI[:, 2] == 2], PAY, RET),
    }
    row = {"joint_front_points": int(len(front)), "designs": {}}
    for name, (G, P_, R_) in designs.items():
        F = eval_set(G, P_, R_, sc)
        row["designs"][name] = dict(candidates=int(len(G) * len(P_) * len(R_)), hv_share=round(hv(F), 4))
    # the team's threshold controller: one setting, hybrid, 1033 B, 1 retry
    cq, cr = CTRL[sc]
    fc = joint_obj(np.array([cq], float), np.array([cr]), np.array([2]), np.array([1033.0]), np.array([1.0]), sc)[0]
    ok = (FJ[:, 1] <= fc[1]) & (FJ[:, 2] <= fc[2])               # no slower and no more bits than the controller
    best_q = FJ[ok][:, 0].min()
    same_q = FJ[FJ[:, 0] <= fc[0]]                                   # at least the controller's expected SSIM
    row["controller"] = dict(setting=f"q{cq} r{cr} hybrid, 1033 B, 1 retry",
                             expected_ssim=round(1 - fc[0], 4), latency_ms=round(fc[1], 1), wire_bpp=round(fc[2], 4),
                             best_expected_ssim_no_slower_no_more_bits=round(1 - best_q, 4),
                             min_latency_ms_at_same_or_better_ssim=round(same_q[:, 1].min(), 1),
                             min_wire_bpp_at_same_or_better_ssim=round(same_q[:, 2].min(), 4))
    row["seconds"] = round(time.time() - t0_, 1)
    res[sc] = row
    print(sc, json.dumps(row), flush=True)
json.dump(res, open(_paths.RESULTS / "joint_vs_decoupled.json", "w"), indent=1)
