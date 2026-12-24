"""pub46 RV1 check B analysis (CPU; numpy): donor S / C / S+C at the fact-line boundary, masked arm, n = 0 / 2 / 8 in the GDN and DeltaNet ladders (ZK4 draw A items).
Registered quantities ([record pub46_RV1, not released] B.3): per arm X, h = m(hid_id), d_X, r_X (Frobenius-matched control), drop_X = h - d_X, C_X = r_X - d_X, averaged over the
primary gaps 128 / 512 / 1,024 per fact; R_X = C_X(n) / C_S(pure); dR = R_SC - R_S with paired bootstrap over facts (2,000, seed 38499, same indices across a family's models).
Outputs <dir>/an_conv.json and an_conv.txt."""
import argparse, json
from pathlib import Path
import numpy as np

FAM = {"gdn": [("g13", 0), ("h121", 2), ("h31", 8)], "dn": [("d13", 0), ("d121", 2), ("d31", 8)]}
PRIM = [1, 2, 3]
BOOT, BSEED = 2000, 38499
ARMS = {"S": ("hid_sw", "hid_rsw"), "C": ("hid_swC", "hid_rC"), "SC": ("hid_swSC", "hid_rSC")}
L = []


def p(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); L.append(s)


def ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def label(pt, lo, hi):
    if pt >= 0.05 and lo > 0:
        return "S_ONLY_UNDERSTATES"
    if lo >= -0.05 and hi <= 0.05:
        return "NO_MATERIAL_DIFFERENCE"
    return "UNRESOLVED"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="results/amplitude_and_conv_checks"); a = ap.parse_args()
    d = Path(a.dir)
    res = {}
    for fam, models in FAM.items():
        M = {}
        for tag, r in models:
            meta = json.load(open(d / f"conv_{tag}_A.json")); z = np.load(d / f"conv_{tag}_A.npz")
            assert meta["checks_pass"], (tag, meta["checks"])
            cn = meta["conds"]; mg = z["LG"][..., 0] - z["LG"][..., 1]                   # [items, gaps, conds]
            M[tag] = dict(r=r, m={c: mg[:, :, k] for k, c in enumerate(cn)}, checks=meta["checks"], n=meta["n_items"], DC0=z["DC0"], D0=z["D0"])
        n = M[models[0][0]]["n"]
        idx = np.random.default_rng(BSEED).integers(0, n, size=(BOOT, n))
        pure = models[0][0]

        def per_fact(tag, arm, gi=PRIM, ctrl=None):
            mm = M[tag]["m"]; sw, rc = ARMS[arm]
            if ctrl:
                rc = ctrl
            h = mm["hid_id"][:, gi].mean(1); dd = mm[sw][:, gi].mean(1); rr = mm[rc][:, gi].mean(1)
            return h, dd, rr
        den_f = (lambda h, dd, rr: rr - dd)(*per_fact(pure, "S"))
        den_m = (lambda h, dd, rr: rr - dd)(*per_fact(pure, "S", ctrl="hid_rswm"))
        out = {}
        for tag, r in models:
            row = dict(r=r, checks=M[tag]["checks"], conv_disp_norm=float(M[tag]["DC0"].mean()), state_disp_norm=float(M[tag]["D0"].mean()))
            Rb = {}
            for arm in ARMS:
                h, dd, rr = per_fact(tag, arm)
                C = rr - dd
                row[arm] = dict(h=float(h.mean()), d=float(dd.mean()), r=float(rr.mean()), drop=float((h - dd).mean()), drop_ci=ci((h - dd)[idx].mean(1)),
                                C=float(C.mean()), C_ci=ci(C[idx].mean(1)), R=float(C.mean() / den_f.mean()), R_ci=ci(C[idx].mean(1) / den_f[idx].mean(1)),
                                share_host_margin_pos=float((h > 0).mean()))
                Rb[arm] = C[idx].mean(1) / den_f[idx].mean(1)
                own = (lambda h_, d_, r_: r_ - d_)(*per_fact(pure, arm))
                row[arm]["R_own"] = float(C.mean() / own.mean()) if abs(own.mean()) > 1e-6 else None
                row[arm]["per_gap_C"] = {str(g): float((M[tag]["m"][ARMS[arm][1]][:, gi] - M[tag]["m"][ARMS[arm][0]][:, gi]).mean()) for gi, g in enumerate([0, 128, 512, 1024])}
                row[arm]["per_gap_drop"] = {str(g): float((M[tag]["m"]["hid_id"][:, gi] - M[tag]["m"][ARMS[arm][0]][:, gi]).mean()) for gi, g in enumerate([0, 128, 512, 1024])}
                h0, d0, r0 = per_fact(tag, arm, gi=[0])
                row[arm]["gap0"] = dict(drop=float((h0 - d0).mean()), C=float((r0 - d0).mean()))
            # ZK4 continuity: S with the read-matched control, normalised by the pure model's read-matched C (ZK4's registered R)
            h, dd, rr = per_fact(tag, "S", ctrl="hid_rswm")
            row["S_rswm"] = dict(r=float(rr.mean()), C=float((rr - dd).mean()), R_zk4=float((rr - dd).mean() / den_m.mean()), R_zk4_ci=ci((rr - dd)[idx].mean(1) / den_m[idx].mean(1)))
            dR = Rb["SC"] - Rb["S"]
            pt = row["SC"]["R"] - row["S"]["R"]
            row["dR_SC_minus_S"] = dict(point=float(pt), ci=ci(dR), label=label(pt, *ci(dR)) if r > 0 else None)
            row["ratio_SC_over_S"] = float(row["SC"]["R"] / row["S"]["R"])
            row["ratio_SC_over_S_ci"] = ci(Rb["SC"] / Rb["S"])
            row["dR_C_alone"] = dict(point=row["C"]["R"], ci=row["C"]["R_ci"])
            out[tag] = row
        res[fam] = out
    json.dump(res, open(d / "an_conv.json", "w"), indent=1)
    p("Check B: masked arm, ZK4 draw A (32 facts), primary gaps 128 / 512 / 1,024; logits; R = C_X / C_S(pure) (Frobenius-matched controls); 95 % CI over facts")
    for fam, out in res.items():
        p(f"== {fam}")
        for tag, x in out.items():
            p(f"{tag} (n = {x['r']}): host h {x['S']['h']:.2f} (share > 0: {x['S']['share_host_margin_pos']:.2f}) | ZK4 R (rswm) {x['S_rswm']['R_zk4']:.3f} [{x['S_rswm']['R_zk4_ci'][0]:.3f}, {x['S_rswm']['R_zk4_ci'][1]:.3f}]")
            for arm in ARMS:
                y = x[arm]
                p(f"   {arm:>2}: d {y['d']:.2f}  r {y['r']:.2f}  drop h-d {y['drop']:.2f} [{y['drop_ci'][0]:.2f}, {y['drop_ci'][1]:.2f}]  C r-d {y['C']:.2f} [{y['C_ci'][0]:.2f}, {y['C_ci'][1]:.2f}]  "
                  f"R {y['R']:.3f} [{y['R_ci'][0]:.3f}, {y['R_ci'][1]:.3f}]  gap0 drop {y['gap0']['drop']:.2f}  per-gap C {y['per_gap_C']}")
            dr = x["dR_SC_minus_S"]
            p(f"   dR = R_SC - R_S = {dr['point']:+.3f} [{dr['ci'][0]:+.3f}, {dr['ci'][1]:+.3f}]  label {dr['label']}  |  R_SC / R_S = {x['ratio_SC_over_S']:.2f} "
              f"[{x['ratio_SC_over_S_ci'][0]:.2f}, {x['ratio_SC_over_S_ci'][1]:.2f}]  | checks {x['checks']}")
    open(d / "an_conv.txt", "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
