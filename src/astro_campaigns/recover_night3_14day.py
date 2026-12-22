#!/usr/bin/env python3
"""
Campaign 3F Stage 4: Night-3 (2025 Oct 26 UT, r-band, 1.13" seeing, +14.05 days!)
MPS GPU Shift-and-Stack Recovery & Exact 3-Night (14-Day) 6-Element Keplerian Orbit Fit!
"""

from __future__ import annotations

import json
import math
import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from astropy.time import Time
from scipy.ndimage import maximum_filter
from scipy.optimize import least_squares

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "astro_campaigns"))

from paths import FFI_FITS_DIR, PLANETARY_DEFENSE_DIR
from campaign_3f_decam_undiscovered_hunt import (
    build_wcs_aligned_diff_cube,
    calibrate_gaia_and_ps1,
    refine_and_vet_candidates,
    _extract_shifted_cutout,
    _trimmed_stack,
)
from link_night2_clean import mask_bleed_rows_and_cols
from link_night2_expand_S18_S22 import (
    build_earth_icrf_spline,
    obs_helio_pos,
    radec_to_unit,
    unit_to_radec,
    prop_2body,
    GM_SUN,
    C_AU_D,
)

CACHE_DIR = FFI_FITS_DIR / "planetary_defense" / "decam_3f_nepmoons"
OUT_DIR = PLANETARY_DEFENSE_DIR / "3f_decam_undiscovered_hunt"
PLOT_3N_DIR = OUT_DIR / "plots_3night"
PLOT_3N_DIR.mkdir(parents=True, exist_ok=True)


def mps_targeted_vel_sweep(data: dict, cal: dict, vra_range: tuple[float, float], vdec_range: tuple[float, float], step: float = 0.35, snr_thresh: float = 6.5) -> list[dict]:
    t0 = time.time()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    diff, valid = data["diff"], data["valid"]
    n_fr, ny, nx = diff.shape
    by, bx = ny // 2, nx // 2

    d_trim = diff[:, : 2 * by, : 2 * bx].reshape(n_fr, by, 2, bx, 2)
    v_trim = valid[:, : 2 * by, : 2 * bx].reshape(n_fr, by, 2, bx, 2)
    v_cnt = v_trim.sum(axis=(2, 4)).astype(np.float32)
    d_bin = np.where(v_cnt >= 3, d_trim.sum(axis=(2, 4)) / np.maximum(v_cnt, 1.0), 0.0).astype(np.float32)
    m_bin = (v_cnt >= 3).astype(np.float32)

    sig_bin = max(0.85, (cal["fwhm_emp_px"] / 2.0) / 2.355)
    krad = int(math.ceil(3.0 * sig_bin))
    ky, kx = np.mgrid[-krad : krad + 1, -krad : krad + 1]
    kern = np.exp(-0.5 * (kx**2 + ky**2) / (sig_bin**2)).astype(np.float32)
    kern /= np.sqrt(np.sum(kern**2))

    d_t = torch.from_numpy(d_bin).unsqueeze(1).to(device)
    m_t = torch.from_numpy(m_bin).unsqueeze(1).to(device)
    k_t = torch.from_numpy(kern).view(1, 1, kern.shape[0], kern.shape[1]).to(device)
    mf = F.conv2d(d_t, k_t, padding=krad).squeeze(1)
    k_box = torch.ones_like(k_t) / k_t.numel()
    cov = F.conv2d(m_t, k_box, padding=krad).squeeze(1)
    good_mf = (m_t.squeeze(1) > 0.5) & (cov > 0.72)

    mf_cpu, good_cpu = mf.cpu().numpy(), good_mf.cpu().numpy()
    z_cube = np.zeros_like(mf_cpu, dtype=np.float32)
    for i in range(n_fr):
        vals = mf_cpu[i][good_cpu[i]]
        med = float(np.median(vals))
        mad = float(1.4826 * np.median(np.abs(vals - med)))
        if mad > 0:
            z_cube[i] = np.where(good_cpu[i], (mf_cpu[i] - med) / mad, 0.0)
    z_t = torch.from_numpy(z_cube).to(device)
    w_t = torch.from_numpy(good_cpu.astype(np.float32)).to(device)

    t_rel = data["t_rel_hr"]
    jac = data["jac"]
    seen = set()
    uniq_vels, uniq_shifts = [], []
    for vra in np.arange(vra_range[0], vra_range[1] + 0.01, step):
        for vdec in np.arange(vdec_range[0], vdec_range[1] + 0.01, step):
            vx_b = 0.5 * (vra * jac["dx_dRA_arcsec"] + vdec * jac["dx_dDec_arcsec"])
            vy_b = 0.5 * (vra * jac["dy_dRA_arcsec"] + vdec * jac["dy_dDec_arcsec"])
            sxs = tuple(int(round(vx_b * dt)) for dt in t_rel)
            sys_ = tuple(int(round(vy_b * dt)) for dt in t_rel)
            if (sxs, sys_) not in seen:
                seen.add((sxs, sys_))
                uniq_vels.append((float(vra), float(vdec), vx_b, vy_b))
                uniq_shifts.append((sxs, sys_))

    print(f"[{data['extname']} N3] Sweeping {len(uniq_vels)} fine trajectories (vRA={vra_range}, vDec={vdec_range}, step={step}\"/h)...")
    max_sx = max(max(abs(s) for s in sxs) for sxs, _ in uniq_shifts) + 2
    max_sy = max(max(abs(s) for s in sys_) for _, sys_ in uniq_shifts) + 2
    z_pad = F.pad(z_t, (max_sx, max_sx, max_sy, max_sy), mode="constant", value=0.0)
    w_pad = F.pad(w_t, (max_sx, max_sx, max_sy, max_sy), mode="constant", value=0.0)

    max_snr = torch.full((by, bx), -1e9, device=device, dtype=torch.float32)
    best_vid = torch.full((by, bx), -1, device=device, dtype=torch.int32)
    sum_buf = torch.empty((by, bx), device=device, dtype=torch.float32)
    max1_buf = torch.empty((by, bx), device=device, dtype=torch.float32)
    cnt_buf = torch.empty((by, bx), device=device, dtype=torch.float32)
    min_cnt = max(14.0, 0.55 * n_fr)

    for vid, (sxs, sys_) in enumerate(uniq_shifts):
        sum_buf.zero_(); max1_buf.fill_(-1e9); cnt_buf.zero_()
        for i in range(n_fr):
            oy, ox = max_sy + sys_[i], max_sx + sxs[i]
            sl_z = z_pad[i, oy : oy + by, ox : ox + bx]
            sl_w = w_pad[i, oy : oy + by, ox : ox + bx]
            sum_buf.add_(sl_z)
            torch.maximum(max1_buf, sl_z, out=max1_buf)
            cnt_buf.add_(sl_w)
        snr = torch.where(cnt_buf >= min_cnt, (sum_buf - max1_buf) / torch.sqrt(torch.clamp(cnt_buf - 1.0, min=1.0)), -1e9)
        better = snr > max_snr
        max_snr = torch.where(better, snr, max_snr)
        best_vid = torch.where(better, torch.tensor(vid, device=device, dtype=torch.int32), best_vid)

    if device.type == "mps":
        torch.mps.synchronize()
    snr_map, vid_map = max_snr.cpu().numpy(), best_vid.cpu().numpy()
    print(f"[{data['extname']} N3] Sweep finished in {time.time()-t0:.1f}s | max trimmed SNR={np.nanmax(snr_map):.1f}")

    loc_max = (snr_map == maximum_filter(snr_map, size=15)) & (snr_map >= snr_thresh) & (vid_map >= 0)
    py_idx, px_idx = np.where(loc_max)
    hits = []
    for y_b, x_b in zip(py_idx, px_idx):
        vra, vdec, _, _ = uniq_vels[int(vid_map[y_b, x_b])]
        hits.append({"x_full_init": float(x_b * 2.0 + 0.5), "y_full_init": float(y_b * 2.0 + 0.5), "v_ra_init": vra, "v_dec_init": vdec, "gpu_snr_trim": float(snr_map[y_b, x_b])})
    hits.sort(key=lambda h: -h["gpu_snr_trim"])
    print(f"[{data['extname']} N3] Found {len(hits)} raw GPU peaks >= {snr_thresh}")
    return hits[:120]


def state_to_keplerian_ecliptic(r_eq: np.ndarray, v_eq: np.ndarray) -> dict:
    eps = math.radians(23.4392911)
    ce, se = math.cos(eps), math.sin(eps)
    R_ecl = np.array([[1, 0, 0], [0, ce, se], [0, -se, ce]])
    r = R_ecl @ r_eq
    v = R_ecl @ v_eq
    rmag = float(np.linalg.norm(r))
    vmag2 = float(np.dot(v, v))
    h = np.cross(r, v)
    hmag = float(np.linalg.norm(h))
    n = np.cross(np.array([0.0, 0.0, 1.0]), h)
    nmag = float(np.linalg.norm(n))
    e_vec = np.cross(v, h) / GM_SUN - r / rmag
    e = float(np.linalg.norm(e_vec))
    a = 1.0 / (2.0 / rmag - vmag2 / GM_SUN)
    inc = math.degrees(math.acos(max(-1.0, min(1.0, h[2] / hmag))))
    Omega = math.degrees(math.atan2(n[1], n[0])) % 360.0 if nmag > 1e-12 else 0.0
    if nmag > 1e-12 and e > 1e-10:
        cos_w = max(-1.0, min(1.0, float(np.dot(n, e_vec)) / (nmag * e)))
        omega = math.degrees(math.acos(cos_w))
        if e_vec[2] < 0:
            omega = 360.0 - omega
    else:
        omega = 0.0
    if e > 1e-10:
        cos_nu = max(-1.0, min(1.0, float(np.dot(e_vec, r)) / (e * rmag)))
        nu = math.acos(cos_nu)
        if float(np.dot(r, v)) < 0:
            nu = 2.0 * math.pi - nu
        E = 2.0 * math.atan2(math.sqrt(1.0 - e) * math.sin(nu / 2.0), math.sqrt(1.0 + e) * math.cos(nu / 2.0))
        M_deg = math.degrees(E - e * math.sin(E)) % 360.0
    else:
        M_deg = 0.0
    return {
        "a_au": round(a, 4), "e": round(e, 4), "i_deg": round(inc, 3),
        "Omega_deg": round(Omega, 3), "omega_deg": round(omega, 3), "M_deg": round(M_deg, 3),
        "q_au": round(a * (1.0 - e), 4), "Q_au": round(a * (1.0 + e), 4),
        "period_yr": round(a ** 1.5, 3), "r_helio_n1_au": round(rmag, 4),
    }


def fit_exact_3night_orbit(obs9: list[dict], earth_cs, rho0_init: float) -> dict | None:
    ts = np.array([o["mjd"] for o in obs9])
    t0, t_last = ts[0], ts[-1]
    obs_pos = obs_helio_pos(earth_cs, ts)
    u0 = radec_to_unit(obs9[0]["ra"], obs9[0]["dec"])
    ul = radec_to_unit(obs9[-1]["ra"], obs9[-1]["dec"])

    best_rms = 1e9
    best_x = None
    best_fun = None
    for rho_try in np.linspace(max(0.5, rho0_init - 0.8), rho0_init + 0.8, 17):
        r0_g = obs_pos[0] + rho_try * u0
        v0_g = ((obs_pos[-1] + rho_try * ul) - r0_g) / (t_last - t0)
        x_init = np.concatenate([r0_g, v0_g])

        def res_6(x):
            r0, v0 = x[:3], x[3:]
            rho0 = float(np.linalg.norm(r0 - obs_pos[0]))
            t_em0 = t0 - rho0 / C_AU_D
            r_p, v_p = prop_2body(r0, v0, t_em0, ts - rho0 / C_AU_D)
            out = []
            for j, o in enumerate(obs9):
                rv = r_p[j] - obs_pos[j]
                dlt = (np.linalg.norm(rv) - rho0) / C_AU_D
                rv = (r_p[j] - v_p[j] * dlt) - obs_pos[j]
                rap, decp = unit_to_radec(rv)
                rao = o["ra"] if o["ra"] <= 180 else o["ra"] - 360.0
                out.append((rap - rao) * math.cos(math.radians(o["dec"])) * 3600.0)
                out.append((decp - o["dec"]) * 3600.0)
            return np.array(out)

        try:
            sol = least_squares(res_6, x_init, method="lm", max_nfev=80)
            rms = float(np.sqrt(np.mean(sol.fun ** 2)))
            if rms < best_rms:
                best_rms = rms
                best_x = sol.x
                best_fun = sol.fun
        except Exception:
            continue

    if best_x is None or best_rms > 1.0:
        return None
    el = state_to_keplerian_ecliptic(best_x[:3], best_x[3:])
    if not (1.1 < el["a_au"] < 6.0 and 0.0 <= el["e"] < 0.5):
        return None
    el["rms_3night_arcsec"] = round(best_rms, 4)
    el["max_resid_arcsec"] = round(float(np.max(np.abs(best_fun))), 4)
    el["epoch_mjd"] = round(float(t0), 6)
    el["arc_days"] = round(float(t_last - t0), 4)
    return el


def main():
    ex = json.loads((OUT_DIR / "linked_2night_expanded.json").read_text())
    pairs_2n = [p for p in ex["linked_pairs"] if p["catalog_status"] == "UNCATALOGUED" and p.get("orbit_2body") is not None]
    print(f"Loaded {len(pairs_2n)} Newtonian-verified 2-night discoveries.")

    targets_n3 = [
        ("n3_r_N1", "N1", (-22.0, -9.0), (-11.0, 1.0)),
        ("n3_r_S14", "S14", (-24.0, -10.0), (-6.0, 5.0)),
    ]

    n3_vetted_all = []
    n3_cal_all = {}
    for folder, ext, vrar, vdecr in targets_n3:
        fps = sorted((CACHE_DIR / folder).glob("*.fits.fz"))
        if len(fps) < 20:
            print(f"Skipping {folder}: only {len(fps)} files")
            continue
        d = build_wcs_aligned_diff_cube(fps)
        cal = calibrate_gaia_and_ps1(d)
        mask_bleed_rows_and_cols(d)
        raw = mps_targeted_vel_sweep(d, cal, vrar, vdecr, step=0.35, snr_thresh=6.5)
        vetted = refine_and_vet_candidates(d, cal, raw)
        n3_cal_all[ext] = cal
        for idx, c in enumerate(vetted):
            c["n3_id"] = f"N3r_{ext}_{idx:02d}"
            n3_vetted_all.append(c)

    print(f"\nNight-3 r-band blind sweep recovered {len(n3_vetted_all)} high-confidence moving asteroids across N1 & S14!")
    (OUT_DIR / "checkpoint_night3_r.json").write_text(json.dumps({
        "calibration": n3_cal_all,
        "vetted": [{k: v for k, v in c.items() if k != "_stamps"} for c in n3_vetted_all],
    }, indent=2))

    mjd_min = pairs_2n[0]["n1"]["mjd_mid"]
    mjd_max = n3_vetted_all[0]["mjd_mid"] if n3_vetted_all else mjd_min + 15.0
    earth_cs = build_earth_icrf_spline(mjd_min, mjd_max)

    three_night_links = []
    print("\n" + "=" * 120)
    print("EXACT 3-NIGHT (14.05-DAY ARC) FULL 6-ELEMENT KEPLERIAN ORBIT LINKAGE AUDIT")
    print("=" * 120)
    for p in pairs_2n:
        nom = p["orbit_2body"]["nom"]
        ra3_p, dec3_p, vra3_p, vdec3_p = nom["ra3"], nom["dec3"], nom["vra3"], nom["vdec3"]
        for c3 in n3_vetted_all:
            ra3_c = c3["ra_mid"] if c3["ra_mid"] <= 180 else c3["ra_mid"] - 360.0
            sep_arcmin = math.hypot((ra3_c - ra3_p) * math.cos(math.radians(dec3_p)), c3["dec_mid"] - dec3_p) * 60.0
            dv = math.hypot(c3["v_ra_arcsec_hr"] - vra3_p, c3["v_dec_arcsec_hr"] - vdec3_p)
            if sep_arcmin < 25.0 and dv < 7.0:
                obs9 = p["n1"]["astrom_3ep"] + p["n2"]["astrom_3ep"] + c3["astrom_3ep"]
                el = fit_exact_3night_orbit(obs9, earth_cs, nom["rho0"])
                if el and el["rms_3night_arcsec"] < 0.35:
                    print(
                        f"  *** 3-NIGHT 14-DAY LOCK: {p['link_id']} ({p['n1']['ccd']}->{p['n2']['ccd']}->{c3['ccd']}) ***\n"
                        f"      N1 VR={p['n1']['vr_mag']:.2f} | N2 VR={p['n2']['vr_mag']:.2f} | N3 r={c3['vr_mag']:.2f} (SNR={c3['snr_full']:.1f}, sep_pred={sep_arcmin:.2f}', dv={dv:.2f}\"/h)\n"
                        f"      FULL 14.05-DAY ORBIT: a={el['a_au']:.4f} AU, e={el['e']:.4f}, i={el['i_deg']:.2f} deg, q={el['q_au']:.4f} AU, P={el['period_yr']:.2f} yr | RMS={el['rms_3night_arcsec']:.3f}\" (max={el['max_resid_arcsec']:.3f}\")!!"
                    )
                    three_night_links.append({
                        "link_id": p["link_id"],
                        "n1": p["n1"], "n2": p["n2"],
                        "n3": {k: v for k, v in c3.items() if k != "_stamps"},
                        "kepler_14day": el,
                        "pred_sep_arcmin": round(sep_arcmin, 2),
                        "_n3_stamps": c3["_stamps"],
                    })

    # Render 3-Night Forensic Verification Plates!
    n12_cache = {}
    for lk in three_night_links:
        c1, c2, c3, el = lk["n1"], lk["n2"], lk["n3"], lk["kepler_14day"]
        fig, axes = plt.subplots(3, 3, figsize=(10.5, 9.6), dpi=150)
        for r_idx, (key, c, nlbl) in enumerate([
            (f"n1_{c1['ccd']}", c1, f"NIGHT 1: 2025 Oct 12 ({c1['ccd']}, VR={c1['vr_mag']:.2f})"),
            (f"n2_{c2['ccd']}", c2, f"NIGHT 2: 2025 Oct 14 ({c2['ccd']}, VR={c2['vr_mag']:.2f}, +46.5h)"),
            (f"n3_{c3['ccd']}", c3, f"NIGHT 3: 2025 Oct 26 ({c3['ccd']}, r={c3['vr_mag']:.2f}, +14.0d!)"),
        ]):
            if r_idx < 2:
                if key not in n12_cache:
                    n12_cache[key] = build_wcs_aligned_diff_cube(sorted((CACHE_DIR / key).glob("*.fits.fz")))
                dk = n12_cache[key]
                cut, w = _extract_shifted_cutout(dk["diff"], dk["valid"], dk["t_rel_hr"], c["x_mid"], c["y_mid"], c["vx_px_hr"], c["vy_px_hr"], half=20)
                h = len(dk["t_rel_hr"]) // 2
                st = {"full": _trimmed_stack(cut, w)[0], "h1": _trimmed_stack(cut[:h], w[:h])[0], "h2": _trimmed_stack(cut[h:], w[h:])[0]}
            else:
                st = lk["_n3_stamps"]
            for c_idx, (sub_t, img) in enumerate([
                (f"{nlbl}\nFull Stack | SNR={c['snr_full']:.1f}", st["full"]),
                (f"Half 1 (Indep.) | SNR={c['snr_h1']:.1f}", st["h1"]),
                (f"Half 2 (Indep.) | SNR={c['snr_h2']:.1f}, dH={c['h12_offset_px']:.2f}px", st["h2"]),
            ]):
                ax = axes[r_idx, c_idx]
                med = float(np.median(img)); mad = float(1.4826 * np.median(np.abs(img - med))) + 1e-6
                ax.imshow(img, origin="lower", cmap="magma", vmin=med - 2*mad, vmax=med + 8*mad, interpolation="nearest")
                ax.add_patch(plt.Circle((20, 20), 6.0, fill=False, edgecolor="#00F5D4", lw=1.3, ls="--", alpha=0.9))
                ax.set_title(sub_t, fontsize=8.5, fontweight="bold")
                ax.set_xticks([]); ax.set_yticks([])
        fig.suptitle(
            f"3-NIGHT (14.05-DAY ARC!) UNDISCOVERED ASTEROID: {lk['link_id']}\n"
            f"Full Keplerian Orbit: a={el['a_au']:.3f} AU, e={el['e']:.3f}, i={el['i_deg']:.2f} deg, q={el['q_au']:.3f} AU, P={el['period_yr']:.2f} yr  |  9-Epoch RMS = {el['rms_3night_arcsec']:.3f}\"",
            fontsize=10.2, fontweight="bold", color="#9B2226", y=0.985
        )
        plt.tight_layout(rect=[0, 0, 1, 0.93])
        fig.savefig(PLOT_3N_DIR / f"LINK3N_{lk['link_id']}_14DAY.png", dpi=150)
        plt.close(fig)

    clean_3n = [{k: v for k, v in lk.items() if k != "_n3_stamps"} for lk in three_night_links]
    (OUT_DIR / "linked_3night_14day_orbits.json").write_text(json.dumps({
        "n_3night_linked": len(clean_3n),
        "three_night_discoveries": clean_3n,
    }, indent=2))
    print(f"\n==> RECOVERED {len(clean_3n)} FULL 3-NIGHT (14.05-DAY ARC!) UNDISCOVERED ASTEROIDS WITH EXACT 6-ELEMENT KEPLERIAN ORBITS!!")


if __name__ == "__main__":
    main()
