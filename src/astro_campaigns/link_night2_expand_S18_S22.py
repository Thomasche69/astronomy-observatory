#!/usr/bin/env python3
"""
Campaign 3F Stage 3: Expand Independent Night-2 (2025-10-14, 1.16" seeing) Blind MPS GPU
Recovery to CCDs S18 & S22, Combine All 4 Night-2 CCDs (S11, S17, S18, S22),
Fit Exact Topocentric ICRF W84 2-Body Keplerian Orbits, Render Forensic Plates,
and Predict Night-3 (2025-10-26 g/r/i) Landing CCDs!
"""

from __future__ import annotations

import json
import math
import re
import sys
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from astropy.coordinates import EarthLocation
from astropy.time import Time
import astropy.units as u
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "astro_campaigns"))

from paths import FFI_FITS_DIR, PLANETARY_DEFENSE_DIR
from campaign_3f_decam_undiscovered_hunt import (
    build_wcs_aligned_diff_cube,
    calibrate_gaia_and_ps1,
    mps_gpu_shift_and_stack,
    refine_and_vet_candidates,
    _extract_shifted_cutout,
    _trimmed_stack,
)
from link_night2_decam import to_mpc80, estimate_physical_params, plot_2night_linked_plate
from link_night2_clean import mask_bleed_rows_and_cols

CACHE_DIR = FFI_FITS_DIR / "planetary_defense" / "decam_3f_nepmoons"
OUT_DIR = PLANETARY_DEFENSE_DIR / "3f_decam_undiscovered_hunt"
LINK_PLOT_DIR = OUT_DIR / "plots_linked"
LINK_PLOT_DIR.mkdir(parents=True, exist_ok=True)

GM_SUN = 2.959122082855911e-4
C_AU_D = 173.144632674
CTIO = EarthLocation.from_geodetic(lon=-70.80653 * u.deg, lat=-30.16911 * u.deg, height=2207 * u.m)


def build_earth_icrf_spline(mjd_min: float, mjd_max: float) -> CubicSpline:
    jd_start = Time(mjd_min - 0.5, format="mjd").jd
    jd_stop = Time(mjd_max + 0.5, format="mjd").jd
    r_vec = requests.get(
        "https://ssd.jpl.nasa.gov/api/horizons.api",
        params={
            "format": "json", "COMMAND": "'399'", "OBJ_DATA": "NO", "MAKE_EPHEM": "YES",
            "EPHEM_TYPE": "VECTORS", "CENTER": "'@10'", "OUT_UNITS": "'AU-D'",
            "REF_PLANE": "'FRAME'", "REF_SYSTEM": "'ICRF'",
            "START_TIME": f"'JD{jd_start:.4f}'", "STOP_TIME": f"'JD{jd_stop:.4f}'",
            "STEP_SIZE": "'2 h'", "CSV_FORMAT": "'YES'", "VEC_TABLE": "'2'",
        }, timeout=30
    )
    m = re.search(r"\$\$SOE\s*(.*?)\s*\$\$EOE", r_vec.json().get("result", ""), re.S)
    et, ep_arr = [], []
    for ln in m.group(1).strip().splitlines():
        p = [x.strip() for x in ln.split(",")]
        et.append(float(p[0]) - 2400000.5)
        ep_arr.append([float(p[2]), float(p[3]), float(p[4])])
    return CubicSpline(np.array(et), np.array(ep_arr), axis=0)


def obs_helio_pos(earth_cs: CubicSpline, mjd_arr):
    mjd_arr = np.atleast_1d(mjd_arr)
    e_helio = earth_cs(mjd_arr)
    gcrs = CTIO.get_gcrs(Time(mjd_arr, format="mjd")).cartesian.xyz.to(u.au).value.T
    return e_helio + gcrs


def radec_to_unit(ra_deg: float, dec_deg: float) -> np.ndarray:
    ra, dec = math.radians(ra_deg), math.radians(dec_deg)
    return np.array([math.cos(dec) * math.cos(ra), math.cos(dec) * math.sin(ra), math.sin(dec)])


def unit_to_radec(u_vec: np.ndarray) -> tuple[float, float]:
    u_vec = u_vec / np.linalg.norm(u_vec)
    ra = math.degrees(math.atan2(u_vec[1], u_vec[0])) % 360.0
    if ra > 180:
        ra -= 360.0
    dec = math.degrees(math.asin(max(-1.0, min(1.0, u_vec[2]))))
    return ra, dec


def prop_2body(r0: np.ndarray, v0: np.ndarray, t0: float, t_eval):
    def rhs(t, y):
        r = y[:3]
        return np.concatenate([y[3:], -GM_SUN * r / (np.linalg.norm(r) ** 3)])
    sol = solve_ivp(rhs, (t0, max(t_eval) + 0.05), np.concatenate([r0, v0]), t_eval=t_eval, method="DOP853", rtol=1e-11, atol=1e-13)
    return sol.y[:3].T, sol.y[3:].T


def fit_keplerian_2night(obs_list: list[dict], earth_cs: CubicSpline, mjd_n3: float) -> dict | None:
    ts = np.array([o["mjd"] for o in obs_list])
    t0, t_last = ts[0], ts[-1]
    obs_pos = obs_helio_pos(earth_cs, ts)
    targ_pos = obs_helio_pos(earth_cs, [mjd_n3, mjd_n3 + 1.0 / 24.0])
    u0 = radec_to_unit(obs_list[0]["ra"], obs_list[0]["dec"])
    u_last = radec_to_unit(obs_list[-1]["ra"], obs_list[-1]["dec"])
    e0, e_last = obs_pos[0], obs_pos[-1]

    preds = []
    for rho0 in np.linspace(0.35, 4.2, 78):
        t_em0 = t0 - rho0 / C_AU_D
        r0 = e0 + rho0 * u0
        r_mag0 = np.linalg.norm(r0)
        v_guess = ((e_last + rho0 * u_last) - r0) / (t_last - t0)

        def res_fn(v):
            r_p, v_p = prop_2body(r0, v, t_em0, ts - rho0 / C_AU_D)
            out = []
            for j, o in enumerate(obs_list):
                rho_v = r_p[j] - obs_pos[j]
                dlt = (np.linalg.norm(rho_v) - rho0) / C_AU_D
                rho_v = (r_p[j] - v_p[j] * dlt) - obs_pos[j]
                ra_p, dec_p = unit_to_radec(rho_v)
                ra_o = o["ra"] if o["ra"] <= 180 else o["ra"] - 360.0
                out.append((ra_p - ra_o) * math.cos(math.radians(o["dec"])) * 3600.0)
                out.append((dec_p - o["dec"]) * 3600.0)
            return np.array(out)

        sol = least_squares(res_fn, v_guess, method="lm", max_nfev=35)
        v_opt = sol.x
        rms = float(np.sqrt(np.mean(sol.fun ** 2)))
        v2 = float(np.dot(v_opt, v_opt))
        h = np.cross(r0, v_opt)
        ecc = float(np.linalg.norm(np.cross(v_opt, h) / GM_SUN - r0 / r_mag0))
        a_inv = 2.0 / r_mag0 - v2 / GM_SUN
        a = 1.0 / a_inv if a_inv > 1e-4 else 999.0
        eps = math.radians(23.439291)
        hz_ecl = -h[1] * math.sin(eps) + h[2] * math.cos(eps)
        inc_deg = math.degrees(math.acos(max(-1.0, min(1.0, hz_ecl / np.linalg.norm(h)))))
        if 0.8 < a < 6.0 and ecc < 0.65 and rms < 0.8:
            r_t, v_t = prop_2body(r0, v_opt, t_em0, [t_em0, mjd_n3 - rho0 / C_AU_D, mjd_n3 + 1.0 / 24.0 - rho0 / C_AU_D])
            rv1 = r_t[1] - targ_pos[0]
            rv1 = (r_t[1] - v_t[1] * ((np.linalg.norm(rv1) - rho0) / C_AU_D)) - targ_pos[0]
            rv2 = r_t[2] - targ_pos[1]
            rv2 = (r_t[2] - v_t[2] * ((np.linalg.norm(rv2) - rho0) / C_AU_D)) - targ_pos[1]
            ra3, dec3 = unit_to_radec(rv1)
            ra3p, dec3p = unit_to_radec(rv2)
            vra3 = (ra3p - ra3) * math.cos(math.radians(dec3)) * 3600.0
            vdec3 = (dec3p - dec3) * 3600.0
            preds.append({
                "rho0": round(rho0, 2), "r_helio": round(float(r_mag0), 2),
                "a": round(a, 3), "e": round(ecc, 3), "i": round(inc_deg, 2),
                "q": round(a * (1.0 - ecc), 3), "rms": round(rms, 3),
                "ra3": round(ra3, 5), "dec3": round(dec3, 5),
                "vra3": round(vra3, 2), "vdec3": round(vdec3, 2),
            })
    if not preds:
        return None
    min_rms = min(p["rms"] for p in preds)
    good = [p for p in preds if p["rms"] <= max(min_rms * 1.4, 0.12)]
    nom = min(good, key=lambda p: p["e"])
    return {
        "nom": nom,
        "min_rms": min_rms,
        "ra3_range": [min(p["ra3"] for p in good), max(p["ra3"] for p in good)],
        "dec3_range": [min(p["dec3"] for p in good), max(p["dec3"] for p in good)],
        "n_good": len(good),
    }


def main():
    v1_data = json.loads((OUT_DIR / "verified_night1_catalog.json").read_text())
    n1_cands = v1_data["candidates"]
    n3_man = json.loads((CACHE_DIR / "n3_manifest.json").read_text())
    n3_ccds = n3_man["n3_ccds"]
    mjd3 = n3_man["mjd_mid"]

    # Reuse S11 & S17 vetted Night-2 catalogs from clean checkpoint!
    ck12 = json.loads((OUT_DIR / "checkpoint_night2_S11_S17_clean.json").read_text())
    n2_all = list(ck12["vetted"])
    n2_cal = dict(ck12["calibration"])
    print(f"Reusing {len(n2_all)} Night-2 blind asteroids from S11 + S17.")

    # Run independent blind MPS GPU search on NEW Night-2 CCDs S18 and S22!
    new_data_cache = {}
    for folder in ["n2_S18", "n2_S22"]:
        fps = sorted((CACHE_DIR / folder).glob("*.fits.fz"))
        assert len(fps) >= 25, f"Missing FITS in {CACHE_DIR / folder}"
        d = build_wcs_aligned_diff_cube(fps)
        cal = calibrate_gaia_and_ps1(d)
        mask_bleed_rows_and_cols(d)
        raw_hits = mps_gpu_shift_and_stack(d, cal, snr_thresh=7.0)
        vetted = refine_and_vet_candidates(d, cal, raw_hits)
        ext = d["extname"]
        n2_cal[ext] = cal
        new_data_cache[folder] = d
        for idx, c in enumerate(vetted):
            c["n2_id"] = f"N2_{ext}_{idx:02d}"
            n2_all.append({k: v for k, v in c.items() if k != "_stamps"})

    (OUT_DIR / "checkpoint_night2_4CCDs_clean.json").write_text(json.dumps({"calibration": n2_cal, "vetted": n2_all}, indent=2))
    print(f"\nALL 4 NIGHT-2 CCDs (S11+S17+S18+S22) COMPLETE: {len(n2_all)} independent moving asteroids!")

    # Link ALL Night-1 (S18+S24) <-> Night-2 (S11+S17+S18+S22) pairs!
    # Allow slightly wider curvature box for fast movers like D25U37 (-48.7"/h -> curv_RA up to +250"!)
    linked_pairs = []
    used_n2 = set()
    for c1 in n1_cands:
        best = None
        best_score = 1e9
        is_fast = abs(c1["v_ra_arcsec_hr"]) > 40.0
        curv_ra_max = 280.0 if is_fast else 175.0
        dv_ra_max = 4.5 if is_fast else 2.8
        for c2 in n2_all:
            if c2["n2_id"] in used_n2:
                continue
            dt_hr = (c2["mjd_mid"] - c1["mjd_mid"]) * 24.0
            ra2_lin = c1["ra_mid"] + (c1["v_ra_arcsec_hr"] * dt_hr / 3600.0) / math.cos(math.radians(c1["dec_mid"]))
            dec2_lin = c1["dec_mid"] + (c1["v_dec_arcsec_hr"] * dt_hr / 3600.0)
            curv_ra = (c2["ra_mid"] - ra2_lin) * math.cos(math.radians(c2["dec_mid"])) * 3600.0
            curv_dec = (c2["dec_mid"] - dec2_lin) * 3600.0
            dv_ra = c2["v_ra_arcsec_hr"] - c1["v_ra_arcsec_hr"]
            dv_dec = c2["v_dec_arcsec_hr"] - c1["v_dec_arcsec_hr"]
            d_vr = c2["vr_mag"] - c1["vr_mag"]
            if (
                35.0 <= curv_ra <= curv_ra_max
                and -55.0 <= curv_dec <= 65.0
                and 0.3 <= dv_ra <= dv_ra_max
                and -0.9 <= dv_dec <= 2.0
                and abs(d_vr) <= 0.95
            ):
                score = abs(curv_ra - 95.0) / 35.0 + abs(curv_dec - 10.0) / 20.0 + abs(dv_ra - 1.4) + abs(dv_dec - 0.5) + abs(d_vr)
                if score < best_score:
                    best_score = score
                    best = (c2, dt_hr, curv_ra, curv_dec, dv_ra, dv_dec, d_vr)

        if best is not None:
            c2, dt_hr, curv_ra, curv_dec, dv_ra, dv_dec, d_vr = best
            used_n2.add(c2["n2_id"])
            phys = estimate_physical_params(c1["v_ra_arcsec_hr"], c1["v_dec_arcsec_hr"], 0.5 * (c1["vr_mag"] + c2["vr_mag"]))
            linked_pairs.append({
                "link_id": c1["cand_id"],
                "catalog_status": c1["catalog_status"],
                "matched_name": c1.get("matched_name", ""),
                "dt_hr": round(dt_hr, 4),
                "curv_ra_arcsec": round(curv_ra, 2),
                "curv_dec_arcsec": round(curv_dec, 2),
                "dv_ra": round(dv_ra, 3),
                "dv_dec": round(dv_dec, 3),
                "d_vr": round(d_vr, 2),
                "phys": phys,
                "n1": c1,
                "n2": c2,
            })

    # Fit exact topocentric ICRF W84 2-body Keplerian orbits for EVERY linked pair & predict Night-3 (Oct 26) CCDs!
    earth_cs = build_earth_icrf_spline(linked_pairs[0]["n1"]["mjd_mid"], mjd3)
    n3_hits = Counter()
    for pair in linked_pairs:
        obs = pair["n1"]["astrom_3ep"] + pair["n2"]["astrom_3ep"]
        orb = fit_keplerian_2night(obs, earth_cs, mjd3)
        pair["orbit_2body"] = orb
        if orb:
            n = orb["nom"]
            ra3, dec3 = n["ra3"], n["dec3"]
            best_c = min(n3_ccds, key=lambda h: math.hypot(ra3 - h["ra"], dec3 - h["dec"]))
            inside = abs(ra3 - best_c["ra"]) < 0.165 and abs(dec3 - best_c["dec"]) < 0.088
            pair["n3_inside"] = inside
            pair["n3_ccd"] = best_c["extname"]
            pair["n3_hdu"] = best_c["hdu"]
            if inside and pair["catalog_status"] == "UNCATALOGUED":
                n3_hits[(best_c["hdu"], best_c["extname"])] += 1
        else:
            pair["n3_inside"] = False
            pair["n3_ccd"] = ""
            pair["n3_hdu"] = None

    # Render side-by-side 2-night forensic plates for any NEWLY linked pairs (S18 or S22 on Night 2!)
    for pair in linked_pairs:
        c1, c2 = pair["n1"], pair["n2"]
        out_png = LINK_PLOT_DIR / f"LINK2N_{pair['link_id']}_{c1['ccd']}_to_{c2['ccd']}.png"
        if out_png.exists():
            continue
        k1, k2 = f"n1_{c1['ccd']}", f"n2_{c2['ccd']}"
        for k in (k1, k2):
            if k not in new_data_cache:
                new_data_cache[k] = build_wcs_aligned_diff_cube(sorted((CACHE_DIR / k).glob("*.fits.fz")))
        st_pair = []
        for k, c in [(k1, c1), (k2, c2)]:
            dk = new_data_cache[k]
            cut, w = _extract_shifted_cutout(dk["diff"], dk["valid"], dk["t_rel_hr"], c["x_mid"], c["y_mid"], c["vx_px_hr"], c["vy_px_hr"], half=20)
            h = len(dk["t_rel_hr"]) // 2
            st_pair.append({
                "full": _trimmed_stack(cut, w)[0],
                "h1": _trimmed_stack(cut[:h], w[:h])[0],
                "h2": _trimmed_stack(cut[h:], w[h:])[0],
            })
        plot_2night_linked_plate(pair, st_pair[0], st_pair[1], out_png)

    # Print full expanded table!
    n_unk = sum(1 for p in linked_pairs if p["catalog_status"] == "UNCATALOGUED")
    n_kn = sum(1 for p in linked_pairs if p["catalog_status"] == "KNOWN")
    print("\n" + "=" * 126)
    print(f"EXPANDED 4-CCD NIGHT-2 LINKAGE (S18+S24 -> S11+S17+S18+S22): {len(linked_pairs)} TOTAL ({n_unk} UNDISCOVERED + {n_kn} BENCHMARKS)!!")
    print("=" * 126)
    for p in linked_pairs:
        c1, c2 = p["n1"], p["n2"]
        orb = p["orbit_2body"]["nom"] if p["orbit_2body"] else None
        orb_s = f"a={orb['a']:.2f} e={orb['e']:.2f} i={orb['i']:4.1f}d rms={orb['rms']:.3f}\" N3=({orb['ra3']:+.3f},{orb['dec3']:+.3f})" if orb else "no-2b"
        n3_tag = f"==> IN N3 {p['n3_ccd']} (HDU {p['n3_hdu']})!" if p["n3_inside"] else f"(out, near {p['n3_ccd']})"
        tag = f"KNOWN: {p['matched_name']}" if p["catalog_status"] == "KNOWN" else "*** UNDISCOVERED ***"
        print(
            f"  {p['link_id']} ({c1['ccd']}->{c2['ccd']}) | SNR={c1['snr_full']:5.1f}->{c2['snr_full']:5.1f} | VR={c1['vr_mag']:5.2f}->{c2['vr_mag']:5.2f} (dVR={p['d_vr']:+.2f}) | "
            f"{orb_s} | {n3_tag:22s} | {tag}"
        )

    print("\nNIGHT-3 (2025-10-26 g/r/i) CCDs CATCHING OUR UNDISCOVERED ASTEROIDS:")
    for (hdu, ext), cnt in n3_hits.most_common():
        print(f"  HDU {hdu:2d} ({ext:3s}): {cnt} undiscovered asteroids!")

    (OUT_DIR / "linked_2night_expanded.json").write_text(json.dumps({
        "n_linked_total": len(linked_pairs),
        "n_linked_uncatalogued": n_unk,
        "n_linked_known_benchmarks": n_kn,
        "night2_calibration": n2_cal,
        "linked_pairs": linked_pairs,
    }, indent=2))


if __name__ == "__main__":
    main()
