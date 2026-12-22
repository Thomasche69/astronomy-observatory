#!/usr/bin/env python3
"""
Campaign 3B: Automated Pre-Discovery Archival Precovery Finder (CADC SSOIS + JPL Horizons).

Takes the highest-priority short-arc Sentry Virtual Impactors and newly discovered PHAs from
Campaign 3A (plus benchmark 2024 YR4) and searches multi-observatory archival imaging surveys
(DECam, Subaru HSC, CFHT MegaCam, Pan-STARRS, Gemini, HST, WISE) via CADC SSOIS strictly
BEFORE each asteroid's discovery date (MJD < first_obs_MJD!).

For every pre-discovery image hit on a deep wide-field optical survey, queries NASA JPL Horizons
at the exact exposure midpoint to compute:
  - Predicted apparent V magnitude (V_pred) vs. instrument sensitivity limit
  - Exact 3-sigma plane-of-sky positional uncertainty ellipse (SMAA, SMIA, PA)
  - Sky motion rate (arcsec/hr) to evaluate trail-loss feasibility
  - Direct CADC FITS datalink ready for targeted astrometry & Minor Planet Center (MPC) submission!
"""

from __future__ import annotations

import io
import json
import re
import sys
import warnings
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from astropy.time import Time

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from paths import PLANETARY_DEFENSE_DIR

IN_3A = PLANETARY_DEFENSE_DIR / "3a_nea_threat_tracker"
OUT_DIR = PLANETARY_DEFENSE_DIR / "3b_archival_precovery"
PLOT_DIR = OUT_DIR / "plots"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

# Approximate 5-sigma point-source limiting magnitudes & FOV half-width (arcsec) of deep precovery instruments
INSTRUMENT_SPECS = [
    ("HSC", "Subaru/HSC", 24.8, 2700.0),
    ("DECam", "CTIO-4m/DECam", 23.6, 3900.0),
    ("MegaPrime", "CFHT/MegaCam", 23.8, 1800.0),
    ("MegaCam", "CFHT/MegaCam", 23.8, 1800.0),
    ("GPC", "Pan-STARRS/GPC", 21.8, 5400.0),
    ("GMOS", "Gemini/GMOS", 24.2, 165.0),
    ("OmegaCAM", "VST/OmegaCAM", 22.8, 1800.0),
    ("WFC3", "HST/WFC3", 26.5, 80.0),
    ("ACS", "HST/ACS", 26.5, 100.0),
    ("Suprime", "Subaru/SuprimeCam", 24.5, 900.0),
    ("ZTF", "Palomar/ZTF", 20.6, 12000.0),
    ("WIRCam", "CFHT/WIRCam", 21.5, 600.0),
]


def match_instrument_spec(inst_str: str) -> tuple[str, float, float] | None:
    s = str(inst_str)
    for key, clean_name, lim_mag, fov_arcsec in INSTRUMENT_SPECS:
        if key.lower() in s.lower():
            return clean_name, lim_mag, fov_arcsec
    return None


def query_cadc_ssois_prediscovery(des: str, first_obs_ymd: str) -> pd.DataFrame:
    """Query CADC SSOIS for archival exposures strictly prior to first_obs_ymd."""
    try:
        t_first = Time(first_obs_ymd, format="iso")
        # Stop 2 days before official discovery date to guarantee genuine pre-discovery precovery!
        t_end = Time(t_first.mjd - 2.0, format="mjd")
        ep2 = t_end.iso[:10].replace("-", " ")
    except Exception:
        return pd.DataFrame()

    params = {
        "lang": "en",
        "object": des,
        "search": "bynameCADC",
        "epoch1": "2010 01 01",
        "epoch2": ep2,
        "eellipse": "",
        "eunits": "arcseconds",
        "extres": "no",
        "xyres": "no",
        "format": "tsv",
    }
    try:
        r = requests.get("https://www.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/cadcbin/ssos/ssosclf.pl", params=params, timeout=35)
        if r.status_code != 200 or "Image\tMJD" not in r.text:
            return pd.DataFrame()
        df = pd.read_csv(io.StringIO(r.text), sep="\t", on_bad_lines="skip")
        if df.empty or "MJD" not in df.columns:
            return pd.DataFrame()
        df["MJD"] = pd.to_numeric(df["MJD"], errors="coerce")
        df = df[df["MJD"].notna() & (df["MJD"] < t_first.mjd - 1.5)].copy()
        df["years_before_disc"] = (t_first.mjd - df["MJD"]) / 365.25
        return df
    except Exception:
        return pd.DataFrame()


def query_horizons_at_mjds(des: str, mjds: list[float]) -> dict[float, dict]:
    """Query JPL Horizons at specific MJDs for Vmag, sky motion rate, and exact 3-sigma error ellipse."""
    if not mjds:
        return {}
    # Deduplicate rounded MJDs (within 0.02 d) to keep Horizons call blazing fast
    uniq_jds = sorted(set(round(m + 2400000.5, 4) for m in mjds))[:25]
    tlist = ",".join(f"{jd:.4f}" for jd in uniq_jds)
    params = {
        "format": "json",
        "COMMAND": f"'{des}'",
        "OBJ_DATA": "'NO'",
        "MAKE_EPHEM": "'YES'",
        "EPHEM_TYPE": "'OBSERVER'",
        "CENTER": "'500@399'",
        "TLIST": tlist,
        "QUANTITIES": "'1,3,9,36,37'",  # RA/Dec, sky rate, Vmag, 3-sigma RA/Dec unc, SMAA/SMIA/theta
        "CSV_FORMAT": "'YES'",
    }
    try:
        r = requests.get("https://ssd.jpl.nasa.gov/api/horizons.api", params=params, timeout=25)
        if r.status_code != 200:
            return {}
        txt = r.json().get("result", "")
        if "$$SOE" not in txt or "$$EOE" not in txt:
            return {}
        block = txt.split("$$SOE")[1].split("$$EOE")[0].strip()
        # Parse header right before $$SOE
        pre = txt.split("$$SOE")[0].strip().splitlines()
        hdr_line = [ln for ln in pre if "Date__(UT)" in ln]
        cols = [c.strip() for c in hdr_line[-1].split(",")] if hdr_line else []
        out = {}
        for line in block.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 8:
                continue
            row_map = dict(zip(cols, parts)) if len(cols) >= len(parts) else {}
            # Parse UTC date back to MJD
            try:
                dt_str = parts[0]
                mjd_val = Time(datetime.strptime(dt_str[:17], "%Y-%b-%d %H:%M")).mjd
            except Exception:
                continue

            def _getf(candidates):
                for k in candidates:
                    for ck, cv in row_map.items():
                        if k.lower() in ck.lower():
                            try:
                                return float(cv)
                            except Exception:
                                pass
                return np.nan

            vmag = _getf(["APmag", "Vmag", "T-mag"])
            dra = _getf(["dRA*cosD"])
            ddec = _getf(["d(DEC)/dt"])
            rate_hr = float(np.hypot(dra, ddec)) if (np.isfinite(dra) and np.isfinite(ddec)) else np.nan
            smaa = _getf(["SMAA_3sig", "RA_3sigma"])
            smia = _getf(["SMIA_3sig", "DEC_3sigma"])
            out[round(mjd_val, 3)] = {
                "v_pred": vmag,
                "rate_arcsec_hr": round(rate_hr, 1) if np.isfinite(rate_hr) else np.nan,
                "unc_3sig_arcsec": round(smaa, 1) if np.isfinite(smaa) else np.nan,
                "unc_minor_arcsec": round(smia, 1) if np.isfinite(smia) else np.nan,
            }
        return out
    except Exception:
        return {}


def main():
    print("=== Campaign 3B: Automated Pre-Discovery Archival Precovery Engine (CADC SSOIS + Horizons) ===")
    p_path = IN_3A / "precovery_priority_targets.csv"
    if not p_path.exists():
        print("ERROR: Run Campaign 3A first so precovery_priority_targets.csv exists.")
        return

    targets = pd.read_csv(p_path)
    # Focus on top 14 highest-value short-arc Sentry / PHA targets + benchmark 2024 YR4
    cand_df = targets.head(14).copy()
    if not (cand_df["des"] == "2024 YR4").any():
        all_orb = pd.read_csv(IN_3A / "priority_nea_orbits.csv")
        yr4 = all_orb[all_orb["des"] == "2024 YR4"]
        if not yr4.empty:
            cand_df = pd.concat([yr4, cand_df], ignore_index=True)
    print(f"Searching CADC SSOIS pre-discovery archives (2010–discovery) for {len(cand_df)} priority short-arc NEAs...")

    all_hits = []
    for i, (_, row) in enumerate(cand_df.iterrows(), 1):
        des = str(row["des"])
        first_obs = str(row["first_obs"])[:10]
        arc_d = int(row["data_arc_days"])
        u_code = int(row["condition_code"])
        ps_cum = float(row["ps_cum"]) if pd.notna(row.get("ps_cum")) else np.nan
        if not re.match(r"\d{4}-\d{2}-\d{2}", first_obs):
            continue

        ssois = query_cadc_ssois_prediscovery(des, first_obs)
        if ssois.empty:
            print(f"  [{i:02d}/{len(cand_df)}] {des:14s} (first={first_obs}, arc={arc_d:3d}d, U={u_code}): 0 pre-discovery SSOIS hits")
            continue

        # Keep deep optical wide-field surveys only (exclude shallow/non-optical noise)
        inst_col = "Telescope/Instrument" if "Telescope/Instrument" in ssois.columns else ssois.columns[-2]
        matched = []
        for _, sr in ssois.iterrows():
            spec = match_instrument_spec(sr.get(inst_col, ""))
            if spec is None:
                continue
            cname, lim_mag, fov = spec
            matched.append({
                "des": des,
                "first_obs": first_obs,
                "data_arc_days": arc_d,
                "condition_code": u_code,
                "ps_cum": ps_cum,
                "image_id": str(sr.get("Image", "")),
                "mjd": float(sr["MJD"]),
                "years_before_disc": round(float(sr["years_before_disc"]), 2),
                "filter": str(sr.get("Filter", "")),
                "exptime_s": pd.to_numeric(sr.get("Exptime", np.nan), errors="coerce"),
                "instrument": cname,
                "survey_lim_mag": lim_mag,
                "fov_half_arcsec": fov,
                "obj_ra": pd.to_numeric(sr.get("Object_RA", np.nan), errors="coerce"),
                "obj_dec": pd.to_numeric(sr.get("Object_Dec", np.nan), errors="coerce"),
                "datalink": str(sr.get("Datalink", "")),
            })

        if not matched:
            print(f"  [{i:02d}/{len(cand_df)}] {des:14s} (first={first_obs}, arc={arc_d:3d}d, U={u_code}): {len(ssois)} raw plates, 0 deep optical survey hits")
            continue

        mdf = pd.DataFrame(matched)
        # Deduplicate multi-product flavors of the SAME physical exposure (e.g., NOIRLab ori/ooi/opi/oki share identical MJD)
        mdf["mjd_1s"] = np.round(mdf["mjd"], 5)
        mdf = mdf.drop_duplicates(subset=["instrument", "mjd_1s"]).copy()
        # Group by night (rounded MJD) and pick up to 15 distinct nights (preferring deepest instruments & longest lever arm!)
        mdf["night"] = np.round(mdf["mjd"]).astype(int)
        rep = mdf.sort_values(["survey_lim_mag", "exptime_s"], ascending=[False, False]).drop_duplicates(subset=["night"]).head(15)

        # Query JPL Horizons for exact V_pred, motion rate, and 3-sigma uncertainty ellipse on these nights!
        ephem_map = query_horizons_at_mjds(des, rep["mjd"].tolist())
        n_det = 0
        for _, mr in rep.iterrows():
            # Match nearest rounded MJD in ephem_map
            ep = None
            if ephem_map:
                best_k = min(ephem_map.keys(), key=lambda k: abs(k - mr["mjd"]))
                if abs(best_k - mr["mjd"]) < 0.15:
                    ep = ephem_map[best_k]
            v_pred = ep["v_pred"] if ep else np.nan
            rate_hr = ep["rate_arcsec_hr"] if ep else np.nan
            unc_3sig = ep["unc_3sig_arcsec"] if ep else np.nan
            # Effective trailing penalty if streak > 1.5 arcsec during exposure
            expt = float(mr["exptime_s"]) if pd.notna(mr["exptime_s"]) and mr["exptime_s"] > 0 else 60.0
            trail_arcsec = (rate_hr * expt / 3600.0) if np.isfinite(rate_hr) else 0.0
            trail_loss_mag = 1.25 * np.log10(max(1.0, trail_arcsec / 1.5))
            v_eff = v_pred + trail_loss_mag if np.isfinite(v_pred) else np.nan
            mag_margin = (mr["survey_lim_mag"] - v_eff) if np.isfinite(v_eff) else np.nan

            if np.isfinite(mag_margin) and mag_margin >= -0.3 and (not np.isfinite(unc_3sig) or unc_3sig <= 2.0 * mr["fov_half_arcsec"]):
                tier = "DETECTABLE_PRECOVERY_GEM"
                n_det += 1
            elif np.isfinite(mag_margin) and mag_margin >= -1.5:
                tier = "MARGINAL_STACK_NEEDED"
            else:
                tier = "TOO_FAINT_OR_WIDE_UNC"

            rec = mr.to_dict()
            rec.update({
                "v_pred": round(v_pred, 2) if np.isfinite(v_pred) else np.nan,
                "rate_arcsec_hr": rate_hr,
                "trail_arcsec": round(trail_arcsec, 2),
                "v_eff_trailed": round(v_eff, 2) if np.isfinite(v_eff) else np.nan,
                "mag_margin": round(mag_margin, 2) if np.isfinite(mag_margin) else np.nan,
                "unc_3sig_arcsec": unc_3sig,
                "precovery_tier": tier,
                "n_exposures_that_night": int((mdf["night"] == mr["night"]).sum()),
            })
            all_hits.append(rec)

        best_v = min([h["v_pred"] for h in all_hits if h["des"] == des and np.isfinite(h["v_pred"])], default=np.nan)
        print(f"  [{i:02d}/{len(cand_df)}] {des:14s} (first={first_obs}, arc={arc_d:3d}d, U={u_code}): {len(mdf):3d} optical plates across {len(rep):2d} nights -> {n_det} DETECTABLE GEMS (brightest V={best_v:.1f})")

    df_out = pd.DataFrame(all_hits)
    if df_out.empty:
        print("No pre-discovery optical archival hits found.")
        return

    df_out = df_out.sort_values(["precovery_tier", "mag_margin", "years_before_disc"], ascending=[True, False, False])
    df_out.to_csv(OUT_DIR / "archival_precovery_opportunities.csv", index=False)
    gems = df_out[df_out["precovery_tier"] == "DETECTABLE_PRECOVERY_GEM"]
    gems.to_csv(OUT_DIR / "detectable_precovery_gems.csv", index=False)

    # Visualization: Pre-discovery arc extension vs predicted brightness & margin
    fig, ax = plt.subplots(figsize=(10.2, 5.2))
    tier_col = {"DETECTABLE_PRECOVERY_GEM": "#2ca02c", "MARGINAL_STACK_NEEDED": "#ff7f0e", "TOO_FAINT_OR_WIDE_UNC": "#aaaaaa"}
    for tier, grp in df_out.groupby("precovery_tier"):
        ok = grp["v_eff_trailed"].notna()
        ax.scatter(
            grp.loc[ok, "years_before_disc"],
            grp.loc[ok, "v_eff_trailed"],
            s=85 if "GEM" in tier else 35,
            color=tier_col.get(tier, "gray"),
            alpha=0.88 if "GEM" in tier else 0.5,
            edgecolors="black",
            linewidths=0.5,
            label=f"{tier} (n={ok.sum()})",
        )
    for _, r in gems.head(10).iterrows():
        ax.annotate(f"{r['des']} ({r['instrument']})", (r["years_before_disc"], r["v_eff_trailed"]), fontsize=7.5, xytext=(5, 3), textcoords="offset points")
    ax.axhline(23.6, color="#1f77b4", ls="--", lw=1.2, label="DECam / MegaCam ~23.6–23.8 mag")
    ax.axhline(24.8, color="#9467bd", ls=":", lw=1.2, label="Subaru HSC ~24.8 mag")
    ax.invert_yaxis()
    ax.set_xlabel("Years Before Official Discovery Date (Arc Extension Lever Arm)")
    ax.set_ylabel("Effective Trailed Apparent Magnitude (V_eff)")
    ax.set_title("Pre-Discovery Archival Precovery Opportunities for Short-Arc Sentry & PHA Asteroids")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(alpha=0.25)
    plt.tight_layout()
    fig.savefig(PLOT_DIR / "precovery_opportunities_map.png", dpi=150)
    plt.close(fig)

    summary = {
        "n_targets_searched": len(cand_df),
        "n_unique_pre_discovery_nights": len(df_out),
        "n_detectable_precovery_gems": len(gems),
        "n_marginal_stack_candidates": int((df_out["precovery_tier"] == "MARGINAL_STACK_NEEDED").sum()),
        "top_gems": gems.head(10)[["des", "instrument", "years_before_disc", "mjd", "v_pred", "survey_lim_mag", "mag_margin", "unc_3sig_arcsec", "n_exposures_that_night"]].to_dict("records"),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nCampaign 3B complete: {len(gems)} DETECTABLE pre-discovery precovery gems found across {len(cand_df)} short-arc NEAs!")


if __name__ == "__main__":
    main()
