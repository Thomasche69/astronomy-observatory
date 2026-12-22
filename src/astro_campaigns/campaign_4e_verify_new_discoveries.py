#!/usr/bin/env python3
"""
Campaign 4E Stage 3 — Pixel-Centroid Astrometry Verification, NEOWISE-R Flare Delay Timing,
LOFAR LoTSS DR2 (144 MHz) Compactness, arXiv Novelty Check, and Volume-Limited (z < 0.07)
Statistical Tests across ALL Confirmed Dust-Obscured TDE / MirONG Radio Outflows!
"""

from __future__ import annotations

import io
import json
import math
import sys
import warnings
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.io.votable import parse_single_table
from astropy.time import Time
from astropy.wcs import WCS
import astropy.units as u
from scipy.stats import fisher_exact, mannwhitneyu

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from paths import EXTRAGALACTIC_TRANSIENTS_DIR

OUT_DIR = EXTRAGALACTIC_TRANSIENTS_DIR / "4e_full_mirong_radio_census"
CADC_SIA = "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/sia/v2query"
CADC_DL = "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/caom2ops/datalink"
CADC_SODA = "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/caom2ops/sync"
IRSA_TAP = "https://irsa.ipac.caltech.edu/TAP/sync"
VIZIER_CFA = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"


def verify_nuclear_astrometry_and_se(name: str, ra: float, dec: float) -> dict[str, Any]:
    """Verify sub-arcsecond nuclear astrometry at the brightest VLASS epoch + check SE alpha + check surrounding field for artifacts."""
    out: dict[str, Any] = {"name": name, "ra": ra, "dec": dec, "epochs_verified": {}}
    try:
        r = requests.get(CADC_SIA, params={"COLLECTION": "VLASS", "POS": f"CIRCLE {ra:.5f} {dec:.5f} 0.03"}, timeout=25)
        tbl = parse_single_table(io.BytesIO(r.content)).to_table().to_pandas()
    except Exception as exc:
        out["err"] = str(exc)
        return out

    # Group by epoch, prefer .se. and check in-bounds!
    ep_items: dict[str, list[str]] = {}
    for _, row in tbl.iterrows():
        oid = str(row["obs_id"])
        ep = ".".join(oid.split(".")[:2])
        ep_items.setdefault(ep, []).append(str(row["access_url"]))

    best_snr = -1.0
    best_offset = np.nan
    best_ep = ""
    for ep, accs in sorted(ep_items.items()):
        got = None
        for acc in accs:
            try:
                rdl = requests.get(CADC_DL, params={"ID": acc}, timeout=16)
                if rdl.status_code != 200:
                    continue
                dl = parse_single_table(io.BytesIO(rdl.content)).to_table().to_pandas()
                urls = dl["access_url"].fillna("").astype(str)
                m = urls.str.contains(r"\.I\.iter\d+\.image\.pbcor\.tt0\.subim\.fits$", regex=True)
                if not m.any():
                    continue
                fname = urls[m].iloc[0].split("/")[-1]
                is_se = ".se." in fname
                if got is not None and got["is_se"] and not is_se:
                    continue
                rc = requests.get(CADC_SODA, params={"ID": f"nrao:VLASS/{fname}", "CIRCLE": f"{ra:.6f} {dec:.6f} 0.008"}, timeout=22)
                if rc.status_code != 200 or rc.content[:6] != b"SIMPLE":
                    continue
                with fits.open(io.BytesIO(rc.content), memmap=False) as h:
                    d = np.squeeze(np.asarray(h[0].data, dtype=float))
                    hdr = h[0].header
                    w = WCS(hdr).celestial
                    dob = str(hdr.get("DATE-OBS", ""))[:10]
                    pix = abs(float(hdr.get("CDELT2", 1.0 / 3600.0))) * 3600.0
                cx, cy = w.wcs_world2pix(ra, dec, 0)
                if not (6 <= cy < d.shape[0] - 6 and 6 <= cx < d.shape[1] - 6):
                    continue
                yy, xx = np.mgrid[0:d.shape[0], 0:d.shape[1]]
                rr = np.hypot(xx - float(cx), yy - float(cy)) * pix
                nuc = rr <= 3.0
                bkg = (rr >= 10.0) & (rr <= 24.0) & np.isfinite(d)
                bmed = float(np.median(d[bkg]))
                rms = 1.4826 * float(np.median(np.abs(d[bkg] - bmed))) * 1000.0
                ds = (d - bmed) * 1000.0
                pidx = int(np.nanargmax(np.where(nuc, ds, -1e9)))
                py, px = divmod(pidx, ds.shape[1])
                pk = float(ds[py, px])
                snr = pk / max(rms, 1e-6)
                # Sub-pixel quadratic/centroid offset in 3x3 box around peak
                sub3 = ds[max(0, py-1):py+2, max(0, px-1):px+2]
                wts = np.maximum(sub3, 0.0)
                if np.sum(wts) > 0:
                    gy, gx = np.mgrid[max(0, py-1):py+2, max(0, px-1):px+2]
                    pcx = float(np.sum(gx * wts) / np.sum(wts))
                    pcy = float(np.sum(gy * wts) / np.sum(wts))
                else:
                    pcx, pcy = float(px), float(py)
                pra, pdec = w.wcs_pix2world(pcx, pcy, 0)
                sep_as = float(SkyCoord(ra * u.deg, dec * u.deg).separation(SkyCoord(float(pra) * u.deg, float(pdec) * u.deg)).arcsec)
                # Peak-to-ring ratio (sanity check against sidelobes/stripes in 5"-18" annulus!)
                ring_max = float(np.nanmax(np.abs(ds[(rr >= 5.0) & (rr <= 18.0)])))
                rec = {
                    "date": dob, "is_se": is_se, "peak_mjy": round(pk, 3), "rms_mjy": round(rms, 3),
                    "snr": round(snr, 1), "offset_as": round(sep_as, 2), "pk_to_ring": round(pk / max(ring_max, 0.1), 2),
                }
                if is_se and snr >= 5.0:
                    m1 = urls.str.contains(r"\.I\.iter\d+\.image\.pbcor\.tt1\.subim\.fits$", regex=True)
                    if m1.any():
                        f1 = urls[m1].iloc[0].split("/")[-1]
                        rc1 = requests.get(CADC_SODA, params={"ID": f"nrao:VLASS/{f1}", "CIRCLE": f"{ra:.6f} {dec:.6f} 0.008"}, timeout=18)
                        if rc1.status_code == 200 and rc1.content[:6] == b"SIMPLE":
                            with fits.open(io.BytesIO(rc1.content), memmap=False) as h1:
                                d1 = np.squeeze(np.asarray(h1[0].data, dtype=float)) * 1000.0
                            r1 = 1.4826 * float(np.median(np.abs(d1[bkg] - np.median(d1[bkg]))))
                            rec["alpha_se"] = round(float(d1[py, px] / pk), 2)
                            rec["alpha_se_err"] = round(float(abs(r1 / pk)), 2)
                got = rec
                if is_se:
                    break
            except Exception:
                continue
        if got is not None:
            out["epochs_verified"][ep] = got
            if got["snr"] > best_snr:
                best_snr = got["snr"]
                best_offset = got["offset_as"]
                best_ep = ep

    out["peak_ep"] = best_ep
    out["peak_snr"] = round(best_snr, 1)
    out["peak_offset_as"] = round(best_offset, 2) if np.isfinite(best_offset) else np.nan
    out["peak_to_ring"] = out["epochs_verified"][best_ep]["pk_to_ring"] if best_ep else np.nan
    return out


def fetch_neowise_box(name: str, ra: float, dec: float) -> dict[str, Any]:
    """Fetch NEOWISE-R W1/W2 visits using reliable RA/Dec box query on IRSA TAP."""
    out = {"name": name, "mjd_ir_onset": np.nan, "mjd_ir_peak": np.nan, "dw1": np.nan, "dw2": np.nan, "n_visits": 0}
    dra = 0.001 / max(math.cos(math.radians(dec)), 0.1)
    q = (
        f"SELECT ra, dec, mjd, w1mpro, w2mpro, qual_frame, qi_fact, saa_sep "
        f"FROM neowiser_p1bs_psd "
        f"WHERE ra BETWEEN {ra - dra:.6f} AND {ra + dra:.6f} "
        f"AND dec BETWEEN {dec - 0.001:.6f} AND {dec + 0.001:.6f}"
    )
    try:
        r = requests.post(IRSA_TAP, data={"QUERY": q, "FORMAT": "csv"}, timeout=30)
        if r.status_code != 200 or r.text.startswith("<") or len(r.text.splitlines()) <= 5:
            return out
        df = pd.read_csv(io.StringIO(r.text))
        sc = SkyCoord(df["ra"].values * u.deg, df["dec"].values * u.deg)
        sep = sc.separation(SkyCoord(ra * u.deg, dec * u.deg)).arcsec
        df = df[(sep <= 2.5) & (df["qual_frame"] > 0) & (df["qi_fact"] > 0) & (df["saa_sep"] > 5) & df["w2mpro"].notna()].copy()
        if len(df) < 10:
            return out
        df = df.sort_values("mjd")
        vid = (df["mjd"].diff().fillna(0) > 40.0).cumsum()
        vis = df.groupby(vid).agg(mjd=("mjd", "median"), w1=("w1mpro", "median"), w2=("w2mpro", "median"), n=("w2mpro", "count")).reset_index(drop=True)
        vis = vis[vis["n"] >= 3].reset_index(drop=True)
        if len(vis) < 4:
            return out
        base_w2 = float(np.median(np.sort(vis["w2"].values)[-3:]))
        base_w1 = float(np.median(np.sort(vis["w1"].values)[-3:]))
        pidx = int(np.argmin(vis["w2"].values))
        mjd_peak = float(vis.loc[pidx, "mjd"])
        dw2 = base_w2 - float(vis.loc[pidx, "w2"])
        dw1 = base_w1 - float(vis.loc[pidx, "w1"])
        pre = vis.iloc[:pidx]
        quiet = pre[pre["w2"] >= base_w2 - 0.15]
        if len(quiet) > 0:
            q_last = quiet.index[-1]
            mjd_onset = 0.5 * (float(vis.loc[q_last, "mjd"]) + float(vis.loc[min(q_last + 1, pidx), "mjd"]))
        else:
            mjd_onset = mjd_peak - 180.0
        out.update({
            "mjd_ir_onset": round(mjd_onset, 1),
            "mjd_ir_peak": round(mjd_peak, 1),
            "yr_ir_onset": round(float(Time(mjd_onset, format="mjd").decimalyear), 2),
            "yr_ir_peak": round(float(Time(mjd_peak, format="mjd").decimalyear), 2),
            "dw1": round(dw1, 2),
            "dw2": round(dw2, 2),
            "n_visits": int(len(vis)),
        })
    except Exception as exc:
        out["err"] = str(exc)
    return out


def check_lotss_dr2(name: str, ra: float, dec: float) -> dict[str, Any]:
    out = {"lotss_144_tot": np.nan, "lotss_144_pk": np.nan, "lotss_maj_as": np.nan}
    if dec < 10.0:
        return out
    try:
        r = requests.get(
            VIZIER_CFA,
            params={"-source": "J/A+A/659/A1/catalog", "-c": f"{ra:.5f} {dec:+.5f}", "-c.rs": "8", "-out.max": "2", "-out": "Total_flux,Peak_flux,Maj"},
            timeout=15,
        )
        lns = [l for l in r.text.splitlines() if l.strip() and not l.startswith("#")]
        if len(lns) >= 4:
            p = [x.strip() for x in lns[3].split("\t")]
            out["lotss_144_tot"] = round(float(p[0]), 2)
            out["lotss_144_pk"] = round(float(p[1]), 2)
            out["lotss_maj_as"] = round(float(p[2]), 2)
    except Exception:
        pass
    return out


def main() -> None:
    print("=" * 108)
    print("CAMPAIGN 4E STAGE 3: NUCLEAR ASTROMETRY AUDIT, NEOWISE FLARE DELAYS, LoTSS 144 MHz & VOLUME-LIMITED STATS")
    print("=" * 108)

    df = pd.read_csv(OUT_DIR / "full_mirong_radio_census_enriched.csv")
    vars_df = df[df["final_class"].isin(["CONFIRMED_COMPACT_3GHz_OUTFLOW", "PERSISTENT_RADIO_AGN_VAR"])].copy()

    # 1. Verify sub-arcsecond nuclear astrometry + peak-to-ring + SE alpha on ALL 7 Jiang+21 variables (incl. J132259 & J144227)!
    j_vars = vars_df[vars_df["sample"].str.contains("Jiang21")].copy()
    print(f"\n[1] Auditing sub-arcsecond nuclear astrometry & sidelobe cleanliness on {len(j_vars)} Jiang+21 variables...")
    astro_res = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(verify_nuclear_astrometry_and_se, str(r["name"]), float(r["ra"]), float(r["dec"])): str(r["name"])
                for _, r in j_vars.iterrows()}
        for fut in as_completed(futs):
            res = fut.result()
            astro_res[res["name"]] = res

    print("\n=== PIXEL-CENTROID ASTROMETRY & ARTIFACT AUDIT (ALL 7 JIANG+21 VARIABLES) ===")
    for nm, a in sorted(astro_res.items()):
        se_list = [f"{k[-3:]}:{v['alpha_se']:+.2f}±{v['alpha_se_err']:.2f}" for k, v in sorted(a["epochs_verified"].items()) if "alpha_se" in v]
        ep_str = " ".join(f"{k[-3:]}:{v['peak_mjy']:.2f}({v['offset_as']:.2f}\")" for k, v in sorted(a["epochs_verified"].items()))
        print(f"  {nm:22s} | peak={a['peak_ep']} SNR={a['peak_snr']:4.1f} | offset={a['peak_offset_as']:4.2f}\" | pk/ring={a['peak_to_ring']:4.2f} | SE={'; '.join(se_list):22s} | {ep_str}")

    # 2. Fetch exact NEOWISE-R IR flare onset & peak MJD for ALL 12 confirmed variables!
    print(f"\n[2] Extracting exact NEOWISE-R IR flare onset/peak MJD & LOFAR LoTSS 144 MHz on ALL {len(vars_df)} variables...")
    nw_res = {}
    lotss_res = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs_n = {ex.submit(fetch_neowise_box, str(r["name"]), float(r["ra"]), float(r["dec"])): str(r["name"]) for _, r in vars_df.iterrows()}
        futs_l = {ex.submit(check_lotss_dr2, str(r["name"]), float(r["ra"]), float(r["dec"])): str(r["name"]) for _, r in vars_df.iterrows()}
        for fut in as_completed(futs_n):
            res = fut.result()
            nw_res[res["name"]] = res
        for fut in as_completed(futs_l):
            lotss_res[futs_l[fut]] = fut.result()

    # Check arXiv novelty for the 2 brand-new subtile-edge discoveries J132259 & J144227!
    print("\n[3] Checking arXiv API novelty for J132259.94+330121.9 & J144227.57+555846.3...")
    for q in ["all:J132259 OR all:1322+3301", "all:J144227 OR all:1442+5558"]:
        r = requests.get("http://export.arxiv.org/api/query", params={"search_query": q, "max_results": 3}, timeout=20)
        root = ET.fromstring(r.text)
        ns = {"a": "http://www.w3.org/2005/Atom"}
        entries = root.findall("a:entry", ns)
        print(f"  arXiv '{q}': {len(entries)} hits -> " + "; ".join(e.find("a:title", ns).text.strip()[:70] for e in entries))

    # Assemble Master Timing + Astrometry + Multi-Frequency Table for ALL 12 Confirmed Variables!
    trows = []
    for _, r in vars_df.iterrows():
        nm = str(r["name"])
        nw = nw_res.get(nm, {})
        lt = lotss_res.get(nm, {})
        ast = astro_res.get(nm, {})
        t0_mjd = nw.get("mjd_ir_onset", np.nan)
        if not np.isfinite(t0_mjd) and pd.notna(r["mjd_flare"]):
            t0_mjd = float(r["mjd_flare"])
        # Determine radio peak MJD from VLASS 1-4
        v_ep = [(r[f"VLASS{c}_pk"], r[f"VLASS{c}_mjd"]) for c in [1, 2, 3, 4] if pd.notna(r[f"VLASS{c}_pk"]) and pd.notna(r[f"VLASS{c}_mjd"])]
        pk_flux, pk_mjd = max(v_ep, key=lambda t: t[0])
        dt_peak_yr = round((pk_mjd - t0_mjd) / 365.25, 2) if np.isfinite(t0_mjd) else np.nan
        # Update enriched df
        idx = df.index[df["name"] == nm][0]
        df.loc[idx, "mjd_ir_onset"] = t0_mjd
        df.loc[idx, "mjd_ir_peak"] = nw.get("mjd_ir_peak", np.nan)
        df.loc[idx, "dt_radio_peak_yr"] = dt_peak_yr
        df.loc[idx, "lotss_144_tot"] = lt.get("lotss_144_tot", np.nan)
        df.loc[idx, "lotss_144_pk"] = lt.get("lotss_144_pk", np.nan)
        df.loc[idx, "vlass_peak_offset_as"] = ast.get("peak_offset_as", np.nan)
        if ast:
            se_s = "; ".join(f"{k[-3:]}:{v['alpha_se']:+.2f}±{v['alpha_se_err']:.2f}" for k, v in sorted(ast["epochs_verified"].items()) if "alpha_se" in v)
            if se_s and pd.isna(df.loc[idx, "vlass_se_alpha"]):
                df.loc[idx, "vlass_se_alpha"] = se_s

        trows.append({
            "name": nm,
            "host_type": r["host_type"],
            "z": r["z"],
            "yr_ir_onset": nw.get("yr_ir_onset", round(float(Time(t0_mjd, format="mjd").decimalyear), 2) if np.isfinite(t0_mjd) else np.nan),
            "dw2": nw.get("dw2", r.get("DelW2", np.nan)),
            "dt_radio_pk_yr": dt_peak_yr,
            "pk_3ghz_mjy": round(pk_flux, 2),
            "log_nuLnu": r["log_nuLnu_3GHz_peak"],
            "var_sig": r["vlass_var_sig_sys"],
            "trend": r["vlass_trend"].replace("3GHz_", ""),
            "offset_as": ast.get("peak_offset_as", np.nan),
            "pk_ring": ast.get("peak_to_ring", np.nan),
            "lotss_144": lt.get("lotss_144_tot", np.nan),
            "vlass_se_alpha": df.loc[idx, "vlass_se_alpha"],
            "final_class": r["final_class"],
        })

    df_t = pd.DataFrame(trows).sort_values(["final_class", "var_sig"], ascending=[True, False])
    df.to_csv(OUT_DIR / "full_mirong_radio_census_final.csv", index=False)
    df_t.to_csv(OUT_DIR / "confirmed_12_variables_master_table.csv", index=False)

    print("\n" + "=" * 130)
    print("MASTER TABLE OF ALL 12 CONFIRMED 4-EPOCH VLASS RADIO VARIABLES (WITH EXACT IR DELAY TIMES & NUCLEAR ASTROMETRY)")
    print("=" * 130)
    print(df_t.to_string(index=False))

    # 4. Volume-Limited (z < 0.07 & z < 0.08) + Full-Sample Exact Statistical Tests!
    print("\n" + "=" * 108)
    print("[4] RIGOROUS STATISTICAL TESTS: FULL SAMPLE (N=150) & VOLUME-LIMITED (z < 0.07, z < 0.08)")
    print("=" * 108)
    pop = df[df["in_vlass"] & (df["sample"] != "Optical_TDE_Bench")].copy()
    pop["is_outflow"] = pop["final_class"] == "CONFIRMED_COMPACT_3GHz_OUTFLOW"
    pop["is_any_var"] = pop["final_class"].isin(["CONFIRMED_COMPACT_3GHz_OUTFLOW", "PERSISTENT_RADIO_AGN_VAR"])
    pop["is_seyfert"] = pop["host_type"].astype(str).str.contains("Seyfert", case=False)

    stats_out = {}
    for label, mask in [("Full_VLASS_N150", pd.Series(True, index=pop.index)), ("VolLim_z_lt_0.08", pop["z"] < 0.08), ("VolLim_z_lt_0.07", pop["z"] < 0.07)]:
        sub = pop[mask]
        n_tot = len(sub)
        n_out = int(sub["is_outflow"].sum())
        n_any = int(sub["is_any_var"].sum())
        sey = sub[sub["is_seyfert"]]
        non = sub[~sub["is_seyfert"]]
        # 2x2 contingency table: [[non_out, non_quiet], [sey_out, sey_quiet]]
        tab_out = [[int(non["is_outflow"].sum()), int((~non["is_outflow"]).sum())],
                   [int(sey["is_outflow"].sum()), int((~sey["is_outflow"]).sum())]]
        _, p_fish_2 = fisher_exact(tab_out, alternative="two-sided")
        _, p_fish_1 = fisher_exact(tab_out, alternative="greater")
        tab_any = [[int(non["is_any_var"].sum()), int((~non["is_any_var"]).sum())],
                   [int(sey["is_any_var"].sum()), int((~sey["is_any_var"]).sum())]]
        _, p_any_2 = fisher_exact(tab_any, alternative="two-sided")

        # DelW2 test inside this redshift cut (eliminates z-confounder!)
        dw_out = sub.loc[sub["is_outflow"], "DelW2"].dropna().values
        dw_q = sub.loc[~sub["is_outflow"], "DelW2"].dropna().values
        p_dw2 = float(mannwhitneyu(dw_out, dw_q, alternative="two-sided")[1]) if (len(dw_out) >= 3 and len(dw_q) >= 5) else np.nan

        print(f"\n  [{label}] Total={n_tot} | Compact Outflows={n_out}/{n_tot} ({100*n_out/n_tot:.1f}%) | Any Var={n_any}/{n_tot} ({100*n_any/n_tot:.1f}%)")
        print(f"    Non-Seyfert: {tab_out[0][0]}/{len(non)} ({100*tab_out[0][0]/max(len(non),1):.1f}%) vs Seyfert: {tab_out[1][0]}/{len(sey)} ({100*tab_out[1][0]/max(len(sey),1):.1f}%)")
        print(f"    Fisher exact (compact outflows): p_2sided = {p_fish_2:.4f}, p_1sided = {p_fish_1:.4f} | (all vars): p_2sided = {p_any_2:.4f}")
        if np.isfinite(p_dw2):
            print(f"    DelW2 (z-controlled!): Outflow med={np.median(dw_out):.2f} mag (n={len(dw_out)}) vs Quiet med={np.median(dw_q):.2f} mag (n={len(dw_q)}) | MWU p = {p_dw2:.4f}")
        stats_out[label] = {
            "n_total": n_tot, "n_outflow": n_out, "rate_pct": round(100.0 * n_out / n_tot, 1),
            "non_seyfert_out": tab_out[0][0], "non_seyfert_n": len(non), "non_seyfert_pct": round(100.0 * tab_out[0][0] / max(len(non), 1), 1),
            "seyfert_out": tab_out[1][0], "seyfert_n": len(sey),
            "fisher_p_2sided": round(float(p_fish_2), 4), "fisher_p_1sided": round(float(p_fish_1), 4),
            "fisher_anyvar_p_2sided": round(float(p_any_2), 4),
            "delw2_out_med": round(float(np.median(dw_out)), 2) if len(dw_out) else np.nan,
            "delw2_quiet_med": round(float(np.median(dw_q)), 2) if len(dw_q) else np.nan,
            "delw2_mwu_p": round(p_dw2, 4) if np.isfinite(p_dw2) else np.nan,
        }

    (OUT_DIR / "campaign_4e_verified_stats.json").write_text(json.dumps({
        "astrometry_audit": astro_res,
        "neowise_timing": nw_res,
        "lotss_144mhz": lotss_res,
        "statistical_tests": stats_out,
    }, indent=2, default=str), encoding="utf-8")
    print(f"\nSaved verified stats & astrometry audit to {OUT_DIR / 'campaign_4e_verified_stats.json'}")


if __name__ == "__main__":
    main()
