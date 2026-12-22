#!/usr/bin/env python3
"""
Campaign 2B (v2 Upgraded): Dormant Black Holes & Neutron Stars via Gaia DR3 Astrometry +
3D AstroSpectroSB1 Physics + Multi-Wavelength & Published-Census Vetting.

Upgrades over v1:
  1. Robust Gaia DR3 TAP fetcher with automatic ESA async TAP fallback (never fails on sync 503s)
     and local caching under data/catalogs/campaign_2b/ (--refresh to re-query).
  2. Extinction-corrected HR diagram (M_G0 = M_G - A_G, (BP-RP)_0) + logg_gspphot / radius_flame
     host-regime separation (MAIN_SEQUENCE, SUBGIANT_TURNOFF, EVOLVED_GIANT, HOT_SUBDWARF) and
     color-aware Pecaut & Mamajek (2013) empirical MS masses, eliminating the giant-star M1=1.25
     pile-up that previously crowded out main-sequence NS candidates.
  3. Color-independent Riello et al. (2021) BP/RP flux excess C* blend diagnostic.
  4. Exact AstroSpectroSB1 3D orbit physics from (c_thiele_innes, h_thiele_innes) [AU]:
     computes K1, f(M), M2_spec+inc, and the model-independent darkness ratio
     rho_dark = (a_0 / parallax) * sin(i) / sqrt(C^2 + H^2) (= 1 for a truly dark companion;
     < 1 when a luminous companion pulls the photocenter toward the barycenter), plus an
     empirical Gaia rv_amplitude_robust deficit check for Orbital solutions.
  5. Live-fetched & cached authoritative published-census cross-match against:
       - El-Badry et al. (2024, arXiv:2405.00089): 21 RV-confirmed NS + 60 A22/S23 dispositions
       - El-Badry et al. (2026, arXiv:2608.06453): 76 astrometric + 151 SB1 4-year RV census
       - Shahaf et al. (2023, VizieR J/MNRAS/518/2991): Class III AMRF probability catalog
  6. Multi-wavelength & time-domain vetting across ALL main-sequence/subgiant BH/NS candidates
     (plus top high-mass giants): VSX (explicitly rejecting eclipsers), GALEX UV (catching hot
     hidden companions), eRASS1/2RXS X-ray, TESS SPOC 2-min, AND multi-year IRSA ZTF light curves.
  7. Upgrades companion SB1 and ellipsoidal tables with literature & VSX/ZTF flags and produces
     3 publication diagnostic figures (AMRF map, dereddened CMD, and 3D AstroSpectroSB1 darkness plot).
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
import tarfile
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from scipy.optimize import brentq

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from astro_campaigns.common import (
    CATALOGS_DIR,
    RESULTS_DIR,
    SPOCManifestIndex,
    bulk_coords_to_tic,
    load_stitched_spoc,
    query_vsx_cone,
    query_ztf_lightcurve,
)

OUT_DIR = RESULTS_DIR / "compact_objects" / "2b_dormant_bh_ns"
PLOT_DIR = OUT_DIR / "plots"
CACHE_DIR = CATALOGS_DIR / "campaign_2b"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

AU_KM = 1.495978707e8
DAY_SEC = 86400.0
YR_DAYS = 365.25

# Empirical Pecaut & Mamajek (2013) main-sequence grid: (BP-RP)_0, M_G0, Mass (M_sun)
_PM13_BPRP = np.array([
    -0.05, 0.05, 0.25, 0.42, 0.56, 0.68, 0.82, 0.98, 1.15, 1.38,
    1.62, 1.85, 2.15, 2.45, 2.75, 3.10, 3.55,
])
_PM13_MG0 = np.array([
    0.70, 1.30, 2.10, 2.85, 3.55, 4.15, 4.70, 5.45, 6.15, 6.95,
    7.65, 8.35, 9.20, 10.05, 10.90, 11.95, 13.30,
])
_PM13_MASS = np.array([
    2.40, 2.00, 1.65, 1.42, 1.24, 1.10, 1.00, 0.88, 0.78, 0.69,
    0.61, 0.55, 0.46, 0.36, 0.26, 0.18, 0.12,
])

# Core anchor benchmarks (augmented dynamically from El-Badry+24 & El-Badry+26 census)
CORE_BENCHMARKS = {
    4373465352415301632: ("CONFIRMED_BH", "El-Badry+23/26", "Gaia BH1 (9.62 M_sun BH)"),
    5870569352746779008: ("CONFIRMED_BH", "El-Badry+23/26", "Gaia BH2 (8.94 M_sun BH)"),
    4318465066420528000: ("CONFIRMED_BH", "GaiaCollab+24", "Gaia BH3 (33 M_sun BH; pre-DR4)"),
    6328149636482597888: ("CONFIRMED_NS", "El-Badry+24/26", "Gaia NS1 (1.90 M_sun NS)"),
}

_VSX_ECL_RE = re.compile(r"(?:^|[+/|,: ])(?:E|EA|EB|EW|EC|ED|ESD|EP|AR|D|DM|DS|DW|K|KE|KW|SD)(?:$|[+/|,: ])")


def _cache_valid(path: Path, max_age_days: float, refresh: bool) -> bool:
    if refresh or not path.exists() or path.stat().st_size < 50:
        return False
    return (time.time() - path.stat().st_mtime) < (max_age_days * 86400.0)


def query_gaia_tap_robust(
    adql: str,
    cache_path: Path | None = None,
    refresh: bool = False,
    max_age_days: float = 7.0,
    timeout: int = 45,
) -> pd.DataFrame:
    """Query ESA Gaia DR3 TAP via sync first, automatically falling back to async TAP on 503/timeout."""
    if cache_path is not None and _cache_valid(cache_path, max_age_days, refresh):
        try:
            df = pd.read_csv(cache_path, low_memory=False)
            if not df.empty:
                print(f"  [cache] Loaded {len(df)} rows from {cache_path.name}")
                return df
        except Exception:
            pass

    sync_url = "https://gea.esac.esa.int/tap-server/tap/sync"
    for attempt in range(1, 3):
        try:
            r = requests.post(
                sync_url,
                data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql},
                timeout=timeout,
            )
            if r.status_code == 200 and not r.text.lstrip().startswith("<") and len(r.text.splitlines()) >= 1:
                df = pd.read_csv(io.StringIO(r.text), low_memory=False)
                if cache_path is not None and not df.empty:
                    df.to_csv(cache_path, index=False)
                return df
            if r.status_code == 503:
                print(f"  [Gaia TAP] sync attempt {attempt} returned 503 (overloaded); switching to async TAP...")
                break
        except Exception as exc:
            print(f"  [Gaia TAP] sync attempt {attempt} failed: {exc}")
            time.sleep(1.5 * attempt)

    # Async TAP fallback (bypasses sync-150 queue cap)
    async_url = "https://gea.esac.esa.int/tap-server/tap/async"
    for attempt in range(1, 3):
        try:
            r = requests.post(
                async_url,
                data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "PHASE": "RUN", "QUERY": adql},
                allow_redirects=False,
                timeout=25,
            )
            loc = r.headers.get("Location")
            if not loc:
                time.sleep(2.0 * attempt)
                continue
            for _ in range(90):
                ph = requests.get(f"{loc}/phase", timeout=15).text.strip()
                if ph == "COMPLETED":
                    res = requests.get(f"{loc}/results/result", timeout=60)
                    if res.status_code == 200 and not res.text.lstrip().startswith("<"):
                        df = pd.read_csv(io.StringIO(res.text), low_memory=False)
                        if cache_path is not None and not df.empty:
                            df.to_csv(cache_path, index=False)
                        return df
                    break
                if ph in ("ERROR", "ABORTED"):
                    err_txt = requests.get(f"{loc}/error", timeout=10).text[:200]
                    print(f"  [Gaia async TAP] job {ph}: {err_txt}")
                    break
                time.sleep(1.5)
        except Exception as exc:
            print(f"  [Gaia async TAP] attempt {attempt} failed: {exc}")
            time.sleep(2.0 * attempt)

    # Graceful fallback to stale cache if live TAP is unreachable
    if cache_path is not None and cache_path.exists():
        print(f"  [Gaia TAP] Falling back to existing cache {cache_path.name}")
        return pd.read_csv(cache_path, low_memory=False)
    return pd.DataFrame()


def _clean_latex_note(text: str) -> str:
    s = text.replace("\\\\", "").strip()
    s = re.sub(r"\\cite[pt]?(?:\[[^\]]*\])*\{([^}]*)\}", r"(\1)", s)
    s = re.sub(r"\\(?:red|green|blue|texttt|underline|textit|textbf)\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\[,;]", " ", s)
    s = s.replace("$", "").replace("{", "").replace("}", "")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _classify_lit_note(note: str, is_sb1: bool = False, m2_hint: float = np.nan) -> str:
    low = note.lower()
    if "gaia bh1" in low or "gaia bh2" in low or "gaia bh3" in low:
        return "CONFIRMED_BH"
    if "gaia ns1" in low:
        return "CONFIRMED_NS"
    if "sdb" in low:
        return "CONFIRMED_SDB_COMPACT"
    if any(k in low for k in (
        "ruled out", "inconsistent", "sb2", "algol", "two-temperature", "be star",
        "post-mass-transfer", "blended", "multiple luminous", "balmer emission",
        "unreliable", "poor gof", "short-timescale", "ellipsoidal", "eb with", "possible eb",
    )) or re.search(r"\beb\b", low):
        return "REFUTED_LIT"
    if "ultramassive wd" in low or "likely wd" in low:
        return "CONFIRMED_WD"
    if any(k in low for k in (
        "not yet completed", "incomplete", "no rv follow-up", "fainter than", "high vsin", "high v\\sin",
    )):
        return "OPEN_LIT_INCOMPLETE"
    if any(k in low for k in ("one of our candidates", "good solution", "solution ok", "marginally consistent", "rvs consistent", "rv orbit measured")):
        if not is_sb1:
            if np.isfinite(m2_hint) and m2_hint >= 3.0:
                return "CONFIRMED_BH"
            if np.isfinite(m2_hint) and m2_hint < 1.22:
                return "CONFIRMED_WD"
            return "CONFIRMED_NS"
        return "CONFIRMED_SB1_ORBIT"
    return "LIT_MENTIONED"


def load_published_compact_catalogs(refresh: bool = False) -> tuple[dict[int, dict], dict[int, dict], set[int]]:
    """
    Fetch & cache authoritative published Gaia DR3 compact-object reference tables:
      1. El-Badry et al. (2024, arXiv:2405.00089): 21 confirmed NS + 60 A22/S23 dispositions
      2. El-Badry et al. (2026, arXiv:2608.06453): 76 astrometric + 151 SB1 4-yr RV census
      3. Shahaf et al. (2023, VizieR J/MNRAS/518/2991): Class III AMRF probability table
    Returns: (lit_map, shahaf_map, eb24_confirmed_ns_ids)
    """
    lit_cache = CACHE_DIR / "elbadry_2024_2026_census.csv"
    shahaf_cache = CACHE_DIR / "shahaf23_piii_gt05.csv"

    # 1. El-Badry+24 & El-Badry+26 census
    lit_rows: list[dict] = []
    if _cache_valid(lit_cache, max_age_days=30.0, refresh=refresh):
        df_lit = pd.read_csv(lit_cache)
        print(f"  [cache] Loaded {len(df_lit)} published El-Badry+24/26 census records.")
    else:
        print("  Fetching published Gaia DR3 compact-object censuses (El-Badry+24 arXiv:2405.00089 & El-Badry+26 arXiv:2608.06453)...")
        eb24_t1_ids: set[int] = set()
        # Parse El-Badry+24 (arXiv:2405.00089)
        try:
            r24 = requests.get("https://arxiv.org/e-print/2405.00089", timeout=30, headers={"User-Agent": "AstronomyLab/2.0"})
            if r24.status_code == 200:
                with tarfile.open(fileobj=io.BytesIO(r24.content), mode="r:*") as tf:
                    for m in tf.getmembers():
                        if not m.name.endswith(".tex"):
                            continue
                        txt = tf.extractfile(m).read().decode("utf-8", errors="ignore")
                        for tbl in re.finditer(r"\\begin\{table\*?\}.*?\\end\{table\*?\}", txt, flags=re.S):
                            s = tbl.group(0)
                            if "Basic properties of the sample" in s:
                                for ln in s.splitlines():
                                    m_id = re.search(r"\b(\d{17,19})\b", ln)
                                    if m_id:
                                        sid = int(m_id.group(1))
                                        eb24_t1_ids.add(sid)
                                        parts = [p.strip() for p in ln.split("&")]
                                        nm = parts[0] if parts else ""
                                        m2_str = _clean_latex_note(parts[3]) if len(parts) > 3 else ""
                                        lit_rows.append({
                                            "source_id": sid,
                                            "catalog": "El-Badry+24",
                                            "table": "astrometric_ns21",
                                            "lit_status": "CONFIRMED_NS",
                                            "lit_note": f"El-Badry+24 NS {nm} (M2={m2_str} M_sun)",
                                            "eb24_ns21": True,
                                        })
                            elif "All the NS candidates" in s:
                                for ln in s.splitlines():
                                    m_id = re.search(r"^\s*(\d{17,19})\s*&", ln)
                                    if m_id:
                                        sid = int(m_id.group(1))
                                        parts = [p.strip() for p in ln.split("&")]
                                        note = _clean_latex_note(parts[-1]) if len(parts) >= 6 else ""
                                        st = "CONFIRMED_NS" if sid in eb24_t1_ids else _classify_lit_note(note, is_sb1=False)
                                        lit_rows.append({
                                            "source_id": sid,
                                            "catalog": "El-Badry+24",
                                            "table": "a22_s23_audit",
                                            "lit_status": st,
                                            "lit_note": note,
                                            "eb24_ns21": sid in eb24_t1_ids,
                                        })
        except Exception as exc:
            print(f"  [warn] arXiv:2405.00089 fetch failed: {exc}")

        # Parse El-Badry+26 (arXiv:2608.06453) — definitive 227-target RV follow-up census
        try:
            r26 = requests.get("https://arxiv.org/e-print/2608.06453", timeout=30, headers={"User-Agent": "AstronomyLab/2.0"})
            if r26.status_code == 200:
                with tarfile.open(fileobj=io.BytesIO(r26.content), mode="r:*") as tf:
                    for fn, is_sb1, tbl_tag in [
                        ("astrometric_candidate_table.tex", False, "eb26_astrometric"),
                        ("candidate_table.tex", True, "eb26_sb1"),
                    ]:
                        try:
                            txt = tf.extractfile(fn).read().decode("utf-8", errors="ignore")
                        except KeyError:
                            continue
                        for ln in txt.splitlines():
                            m_id = re.search(r"\\texttt\{(\d{15,19})\}", ln)
                            if not m_id:
                                continue
                            sid = int(m_id.group(1))
                            parts = [p.strip() for p in ln.split("&")]
                            note = _clean_latex_note(parts[-1]) if len(parts) >= 11 else ""
                            try:
                                m2_hint = float(parts[5])
                            except Exception:
                                m2_hint = np.nan
                            st = _classify_lit_note(note, is_sb1=is_sb1, m2_hint=m2_hint)
                            # Keep confirmed El-Badry+24 NS tag if El-Badry+26 marks it "Good solution"
                            if st == "CONFIRMED_WD" and sid in eb24_t1_ids:
                                st = "CONFIRMED_NS"
                            lit_rows.append({
                                "source_id": sid,
                                "catalog": "El-Badry+26",
                                "table": tbl_tag,
                                "lit_status": st,
                                "lit_note": note,
                                "eb24_ns21": sid in eb24_t1_ids,
                            })
        except Exception as exc:
            print(f"  [warn] arXiv:2608.06453 fetch failed: {exc}")

        df_lit = pd.DataFrame(lit_rows)
        if not df_lit.empty:
            df_lit.to_csv(lit_cache, index=False)
            print(f"  Cached {len(df_lit)} El-Badry+24/26 census rows ({df_lit['source_id'].nunique()} unique sources).")

    # Merge into unified per-source_id map (priority: CORE_BENCHMARKS -> El-Badry+26 -> El-Badry+24)
    lit_map: dict[int, dict] = {}
    eb24_ns_ids: set[int] = set()
    if not df_lit.empty:
        # Sort so El-Badry+24 loads first, then El-Badry+26 overrides with latest 4-yr RV verdict
        prio = {"a22_s23_audit": 0, "astrometric_ns21": 1, "eb26_sb1": 2, "eb26_astrometric": 3}
        df_lit["prio"] = df_lit["table"].map(prio).fillna(0)
        for _, r in df_lit.sort_values("prio").iterrows():
            sid = int(r["source_id"])
            is_eb24 = bool(r.get("eb24_ns21", False))
            if is_eb24:
                eb24_ns_ids.add(sid)
            prev = lit_map.get(sid)
            cat = str(r["catalog"])
            st = str(r["lit_status"])
            note = str(r["lit_note"])
            if prev is not None:
                if prev["lit_source"] != cat and cat not in prev["lit_source"]:
                    cat = f"{prev['lit_source']}; {cat}"
                # Preserve El-Badry+24 NS confirmation label when El-Badry+26 confirms "Good solution"
                if prev["lit_status"] == "CONFIRMED_NS" and st in ("CONFIRMED_NS", "CONFIRMED_WD"):
                    st = "CONFIRMED_NS"
                    if "Good solution" in note:
                        note = f"{prev['lit_note']} | EB26: {note}"
            lit_map[sid] = {"lit_status": st, "lit_source": cat, "lit_note": note, "eb24_ns21": is_eb24 or (prev["eb24_ns21"] if prev else False)}

    for sid, (st, src, note) in CORE_BENCHMARKS.items():
        prev = lit_map.get(sid)
        lit_map[sid] = {
            "lit_status": st,
            "lit_source": src,
            "lit_note": note,
            "eb24_ns21": (sid == 6328149636482597888) or (prev["eb24_ns21"] if prev else False),
        }

    # 2. Shahaf+23 (VizieR CfA J/MNRAS/518/2991, PIII > 0.5)
    shahaf_map: dict[int, dict] = {}
    if _cache_valid(shahaf_cache, max_age_days=30.0, refresh=refresh):
        df_sh = pd.read_csv(shahaf_cache)
        print(f"  [cache] Loaded {len(df_sh)} Shahaf+23 Class III rows.")
    else:
        print("  Fetching Shahaf et al. (2023) Class III table (VizieR CfA J/MNRAS/518/2991, PIII > 0.5)...")
        df_sh = pd.DataFrame()
        try:
            rs = requests.get(
                "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv",
                params={
                    "-source": "J/MNRAS/518/2991",
                    "PIII": ">0.5",
                    "-out": "GaiaDR3,M1,A,M2min,PIII",
                    "-out.max": "unlimited",
                },
                timeout=25,
            )
            lines = [l for l in rs.text.splitlines() if l.strip() and not l.startswith("#")]
            if len(lines) > 3:
                df_sh = pd.read_csv(io.StringIO("\n".join([lines[0]] + lines[3:])), sep="\t")
                df_sh["GaiaDR3"] = pd.to_numeric(df_sh["GaiaDR3"], errors="coerce")
                df_sh = df_sh.dropna(subset=["GaiaDR3"]).copy()
                df_sh["GaiaDR3"] = df_sh["GaiaDR3"].astype("int64")
                df_sh.to_csv(shahaf_cache, index=False)
                print(f"  Cached {len(df_sh)} Shahaf+23 Class III systems.")
        except Exception as exc:
            print(f"  [warn] Shahaf+23 VizieR fetch failed: {exc}")

    if not df_sh.empty:
        for _, r in df_sh.iterrows():
            shahaf_map[int(r["GaiaDR3"])] = {
                "shahaf23_piii": round(float(r["PIII"]), 3) if pd.notna(r["PIII"]) else np.nan,
                "shahaf23_m2min": round(float(r["M2min"]), 3) if pd.notna(r["M2min"]) else np.nan,
            }

    return lit_map, shahaf_map, eb24_ns_ids


def riello_c_star(gmag: float, bprp: float, excess: float) -> tuple[float, float, bool]:
    """Riello et al. (2021) color-corrected BP/RP flux excess C*, sigma_C*, and blend flag."""
    if not (np.isfinite(gmag) and np.isfinite(bprp) and np.isfinite(excess)):
        return np.nan, np.nan, False
    if bprp < 0.5:
        poly = 1.154360 + 0.033772 * bprp + 0.032277 * (bprp ** 2)
    elif bprp < 4.0:
        poly = 1.162004 + 0.011464 * bprp + 0.049255 * (bprp ** 2) - 0.005879 * (bprp ** 3)
    else:
        poly = 1.057572 + 0.140537 * bprp
    c_star = float(excess - poly)
    sig_c = float(0.0059898 + 8.817481e-12 * (max(gmag, 4.0) ** 7.618399))
    is_blend = bool(abs(c_star) > max(0.06, 5.0 * sig_c))
    return round(c_star, 4), round(sig_c, 4), is_blend


def thiele_innes_to_a0_inc(A: float, B: float, F: float, G: float) -> tuple[float, float]:
    """Exact analytical Thiele-Innes (mas) -> Campbell photocenter semi-major axis a_0 (mas) and inclination (deg)."""
    u = 0.5 * (A * A + B * B + F * F + G * G)
    v = A * G - B * F
    disc = max(0.0, u * u - v * v)
    a0 = float(np.sqrt(u + np.sqrt(disc)))
    cos_i = float(np.clip(abs(v) / max(a0 * a0, 1e-12), 0.0, 1.0))
    inc_deg = float(np.degrees(np.arccos(cos_i)))
    return a0, inc_deg


def classify_host_and_mass(
    mg0: float,
    bprp0: float,
    mass_flame: float,
    logg: float,
    radius_flame: float,
) -> tuple[str, float, str, float]:
    """
    Classify evolutionary regime using dereddened (M_G0, (BP-RP)_0) + logg_gspphot + radius_flame,
    and estimate primary mass M1 (M_sun) cleanly without misclassifying giants or hot subdwarfs.
    Returns: (host_regime, m1_sun, m1_src, m1_cmd_est)
    """
    if np.isfinite(mg0) and mg0 > 10.0 and (not np.isfinite(bprp0) or bprp0 < 1.8):
        return "WHITE_DWARF", 0.60, "WD_SKIP", 0.60

    # Hot subdwarf B / BHB stars (blue color at faint/moderate M_G, e.g. BPS BS 16981-0016)
    if np.isfinite(bprp0) and bprp0 < 0.15 and np.isfinite(mg0) and mg0 > 2.5:
        return "HOT_SUBDWARF", 0.47, "SDB_CANONICAL", 0.47

    # Color + magnitude Pecaut & Mamajek (2013) main-sequence reference mass
    m_mg = float(np.interp(mg0, _PM13_MG0, _PM13_MASS)) if np.isfinite(mg0) else 1.0
    m_col = float(np.interp(bprp0, _PM13_BPRP, _PM13_MASS)) if np.isfinite(bprp0) else m_mg
    m_cmd = float(np.clip(0.5 * (m_mg + m_col), 0.12, 2.5))

    # Height above the main sequence at the star's color (catches reddened giants missing ag_gspphot!)
    mg_ms_col = float(np.interp(bprp0, _PM13_BPRP, _PM13_MG0)) if np.isfinite(bprp0) else np.nan
    delta_mg_above_ms = (mg_ms_col - mg0) if (np.isfinite(mg_ms_col) and np.isfinite(mg0)) else 0.0

    # Evolved giant separation (where MS-only Shahaf Class III boundary does NOT rule out MS companions!)
    is_giant = (
        (np.isfinite(mg0) and mg0 < 2.5)
        or (np.isfinite(logg) and logg < 3.55 and np.isfinite(mg0) and mg0 < 3.6)
        or (np.isfinite(radius_flame) and radius_flame > 3.5)
        or (np.isfinite(bprp0) and bprp0 > 1.0 and delta_mg_above_ms > 2.0 and np.isfinite(mg0) and mg0 < 4.5)
    )
    if is_giant:
        if np.isfinite(mass_flame) and 0.6 <= mass_flame <= 8.0:
            return "EVOLVED_GIANT", float(mass_flame), "FLAME_GIANT", m_cmd
        return "EVOLVED_GIANT", 1.25, "GIANT_PRIOR_1.25", m_cmd

    # Subgiant / turnoff vs Main Sequence
    is_subgiant = (
        (np.isfinite(mg0) and 2.5 <= mg0 < 3.7)
        or (np.isfinite(logg) and 3.55 <= logg < 3.95 and np.isfinite(mg0) and mg0 < 4.2)
    )
    regime = "SUBGIANT_TURNOFF" if is_subgiant else "MAIN_SEQUENCE"

    if np.isfinite(mass_flame) and 0.15 <= mass_flame <= 3.0:
        # Guard against wildly unphysical FLAME masses for cool red dwarfs (e.g. M_G0 > 7 with FLAME > 1.0)
        if not (regime == "MAIN_SEQUENCE" and mg0 > 6.5 and mass_flame > 1.0):
            return regime, float(mass_flame), "FLAME", m_cmd

    # For MS stars without FLAME, prefer color+M_G0 PM13 interpolation (more robust to binarity/reddening)
    return regime, m_cmd, "PM13_CMD", m_cmd


def solve_dark_q_from_amrf(amrf: float) -> float:
    """Solve q / (1 + q)^(2/3) = AMRF for dark companion (flux ratio S = 0)."""
    if not np.isfinite(amrf) or amrf <= 0:
        return np.nan
    try:
        return float(brentq(lambda q: q / ((1.0 + q) ** (2.0 / 3.0)) - amrf, 1e-5, 200.0))
    except Exception:
        return np.nan


def solve_m2_from_fm_inc(fm_sun: float, m1_sun: float, sin_i: float) -> float:
    """Solve M2^3 / (M1 + M2)^2 = f(M) / sin^3(i) for exact 3D dynamical M2 (M_sun)."""
    if not (np.isfinite(fm_sun) and fm_sun > 0 and np.isfinite(m1_sun) and m1_sun > 0 and sin_i > 0.05):
        return np.nan
    rhs = fm_sun / (sin_i ** 3)
    try:
        return float(brentq(lambda m2: (m2 ** 3) / ((m1_sun + m2) ** 2) - rhs, 1e-4, 250.0))
    except Exception:
        return np.nan


def shahaf_thresholds(m1: float) -> tuple[float, float]:
    """
    Shahaf et al. (2019, 2023) maximum AMRF boundaries for MAIN-SEQUENCE primaries:
      - A_MS     : single luminous main-sequence companion (~0.45 - 0.56)
      - A_triple : hierarchical inner main-sequence binary (~0.59 - 0.76)
    """
    a_ms = float(np.clip(0.46 + 0.06 * (1.0 - min(m1, 1.5)), 0.43, 0.56))
    a_tr = float(np.clip(0.62 + 0.08 * (1.0 - min(m1, 1.5)), 0.59, 0.76))
    return a_ms, a_tr


def mc_orbit_physics(row: pd.Series, n_mc: int = 600) -> dict:
    """
    Full Monte Carlo propagation of:
      - Astrometric Campbell elements (a_0, inc), AMRF, Shahaf class, dark M_2
      - AstroSpectroSB1 3D spectroscopic orbit (C, H -> a1*sin(i), K1, f(M), M2_spec+inc, rho_dark)
      - Predicted orbital K1 vs Gaia rv_amplitude_robust consistency check
    """
    rng = np.random.default_rng(42)
    A, B, F, G = float(row["a_thiele_innes"]), float(row["b_thiele_innes"]), float(row["f_thiele_innes"]), float(row["g_thiele_innes"])
    eA, eB, eF, eG = float(row["a_thiele_innes_error"]), float(row["b_thiele_innes_error"]), float(row["f_thiele_innes_error"]), float(row["g_thiele_innes_error"])
    plx, eplx = float(row["parallax"]), float(row["parallax_error"])
    per_d, eper_d = float(row["period"]), float(row["period_error"])
    ecc = float(row["eccentricity"]) if pd.notna(row["eccentricity"]) else 0.0

    ag = float(row["ag_gspphot"]) if pd.notna(row.get("ag_gspphot")) else 0.0
    ebprp = float(row["ebpminrp_gspphot"]) if pd.notna(row.get("ebpminrp_gspphot")) else 0.0
    mg_raw = float(row["mg"])
    bprp_raw = float(row["bp_rp"]) if pd.notna(row.get("bp_rp")) else np.nan
    mg0 = mg_raw - ag
    bprp0 = bprp_raw - ebprp if np.isfinite(bprp_raw) else np.nan
    mass_flame = float(row["mass_flame"]) if pd.notna(row.get("mass_flame")) else np.nan
    logg = float(row["logg_gspphot"]) if pd.notna(row.get("logg_gspphot")) else np.nan
    rad_flame = float(row["radius_flame"]) if pd.notna(row.get("radius_flame")) else np.nan

    host_regime, m1, m1_src, m1_cmd = classify_host_and_mass(mg0, bprp0, mass_flame, logg, rad_flame)
    em1 = 0.10 * m1

    a0_nom, inc_nom = thiele_innes_to_a0_inc(A, B, F, G)
    sin_i_nom = float(np.sin(np.radians(inc_nom)))
    p_yr_nom = per_d / YR_DAYS
    amrf_nom = (a0_nom / plx) * (m1 ** (-1.0 / 3.0)) * (p_yr_nom ** (-2.0 / 3.0))
    q_nom = solve_dark_q_from_amrf(amrf_nom)
    m2_nom = q_nom * m1 if np.isfinite(q_nom) else np.nan

    # Monte Carlo draws for astrometry
    As = rng.normal(A, eA, n_mc)
    Bs = rng.normal(B, eB, n_mc)
    Fs = rng.normal(F, eF, n_mc)
    Gs = rng.normal(G, eG, n_mc)
    plxs = np.maximum(rng.normal(plx, eplx, n_mc), 1e-4)
    pyrs = np.maximum(rng.normal(per_d, eper_d, n_mc), 1.0) / YR_DAYS
    m1s = np.maximum(rng.normal(m1, em1, n_mc), 0.1)

    us = 0.5 * (As ** 2 + Bs ** 2 + Fs ** 2 + Gs ** 2)
    vs = As * Gs - Bs * Fs
    discs = np.maximum(0.0, us ** 2 - vs ** 2)
    a0s = np.sqrt(us + np.sqrt(discs))
    cosis = np.clip(np.abs(vs) / np.maximum(a0s ** 2, 1e-12), 0.0, 1.0)
    sinis = np.sqrt(np.maximum(0.0, 1.0 - cosis ** 2))
    amrfs = (a0s / plxs) * (m1s ** (-1.0 / 3.0)) * (pyrs ** (-2.0 / 3.0))

    amrf_err = float(np.std(amrfs))
    q_hi = solve_dark_q_from_amrf(amrf_nom + amrf_err)
    q_lo = solve_dark_q_from_amrf(max(0.05, amrf_nom - amrf_err))
    m2_err = 0.5 * abs(q_hi - q_lo) * m1 if (np.isfinite(q_hi) and np.isfinite(q_lo)) else np.nan
    m2_err = float(np.hypot(m2_err, 0.10 * m2_nom)) if np.isfinite(m2_err) else np.nan

    # Predicted primary RV semi-amplitude K1_pred (km/s) from dark astrometric orbit
    a_phot_au = a0_nom / plx
    k1_pred = float(
        (2.0 * np.pi * (a_phot_au * sin_i_nom) * AU_KM)
        / (per_d * DAY_SEC * np.sqrt(max(1e-4, 1.0 - ecc ** 2)))
    )

    # Exact AstroSpectroSB1 3D spectroscopic orbit from (c_thiele_innes, h_thiele_innes) [AU]
    C = float(row["c_thiele_innes"]) if pd.notna(row.get("c_thiele_innes")) else np.nan
    H = float(row["h_thiele_innes"]) if pd.notna(row.get("h_thiele_innes")) else np.nan
    eC = float(row["c_thiele_innes_error"]) if pd.notna(row.get("c_thiele_innes_error")) else np.nan
    eH = float(row["h_thiele_innes_error"]) if pd.notna(row.get("h_thiele_innes_error")) else np.nan

    a1_sini_au = np.nan
    k1_kms = np.nan
    f_m = np.nan
    m2_spec_inc = np.nan
    rho_dark = np.nan
    rho_dark_err = np.nan
    if np.isfinite(C) and np.isfinite(H):
        a1_sini_au = float(np.hypot(C, H))
        if a1_sini_au > 0:
            k1_kms = float((2.0 * np.pi * a1_sini_au * AU_KM) / (per_d * DAY_SEC * np.sqrt(max(1e-4, 1.0 - ecc ** 2))))
            f_m = float((a1_sini_au ** 3) / (p_yr_nom ** 2))
            m2_spec_inc = solve_m2_from_fm_inc(f_m, m1, sin_i_nom)
            rho_dark = float((a_phot_au * sin_i_nom) / a1_sini_au)
            if np.isfinite(eC) and np.isfinite(eH):
                Cs = rng.normal(C, eC, n_mc)
                Hs = rng.normal(H, eH, n_mc)
                a1s = np.maximum(np.hypot(Cs, Hs), 1e-4)
                rhos = ((a0s / plxs) * sinis) / a1s
                rho_dark_err = float(np.std(rhos))

    # Empirical Gaia RV amplitude consistency check (for Orbital solutions with >= 8 Gaia RVS transits)
    rv_n = int(row["rv_nb_transits"]) if pd.notna(row.get("rv_nb_transits")) else 0
    rv_amp = float(row["rv_amplitude_robust"]) if pd.notna(row.get("rv_amplitude_robust")) else np.nan
    rv_amp_ratio = float(rv_amp / (2.0 * k1_pred)) if (rv_n >= 8 and np.isfinite(rv_amp) and k1_pred > 3.0) else np.nan
    # Flag if Gaia measured >= 10 RVS transits and saw < 20% of the predicted peak-to-peak orbital RV swing!
    rv_deficit_flag = bool(rv_n >= 10 and np.isfinite(rv_amp_ratio) and k1_pred >= 12.0 and rv_amp_ratio < 0.20)

    a_ms, a_tr = shahaf_thresholds(m1)
    amrf_minus_1sig = amrf_nom - amrf_err
    if host_regime == "WHITE_DWARF":
        shahaf_class = "EXCLUDED_WD_PRIMARY"
    elif amrf_minus_1sig > a_tr:
        shahaf_class = "CLASS_III_DARK"
    elif amrf_nom > a_ms:
        shahaf_class = "CLASS_II_TRIPLE_OR_WD"
    else:
        shahaf_class = "CLASS_I_LUMINOUS"

    if shahaf_class != "CLASS_III_DARK":
        obj_tier = "NON_CLASS_III"
    elif m2_nom >= 3.0:
        obj_tier = "BLACK_HOLE_CANDIDATE"
    elif 1.25 <= m2_nom < 3.0:
        obj_tier = "NEUTRON_STAR_CANDIDATE"
    else:
        obj_tier = "MASSIVE_WD_CANDIDATE"

    c_star, sig_c, c_star_blend = riello_c_star(
        float(row["phot_g_mean_mag"]),
        bprp_raw,
        float(row["phot_bp_rp_excess_factor"]) if pd.notna(row.get("phot_bp_rp_excess_factor")) else np.nan,
    )

    return {
        "host_regime": host_regime,
        "M_G0": round(mg0, 2) if np.isfinite(mg0) else np.nan,
        "bp_rp0": round(bprp0, 3) if np.isfinite(bprp0) else np.nan,
        "ag_gspphot": round(ag, 3) if pd.notna(row.get("ag_gspphot")) else np.nan,
        "logg": round(logg, 2) if np.isfinite(logg) else np.nan,
        "m1_sun": round(m1, 3),
        "m1_src": m1_src,
        "m1_cmd_est": round(m1_cmd, 3),
        "a0_mas": round(a0_nom, 3),
        "inc_deg": round(inc_nom, 1),
        "amrf": round(amrf_nom, 3),
        "amrf_err": round(amrf_err, 3),
        "a_triple_thresh": round(a_tr, 3),
        "shahaf_class": shahaf_class,
        "m2_dark_sun": round(m2_nom, 3) if np.isfinite(m2_nom) else np.nan,
        "m2_dark_err": round(m2_err, 3) if np.isfinite(m2_err) else np.nan,
        "a1_sini_au": round(a1_sini_au, 3) if np.isfinite(a1_sini_au) else np.nan,
        "k1_kms": round(k1_kms, 2) if np.isfinite(k1_kms) else np.nan,
        "k1_pred_kms": round(k1_pred, 2) if np.isfinite(k1_pred) else np.nan,
        "f_mass_sb1_sun": round(f_m, 3) if np.isfinite(f_m) else np.nan,
        "m2_spec_inc_sun": round(m2_spec_inc, 3) if np.isfinite(m2_spec_inc) else np.nan,
        "rho_dark": round(rho_dark, 3) if np.isfinite(rho_dark) else np.nan,
        "rho_dark_err": round(rho_dark_err, 3) if np.isfinite(rho_dark_err) else np.nan,
        "rv_nb_transits": rv_n,
        "rv_amp_robust": round(rv_amp, 2) if np.isfinite(rv_amp) else np.nan,
        "rv_amp_ratio": round(rv_amp_ratio, 3) if np.isfinite(rv_amp_ratio) else np.nan,
        "rv_deficit_flag": rv_deficit_flag,
        "c_star": c_star,
        "c_star_blend_flag": c_star_blend,
        "compact_tier": obj_tier,
    }


def query_galex_cone(ra: float, dec: float, radius_arcsec: float = 5.0) -> dict:
    """Query GALEX GR6+7 AIS (VizieR CfA II/335/galex_ais) for UV flux (spots hidden hot companions!)."""
    try:
        r = requests.get(
            "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv",
            params={
                "-source": "II/335/galex_ais",
                "-c": f"{ra:.6f} {dec:+.6f}",
                "-c.rs": f"{radius_arcsec:.1f}",
                "-out": "FUVmag,NUVmag,_r",
                "-out.max": "3",
            },
            timeout=6,
        )
        lines = [l for l in r.text.splitlines() if l.strip() and not l.startswith("#")]
        if len(lines) < 4:
            return {"galex_fuv": np.nan, "galex_nuv": np.nan}
        cols = lines[0].split("\t")
        row = dict(zip(cols, lines[3].split("\t")))
        fuv = float(row["FUVmag"].strip()) if row.get("FUVmag", "").strip() else np.nan
        nuv = float(row["NUVmag"].strip()) if row.get("NUVmag", "").strip() else np.nan
        return {"galex_fuv": round(fuv, 2) if np.isfinite(fuv) else np.nan, "galex_nuv": round(nuv, 2) if np.isfinite(nuv) else np.nan}
    except Exception:
        return {"galex_fuv": np.nan, "galex_nuv": np.nan}


def query_xray_cone(ra: float, dec: float, radius_arcsec: float = 15.0) -> str:
    """Check eROSITA eRASS1 and ROSAT 2RXS via VizieR CfA for X-ray counterparts."""
    for cat, tag in [("J/A+A/682/A34/erass1-m", "eRASS1"), ("J/A+A/588/A103/cat2rxs", "2RXS")]:
        try:
            r = requests.get(
                "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv",
                params={"-source": cat, "-c": f"{ra:.6f} {dec:+.6f}", "-c.rs": f"{radius_arcsec:.1f}", "-out": "_r", "-out.max": "1"},
                timeout=6,
            )
            lines = [l for l in r.text.splitlines() if l.strip() and not l.startswith("#")]
            if len(lines) >= 4:
                sep = lines[3].split("\t")[0].strip()
                return f"{tag} ({sep}\")"
        except Exception:
            continue
    return ""


def check_tess_variability(tic_id: int, sector_files: list[tuple[int, str]]) -> dict:
    """Vet a candidate with TESS SPOC 2-min photometry for deep eclipses or self-lensing spikes."""
    if not sector_files or tic_id <= 0:
        return {"tess_sectors": 0, "tess_rms_ppm": np.nan, "tess_eclipse_flag": False, "tess_max_bright_sigma": np.nan}
    lc = load_stitched_spoc(tic_id, sector_files, max_sectors=2, clip_upward=False, workers=2)
    if lc is None:
        return {"tess_sectors": 0, "tess_rms_ppm": np.nan, "tess_eclipse_flag": False, "tess_max_bright_sigma": np.nan}
    f = lc["flux"]
    med = float(np.median(f))
    mad = 1.4826 * float(np.median(np.abs(f - med)))
    if mad <= 0:
        mad = 1e-4
    sm = np.convolve(f - med, np.ones(15) / 15.0, mode="same")
    sm_sig = 1.4826 * float(np.median(np.abs(sm)))
    min_dip = float(-np.min(sm))
    max_bright_sig = float(np.max(sm) / max(sm_sig, 1e-9))
    ecl_flag = bool(min_dip >= 0.02 and (min_dip / max(sm_sig, 1e-9)) >= 10.0)
    return {
        "tess_sectors": len(lc["sectors"]),
        "tess_rms_ppm": round(mad * 1e6, 1),
        "tess_eclipse_flag": ecl_flag,
        "tess_max_bright_sigma": round(max_bright_sig, 1),
    }


def check_ztf_variability(ra: float, dec: float) -> dict:
    """Vet a candidate with multi-year IRSA ZTF light curves (catflags==0) for eclipses or strong variability."""
    if dec < -31.0:
        return {"ztf_n_obs": 0, "ztf_baseline_yr": np.nan, "ztf_mad_mag": np.nan, "ztf_max_dip_mag": np.nan, "ztf_eclipse_flag": False}
    df = query_ztf_lightcurve(ra, dec, radius_arcsec=2.0, timeout=8)
    if df.empty or len(df) < 15:
        return {"ztf_n_obs": int(len(df)), "ztf_baseline_yr": np.nan, "ztf_mad_mag": np.nan, "ztf_max_dip_mag": np.nan, "ztf_eclipse_flag": False}

    # Evaluate per-band residuals so g/r color offset never mimics variability
    resids = []
    sigs = []
    for _, grp in df.groupby("filtercode"):
        if len(grp) < 10:
            continue
        m = grp["mag"].to_numpy(dtype=float)
        med = float(np.median(m))
        mad = 1.4826 * float(np.median(np.abs(m - med)))
        err_med = float(np.median(grp["magerr"].to_numpy(dtype=float)))
        sig = max(mad, err_med, 0.012)
        resids.append(m - med)
        sigs.append(np.full(len(m), sig))
    if not resids:
        return {"ztf_n_obs": int(len(df)), "ztf_baseline_yr": np.nan, "ztf_mad_mag": np.nan, "ztf_max_dip_mag": np.nan, "ztf_eclipse_flag": False}

    dm = np.concatenate(resids)  # positive dm = fainter (dip/eclipse!)
    sg = np.concatenate(sigs)
    dip_sig = dm / sg
    # Require >= 2 independent faint epochs > 0.12 mag and >= 7 sigma to flag an eclipser (immune to single-point cosmic rays)
    deep_dips = (dm >= 0.12) & (dip_sig >= 7.0)
    ecl_flag = bool(deep_dips.sum() >= 2)
    baseline_yr = float((df["hjd"].max() - df["hjd"].min()) / YR_DAYS)
    mad_all = 1.4826 * float(np.median(np.abs(dm)))
    # 99th-percentile fading excursion
    dip_99 = float(np.percentile(dm, 99.5))
    return {
        "ztf_n_obs": int(len(df)),
        "ztf_baseline_yr": round(baseline_yr, 2),
        "ztf_mad_mag": round(mad_all, 4),
        "ztf_max_dip_mag": round(dip_99, 3),
        "ztf_eclipse_flag": ecl_flag,
    }


def evaluate_uv_excess(host_regime: str, gmag: float, bprp0: float, fuv: float, nuv: float) -> tuple[float, bool]:
    """Flag abnormal UV excess pointing to a hidden hot luminous companion (A/B star or hot WD)."""
    nuv_g = round(nuv - gmag, 2) if (np.isfinite(nuv) and np.isfinite(gmag)) else np.nan
    fuv_g = round(fuv - gmag, 2) if (np.isfinite(fuv) and np.isfinite(gmag)) else np.nan
    excess = False
    if host_regime == "EVOLVED_GIANT":
        # Red giants normally have NUV - G > 7-9; NUV - G < 5.5 or FUV - G < 7.5 reveals a hidden hot star!
        if (np.isfinite(nuv_g) and nuv_g < 5.5) or (np.isfinite(fuv_g) and fuv_g < 7.5):
            excess = True
    elif host_regime in ("MAIN_SEQUENCE", "SUBGIANT_TURNOFF") and np.isfinite(bprp0):
        # For cool solar/K/M dwarfs ((BP-RP)_0 > 0.9), strong FUV detection (FUV - G < 6.5) or very blue NUV indicates hot WD/active chromosphere
        if bprp0 > 0.95 and ((np.isfinite(fuv_g) and fuv_g < 6.5) or (np.isfinite(nuv_g) and nuv_g < 4.5)):
            excess = True
    return nuv_g, excess


def assign_vet_status(d: dict) -> tuple[str, str]:
    """Assign transparent final vetting disposition and human-readable rejection/highlight flags."""
    flags = []
    if d.get("vsx_eclipse_flag"):
        flags.append(f"VSX_ECL({d.get('vsx_match','')})")
    if d.get("tess_eclipse_flag"):
        flags.append("TESS_ECLIPSE")
    if d.get("ztf_eclipse_flag"):
        flags.append(f"ZTF_ECLIPSE({d.get('ztf_max_dip_mag')}m)")
    if d.get("c_star_blend_flag"):
        flags.append(f"C*_BLEND({d.get('c_star')})")
    if pd.notna(d.get("rho_dark")) and pd.notna(d.get("rho_dark_err")):
        if d["rho_dark"] + 3.0 * d["rho_dark_err"] < 0.70:
            flags.append(f"LUMINOUS_COMP_RHO({d['rho_dark']})")
        elif d["rho_dark"] - 3.0 * d["rho_dark_err"] > 1.45:
            flags.append(f"ASTRO_RV_MISMATCH_RHO({d['rho_dark']})")
    if d.get("gof", 0.0) >= 3.5:
        flags.append(f"HIGH_GOF({d['gof']})")
    if pd.notna(d.get("ipd_harm_amp")) and d["ipd_harm_amp"] > 0.15:
        flags.append(f"IPD_ASYM({d['ipd_harm_amp']})")
    if d.get("rv_deficit_flag"):
        flags.append(f"RV_DEFICIT({d.get('rv_amp_ratio')})")
    if d.get("uv_excess_flag"):
        flags.append(f"UV_EXCESS(NUV-G={d.get('nuv_minus_g')})")
    if d.get("xray_match"):
        flags.append(f"XRAY({d['xray_match']})")
    if d.get("period_d", 0.0) > 1038.0:
        flags.append("P>DR3_BASELINE")

    lit_st = str(d.get("lit_status", "UNSTUDIED_NEW"))
    regime = str(d.get("host_regime", ""))

    if lit_st in ("CONFIRMED_BH", "CONFIRMED_NS", "CONFIRMED_WD", "CONFIRMED_SDB_COMPACT"):
        return f"BENCHMARK_{lit_st}", "; ".join(flags)
    if lit_st == "REFUTED_LIT":
        return "REFUTED_IN_LITERATURE", "; ".join(flags)

    # Physical/photometric falsification
    if (
        d.get("vsx_eclipse_flag")
        or d.get("tess_eclipse_flag")
        or d.get("ztf_eclipse_flag")
        or d.get("c_star_blend_flag")
        or any(f.startswith("LUMINOUS_COMP_RHO") for f in flags)
    ):
        return "REJECTED_ECLIPSE_OR_LUMINOUS", "; ".join(flags)

    # Astrometric / RV quality falsification
    if (
        d.get("gof", 0.0) >= 3.5
        or (pd.notna(d.get("ipd_harm_amp")) and d["ipd_harm_amp"] > 0.15)
        or d.get("rv_deficit_flag")
        or any(f.startswith("ASTRO_RV_MISMATCH_RHO") for f in flags)
    ):
        return "REJECTED_ASTRO_QUALITY", "; ".join(flags)

    # Evolved giant ambiguity check: MS-only Shahaf threshold cannot rule out MS companions around bright giants!
    if regime == "EVOLVED_GIANT":
        strong_giant_bh = (
            d.get("m2_dark_sun", 0.0) >= 3.5
            and d.get("amrf", 0.0) >= 1.0
            and not d.get("uv_excess_flag")
            and (pd.isna(d.get("rho_dark")) or (0.75 <= d["rho_dark"] <= 1.30))
        )
        if not strong_giant_bh:
            flags.append("GIANT_MS_COMP_POSSIBLE")
            return "GIANT_HOST_AMBIGUOUS", "; ".join(flags)

    if lit_st == "OPEN_LIT_INCOMPLETE":
        return "OPEN_FOLLOWUP_CANDIDATE", "; ".join(flags)

    return "NEW_UNSTUDIED_CANDIDATE", "; ".join(flags)


def vet_one_candidate(r_dict: dict, tic_id: int, manifest_all: dict, cached_arch: dict | None = None) -> tuple[dict, dict]:
    """Run full multi-archive vetting (VSX, GALEX, X-ray, TESS SPOC, IRSA ZTF) with optional per-source cache."""
    ra, dec = float(r_dict["ra"]), float(r_dict["dec"])
    if cached_arch is not None:
        arch = dict(cached_arch)
    else:
        vsx = query_vsx_cone(ra, dec, radius_arcsec=12.0)
        vsx_str = f"{vsx[0]['name']} ({vsx[0]['type']})" if vsx else ""
        vsx_ecl = bool(vsx and _VSX_ECL_RE.search(vsx[0].get("type", "")))
        galex = query_galex_cone(ra, dec, radius_arcsec=5.0)
        xray = query_xray_cone(ra, dec, radius_arcsec=15.0)
        sfiles = manifest_all.get(tic_id, []) if tic_id > 0 else []
        tess_info = check_tess_variability(tic_id, sfiles)
        ztf_info = check_ztf_variability(ra, dec)
        arch = {
            "tic_id": tic_id if tic_id > 0 else np.nan,
            "vsx_match": vsx_str,
            "vsx_eclipse_flag": vsx_ecl,
            "galex_fuv": galex["galex_fuv"],
            "galex_nuv": galex["galex_nuv"],
            "xray_match": xray,
            **tess_info,
            **ztf_info,
        }

    nuv_g, uv_exc = evaluate_uv_excess(
        r_dict["host_regime"], float(r_dict["gmag"]), float(r_dict["bp_rp0"]),
        float(arch["galex_fuv"]) if pd.notna(arch.get("galex_fuv")) else np.nan,
        float(arch["galex_nuv"]) if pd.notna(arch.get("galex_nuv")) else np.nan,
    )
    has_tess = int(arch.get("tess_sectors", 0)) > 0
    has_ztf = int(arch.get("ztf_n_obs", 0)) >= 15
    phot_cov = "TESS+ZTF" if (has_tess and has_ztf) else ("TESS" if has_tess else ("ZTF" if has_ztf else "NONE"))

    d = dict(r_dict)
    d.update(arch)
    d["nuv_minus_g"] = nuv_g
    d["uv_excess_flag"] = uv_exc
    d["phot_vet_coverage"] = phot_cov
    status, flags = assign_vet_status(d)
    d["vet_status"] = status
    d["vet_flags"] = flags
    return d, arch


def make_diagnostic_plots(df_class3: pd.DataFrame, df_vetted: pd.DataFrame) -> None:
    """Generate 3 upgraded diagnostic figures in PLOT_DIR."""
    # --- Figure 1: Upgraded 2-panel AMRF Discovery Map + Mass-Period Plane ---
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.8))
    ax0, ax1 = axes

    m_grid = np.linspace(0.3, 2.2, 120)
    ax0.plot(m_grid, [shahaf_thresholds(m)[0] for m in m_grid], "--", color="#666666", lw=1.3, label="Max single MS companion (Class I/II)")
    ax0.plot(m_grid, [shahaf_thresholds(m)[1] for m in m_grid], "-", color="black", lw=2.0, label="Max MS triple binary (Class III boundary)")
    ax0.fill_between(m_grid, [shahaf_thresholds(m)[1] for m in m_grid], 2.8, color="#d62728", alpha=0.04)

    # Background evolved giants (shown faded so user sees why v1 was giant-dominated!)
    giants = df_class3[df_class3["host_regime"] == "EVOLVED_GIANT"]
    ms_wd = df_class3[(df_class3["host_regime"].isin(["MAIN_SEQUENCE", "SUBGIANT_TURNOFF"])) & (df_class3["compact_tier"] == "MASSIVE_WD_CANDIDATE")]
    if not giants.empty:
        ax0.scatter(giants["m1_sun"], giants["amrf"], s=22, marker="s", color="#bbbbbb", alpha=0.38, label=f"Evolved Giants (ambiguous, n={len(giants)})", zorder=2)
    if not ms_wd.empty:
        ax0.scatter(ms_wd["m1_sun"], ms_wd["amrf"], s=26, marker="o", color="#4c78a8", alpha=0.45, label=f"MS/Subgiant Massive WD (n={len(ms_wd)})", zorder=3)

    # Overlay vetted BH/NS categories cleanly
    cat_styles = [
        ("REFUTED_IN_LITERATURE", "#888888", "x", 55, 0.75, "Refuted in Lit. (RV/triple)"),
        ("REJECTED_ASTRO_QUALITY", "#b07aa1", "v", 45, 0.70, "Rejected (GoF / RV deficit)"),
        ("REJECTED_ECLIPSE_OR_LUMINOUS", "#9c755f", "v", 45, 0.75, "Rejected (Eclipse / C* / rho)"),
        ("BENCHMARK_CONFIRMED_NS", "#ff7f0e", "D", 60, 0.90, "Confirmed NS (El-Badry+24/26)"),
        ("OPEN_FOLLOWUP_CANDIDATE", "#2ca02c", "^", 85, 0.95, "Open Follow-up Candidate"),
        ("NEW_UNSTUDIED_CANDIDATE", "#00bcd4", "P", 95, 0.98, "New Unstudied MS/SG Candidate"),
        ("BENCHMARK_CONFIRMED_BH", "#d62728", "*", 190, 0.98, "Confirmed BH (Gaia BH1/BH2)"),
    ]
    for st, col, mk, sz, alp, lbl in cat_styles:
        sub = df_vetted[df_vetted["vet_status"] == st]
        if sub.empty:
            continue
        kw = {"edgecolors": "black", "linewidths": 0.55} if mk != "x" else {"linewidths": 1.4}
        ax0.scatter(sub["m1_sun"], sub["amrf"], s=sz, marker=mk, color=col, alpha=alp, label=f"{lbl} (n={len(sub)})", zorder=5, **kw)

    # Annotate key anchors & top non-overlapping open/new candidates cleanly
    key_left = {
        "4373465352415301632": ("Gaia BH1", (8, -2), "bold", "black"),
        "6328149636482597888": ("Gaia NS1", (8, 4), "bold", "black"),
        "4744087975990080896": ("080896 (1.57M☉, open)", (10, 6), "normal", "#156415"),
        "6842264299919674752": ("674752 (1.97M☉, new)", (12, 12), "normal", "#005b66"),
        "6687541573416724608": ("724608 (1.85M☉, open)", (12, 14), "normal", "#156415"),
        "3416706995764557568": ("557568 (1.56M☉, new ASB1)", (16, 20), "normal", "#005b66"),
    }
    for _, r in df_vetted.iterrows():
        sid = str(r["source_id"])
        if sid in key_left and r["m1_sun"] <= 2.15:
            lbl, off, fw, col_t = key_left[sid]
            ax0.annotate(
                lbl, (r["m1_sun"], r["amrf"]), fontsize=7.6, fontweight=fw, color=col_t,
                xytext=off, textcoords="offset points",
                arrowprops={"arrowstyle": "-", "color": col_t, "lw": 0.7, "alpha": 0.7},
            )

    ax0.set_xlim(0.25, 2.2)
    ax0.set_ylim(0.45, min(2.65, float(df_vetted["amrf"].max()) + 0.25))
    ax0.set_xlabel("Luminous Primary Mass M₁ (M☉)")
    ax0.set_ylabel("Astrometric Mass Ratio Function (AMRF)")
    ax0.set_title("Gaia DR3 Class III Dark-Companion Discovery Map (v2: MS vs. Giant Separated)")
    ax0.legend(fontsize=7.2, loc="upper right", framealpha=0.92)
    ax0.grid(alpha=0.25)

    # Right panel: M_2 vs Period (MS/Subgiant + Benchmarks)
    ax1.axhspan(1.25, 2.3, color="#ff7f0e", alpha=0.09, label="NS Mass Band (1.25–2.3 M☉)")
    ax1.axhspan(2.3, 5.0, color="#9467bd", alpha=0.07, label="Lower Mass Gap (2.3–5.0 M☉)")
    ax1.axhline(1.4, color="#ff7f0e", ls=":", lw=1.1)
    ax1.axhline(3.0, color="#d62728", ls="--", lw=1.1)

    for st, col, mk, sz, alp, lbl in cat_styles:
        sub = df_vetted[df_vetted["vet_status"] == st]
        if sub.empty:
            continue
        ax1.errorbar(
            sub["period_d"], sub["m2_dark_sun"], yerr=sub["m2_dark_err"],
            fmt=mk, ms=np.sqrt(sz) * 0.85, color=col, alpha=alp, elinewidth=0.75, ecolor="#aaaaaa",
            markeredgecolor="black" if mk != "x" else col, markeredgewidth=0.45, label=lbl, zorder=5,
        )
    key_right = {
        "4373465352415301632": ("Gaia BH1", (8, 2), "bold", "black"),
        "5870569352746779008": ("Gaia BH2", (-48, 8), "bold", "black"),
        "6328149636482597888": ("Gaia NS1", (-44, 10), "bold", "black"),
        "6842264299919674752": ("674752", (-18, 12), "normal", "#005b66"),
        "6687541573416724608": ("724608", (-18, 12), "normal", "#156415"),
        "1386979565629462912": ("462912", (-46, 8), "normal", "#005b66"),
        "3416706995764557568": ("557568", (-44, -14), "normal", "#005b66"),
    }
    for _, r in df_vetted.iterrows():
        sid = str(r["source_id"])
        if sid in key_right:
            lbl, off, fw, col_t = key_right[sid]
            ax1.annotate(
                lbl, (r["period_d"], r["m2_dark_sun"]), fontsize=7.6, fontweight=fw, color=col_t,
                xytext=off, textcoords="offset points",
                arrowprops={"arrowstyle": "-", "color": col_t, "lw": 0.7, "alpha": 0.7},
            )

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(35, 1950)
    ax1.set_ylim(0.85, 22.0)
    ax1.set_xlabel("Orbital Period P (days)")
    ax1.set_ylabel("Dark Companion Dynamical Mass M₂ (M☉)")
    ax1.set_title("Vetted Dark-Companion Mass vs. Period (Confirmed, Refuted, Open & New)")
    ax1.legend(fontsize=6.9, loc="upper left", framealpha=0.92)
    ax1.grid(True, which="both", alpha=0.25)

    plt.tight_layout()
    fig.savefig(PLOT_DIR / "gaia_dr3_bh_ns_amrf_discovery_map.png", dpi=150)
    plt.close(fig)

    # --- Figure 2: Extinction-Corrected HR Diagram (M_G0 vs (BP-RP)_0) ---
    fig2, ax = plt.subplots(figsize=(8.0, 5.8))
    reg_styles = [
        ("EVOLVED_GIANT", "#bbbbbb", "s", 24, 0.45, "Evolved Giants (AMRF ambiguous)"),
        ("SUBGIANT_TURNOFF", "#72b7b2", "o", 30, 0.60, "Subgiant / Turnoff Class III"),
        ("MAIN_SEQUENCE", "#4c78a8", "o", 28, 0.55, "Main-Sequence Class III"),
        ("HOT_SUBDWARF", "#9467bd", "P", 70, 0.90, "Hot Subdwarf (sdB)"),
    ]
    for reg, col, mk, sz, alp, lbl in reg_styles:
        sub = df_class3[df_class3["host_regime"] == reg]
        if not sub.empty:
            ax.scatter(sub["bp_rp0"], sub["M_G0"], s=sz, marker=mk, color=col, alpha=alp, label=f"{lbl} (n={len(sub)})", zorder=2)

    for st, col, mk, sz, lbl in [
        ("BENCHMARK_CONFIRMED_NS", "#ff7f0e", "D", 60, "Confirmed NS"),
        ("OPEN_FOLLOWUP_CANDIDATE", "#2ca02c", "^", 85, "Open Follow-up"),
        ("NEW_UNSTUDIED_CANDIDATE", "#00bcd4", "P", 95, "New Unstudied MS/SG"),
        ("BENCHMARK_CONFIRMED_BH", "#d62728", "*", 180, "Confirmed BH (BH1/BH2)"),
    ]:
        sub = df_vetted[df_vetted["vet_status"] == st]
        if not sub.empty:
            ax.scatter(sub["bp_rp0"], sub["M_G0"], s=sz, marker=mk, color=col, edgecolors="black", linewidths=0.55, label=f"{lbl} (n={len(sub)})", zorder=5)

    ax.axhline(2.5, color="#888888", ls="--", lw=1.0, alpha=0.7)
    ax.text(2.4, 2.35, "Giant boundary (M_G0 = 2.5)", fontsize=7.5, color="#555555", ha="right")
    ax.invert_yaxis()
    ax.set_xlabel("Dereddened Gaia Color (BP − RP)₀ (mag)")
    ax.set_ylabel("Dereddened Absolute Magnitude M_G,0 (mag)")
    ax.set_title("Extinction-Corrected HR Diagram of Gaia DR3 Class III Hosts (v2)")
    ax.legend(fontsize=7.6, loc="lower left", framealpha=0.92)
    ax.grid(alpha=0.25)
    plt.tight_layout()
    fig2.savefig(PLOT_DIR / "gaia_dr3_bh_ns_host_cmd.png", dpi=150)
    plt.close(fig2)

    # --- Figure 3: 3D AstroSpectroSB1 Darkness Ratio Diagnostic (rho_dark vs M_2) ---
    asb = df_class3[df_class3["rho_dark"].notna()].copy()
    if not asb.empty:
        fig3, ax = plt.subplots(figsize=(8.6, 5.4))
        ax.axhline(1.0, color="black", ls="-", lw=1.4, label="Ideal Dark Companion (ρ_dark = a_phot / a_1 = 1.0)")
        ax.axhspan(0.75, 1.25, color="#2ca02c", alpha=0.08, label="Dark-companion consistency band (0.75–1.25)")
        ax.axhline(0.70, color="#d62728", ls="--", lw=1.1, label="Luminous-companion dilution threshold (ρ < 0.70)")

        giants_asb = asb[asb["host_regime"] == "EVOLVED_GIANT"]
        ms_asb = asb[asb["host_regime"].isin(["MAIN_SEQUENCE", "SUBGIANT_TURNOFF"])]
        if not giants_asb.empty:
            ax.errorbar(giants_asb["m2_dark_sun"], giants_asb["rho_dark"], yerr=giants_asb["rho_dark_err"],
                        fmt="s", ms=5, color="#aaaaaa", alpha=0.55, elinewidth=0.7, label=f"Evolved Giant AstroSpectroSB1 (n={len(giants_asb)})")
        if not ms_asb.empty:
            ax.errorbar(ms_asb["m2_dark_sun"], ms_asb["rho_dark"], yerr=ms_asb["rho_dark_err"],
                        fmt="D", ms=6.5, color="#1f77b4", alpha=0.85, markeredgecolor="black", markeredgewidth=0.5,
                        elinewidth=0.9, label=f"MS/Subgiant AstroSpectroSB1 (n={len(ms_asb)})")

        # Highlight vetted benchmarks / open / new / refuted AstroSpectroSB1s cleanly
        v_asb = df_vetted[df_vetted["rho_dark"].notna()]
        asb_groups = [
            ("BENCHMARK_CONFIRMED_BH", "#d62728", "*", 165, "Confirmed BH (Gaia BH2)"),
            ("BENCHMARK_CONFIRMED_NS", "#ff7f0e", "D", 75, "Confirmed NS (El-Badry+24/26)"),
            ("OPEN_FOLLOWUP_CANDIDATE", "#2ca02c", "^", 95, "Open Follow-up (724608)"),
            ("NEW_UNSTUDIED_CANDIDATE", "#00bcd4", "P", 105, "New Unstudied MS/SG"),
            ("REFUTED_IN_LITERATURE", "#555555", "x", 70, "Refuted in Lit. (326380...)"),
        ]
        for st, col, mk, sz, glbl in asb_groups:
            sub = v_asb[v_asb["vet_status"] == st]
            if sub.empty:
                continue
            kw = {"edgecolors": "black", "linewidths": 0.6} if mk != "x" else {"linewidths": 1.6}
            ax.scatter(sub["m2_dark_sun"], sub["rho_dark"], s=sz, marker=mk, color=col, label=f"{glbl} (n={len(sub)})", zorder=6, **kw)

        asb_labels = {
            "5870569352746779008": ("Gaia BH2", (-42, 10), "bold", "black"),
            "6687541573416724608": ("724608 (open)", (10, 10), "normal", "#156415"),
            "3416706995764557568": ("557568 (new)", (10, -16), "normal", "#005b66"),
            "3263804373319076480": ("9076480 (refuted)", (8, 4), "normal", "#444444"),
            "5136025521527939072": ("J0152-2049", (10, 8), "normal", "#b35900"),
            "3494029910469026432": ("J1150-2203", (-58, 12), "normal", "#b35900"),
        }
        for _, r in v_asb.iterrows():
            sid = str(r["source_id"])
            if sid in asb_labels:
                lbl, off, fw, col_t = asb_labels[sid]
                ax.annotate(
                    lbl, (r["m2_dark_sun"], r["rho_dark"]), fontsize=7.6, fontweight=fw, color=col_t,
                    xytext=off, textcoords="offset points",
                    arrowprops={"arrowstyle": "-", "color": col_t, "lw": 0.7, "alpha": 0.7},
                )

        ax.set_xscale("log")
        ax.set_ylim(0.0, min(2.2, float(np.nanpercentile(asb["rho_dark"], 98)) + 0.35))
        ax.set_xlabel("Dark Companion Dynamical Mass M₂ (M☉)")
        ax.set_ylabel("3D Darkness Ratio  ρ_dark = (a₀ / ϖ) sin(i) / √(C² + H²)")
        ax.set_title("AstroSpectroSB1 3D Astrometry-vs-RV Companion Darkness Diagnostic")
        ax.legend(fontsize=7.6, loc="upper right", framealpha=0.92)
        ax.grid(True, which="both", alpha=0.25)
        plt.tight_layout()
        fig3.savefig(PLOT_DIR / "gaia_dr3_astrospectrosb1_darkness_check.png", dpi=150)
        plt.close(fig3)


def main() -> None:
    parser = argparse.ArgumentParser(description="Campaign 2B v2: Dormant BH & NS Discovery & Vetting Pipeline")
    parser.add_argument("--refresh", action="store_true", help="Force re-fetch of Gaia TAP and published reference catalogs")
    parser.add_argument("--max-vet", type=int, default=130, help="Maximum candidates to run live multi-archive vetting on")
    args = parser.parse_args()

    print("=== Campaign 2B (v2 Upgraded): Dormant BHs & NSs (Gaia DR3 AMRF + 3D AstroSpectroSB1 + Multi-Archive Vetting) ===")

    # 1. Load published Gaia DR3 compact-object censuses (El-Badry+24, El-Badry+26, Shahaf+23)
    lit_map, shahaf_map, eb24_ns_ids = load_published_compact_catalogs(refresh=args.refresh)

    # 2. Query Gaia DR3 Orbital + AstroSpectroSB1 (broadened so zero benchmarks or NS candidates are missed!)
    adql_ast = (
        "SELECT TOP 3500 n.source_id, n.nss_solution_type, n.ra, n.dec, n.parallax, n.parallax_error, "
        "n.period, n.period_error, n.eccentricity, n.eccentricity_error, "
        "n.a_thiele_innes, n.a_thiele_innes_error, n.b_thiele_innes, n.b_thiele_innes_error, "
        "n.f_thiele_innes, n.f_thiele_innes_error, n.g_thiele_innes, n.g_thiele_innes_error, "
        "n.c_thiele_innes, n.c_thiele_innes_error, n.h_thiele_innes, n.h_thiele_innes_error, "
        "n.significance, n.goodness_of_fit, n.flags, "
        "g.phot_g_mean_mag, g.bp_rp, g.phot_bp_rp_excess_factor, g.ipd_frac_multi_peak, "
        "g.ipd_gof_harmonic_amplitude, g.ruwe, g.rv_nb_transits, g.rv_amplitude_robust, g.radial_velocity_error, "
        "(g.phot_g_mean_mag + 5.0 * LOG10(n.parallax) - 10.0) AS mg, "
        "ap.mass_flame, ap.radius_flame, ap.lum_flame, ap.teff_gspphot, ap.logg_gspphot, ap.mh_gspphot, "
        "ap.ag_gspphot, ap.ebpminrp_gspphot, "
        "(SQRT(0.5*(n.a_thiele_innes*n.a_thiele_innes + n.b_thiele_innes*n.b_thiele_innes "
        "    + n.f_thiele_innes*n.f_thiele_innes + n.g_thiele_innes*n.g_thiele_innes)) / n.parallax) "
        "    / POWER(n.period / 365.25, 0.6667) AS amrf_approx "
        "FROM gaiadr3.nss_two_body_orbit AS n "
        "JOIN gaiadr3.gaia_source AS g ON n.source_id = g.source_id "
        "LEFT OUTER JOIN gaiadr3.astrophysical_parameters AS ap ON n.source_id = ap.source_id "
        "WHERE n.nss_solution_type IN ('Orbital', 'AstroSpectroSB1') "
        "AND n.parallax > 0.25 AND (n.parallax / n.parallax_error) > 8.0 "
        "AND n.significance > 10.0 AND n.goodness_of_fit < 6.0 "
        "AND n.period BETWEEN 20.0 AND 1500.0 "
        "AND (g.ipd_frac_multi_peak IS NULL OR g.ipd_frac_multi_peak <= 3) "
        "AND (SQRT(0.5*(n.a_thiele_innes*n.a_thiele_innes + n.b_thiele_innes*n.b_thiele_innes "
        "    + n.f_thiele_innes*n.f_thiele_innes + n.g_thiele_innes*n.g_thiele_innes)) / n.parallax) "
        "    / POWER(n.period / 365.25, 0.6667) > 0.48 "
        "ORDER BY amrf_approx DESC"
    )
    print("\n[1/5] Querying Gaia DR3 astrometric orbits (Orbital + AstroSpectroSB1)...")
    df_ast = query_gaia_tap_robust(adql_ast, cache_path=CACHE_DIR / "gaia_dr3_astrometric_v2.csv", refresh=args.refresh, timeout=50)
    print(f"  Retrieved {len(df_ast)} high-AMRF Gaia DR3 astrometric orbits.")
    if df_ast.empty:
        print("ERROR: Failed to retrieve Gaia DR3 astrometric catalog.")
        return

    # 3. Compute extinction-corrected host regimes, AMRF, dark M_2, and 3D AstroSpectroSB1 physics
    print("\n[2/5] Computing extinction-corrected HR regimes, Monte Carlo AMRF, and 3D AstroSpectroSB1 darkness ratios...")
    rows_out = []
    for _, row in df_ast.iterrows():
        mc = mc_orbit_physics(row, n_mc=600)
        if mc["shahaf_class"] != "CLASS_III_DARK":
            continue
        sid = int(row["source_id"])
        lit = lit_map.get(sid, {"lit_status": "UNSTUDIED_NEW", "lit_source": "", "lit_note": "", "eb24_ns21": False})
        sh = shahaf_map.get(sid, {"shahaf23_piii": np.nan, "shahaf23_m2min": np.nan})
        bprp_ex = float(row["phot_bp_rp_excess_factor"]) if pd.notna(row.get("phot_bp_rp_excess_factor")) else np.nan
        ipd_harm = float(row["ipd_gof_harmonic_amplitude"]) if pd.notna(row.get("ipd_gof_harmonic_amplitude")) else np.nan

        rows_out.append({
            "source_id": str(sid),
            "solution_type": str(row["nss_solution_type"]),
            "ra": round(float(row["ra"]), 6),
            "dec": round(float(row["dec"]), 6),
            "gmag": round(float(row["phot_g_mean_mag"]), 2),
            "M_G": round(float(row["mg"]), 2),
            "bp_rp": round(float(row["bp_rp"]), 3) if pd.notna(row.get("bp_rp")) else np.nan,
            "dist_pc": round(1000.0 / float(row["parallax"]), 1),
            "period_d": round(float(row["period"]), 2),
            "ecc": round(float(row["eccentricity"]) if pd.notna(row.get("eccentricity")) else 0.0, 3),
            "significance": round(float(row["significance"]), 1),
            "gof": round(float(row["goodness_of_fit"]), 2),
            "ruwe": round(float(row["ruwe"]), 2) if pd.notna(row.get("ruwe")) else np.nan,
            "bprp_excess": round(bprp_ex, 3) if np.isfinite(bprp_ex) else np.nan,
            "ipd_harm_amp": round(ipd_harm, 3) if np.isfinite(ipd_harm) else np.nan,
            "lit_status": lit["lit_status"],
            "lit_source": lit["lit_source"],
            "lit_note": lit["lit_note"],
            "eb24_ns21": bool(lit["eb24_ns21"]),
            "shahaf23_piii": sh["shahaf23_piii"],
            **mc,
        })

    df_class3 = pd.DataFrame(rows_out)
    df_class3 = df_class3.sort_values(["m2_dark_sun", "amrf"], ascending=[False, False]).reset_index(drop=True)
    df_class3.to_csv(OUT_DIR / "gaia_dr3_class3_all_dark_companions.csv", index=False)

    print(f"  Strict Shahaf Class III dark-companion systems: {len(df_class3)}")
    print(pd.crosstab(df_class3["compact_tier"], df_class3["host_regime"], margins=True).to_string())

    # 4. Select priority vetting queue:
    #    (a) ALL Main-Sequence & Subgiant BH/NS candidates (M2 >= 1.25 M_sun) — never crowded out by giants!
    #    (b) ALL known BH/NS benchmarks (including Gaia BH2 giant host) & Hot Subdwarfs with M2 >= 1.25
    #    (c) Top Giant-host BH candidates (M2 >= 3.0) or high-mass AstroSpectroSB1 giants (M2 >= 2.2, rho >= 0.75)
    is_ms_sg = df_class3["host_regime"].isin(["MAIN_SEQUENCE", "SUBGIANT_TURNOFF"])
    is_bh_ns = df_class3["compact_tier"].isin(["BLACK_HOLE_CANDIDATE", "NEUTRON_STAR_CANDIDATE"])
    is_bench = df_class3["lit_status"].isin(["CONFIRMED_BH", "CONFIRMED_NS", "CONFIRMED_SDB_COMPACT"])
    is_top_giant = (df_class3["host_regime"] == "EVOLVED_GIANT") & (
        (df_class3["m2_dark_sun"] >= 3.0)
        | ((df_class3["m2_dark_sun"] >= 2.2) & (df_class3["rho_dark"].fillna(0) >= 0.75))
    )
    vet_pool = df_class3[(is_ms_sg & is_bh_ns) | is_bench | is_top_giant | (df_class3["host_regime"] == "HOT_SUBDWARF")].copy()
    # Rank vetting priority: MS/Subgiant & BH benchmarks first, sorted by AMRF & M2 descending
    vet_pool["_prio"] = np.where(
        vet_pool["lit_status"] == "CONFIRMED_BH", 0,
        np.where(vet_pool["host_regime"] == "MAIN_SEQUENCE", 1,
                 np.where(vet_pool["host_regime"] == "SUBGIANT_TURNOFF", 2, 3))
    )
    vet_pool = vet_pool.sort_values(["_prio", "amrf", "m2_dark_sun"], ascending=[True, False, False]).drop(columns=["_prio"])
    if len(vet_pool) > args.max_vet:
        vet_pool = vet_pool.head(args.max_vet).copy()

    print(f"\n[3/5] Running multi-wavelength & time-domain vetting on {len(vet_pool)} prioritized candidates (TIC82 + VSX + GALEX + eRASS1/2RXS + TESS SPOC + IRSA ZTF)...")
    vet_cache_path = CACHE_DIR / "multiarchive_vet_cache.json"
    vet_cache: dict[str, dict] = {}
    if not args.refresh and vet_cache_path.exists():
        try:
            vet_cache = json.loads(vet_cache_path.read_text())
            print(f"  [cache] Loaded {len(vet_cache)} cached multi-archive vetting records.")
        except Exception:
            vet_cache = {}

    manifest_all = SPOCManifestIndex().get_all()
    vet_records = vet_pool.to_dict("records")
    uncached_items = [
        (int(r["source_id"]), float(r["ra"]), float(r["dec"]))
        for r in vet_records
        if str(r["source_id"]) not in vet_cache
    ]
    g2t = bulk_coords_to_tic(uncached_items, radius_arcsec=5.0, max_workers=8) if uncached_items else {}

    # Use moderate concurrency (5 workers) + incremental cache saves so IRSA ZTF & VizieR stay fast & resumable
    with ThreadPoolExecutor(max_workers=5) as pool:
        futs = [
            pool.submit(
                vet_one_candidate,
                rec,
                g2t.get(int(rec["source_id"]), -1),
                manifest_all,
                vet_cache.get(str(rec["source_id"])),
            )
            for rec in vet_records
        ]
        vetted_rows = []
        for idx, (rec, fut) in enumerate(zip(vet_records, futs), 1):
            row_d, arch_d = fut.result()
            vetted_rows.append(row_d)
            vet_cache[str(rec["source_id"])] = {
                k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in arch_d.items()
            }
            if idx % 20 == 0 or idx == len(vet_records):
                vet_cache_path.write_text(json.dumps(vet_cache, indent=2))
                print(f"  [vet] {idx}/{len(vet_records)} candidates complete...", flush=True)

    df_vetted = pd.DataFrame(vetted_rows)
    # Sort vetted catalog cleanly by status group then M2 descending
    status_order = {
        "BENCHMARK_CONFIRMED_BH": 0,
        "NEW_UNSTUDIED_CANDIDATE": 1,
        "OPEN_FOLLOWUP_CANDIDATE": 2,
        "BENCHMARK_CONFIRMED_NS": 3,
        "BENCHMARK_CONFIRMED_SDB_COMPACT": 4,
        "BENCHMARK_CONFIRMED_WD": 5,
        "GIANT_HOST_AMBIGUOUS": 6,
        "REJECTED_ASTRO_QUALITY": 7,
        "REJECTED_ECLIPSE_OR_LUMINOUS": 8,
        "REFUTED_IN_LITERATURE": 9,
    }
    df_vetted["_sord"] = df_vetted["vet_status"].map(status_order).fillna(99)
    df_vetted = df_vetted.sort_values(["_sord", "m2_dark_sun", "amrf"], ascending=[True, False, False]).drop(columns=["_sord"]).reset_index(drop=True)
    df_vetted.to_csv(OUT_DIR / "top_bh_ns_candidates_vetted.csv", index=False)

    print("\n  Vetted Disposition Summary:")
    print(df_vetted["vet_status"].value_counts().to_string())

    # Print standout NEW & OPEN candidates
    survivors = df_vetted[df_vetted["vet_status"].isin(["NEW_UNSTUDIED_CANDIDATE", "OPEN_FOLLOWUP_CANDIDATE"])]
    print(f"\n  Surviving OPEN ({int((df_vetted['vet_status']=='OPEN_FOLLOWUP_CANDIDATE').sum())}) & NEW UNSTUDIED ({int((df_vetted['vet_status']=='NEW_UNSTUDIED_CANDIDATE').sum())}) Candidates:")
    for _, r in survivors.iterrows():
        rho_s = f", rho={r['rho_dark']:.2f}" if pd.notna(r["rho_dark"]) else ""
        print(
            f"    [{r['vet_status']:23s}] Gaia {r['source_id']} ({r['host_regime']}, {r['solution_type']}): "
            f"G={r['gmag']:.2f}, M_G0={r['M_G0']:.2f}, M1={r['m1_sun']:.2f}, M2={r['m2_dark_sun']:.2f}±{r['m2_dark_err']:.2f} M☉, "
            f"AMRF={r['amrf']:.2f}, P={r['period_d']:.1f}d, e={r['ecc']:.2f}, GoF={r['gof']:.2f}{rho_s} | phot={r['phot_vet_coverage']} | {r['lit_note']}"
        )

    # 5. Query & annotate auxiliary High-f(M) SB1 and Ellipsoidal compact-companion catalogs
    print("\n[4/5] Querying & annotating auxiliary Gaia DR3 SB1 and Ellipsoidal catalogs...")
    adql_sb1 = (
        "SELECT TOP 250 n.source_id, n.nss_solution_type, g.ra, g.dec, g.parallax, g.parallax_error, "
        "n.period, n.period_error, n.eccentricity, n.semi_amplitude_primary, n.semi_amplitude_primary_error, "
        "n.significance, n.goodness_of_fit, g.phot_g_mean_mag, g.bp_rp, "
        "(g.phot_g_mean_mag + 5.0 * LOG10(g.parallax) - 10.0) AS mg, "
        "ap.mass_flame, ap.ag_gspphot, ap.ebpminrp_gspphot, ap.logg_gspphot, "
        "(n.period * POWER(n.semi_amplitude_primary, 3) * POWER(1.0 - n.eccentricity*n.eccentricity, 1.5) * 1.0361e-7) AS fm "
        "FROM gaiadr3.nss_two_body_orbit AS n "
        "JOIN gaiadr3.gaia_source AS g ON n.source_id = g.source_id "
        "LEFT OUTER JOIN gaiadr3.astrophysical_parameters AS ap ON n.source_id = ap.source_id "
        "WHERE n.nss_solution_type = 'SB1' "
        "AND g.parallax > 0.2 AND g.parallax_over_error > 5.0 "
        "AND n.significance > 15.0 AND n.goodness_of_fit < 3.5 "
        "AND n.period > 2.0 AND n.semi_amplitude_primary > 45.0 "
        "AND (n.period * POWER(n.semi_amplitude_primary, 3) * POWER(1.0 - n.eccentricity*n.eccentricity, 1.5) * 1.0361e-7) > 0.35 "
        "ORDER BY fm DESC"
    )
    df_sb1 = query_gaia_tap_robust(adql_sb1, cache_path=CACHE_DIR / "gaia_dr3_sb1_v2.csv", refresh=args.refresh, timeout=50)
    if not df_sb1.empty:
        df_sb1["f_mass_sun"] = (
            df_sb1["period"] * (df_sb1["semi_amplitude_primary"] ** 3)
            * ((1.0 - df_sb1["eccentricity"] ** 2) ** 1.5) * 1.0361e-7
        )
        regimes, m1s, m2_mins, lit_sts, lit_notes = [], [], [], [], []
        for _, r in df_sb1.iterrows():
            ag = float(r["ag_gspphot"]) if pd.notna(r.get("ag_gspphot")) else 0.0
            eb = float(r["ebpminrp_gspphot"]) if pd.notna(r.get("ebpminrp_gspphot")) else 0.0
            mg0 = float(r["mg"]) - ag
            bprp0 = (float(r["bp_rp"]) - eb) if pd.notna(r.get("bp_rp")) else np.nan
            reg, m1v, _, _ = classify_host_and_mass(
                mg0, bprp0,
                float(r["mass_flame"]) if pd.notna(r.get("mass_flame")) else np.nan,
                float(r["logg_gspphot"]) if pd.notna(r.get("logg_gspphot")) else np.nan,
                np.nan,
            )
            m2m = solve_m2_from_fm_inc(float(r["f_mass_sun"]), m1v, 1.0)
            lit = lit_map.get(int(r["source_id"]), {"lit_status": "UNSTUDIED_NEW", "lit_note": ""})
            regimes.append(reg)
            m1s.append(round(m1v, 3))
            m2_mins.append(round(m2m, 3) if np.isfinite(m2m) else np.nan)
            lit_sts.append(lit["lit_status"])
            lit_notes.append(lit["lit_note"])
        df_sb1["host_regime"] = regimes
        df_sb1["m1_est"] = m1s
        df_sb1["m2_min_sun"] = m2_mins
        df_sb1["lit_status"] = lit_sts
        df_sb1["lit_note"] = lit_notes
        df_sb1.sort_values("f_mass_sun", ascending=False).to_csv(OUT_DIR / "gaia_dr3_high_fm_sb1.csv", index=False)
        n_sb1_ref = int((df_sb1["lit_status"] == "REFUTED_LIT").sum())
        print(f"  High-f(M) SB1s saved: {len(df_sb1)} ({n_sb1_ref} explicitly refuted in El-Badry+26 census).")

    adql_ellip = (
        "SELECT TOP 150 v.source_id, v.period, v.period_error, v.alpha, "
        "v.mod_min_mass_ratio, v.mod_min_mass_ratio_one_sigma, v.mod_min_mass_ratio_three_sigma, "
        "g.ra, g.dec, g.phot_g_mean_mag, g.bp_rp, g.parallax, "
        "(g.phot_g_mean_mag + 5.0 * LOG10(g.parallax) - 10.0) AS mg "
        "FROM gaiadr3.vari_compact_companion AS v "
        "JOIN gaiadr3.gaia_source AS g ON v.source_id = g.source_id "
        "WHERE g.parallax > 0.2 AND g.parallax_over_error > 5.0 "
        "AND v.mod_min_mass_ratio_one_sigma > 1.0 "
        "ORDER BY v.mod_min_mass_ratio_one_sigma DESC"
    )
    df_ellip = query_gaia_tap_robust(adql_ellip, cache_path=CACHE_DIR / "gaia_dr3_ellipsoidal_v2.csv", refresh=args.refresh, timeout=45)
    if not df_ellip.empty:
        # Fast VSX + ZTF check on all ellipsoidal candidates (only ~19 rows)
        def _vet_ellip(r_dict: dict) -> dict:
            ra, dec = float(r_dict["ra"]), float(r_dict["dec"])
            vsx = query_vsx_cone(ra, dec, radius_arcsec=10.0)
            ztf = check_ztf_variability(ra, dec)
            out = dict(r_dict)
            out["vsx_match"] = f"{vsx[0]['name']} ({vsx[0]['type']})" if vsx else ""
            out["vsx_eclipse_flag"] = bool(vsx and _VSX_ECL_RE.search(vsx[0].get("type", "")))
            out.update(ztf)
            return out
        with ThreadPoolExecutor(max_workers=8) as pool:
            ellip_vetted = list(pool.map(_vet_ellip, df_ellip.to_dict("records")))
        df_ellip_v = pd.DataFrame(ellip_vetted)
        df_ellip_v.to_csv(OUT_DIR / "gaia_dr3_ellipsoidal_compact_companions.csv", index=False)
        print(f"  Ellipsoidal compact-companion candidates vetted & saved: {len(df_ellip_v)} ({int(df_ellip_v['vsx_eclipse_flag'].sum())} VSX eclipsers).")

    # 6. Diagnostic Figures + Machine-Readable Summary JSON
    print("\n[5/5] Generating upgraded publication diagnostic plots & summary.json...")
    make_diagnostic_plots(df_class3, df_vetted)

    # Benchmark recovery scorecard
    rec_eb24_in_class3 = sorted(set(df_class3["source_id"].astype(int)).intersection(eb24_ns_ids))
    rec_eb24_vetted = sorted(set(df_vetted["source_id"].astype(int)).intersection(eb24_ns_ids))
    rec_bh = df_vetted[df_vetted["vet_status"] == "BENCHMARK_CONFIRMED_BH"]

    summary = {
        "pipeline_version": "2.0",
        "n_astrometric_queried": int(len(df_ast)),
        "n_strict_class3_dark": int(len(df_class3)),
        "tier_breakdown": df_class3["compact_tier"].value_counts().to_dict(),
        "host_regime_breakdown": df_class3["host_regime"].value_counts().to_dict(),
        "n_vetted_priority": int(len(df_vetted)),
        "vet_status_breakdown": df_vetted["vet_status"].value_counts().to_dict(),
        "benchmark_scorecard": {
            "gaia_bh_dr3_recovered": [f"{r['source_id']} ({r['lit_note']})" for _, r in rec_bh.iterrows()],
            "elbadry24_ns21_total": int(len(eb24_ns_ids)),
            "elbadry24_ns21_recovered_class3": int(len(rec_eb24_in_class3)),
            "elbadry24_ns21_vetted": int(len(rec_eb24_vetted)),
            "n_lit_refuted_caught": int((df_vetted["vet_status"] == "REFUTED_IN_LITERATURE").sum()),
        },
        "n_clean_open_followup": int((df_vetted["vet_status"] == "OPEN_FOLLOWUP_CANDIDATE").sum()),
        "n_clean_new_unstudied": int((df_vetted["vet_status"] == "NEW_UNSTUDIED_CANDIDATE").sum()),
        "n_high_fm_sb1": int(len(df_sb1)),
        "n_ellipsoidal": int(len(df_ellip)),
        "benchmarks_recovered": df_vetted[df_vetted["vet_status"].isin(["BENCHMARK_CONFIRMED_BH", "BENCHMARK_CONFIRMED_NS"])][
            ["source_id", "lit_note", "host_regime", "m1_sun", "m2_dark_sun", "m2_dark_err", "amrf", "rho_dark", "period_d", "ecc"]
        ].head(10).to_dict("records"),
        "open_followup_candidates": df_vetted[df_vetted["vet_status"] == "OPEN_FOLLOWUP_CANDIDATE"][
            ["source_id", "compact_tier", "host_regime", "solution_type", "gmag", "M_G0", "m1_sun", "m2_dark_sun", "m2_dark_err", "amrf", "rho_dark", "period_d", "ecc", "dist_pc", "gof", "phot_vet_coverage", "lit_note"]
        ].to_dict("records"),
        "new_unstudied_candidates": df_vetted[df_vetted["vet_status"] == "NEW_UNSTUDIED_CANDIDATE"][
            ["source_id", "compact_tier", "host_regime", "solution_type", "gmag", "M_G0", "m1_sun", "m2_dark_sun", "m2_dark_err", "amrf", "rho_dark", "period_d", "ecc", "dist_pc", "gof", "phot_vet_coverage", "shahaf23_piii", "vet_flags"]
        ].to_dict("records"),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== Campaign 2B (v2) Complete ===")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("benchmarks_recovered", "open_followup_candidates", "new_unstudied_candidates")}, indent=2))


if __name__ == "__main__":
    main()
