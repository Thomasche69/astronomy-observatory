"""Cross-matching against NASA Exoplanet Archive, ExoFOP TOI/CTOI, SIMBAD, VSX, and Gaia DR3."""

from __future__ import annotations

import logging
import time as _time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
from urllib.parse import quote

import numpy as np
import pandas as pd

from paths import CATALOGS_DIR, DATA_DIR

logger = logging.getLogger(__name__)

DEFAULT_CACHE_DIR = DATA_DIR


@dataclass
class NearbyStar:
    source_id: str
    sep_arcsec: float
    gmag: float
    delta_mag: float
    max_blended_depth_ppm: float   # Max depth if this neighbor were a 100% eclipsing binary
    ruwe: float = np.nan


@dataclass
class CatalogCheckResult:
    tic_id: int
    is_known_confirmed: bool = False
    confirmed_planets: list[dict] = field(default_factory=list)
    is_known_toi: bool = False
    toi_entries: list[dict] = field(default_factory=list)
    is_known_ctoi: bool = False
    ctoi_entries: list[dict] = field(default_factory=list)
    simbad_otype: str = ""
    simbad_main_id: str = ""
    vsx_matches: list[dict] = field(default_factory=list)
    gaia_host_ruwe: float = np.nan
    nearby_gaia_stars: list[NearbyStar] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def is_uncatalogued(self) -> bool:
        return not (self.is_known_confirmed or self.is_known_toi or self.is_known_ctoi)


def _download_cached_csv(url: str, cache_path: Path, max_age_hours: float = 24.0) -> Optional[pd.DataFrame]:
    """Download a CSV with local caching."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        age_hours = (_time.time() - cache_path.stat().st_mtime) / 3600.0
        if age_hours < max_age_hours:
            try:
                return pd.read_csv(cache_path, low_memory=False)
            except Exception:
                pass
    try:
        df = pd.read_csv(url, low_memory=False)
        df.to_csv(cache_path, index=False)
        return df
    except Exception as exc:
        logger.warning("Failed to download %s: %s", url, exc)
        if cache_path.exists():
            try:
                return pd.read_csv(cache_path, low_memory=False)
            except Exception:
                return None
        return None


def fetch_known_catalogs(cache_dir: Path = DEFAULT_CACHE_DIR) -> dict[str, pd.DataFrame]:
    """Download and cache NASA Exoplanet Archive TOI, Confirmed Planets, and ExoFOP CTOI tables."""
    cache_dir = Path(cache_dir)
    cat_dir = cache_dir / "catalogs" if (cache_dir / "catalogs").is_dir() or cache_dir == DATA_DIR else cache_dir
    tap_base = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query="

    toi_query = quote(
        "select tid,toi,tfopwg_disp,pl_orbper,pl_tranmid,pl_trandep,pl_trandurh,pl_rade,st_tmag,st_rad "
        "from toi"
    )
    toi_url = f"{tap_base}{toi_query}&format=csv"

    ps_query = quote(
        "select tic_id,pl_name,pl_orbper,pl_rade,pl_trandep,disc_facility "
        "from pscomppars where tic_id is not null"
    )
    ps_url = f"{tap_base}{ps_query}&format=csv"

    ctoi_url = "https://exofop.ipac.caltech.edu/tess/download_ctoi.php?sort=ctoi&output=csv"

    toi_df = _download_cached_csv(toi_url, cat_dir / "nasa_toi.csv")
    ps_df = _download_cached_csv(ps_url, cat_dir / "nasa_confirmed.csv")
    ctoi_df = _download_cached_csv(ctoi_url, cat_dir / "exofop_ctoi.csv")

    return {
        "toi": toi_df if toi_df is not None else pd.DataFrame(),
        "confirmed": ps_df if ps_df is not None else pd.DataFrame(),
        "ctoi": ctoi_df if ctoi_df is not None else pd.DataFrame(),
    }


def _parse_tic_int(val) -> Optional[int]:
    if pd.isna(val):
        return None
    s = str(val).upper().replace("TIC", "").strip()
    try:
        return int(float(s))
    except Exception:
        return None


def check_target_catalogs(
    tic_id: int,
    ra: float = np.nan,
    dec: float = np.nan,
    catalogs: Optional[dict[str, pd.DataFrame]] = None,
    query_external: bool = True,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> CatalogCheckResult:
    """Cross-match a TIC target against NASA Exoplanet Archive, ExoFOP CTOI, SIMBAD, VSX, and Gaia DR3."""
    if catalogs is None:
        catalogs = fetch_known_catalogs(cache_dir=cache_dir)

    res = CatalogCheckResult(tic_id=int(tic_id))

    # 1. NASA Confirmed Planets
    ps_df = catalogs.get("confirmed", pd.DataFrame())
    if not ps_df.empty and "tic_id" in ps_df.columns:
        tic_str = f"TIC {int(tic_id)}"
        matches = ps_df[ps_df["tic_id"].astype(str).str.strip() == tic_str]
        if not matches.empty:
            res.is_known_confirmed = True
            for _, r in matches.iterrows():
                res.confirmed_planets.append({
                    "pl_name": str(r.get("pl_name", "")),
                    "period_days": float(r["pl_orbper"]) if pd.notna(r.get("pl_orbper")) else np.nan,
                    "radius_rearth": float(r["pl_rade"]) if pd.notna(r.get("pl_rade")) else np.nan,
                    "facility": str(r.get("disc_facility", "")),
                })

    # 2. NASA / ExoFOP TOIs
    toi_df = catalogs.get("toi", pd.DataFrame())
    if not toi_df.empty and "tid" in toi_df.columns:
        matches = toi_df[toi_df["tid"] == int(tic_id)]
        if not matches.empty:
            res.is_known_toi = True
            for _, r in matches.iterrows():
                res.toi_entries.append({
                    "toi": str(r.get("toi", "")),
                    "disp": str(r.get("tfopwg_disp", "")),
                    "period_days": float(r["pl_orbper"]) if pd.notna(r.get("pl_orbper")) else np.nan,
                    "depth_ppm": float(r["pl_trandep"]) if pd.notna(r.get("pl_trandep")) else np.nan,
                    "radius_rearth": float(r["pl_rade"]) if pd.notna(r.get("pl_rade")) else np.nan,
                })

    # 3. ExoFOP CTOIs (Community TOIs)
    ctoi_df = catalogs.get("ctoi", pd.DataFrame())
    if not ctoi_df.empty:
        tic_col = next((c for c in ctoi_df.columns if c.lower() in ("tic id", "tic_id", "tid")), None)
        if tic_col is not None:
            ctoi_tids = ctoi_df[tic_col].map(_parse_tic_int)
            matches = ctoi_df[ctoi_tids == int(tic_id)]
            if not matches.empty:
                res.is_known_ctoi = True
                for _, r in matches.iterrows():
                    res.ctoi_entries.append({
                        "ctoi": str(r.get("CTOI", r.get("ctoi", ""))),
                        "period_days": float(r["Period (days)"]) if "Period (days)" in r and pd.notna(r["Period (days)"]) else np.nan,
                        "depth_ppm": float(r["Depth (ppm)"]) if "Depth (ppm)" in r and pd.notna(r["Depth (ppm)"]) else np.nan,
                        "tag": str(r.get("Tag", "")),
                    })

    if not query_external or not (np.isfinite(ra) and np.isfinite(dec)):
        return res

    from astropy.coordinates import SkyCoord
    import astropy.units as u

    coord = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs")

    # 4. SIMBAD object type check via Harvard TAP mirror (fast, avoids Strasbourg 404)
    try:
        import io
        import requests

        sq = (
            "SELECT TOP 3 main_id, otype FROM basic "
            f"WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {15.0/3600.0:.6f})) = 1"
        )
        r_sim = requests.get(
            "https://simbad.harvard.edu/simbad/sim-tap/sync",
            params={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": sq},
            timeout=4,
        )
        if r_sim.status_code == 200 and len(r_sim.text.splitlines()) > 1:
            sdf = pd.read_csv(io.StringIO(r_sim.text))
            if not sdf.empty:
                res.simbad_main_id = str(sdf.iloc[0].get("main_id", "")).strip()
                res.simbad_otype = str(sdf.iloc[0].get("otype", "")).strip()
                if any(tag in res.simbad_otype for tag in ("EB", "SB", "Algol", "WUMa", "bLyr")):
                    res.notes.append(f"SIMBAD flags binary/EB: {res.simbad_main_id} ({res.simbad_otype})")
    except Exception as exc:
        logger.debug("SIMBAD query failed for TIC %s: %s", tic_id, exc)

    # 5. AAVSO VSX check within 42 arcsec (2 TESS pixels) via VizieR CfA Harvard mirror
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            from astroquery.vizier import Vizier

            v = Vizier(columns=["Name", "Type", "Period", "_r"], row_limit=10)
            v.VIZIER_SERVER = "vizier.cfa.harvard.edu"
            v.TIMEOUT = 15
            vtbls = v.query_region(coord, radius=42 * u.arcsec, catalog="B/vsx/vsx")
            if vtbls and len(vtbls) > 0:
                vtbl = vtbls[0]
                for row in vtbl:
                    entry = {
                        "name": str(row["Name"]),
                        "type": str(row["Type"]),
                        "period_days": float(row["Period"]) if not np.ma.is_masked(row["Period"]) else np.nan,
                        "sep_arcsec": float(row["_r"]) if "_r" in vtbl.colnames and not np.ma.is_masked(row["_r"]) else np.nan,
                    }
                    res.vsx_matches.append(entry)
                res.notes.append(f"Found {len(res.vsx_matches)} AAVSO VSX variable(s) within 42 arcsec")
        except Exception as exc:
            logger.debug("VSX query failed for TIC %s: %s", tic_id, exc)

    # 6. Gaia DR3 neighbors + host RUWE directly via ESA Gaia DR3 TAP (fast & reliable)
    try:
        import io
        import requests

        gq = (
            "SELECT TOP 25 source_id, ra, dec, phot_g_mean_mag, ruwe, "
            f"DISTANCE(POINT({ra:.6f}, {dec:.6f}), POINT(ra, dec))*3600 AS sep_arcsec "
            "FROM gaiadr3.gaia_source "
            f"WHERE 1=CONTAINS(POINT(ra, dec), CIRCLE({ra:.6f}, {dec:.6f}, {42.0/3600.0:.6f})) "
            "ORDER BY sep_arcsec ASC"
        )
        r_gaia = requests.get(
            "https://gea.esac.esa.int/tap-server/tap/sync",
            params={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": gq},
            timeout=15,
        )
        if r_gaia.status_code == 200 and len(r_gaia.text.splitlines()) > 1:
            gdf = pd.read_csv(io.StringIO(r_gaia.text))
            if not gdf.empty:
                host_row = gdf.iloc[0]
                host_gmag = float(host_row["phot_g_mean_mag"]) if pd.notna(host_row.get("phot_g_mean_mag")) else np.nan
                if pd.notna(host_row.get("ruwe")):
                    res.gaia_host_ruwe = float(host_row["ruwe"])
                    if res.gaia_host_ruwe > 1.4:
                        res.notes.append(f"Elevated Gaia DR3 RUWE={res.gaia_host_ruwe:.2f} (>1.4 suggests astrometric binary)")

                for _, row in gdf.iloc[1:].iterrows():
                    sep = float(row["sep_arcsec"]) if pd.notna(row.get("sep_arcsec")) else np.nan
                    gmag = float(row["phot_g_mean_mag"]) if pd.notna(row.get("phot_g_mean_mag")) else np.nan
                    ruwe = float(row["ruwe"]) if pd.notna(row.get("ruwe")) else np.nan
                    if not (np.isfinite(gmag) and np.isfinite(host_gmag)):
                        continue
                    dmag = gmag - host_gmag
                    if dmag > 6.5:
                        continue
                    flux_ratio = 10.0 ** (-0.4 * dmag)
                    max_depth_ppm = (flux_ratio / (1.0 + flux_ratio)) * 1e6
                    res.nearby_gaia_stars.append(
                        NearbyStar(
                            source_id=str(row["source_id"]),
                            sep_arcsec=sep,
                            gmag=gmag,
                            delta_mag=dmag,
                            max_blended_depth_ppm=float(max_depth_ppm),
                            ruwe=ruwe,
                        )
                    )
    except Exception as exc:
        logger.debug("Gaia DR3 query failed for TIC %s: %s", tic_id, exc)

    return res


def query_high_value_mdwarfs(
    limit: int = 80,
    max_tmag: float = 12.8,
    max_distance_pc: float = 55.0,
    max_contratio: float = 0.15,
    min_abs_eclat: float = 65.0,
    exclude_known: bool = True,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> pd.DataFrame:
    """
    Query MAST TIC v8 for high-value nearby quiet M-dwarfs in the TESS Continuous Viewing Zones
    (|eclat| >= 65 deg -> typically 5 to 20+ TESS sectors + JWST CVZ!).
    Excludes existing TOIs, CTOIs, and Confirmed Planet hosts by default.
    """
    from astroquery.mast import Catalogs

    known_tids: set[int] = set()
    if exclude_known:
        cats = fetch_known_catalogs(cache_dir=cache_dir)
        if not cats["toi"].empty and "tid" in cats["toi"].columns:
            known_tids.update(int(x) for x in cats["toi"]["tid"].dropna().astype(int))
        if not cats["confirmed"].empty and "tic_id" in cats["confirmed"].columns:
            for val in cats["confirmed"]["tic_id"].dropna():
                tid = _parse_tic_int(val)
                if tid is not None:
                    known_tids.add(tid)
        if not cats["ctoi"].empty:
            tic_col = next((c for c in cats["ctoi"].columns if c.lower() in ("tic id", "tic_id", "tid")), None)
            if tic_col is not None:
                for val in cats["ctoi"][tic_col].dropna():
                    tid = _parse_tic_int(val)
                    if tid is not None:
                        known_tids.add(tid)

    frames = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for eclat_range in ([min_abs_eclat, 90.0], [-90.0, -min_abs_eclat]):
            try:
                tbl = Catalogs.query_criteria(
                    catalog="Tic",
                    Tmag=[7.0, max_tmag],
                    Teff=[2600, 3950],
                    rad=[0.14, 0.62],
                    d=[1.0, max_distance_pc],
                    contratio=[0.0, max_contratio],
                    eclat=eclat_range,
                    lumclass="DWARF",
                )
                if tbl is not None and len(tbl) > 0:
                    cols = [c for c in ["ID", "ra", "dec", "Tmag", "Teff", "rad", "mass", "d", "contratio", "eclat"] if c in tbl.colnames]
                    frames.append(tbl[cols].to_pandas())
            except Exception as exc:
                logger.warning("TIC CVZ query failed for eclat=%s: %s", eclat_range, exc)

    if not frames:
        return pd.DataFrame()

    df = pd.concat(frames, ignore_index=True)
    df["ID"] = df["ID"].astype(int)
    df = df.drop_duplicates(subset=["ID"])

    if exclude_known and known_tids:
        df = df[~df["ID"].isin(known_tids)].copy()

    # Rank by "transit detectability score": smaller radius + brighter Tmag + closer + cleaner field
    # Transit depth scales as 1/R_star^2; photon SNR scales as 10^(-0.2 * Tmag)
    df["detectability_score"] = (1.0 / (df["rad"].clip(lower=0.14) ** 2)) * (10.0 ** (-0.2 * (df["Tmag"] - 10.0)))
    df = df.sort_values("detectability_score", ascending=False).reset_index(drop=True)

    return df.head(limit)
