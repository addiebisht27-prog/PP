"""Ground speeds NASA has already measured (the ITS_LIVE project).

ITS_LIVE does what src/tracker.py does, for glaciers worldwide: it matches pairs
of satellite images and records how fast the surface moved, in metres per year,
on a 120 m grid.

    from src.itslive import get_site, yearly, verdict
    pairs = get_site("Ronti Peak", 30.3777, 79.7313)   # one row per image pair
    table = yearly(pairs)                              # one row per year
    print(verdict(pairs, table))

The first call for a site downloads from NASA and saves a CSV in data/itslive/.
Later calls read that CSV. No account is needed.
"""

import os
from pathlib import Path

import certifi
import numpy as np
import pandas as pd

# Some Macs give Python no certificate list, and every https download then fails.
os.environ.setdefault("SSL_CERT_FILE", certifi.where())

STAC_URL = "https://stac.itslive.cloud"
COLLECTION = "itslive-cubes"
CACHE = Path(__file__).resolve().parent.parent / "data" / "itslive"

COLUMNS = ["mid_date", "date1", "date2", "days", "satellite", "kind",
           "vx", "vy", "error", "valid", "on_glacier"]


def find_cubes(lat, lon):
    """Addresses of the ITS_LIVE data cubes that cover a point."""
    from pystac_client import Client

    search = Client.open(STAC_URL).search(
        collections=[COLLECTION],
        intersects={"type": "Point", "coordinates": [lon, lat]},
    )
    urls = []
    for item in search.items():
        for asset in item.assets.values():
            if asset.href.rstrip("/").endswith(".zarr"):
                urls.append(asset.href.replace("http://", "https://"))
                break
    return urls


def _text(values):
    """Satellite names as clean strings, whether stored as text or as bytes."""
    return np.array([v.decode() if isinstance(v, bytes) else str(v)
                     for v in np.asarray(values)])


def _median(a):
    """Median over the cells of each image pair. All-empty pairs give NaN."""
    out = np.full(len(a), np.nan)
    ok = np.isfinite(a).any(axis=1)
    out[ok] = np.nanmedian(a[ok], axis=1)
    return out


def read_cube(url, lat, lon, radius_m=240):
    """Every image pair at one place. Returns None if the point is off the grid.

    Takes the median of the 120 m cells within radius_m of the point, so one bad
    cell cannot decide the answer.

    vx and vy (east and north) are kept separate on purpose. Speed on its own is
    never negative, so averaging speeds turns pure noise into fake movement.
    Averaging vx and vy first lets the noise cancel.
    """
    import xarray as xr
    from pyproj import Transformer

    ds = xr.open_zarr(url, chunks=None)
    epsg = int(ds["mapping"].attrs["spatial_epsg"])
    px, py = Transformer.from_crs(4326, epsg, always_xy=True).transform(lon, lat)

    x, y = ds["x"].values, ds["y"].values
    if not (x.min() <= px <= x.max() and y.min() <= py <= y.max()):
        return None

    cols = np.flatnonzero(np.abs(x - px) <= radius_m)
    rows = np.flatnonzero(np.abs(y - py) <= radius_m)
    box = ds.isel(x=slice(cols[0], cols[-1] + 1), y=slice(rows[0], rows[-1] + 1))

    gx, gy = np.meshgrid(box["x"].values, box["y"].values)
    near = np.hypot(gx - px, gy - py) <= radius_m

    def cells(name):
        a = box[name].transpose("mid_date", "y", "x").values.astype("float64")
        return a[:, near]

    vx, vy, error = cells("vx"), cells("vy"), cells("v_error")

    date1 = pd.to_datetime(ds["acquisition_date_img1"].values)
    date2 = pd.to_datetime(ds["acquisition_date_img2"].values)
    mission = _text(ds["mission_img1"].values)      # S = Sentinel, L = Landsat
    number = _text(ds["satellite_img1"].values)     # 1A, 2B, 8 ...
    radar = (mission == "S") & np.char.startswith(number, "1")

    ice = np.nan
    if "landice" in box:
        ice = float(np.nanmean(box["landice"].transpose("y", "x").values[near]))

    out = pd.DataFrame({
        "mid_date": date1 + (date2 - date1) / 2,
        "date1": date1,
        "date2": date2,
        "days": (date2 - date1) / pd.Timedelta(days=1),
        "satellite": np.char.add(mission, number),
        "kind": np.where(radar, "radar", "optical"),
        "vx": _median(vx),
        "vy": _median(vy),
        "error": _median(error),
        "valid": np.isfinite(vx).mean(axis=1),
        "on_glacier": ice,
    })
    return out[COLUMNS].sort_values("mid_date").reset_index(drop=True)


def get_site(name, lat, lon, radius_m=240, refresh=False):
    """Image pairs for a site, from the saved CSV if there is one.

    refresh=True downloads again. Use it after changing the coordinates or
    radius, or to pick up new images.
    """
    path = CACHE / (name.lower().replace(" ", "_") + ".csv")
    if path.exists() and not refresh:
        saved = pd.read_csv(path, parse_dates=["mid_date", "date1", "date2"])
        used = saved.loc[0, ["lat", "lon", "radius_m"]].astype(float)
        if not np.allclose(used, [lat, lon, radius_m], rtol=0, atol=1e-6):
            raise ValueError(
                f"{path.name} was saved for a different place or radius. "
                "Call get_site again with refresh=True."
            )
        return saved.drop(columns=["lat", "lon", "radius_m"])

    urls = find_cubes(lat, lon)
    if not urls:
        raise LookupError(f"ITS_LIVE has no data cube covering {name} ({lat}, {lon})")

    # Cubes overlap at their edges. Keep the one with the most usable pairs.
    best = None
    for url in urls:
        got = read_cube(url, lat, lon, radius_m)
        if got is not None and (best is None or
                                got["vx"].notna().sum() > best["vx"].notna().sum()):
            best = got
    if best is None or best.empty:
        raise LookupError(f"ITS_LIVE has a cube near {name}, but not at that point")

    CACHE.mkdir(parents=True, exist_ok=True)
    best.assign(lat=lat, lon=lon, radius_m=radius_m).to_csv(path, index=False)
    return best


def usable(pairs, min_days=50, max_days=500, min_valid=0.5):
    """Drop image pairs that cannot measure slow movement.

    min_days   a matching error of 1 m looks like 30 m/yr over 12 days, but only
               1 m/yr over a full year. Short pairs drown a slow slope in noise.
    max_days   after too long the surface has changed and matches fail.
    min_valid  fraction of the cells that must have a value.

    50 to 500 days is what the published study of Ronti Peak used.
    """
    return pairs[pairs["days"].between(min_days, max_days)
                 & (pairs["valid"] >= min_valid)
                 & pairs["vx"].notna() & pairs["vy"].notna()]


def _mad(v):
    return 1.4826 * float(np.median(np.abs(v - np.median(v))))


def yearly(pairs, kind=None, min_pairs=10, k_sigma=3.0, **filters):
    """One row per year: speed, its limit, and whether movement was detected.

    limit is k_sigma times the uncertainty of that year's speed. Pairs share
    images, so 100 pairs are not 100 separate measurements. The uncertainty uses
    the number of different image dates instead.

    The limit covers random scatter only. Something that fools every pair the
    same way, such as a moving shadow, can still pass it. That is what the
    control site is for: it should come back "not detected".
    """
    p = usable(pairs, **filters)
    if kind:
        p = p[p["kind"] == kind]

    rows = []
    for year, g in p.groupby(p["mid_date"].dt.year):
        dates = pd.unique(pd.concat([g["date1"], g["date2"]]).dt.normalize())
        independent = max(1, len(dates) // 2)
        spread = np.hypot(_mad(g["vx"]), _mad(g["vy"]))
        speed = float(np.hypot(g["vx"].median(), g["vy"].median()))
        limit = k_sigma * spread / np.sqrt(independent)
        enough = len(g) >= min_pairs
        rows.append({
            "year": int(year), "pairs": len(g), "images": len(dates),
            "speed": round(speed, 2), "limit": round(limit, 2),
            "moving": ("too few pairs" if not enough
                       else "detected" if speed > limit else "not detected"),
        })
    return pd.DataFrame(rows, columns=["year", "pairs", "images", "speed", "limit", "moving"])


def verdict(pairs, table, max_limit=5.0):
    """Can the app rely on NASA's data at this site? good, noisy or gaps.

    good   most years have enough pairs and a limit under max_limit m/yr
    noisy  enough pairs, but the limit is too high to see slow movement
    gaps   too few usable pairs in most years

    5 m/yr is the slow end of the speeds published for Ronti Peak. Only years
    from 2017 on count, once both Sentinel-2 satellites were working.
    """
    first, last = 2017, int(pairs["mid_date"].dt.year.max())
    years = max(1, last - first + 1)
    t = table[(table["year"] >= first) & (table["moving"] != "too few pairs")]
    if len(t) < 0.6 * years:
        return "gaps"
    return "good" if (t["limit"] <= max_limit).sum() >= 0.6 * years else "noisy"
