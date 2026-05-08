"""
gee_collect.py
--------------
Pulls fire and non-fire satellite patches from Google Earth Engine.
Run this script once to build your dataset.

Usage:
    python gee_collect.py --output_dir ./data/raw --n_fire 500 --n_nonfire 500

Requirements:
    - Google Earth Engine account (free at earthengine.google.com)
    - Run `earthengine authenticate` once before using this script
"""

import ee
import geemap
import numpy as np
import os
import json
import argparse
from tqdm import tqdm
import requests


# ── Known fire event locations (lat, lon, date_start, date_end, name) ────────
# Add more from NASA FIRMS: firms.modaps.eosdis.nasa.gov
FIRE_EVENTS = [
    # Amazon fires
    (-10.5, -62.3, "2019-08-01", "2019-09-30", "amazon_2019"),
    (-8.2,  -57.1, "2020-08-01", "2020-09-15", "amazon_2020"),
    # Australia
    (-33.5, 150.2, "2019-12-01", "2020-01-31", "australia_2019"),
    (-36.1, 148.5, "2020-01-01", "2020-02-28", "australia_2020"),
    # California
    (38.9,  -122.6, "2020-08-01", "2020-09-30", "california_2020"),
    (40.2,  -121.8, "2021-07-01", "2021-08-31", "california_2021"),
    # Siberia
    (62.1,  129.3, "2019-07-01", "2019-08-31", "siberia_2019"),
    (60.5,  120.1, "2020-07-01", "2020-08-15", "siberia_2020"),
    # Sub-Saharan Africa
    (-5.2,  23.4, "2019-07-01", "2019-08-31", "congo_2019"),
    (-3.1,  18.6, "2020-06-01", "2020-07-31", "congo_2020"),
    # Mediterranean
    (38.1,  22.5, "2021-08-01", "2021-09-15", "greece_2021"),
    (37.5,  -1.2, "2022-07-01", "2022-08-31", "spain_2022"),
]

# Non-fire locations (clear vegetation, water, urban)
NONFIRE_LOCATIONS = [
    (-3.0,  -60.0,  "2019-06-01", "2019-06-30", "amazon_clear"),
    (-15.0,  28.0,  "2020-05-01", "2020-05-31", "africa_clear"),
    (51.5,   -0.1,  "2021-04-01", "2021-04-30", "europe_urban"),
    (35.6,  139.7,  "2020-03-01", "2020-03-31", "japan_urban"),
    (-33.9,  151.2, "2021-03-01", "2021-03-31", "australia_clear"),
    (45.0,  -93.0,  "2020-05-01", "2020-05-31", "usa_clear"),
    (56.0,   37.6,  "2021-05-01", "2021-05-31", "russia_clear"),
    (1.3,   103.8,  "2020-04-01", "2020-04-30", "singapore"),
    (-1.3,   36.8,  "2020-06-01", "2020-06-30", "kenya_clear"),
    (48.8,    2.3,  "2021-06-01", "2021-06-30", "france_clear"),
]

PATCH_SIZE_KM = 3.584   # 224px × 16m/px ≈ 3.584 km
BANDS = ["SR_B4", "SR_B5", "SR_B7"]   # Red, NIR, SWIR (Landsat 8)
SCALE  = 16             # metres per pixel (resampled to 16m for 224px patch)


def init_gee():
    """Authenticate and initialise Earth Engine."""
    try:
        ee.Initialize()
        print("Earth Engine initialised.")
    except Exception:
        print("Running authentication…")
        ee.Authenticate()
        ee.Initialize()


def get_landsat8_patch(lon, lat, date_start, date_end):
    """
    Return a 224×224 numpy array with 6 channels:
    [Red, NIR, SWIR, NBR, NDVI, BrightnessTemp]
    Returns None if no cloud-free imagery is available.
    """
    point  = ee.Geometry.Point([lon, lat])
    region = point.buffer(PATCH_SIZE_KM * 500).bounds()  # ~3.5km buffer

    collection = (
        ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")
        .filterBounds(region)
        .filterDate(date_start, date_end)
        .filter(ee.Filter.lt("CLOUD_COVER", 30))
        .sort("CLOUD_COVER")
    )

    if collection.size().getInfo() == 0:
        return None

    img = collection.first()

    # Scale factors for Landsat Collection 2
    optical = img.select(["SR_B4", "SR_B5", "SR_B7"]).multiply(0.0000275).add(-0.2)
    thermal = img.select(["ST_B10"]).multiply(0.00341802).add(149.0)

    red  = optical.select("SR_B4")
    nir  = optical.select("SR_B5")
    swir = optical.select("SR_B7")
    bt   = thermal.select("ST_B10")

    ndvi = nir.subtract(red).divide(nir.add(red)).rename("NDVI")
    nbr  = nir.subtract(swir).divide(nir.add(swir)).rename("NBR")

    stack = optical.addBands([bt, ndvi, nbr])

    try:
        arr = geemap.ee_to_numpy(
            stack,
            region=region,
            scale=SCALE,
            bands=["SR_B4", "SR_B5", "SR_B7", "ST_B10", "NDVI", "NBR"],
        )
    except Exception as e:
        print(f"  GEE export error: {e}")
        return None

    if arr is None or arr.shape[0] < 224 or arr.shape[1] < 224:
        return None

    # Centre-crop to 224×224
    h, w = arr.shape[:2]
    y0 = (h - 224) // 2
    x0 = (w - 224) // 2
    arr = arr[y0:y0+224, x0:x0+224, :]   # (224, 224, 6)

    # Normalize per band to [0, 1]
    arr = arr.astype(np.float32)
    for c in range(arr.shape[2]):
        band = arr[:, :, c]
        lo, hi = np.percentile(band, 2), np.percentile(band, 98)
        if hi > lo:
            arr[:, :, c] = np.clip((band - lo) / (hi - lo), 0, 1)

    return arr


def collect_dataset(output_dir, n_fire=500, n_nonfire=500):
    """Download and save patches to output_dir/fire/ and output_dir/nonfire/."""
    os.makedirs(f"{output_dir}/fire",    exist_ok=True)
    os.makedirs(f"{output_dir}/nonfire", exist_ok=True)

    init_gee()
    metadata = []

    # ── Fire patches ─────────────────────────────────────────────────────────
    print(f"\nCollecting fire patches (target: {n_fire})")
    count = 0
    for event in tqdm(FIRE_EVENTS * (n_fire // len(FIRE_EVENTS) + 1)):
        if count >= n_fire:
            break
        lat, lon, d0, d1, name = event

        # Jitter location slightly each pass to get unique patches
        jlat = lat + np.random.uniform(-0.05, 0.05)
        jlon = lon + np.random.uniform(-0.05, 0.05)

        arr = get_landsat8_patch(jlon, jlat, d0, d1)
        if arr is None:
            continue

        fname = f"fire_{name}_{count:04d}.npy"
        np.save(f"{output_dir}/fire/{fname}", arr)
        metadata.append({"file": fname, "label": 1, "lat": jlat, "lon": jlon,
                         "event": name, "date_start": d0, "date_end": d1})
        count += 1

    # ── Non-fire patches ──────────────────────────────────────────────────────
    print(f"\nCollecting non-fire patches (target: {n_nonfire})")
    count = 0
    for loc in tqdm(NONFIRE_LOCATIONS * (n_nonfire // len(NONFIRE_LOCATIONS) + 1)):
        if count >= n_nonfire:
            break
        lat, lon, d0, d1, name = loc

        jlat = lat + np.random.uniform(-0.1, 0.1)
        jlon = lon + np.random.uniform(-0.1, 0.1)

        arr = get_landsat8_patch(jlon, jlat, d0, d1)
        if arr is None:
            continue

        fname = f"nonfire_{name}_{count:04d}.npy"
        np.save(f"{output_dir}/nonfire/{fname}", arr)
        metadata.append({"file": fname, "label": 0, "lat": jlat, "lon": jlon,
                         "event": name, "date_start": d0, "date_end": d1})
        count += 1

    # Save metadata
    with open(f"{output_dir}/metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nDone. Fire: {sum(m['label']==1 for m in metadata)}, "
          f"Non-fire: {sum(m['label']==0 for m in metadata)}")
    print(f"Saved to {output_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="./data/raw")
    parser.add_argument("--n_fire",    type=int, default=500)
    parser.add_argument("--n_nonfire", type=int, default=500)
    args = parser.parse_args()

    collect_dataset(args.output_dir, args.n_fire, args.n_nonfire)
