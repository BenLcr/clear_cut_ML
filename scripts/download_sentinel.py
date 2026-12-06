import os
import argparse
import planetary_computer
import pystac_client
import rioxarray
from functions import out_sentinel, dates, bands, bbox
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--bbox", type=float, nargs=4, default=list(bbox), help="Bounding box of the wanted area (LON LAT °)")
parser.add_argument("--out_dir", type=Path, default=out_sentinel, help="Ouput of the download")
parser.add_argument("--dates", nargs=2, default=dates, help="Dates of the images")
args = parser.parse_args()

dates = args.dates
bbox = args.bbox
out_dir = args.out_dir
out_dir.mkdir(parents=True, exist_ok=True)

# connect to the Sentinel-2 L2A catalog
catalog = pystac_client.Client.open(
    "https://planetarycomputer.microsoft.com/api/stac/v1",
    modifier=planetary_computer.sign_inplace,
)

scenes = []  # ids of the downloaded scenes, same order as dates

for date in dates:
    # look for scenes covering the bbox on that date
    search = catalog.search(collections=["sentinel-2-l2a"], bbox=bbox, datetime=date)
    items = list(search.items())
    if len(items) == 0:
        print("no scene found for", date)
        continue

    # if there are several, keep the least cloudy one
    # keep the scene that covers most of the bbox (the least cloudy one can be a tile that only touches it)
    def overlap(item):
        left, bottom, right, top = item.bbox
        return max(0, min(right, bbox[2]) - max(left, bbox[0])) * max(0, min(top, bbox[3]) - max(bottom, bbox[1]))

    best = max(overlap(i) for i in items)
    candidates = [i for i in items if overlap(i) > 0.9 * best]
    item = min(candidates, key=lambda i: i.properties["eo:cloud_cover"])
    print(item.id)
    scenes.append(item.id)
    print("cloud cover:", item.properties["eo:cloud_cover"], "%")

    # scenes processed with baseline >= 04.00 (after Jan 2022) have +1000 added to the values
    print("processing baseline:", item.properties["s2:processing_baseline"])

    # download each band, cut to the bbox, save as a tif (raw values, not rescaled)
    for band in bands:
        da = rioxarray.open_rasterio(item.assets[band].href)
        da = da.rio.clip_box(*bbox, crs="EPSG:4326")
        da.rio.to_raster(os.path.join(out_dir, item.id + "_" + band + ".tif"))
        print("saved", band)

# the two scenes can be on different tiles (different CRS), so put the second one
# on the grid of the first one to be able to compare them pixel by pixel
if len(scenes) == 2:
    reference = rioxarray.open_rasterio(os.path.join(out_dir, scenes[0] + "_B04.tif"))
    for band in bands:
        da = rioxarray.open_rasterio(os.path.join(out_dir, scenes[1] + "_" + band + ".tif"))
        da = da.rio.reproject_match(reference)
        da.rio.to_raster(os.path.join(out_dir, scenes[1] + "_" + band + "_matched.tif"))
        print("matched", band)

import subprocess

# Create a VRT for each date
for scene in scenes:
    vrt_path = os.path.join(out_dir, scene + ".vrt")

    # Use matched bands when available
    tif_files = []
    for band in bands:
        matched_file = os.path.join(out_dir, scene + "_" + band + "_matched.tif")
        original_file = os.path.join(out_dir, scene + "_" + band + ".tif")

        if os.path.exists(matched_file):
            tif_files.append(matched_file)
        else:
            tif_files.append(original_file)

    subprocess.run(["gdalbuildvrt", "-separate", vrt_path, *tif_files], check=True)

    print("Created:", vrt_path)