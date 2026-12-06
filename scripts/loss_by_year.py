import subprocess
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.features import shapes
from shapely.geometry import shape

from functions import dst_crs, load_band, make_grid, out_dir, res, workdir


# Settings
catalog_file = workdir / "results/newzone_unet_3_detections.gpkg"
bands_dir = workdir

scenes = {
    2017: "bauges/S2A_MSIL2A_20170821T104021_R008_T31TGL_20210201T065622",
    2018: "bauges/S2B_MSIL2A_20180828T103019_R108_T31TGL_20201103T091315",
    2019: "bauges/S2B_MSIL2A_20190826T104029_R008_T31TGL_20201005T051435",
    2020: "bauges/S2B_MSIL2A_20200820T103629_R008_T31TGL_20200822T192757",
    2021: "bauges/S2A_MSIL2A_20210810T104031_R008_T31TGL_20210810T225431",
    2022: "bauges/S2A_MSIL2A_20220812T103031_R108_T31TGL_20220813T021616",
    2023: "bauges/S2A_MSIL2A_20230820T103631_R008_T31TGL_20241023T045441",
    2024: "bauges/S2A_MSIL2A_20240824T104021_R008_T31TGL_20240824T164750"
}

years = sorted(scenes)

for i in range(len(years) - 1):
    year_before = years[i]
    year_after = years[i + 1]

    scene_before = scenes[year_before]
    scene_after = scenes[year_after]

    print(f"PREDICTION {year_before} -> {year_after}")

    command = [
        "python",
        "scripts/new_zone_prediction.py",
        "--bands-dir", str(bands_dir),
        "--scene-before", scene_before,
        "--scene-after", scene_after,
        "--model", "unet",
        "--name", f"cut_{year_after}",
        "--out-dir", str(bands_dir / "bauges/outlines"),
    ]

    subprocess.run(command, check=True)