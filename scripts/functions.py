from datetime import datetime
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import shapes
from rasterio.transform import Affine, from_origin
from rasterio.warp import Resampling, reproject
from scipy import ndimage as ndi
from shapely.geometry import shape

# SETTINGS
ZONE = "bauges"

ZONES = {
    "vosges": {
        "first_year": 2018, "last_year": 2023,
        "dates": ["2017-08-01/2017-08-31", "2023-08-01/2023-08-31"],  # before / after, a day or a period
        "bbox": (6.65, 47.85, 6.95, 48.10),         # lon_min, lat_min, lon_max, lat_max (EPSG:4326)
        "dst_crs": "EPSG:32632",
        "scenes": {2017: "S2B_MSIL2A_20170823T103019_R108_T31UGP_20210201T081140",
                   2023: "S2A_MSIL2A_20230810T103631_R008_T32ULU_20241022T015940"},
    },
    "bauges": {
        "first_year": 2018, "last_year": 2023,
        "dates": ["2017-08-18", "2023-08-22"],
        "bbox": (5.91, 45.48, 6.43, 45.89),
        "dst_crs": "EPSG:2154",
        "scenes": {2017: "S2A_MSIL2A_20170818T103021_R108_T31TGL_20210201T044606",
                   2023: "S2B_MSIL2A_20230822T102609_R108_T31TGL_20230822T161134"},
    },
}

zone = ZONES[ZONE]
first_year, last_year = zone["first_year"], zone["last_year"]
dates, bbox = zone["dates"], zone["bbox"]
bands = ["B02", "B03", "B04", "B08", "B11"]

# DIRECTORIES
OUTPUTS = Path("outputs")
models_dir = OUTPUTS / "models"
predictions_dir = OUTPUTS / "predictions"

def zone_dirs(name):
    root = OUTPUTS / "zones" / name
    return {
        "root": root,
        "sentinel": root / "sentinel",
        "hansen_mask": root / "hansen" / "mask.tif",
        "catalog": root / "hansen" / "contours.gpkg",
        "dataset_dir": root / "dataset",
        "dataset": root / "dataset" / "dataset.npz",
        "split": root / "dataset" / "split",
    }

paths = zone_dirs(ZONE)
workdir = paths["root"]
out_sentinel = bands_dir = paths["sentinel"]
hansen_mask_file = paths["hansen_mask"]
catalog_file = paths["catalog"]
dataset_dir = paths["dataset_dir"]
dataset_file = paths["dataset"]
split_dir = paths["split"]

dst_crs = zone["dst_crs"]
res = 10
seed = 200

scenes = zone["scenes"]   # TO MODIFY

def dn_offset(scene):
    # processing baseline >= 04.00 (processed from 25 Jan 2022) adds 1000 to the values
    return 1000 if scene.split("_")[-1][:8] >= "20220125" else 0

offset = {year: dn_offset(scene) for year, scene in scenes.items()}

ref_file = str(bands_dir / (scenes[2017] + "_B04.tif"))

FOREST_NDVI_MIN = 0.6
MIN_PIXELS = 5
NEG_RATIO = 5

batch_size_pred = 65536

# FUNCTIONS 
def read_txt(file):
    info = {}
    if Path(file).exists():
        for line in Path(file).read_text(encoding="utf-8").splitlines():
            if ": " in line:
                k, v = line.split(": ", 1)
                info[k] = v
    return info

def keras_architecture(model):
    keys = ["filters", "kernel_size", "strides", "pool_size", "units", "rate", "activation", "padding"]
    lines = []
    for layer in model.layers:
        cfg = layer.get_config()
        params = ", ".join(f"{k}={cfg[k]}" for k in keys if k in cfg)
        lines.append(f"{layer.__class__.__name__}({params}) -> {tuple(layer.output.shape)}")
    return lines

def training_config(model_name, H, W, features, **extra):
    config = {
        # run
        "model": model_name, "zone": ZONE, "date": f"{datetime.now():%Y-%m-%d %H:%M}", "seed": seed,
        # data
        "scene_before": scenes[2017], "scene_after": scenes[2023],
        "dn_offset_before": offset[2017], "dn_offset_after": offset[2023],
        "bands": bands, "dates": dates, "bbox": bbox,
        "hansen_loss_years": f"{first_year}-{last_year}", "catalog_file": catalog_file,
        "dst_crs": dst_crs, "res": res, "grid": f"{H} x {W} px", "grid_margin_m": 500,
        "features": features, "n_features": len(features), "radiometric_matching": False,
        "FOREST_NDVI_MIN": FOREST_NDVI_MIN,
        # post-processing
        "MIN_PIXELS": MIN_PIXELS, "thresholds_tested": "0.05 to 0.95 by 0.05",
        "threshold_choice": "max IoU on the validation pixels",
    }
    # spatial split written by create_dataset.py
    config.update({"split | " + k: v for k, v in read_txt(split_dir / "config.txt").items()})
    config.update(extra)
    return config

def prediction_config(model_dir, zone_name, threshold, det, **extra):
    config = {"model_dir": model_dir, "model": Path(model_dir).name.split("_")[0], "zone": zone_name,
              "date": f"{datetime.now():%Y-%m-%d %H:%M}"}
    config.update(extra)
    config.update({"threshold": round(float(threshold), 2), "threshold_source": "model (max IoU on validation)",
                   "FOREST_NDVI_MIN": FOREST_NDVI_MIN, "MIN_PIXELS": MIN_PIXELS,
                   "detections": len(det), "area_ha": round(det["area_ha"].sum()) if len(det) else 0})
    config.update({"model metrics | " + k: v for k, v in read_txt(Path(model_dir) / "metrics.txt").items()})
    config.update({"model config | " + k: v for k, v in read_txt(Path(model_dir) / "config.txt").items()})
    return config

def new_model_dir(model_name):
    d = models_dir / f"{model_name}_{ZONE}_{datetime.now():%Y%m%d-%H%M}"
    d.mkdir(parents=True, exist_ok=True)
    return d

def latest_model_dir(model_name):
    runs = sorted(models_dir.glob(model_name + "_*"), key=lambda d: d.name.rsplit("_", 1)[-1])
    if not runs:
        raise FileNotFoundError(f"no trained '{model_name}' model in {models_dir}")
    return runs[-1]

def new_prediction_dir(zone_name, name, parent=None):
    parent = parent if parent is not None else predictions_dir / zone_name
    d, n = parent / name, 1
    while d.exists() and any(d.iterdir()):
        n += 1
        d = parent / f"{name}_{n}"
    d.mkdir(parents=True, exist_ok=True)
    return d

def write_txt(file, info):
    with open(file, "w", encoding="utf-8") as f:
        for k, v in info.items():
            f.write(f"{k}: {v}\n")
            
def make_grid(cat, margin=500):
    # grid with 10 m pixels covering all the polygons of the catalog plus margin meters around
    xmin, ymin, xmax, ymax = cat.total_bounds
    x0 = (xmin - margin) // res * res
    y1 = (ymax + margin) // res * res + res
    W = int((xmax + margin - x0) // res) + 1
    H = int((y1 - (ymin - margin)) // res) + 1
    return H, W, from_origin(x0, y1, res, res)

def load_band(file, offset, H, W, transform):
    # read one band and put it on the common grid
    dn = np.zeros((H, W), "float32")
    with rasterio.open(file) as ds:
        reproject(rasterio.band(ds, 1), dn, dst_transform=transform, dst_crs=dst_crs,
                  src_nodata=0, dst_nodata=0, resampling=Resampling.bilinear)
    # reflectance = (DN - offset) / 10000, nodata becomes NaN
    return np.where(dn > 0, np.clip((dn - offset) / 10000, 0, 1), np.nan)

def scores(label, m, score_map, thr):
    # pixel scores on the pixels selected by m, a pixel is "cut" if its score >= thr
    y_true = label[m]
    pred = score_map[m] >= thr
    tp = (y_true & pred).sum()
    fp = (~y_true & pred).sum()
    fn = (y_true & ~pred).sum()
    return tp / max(tp + fp, 1), tp / max(tp + fn, 1), tp / max(tp + fp + fn, 1)

def contours(detected, transform, min_pixels):
    # group connected detected pixels, drop the tiny ones, turn the rest into polygons
    lbl, n = ndi.label(detected, structure=np.ones((3, 3)))
    sizes = np.bincount(lbl.ravel())
    big = sizes >= min_pixels
    big[0] = False                      # 0 is the background
    lbl = np.where(big[lbl], lbl, 0)

    polys = [shape(g) for g, v in shapes(lbl.astype("int32"), mask=lbl > 0, transform=transform, connectivity=8)]
    det = gpd.GeoDataFrame(geometry=polys, crs=dst_crs)
    det["area_ha"] = det.area / 1e4
    return det

def load_dataset(file):
    data = np.load(file)
    X = data["X"].astype("float32", copy=False)
    feats = [str(f) for f in data["feats"]]
    transform = Affine(*data["transform"])
    return X, data["label"], data["mask"], data["sets"], feats, transform

def match_radiometry(pre, post):
    # scale each band of the "after" image so that its median over stable forest equals the one of the
    ndvi_pre = (pre["B08"] - pre["B04"]) / (pre["B08"] + pre["B04"])
    ndvi_post = (post["B08"] - post["B04"]) / (post["B08"] + post["B04"])
    stable = (ndvi_pre > FOREST_NDVI_MIN) & (np.abs(ndvi_pre - ndvi_post) < 0.1)
    for b in bands:
        stable &= np.isfinite(pre[b]) & np.isfinite(post[b])
    if stable.sum() < 1000:
        return post
    return {b: post[b] * np.median(pre[b][stable]) / np.median(post[b][stable]) for b in bands}

def build_features(H, W, transform, match=False):
    pre = {b: load_band(bands_dir / (scenes[2017] + "_" + b + ".tif"), offset[2017], H, W, transform) for b in bands}
    post = {b: load_band(bands_dir / (scenes[2023] + "_" + b + ".tif"), offset[2023], H, W, transform) for b in bands}
    if match:
        post = match_radiometry(pre, post)

    ndvi_pre = (pre["B08"] - pre["B04"]) / (pre["B08"] + pre["B04"])
    ndvi_post = (post["B08"] - post["B04"]) / (post["B08"] + post["B04"])

    F = {"NDVI_pre": ndvi_pre, "NDVI_post": ndvi_post, "dNDVI": ndvi_pre - ndvi_post}
    for b in bands:
        F[b + "_post"] = post[b]
        F["d" + b] = pre[b] - post[b]

    feats = list(F)
    X = np.dstack([F[k] for k in feats]).reshape(-1, len(feats))  # one row per pixel
    return X, feats, ndvi_pre, ndvi_post