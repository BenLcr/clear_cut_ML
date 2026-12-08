import joblib
import argparse
import numpy as np
import rasterio
import re
from pathlib import Path
from rasterio.transform import from_origin
from rasterio.warp import transform_bounds
from tensorflow import keras

import functions
from functions import bands, build_features, contours, dst_crs, res, FOREST_NDVI_MIN, MIN_PIXELS, batch_size_pred, dn_offset, zone_dirs, latest_model_dir, new_prediction_dir, write_txt, prediction_config

parser = argparse.ArgumentParser()
parser.add_argument("--zone", required=True, help="name of the zone to predict")
parser.add_argument("--model", default="cnn", choices=["rf", "cnn", "unet"], help="model to use (default: cnn)")
parser.add_argument("--model-dir", type=Path, default=None, help="training run to use, e.g. outputs/models/unet_bauges_20261208-1420 (default: latest run of --model)")
parser.add_argument("--bands-dir", type=Path, default=None, help="folder of the .tif bands of the new zone")
parser.add_argument("--scene-before", required=True, help="name of the scene of the first date, without the band suffix")
parser.add_argument("--scene-after", required=True, help="name of the scene of the second date, without the band suffix")
parser.add_argument("--out-dir", type=Path, default=None, help="folder where the prediction results are saved")
parser.add_argument("--name", default=None, help="base name of the result folder (default: name of the model run)")
args = parser.parse_args()

# Settings
model_dir = args.model_dir if args.model_dir is not None else latest_model_dir(args.model)
model_name = model_dir.name.split("_")[0]   # rf, cnn or unet
print("model:", model_dir)

new_bands_dir = args.bands_dir if args.bands_dir is not None else zone_dirs(args.zone)["sentinel"]
new_scenes = {2017: args.scene_before, 2023: args.scene_after}

offset_before = dn_offset(args.scene_before)
offset_after = dn_offset(args.scene_after)

new_offset = {2017: offset_before, 2023: offset_after}

functions.scenes, functions.offset, functions.bands_dir = new_scenes, new_offset, new_bands_dir

#BBOX
extents = []
for year, scene in new_scenes.items():
    file = new_bands_dir / (scene + "_B04.tif")
    with rasterio.open(file) as ds:
        print(year, "|", file.name, "| crs", ds.crs)
        extents.append(transform_bounds(ds.crs, dst_crs, *ds.bounds))
xmin, ymin = max(e[0] for e in extents), max(e[1] for e in extents)
xmax, ymax = min(e[2] for e in extents), min(e[3] for e in extents)

x0 = xmin // res * res
y1 = ymax // res * res
W = int((xmax - x0) // res) + 1
H = int((y1 - (ymin)) // res) + 1
transform = from_origin(x0, y1, res, res)
n_feat = 3 + 2 * len(bands)
print("grid:", H, "x", W, "px")

# FEATURES
X, feats, ndvi_pre, ndvi_post = build_features(H, W, transform)
print(len(feats), "features:", feats)

mask = (ndvi_pre > FOREST_NDVI_MIN) & np.isfinite(X).all(axis=1).reshape(H, W)
valid = np.isfinite(X).all(axis=1).reshape(H, W)
print("valid pixels (both dates):", round(100 * valid.mean(), 1), "% of the grid")
print("forest pixels:", int(mask.sum()), "=", round(100 * mask.mean(), 1), "% of the grid =", round(100 * mask.sum() / max(valid.sum(), 1), 1), "% of the valid pixels")

# PREDICTION
proba = np.full((H, W), np.nan, dtype="float32")

if model_name == "rf":
    saved = joblib.load(model_dir / "model.joblib")
    threshold = saved["threshold"]
    proba[mask] = saved["model"].predict_proba(X[mask.reshape(-1)])[:, 1]

elif model_name == "unet":
    model = keras.models.load_model(model_dir / "model.keras")
    flexible = keras.models.clone_model(model, input_tensors=keras.Input(shape=(None, None, model.input_shape[-1])))
    flexible.set_weights(model.get_weights())
    model = flexible
    norm = np.load(model_dir / "params.npz")
    threshold = float(norm["threshold"])
    X_grid = np.nan_to_num((X.reshape(H, W, len(feats)) - norm["mean"]) / norm["std"]).astype("float32")
    
    def predict(x):
        h, w = x.shape[:2]
        x = np.pad(x, ((0, (-h) % 8), (0, (-w) % 8), (0, 0)))
        return model.predict(x[None], verbose=0)[0, :h, :w, 0]

    tile, context = 256, 32
    for r in range(0, H, tile):
        for c in range(0, W, tile):
            r0, r1 = max(r - context, 0), min(r + tile + context, H)
            c0, c1 = max(c - context, 0), min(c + tile + context, W)
            p = predict(X_grid[r0:r1, c0:c1])
            proba[r:r + tile, c:c + tile] = p[r - r0:r - r0 + tile, c - c0:c - c0 + tile]
    proba[~mask] = np.nan

elif model_name =="cnn":
    model = keras.models.load_model(model_dir / "model.keras")
    norm = np.load(model_dir / "params.npz")
    threshold = float(norm["threshold"])
    X_grid = np.nan_to_num((X.reshape(H, W, len(feats)) - norm["mean"]) / norm["std"]).astype("float32")

    patch_size = int(norm["patch_size"])
    pad = patch_size // 2
    X_padded = np.pad(X_grid, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")

    def get_patches(idx):
        rows, cols = np.unravel_index(idx, (H, W))
        return np.array([X_padded[r:r + patch_size, c:c + patch_size] for r, c in zip(rows, cols)])

    mask_idx = np.flatnonzero(mask)
    preds = [model.predict(get_patches(mask_idx[i:i + batch_size_pred]), verbose=0).ravel() for i in range(0, len(mask_idx), batch_size_pred)]
    proba[mask] = np.concatenate(preds)

else:
    raise ValueError(f"unknown model type: {model_name}")

# OUTPUTS
detected = np.nan_to_num(proba, nan=0) >= threshold
print(model_name, "| threshold", round(threshold, 2), "| detected pixels:", int(detected.sum()),
      "=", round(detected.sum() * res**2 / 1e4), "ha")

pred_dir = new_prediction_dir(args.zone, args.name if args.name is not None else model_dir.name, args.out_dir)

profile = dict(driver="GTiff", height=H, width=W, count=1, crs=dst_crs, transform=transform)
with rasterio.open(pred_dir / "probability.tif", "w", dtype="float32", nodata=np.nan, **profile) as dst:
    dst.write(proba, 1)

det = contours(detected, transform, MIN_PIXELS)
det.to_file(pred_dir / "detections.gpkg", driver="GPKG")
write_txt(pred_dir / "config.txt", prediction_config(model_dir, args.zone, threshold, det,
                                    prediction="new zone", bands_dir=new_bands_dir,
                                    scene_before=args.scene_before, scene_after=args.scene_after,
                                    dn_offset_before=offset_before, dn_offset_after=offset_after,
                                    bands=bands, dst_crs=dst_crs, res=res, grid=f"{H} x {W} px",
                                    features=feats, forest_pixels=int(mask.sum())))
print(len(det), "detections,", round(det["area_ha"].sum()), "ha, saved in", pred_dir)