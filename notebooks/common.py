import sys
from pathlib import Path
import matplotlib
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
import rasterio
from rasterio.transform import Affine

HERE = Path(__file__).resolve().parent
FIG_DIR = HERE / "figures"

OUT = HERE.parent / "outputs"
ZONES = ["vosges", "bauges"]
ZONE_NAMES = {"vosges": "Vosges", "bauges": "Bauges"}

METHODS = ["ndvi", "rf", "cnn", "unet"]
METHOD_NAMES = {"ndvi": "NDVI drop", "rf": "Random forest", "cnn": "CNN", "unet": "U-Net"}
METHOD_COLORS = {"ndvi": "#8c8c8c", "rf": "#257de0", "cnn": "#f47230", "unet": "#00b894"}
CLASS_COLORS = {"intact": "#257de0", "cut": "#f47230"}
SET_COLORS = {"train": "#257de0", "validation": "#f47230", "test": "#00b894"}
YEAR_COLORS = {"2017": "#257de0", "2023 raw": "#f47230", "2023": "#00b894"}
HANSEN_EDGE, DETECTION_EDGE = "#ffd60a", "#00e5ff"

RES = 10

BANDS = ["B02", "B03", "B04", "B08", "B11"]
WAVELENGTH = {"B02": 490, "B03": 560, "B04": 665, "B08": 842, "B11": 1610}   # nm, band centre
BAND_LABEL = {"B02": "blue", "B03": "green", "B04": "red", "B08": "NIR", "B11": "SWIR"}

ZONES_INFO = {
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

def latest_run(model, zone):
    """Folder of the latest training run of a model: outputs/models/<model>_<zone>_<date>."""
    runs = sorted((OUT / "models").glob(f"{model}_{zone}_*"), key=lambda d: d.name.rsplit("_", 1)[-1])
    if not runs:
        raise FileNotFoundError(f"no '{model}' model trained on {zone} in {OUT / 'models'}")
    return runs[-1]

def save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    with Image.open(path) as im:
        rgb, dpi = im.convert("RGB"), im.info.get("dpi")
    rgb.save(path, dpi=dpi)
    print("saved", path)

def loss_curve(h, save_f=False, name=''):
    epochs = range(1, len(h["loss"]) + 1)

    fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharex=True)

    axes[0,0].plot(epochs, h["precision"], 'ko-', label="Training")
    axes[0,0].plot(epochs, h["val_precision"], 'k', label="Validation")
    axes[0,0].set_ylabel('Precision')
    axes[0,0].grid(alpha=0.2)
    axes[0,0].legend()

    axes[0,1].plot(epochs, h["recall"], 'ko-', label="Training")
    axes[0,1].plot(epochs, h["val_recall"], 'k', label="Validation")
    axes[0,1].set_ylabel('Recall')
    axes[0,1].grid(alpha=0.2)
    axes[0,1].legend()

    axes[1,0].plot(epochs, h["loss"], 'ko-', label="Training")
    axes[1,0].plot(epochs, h["val_loss"], 'k', label="Validation")
    axes[1,0].set_xlabel('Epochs')
    axes[1,0].set_ylabel('Loss')
    axes[1,0].grid(alpha=0.2)
    axes[1,0].legend()

    axes[1,1].plot(epochs, h["accuracy"], 'ko-', label="Training")
    axes[1,1].plot(epochs, h["val_accuracy"], 'k', label="Validation")
    axes[1,1].set_xlabel('Epochs')
    axes[1,1].set_ylabel('Accuracy')
    axes[1,1].grid(alpha=0.2)
    axes[1,1].legend()

    plt.title(name)
    fig.tight_layout()
    plt.show()
    if save_f:
        save(fig, name)

def read_txt(file):
    info = {}
    if Path(file).exists():
        for line in Path(file).read_text(encoding="utf-8").splitlines():
            if ": " in line:
                k, v = line.split(": ", 1)
                info[k] = v
    return info

def feature(Z, name, window=np.s_[:, :]):
    return Z["X"][window + (Z["feats"].index(name),)]

def load_zone(zone, features=False):
    d = np.load(OUT / "zones" / zone / "dataset" / "dataset.npz")
    Z = {"name": zone, "mask": d["mask"], "label": d["label"].astype(bool), "sets": d["sets"],
         "transform": Affine(*d["transform"]), "crs": ZONES_INFO[zone]["dst_crs"]}
    if features:
        H, W = Z["mask"].shape
        Z["feats"] = [str(f) for f in d["feats"]]
        Z["X"] = d["X"].reshape(H, W, -1)
    return Z

def score_map(Z, method):
    if method == "ndvi":
        return feature(Z, "dNDVI")
    return read_raster(OUT / "predictions" / Z["name"] / latest_run(method, Z["name"]).name / "probability.tif")

def read_raster(file):
    with rasterio.open(file) as ds:
        return ds.read(1)

def model_metrics(method, zone):
    if method in ("ndvi", "rf"):
        prefix = "NDVI drop | " if method == "ndvi" else "Random Forest | "
        m = read_txt(latest_run("rf", zone) / "metrics.txt")
        m = {k[len(prefix):]: v for k, v in m.items() if k.startswith(prefix)}
    else:
        m = read_txt(latest_run(method, zone) / "metrics.txt")
    return {k: float(v) for k, v in m.items()}

THRESHOLDS = np.arange(0.05, 1.0, 0.05)

def counts(y, s, thresholds=THRESHOLDS):
    """TP, FP, FN for every threshold at once"""
    s = np.nan_to_num(np.asarray(s, dtype="float64"), nan=-np.inf)
    pos, neg = np.sort(s[y]), np.sort(s[~y])
    tp = len(pos) - np.searchsorted(pos, thresholds, side="left")
    fp = len(neg) - np.searchsorted(neg, thresholds, side="left")
    return tp, fp, len(pos) - tp

def prf(tp, fp, fn):
    """Precision, recall and IoU"""
    return tp / np.maximum(tp + fp, 1), tp / np.maximum(tp + fn, 1), tp / np.maximum(tp + fp + fn, 1)

def reflectance(Z, band, year, window=np.s_[:, :]):
    post = feature(Z, band + "_post", window)
    return post if year == 2023 else post + feature(Z, "d" + band, window)