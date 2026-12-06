import argparse
import os
import sys
from math import ceil, floor

from pathlib import Path
import geopandas as gpd
import rasterio
import rioxarray
from affine import Affine
from rasterio.errors import RasterioIOError
from rasterio.features import shapes
from rioxarray.merge import merge_arrays
from shapely.geometry import shape
from shapely.ops import unary_union

from functions import catalog_file, first_year, last_year, ref_file, workdir

BASE_URL = ("https://storage.googleapis.com/earthenginepartners-hansen/GFC-2024-v1.12/"
            "Hansen_GFC-2024-v1.12_lossyear_{tile}.tif")

BASE_URL = ("https://storage.googleapis.com/earthenginepartners-hansen/GFC-2024-v1.12/"
            "Hansen_GFC-2024-v1.12_lossyear_{tile}.tif")
MAX_SIDE = 4000  # taille max (pixels) du masque décimé servant au contour

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=ref_file)
    p.add_argument("--first-year", type=int, default=first_year,)
    p.add_argument("--last-year", type=int, default=last_year)
    p.add_argument("--mask", default=str(workdir / "hansen_mask.tif"))
    p.add_argument("--contours", default=str(catalog_file))
    return p.parse_args()


def load_footprint(path):
    """Emprise réelle du fichier, en EPSG:4326 (GeoSeries d'une géométrie)."""
    try:
        src = rasterio.open(path)
    except RasterioIOError:
        gdf = gpd.read_file(path)  # pas un raster : vecteur
        return gpd.GeoSeries([gdf.union_all()], crs=gdf.crs).to_crs("EPSG:4326")

    with src:
        # lecture décimée : on ne charge jamais la pleine résolution
        scale = max(src.width, src.height) / MAX_SIDE
        scale = max(scale, 1)
        out_h, out_w = round(src.height / scale), round(src.width / scale)
        valid = src.dataset_mask(out_shape=(out_h, out_w)) > 0
        transform = src.transform * Affine.scale(src.width / out_w, src.height / out_h)
        crs = src.crs

    polys = [shape(g) for g, _ in shapes(valid.astype("uint8"), mask=valid, transform=transform)]
    if not polys:
        sys.exit("Aucun pixel valide dans le raster d'entrée")
    return gpd.GeoSeries([unary_union(polys)], crs=crs).to_crs("EPSG:4326")


def tile_names(minx, miny, maxx, maxy):
    """Tuiles Hansen 10x10° (nommées par leur coin haut-gauche) couvrant la bbox."""
    for lat in range(ceil(miny / 10) * 10, ceil(maxy / 10) * 10 + 1, 10):
        for lon in range(floor(minx / 10) * 10, floor(maxx / 10) * 10 + 1, 10):
            ns = "N" if lat >= 0 else "S"
            ew = "E" if lon >= 0 else "W"
            yield f"{abs(lat):02d}{ns}_{abs(lon):03d}{ew}"


def main():
    args = parse_args()
    for out in (args.mask, args.contours):
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)

    footprint = load_footprint(args.input)
    bbox = footprint.total_bounds

    # téléchargement partiel (via la bbox) des tuiles nécessaires
    parts = []
    for tile in tile_names(*bbox):
        try:
            da = rioxarray.open_rasterio(BASE_URL.format(tile=tile)).squeeze()
            parts.append(da.rio.clip_box(*bbox))
        except Exception as e:  # tuile inexistante (océan) ou hors emprise
            print("tuile ignorée", tile, "-", type(e).__name__)

    if not parts:
        sys.exit("Aucune tuile Hansen ne couvre ce fichier")

    loss = merge_arrays(parts) if len(parts) > 1 else parts[0]

    loss = loss.rio.write_nodata(255)
    # on ne garde que l'intérieur du contour réel
    loss = loss.rio.clip(footprint.geometry, crs="EPSG:4326", all_touched=True, drop=True)

    years = loss.values
    keep = (years >= args.first_year - 2000) & (years <= args.last_year - 2000)

    mask = loss.copy(data=keep.astype("uint8"))
    mask.rio.to_raster(args.mask)

    # un polygone par groupe de pixels connectés ayant la même année de perte
    rows = []
    for geom, value in shapes(years.astype("uint8"), mask=keep, transform=loss.rio.transform()):
        rows.append({"loss_year": 2000 + int(value), "geometry": shape(geom)})

    zones = gpd.GeoDataFrame(rows, geometry="geometry", crs=loss.rio.crs)
    if zones.empty:
        sys.exit("Aucune perte détectée sur cette période")
    zones["area_ha"] = zones.to_crs(zones.estimate_utm_crs()).area / 10000
    zones.to_file(args.contours, driver="GPKG")

    print(len(zones), "polygons,", round(zones["area_ha"].sum(), 1), "ha")

if __name__ == "__main__":
    main()