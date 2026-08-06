"""
rasterize_district_cells.py — turn a list of affected district names into
the (row, col) grid-cell tuples derive_event_maps.py's event_cells
argument expects.

WHY THIS EXISTS: NDMA situation reports name affected districts/talukas,
not grid cells. Nothing in this repo converts one to the other. This does.

YOU NEED: a district-boundary shapefile/GeoJSON with a name column (e.g.
India's Survey of India district boundaries, or a public source like GADM
level-2 India boundaries — pick one you can redistribute/cite for a judge
Q&A, and note its source and vintage, since district boundaries do change).
This script does NOT fetch that for you.

METHOD: for each of the project's 117x117 cells, take the cell CENTER
point. A cell counts as "in" an affected district if its center falls
inside that district's polygon. This is a coarse point-in-polygon test,
not an area-overlap test — a district much smaller than one 0.25° cell
(~28km) may match zero cells, or a district that only clips a cell's edge
may still match it if the center happens to fall inside. For very small
or oddly-shaped districts, inspect the result on a map before trusting it
blindly (see the plot_check() helper below) rather than assuming the
centroid test is always right at this grid's ~28km resolution.

USAGE:
    python rasterize_district_cells.py \
        --shapefile india_districts.geojson \
        --name-field DISTRICT \
        --districts "Puri" "Khordha" "Jagatsinghpur" \
        --output calibration_data/01_amphan_2020/event_cells.npy
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data_pipeline import LATS, LONS, N_LAT, N_LON, LAND_MASK, GRID_RES


def cell_centers():
    """(N_LAT, N_LON, 2) array of (lat, lon) for every cell center,
    matching the exact LATS/LONS the rest of the pipeline uses."""
    lon_grid, lat_grid = np.meshgrid(LONS, LATS)
    return lat_grid, lon_grid


def rasterize(shapefile_path: str, name_field: str, district_names: list) -> list:
    try:
        import geopandas as gpd
        from shapely.geometry import Point
    except ImportError:
        raise SystemExit(
            "This script needs geopandas (pip install geopandas). "
            "geopandas pulls in GDAL/Fiona, which can be a heavier install "
            "on Windows than the rest of this project's deps — if it's a "
            "problem, a conda environment is usually the path of least "
            "resistance for geopandas specifically on Windows."
        )

    gdf = gpd.read_file(shapefile_path)
    if name_field not in gdf.columns:
        raise ValueError(
            f"'{name_field}' not found in shapefile columns: {list(gdf.columns)}. "
            f"Pass the correct --name-field for your shapefile's district-name column."
        )

    matched = gdf[gdf[name_field].isin(district_names)]
    found_names = set(matched[name_field])
    missing = set(district_names) - found_names
    if missing:
        print(f"WARNING: these district names were not found in the shapefile "
              f"(check spelling/capitalization against the shapefile's own "
              f"values, e.g. gdf['{name_field}'].unique()): {missing}")
    if matched.empty:
        raise SystemExit("No districts matched. Nothing to rasterize.")

    union_geom = matched.union_all() if hasattr(matched, "union_all") else matched.unary_union

    lat_grid, lon_grid = cell_centers()
    cells = []
    for li in range(N_LAT):
        for lj in range(N_LON):
            if not LAND_MASK[li, lj]:
                continue  # never emit ocean cells — event_cells feeds a
                          # recall check that only ever ranks land cells
            pt = Point(float(lon_grid[li, lj]), float(lat_grid[li, lj]))
            if union_geom.contains(pt):
                cells.append((li, lj))

    print(f"Matched districts: {sorted(found_names)}")
    print(f"Rasterized to {len(cells)} land grid cells "
          f"(~{len(cells) * GRID_RES * 111:.0f} km along one axis, very roughly).")
    if len(cells) == 0:
        print("WARNING: zero cells matched. Likely causes: district smaller than "
              "one grid cell and its centroid test missed every cell center, or a "
              "CRS mismatch between the shapefile and plain lat/lon degrees. "
              "Check with plot_check() before assuming the event has zero cells — "
              "derive_event_maps.py will hard-refuse an empty event_cells list "
              "for exactly this reason.")
    return cells


def plot_check(cells: list, district_names: list, output_png: str = "rasterize_check.png"):
    """Quick visual sanity check — plot matched cells so you can eyeball
    whether they actually land inside the districts you named, instead of
    trusting the point-in-polygon result blindly."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lat_grid, lon_grid = cell_centers()
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(lon_grid[LAND_MASK], lat_grid[LAND_MASK], s=2, c="lightgray", label="land cells")
    if cells:
        lats = [LATS[li] for li, lj in cells]
        lons = [LONS[lj] for li, lj in cells]
        ax.scatter(lons, lats, s=14, c="red", label="matched cells")
    ax.set_title(f"Rasterized cells for: {', '.join(district_names)}")
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    ax.legend()
    fig.savefig(output_png, dpi=120, bbox_inches="tight")
    print(f"Saved visual check to {output_png} — open it and confirm the red "
          f"dots actually sit where you expect before trusting event_cells.npy.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapefile", required=True)
    ap.add_argument("--name-field", required=True)
    ap.add_argument("--districts", nargs="+", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--plot-check", action="store_true")
    args = ap.parse_args()

    cells = rasterize(args.shapefile, args.name_field, args.districts)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, np.array(cells, dtype=np.int32))
    print(f"Saved {len(cells)} cells to {args.output}")

    if args.plot_check:
        plot_check(cells, args.districts, output_png=str(Path(args.output).with_suffix(".png")))


if __name__ == "__main__":
    main()
