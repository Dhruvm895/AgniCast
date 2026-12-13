import pandas as pd
import numpy as np
import rasterio
import re

from pathlib import Path
from tqdm import tqdm
from pyproj import Transformer


# ==================================================
# STEP 1: CONFIGURATION
# ==================================================

BASE_DIR = Path.home() / "Desktop" / "AgniCast"

INPUT_FILE = (
    BASE_DIR
    / "Processed_Data"
    / "VIIRS_India_Cleaned.parquet"
)

LANDCOVER_DIR = BASE_DIR / "Raw_Data" / "LandCover"

OUTPUT_DIR = BASE_DIR / "Processed_Data"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "Wildland_Fire_Detections.parquet"

SUMMARY_FILE = OUTPUT_DIR / "LandCover_Filtering_Summary.csv"

START_YEAR = 2015
END_YEAR = 2025

TILE_DEGREES = 5

VALID_CLASSES = list(range(1, 11))

LANDCOVER_NAMES = {
    1: "Evergreen Needleleaf Forest",
    2: "Evergreen Broadleaf Forest",
    3: "Deciduous Needleleaf Forest",
    4: "Deciduous Broadleaf Forest",
    5: "Mixed Forest",
    6: "Closed Shrubland",
    7: "Open Shrubland",
    8: "Woody Savanna",
    9: "Savanna",
    10: "Grassland",
    11: "Permanent Wetland",
    12: "Cropland",
    13: "Urban",
    14: "Cropland Vegetation Mosaic",
    15: "Snow and Ice",
    16: "Barren Land",
    17: "Water",
    255: "Unknown or Outside Coverage"
}


# ==================================================
# STEP 2: LOAD CLEANED VIIRS DATA
# ==================================================

print("=" * 65)
print("AGNICAST - WILDLAND FIRE FILTERING")
print("=" * 65)

df = pd.read_parquet(INPUT_FILE)

original_count = len(df)

print(f"Input fire detections: {original_count:,}")


# ==================================================
# STEP 3: INDEX LAND-COVER RASTERS
# ==================================================

raster_files = sorted(LANDCOVER_DIR.glob("*.tif"))

raster_index = {}

pattern = re.compile(
    r"LC_(\d+)_source_(\d+)_(-?\d+)_(-?\d+)\.tif"
)

invalid_files = []

for file in tqdm(raster_files, desc="Validating rasters"):

    match = pattern.fullmatch(file.name)

    if not match:
        invalid_files.append(file.name)
        continue

    year, source_year, west, south = map(
        int, match.groups()
    )

    try:

        with rasterio.open(file) as src:

            if (
                src.count != 1
                or src.width <= 0
                or src.height <= 0
                or src.crs is None
            ):
                raise ValueError("Invalid raster metadata")

            values = src.read(1)

            if not np.isin(
                values, list(range(1, 18)) + [255]
            ).all():
                raise ValueError("Unexpected land-cover values")

        key = (year, west, south)

        if key in raster_index:
            raise ValueError("Duplicate raster tile")

        raster_index[key] = (file, source_year)

    except Exception as error:

        invalid_files.append(
            f"{file.name}: {error}"
        )

print("Available raster files:", len(raster_files))
print("Valid raster files:", len(raster_index))
print("Invalid raster files:", len(invalid_files))

if invalid_files:

    for item in invalid_files:
        print(item)

    raise RuntimeError(
        "Raster validation failed. Check files before continuing."
    )


# ==================================================
# STEP 4: ASSIGN GEOGRAPHICAL TILES
# ==================================================

df["tile_west"] = (
    np.floor(df["longitude"] / TILE_DEGREES)
    * TILE_DEGREES
).astype("int16")

df["tile_south"] = (
    np.floor(df["latitude"] / TILE_DEGREES)
    * TILE_DEGREES
).astype("int16")

df["landcover_class"] = np.uint8(255)

df["landcover_source_year"] = np.int16(-1)

groups = df.groupby(
    ["year", "tile_west", "tile_south"],
    sort=False
)

print("Fire detection groups:", groups.ngroups)


# ==================================================
# STEP 5: EXTRACT LAND-COVER VALUES
# ==================================================

missing_tiles = []

for key, group in tqdm(
    groups,
    total=groups.ngroups,
    desc="Matching fire detections"
):

    year, west, south = map(int, key)

    raster_key = (year, west, south)

    if raster_key not in raster_index:

        missing_tiles.append({
            "year": year,
            "west": west,
            "south": south,
            "detections": len(group)
        })

        continue

    raster_path, source_year = raster_index[raster_key]

    with rasterio.open(raster_path) as src:

        lon = group["longitude"].to_numpy(dtype="float64")
        lat = group["latitude"].to_numpy(dtype="float64")

        transformer = Transformer.from_crs(
            "EPSG:4326",
            src.crs,
            always_xy=True
        )

        x, y = transformer.transform(lon, lat)

        inverse = ~src.transform

        cols, rows = inverse * (x, y)

        cols = np.floor(cols).astype(np.int64)
        rows = np.floor(rows).astype(np.int64)

        valid = (
            (rows >= 0)
            & (rows < src.height)
            & (cols >= 0)
            & (cols < src.width)
        )

        raster = src.read(1)

        values = np.full(
            len(group),
            255,
            dtype=np.uint8
        )

        values[valid] = raster[
            rows[valid],
            cols[valid]
        ]

        df.loc[
            group.index,
            "landcover_class"
        ] = values

        df.loc[
            group.index[valid],
            "landcover_source_year"
        ] = source_year


# ==================================================
# STEP 6: ANALYSE LAND-COVER DISTRIBUTION
# ==================================================

distribution = (
    df["landcover_class"]
    .value_counts()
    .sort_index()
)

print("\n========== LAND COVER DISTRIBUTION ==========")

for class_id, count in distribution.items():

    name = LANDCOVER_NAMES.get(
        int(class_id),
        "Unknown"
    )

    percentage = count / original_count * 100

    print(
        f"{class_id:3} | "
        f"{name:30} | "
        f"{count:10,} | "
        f"{percentage:6.2f}%"
    )


# ==================================================
# STEP 7: FILTER POTENTIAL WILDLAND FIRES
# ==================================================

unknown_count = (
    df["landcover_class"] == 255
).sum()

wildland_mask = df["landcover_class"].isin(
    VALID_CLASSES
)

wildland = df.loc[wildland_mask].copy()

forest_count = wildland[
    wildland["landcover_class"].between(1, 5)
].shape[0]

other_wildland_count = wildland[
    wildland["landcover_class"].between(6, 10)
].shape[0]

excluded_count = (
    original_count
    - len(wildland)
    - unknown_count
)

wildland["landcover_name"] = (
    wildland["landcover_class"]
    .map(LANDCOVER_NAMES)
)

wildland["fire_category"] = np.where(
    wildland["landcover_class"].between(1, 5),
    "Forest",
    "Other Wildland"
)


# ==================================================
# STEP 8: GENERATE YEARLY SUMMARY
# ==================================================

summary = (
    df.groupby("year")
    .agg(
        input_detections=("landcover_class", "size"),

        unknown_detections=(
            "landcover_class",
            lambda x: (x == 255).sum()
        ),

        forest_detections=(
            "landcover_class",
            lambda x: x.between(1, 5).sum()
        ),

        other_wildland_detections=(
            "landcover_class",
            lambda x: x.between(6, 10).sum()
        )
    )
    .reset_index()
)

summary["retained_detections"] = (
    summary["forest_detections"]
    + summary["other_wildland_detections"]
)

summary["excluded_detections"] = (
    summary["input_detections"]
    - summary["retained_detections"]
    - summary["unknown_detections"]
)

summary["retention_percentage"] = (
    summary["retained_detections"]
    / summary["input_detections"]
    * 100
).round(2)

summary.to_csv(SUMMARY_FILE, index=False)


# ==================================================
# STEP 9: SAVE COMPRESSED DATASET
# ==================================================

wildland = wildland.drop(
    columns=["tile_west", "tile_south"]
)

wildland = wildland.sort_values(
    "datetime_utc"
).reset_index(drop=True)

wildland.to_parquet(
    OUTPUT_FILE,
    compression="zstd",
    index=False
)

size_mb = OUTPUT_FILE.stat().st_size / (1024 ** 2)


# ==================================================
# STEP 10: FINAL REPORT
# ==================================================

print("\n" + "=" * 65)
print("FINAL WILDLAND FIRE FILTERING SUMMARY")
print("=" * 65)

print(f"Original cleaned detections: {original_count:,}")

print(f"Forest fire detections: {forest_count:,}")

print(f"Other wildland detections: {other_wildland_count:,}")

print(f"Total retained detections: {len(wildland):,}")

print(f"Excluded detections: {excluded_count:,}")

print(f"Unknown land-cover detections: {unknown_count:,}")

print(
    f"Retention percentage: "
    f"{len(wildland) / original_count * 100:.2f}%"
)

print(f"Missing tile groups: {len(missing_tiles)}")

print(f"Output dataset size: {size_mb:.2f} MB")

print("\n========== YEARLY SUMMARY ==========")

print(summary.to_string(index=False))

if missing_tiles:

    print("\n========== MISSING TILE GROUPS ==========")

    print(
        pd.DataFrame(missing_tiles)
        .to_string(index=False)
    )

print("\nSaved dataset:", OUTPUT_FILE)

print("Saved summary:", SUMMARY_FILE)

print("=" * 65)
print("WILDLAND FIRE FILTERING COMPLETED")