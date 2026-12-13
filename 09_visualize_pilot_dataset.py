# ==========================================================
# AGNICAST
# STEP 09: SPATIAL VISUALIZATION AND ALIGNMENT DIAGNOSIS
# ==========================================================

import json
import time

from pathlib import Path

import h5py
import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

from scipy.ndimage import distance_transform_edt
from scipy.ndimage import label

from pyproj import CRS, Transformer

from tqdm import tqdm

from agni_geo import Fwd, Inv

START_TIME = time.time()


# ==========================================================
# STEP 1: CONFIGURATION
# ==========================================================

BASE_DIR = Path.home() / "Desktop" / "AgniCast"

PROCESSED_DIR = BASE_DIR / "Processed_Data"

DATASET_DIR = BASE_DIR / "Model_Dataset"

QUALITY_DIR = DATASET_DIR / "Quality_Validation"

DATASET_FILE = DATASET_DIR / "AgniCast_Pilot.h5"

DETECTIONS_FILE = (
    PROCESSED_DIR / "Wildfire_Event_Detections.parquet"
)

QUALITY_FILE = (
    QUALITY_DIR / "Event_Quality_Report.csv"
)

OUTPUT_DIR = DATASET_DIR / "Spatial_Visualization"

POSITIVE_DIR = OUTPUT_DIR / "Positive_Events"

ZERO_BURN_DIR = OUTPUT_DIR / "Zero_Burn_Events"

SUMMARY_DIR = OUTPUT_DIR / "Summary"

for directory in [
    OUTPUT_DIR,
    POSITIVE_DIR,
    ZERO_BURN_DIR,
    SUMMARY_DIR
]:

    directory.mkdir(
        parents=True,
        exist_ok=True
    )


PATCH_SIZE = 64

SCALE = 500

NODATA = -9999.0

PIXEL_AREA_KM2 = (SCALE / 1000) ** 2

# Visualize all positive samples.

VISUALIZE_ALL_POSITIVE = True

# Visualize representative zero-burn samples.

ZERO_BURN_WITH_VIIRS = 5

ZERO_BURN_WITHOUT_VIIRS = 5

# Exploratory distances, not final rejection criteria.

DISTANCE_THRESHOLDS_KM = [1, 2, 3, 5, 10]

BOUNDARY_WIDTH = 2

FIGURE_DPI = 150

RANDOM_SEED = 42


# ==========================================================
# STEP 2: FEATURE DEFINITIONS
# ==========================================================

DYNAMIC_FEATURES = [
    "active_fire_mask",
    "fire_radiative_power",
    "temperature_c",
    "maximum_temperature_c",
    "wind_u",
    "wind_v",
    "wind_speed",
    "relative_humidity",
    "vapour_pressure_deficit",
    "precipitation_mm",
    "precipitation_7day_mm",
    "soil_moisture",
    "NDVI",
    "NDMI",
    "NBR"
]

STATIC_FEATURES = [
    "elevation",
    "slope",
    "aspect_sin",
    "aspect_cos",
    "landcover"
]

TARGET_FEATURES = [
    "newly_burned",
    "target_valid",
    "burn_uncertainty",
    "previously_burned"
]


# ==========================================================
# STEP 3: VERIFY INPUT FILES
# ==========================================================

print("\n" + "=" * 75)

print("AGNICAST - SPATIAL VISUALIZATION AND ALIGNMENT DIAGNOSIS")

print("=" * 75)

for file in [
    DATASET_FILE,
    DETECTIONS_FILE,
    QUALITY_FILE
]:

    if not file.exists():

        raise FileNotFoundError(
            f"Required file not found: {file}"
        )

    print(f"Found: {file.name}")


# ==========================================================
# STEP 4: LOAD QUALITY REPORT
# ==========================================================

quality_df = pd.read_csv(
    QUALITY_FILE
)

quality_df = quality_df.drop_duplicates(
    subset="event_id",
    keep="last"
)

quality_df["event_id"] = (
    quality_df["event_id"].astype(str)
)

quality_lookup = (

    quality_df

    .set_index("event_id")

    .to_dict("index")

)

positive_df = quality_df[

    quality_df["positive_pixels"] > 0

].copy()

positive_df = positive_df.sort_values(

    "positive_pixels",

    ascending=False

)

zero_df = quality_df[

    quality_df["positive_pixels"] == 0

].copy()

print("\nStored events:", len(quality_df))

print("Positive candidates:", len(positive_df))

print("Zero-burn candidates:", len(zero_df))


# ==========================================================
# STEP 5: SELECT EVENTS FOR VISUALIZATION
# ==========================================================

def parse_boolean(value):

    if pd.isna(value):

        return None

    value = str(value).strip().lower()

    if value in ["true", "1", "1.0", "yes"]:

        return True

    if value in ["false", "0", "0.0", "no"]:

        return False

    return None


zero_df["viirs_status"] = (

    zero_df["target_viirs_observed"]

    .map(parse_boolean)

)

zero_with_viirs = zero_df[

    zero_df["viirs_status"] == True

]

zero_without_viirs = zero_df[

    zero_df["viirs_status"] == False

]


def sample_rows(dataframe, count):

    if dataframe.empty:

        return dataframe.copy()

    return dataframe.sample(

        n=min(count, len(dataframe)),

        random_state=RANDOM_SEED

    )


selected_zero_with = sample_rows(

    zero_with_viirs,

    ZERO_BURN_WITH_VIIRS

)

selected_zero_without = sample_rows(

    zero_without_viirs,

    ZERO_BURN_WITHOUT_VIIRS

)

selected_positive = (

    positive_df

    if VISUALIZE_ALL_POSITIVE

    else positive_df.head(5)

)

selected_df = pd.concat([

    selected_positive,

    selected_zero_with,

    selected_zero_without

]).drop_duplicates(

    subset="event_id"

)

visualization_ids = set(

    selected_df["event_id"]

)

print("\nEvents selected for visualization:")

print("Positive:", len(selected_positive))

print("Zero burn with VIIRS:", len(selected_zero_with))

print("Zero burn without VIIRS:", len(selected_zero_without))

print("Total:", len(visualization_ids))


# ==========================================================
# STEP 6: LOAD ORIGINAL VIIRS DETECTIONS
# ==========================================================

print("\nLoading original VIIRS event detections...")

detections = pd.read_parquet(

    DETECTIONS_FILE,

    columns=[

        "event_id",

        "latitude",

        "longitude",

        "datetime_utc",

        "frp"

    ]

)

detections["event_id"] = (

    detections["event_id"].astype(str)

)

detections["datetime_utc"] = pd.to_datetime(

    detections["datetime_utc"],

    utc=True

)

detections["date"] = (

    detections["datetime_utc"].dt.floor("D")

)

# Keep all pilot events for alignment validation.

detections = detections[

    detections["event_id"].isin(

        quality_df["event_id"]

    )

].copy()

event_detection_lookup = {

    event_id: group.copy()

    for event_id, group

    in detections.groupby("event_id")

}

print("Pilot VIIRS detections:", len(detections))


# ==========================================================
# STEP 7: UTILITY FUNCTIONS
# ==========================================================

def valid_mask(array):

    return (

        np.isfinite(array)

        & (array != NODATA)

    )


def clean_array(array):

    array = np.asarray(

        array,

        dtype=np.float32

    ).copy()

    array[~valid_mask(array)] = np.nan

    return array


def decode_dates(values):

    result = []

    for value in values:

        if isinstance(value, (bytes, np.bytes_)):

            value = value.decode("utf-8")

        result.append(

            pd.to_datetime(value, utc=True)

        )

    return result


def read_json_attribute(group, names):

    for name in names:

        if name not in group.attrs:

            continue

        value = group.attrs[name]

        if isinstance(value, bytes):

            value = value.decode("utf-8")

        if isinstance(value, str):

            return json.loads(value)

    return None


def safe_mean(values):

    values = np.asarray(values)

    values = values[np.isfinite(values)]

    if values.size == 0:

        return np.nan

    return float(values.mean())


def safe_max(values):

    values = np.asarray(values)

    values = values[np.isfinite(values)]

    if values.size == 0:

        return np.nan

    return float(values.max())


# ==========================================================
# STEP 8: READ STORED SPATIAL GRID
# ==========================================================

def get_grid(group):

    grid = read_json_attribute(
        group,
        ["grid", "grid_json"]
    )

    if grid is None:
        raise ValueError("Stored grid metadata not found.")

    affine = grid.get("affineTransform")

    if affine is None:
        raise ValueError("affineTransform missing from grid.")

    scale_x = float(affine["scaleX"])
    scale_y = float(affine["scaleY"])

    xmin = float(affine["translateX"])
    ymax = float(affine["translateY"])

    shear_x = float(affine.get("shearX", 0))
    shear_y = float(affine.get("shearY", 0))

    if abs(shear_x) > 1e-8 or abs(shear_y) > 1e-8:
        raise ValueError("Unexpected rotated or sheared grid.")

    if not (
        np.isclose(scale_x, SCALE)
        and np.isclose(scale_y, -SCALE)
    ):
        raise ValueError(
            f"Unexpected grid scale: {scale_x}, {scale_y}"
        )

    dimensions = grid.get("dimensions", {})

    width = int(
        dimensions.get("width", PATCH_SIZE)
    )

    height = int(
        dimensions.get("height", PATCH_SIZE)
    )

    if (width, height) != (PATCH_SIZE, PATCH_SIZE):
        raise ValueError("Unexpected grid dimensions.")

    xmax = xmin + width * scale_x
    ymin = ymax + height * scale_y

    # ------------------------------------------------------
    # Identify stored coordinate reference system
    # ------------------------------------------------------

    if grid.get("crsWkt"):

        projection = CRS.from_wkt(
            grid["crsWkt"]
        )

    elif grid.get("crsCode") == "SR-ORG:6974":

        projection = CRS.from_proj4(
            "+proj=sinu +lon_0=0 "
            "+R=6371007.181 +units=m +no_defs"
        )

    elif grid.get("crsCode"):

        projection = CRS.from_user_input(
            grid["crsCode"]
        )

    else:

        raise ValueError(
            "No coordinate system found in stored grid."
        )

    # ------------------------------------------------------
    # Select coordinate transformation convention
    # ------------------------------------------------------

    if grid.get("crsCode") == "SR-ORG:6974":

        transformer = Fwd()
        inverse = Inv()

    else:

        transformer = Transformer.from_crs(
            "EPSG:4326",
            projection,
            always_xy=True
        )

        inverse = Transformer.from_crs(
            projection,
            "EPSG:4326",
            always_xy=True
        )

    # ------------------------------------------------------
    # Return spatial grid information
    # ------------------------------------------------------

    return {
        "xmin": xmin,
        "xmax": xmax,
        "ymin": ymin,
        "ymax": ymax,
        "scale_x": scale_x,
        "scale_y": scale_y,
        "width": width,
        "height": height,
        "transformer": transformer,
        "inverse": inverse
    }

# ==========================================================
# STEP 9: INDEPENDENT VIIRS RASTERIZATION
# ==========================================================

def rasterize_original_detections(

    event_data,

    date,

    grid

):

    fire_mask = np.zeros(

        (PATCH_SIZE, PATCH_SIZE),

        dtype=np.uint8

    )

    frp_raster = np.zeros(

        (PATCH_SIZE, PATCH_SIZE),

        dtype=np.float32

    )

    empty_points = np.empty(

        (0, 2),

        dtype=float

    )

    if event_data is None or event_data.empty:

        return (

            fire_mask,

            frp_raster,

            empty_points,

            0,

            0

        )

    daily = event_data[

        event_data["date"] == date

    ]

    if daily.empty:

        return (

            fire_mask,

            frp_raster,

            empty_points,

            0,

            0

        )

    x, y = grid["transformer"].transform(

        daily["longitude"].to_numpy(),

        daily["latitude"].to_numpy()

    )

    x = np.asarray(x)

    y = np.asarray(y)

    col_float = (

        (x - grid["xmin"])

        / grid["scale_x"]

    )

    row_float = (

        (y - grid["ymax"])

        / grid["scale_y"]

    )

    inside = (

        np.isfinite(col_float)

        & np.isfinite(row_float)

        & (col_float >= 0)

        & (col_float < PATCH_SIZE)

        & (row_float >= 0)

        & (row_float < PATCH_SIZE)

    )

    cols = np.floor(

        col_float[inside]

    ).astype(int)

    rows = np.floor(

        row_float[inside]

    ).astype(int)

    fire_mask[rows, cols] = 1

    frp_values = daily["frp"].to_numpy(

        dtype=np.float32

    )[inside]

    frp_values = np.where(

        np.isfinite(frp_values),

        frp_values,

        0

    )

    np.maximum.at(

        frp_raster,

        (rows, cols),

        frp_values

    )

    # Matplotlib pixel centers are integer coordinates.
    # Subtract 0.5 from continuous pixel coordinates.

    points = np.column_stack([

        col_float[inside] - 0.5,

        row_float[inside] - 0.5

    ])

    return (

        fire_mask,

        frp_raster,

        points,

        len(daily),

        int(inside.sum())

    )


# ==========================================================
# STEP 10: RASTER ALIGNMENT METRICS
# ==========================================================

def compare_masks(stored, reconstructed):

    stored = stored == 1

    reconstructed = reconstructed == 1

    intersection = int(

        (stored & reconstructed).sum()

    )

    union = int(

        (stored | reconstructed).sum()

    )

    mismatch = int(

        (stored != reconstructed).sum()

    )

    iou = (

        intersection / union

        if union > 0

        else np.nan

    )

    return {

        "stored_fire_pixels": int(stored.sum()),

        "reconstructed_fire_pixels": int(

            reconstructed.sum()

        ),

        "intersection_pixels": intersection,

        "union_pixels": union,

        "mismatched_pixels": mismatch,

        "iou": iou,

        "exact_match": mismatch == 0

    }


# ==========================================================
# STEP 11: TARGET DISTANCE ANALYSIS
# ==========================================================

def analyze_target_distances(

    historical_fire,

    positive_target

):

    result = {}

    if not historical_fire.any():

        distance_map = np.full(

            historical_fire.shape,

            np.nan

        )

    else:

        distance_map = (

            distance_transform_edt(

                ~historical_fire

            )

            * SCALE / 1000

        )

    positive_distances = distance_map[

        positive_target

    ]

    positive_distances = positive_distances[

        np.isfinite(positive_distances)

    ]

    result["positive_pixels"] = int(

        positive_target.sum()

    )

    result["mean_distance_km"] = safe_mean(

        positive_distances

    )

    result["maximum_distance_km"] = safe_max(

        positive_distances

    )

    result["minimum_distance_km"] = (

        float(positive_distances.min())

        if positive_distances.size > 0

        else np.nan

    )

    for threshold in DISTANCE_THRESHOLDS_KM:

        count = int(

            (positive_distances <= threshold).sum()

        )

        result[f"within_{threshold}km_pixels"] = count

        result[f"within_{threshold}km_area_km2"] = (

            count * PIXEL_AREA_KM2

        )

        result[f"within_{threshold}km_pct"] = (

            100 * count / positive_distances.size

            if positive_distances.size > 0

            else np.nan

        )

    return distance_map, result


# ==========================================================
# STEP 12: CONNECTED BURN COMPONENT ANALYSIS
# ==========================================================

def analyze_components(

    event_id,

    positive_target,

    distance_map,

    target_day_fire

):

    structure = np.ones(

        (3, 3),

        dtype=np.uint8

    )

    components, component_count = label(

        positive_target,

        structure=structure

    )

    component_reports = []

    if target_day_fire.any():

        target_viirs_distance = (

            distance_transform_edt(

                ~target_day_fire

            )

            * SCALE / 1000

        )

    else:

        target_viirs_distance = np.full(

            positive_target.shape,

            np.nan

        )

    for component_id in range(

        1,

        component_count + 1

    ):

        component_mask = (

            components == component_id

        )

        coords = np.argwhere(

            component_mask

        )

        distances = distance_map[

            component_mask

        ]

        finite_distances = distances[

            np.isfinite(distances)

        ]

        target_distances = target_viirs_distance[

            component_mask

        ]

        target_distances = target_distances[

            np.isfinite(target_distances)

        ]

        pixels = int(

            component_mask.sum()

        )

        boundary_contact = bool(

            component_mask[:BOUNDARY_WIDTH].any()

            or component_mask[-BOUNDARY_WIDTH:].any()

            or component_mask[:, :BOUNDARY_WIDTH].any()

            or component_mask[:, -BOUNDARY_WIDTH:].any()

        )

        component_reports.append({

            "event_id": event_id,

            "component_id": component_id,

            "pixels": pixels,

            "area_km2": pixels * PIXEL_AREA_KM2,

            "centroid_row": float(

                coords[:, 0].mean()

            ),

            "centroid_col": float(

                coords[:, 1].mean()

            ),

            "minimum_history_distance_km": (

                float(finite_distances.min())

                if finite_distances.size > 0

                else np.nan

            ),

            "mean_history_distance_km": safe_mean(

                finite_distances

            ),

            "minimum_target_viirs_distance_km": (

                float(target_distances.min())

                if target_distances.size > 0

                else np.nan

            ),

            "overlapping_target_viirs_pixels": int(

                (

                    component_mask

                    & target_day_fire

                ).sum()

            ),

            "boundary_contact": boundary_contact

        })

    return (

        components,

        component_count,

        component_reports

    )


# ==========================================================
# STEP 13: PLOTTING UTILITIES
# ==========================================================

def configure_axis(ax, title):

    ax.set_title(

        title,

        fontsize=10,

        fontweight="bold"

    )

    ticks = [0, 16, 32, 48, 63]

    labels = ["0", "8", "16", "24", "31.5"]

    ax.set_xticks(ticks)

    ax.set_xticklabels(

        labels,

        fontsize=7

    )

    ax.set_yticks(ticks)

    ax.set_yticklabels(

        labels,

        fontsize=7

    )

    ax.set_xlabel(

        "Grid east distance (km)",

        fontsize=7

    )

    ax.set_ylabel(

        "Grid south distance (km)",

        fontsize=7

    )

    ax.set_xlim(-0.5, PATCH_SIZE - 0.5)

    ax.set_ylim(PATCH_SIZE - 0.5, -0.5)

    ax.set_aspect("equal")


def plot_continuous(

    fig,

    ax,

    array,

    title,

    cmap,

    unit="",

    vmin=None,

    vmax=None

):

    array = clean_array(array)

    color_map = plt.get_cmap(cmap).copy()

    color_map.set_bad("#bdbdbd")

    image = ax.imshow(

        array,

        cmap=color_map,

        origin="upper",

        interpolation="nearest",

        vmin=vmin,

        vmax=vmax

    )

    configure_axis(ax, title)

    colorbar = fig.colorbar(

        image,

        ax=ax,

        fraction=0.046,

        pad=0.03

    )

    colorbar.ax.tick_params(

        labelsize=7

    )

    if unit:

        colorbar.set_label(

            unit,

            fontsize=7

        )


def scatter_mask(

    ax,

    mask,

    color,

    marker="o",

    size=12,

    alpha=1.0

):

    rows, cols = np.where(mask)

    ax.scatter(

        cols,

        rows,

        c=color,

        marker=marker,

        s=size,

        alpha=alpha,

        linewidths=0

    )


def add_north_arrow(ax):

    # This is grid north, not necessarily true north.

    ax.annotate(

        "Grid N",

        xy=(0.92, 0.94),

        xytext=(0.92, 0.78),

        xycoords="axes fraction",

        textcoords="axes fraction",

        ha="center",

        fontsize=7,

        arrowprops={

            "arrowstyle": "->",

            "color": "black",

            "lw": 1.3

        }

    )


# ==========================================================
# STEP 14: MAIN EVENT VISUALIZATION
# ==========================================================

def visualize_event(

    event_id,

    dynamic,

    static,

    target,

    dates,

    target_date,

    original_points,

    target_day_points,

    distance_map,

    components,

    component_count,

    alignment_iou,

    target_viirs_count

):

    fire_history = dynamic[:, 0] == 1

    historical_fire = fire_history.any(

        axis=0

    )

    latest_fire = fire_history[-1]

    valid_target = target[1] == 1

    positive_target = (

        (target[0] == 1)

        & valid_target

    )

    previous_burn = (

        (target[3] == 1)

        & valid_mask(target[3])

    )

    positive_count = int(

        positive_target.sum()

    )

    area = positive_count * PIXEL_AREA_KM2

    ndvi = clean_array(dynamic[-1, 12])

    ndmi = clean_array(dynamic[-1, 13])

    elevation = clean_array(static[0])

    uncertainty = clean_array(target[2])

    uncertainty[~positive_target] = np.nan

    fig, axes = plt.subplots(

        4,

        4,

        figsize=(22, 21),

        constrained_layout=True

    )

    axes = axes.ravel()

    fig.suptitle(

        f"AGNICAST | {event_id}\n"

        f"Input: {dates[0].date()} to {dates[-1].date()} | "

        f"Target: {target_date.date()}\n"

        f"Recorded new burn: {positive_count} pixels "

        f"({area:.2f} km²) | "

        f"VIIRS raster IoU: {alignment_iou:.4f}",

        fontsize=17,

        fontweight="bold"

    )


    # ------------------------------------------------------
    # PANEL 1-3: DAILY FIRE HISTORY
    # ------------------------------------------------------

    fire_colors = ListedColormap([

        "#f5f5f5",

        "#e53935"

    ])

    for day_index in range(3):

        ax = axes[day_index]

        ax.imshow(

            fire_history[day_index],

            cmap=fire_colors,

            vmin=0,

            vmax=1,

            origin="upper",

            interpolation="nearest"

        )

        points = original_points[day_index]

        if len(points) > 0:

            ax.scatter(

                points[:, 0],

                points[:, 1],

                s=22,

                facecolors="none",

                edgecolors="#1565c0",

                linewidths=0.8

            )

        configure_axis(

            ax,

            f"Day {day_index + 1}: "

            f"{dates[day_index].date()}\n"

            f"{fire_history[day_index].sum()} fire pixels"

        )

        add_north_arrow(ax)


    # ------------------------------------------------------
    # PANEL 4: COMBINED FIRE HISTORY
    # ------------------------------------------------------

    fire_frequency = fire_history.sum(

        axis=0

    )

    plot_continuous(

        fig,

        axes[3],

        fire_frequency,

        "Three-day fire frequency",

        "YlOrRd",

        "Observed days",

        vmin=0,

        vmax=3

    )


    # ------------------------------------------------------
    # PANEL 5: PREVIOUSLY BURNED AREA
    # ------------------------------------------------------

    previous_display = np.where(

        valid_mask(target[3]),

        previous_burn.astype(float),

        np.nan

    )

    plot_continuous(

        fig,

        axes[4],

        previous_display,

        "Previously burned area",

        "Greys",

        vmin=0,

        vmax=1

    )


    # ------------------------------------------------------
    # PANEL 6: NEWLY BURNED TARGET
    # ------------------------------------------------------

    target_display = np.where(

        valid_target,

        positive_target.astype(float),

        np.nan

    )

    plot_continuous(

        fig,

        axes[5],

        target_display,

        f"Next-day recorded burn\n"

        f"{positive_count} pixels | {area:.2f} km²",

        "Reds",

        vmin=0,

        vmax=1

    )


    # ------------------------------------------------------
    # PANEL 7: HISTORICAL FIRE AND TARGET OVERLAY
    # ------------------------------------------------------

    ax = axes[6]

    ax.imshow(

        ndvi,

        cmap="Greys",

        vmin=-0.2,

        vmax=1,

        alpha=0.45,

        origin="upper"

    )

    scatter_mask(

        ax,

        previous_burn,

        "#757575",

        marker="s",

        size=8,

        alpha=0.5

    )

    scatter_mask(

        ax,

        historical_fire,

        "#1565c0",

        size=20

    )

    scatter_mask(

        ax,

        positive_target,

        "#e53935",

        marker="s",

        size=15

    )

    configure_axis(

        ax,

        "Historical fire vs. new burn"

    )

    ax.legend(

        handles=[

            Patch(

                color="#1565c0",

                label="Historical VIIRS"

            ),

            Patch(

                color="#e53935",

                label="New burn"

            ),

            Patch(

                color="#757575",

                label="Previous burn"

            )

        ],

        fontsize=7,

        loc="upper right"

    )


    # ------------------------------------------------------
    # PANEL 8: TARGET-DAY VIIRS COMPARISON
    # ------------------------------------------------------

    ax = axes[7]

    ax.imshow(

        positive_target,

        cmap=fire_colors,

        vmin=0,

        vmax=1,

        origin="upper"

    )

    if len(target_day_points) > 0:

        ax.scatter(

            target_day_points[:, 0],

            target_day_points[:, 1],

            s=28,

            facecolors="none",

            edgecolors="#1565c0",

            linewidths=1.0

        )

    configure_axis(

        ax,

        f"Target-day VIIRS comparison\n"

        f"{target_viirs_count} event detections"

    )

    ax.legend(

        handles=[

            Patch(

                color="#e53935",

                label="Recorded new burn"

            ),

            Line2D(

                [0],

                [0],

                marker="o",

                color="#1565c0",

                markerfacecolor="none",

                linestyle="none",

                label="Target-day VIIRS"

            )

        ],

        fontsize=7,

        loc="upper right"

    )


    # ------------------------------------------------------
    # PANEL 9: WIND VECTOR MAP
    # ------------------------------------------------------

    ax = axes[8]

    wind_u = clean_array(dynamic[-1, 4])

    wind_v = clean_array(dynamic[-1, 5])

    wind_speed = clean_array(dynamic[-1, 6])

    image = ax.imshow(

        wind_speed,

        cmap="viridis",

        origin="upper"

    )

    step = 6

    rows, cols = np.mgrid[

        0:PATCH_SIZE:step,

        0:PATCH_SIZE:step

    ]

    u = wind_u[::step, ::step]

    v = wind_v[::step, ::step]

    # Approximate east/north vectors on the projected grid.
    # Row coordinates increase southward.

    ax.quiver(

        cols,

        rows,

        u,

        -v,

        color="white",

        angles="xy",

        scale_units="xy",

        scale=0.8,

        width=0.004

    )

    scatter_mask(

        ax,

        latest_fire,

        "#ff9800",

        size=20

    )

    configure_axis(

        ax,

        "Day 3 wind speed and vectors"

    )

    colorbar = fig.colorbar(

        image,

        ax=ax,

        fraction=0.046,

        pad=0.03

    )

    colorbar.set_label(

        "m/s",

        fontsize=7

    )


    # ------------------------------------------------------
    # PANEL 10: NDVI
    # ------------------------------------------------------

    plot_continuous(

        fig,

        axes[9],

        ndvi,

        "Day 3 NDVI",

        "RdYlGn",

        vmin=-1,

        vmax=1

    )


    # ------------------------------------------------------
    # PANEL 11: NDMI
    # ------------------------------------------------------

    plot_continuous(

        fig,

        axes[10],

        ndmi,

        "Day 3 NDMI",

        "BrBG",

        vmin=-1,

        vmax=1

    )


    # ------------------------------------------------------
    # PANEL 12: NBR
    # ------------------------------------------------------

    plot_continuous(

        fig,

        axes[11],

        dynamic[-1, 14],

        "Day 3 NBR",

        "RdYlGn",

        vmin=-1,

        vmax=1

    )


    # ------------------------------------------------------
    # PANEL 13: ELEVATION
    # ------------------------------------------------------

    plot_continuous(

        fig,

        axes[12],

        elevation,

        "Elevation",

        "terrain",

        "metres"

    )


    # ------------------------------------------------------
    # PANEL 14: DISTANCE FROM HISTORICAL FIRE
    # ------------------------------------------------------

    plot_continuous(

        fig,

        axes[13],

        distance_map,

        "Distance from historical fire",

        "magma",

        "km"

    )

    scatter_mask(

        axes[13],

        historical_fire,

        "#00ffff",

        size=15

    )

    scatter_mask(

        axes[13],

        positive_target,

        "#ffffff",

        marker="s",

        size=12

    )


    # ------------------------------------------------------
    # PANEL 15: BURN UNCERTAINTY
    # ------------------------------------------------------

    plot_continuous(

        fig,

        axes[14],

        uncertainty,

        "Positive burn-date uncertainty",

        "YlOrRd",

        "days",

        vmin=0,

        vmax=3

    )


    # ------------------------------------------------------
    # PANEL 16: TARGET VALIDITY AND BURN COMPONENTS
    # ------------------------------------------------------

    ax = axes[15]

    ax.imshow(

        valid_target,

        cmap=ListedColormap([

            "#9e9e9e",

            "#e8f5e9"

        ]),

        vmin=0,

        vmax=1,

        origin="upper"

    )

    if component_count > 0:

        component_display = np.ma.masked_where(

            components == 0,

            components

        )

        ax.imshow(

            component_display,

            cmap="tab20",

            origin="upper",

            interpolation="nearest"

        )

        # Annotate the largest components only.

        component_sizes = np.bincount(

            components.ravel()

        )

        component_ids = np.argsort(

            component_sizes[1:]

        )[::-1][:10] + 1

        for component_id in component_ids:

            coords = np.argwhere(

                components == component_id

            )

            if coords.size == 0:

                continue

            row, col = coords.mean(axis=0)

            ax.text(

                col,

                row,

                str(component_id),

                fontsize=7,

                ha="center",

                va="center",

                color="black",

                bbox={

                    "facecolor": "white",

                    "alpha": 0.7,

                    "edgecolor": "none"

                }

            )

    configure_axis(

        ax,

        f"Target validity and components\n"

        f"{component_count} connected burn regions"

    )

    output_folder = (

        POSITIVE_DIR

        if positive_count > 0

        else ZERO_BURN_DIR

    )

    output_file = (

        output_folder

        / f"{event_id}_Spatial_Diagnostics.png"

    )

    fig.savefig(

        output_file,

        dpi=FIGURE_DPI,

        bbox_inches="tight"

    )

    plt.close(fig)

    return output_file


# ==========================================================
# STEP 15: INITIALIZE DIAGNOSTIC REPORTS
# ==========================================================

alignment_reports = []

event_reports = []

component_reports = []

error_reports = []

generated_images = []

total_positive_pixels = 0

distance_totals = {

    threshold: 0

    for threshold in DISTANCE_THRESHOLDS_KM

}


# ==========================================================
# STEP 16: PROCESS ALL PILOT EVENTS
# ==========================================================

print("\nStarting spatial diagnosis...")

with h5py.File(

    DATASET_FILE,

    "r"

) as hdf:

    events_group = hdf["events"]

    event_ids = sorted([

        event_id

        for event_id in events_group.keys()

        if not event_id.startswith("_tmp")

    ])

    for event_id in tqdm(

        event_ids,

        desc="Diagnosing pilot events"

    ):

        try:

            group = events_group[event_id]

            dynamic = group["dynamic"][:]

            static = group["static"][:]

            target = group["target"][:]

            dates = decode_dates(

                group["input_dates"][:]

            )

            target_date = (

                dates[-1]

                + pd.Timedelta(days=1)

            )

            grid = get_grid(group)

            event_data = event_detection_lookup.get(

                event_id

            )

            if event_data is None:

                raise ValueError(

                    "Original VIIRS event detections missing."

                )

            stored_history = dynamic[:, 0] == 1

            original_points = []

            reconstructed_history = []

            daily_ious = []

            daily_exact_matches = []

            total_original_detections = 0

            total_inside_detections = 0

            # ----------------------------------------------
            # 16.1 Compare original and stored VIIRS
            # ----------------------------------------------

            for day_index, date in enumerate(dates):

                (

                    reconstructed,

                    reconstructed_frp,

                    points,

                    detection_count,

                    inside_count

                ) = rasterize_original_detections(

                    event_data,

                    date,

                    grid

                )

                original_points.append(points)

                reconstructed_history.append(

                    reconstructed == 1

                )

                comparison = compare_masks(

                    stored_history[day_index],

                    reconstructed

                )

                frp_difference = np.abs(

                    dynamic[day_index, 1]

                    - reconstructed_frp

                )

                frp_max_difference = float(

                    frp_difference.max()

                )

                daily_ious.append(

                    comparison["iou"]

                )

                daily_exact_matches.append(

                    comparison["exact_match"]

                )

                total_original_detections += (

                    detection_count

                )

                total_inside_detections += (

                    inside_count

                )

                alignment_reports.append({

                    "event_id": event_id,

                    "input_day": day_index + 1,

                    "date": str(date.date()),

                    "original_detections": detection_count,

                    "inside_patch_detections": inside_count,

                    "outside_patch_detections": (

                        detection_count - inside_count

                    ),

                    "frp_max_absolute_difference": (

                        frp_max_difference

                    ),

                    **comparison

                })

            reconstructed_history = np.stack(

                reconstructed_history

            )

            mean_alignment_iou = safe_mean(

                daily_ious

            )

            exact_alignment = all(

                daily_exact_matches

            )


            # ----------------------------------------------
            # 16.2 Target-day VIIRS
            # ----------------------------------------------

            (

                target_day_fire,

                _,

                target_day_points,

                target_viirs_count,

                target_viirs_inside

            ) = rasterize_original_detections(

                event_data,

                target_date,

                grid

            )

            target_day_fire = target_day_fire == 1


            # ----------------------------------------------
            # 16.3 Calculate target distances
            # ----------------------------------------------

            historical_fire = stored_history.any(

                axis=0

            )

            reconstructed_union = (

                reconstructed_history.any(axis=0)

            )

            valid_target = target[1] == 1

            positive_target = (

                (target[0] == 1)

                & valid_target

            )

            distance_map, distance_result = (

                analyze_target_distances(

                    historical_fire,

                    positive_target

                )

            )

            _, reconstructed_distance_result = (

                analyze_target_distances(

                    reconstructed_union,

                    positive_target

                )

            )


            # ----------------------------------------------
            # 16.4 Connected components
            # ----------------------------------------------

            (

                components,

                component_count,

                current_components

            ) = analyze_components(

                event_id,

                positive_target,

                distance_map,

                target_day_fire

            )

            component_reports.extend(

                current_components

            )


            # ----------------------------------------------
            # 16.5 Target-day VIIRS distances
            # ----------------------------------------------

            if (

                target_day_fire.any()

                and positive_target.any()

            ):

                target_day_distance_map = (

                    distance_transform_edt(

                        ~target_day_fire

                    )

                    * SCALE / 1000

                )

                mean_target_viirs_distance = (

                    safe_mean(

                        target_day_distance_map[

                            positive_target

                        ]

                    )

                )

            else:

                mean_target_viirs_distance = np.nan


            # ----------------------------------------------
            # 16.6 Save event diagnosis
            # ----------------------------------------------

            positive_count = int(

                positive_target.sum()

            )

            total_positive_pixels += positive_count

            for threshold in DISTANCE_THRESHOLDS_KM:

                distance_totals[threshold] += (

                    distance_result[

                        f"within_{threshold}km_pixels"

                    ]

                )

            event_reports.append({

                "event_id": event_id,

                "year": target_date.year,

                "target_date": str(

                    target_date.date()

                ),

                "mean_alignment_iou": (

                    mean_alignment_iou

                ),

                "exact_three_day_alignment": (

                    exact_alignment

                ),

                "original_input_detections": (

                    total_original_detections

                ),

                "inside_patch_input_detections": (

                    total_inside_detections

                ),

                "target_day_viirs_detections": (

                    target_viirs_count

                ),

                "target_day_viirs_inside_patch": (

                    target_viirs_inside

                ),

                "target_day_viirs_pixels": int(

                    target_day_fire.sum()

                ),

                "target_viirs_overlap_pixels": int(

                    (

                        target_day_fire

                        & positive_target

                    ).sum()

                ),

                "mean_target_day_viirs_distance_km": (

                    mean_target_viirs_distance

                ),

                "reconstructed_mean_distance_km": (

                    reconstructed_distance_result[

                        "mean_distance_km"

                    ]

                ),

                "connected_burn_components": (

                    component_count

                ),

                "new_burn_area_km2": (

                    positive_count

                    * PIXEL_AREA_KM2

                ),

                **distance_result

            })


            # ----------------------------------------------
            # 16.7 Generate selected visualizations
            # ----------------------------------------------

            if event_id in visualization_ids:

                try:

                    image_path = visualize_event(

                        event_id,

                        dynamic,

                        static,

                        target,

                        dates,

                        target_date,

                        original_points,

                        target_day_points,

                        distance_map,

                        components,

                        component_count,

                        mean_alignment_iou,

                        target_viirs_count

                    )

                    generated_images.append(

                        str(image_path)

                    )

                except Exception as plot_error:

                    plt.close("all")

                    error_reports.append({

                        "event_id": event_id,

                        "stage": "Visualization",

                        "error": str(plot_error)

                    })

        except Exception as error:

            error_reports.append({

                "event_id": event_id,

                "stage": "Spatial_Diagnosis",

                "error": str(error)

            })

            tqdm.write(

                f"{event_id}: FAILED - {error}"

            )


# ==========================================================
# STEP 17: CREATE REPORT DATAFRAMES
# ==========================================================

alignment_df = pd.DataFrame(

    alignment_reports

)

event_df = pd.DataFrame(

    event_reports

)

component_df = pd.DataFrame(

    component_reports

)

error_df = pd.DataFrame(

    error_reports,

    columns=[

        "event_id",

        "stage",

        "error"

    ]

)

error_df.to_csv(

    SUMMARY_DIR / "Spatial_Diagnostic_Errors.csv",

    index=False

)

if event_df.empty:

    raise RuntimeError(

        "No events completed spatial diagnosis. "

        "Check Spatial_Diagnostic_Errors.csv."

    )

positive_diagnostic_df = event_df[

    event_df["positive_pixels"] > 0

].copy()

positive_diagnostic_df = (

    positive_diagnostic_df.sort_values(

        "positive_pixels",

        ascending=False

    )

)


# ==========================================================
# STEP 18: DISTANCE THRESHOLD SENSITIVITY
# ==========================================================

distance_summary = []

for threshold in DISTANCE_THRESHOLDS_KM:

    retained_pixels = distance_totals[threshold]

    retained_pct = (

        100 * retained_pixels / total_positive_pixels

        if total_positive_pixels > 0

        else np.nan

    )

    distance_summary.append({

        "distance_threshold_km": threshold,

        "positive_pixels_within_distance": (

            retained_pixels

        ),

        "area_within_distance_km2": (

            retained_pixels

            * PIXEL_AREA_KM2

        ),

        "positive_pixel_percentage": (

            retained_pct

        ),

        "positive_pixels_beyond_distance": (

            total_positive_pixels

            - retained_pixels

        )

    })

distance_df = pd.DataFrame(

    distance_summary

)


# ==========================================================
# STEP 19: SAVE DIAGNOSTIC REPORTS
# ==========================================================

alignment_df.to_csv(

    SUMMARY_DIR / "VIIRS_Raster_Alignment.csv",

    index=False

)

event_df.to_csv(

    SUMMARY_DIR / "Event_Spatial_Diagnostics.csv",

    index=False

)

positive_diagnostic_df.to_csv(

    SUMMARY_DIR / "Positive_Event_Diagnostics.csv",

    index=False

)

component_df.to_csv(

    SUMMARY_DIR / "Burn_Component_Diagnostics.csv",

    index=False

)

distance_df.to_csv(

    SUMMARY_DIR / "Distance_Threshold_Sensitivity.csv",

    index=False

)

pd.DataFrame({

    "image_path": generated_images

}).to_csv(

    SUMMARY_DIR / "Generated_Visualizations.csv",

    index=False

)


# ==========================================================
# STEP 20: GLOBAL SUMMARY VISUALIZATIONS
# ==========================================================

# ----------------------------------------------------------
# 20.1 Distance threshold sensitivity
# ----------------------------------------------------------

fig, ax = plt.subplots(

    figsize=(9, 6)

)

ax.bar(

    distance_df["distance_threshold_km"].astype(str),

    distance_df["positive_pixel_percentage"],

    color="#d95f02"

)

ax.set_xlabel(

    "Distance from historical VIIRS fire (km)"

)

ax.set_ylabel(

    "Recorded positive pixels within distance (%)"

)

ax.set_title(

    "AgniCast: Target Distance Sensitivity"

)

ax.set_ylim(0, 105)

ax.grid(

    axis="y",

    alpha=0.25

)

for index, value in enumerate(

    distance_df["positive_pixel_percentage"]

):

    if np.isfinite(value):

        ax.text(

            index,

            value + 1,

            f"{value:.1f}%",

            ha="center"

        )

fig.tight_layout()

fig.savefig(

    SUMMARY_DIR / "Distance_Threshold_Sensitivity.png",

    dpi=FIGURE_DPI

)

plt.close(fig)


# ----------------------------------------------------------
# 20.2 Positive event mean distances
# ----------------------------------------------------------

if not positive_diagnostic_df.empty:

    plot_df = positive_diagnostic_df.sort_values(

        "mean_distance_km"

    )

    fig, ax = plt.subplots(

        figsize=(11, 10)

    )

    ax.barh(

        plot_df["event_id"],

        plot_df["mean_distance_km"],

        color="#d95f02"

    )

    ax.axvline(

        5,

        color="black",

        linestyle="--",

        label="Exploratory 5 km threshold"

    )

    ax.set_xlabel(

        "Mean nearest historical fire distance (km)"

    )

    ax.set_title(

        "AgniCast: Positive Event Spatial Association"

    )

    ax.legend()

    ax.grid(

        axis="x",

        alpha=0.25

    )

    fig.tight_layout()

    fig.savefig(

        SUMMARY_DIR / "Positive_Event_Distances.png",

        dpi=FIGURE_DPI

    )

    plt.close(fig)


# ----------------------------------------------------------
# 20.3 VIIRS alignment distribution
# ----------------------------------------------------------

fig, ax = plt.subplots(

    figsize=(9, 6)

)

alignment_values = event_df[

    "mean_alignment_iou"

].dropna()

ax.hist(

    alignment_values,

    bins=np.linspace(0, 1, 21),

    color="#1565c0",

    edgecolor="white"

)

ax.set_xlabel(

    "Mean daily VIIRS raster IoU"

)

ax.set_ylabel(

    "Number of events"

)

ax.set_title(

    "AgniCast: VIIRS Rasterization Alignment"

)

ax.set_xlim(0, 1.02)

fig.tight_layout()

fig.savefig(

    SUMMARY_DIR / "VIIRS_Alignment_Distribution.png",

    dpi=FIGURE_DPI

)

plt.close(fig)


# ==========================================================
# STEP 21: FINAL DIAGNOSTIC SUMMARY
# ==========================================================

exact_events = int(

    event_df["exact_three_day_alignment"].sum()

)

mean_iou = float(

    event_df["mean_alignment_iou"].mean()

)

positive_events = len(

    positive_diagnostic_df

)

target_viirs_positive_events = int(

    (

        positive_diagnostic_df[

            "target_day_viirs_detections"

        ] > 0

    ).sum()

)

total_components = len(

    component_df

)

elapsed = time.time() - START_TIME

print("\n" + "=" * 75)

print("FINAL SPATIAL DIAGNOSTIC SUMMARY")

print("=" * 75)


print("\n========== DATASET PROCESSING ==========")

print("Stored pilot events:", len(event_ids))

print("Diagnosed events:", len(event_df))

print("Positive events:", positive_events)

print("Generated event visualizations:", len(generated_images))

print("Errors:", len(error_df))


print("\n========== VIIRS RASTER ALIGNMENT ==========")

print(

    "Exact three-day alignment events:",

    exact_events,

    "/",

    len(event_df)

)

print(

    "Mean daily raster IoU:",

    round(mean_iou, 6)

)

print(

    "Total mismatched raster pixels:",

    int(

        alignment_df["mismatched_pixels"].sum()

    )

)

print(

    "Total original input detections:",

    int(

        event_df["original_input_detections"].sum()

    )

)

print(

    "Total detections inside patch:",

    int(

        event_df[

            "inside_patch_input_detections"

        ].sum()

    )

)

print(

    "Maximum FRP raster difference:",

    round(

        alignment_df[

            "frp_max_absolute_difference"

        ].max(),

        6

    )

)


print("\n========== TARGET SPATIAL ASSOCIATION ==========")

print(

    "Total recorded positive pixels:",

    total_positive_pixels

)

print(

    "Total recorded burned area:",

    round(

        total_positive_pixels * PIXEL_AREA_KM2,

        4

    ),

    "km2"

)

print(

    "Mean historical fire distance:",

    round(

        positive_diagnostic_df[

            "mean_distance_km"

        ].mean(),

        4

    ),

    "km"

)

print(

    "Mean independently reconstructed fire distance:",

    round(

        positive_diagnostic_df[

            "reconstructed_mean_distance_km"

        ].mean(),

        4

    ),

    "km"

)

print(

    "Positive events with target-day VIIRS:",

    target_viirs_positive_events

)

print(

    "Mean distance to target-day VIIRS:",

    round(

        positive_diagnostic_df[

            "mean_target_day_viirs_distance_km"

        ].mean(),

        4

    ),

    "km"

)


print("\n========== DISTANCE THRESHOLD SENSITIVITY ==========")

print(

    distance_df.round(4).to_string(

        index=False

    )

)


print("\n========== CONNECTED BURN COMPONENTS ==========")

print(

    "Total connected burn components:",

    total_components

)

if not component_df.empty:

    print(

        "Largest component pixels:",

        int(component_df["pixels"].max())

    )

    print(

        "Components with historical fire within 2 km:",

        int(

            (

                component_df[

                    "minimum_history_distance_km"

                ] <= 2

            ).sum()

        )

    )

    print(

        "Components with historical fire within 5 km:",

        int(

            (

                component_df[

                    "minimum_history_distance_km"

                ] <= 5

            ).sum()

        )

    )

    print(

        "Components touching patch boundary:",

        int(

            component_df["boundary_contact"].sum()

        )

    )


print("\n========== POSITIVE EVENT DIAGNOSTICS ==========")

print(

    positive_diagnostic_df[[

        "event_id",

        "positive_pixels",

        "mean_alignment_iou",

        "mean_distance_km",

        "reconstructed_mean_distance_km",

        "mean_target_day_viirs_distance_km",

        "connected_burn_components"

    ]]

    .round(4)

    .to_string(index=False)

)


# ==========================================================
# STEP 22: SAVE FINAL JSON SUMMARY
# ==========================================================

final_summary = {

    "stored_events": len(event_ids),

    "diagnosed_events": len(event_df),

    "positive_events": positive_events,

    "generated_event_visualizations": len(

        generated_images

    ),

    "exact_alignment_events": exact_events,

    "mean_alignment_iou": (

        mean_iou

        if np.isfinite(mean_iou)

        else None

    ),

    "total_positive_pixels": total_positive_pixels,

    "total_recorded_area_km2": (

        total_positive_pixels

        * PIXEL_AREA_KM2

    ),

    "connected_burn_components": total_components,

    "errors": len(error_df),

    "execution_time_seconds": elapsed,

    "target_labels_modified": False,

    "cross_sensor_alignment_independently_verified": False,

    "scientific_target_validation_complete": False

}

with open(

    SUMMARY_DIR / "Final_Spatial_Diagnostic_Summary.json",

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        final_summary,

        file,

        indent=4

    )


# ==========================================================
# STEP 23: COMPLETION
# ==========================================================

print("\n" + "=" * 75)

print("SPATIAL DIAGNOSIS COMPLETED")

print("=" * 75)

print(

    "Execution time:",

    round(elapsed, 2),

    "seconds"

)

print("\nPositive event images:")

print(POSITIVE_DIR)

print("\nZero-burn event images:")

print(ZERO_BURN_DIR)

print("\nDiagnostic reports:")

print(SUMMARY_DIR)

print("\nOriginal HDF5 dataset was not modified.")

print(

    "\nNOTE: Matching VIIRS rasterization confirms "

    "consistency with the stored grid, but does not "

    "independently establish MODIS geolocation accuracy."

)

print(

    "Distance thresholds are exploratory. "

    "No target pixels have been removed."

)

print("=" * 75)