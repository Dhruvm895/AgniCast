# ==========================================================
# AGNICAST
# STEP 08: COMPREHENSIVE PILOT DATASET QUALITY VALIDATION
# ==========================================================

import json
import time
import warnings

from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from scipy.spatial import cKDTree
from tqdm import tqdm

warnings.filterwarnings("ignore", category=RuntimeWarning)

START_TIME = time.time()


# ==========================================================
# STEP 1: CONFIGURATION
# ==========================================================

BASE_DIR = Path.home() / "Desktop" / "AgniCast"

DATASET_DIR = BASE_DIR / "Model_Dataset"

DATASET_FILE = DATASET_DIR / "AgniCast_Pilot.h5"

METADATA_FILE = DATASET_DIR / "Dataset_Metadata.json"

PILOT_SUMMARY_FILE = (
    DATASET_DIR / "Pilot_Validation_Summary.csv"
)

OUTPUT_DIR = DATASET_DIR / "Quality_Validation"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PATCH_SIZE = 64

SCALE = 500

INPUT_DAYS = 3

NODATA = -9999.0

PIXEL_AREA_KM2 = (SCALE / 1000) ** 2

MIN_TARGET_COVERAGE = 0.70

MAX_BURN_UNCERTAINTY = 3

# Provisional screening thresholds.
# These are review flags, not automatic rejection rules.

MAX_FEATURE_MISSING = 0.30

MAX_SPATIAL_DISTANCE_KM = 5.0

BOUNDARY_WIDTH = 2

WIND_TOLERANCE = 0.05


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

EXPECTED_SHAPES = {
    "dynamic": (3, 15, 64, 64),
    "static": (5, 64, 64),
    "target": (4, 64, 64),
    "modis_fire_coverage": (3, 64, 64),
    "input_dates": (3,)
}

REQUIRED_DATASETS = list(EXPECTED_SHAPES.keys())


# ==========================================================
# STEP 3: PHYSICAL RANGE DEFINITIONS
# ==========================================================

# Broad screening ranges.
# Values outside these ranges require investigation.

PHYSICAL_RANGES = {
    "active_fire_mask": (0, 1),
    "fire_radiative_power": (0, 10000),

    "temperature_c": (-60, 65),
    "maximum_temperature_c": (-60, 70),

    "wind_u": (-100, 100),
    "wind_v": (-100, 100),
    "wind_speed": (0, 100),

    "relative_humidity": (0, 100),
    "vapour_pressure_deficit": (0, 20),

    "precipitation_mm": (0, 2000),
    "precipitation_7day_mm": (0, 5000),

    "soil_moisture": (0, 1),

    "NDVI": (-1, 1),
    "NDMI": (-1, 1),
    "NBR": (-1, 1),

    "elevation": (-500, 9000),
    "slope": (0, 90),

    "aspect_sin": (-1.001, 1.001),
    "aspect_cos": (-1.001, 1.001),

    "landcover": (1, 17)
}


# ==========================================================
# STEP 4: VERIFY INPUT FILES
# ==========================================================

print("\n" + "=" * 70)

print("AGNICAST - PILOT DATASET QUALITY VALIDATION")

print("=" * 70)

if not DATASET_FILE.exists():

    raise FileNotFoundError(
        f"Dataset not found: {DATASET_FILE}"
    )

print(f"\nDataset: {DATASET_FILE}")

print(
    f"Dataset size: "
    f"{DATASET_FILE.stat().st_size / (1024 ** 2):.2f} MB"
)

if METADATA_FILE.exists():

    with open(METADATA_FILE, "r", encoding="utf-8") as f:

        metadata = json.load(f)

    print("Metadata file loaded.")

    for key, expected in [
        ("dynamic_features", DYNAMIC_FEATURES),
        ("static_features", STATIC_FEATURES),
        ("target_features", TARGET_FEATURES)
    ]:

        actual = metadata.get(key)

        if actual is not None and actual != expected:

            raise ValueError(
                f"Metadata feature order mismatch: {key}"
            )

else:

    metadata = {}

    print(
        "WARNING: Metadata file missing. "
        "Using configured feature order."
    )


# ==========================================================
# STEP 5: LOAD EXTRACTION SUMMARY
# ==========================================================

if PILOT_SUMMARY_FILE.exists():

    pilot_summary = pd.read_csv(PILOT_SUMMARY_FILE)

    if "event_id" in pilot_summary.columns:

        pilot_summary = pilot_summary.drop_duplicates(
            subset="event_id",
            keep="last"
        )

        pilot_lookup = (
            pilot_summary
            .set_index("event_id")
            .to_dict("index")
        )

    else:

        pilot_lookup = {}

    print("Extraction summary loaded.")

else:

    pilot_lookup = {}

    print("WARNING: Extraction summary not found.")


# ==========================================================
# STEP 6: UTILITY FUNCTIONS
# ==========================================================

def valid_mask(array):

    return (
        np.isfinite(array)
        & (array != NODATA)
    )


def missing_percentage(array):

    return float(
        100 * (1 - valid_mask(array).mean())
    )


def decode_dates(values):

    dates = []

    for value in values:

        if isinstance(value, (bytes, np.bytes_)):

            value = value.decode("utf-8")

        dates.append(
            pd.to_datetime(value, utc=True)
        )

    return dates


def binary_check(array):

    mask = valid_mask(array)

    if not mask.any():

        return False

    return bool(
        np.isin(array[mask], [0, 1]).all()
    )


def safe_mean(values):

    values = np.asarray(values)

    if values.size == 0:

        return np.nan

    return float(np.mean(values))


def safe_max(values):

    values = np.asarray(values)

    if values.size == 0:

        return np.nan

    return float(np.max(values))


# ==========================================================
# STEP 7: INITIALIZE VALIDATION STORAGE
# ==========================================================

event_reports = []

feature_reports = []

structural_errors = []

spatial_reports = []

all_feature_values = {
    feature: []
    for feature in DYNAMIC_FEATURES + STATIC_FEATURES
}

feature_total_counts = {
    feature: 0
    for feature in DYNAMIC_FEATURES + STATIC_FEATURES
}

feature_missing_counts = {
    feature: 0
    for feature in DYNAMIC_FEATURES + STATIC_FEATURES
}

feature_nan_counts = {
    feature: 0
    for feature in DYNAMIC_FEATURES + STATIC_FEATURES
}

feature_inf_counts = {
    feature: 0
    for feature in DYNAMIC_FEATURES + STATIC_FEATURES
}

feature_nodata_counts = {
    feature: 0
    for feature in DYNAMIC_FEATURES + STATIC_FEATURES
}

total_positive_pixels = 0

total_negative_pixels = 0

total_invalid_pixels = 0

total_previous_burn_pixels = 0

total_eligible_positive_pixels = 0

total_eligible_negative_pixels = 0


# ==========================================================
# STEP 8: FEATURE STATISTICS FUNCTION
# ==========================================================

def analyze_feature(event_id, feature_name, array):

    array = np.asarray(array)

    mask = valid_mask(array)

    values = array[mask]

    total_count = int(array.size)

    valid_count = int(values.size)

    missing_count = total_count - valid_count

    nan_count = int(np.isnan(array).sum())

    inf_count = int(np.isinf(array).sum())

    nodata_count = int((array == NODATA).sum())

    feature_total_counts[feature_name] += total_count

    feature_missing_counts[feature_name] += missing_count

    feature_nan_counts[feature_name] += nan_count

    feature_inf_counts[feature_name] += inf_count

    feature_nodata_counts[feature_name] += nodata_count

    if valid_count > 0:

        all_feature_values[feature_name].append(
            values.astype(np.float32)
        )

        minimum = float(np.min(values))

        maximum = float(np.max(values))

        mean = float(np.mean(values))

        median = float(np.median(values))

        std = float(np.std(values))

        low, high = PHYSICAL_RANGES[feature_name]

        out_of_range = int(
            ((values < low) | (values > high)).sum()
        )

        if feature_name in [
            "active_fire_mask",
            "landcover"
        ]:

            non_integer = (
                np.abs(values - np.round(values)) > 1e-5
            )

            out_of_range = int(
                (
                    (values < low)
                    | (values > high)
                    | non_integer
                ).sum()
            )

        out_of_range_pct = (
            100 * out_of_range / valid_count
        )

    else:

        minimum = np.nan

        maximum = np.nan

        mean = np.nan

        median = np.nan

        std = np.nan

        out_of_range = 0

        out_of_range_pct = np.nan

    report = {
        "event_id": event_id,
        "feature": feature_name,

        "total_values": total_count,
        "valid_values": valid_count,

        "missing_values": missing_count,

        "missing_pct": (
            100 * missing_count / total_count
        ),

        "nan_count": nan_count,
        "inf_count": inf_count,
        "nodata_count": nodata_count,

        "minimum": minimum,
        "maximum": maximum,
        "mean": mean,
        "median": median,
        "std": std,

        "out_of_range_count": out_of_range,
        "out_of_range_pct": out_of_range_pct
    }

    feature_reports.append(report)

    return report


# ==========================================================
# STEP 9: SPATIAL ASSOCIATION FUNCTION
# ==========================================================

def analyze_spatial_association(
    fire_history,
    newly_burned,
    target_valid
):

    historical_fire = np.any(
        fire_history == 1,
        axis=0
    )

    latest_fire = fire_history[-1] == 1

    positive_target = (
        (newly_burned == 1)
        & target_valid
    )

    historical_coordinates = np.argwhere(
        historical_fire
    )

    latest_coordinates = np.argwhere(
        latest_fire
    )

    target_coordinates = np.argwhere(
        positive_target
    )

    result = {
        "historical_fire_pixels": int(
            historical_fire.sum()
        ),

        "latest_fire_pixels": int(
            latest_fire.sum()
        ),

        "target_positive_pixels": int(
            positive_target.sum()
        ),

        "mean_distance_km": np.nan,
        "median_distance_km": np.nan,
        "maximum_distance_km": np.nan,

        "mean_latest_fire_distance_km": np.nan,

        "within_1km_pct": np.nan,
        "within_2km_pct": np.nan,
        "within_5km_pct": np.nan,

        "beyond_5km_pct": np.nan,

        "centroid_displacement_km": np.nan,

        "grid_spread_bearing_deg": np.nan
    }

    if (
        historical_coordinates.size == 0
        or target_coordinates.size == 0
    ):

        return result

    tree = cKDTree(historical_coordinates)

    distances, _ = tree.query(
        target_coordinates,
        k=1
    )

    distances_km = distances * SCALE / 1000

    result.update({

        "mean_distance_km": float(
            np.mean(distances_km)
        ),

        "median_distance_km": float(
            np.median(distances_km)
        ),

        "maximum_distance_km": float(
            np.max(distances_km)
        ),

        "within_1km_pct": float(
            100 * np.mean(distances_km <= 1)
        ),

        "within_2km_pct": float(
            100 * np.mean(distances_km <= 2)
        ),

        "within_5km_pct": float(
            100 * np.mean(distances_km <= 5)
        ),

        "beyond_5km_pct": float(
            100 * np.mean(distances_km > 5)
        )
    })

    if latest_coordinates.size > 0:

        latest_tree = cKDTree(latest_coordinates)

        latest_distances, _ = latest_tree.query(
            target_coordinates,
            k=1
        )

        result["mean_latest_fire_distance_km"] = (
            float(
                np.mean(latest_distances)
                * SCALE / 1000
            )
        )

        source_centroid = latest_coordinates.mean(
            axis=0
        )

    else:

        source_centroid = historical_coordinates.mean(
            axis=0
        )

    target_centroid = target_coordinates.mean(
        axis=0
    )

    delta_row = (
        target_centroid[0] - source_centroid[0]
    )

    delta_col = (
        target_centroid[1] - source_centroid[1]
    )

    north = -delta_row * SCALE

    east = delta_col * SCALE

    displacement = np.hypot(north, east)

    result["centroid_displacement_km"] = float(
        displacement / 1000
    )

    if displacement > 0:

        result["grid_spread_bearing_deg"] = float(
            (
                np.degrees(
                    np.arctan2(east, north)
                ) + 360
            ) % 360
        )

    return result


# ==========================================================
# STEP 10: BOUNDARY MASK
# ==========================================================

boundary_mask = np.zeros(
    (PATCH_SIZE, PATCH_SIZE),
    dtype=bool
)

boundary_mask[:BOUNDARY_WIDTH, :] = True

boundary_mask[-BOUNDARY_WIDTH:, :] = True

boundary_mask[:, :BOUNDARY_WIDTH] = True

boundary_mask[:, -BOUNDARY_WIDTH:] = True


# ==========================================================
# STEP 11: OPEN HDF5 DATASET
# ==========================================================

with h5py.File(DATASET_FILE, "r") as hdf:

    if "events" not in hdf:

        raise KeyError(
            "HDF5 file does not contain an events group."
        )

    events_group = hdf["events"]

    event_ids = sorted([

        event_id

        for event_id in events_group.keys()

        if not event_id.startswith("_tmp")

    ])

    print(f"\nStored events found: {len(event_ids)}")

    print("\nStarting event-level validation...\n")


    # ======================================================
    # STEP 12: VALIDATE EACH EVENT
    # ======================================================

    for event_id in tqdm(
        event_ids,
        desc="Validating events"
    ):

        group = events_group[event_id]

        errors = []

        flags = []

        try:

            # ----------------------------------------------
            # 12.1 Structural integrity
            # ----------------------------------------------

            for dataset_name in REQUIRED_DATASETS:

                if dataset_name not in group:

                    errors.append(
                        f"Missing dataset: {dataset_name}"
                    )

                elif (
                    group[dataset_name].shape
                    != EXPECTED_SHAPES[dataset_name]
                ):

                    errors.append(
                        f"Incorrect shape: {dataset_name}"
                    )

            if errors:

                structural_errors.append({

                    "event_id": event_id,

                    "errors": " | ".join(errors)

                })

                continue

            dynamic = group["dynamic"][:]

            static = group["static"][:]

            target = group["target"][:]

            fire_coverage = (
                group["modis_fire_coverage"][:]
            )

            input_dates = decode_dates(
                group["input_dates"][:]
            )

            report = pilot_lookup.get(
                event_id,
                {}
            ).copy()

            raw_report = group.attrs.get(
                "report",
                None
            )

            if raw_report is not None:

                try:

                    report.update(
                        json.loads(raw_report)
                    )

                except (
                    ValueError,
                    TypeError
                ):

                    flags.append(
                        "Unreadable_Report_Metadata"
                    )


            # ----------------------------------------------
            # 12.2 Temporal validation
            # ----------------------------------------------

            temporal_valid = all(

                (
                    input_dates[i + 1]
                    - input_dates[i]
                ).days == 1

                for i in range(INPUT_DAYS - 1)

            )

            expected_target_date = (
                input_dates[-1]
                + pd.Timedelta(days=1)
            )

            reported_target = report.get(
                "target_date",
                None
            )

            target_date_verified = False

            if (
                reported_target is not None
                and pd.notna(reported_target)
            ):

                actual_target_date = pd.to_datetime(
                    reported_target,
                    utc=True
                )

                target_date_verified = True

                if (
                    actual_target_date
                    != expected_target_date
                ):

                    temporal_valid = False

            else:

                flags.append(
                    "Target_Date_Metadata_Missing"
                )

            if not temporal_valid:

                errors.append(
                    "Invalid_Temporal_Sequence"
                )


            # ----------------------------------------------
            # 12.3 Dynamic feature validation
            # ----------------------------------------------

            dynamic_missing = missing_percentage(
                dynamic
            )

            maximum_feature_missing = 0

            out_of_range_total = 0

            for index, feature_name in enumerate(
                DYNAMIC_FEATURES
            ):

                stats = analyze_feature(

                    event_id,

                    feature_name,

                    dynamic[:, index, :, :]

                )

                maximum_feature_missing = max(

                    maximum_feature_missing,

                    stats["missing_pct"]

                )

                out_of_range_total += (
                    stats["out_of_range_count"]
                )

                if (
                    stats["missing_pct"]
                    > MAX_FEATURE_MISSING * 100
                ):

                    flags.append(
                        f"High_Missing_{feature_name}"
                    )


            # ----------------------------------------------
            # 12.4 Static feature validation
            # ----------------------------------------------

            static_missing = missing_percentage(
                static
            )

            for index, feature_name in enumerate(
                STATIC_FEATURES
            ):

                stats = analyze_feature(

                    event_id,

                    feature_name,

                    static[index]

                )

                maximum_feature_missing = max(

                    maximum_feature_missing,

                    stats["missing_pct"]

                )

                out_of_range_total += (
                    stats["out_of_range_count"]
                )

                if (
                    stats["missing_pct"]
                    > MAX_FEATURE_MISSING * 100
                ):

                    flags.append(
                        f"High_Missing_{feature_name}"
                    )

            if out_of_range_total > 0:

                flags.append(
                    "Physical_Range_Violations"
                )


            # ----------------------------------------------
            # 12.5 Wind consistency
            # ----------------------------------------------

            wind_u = dynamic[:, 4]

            wind_v = dynamic[:, 5]

            wind_speed = dynamic[:, 6]

            wind_valid = (

                valid_mask(wind_u)

                & valid_mask(wind_v)

                & valid_mask(wind_speed)

            )

            expected_wind_speed = np.hypot(

                wind_u[wind_valid],

                wind_v[wind_valid]

            )

            wind_difference = (

                wind_speed[wind_valid]

                - expected_wind_speed

            )

            wind_mean_difference = safe_mean(
                wind_difference
            )

            wind_max_difference = safe_max(
                np.abs(wind_difference)
            )

            # Mean hourly wind speed should normally
            # be >= magnitude of mean U and mean V.
            # Equality is not required.

            if wind_difference.size > 0:

                wind_violation_pct = float(

                    100 * np.mean(

                        wind_difference
                        < -WIND_TOLERANCE

                    )

                )

            else:

                wind_violation_pct = np.nan

                flags.append(
                    "Wind_Data_Unavailable"
                )

            if (
                np.isfinite(wind_violation_pct)
                and wind_violation_pct > 1
            ):

                flags.append(
                    "Wind_Consistency_Review"
                )


            # ----------------------------------------------
            # 12.6 Temperature consistency
            # ----------------------------------------------

            mean_temperature = dynamic[:, 2]

            max_temperature = dynamic[:, 3]

            temperature_valid = (

                valid_mask(mean_temperature)

                & valid_mask(max_temperature)

            )

            temperature_violations = int(

                (

                    max_temperature[temperature_valid]

                    < mean_temperature[temperature_valid]
                    - 0.05

                ).sum()

            )

            if temperature_violations > 0:

                flags.append(
                    "Temperature_Consistency_Review"
                )


            # ----------------------------------------------
            # 12.7 Rainfall consistency
            # ----------------------------------------------

            daily_rainfall = dynamic[:, 9]

            weekly_rainfall = dynamic[:, 10]

            rainfall_valid = (

                valid_mask(daily_rainfall)

                & valid_mask(weekly_rainfall)

            )

            rainfall_violations = int(

                (

                    weekly_rainfall[rainfall_valid]

                    < daily_rainfall[rainfall_valid]
                    - 0.05

                ).sum()

            )

            if rainfall_violations > 0:

                flags.append(
                    "Rainfall_Consistency_Review"
                )


            # ----------------------------------------------
            # 12.8 Terrain aspect consistency
            # ----------------------------------------------

            aspect_sin = static[2]

            aspect_cos = static[3]

            aspect_valid = (

                valid_mask(aspect_sin)

                & valid_mask(aspect_cos)

            )

            aspect_error = np.abs(

                aspect_sin[aspect_valid] ** 2

                + aspect_cos[aspect_valid] ** 2

                - 1

            )

            aspect_violation_pct = (

                float(
                    100 * np.mean(aspect_error > 0.02)
                )

                if aspect_error.size > 0

                else np.nan

            )

            if (
                np.isfinite(aspect_violation_pct)
                and aspect_violation_pct > 1
            ):

                flags.append(
                    "Terrain_Aspect_Review"
                )


            # ----------------------------------------------
            # 12.9 Target integrity
            # ----------------------------------------------

            newly_burned = target[0]

            target_valid_raw = target[1]

            uncertainty = target[2]

            previous_burn = target[3]

            target_valid = target_valid_raw == 1

            if not np.isin(
                target_valid_raw,
                [0, 1]
            ).all():

                errors.append(
                    "Invalid_Target_Validity_Mask"
                )

            if not binary_check(newly_burned):

                errors.append(
                    "Invalid_New_Burn_Labels"
                )

            if not binary_check(previous_burn):

                errors.append(
                    "Invalid_Previous_Burn_Labels"
                )

            if not np.isin(
                newly_burned[target_valid],
                [0, 1]
            ).all():

                errors.append(
                    "Missing_Or_Invalid_Valid_Target"
                )

            if not np.isin(
                previous_burn[target_valid],
                [0, 1]
            ).all():

                errors.append(
                    "Missing_Previous_Burn_Mask"
                )

            positive_mask = (

                (newly_burned == 1)

                & target_valid

            )

            negative_mask = (

                (newly_burned == 0)

                & target_valid

            )

            previous_mask = (

                (previous_burn == 1)

                & target_valid

            )

            eligible_mask = (

                target_valid

                & (previous_burn == 0)

            )

            positive_pixels = int(
                positive_mask.sum()
            )

            negative_pixels = int(
                negative_mask.sum()
            )

            invalid_pixels = int(
                (~target_valid).sum()
            )

            previous_pixels = int(
                previous_mask.sum()
            )

            eligible_positive = int(

                (
                    positive_mask
                    & eligible_mask
                ).sum()

            )

            eligible_negative = int(

                (
                    negative_mask
                    & eligible_mask
                ).sum()

            )

            coverage_pct = float(
                100 * target_valid.mean()
            )

            eligible_coverage_pct = float(
                100 * eligible_mask.mean()
            )

            burned_area_km2 = (

                positive_pixels
                * PIXEL_AREA_KM2

            )

            overlapping_burn = int(

                (
                    positive_mask
                    & previous_mask
                ).sum()

            )

            if overlapping_burn > 0:

                errors.append(
                    "New_And_Previous_Burn_Overlap"
                )

            if coverage_pct < (
                MIN_TARGET_COVERAGE * 100
            ):

                errors.append(
                    "Insufficient_Target_Coverage"
                )

            if eligible_coverage_pct < 10:

                flags.append(
                    "Low_Remaining_Spread_Area"
                )


            # ----------------------------------------------
            # 12.10 Burn uncertainty
            # ----------------------------------------------

            positive_uncertainty = uncertainty[
                positive_mask
            ]

            uncertainty_missing = int(

                (
                    ~valid_mask(positive_uncertainty)
                ).sum()

            )

            valid_uncertainty = positive_uncertainty[

                valid_mask(positive_uncertainty)

            ]

            uncertainty_mean = safe_mean(
                valid_uncertainty
            )

            uncertainty_max = safe_max(
                valid_uncertainty
            )

            uncertainty_violations = int(

                (

                    (valid_uncertainty < 0)

                    | (
                        valid_uncertainty
                        > MAX_BURN_UNCERTAINTY
                    )

                ).sum()

            )

            if (
                uncertainty_missing > 0
                or uncertainty_violations > 0
            ):

                errors.append(
                    "Invalid_Positive_Burn_Uncertainty"
                )


            # ----------------------------------------------
            # 12.11 Fire history
            # ----------------------------------------------

            fire_history = dynamic[:, 0]

            frp_history = dynamic[:, 1]

            if not np.isin(
                fire_history,
                [0, 1]
            ).all():

                errors.append(
                    "Invalid_Active_Fire_Mask"
                )

            fire_counts = [

                int(
                    (fire_history[day] == 1).sum()
                )

                for day in range(INPUT_DAYS)

            ]

            observed_fire_days = sum(

                count > 0

                for count in fire_counts

            )

            if observed_fire_days < INPUT_DAYS:

                flags.append(
                    "Incomplete_Three_Day_Fire_History"
                )

            valid_frp = valid_mask(frp_history)

            frp_without_fire = int(

                (

                    (frp_history > 0)

                    & valid_frp

                    & (fire_history == 0)

                ).sum()

            )

            if frp_without_fire > 0:

                flags.append(
                    "FRP_Without_Active_Fire"
                )

            if not np.isin(
                fire_coverage,
                [0, 1]
            ).all():

                errors.append(
                    "Invalid_MODIS_Observation_Mask"
                )

            modis_coverage_pct = float(

                100 * np.mean(fire_coverage == 1)

            )


            # ----------------------------------------------
            # 12.12 Spatial association
            # ----------------------------------------------

            spatial = analyze_spatial_association(

                fire_history,

                newly_burned,

                target_valid

            )

            spatial["event_id"] = event_id

            spatial_reports.append(spatial)

            if positive_pixels > 0:

                mean_distance = spatial[
                    "mean_distance_km"
                ]

                if not np.isfinite(mean_distance):

                    flags.append(
                        "No_Historical_Fire_Association"
                    )

                elif mean_distance > (
                    MAX_SPATIAL_DISTANCE_KM
                ):

                    flags.append(
                        "Distant_Target_Burn"
                    )

                if (
                    spatial["beyond_5km_pct"] > 25
                ):

                    flags.append(
                        "Possible_Unrelated_Burn_Pixels"
                    )


            # ----------------------------------------------
            # 12.13 Boundary effects
            # ----------------------------------------------

            target_boundary_pixels = int(

                (
                    positive_mask
                    & boundary_mask
                ).sum()

            )

            historical_fire_union = np.any(

                fire_history == 1,

                axis=0

            )

            input_boundary_pixels = int(

                (

                    historical_fire_union

                    & boundary_mask

                ).sum()

            )

            if target_boundary_pixels > 0:

                flags.append(
                    "Target_Reaches_Patch_Boundary"
                )

            if input_boundary_pixels > 0:

                flags.append(
                    "Input_Fire_Reaches_Patch_Boundary"
                )


            # ----------------------------------------------
            # 12.14 Zero-burn candidate assessment
            # ----------------------------------------------

            target_viirs_observed = report.get(
                "target_viirs_observed",
                None
            )

            target_viirs_known = (

                target_viirs_observed is not None

                and pd.notna(target_viirs_observed)

            )

            if target_viirs_known:

                target_viirs_observed = (

                    str(target_viirs_observed)
                    .strip()
                    .lower()

                    in ["true", "1", "1.0", "yes"]

                )

            else:

                target_viirs_observed = None

            if positive_pixels == 0:

                if target_viirs_observed is True:

                    flags.append(
                        "Zero_Burn_With_Target_Day_VIIRS"
                    )

                elif target_viirs_observed is None:

                    flags.append(
                        "Zero_Burn_VIIRS_Status_Unknown"
                    )


            # ----------------------------------------------
            # 12.15 Assign quality status
            # ----------------------------------------------

            if errors:

                quality_status = "Invalid"

            elif flags:

                quality_status = "Requires_Review"

            else:

                quality_status = "Pass_Technical_Checks"

            sample_class = (

                "Positive"

                if positive_pixels > 0

                else "Zero_Burn"

            )


            # ----------------------------------------------
            # 12.16 Store event report
            # ----------------------------------------------

            event_reports.append({

                "event_id": event_id,

                "year": expected_target_date.year,

                "input_start": str(
                    input_dates[0].date()
                ),

                "input_end": str(
                    input_dates[-1].date()
                ),

                "target_date": str(
                    expected_target_date.date()
                ),

                "target_date_verified": (
                    target_date_verified
                ),

                "sample_class": sample_class,

                "quality_status": quality_status,

                "errors": " | ".join(errors),

                "flags": " | ".join(flags),

                "temporal_valid": temporal_valid,

                "dynamic_missing_pct": (
                    dynamic_missing
                ),

                "static_missing_pct": (
                    static_missing
                ),

                "maximum_feature_missing_pct": (
                    maximum_feature_missing
                ),

                "physical_range_violations": (
                    out_of_range_total
                ),

                "target_coverage_pct": coverage_pct,

                "eligible_coverage_pct": (
                    eligible_coverage_pct
                ),

                "positive_pixels": positive_pixels,

                "negative_pixels": negative_pixels,

                "invalid_pixels": invalid_pixels,

                "previous_burn_pixels": (
                    previous_pixels
                ),

                "eligible_positive_pixels": (
                    eligible_positive
                ),

                "eligible_negative_pixels": (
                    eligible_negative
                ),

                "new_burn_area_km2": burned_area_km2,

                "burn_uncertainty_mean": (
                    uncertainty_mean
                ),

                "burn_uncertainty_max": (
                    uncertainty_max
                ),

                "fire_day_1_pixels": fire_counts[0],

                "fire_day_2_pixels": fire_counts[1],

                "fire_day_3_pixels": fire_counts[2],

                "observed_fire_days": (
                    observed_fire_days
                ),

                "target_viirs_observed": (
                    target_viirs_observed
                ),

                "modis_coverage_pct": (
                    modis_coverage_pct
                ),

                "wind_mean_difference": (
                    wind_mean_difference
                ),

                "wind_max_difference": (
                    wind_max_difference
                ),

                "wind_violation_pct": (
                    wind_violation_pct
                ),

                "temperature_violations": (
                    temperature_violations
                ),

                "rainfall_violations": (
                    rainfall_violations
                ),

                "aspect_violation_pct": (
                    aspect_violation_pct
                ),

                "target_boundary_pixels": (
                    target_boundary_pixels
                ),

                "input_boundary_pixels": (
                    input_boundary_pixels
                ),

                "mean_distance_km": spatial[
                    "mean_distance_km"
                ],

                "maximum_distance_km": spatial[
                    "maximum_distance_km"
                ],

                "beyond_5km_pct": spatial[
                    "beyond_5km_pct"
                ],

                "centroid_displacement_km": spatial[
                    "centroid_displacement_km"
                ],

                "grid_spread_bearing_deg": spatial[
                    "grid_spread_bearing_deg"
                ]

            })

            total_positive_pixels += positive_pixels

            total_negative_pixels += negative_pixels

            total_invalid_pixels += invalid_pixels

            total_previous_burn_pixels += previous_pixels

            total_eligible_positive_pixels += (
                eligible_positive
            )

            total_eligible_negative_pixels += (
                eligible_negative
            )

        except Exception as error:

            structural_errors.append({

                "event_id": event_id,

                "errors": str(error)

            })


# ==========================================================
# STEP 13: CREATE VALIDATION DATAFRAMES
# ==========================================================

event_df = pd.DataFrame(event_reports)

feature_df = pd.DataFrame(feature_reports)

spatial_df = pd.DataFrame(spatial_reports)

error_df = pd.DataFrame(

    structural_errors,

    columns=["event_id", "errors"]

)

if event_df.empty:

    error_df.to_csv(

        OUTPUT_DIR / "Structural_Errors.csv",

        index=False

    )

    raise RuntimeError(
        "No events completed validation. "
        "Check Structural_Errors.csv."
    )


# ==========================================================
# STEP 14: GLOBAL FEATURE STATISTICS
# ==========================================================

global_feature_reports = []

for feature_name in (
    DYNAMIC_FEATURES + STATIC_FEATURES
):

    feature_arrays = all_feature_values[
        feature_name
    ]

    total = feature_total_counts[
        feature_name
    ]

    missing = feature_missing_counts[
        feature_name
    ]

    if feature_arrays:

        values = np.concatenate(
            feature_arrays
        )

        low, high = PHYSICAL_RANGES[
            feature_name
        ]

        out_of_range_mask = (

            (values < low)

            | (values > high)

        )

        if feature_name in [
            "active_fire_mask",
            "landcover"
        ]:

            out_of_range_mask |= (

                np.abs(
                    values - np.round(values)
                ) > 1e-5

            )

        out_of_range = int(
            out_of_range_mask.sum()
        )

        global_feature_reports.append({

            "feature": feature_name,

            "total_values": total,

            "valid_values": int(values.size),

            "missing_values": missing,

            "missing_pct": (
                100 * missing / total
            ),

            "nan_count": feature_nan_counts[
                feature_name
            ],

            "inf_count": feature_inf_counts[
                feature_name
            ],

            "nodata_count": feature_nodata_counts[
                feature_name
            ],

            "minimum": float(
                np.min(values)
            ),

            "p01": float(
                np.percentile(values, 1)
            ),

            "p05": float(
                np.percentile(values, 5)
            ),

            "mean": float(
                np.mean(values)
            ),

            "median": float(
                np.median(values)
            ),

            "std": float(
                np.std(values)
            ),

            "p95": float(
                np.percentile(values, 95)
            ),

            "p99": float(
                np.percentile(values, 99)
            ),

            "maximum": float(
                np.max(values)
            ),

            "out_of_range_count": out_of_range,

            "out_of_range_pct": (

                100 * out_of_range
                / values.size

            )

        })

        del values

    else:

        global_feature_reports.append({

            "feature": feature_name,

            "total_values": total,

            "valid_values": 0,

            "missing_values": missing,

            "missing_pct": (
                100 if total > 0 else np.nan
            ),

            "nan_count": feature_nan_counts[
                feature_name
            ],

            "inf_count": feature_inf_counts[
                feature_name
            ],

            "nodata_count": feature_nodata_counts[
                feature_name
            ]

        })

global_feature_df = pd.DataFrame(
    global_feature_reports
)


# ==========================================================
# STEP 15: CLASS IMBALANCE ANALYSIS
# ==========================================================

total_valid_pixels = (

    total_positive_pixels

    + total_negative_pixels

)

total_eligible_pixels = (

    total_eligible_positive_pixels

    + total_eligible_negative_pixels

)

positive_pixel_pct = (

    100 * total_positive_pixels

    / max(total_valid_pixels, 1)

)

negative_pixel_pct = (

    100 * total_negative_pixels

    / max(total_valid_pixels, 1)

)

eligible_positive_pct = (

    100 * total_eligible_positive_pixels

    / max(total_eligible_pixels, 1)

)

positive_samples = int(

    (
        event_df["sample_class"]
        == "Positive"
    ).sum()

)

zero_burn_samples = int(

    (
        event_df["sample_class"]
        == "Zero_Burn"
    ).sum()

)

negative_positive_ratio = (

    total_eligible_negative_pixels

    / max(total_eligible_positive_pixels, 1)

)

class_summary = {

    "stored_events": len(event_ids),

    "validated_events": len(event_df),

    "positive_samples": positive_samples,

    "zero_burn_samples": zero_burn_samples,

    "valid_target_pixels": total_valid_pixels,

    "positive_pixels": total_positive_pixels,

    "negative_pixels": total_negative_pixels,

    "invalid_pixels": total_invalid_pixels,

    "previous_burn_pixels": (
        total_previous_burn_pixels
    ),

    "positive_pixel_pct": positive_pixel_pct,

    "negative_pixel_pct": negative_pixel_pct,

    "eligible_positive_pixels": (
        total_eligible_positive_pixels
    ),

    "eligible_negative_pixels": (
        total_eligible_negative_pixels
    ),

    "eligible_positive_pct": (
        eligible_positive_pct
    ),

    "eligible_negative_positive_ratio": (
        negative_positive_ratio
    ),

    "total_new_burn_area_km2": (

        total_positive_pixels
        * PIXEL_AREA_KM2

    )

}


# ==========================================================
# STEP 16: YEAR-WISE DISTRIBUTION
# ==========================================================

yearly_df = (

    event_df

    .groupby("year")

    .agg(

        total_events=(
            "event_id",
            "count"
        ),

        positive_events=(

            "sample_class",

            lambda x: int(
                (x == "Positive").sum()
            )

        ),

        zero_burn_events=(

            "sample_class",

            lambda x: int(
                (x == "Zero_Burn").sum()
            )

        ),

        total_positive_pixels=(

            "positive_pixels",

            "sum"

        ),

        total_burn_area_km2=(

            "new_burn_area_km2",

            "sum"

        ),

        mean_target_coverage=(

            "target_coverage_pct",

            "mean"

        ),

        mean_dynamic_missing=(

            "dynamic_missing_pct",

            "mean"

        )

    )

    .reset_index()

)


# ==========================================================
# STEP 17: FLAG FREQUENCY
# ==========================================================

flag_counts = {}

for flag_string in event_df["flags"]:

    if not flag_string:

        continue

    for flag in flag_string.split(" | "):

        flag_counts[flag] = (

            flag_counts.get(flag, 0) + 1

        )

flag_df = pd.DataFrame(

    sorted(

        flag_counts.items(),

        key=lambda item: item[1],

        reverse=True

    ),

    columns=["flag", "event_count"]

)


# ==========================================================
# STEP 18: QUALITY CLASSIFICATION
# ==========================================================

pass_df = event_df[

    event_df["quality_status"]
    == "Pass_Technical_Checks"

]

review_df = event_df[

    event_df["quality_status"]
    == "Requires_Review"

]

invalid_df = event_df[

    event_df["quality_status"]
    == "Invalid"

]

positive_df = event_df[

    event_df["sample_class"]
    == "Positive"

].copy()

positive_df = positive_df.sort_values(

    "positive_pixels",

    ascending=False

)

zero_burn_df = event_df[

    event_df["sample_class"]
    == "Zero_Burn"

].copy()


# ==========================================================
# STEP 19: SAVE VALIDATION REPORTS
# ==========================================================

event_df.to_csv(

    OUTPUT_DIR / "Event_Quality_Report.csv",

    index=False

)

feature_df.to_csv(

    OUTPUT_DIR / "Event_Feature_Statistics.csv",

    index=False

)

global_feature_df.to_csv(

    OUTPUT_DIR / "Global_Feature_Statistics.csv",

    index=False

)

spatial_df.to_csv(

    OUTPUT_DIR / "Spatial_Association_Report.csv",

    index=False

)

yearly_df.to_csv(

    OUTPUT_DIR / "Yearly_Distribution.csv",

    index=False

)

flag_df.to_csv(

    OUTPUT_DIR / "Quality_Flag_Summary.csv",

    index=False

)

error_df.to_csv(

    OUTPUT_DIR / "Structural_Errors.csv",

    index=False

)

review_df.to_csv(

    OUTPUT_DIR / "Events_Requiring_Review.csv",

    index=False

)

invalid_df.to_csv(

    OUTPUT_DIR / "Invalid_Events.csv",

    index=False

)

positive_df.to_csv(

    OUTPUT_DIR / "Positive_Sample_Report.csv",

    index=False

)

zero_burn_df.to_csv(

    OUTPUT_DIR / "Zero_Burn_Sample_Report.csv",

    index=False

)

pd.DataFrame(

    [class_summary]

).to_csv(

    OUTPUT_DIR / "Class_Imbalance_Summary.csv",

    index=False

)


# ==========================================================
# STEP 20: PRINT FINAL VALIDATION SUMMARY
# ==========================================================

print("\n" + "=" * 70)

print("FINAL PILOT DATASET QUALITY SUMMARY")

print("=" * 70)

print("\n========== STRUCTURAL INTEGRITY ==========")

print("Stored events:", len(event_ids))

print("Validated events:", len(event_df))

print("Structural errors:", len(error_df))

print(
    "Expected dynamic shape:",
    EXPECTED_SHAPES["dynamic"]
)

print(
    "Expected static shape:",
    EXPECTED_SHAPES["static"]
)

print(
    "Expected target shape:",
    EXPECTED_SHAPES["target"]
)


print("\n========== SAMPLE QUALITY ==========")

print(
    event_df["quality_status"]
    .value_counts()
    .to_string()
)

print(
    "\nTemporal sequence failures:",
    int((~event_df["temporal_valid"]).sum())
)

print(
    "Unverified target dates:",
    int(
        (~event_df["target_date_verified"]).sum()
    )
)


print("\n========== TARGET QUALITY ==========")

print(
    "Mean target coverage:",
    round(
        event_df["target_coverage_pct"].mean(),
        4
    ),
    "%"
)

print(
    "Minimum target coverage:",
    round(
        event_df["target_coverage_pct"].min(),
        4
    ),
    "%"
)

print(
    "Mean eligible spread coverage:",
    round(
        event_df["eligible_coverage_pct"].mean(),
        4
    ),
    "%"
)

print(
    "Positive samples:",
    positive_samples
)

print(
    "Zero-burn samples:",
    zero_burn_samples
)

print(
    "Total positive pixels:",
    total_positive_pixels
)

print(
    "Total negative pixels:",
    total_negative_pixels
)

print(
    "Total invalid pixels:",
    total_invalid_pixels
)

print(
    "Previously burned pixels:",
    total_previous_burn_pixels
)

print(
    "Total new burn area:",
    round(
        class_summary["total_new_burn_area_km2"],
        4
    ),
    "km2"
)


print("\n========== CLASS IMBALANCE ==========")

print(
    "Positive percentage of valid pixels:",
    round(positive_pixel_pct, 6),
    "%"
)

print(
    "Eligible positive percentage:",
    round(eligible_positive_pct, 6),
    "%"
)

print(
    "Eligible negative-to-positive ratio:",
    round(negative_positive_ratio, 2)
)

print(
    "All-negative baseline accuracy "
    "on valid binary targets:",
    round(negative_pixel_pct, 6),
    "%"
)


print("\n========== MISSING VALUES ==========")

print(

    global_feature_df[[

        "feature",

        "missing_pct",

        "nan_count",

        "inf_count",

        "nodata_count"

    ]]

    .round(4)

    .to_string(index=False)

)


print("\n========== FEATURE DISTRIBUTIONS ==========")

available_columns = [

    column

    for column in [

        "feature",

        "minimum",

        "maximum",

        "mean",

        "std",

        "out_of_range_pct"

    ]

    if column in global_feature_df.columns

]

print(

    global_feature_df[available_columns]

    .round(4)

    .to_string(index=False)

)


print("\n========== ENVIRONMENTAL CONSISTENCY ==========")

print(

    "Mean wind violation percentage:",

    round(
        event_df["wind_violation_pct"].mean(),
        6
    )

)

print(

    "Total temperature violations:",

    int(
        event_df["temperature_violations"].sum()
    )

)

print(

    "Total rainfall violations:",

    int(
        event_df["rainfall_violations"].sum()
    )

)

print(

    "Mean aspect violation percentage:",

    round(
        event_df["aspect_violation_pct"].mean(),
        6
    )

)


print("\n========== FIRE HISTORY ==========")

print(

    "Events with three observed fire days:",

    int(

        (
            event_df["observed_fire_days"] == 3
        ).sum()

    )

)

print(

    "Mean MODIS fire observation coverage:",

    round(

        event_df["modis_coverage_pct"].mean(),

        4

    ),

    "%"

)


print("\n========== SPATIAL ASSOCIATION ==========")

if not positive_df.empty:

    print(

        "Mean event-level nearest fire distance:",

        round(
            positive_df["mean_distance_km"].mean(),
            4
        ),

        "km"

    )

    print(

        "Median event-level nearest fire distance:",

        round(
            positive_df["mean_distance_km"].median(),
            4
        ),

        "km"

    )

    print(

        "Positive events with mean distance > 5 km:",

        int(

            (
                positive_df["mean_distance_km"]
                > MAX_SPATIAL_DISTANCE_KM
            ).sum()

        )

    )

    print(

        "Positive events touching patch boundary:",

        int(

            (
                positive_df["target_boundary_pixels"]
                > 0
            ).sum()

        )

    )

    print(

        "Mean positive burn uncertainty:",

        round(

            positive_df[
                "burn_uncertainty_mean"
            ].mean(),

            4

        ),

        "days"

    )

    print("\nPositive event spatial summary:")

    print(

        positive_df[[

            "event_id",

            "positive_pixels",

            "new_burn_area_km2",

            "mean_distance_km",

            "beyond_5km_pct",

            "quality_status"

        ]]

        .round(4)

        .to_string(index=False)

    )


print("\n========== ZERO-BURN ASSESSMENT ==========")

print(

    "Zero-burn samples with target-day VIIRS:",

    int(

        (
            zero_burn_df["target_viirs_observed"]
            == True
        ).sum()

    )

)

print(

    "Zero-burn samples without target-day VIIRS:",

    int(

        (
            zero_burn_df["target_viirs_observed"]
            == False
        ).sum()

    )

)

print(

    "Zero-burn samples with unknown VIIRS status:",

    int(

        zero_burn_df[
            "target_viirs_observed"
        ].isna().sum()

    )

)


print("\n========== YEAR-WISE DISTRIBUTION ==========")

print(

    yearly_df

    .round(4)

    .to_string(index=False)

)


print("\n========== QUALITY FLAGS ==========")

if not flag_df.empty:

    print(
        flag_df.to_string(index=False)
    )

else:

    print("No review flags detected.")


# ==========================================================
# STEP 21: SAVE FINAL JSON SUMMARY
# ==========================================================

elapsed_seconds = time.time() - START_TIME

final_summary = {

    **class_summary,

    "structural_errors": len(error_df),

    "technical_pass_events": len(pass_df),

    "review_events": len(review_df),

    "invalid_events": len(invalid_df),

    "mean_target_coverage_pct": float(

        event_df[
            "target_coverage_pct"
        ].mean()

    ),

    "mean_dynamic_missing_pct": float(

        event_df[
            "dynamic_missing_pct"
        ].mean()

    ),

    "mean_static_missing_pct": float(

        event_df[
            "static_missing_pct"
        ].mean()

    ),

    "quality_flags": flag_counts,

    "execution_time_seconds": elapsed_seconds,

    "scientific_validation_complete": False,

    "training_readiness_confirmed": False

}

with open(

    OUTPUT_DIR / "Final_Quality_Summary.json",

    "w",

    encoding="utf-8"

) as f:

    json.dump(

        final_summary,

        f,

        indent=4

    )


# ==========================================================
# STEP 22: COMPLETION
# ==========================================================

print("\n" + "=" * 70)

print("VALIDATION COMPLETED")

print("=" * 70)

print(

    "Execution time:",

    round(elapsed_seconds, 2),

    "seconds"

)

print("\nReports saved to:")

print(OUTPUT_DIR)

print("\nOriginal HDF5 dataset was not modified.")

print(

    "\nNOTE: Technical validation does not establish "

    "scientific burn-date accuracy, event attribution "

    "or operational forecast readiness."

)

print("=" * 70)