import pandas as pd
import numpy as np
import time

from pathlib import Path
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from tqdm import tqdm


# ==================================================
# STEP 1: CONFIGURATION
# ==================================================

BASE_DIR = Path.home() / "Desktop" / "AgniCast"

DATA_DIR = BASE_DIR / "Processed_Data"

INPUT_FILE = DATA_DIR / "Wildland_Fire_Detections.parquet"

DETECTIONS_FILE = DATA_DIR / "Wildfire_Event_Detections.parquet"

EVENTS_FILE = DATA_DIR / "Wildfire_Events.parquet"

SUMMARY_FILE = DATA_DIR / "Wildfire_Clustering_Summary.csv"

SPATIAL_DISTANCE_KM = 2.0

TEMPORAL_DISTANCE_HOURS = 48

MIN_DETECTIONS = 3

EARTH_RADIUS_KM = 6371.0088

BATCH_SIZE = 10000

start_time = time.time()


# ==================================================
# STEP 2: LOAD DATA
# ==================================================

print("=" * 70)
print("AGNICAST - SPATIOTEMPORAL WILDFIRE CLUSTERING")
print("=" * 70)

df = pd.read_parquet(INPUT_FILE)

df["datetime_utc"] = pd.to_datetime(
    df["datetime_utc"],
    utc=True
)

df = df.sort_values(
    "datetime_utc"
).reset_index(drop=True)

n = len(df)

print(f"Input detections: {n:,}")

print(
    "Date range:",
    df["datetime_utc"].min(),
    "to",
    df["datetime_utc"].max()
)

if n == 0:
    raise RuntimeError("Input dataset is empty.")


# ==================================================
# STEP 3: CONVERT COORDINATES TO 3D SPHERICAL SPACE
# ==================================================

print("\nConverting geographical coordinates...")

lat = np.radians(
    df["latitude"].to_numpy(dtype=np.float64)
)

lon = np.radians(
    df["longitude"].to_numpy(dtype=np.float64)
)

x = EARTH_RADIUS_KM * np.cos(lat) * np.cos(lon)

y = EARTH_RADIUS_KM * np.cos(lat) * np.sin(lon)

z = EARTH_RADIUS_KM * np.sin(lat)

coordinates = np.column_stack([x, y, z])

timestamps = (
    df["datetime_utc"]
    .astype("int64")
    .to_numpy()
)

# Normalize datetime units explicitly to seconds.

timestamps = (
    df["datetime_utc"]
    .to_numpy(dtype="datetime64[s]")
    .astype(np.int64)
)

time_limit = TEMPORAL_DISTANCE_HOURS * 3600

chord_distance = (
    2 * EARTH_RADIUS_KM
    * np.sin(
        SPATIAL_DISTANCE_KM
        / (2 * EARTH_RADIUS_KM)
    )
)

print("Spatial threshold:", SPATIAL_DISTANCE_KM, "km")

print("Temporal threshold:", TEMPORAL_DISTANCE_HOURS, "hours")


# ==================================================
# STEP 4: INITIALIZE UNION-FIND
# ==================================================

# Union-find merges connected detections without
# storing a nationwide distance matrix.

parent = np.arange(n, dtype=np.int32)

rank = np.zeros(n, dtype=np.uint8)


def find(a):

    while parent[a] != a:

        parent[a] = parent[parent[a]]

        a = parent[a]

    return a


def union(a, b):

    root_a = find(a)

    root_b = find(b)

    if root_a == root_b:
        return

    if rank[root_a] < rank[root_b]:

        parent[root_a] = root_b

    elif rank[root_a] > rank[root_b]:

        parent[root_b] = root_a

    else:

        parent[root_b] = root_a

        rank[root_a] += 1


# ==================================================
# STEP 5: CREATE DAILY PROCESSING WINDOWS
# ==================================================

df["event_date"] = (
    df["datetime_utc"]
    .dt.floor("D")
)

days = df["event_date"].unique()

print(f"\nObservation days: {len(days):,}")

total_connections = 0


# ==================================================
# STEP 6: SPATIOTEMPORAL CLUSTERING
# ==================================================

for day in tqdm(
    days,
    desc="Clustering daily observations"
):

    day = pd.Timestamp(day)

    day_start = int(day.timestamp())

    day_end = day_start + 86400

    # Current-day detections.

    current_start = np.searchsorted(
        timestamps,
        day_start,
        side="left"
    )

    current_end = np.searchsorted(
        timestamps,
        day_end,
        side="left"
    )

    if current_start == current_end:
        continue

    # Include earlier observations within the
    # temporal search window.

    window_start = np.searchsorted(
        timestamps,
        day_start - time_limit,
        side="left"
    )

    window_end = current_end

    window_coordinates = coordinates[
        window_start:window_end
    ]

    tree = cKDTree(window_coordinates)

    for batch_start in range(
        current_start,
        current_end,
        BATCH_SIZE
    ):

        batch_end = min(
            batch_start + BATCH_SIZE,
            current_end
        )

        batch_coordinates = coordinates[
            batch_start:batch_end
        ]

        neighbours = tree.query_ball_point(
            batch_coordinates,
            r=chord_distance,
            workers=-1
        )

        for offset, nearby in enumerate(neighbours):

            i = batch_start + offset

            for local_j in nearby:

                j = window_start + local_j

                # Process each pair only once.

                if j >= i:
                    continue

                difference = (
                    timestamps[i] - timestamps[j]
                )

                if difference <= time_limit:

                    union(i, j)

                    total_connections += 1


print(f"\nValid connections: {total_connections:,}")


# ==================================================
# STEP 7: ASSIGN CLUSTER LABELS
# ==================================================

print("\nAssigning wildfire cluster IDs...")

roots = np.empty(n, dtype=np.int32)

for i in tqdm(
    range(n),
    desc="Resolving clusters"
):

    roots[i] = find(i)

unique_roots, cluster_ids = np.unique(
    roots,
    return_inverse=True
)

df["cluster_id"] = cluster_ids.astype(np.int32)

print(
    f"Initial clusters: {len(unique_roots):,}"
)


# ==================================================
# STEP 8: FILTER SMALL CLUSTERS
# ==================================================

cluster_sizes = df["cluster_id"].value_counts()

valid_clusters = cluster_sizes[
    cluster_sizes >= MIN_DETECTIONS
].index

events_df = df[
    df["cluster_id"].isin(valid_clusters)
].copy()

removed_detections = n - len(events_df)

print(
    f"Clusters with at least {MIN_DETECTIONS} detections:",
    f"{len(valid_clusters):,}"
)

print(
    f"Detections in retained clusters:",
    f"{len(events_df):,}"
)

print(
    f"Isolated or small-cluster detections:",
    f"{removed_detections:,}"
)

if events_df.empty:
    raise RuntimeError(
        "No candidate events found with current thresholds."
    )


# ==================================================
# STEP 9: GENERATE UNIQUE EVENT IDs
# ==================================================

event_mapping = {
    cluster: f"AGNI_{i + 1:07d}"
    for i, cluster in enumerate(
        sorted(valid_clusters)
    )
}

events_df["event_id"] = (
    events_df["cluster_id"]
    .map(event_mapping)
)

events_df["observation_date"] = (
    events_df["datetime_utc"]
    .dt.strftime("%Y-%m-%d")
)


# ==================================================
# STEP 10: CREATE EVENT-LEVEL DATASET
# ==================================================

print("\nGenerating wildfire event statistics...")

events = (
    events_df.groupby("event_id")
    .agg(

        start_time=(
            "datetime_utc", "min"
        ),

        end_time=(
            "datetime_utc", "max"
        ),

        total_detections=(
            "event_id", "size"
        ),

        observed_days=(
            "observation_date", "nunique"
        ),

        center_latitude=(
            "latitude", "mean"
        ),

        center_longitude=(
            "longitude", "mean"
        ),

        min_latitude=(
            "latitude", "min"
        ),

        max_latitude=(
            "latitude", "max"
        ),

        min_longitude=(
            "longitude", "min"
        ),

        max_longitude=(
            "longitude", "max"
        ),

        mean_frp=(
            "frp", "mean"
        ),

        max_frp=(
            "frp", "max"
        )

    )
    .reset_index()
)


# ==================================================
# STEP 11: CALCULATE EVENT DURATION
# ==================================================

events["duration_hours"] = (

    events["end_time"]
    - events["start_time"]

).dt.total_seconds() / 3600

events["calendar_duration_days"] = (

    events["end_time"].dt.floor("D")
    - events["start_time"].dt.floor("D")

).dt.days + 1

events["start_year"] = (
    events["start_time"].dt.year
)

events["start_month"] = (
    events["start_time"].dt.month
)


# ==================================================
# STEP 12: ESTIMATE EVENT GEOGRAPHICAL EXTENT
# ==================================================

events["extent_ns_km"] = (

    events["max_latitude"]
    - events["min_latitude"]

) * 111.195

events["extent_ew_km"] = (

    events["max_longitude"]
    - events["min_longitude"]

) * 111.195 * np.cos(

    np.radians(
        events["center_latitude"]
    )

)

# These are detection bounding-box dimensions,
# not actual burned-area measurements.


# ==================================================
# STEP 13: CHECK CONSECUTIVE OBSERVATION DAYS
# ==================================================

daily = (

    events_df[
        ["event_id", "event_date"]
    ]

    .drop_duplicates()

    .sort_values(
        ["event_id", "event_date"]
    )

    .copy()

)

daily["new_run"] = (

    daily.groupby("event_id")["event_date"]

    .diff()

    .ne(pd.Timedelta(days=1))

)

daily["run_id"] = (

    daily.groupby("event_id")["new_run"]

    .cumsum()

)

run_lengths = (

    daily.groupby(
        ["event_id", "run_id"]
    )

    .size()

    .groupby(level=0)

    .max()

)

events["max_consecutive_days"] = (

    events["event_id"]

    .map(run_lengths)

    .fillna(0)

    .astype(int)

)

events["has_3_day_history"] = (

    events["max_consecutive_days"] >= 3

)

events["has_4_observed_days"] = (

    events["max_consecutive_days"] >= 4

)

# These flags indicate observation availability.
# Actual training eligibility requires burned-area
# targets and environmental data validation.


# ==================================================
# STEP 14: GENERATE YEARLY SUMMARY
# ==================================================

summary = (

    events.groupby("start_year")

    .agg(

        total_events=(
            "event_id", "size"
        ),

        total_detections=(
            "total_detections", "sum"
        ),

        mean_duration_hours=(
            "duration_hours", "mean"
        ),

        maximum_duration_hours=(
            "duration_hours", "max"
        ),

        events_with_3_day_history=(
            "has_3_day_history", "sum"
        ),

        events_with_4_observed_days=(
            "has_4_observed_days", "sum"
        )

    )

    .reset_index()

)

summary = summary.round(2)


# ==================================================
# STEP 15: SAVE COMPRESSED OUTPUTS
# ==================================================

print("\nSaving compressed datasets...")

events_df.to_parquet(

    DETECTIONS_FILE,

    compression="zstd",

    index=False

)

events.to_parquet(

    EVENTS_FILE,

    compression="zstd",

    index=False

)

summary.to_csv(

    SUMMARY_FILE,

    index=False

)


# ==================================================
# STEP 16: FINAL REPORT
# ==================================================

elapsed = time.time() - start_time

print("\n" + "=" * 70)

print("FINAL WILDFIRE CLUSTERING SUMMARY")

print("=" * 70)

print(f"Input detections: {n:,}")

print(f"Initial clusters: {len(unique_roots):,}")

print(f"Retained candidate events: {len(events):,}")

print(f"Clustered detections: {len(events_df):,}")

print(f"Excluded small-cluster detections: {removed_detections:,}")

print(
    "Single-day events:",
    f"{(events['observed_days'] == 1).sum():,}"
)

print(
    "Multi-day events:",
    f"{(events['observed_days'] >= 2).sum():,}"
)

print(
    "Events with 3 consecutive observed days:",
    f"{events['has_3_day_history'].sum():,}"
)

print(
    "Events with 4 consecutive observed days:",
    f"{events['has_4_observed_days'].sum():,}"
)

print(
    "Average detections per event:",
    round(events["total_detections"].mean(), 2)
)

print(
    "Largest event detections:",
    f"{events['total_detections'].max():,}"
)

print(
    "Maximum event duration (days):",
    events["calendar_duration_days"].max()
)

print(
    "Detection dataset size:",
    round(
        DETECTIONS_FILE.stat().st_size / 1024**2,
        2
    ),
    "MB"
)

print(
    "Event dataset size:",
    round(
        EVENTS_FILE.stat().st_size / 1024**2,
        2
    ),
    "MB"
)

print("\n========== YEARLY EVENT SUMMARY ==========")

print(summary.to_string(index=False))

print("\n========== TOP 10 LONGEST EVENTS ==========")

print(

    events.nlargest(
        10,
        "calendar_duration_days"
    )[

        [
            "event_id",
            "start_time",
            "end_time",
            "calendar_duration_days",
            "observed_days",
            "total_detections",
            "extent_ns_km",
            "extent_ew_km"
        ]

    ].to_string(index=False)

)

print("\nExecution time:", round(elapsed / 60, 2), "minutes")

print("\nSaved detections:", DETECTIONS_FILE)

print("Saved events:", EVENTS_FILE)

print("Saved summary:", SUMMARY_FILE)

print("=" * 70)

print("WILDFIRE CLUSTERING COMPLETED")