import pandas as pd
import numpy as np

from pathlib import Path

# ==================================================
# STEP 1: CONFIGURATION
# ==================================================

BASE_DIR = Path.home() / "Desktop" / "AgniCast"

DATA_DIR = BASE_DIR / "Processed_Data"

EVENTS_FILE = DATA_DIR / "Wildfire_Events.parquet"

DETECTIONS_FILE = (
    DATA_DIR / "Wildfire_Event_Detections.parquet"
)

OUTPUT_FILE = DATA_DIR / "Screened_Wildfire_Events.parquet"

PILOT_FILE = DATA_DIR / "Pilot_100_Events.csv"

SUMMARY_FILE = DATA_DIR / "Event_Screening_Summary.csv"

INPUT_DAYS = 3

PREDICTION_DAYS = 1

MIN_DETECTIONS = 3

# Experimental screening thresholds
MAX_PREFERRED_DURATION = 30

PATCH_SIZE = 64

SPATIAL_RESOLUTION = 500

PATCH_WIDTH_KM = (
    PATCH_SIZE * SPATIAL_RESOLUTION / 1000
)

PILOT_SIZE = 100

RANDOM_SEED = 42


# ==================================================
# STEP 2: LOAD EVENT DATA
# ==================================================

print("=" * 70)
print("AGNICAST - WILDFIRE EVENT QUALITY SCREENING")
print("=" * 70)

events = pd.read_parquet(EVENTS_FILE)

detections = pd.read_parquet(
    DETECTIONS_FILE,
    columns=["event_id", "datetime_utc"]
)

print(f"Total candidate events: {len(events):,}")

print(f"Clustered detections: {len(detections):,}")

print(f"Proposed patch width: {PATCH_WIDTH_KM} km")


# ==================================================
# STEP 3: CALCULATE SPATIAL EXTENT
# ==================================================

events["maximum_extent_km"] = events[
    ["extent_ns_km", "extent_ew_km"]
].max(axis=1)

events["detection_bbox_area_km2"] = (
    events["extent_ns_km"]
    * events["extent_ew_km"]
)

# Bounding-box area is NOT actual burned area.

events["extent_diagonal_km"] = np.sqrt(

    events["extent_ns_km"] ** 2

    + events["extent_ew_km"] ** 2

)


# ==================================================
# STEP 4: FLAG SUSPICIOUS EVENTS
# ==================================================

events["long_duration_flag"] = (

    events["calendar_duration_days"]
    > MAX_PREFERRED_DURATION

)

events["persistent_small_extent_flag"] = (

    (events["calendar_duration_days"] >= 14)

    &

    (events["maximum_extent_km"] <= 3)

)

events["large_extent_flag"] = (

    events["maximum_extent_km"]
    > PATCH_WIDTH_KM / 2

)

events["requires_review"] = (

    events["long_duration_flag"]

    |

    events["persistent_small_extent_flag"]

    |

    events["large_extent_flag"]

)

print("\n========== EVENT QUALITY FLAGS ==========")

print(
    "Long-duration events:",
    events["long_duration_flag"].sum()
)

print(
    "Persistent small-extent events:",
    events["persistent_small_extent_flag"].sum()
)

print(
    "Large-extent events:",
    events["large_extent_flag"].sum()
)

print(
    "Total events requiring review:",
    events["requires_review"].sum()
)


# ==================================================
# STEP 5: CALCULATE CONSECUTIVE DAILY WINDOWS
# ==================================================

detections["date"] = (

    pd.to_datetime(
        detections["datetime_utc"],
        utc=True
    )

    .dt.floor("D")

)

daily = (

    detections[["event_id", "date"]]

    .drop_duplicates()

    .sort_values(["event_id", "date"])

    .copy()

)

daily["new_run"] = (

    daily.groupby("event_id")["date"]

    .diff()

    .ne(pd.Timedelta(days=1))

)

daily["run_id"] = (

    daily.groupby("event_id")["new_run"]

    .cumsum()

)

runs = (

    daily.groupby(["event_id", "run_id"])

    .size()

    .rename("run_length")

    .reset_index()

)

runs["four_day_windows"] = (

    runs["run_length"]

    - INPUT_DAYS

    - PREDICTION_DAYS

    + 1

).clip(lower=0)

runs["three_day_input_windows"] = (

    runs["run_length"]

    - INPUT_DAYS

    + 1

).clip(lower=0)

window_counts = (

    runs.groupby("event_id")[

        [
            "four_day_windows",
            "three_day_input_windows"
        ]

    ]

    .sum()

    .reset_index()

)

events = events.merge(

    window_counts,

    on="event_id",

    how="left"

)

events[
    ["four_day_windows", "three_day_input_windows"]
] = events[
    ["four_day_windows", "three_day_input_windows"]
].fillna(0).astype(int)


# ==================================================
# STEP 6: ASSIGN SCREENING STATUS
# ==================================================

events["screening_status"] = np.select(

    [

        events["requires_review"],

        events["four_day_windows"] > 0,

        events["three_day_input_windows"] > 0

    ],

    [

        "Requires_Review",

        "Four_Day_Candidate",

        "Three_Day_Candidate"

    ],

    default="Short_Event"

)

print("\n========== SCREENING DISTRIBUTION ==========")

print(
    events["screening_status"]
    .value_counts()
    .to_string()
)


# ==================================================
# STEP 7: SELECT PREFERRED CANDIDATE EVENTS
# ==================================================

preferred = events[

    (~events["requires_review"])

    &

    (events["three_day_input_windows"] > 0)

].copy()

four_day_candidates = preferred[

    preferred["four_day_windows"] > 0

].copy()

print("\n========== PREFERRED EVENTS ==========")

print(
    f"Preferred candidate events: {len(preferred):,}"
)

print(
    "Four-day candidate events:",
    f"{len(four_day_candidates):,}"
)

print(
    "Potential four-day windows:",
    f"{preferred['four_day_windows'].sum():,}"
)

print(
    "Potential three-day input windows:",
    f"{preferred['three_day_input_windows'].sum():,}"
)


# ==================================================
# STEP 8: ANALYSE PATCH SIZE REQUIREMENTS
# ==================================================

print("\n========== SPATIAL EXTENT DISTRIBUTION ==========")

print(

    preferred["maximum_extent_km"]

    .describe(

        percentiles=[
            0.25,
            0.50,
            0.75,
            0.90,
            0.95,
            0.99
        ]

    )

    .round(3)

    .to_string()

)

for size in [32, 64, 128]:

    width_km = size * SPATIAL_RESOLUTION / 1000

    fits = (

        preferred["maximum_extent_km"]

        <= width_km / 2

    ).sum()

    print(

        f"\nPatch {size} x {size}: "

        f"{width_km:.1f} km coverage"

    )

    print(

        f"Events passing conservative extent check: "

        f"{fits:,}/{len(preferred):,}"

    )


# ==================================================
# STEP 9: CREATE GEOGRAPHIC SAMPLING GROUPS
# ==================================================

preferred["lat_group"] = (

    np.floor(preferred["center_latitude"] / 5)

    * 5

).astype(int)

preferred["lon_group"] = (

    np.floor(preferred["center_longitude"] / 5)

    * 5

).astype(int)

preferred["geographic_group"] = (

    preferred["lat_group"].astype(str)

    + "_"

    + preferred["lon_group"].astype(str)

)

# Stratify by year and geographical group.

preferred["sampling_group"] = (

    preferred["start_year"].astype(str)

    + "_"

    + preferred["geographic_group"]

)


# ==================================================
# STEP 10: SELECT 100 PILOT EVENTS
# ==================================================

rng = np.random.default_rng(RANDOM_SEED)

pilot_parts = []

# Include both four-day candidates and events
# with only three consecutive observed days.

for category, quota in [

    ("Four_Day_Candidate", 80),

    ("Three_Day_Candidate", 20)

]:

    subset = preferred[

        preferred["screening_status"] == category

    ].copy()

    if subset.empty:
        continue

    groups = [

        group.sample(

            frac=1,

            random_state=RANDOM_SEED

        )

        for _, group in subset.groupby("sampling_group")

    ]

    order = rng.permutation(len(groups))

    selected_indices = []

    depth = 0

    target = min(quota, len(subset))

    while len(selected_indices) < target:

        added = False

        for group_index in order:

            group = groups[group_index]

            if depth < len(group):

                selected_indices.append(

                    group.index[depth]

                )

                added = True

            if len(selected_indices) >= target:
                break

        if not added:
            break

        depth += 1

    pilot_parts.append(

        subset.loc[selected_indices]

    )

if not pilot_parts:

    raise RuntimeError(
        "No suitable pilot events were found."
    )

pilot = pd.concat(pilot_parts).drop_duplicates(
    subset=["event_id"]
)

# Fill remaining places if one category has
# insufficient candidates.

remaining = preferred[

    ~preferred["event_id"].isin(pilot["event_id"])

]

needed = min(

    PILOT_SIZE - len(pilot),

    len(remaining)

)

if needed > 0:

    pilot = pd.concat([

        pilot,

        remaining.sample(

            n=needed,

            random_state=RANDOM_SEED

        )

    ])

pilot = pilot.sort_values(

    ["start_year", "start_time"]

)


# ==================================================
# STEP 11: GENERATE YEARLY SUMMARY
# ==================================================

summary = (

    events.groupby("start_year")

    .agg(

        total_events=("event_id", "size"),

        flagged_events=("requires_review", "sum"),

        four_day_windows=("four_day_windows", "sum"),

        three_day_input_windows=(

            "three_day_input_windows", "sum"

        )

    )

    .reset_index()

)

preferred_counts = (

    preferred.groupby("start_year")

    .size()

)

summary["preferred_events"] = (

    summary["start_year"]

    .map(preferred_counts)

    .fillna(0)

    .astype(int)

)

pilot_counts = (

    pilot.groupby("start_year")

    .size()

)

summary["pilot_events"] = (

    summary["start_year"]

    .map(pilot_counts)

    .fillna(0)

    .astype(int)

)


# ==================================================
# STEP 12: SAVE OUTPUTS
# ==================================================

events.to_parquet(

    OUTPUT_FILE,

    compression="zstd",

    index=False

)

pilot.to_csv(

    PILOT_FILE,

    index=False

)

summary.to_csv(

    SUMMARY_FILE,

    index=False

)


# ==================================================
# STEP 13: FINAL REPORT
# ==================================================

print("\n" + "=" * 70)

print("FINAL EVENT SCREENING SUMMARY")

print("=" * 70)

print(f"Original candidate events: {len(events):,}")

print(

    "Events requiring review:",

    f"{events['requires_review'].sum():,}"

)

print(

    f"Preferred candidate events: {len(preferred):,}"

)

print(

    "Preferred four-day events:",

    f"{len(four_day_candidates):,}"

)

print(

    "Potential four-day training windows:",

    f"{preferred['four_day_windows'].sum():,}"

)

print(

    "Potential three-day input windows:",

    f"{preferred['three_day_input_windows'].sum():,}"

)

print(f"Selected pilot events: {len(pilot):,}")

print(

    "Pilot geographical groups:",

    pilot["geographic_group"].nunique()

)

print("\n========== YEARLY SUMMARY ==========")

print(summary.to_string(index=False))

print("\n========== PILOT EVENT DISTRIBUTION ==========")

print(

    pilot["screening_status"]

    .value_counts()

    .to_string()

)

print("\nSaved screened events:", OUTPUT_FILE)

print("Saved pilot events:", PILOT_FILE)

print("Saved summary:", SUMMARY_FILE)

print("=" * 70)

print("EVENT SCREENING COMPLETED")