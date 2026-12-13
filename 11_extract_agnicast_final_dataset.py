import argparse
import ee
import h5py
import json
import time
import numpy as np
import pandas as pd

from pathlib import Path

from tqdm import tqdm


# ==========================================================
# STEP 1: CONFIGURATION
# ==========================================================

PROJECT_ID = "gen-lang-client-0817614706"

BASE_DIR = Path.home() / "Desktop" / "AgniCast"

PROCESSED_DIR = BASE_DIR / "Processed_Data"

parser = argparse.ArgumentParser()
parser.add_argument("--count", type=int, default=1000)
args = parser.parse_args()
OUTPUT_DIR = BASE_DIR / "Model_Dataset" / "Common_1km_V5" / str(args.count)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PILOT_FILE = PROCESSED_DIR / "Pilot_100_Events.csv"

DETECTIONS_FILE = (
    PROCESSED_DIR / "Wildfire_Event_Detections.parquet"
)

OUTPUT_FILE = OUTPUT_DIR / "AgniCast_Final_VIIRS.h5"

SUMMARY_FILE = OUTPUT_DIR / "Final_Extraction_Report.csv"

METADATA_FILE = OUTPUT_DIR / "Dataset_Metadata.json"

PATCH_SIZE = 64
SCALE = 1000.0

INPUT_DAYS = 3

NODATA = -9999.0

MAX_RETRIES = 3

MIN_TARGET_COVERAGE = 0.70

MAX_BURN_UNCERTAINTY = 3

# Use an equal-area projection for accurate pixel-area
# calculations. The WKT definition avoids depending on
# Earth Engine's recognition of a particular EPSG alias.

CRS = "EPSG:3857"
TEST_MODE = False
TEST_IDS = ["AGNI_0000977", "AGNI_0039243", "AGNI_0134425"]

# ==========================================================
# STEP 2: INITIALIZE GOOGLE EARTH ENGINE
# ==========================================================

try:

    ee.Initialize(project=PROJECT_ID)

except Exception:

    ee.Authenticate()

    ee.Initialize(project=PROJECT_ID)

print("Google Earth Engine initialized.")


# ==========================================================
# STEP 3: LOAD EXISTING FIRE DATA
# ==========================================================

pilot = pd.read_csv(PILOT_FILE)
if args.count < len(pilot):
    raise ValueError("Use count >= 100 to preserve pilot samples")
screened = pd.read_parquet(PROCESSED_DIR / "Screened_Wildfire_Events.parquet")
pool = screened[screened.screening_status.isin(["Four_Day_Candidate", "Three_Day_Candidate"]) & ~screened.event_id.isin(pilot.event_id)].copy()
pool = pool.sample(frac=1, random_state=42)
pool["lat_bin"] = np.floor(pool.center_latitude / 5)
pool["lon_bin"] = np.floor(pool.center_longitude / 5)
pool["geo_rank"] = pool.groupby(["start_year", "lat_bin", "lon_bin"]).cumcount()
pool = pool.sort_values("geo_rank", kind="stable")
pool["year_rank"] = pool.groupby("start_year").cumcount()
extra = pool.sort_values(["year_rank", "start_year"]).head(args.count-len(pilot))
pilot = pd.concat([pilot, extra], ignore_index=True)
if len(pilot) != args.count or pilot.event_id.duplicated().any():
    raise RuntimeError("Insufficient unique candidates")
manifest = OUTPUT_DIR / "Selected_Events.csv"
if manifest.exists():
    if pd.read_csv(manifest).event_id.tolist() != pilot.event_id.tolist():
        raise RuntimeError("Selection changed; use a fresh output directory")
else:
    pilot.to_csv(manifest, index=False)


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

detections["datetime_utc"] = pd.to_datetime(
    detections["datetime_utc"],
    utc=True
)

detections["date"] = (
    detections["datetime_utc"].dt.floor("D")
)

if TEST_MODE:

    pilot = pilot[pilot.event_id.isin(TEST_IDS)].copy()
    if len(pilot) != len(TEST_IDS):
        raise RuntimeError("Missing preflight events")

print(f"Pilot events: {len(pilot)}")

pilot_ids = set(pilot["event_id"])

detections = detections[
    detections["event_id"].isin(pilot_ids)
].copy()

event_groups = {
    event_id: group.copy()
    for event_id, group in detections.groupby("event_id")
}


# ==========================================================
# STEP 4: LOAD SATELLITE DATA COLLECTIONS
# ==========================================================

burn_collection = ee.ImageCollection(
    "MODIS/061/MCD64A1"
)

weather_collection = ee.ImageCollection(
    "ECMWF/ERA5_LAND/HOURLY"
)

vegetation_collection = ee.ImageCollection(
    "MODIS/061/MOD13Q1"
)

reflectance_collection = ee.ImageCollection(
    "MODIS/061/MOD09GA"
)

landcover_collection = ee.ImageCollection(
    "MODIS/061/MCD12Q1"
)

terra_fire = ee.ImageCollection(
    "MODIS/061/MOD14A1"
)

aqua_fire = ee.ImageCollection(
    "MODIS/061/MYD14A1"
)

elevation = ee.Image(
    "USGS/SRTMGL1_003"
).select("elevation")

terrain = ee.Terrain.products(elevation)

# ==========================================================
# STEP 5: DEFINE FEATURE NAMES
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
# STEP 6: SAFE EMPTY IMAGE
# ==========================================================

def empty_image(names):

    return (
        ee.Image.constant([0] * len(names))
        .rename(names)
        .toFloat()
        .updateMask(ee.Image.constant(0))
    )


def safe_collection(collection, names):

    def standardize(image):

        return (
            ee.Image(image)
            .select(names)
            .toFloat()
        )

    standardized = (
        ee.ImageCollection(collection)
        .map(standardize)
    )

    fallback = ee.ImageCollection.fromImages(
        [empty_image(names)]
    )

    return standardized.merge(fallback)
# ==========================================================
# STEP 7: CREATE FIXED SPATIAL GRID
# ==========================================================

# All geographic transformations are performed by Earth Engine.
PROJECTION = ee.Projection(CRS)

def project_points(frame):
    frame = frame.reset_index(drop=True).copy()
    features = [ee.Feature(ee.Geometry.Point([float(lon), float(lat)]), {"i": i})
                for i, (lon, lat) in enumerate(zip(frame.longitude, frame.latitude))]
    def project(f):
        xy = f.geometry().transform(PROJECTION, 1).coordinates()
        return ee.Feature(None, {"i": f.get("i"), "x": xy.get(0), "y": xy.get(1)})
    result = ee.FeatureCollection(features).map(project).getInfo()["features"]
    xy = {int(f["properties"]["i"]): (f["properties"]["x"], f["properties"]["y"]) for f in result}
    if len(xy) != len(frame):
        raise RuntimeError("Incomplete coordinate transformation")
    frame["x"], frame["y"] = np.asarray([xy[i] for i in range(len(frame))]).T
    if not np.isfinite(frame[["x", "y"]].to_numpy()).all():
        raise RuntimeError("Nonfinite projected coordinates")
    return frame

def create_grid(history):
    x, y = history.x.mean(), history.y.mean()
    xmin = np.floor(x / SCALE) * SCALE - PATCH_SIZE // 2 * SCALE
    ymax = np.floor(y / SCALE) * SCALE + PATCH_SIZE // 2 * SCALE
    return {"dimensions": {"width": PATCH_SIZE, "height": PATCH_SIZE},
            "affineTransform": {"scaleX": SCALE, "shearX": 0, "translateX": float(xmin),
                "shearY": 0, "scaleY": -SCALE, "translateY": float(ymax)}, "crsCode": CRS}

def verify_grid(grid, target_date, history):
    a = grid["affineTransform"]
    proj = ee.Projection(CRS, [SCALE, 0, a["translateX"], 0, -SCALE, a["translateY"]])
    indices = ee.Image.pixelCoordinates(proj).toDouble()
    arr = download_array(indices, ["x", "y"], grid)
    rr, cc = np.indices((PATCH_SIZE, PATCH_SIZE))
    ok = np.isclose(arr[0], cc+.5, atol=1e-5, rtol=0) & np.isclose(arr[1], rr+.5, atol=1e-5, rtol=0)
    if not ok.all():
        raise RuntimeError(f"Grid pixel centers mismatch: {ok.sum()}/{ok.size}; first={arr[:,0,0]}")
    # Sample original geographic VIIRS points, not locally inverted coordinates.
    features = []
    expected = {}
    for i, row in enumerate(history.itertuples()):
        c = (row.x-a["translateX"])/SCALE
        r = (a["translateY"]-row.y)/SCALE
        if 0 <= c < PATCH_SIZE and 0 <= r < PATCH_SIZE:
            expected[i] = (int(np.floor(c)), int(np.floor(r)))
            features.append(ee.Feature(ee.Geometry.Point([float(row.longitude), float(row.latitude)]), {"i": i}))
    if not features:
        raise RuntimeError("No historical detections inside patch")
    samples = indices.sampleRegions(collection=ee.FeatureCollection(features), properties=["i"], projection=proj, geometries=False).getInfo()["features"]
    matches = 0
    for f in samples:
        p = f["properties"]
        c,r = expected[int(p["i"])]
        matches += int(np.isclose(p["x"], c+.5, atol=1e-5, rtol=0) and np.isclose(p["y"], r+.5, atol=1e-5, rtol=0))
    if matches != len(expected) or len(samples) != len(expected):
        raise RuntimeError(f"Original VIIRS geographic samples: {matches}/{len(expected)}")
    print(f"Grid: {ok.sum()}/{ok.size}; geographic VIIRS samples: {matches}/{len(expected)}")
    return {"grid_pixels_verified": int(ok.sum()), "geographic_samples_verified": matches,
            "geographic_samples_expected": len(expected), "history_detections_outside": len(history)-len(expected)}


# ==========================================================
# STEP 8: DIRECT RASTER EXTRACTION
# ==========================================================

def download_array(image, bands, grid):

    image = (

        image.select(bands)

        .toFloat()

        .unmask(NODATA, False)

    )

    for attempt in range(MAX_RETRIES):

        try:

            result = ee.data.computePixels({

                "expression": image,

                "fileFormat": "NUMPY_NDARRAY",

                "grid": grid,

                "bandIds": bands

            })

            array = np.stack(

                [result[band] for band in bands],

                axis=0

            ).astype(np.float32)

            expected_shape = (

                len(bands),

                PATCH_SIZE,

                PATCH_SIZE

            )

            if array.shape != expected_shape:

                raise ValueError(
                    f"Unexpected shape: {array.shape}"
                )

            return array

        except Exception as error:

            if attempt == MAX_RETRIES - 1:

                raise RuntimeError(
                    f"Raster extraction failed: {error}"
                )

            time.sleep(5 * (attempt + 1))


# ==========================================================
# STEP 9: FIND VALID INPUT WINDOWS
# ==========================================================

def find_windows(event_data):

    days = sorted(
        event_data["date"].unique()
    )

    day_set = set(days)

    windows = []

    for start in days:

        start = pd.Timestamp(start)

        inputs = [

            start + pd.Timedelta(days=i)

            for i in range(INPUT_DAYS)

        ]

        if all(day in day_set for day in inputs):

            target = inputs[-1] + pd.Timedelta(days=1)

            if target.year > 2025:
                continue

            windows.append({

                "input_dates": inputs,

                "target_date": target,

                "target_viirs_observed": (
                    target in day_set
                )

            })

    return windows


# ==========================================================
# STEP 10: CORRECTED MCD64A1 BURNED-AREA TARGET
# ==========================================================

def burned_area_image(target_date):

    date = ee.Date(
        target_date.strftime("%Y-%m-%d")
    )

    month_start = ee.Date.fromYMD(
        date.get("year"),
        date.get("month"),
        1
    )

    month_end = month_start.advance(1, "month")

    names = [
        "BurnDate",
        "Uncertainty",
        "QA",
        "FirstDay",
        "LastDay"
    ]

    collection = burn_collection.filterDate(
        month_start,
        month_end
    )

    image = ee.Image(
        safe_collection(collection, names).first()
    )

    # ------------------------------------------------------
    # 1. Extract original bands
    # ------------------------------------------------------

    # Masked BurnDate pixels are provisionally assigned zero.
    # QA and mapping-period information determine validity.

    burn_date = (
        image.select("BurnDate")
        .toInt16()
        .unmask(0, False)
    )

    uncertainty = (
        image.select("Uncertainty")
        .toInt16()
        .unmask(999, False)
    )

    qa = (
        image.select("QA")
        .toInt16()
        .unmask(0, False)
    )

    first_day = (
        image.select("FirstDay")
        .toInt16()
        .unmask(-1, False)
    )

    last_day = (
        image.select("LastDay")
        .toInt16()
        .unmask(-1, False)
    )

    doy = date.getRelative("day", "year").add(1)

    # ------------------------------------------------------
    # 2. Decode QA flags
    # ------------------------------------------------------

    land = qa.bitwiseAnd(1).neq(0)

    valid_observations = (
        qa.bitwiseAnd(2).neq(0)
    )

    full_period = (
        qa.bitwiseAnd(4).eq(0)
    )

    # Bits 5-7: special condition codes
    # associated with unburned pixels.

    special_condition = (
        qa.rightShift(5).bitwiseAnd(7)
    )

    normal_unburned_condition = (
        special_condition.eq(0)
    )

    # ------------------------------------------------------
    # 3. Validate observation period
    # ------------------------------------------------------

    period_available = (
        first_day.gte(1)
        .And(first_day.lte(366))
        .And(last_day.gte(1))
        .And(last_day.lte(366))
    )

    normal_period = first_day.lte(last_day)

    normal_coverage = (
        first_day.lte(doy)
        .And(last_day.gte(doy))
    )

    wrapped_coverage = (
        first_day.lte(doy)
        .Or(last_day.gte(doy))
    )

    coverage = (
        normal_period.And(normal_coverage)
        .Or(
            normal_period.Not()
            .And(wrapped_coverage)
        )
        .And(period_available)
    )

    # ------------------------------------------------------
    # 4. Establish valid observations
    # ------------------------------------------------------

    valid = (
        land
        .And(valid_observations)
        .And(coverage)
        .And(burn_date.gte(0))
        .And(burn_date.lte(366))
    )

    # Exclude unburned pixels carrying special QA conditions.

    valid = valid.And(
        burn_date.gt(0)
        .Or(normal_unburned_condition)
    )

    # ------------------------------------------------------
    # 5. Identify burn progression
    # ------------------------------------------------------

    new_burn = burn_date.eq(doy)

    previously_burned = (
        burn_date.gt(0)
        .And(burn_date.lt(doy))
    )

    # ------------------------------------------------------
    # 6. Apply burn-date uncertainty
    # ------------------------------------------------------

    reliable_positive = (
        new_burn.Not()
        .Or(
            uncertainty.lte(
                MAX_BURN_UNCERTAINTY
            )
        )
    )

    # Previously burned pixels remain valid observations.
    # They are not newly burned on the prediction date.

    target_valid = (
        valid
        .And(reliable_positive)
        .And(burn_date.eq(0).Or(new_burn).Or(burn_date.subtract(doy).abs().gt(uncertainty)))
        .unmask(0, False)
    )

    # ------------------------------------------------------
    # 7. Construct prediction target
    # ------------------------------------------------------

    newly_burned = (
        new_burn
        .updateMask(target_valid)
        .rename("newly_burned")
    )

    uncertainty_output = (
        uncertainty
        .updateMask(
            new_burn
            .And(valid)
            .And(uncertainty.lt(999))
        )
        .rename("burn_uncertainty")
    )

    previous_burn_output = (
        previously_burned
        .updateMask(valid)
        .rename("previously_burned")
    )

    # ------------------------------------------------------
    # 8. Return final target bands
    # ------------------------------------------------------

    return ee.Image.cat([

        newly_burned,

        target_valid.rename("target_valid"),

        uncertainty_output,

        previous_burn_output

    ]).toFloat()
# ==========================================================
# STEP 11: WEATHER FEATURES
# ==========================================================

def weather_image(day):

    date = ee.Date(day.strftime("%Y-%m-%d"))

    end = date.advance(1, "day")

    weather = weather_collection.filterDate(
        date, end
    )

    names = [

        "temperature_2m",

        "dewpoint_temperature_2m",

        "u_component_of_wind_10m",

        "v_component_of_wind_10m",

        "volumetric_soil_water_layer_1"

    ]

    weather = safe_collection(weather, names)

    def calculate_hourly(image):

        temp = (

            image.select("temperature_2m")

            .subtract(273.15)

        )

        dew = (

            image.select("dewpoint_temperature_2m")

            .subtract(273.15)

        )

        u = image.select(
            "u_component_of_wind_10m"
        )

        v = image.select(
            "v_component_of_wind_10m"
        )

        wind_speed = (

            u.pow(2)

            .add(v.pow(2))

            .sqrt()

        )

        saturation = (

            temp.multiply(17.27)

            .divide(temp.add(237.3))

            .exp()

            .multiply(0.6108)

        )

        actual = (

            dew.multiply(17.27)

            .divide(dew.add(237.3))

            .exp()

            .multiply(0.6108)

        )

        humidity = (

            actual.divide(saturation)

            .multiply(100)

            .clamp(0, 100)

        )

        vpd = saturation.subtract(actual).max(0)

        soil = image.select(
            "volumetric_soil_water_layer_1"
        )

        return ee.Image.cat([

            temp.rename("temperature_c"),

            u.rename("wind_u"),

            v.rename("wind_v"),

            wind_speed.rename("wind_speed"),

            humidity.rename("relative_humidity"),

            vpd.rename("vapour_pressure_deficit"),

            soil.rename("soil_moisture")

        ])

    hourly = weather.map(calculate_hourly)

    means = hourly.mean()

    maximum_temperature = (

        hourly.select("temperature_c")

        .max()

        .rename("maximum_temperature_c")

    )

    # ERA5-Land hourly precipitation is associated
    # with the preceding accumulation interval.

    def rainfall(start, finish):

        rain = weather_collection.filterDate(

            start.advance(1, "hour"),

            finish.advance(1, "hour")

        )

        rain = safe_collection(

            rain,

            ["total_precipitation_hourly"]

        )

        return (

            rain.sum()

            .max(0)

            .multiply(1000)

        )

    daily_rain = rainfall(

        date,

        end

    ).rename("precipitation_mm")

    seven_day_rain = rainfall(

        date.advance(-6, "day"),

        end

    ).rename("precipitation_7day_mm")

    return ee.Image.cat([

        means,

        maximum_temperature,

        daily_rain,

        seven_day_rain

    ]).toFloat()


# ==========================================================
# STEP 12: HISTORICAL VEGETATION FEATURES
# ==========================================================

def vegetation_image(day):

    date = ee.Date(day.strftime("%Y-%m-%d"))

    collection = vegetation_collection.filterDate(
        date.advance(-64, "day"),
        date.advance(-15, "day")
    )

    def prepare(image):

        good_quality = (
            image.select("SummaryQA").lte(1)
        )

        ndvi = (
            image.select("NDVI")
            .multiply(0.0001)
            .updateMask(good_quality)
            .rename("NDVI")
            .toFloat()
        )

        return ndvi.copyProperties(
            image,
            ["system:time_start"]
        )

    prepared = collection.map(prepare)

    fallback = (
        empty_image(["NDVI"])
        .set("system:time_start", 0)
    )

    return (
        prepared
        .merge(
            ee.ImageCollection.fromImages([fallback])
        )
        .sort("system:time_start")
        .mosaic()
        .rename("NDVI")
        .toFloat()
    )
# ==========================================================
# STEP 13: NDMI AND NBR
# ==========================================================

def spectral_indices(day):

    date = ee.Date(day.strftime("%Y-%m-%d"))

    collection = reflectance_collection.filterDate(

        date.advance(-6, "day"),

        date.advance(1, "day")

    )

    def calculate(image):

        qa = image.select("state_1km").toInt()

        clear = qa.bitwiseAnd(3).eq(0)

        no_shadow = qa.bitwiseAnd(4).eq(0)

        nir = (

            image.select("sur_refl_b02")

            .multiply(0.0001)

        )

        swir1 = (

            image.select("sur_refl_b06")

            .multiply(0.0001)

        )

        swir2 = (

            image.select("sur_refl_b07")

            .multiply(0.0001)

        )

        ndmi = (

            nir.subtract(swir1)

            .divide(nir.add(swir1))

            .updateMask(nir.add(swir1).abs().gt(0.0001))

            .rename("NDMI")

        )

        nbr = (

            nir.subtract(swir2)

            .divide(nir.add(swir2))

            .updateMask(nir.add(swir2).abs().gt(0.0001))

            .rename("NBR")

        )

        return (
    ee.Image.cat([ndmi, nbr])
    .updateMask(clear.And(no_shadow))
    .updateMask(nir.gte(0))
    .updateMask(swir1.gte(0))
    .updateMask(swir2.gte(0))
    .toFloat()
)
    prepared = collection.map(calculate)

    return safe_collection(

        prepared,

        ["NDMI", "NBR"]

    ).median()


# ==========================================================
# STEP 14: STATIC ENVIRONMENTAL FEATURES
# ==========================================================

def static_image(year):

    # Use previous-year land cover.

    source_year = year - 1

    landcover = landcover_collection.filter(

        ee.Filter.calendarRange(

            source_year,

            source_year,

            "year"

        )

    )

    lc = ee.Image(

        safe_collection(

            landcover,

            ["LC_Type1"]

        ).first()

    ).rename("landcover")

    aspect = (

        terrain.select("aspect")

        .multiply(np.pi / 180)

    )

    return ee.Image.cat([

        elevation.rename("elevation"),

        terrain.select("slope"),

        aspect.sin().rename("aspect_sin"),

        aspect.cos().rename("aspect_cos"),

        lc

    ]).toFloat()


# ==========================================================
# STEP 15: MODIS FIRE OBSERVATION COVERAGE
# ==========================================================

def fire_coverage_image(day):

    date = ee.Date(day.strftime("%Y-%m-%d"))

    end = date.advance(1, "day")

    collection = (

        terra_fire.filterDate(date, end)

        .merge(aqua_fire.filterDate(date, end))

    )

    def prepare(image):

        mask = image.select("FireMask")

        return (

            mask.eq(5)

            .Or(mask.gte(7).And(mask.lte(9)))

            .rename("fire_observed")

        )

    prepared = collection.map(prepare)

    return (

        safe_collection(

            prepared,

            ["fire_observed"]

        )

        .max()

        .unmask(0)

    )


# ==========================================================
# STEP 16: RASTERIZE EXISTING VIIRS DETECTIONS
# ==========================================================

def rasterize_viirs(event_data, day, grid):

    subset = event_data[

        event_data["date"] == day

    ]

    fire = np.zeros(

        (PATCH_SIZE, PATCH_SIZE),

        dtype=np.float32

    )

    frp = np.zeros_like(fire)

    if subset.empty:

        return fire, frp

    x = subset["x"].to_numpy()
    y = subset["y"].to_numpy()

    affine = grid["affineTransform"]

    xmin = affine["translateX"]

    ymax = affine["translateY"]

    cols = np.floor(

        (x - xmin) / SCALE

    ).astype(int)

    rows = np.floor(

        (ymax - y) / SCALE

    ).astype(int)

    valid = (

        (rows >= 0)

        & (rows < PATCH_SIZE)

        & (cols >= 0)

        & (cols < PATCH_SIZE)

    )

    rows = rows[valid]

    cols = cols[valid]

    frp_values = (

        subset["frp"]

        .to_numpy(dtype=np.float32)[valid]

    )

    fire[rows, cols] = 1

    # Maximum FRP per pixel avoids summing
    # repeated satellite observations.

    np.maximum.at(

        frp,

        (rows, cols),

        frp_values

    )

    return fire, frp


# ==========================================================
# STEP 17: ASSESS TARGET QUALITY
# ==========================================================

def assess_target(target):

    burned = target[0]

    valid = target[1] == 1

    uncertainty = target[2]

    positives = (burned == 1) & valid

    positive_pixels = int(positives.sum())

    valid_fraction = float(valid.mean())

    area_km2 = (

        positive_pixels * SCALE * SCALE / 1e6

    )

    positive_uncertainty = uncertainty[positives]

    mean_uncertainty = (

        float(positive_uncertainty.mean())

        if positive_pixels > 0

        else np.nan

    )

    return {

        "valid_fraction": valid_fraction,

        "newly_burned_pixels": positive_pixels,

        "newly_burned_area_km2": area_km2,

        "mean_burn_uncertainty_days": mean_uncertainty

    }


# ==========================================================
# STEP 18: EXTRACT ONE PILOT EVENT
# ==========================================================

def extract_event(event):

    event_id = event["event_id"]

    event_data = event_groups.get(event_id)

    if event_data is None:

        return None, {

            "event_id": event_id,

            "status": "No_VIIRS_Data"

        }

    windows = find_windows(event_data)

    if not windows:

        return None, {

            "event_id": event_id,

            "status": "No_Valid_Input_Window"

        }

    # Use the first available three-day history.
    # Do not choose a window based on its target.

    window = windows[0]

    input_dates = window["input_dates"]

    target_date = window["target_date"]

    # Calculate patch center from input observations
    # only, avoiding future event location leakage.

    history = event_data[

        event_data["date"].isin(input_dates)

    ]

    latitude = float(history["latitude"].mean())

    longitude = float(history["longitude"].mean())

    event_data = project_points(event_data[event_data["date"].isin(input_dates)])
    history = event_data
    grid = create_grid(history)
    registration = verify_grid(grid, target_date, history)

    try:
        target = download_array(burned_area_image(target_date), TARGET_FEATURES, grid)
    except Exception as exc:
        print(f"{event_id}: supplementary MODIS unavailable: {exc}")
        target = np.zeros((4,64,64), dtype=np.float32)
        target[2] = NODATA

    quality = assess_target(target)

    report = {

        "event_id": event_id,

        "year": input_dates[0].year,

        "latitude": latitude,

        "longitude": longitude,

        "input_start": input_dates[0].strftime("%Y-%m-%d"),

        "input_end": input_dates[-1].strftime("%Y-%m-%d"),

        "target_date": target_date.strftime("%Y-%m-%d"),

        "target_viirs_observed": (
            window["target_viirs_observed"]
        ),

        **registration,
        **quality

    }



    static = download_array(

        static_image(input_dates[0].year),

        STATIC_FEATURES,

        grid

    )

    dynamic_days = []

    observation_masks = []

    for day in input_dates:

        environmental_image = ee.Image.cat([

            weather_image(day),

            vegetation_image(day),

            spectral_indices(day),

            fire_coverage_image(day)

        ])

        environmental_bands = (

            DYNAMIC_FEATURES[2:]

            + ["fire_observed"]

        )

        environmental = download_array(

            environmental_image,

            environmental_bands,

            grid

        )

        fire, frp = rasterize_viirs(

            event_data,

            day,

            grid

        )

        dynamic = np.concatenate([

            fire[np.newaxis],

            frp[np.newaxis],

            environmental[:-1]

        ], axis=0)

        dynamic_days.append(dynamic)

        observation_masks.append(

            environmental[-1] == 1

        )

    dynamic = np.stack(dynamic_days)

    observation_masks = np.stack(

        observation_masks

    ).astype(np.uint8)

    report["dynamic_missing_fraction"] = float(

        (dynamic == NODATA).mean()

    )

    report["static_missing_fraction"] = float(

        (static == NODATA).mean()

    )

    report["status"] = (

        "Candidate_Positive"

        if quality["newly_burned_pixels"] > 0

        else "Candidate_Zero_Burn"

    )

    return {

        "dynamic": dynamic,

        "static": static,

        "target": target,

        "modis_fire_coverage": observation_masks,

        "dates": [

            day.strftime("%Y-%m-%d")

            for day in input_dates

        ],

        "grid": grid

    }, report


# ==========================================================
# STEP 19: HDF5 STORAGE FUNCTION
# ==========================================================

def save_event(h5, event_id, data, report):

    events_group = h5.require_group("events")

    temporary_name = "_tmp_" + event_id

    if temporary_name in events_group:

        del events_group[temporary_name]

    group = events_group.create_group(

        temporary_name

    )

    for name in [

        "dynamic",

        "static",

        "target",

        "modis_fire_coverage", "modis_candidate_target"

    ]:

        group.create_dataset(

            name,

            data=data[name],

            compression="gzip",

            compression_opts=4,

            shuffle=True

        )

    group.create_dataset(

        "input_dates",

        data=np.asarray(

            data["dates"],

            dtype="S10"

        )

    )

    group.attrs["grid"] = json.dumps(

        data["grid"]

    )

    group.attrs["report"] = json.dumps(

        report,

        default=str

    )

    if event_id in events_group:

        del events_group[event_id]

    events_group.move(

        temporary_name,

        event_id

    )

    h5.flush()



from pyproj import Transformer
KEY=["datetime_utc","latitude","longitude"]
TRANS=Transformer.from_crs(4326,3857,always_xy=True)
def load(path,event=False):
    d=pd.read_parquet(path,columns=KEY+(['event_id'] if event else []))
    d['datetime_utc']=pd.to_datetime(d.datetime_utc,utc=True)
    d=d.dropna(subset=KEY).copy()
    d['day']=d.datetime_utc.dt.floor('D')
    return d

def raster(d,a):
    x,y=TRANS.transform(d.longitude.to_numpy(),d.latitude.to_numpy())
    c=np.floor((x-a['translateX'])/a['scaleX']).astype(int)
    r=np.floor((y-a['translateY'])/a['scaleY']).astype(int)
    ok=(r>=0)&(r<64)&(c>=0)&(c<64)
    m=np.zeros((64,64),bool); m[r[ok],c[ok]]=True
    return m,int((~ok).sum())

def make_target(history,future,all_future,other_future,wild):
    # Predict new detections relative to the three-day observed footprint.
    # Zeros mean no recorded detection, not verified absence of combustion.
    positive=future & ~history
    negative=wild & ~history & ~all_future
    # Shared cells cannot be attributed uniquely to the selected event.
    positive &= ~other_future
    valid=positive|negative
    y=np.full(history.shape,-9999.,dtype=np.float32)
    y[valid]=positive[valid]
    return np.stack([y,valid.astype(np.float32),future.astype(np.float32),history.astype(np.float32)])


all_points = load(PROCESSED_DIR / "VIIRS_India_Cleaned.parquet").sort_values("day").set_index("day")

def attach_target(eid, data, report):
    a = data["grid"]["affineTransform"]
    day = pd.Timestamp(report["target_date"], tz="UTC")
    start = pd.Timestamp(report["input_start"], tz="UTC")
    selected = event_groups[eid].rename(columns={"date":"day"})
    for i in range(3):
        m, _ = raster(selected[selected.day == start + pd.Timedelta(days=i)], a)
        if not np.array_equal(m, data["dynamic"][i,0]==1):
            raise RuntimeError("Historical VIIRS alignment mismatch")
    history = (data["dynamic"][:,0]==1).any(axis=0)
    future_points = selected[selected.day==day]
    future, outside = raster(future_points,a)
    nearby = all_points.loc[day:day].reset_index()
    all_future,_ = raster(nearby,a)
    if np.any(future & ~all_future):
        raise RuntimeError("Event detections missing from cleaned records")
    other = nearby.merge(future_points[KEY].drop_duplicates(),on=KEY,how="left",indicator=True)
    other_future,_ = raster(other[other._merge=="left_only"],a)
    data["modis_candidate_target"] = data["target"]
    data["target"] = make_target(history,future,all_future,other_future,np.isin(data["static"][4],np.arange(1,11)))
    report.update(positive_pixels=int((data["target"][0]==1).sum()), negative_pixels=int((data["target"][0]==0).sum()), outside_target_detections=outside, year=day.year)
    report["status"] = "Positive" if report["positive_pixels"] else "Zero_Progression_Candidate"
    return data,report

metadata = dict(dataset_name="AgniCast Final VIIRS", region="India", start_year=2015,end_year=2025,patch_size=64,spatial_resolution_m=1000,input_days=3,prediction_horizon_hours=24,nodata=NODATA,crs_code=CRS,dynamic_features=DYNAMIC_FEATURES,static_features=STATIC_FEATURES,target_features=["newly_detected_active_fire","target_valid","next_day_event_fire","historical_fire_footprint"],original_target_features=TARGET_FEATURES,negative_observation_coverage_verified=False,label_status="observed_detection_proxy",target_description="New selected-event detections outside three-day footprint; negative means recorded non-detection, not confirmed absence",sampling="Retrospective event screening; one first three-day window per event; reused pilot MODIS-screened samples flagged")
METADATA_FILE.write_text(json.dumps(metadata,indent=2))
reports = {}
if SUMMARY_FILE.exists():
    reports = {r["event_id"]:r for r in pd.read_csv(SUMMARY_FILE).to_dict("records")}

def checkpoint():
    pd.DataFrame(list(reports.values())).to_csv(SUMMARY_FILE,index=False)

pilot_path = BASE_DIR / "Model_Dataset" / "Common_1km_V5" / "100" / "AgniCast_VIIRS_Progression.h5"
if not pilot_path.exists():
    raise FileNotFoundError(pilot_path)
start_time = time.time()
with h5py.File(OUTPUT_FILE,"a") as h5, h5py.File(pilot_path,"r") as old:
    if "metadata" in h5.attrs and json.loads(h5.attrs["metadata"]) != metadata:
        raise RuntimeError("Existing output metadata differs")
    h5.attrs["metadata"] = json.dumps(metadata)
    root = h5.require_group("events")
    for k in list(root):
        if k.startswith("_tmp_"): del root[k]
    failures = 0
    for _,event in tqdm(pilot.iterrows(),total=len(pilot)):
        eid = event.event_id
        if eid in root:
            reports[eid] = json.loads(root[eid].attrs["report"])
            continue
        try:
            if eid in old["events"]:
                g = old["events"][eid]
                report = json.loads(g.attrs["report"])
                data = {k:g[k][:] for k in ["dynamic","static","modis_fire_coverage"]}
                data.update(target=g["modis_candidate_target"][:],grid=json.loads(g.attrs["grid"]),dates=[x.decode() for x in g["input_dates"][:]])
                report["reused_pilot"] = True
            else:
                data,report = extract_event(event)
                report["reused_pilot"] = False
            if data is not None:
                data,report = attach_target(eid,data,report)
                save_event(h5,eid,data,report)
            reports[eid] = report
            failures = 0
            print(eid,report["status"],report.get("positive_pixels",0),flush=True)
        except Exception as exc:
            failures += 1
            reports[eid] = dict(event_id=eid,status="Extraction_Failed",error=str(exc))
            print(eid,exc,flush=True)
        checkpoint()
        if failures >= 3:
            print("Stopped after three consecutive failures; rerun to resume.")
            break
    rows = [json.loads(g.attrs["report"]) for k,g in root.items() if not k.startswith("_tmp_")]
checkpoint()
df = pd.DataFrame(rows)
summary = dict(requested=args.count,stored=len(df),failed=sum(r.get("status")=="Extraction_Failed" for r in reports.values()),negative_observation_coverage_verified=False,elapsed_minutes=round((time.time()-start_time)/60,2))
if len(df):
    df["split"] = np.select([df.year<=2022,df.year==2023],["train","validation"],default="test")
    summary.update(positive_events=int((df.positive_pixels>0).sum()),positive_pixels=int(df.positive_pixels.sum()),negative_pixels=int(df.negative_pixels.sum()),splits={k:dict(events=len(v),positive_events=int((v.positive_pixels>0).sum()),positive_pixels=int(v.positive_pixels.sum())) for k,v in df.groupby("split")})
    df.to_csv(OUTPUT_DIR/"Stored_Events.csv",index=False)
(OUTPUT_DIR/"Final_Extraction_Summary.json").write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2)); print("Saved:",OUTPUT_FILE)
