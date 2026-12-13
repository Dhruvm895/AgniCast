import requests
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm

# STEP 1: Configuration

START_YEAR = 2015
END_YEAR = 2025

BASE_URL = (
    "https://firms.modaps.eosdis.nasa.gov"
    "/data/country/viirs-snpp"
)

OUTPUT_DIR = Path.home() / "Desktop" / "AgniCast" / "Raw_Data" / "VIIRS"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# STEP 2: Download function

def download_year(year):

    filename = f"viirs-snpp_{year}_India.csv"
    url = f"{BASE_URL}/{year}/{filename}"

    destination = OUTPUT_DIR / filename
    temporary = destination.with_suffix(".part")

    if destination.exists():
        return f"{year}: Already downloaded"

    try:
        with requests.get(
            url,
            stream=True,
            timeout=120
        ) as response:

            response.raise_for_status()

            content_type = response.headers.get(
                "Content-Type", ""
            )

            if "text/html" in content_type:
                raise ValueError("Unexpected HTML response")

            with open(temporary, "wb") as file:
                for chunk in response.iter_content(
                    chunk_size=1024 * 1024
                ):
                    if chunk:
                        file.write(chunk)

        temporary.replace(destination)

        size_mb = destination.stat().st_size / (1024 ** 2)

        return f"{year}: Downloaded ({size_mb:.2f} MB)"

    except Exception as error:

        temporary.unlink(missing_ok=True)

        return f"{year}: FAILED - {error}"


# STEP 3: Download multiple years simultaneously

years = range(START_YEAR, END_YEAR + 1)

print("Downloading NASA VIIRS India data...")
print("Destination:", OUTPUT_DIR)

with ThreadPoolExecutor(max_workers=3) as executor:

    results = executor.map(download_year, years)

    for result in tqdm(results, total=len(years)):
        print(result)


# STEP 4: Storage summary

files = list(OUTPUT_DIR.glob("*.csv"))

total_size = sum(
    file.stat().st_size for file in files
) / (1024 ** 2)

print("\n========== DOWNLOAD SUMMARY ==========")

print("Total CSV files:", len(files))
print(f"Total storage: {total_size:.2f} MB")
print("Saved in:", OUTPUT_DIR)