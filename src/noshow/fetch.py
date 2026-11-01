"""Download the datasets into data/raw, verifying each checksum."""

from __future__ import annotations

from noshow.data import HBD_SHA256, HBD_URL, RAW_DIR, RELEASE, download

GROUP_FILES = {
    "bookings.parquet": "4a66f4857f110f3df349902a341686aea427e12077ef863055efbedf5e06ca17",
    "hotels.parquet": "a30539c5120880b93ee0cc7243372b3c2b03734228fd623423358b240b32b04d",
    "demand_forecast_rolling.parquet": (
        "93ba0a0ca7c0a753b9ef3db906ec1bc7c41c41c98793cd1fdcf88c065b2b6ec7"
    ),
}


def main() -> None:
    download(HBD_URL, RAW_DIR / "hotels.csv", HBD_SHA256)
    for name, checksum in GROUP_FILES.items():
        download(f"{RELEASE}/{name}", RAW_DIR / name, checksum)
    print(f"Données prêtes dans {RAW_DIR}")


if __name__ == "__main__":
    main()
