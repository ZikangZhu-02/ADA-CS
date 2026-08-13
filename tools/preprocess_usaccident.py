"""Preprocess the US Accidents CSV into the state-level archives used by ADA-CS.

This script preserves the data-generation order used for the experiments:
global cleaning and class balancing are performed before the data are split by
state, while continuous features are standardized separately within each state.
The full CSV is loaded into memory, so the process can take substantial time and
memory.
"""

import argparse
from pathlib import Path
from typing import Iterable, List

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


PAPER_STATES = ("CA", "OR", "TN", "NC")

FEATURES_TO_DROP = (
    "ID",
    "Source",
    "Start_Time",
    "End_Time",
    "End_Lat",
    "End_Lng",
    "Description",
    "Street",
    "County",
    "Zipcode",
    "City",
    "Country",
    "Timezone",
    "Airport_Code",
    "Weather_Timestamp",
    "Wind_Chill(F)",
    "Turning_Loop",
    "Sunrise_Sunset",
    "Nautical_Twilight",
    "Astronomical_Twilight",
)

CONTINUOUS_FEATURES = (
    "Temperature(F)",
    "Distance(mi)",
    "Humidity(%)",
    "Pressure(in)",
    "Visibility(mi)",
    "Wind_Speed(mph)",
    "Precipitation(in)",
    "Start_Lng",
    "Start_Lat",
    "Year",
    "Month",
    "Weekday",
    "Day",
    "Hour",
    "Minute",
)

FEATURES_TO_FILL = (
    "Temperature(F)",
    "Humidity(%)",
    "Pressure(in)",
    "Visibility(mi)",
    "Wind_Speed(mph)",
    "Precipitation(in)",
)

# A fixed order makes the generated feature layout reproducible across Python
# processes. All states are encoded together and therefore share this layout.
CATEGORICAL_FEATURES = (
    "Wind_Direction",
    "Weather_Condition",
    "Civil_Twilight",
)


def preprocess_global(data: pd.DataFrame) -> pd.DataFrame:
    """Apply the global cleaning, balancing, and encoding operations."""
    frame = data.copy()
    frame["Start_Time"] = pd.to_datetime(frame["Start_Time"], format="mixed")
    frame["Year"] = frame["Start_Time"].dt.year
    frame["Month"] = frame["Start_Time"].dt.month
    frame["Weekday"] = frame["Start_Time"].dt.weekday
    frame["Day"] = frame["Start_Time"].dt.day
    frame["Hour"] = frame["Start_Time"].dt.hour
    frame["Minute"] = frame["Start_Time"].dt.minute

    frame = frame.drop(columns=list(FEATURES_TO_DROP))
    frame = frame.drop_duplicates()
    frame = frame[frame["Pressure(in)"] != 0]
    frame = frame[frame["Visibility(mi)"] != 0]

    replacements = (
        ("Thunder|T-Storm", "Thunderstorm"),
        ("Snow|Sleet|Wintry", "Snow"),
        ("Rain|Drizzle|Shower", "Rain"),
        ("Wind|Squalls", "Windy"),
        ("Hail|Pellets", "Hail"),
        ("Fair", "Clear"),
        ("Cloud|Overcast", "Cloudy"),
        ("Mist|Haze|Fog", "Fog"),
        ("Sand|Dust", "Sand"),
        ("Smoke|Volcanic Ash", "Smoke"),
    )
    for pattern, replacement in replacements:
        frame.loc[
            frame["Weather_Condition"].str.contains(pattern, na=False),
            "Weather_Condition",
        ] = replacement
    frame.loc[
        frame["Weather_Condition"].str.contains("N/A Precipitation", na=False),
        "Weather_Condition",
    ] = np.nan

    frame["Wind_Direction"] = frame["Wind_Direction"].replace(
        {
            "CALM": "Calm",
            "VAR": "Variable",
            "East": "E",
            "North": "N",
            "South": "S",
            "West": "W",
        }
    )
    frame[list(FEATURES_TO_FILL)] = frame[list(FEATURES_TO_FILL)].fillna(
        frame[list(FEATURES_TO_FILL)].mean()
    )
    frame = frame.dropna()
    frame["Wind_Direction"] = frame["Wind_Direction"].map(
        lambda value: value if len(value) != 3 else value[1:]
    )

    frame = frame[frame["Severity"].isin((2, 3))]
    minority_size = int((frame["Severity"] == 3).sum())
    balanced = [
        frame[frame["Severity"] == severity].sample(
            n=minority_size, random_state=42
        )
        for severity in (2, 3)
    ]
    frame = pd.concat(balanced, ignore_index=True)
    frame["Severity"] = frame["Severity"] - 2

    for column in CATEGORICAL_FEATURES:
        frame[column] = frame[column].astype("category")
    frame = frame.replace({True: 1, False: 0})
    return pd.get_dummies(
        frame, columns=list(CATEGORICAL_FEATURES), drop_first=True
    )


def save_states(
    processed: pd.DataFrame, states: Iterable[str], output_dir: Path
) -> None:
    """Standardize each state and save the arrays expected by the loader."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for state in states:
        state_frame = processed[processed["State"] == state].copy()
        if state_frame.empty:
            print(f"Skipping {state}: no samples remain after preprocessing.")
            continue

        scaler = StandardScaler()
        state_frame[list(CONTINUOUS_FEATURES)] = scaler.fit_transform(
            state_frame[list(CONTINUOUS_FEATURES)]
        )
        y = state_frame["Severity"].to_numpy(dtype=np.int64)
        feature_frame = state_frame.drop(
            columns=["Severity", "State", "Start_Lat", "Start_Lng"],
            errors="ignore",
        )
        X = feature_frame.to_numpy(dtype=np.float32)
        if X.dtype == object:
            non_numeric = feature_frame.dtypes[feature_frame.dtypes == "object"]
            raise ValueError(f"Non-numeric columns detected for {state}: {non_numeric}")

        destination = output_dir / f"{state}.npz"
        np.savez_compressed(destination, X=X, y=y)
        print(
            f"Saved {destination}: X={X.shape} ({X.dtype}), "
            f"y={y.shape} ({y.dtype})"
        )


def parse_states(value: str) -> List[str]:
    states = [state.strip().upper() for state in value.split(",") if state.strip()]
    if not states:
        raise argparse.ArgumentTypeError("at least one state must be specified")
    return states


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Create state-level USAccident NPZ files for ADA-CS."
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=Path("data/USAccident/US_Accidents_March23.csv"),
        help="path to US_Accidents_March23.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/USAccident/preprocessed"),
        help="directory in which state-level NPZ files are written",
    )
    parser.add_argument(
        "--states",
        type=parse_states,
        default=list(PAPER_STATES),
        help="comma-separated states (default: CA,OR,TN,NC)",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if not args.input_csv.is_file():
        raise FileNotFoundError(f"USAccident CSV not found: {args.input_csv}")

    print(f"Loading the complete CSV from {args.input_csv} ...")
    raw = pd.read_csv(args.input_csv)
    print(f"Loaded {len(raw):,} rows; starting global preprocessing ...")
    processed = preprocess_global(raw)
    print(f"Global preprocessing retained {len(processed):,} rows.")
    save_states(processed, args.states, args.output_dir)


if __name__ == "__main__":
    main()
