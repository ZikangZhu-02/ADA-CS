import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
location_list = ["Amenity", "Bump", "Crossing", "Give_Way", "Junction", "No_Exit", 'Railway', 'Roundabout', 'Station',
                 'Stop', 'Traffic_Calming', 'Traffic_Signal']

GLOBAL_CATEGORICAL_VOCAB = {
    "Weather_Condition": [
        "Cloudy", "Fog", "Hail", "Rain", "Sand",
        "Smoke", "Snow", "Thunderstorm", "Tornado", "Windy"
    ],
    "Wind_Direction": ["E", "N", "NE", "NW", "S", "SE", "SW", "Variable", "W"],
    "Civil_Twilight": ["Day", "Night"]
}

def preprocess(data):
    # try:
    #     data = pd.read_csv(dir)
    # except:
    #     raise FileNotFoundError('File does not exist: {}'.format(dir))
    X = data
    X["Start_Time"] = pd.to_datetime(X["Start_Time"], format='mixed')
    # Extract year, month, weekday and day
    X["Year"] = X["Start_Time"].dt.year
    X["Month"] = X["Start_Time"].dt.month
    X["Weekday"] = X["Start_Time"].dt.weekday
    X["Day"] = X["Start_Time"].dt.day
    # Extract hour and minute
    X["Hour"] = X["Start_Time"].dt.hour
    X["Minute"] = X["Start_Time"].dt.minute
    # features_to_drop = ["ID", "Start_Time", "End_Time", "End_Lat", "End_Lng", "Description", "Number", "Street",
    #                     "County", "Zipcode", "City", "Country", "Timezone", "Airport_Code", "Weather_Timestamp",
    #                     "Wind_Chill(F)", "Turning_Loop", "Sunrise_Sunset", "Nautical_Twilight", "Astronomical_Twilight"]
    features_to_drop = ["ID", "Source", "Start_Time", "End_Time", "End_Lat", "End_Lng", "Description", "Street",
                        "County", "Zipcode", "City", "Country", "Timezone", "Airport_Code", "Weather_Timestamp",
                        "Wind_Chill(F)", "Turning_Loop", "Sunrise_Sunset", "Nautical_Twilight", "Astronomical_Twilight"]
    print(X.columns.tolist())
    X = X.drop(features_to_drop, axis=1)
    X.drop_duplicates(inplace=True)
    # X = X[X["Side"] != " "]
    X = X[X["Pressure(in)"] != 0]
    X = X[X["Visibility(mi)"] != 0]
    X.loc[X["Weather_Condition"].str.contains("Thunder|T-Storm", na=False), "Weather_Condition"] = "Thunderstorm"
    X.loc[X["Weather_Condition"].str.contains("Snow|Sleet|Wintry", na=False), "Weather_Condition"] = "Snow"
    X.loc[X["Weather_Condition"].str.contains("Rain|Drizzle|Shower", na=False), "Weather_Condition"] = "Rain"
    X.loc[X["Weather_Condition"].str.contains("Wind|Squalls", na=False), "Weather_Condition"] = "Windy"
    X.loc[X["Weather_Condition"].str.contains("Hail|Pellets", na=False), "Weather_Condition"] = "Hail"
    X.loc[X["Weather_Condition"].str.contains("Fair", na=False), "Weather_Condition"] = "Clear"
    X.loc[X["Weather_Condition"].str.contains("Cloud|Overcast", na=False), "Weather_Condition"] = "Cloudy"
    X.loc[X["Weather_Condition"].str.contains("Mist|Haze|Fog", na=False), "Weather_Condition"] = "Fog"
    X.loc[X["Weather_Condition"].str.contains("Sand|Dust", na=False), "Weather_Condition"] = "Sand"
    X.loc[X["Weather_Condition"].str.contains("Smoke|Volcanic Ash", na=False), "Weather_Condition"] = "Smoke"
    X.loc[X["Weather_Condition"].str.contains("N/A Precipitation", na=False), "Weather_Condition"] = np.nan
    X.loc[X["Wind_Direction"] == "CALM", "Wind_Direction"] = "Calm"
    X.loc[X["Wind_Direction"] == "VAR", "Wind_Direction"] = "Variable"
    X.loc[X["Wind_Direction"] == "East", "Wind_Direction"] = "E"
    X.loc[X["Wind_Direction"] == "North", "Wind_Direction"] = "N"
    X.loc[X["Wind_Direction"] == "South", "Wind_Direction"] = "S"
    X.loc[X["Wind_Direction"] == "West", "Wind_Direction"] = "W"
    features_to_fill = ["Temperature(F)", "Humidity(%)", "Pressure(in)", "Visibility(mi)", "Wind_Speed(mph)",
                        "Precipitation(in)"]
    X[features_to_fill] = X[features_to_fill].fillna(X[features_to_fill].mean())
    X.dropna(inplace=True)
    X["Wind_Direction"] = X["Wind_Direction"].map(lambda x: x if len(x) != 3 else x[1:], na_action="ignore")
    X = X[X["Severity"] != 1]
    X = X[X["Severity"] != 4]
    size = len(X[X["Severity"] == 3].index)
    # df = pd.DataFrame()
    # for i in [2, 3]:
    #     S = X[X["Severity"] == i]
    #     df = df.append(S.sample(size, random_state=42))
    # X = df
    samples = []
    for i in [2, 3]:
        S = X[X["Severity"] == i]
        # 如果某类样本不足 size，sample 会报错；可加 replace=True 防止（但通常 size ≤ len(S)）
        sampled_S = S.sample(n=size, random_state=42)
        samples.append(sampled_S)
    df = pd.concat(samples, ignore_index=True)
    X = df

    X["Severity"] -= 2

    # scaler = StandardScaler()
    # features = ['Temperature(F)', 'Distance(mi)', 'Humidity(%)', 'Pressure(in)', 'Visibility(mi)', 'Wind_Speed(mph)',
    #             'Precipitation(in)', 'Start_Lng', 'Start_Lat', 'Year', 'Month', 'Weekday', 'Day', 'Hour', 'Minute']
    # X[features] = scaler.fit_transform(X[features])
    # categorical_features = set(["Side", "Wind_Direction", "Weather_Condition", "Civil_Twilight"])
    categorical_features = set(["Wind_Direction", "Weather_Condition", "Civil_Twilight"])

    for cat in categorical_features:
        X[cat] = X[cat].astype("category")
    X = X.replace([True, False], [1, 0])
    onehot_cols = list(categorical_features)
    X = pd.get_dummies(X, columns=onehot_cols, drop_first=True)
    print(X.columns.tolist())
    return X

# ----------------------------
# 配置
# ----------------------------
RAW_CSV = './datasets/Accident/US_Accidents_March23.csv'
CACHE_DIR = './datasets/Accident/preprocessed/'
TARGET_STATES = ['CA', 'TX', 'FL', 'OR', 'MN', 'VA', 'SC', 'NY', 'PA', 'NC', 'TN', 'MI', 'MO']

os.makedirs(CACHE_DIR, exist_ok=True)

# ----------------------------
# 主流程
# ----------------------------
print("Loading full dataset...")
df_full = pd.read_csv(RAW_CSV)
df_processed = preprocess(df_full)

for state in TARGET_STATES:
    print(f"Processing {state}...")
    df_state = df_processed[df_processed["State"] == state].copy()

    if df_state.empty:
        print(f"No data for {state}")
        continue

    # df_processed = preprocess(df_state)

    scaler = StandardScaler()
    features = ['Temperature(F)', 'Distance(mi)', 'Humidity(%)', 'Pressure(in)', 'Visibility(mi)', 'Wind_Speed(mph)',
                'Precipitation(in)', 'Start_Lng', 'Start_Lat', 'Year', 'Month', 'Weekday', 'Day', 'Hour', 'Minute']
    df_state[features] = scaler.fit_transform(df_state[features])

    y = df_state["Severity"].to_numpy().astype('int')
    X_df = df_state.drop(
        columns=["Severity", "State", "Start_Lat", "Start_Lng"],
        errors='ignore'
    )
    # cols_to_drop = ["State", "Start_Lat", "Start_Lng"]
    # df_final = df_processed.drop(columns=cols_to_drop, errors='ignore')

    X = X_df.to_numpy(dtype=np.float32)  # 或 np.float64

    # 检查是否有 object 列（调试用）
    if X.dtype == object:
        raise ValueError(f"Non-numeric columns detected in {state}: {X_df.dtypes[X_df.dtypes == 'object']}")

    cache_path = os.path.join(CACHE_DIR, f"{state}")
    np.savez_compressed(cache_path, X=X, y=y)
    # df_final.to_csv(cache_path, index=False)
    print(f"Saved {X.shape[0]} samples to {cache_path}")