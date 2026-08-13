import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn import preprocessing
import argparse
import json
from datetime import datetime
import re
import os
import io
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import label_binarize


location_list = ["Amenity", "Bump", "Crossing", "Give_Way", "Junction", "No_Exit", 'Railway', 'Roundabout', 'Station',
                 'Stop', 'Traffic_Calming', 'Traffic_Signal']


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

    scaler = StandardScaler()
    features = ['Temperature(F)', 'Distance(mi)', 'Humidity(%)', 'Pressure(in)', 'Visibility(mi)', 'Wind_Speed(mph)',
                'Precipitation(in)', 'Start_Lng', 'Start_Lat', 'Year', 'Month', 'Weekday', 'Day', 'Hour', 'Minute']
    X[features] = scaler.fit_transform(X[features])
    # categorical_features = set(["Side", "Wind_Direction", "Weather_Condition", "Civil_Twilight"])
    categorical_features = set(["Wind_Direction", "Weather_Condition", "Civil_Twilight"])

    for cat in categorical_features:
        X[cat] = X[cat].astype("category")
    X = X.replace([True, False], [1, 0])
    onehot_cols = list(categorical_features)
    X = pd.get_dummies(X, columns=onehot_cols, drop_first=True)
    print(X.columns.tolist())
    return X


def get_USACCdata(dir, state):
    X = preprocess(dir)
    X = X[X["State"] == state]
    sample = X
    X.to_csv("./datasets/USAccident/%s.csv" % state)
    y_sample = sample["Severity"]
    X_sample = sample.drop(["Severity", "State", "Start_Lat", "Start_Lng"], axis=1).values
    return X_sample, y_sample


def get_USAccident(state, need_preprocess, root_dir='./datasets/Accident/'):
    if not state in ['CA', 'TX', 'FL', 'OR', 'MN', 'VA', 'SC', 'NY', 'PA', 'NC', 'TN', 'MI', 'MO']:
        raise NotImplementedError(f"{state} is not supported in this dataset!")

    try:
        cache_path = os.path.join(root_dir, "preprocessed", f"{state}.npz")
        data = np.load(cache_path)
    except:
        raise FileNotFoundError('File does not exist: {}'.format(dir))
    # data = data[data["State"]==state]
    # data = preprocess(data)
    # data = raw_X[raw_X["State"]==state]

    # y_sample = data["Severity"]
    # X_sample = data.drop(["Severity", "State", "Start_Lat", "Start_Lng"], axis=1).values
    X_sample = data['X']
    y_sample = data['y']

    # 在预处理中已完成归一化
    # if need_preprocess:
    #     scaler = StandardScaler()
    #     scaler.fit(X_sample)
    #     X_sample = scaler.transform(X_sample)

    # print(X_sample.shape, yq_sample.shape)
    return X_sample, y_sample, None


def get_taxi(city, need_preprocess, root_dir='./datasets/taxi/nyc_clean.csv'):
    remove_col_nyc = ['id', 'pickup_latitude', 'pickup_longitude', 'dropoff_latitude', 'dropoff_longitude',
                      'passenger_count']
    remove_col_other = ['id', 'dist_meters', 'wait_sec', 'pickup_latitude', 'pickup_longitude', 'dropoff_latitude',
                        'dropoff_longitude']

    try:
        df = pd.read_csv(root_dir)
    except:
        raise FileNotFoundError('File does not exist: {}'.format(root_dir))

    df = df[(df.trip_duration < 5900)]
    df = df[(df.pickup_longitude > -110)]
    df = df[(df.pickup_latitude < 50)]
    df.drop(['store_and_fwd_flag'], axis=1, inplace=True)
    df.drop(['vendor_id'], axis=1, inplace=True)
    df['pickup_datetime'] = pd.to_datetime(df.pickup_datetime)
    df.drop(['dropoff_datetime'], axis=1, inplace=True)
    df['month'] = df.pickup_datetime.dt.month
    df['week'] = df.pickup_datetime.dt.isocalendar().week
    df['weekday'] = df.pickup_datetime.dt.weekday
    df['hour'] = df.pickup_datetime.dt.hour
    df['minute'] = df.pickup_datetime.dt.minute
    df['minute_oftheday'] = df['hour'] * 60 + df['minute']
    df.drop(['minute'], axis=1, inplace=True)

    df.drop(['pickup_datetime'], axis=1, inplace=True)

    def ft_haversine_distance(lat1, lng1, lat2, lng2):
        lat1, lng1, lat2, lng2 = map(np.radians, (lat1, lng1, lat2, lng2))
        AVG_EARTH_RADIUS = 6371  # km
        lat = lat2 - lat1
        lng = lng2 - lng1
        d = np.sin(lat * 0.5) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(lng * 0.5) ** 2
        h = 2 * AVG_EARTH_RADIUS * np.arcsin(np.sqrt(d))
        return h

    df['distance'] = ft_haversine_distance(df['pickup_latitude'].values,
                                           df['pickup_longitude'].values,
                                           df['dropoff_latitude'].values,
                                           df['dropoff_longitude'].values)

    def ft_degree(lat1, lng1, lat2, lng2):
        AVG_EARTH_RADIUS = 6371  # km
        lng_delta_rad = np.radians(lng2 - lng1)
        lat1, lng1, lat2, lng2 = map(np.radians, (lat1, lng1, lat2, lng2))
        y = np.sin(lng_delta_rad) * np.cos(lat2)
        x = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(lng_delta_rad)
        return np.degrees(np.arctan2(y, x))

    df['direction'] = ft_degree(df['pickup_latitude'].values,
                                df['pickup_longitude'].values,
                                df['dropoff_latitude'].values,
                                df['dropoff_longitude'].values)

    df = df[(df.distance < 200)]
    df['speed'] = df.distance / df.trip_duration
    df = df[(df.speed < 30)]

    df.drop(['speed'], axis=1, inplace=True)

    try:
        df = df.sample(n=10000)
        # test = test.sample(n=10000)
    except:
        pass

    y_sample = df["trip_duration"].apply(lambda x: 0 if x < 900 else 1)
    df.drop(["trip_duration"], axis=1, inplace=True)
    if city == 'nyc':
        df.drop(remove_col_nyc, axis=1, inplace=True)
    else:
        df.drop(remove_col_other, axis=1, inplace=True)

    X_sample = df.to_numpy()

    if need_preprocess:
        scaler = StandardScaler()
        scaler.fit(X_sample)
        X_sample = scaler.transform(X_sample)

    return X_sample, y_sample.to_numpy().astype('int'), None

def get_data(task, state, need_preprocess, root_dir, year=2018):
    # if task == 'income':
    #     return get_ACSIncome(state, year, need_preprocess, root_dir)
    # elif task == 'income_aug':
    #     return get_ACSIncome_aug(state, year, need_preprocess, root_dir)
    # elif task == 'pubcov':
    #     return get_ACSPubCov(state, year, need_preprocess, root_dir)
    # elif task == 'mobility':
    #     return get_ACSMobility(state, year, need_preprocess, root_dir)
    if task == 'accident':
        return get_USAccident(state, need_preprocess, root_dir)
    elif task == 'taxi':
        return get_taxi(state, need_preprocess, root_dir)


if __name__ =="__main__":
    # for US Accident
    X, y, _ = get_data("accident", "CA", True, './datasets/Accident/US_Accidents_March23.csv')
    print(X.shape)
    # for Taxi
    X, y, _ = get_data("taxi", "nyc", True, './datasets/Taxi/nyc_clean.csv')
    print(X.shape)
    X, y, _ = get_data("taxi", "bog", True, './datasets/Taxi/bog_clean.csv')
    print(X.shape)