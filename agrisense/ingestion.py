import pandas as pd
import numpy as np
import sqlite3
from math import radians, sin, cos, asin, sqrt

def _find_col(df, candidates):
    cols_lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in cols_lower:
            return cols_lower[cand.lower()]
    return None

def _haversine(lat1, lon1, lat2, lon2):
    # distances in km
    R = 6371.0
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = sin(dlat/2)**2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon/2)**2
    c = 2 * asin(sqrt(a))
    return R * c

def ingest_clear_skies_csv(csv_file_or_path, db_name: str = "agrisense.db", max_km: float = 500.0):
    """
    Lightweight ingestion without GeoPandas. Maps each station row to nearest farm by haversine.
    Accepts flexible column names.
    """
    df = pd.read_csv(csv_file_or_path)
    # normalize columns
    ts_col = _find_col(df, ['local_time','timestamp','datetime','date'])
    lat_col = _find_col(df, ['latitude','lat'])
    lon_col = _find_col(df, ['longitude','lon','lng'])
    pm25_col = _find_col(df, ['PM2_5','pm2_5','pm25','PM 2.5'])
    pm10_col = _find_col(df, ['PM10','pm10'])
    o3_col = _find_col(df, ['ozone','o3'])
    no2_col = _find_col(df, ['no2','NO2'])
    so2_col = _find_col(df, ['so2','SO2'])
    co2_col = _find_col(df, ['co2','CO2'])
    # temperature and humidity might be present but go to sensor_data, not pollution_data
    # parse timestamp
    if ts_col is None or lat_col is None or lon_col is None:
        raise ValueError("CSV must contain timestamp and lat/lon columns.")
    df[ts_col] = pd.to_datetime(df[ts_col], errors='coerce')
    df = df.dropna(subset=[ts_col, lat_col, lon_col])
    # numeric
    for c in [pm25_col, pm10_col, o3_col, no2_col, so2_col, co2_col]:
        if c:
            df[c] = pd.to_numeric(df[c], errors='coerce')

    conn = sqlite3.connect(db_name)
    farms = pd.read_sql("SELECT id, latitude, longitude FROM farms", conn)
    if farms.empty:
        conn.close()
        raise RuntimeError("No farms in DB. Initialize sample farms first.")
    # map to nearest farm
    farms_arr = farms[['id','latitude','longitude']].values
    out_rows = []
    for _, row in df.iterrows():
        lat, lon = float(row[lat_col]), float(row[lon_col])
        dists = [ _haversine(lat, lon, float(f[1]), float(f[2])) for f in farms_arr ]
        idx = int(np.argmin(dists))
        if dists[idx] <= max_km:
            farm_id = int(farms_arr[idx][0])
            pm25 = float(row[pm25_col]) if pm25_col and not pd.isna(row[pm25_col]) else None
            pm10 = float(row[pm10_col]) if pm10_col and not pd.isna(row[pm10_col]) else None
            o3 = float(row[o3_col]) if o3_col and not pd.isna(row[o3_col]) else None
            no2 = float(row[no2_col]) if no2_col and not pd.isna(row[no2_col]) else None
            so2 = float(row[so2_col]) if so2_col and not pd.isna(row[so2_col]) else None
            co2 = float(row[co2_col]) if co2_col and not pd.isna(row[co2_col]) else None
            # crude AQI proxy
            metrics = [m for m in [pm25, pm10, o3, no2] if m is not None]
            aqi = int(min(500, max(10, max([pm25*2.5 if pm25 is not None else 0,
                                            pm10*1.8 if pm10 is not None else 0,
                                            o3*1.2 if o3 is not None else 0,
                                            no2*2.8 if no2 is not None else 0])))) if metrics else None
            ts_val = pd.to_datetime(row[ts_col]).isoformat() if not pd.isna(row[ts_col]) else None
            out_rows.append((farm_id, ts_val, pm25, pm10, o3, no2, so2, co2, aqi))

    cur = conn.cursor()
    cur.executemany(
        '''
        INSERT INTO pollution_data (farm_id, timestamp, pm25, pm10, ozone, no2, so2, co2, aqi)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''',
        out_rows
    )
    conn.commit()
    conn.close()
    return len(out_rows)
