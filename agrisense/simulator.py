from datetime import datetime, timedelta
import numpy as np
import sqlite3
from .db import DatabaseManager

class DataSimulator:
    def __init__(self, db_name: str = "agrisense.db") -> None:
        self.db_manager = DatabaseManager(db_name=db_name)

    def generate_sample_farms(self, num_farms: int = 5):
        farms_data = []
        soil_types = ['Clay', 'Sandy', 'Loam', 'Silt', 'Peaty', 'Chalky']
        base_coordinates = [
            (28.7041, 77.1025), (19.0760, 72.8777), (13.0827, 80.2707),
            (22.5726, 88.3639), (12.9716, 77.5946)
        ]
        conn = self.db_manager.connect()
        cur = conn.cursor()
        cur.execute("DELETE FROM farms")
        conn.commit()
        for i in range(num_farms):
            base_lat, base_lon = base_coordinates[i % len(base_coordinates)]
            lat = base_lat + np.random.uniform(-0.5, 0.5)
            lon = base_lon + np.random.uniform(-0.5, 0.5)
            farm = {
                'name': f'Farm_{i+1}',
                'latitude': float(lat),
                'longitude': float(lon),
                'area_hectares': float(np.random.uniform(5, 100)),
                'soil_type': str(np.random.choice(soil_types)),
            }
            farms_data.append(farm)
            cur.execute(
                '''
                INSERT INTO farms (name, latitude, longitude, area_hectares, soil_type)
                VALUES (?, ?, ?, ?, ?)
                ''',
                (farm['name'], farm['latitude'], farm['longitude'], farm['area_hectares'], farm['soil_type'])
            )
        conn.commit()
        conn.close()
        return farms_data

    def generate_sensor_data(self, days: int = 30):
        conn = self.db_manager.connect()
        cur = conn.cursor()
        cur.execute("DELETE FROM sensor_data")
        conn.commit()
        farm_ids = [row[0] for row in cur.execute('SELECT id FROM farms').fetchall()]
        start_date = datetime.now() - timedelta(days=days)
        rows = []
        for farm_id in farm_ids:
            for day in range(days):
                ts = start_date + timedelta(days=day, hours=int(np.random.randint(6, 18)))
                day_of_year = ts.timetuple().tm_yday
                seasonal_temp = 25 + 10 * np.sin(2 * np.pi * day_of_year / 365.0)
                temperature = float(np.random.normal(seasonal_temp, 3))
                humidity = float(np.random.normal(65, 10))
                soil_moisture = float(np.random.normal(40, 8))
                ph_level = float(np.random.normal(6.5, 0.3))
                npk_n = float(np.random.normal(50, 12))
                npk_p = float(np.random.normal(30, 8))
                npk_k = float(np.random.normal(150, 25))
                rows.append((farm_id, ts, temperature, humidity, soil_moisture, ph_level, npk_n, npk_p, npk_k))
        cur.executemany(
            '''
            INSERT INTO sensor_data (farm_id, timestamp, temperature, humidity, soil_moisture, ph_level, npk_nitrogen, npk_phosphorus, npk_potassium)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''',
            rows
        )
        conn.commit()
        conn.close()

    def generate_pollution_data(self, days: int = 30):
        conn = self.db_manager.connect()
        cur = conn.cursor()
        cur.execute("DELETE FROM pollution_data")
        conn.commit()
        farm_ids = [row[0] for row in cur.execute('SELECT id FROM farms').fetchall()]
        start_date = datetime.now() - timedelta(days=days)
        rows = []
        for farm_id in farm_ids:
            for day in range(days):
                ts = start_date + timedelta(days=day, hours=int(np.random.randint(8, 20)))
                weekly_cycle = np.sin(2 * np.pi * day / 7.0)
                daily_base = 35 + 15 * weekly_cycle
                pm25 = max(5, float(np.random.normal(daily_base, 12)))
                pm10 = max(10, float(np.random.normal(pm25 * 1.4, 15)))
                ozone = max(20, float(np.random.normal(80, 20)))
                no2 = max(10, float(np.random.normal(40, 12)))
                so2 = max(5, float(np.random.normal(12, 5)))
                co2 = float(np.random.normal(410, 25))
                aqi = int(min(500, max(10, max(pm25*2.5, pm10*1.8, ozone*1.2, no2*2.8))))
                rows.append((farm_id, ts, pm25, pm10, ozone, no2, so2, co2, aqi))
        cur.executemany(
            '''
            INSERT INTO pollution_data (farm_id, timestamp, pm25, pm10, ozone, no2, so2, co2, aqi)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''',
            rows
        )
        conn.commit()
        conn.close()
