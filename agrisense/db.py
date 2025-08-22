import sqlite3

class DatabaseManager:
    def __init__(self, db_name: str = "agrisense.db") -> None:
        self.db_name = db_name
        self.init_database()

    def connect(self):
        return sqlite3.connect(self.db_name)

    def init_database(self):
        conn = self.connect()
        cur = conn.cursor()
        cur.execute(
            '''
            CREATE TABLE IF NOT EXISTS farms (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                latitude REAL NOT NULL,
                longitude REAL NOT NULL,
                area_hectares REAL NOT NULL,
                soil_type TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            '''
        )
        cur.execute(
            '''
            CREATE TABLE IF NOT EXISTS sensor_data (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                farm_id INTEGER,
                timestamp TIMESTAMP,
                temperature REAL,
                humidity REAL,
                soil_moisture REAL,
                ph_level REAL,
                npk_nitrogen REAL,
                npk_phosphorus REAL,
                npk_potassium REAL,
                FOREIGN KEY (farm_id) REFERENCES farms (id)
            )
            '''
        )
        cur.execute(
            '''
            CREATE TABLE IF NOT EXISTS pollution_data (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                farm_id INTEGER,
                timestamp TIMESTAMP,
                pm25 REAL,
                pm10 REAL,
                ozone REAL,
                no2 REAL,
                so2 REAL,
                co2 REAL,
                aqi INTEGER,
                FOREIGN KEY (farm_id) REFERENCES farms (id)
            )
            '''
        )
        # helpful indexes
        cur.execute('CREATE INDEX IF NOT EXISTS idx_pollution_farm_time ON pollution_data(farm_id, timestamp)')
        cur.execute('CREATE INDEX IF NOT EXISTS idx_sensor_farm_time ON sensor_data(farm_id, timestamp)')
        conn.commit()
        conn.close()

    def reset_tables(self):
        conn = self.connect()
        cur = conn.cursor()
        cur.execute("DELETE FROM sensor_data")
        cur.execute("DELETE FROM pollution_data")
        cur.execute("DELETE FROM farms")
        conn.commit()
        conn.close()
