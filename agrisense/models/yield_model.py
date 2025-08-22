import numpy as np
import pandas as pd
import sqlite3
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler

class PollutionYieldPredictor:
    def __init__(self, db_name: str = "agrisense.db") -> None:
        self.db_name = db_name
        self.model = RandomForestRegressor(n_estimators=120, random_state=42)
        self.scaler = StandardScaler()
        self.is_trained = False
        self.feature_names = [
            'pm25','pm10','ozone','no2',
            'temperature','humidity','soil_moisture','ph_level',
            'npk_nitrogen','npk_phosphorus','npk_potassium'
        ]

    def _load_joined_dataframe(self):
        conn = sqlite3.connect(self.db_name)
        query = '''
            SELECT p.pm25, p.pm10, p.ozone, p.no2, p.aqi,
                   s.temperature, s.humidity, s.soil_moisture, s.ph_level,
                   s.npk_nitrogen, s.npk_phosphorus, s.npk_potassium, f.soil_type
            FROM pollution_data p
            JOIN sensor_data s ON p.farm_id = s.farm_id AND date(p.timestamp) = date(s.timestamp)
            JOIN farms f ON p.farm_id = f.id
        '''
        df = pd.read_sql_query(query, conn)
        conn.close()
        return df

    def prepare_training_data(self):
        df = self._load_joined_dataframe()
        if df.empty:
            return None, None
        base_yield = 100.0
        pollution_impact = -(df['aqi'] / 50.0) * 15.0
        temp_impact = -abs(df['temperature'] - 25.0) * 1.5
        humidity_impact = -abs(df['humidity'] - 65.0) * 0.3
        moisture_impact = -abs(df['soil_moisture'] - 45.0) * 0.6
        ph_impact = -abs(df['ph_level'] - 6.5) * 4.0
        nutrient_score = (df['npk_nitrogen']/60.0 + df['npk_phosphorus']/40.0 + df['npk_potassium']/160.0) * 10.0
        soil_multiplier = df['soil_type'].map({
            'Loam':1.0,'Clay':0.9,'Sandy':0.85,'Silt':0.95,'Peaty':1.1,'Chalky':0.8
        }).fillna(1.0)
        y = (base_yield + pollution_impact + temp_impact + humidity_impact + moisture_impact + ph_impact + nutrient_score) * soil_multiplier
        y = np.clip(y, 25, 140) + np.random.normal(0, 4, len(y))
        X = df[self.feature_names].values
        return X, y.values

    def train_model(self):
        X, y = self.prepare_training_data()
        if X is None or len(X) < 10:
            return False, "Insufficient training data"
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        self.model.fit(X_train_scaled, y_train)
        y_pred = self.model.predict(X_test_scaled)
        mse = mean_squared_error(y_test, y_pred)
        r2 = self.model.score(X_test_scaled, y_test)
        self.is_trained = True
        return True, f"MSE: {mse:.2f}, R²: {r2:.3f}"

    def predict_yield_impact(self, pollution_data: dict, environmental_data: dict):
        if not self.is_trained:
            return {'error': 'Model not trained yet'}
        features = np.array([[
            float(pollution_data.get('pm25', 35)),
            float(pollution_data.get('pm10', 55)),
            float(pollution_data.get('ozone', 80)),
            float(pollution_data.get('no2', 40)),
            float(environmental_data.get('temperature', 25)),
            float(environmental_data.get('humidity', 65)),
            float(environmental_data.get('soil_moisture', 40)),
            float(environmental_data.get('ph_level', 6.5)),
            float(environmental_data.get('npk_nitrogen', 50)),
            float(environmental_data.get('npk_phosphorus', 30)),
            float(environmental_data.get('npk_potassium', 150)),
        ]])
        X_scaled = self.scaler.transform(features)
        pred = float(self.model.predict(X_scaled)[0])
        importances = dict(zip(self.feature_names, self.model.feature_importances_))
        top = sorted(importances.items(), key=lambda x: x[1], reverse=True)[:3]
        return {
            'predicted_yield_percentage': round(pred, 2),
            'yield_category': self._categorize(pred),
            'confidence_score': float(min(0.95, max(0.6, 1 - abs(pred - 85.0) / 100.0))),
            'key_factors': {k: round(v, 3) for k, v in top},
            'recommendations': self._recommendations(pollution_data, environmental_data),
        }

    def _categorize(self, y):
        if y >= 110: return "Excellent"
        if y >= 90: return "Good"
        if y >= 70: return "Average"
        if y >= 50: return "Below Average"
        return "Poor"

    def _recommendations(self, pol, env):
        recs = []
        if float(pol.get('aqi', 0)) > 100:
            recs.append("High pollution detected - consider protective measures")
        if float(env.get('temperature', 25)) > 35:
            recs.append("High temperature stress - increase irrigation")
        if float(env.get('soil_moisture', 40)) < 25:
            recs.append("Low soil moisture - irrigation recommended")
        ph = float(env.get('ph_level', 6.5))
        if ph < 6.0:
            recs.append("Soil pH too low - apply lime")
        elif ph > 7.5:
            recs.append("Soil pH too high - apply sulfur")
        if not recs:
            recs.append("Current conditions are favorable for crop growth")
        return recs
