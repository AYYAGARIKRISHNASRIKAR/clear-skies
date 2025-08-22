from datetime import datetime
from .db import DatabaseManager
from .simulator import DataSimulator
from .models.yield_model import PollutionYieldPredictor
from .models.fertilizer import FertilizerRecommendationEngine
from .models.pests import PestDiseaseDetector
from agrisense.analysis import AnalysisEngine

class AgriSenseAI:
    def __init__(self, db_name: str = "agrisense.db"):
        self.db_name = db_name
        self.db = DatabaseManager(db_name=db_name)
        self.sim = DataSimulator(db_name=db_name)
        self.yield_model = PollutionYieldPredictor(db_name=db_name)
        self.fert_engine = FertilizerRecommendationEngine()
        self.pest_model = PestDiseaseDetector()
        self.init_messages = []

    def initialize_system(self, farms=5, days=30):
        self.init_messages.append("📊 Setting up sample farms & data...")
        self.sim.generate_sample_farms(farms)
        self.sim.generate_sensor_data(days)
        self.sim.generate_pollution_data(days)
        self.init_messages.append("🤖 Training AI models...")
        ok_y, msg_y = self.yield_model.train_model()
        ok_p, msg_p = self.pest_model.train_model()
        self.init_messages.append(f"✓ Pollution-Yield model: {msg_y}")
        self.init_messages.append(f"✓ Pest/Disease model: {msg_p}")
        self.init_messages.append("✅ AgriSense AI ready!")

    def get_comprehensive_analysis(self, farm_id: int = 1):
        import sqlite3
        import pandas as pd

        # --- Fetch recent pollution data ---
        conn = sqlite3.connect(self.db_name)
        pollution_df = pd.read_sql(
            "SELECT * FROM pollution_data WHERE farm_id=? ORDER BY timestamp DESC LIMIT 1",
            conn,
            params=(farm_id,)
        )
        conn.close()

        if pollution_df.empty:
            # Fallback: no data in DB yet
            sample_pollution = {'pm25': 42, 'pm10': 68, 'ozone': 85, 'no2': 38, 'aqi': 105}
        else:
            row = pollution_df.iloc[0]
            sample_pollution = {
                'pm25': row['pm25'],
                'pm10': row['pm10'],
                'ozone': row['ozone'],
                'no2': row['no2'],
                'so2': row.get('so2', None),
                'co2': row.get('co2', None),
                'aqi': row['aqi']
            }

        # --- TODO: Later fetch environment & field data if you log them in DB ---
        sample_environment = {
            'temperature': 31,
            'humidity': 72,
            'soil_moisture': 38,
            'ph_level': 6.2,
            'npk_nitrogen': 45,
            'npk_phosphorus': 28,
            'npk_potassium': 135
        }

        sample_field = {
            'temperature': 31,
            'humidity': 72,
            'leaf_color_variance': 0.18,
            'growth_rate': 1.2,
            'soil_moisture': 38,
            'days_since_rain': 6,
            'ndvi_value': 0.52,
            'pest_trap_count': 22
        }

        # --- Run your models ---
        y = self.yield_model.predict_yield_impact(sample_pollution, sample_environment)
        f = self.fert_engine.analyze_soil_deficiency(
            {'N': sample_environment['npk_nitrogen'],
            'P': sample_environment['npk_phosphorus'],
            'K': sample_environment['npk_potassium']},
            'Loam', 'Rice', 10.0
        )
        p = self.pest_model.analyze_field_condition(sample_field)

        return {
            'farm_id': farm_id,
            'analysis_timestamp': datetime.now().isoformat(),
            'pollution_yield_impact': y,
            'fertilizer_recommendations': f,
            'pest_disease_assessment': p,
            'overall_farm_health': self._overall(y, p),
            'priority_actions': self._actions(y, f, p),
        }


    def _overall(self, y, p):
        yscore = float(y.get('predicted_yield_percentage', 70)) if isinstance(y, dict) else 70.0
        risk = p.get('risk_level','Medium') if isinstance(p, dict) else 'Medium'
        risk_scores = {'Low':90,'Medium':70,'High':40,'Very High':20}
        pscore = float(risk_scores.get(risk, 50))
        overall = (yscore + pscore) / 2.0
        if overall >= 85: status='Excellent'
        elif overall >= 70: status='Good'
        elif overall >= 55: status='Average'
        else: status='Poor'
        return {'overall_score': round(overall,1), 'health_status': status,
                'yield_contribution': round(yscore,1), 'pest_risk_contribution': round(pscore,1)}

    def _actions(self, y, f, p):
        actions = []
        if p.get('risk_level') in ['High','Very High']:
            actions.append({'priority':'High','action': f"Address {p.get('detected_condition','pest issue')} immediately", 'timeframe':'1-3 days'})
        if f.get('severity_level') == 'Severe':
            actions.append({'priority':'High','action':'Apply critical nutrient deficiency corrections','timeframe':'1 week'})
        if float(y.get('predicted_yield_percentage', 100)) < 70:
            actions.append({'priority':'Medium','action':'Implement yield improvement measures','timeframe':'2-4 weeks'})
        if f.get('total_cost_usd', 0) > 0:
            actions.append({'priority':'Medium','action':'Apply recommended fertilizers','timeframe':'1-2 weeks'})
        actions.append({'priority':'Low','action':'Continue regular monitoring and maintenance','timeframe':'Ongoing'})
        return sorted(actions, key=lambda x: {'High':1,'Medium':2,'Low':3}[x['priority']])
