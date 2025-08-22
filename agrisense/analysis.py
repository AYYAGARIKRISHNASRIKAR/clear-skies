# agrisense/analysis.py
import sqlite3
import pandas as pd
from datetime import datetime
import random

class AnalysisEngine:
    def __init__(self, db_name="agrisense.db"):
        self.db_name = db_name

    def analyze_farm(self, farm_id: int):
        """Generate analysis for a single farm based on DB data."""
        conn = sqlite3.connect(self.db_name)

        # Pollution summary
        pollution = pd.read_sql(
            "SELECT * FROM pollution_data WHERE farm_id=? ORDER BY timestamp DESC LIMIT 50",
            conn,
            params=(farm_id,)
        )

        # If no pollution data, return minimal result
        if pollution.empty:
            return {
                "farm_id": farm_id,
                "analysis_timestamp": datetime.now().isoformat(),
                "overall_farm_health": {
                    "health_status": "Unknown",
                    "overall_score": 0,
                    "yield_contribution": 0,
                    "pest_risk_contribution": 0
                },
                "priority_actions": [{"priority":"High","action":"Upload pollution data","timeframe":"ASAP"}],
                "pollution_yield_impact": {},
                "pest_disease_assessment": {},
                "fertilizer_recommendations": {}
            }

        # --- Example simple logic ---
        avg_aqi = pollution['aqi'].mean()
        health_status = "Good" if avg_aqi < 100 else "Moderate" if avg_aqi < 200 else "Poor"
        overall_score = max(10, 100 - avg_aqi/3)

        conn.close()

        return {
            "farm_id": farm_id,
            "analysis_timestamp": datetime.now().isoformat(),
            "overall_farm_health": {
                "health_status": health_status,
                "overall_score": int(overall_score),
                "yield_contribution": round(random.uniform(20,40),1),
                "pest_risk_contribution": round(random.uniform(10,30),1)
            },
            "priority_actions": [
                {"priority":"High","action":"Improve irrigation efficiency","timeframe":"Next 7 days"},
                {"priority":"Medium","action":"Apply recommended fertilizer","timeframe":"This month"},
                {"priority":"Low","action":"Schedule pest scouting","timeframe":"Next 2 weeks"},
            ],
            "pollution_yield_impact": {
                "predicted_yield_percentage": 85 - avg_aqi/5,
                "yield_category": "Stable" if avg_aqi < 120 else "Declining",
                "confidence_score": 0.75,
                "key_factors": {"AQI": avg_aqi},
                "recommendations": ["Introduce air-filter hedgerows", "Use pollution-resistant crop varieties"]
            },
            "pest_disease_assessment": {
                "detected_condition": "No severe outbreak",
                "risk_level": "Low" if avg_aqi < 150 else "Medium",
                "confidence_score": 0.7,
                "economic_impact": {"loss_risk": "Minor"},
                "treatment_recommendations": ["Routine monitoring"]
            },
            "fertilizer_recommendations": {
                "soil_type": "Loamy",
                "crop_type": "Wheat",
                "severity_level": "Moderate",
                "total_cost_usd": 120.5,
                "environmental_impact": {"runoff_risk":"Low"},
                "recommendations": [
                    {"Nutrient":"Nitrogen","Amount_kg":"50","Cost_USD":40},
                    {"Nutrient":"Phosphorus","Amount_kg":"30","Cost_USD":30},
                    {"Nutrient":"Potassium","Amount_kg":"20","Cost_USD":20}
                ]
            }
        }
